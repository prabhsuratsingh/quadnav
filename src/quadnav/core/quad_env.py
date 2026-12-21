"""
Vectorized quadrotor navigation environment. Everything stays on one device.

step() returns both the terminal observation of finished episodes
(`next_obs`) and the observation after auto-reset (`obs`). It also returns the
raw 15-D states, map ids, goals and episode steps `t` that the MBPO buffers store
(obstacles may move, so geometry depends on t).

episode_schedule=True makes the episodes independent of how the agent behaves:
env slot i's j-th episode draws its map, start noise, randomized parameters and
mean wind from a counter-based hash of (seed, i, j). Two algorithms with the same
seed and num_envs then see exactly the same sequence of episodes in every slot.
Per-step noise (gusts, sensor noise) comes from a separate generator.

Optional realism (all off by default, see quadnav.core.dynamics): domain
randomization, sensor noise, wind and action latency. With any of them on, the
true state (env.state) no longer determines the next observation; the reward and
terminations always use the true state.

Cross-embodiment (embodiment=..., off by default, see quadnav.core.embodiment):
every env flies its own drone, in the mass-normalized CTBR action interface.
An EmbodimentConfig draws a new drone for each episode (from the episode hash
under episode_schedule); a QuadParams flies that one drone in every env; a Bodies batch
of num_envs drones pins drone i to env i for every episode (evaluation). The
drone's collision radius replaces task_cfg.drone_radius, and each observation
ends with its known context (privileged_body=True: also its hidden parameters).
quad_params still sets dt and substeps. Not combinable with `randomization`.

With task_cfg.body_scaling="froude" (needs an embodiment), each env's world is the
canonical map scaled to its drone (see quadnav.core.task): the drone starts at
s * start and flies to s * goal, with s = radius / task_cfg.drone_radius, and the task
functions take `scale` in place of `radius`. Episode time scales like every other time,
by sqrt(s): env i is truncated after step_limit[i] = ceil(max_steps * sqrt(s_i)) steps,
the same canonical duration for every drone. With task_cfg.policy_rate="scaled", env i
instead steps with its own control period control_dt[i] = dt * sqrt(s_i), so every step is
dt of canonical time and every episode is max_steps steps.
"""

import math
from dataclasses import fields, replace

import torch

from quadnav.core import embodiment as emb
from quadnav.core.dynamics import Randomization, SensorNoise, Wind
from quadnav.core.quadrotor import (
    ACTION_DIM,
    SCALE_KEYS,
    QuadParams,
    Quadrotor,
    axis_angle_quat,
    quat_to_rot,
    rot6d_to_rot,
    rot_to_6d,
    sim_to_state,
)
from quadnav.core.task import Task, TaskConfig

_MASK32 = 0xFFFFFFFF
# Hash stream indices of the per-episode draws (0: map, 1-3: start offset, 4: yaw).
_U_SCALE, _U_WIND = 5, 5 + len(SCALE_KEYS)
_U_BODY = _U_WIND + 2  # embodiment streams: _U_BODY + [0, MAX_BODY_ATTEMPTS * NUM_BODY_STREAMS)
KNOWN_CONTEXT_DIM, HIDDEN_DIM = 4, 9
_NOISE_SEED_OFFSET = 0x5EED


def _mix32(x):
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & _MASK32
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & _MASK32
    return x ^ (x >> 16)


def hash_uniform(*keys):
    """Deterministic uniforms in [0, 1) from integer key tensors (broadcast together)."""
    x = torch.zeros((), dtype=torch.long, device=keys[0].device)
    for k in keys:
        x = _mix32((x * 1_000_003 + k) & _MASK32)
    return x.double() / 2**32


class VecQuadEnv:
    def __init__(
        self,
        map_bank,
        num_envs,
        task_cfg: TaskConfig = TaskConfig(),
        quad_params: QuadParams = QuadParams(),
        max_steps=300,
        start_pos_noise=0.2,
        start_yaw_noise=3.1416,
        seed=0,
        compile=False,
        episode_schedule=False,
        randomization: Randomization = None,
        sensor_noise: SensorNoise = None,
        wind: Wind = None,
        action_latency: float = 0.0,
        embodiment=None,
        privileged_body: bool = False,
    ):
        self.maps = map_bank
        self.device = map_bank.device
        self.n = num_envs
        self.max_steps = max_steps
        self.start_pos_noise = start_pos_noise
        self.start_yaw_noise = start_yaw_noise
        self.seed = seed
        self.episode_schedule = episode_schedule
        self.episode_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        if map_bank.dynamic and abs(map_bank.dt - quad_params.dt) > 1e-9:
            raise ValueError(f"map motion dt {map_bank.dt} != control dt {quad_params.dt}")
        if action_latency < 0:
            raise ValueError("action_latency must be >= 0")

        # Cross-embodiment.
        if embodiment is not None and not isinstance(embodiment, (emb.EmbodimentConfig, QuadParams, emb.Bodies)):
            raise TypeError("embodiment must be an EmbodimentConfig, a QuadParams, a Bodies batch, or None")
        if isinstance(embodiment, emb.Bodies) and len(embodiment) != num_envs:
            raise ValueError(f"a Bodies embodiment pins one drone per env: got {len(embodiment)} for {num_envs} envs")
        if embodiment is not None and randomization is not None:
            raise ValueError("embodiment already randomizes the drone; use EmbodimentConfig mismatch ranges "
                             "instead of `randomization`")
        if embodiment is not None and quad_params.action_mode != "ctbr":
            raise ValueError("embodiment uses the mass-normalized ctbr interface")
        if privileged_body and embodiment is None:
            raise ValueError("privileged_body needs an embodiment")
        if task_cfg.body_scaling != "none" and embodiment is None:
            raise ValueError("body_scaling scales the task to each env's drone: it needs an embodiment")
        if task_cfg.policy_rate == "scaled" and action_latency > 0:
            raise ValueError("action latency with a per-drone policy rate is not supported yet")
        self.embodiment = embodiment
        self.privileged_body = privileged_body
        self.bodies = None
        if embodiment is not None:
            ctx = KNOWN_CONTEXT_DIM + (HIDDEN_DIM if privileged_body else 0)
            task_cfg = replace(task_cfg, context_dim=ctx)
            self.emb_quad = emb.EmbodiedQuadrotor(quad_params.dt, quad_params.substeps)
            if isinstance(embodiment, QuadParams):
                self.bodies = emb.fixed_bodies(embodiment, num_envs, device=self.device)
            elif isinstance(embodiment, emb.Bodies):
                self.bodies = emb.Bodies(**{f.name: getattr(embodiment, f.name).to(self.device).clone()
                                            for f in fields(emb.Bodies)})
            else:
                self.bodies = emb.sample_bodies(num_envs, embodiment, torch.Generator().manual_seed(seed),
                                                device=self.device)

        self.quad = Quadrotor(quad_params, self.device)
        self.task = Task(map_bank, task_cfg)
        self.obs_dim = self.task.obs_dim
        self.action_dim = ACTION_DIM
        self.dt = quad_params.dt
        self.hover_action = self.quad.hover_command  # [4]
        if embodiment is not None:
            self.hover_action = torch.tensor([emb.hover_action(), 0.0, 0.0, 0.0], device=self.device)
        # Action dims that set thrust: a[0] in ctbr mode, all four in rotor mode.
        self.thrust_dims = torch.tensor([True] * 4 if quad_params.action_mode == "rotor" else [True, False, False, False],
                                        device=self.device)
        if compile:
            # Fuses the many small kernels; needs triton (Linux GPUs, e.g. vast.ai).
            self.quad.step = torch.compile(self.quad.step, dynamic=True)
            self.task.obs = torch.compile(self.task.obs, dynamic=True)
            self.task.outcome = torch.compile(self.task.outcome, dynamic=True)

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(seed)
        self.noise_rng = torch.Generator(device=self.device)
        self.noise_rng.manual_seed(seed + _NOISE_SEED_OFFSET)

        # Realism options.
        self.randomization = randomization
        self.sensor_noise = sensor_noise if sensor_noise is not None and sensor_noise.active else None
        self.wind = wind
        self.action_latency = action_latency
        self.scale = None
        if randomization is not None:
            self.scale = {k: torch.ones(num_envs, device=self.device) for k in SCALE_KEYS}
        if wind is not None:
            self.wind_mean = torch.zeros(num_envs, 3, device=self.device)
            self.gust = torch.zeros(num_envs, 3, device=self.device)
            self.gust_std = torch.tensor([wind.gust_std, wind.gust_std, wind.gust_std * wind.vertical],
                                         device=self.device)
        # Latency: substep j of a period applies the action chosen `_lag[j]` steps ago.
        h = self.dt / quad_params.substeps
        self._lag = [max(0, math.ceil((action_latency - j * h) / self.dt - 1e-9)) for j in range(quad_params.substeps)]
        self.act_buf = None
        if max(self._lag) > 0:
            self.act_buf = self.hover_action.expand(max(self._lag) + 1, num_envs, ACTION_DIM).clone()

        self.x = self.quad.hover_state(num_envs) if embodiment is None else emb.hover_state(self.bodies)
        self.map_id = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.goal = torch.zeros(num_envs, 3, device=self.device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.ep_return = torch.zeros(num_envs, device=self.device)
        self.ep_min_clearance = torch.zeros(num_envs, device=self.device)
        self.obs = None
        # Optional fixed map assignment (evaluation).
        self.fixed_map_ids = None

    # ------------------------------------------------------------------
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.rng, device=self.device)

    def _episode_uniforms(self, idx, keys, j0, count):
        """`count` per-episode uniforms [k, count]: hashed under the episode schedule, else from rng."""
        if keys is None:
            return self._rand(idx.numel(), count)
        return torch.stack([hash_uniform(*keys, torch.full_like(idx, j0 + j)) for j in range(count)], -1).float()

    def _draw_bodies(self, idx, keys):
        """New drones for env slots `idx` (EmbodimentConfig only)."""
        k = idx.numel()
        if keys is None:
            cache = {}

            def stream(j):
                if j not in cache:
                    cache[j] = self._rand(k)
                return cache[j]
        else:
            def stream(j):
                return hash_uniform(*keys, torch.full_like(idx, _U_BODY + j)).float()
        new = emb.draw_bodies(self.embodiment, stream)
        for f in fields(new):
            getattr(self.bodies, f.name)[idx] = getattr(new, f.name)

    def body_context(self, idx=None):
        """[N, context_dim] (or [len(idx), ...]): known context, plus hidden parameters if privileged."""
        b = self.bodies if idx is None else self.bodies.index(idx)
        ctx = b.known_context()
        return torch.cat([ctx, b.hidden_params()], -1) if self.privileged_body else ctx

    @property
    def radius(self):
        """Per-env collision radius [N], or None (task_cfg.drone_radius for every env)."""
        return None if self.bodies is None else self.bodies.radius

    @property
    def body_scale(self):
        """Per-env body scale s [N] under body_scaling="froude" (the world is the canonical map times s), else None."""
        if self.bodies is None or self.task.cfg.body_scaling == "none":
            return None
        return self.bodies.radius / self.task.cfg.drone_radius

    @property
    def scaled_rate(self):
        """Does each env's control period scale with its drone (task_cfg.policy_rate="scaled")?"""
        return self.task.cfg.policy_rate == "scaled"

    @property
    def control_dt(self):
        """Per-env control period [N] in seconds: dt, or dt * sqrt(s) with a scaled policy rate."""
        if self.scaled_rate:
            return self.dt * self.body_scale.sqrt()
        return torch.full((self.n,), self.dt, device=self.device)

    @property
    def step_limit(self):
        """Per-env episode limit in env steps [N] (long): max_steps, or max_steps * sqrt(s) under body
        scaling at a fixed policy rate (with a scaled rate every env step is the same canonical time)."""
        s = self.body_scale
        if s is None or self.scaled_rate:
            return torch.full((self.n,), self.max_steps, dtype=torch.long, device=self.device)
        return torch.ceil(self.max_steps * s.sqrt() - 1e-6).long()

    def _task_body(self, idx=None):
        """(radius, scale) keyword values for task.outcome / task.obs, for env slots idx (all if None)."""
        if self.bodies is None:
            return None, None
        scale = self.body_scale
        if scale is not None:
            return None, (scale if idx is None else scale[idx]).clone()
        return (self.bodies.radius if idx is None else self.bodies.radius[idx]).clone(), None

    def _reset_idx(self, idx):
        k = idx.numel()
        if k == 0:
            return
        keys = None
        if self.episode_schedule:
            keys = (torch.full_like(idx, self.seed), idx, self.episode_count[idx])
            u = self._episode_uniforms(idx, keys, 0, 5)
            self.episode_count[idx] += 1
        else:
            u = None
        if self.fixed_map_ids is not None:
            maps = self.fixed_map_ids[idx]
        elif u is not None:
            maps = (u[:, 0] * len(self.maps)).long().clamp(max=len(self.maps) - 1)
        else:
            maps = torch.randint(0, len(self.maps), (k,), generator=self.rng, device=self.device)
        noise = u[:, 1:5] if u is not None else self._rand(k, 4)
        start = self.maps.starts[maps] + (noise[:, :3] * 2 - 1) * self.start_pos_noise
        yaw = (noise[:, 3] * 2 - 1) * self.start_yaw_noise

        mass_scale = thrust_scale = None
        if self.randomization is not None:
            us = self._episode_uniforms(idx, keys, _U_SCALE, len(SCALE_KEYS))
            for i, name in enumerate(SCALE_KEYS):
                lo, hi = self.randomization.ranges()[name]
                self.scale[name][idx] = lo + (hi - lo) * us[:, i]
            mass_scale, thrust_scale = self.scale["mass"][idx], self.scale["thrust"][idx]
        if self.wind is not None:
            uw = self._episode_uniforms(idx, keys, _U_WIND, 2)
            lo, hi = self.wind.speed
            speed, heading = lo + (hi - lo) * uw[:, 0], uw[:, 1] * 2 * math.pi
            self.wind_mean[idx] = torch.stack([speed * torch.cos(heading), speed * torch.sin(heading),
                                               torch.zeros_like(speed)], -1)
            self.gust[idx] = self.gust_std * torch.randn(k, 3, generator=self.noise_rng, device=self.device)
        if self.act_buf is not None:
            self.act_buf[:, idx] = self.hover_action

        goal = self.maps.goals[maps]
        if isinstance(self.embodiment, emb.EmbodimentConfig):
            self._draw_bodies(idx, keys)
        if self.task.cfg.body_scaling != "none":  # the canonical map, scaled to each drone
            s = self.body_scale[idx][:, None]
            start, goal = start * s, goal * s
        if self.embodiment is None:
            self.x[idx] = self.quad.hover_state(k, start, yaw, mass_scale, thrust_scale)
        else:
            self.x[idx] = emb.hover_state(self.bodies.index(idx), start, yaw)
        self.map_id[idx] = maps
        self.goal[idx] = goal
        self.steps[idx] = 0
        self.ep_return[idx] = 0.0
        self.ep_min_clearance[idx] = float("inf")

    @property
    def state(self):
        return sim_to_state(self.x)

    @property
    def air_velocity(self):
        """Current wind [N, 3] (zeros without wind)."""
        if self.wind is None:
            return torch.zeros(self.n, 3, device=self.device)
        return self.wind_mean + self.gust

    # ------------------------------------------------------------------
    def _noisy_state(self, state):
        """The state as the policy senses it (sensor noise on position, velocity, attitude, rates)."""
        sn = self.sensor_noise
        b = state.shape[0]
        n = torch.randn(b, 12, generator=self.noise_rng, device=self.device)
        rot = state[:, 6:12]
        if sn.att > 0:
            r = rot6d_to_rot(rot)
            dr = quat_to_rot(axis_angle_quat(n[:, 6:9] * sn.att))
            rot = rot_to_6d(r @ dr)
        return torch.cat([state[:, 0:3] + sn.pos * n[:, 0:3], state[:, 3:6] + sn.vel * n[:, 3:6], rot,
                          state[:, 12:15] + sn.rate * n[:, 9:12]], dim=-1)

    def _ray_noise(self, d):
        sn = self.sensor_noise
        if sn.ray > 0:
            d = d + sn.ray * torch.randn(d.shape, generator=self.noise_rng, device=self.device)
        if sn.ray_dropout > 0:
            drop = torch.rand(d.shape, generator=self.noise_rng, device=self.device) < sn.ray_dropout
            d = torch.where(drop, torch.full_like(d, self.task.cfg.ray_max), d)
        return d.clamp(0.0, self.task.cfg.ray_max)

    def _observe(self, state, goal, map_id, t, idx=None):
        """Observations of env slots `idx` (all if None); state etc. are already those rows."""
        ctx = None if self.bodies is None else self.body_context(idx)
        scale = self._task_body(idx)[1]
        if self.sensor_noise is None:
            return self.task.obs(state, goal, map_id, t, context=ctx, scale=scale)
        return self.task.obs(state, goal, map_id, t, sensed_state=self._noisy_state(state), ray_noise=self._ray_noise,
                             context=ctx, scale=scale)

    def _command(self, action):
        """The action the motors receive in each substep (action latency)."""
        if self.act_buf is None:
            return action
        self.act_buf = torch.cat([action[None], self.act_buf[:-1]])
        return self.act_buf[self._lag]

    def _advance_wind(self):
        if self.wind is None:
            return None
        air = self.wind_mean + self.gust  # held over the period
        e = torch.exp(-self.control_dt / self.wind.gust_tau)[:, None] if self.scaled_rate else \
            math.exp(-self.dt / self.wind.gust_tau)
        n = torch.randn(self.n, 3, generator=self.noise_rng, device=self.device)
        self.gust = self.gust * e + self.gust_std * (torch.sqrt(1 - e * e) if torch.is_tensor(e) else math.sqrt(1 - e * e)) * n
        return air

    # ------------------------------------------------------------------
    @torch.no_grad()
    def reset(self, map_ids=None):
        """Reset all envs. Passing map_ids pins each env to a map for every episode."""
        self.fixed_map_ids = None if map_ids is None else torch.as_tensor(map_ids, device=self.device).long()
        self._reset_idx(torch.arange(self.n, device=self.device))
        self.obs = self._observe(self.state, self.goal, self.map_id, self.steps)
        return self.obs

    @torch.no_grad()
    def step(self, action):
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device).clamp(-1, 1)
        state = self.state
        obs_before = self.obs
        map_id = self.map_id.clone()
        goal = self.goal.clone()
        t = self.steps.clone()  # episode step of `state`

        radius, scale = self._task_body()
        limit = self.step_limit  # of the drones flying this step (bodies change at reset)
        context = None if self.bodies is None else self.body_context()
        if self.embodiment is None:
            self.x = self.quad.step(self.x, self._command(action), self.scale, self._advance_wind())
        else:
            dt = self.control_dt if self.scaled_rate else None  # this step's drones (bodies change at reset)
            self.x = self.emb_quad.step(self.x, self._command(action), self.bodies, self._advance_wind(), dt=dt)
        next_state = sim_to_state(self.x)
        self.steps += 1

        reward, terminated, info = self.task.outcome(state, action, next_state, goal, map_id, t, radius=radius,
                                                     scale=scale)
        truncated = (self.steps >= limit) & ~terminated
        done = terminated | truncated
        next_obs = self.task.obs(next_state, goal, map_id, t + 1, context=context, scale=scale) if self.sensor_noise is None else \
            self.task.obs(next_state, goal, map_id, t + 1, sensed_state=self._noisy_state(next_state),
                          ray_noise=self._ray_noise, context=context, scale=scale)

        self.ep_return += reward
        self.ep_min_clearance = torch.minimum(self.ep_min_clearance, info["clearance"])

        episode = None
        done_idx = done.nonzero(as_tuple=True)[0]
        if done_idx.numel():
            episode = {
                "return": self.ep_return[done_idx].clone(),
                "length": self.steps[done_idx].clone(),
                "success": info["success"][done_idx],
                "collision": info["collision"][done_idx],
                "oob": info["oob"][done_idx],
                "timeout": truncated[done_idx],
                "min_clearance": self.ep_min_clearance[done_idx].clone(),
                "map_id": map_id[done_idx],
            }
            self._reset_idx(done_idx)

        obs = next_obs.clone()
        if done_idx.numel():
            obs[done_idx] = self._observe(self.state[done_idx], self.goal[done_idx], self.map_id[done_idx],
                                          self.steps[done_idx], idx=done_idx)
        self.obs = obs

        return {
            "obs": obs,
            "obs_before": obs_before,
            "next_obs": next_obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "state": state,
            "action": action,
            "next_state": next_state,
            "map_id": map_id,
            "goal": goal,
            "t": t,
            "info": info,
            "episode": episode,
            # Cross-embodiment (None otherwise): the drone that made this transition, for
            # model rollouts, which must call task.obs / task.outcome with the same values.
            "radius": radius,
            "scale": scale,
            "body_context": context,
        }