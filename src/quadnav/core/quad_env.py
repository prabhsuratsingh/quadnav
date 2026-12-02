"""
Vectorized quadrotor navigation environment. Everything stays on one device.

step() returns both the terminal observation of finished episodes
(`next_obs`) and the observation after auto-reset (`obs`). It also returns the
raw 15-D states, map ids, goals and episode steps `t` that the MBPO buffers store
(obstacles may move, so geometry depends on t).

episode_schedule=True makes the episodes independent of how the agent behaves:
env slot i's j-th episode draws its map and start noise from a counter-based hash
of (seed, i, j). Two algorithms with the same seed and num_envs then see exactly
the same sequence of maps and starts in every slot.
"""

import torch

from quadnav.core.quadrotor import ACTION_DIM, QuadParams, Quadrotor, sim_to_state
from quadnav.core.task import Task, TaskConfig

_MASK32 = 0xFFFFFFFF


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

        self.quad = Quadrotor(quad_params, self.device)
        self.task = Task(map_bank, task_cfg)
        self.obs_dim = self.task.obs_dim
        self.action_dim = ACTION_DIM
        self.dt = quad_params.dt
        if compile:
            # Fuses the many small kernels; needs triton (Linux GPUs, e.g. vast.ai).
            self.quad.step = torch.compile(self.quad.step, dynamic=True)
            self.task.obs = torch.compile(self.task.obs, dynamic=True)
            self.task.outcome = torch.compile(self.task.outcome, dynamic=True)

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(seed)

        self.x = self.quad.hover_state(num_envs)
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

    def _reset_idx(self, idx):
        k = idx.numel()
        if k == 0:
            return
        if self.episode_schedule:
            keys = (torch.full_like(idx, self.seed), idx, self.episode_count[idx])
            u = torch.stack([hash_uniform(*keys, torch.full_like(idx, j)) for j in range(5)], -1).float()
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
        self.x[idx] = self.quad.hover_state(k, start, yaw)
        self.map_id[idx] = maps
        self.goal[idx] = self.maps.goals[maps]
        self.steps[idx] = 0
        self.ep_return[idx] = 0.0
        self.ep_min_clearance[idx] = float("inf")

    @property
    def state(self):
        return sim_to_state(self.x)

    @torch.no_grad()
    def reset(self, map_ids=None):
        """Reset all envs. Passing map_ids pins each env to a map for every episode."""
        self.fixed_map_ids = None if map_ids is None else torch.as_tensor(map_ids, device=self.device).long()
        self._reset_idx(torch.arange(self.n, device=self.device))
        self.obs = self.task.obs(self.state, self.goal, self.map_id, self.steps)
        return self.obs

    @torch.no_grad()
    def step(self, action):
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device).clamp(-1, 1)
        state = self.state
        obs_before = self.obs
        map_id = self.map_id.clone()
        goal = self.goal.clone()
        t = self.steps.clone()  # episode step of `state`

        self.x = self.quad.step(self.x, action)
        next_state = sim_to_state(self.x)
        self.steps += 1

        reward, terminated, info = self.task.outcome(state, action, next_state, goal, map_id, t)
        truncated = (self.steps >= self.max_steps) & ~terminated
        done = terminated | truncated
        next_obs = self.task.obs(next_state, goal, map_id, t + 1)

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
            obs[done_idx] = self.task.obs(self.state[done_idx], self.goal[done_idx], self.map_id[done_idx],
                                          self.steps[done_idx])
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
        }
