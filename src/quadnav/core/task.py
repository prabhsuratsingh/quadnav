"""
Observation, reward and termination as pure batched functions of
(state, action, next_state, goal, map_id).

The real environment and MBPO's model rollouts both call these. That is the
core of the hybrid design: the learned model only ever predicts the 15-D drone
state, and everything that depends on geometry is computed exactly.

Observation modes (TaskConfig.obs_mode). Every observation is a flat vector that
starts with the same 16 proprioceptive features (goal direction and distance,
velocity, rot6d attitude, body rates); `Task.obs_layout` names the slices.

    "rays"       (default) num_rays ranges on a fixed world-frame Fibonacci sphere.
    "depth"      a low-resolution pinhole depth image from a forward-looking camera
                 fixed to the body, row-major [H, W], top row first.
    "state+map"  privileged: arena bounds and the nearest obstacles' geometry and
                 velocity, for the privileged track and oracle planners.

With range_rate_obs (moving obstacles), "rays" and "depth" append the per-ray (or
per-pixel) closing speed caused by obstacle motion; "state+map" has the obstacle
velocities instead.

Cross-embodiment (TaskConfig.context_dim > 0): every observation ends with a
context_dim block describing the drone (quadnav.core.embodiment.Bodies), passed to
obs() as `context`. Each env may fly a different drone, so clearance(), obs() and
outcome() take an optional per-env collision `radius` [B]; None means drone_radius.

Body scaling (TaskConfig.body_scaling = "froude"): each env's task is scaled to its drone,
so a Crazyflie and a 2 kg quad face geometrically similar problems. The maps stay in
canonical units, designed for a drone of radius drone_radius. A drone of radius r has
scale s = r / drone_radius, and its world is the canonical one scaled by s: lengths
(obstacles, arena, start, goal, goal radius, sensor range) by s, and speeds and times by
sqrt(s). That is Froude scaling: gravity and the drones' accelerations, (T/W - 1) g, do
not shrink with size, so stopping distances stay the same in body lengths only if v ~
sqrt(s). obs() and outcome() take the per-env `scale` [B] and the metric state, map it to
the canonical frame (p / s, v / sqrt(s), body rates * sqrt(s), obstacles posed at time
t / sqrt(s)) and run the canonical computation: observations, collisions and rewards are
body-relative, and info["clearance"] and info["goal_dist"] are reported in metres.

Policy rate (TaskConfig.policy_rate, with body scaling): "fixed" runs every drone's policy
at the same control period dt, so a drone of scale s makes one decision per dt / sqrt(s) of
canonical time. "scaled" runs it at dt * sqrt(s) instead (VecQuadEnv.control_dt): every
env step is then exactly dt of canonical time for every drone, so the task functions map
lengths, speeds and rates but not time, and every drone gets the same decisions per body
length, the same episode length in steps and the same meaning of the discount factor.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from quadnav.core import geometry as geo
from quadnav.core.quadrotor import state_rot

OBS_MODES = ("rays", "depth", "state+map")
BODY_SCALINGS = ("none", "froude")
POLICY_RATES = ("fixed", "scaled")
PROPRIO_DIM = 16
ARENA_FEATURES = 6  # distance to floor, ceiling, and the four walls
MAP_FEATURES = 21  # per obstacle: rel. center 3, half extents 3, rot6d 6, shape one-hot 5, active 1, velocity 3
RAY_CHUNK = 128  # directions per raycast call (bounds memory for depth images)


@dataclass
class TaskConfig:
    num_rays: int = 64
    ray_max: float = 5.0
    near_obstacles: int = 24  # obstacles considered per drone for rays / clearance

    drone_radius: float = 0.2
    goal_radius: float = 1.0
    xy_margin: float = 0.5  # leaving the arena by more than this ends the episode

    # Reward weights.
    w_progress: float = 5.0
    w_proximity: float = 0.5
    proximity_sigma: float = 0.3
    w_action: float = 0.01
    w_success: float = 30.0
    w_crash: float = 20.0
    w_time: float = 0.0
    max_speed: float = 4.0  # soft limit, penalised quadratically above it
    w_speed: float = 0.5

    # Observation scales.
    goal_dist_scale: float = 10.0
    vel_scale: float = 3.0
    rate_scale: float = 5.0

    # Moving obstacles: append per-ray range rates (how fast each ray's hit distance
    # shrinks because obstacles move), so memoryless policies can perceive motion.
    range_rate_obs: bool = False
    range_rate_scale: float = 2.0  # m/s mapped to 1

    # Observation mode and its sensors.
    obs_mode: str = "rays"
    depth_res: tuple = (32, 24)  # width, height in pixels
    depth_hfov: float = 90.0  # horizontal field of view [deg]
    depth_pitch: float = 10.0  # camera tilted up from the body x axis [deg] (scripts/review_camera.py)
    depth_max: float = 5.0  # [m]; farther (or nothing) reads as depth_max
    map_obstacles: int = 16  # nearest obstacles in a "state+map" observation
    map_scale: float = 5.0  # metres mapped to 1 in "state+map" positions

    # Cross-embodiment: size of the drone-description block at the end of every observation.
    context_dim: int = 0
    # Scale each env's task to its drone ("froude"), or fly every drone in the same metric world ("none").
    body_scaling: str = "none"
    # With body scaling: one control period for every drone ("fixed"), or dt * sqrt(s) per drone ("scaled").
    policy_rate: str = "fixed"

    def __post_init__(self):
        if self.obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {self.obs_mode!r}")
        if self.body_scaling not in BODY_SCALINGS:
            raise ValueError(f"body_scaling must be one of {BODY_SCALINGS}, got {self.body_scaling!r}")
        if self.policy_rate not in POLICY_RATES:
            raise ValueError(f"policy_rate must be one of {POLICY_RATES}, got {self.policy_rate!r}")
        if self.policy_rate == "scaled" and self.body_scaling == "none":
            raise ValueError("policy_rate='scaled' scales the control period with the body: it needs body_scaling")


def to_canonical(state, scale):
    """Metric model states [B, 15] -> the canonical frame of drones with scale s [B]:
    positions / s, velocities / sqrt(s), attitude unchanged, body rates * sqrt(s)."""
    s = scale[:, None]
    r = s.sqrt()
    return torch.cat([state[:, 0:3] / s, state[:, 3:6] / r, state[:, 6:12], state[:, 12:15] * r], dim=-1)


def camera_dirs(cfg: TaskConfig, device="cpu"):
    """
    Unit ray directions [H * W, 3] of the depth camera in the body frame (x forward,
    y left, z up), row-major from the top-left pixel, and each ray's cosine to the
    optical axis [H * W].
    """
    w, h = cfg.depth_res
    tx = math.tan(math.radians(cfg.depth_hfov) / 2)
    ty = tx * h / w
    u = (2 * (torch.arange(w, dtype=torch.float32) + 0.5) / w - 1) * tx  # right is +u
    v = (2 * (torch.arange(h, dtype=torch.float32) + 0.5) / h - 1) * ty  # down is +v
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    d = torch.stack([torch.ones_like(uu), -uu, -vv], -1).reshape(-1, 3)
    d = d / torch.linalg.vector_norm(d, dim=-1, keepdim=True)
    cos = d[:, 0].clone()  # before the camera tilt, the optical axis is x
    p = math.radians(cfg.depth_pitch)  # tilt up: rotate about body y by -pitch
    rot = torch.tensor([[math.cos(p), 0.0, -math.sin(p)], [0.0, 1.0, 0.0], [math.sin(p), 0.0, math.cos(p)]])
    return (d @ rot.T).to(device), cos.to(device)


class Task:
    """
    Every geometry query takes the episode step `t` [B] of the state it is about,
    because obstacles may move (MapBank.obstacles_at). For static maps t may be None.
    """

    def __init__(self, map_bank, cfg: TaskConfig = TaskConfig()):
        self.maps = map_bank
        self.cfg = cfg
        self.device = map_bank.device
        self.ray_dirs = geo.fibonacci_dirs(cfg.num_rays, device=self.device)
        if cfg.obs_mode == "depth":
            self.cam_dirs, self.cam_cos = camera_dirs(cfg, self.device)
        (x_lo, x_hi), (y_lo, y_hi) = map_bank.xy_bounds
        m = cfg.xy_margin
        self.xy_lo = torch.tensor([x_lo - m, y_lo - m], device=self.device)
        self.xy_hi = torch.tensor([x_hi + m, y_hi + m], device=self.device)
        self.obs_layout = self._layout()
        self.obs_dim = max(s.stop for s in self.obs_layout.values())

    def _tscale(self, scale):
        """Canonical time per env step, in units of dt [B]: 1 / sqrt(s) at a fixed policy rate,
        None (exactly 1) when the policy rate scales with the body."""
        return None if self.cfg.policy_rate == "scaled" else scale.rsqrt()

    def _layout(self):
        c = self.cfg
        layout = {"proprio": slice(0, PROPRIO_DIM)}
        if c.obs_mode == "state+map":
            layout["arena"] = slice(PROPRIO_DIM, PROPRIO_DIM + ARENA_FEATURES)
            layout["map"] = slice(layout["arena"].stop, layout["arena"].stop + c.map_obstacles * MAP_FEATURES)
        else:
            n = c.num_rays if c.obs_mode == "rays" else c.depth_res[0] * c.depth_res[1]
            layout[c.obs_mode] = slice(PROPRIO_DIM, PROPRIO_DIM + n)
            if c.range_rate_obs:
                layout["closing"] = slice(PROPRIO_DIM + n, PROPRIO_DIM + 2 * n)
        if c.context_dim > 0:
            end = max(v.stop for v in layout.values())
            layout["context"] = slice(end, end + c.context_dim)
        return layout

    @property
    def depth_shape(self):
        """(H, W) of the depth image (obs[:, obs_layout["depth"]].view(-1, H, W))."""
        return self.cfg.depth_res[1], self.cfg.depth_res[0]

    def _near(self, pos, map_id, t=None):
        return geo.nearest_obstacles(pos, self.maps.obstacles_at(map_id, t), self.cfg.near_obstacles)

    def clearance(self, pos, map_id, t=None, radius=None):
        """Distance from the drone's surface to the nearest obstacle, floor or ceiling. radius: [B] or None."""
        d = geo.sdf(pos[:, None, :], self._near(pos, map_id, t), self.maps.z_range)[:, 0]
        return d - (self.cfg.drone_radius if radius is None else radius)

    def rays(self, pos, map_id, t=None, dirs=None, max_dist=None):
        """Ray ranges [B, K]: the world-frame sphere by default, or dirs [K, 3] / [B, K, 3]."""
        c = self.cfg
        dirs = self.ray_dirs if dirs is None else dirs
        max_dist = c.ray_max if max_dist is None else max_dist
        near = self._near(pos, map_id, t)
        k = dirs.shape[-2]
        if k <= RAY_CHUNK:
            return geo.raycast(pos, dirs, near, max_dist, self.maps.z_range)
        return torch.cat([geo.raycast(pos, dirs[..., i:i + RAY_CHUNK, :], near, max_dist, self.maps.z_range)
                          for i in range(0, k, RAY_CHUNK)], dim=-1)

    def depth(self, state, map_id, t=None):
        """Depth image [B, H * W]: distance along the optical axis, capped at depth_max."""
        c = self.cfg
        dirs = torch.einsum("bij,kj->bki", state_rot(state), self.cam_dirs)  # body -> world
        reach = c.depth_max / float(self.cam_cos.min())  # the slant range that reaches depth_max at the edge
        return (self.rays(state[:, 0:3], map_id, t, dirs, reach) * self.cam_cos).clamp(max=c.depth_max)

    def map_features(self, state, map_id, t=None, tscale=None):
        """[B, ARENA_FEATURES + map_obstacles * MAP_FEATURES], see the module docstring.
        tscale [B]: canonical time per env step (body scaling), None for 1."""
        c = self.cfg
        pos = state[:, 0:3]
        (x_lo, x_hi), (y_lo, y_hi) = self.maps.xy_bounds
        z_lo, z_hi = self.maps.z_range
        x, y, z = pos.unbind(-1)
        arena = torch.stack([z - z_lo, z_hi - z, x - x_lo, x_hi - x, y - y_lo, y_hi - y], -1) / c.map_scale

        obs = self.maps.obstacles_at(map_id, t)
        idx = geo.nearest_indices(pos, obs, c.map_obstacles)
        near = geo.gather_obstacles(obs, idx)
        rot = near[..., geo.I_ROT].reshape(*near.shape[:-1], 3, 3)
        vel = torch.zeros_like(near[..., geo.I_CENTER])
        if self.maps.dynamic and t is not None:
            t = torch.as_tensor(t, device=self.device).float().expand(pos.shape[0])
            step = 1.0 if tscale is None else tscale
            prev = geo.gather_obstacles(self.maps.obstacles_at(map_id, t - step), idx)
            dt = self.maps.dt * (1.0 if tscale is None else tscale[:, None, None])
            vel = (near[..., geo.I_CENTER] - prev[..., geo.I_CENTER]) / (dt * c.range_rate_scale)
        active = near[..., geo.I_ACTIVE:geo.I_ACTIVE + 1]
        feats = torch.cat([
            (near[..., geo.I_CENTER] - pos[:, None, :]) / c.map_scale,
            near[..., geo.I_HALF],
            rot[..., :, 0], rot[..., :, 1],
            F.one_hot(near[..., geo.I_TYPE].long(), len(geo.SHAPE_NAMES)).float(),
            active,
            vel,
        ], dim=-1) * active  # inactive (padding) obstacles are all zeros
        pad = c.map_obstacles - feats.shape[1]
        if pad > 0:
            feats = torch.cat([feats, feats.new_zeros(feats.shape[0], pad, MAP_FEATURES)], dim=1)
        return torch.cat([arena, feats.flatten(1)], dim=-1)

    def obs(self, state, goal, map_id, t=None, sensed_state=None, ray_noise=None, context=None, scale=None):
        """
        Observations [B, obs_dim]. Sensors look from the true `state`. With sensor noise,
        `sensed_state` (the state as sensed) gives the proprioceptive features, and
        `ray_noise` maps true ranges (rays or depth pixels) to sensed ones. With
        cfg.context_dim > 0, `context` [B, context_dim] describes each env's drone.
        scale [B]: body scaling (see the module docstring); state and goal are metric.
        """
        c = self.cfg
        tscale = None
        if scale is not None:
            state, goal = to_canonical(state, scale), goal / scale[:, None]
            sensed_state = None if sensed_state is None else to_canonical(sensed_state, scale)
            tscale = self._tscale(scale)
            if t is not None and tscale is not None:
                t = torch.as_tensor(t, device=self.device).float().expand(state.shape[0]) * tscale
        o = self._obs(state, goal, map_id, t, sensed_state, ray_noise, tscale)
        if c.context_dim > 0:
            if context is None or context.shape[-1] != c.context_dim:
                raise ValueError(f"this task needs context [B, {c.context_dim}]")
            return torch.cat([o, context], dim=-1)
        return o

    def _obs(self, state, goal, map_id, t, sensed_state, ray_noise, tscale=None):
        c = self.cfg
        pos = state[:, 0:3]
        s = state if sensed_state is None else sensed_state
        noisy = (lambda d: d) if ray_noise is None else ray_noise
        rel = goal - s[:, 0:3]
        dist = torch.linalg.vector_norm(rel, dim=-1, keepdim=True)
        goal_feat = torch.cat([rel / dist.clamp(min=1e-6), (dist / c.goal_dist_scale).clamp(max=2.0)], dim=-1)
        proprio = torch.cat([goal_feat, s[:, 3:6] / c.vel_scale, s[:, 6:12], s[:, 12:15] / c.rate_scale], dim=-1)

        if c.obs_mode == "state+map":
            return torch.cat([proprio, self.map_features(state, map_id, t, tscale)], dim=-1)
        if c.obs_mode == "rays":
            sense, max_range = (lambda st, m, tt: self.rays(st[:, 0:3], m, tt)), c.ray_max
        else:
            sense, max_range = self.depth, c.depth_max
        if not c.range_rate_obs:
            return torch.cat([proprio, 1.0 - noisy(sense(state, map_id, t)) / max_range], dim=-1)  # 0 free, 1 touching
        # The same pose at t and t - 1: the difference is due to obstacle motion only.
        t = torch.as_tensor(t, device=self.device).float().expand(pos.shape[0])
        step = 1.0 if tscale is None else tscale  # one env step, in canonical time
        d_now, d_prev = sense(torch.cat([state, state]), torch.cat([map_id, map_id]), torch.cat([t, t - step])).chunk(2)
        d_now, d_prev = noisy(d_now), noisy(d_prev)
        dt = self.maps.dt * (1.0 if tscale is None else tscale[:, None])
        closing = ((d_prev - d_now) / (dt * c.range_rate_scale)).clamp(-2.0, 2.0)
        return torch.cat([proprio, 1.0 - d_now / max_range, closing], dim=-1)

    def outcome(self, state, action, next_state, goal, map_id, t=None, freeze_time=False, radius=None, scale=None):
        """
        state at step t -> next_state at t + 1 (freeze_time: obstacles stay posed at t).
        radius: per-env collision radius [B], or None for cfg.drone_radius.
        scale: per-env body scale [B] (see the module docstring), instead of radius; the
        collision radius is then drone_radius in the canonical frame.
        Returns (reward [B], terminated [B] bool, info dict of [B] tensors).
        """
        c = self.cfg
        tscale = None
        if scale is not None:
            if radius is not None:
                raise ValueError("pass either radius or scale: with body scaling the radius is drone_radius * scale")
            state, next_state = to_canonical(state, scale), to_canonical(next_state, scale)
            goal, tscale = goal / scale[:, None], self._tscale(scale)
        pos, next_pos = state[:, 0:3], next_state[:, 0:3]

        # The drone moves up to ~0.5 m per control step, so check the segment and
        # not just its end: clearance at the midpoint and the end, and the
        # segment's closest approach to the goal. Moving obstacles are posed at
        # the matching times, so an obstacle hitting a hovering drone is a collision.
        mid = 0.5 * (pos + next_pos)
        t_both = None
        if t is not None:
            t = torch.as_tensor(t, device=self.device).float().expand(pos.shape[0])
            t_both = torch.cat([t, t]) if freeze_time else torch.cat([t + 0.5, t + 1])
            if tscale is not None:
                t_both = t_both * torch.cat([tscale, tscale])
        r_both = None if radius is None else torch.cat([radius, radius])
        clear_both = self.clearance(torch.cat([mid, next_pos]), torch.cat([map_id, map_id]), t_both, r_both)
        clearance = torch.minimum(*clear_both.chunk(2))
        collision = clearance < 0.0
        xy = next_pos[:, :2]
        oob = ((xy < self.xy_lo) | (xy > self.xy_hi)).any(-1) | ~torch.isfinite(next_state).all(-1)
        # Upside down counts as a crash.
        flipped = state_rot(next_state)[:, 2, 2] < 0.0
        crash = collision | oob | flipped

        d_prev = torch.linalg.vector_norm(goal - pos, dim=-1)
        d_next = torch.linalg.vector_norm(goal - next_pos, dim=-1)
        seg = next_pos - pos
        u = (((goal - pos) * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)).clamp(0.0, 1.0)
        d_closest = torch.linalg.vector_norm(goal - (pos + u[:, None] * seg), dim=-1)
        success = (d_closest < c.goal_radius) & ~crash

        reward = (
            c.w_progress * (d_prev - d_next)
            - c.w_proximity * torch.exp(-clearance.clamp(min=0.0) / c.proximity_sigma)
            - c.w_action * (action[:, 1:] ** 2).sum(-1)
            - c.w_speed * (torch.linalg.vector_norm(next_state[:, 3:6], dim=-1) - c.max_speed).clamp(min=0.0) ** 2
            - c.w_time
            + c.w_success * success.float()
            - c.w_crash * crash.float()
        )
        terminated = crash | success
        info = {
            "collision": collision,
            "oob": oob | flipped,
            "success": success,
            "clearance": clearance if scale is None else clearance * scale,  # metres
            "goal_dist": d_next if scale is None else d_next * scale,
        }
        return reward, terminated, info