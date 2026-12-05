"""
Observation, reward and termination as pure batched functions of
(state, action, next_state, goal, map_id).

The real environment and MBPO's model rollouts both call these. That is the
core of the hybrid design: the learned model only ever predicts the 15-D drone
state, and everything that depends on geometry is computed exactly.
"""

from dataclasses import dataclass

import torch

from quadnav.core import geometry as geo
from quadnav.core.quadrotor import state_rot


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
        self.obs_dim = 16 + cfg.num_rays * (2 if cfg.range_rate_obs else 1)
        (x_lo, x_hi), (y_lo, y_hi) = map_bank.xy_bounds
        m = cfg.xy_margin
        self.xy_lo = torch.tensor([x_lo - m, y_lo - m], device=self.device)
        self.xy_hi = torch.tensor([x_hi + m, y_hi + m], device=self.device)

    def _near(self, pos, map_id, t=None):
        return geo.nearest_obstacles(pos, self.maps.obstacles_at(map_id, t), self.cfg.near_obstacles)

    def clearance(self, pos, map_id, t=None):
        """Distance from the drone's surface to the nearest obstacle, floor or ceiling."""
        d = geo.sdf(pos[:, None, :], self._near(pos, map_id, t), self.maps.z_range)[:, 0]
        return d - self.cfg.drone_radius

    def rays(self, pos, map_id, t=None):
        c = self.cfg
        return geo.raycast(pos, self.ray_dirs, self._near(pos, map_id, t), c.ray_max, self.maps.z_range)

    def obs(self, state, goal, map_id, t=None, sensed_state=None, ray_noise=None):
        """
        Observations [B, obs_dim]. Rays are cast from the true `state`. With sensor noise,
        `sensed_state` (the state as sensed) gives the goal, velocity, attitude and rate
        features, and `ray_noise` maps true ray ranges to sensed ones.
        """
        c = self.cfg
        pos = state[:, 0:3]
        s = state if sensed_state is None else sensed_state
        noisy = (lambda d: d) if ray_noise is None else ray_noise
        rel = goal - s[:, 0:3]
        dist = torch.linalg.vector_norm(rel, dim=-1, keepdim=True)
        goal_feat = torch.cat([rel / dist.clamp(min=1e-6), (dist / c.goal_dist_scale).clamp(max=2.0)], dim=-1)
        vel = s[:, 3:6] / c.vel_scale
        rot6d = s[:, 6:12]
        rate = s[:, 12:15] / c.rate_scale
        if not c.range_rate_obs:
            rays = 1.0 - noisy(self.rays(pos, map_id, t)) / c.ray_max  # 0 = free, 1 = touching
            return torch.cat([goal_feat, vel, rot6d, rate, rays], dim=-1)
        # Rays from the same position at t and t - 1: the difference is due to obstacle motion only.
        t = torch.as_tensor(t, device=self.device).float().expand(pos.shape[0])
        d_now, d_prev = self.rays(torch.cat([pos, pos]), torch.cat([map_id, map_id]), torch.cat([t, t - 1])).chunk(2)
        d_now, d_prev = noisy(d_now), noisy(d_prev)
        closing = ((d_prev - d_now) / (self.maps.dt * c.range_rate_scale)).clamp(-2.0, 2.0)
        return torch.cat([goal_feat, vel, rot6d, rate, 1.0 - d_now / c.ray_max, closing], dim=-1)

    def outcome(self, state, action, next_state, goal, map_id, t=None, freeze_time=False):
        """
        state at step t -> next_state at t + 1 (freeze_time: obstacles stay posed at t).
        Returns (reward [B], terminated [B] bool, info dict of [B] tensors).
        """
        c = self.cfg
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
        clear_both = self.clearance(torch.cat([mid, next_pos]), torch.cat([map_id, map_id]), t_both)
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
            "clearance": clearance,
            "goal_dist": d_next,
        }
        return reward, terminated, info
