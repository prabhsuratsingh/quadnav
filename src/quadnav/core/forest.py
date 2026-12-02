"""
Procedural obstacle fields ("forests") and a GPU map bank.

A map is a padded obstacle tensor plus a start and a goal. Buffers store only a
`map_id`, and the geometry is looked up from the MapBank when computing
observations, rewards and terminations, for real and model transitions alike.

Maps may also carry analytic obstacle motion (motion.py). Then the geometry
depends on the episode step t: use MapBank.obstacles_at(map_id, t).
"""

import dataclasses
import hashlib
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from quadnav.core import geometry as geo
from quadnav.core.motion import MOTION_KEYS, MotionConfig, pose_at, sample_motion, stack_motion, swept_extent


@dataclass
class ForestConfig:
    x_range: tuple = (0.0, 20.0)
    y_range: tuple = (-5.0, 5.0)
    z_range: tuple = (0.0, 4.0)

    start_x: float = 1.0
    goal_x: float = 19.0
    endpoint_z: tuple = (1.0, 3.0)
    endpoint_y_margin: float = 1.0

    # Probability of each shape. Missing shapes have probability 0.
    shape_mix: dict = field(default_factory=lambda: {"cylinder": 1.0})
    density: float = 0.12  # obstacles per m^2 of floor
    min_gap: float = 0.6  # minimum free xy gap between obstacle footprints
    clear_radius: float = 1.2  # free radius (xy) around start and goal
    max_obstacles: int = 48

    cylinder_radius: tuple = (0.2, 0.5)
    box_half_xy: tuple = (0.25, 0.7)
    box_half_x: tuple = None  # override box_half_xy per axis, e.g. thin rotating "walls"
    box_half_y: tuple = None
    box_height_frac: tuple = (0.4, 1.0)
    sphere_radius: tuple = (0.4, 1.0)
    ellipsoid_radius_xy: tuple = (0.3, 0.8)
    ellipsoid_radius_z: tuple = (0.5, 1.5)
    ellipsoid_max_tilt: float = math.radians(30)
    capsule_radius: tuple = (0.15, 0.35)
    capsule_half_length: tuple = (0.6, 1.6)

    # Feasibility check.
    drone_radius: float = 0.2
    voxel: float = 0.2


class ForestGenerator:
    def __init__(self, cfg: ForestConfig, motion: MotionConfig = None):
        self.cfg = cfg
        self.motion = motion if motion is not None and motion.dynamic else None
        names = list(cfg.shape_mix.keys())
        probs = np.array([cfg.shape_mix[n] for n in names], dtype=np.float64)
        if probs.sum() <= 0:
            raise ValueError("shape_mix must have positive mass")
        self.shape_ids = np.array([geo.SHAPE_IDS[n] for n in names])
        self.shape_probs = probs / probs.sum()

    # ------------------------------------------------------------------
    def _sample_obstacle(self, rng, shape, xy):
        c = self.cfg
        z_lo, z_hi = c.z_range
        height = z_hi - z_lo
        u = rng.uniform
        yaw = u(0, 2 * math.pi)

        if shape == geo.CYLINDER:
            r = u(*c.cylinder_radius)
            return geo.make_obstacle(shape, [*xy, z_lo + height / 2], [r, r, height / 2])

        if shape == geo.BOX:
            h = u(*c.box_height_frac) * height
            return geo.make_obstacle(
                shape,
                [*xy, z_lo + h / 2],
                [u(*(c.box_half_x or c.box_half_xy)), u(*(c.box_half_y or c.box_half_xy)), h / 2],
                geo.rot_from_euler(0, 0, yaw),
            )

        if shape == geo.SPHERE:
            r = u(*c.sphere_radius)
            return geo.make_obstacle(shape, [*xy, u(z_lo + r, max(z_lo + r, z_hi - r))], [r, r, r])

        if shape == geo.ELLIPSOID:
            rx, ry = u(*c.ellipsoid_radius_xy), u(*c.ellipsoid_radius_xy)
            rz = u(*c.ellipsoid_radius_z)
            rot = geo.rot_from_euler(
                u(-c.ellipsoid_max_tilt, c.ellipsoid_max_tilt),
                u(-c.ellipsoid_max_tilt, c.ellipsoid_max_tilt),
                yaw,
            )
            return geo.make_obstacle(shape, [*xy, u(z_lo + 0.5 * rz, z_hi - 0.5 * rz)], [rx, ry, rz], rot)

        if shape == geo.CAPSULE:
            r = u(*c.capsule_radius)
            hl = u(*c.capsule_half_length)
            rot = geo.rot_from_euler(u(0, math.pi / 2), 0, yaw)
            return geo.make_obstacle(shape, [*xy, u(z_lo + 0.5, z_hi - 0.5)], [r, r, hl], rot)

        raise ValueError(shape)

    def _endpoints(self, rng):
        c = self.cfg
        y_lo, y_hi = c.y_range[0] + c.endpoint_y_margin, c.y_range[1] - c.endpoint_y_margin
        start = np.array([c.start_x, rng.uniform(y_lo, y_hi), rng.uniform(*c.endpoint_z)])
        goal = np.array([c.goal_x, rng.uniform(y_lo, y_hi), rng.uniform(*c.endpoint_z)])
        return start.astype(np.float32), goal.astype(np.float32)

    def generate(self, seed):
        """One map: (obstacles [max_obstacles, D], start [3], goal [3])."""
        return self.generate_with_motion(seed)[:3]

    def generate_with_motion(self, seed):
        """(obstacles, start, goal, motion) where motion is a dict of [max_obstacles, ...] arrays, or None if static."""
        c = self.cfg
        rng = np.random.default_rng(seed)
        start, goal = self._endpoints(rng)

        x_lo, x_hi = c.x_range[0] + 0.5, c.x_range[1] - 0.5
        y_lo, y_hi = c.y_range
        area = (x_hi - x_lo) * (y_hi - y_lo)
        target = min(c.max_obstacles, int(rng.poisson(c.density * area)))

        rows, motions, centers, extents = [], [], [], []
        for _ in range(target):
            # Pick the shape first and retry its placement, so large shapes that
            # are harder to fit are not under-represented in the mix.
            shape = int(rng.choice(self.shape_ids, p=self.shape_probs))
            for _ in range(40):
                xy = np.array([rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)])
                row = self._sample_obstacle(rng, shape, xy)
                ext = geo.horizontal_extent(row)
                m, swept = None, ext
                if self.motion is not None:  # keep the swept footprint out of the clear zones
                    m = sample_motion(self.motion, row, c.z_range, rng)
                    swept = swept_extent(row, m)
                    if self.motion.swept_spacing:
                        ext = swept

                if np.linalg.norm(xy - start[:2]) - swept < c.clear_radius:
                    continue
                if np.linalg.norm(xy - goal[:2]) - swept < c.clear_radius:
                    continue
                if centers:
                    gaps = np.linalg.norm(np.asarray(centers) - xy, axis=1) - np.asarray(extents) - ext
                    if gaps.min() < c.min_gap:
                        continue

                rows.append(row)
                motions.append(m)
                centers.append(xy)
                extents.append(ext)
                break

        motion = None if self.motion is None else stack_motion(motions, c.max_obstacles, self.motion.components)
        return geo.pad_obstacles(rows, c.max_obstacles), start, goal, motion

    # ------------------------------------------------------------------
    @torch.no_grad()
    def feasible(self, obstacles, start, goal, device="cpu"):
        """Is there a 26-connected path of voxels with clearance > drone_radius?"""
        c = self.cfg
        v = c.voxel
        xs = torch.arange(c.x_range[0] + v / 2, c.x_range[1], v, device=device)
        ys = torch.arange(c.y_range[0] + v / 2, c.y_range[1], v, device=device)
        zs = torch.arange(c.z_range[0] + v / 2, c.z_range[1], v, device=device)
        grid = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), dim=-1)  # [nx, ny, nz, 3]
        shape = grid.shape[:3]

        obs = torch.as_tensor(obstacles, device=device)[None]
        pts = grid.reshape(1, -1, 3)
        d = torch.cat(
            [geo.sdf(pts[:, i : i + 16384], obs, c.z_range) for i in range(0, pts.shape[1], 16384)], dim=1
        )
        free = (d > c.drone_radius).reshape(1, 1, *shape).float()

        def to_idx(p):
            p = torch.as_tensor(p, device=device)
            lo = torch.tensor([c.x_range[0], c.y_range[0], c.z_range[0]], device=device)
            i = ((p - lo) / v).long()
            return tuple(int(min(max(i[k], 0), shape[k] - 1)) for k in range(3))

        si, gi = to_idx(start), to_idx(goal)
        if free[0, 0][si] == 0 or free[0, 0][gi] == 0:
            return False

        reach = torch.zeros_like(free)
        reach[0, 0][si] = 1.0
        count = 1.0
        for _ in range(sum(shape) * 4):
            reach = F.max_pool3d(reach, 3, stride=1, padding=1) * free
            if reach[0, 0][gi] > 0:
                return True
            new_count = float(reach.sum())
            if new_count == count:
                return False
            count = new_count
        return False


class MapBank:
    """M maps stacked on a device. Index with map ids. `motion` (dict of [M, O, ...]) makes obstacles move."""

    def __init__(self, obstacles, starts, goals, z_range, xy_bounds, device="cpu", seeds=None, motion=None, dt=0.05):
        self.device = torch.device(device)
        self.obstacles = torch.as_tensor(np.asarray(obstacles), dtype=torch.float32, device=self.device)
        self.starts = torch.as_tensor(np.asarray(starts), dtype=torch.float32, device=self.device)
        self.goals = torch.as_tensor(np.asarray(goals), dtype=torch.float32, device=self.device)
        self.z_range = tuple(float(z) for z in z_range)
        self.xy_bounds = tuple(tuple(float(b) for b in r) for r in xy_bounds)
        self.seeds = None if seeds is None else np.asarray(seeds)
        self.motion = None if motion is None else {
            k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=self.device) for k, v in motion.items()
        }
        self.dt = float(dt)

    @property
    def dynamic(self):
        return self.motion is not None

    def __len__(self):
        return self.obstacles.shape[0]

    def obstacles_at(self, map_id, t=None):
        """Obstacle rows [B, O, D] of maps `map_id` [B] at episode step t [B] (any for static maps)."""
        obs = self.obstacles[map_id]
        if self.motion is None:
            return obs
        if t is None:
            raise ValueError("this map bank has moving obstacles: pass the episode step t")
        motion = {k: v[map_id] for k, v in self.motion.items()}
        t = torch.as_tensor(t, device=self.device).expand(map_id.shape[0])
        return pose_at(obs, motion, t * self.dt, self.z_range)

    def motion_of(self, map_id):
        """Motion parameters of one map as numpy arrays (for episode logs), or {} if static."""
        if self.motion is None:
            return {}
        return {f"motion_{k}": v[map_id].cpu().numpy() for k, v in self.motion.items()}

    @classmethod
    def generate(cls, cfg: ForestConfig, num_maps, seed=0, device="cpu", check_device=None, verbose=False,
                 motion: MotionConfig = None):
        gen = ForestGenerator(cfg, motion)
        check_device = check_device or device
        obstacles, starts, goals, seeds, motions = [], [], [], [], []
        s = seed * 1_000_003
        rejected = 0
        while len(obstacles) < num_maps:
            o, st, g, m = gen.generate_with_motion(s)
            pose0 = o
            if m is not None:  # feasibility of the pose at t = 0
                tm = {k: torch.as_tensor(v)[None] for k, v in m.items()}
                pose0 = pose_at(torch.as_tensor(o)[None], tm, torch.zeros(1), cfg.z_range)[0].numpy()
            if gen.feasible(pose0, st, g, device=check_device):
                obstacles.append(o)
                starts.append(st)
                goals.append(g)
                seeds.append(s)
                motions.append(m)
            else:
                rejected += 1
            s += 1
        if verbose:
            print(f"MapBank: {num_maps} maps, rejected {rejected} infeasible")
        stacked = None if gen.motion is None else {k: np.stack([m[k] for m in motions]) for k in MOTION_KEYS}
        dt = motion.dt if motion is not None else 0.05
        return cls(obstacles, starts, goals, cfg.z_range, (cfg.x_range, cfg.y_range), device, seeds, stacked, dt)

    def _motion_numpy(self):
        return None if self.motion is None else {k: v.cpu().numpy() for k, v in self.motion.items()}

    def to(self, device):
        return MapBank(
            self.obstacles.cpu().numpy(), self.starts.cpu().numpy(), self.goals.cpu().numpy(),
            self.z_range, self.xy_bounds, device, self.seeds, self._motion_numpy(), self.dt,
        )

    def save(self, path):
        motion = {f"motion_{k}": v for k, v in (self._motion_numpy() or {}).items()}
        np.savez_compressed(
            path,
            obstacles=self.obstacles.cpu().numpy(),
            starts=self.starts.cpu().numpy(),
            goals=self.goals.cpu().numpy(),
            z_range=np.array(self.z_range),
            xy_bounds=np.array(self.xy_bounds),
            seeds=np.array([] if self.seeds is None else self.seeds),
            dt=np.array(self.dt),
            **motion,
        )

    @classmethod
    def load(cls, path, device="cpu"):
        f = np.load(path)
        motion = {k: f[f"motion_{k}"] for k in MOTION_KEYS} if "motion_omega" in f.files else None
        dt = float(f["dt"]) if "dt" in f.files else 0.05
        return cls(f["obstacles"], f["starts"], f["goals"], f["z_range"], f["xy_bounds"], device, f["seeds"], motion, dt)

    def shape_counts(self):
        o = self.obstacles
        active = o[..., geo.I_ACTIVE] > 0.5
        types = o[..., geo.I_TYPE][active].long()
        counts = torch.bincount(types, minlength=len(geo.SHAPE_NAMES)).cpu().numpy()
        return dict(zip(geo.SHAPE_NAMES, counts.tolist()))


def load_maps(forest_cfg: ForestConfig, num_maps, seed, device="cpu", motion_cfg: MotionConfig = None, cache_dir=None):
    """
    Generate feasible maps for a forest config (and obstacle motion). With cache_dir, the
    bank is saved there and loaded again on the next call with the same arguments.
    """
    if cache_dir is None:
        return MapBank.generate(forest_cfg, num_maps, seed=seed, device=device, motion=motion_cfg)
    desc = f"{dataclasses.asdict(forest_cfg)}|{num_maps}|{seed}"
    if motion_cfg is not None and motion_cfg.dynamic:
        desc += f"|{dataclasses.asdict(motion_cfg)}"
    key = hashlib.md5(desc.encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f"maps_{key}.npz")
    if os.path.exists(path):
        return MapBank.load(path, device)
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()
    bank = MapBank.generate(forest_cfg, num_maps, seed=seed, device=device, motion=motion_cfg)
    bank.save(path)
    print(f"generated {num_maps} maps in {time.time() - t0:.0f}s -> {path}")
    return bank
