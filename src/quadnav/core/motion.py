"""
Analytic obstacle motion: every obstacle's pose is a closed-form function of time.

Motion is deterministic given the map seed, so the same maps move identically for
every algorithm. It is batched on the GPU and can be evaluated at any time, which
lets MBPO's model rollouts use the exact future geometry (the hybrid design).

Per obstacle (all arrays are per map, [O, ...]):
    omega  [O]        rotation speed (rad/s, signed)
    axis   [O, 3]     unit rotation axis through the obstacle centre
    amp    [O, K, 3]  translation amplitude of each of K sinusoids per axis (m)
    freq   [O, K, 3]  frequencies (Hz)
    phase  [O, K, 3]  phases (rad)

    centre(t)   = c0 + sum_k amp_k * sin(2 pi freq_k t + phase_k)     (z clamped to the arena)
    rotation(t) = Rot(axis, omega t) @ R0

c0 is the mean position. The generator keeps the swept footprint out of the start/goal
clear zones, and (swept_spacing=True) spaces neighbours by their swept footprints too.

Modes
    static   no motion (the bank stores no motion tensors at all)
    spin     rotation about the vertical axis through the centre, |omega| in spin_speed
    move     translation (sum of `components` sinusoids per axis, peak speed capped at
             max_speed) plus a tumble about a random axis, |omega| in tumble_speed.
             Obstacles spanning (almost) the full arena height (vertical cylinders, tall
             boxes) only move horizontally and spin about the vertical axis, so they
             never sweep through the floor or ceiling.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

from quadnav.core import geometry as geo

MOTION_KEYS = ("omega", "axis", "amp", "freq", "phase")


@dataclass
class MotionConfig:
    mode: str = "static"  # static | spin | move
    spin_speed: tuple = (0.3, 1.0)  # rad/s, spin mode
    translate_amplitude: tuple = (1.5, 1.5, 0.8)  # max total displacement per axis (m), move mode
    translate_freq: tuple = (0.03, 0.15)  # Hz
    components: int = 2  # sinusoids per axis
    tumble_speed: tuple = (0.0, 0.8)  # rad/s, move mode
    max_speed: float = 1.0  # cap on the peak translation speed (m/s)
    # Space obstacles by their swept footprints (neighbours never touch). False spaces them by
    # their footprint at rest, so moving obstacles may pass through each other but the field
    # stays dense. Start/goal clear zones always use the swept footprint.
    swept_spacing: bool = True
    dt: float = 0.05  # seconds per env step (must match QuadParams.dt)

    @property
    def dynamic(self):
        return self.mode != "static"


def _tall(row, z_range):
    """Spans (almost) the whole arena height: vertical cylinders, tall boxes."""
    rot = row[geo.I_ROT].reshape(3, 3)
    vertical_extent = abs(rot[2, 2]) * row[geo.I_HALF][2] + math.hypot(*rot[2, :2]) * max(row[geo.I_HALF][:2])
    return 2 * vertical_extent >= 0.9 * (z_range[1] - z_range[0])


def sample_motion(cfg: MotionConfig, row, z_range, rng):
    """Motion parameters of one obstacle (dict of numpy arrays without the O axis)."""
    K = max(cfg.components, 1)
    m = {
        "omega": np.zeros((), np.float32),
        "axis": np.array([0.0, 0.0, 1.0], np.float32),
        "amp": np.zeros((K, 3), np.float32),
        "freq": np.zeros((K, 3), np.float32),
        "phase": np.zeros((K, 3), np.float32),
    }
    sign = rng.choice([-1.0, 1.0])
    if cfg.mode == "spin":
        m["omega"] = np.float32(sign * rng.uniform(*cfg.spin_speed))
    elif cfg.mode == "move":
        tall = _tall(row, z_range)
        if not tall:
            axis = rng.normal(size=3)
            m["axis"] = (axis / np.linalg.norm(axis)).astype(np.float32)
        m["omega"] = np.float32(sign * rng.uniform(*cfg.tumble_speed))

        total = np.asarray(cfg.translate_amplitude, np.float64).copy()
        cz = row[geo.I_CENTER][2]
        total[2] = 0.0 if tall else min(total[2], max(0.0, min(cz - z_range[0], z_range[1] - cz) - 0.3))
        weights = rng.dirichlet(np.ones(K), size=3).T  # [K, 3], each axis sums to 1
        amp = total * rng.uniform(0.5, 1.0, size=3) * weights
        freq = rng.uniform(*cfg.translate_freq, size=(K, 3))
        peak = np.linalg.norm((2 * math.pi * freq * amp).sum(0))  # upper bound on the speed
        if peak > cfg.max_speed:
            amp *= cfg.max_speed / peak
        m["amp"], m["freq"] = amp.astype(np.float32), freq.astype(np.float32)
        m["phase"] = rng.uniform(0, 2 * math.pi, size=(K, 3)).astype(np.float32)
    elif cfg.mode != "static":
        raise ValueError(f"unknown motion mode {cfg.mode!r}")
    return m


def swept_extent(row, m):
    """Footprint radius (xy) covering every pose the obstacle takes."""
    tumbling = float(m["omega"]) != 0.0 and abs(float(m["axis"][2])) < 0.999
    base = float(row[geo.I_BRAD]) if tumbling else geo.horizontal_extent(row)
    reach = np.abs(m["amp"]).sum(0)
    return base + math.hypot(reach[0], reach[1])


def stack_motion(per_obstacle, max_obstacles, components):
    """List of per-obstacle dicts -> dict of [max_obstacles, ...] arrays (padding = no motion)."""
    K = max(components, 1)
    out = {
        "omega": np.zeros(max_obstacles, np.float32),
        "axis": np.tile(np.array([0.0, 0.0, 1.0], np.float32), (max_obstacles, 1)),
        "amp": np.zeros((max_obstacles, K, 3), np.float32),
        "freq": np.zeros((max_obstacles, K, 3), np.float32),
        "phase": np.zeros((max_obstacles, K, 3), np.float32),
    }
    for i, m in enumerate(per_obstacle):
        for k in MOTION_KEYS:
            out[k][i] = m[k]
    return out


def axis_angle_matrix(axis, angle):
    """Rodrigues: axis [..., 3] (unit), angle [...] -> rotation matrices [..., 3, 3]."""
    x, y, z = axis.unbind(-1)
    c, s = torch.cos(angle), torch.sin(angle)
    C = 1 - c
    return torch.stack(
        [
            c + x * x * C, x * y * C - z * s, x * z * C + y * s,
            y * x * C + z * s, c + y * y * C, y * z * C - x * s,
            z * x * C - y * s, z * y * C + x * s, c + z * z * C,
        ],
        dim=-1,
    ).reshape(*angle.shape, 3, 3)


def pose_at(obstacles, motion, seconds, z_range):
    """
    obstacles [B, O, D] base rows, motion dict of [B, O, ...] tensors, seconds [B]
    -> obstacle rows [B, O, D] at that time.
    """
    ts = seconds.float()
    disp = (motion["amp"] * torch.sin(2 * math.pi * motion["freq"] * ts[:, None, None, None] + motion["phase"])).sum(-2)
    center = obstacles[..., geo.I_CENTER] + disp
    center = torch.cat([center[..., :2], center[..., 2:].clamp(z_range[0], z_range[1])], dim=-1)
    rot = axis_angle_matrix(motion["axis"], motion["omega"] * ts[:, None]) @ obstacles[..., geo.I_ROT].unflatten(-1, (3, 3))
    return torch.cat(
        [obstacles[..., : geo.I_CENTER.start], center, obstacles[..., geo.I_HALF], rot.flatten(-2), obstacles[..., geo.I_ACTIVE :]],
        dim=-1,
    )
