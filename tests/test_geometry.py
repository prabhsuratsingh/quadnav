import math

import numpy as np
import pytest
import torch

from quadnav.core import geometry as geo

ROT = geo.rot_from_euler(0.4, -0.3, 1.1)

SHAPES = {
    "cylinder": geo.make_obstacle("cylinder", [0.3, -0.2, 1.0], [0.5, 0.5, 0.8], ROT),
    "box": geo.make_obstacle("box", [0.3, -0.2, 1.0], [0.4, 0.6, 0.3], ROT),
    "sphere": geo.make_obstacle("sphere", [0.3, -0.2, 1.0], [0.7, 0.7, 0.7]),
    "ellipsoid": geo.make_obstacle("ellipsoid", [0.3, -0.2, 1.0], [0.4, 0.7, 0.9], ROT),
    "capsule": geo.make_obstacle("capsule", [0.3, -0.2, 1.0], [0.3, 0.3, 0.6], ROT),
}


def inside_local(name, p, h):
    """Independent analytic inside tests in the local frame."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    if name == "cylinder":
        return (np.hypot(x, y) <= h[0]) & (np.abs(z) <= h[2])
    if name == "box":
        return np.all(np.abs(p) <= h, axis=1)
    if name == "sphere":
        return np.linalg.norm(p, axis=1) <= h[0]
    if name == "ellipsoid":
        return ((p / h) ** 2).sum(1) <= 1.0
    if name == "capsule":
        zc = np.clip(z, -h[2], h[2])
        return np.sqrt(x**2 + y**2 + (z - zc) ** 2) <= h[0]
    raise ValueError(name)


def brute_force_distance(name, row, queries, spacing=0.02):
    h = row[geo.I_HALF].astype(np.float64)
    c = row[geo.I_CENTER].astype(np.float64)
    r = row[geo.I_ROT].reshape(3, 3).astype(np.float64)
    ext = np.max(h) + (h[2] if name == "capsule" else 0) + spacing
    ax = np.arange(-ext, ext + spacing, spacing)
    grid = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    solid_world = grid[inside_local(name, grid, h)] @ r.T + c
    out = []
    for q in queries:
        out.append(np.min(np.linalg.norm(solid_world - q, axis=1)))
    return np.array(out)


def torch_sdf(row, pts):
    obs = torch.as_tensor(row)[None, None]
    return geo.sdf(torch.as_tensor(pts, dtype=torch.float32)[None], obs)[0].numpy()


@pytest.mark.parametrize("name", list(SHAPES))
def test_sign(name):
    row = SHAPES[name]
    centre = row[geo.I_CENTER][None]
    far = centre + np.array([[10.0, 0.0, 0.0]])
    assert torch_sdf(row, centre)[0] < 0
    assert torch_sdf(row, far)[0] > 8


@pytest.mark.parametrize("name", list(SHAPES))
def test_sdf_matches_brute_force_outside(name):
    row = SHAPES[name]
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(40, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    queries = row[geo.I_CENTER] + dirs * rng.uniform(1.3, 2.5, size=(40, 1)) * row[geo.I_BRAD]
    expected = brute_force_distance(name, row, queries)
    got = torch_sdf(row, queries)
    if name == "ellipsoid":
        # Bound approximation: never overestimates by much, within ~20 %.
        np.testing.assert_allclose(got, expected, rtol=0.2, atol=0.04)
    else:
        np.testing.assert_allclose(got, expected, atol=0.035)


def test_inactive_slots_ignored():
    rows = geo.pad_obstacles([SHAPES["sphere"]], 4)
    d = geo.sdf(torch.tensor([[[0.3, -0.2, 1.0]]]), torch.as_tensor(rows)[None])
    assert d.item() < 0


def ray_sphere(o, d, c, r):
    oc = o - c
    b = (oc * d).sum(-1)
    disc = b * b - ((oc * oc).sum(-1) - r * r)
    t = -b - np.sqrt(np.maximum(disc, 0))
    return np.where((disc > 0) & (t > 0), t, np.inf), disc


def ray_aabb(o, d, lo, hi):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / d, (hi - o) / d
    tmin = np.minimum(t1, t2).max(-1)
    tmax = np.maximum(t1, t2).min(-1)
    return np.where((tmax >= tmin) & (tmin > 0), tmin, np.inf)


def test_raycast_sphere_analytic():
    c, r = np.array([3.0, 0.5, 1.0]), 1.0
    obs = torch.as_tensor(geo.make_obstacle("sphere", c, [r, r, r]))[None, None]
    dirs = geo.fibonacci_dirs(400)
    origin = torch.zeros(1, 3)
    t = geo.raycast(origin, dirs, obs, max_dist=10.0)[0].numpy()

    expected, disc = ray_sphere(np.zeros(3), dirs.numpy(), c, r)
    hit = np.isfinite(expected)
    assert hit.sum() > 5
    np.testing.assert_allclose(t[hit], expected[hit], atol=1e-4)
    assert np.all(t[~hit] == 10.0)


def test_raycast_box_analytic():
    lo, hi = np.array([2.0, -1.0, 0.0]), np.array([3.0, 1.0, 2.0])
    obs = torch.as_tensor(geo.make_obstacle("box", (lo + hi) / 2, (hi - lo) / 2))[None, None]
    origin = np.array([0.0, 0.2, 1.0])
    dirs = geo.fibonacci_dirs(400)
    t = geo.raycast(torch.as_tensor(origin, dtype=torch.float32)[None], dirs, obs, 10.0)[0].numpy()
    expected = ray_aabb(origin, dirs.numpy(), lo, hi)
    hit = np.isfinite(expected)
    assert hit.sum() > 10
    np.testing.assert_allclose(t[hit], expected[hit], atol=1e-4)
    assert np.all(t[~hit] == 10.0)


@pytest.mark.parametrize("name", list(SHAPES))
def test_raycast_consistent_with_sdf(name):
    """The hit point lies on the surface and everything before it is free space."""
    row = SHAPES[name]
    obs = torch.as_tensor(row)[None, None]
    torch.manual_seed(0)
    dirs = geo.fibonacci_dirs(4000)
    origin = torch.as_tensor(row[geo.I_CENTER])[None] + torch.tensor([[2.2, 1.3, 0.9]])
    t = geo.raycast(origin, dirs, obs, 10.0)[0]
    hit = t < 10.0
    assert hit.sum() > 10

    surface = origin + t[hit, None] * dirs[hit]
    d_surface = geo.sdf(surface[None], obs)[0]
    assert d_surface.abs().max() < 2e-3

    fracs = torch.linspace(0.0, 0.98, 25)
    before = origin[:, None, :] + (t[:, None, None] * fracs[None, :, None]) * dirs[:, None, :]
    d_before = geo.sdf(before.reshape(1, -1, 3), obs)[0]
    assert d_before.min() > -1e-4


def test_raycast_floor_and_inside():
    empty = torch.zeros(1, 1, geo.OBS_DIM)
    down = torch.tensor([[0.0, 0.0, -1.0]])
    t = geo.raycast(torch.tensor([[0.0, 0.0, 1.5]]), down, empty, 5.0, z_bounds=(0.0, 4.0))
    assert abs(t.item() - 1.5) < 1e-3

    obs = torch.as_tensor(SHAPES["sphere"])[None, None]
    t = geo.raycast(torch.tensor([[0.3, -0.2, 1.0]]), down, obs, 5.0)
    assert t.item() == 0.0


def test_nearest_obstacles():
    rows = [geo.make_obstacle("sphere", [x, 0, 0], [0.1, 0.1, 0.1]) for x in range(10)]
    obs = torch.as_tensor(geo.pad_obstacles(rows, 12))[None]
    near = geo.nearest_obstacles(torch.tensor([[7.2, 0.0, 0.0]]), obs, 3)
    xs = sorted(near[0, :, 1].tolist())
    assert xs == [6.0, 7.0, 8.0]


def test_fibonacci_unit():
    d = geo.fibonacci_dirs(64)
    assert torch.allclose(d.norm(dim=-1), torch.ones(64), atol=1e-5)
    assert d.mean(0).norm() < 0.05
