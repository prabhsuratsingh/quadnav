"""
Batched signed-distance geometry for procedurally generated obstacle fields.

Every map is a padded tensor of obstacles with shape [O, OBS_DIM]. Each row is:

    [type, cx, cy, cz, hx, hy, hz, R00..R22 (row-major), active, bound_radius]

`R` maps local -> world, so a world point p has local coordinates R^T (p - c).
All shapes use the local z axis as their main axis, which matches MuJoCo's
geom conventions, so the same parameters can be written straight into MJCF.

    CYLINDER   radius = hx, half-height = hz
    BOX        half extents (hx, hy, hz)
    SPHERE     radius = hx
    ELLIPSOID  radii (hx, hy, hz)         (SDF is the usual bound approximation)
    CAPSULE    radius = hx, half-length of the core segment = hz
"""

import math

import numpy as np
import torch

CYLINDER, BOX, SPHERE, ELLIPSOID, CAPSULE = 0, 1, 2, 3, 4
SHAPE_NAMES = ["cylinder", "box", "sphere", "ellipsoid", "capsule"]
SHAPE_IDS = {name: i for i, name in enumerate(SHAPE_NAMES)}

# Column layout of an obstacle row.
I_TYPE = 0
I_CENTER = slice(1, 4)
I_HALF = slice(4, 7)
I_ROT = slice(7, 16)
I_ACTIVE = 16
I_BRAD = 17
OBS_DIM = 18

FAR = 1e4


# ---------------------------------------------------------------------------
# Building obstacles (numpy, used by the generator and tests).
# ---------------------------------------------------------------------------

def rot_from_euler(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def bounding_radius(shape, half):
    hx, hy, hz = half
    if shape == CYLINDER:
        return math.hypot(hx, hz)
    if shape == BOX:
        return math.sqrt(hx * hx + hy * hy + hz * hz)
    if shape == SPHERE:
        return hx
    if shape == ELLIPSOID:
        return max(hx, hy, hz)
    if shape == CAPSULE:
        return hx + hz
    raise ValueError(shape)


def make_obstacle(shape, center, half, rot=None):
    """One obstacle row as a numpy array."""
    if isinstance(shape, str):
        shape = SHAPE_IDS[shape]
    half = np.asarray(half, dtype=np.float64)
    if shape in (SPHERE,):
        half = np.array([half[0], half[0], half[0]])
    rot = np.eye(3) if rot is None else np.asarray(rot)

    row = np.zeros(OBS_DIM, dtype=np.float32)
    row[I_TYPE] = shape
    row[I_CENTER] = center
    row[I_HALF] = half
    row[I_ROT] = rot.reshape(-1)
    row[I_ACTIVE] = 1.0
    row[I_BRAD] = bounding_radius(shape, half)
    return row


def horizontal_extent(row):
    """Radius of the obstacle's footprint in the xy plane (used for spacing)."""
    shape = int(row[I_TYPE])
    hx, hy, hz = row[I_HALF]
    rot = row[I_ROT].reshape(3, 3)
    axis_xy = float(np.linalg.norm(rot[:2, 2]))  # how much local z leans into xy
    if shape == SPHERE:
        return hx
    if shape == CYLINDER:
        return hx + axis_xy * hz
    if shape == CAPSULE:
        return hx + axis_xy * hz
    if shape == ELLIPSOID:
        return max(hx, hy) + axis_xy * hz
    return math.sqrt(hx * hx + hy * hy) + axis_xy * hz  # box


def pad_obstacles(rows, max_obstacles):
    out = np.zeros((max_obstacles, OBS_DIM), dtype=np.float32)
    if len(rows) > max_obstacles:
        raise ValueError(f"{len(rows)} obstacles > max_obstacles={max_obstacles}")
    if len(rows):
        out[: len(rows)] = np.stack(rows)
    return out


# ---------------------------------------------------------------------------
# Signed distances (torch, batched).
# ---------------------------------------------------------------------------

def _shape_sdfs(p, half):
    """p: [..., 3] local points, half: [..., 3]. Returns [..., 5], one SDF per shape type."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    hx, hy, hz = half[..., 0], half[..., 1], half[..., 2]

    # Cylinder along local z.
    dr = torch.sqrt(x * x + y * y + 1e-12) - hx
    dz = z.abs() - hz
    cyl = torch.clamp(torch.maximum(dr, dz), max=0.0) + torch.sqrt(
        dr.clamp(min=0) ** 2 + dz.clamp(min=0) ** 2 + 1e-12
    )

    # Box.
    q = p.abs() - half
    box = torch.linalg.vector_norm(q.clamp(min=0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)

    # Sphere.
    sph = torch.linalg.vector_norm(p, dim=-1) - hx

    # Ellipsoid: bound approximation k0 (k0 - 1) / k1, linear fallback deep inside.
    k0 = torch.linalg.vector_norm(p / half, dim=-1)
    k1 = torch.linalg.vector_norm(p / (half * half), dim=-1).clamp(min=1e-9)
    ell_out = k0 * (k0 - 1.0) / k1
    ell_in = (k0 - 1.0) * half.amin(dim=-1)
    ell = torch.where(k0 < 1.0, ell_in, ell_out)

    # Capsule: segment along local z from -hz to hz, radius hx.
    zc = z.clamp(min=-hz, max=hz)
    cap = torch.sqrt(x * x + y * y + (z - zc) ** 2 + 1e-12) - hx

    return torch.stack([cyl, box, sph, ell, cap], dim=-1)


def obstacle_sdf(points, obstacles):
    """
    points:    [B, P, 3] world points
    obstacles: [B, O, OBS_DIM]
    returns    [B, P, O] signed distance to every obstacle (FAR for inactive slots)
    """
    center = obstacles[..., I_CENTER]  # [B, O, 3]
    half = obstacles[..., I_HALF]
    rot = obstacles[..., I_ROT].reshape(*obstacles.shape[:-1], 3, 3)
    shape = obstacles[..., I_TYPE].long()
    active = obstacles[..., I_ACTIVE] > 0.5

    rel = points[:, :, None, :] - center[:, None, :, :]  # [B, P, O, 3]
    local = torch.einsum("bpoi,boij->bpoj", rel, rot)  # R^T rel
    half_b = half[:, None, :, :].expand_as(local).clamp(min=1e-4)

    all_sdf = _shape_sdfs(local, half_b)  # [B, P, O, 5]
    idx = shape[:, None, :, None].expand(*all_sdf.shape[:-1], 1)
    d = all_sdf.gather(-1, idx).squeeze(-1)

    return torch.where(active[:, None, :], d, torch.full_like(d, FAR))


def sdf(points, obstacles, z_bounds=None):
    """
    Distance from each point to the nearest obstacle surface, optionally also the
    floor/ceiling planes. points [B, P, 3] -> [B, P].
    """
    d = obstacle_sdf(points, obstacles).amin(dim=-1) if obstacles.shape[1] else (
        torch.full(points.shape[:-1], FAR, device=points.device)
    )
    if z_bounds is not None:
        z_lo, z_hi = z_bounds
        z = points[..., 2]
        d = torch.minimum(d, torch.minimum(z - z_lo, z_hi - z))
    return d


def nearest_indices(positions, obstacles, k):
    """
    Indices [B, min(k, O)] of the k obstacles whose bounding spheres are closest to each
    position, nearest first (all of them, in their stored order, if there are at most k).
    """
    o = obstacles.shape[1]
    if o <= k:
        return torch.arange(o, device=obstacles.device).expand(obstacles.shape[0], o)
    centre_dist = torch.linalg.vector_norm(obstacles[..., I_CENTER] - positions[:, None, :], dim=-1)
    lower = centre_dist - obstacles[..., I_BRAD]
    lower = torch.where(obstacles[..., I_ACTIVE] > 0.5, lower, torch.full_like(lower, FAR))
    return lower.topk(k, dim=1, largest=False).indices


def gather_obstacles(obstacles, idx):
    return obstacles.gather(1, idx[..., None].expand(-1, -1, obstacles.shape[-1]))


def nearest_obstacles(positions, obstacles, k):
    """
    Keep the k obstacles whose bounding spheres are closest to each position.
    positions [B, 3], obstacles [B, O, D] -> [B, min(k, O), D]
    """
    if obstacles.shape[1] <= k:
        return obstacles
    return gather_obstacles(obstacles, nearest_indices(positions, obstacles, k))


# ---------------------------------------------------------------------------
# Ray casting.
# ---------------------------------------------------------------------------

def fibonacci_dirs(k, device="cpu"):
    """k roughly uniform unit directions on the sphere. Returns [k, 3]."""
    i = torch.arange(k, dtype=torch.float32, device=device) + 0.5
    phi = torch.acos(1.0 - 2.0 * i / k)
    theta = math.pi * (1.0 + 5 ** 0.5) * i
    return torch.stack(
        [torch.cos(theta) * torch.sin(phi), torch.sin(theta) * torch.sin(phi), torch.cos(phi)],
        dim=-1,
    )


def _quadratic_interval(a, b, c):
    """Interval where a t^2 + 2 b t + c <= 0 (a > 0). Empty -> (inf, -inf)."""
    disc = b * b - a * c
    ok = disc >= 0
    sq = torch.sqrt(disc.clamp(min=0))
    a = a.clamp(min=1e-12)
    t0 = torch.where(ok, (-b - sq) / a, torch.full_like(a, FAR))
    t1 = torch.where(ok, (-b + sq) / a, torch.full_like(a, -FAR))
    return t0, t1


def _slab(o, d, lo, hi):
    """Interval where lo <= o + t d <= hi along one axis."""
    parallel = d.abs() < 1e-9
    inv = 1.0 / torch.where(parallel, torch.ones_like(d), d)
    ta, tb = (lo - o) * inv, (hi - o) * inv
    t0, t1 = torch.minimum(ta, tb), torch.maximum(ta, tb)
    inside = (o >= lo) & (o <= hi)
    t0 = torch.where(parallel, torch.where(inside, torch.full_like(o, -FAR), torch.full_like(o, FAR)), t0)
    t1 = torch.where(parallel, torch.where(inside, torch.full_like(o, FAR), torch.full_like(o, -FAR)), t1)
    return t0, t1


def _first_hit(t0, t1):
    """Distance to entering the interval [t0, t1] from t=0. 0 if inside, FAR if missed."""
    hit = (t1 >= t0) & (t1 >= 0)
    return torch.where(hit, t0.clamp(min=0), torch.full_like(t0, FAR))


def _shape_ray_hits(o, d, half):
    """
    Exact first-hit distances in the local frame for every shape type.
    o, d, half: [..., 3]. Returns [..., 5].
    """
    ox, oy, oz = o.unbind(-1)
    dx, dy, dz = d.unbind(-1)
    hx, hy, hz = half.unbind(-1)

    # Infinite z-cylinder of radius hx, shared by cylinder and capsule.
    a_xy = dx * dx + dy * dy
    b_xy = ox * dx + oy * dy
    c_xy = ox * ox + oy * oy - hx * hx
    parallel = a_xy < 1e-12
    r0, r1 = _quadratic_interval(a_xy, b_xy, c_xy)
    in_xy = c_xy <= 0
    r0 = torch.where(parallel, torch.where(in_xy, torch.full_like(r0, -FAR), torch.full_like(r0, FAR)), r0)
    r1 = torch.where(parallel, torch.where(in_xy, torch.full_like(r1, FAR), torch.full_like(r1, -FAR)), r1)
    z0, z1 = _slab(oz, dz, -hz, hz)

    cyl = _first_hit(torch.maximum(r0, z0), torch.minimum(r1, z1))

    x0, x1 = _slab(ox, dx, -hx, hx)
    y0, y1 = _slab(oy, dy, -hy, hy)
    box = _first_hit(torch.maximum(torch.maximum(x0, y0), z0), torch.minimum(torch.minimum(x1, y1), z1))

    dd = (d * d).sum(-1)

    def sphere_at(cz):
        oc = o - torch.stack([torch.zeros_like(cz), torch.zeros_like(cz), cz], -1)
        return _first_hit(*_quadratic_interval(dd, (oc * d).sum(-1), (oc * oc).sum(-1) - hx * hx))

    sph = sphere_at(torch.zeros_like(hz))

    os_, ds_ = o / half, d / half
    ell = _first_hit(*_quadratic_interval((ds_ * ds_).sum(-1), (os_ * ds_).sum(-1), (os_ * os_).sum(-1) - 1.0))

    cap = torch.minimum(cyl, torch.minimum(sphere_at(hz), sphere_at(-hz)))

    return torch.stack([cyl, box, sph, ell, cap], dim=-1)


def raycast(origins, dirs, obstacles, max_dist, z_bounds=None):
    """
    Exact distance to the first surface along each ray (analytic intersection).

    origins   [B, 3]
    dirs      [K, 3] or [B, K, 3] unit vectors
    obstacles [B, O, D]
    returns   [B, K] in [0, max_dist]; max_dist means no hit. 0 if the origin is inside.
    """
    b = origins.shape[0]
    if dirs.ndim == 2:
        dirs = dirs[None].expand(b, -1, -1)

    center = obstacles[..., I_CENTER]
    half = obstacles[..., I_HALF].clamp(min=1e-4)
    rot = obstacles[..., I_ROT].reshape(*obstacles.shape[:-1], 3, 3)
    shape = obstacles[..., I_TYPE].long()
    active = obstacles[..., I_ACTIVE] > 0.5

    o_local = torch.einsum("boi,boij->boj", origins[:, None, :] - center, rot)  # [B, O, 3]
    d_local = torch.einsum("bki,boij->bkoj", dirs, rot)  # [B, K, O, 3]
    o_local = o_local[:, None].expand_as(d_local)
    half_b = half[:, None].expand_as(d_local)

    hits = _shape_ray_hits(o_local, d_local, half_b)  # [B, K, O, 5]
    t = hits.gather(-1, shape[:, None, :, None].expand(*hits.shape[:-1], 1)).squeeze(-1)
    t = torch.where(active[:, None, :], t, torch.full_like(t, FAR)).amin(dim=-1)  # [B, K]

    if z_bounds is not None:
        z_lo, z_hi = z_bounds
        oz = origins[:, None, 2]
        dz = dirs[..., 2]
        safe = torch.where(dz.abs() < 1e-9, torch.ones_like(dz), dz)
        t_plane = torch.where(dz < 0, (z_lo - oz) / safe, (z_hi - oz) / safe)
        t_plane = torch.where(dz.abs() < 1e-9, torch.full_like(dz, FAR), t_plane.clamp(min=0))
        t = torch.minimum(t, t_plane)

    return t.clamp(0.0, max_dist)
