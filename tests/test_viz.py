"""The MuJoCo scene must contain exactly the geometry the torch simulator uses."""

import mujoco
import numpy as np
import pytest
import torch

from quadnav.core import geometry as geo
from quadnav.core.forest import ForestConfig, ForestGenerator, MapBank
from quadnav.core.motion import MotionConfig
from quadnav.core.quadrotor import rot_to_quat
from quadnav.viz.mjcf_scene import build_scene_xml

MIXED = {"cylinder": 0.3, "box": 0.2, "sphere": 0.2, "ellipsoid": 0.15, "capsule": 0.15}


def obstacle_geom_ids(model):
    return [i for i in range(model.ngeom) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("obs")]


def check_distances(model, data, active, seed):
    """MuJoCo geom distance from a probe vs the torch SDF of the obstacle rows `active` (as currently posed)."""
    probe = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "drone_probe")
    obs_ids = obstacle_geom_ids(model)
    assert len(obs_ids) == len(active)
    is_ellipsoid = active[:, geo.I_TYPE] == geo.ELLIPSOID

    rng = np.random.default_rng(seed)
    pts = np.column_stack([rng.uniform(1, 19, 300), rng.uniform(-5, 5, 300), rng.uniform(0.2, 3.8, 300)])
    d_torch = geo.obstacle_sdf(torch.as_tensor(pts, dtype=torch.float32)[None], torch.as_tensor(active)[None])[0].numpy()

    fromto = np.zeros(6)
    checked = 0
    for k, p in enumerate(pts):
        data.mocap_pos[0] = p
        mujoco.mj_forward(model, data)
        for j, gid in enumerate(obs_ids):
            d_mj = mujoco.mj_geomDistance(model, data, probe, gid, 1.0, fromto) + 0.01
            if d_mj > 0.9 or d_torch[k, j] > 0.9:
                continue  # beyond distmax
            checked += 1
            if is_ellipsoid[j] and d_mj > 0:  # the torch ellipsoid SDF is a bound approximation
                assert d_torch[k, j] <= d_mj + 0.05 and d_torch[k, j] >= 0.6 * d_mj - 0.05
            elif d_mj > 0:
                assert abs(d_torch[k, j] - d_mj) < 0.01, (int(active[j, 0]), d_torch[k, j], d_mj)
            else:
                assert d_torch[k, j] < 0.01  # both agree it is inside
    assert checked > 20


@pytest.mark.parametrize("seed", [0, 1])
def test_mujoco_distance_matches_torch_sdf(seed):
    cfg = ForestConfig(shape_mix=MIXED)
    obstacles, start, goal = ForestGenerator(cfg).generate(seed)
    model = mujoco.MjModel.from_xml_string(
        build_scene_xml(obstacles, start, goal, cfg.z_range, (cfg.x_range, cfg.y_range), probe_radius=0.01)
    )
    check_distances(model, mujoco.MjData(model), obstacles[obstacles[:, geo.I_ACTIVE] > 0.5], seed)


@pytest.mark.parametrize("mode", ["spin", "move"])
def test_moving_obstacles_match_torch_sdf_over_time(mode):
    """Obstacles as mocap bodies posed from MapBank.obstacles_at, as viz.replay does."""
    cfg = ForestConfig(shape_mix=MIXED, density=0.1)
    motion = MotionConfig(mode=mode, translate_amplitude=(1.0, 1.0, 0.6))
    bank = MapBank.generate(cfg, 1, seed=2, motion=motion)
    obstacles = bank.obstacles[0].numpy()
    active_mask = obstacles[:, geo.I_ACTIVE] > 0.5
    model = mujoco.MjModel.from_xml_string(build_scene_xml(
        obstacles, bank.starts[0].numpy(), bank.goals[0].numpy(), cfg.z_range, (cfg.x_range, cfg.y_range),
        probe_radius=0.01, moving=True))
    data = mujoco.MjData(model)
    for t in (0, 37, 150):
        posed = bank.obstacles_at(torch.zeros(1, dtype=torch.long), torch.tensor([float(t)]))[0][active_mask]
        data.mocap_pos[1:] = posed[:, geo.I_CENTER].numpy()
        data.mocap_quat[1:] = rot_to_quat(posed[:, geo.I_ROT].reshape(-1, 3, 3)).numpy()
        check_distances(model, data, posed.numpy(), seed=t)
