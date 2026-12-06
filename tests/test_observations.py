"""Phase 4 observation modes: rays (default), depth images, and the privileged state+map."""

import math

import numpy as np
import pytest
import torch

import quadnav
from quadnav import MapBank, Task, TaskConfig
from quadnav.core import geometry as geo
from quadnav.core.quadrotor import Quadrotor, sim_to_state, yaw_quat
from quadnav.core.task import ARENA_FEATURES, MAP_FEATURES, PROPRIO_DIM, camera_dirs

Z = (0.0, 4.0)
XY = ((-10.0, 10.0), (-10.0, 10.0))


def wall_bank(x_face=2.9, extra=()):
    """One wide box whose near face is the plane x = x_face (plus optional extra rows)."""
    rows = [geo.make_obstacle("box", (x_face + 0.1, 0.0, 2.0), (0.1, 10.0, 2.0))] + list(extra)
    obs = geo.pad_obstacles(rows, 4)[None]
    return MapBank(obs, np.array([[0.0, 0.0, 2.0]], np.float32), np.array([[8.0, 0.0, 2.0]], np.float32), Z, XY)


def hover_state(pos, yaw=0.0):
    quad = Quadrotor()
    return sim_to_state(quad.hover_state(1, torch.tensor([pos]), torch.tensor([yaw])))


def test_rays_layout_is_unchanged():
    env = quadnav.make("QuadNav-Forest-v1", num_envs=2, split="in_dist")
    assert env.obs_dim == 80 and env.task.obs_layout == {"proprio": slice(0, 16), "rays": slice(16, 80)}


def test_camera_geometry():
    cfg = TaskConfig(depth_res=(8, 6), depth_hfov=90.0, depth_pitch=0.0)
    d, cos = camera_dirs(cfg)
    assert d.shape == (48, 3) and torch.allclose(d.norm(dim=-1), torch.ones(48))
    assert (d[:, 0] > 0).all() and torch.allclose(cos, d[:, 0])  # forward-looking, no tilt
    img = d.view(6, 8, 3)
    assert (img[0, :, 2] > 0).all() and (img[-1, :, 2] < 0).all()  # top row looks up
    assert (img[:, 0, 1] > 0).all() and (img[:, -1, 1] < 0).all()  # left column looks left (+y)
    edge = math.degrees(math.atan2(-img[3, -1, 1], img[3, -1, 0]))  # right edge pixel
    assert abs(edge - 45.0 * (7 / 8)) < 2.0  # pixel centres: 7/8 of the half field of view
    up, _ = camera_dirs(TaskConfig(depth_res=(8, 6), depth_pitch=30.0))
    assert up[:, 2].mean() > 0.4  # tilted up by 30 degrees


def test_default_camera_is_tilted_up_10_degrees():
    """The v1 camera looks 10 degrees above body x (scripts/review_camera.py)."""
    cfg = TaskConfig(depth_res=(2, 2))
    assert cfg.depth_pitch == 10.0
    d, cos = camera_dirs(cfg)
    axis = d.mean(0) / d.mean(0).norm()  # symmetric 2x2 image: the mean ray is the optical axis
    assert abs(math.degrees(math.asin(axis[2].item())) - 10.0) < 1e-3
    assert torch.allclose(cos, d @ axis, atol=1e-5)  # z-depth is measured along the tilted axis


def test_depth_of_a_wall_is_its_distance_along_the_optical_axis():
    """A plane facing the camera has the same z-depth in every pixel."""
    task = Task(wall_bank(2.9), TaskConfig(obs_mode="depth", depth_res=(16, 12), depth_pitch=0.0))
    depth = task.depth(hover_state([0.5, 0.0, 2.0]), torch.zeros(1, dtype=torch.long))
    assert depth.shape == (1, 192) and torch.allclose(depth, torch.full_like(depth, 2.4), atol=1e-4)

    # Turned around, the camera sees no obstacle: the centre rows read the maximum depth.
    back = task.depth(hover_state([0.5, 0.0, 2.0], yaw=math.pi), torch.zeros(1, dtype=torch.long)).view(12, 16)
    assert torch.allclose(back[5:7], torch.full_like(back[5:7], task.cfg.depth_max))
    # The bottom row sees the floor 2 m below: z-depth = 2 / tan(angle below the axis).
    d, _ = camera_dirs(task.cfg)
    ray = d.view(12, 16, 3)[-1, 8]  # body frame: forward component ray[0] > 0, down ray[2] < 0
    expected = min(2.0 * ray[0].item() / -ray[2].item(), task.cfg.depth_max)
    assert abs(back[-1, 8].item() - expected) < 1e-3


def test_depth_follows_the_body():
    """The camera is fixed to the body: rolling the drone rolls the image."""
    task = Task(wall_bank(2.9), TaskConfig(obs_mode="depth", depth_res=(16, 12), depth_max=20.0))
    quad = Quadrotor()
    x = quad.hover_state(1, torch.tensor([[0.5, 0.0, 2.0]]))
    x[:, 6:10] = torch.tensor([[math.cos(math.pi / 8), 0.0, math.sin(math.pi / 8), 0.0]])  # pitch 45 deg nose down
    pitched = task.depth(sim_to_state(x), torch.zeros(1, dtype=torch.long)).view(12, 16)
    level = task.depth(hover_state([0.5, 0.0, 2.0]), torch.zeros(1, dtype=torch.long)).view(12, 16)
    assert not torch.allclose(pitched, level)
    assert pitched[-1].mean() < 2.0  # the bottom rows now look at the nearby floor


def test_depth_obs_normalization_and_noise():
    bank = wall_bank(2.9)
    cfg = TaskConfig(obs_mode="depth", depth_res=(16, 12), depth_pitch=0.0)
    task = Task(bank, cfg)
    s = hover_state([0.5, 0.0, 2.0])
    obs = task.obs(s, bank.goals, torch.zeros(1, dtype=torch.long))
    lay = task.obs_layout
    assert obs.shape == (1, 16 + 192) and lay["depth"] == slice(16, 208)
    assert torch.allclose(obs[:, lay["depth"]], torch.full((1, 192), 1 - 2.4 / 5.0), atol=1e-4)
    noisy = task.obs(s, bank.goals, torch.zeros(1, dtype=torch.long), ray_noise=lambda d: d + 0.5)
    assert torch.allclose(noisy[:, lay["depth"]], obs[:, lay["depth"]] - 0.1, atol=1e-4)


def test_depth_range_rate_on_moving_obstacles():
    env = quadnav.make("QuadNav-Dynamic-v1", num_envs=4, split="in_dist", obs_mode="depth")
    h, w = env.task.depth_shape
    assert env.obs_dim == 16 + 2 * h * w and "closing" in env.task.obs_layout
    env.reset(torch.arange(4))
    for _ in range(10):
        out = env.step(env.hover_action.expand(4, 4))
    closing = out["obs"][:, env.task.obs_layout["closing"]]
    assert closing.abs().max() > 0  # some pixel sees an obstacle move


def test_state_map_features():
    sphere = geo.make_obstacle("sphere", (0.5, 3.0, 2.0), (0.4, 0.4, 0.4))
    bank = wall_bank(2.9, extra=[sphere])
    cfg = TaskConfig(obs_mode="state+map", map_obstacles=3)
    task = Task(bank, cfg)
    s = hover_state([0.5, 0.0, 2.0])
    obs = task.obs(s, bank.goals, torch.zeros(1, dtype=torch.long))
    assert task.obs_dim == PROPRIO_DIM + ARENA_FEATURES + 3 * MAP_FEATURES == obs.shape[1]
    arena = obs[0, task.obs_layout["arena"]] * cfg.map_scale
    assert torch.allclose(arena, torch.tensor([2.0, 2.0, 10.5, 9.5, 10.0, 10.0]), atol=1e-5)

    blocks = obs[0, task.obs_layout["map"]].view(3, MAP_FEATURES)
    # Nearest first: the wall (bounding sphere much closer) before... compare by the active rows.
    shapes = blocks[:, 12:17].argmax(-1)
    assert set(shapes[:2].tolist()) == {geo.BOX, geo.SPHERE}
    sph = blocks[shapes == geo.SPHERE][0]
    assert torch.allclose(sph[0:3] * cfg.map_scale, torch.tensor([0.0, 3.0, 0.0]), atol=1e-5)
    assert torch.allclose(sph[3:6], torch.tensor([0.4, 0.4, 0.4]))
    assert torch.allclose(sph[6:12], torch.tensor([1.0, 0, 0, 0, 1.0, 0]))  # identity rotation
    assert sph[17] == 1.0 and (sph[18:21] == 0).all()  # active, static
    assert (blocks[2] == 0).all()  # the map has only 2 obstacles: zero padding


def test_state_map_velocities_on_moving_obstacles():
    env = quadnav.make("QuadNav-Dynamic-v1", num_envs=4, split="in_dist", obs_mode="state+map")
    env.reset(torch.arange(4))
    for _ in range(5):
        out = env.step(env.hover_action.expand(4, 4))
    blocks = out["obs"][:, env.task.obs_layout["map"]].view(4, env.task.cfg.map_obstacles, MAP_FEATURES)
    speed = blocks[..., 18:21].norm(dim=-1) * env.task.cfg.range_rate_scale
    assert speed.max() > 0.05 and speed.max() < 2.5  # moving, and within the motion's speed limits


@pytest.mark.parametrize("mode", ["depth", "state+map"])
def test_env_obs_match_the_task_functions(mode):
    """The hybrid MBPO recomputes observations from states: they must match the env's."""
    env = quadnav.make("QuadNav-Forest-v1", num_envs=8, num_maps=4, obs_mode=mode)
    env.reset()
    for _ in range(5):
        out = env.step(torch.rand(8, 4) * 2 - 1)
    again = env.task.obs(out["next_state"], out["goal"], out["map_id"], out["t"] + 1)
    assert torch.allclose(again, out["next_obs"], atol=1e-5)


def test_protocol_and_tracks():
    from quadnav.eval import evaluate_suite

    hover = lambda obs, env: env.hover_action.expand(env.n, 4)
    r = evaluate_suite(hover, "Open", episodes=2, obs_mode="depth")
    assert r["obs_mode"] == "depth"
    assert evaluate_suite(hover, "Open", episodes=2)["obs_mode"] == "rays"
    with pytest.raises(ValueError, match="privileged"):
        evaluate_suite(hover, "Open", episodes=2, obs_mode="state+map")
    assert evaluate_suite(hover, "Open", episodes=2, obs_mode="state+map", track="privileged")["obs_mode"] == "state+map"
    with pytest.raises(ValueError, match="obs_mode"):
        quadnav.make("QuadNav-Open-v1", obs_mode="lidar")


def test_gymnasium_depth_space():
    pytest.importorskip("gymnasium")
    from quadnav.wrappers import make_vec

    envs = make_vec("QuadNav-Forest-v1", num_envs=2, num_maps=2, obs_mode="depth")
    obs, _ = envs.reset(seed=0)
    assert obs.shape == (2, 16 + 32 * 24) == (2, envs.single_observation_space.shape[0])


def test_baselines_track_for_privileged_obs():
    from baselines.common.protocol_eval import track_for

    assert track_for("sac") == "standard" and track_for("sac", "depth") == "standard"
    assert track_for("sac", "state+map") == "privileged" and track_for("mbpo") == "privileged"
