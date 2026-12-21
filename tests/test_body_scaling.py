"""Body scaling: each env's task scaled to its drone (TaskConfig.body_scaling = "froude")."""

import math

import pytest
import torch

from quadnav.core.dynamics import CRAZYFLIE
from quadnav.core.embodiment import EmbodimentConfig, hover_action
from quadnav.core.quad_env import VecQuadEnv
from quadnav.core.quadrotor import QuadParams, quat_to_rot, rot_to_6d
from quadnav.core.task import Task, TaskConfig, to_canonical
from quadnav.suites import get_suite


@pytest.fixture(scope="module")
def bank():
    return get_suite("Forest").load_split("in_dist")


@pytest.fixture(scope="module")
def moving_bank():
    return get_suite("Dynamic").load_split("in_dist")


def random_canonical_states(bank, n, g):
    """Model states [n, 15] inside the canonical arena, and a step later."""
    (x_lo, x_hi), (y_lo, y_hi) = bank.xy_bounds
    lo = torch.tensor([x_lo + 1, y_lo + 0.5, 0.5])
    hi = torch.tensor([x_hi - 1, y_hi - 0.5, 3.5])
    pos = lo + (hi - lo) * torch.rand(n, 3, generator=g)
    vel = torch.randn(n, 3, generator=g) * 2.0
    q = torch.randn(n, 4, generator=g)
    q[:, 0] = q[:, 0].abs() + 3.0  # mostly upright
    rot6d = rot_to_6d(quat_to_rot(q / q.norm(dim=-1, keepdim=True)))
    rates = torch.randn(n, 3, generator=g)
    s = torch.cat([pos, vel, rot6d, rates], -1)
    nxt = s.clone()
    nxt[:, 0:3] += vel * 0.05
    return s, nxt


def to_metric(s, scale):
    k = scale[:, None]
    return torch.cat([s[:, 0:3] * k, s[:, 3:6] * k.sqrt(), s[:, 6:12], s[:, 12:15] / k.sqrt()], -1)


def test_default_is_unscaled_and_scaling_needs_an_embodiment(bank):
    assert TaskConfig().body_scaling == "none"
    with pytest.raises(ValueError):
        TaskConfig(body_scaling="linear")
    with pytest.raises(ValueError):
        VecQuadEnv(bank, 2, TaskConfig(body_scaling="froude"))


def test_to_canonical_inverts_the_metric_map():
    g = torch.Generator().manual_seed(0)
    s = torch.randn(16, 15, generator=g)
    scale = 0.25 + 2 * torch.rand(16, generator=g)
    assert torch.allclose(to_canonical(to_metric(s, scale), scale), s, atol=1e-5)


@pytest.mark.parametrize("obs_mode", ["rays", "depth", "state+map"])
def test_task_is_scale_invariant(bank, obs_mode):
    """A drone of scale s in the metric world sees and scores exactly what the reference drone
    sees in the canonical world; clearance and goal distance come back in metres."""
    g = torch.Generator().manual_seed(1)
    n = 64
    task = Task(bank, TaskConfig(obs_mode=obs_mode))
    s_c, nxt_c = random_canonical_states(bank, n, g)
    map_id = torch.randint(0, len(bank), (n,), generator=g)
    goal_c = bank.goals[map_id]
    action = torch.rand(n, 4, generator=g) * 2 - 1
    scale = 0.25 + 1.9 * torch.rand(n, generator=g)
    s_m, nxt_m, goal_m = to_metric(s_c, scale), to_metric(nxt_c, scale), goal_c * scale[:, None]

    assert torch.allclose(task.obs(s_m, goal_m, map_id, scale=scale), task.obs(s_c, goal_c, map_id), atol=1e-4)
    r_m, term_m, info_m = task.outcome(s_m, action, nxt_m, goal_m, map_id, scale=scale)
    r_c, term_c, info_c = task.outcome(s_c, action, nxt_c, goal_c, map_id)
    assert torch.allclose(r_m, r_c, atol=1e-3)
    assert torch.equal(term_m, term_c)
    for k in ("collision", "oob", "success"):
        assert torch.equal(info_m[k], info_c[k])
    assert torch.allclose(info_m["clearance"], info_c["clearance"] * scale, atol=1e-4)
    assert torch.allclose(info_m["goal_dist"], info_c["goal_dist"] * scale, atol=1e-3)
    with pytest.raises(ValueError):
        task.outcome(s_m, action, nxt_m, goal_m, map_id, radius=scale * 0.2, scale=scale)


def test_moving_obstacles_run_on_canonical_time(moving_bank):
    """Obstacle motion slows by sqrt(s): the scaled drone sees the canonical obstacles posed at t / sqrt(s)."""
    g = torch.Generator().manual_seed(2)
    n = 32
    cfg = TaskConfig(range_rate_obs=True)
    task = Task(moving_bank, cfg)
    s_c, _ = random_canonical_states(moving_bank, n, g)
    s_c[:, 3:6] = 0.0
    map_id = torch.randint(0, len(moving_bank), (n,), generator=g)
    t = torch.randint(5, 200, (n,), generator=g)
    scale = 0.25 + 1.9 * torch.rand(n, generator=g)
    ts = scale.rsqrt()
    s_m, goal_m = to_metric(s_c, scale), moving_bank.goals[map_id] * scale[:, None]

    o = task.obs(s_m, goal_m, map_id, t, scale=scale)
    d_now = task.rays(s_c[:, :3], map_id, t * ts)
    d_prev = task.rays(s_c[:, :3], map_id, (t - 1) * ts)
    closing = ((d_prev - d_now) / (moving_bank.dt * ts[:, None] * cfg.range_rate_scale)).clamp(-2, 2)
    assert torch.allclose(o[:, task.obs_layout["rays"]], 1 - d_now / cfg.ray_max, atol=1e-4)
    assert torch.allclose(o[:, task.obs_layout["closing"]], closing, atol=1e-3)

    _, _, info = task.outcome(s_m, torch.zeros(n, 4), s_m, goal_m, map_id, t, freeze_time=True, scale=scale)
    expect = task.clearance(s_c[:, :3], map_id, t * ts) * scale
    assert torch.allclose(info["clearance"], expect, atol=1e-4)


def test_env_places_each_drone_in_its_scaled_world(bank):
    cfg = EmbodimentConfig()
    env = VecQuadEnv(bank, 64, TaskConfig(body_scaling="froude"), seed=3, episode_schedule=True, embodiment=cfg,
                     start_pos_noise=0.0, start_yaw_noise=0.0)
    obs = env.reset(map_ids=torch.arange(64))
    s = env.body_scale
    assert torch.allclose(s, env.bodies.radius / env.task.cfg.drone_radius)
    assert s.min() < 0.5 and s.max() > 1.2  # the drones really differ in size
    assert torch.allclose(env.goal, bank.goals[:64] * s[:, None])
    assert torch.allclose(env.state[:, :3], bank.starts[:64] * s[:, None])
    # The observation is the canonical one: goal distance in reference-drone lengths.
    dist_c = (bank.goals[:64] - bank.starts[:64]).norm(dim=-1)
    assert torch.allclose(obs[:, 3], (dist_c / env.task.cfg.goal_dist_scale).clamp(max=2.0), atol=1e-4)

    out = None
    for _ in range(10):  # hovering, every drone stays put and alive
        out = env.step(torch.tensor([hover_action(), 0, 0, 0]).expand(64, 4))
        assert not out["terminated"].any()
    assert torch.equal(out["scale"], s)
    assert out["radius"] is None


def test_unit_scale_matches_the_unscaled_env(bank):
    """With a drone whose radius equals drone_radius (s = 1), froude and none are the same env."""
    quad = QuadParams(arm_length=0.2 / 1.55)
    kw = dict(seed=4, episode_schedule=True, embodiment=quad)
    a = VecQuadEnv(bank, 16, TaskConfig(), **kw)
    b = VecQuadEnv(bank, 16, TaskConfig(body_scaling="froude"), **kw)
    assert torch.allclose(b.body_scale, torch.ones(16))
    oa, ob = a.reset(), b.reset()
    assert torch.allclose(oa, ob, atol=1e-5)
    g = torch.Generator().manual_seed(0)
    for _ in range(30):
        act = (torch.rand(16, 4, generator=g) * 2 - 1) * 0.3 + torch.tensor([hover_action(), 0, 0, 0])
        x, y = a.step(act), b.step(act)
        assert torch.allclose(x["reward"], y["reward"], atol=1e-4)
        assert torch.allclose(x["obs"], y["obs"], atol=1e-4)


def test_crazyflie_gets_a_small_world(bank):
    env = VecQuadEnv(bank, 4, TaskConfig(body_scaling="froude"), embodiment=CRAZYFLIE)
    env.reset(map_ids=torch.arange(4))
    s = float(env.body_scale[0])
    assert math.isclose(s, CRAZYFLIE.arm_length * 1.55 / 0.2, rel_tol=1e-5)
    assert (env.goal[:, 0] < 19.0 * s + 1e-4).all()  # the arena shrinks with the drone


def test_episode_limit_scales_with_sqrt_s(bank):
    big = QuadParams(arm_length=0.4 / 1.55)  # radius 0.4 m: s = 2
    env = VecQuadEnv(bank, 3, TaskConfig(body_scaling="froude"), embodiment=big, max_steps=10,
                     start_pos_noise=0.0, start_yaw_noise=0.0)
    env.reset(map_ids=torch.arange(3))
    assert torch.equal(env.step_limit, torch.full((3,), 15))  # ceil(10 * sqrt(2))
    hover = torch.tensor([hover_action(), 0, 0, 0]).expand(3, 4)
    for k in range(15):
        out = env.step(hover)
        assert out["truncated"].all() == (k == 14)
    plain = VecQuadEnv(bank, 3, embodiment=big, max_steps=10)
    assert torch.equal(plain.step_limit, torch.full((3,), 10))


def test_rollout_logs_the_metric_world_each_drone_flew(bank):
    from quadnav.core import geometry as geo
    from quadnav.eval import run_episodes

    env = VecQuadEnv(bank, 8, TaskConfig(body_scaling="froude"), seed=1, episode_schedule=True,
                     embodiment=EmbodimentConfig(), max_steps=20, start_pos_noise=0.0, start_yaw_noise=0.0)
    hover = torch.tensor([hover_action(), 0, 0, 0])
    eps = run_episodes(env, lambda obs, e: hover.expand(e.n, 4), torch.arange(8))
    for ep in eps:
        s = ep["body_scale"]
        assert ep["actions"].shape[0] == math.ceil(20 * math.sqrt(s) - 1e-6)  # its own time limit
        assert torch.allclose(torch.as_tensor(ep["states"][0, :3]), torch.as_tensor(ep["start"]), atol=1e-4)
        # The logged clearance (metres) is the distance to the logged (metric) map, minus the drone radius.
        pos = torch.as_tensor(ep["states"][1:, :3], dtype=torch.float32)
        obs = torch.as_tensor(ep["obstacles"])[None].expand(len(pos), -1, -1)
        d = geo.sdf(pos[:, None], obs, tuple(ep["z_range"]))[:, 0] - 0.2 * s
        assert torch.allclose(d, torch.as_tensor(ep["clearance"]), atol=2e-3)


# ---------------------------------------------------------------- per-drone policy rate
SCALED = TaskConfig(body_scaling="froude", policy_rate="scaled")


def test_policy_rate_validation(bank):
    assert TaskConfig().policy_rate == "fixed"
    with pytest.raises(ValueError):
        TaskConfig(policy_rate="scaled")  # needs body scaling
    with pytest.raises(ValueError):
        TaskConfig(body_scaling="froude", policy_rate="fast")
    with pytest.raises(ValueError, match="latency"):
        VecQuadEnv(bank, 2, SCALED, embodiment=EmbodimentConfig(), action_latency=0.02)


def test_scaled_rate_control_period_and_episode_length(bank):
    env = VecQuadEnv(bank, 32, SCALED, seed=2, episode_schedule=True, embodiment=EmbodimentConfig(), max_steps=7)
    env.reset(map_ids=torch.arange(32))
    s = env.body_scale
    assert torch.allclose(env.control_dt, 0.05 * s.sqrt())
    assert torch.equal(env.step_limit, torch.full((32,), 7))  # every step is the same canonical time
    fixed = VecQuadEnv(bank, 4, TaskConfig(body_scaling="froude"), embodiment=EmbodimentConfig())
    assert torch.allclose(fixed.control_dt, torch.full((4,), 0.05))


def _falling(bank, task_cfg, arm):
    quad = QuadParams(arm_length=arm, drag=0.0, motor_tau=0.0)  # no drag, instant motors: pure Froude similarity
    env = VecQuadEnv(bank, 1, task_cfg, embodiment=quad, start_pos_noise=0.0, start_yaw_noise=0.0)
    env.reset(map_ids=torch.tensor([0]))
    for _ in range(8):
        env.step(torch.tensor([[-1.0, 0.0, 0.0, 0.0]]))  # motors off: free fall
    return to_canonical(env.state, env.body_scale), env


def test_scaled_rate_makes_drones_of_every_size_fall_alike(bank):
    """Froude similarity: with the control period scaled by sqrt(s), a 4x larger drone falls 4x as far per
    step, so in canonical units small and large drones follow the same trajectory step for step."""
    small, e1 = _falling(bank, SCALED, 0.05)
    large, e2 = _falling(bank, SCALED, 0.30)
    assert float(e2.body_scale / e1.body_scale) == pytest.approx(6.0)
    assert torch.allclose(small[:, :6], large[:, :6], atol=1e-4)
    small_f, _ = _falling(bank, TaskConfig(body_scaling="froude"), 0.05)  # fixed rate: not similar
    large_f, _ = _falling(bank, TaskConfig(body_scaling="froude"), 0.30)
    assert not torch.allclose(small_f[:, :6], large_f[:, :6], atol=1e-2)


def test_scaled_rate_poses_obstacles_on_the_step_clock(moving_bank):
    """With a scaled policy rate, env step t is canonical time t * dt for every drone."""
    g = torch.Generator().manual_seed(3)
    n = 16
    task = Task(moving_bank, replace_cfg(SCALED, range_rate_obs=True))
    s_c, _ = random_canonical_states(moving_bank, n, g)
    map_id = torch.randint(0, len(moving_bank), (n,), generator=g)
    t = torch.randint(5, 200, (n,), generator=g)
    scale = 0.25 + 1.9 * torch.rand(n, generator=g)
    s_m, goal_m = to_metric(s_c, scale), moving_bank.goals[map_id] * scale[:, None]
    canonical = Task(moving_bank, TaskConfig(range_rate_obs=True))
    assert torch.allclose(task.obs(s_m, goal_m, map_id, t, scale=scale),
                          canonical.obs(s_c, moving_bank.goals[map_id], map_id, t), atol=1e-3)


def replace_cfg(cfg, **kw):
    import dataclasses
    return dataclasses.replace(cfg, **kw)


def test_rollout_logs_each_drones_control_period(bank):
    from quadnav.eval import run_episodes, summarize

    env = VecQuadEnv(bank, 6, SCALED, seed=1, episode_schedule=True, embodiment=EmbodimentConfig(), max_steps=5,
                     start_pos_noise=0.0, start_yaw_noise=0.0)
    hover = torch.tensor([hover_action(), 0, 0, 0])
    eps = run_episodes(env, lambda obs, e: hover.expand(e.n, 4), torch.arange(6))
    for ep in eps:
        assert len(ep["actions"]) == 5
        assert ep["dt"] == pytest.approx(0.05 * math.sqrt(ep["body_scale"]), rel=1e-5)
    assert summarize(eps)["episodes"] == 6
