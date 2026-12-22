"""VecQuadEnv / Task with cross-embodiment: parity with the preset path, reproducibility, layout, radius."""

import math

import pytest
import torch

from quadnav.core import embodiment as emb
from quadnav.core.dynamics import CRAZYFLIE, FPV5, HUMMINGBIRD, Randomization
from quadnav.core.embodiment import C_MAX, GRAVITY, EmbodimentConfig, to_quadrotor_action
from quadnav.core.quad_env import HIDDEN_DIM, KNOWN_CONTEXT_DIM, VecQuadEnv
from quadnav.core.quadrotor import QuadParams
from quadnav.core.task import TaskConfig
from quadnav.suites import get_suite


@pytest.fixture(scope="module")
def bank():
    return get_suite("Forest").load_split("in_dist")


def _random_actions(n, steps, twr, seed=0):
    g = torch.Generator().manual_seed(seed)
    c_hi = min(C_MAX, 0.95 * twr * GRAVITY)
    out = []
    for _ in range(steps):
        c = GRAVITY + (c_hi - GRAVITY) * (2 * torch.rand(n, 1, generator=g) - 1) * 0.8
        out.append(torch.cat([2 * c / C_MAX - 1, 0.4 * (2 * torch.rand(n, 3, generator=g) - 1)], -1))
    return out


def test_fixed_preset_matches_the_preset_env(bank):
    """embodiment=CRAZYFLIE flies, scores and observes exactly like quad_params=CRAZYFLIE (same radius)."""
    n = 32
    radius = CRAZYFLIE.arm_length * 1.55  # what Bodies.from_params assigns
    ref = VecQuadEnv(bank, n, TaskConfig(drone_radius=radius), CRAZYFLIE, seed=3, episode_schedule=True)
    env = VecQuadEnv(bank, n, TaskConfig(), CRAZYFLIE, seed=3, episode_schedule=True, embodiment=CRAZYFLIE)
    o_ref, o = ref.reset(), env.reset()
    ctx = env.task.obs_layout["context"]
    assert torch.allclose(o[:, :ctx.start], o_ref, atol=1e-5)
    resets = 0
    for a in _random_actions(n, 80, CRAZYFLIE.thrust_to_weight):
        r_ref, r = ref.step(to_quadrotor_action(a, CRAZYFLIE)), env.step(a)
        assert torch.equal(r["terminated"], r_ref["terminated"])
        assert torch.allclose(r["next_state"], r_ref["next_state"], atol=1e-4, rtol=1e-4)
        assert torch.allclose(r["reward"], r_ref["reward"], atol=1e-3)
        assert torch.allclose(r["obs"][:, :ctx.start], r_ref["obs"], atol=1e-3)
        resets += int(r["terminated"].sum() + r["truncated"].sum())
    assert resets > 0  # the comparison went through resets


def test_bodies_follow_the_episode_schedule(bank):
    cfg = EmbodimentConfig()
    a = VecQuadEnv(bank, 16, seed=5, episode_schedule=True, embodiment=cfg)
    b = VecQuadEnv(bank, 16, seed=5, episode_schedule=True, embodiment=cfg)
    c = VecQuadEnv(bank, 16, seed=6, episode_schedule=True, embodiment=cfg)
    a.reset(), b.reset(), c.reset()
    assert torch.equal(a.bodies.mass, b.bodies.mass)
    assert not torch.equal(a.bodies.mass, c.bodies.mass)
    first = a.bodies.arm.clone()
    # Reset half of the slots: only those get new drones, and both envs agree.
    idx = torch.arange(0, 16, 2)
    a._reset_idx(idx), b._reset_idx(idx)
    assert torch.equal(a.bodies.arm, b.bodies.arm)
    assert (a.bodies.arm[idx] != first[idx]).all()
    assert torch.equal(a.bodies.arm[1::2], first[1::2])


def test_context_block(bank):
    env = VecQuadEnv(bank, 8, seed=0, embodiment=EmbodimentConfig())
    o = env.reset()
    sl = env.task.obs_layout["context"]
    assert sl.stop == env.obs_dim and sl.stop - sl.start == KNOWN_CONTEXT_DIM
    assert torch.allclose(o[:, sl], env.bodies.known_context())
    priv = VecQuadEnv(bank, 8, seed=0, embodiment=EmbodimentConfig(), privileged_body=True)
    assert priv.reset().shape[1] == env.obs_dim + HIDDEN_DIM
    # The other slices did not move.
    plain = VecQuadEnv(bank, 8, seed=0)
    assert all(env.task.obs_layout[k] == v for k, v in plain.task.obs_layout.items())


def test_terminal_obs_keeps_the_old_drone(bank):
    """At a reset, next_obs describes the drone that finished, obs the new one."""
    env = VecQuadEnv(bank, 64, seed=1, episode_schedule=True, embodiment=EmbodimentConfig(), max_steps=3)
    env.reset()
    sl = env.task.obs_layout["context"]
    before = env.bodies.known_context().clone()
    for _ in range(3):
        out = env.step(env.hover_action.expand(64, 4))
    assert out["truncated"].all()
    assert torch.allclose(out["next_obs"][:, sl], before)
    assert torch.allclose(out["obs"][:, sl], env.bodies.known_context())
    assert torch.allclose(out["body_context"], before)


def test_per_env_radius(bank):
    env = VecQuadEnv(bank, 4, seed=0)
    env.reset()
    pos, mid = env.state[:, 0:3], env.map_id
    r = torch.tensor([0.05, 0.1, 0.3, 0.5])
    d0 = env.task.clearance(pos, mid)
    assert torch.allclose(env.task.clearance(pos, mid, radius=r), d0 + env.task.cfg.drone_radius - r)


def test_random_drones_fly_without_blowups(bank):
    env = VecQuadEnv(bank, 256, seed=2, episode_schedule=True, embodiment=EmbodimentConfig())
    env.reset()
    g = torch.Generator().manual_seed(0)
    for _ in range(100):
        a = env.hover_action + 0.2 * (2 * torch.rand(256, 4, generator=g) - 1)
        out = env.step(a)
        assert torch.isfinite(out["obs"]).all() and torch.isfinite(out["reward"]).all()


def test_invalid_combinations(bank):
    with pytest.raises(ValueError):
        VecQuadEnv(bank, 2, embodiment=EmbodimentConfig(), randomization=Randomization(mass=(0.9, 1.1)))
    with pytest.raises(ValueError):
        VecQuadEnv(bank, 2, privileged_body=True)
    env = VecQuadEnv(bank, 2, embodiment=EmbodimentConfig())
    env.reset()
    with pytest.raises(ValueError):
        env.task.obs(env.state, env.goal, env.map_id, env.steps)  # context missing


# ---------------------------------------------------------------- every drone must be flyable
def _suite_drones():
    suite = get_suite("CrossEmbodiment")
    drones = {name: suite.load_drones(name) for name in suite.test_splits}
    drones["train"] = emb.sample_bodies(2000, suite.embodiment, torch.Generator().manual_seed(0))
    return drones


@pytest.mark.parametrize("split", ["train", *get_suite("CrossEmbodiment").test_splits])
def test_drones_hover_and_settle_after_a_rate_step(split):
    """At the integration step the suite really uses for each drone (0.05 sqrt(s) s, 5 substeps):
    no drift at the shared hover action, and a roll-rate step settles within 0.5 s without ringing."""
    b = _suite_drones()[split]
    n, h = len(b), 0.01 * (b.radius / TaskConfig().drone_radius).sqrt()
    quad = emb.EmbodiedQuadrotor(dt=0.01, substeps=1)
    hover = torch.tensor([emb.hover_action(), 0.0, 0.0, 0.0]).expand(n, 4)
    x = emb.hover_state(b, torch.zeros(n, 3))
    for _ in range(200):
        x = quad.step(x, hover, b, dt=h)
    payload = b.mass / b.mass_nominal  # above 1: heavier than the controller assumes, so it sinks
    assert split != "payload" or (payload > 1.1).all()
    assert (x[payload > 1.1, 2] < -0.1).all()
    assert (x[payload < 1 + 1e-6, :3].norm(dim=-1) < 1e-3).all()
    assert split in ("train", "payload") or (payload < 1 + 1e-6).all()

    x = emb.hover_state(b, torch.zeros(n, 3))
    step = hover.clone()
    step[:, 1] = 0.3
    ratio = []
    for _ in range(int(0.7 / float(h.min())) + 1):
        x = quad.step(x, step, b, dt=h)
        ratio.append(x[:, 10] / (0.3 * emb.MAX_RATE[0]))
    ratio = torch.stack(ratio, 1)
    t = torch.arange(1, ratio.shape[1] + 1)[None] * h[:, None]
    assert ratio[t <= 0.7].max() < 1.25  # overshoot
    assert (ratio[(t >= 0.5) & (t <= 0.7)] - 1).abs().max() < 0.05  # settled


@pytest.mark.parametrize("split", ["train", *get_suite("CrossEmbodiment").test_splits])
def test_hidden_params_are_finite_and_roughly_unit_scaled(split):
    b = _suite_drones()[split]
    for v in (b.hidden_params(), b.known_context()):
        assert v.isfinite().all() and v.abs().max() < 5


def test_hidden_params_without_drag():
    assert emb.fixed_bodies(QuadParams(drag=0.0, motor_tau=0.03), 2).hidden_params().isfinite().all()


def test_training_range_covers_the_real_presets():
    """Each real drone lies inside every sampled range (log-normal laws: within the 2 sd clip)."""
    cfg = EmbodimentConfig()
    inside = lambda v, r: r[0] * (1 - 1e-6) <= v <= r[1] * (1 + 1e-6)
    for p in (CRAZYFLIE, FPV5, HUMMINGBIRD):
        L, m, (jx, jy, jz) = p.arm_length, p.mass, p.inertia
        assert inside(L, cfg.arm)
        assert abs(math.log(m / (cfg.mass_coeff * L ** cfg.mass_exp))) <= 2 * cfg.mass_sigma
        assert abs(math.log(jx / (cfg.inertia_coeff * m * L ** 2))) <= 2 * cfg.inertia_sigma
        assert inside(jy / jx, cfg.inertia_y_ratio) and inside(p.thrust_to_weight, cfg.thrust_to_weight)
        assert inside(p.motor_tau, cfg.motor_tau) and inside(p.rate_kp[0] * p.motor_tau, cfg.rate_kp_tau)
        assert inside(p.torque_coeff / L, cfg.torque_coeff_per_arm)
        assert inside(p.drag[0] / m, cfg.drag_per_mass) and inside(p.drag[2] / p.drag[0], cfg.drag_z_ratio)
        assert inside(jz / jx, cfg.inertia_z_ratio)
