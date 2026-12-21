"""Phase 3 dynamics: motor model, rotor actions, presets, drag, wind, latency, randomization, sensor noise."""

import math
from dataclasses import replace

import pytest
import torch

import quadnav
from quadnav import Dynamics, QuadParams, Quadrotor, Randomization, SensorNoise, Wind
from quadnav.core.dynamics import CRAZYFLIE, FPV5, HUMMINGBIRD, PRESETS, dynamics_name
from quadnav.core.quadrotor import SCALE_KEYS, mixer_matrix, sim_to_state

BODIES = {"default": QuadParams(), "crazyflie": CRAZYFLIE, "fpv5": FPV5, "hummingbird": HUMMINGBIRD}


def run(quad, x, action, seconds, **kw):
    for _ in range(round(seconds / quad.p.dt)):
        x = quad.step(x, action, **kw)
    return x


def open_env(n=4, **kw):
    """Open suite, test split: fixed starts, no obstacles."""
    env = quadnav.make("QuadNav-Open-v1", num_envs=n, split="in_dist", **kw)
    env.reset(torch.arange(n) % len(env.maps))
    return env


# ---------------------------------------------------------------------------
# Quadrotor model.
# ---------------------------------------------------------------------------

def test_general_path_matches_the_v1_path():
    """Unit scales force the general code path; it must reproduce the original dynamics."""
    quad = Quadrotor(QuadParams())
    torch.manual_seed(0)
    x = quad.hover_state(64, torch.randn(64, 3))
    ones = {k: torch.ones(64) for k in SCALE_KEYS}
    xa, xb = x, x
    for _ in range(10):
        a = torch.rand(64, 4) * 2 - 1
        xa, xb = quad.step(xa, a), quad.step(xb, a, scale=ones)
    assert torch.allclose(xa, xb, atol=1e-5)


@pytest.mark.parametrize("name", list(BODIES))
@pytest.mark.parametrize("mode", ["ctbr", "rotor"])
def test_every_preset_hovers(name, mode):
    p = replace(BODIES[name], action_mode=mode)
    quad = Quadrotor(p)
    x0 = quad.hover_state(1, torch.tensor([[0.0, 0.0, 2.0]]))
    x = run(quad, x0, quad.hover_command[None], 3.0)
    assert (x[:, 0:3] - x0[:, 0:3]).abs().max() < 0.01
    assert x.shape[1] == (17 if p.motor_model else 13)


def test_motor_lag_is_first_order():
    p = replace(CRAZYFLIE, action_mode="rotor")
    quad = Quadrotor(p)
    x = quad.hover_state(1, torch.tensor([[0.0, 0.0, 2.0]]))
    f0, f_max = x[0, 13].item(), p.max_thrust / 4
    x = quad.step(x, torch.ones(1, 4))  # all motors to full thrust
    frac = (x[0, 13:17] - f0) / (f_max - f0)
    assert torch.allclose(frac, torch.full((4,), 1 - math.exp(-p.dt / p.motor_tau)), atol=1e-4)


def test_mixer_signs_and_inverse():
    a = mixer_matrix(0.1, 0.02)
    assert torch.allclose(a @ torch.linalg.inv(a), torch.eye(4, dtype=torch.float64), atol=1e-12)
    quad = Quadrotor(replace(FPV5, action_mode="rotor", motor_tau=0.0))
    h = FPV5.hover_action
    cases = {  # motors 0 front-left, 1 rear-left, 2 rear-right, 3 front-right
        (0, 1): (0, 1.0),   # left motors up -> positive roll torque
        (0, 3): (1, -1.0),  # front motors up -> negative pitch torque (nose up)
        (0, 2): (2, -1.0),  # CCW motors up -> negative yaw reaction torque
    }
    for motors, (axis, sign) in cases.items():
        a = torch.full((1, 4), h)
        a[0, list(motors)] += 0.1
        w = quad.step(quad.hover_state(1), a)[0, 10:13]
        assert math.copysign(1.0, w[axis].item()) == sign and w[axis].abs() > 10 * w.abs().sum() / 100


def test_motor_lag_slows_the_rate_response():
    fast, slow = Quadrotor(QuadParams()), Quadrotor(replace(QuadParams(), motor_tau=0.05))
    a = torch.tensor([[QuadParams().hover_action, 0.5, 0.0, 0.0]])
    wf = fast.step(fast.hover_state(1), a)[0, 10]
    ws = slow.step(slow.hover_state(1), a)[0, 10]
    assert 0 < ws < wf
    ws_late = run(slow, slow.hover_state(1), a, 1.0)[0, 10]
    assert abs(ws_late - 3.0) < 0.1  # settles at the commanded 0.5 * 6 rad/s


def test_isotropic_tuple_drag_equals_scalar_and_body_frame_drag():
    torch.manual_seed(1)
    q_scalar, q_tuple = Quadrotor(QuadParams(drag=0.3)), Quadrotor(QuadParams(drag=(0.3, 0.3, 0.3)))
    x = q_scalar.hover_state(16, torch.randn(16, 3))
    x[:, 3:6] = torch.randn(16, 3)
    a = torch.rand(16, 4) * 2 - 1
    assert torch.allclose(run(q_scalar, x, a, 0.5), run(q_tuple, x, a, 0.5), atol=1e-5)

    # Drag only along body x: a level drone yawed by 90 degrees keeps its world-x velocity.
    quad = Quadrotor(QuadParams(drag=(0.5, 0.0, 0.0)))
    hover = torch.tensor([[QuadParams().hover_action, 0.0, 0.0, 0.0]])
    for yaw, decays in ((0.0, True), (math.pi / 2, False)):
        x = quad.hover_state(1, torch.tensor([[0.0, 0.0, 2.0]]), torch.tensor([yaw]))
        x[:, 3] = 1.0
        vx = run(quad, x, hover, 1.0)[0, 3].item()
        assert (abs(vx - math.exp(-0.5)) < 0.02) if decays else (abs(vx - 1.0) < 1e-3)


def test_drone_drifts_with_steady_wind():
    quad = Quadrotor(QuadParams())
    x = quad.hover_state(1, torch.tensor([[0.0, 0.0, 2.0]]))
    wind = torch.tensor([[2.0, -1.0, 0.0]])
    x = run(quad, x, torch.tensor([[QuadParams().hover_action, 0, 0, 0]]), 25.0, wind=wind)
    assert torch.allclose(x[0, 3:6], wind[0], atol=0.05)  # drag vanishes once it moves with the air


# ---------------------------------------------------------------------------
# Env-level options.
# ---------------------------------------------------------------------------

def test_action_latency_shifts_the_response():
    p = QuadParams()
    lag = quadnav.make("QuadNav-Open-v1", split="in_dist", dynamics=Dynamics(action_latency=0.02))._lag
    assert lag == [1, 1, 0, 0, 0]  # 20 ms = the first two 10 ms substeps use the previous action

    envs = {L: open_env(1, dynamics=Dynamics(action_latency=L)) for L in (0.0, p.dt)}
    hover = torch.tensor([[p.hover_action, 0, 0, 0]])
    roll = torch.tensor([[p.hover_action, 0.5, 0, 0]])
    rates = {L: [] for L in envs}
    for k in range(6):
        for L, env in envs.items():
            rates[L].append(env.step(hover if k < 2 else roll)["next_state"][0, 12].item())
    assert rates[p.dt][2] == pytest.approx(0.0, abs=1e-6)  # the roll command has not arrived yet
    assert rates[p.dt][3:] == pytest.approx(rates[0.0][2:5], abs=1e-4)


def test_randomization_per_episode_and_reproducible():
    rnd = Randomization(mass=(0.8, 1.2), thrust=(0.9, 1.1), motor_tau=(0.5, 1.5))
    dyn = Dynamics(replace(QuadParams(), motor_tau=0.03), randomization=rnd)
    make = lambda: quadnav.make("QuadNav-Open-v1", num_envs=64, num_maps=1, dynamics=dyn)
    a, b = make(), make()
    a.reset(), b.reset()
    m = a.scale["mass"].clone()
    assert (m >= 0.8).all() and (m <= 1.2).all() and m.std() > 0.05
    assert torch.equal(a.scale["inertia"], torch.ones(64))  # range (1, 1)
    assert torch.equal(m, b.scale["mass"])
    # The episode schedule draws the parameters: slot i's j-th episode gets the same ones
    # whatever the agent did before. Replay a's episode counts on b by resetting slots.
    for _ in range(40):
        a.step(torch.rand(64, 4) * 2 - 1)
    assert (a.episode_count > 1).any()
    for i in range(64):
        for _ in range(int(a.episode_count[i]) - int(b.episode_count[i])):
            b._reset_idx(torch.tensor([i]))
    assert torch.equal(a.scale["mass"], b.scale["mass"]) and not torch.equal(a.scale["mass"], m)


def test_heavier_drone_sinks_at_the_nominal_hover_command():
    dyn = Dynamics(randomization=Randomization(mass=(1.3, 1.3)))
    env = open_env(2, dynamics=dyn)
    z0 = env.state[:, 2].clone()
    for _ in range(10):
        env.step(env.hover_action.expand(2, 4))
    assert (env.state[:, 2] < z0 - 0.1).all()


def test_wind_per_episode_and_gusts():
    env = open_env(256, dynamics=Dynamics(wind=Wind(speed=(1.0, 3.0), gust_std=0.5, gust_tau=1.0)))
    speed = env.wind_mean.norm(dim=-1)
    assert (speed >= 1.0).all() and (speed <= 3.0).all() and (env.wind_mean[:, 2] == 0).all()
    g0 = env.gust.clone()
    env.step(env.hover_action.expand(256, 4))
    assert 0.35 < env.gust[:, 0].std() < 0.65  # stationary std
    corr = torch.corrcoef(torch.stack([g0[:, 0], env.gust[:, 0]]))[0, 1]
    assert corr > 0.9  # exp(-dt / tau) = 0.95 per step


def test_sensor_noise_changes_obs_but_not_the_physics():
    noisy = open_env(512, dynamics=Dynamics(sensor_noise=SensorNoise(vel=0.3, ray=0.1)))
    clean = open_env(512)
    a = clean.hover_action.expand(512, 4)
    on, oc = noisy.step(a), clean.step(a)
    assert torch.equal(on["next_state"], oc["next_state"]) and torch.equal(on["reward"], oc["reward"])
    dv = (on["next_obs"][:, 4:7] - oc["next_obs"][:, 4:7]) * clean.task.cfg.vel_scale
    assert abs(dv.std().item() - 0.3) < 0.03
    assert not torch.equal(on["next_obs"][:, 16:], oc["next_obs"][:, 16:])
    dropped = open_env(4, dynamics=Dynamics(sensor_noise=SensorNoise(ray_dropout=1.0)))
    assert (dropped.obs[:, 16:] == 0).all()  # every ray reads "no hit"


def test_noise_and_wind_do_not_change_the_episode_schedule():
    dyn = PRESETS["default-realistic"]
    a = quadnav.make("QuadNav-Forest-v1", num_envs=8, num_maps=4, seed=3)
    b = quadnav.make("QuadNav-Forest-v1", num_envs=8, num_maps=4, seed=3, dynamics=dyn)
    a.reset(), b.reset()
    assert torch.equal(a.map_id, b.map_id) and torch.allclose(a.state, b.state)


# ---------------------------------------------------------------------------
# API.
# ---------------------------------------------------------------------------

def test_presets_and_make():
    assert set(PRESETS) == {f"{b}{s}" for b in BODIES for s in ("", "-realistic")}
    assert PRESETS["default"].is_default and dynamics_name(Dynamics()) == "default"
    env = quadnav.make("QuadNav-Forest-v1", num_envs=2, split="in_dist", dynamics="crazyflie")
    assert env.quad.p == CRAZYFLIE and env.dynamics == PRESETS["crazyflie"] and env.x.shape[1] == 17
    assert quadnav.make("QuadNav-Forest-v1", num_envs=1, split="in_dist").dynamics.is_default
    env = quadnav.make("QuadNav-Open-v1", num_envs=2, split="in_dist", dynamics=replace(FPV5, action_mode="rotor"))
    assert env.thrust_dims.all() and torch.allclose(env.hover_action, torch.full((4,), FPV5.hover_action))
    with pytest.raises(ValueError, match="unknown dynamics preset"):
        quadnav.get_dynamics("jetliner")
    with pytest.raises(ValueError, match="action_mode"):
        QuadParams(action_mode="pwm")


def test_realistic_presets_run_with_moving_obstacles():
    for name in ("crazyflie-realistic", "fpv5-realistic", "hummingbird-realistic"):
        env = quadnav.make("QuadNav-Dynamic-v1", num_envs=8, split="fast", dynamics=name)
        env.reset(torch.arange(8))
        for _ in range(20):
            out = env.step(torch.rand(8, 4) * 2 - 1)
        assert out["obs"].isfinite().all() and out["obs"].shape == (8, env.obs_dim)
        assert sim_to_state(env.x).isfinite().all()


def test_protocol_records_dynamics():
    from quadnav.eval import aggregate, evaluate_suite

    hover = lambda obs, env: env.hover_action.expand(env.n, 4)
    r = evaluate_suite(hover, "Open", episodes=2, dynamics="crazyflie")
    assert r["dynamics"] == "crazyflie" and r["suite_dynamics"] is False
    own = evaluate_suite(hover, "Open", episodes=2)
    assert own["dynamics"] == "default" and own["suite_dynamics"] is True
    rows = aggregate([{**r, "seed": s, "partial": False} for s in range(5)])
    assert rows[0]["dynamics"] == "crazyflie" and not rows[0]["valid"]  # not the suite's own dynamics


def test_scripted_controller_needs_ctbr():
    from baselines.scripted import ScriptedController

    with pytest.raises(ValueError, match="ctbr"):
        ScriptedController(replace(QuadParams(), action_mode="rotor"))
