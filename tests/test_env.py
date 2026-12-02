import numpy as np
import torch

from quadnav.core import geometry as geo
from quadnav.core.forest import ForestConfig, MapBank
from quadnav.core.quad_env import VecQuadEnv

from baselines.scripted import ScriptedController

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def bank_from_rows(rows_per_map, start, goal, cfg=ForestConfig()):
    obs = np.stack([geo.pad_obstacles(r, cfg.max_obstacles) for r in rows_per_map])
    m = len(rows_per_map)
    return MapBank(obs, np.tile(start, (m, 1)), np.tile(goal, (m, 1)), cfg.z_range, (cfg.x_range, cfg.y_range), DEVICE)


def test_parity_with_task_functions():
    bank = MapBank.generate(ForestConfig(), 4, seed=3, device=DEVICE)
    env = VecQuadEnv(bank, 16, seed=0)
    env.reset()
    torch.manual_seed(0)
    for _ in range(30):
        a = torch.rand(16, 4, device=DEVICE) * 2 - 1
        out = env.step(a)
        r, term, _ = env.task.outcome(out["state"], out["action"], out["next_state"], out["goal"], out["map_id"])
        assert torch.allclose(r, out["reward"])
        assert torch.equal(term, out["terminated"])
        obs = env.task.obs(out["next_state"], out["goal"], out["map_id"])
        assert torch.allclose(obs, out["next_obs"])
    assert out["obs"].shape == (16, env.obs_dim)


def test_scripted_reaches_goal_in_empty_map():
    bank = bank_from_rows([[]], np.array([1.0, 0.0, 2.0]), np.array([19.0, 1.0, 2.5]))
    env = VecQuadEnv(bank, 4, start_pos_noise=0.0, seed=0)
    env.reset()
    ctrl = ScriptedController()
    for _ in range(env.max_steps):
        out = env.step(ctrl(env.state, env.goal))
        if out["episode"] is not None:
            assert out["episode"]["success"].all(), out["episode"]
            return
    raise AssertionError("never finished")


def test_scripted_crashes_into_wall():
    wall = geo.make_obstacle("box", [10.0, 0.0, 2.0], [0.3, 6.0, 2.5])
    bank = bank_from_rows([[wall]], np.array([1.0, 0.0, 2.0]), np.array([19.0, 0.0, 2.0]))
    env = VecQuadEnv(bank, 2, start_pos_noise=0.0, seed=0)
    env.reset()
    ctrl = ScriptedController()
    for _ in range(env.max_steps):
        out = env.step(ctrl(env.state, env.goal))
        if out["episode"] is not None:
            assert out["episode"]["collision"].all()
            assert (out["next_state"][:, 0] > 9.0).all()
            return
    raise AssertionError("never finished")


def test_fast_segment_checks():
    """A 0.6 m step that passes through the goal or a thin obstacle must be caught."""
    from quadnav.core.quadrotor import sim_to_state, Quadrotor

    thin = geo.make_obstacle("cylinder", [5.0, 0.0, 2.0], [0.05, 0.05, 2.0])
    bank = bank_from_rows([[thin]], np.array([1.0, 0.0, 2.0]), np.array([10.0, 0.0, 2.0]))
    env = VecQuadEnv(bank, 2)
    quad = Quadrotor(device=DEVICE)
    x = quad.hover_state(2, torch.tensor([[4.65, 0.0, 2.0], [9.7, 0.3, 2.0]], device=DEVICE))
    s = sim_to_state(x)
    s2 = s.clone()
    s2[:, 0] += 0.7  # end points: x=5.35 (past the trunk, clearance > 0) and x=10.4 (past the goal)
    a = torch.zeros(2, 4, device=DEVICE)
    m = torch.zeros(2, dtype=torch.long, device=DEVICE)
    _, term, info = env.task.outcome(s, a, s2, bank.goals[m], m)
    assert info["collision"][0] and not info["success"][0]
    assert info["success"][1] and not info["collision"][1]
    assert term.all()
