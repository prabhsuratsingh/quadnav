"""Moving obstacles: analytic motion, time-aware task geometry, episode schedule, MBPO rollouts."""

import math

import numpy as np
import torch

from quadnav.core import geometry as geo
from quadnav.core.forest import ForestConfig, MapBank
from quadnav.core.motion import MotionConfig
from quadnav.core.quad_env import VecQuadEnv
from quadnav.core.quadrotor import QuadParams, Quadrotor, sim_to_state
from quadnav.core.task import Task, TaskConfig

from baselines.common.replay_buffer import ReplayBuffer
from baselines.dynamics.ensemble import EnsembleDynamics
from baselines.mbpo.mbpo import MBPO, MBPOConfig
from baselines.sac.sac import SAC

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPIN = (ForestConfig(shape_mix={"box": 0.5, "capsule": 0.25, "ellipsoid": 0.25}, box_half_x=(0.8, 1.8),
                     box_half_y=(0.1, 0.25), density=0.08), MotionConfig(mode="spin"))
MOVE = (ForestConfig(shape_mix={"cylinder": 0.3, "box": 0.2, "sphere": 0.2, "ellipsoid": 0.15, "capsule": 0.15},
                     density=0.12), MotionConfig(mode="move", translate_amplitude=(1.0, 1.0, 0.6)))


def bank_of(spec, n=6, seed=0):
    return MapBank.generate(spec[0], n, seed=seed, device=DEVICE, motion=spec[1])


def poses(bank, t):
    ids = torch.arange(len(bank), device=DEVICE)
    return bank.obstacles_at(ids, torch.full((len(bank),), float(t), device=DEVICE))


def test_static_bank_ignores_time():
    bank = MapBank.generate(ForestConfig(), 3, seed=0, device=DEVICE)
    assert not bank.dynamic
    ids = torch.arange(3, device=DEVICE)
    assert torch.equal(bank.obstacles_at(ids, torch.full((3,), 50.0, device=DEVICE)), bank.obstacles[ids])


def test_motion_is_deterministic_per_seed():
    a, b = bank_of(MOVE, 3, seed=4), bank_of(MOVE, 3, seed=4)
    assert torch.equal(a.obstacles, b.obstacles)
    for k in a.motion:
        assert torch.equal(a.motion[k], b.motion[k])
    assert torch.equal(poses(a, 77), poses(b, 77))


def test_spin_keeps_centre_and_rotates_about_vertical():
    bank = bank_of(SPIN)
    active = bank.obstacles[..., geo.I_ACTIVE] > 0.5
    p0 = poses(bank, 0)
    R0 = bank.obstacles[..., geo.I_ROT].unflatten(-1, (3, 3))
    for t in (7, 40, 133):
        pt = poses(bank, t)
        assert torch.allclose(pt[..., geo.I_CENTER], bank.obstacles[..., geo.I_CENTER])
        assert torch.equal(pt[..., geo.I_HALF], p0[..., geo.I_HALF])
        Rt = pt[..., geo.I_ROT].unflatten(-1, (3, 3))[active]
        delta = Rt @ R0[active].transpose(-1, -2)  # world-frame rotation applied since t = 0
        ez = torch.tensor([0.0, 0.0, 1.0], device=DEVICE)
        assert torch.allclose(delta @ ez, ez.expand_as(delta[..., 0]), atol=1e-5)
        assert torch.allclose(Rt @ Rt.transpose(-1, -2), torch.eye(3, device=DEVICE).expand_as(Rt), atol=1e-5)
    moved = (poses(bank, 40)[..., geo.I_ROT] - bank.obstacles[..., geo.I_ROT]).abs().amax(-1)[active]
    assert (moved > 1e-2).float().mean() > 0.9  # (almost) every obstacle visibly rotates


def test_moving_obstacles_stay_bounded_and_under_speed_cap():
    forest, motion = MOVE
    bank = bank_of(MOVE)
    active = bank.obstacles[..., geo.I_ACTIVE] > 0.5
    reach = bank.motion["amp"].abs().sum(-2)  # [M, O, 3]
    ts = torch.arange(0, 600, 1.0)
    centres = torch.stack([poses(bank, t)[..., geo.I_CENTER] for t in ts])  # [T, M, O, 3]
    disp = (centres - bank.obstacles[..., geo.I_CENTER]).abs()
    assert (disp[..., :2] <= reach[..., :2] + 1e-4).all()
    assert (centres[..., 2] >= forest.z_range[0]).all() and (centres[..., 2] <= forest.z_range[1]).all()
    speed = (centres[1:] - centres[:-1]).norm(dim=-1) / motion.dt
    assert speed[:, active].max() <= motion.max_speed + 1e-3
    assert speed[:, active].max() > 0.3 * motion.max_speed  # they do move


def test_swept_obstacles_never_enter_start_or_goal_zone():
    for forest, motion in (MOVE, SPIN):
        bank = bank_of((forest, motion))
        g = torch.Generator(device="cpu").manual_seed(0)
        r = (forest.clear_radius - 0.05) * torch.rand(400, generator=g).sqrt()
        a = torch.rand(400, generator=g) * 2 * math.pi
        z = forest.z_range[0] + torch.rand(400, generator=g) * (forest.z_range[1] - forest.z_range[0])
        disc = torch.stack([r * torch.cos(a), r * torch.sin(a), z], -1).to(DEVICE)  # points of the clear cylinder
        for t in range(0, 400, 7):
            p = poses(bank, t)
            for end in (bank.starts, bank.goals):
                pts = disc[None] + torch.cat([end[:, :2], torch.zeros_like(end[:, 2:])], -1)[:, None]
                assert (geo.obstacle_sdf(pts, p) > 0).all()


def single_mover_bank(start=(11.0, 0.0, 2.0)):
    """One sphere (r = 0.5) oscillating along x: centre x = 10 + sin(2 pi 0.25 s), at x = 11 after 1 s (step 20)."""
    obstacles = geo.pad_obstacles([geo.make_obstacle("sphere", [10.0, 0.0, 2.0], [0.5, 0.5, 0.5])], 4)
    motion = {
        "omega": np.zeros(4, np.float32),
        "axis": np.tile(np.array([0, 0, 1], np.float32), (4, 1)),
        "amp": np.zeros((4, 1, 3), np.float32),
        "freq": np.zeros((4, 1, 3), np.float32),
        "phase": np.zeros((4, 1, 3), np.float32),
    }
    motion["amp"][0, 0, 0], motion["freq"][0, 0, 0] = 1.0, 0.25
    goal = (19.0, 0.0, 2.0)
    return MapBank(obstacles[None], np.array([start], np.float32), np.array([goal], np.float32), (0.0, 4.0),
                   ((0.0, 20.0), (-5.0, 5.0)), DEVICE, motion={k: v[None] for k, v in motion.items()})


def test_obstacle_hitting_a_hovering_drone_is_a_collision():
    bank = single_mover_bank()
    task = Task(bank)
    quad = Quadrotor(QuadParams(), DEVICE)
    s = sim_to_state(quad.hover_state(1, torch.tensor([[11.0, 0.0, 2.0]], device=DEVICE)))
    a = torch.zeros(1, 4, device=DEVICE)
    m = torch.zeros(1, dtype=torch.long, device=DEVICE)
    _, term0, info0 = task.outcome(s, a, s, bank.goals[m], m, torch.tensor([0.0], device=DEVICE))
    _, term19, info19 = task.outcome(s, a, s, bank.goals[m], m, torch.tensor([19.0], device=DEVICE))
    assert not info0["collision"].item() and info19["collision"].item() and term19.item()


def test_range_rate_sees_an_approaching_obstacle():
    bank = single_mover_bank()
    task = Task(bank, TaskConfig(range_rate_obs=True))
    assert task.obs_dim == 16 + 2 * 64
    pos = torch.tensor([[12.0, 0.0, 2.0]], device=DEVICE)
    state = torch.zeros(1, 15, device=DEVICE)
    state[:, :3] = pos
    state[:, 6] = state[:, 10] = 1.0  # identity rot6d
    m = torch.zeros(1, dtype=torch.long, device=DEVICE)
    obs = task.obs(state, bank.goals[m], m, torch.tensor([0.0], device=DEVICE))  # sphere moving +x at 1.57 m/s
    towards = int((task.ray_dirs @ torch.tensor([-1.0, 0.0, 0.0], device=DEVICE)).argmax())
    closing = obs[0, 80:]
    assert closing[towards] > 0.3
    assert torch.equal(obs[0, :80], Task(bank).obs(state, bank.goals[m], m, torch.tensor([0.0], device=DEVICE))[0])


def test_episode_schedule_is_independent_of_the_policy():
    bank = bank_of(MOVE, 8)

    def episode_maps(policy, steps=120):
        env = VecQuadEnv(bank, 6, max_steps=15, seed=3, episode_schedule=True)
        env.reset()
        seqs = [[int(m)] for m in env.map_id]
        starts = [[env.state[i, :3].tolist()] for i in range(env.n)]
        for _ in range(steps):
            out = env.step(policy(env))
            for i in (out["terminated"] | out["truncated"]).nonzero().flatten().tolist():
                seqs[i].append(int(env.map_id[i]))
                starts[i].append(env.state[i, :3].tolist())
        return seqs, starts

    hover = lambda env: torch.tensor([[env.quad.p.hover_action, 0, 0, 0]], device=DEVICE).expand(env.n, 4)
    wild = lambda env: torch.rand(env.n, 4, device=DEVICE) * 2 - 1  # crashes early, different episode lengths
    (m1, s1), (m2, s2) = episode_maps(hover), episode_maps(wild)
    for i in range(6):
        k = min(len(m1[i]), len(m2[i]))
        assert k >= 3
        assert m1[i][:k] == m2[i][:k]
        assert np.allclose(s1[i][:k], s2[i][:k])
    assert len({tuple(m) for m in m1}) > 1  # slots get different sequences


def test_mbpo_rollouts_follow_obstacle_time():
    bank = bank_of(MOVE, 4)
    env = VecQuadEnv(bank, 32, task_cfg=TaskConfig(range_rate_obs=True), seed=0, episode_schedule=True)
    obs = env.reset()
    sac = SAC(env.obs_dim, 4, -np.ones(4), np.ones(4), device=DEVICE, hidden_dim=64)
    dyn = EnsembleDynamics(device=DEVICE, hidden_dim=64)
    cfg = MBPOConfig(batch_size=64, utd=0.1, rollout_batch_size=1000, rollout_chunk=512)
    mbpo = MBPO(env.task, dyn, sac, ReplayBuffer(20_000, DEVICE, env.obs_dim),
                ReplayBuffer(cfg.model_buffer_capacity(), DEVICE, env.obs_dim), cfg)
    for _ in range(40):
        a = torch.zeros(env.n, 4, device=DEVICE)
        a[:, 0] = env.quad.p.hover_action
        out = env.step(a)
        mbpo.env_buffer.add_batch(state=out["state"], action=out["action"], reward=out["reward"],
                                  next_state=out["next_state"], done=out["terminated"].float(), map_id=out["map_id"],
                                  goal=out["goal"], t=out["t"], obs=out["obs_before"], next_obs=out["next_obs"])
    env_b = mbpo.env_buffer.all()
    assert env_b["t"].max() >= 39

    mbpo.train_dynamics()
    mbpo.generate_model_data(3)
    b = mbpo.model_buffer.all()
    r, term, _ = env.task.outcome(b["state"], b["action"], b["next_state"], b["goal"], b["map_id"], b["t"])
    assert torch.allclose(r, b["reward"], atol=1e-4) and torch.equal(term.float(), b["done"])
    for key, skey, dt in (("obs", "state", 0), ("next_obs", "next_state", 1)):
        fresh = env.task.obs(b[skey], b["goal"], b["map_id"], b["t"] + dt)
        assert (fresh - b[key].float()).abs().max() < 5e-3
    assert b["t"].max() > env_b["t"].max()  # rollouts continue past the latest real step
