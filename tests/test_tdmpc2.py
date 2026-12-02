"""
Verification tests for TD-MPC2 and the shared sequence buffer.

The end-to-end check (Stage 2 open space, > 50 % eval success) is a training run,
not a unit test: python -m baselines.train_tdmpc2 --stage stage2_open
"""

import copy

import pytest
import torch

from baselines.common.cuda_graph import GraphedStep
from baselines.common.sequence_buffer import SequenceBuffer
from baselines.tdmpc2.agent import TDMPC2Agent
from baselines.tdmpc2.config import TDMPC2Config, heuristic_discount
from baselines.tdmpc2.networks import MLP, QEnsemble, SimNorm, make_bins, symexp, two_hot, two_hot_inv
from baselines.tdmpc2.planner import Planner
from baselines.tdmpc2.world_model import WorldModel

DEVICE = "cpu"  # small models; keeps the GPU free for training runs
OBS = 20


def tiny_cfg(**kw):
    base = dict(latent_dim=32, hidden=64, enc_hidden=64, num_samples=128, num_elites=16, num_pi_trajs=8,
                iterations=4, batch_size=64)
    return TDMPC2Config.preset("small", **{**base, **kw})


def fake_window_batch(B=64, H=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    bins = make_bins()
    k = torch.randint(40, 61, (B, H), generator=g)
    return {
        "obs": torch.randn(B, H, OBS, generator=g),
        "next_obs": torch.randn(B, H, OBS, generator=g),
        "action": torch.rand(B, H, 4, generator=g) * 2 - 1,
        "reward": symexp(bins[k]),  # on bin centres, so the reward cross-entropy can reach 0
        "terminated": torch.zeros(B, H, dtype=torch.bool),
        "truncated": torch.zeros(B, H, dtype=torch.bool),
        "is_first": torch.zeros(B, H, dtype=torch.bool),
        "mask": torch.ones(B, H),
    }


# ---------------------------------------------------------------- networks
def test_simnorm_groups_are_simplices():
    z = SimNorm(8)(torch.randn(32, 256) * 5)
    assert z.shape == (32, 256) and (z >= 0).all()
    assert torch.allclose(z.reshape(32, -1, 8).sum(-1), torch.ones(32, 32), atol=1e-6)


def test_mlp_shape_and_gradients():
    model = MLP(16, 256, 101, layers=3)
    y = model(torch.randn(32, 16))
    assert y.shape == (32, 101)
    y.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_two_hot_round_trip():
    bins = make_bins()
    x = torch.cat([torch.linspace(-2e4, 2e4, 201), torch.linspace(-3, 3, 61)])
    back = two_hot_inv(torch.log(two_hot(x, bins)), bins)
    assert torch.allclose(back, x, rtol=1e-3, atol=1e-4)


def test_q_ensemble_shape_and_independent_members():
    q = QEnsemble(32, 4, 64, num_q=5)
    out = q(torch.randn(7, 32), torch.randn(7, 4))
    assert out.shape == (5, 7, 101)
    out3 = q(torch.randn(3, 7, 32), torch.randn(3, 7, 4))
    assert out3.shape == (5, 3, 7, 101)
    w = q.layers[0].weight
    assert not torch.allclose(w[0], w[1])


def test_heuristic_discount():
    assert abs(heuristic_discount(300) - 59 / 60) < 1e-9
    assert heuristic_discount(10) == 0.95 and heuristic_discount(10_000) == 0.995


# ---------------------------------------------------------------- world model
def learnable_window_batch(B=64, H=3):
    """fake_window_batch with deterministic dynamics next_obs = tanh(obs A + a B) chained over H steps."""
    g = torch.Generator().manual_seed(1)
    A, Bm = torch.randn(OBS, OBS, generator=g) * 0.3, torch.randn(4, OBS, generator=g)
    batch = fake_window_batch(B, H)
    o, obs, nxt = torch.randn(B, OBS, generator=g), [], []
    for t in range(H):
        obs.append(o)
        o = torch.tanh(o @ A + batch["action"][:, t] @ Bm)
        nxt.append(o)
    batch.update(obs=torch.stack(obs, 1), next_obs=torch.stack(nxt, 1))
    return batch


@torch.no_grad()
def relative_consistency(model, batch):
    """Open-loop latent error per step, relative to the spread of the target latents."""
    model.eval()
    z, target, errs = model.encode(batch["obs"][:, 0]), model.encode(batch["next_obs"]), []
    for t in range(batch["action"].shape[1]):
        z = model.next(z, batch["action"][:, t])
        errs.append(float((z - target[:, t]).pow(2).mean() / target[:, t].var(0).mean()))
    model.train()
    return torch.tensor(errs)


def test_overfit_single_batch():
    # The raw consistency loss starts near 0 (a fresh SimNorm encoder outputs near-uniform
    # simplices), so progress is measured relative to the spread of the target latents.
    # Uses the real "small" sizes: in the tiny model the random reward / value targets
    # compete with consistency for capacity.
    torch.manual_seed(0)
    model = WorldModel(OBS, 4, tiny_cfg(latent_dim=128, hidden=256, enc_hidden=256), DEVICE)
    batch = learnable_window_batch()
    cons0 = relative_consistency(model, batch)
    first = model.update(batch)
    for _ in range(800):
        last = model.update(batch)
    assert (relative_consistency(model, batch) < 0.1 * cons0).all()
    assert last["reward_loss"] < 0.1 * first["reward_loss"]


def test_td_target_terminal_and_truncation():
    torch.manual_seed(0)
    model = WorldModel(OBS, 4, tiny_cfg(), DEVICE)
    torch.nn.init.normal_(model._target_Qs.out.weight, std=1.0)  # non-zero target Q
    z = model.encode(torch.randn(16, OBS))
    r = torch.randn(16)
    term = torch.zeros(16, dtype=torch.bool)
    term[:8] = True
    td = model.td_target(z, r, term)
    assert torch.allclose(td[:8], r[:8])  # terminated: no bootstrap
    assert (td[8:] - r[8:]).abs().min() > 1e-4  # not terminated (incl. truncated): bootstrap

    # A truncated step keeps its loss (mask 1); only steps after it are masked.
    buf = SequenceBuffer(1, 10, OBS, device=DEVICE)
    for t in range(10):
        buf.add(torch.zeros(1, OBS), torch.zeros(1, 4), torch.zeros(1), torch.tensor([False]), torch.tensor([t == 4]),
                torch.zeros(1, OBS))
    torch.manual_seed(0)
    b = buf.sample(200, 3, cross_episodes=False)
    for i in range(200):
        trunc = b["truncated"][i].nonzero()
        if len(trunc):
            t = int(trunc[0])
            assert b["mask"][i, t] == 1 and (b["mask"][i, t + 1 :] == 0).all()


def test_target_q_is_ema_without_gradients():
    torch.manual_seed(0)
    model = WorldModel(OBS, 4, tiny_cfg(), DEVICE)
    before = [p.clone() for p in model._target_Qs.parameters()]
    model.update(fake_window_batch())
    for p, tp, old in zip(model._Qs.parameters(), model._target_Qs.parameters(), before):
        assert not tp.requires_grad and tp.grad is None
        assert torch.allclose(tp, old.lerp(p, model.cfg.tau), atol=1e-6)


# ---------------------------------------------------------------- planner
class ToyModel:
    """Latent = nothing useful; reward = -||a - a*||^2, Q = 0, never terminal."""

    def __init__(self, a_star):
        self.a_star = a_star
        self.bins = make_bins()

    def encode(self, obs):
        return torch.zeros(obs.shape[0], 8)

    def next(self, z, a):
        return z

    def reward(self, z, a):
        return torch.log(two_hot(-(a - self.a_star).pow(2).sum(-1), self.bins))

    def termination(self, z):
        return torch.full(z.shape[:-1], -10.0)

    def pi(self, z):
        a = torch.rand(*z.shape[:-1], 4) * 2 - 1
        return a, torch.zeros(z.shape[:-1]), a

    def Q(self, z, a, return_type="avg"):
        return torch.zeros(z.shape[:-1])


def test_planner_recovers_best_action():
    torch.manual_seed(0)
    a_star = torch.tensor([0.5, -0.3, 0.8, -0.9])
    cfg = TDMPC2Config.preset("small", num_samples=512, num_elites=64, iterations=6)
    planner = Planner(ToyModel(a_star), 4, 5, cfg)
    action = planner.plan(torch.zeros(5, OBS), deterministic=True)
    assert action.shape == (5, 4)
    assert (action - a_star).abs().max() < 0.1


def test_planner_warm_start_reset_and_lazy_sizing():
    torch.manual_seed(0)
    planner = Planner(ToyModel(torch.full((4,), 0.5)), 4, 6, tiny_cfg())
    planner.plan(torch.zeros(6, OBS))
    mask = torch.tensor([True, False, True, False, False, False])
    planner.reset(mask)
    norms = planner._means[6].abs().sum((1, 2))
    assert (norms[mask] == 0).all() and (norms[~mask] > 0).all()
    for n in (1, 3, 11):
        a = planner.plan(torch.zeros(n, OBS))
        assert a.shape == (n, 4) and a.abs().max() <= 1
    assert (planner._means[6].abs().sum((1, 2))[~mask] > 0).all()  # other env sets untouched


# ---------------------------------------------------------------- sequence buffer
def fill_counting_buffer(num_envs=3, cap=10, steps=25, end_every=7):
    buf = SequenceBuffer(num_envs, cap, OBS, device=DEVICE)
    for t in range(steps):
        obs = torch.zeros(num_envs, OBS)
        obs[:, 0] = torch.arange(num_envs)
        obs[:, 1] = t
        ended = torch.tensor([(t + e) % end_every == 0 for e in range(num_envs)])
        buf.add(obs, torch.zeros(num_envs, 4), torch.zeros(num_envs), ended, torch.zeros(num_envs, dtype=torch.bool),
                obs)
    return buf


def test_windows_contiguous_within_one_env():
    buf = fill_counting_buffer()  # wrapped: holds steps 15..24
    b = buf.sample(500, 6)
    env, t = b["obs"][..., 0], b["obs"][..., 1]
    assert (env == env[:, :1]).all()
    assert (t.diff(dim=1) == 1).all()
    assert t.min() >= 15 and t.max() <= 24


def test_no_unmasked_steps_after_terminal():
    buf = fill_counting_buffer()
    b = buf.sample(500, 6, cross_episodes=False)
    ended = b["terminated"] | b["truncated"]
    for i in range(500):
        ends = ended[i].nonzero()
        expect = torch.ones(6)
        if len(ends):
            expect[int(ends[0]) + 1 :] = 0
        assert torch.equal(b["mask"][i], expect)


def test_is_first_marks_episode_starts():
    buf = fill_counting_buffer(cap=30)
    n = buf.steps_stored
    ended = buf.buffer["terminated"][:, :n] | buf.buffer["truncated"][:, :n]
    expect = torch.cat([torch.ones(3, 1, dtype=torch.bool), ended[:, :-1]], 1)
    assert torch.equal(buf.buffer["is_first"][:, :n], expect)


# ---------------------------------------------------------------- agent
def test_agent_contract_and_state_dict_round_trip():
    torch.manual_seed(0)
    agent = TDMPC2Agent(OBS, 4, 4, tiny_cfg(), DEVICE)
    logs = agent.update(fake_window_batch())
    assert all(isinstance(v, float) for v in logs.values())
    obs = torch.randn(4, OBS)
    a = agent.act(obs)
    assert a.shape == (4, 4) and a.abs().max() <= 1
    agent.reset(torch.tensor([True, False, False, False]))

    clone = TDMPC2Agent(OBS, 4, 4, tiny_cfg(), DEVICE)
    clone.load_state_dict(copy.deepcopy(agent.state_dict()))
    agent.reset()
    torch.manual_seed(1)
    a1 = agent.act(obs, deterministic=True)
    torch.manual_seed(1)
    a2 = clone.act(obs, deterministic=True)
    assert torch.equal(a1, a2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_graphed_update_follows_buffer_growth():
    torch.manual_seed(0)
    agent = TDMPC2Agent(OBS, 4, 4, tiny_cfg(), "cuda")
    buf = SequenceBuffer(4, 50, OBS, device="cuda")

    def add(t):
        buf.add(torch.full((4, OBS), float(t)), torch.zeros(4, 4), torch.zeros(4), torch.zeros(4, dtype=torch.bool),
                torch.zeros(4, dtype=torch.bool), torch.full((4, OBS), float(t + 1)))

    for t in range(10):
        add(t)
    seen = []
    step = GraphedStep(lambda: {**agent.update_tensors(b := buf.sample(64, 3, False)), "t_max": b["obs"][..., 0].max()})
    for t in range(10, 40):
        out = step()
        seen.append(float(out["t_max"]))
        add(t)
    assert step.graph is not None
    assert all(torch.isfinite(v).all() for v in out.values())
    assert max(seen) > 30  # replays sample the steps added after capture
