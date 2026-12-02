"""
Verification tests for DreamerV3.

The end-to-end check (Stage 2 open space, > 50 % eval success) is a training run,
not a unit test: python -m baselines.train_dreamerv3 --stage stage2_open
"""

import copy

import torch

from baselines.dreamerv3.actor_critic import ActorCritic, lambda_returns
from baselines.dreamerv3.agent import DreamerV3Agent
from baselines.dreamerv3.config import DreamerV3Config
from baselines.dreamerv3.networks import OneHotDist, ReturnNormalizer, TwoHotDist, symexp, symlog
from baselines.dreamerv3.rssm import RSSM
from baselines.dreamerv3.world_model import WorldModel

DEVICE = "cpu"  # small models; keeps the GPU free for training runs
OBS = 20


def tiny_cfg(**kw):
    return DreamerV3Config.preset("small", **{**dict(deter=64, hidden=64, groups=8, classes=8, horizon=15), **kw})


def smooth_batch(B=4, T=16, seed=0):
    """Sequences with smooth, learnable obs; rewards on two-hot bin centres; a few terminals."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(T, dtype=torch.float32)
    phase = torch.rand(B, 1, OBS, generator=g) * 6
    obs = torch.sin(0.3 * t[None, :, None] + phase)
    next_obs = torch.sin(0.3 * (t[None, :, None] + 1) + phase)
    action = torch.rand(B, T, 4, generator=g) * 2 - 1
    bins = torch.linspace(-20, 20, 255)
    reward = symexp(bins[torch.randint(120, 136, (B, T), generator=g)])
    terminated = torch.zeros(B, T, dtype=torch.bool)
    terminated[:, T // 2] = True
    is_first = torch.zeros(B, T, dtype=torch.bool)
    is_first[:, T // 2 + 1] = True
    return {"obs": obs, "next_obs": next_obs, "action": action, "reward": reward, "terminated": terminated,
            "truncated": torch.zeros(B, T, dtype=torch.bool), "is_first": is_first, "mask": torch.ones(B, T)}


# ---------------------------------------------------------------- networks
def test_symlog_round_trip():
    x = torch.linspace(-1e4, 1e4, 10_001, dtype=torch.float64)
    assert torch.allclose(symexp(symlog(x)), x, rtol=1e-10, atol=1e-10)


def test_two_hot_fit_recovers_target():
    targets = torch.tensor([-300.0, -2.5, 0.0, 0.7, 42.0, 1234.0])
    logits = torch.zeros(len(targets), 255, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.5)
    for _ in range(500):
        loss = -TwoHotDist(logits).log_prob(targets).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    dist = TwoHotDist(logits.detach())
    assert torch.allclose(dist.mean(), targets, rtol=1e-2, atol=1e-2)
    # Between two neighbouring bins log_prob is linear, so "highest at the target" holds
    # against values a few bins away (bin spacing is 40 / 254 in symlog space).
    for shift in (-0.5, 0.5):
        off = symexp(symlog(targets) + shift)
        assert (dist.log_prob(targets) > dist.log_prob(off)).all()


def test_unimix_floor_and_straight_through_gradients():
    logits = (torch.randn(5, 32, 32) * 100).requires_grad_()
    dist = OneHotDist(logits, unimix=0.01)
    assert (dist.probs >= 0.01 / 32 - 1e-7).all()
    sample = dist.sample()
    assert torch.allclose(sample.detach().sum(-1), torch.ones(5, 32))
    (sample * torch.randn_like(sample)).sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


def test_return_normalizer_tracks_percentile_range():
    norm = ReturnNormalizer(decay=0.99)
    assert norm.update(torch.rand(1000) * 0.1) >= 1.0
    torch.manual_seed(0)
    for _ in range(1500):
        scale = norm.update(torch.randn(4096) * 10)
    assert abs(float(scale) - 2 * 1.6449 * 10) < 1.0


# ---------------------------------------------------------------- rssm
def test_observe_shapes():
    rssm = RSSM(32, 4, deter=64, groups=8, classes=8, hidden=64)
    posts, priors = rssm.observe(torch.randn(3, 7, 32), torch.randn(3, 7, 4), torch.zeros(3, 7, dtype=torch.bool))
    for s in (posts, priors):
        assert s["deter"].shape == (3, 7, 64)
        assert s["stoch"].shape == (3, 7, 64)
        assert s["logits"].shape == (3, 7, 8, 8)
    assert rssm.feat({k: v[:, 0] for k, v in posts.items()}).shape == (3, 128)


def test_is_first_reset_forgets_the_past():
    torch.manual_seed(0)
    rssm = RSSM(32, 4, deter=64, groups=8, classes=8, hidden=64)
    embed, action = torch.randn(2, 10, 32), torch.randn(2, 10, 4)
    embed2, action2 = embed.clone(), action.clone()
    embed2[:, :4] = torch.randn(2, 4, 32)  # different history before the reset at t=4
    action2[:, :4] = torch.randn(2, 4, 4)
    is_first = torch.zeros(2, 10, dtype=torch.bool)
    is_first[:, 4] = True
    torch.manual_seed(1)
    p1, _ = rssm.observe(embed, action, is_first)
    torch.manual_seed(1)
    p2, _ = rssm.observe(embed2, action2, is_first)
    assert not torch.allclose(p1["deter"][:, 3], p2["deter"][:, 3])
    assert torch.allclose(p1["deter"][:, 4:], p2["deter"][:, 4:])
    assert torch.allclose(p1["stoch"][:, 4:], p2["stoch"][:, 4:])


def test_kl_loss_respects_free_bits():
    rssm = RSSM(32, 4, deter=64, groups=8, classes=8, hidden=64)
    posts, priors = rssm.observe(torch.randn(3, 7, 32), torch.randn(3, 7, 4), torch.zeros(3, 7, dtype=torch.bool))
    dyn, rep = rssm.kl_loss(posts, priors, free_bits=1.0)
    assert dyn.shape == (3, 7) and (dyn >= 1.0).all() and (rep >= 1.0).all()


def test_imagine_returns_horizon_plus_one_with_actor_gradients():
    cfg = tiny_cfg()
    rssm = RSSM(32, 4, deter=64, groups=8, classes=8, hidden=64)
    ac = ActorCritic(rssm.feat_dim, 4, cfg)
    start = rssm.initial(5)
    states, actions = rssm.imagine(start, ac.act, 15)
    assert states["deter"].shape == (16, 5, 64) and actions.shape == (15, 5, 4)
    rssm.feat(states)[-1].sum().backward()
    assert all(p.grad is not None for p in ac.actor.parameters())


# ---------------------------------------------------------------- world model
def test_world_model_overfits_one_batch():
    torch.manual_seed(0)
    wm = WorldModel(OBS, 4, tiny_cfg(model_lr=1e-3))
    batch = smooth_batch()
    _, first = wm.train_step(batch)
    for _ in range(300):
        _, last = wm.train_step(batch)
    for k in ("recon_loss", "reward_loss", "cont_loss"):
        assert last[k] < 0.1 * first[k], (k, float(first[k]), float(last[k]))

    # The continue head (read from the successor state) flags the terminal step.
    embed = wm.embed(batch["obs"])
    prev = torch.cat([torch.zeros_like(batch["action"][:, :1]), batch["action"][:, :-1]], 1)
    posts, _ = wm.rssm.observe(embed, prev, batch["is_first"])
    succ = wm.rssm.posterior(wm.rssm.img_step(posts, batch["action"])["deter"], wm.embed(batch["next_obs"]))
    cont = torch.sigmoid(wm.heads(wm.rssm.feat(succ))[1])
    assert (cont[batch["terminated"]] < 0.1).all() and (cont[~batch["terminated"]] > 0.9).all()


# ---------------------------------------------------------------- actor-critic
def test_lambda_returns_toy_model():
    gamma, H, M = 0.997, 15, 3
    ones = torch.ones(H, M)
    fixed_point = torch.full((H + 1, M), 1 / (1 - gamma))
    R = lambda_returns(ones, ones, fixed_point, gamma, 0.95)
    assert torch.allclose(R, fixed_point[:-1], rtol=1e-5)
    long = 4000
    R = lambda_returns(torch.ones(long, 1), torch.ones(long, 1), torch.zeros(long + 1, 1), gamma, 1.0)
    assert abs(float(R[0]) - 1 / (1 - gamma)) / (1 / (1 - gamma)) < 0.01


def test_return_normalisation_handles_reward_scale():
    torch.manual_seed(0)
    returns = torch.randn(15, 512) * 3 + 5
    n1, n100 = ReturnNormalizer(decay=0.0), ReturnNormalizer(decay=0.0)
    s1, s100 = n1.update(returns), n100.update(returns * 100)
    assert torch.allclose(s100, 100 * s1, rtol=1e-4)  # normalised advantages are scale invariant

    cfg = tiny_cfg()
    wm = WorldModel(OBS, 4, cfg)
    ac = ActorCritic(wm.rssm.feat_dim, 4, cfg)
    torch.nn.init.normal_(wm.reward_head.out.weight, std=1.0)  # rewards of order symexp(+-several)
    start = {k: v.unsqueeze(1) for k, v in wm.rssm.initial(64).items()}
    for _ in range(3):
        metrics = ac.update(wm, start)
    assert all(torch.isfinite(v).all() for v in metrics.values())
    assert float(metrics["return_scale"]) > 1.0


# ---------------------------------------------------------------- agent
def test_agent_act_reset_and_state_dict():
    torch.manual_seed(0)
    agent = DreamerV3Agent(OBS, 4, 4, tiny_cfg(), DEVICE)
    logs = agent.update(smooth_batch())
    assert all(isinstance(v, float) for v in logs.values())
    obs = torch.randn(4, OBS)
    a = agent.act(obs)
    assert a.shape == (4, 4) and a.abs().max() <= 1

    clone = DreamerV3Agent(OBS, 4, 4, tiny_cfg(), DEVICE)
    clone.load_state_dict(copy.deepcopy(agent.state_dict()))
    agent.reset()
    clone.reset()
    for _ in range(3):
        a1, a2 = agent.act(obs, deterministic=True), clone.act(obs, deterministic=True)
        assert torch.equal(a1, a2)

    # reset(mask) only touches the masked envs' latent state.
    mask = torch.tensor([True, False, True, False])
    clone.reset(mask)
    a1, a2 = agent.act(obs, deterministic=True), clone.act(obs, deterministic=True)
    assert torch.equal(a1[~mask], a2[~mask])
    assert not torch.equal(a1[mask], a2[mask])
    # A different env-set size gets its own state.
    assert agent.act(torch.randn(7, OBS)).shape == (7, 4)
