"""PPO: advantages across episode ends, time-limit bootstrapping, normalization, and a short training run."""

import json

import torch

from baselines.ppo.ppo import PPO, PPOConfig, RunningMeanStd, gae


def test_gae_matches_a_direct_computation_and_stops_at_episode_ends():
    T, gamma, lam = 5, 0.9, 0.8
    r = torch.tensor([[1.0], [0.0], [2.0], [0.5], [1.0]])
    v = torch.tensor([[0.3], [0.1], [0.4], [0.2], [0.6]])
    d = torch.tensor([[0.0], [1.0], [0.0], [0.0], [0.0]])  # the episode ends after step 1
    last = torch.tensor([0.7])
    adv, ret = gae(r, v, last, d, gamma, lam)
    nv = torch.cat([v[1:], last[None]])
    delta = r + gamma * nv * (1 - d) - v
    want = torch.zeros(T, 1)
    acc = torch.zeros(1)
    for t in reversed(range(T)):
        acc = delta[t] + gamma * lam * (1 - d[t]) * acc
        want[t] = acc
    assert torch.allclose(adv, want) and torch.allclose(ret, adv + v)
    # nothing after the episode end reaches step 1
    assert torch.isclose(adv[1], r[1] - v[1]).all()


def test_running_mean_std_matches_the_full_batch():
    x = torch.randn(1000, 3) * torch.tensor([1.0, 5.0, 0.1]) + torch.tensor([2.0, -1.0, 0.0])
    rms = RunningMeanStd((3,), eps=0.0)
    rms.count.fill_(0)
    for chunk in x.split(137):
        rms.update(chunk)
    assert torch.allclose(rms.mean, x.mean(0), atol=1e-4) and torch.allclose(rms.var, x.var(0, unbiased=False), rtol=1e-3)


def _out(n, reward, terminated, truncated, next_obs):
    return {"reward": reward, "terminated": terminated, "truncated": truncated, "next_obs": next_obs}


def test_time_limits_bootstrap_but_terminations_do_not():
    torch.manual_seed(0)
    n, dim = 4, 3
    agent = PPO(dim, 2, n, PPOConfig(rollout_steps=1))
    obs = torch.randn(n, dim)
    agent.explore(obs)
    final = torch.randn(n, dim)
    term = torch.tensor([True, False, False, False])
    trunc = torch.tensor([False, True, False, True])
    agent.observe(_out(n, torch.ones(n), term, trunc, final))
    scale = (agent.ret_rms.var + 1e-8).sqrt()
    r = agent.buf["reward"][0]
    v = agent.ac.value(final)
    assert torch.isclose(r[0], 1 / scale)                                  # terminated: no bootstrap
    assert torch.isclose(r[1], 1 / scale + agent.cfg.gamma * v[1])         # time limit: bootstrap
    assert torch.isclose(r[2], 1 / scale)                                  # running: GAE bootstraps later
    assert agent.buf["done"][0].tolist() == [1.0, 1.0, 0.0, 1.0]


def test_the_policy_starts_at_the_prior_action():
    agent = PPO(5, 4, 2, PPOConfig(), action_prior=torch.tensor([-0.35, 0.0, 0.0, 0.0]))
    a = agent.act(torch.randn(64, 5), deterministic=True)
    assert torch.allclose(a, torch.tensor([-0.35, 0.0, 0.0, 0.0]).expand(64, 4), atol=0.05)


def test_update_runs_and_moves_the_policy():
    torch.manual_seed(0)
    n, dim, T = 64, 3, 8
    agent = PPO(dim, 2, n, PPOConfig(rollout_steps=T, minibatches=4, epochs=3, target_kl=None))
    before = [p.clone() for p in agent.ac.actor.parameters()]
    obs = torch.randn(n, dim)
    for t in range(T):
        a = agent.explore(obs)
        reward = -(a[:, 0] - 0.5) ** 2  # prefers action 0.5
        done = agent.observe(_out(n, reward, torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool), obs))
    assert done
    logs = agent.update(obs)
    assert all(torch.isfinite(torch.tensor(v)) for v in logs.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.ac.actor.parameters()))
    assert agent.t == 0


def test_a_short_run_writes_the_protocol_and_milestones(tmp_path):
    from baselines.train_ppo import main, parse_args
    run = tmp_path / "ppo"
    main(parse_args(["--suite", "Open", "--device", "cpu", "--num-envs", "32", "--rollout-steps", "8", "--total-steps", "1024",
                     "--eval-every", "512", "--eval-episodes", "2", "--train-maps", "4", "--protocol-episodes", "2",
                     "--protocol-at", "256", "--run-dir", str(run)]))
    for name in ("protocol.json", "protocol_256.json"):
        r = json.loads((run / name).read_text())
        assert r["algorithm"] == "ppo" and r["track"] == "standard" and 0 <= r["score"] <= 1
    assert json.loads((run / "protocol_256.json").read_text())["env_steps"] < 1024
