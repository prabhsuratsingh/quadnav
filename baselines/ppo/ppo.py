"""
PPO for the batched torch envs: thousands of envs on one GPU, short rollouts, clipped updates.

Standard choices (Schulman et al. 2017; the CleanRL and rl_games defaults for continuous control):
a Gaussian policy with a state-independent std whose samples the env clips to [-1, 1],
separate actor and critic MLPs, GAE, advantage normalization per minibatch, running
observation normalization and reward scaling by the running std of the discounted return.

Two details matter for this env:
- Time limits. An episode cut off by its step limit did not fail, so its last reward is
  bootstrapped with gamma * V(final observation) (env.step's "next_obs", taken before the
  auto-reset); only a termination (success, collision, out of bounds) ends the return.
- The start. The policy mean starts at the env's hover action, so the first rollouts fly
  instead of falling (the off-policy baselines get the same prior from their warm-up).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PPOConfig:
    rollout_steps: int = 32  # per env and update; batch = rollout_steps * num_envs
    epochs: int = 5
    minibatches: int = 8
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 1.0
    hidden: int = 256
    init_log_std: float = -0.5
    target_kl: float = 0.05  # stop an update's epochs early past this (None: never)


class RunningMeanStd(nn.Module):
    """Running mean and variance over the batch dimension (parallel algorithm of Chan et al.)."""

    def __init__(self, shape, eps=1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, *self.mean.shape).float()
        n, mean, var = x.shape[0], x.mean(0), x.var(0, unbiased=False)
        delta, total = mean - self.mean, self.count + n
        self.mean += delta * n / total
        self.var.copy_((self.var * self.count + var * n + delta ** 2 * self.count * n / total) / total)
        self.count.copy_(total)


class ObsNorm(RunningMeanStd):
    def forward(self, obs):
        return ((obs - self.mean) / (self.var + 1e-8).sqrt()).clamp(-10, 10)


def mlp(i, h, o, gain=1.0):
    net = nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o))
    nn.init.orthogonal_(net[-1].weight, gain)
    nn.init.zeros_(net[-1].bias)
    return net


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, cfg: PPOConfig, action_prior=None):
        super().__init__()
        self.obs_norm = ObsNorm(obs_dim)
        self.actor = mlp(obs_dim, cfg.hidden, action_dim, gain=0.01)
        self.critic = mlp(obs_dim, cfg.hidden, 1, gain=1.0)
        self.log_std = nn.Parameter(torch.full((action_dim,), cfg.init_log_std))
        if action_prior is not None:
            with torch.no_grad():
                self.actor[-1].bias.copy_(torch.as_tensor(action_prior, dtype=torch.float32))

    def dist(self, x):
        return torch.distributions.Normal(self.actor(x), self.log_std.exp().expand(x.shape[0], -1))

    def value(self, obs):
        return self.critic(self.obs_norm(obs)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """Action in [-1, 1] (what the env applies)."""
        x = self.obs_norm(obs)
        a = self.actor(x) if deterministic else self.dist(x).sample()
        return a.clamp(-1, 1)


def gae(rewards, values, last_value, dones, gamma, lam):
    """
    Advantages and returns for a [T, N] rollout. rewards already include the bootstrap of
    truncated episodes; dones[t] = 1 where step t ended its episode (terminated or truncated),
    so nothing flows back across an episode boundary.
    """
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    running = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        live = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * live - values[t]
        running = delta + gamma * lam * live * running
        adv[t] = running
    return adv, adv + values


class PPO:
    def __init__(self, obs_dim, action_dim, num_envs, cfg: PPOConfig = PPOConfig(), device="cpu", action_prior=None):
        self.cfg, self.device, self.n = cfg, torch.device(device), num_envs
        self.ac = ActorCritic(obs_dim, action_dim, cfg, action_prior).to(self.device)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=cfg.lr, eps=1e-5)
        self.ret_rms = RunningMeanStd(()).to(self.device)
        self.discounted = torch.zeros(num_envs, device=self.device)
        T = cfg.rollout_steps
        z = lambda *s: torch.zeros(T, num_envs, *s, device=self.device)
        self.buf = {"obs": z(obs_dim), "action": z(action_dim), "logp": z(), "value": z(), "reward": z(), "done": z()}
        self.t = 0

    def act(self, obs, deterministic=False):
        return self.ac.act(obs, deterministic)

    @torch.no_grad()
    def explore(self, obs):
        """Sample an action for training and remember what the update needs. Returns the action to apply."""
        self.ac.obs_norm.update(obs)
        x = self.ac.obs_norm(obs)
        d = self.ac.dist(x)
        a = d.sample()
        b = self.buf
        b["obs"][self.t], b["action"][self.t] = obs, a
        b["logp"][self.t], b["value"][self.t] = d.log_prob(a).sum(-1), self.ac.critic(x).squeeze(-1)
        return a.clamp(-1, 1)

    @torch.no_grad()
    def observe(self, out):
        """Record env.step's result for the last explore(). Returns True when a rollout is complete."""
        reward = out["reward"].float()
        done = (out["terminated"] | out["truncated"]).float()
        # scale rewards by the running std of the discounted return (not the mean: keeps the sign)
        self.discounted = self.discounted * self.cfg.gamma + reward
        self.ret_rms.update(self.discounted)
        self.discounted = self.discounted * (1 - done)
        scale = (self.ret_rms.var + 1e-8).sqrt()
        reward = reward / scale
        trunc = out["truncated"] & ~out["terminated"]
        if trunc.any():  # a time limit is not a failure: bootstrap from the final observation
            reward = reward + self.cfg.gamma * trunc.float() * self.ac.value(out["next_obs"])
        self.buf["reward"][self.t], self.buf["done"][self.t] = reward, done
        self.t += 1
        return self.t == self.cfg.rollout_steps

    def update(self, last_obs):
        c, b = self.cfg, self.buf
        with torch.no_grad():
            adv, ret = gae(b["reward"], b["value"], self.ac.value(last_obs), b["done"], c.gamma, c.gae_lambda)
        flat = {k: v.flatten(0, 1) for k, v in b.items()}
        flat["adv"], flat["ret"] = adv.flatten(), ret.flatten()
        n = flat["adv"].shape[0]
        size = n // c.minibatches
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        updates = 0
        for _ in range(c.epochs):
            perm = torch.randperm(n, device=self.device)
            kls = []
            for i in range(c.minibatches):
                mb = {k: v[perm[i * size:(i + 1) * size]] for k, v in flat.items()}
                x = self.ac.obs_norm(mb["obs"])
                d = self.ac.dist(x)
                logp = d.log_prob(mb["action"]).sum(-1)
                ratio = (logp - mb["logp"]).exp()
                a = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8)
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                value_loss = ((self.ac.critic(x).squeeze(-1) - mb["ret"]) ** 2).mean()
                entropy = d.entropy().sum(-1).mean()
                loss = policy_loss + c.value_coef * value_loss - c.entropy_coef * entropy
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (logp - mb["logp"])).mean()  # k3 estimator
                    kls.append(kl)
                    for k, v in (("policy_loss", policy_loss), ("value_loss", value_loss), ("entropy", entropy), ("approx_kl", kl),
                                 ("clip_frac", ((ratio - 1).abs() > c.clip).float().mean())):
                        stats[k] += float(v)
                updates += 1
            if c.target_kl is not None and float(torch.stack(kls).mean()) > c.target_kl:
                break
        self.t = 0
        out = {k: v / updates for k, v in stats.items()}
        out.update(epochs=updates / c.minibatches, action_std=float(self.ac.log_std.detach().exp().mean()))
        return out

    def state_dict(self):
        return {"ac": self.ac.state_dict(), "opt": self.opt.state_dict(), "ret_rms": self.ret_rms.state_dict()}

    def load_state_dict(self, d):
        self.ac.load_state_dict(d["ac"])
        self.opt.load_state_dict(d["opt"])
        self.ret_rms.load_state_dict(d["ret_rms"])
