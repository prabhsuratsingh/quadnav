"""
DreamerV3 actor-critic, trained purely in imagination.

Imagination
    Start from every posterior state of the world-model batch (B*T starts,
    detached). Roll the RSSM prior forward H = 15 steps with actions sampled from
    the actor. Read the reward (TwoHot mean) and continue (Bernoulli mean) from
    the world-model heads.

Lambda-returns (computed backwards, with bootstrap from the critic at the horizon)
    R_t = r_{t+1} + gamma * c_{t+1} * ((1 - lambda) * v(s_{t+1}) + lambda * R_{t+1})
    Each imagined step is weighted by the cumulative product of predicted continues,
    so states after a predicted crash count less.

Critic
    MLP(feat) -> TwoHotDist over returns (zero-init output).
    Loss = -log p(R_t) - 1.0 * log p(v_slow(s_t))   (regulariser towards a slow EMA copy, decay 0.98)

Actor
    Tanh-squashed Normal, std = (max - min) * sigmoid(x + 2) + min in [0.1, 1].
    Deterministic action = tanh(mean). See `update` for the gradient estimator.
"""

import copy
import math

import torch
import torch.nn as nn

from baselines.dreamerv3.networks import MLP, ReturnNormalizer, TwoHotDist


def lambda_returns(rewards, conts, values, gamma, lam):
    """rewards, conts [H, M] for steps 1..H; values [H+1, M] for states 0..H -> returns [H, M] for states 0..H-1."""
    R, out = values[-1], []
    for t in reversed(range(rewards.shape[0])):
        R = rewards[t] + gamma * conts[t] * ((1 - lam) * values[t + 1] + lam * R)
        out.append(R)
    return torch.stack(out[::-1])


class ActorCritic(nn.Module):
    def __init__(self, feat_dim, action_dim, cfg, device="cpu"):
        super().__init__()
        self.cfg = cfg
        self.actor = MLP(feat_dim, 2 * action_dim, cfg.hidden, cfg.mlp_layers)
        self.critic = MLP(feat_dim, cfg.num_bins, cfg.hidden, cfg.mlp_layers, zero_init_out=True)
        self.slow_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.normalizer = ReturnNormalizer(cfg.return_norm_decay)
        self.to(device)
        cap = torch.device(device).type == "cuda"
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr, eps=cfg.ac_eps, capturable=cap)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr, eps=cfg.ac_eps, capturable=cap)

    def _dist(self, feat):
        c = self.cfg
        mean, std = self.actor(feat).chunk(2, -1)
        std = (c.actor_max_std - c.actor_min_std) * torch.sigmoid(std + 2.0) + c.actor_min_std
        return mean, std

    def act(self, feat, deterministic=False):
        mean, std = self._dist(feat)
        if deterministic:
            return torch.tanh(mean)
        return torch.tanh(mean + std * torch.randn_like(std))  # reparameterised

    def value(self, feat, slow=False):
        return TwoHotDist((self.slow_critic if slow else self.critic)(feat), self.cfg.bin_low, self.cfg.bin_high)

    def update(self, world_model, start_states):
        """
        Imagine from `start_states` (dict of [B, T, ...]), then one step each for actor and critic.

        Gradient estimator: continuous actions, so the actor maximises the normalised
        lambda-return by backpropagating through the learned dynamics, reward,
        continue and critic (DreamerV3's continuous-control setting; the
        REINFORCE term is not used). The world model is frozen during this pass:
        its parameters get no gradients and only the actor is stepped.
            L_actor = -mean_t w_t * (R_t / max(1, S) + eta * H[pi(.|s_t)])
        H is the entropy of the pre-tanh Normal.
        """
        c = self.cfg
        start = {k: v.reshape(-1, *v.shape[2:]).detach() for k, v in start_states.items()}

        world_model.requires_grad_(False)
        states, _ = world_model.rssm.imagine(start, self.act, c.horizon)
        feat = world_model.rssm.feat(states)  # [H+1, M, F]
        reward_dist, cont_logit = world_model.heads(feat[1:])
        reward, cont = reward_dist.mean(), torch.sigmoid(cont_logit)
        values = self.value(feat).mean()
        returns = lambda_returns(reward, cont, values, c.gamma, c.lam)  # [H, M]
        weight = torch.cumprod(torch.cat([torch.ones_like(cont[:1]), cont[:-1]]), 0).detach()

        scale = self.normalizer.update(returns)
        mean, std = self._dist(feat[:-1].detach())
        entropy = (0.5 + 0.5 * math.log(2 * math.pi) + std.log()).sum(-1)  # Normal entropy, closed form
        actor_loss = -(weight * (returns / scale + c.entropy_scale * entropy)).mean()
        self.actor_optim.zero_grad(set_to_none=True)
        actor_loss.backward(inputs=list(self.actor.parameters()))
        actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), c.ac_grad_clip)
        self.actor_optim.step()
        world_model.requires_grad_(True)

        feat_sg, target = feat[:-1].detach(), returns.detach()
        dist = self.value(feat_sg)
        slow_target = self.value(feat_sg, slow=True).mean()
        critic_loss = -(weight * (dist.log_prob(target) + c.slow_reg * dist.log_prob(slow_target))).mean()
        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad = nn.utils.clip_grad_norm_(self.critic.parameters(), c.ac_grad_clip)
        self.critic_optim.step()
        with torch.no_grad():
            for p, sp in zip(self.critic.parameters(), self.slow_critic.parameters()):
                sp.lerp_(p, 1 - c.slow_critic_decay)

        return {
            "actor_loss": actor_loss.detach(),
            "critic_loss": critic_loss.detach(),
            "imag_return": returns.mean().detach(),
            "imag_reward": reward.mean().detach(),
            "imag_cont": cont.mean().detach(),
            "value": values.mean().detach(),
            "return_scale": scale,
            "actor_std": std.mean().detach(),
            "actor_entropy": entropy.mean().detach(),
            "actor_grad_norm": actor_grad.detach(),
            "critic_grad_norm": critic_grad.detach(),
        }
