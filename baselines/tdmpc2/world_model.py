"""
TD-MPC2 implicit world model: encoder, latent dynamics, reward, Q-ensemble and policy prior.

Components (all operating on the SimNorm latent z)
    encode(obs[80])     -> z            MLP + SimNorm. Inputs are the raw obs vector.
    next(z, a)          -> z'           latent dynamics, MLP + SimNorm
    reward(z, a)        -> logits[101]  two-hot reward
    termination(z')     -> logit        episodic mode of the official implementation
    Q(z, a)             -> logits[5,101] QEnsemble, plus an EMA target copy (tau = 0.01)
    pi(z)               -> (action, log_prob, mean_action)  tanh-squashed Gaussian policy prior
    No decoder: TD-MPC2 never reconstructs observations. The rays only matter
    through how well they predict reward and value.

Training update on a window of H transitions from SequenceBuffer.sample(B, H, cross_episodes=False)
    obs[0..H-1], action, reward, terminated, next_obs, mask, all [B, H]
    z_0      = encode(obs_0)
    z_t+1^   = next(z_t^, a_t)                  latent rollout, t = 0..H-1
    targets  z_t+1 = sg(encode(next_obs_t))     next_obs is the true successor even at
                                                terminal steps (obs_t+1 would be the reset obs)
    TD target  y_t = r_t + gamma * (1 - terminated_t) * min over 2 random target Qs (z_t+1, pi(z_t+1))
    L_cons  = sum_t rho^t * ||z_t+1^ - z_t+1||^2
    L_rew   = sum_t rho^t * soft_ce(reward(z_t^, a_t), r_t)
    L_val   = sum_t rho^t * mean_q soft_ce(Q_q(z_t^, a_t), y_t)
    L_term  = mean_t BCE(termination(z_t+1^), terminated_t)
    L       = (20 * L_cons + 0.1 * L_rew + 0.1 * L_val) / H + 1 * L_term
    Every per-step term is multiplied by mask_t, which zeroes steps after an
    episode end inside the window.
    Policy prior: minimise  rho^t * (entropy_coef * log pi - Q(z, pi(z)) / scale)  on sg(z_0..H)
    Truncation is NOT termination. Only `terminated` zeroes the bootstrap.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.tdmpc2.networks import MLP, QEnsemble, RunningScale, SimNorm, make_bins, soft_ce, two_hot_inv


class WorldModel(nn.Module):
    def __init__(self, obs_dim, action_dim, cfg, device="cpu"):
        super().__init__()
        self.cfg = cfg
        self.action_dim = action_dim
        L, Hd = cfg.latent_dim, cfg.hidden
        self._encoder = MLP(obs_dim, cfg.enc_hidden, L, layers=max(cfg.enc_layers - 1, 1), act_last=SimNorm(cfg.simnorm_dim))
        self._dynamics = MLP(L + action_dim, Hd, L, layers=2, act_last=SimNorm(cfg.simnorm_dim))
        self._reward = MLP(L + action_dim, Hd, cfg.num_bins, layers=2)
        self._termination = MLP(L, Hd, 1, layers=2)
        self._pi = MLP(L, Hd, 2 * action_dim, layers=2)
        self._Qs = QEnsemble(L, action_dim, Hd, cfg.num_q, cfg.num_bins, cfg.q_dropout)
        for head in (self._reward, self._termination):
            nn.init.zeros_(head.network[-1].weight)
            nn.init.zeros_(head.network[-1].bias)
        self._target_Qs = copy.deepcopy(self._Qs).requires_grad_(False)
        self.scale = RunningScale(cfg.scale_tau)
        self.register_buffer("bins", make_bins(cfg.num_bins, cfg.vmin, cfg.vmax))
        self.to(device)

        heads = [*self._dynamics.parameters(), *self._reward.parameters(),
                 *self._termination.parameters(), *self._Qs.parameters()]
        self._model_params = [*self._encoder.parameters(), *heads]
        # capturable=True keeps optimizer state on the GPU so updates can be CUDA-graphed.
        cap = torch.device(device).type == "cuda"
        self.optim = torch.optim.Adam(
            [{"params": self._encoder.parameters(), "lr": cfg.lr * cfg.enc_lr_scale}, {"params": heads}],
            lr=cfg.lr, capturable=cap,
        )
        self.pi_optim = torch.optim.Adam(self._pi.parameters(), lr=cfg.lr, eps=1e-5, capturable=cap)

    # ------------------------------------------------------------------ components
    def encode(self, obs):
        return self._encoder(obs)

    def next(self, z, a):
        return self._dynamics(torch.cat([z, a], dim=-1))

    def reward(self, z, a):
        return self._reward(torch.cat([z, a], dim=-1))

    def termination(self, z):
        """Logit that the transition into latent z ended the episode."""
        return self._termination(z).squeeze(-1)

    def Q(self, z, a, target=False, return_type="all"):
        """'all' -> logits [num_q, ..., bins]; 'min' / 'avg' -> scalar over 2 random heads."""
        logits = (self._target_Qs if target else self._Qs)(z, a)
        if return_type == "all":
            return logits
        idx = torch.rand(self.cfg.num_q, device=z.device).argsort()[:2]  # 2 random heads (randperm isn't graph-safe)
        q = two_hot_inv(logits[idx], self.bins)
        return q.min(0).values if return_type == "min" else q.mean(0)

    def pi(self, z):
        """-> (sampled action, its log-prob, mean action), actions in [-1, 1]."""
        c = self.cfg
        mu, log_std = self._pi(z).chunk(2, dim=-1)
        log_std = c.log_std_min + 0.5 * (c.log_std_max - c.log_std_min) * (torch.tanh(log_std) + 1)
        eps = torch.randn_like(mu)
        pre = mu + eps * log_std.exp()
        log_prob = (-0.5 * eps.pow(2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        action = torch.tanh(pre)
        log_prob = log_prob - torch.log(F.relu(1 - action.pow(2)) + 1e-6).sum(-1)
        return action, log_prob, torch.tanh(mu)

    # ------------------------------------------------------------------ training
    @torch.no_grad()
    def td_target(self, next_z, reward, terminated):
        action, _, _ = self.pi(next_z)
        q = self.Q(next_z, action, target=True, return_type="min")
        return reward + self.cfg.discount * (1 - terminated.float()) * q

    def update(self, batch):
        """One Adam step on the model, one on the policy prior, then the soft target update."""
        c = self.cfg
        # Time-major [H, B, ...].
        obs, next_obs, action, reward, terminated, mask = (
            batch[k].transpose(0, 1) for k in ("obs", "next_obs", "action", "reward", "terminated", "mask")
        )
        H = action.shape[0]
        rho = c.rho ** torch.arange(H, device=action.device, dtype=torch.float32)

        with torch.no_grad():
            next_z = self.encode(next_obs)
            td = self.td_target(next_z, reward, terminated)

        self.train()
        z = self.encode(obs[0])
        zs = [z]
        for t in range(H):
            z = self.next(z, action[t])
            zs.append(z)
        zs = torch.stack(zs)  # [H+1, B, L]

        cons = ((zs[1:] - next_z).pow(2).mean(-1) * mask).mean(1)
        rew = (soft_ce(self.reward(zs[:-1], action), reward, self.bins) * mask).mean(1)
        val = (soft_ce(self.Q(zs[:-1], action), td.unsqueeze(0), self.bins) * mask).mean((0, 2))
        cons_loss, reward_loss, value_loss = (rho * cons).sum() / H, (rho * rew).sum() / H, (rho * val).sum() / H
        loss = c.consistency_coef * cons_loss + c.reward_coef * reward_loss + c.value_coef * value_loss
        term_loss = torch.zeros((), device=loss.device)
        if c.episodic:
            bce = F.binary_cross_entropy_with_logits(self.termination(zs[1:]), terminated.float(), reduction="none")
            term_loss = (bce * mask).mean()
            loss = loss + c.termination_coef * term_loss

        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self._model_params, c.grad_clip)
        self.optim.step()

        pi_loss, entropy = self.update_pi(zs.detach(), torch.cat([torch.ones_like(mask[:1]), mask]), rho)

        with torch.no_grad():
            for p, tp in zip(self._Qs.parameters(), self._target_Qs.parameters()):
                tp.lerp_(p, c.tau)

        return {
            "consistency_loss": cons_loss.detach(),
            "reward_loss": reward_loss.detach(),
            "value_loss": value_loss.detach(),
            "termination_loss": term_loss.detach(),
            "total_loss": loss.detach(),
            "grad_norm": grad_norm.detach(),
            "pi_loss": pi_loss.detach(),
            "pi_entropy": entropy.detach(),
            "pi_scale": self.scale.value.clone(),
        }

    def update_pi(self, zs, mask, rho):
        """zs [H+1, B, L] detached latents of the rollout, mask [H+1, B]."""
        self._Qs.requires_grad_(False)
        action, log_prob, _ = self.pi(zs)
        q = self.Q(zs, action, return_type="avg")
        self.scale.update(q[0])
        q = self.scale(q)
        rho = torch.cat([rho, rho[-1:] * self.cfg.rho])
        per_step = ((self.cfg.entropy_coef * log_prob - q) * mask).mean(1)
        pi_loss = (rho * per_step).mean()
        self.pi_optim.zero_grad(set_to_none=True)
        pi_loss.backward()
        nn.utils.clip_grad_norm_(self._pi.parameters(), self.cfg.grad_clip)
        self.pi_optim.step()
        self._Qs.requires_grad_(True)
        return pi_loss, -log_prob.mean()
