"""
DreamerV3 world model: encoder + RSSM + decoder/reward/continue heads.

Components
    encoder:   MLP(symlog(obs[80])) -> embed e_t
    rssm:      dreamerv3.rssm.RSSM
    decoder:   MLP(feat) -> obs prediction. Loss = symlog-MSE against symlog(obs), summed over dims.
               All 80 dims are reconstructed, including the 64 ray distances. This
               is how the model has to learn the forest geometry, since there is
               no exact-geometry shortcut (unlike MBPO).
    reward:    MLP(feat) -> TwoHotDist logits (zero-init output)
    continue:  MLP(feat) -> Bernoulli logit. Target c = 1 - terminated.
               Truncation (timeout) is NOT termination.

Alignment convention (rows from sequence_buffer.SequenceBuffer.sample)
    Row t holds (obs_t, action_t, reward_t, terminated_t, next_obs_t): reward_t and
    terminated_t are the result of taking action_t at obs_t.
    The RSSM filters obs_0..T-1 with the previous action, so posts[t] has seen o_t and
    a_{t-1}. Reward and continue belong to the state the action LEADS TO, as in
    imagination (r_{t+1}, c_{t+1} are read from s_{t+1}). That successor state is
        succ[t] = posterior(img_step(posts[t], action_t), embed(next_obs_t))
    computed for all t in one batched step. next_obs_t is the real successor even at
    the last step of an episode, where obs_{t+1} is already the auto-reset obs, so
    crashes and goal arrivals are learned. For non-final steps succ[t] repeats
    posts[t+1]; its decoder and KL terms are therefore only added at episode ends.

Loss (averaged over B, T)
    L_pred = -log p(o_t|posts_t) - log p(r_t|succ_t) - log p(c_t|succ_t)
             (+ -log p(next_obs_t|succ_t) at episode ends)
    L_dyn  = max(1, KL[sg(post) || prior])     over posts and, at episode ends, succ
    L_rep  = max(1, KL[post || sg(prior)])
    L      = beta_pred * L_pred + beta_dyn * L_dyn + beta_rep * L_rep      (1.0, 0.5, 0.1)

Diagnostic: open_loop_ray_error filters a context, then rolls the prior with logged
actions and compares decoded rays with the truth (counterpart of MBPO's model_err_k15).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.dreamerv3.networks import MLP, TwoHotDist, symexp, symlog
from baselines.dreamerv3.rssm import RSSM

RAYS = slice(16, 80)  # the 64 ray features (quadnav.Task.obs); moving-obstacle obs append range rates after them


class WorldModel(nn.Module):
    def __init__(self, obs_dim, action_dim, cfg, device="cpu"):
        super().__init__()
        self.cfg = cfg
        self.encoder = MLP(obs_dim, cfg.hidden, cfg.hidden, cfg.mlp_layers)
        self.rssm = RSSM(cfg.hidden, action_dim, cfg.deter, cfg.groups, cfg.classes, cfg.hidden, cfg.unimix)
        feat = self.rssm.feat_dim
        self.decoder = MLP(feat, obs_dim, cfg.hidden, cfg.mlp_layers)
        self.reward_head = MLP(feat, cfg.num_bins, cfg.hidden, cfg.mlp_layers, zero_init_out=True)
        self.cont_head = MLP(feat, 1, cfg.hidden, cfg.mlp_layers)
        self.to(device)
        # capturable=True keeps optimizer state on the GPU so updates can be CUDA-graphed.
        cap = torch.device(device).type == "cuda"
        self.optim = torch.optim.Adam(self.parameters(), lr=cfg.model_lr, eps=cfg.model_eps, capturable=cap)

    def embed(self, obs):
        return self.encoder(symlog(obs))

    def heads(self, feat):
        """-> reward_dist (TwoHotDist), continue logits (Bernoulli)."""
        return TwoHotDist(self.reward_head(feat), self.cfg.bin_low, self.cfg.bin_high), self.cont_head(feat).squeeze(-1)

    def train_step(self, batch):
        c = self.cfg
        obs, action, reward = batch["obs"], batch["action"], batch["reward"]
        terminated = batch["terminated"].float()
        ended = (batch["terminated"] | batch["truncated"]).float()

        embed = self.embed(obs)
        prev_action = torch.cat([torch.zeros_like(action[:, :1]), action[:, :-1]], 1)
        posts, priors = self.rssm.observe(embed, prev_action, batch["is_first"])
        succ_prior = self.rssm.img_step(posts, action)
        succ = self.rssm.posterior(succ_prior["deter"], self.embed(batch["next_obs"]))

        feat, succ_feat = self.rssm.feat(posts), self.rssm.feat(succ)
        recon_err = (self.decoder(feat) - symlog(obs)).pow(2)
        recon = recon_err.sum(-1)
        recon_end = (self.decoder(succ_feat) - symlog(batch["next_obs"])).pow(2).sum(-1)
        reward_dist, cont_logit = self.heads(succ_feat)
        reward_nll = -reward_dist.log_prob(reward)
        cont_nll = F.binary_cross_entropy_with_logits(cont_logit, 1 - terminated, reduction="none")

        dyn, rep = self.rssm.kl_loss(posts, priors, c.free_bits)
        dyn_end, rep_end = self.rssm.kl_loss(succ, succ_prior, c.free_bits)
        n = obs.shape[0] * obs.shape[1]
        n_all = n + ended.sum()
        recon_loss = ((recon.sum() + (recon_end * ended).sum()) / n_all)
        dyn_loss = (dyn.sum() + (dyn_end * ended).sum()) / n_all
        rep_loss = (rep.sum() + (rep_end * ended).sum()) / n_all
        pred_loss = recon_loss + reward_nll.mean() + cont_nll.mean()
        loss = c.beta_pred * pred_loss + c.beta_dyn * dyn_loss + c.beta_rep * rep_loss

        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.parameters(), c.model_grad_clip)
        self.optim.step()

        with torch.no_grad():
            kl = self.rssm._dist(posts["logits"]).kl(self.rssm._dist(priors["logits"])).mean()
            metrics = {
                "model_loss": loss.detach(),
                "recon_loss": recon_loss.detach(),
                "ray_mse": recon_err[..., RAYS].mean(),
                "reward_loss": reward_nll.mean().detach(),
                "cont_loss": cont_nll.mean().detach(),
                "kl": kl,
                "model_grad_norm": grad_norm.detach(),
            }
        posts = {k: v.detach() for k, v in posts.items()}
        return posts, metrics

    @torch.no_grad()
    def open_loop_ray_error(self, obs, action, context=5):
        """
        obs [B, context + K, O], action [B, context + K, A] (action[t] taken at obs[t]).
        Filter obs[:context], then imagine obs[context:] from logged actions.
        Returns the mean absolute ray error per imagined step, [K] (rays are in [0, 1]).
        """
        prev_action = torch.cat([torch.zeros_like(action[:, :1]), action[:, :-1]], 1)
        is_first = torch.zeros(obs.shape[:2], dtype=torch.bool, device=obs.device)
        posts, _ = self.rssm.observe(self.embed(obs[:, :context]), prev_action[:, :context], is_first[:, :context])
        state = {k: v[:, -1] for k, v in posts.items()}
        errs = []
        for t in range(context, obs.shape[1]):
            state = self.rssm.img_step(state, action[:, t - 1], sample=False)
            pred = symexp(self.decoder(self.rssm.feat(state)))
            errs.append((pred[:, RAYS] - obs[:, t, RAYS]).abs().mean())
        return torch.stack(errs)
