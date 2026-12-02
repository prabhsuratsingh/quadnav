"""
Recurrent State-Space Model (RSSM) of DreamerV3.

Latent state  s_t = (h_t, z_t), stored as a dict
    deter   [B, D]       h_t, LayerNorm GRU
    stoch   [B, G*C]     z_t, `groups` categoricals x `classes` one-hots, flattened
    logits  [B, G, C]    logits of the distribution z_t was drawn from

Equations
    sequence model:   h_t   = GRU(h_{t-1}, MLP([z_{t-1}, a_{t-1}]))
    posterior:        z_t   ~ q(z_t | h_t, e_t)      with e_t = encoder(symlog(o_t))
    prior / dynamics: z^_t  ~ p(z_t | h_t)
    feature for heads: feat_t = concat(h_t, z_t)

Episode boundaries
    Where `is_first[t]` is set, h_{t-1}, z_{t-1} and a_{t-1} are replaced by the
    initial state before the step: a learned h (tanh of a parameter) and the mode
    of its prior for z, with a zero action.
"""

import torch
import torch.nn as nn

from baselines.dreamerv3.networks import OneHotDist


def _block(in_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, out_dim, bias=False), nn.LayerNorm(out_dim), nn.SiLU())


class NormGRUCell(nn.Module):
    """DreamerV3's GRU: one LayerNormed projection, update gate biased towards keeping h."""

    def __init__(self, in_dim, deter):
        super().__init__()
        self.proj = nn.Linear(in_dim + deter, 3 * deter, bias=False)
        self.norm = nn.LayerNorm(3 * deter)

    def forward(self, x, h):
        reset, cand, update = self.norm(self.proj(torch.cat([x, h], -1))).chunk(3, -1)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1)
        return update * cand + (1 - update) * h


class RSSM(nn.Module):
    def __init__(self, embed_dim, action_dim, deter=512, groups=32, classes=32, hidden=512, unimix=0.01):
        super().__init__()
        self.deter, self.groups, self.classes, self.unimix = deter, groups, classes, unimix
        self.stoch_dim = groups * classes
        self.feat_dim = deter + self.stoch_dim
        self.h0 = nn.Parameter(torch.zeros(deter))
        self.img_in = _block(self.stoch_dim + action_dim, hidden)
        self.gru = NormGRUCell(hidden, deter)
        self.img_out = nn.Sequential(_block(deter, hidden), nn.Linear(hidden, self.stoch_dim))
        self.obs_out = nn.Sequential(_block(deter + embed_dim, hidden), nn.Linear(hidden, self.stoch_dim))

    def _dist(self, logits):
        return OneHotDist(logits, self.unimix)

    def _logits(self, head, x):
        return head(x).reshape(*x.shape[:-1], self.groups, self.classes)

    def initial(self, batch_size):
        deter = torch.tanh(self.h0).expand(batch_size, -1)
        logits = self._logits(self.img_out, deter)
        stoch = self._dist(logits).mode().flatten(-2)
        return {"deter": deter, "stoch": stoch, "logits": logits}

    def observe(self, embed, action, is_first, state=None):
        """embed [B,T,E], action [B,T,A] (a_{t-1} aligned with o_t), is_first [B,T] -> posts, priors ([B,T,...])."""
        B, T = embed.shape[:2]
        init = self.initial(B)
        if state is None:
            state = init
            is_first = is_first.clone()
            is_first[:, 0] = True
        posts, priors = [], []
        for t in range(T):
            state, prior = self.obs_step(state, action[:, t], embed[:, t], is_first[:, t], init=init)
            posts.append(state)
            priors.append(prior)
        stack = lambda xs: {k: torch.stack([x[k] for x in xs], 1) for k in xs[0]}
        return stack(posts), stack(priors)

    def obs_step(self, prev_state, prev_action, embed, is_first, sample=True, init=None):
        """Single filtering step -> post, prior. is_first [B] resets the previous state and action."""
        if is_first is not None:
            init = self.initial(embed.shape[0]) if init is None else init
            keep = (~is_first).unsqueeze(-1)
            prev_state = {k: torch.where(keep, prev_state[k], init[k]) for k in ("deter", "stoch")}
            prev_action = prev_action * keep.to(prev_action.dtype)
        prior = self.img_step(prev_state, prev_action, sample)
        return self.posterior(prior["deter"], embed, sample), prior

    def posterior(self, deter, embed, sample=True):
        logits = self._logits(self.obs_out, torch.cat([deter, embed], -1))
        dist = self._dist(logits)
        stoch = (dist.sample() if sample else dist.mode()).flatten(-2)
        return {"deter": deter, "stoch": stoch, "logits": logits}

    def img_step(self, prev_state, prev_action, sample=True):
        x = self.img_in(torch.cat([prev_state["stoch"], prev_action], -1))
        deter = self.gru(x, prev_state["deter"])
        logits = self._logits(self.img_out, deter)
        dist = self._dist(logits)
        stoch = (dist.sample() if sample else dist.mode()).flatten(-2)
        return {"deter": deter, "stoch": stoch, "logits": logits}

    def imagine(self, start_state, policy, horizon):
        """
        start_state: dict of [M, ...]; policy: feat [M, F] -> action [M, A].
        Returns (states dict of [H+1, M, ...] including the start, actions [H, M, A]).
        The policy sees detached features; gradients reach its parameters through
        its actions and the dynamics (backprop through the learned model).
        """
        state, states, actions = start_state, [start_state], []
        for _ in range(horizon):
            action = policy(self.feat(state).detach())
            state = self.img_step(state, action)
            states.append(state)
            actions.append(action)
        return {k: torch.stack([s[k] for s in states]) for k in start_state}, torch.stack(actions)

    def feat(self, state):
        return torch.cat([state["deter"], state["stoch"]], -1)

    def kl_loss(self, posts, priors, free_bits=1.0):
        """
        dyn_loss = max(free_bits, KL[sg(post) || prior])   (trains the prior)
        rep_loss = max(free_bits, KL[post || sg(prior)])   (trains the encoder)
        KL is summed over all categoricals. Returns two tensors shaped like the batch dims.
        """
        post, prior = posts["logits"], priors["logits"]
        dyn = self._dist(post.detach()).kl(self._dist(prior))
        rep = self._dist(post).kl(self._dist(prior.detach()))
        return dyn.clamp(min=free_bits), rep.clamp(min=free_bits)
