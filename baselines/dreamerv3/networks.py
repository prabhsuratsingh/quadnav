"""
Building blocks shared by the DreamerV3 world model and actor-critic.

symlog(x) = sign(x) * log(1 + |x|),  symexp(x) = sign(x) * (exp(|x|) - 1)
    Used on encoder inputs, decoder targets, and (via two-hot) reward/value targets.

MLP(in_dim, out_dim, hidden, layers)
    Linear -> LayerNorm -> SiLU blocks, then an output Linear.
    DreamerV3 zero-initialises the output layers of the reward head and the critic,
    so early predictions are 0.

TwoHotDist(logits, bins)
    Discrete regression over fixed bins in symlog space (255 bins, -20..20).
      * `mean()` -> symexp(sum(softmax(logits) * bins))
      * `log_prob(target)` -> two-hot encode symlog(target) onto the two nearest
        bins, then cross-entropy with the logits.
    Used by the reward head and the critic.

OneHotDist(logits, unimix=0.01)
    probs = (1 - unimix) * softmax(logits) + unimix / num_classes
    Straight-through sampling: sample + probs - probs.detach().
    Used for the RSSM's stochastic categoricals.

ReturnNormalizer
    Tracks the EMA of the 5th and 95th percentiles of lambda-returns.
    scale S = max(1, P95 - P5). Advantages are divided by S, not standardised.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * torch.expm1(torch.abs(x))


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=512, layers=2, zero_init_out=False):
        super().__init__()
        blocks, d = [], in_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden, bias=False), nn.LayerNorm(hidden), nn.SiLU()]
            d = hidden
        self.body = nn.Sequential(*blocks)
        self.out = nn.Linear(d, out_dim)
        if zero_init_out:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.body(x))


class TwoHotDist:
    def __init__(self, logits, low=-20.0, high=20.0):
        """logits [..., num_bins] -> distribution over symlog-spaced bins."""
        self.logits = logits
        self.bins = torch.linspace(low, high, logits.shape[-1], device=logits.device)

    def mean(self):
        """[...]  expected value in the original (symexp) space."""
        return symexp((F.softmax(self.logits, -1) * self.bins).sum(-1))

    def log_prob(self, target):
        """target [...] (original space) -> log-likelihood [...] under two-hot encoding."""
        x = symlog(target).clamp(self.bins[0], self.bins[-1])
        hi = torch.searchsorted(self.bins, x.contiguous()).clamp(1, len(self.bins) - 1)
        lo = hi - 1
        w_hi = (x - self.bins[lo]) / (self.bins[hi] - self.bins[lo])
        log_probs = F.log_softmax(self.logits, -1)
        lp_lo = log_probs.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
        lp_hi = log_probs.gather(-1, hi.unsqueeze(-1)).squeeze(-1)
        return (1 - w_hi) * lp_lo + w_hi * lp_hi


class OneHotDist:
    def __init__(self, logits, unimix=0.01):
        """logits [..., groups, classes]. Unimix-smoothed categorical with straight-through sampling."""
        probs = F.softmax(logits, -1)
        if unimix > 0:
            probs = (1 - unimix) * probs + unimix / probs.shape[-1]
        self.probs = probs
        self.log_probs = torch.log(probs)

    def _straight_through(self, idx):
        # scatter instead of F.one_hot, which syncs with the host to validate idx (breaks CUDA graphs)
        onehot = torch.zeros_like(self.probs).scatter_(-1, idx.unsqueeze(-1), 1.0)
        return onehot + self.probs - self.probs.detach()

    def sample(self):
        u = torch.rand_like(self.probs).clamp_(1e-6, 1 - 1e-6)
        return self._straight_through((self.log_probs.detach() - torch.log(-torch.log(u))).argmax(-1))  # Gumbel-max

    def mode(self):
        return self._straight_through(self.probs.argmax(-1))

    def entropy(self):
        """[..., groups]"""
        return -(self.probs * self.log_probs).sum(-1)

    def kl(self, other):
        """KL[self || other] summed over groups and classes -> [...]"""
        return (self.probs * (self.log_probs - other.log_probs)).sum((-2, -1))


def percentiles(x, lo, hi):
    """Nearest-rank percentiles (fractions in [0, 1]) of all elements, without host syncs (torch.quantile validates q on the host)."""
    s = x.detach().float().flatten().sort().values
    n = s.numel() - 1
    return s[round(lo * n)], s[round(hi * n)]


class ReturnNormalizer(nn.Module):
    """EMA of the 5th / 95th return percentiles, kept as buffers (moves with .to(), saved in state_dict)."""

    def __init__(self, decay=0.99, low_pct=5.0, high_pct=95.0):
        super().__init__()
        self.decay = decay
        self.pcts = (low_pct / 100.0, high_pct / 100.0)
        self.register_buffer("low", torch.zeros(()))
        self.register_buffer("high", torch.zeros(()))

    @torch.no_grad()
    def update(self, returns):
        """Update the EMA percentiles from a batch of lambda-returns. Returns scale S = max(1, P95 - P5)."""
        lo, hi = percentiles(returns, *self.pcts)
        self.low.lerp_(lo, 1 - self.decay)
        self.high.lerp_(hi, 1 - self.decay)
        return self.scale()

    def scale(self):
        return (self.high - self.low).clamp(min=1.0)
