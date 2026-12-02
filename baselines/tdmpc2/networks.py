"""
Building blocks for TD-MPC2.

WHAT GOES HERE
--------------
SimNorm(simplex_dim=8)
    Reshape the latent [.., L] to [.., L/8, 8], softmax over the last dim, then
    flatten back. This keeps latents bounded and sparse-ish, which is the main
    stabiliser of TD-MPC2.

MLP(in_dim, hidden, out_dim, layers, act_last=None, dropout=0.0)
    Linear -> LayerNorm -> Mish blocks. The encoder and dynamics end in SimNorm.
    The Q-heads use dropout 0.01 in the first layer.

symlog / symexp and two-hot discrete regression (101 bins over [-10, 10] in
symlog space). Reward and Q predictions are logits over the bins:
    two_hot(x, bins)       -> [.., 101] target distribution
    two_hot_inv(logits, bins) -> scalar prediction (symexp of the expected bin)
    soft_ce(logits, target_scalar, bins) -> per-element cross-entropy loss (unreduced, so it can be masked)

QEnsemble(num_q=5)
    5 independent MLP heads over concat(z, a). The forward pass returns logits
    [num_q, B, 101]. Vectorise them (stacked weights, or torch.func) rather than a
    Python loop, for speed. dynamics/ensemble.py's EnsembleLinear is a usable pattern.

Verification hooks (tests/test_tdmpc2.py):
    * SimNorm output: each group of 8 sums to 1, and all entries are >= 0.
    * two_hot_inv(log(two_hot(x))) is approximately x inside the support.
"""

import torch.nn as nn
import torch
import torch.nn.functional as F

from baselines.dynamics.ensemble import EnsembleLinear


class SimNorm(nn.Module):
    def __init__(self, simplex_dim=8):
        super().__init__()

        self.simplex_dim = simplex_dim

    def forward(self, x):
        shape = x.shape
        assert shape[-1] % self.simplex_dim == 0, (
            f"Last dimension {shape[-1]} must be divisible "
            f"by simplex_dim={self.simplex_dim}"
        )

        x = x.reshape(*shape[:-1], -1, self.simplex_dim)
        x = nn.Softmax(dim=-1)(x)

        return x.reshape(*shape)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, layers=2, act_last=None, dropout=0.0):
        super().__init__()

        mlp_layers = []
        mlp_layers.extend([
            nn.Linear(in_dim, hidden),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden),
            nn.Mish()
        ])

        for _ in range(layers-1):
            mlp_layers.extend([
                nn.Linear(hidden, hidden),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden),
                nn.Mish()
            ])

        mlp_layers.append(nn.Linear(hidden, out_dim))

        if act_last is not None:
            mlp_layers.append(act_last)

        self.network = nn.Sequential(*mlp_layers)

    def forward(self, x):
        return self.network(x)


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * torch.expm1(torch.abs(x))


# def two_hot(x, num_bins=101, vmin=-10.0, vmax=10.0):
def two_hot(x, bins):
    x = symlog(x)

    x = x.clamp(min=bins[0], max=bins[-1])

    upper_idx = torch.searchsorted(bins, x.contiguous())
    upper_idx = upper_idx.clamp(1, len(bins) - 1)

    lower_idx = upper_idx - 1

    lower_bin = bins[lower_idx]
    upper_bin = bins[upper_idx]

    upper_weight = (x - lower_bin) / (upper_bin - lower_bin)
    lower_weight = 1.0 - upper_weight

    target = torch.zeros(
        *x.shape,
        len(bins),
        device=x.device,
        dtype=x.dtype
    )

    target.scatter_add_(
        -1,
        lower_idx.unsqueeze(-1),
        lower_weight.unsqueeze(-1)
    )

    target.scatter_add_(
        -1,
        upper_idx.unsqueeze(-1),
        upper_weight.unsqueeze(-1)
    )

    return target


# def two_hot_inv(logits, num_bins=101, vmin=-10.0, vmax=10.0):
def two_hot_inv(logits, bins):
    probs = F.softmax(logits, dim=-1)
    symlog_val = (probs * bins).sum(dim=-1)

    return symexp(symlog_val)


def make_bins(num_bins=101, vmin=-10.0, vmax=10.0, device=None):
    """Bin centres in symlog space."""
    return torch.linspace(vmin, vmax, num_bins, device=device)


def soft_ce(logits, target, bins):
    """logits [..., num_bins], target scalars [...] -> per-element cross-entropy [...]."""
    log_probs = F.log_softmax(logits, dim=-1)
    return -(two_hot(target, bins) * log_probs).sum(dim=-1)


class QEnsemble(nn.Module):
    """num_q Q-heads with stacked weights: Linear -> Dropout (first layer) -> LayerNorm -> Mish, zero-init output."""

    def __init__(self, latent_dim, action_dim, hidden, num_q=5, num_bins=101, dropout=0.01):
        super().__init__()
        self.num_q = num_q
        self.dropout = dropout
        self.layers = nn.ModuleList(
            [EnsembleLinear(num_q, latent_dim + action_dim, hidden), EnsembleLinear(num_q, hidden, hidden)]
        )
        # Per-member LayerNorm affine parameters.
        self.ln_weight = nn.Parameter(torch.ones(len(self.layers), num_q, 1, hidden))
        self.ln_bias = nn.Parameter(torch.zeros(len(self.layers), num_q, 1, hidden))
        self.out = EnsembleLinear(num_q, hidden, num_bins)
        nn.init.zeros_(self.out.weight)

    def forward(self, z, a):
        """z [..., L], a [..., A] -> logits [num_q, ..., num_bins]"""
        lead = z.shape[:-1]
        x = torch.cat([z, a], dim=-1).reshape(1, -1, z.shape[-1] + a.shape[-1]).expand(self.num_q, -1, -1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == 0 and self.dropout > 0:
                x = F.dropout(x, self.dropout, self.training)
            x = F.layer_norm(x, x.shape[-1:]) * self.ln_weight[i] + self.ln_bias[i]
            x = F.mish(x)
        return self.out(x).reshape(self.num_q, *lead, -1)


class RunningScale(nn.Module):
    """EMA of the 5th-95th percentile range of Q-values. Policy loss divides Q by max(1, range)."""

    def __init__(self, tau=0.01):
        super().__init__()
        self.tau = tau
        self.register_buffer("value", torch.ones(()))

    @torch.no_grad()
    def update(self, x):
        # Nearest-rank percentiles; torch.quantile validates q on the host, which breaks CUDA graphs.
        s = x.detach().float().flatten().sort().values
        n = s.numel() - 1
        self.value.lerp_((s[round(0.95 * n)] - s[round(0.05 * n)]).clamp(min=1.0), self.tau)

    def forward(self, x):
        return x / self.value
