"""
Probabilistic dynamics ensemble (MBPO / PETS style), vectorized over members.

Learns  p(Δs | s, a)  for the 15-D drone state only. Geometry, reward and
termination are computed exactly by quadnav.Task (the hybrid design).

  * input: (v, rot6d, ω, a). Absolute position is left out because the
    dynamics are translation invariant.
  * target: Δs = s' - s (all 15 dims, including Δp)
  * Gaussian NLL with learned soft bounds on the log-variance
  * bootstrapped members, holdout early stopping, elite selection
  * at sampling time each sample uses its own randomly chosen elite
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from quadnav import orthonormalize_state

STATE_DIM = 15
POS_DIMS = 3


class EnsembleLinear(nn.Module):
    def __init__(self, ensemble_size, in_dim, out_dim, weight_decay=0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, out_dim))
        self.weight_decay = weight_decay
        nn.init.trunc_normal_(self.weight, std=1.0 / (2.0 * in_dim**0.5))

    def forward(self, x):  # x [E, B, in]
        return torch.baddbmm(self.bias, x, self.weight)

    def decay_loss(self):
        return self.weight_decay * 0.5 * (self.weight**2).sum()


class EnsembleNet(nn.Module):
    def __init__(self, ensemble_size, in_dim, out_dim, hidden_dim=200, num_layers=4):
        super().__init__()
        decays = [2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4]
        dims = [in_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList(
            EnsembleLinear(ensemble_size, dims[i], dims[i + 1], decays[min(i, 3)]) for i in range(num_layers)
        )
        self.head = EnsembleLinear(ensemble_size, hidden_dim, 2 * out_dim, decays[-1])
        self.max_logvar = nn.Parameter(torch.full((1, 1, out_dim), 0.5))
        self.min_logvar = nn.Parameter(torch.full((1, 1, out_dim), -10.0))

    def forward(self, x):
        for layer in self.layers:
            x = F.silu(layer(x))
        mean, logvar = self.head(x).chunk(2, dim=-1)
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar

    def decay_loss(self):
        return sum(layer.decay_loss() for layer in [*self.layers, self.head])


class EnsembleDynamics:
    def __init__(
        self,
        action_dim=4,
        ensemble_size=7,
        num_elites=5,
        hidden_dim=200,
        lr=1e-3,
        device="cuda",
    ):
        self.device = torch.device(device)
        self.ensemble_size = ensemble_size
        self.num_elites = num_elites
        self.in_dim = STATE_DIM - POS_DIMS + action_dim
        self.net = EnsembleNet(ensemble_size, self.in_dim, STATE_DIM, hidden_dim).to(self.device)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.elites = torch.arange(num_elites, device=self.device)

        self.in_mean = torch.zeros(self.in_dim, device=self.device)
        self.in_std = torch.ones(self.in_dim, device=self.device)
        self.out_mean = torch.zeros(STATE_DIM, device=self.device)
        self.out_std = torch.ones(STATE_DIM, device=self.device)
        self.trained = False

    # ------------------------------------------------------------------
    def _inputs(self, state, action):
        return torch.cat([state[..., POS_DIMS:], action], dim=-1)

    def _norm_in(self, x):
        return (x - self.in_mean) / self.in_std

    def _fit_normalizers(self, x, y):
        self.in_mean, self.in_std = x.mean(0), x.std(0).clamp(min=1e-6)
        self.out_mean, self.out_std = y.mean(0), y.std(0).clamp(min=1e-6)

    def _loss(self, x, y, use_var=True):
        mean, logvar = self.net(x)
        if use_var:
            inv_var = torch.exp(-logvar)
            nll = (((mean - y) ** 2) * inv_var + logvar).mean(dim=(1, 2)).sum()
            return nll + 0.01 * (self.net.max_logvar.sum() - self.net.min_logvar.sum()) + self.net.decay_loss()
        return ((mean - y) ** 2).mean(dim=(1, 2))  # per-member MSE

    # ------------------------------------------------------------------
    def train(
        self,
        state,
        action,
        next_state,
        batch_size=256,
        holdout_ratio=0.2,
        max_holdout=5000,
        max_epochs=None,
        max_epochs_since_update=5,
    ):
        """Train on all given transitions with holdout early stopping. Returns logs."""
        x = self._inputs(state, action)
        y = next_state - state
        n = x.shape[0]
        perm = torch.randperm(n, device=self.device)
        n_hold = min(int(n * holdout_ratio), max_holdout)
        hold_idx, train_idx = perm[:n_hold], perm[n_hold:]

        self._fit_normalizers(x[train_idx], y[train_idx])
        xn, yn = self._norm_in(x), (y - self.out_mean) / self.out_std
        x_hold = xn[hold_idx][None].expand(self.ensemble_size, -1, -1)
        y_hold = yn[hold_idx][None].expand(self.ensemble_size, -1, -1)

        n_train = train_idx.numel()
        boot = train_idx[torch.randint(0, n_train, (self.ensemble_size, n_train), device=self.device)]

        best = self._holdout(x_hold, y_hold)
        best_state = copy.deepcopy(self.net.state_dict())
        epochs_since_update, epoch, train_losses = 0, 0, []
        while True:
            shuffled = boot.gather(1, torch.argsort(torch.rand_like(boot, dtype=torch.float32), dim=1))
            for start in range(0, n_train, batch_size):
                idx = shuffled[:, start : start + batch_size]
                loss = self._loss(xn[idx], yn[idx])
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()
                train_losses.append(loss.item())
            epoch += 1

            hold = self._holdout(x_hold, y_hold)
            improved = (best - hold) / best.clamp(min=1e-8) > 0.01
            if improved.any():
                best = torch.where(improved, hold, best)
                # Keep the improved members' weights (other members keep their best).
                current = self.net.state_dict()
                for k, v in current.items():
                    if v.shape[0] == self.ensemble_size:
                        best_state[k][improved] = v[improved].clone()
                    else:
                        best_state[k] = v.clone()
                epochs_since_update = 0
            else:
                epochs_since_update += 1
            if epochs_since_update >= max_epochs_since_update or (max_epochs and epoch >= max_epochs):
                break

        self.net.load_state_dict(best_state)
        hold = self._holdout(x_hold, y_hold)
        self.elites = torch.argsort(hold)[: self.num_elites]
        self.trained = True
        return {
            "model_epochs": epoch,
            "model_train_loss": float(np.mean(train_losses[-max(1, n_train // batch_size) :])),
            "model_holdout_mse": float(hold[self.elites].mean()),
            "model_n": n,
        }

    @torch.no_grad()
    def _holdout(self, x, y):
        return self._loss(x, y, use_var=False)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_all(self, state, action):
        """Mean and std of every member's Δs prediction, de-normalized. [E, B, 15] each."""
        x = self._norm_in(self._inputs(state, action))
        mean, logvar = self.net(x[None].expand(self.ensemble_size, -1, -1))
        return mean * self.out_std + self.out_mean, torch.exp(0.5 * logvar) * self.out_std

    @torch.no_grad()
    def predict_members(self, state, action):
        """Per-member inputs [E, B, ...] -> per-member mean next state [E, B, 15]."""
        x = self._norm_in(self._inputs(state, action))
        mean, _ = self.net(x)
        return orthonormalize_state(state + mean * self.out_std + self.out_mean)

    @torch.no_grad()
    def step(self, state, action, deterministic=False):
        """Sample s' for each row, using a randomly chosen elite per row."""
        mean, std = self.predict_all(state, action)
        b = state.shape[0]
        member = self.elites[torch.randint(0, self.num_elites, (b,), device=self.device)]
        rows = torch.arange(b, device=self.device)
        delta = mean[member, rows]
        if not deterministic:
            delta = delta + std[member, rows] * torch.randn_like(delta)
        return orthonormalize_state(state + delta)

    @torch.no_grad()
    def disagreement(self, state, action):
        """Epistemic uncertainty: std across elite means (position part), [B]."""
        mean, _ = self.predict_all(state, action)
        return mean[self.elites, :, :3].std(0).norm(dim=-1)

    def state_dict(self):
        return {
            "net": self.net.state_dict(),
            "elites": self.elites,
            "norm": (self.in_mean, self.in_std, self.out_mean, self.out_std),
        }

    def load_state_dict(self, d):
        self.net.load_state_dict(d["net"])
        self.elites = d["elites"].to(self.device)
        self.in_mean, self.in_std, self.out_mean, self.out_std = (t.to(self.device) for t in d["norm"])
        self.trained = True
