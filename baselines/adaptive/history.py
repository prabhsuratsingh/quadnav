"""
Online identification of the drone from recent flight (standard track: observations and actions only).

A history is the last H transitions of the current episode. Each one is a token
    [motion features before (12), action (4), change of the motion features (12), valid (1)]
where the motion features are the observation's velocity, attitude (rot6d) and body rates, all
in the drone's canonical units. Slots before the start of the episode are zero.

`HistoryEncoder` maps a history to a code z. It is trained to make z useful for predicting the
next change of velocity and body rates (`MotionPredictor`), which depends on exactly the hidden
quantities that matter in flight: true mass, thrust, drag, motor lag and rate gains. No hidden
parameter is ever used as a training target.
"""

import torch
import torch.nn as nn

from baselines.common.replay_buffer import ReplayBuffer

MOTION = slice(4, 16)  # velocity 3, rot6d 6, body rates 3 (after goal direction 3 and distance 1)
NUM_TARGETS = 6  # velocity and body rates
TOKEN_DIM = 12 + 4 + 12 + 1
DELTA_SCALE = 5.0  # changes per step are small; bring them near unit scale


def tokens(obs, action, next_obs):
    """[..., TOKEN_DIM] tokens of transitions."""
    m, m_next = obs[..., MOTION], next_obs[..., MOTION]
    return torch.cat([m, action, DELTA_SCALE * (m_next - m), torch.ones_like(action[..., :1])], dim=-1)


class HistoryReplayBuffer(ReplayBuffer):
    """
    ReplayBuffer whose samples carry the history before `obs` and before `next_obs`.

    Every vector step appends one row per env, so the transition k steps earlier in the same env
    is k * num_envs rows back, and it belongs to the same episode iff k <= t. Nothing extra is
    stored. The buffer must never wrap (capacity >= all transitions of the run).
    """

    def __init__(self, capacity, num_envs, horizon, device="cuda", obs_dim=None):
        super().__init__(-(-int(capacity) // num_envs) * num_envs, device, obs_dim)
        self.num_envs, self.horizon = num_envs, horizon

    def add_batch(self, **batch):
        n = batch["state"].shape[0]
        if n != self.num_envs or self.size + n > self.capacity:
            raise ValueError("HistoryReplayBuffer takes whole vector steps and must not wrap")
        super().add_batch(**batch)

    def history(self, idx, t, back):
        """[B, H, TOKEN_DIM]: transitions back, back + 1, ... steps before rows idx, newest first."""
        k = torch.arange(back, back + self.horizon, device=self.device)
        rows = idx[:, None] - k * self.num_envs
        valid = (k <= t[:, None]).unsqueeze(-1)
        rows = rows.clamp(min=0)
        d = self.data
        return tokens(d["obs"][rows].float(), d["action"][rows], d["next_obs"][rows].float()) * valid

    def sample(self, batch_size):
        back = (torch.rand(batch_size, device=self.device) * self._window_t).long()
        idx = (self._ptr_t - 1 - torch.minimum(back, self._window_t - 1)) % self.capacity
        out = {k: (v[idx].float() if v.dtype == torch.float16 else v[idx]) for k, v in self.data.items()}
        out["history"] = self.history(idx, out["t"], 1)
        out["next_history"] = self.history(idx, out["t"], 0)  # starts with this very transition
        return out


class HistoryTracker:
    """The same histories, kept online while flying: call it once per env step, before acting,
    with the observation and the episode step; then record the action taken."""

    def __init__(self, horizon):
        self.horizon, self.h = horizon, None

    def observe(self, obs, steps):
        n = obs.shape[0]
        if self.h is None or self.h.shape[0] != n or self.h.device != obs.device:
            self.h = obs.new_zeros(n, self.horizon, TOKEN_DIM)
            self.obs, self.action = obs.clone(), obs.new_zeros(n, 4)
        new = tokens(self.obs, self.action, obs)[:, None]
        running = (steps > 0)[:, None, None]
        self.h = torch.cat([new, self.h[:, :-1]], dim=1) * running  # a new episode starts empty
        self.obs = obs.clone()
        return self.h

    def record(self, action):
        self.action = action.clone()


class HistoryEncoder(nn.Module):
    """
    One shared network reads every step (with the action before it, since motors lag) and the
    results are averaged over the valid steps; the newest steps also enter directly, because
    they set the current motor thrust. Averaging is what identifies a mass from many noisy
    single-step estimates: on held-out drones it explained about twice as much of the hidden
    mass as a flat MLP over the same history.
    """

    def __init__(self, horizon, code_dim=16, hidden=128, recent=4):
        super().__init__()
        self.recent = min(recent, horizon)
        self.step = nn.Sequential(nn.Linear(TOKEN_DIM + 4, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden // 2))
        self.head = nn.Sequential(nn.Linear(hidden // 2 + 1 + self.recent * TOKEN_DIM, hidden), nn.LayerNorm(hidden),
                                  nn.ReLU(), nn.Linear(hidden, code_dim), nn.Tanh())

    def forward(self, history):
        action = history[..., 12:16]
        before = torch.cat([action[:, 1:], torch.zeros_like(action[:, :1])], dim=1)
        valid = history[..., -1:]
        steps = (self.step(torch.cat([history, before], -1)) * valid).sum(1) / valid.sum(1).clamp(min=1)
        return self.head(torch.cat([steps, valid.mean(1), history[:, :self.recent].flatten(1)], dim=-1))


class MotionPredictor(nn.Module):
    """Next change of velocity and body rates from the motion features, the action, the known context and z."""

    def __init__(self, code_dim, context_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12 + 4 + context_dim + code_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, NUM_TARGETS))

    def forward(self, obs, action, context, code):
        return self.net(torch.cat([obs[..., MOTION], action, context, code], dim=-1))


class DroneIdentifier:
    """The encoder and predictor with their optimizer. z never receives gradients from the policy or critic."""

    def __init__(self, horizon, context_slice, code_dim=16, lr=1e-3, device="cpu"):
        self.context = context_slice
        self.code_dim, self.horizon = code_dim, horizon
        self.encoder = HistoryEncoder(horizon, code_dim).to(device)
        self.predictor = MotionPredictor(code_dim, context_slice.stop - context_slice.start).to(device)
        self.params = [*self.encoder.parameters(), *self.predictor.parameters()]
        self.scale = torch.ones(NUM_TARGETS, device=device)
        self.optimizer = torch.optim.Adam(self.params, lr=lr, capturable=torch.device(device).type == "cuda")

    @staticmethod
    def target(obs, next_obs):
        d = next_obs[..., MOTION] - obs[..., MOTION]
        return torch.cat([d[..., 0:3], d[..., 9:12]], dim=-1)

    @torch.no_grad()
    def set_scale(self, obs, next_obs):
        """Fix the per-output normalization from the first real data."""
        self.scale.copy_(self.target(obs, next_obs).std(0).clamp(min=1e-4))

    def loss(self, batch):
        pred = self.predictor(batch["obs"], batch["action"], batch["obs"][:, self.context], self.encoder(batch["history"]))
        return ((pred - self.target(batch["obs"], batch["next_obs"]) / self.scale) ** 2).mean()

    def update(self, batch):
        loss = self.loss(batch)
        self.optimizer.zero_grad()
        loss.backward(inputs=self.params)
        self.optimizer.step()
        return loss.detach()

    @torch.no_grad()
    def code(self, history):
        return self.encoder(history)

    def state_dict(self):
        return {"encoder": self.encoder.state_dict(), "predictor": self.predictor.state_dict(), "scale": self.scale}

    def load_state_dict(self, d):
        self.encoder.load_state_dict(d["encoder"])
        self.predictor.load_state_dict(d["predictor"])
        self.scale.copy_(d["scale"])
