"""
Sequence replay buffer shared by DreamerV3 and TD-MPC2.

Both algorithms train on contiguous sub-sequences of experience, not on
independent transitions like MBPO/SAC (`replay_buffer.py`):
  * DreamerV3 trains the RSSM on sequences of length T = 64 (batch B = 16).
  * TD-MPC2 trains on windows of H = 3 transitions (batch 256).

Data source: one call per vector step with the outputs of `VecQuadEnv.step()`:

    seq_buffer.add(
        obs=out["obs_before"],          # [N, obs_dim] observation the action was taken from
        action=out["action"],           # [N, 4] in [-1, 1]
        reward=out["reward"],           # [N]
        terminated=out["terminated"],   # [N] bool. Crash or success: continue target = 0
        truncated=out["truncated"],     # [N] bool. Timeout: NOT a terminal for value targets
        next_obs=out["next_obs"],       # [N, obs_dim] obs after the action (terminal obs of finished episodes)
    )

Storage layout
  * Per-env ring buffers on the training device, shape [N_envs, capacity_per_env, ...],
    so each env's stream is contiguous in time and a sub-sequence is a slice.
  * obs and next_obs in float16 (as replay_buffer.py does), everything else float32/bool.
  * Row t holds the transition (obs_t, action_t, reward_t, terminated_t, truncated_t,
    next_obs_t). `is_first[t]` marks the first step of an episode (Dreamer resets
    its latent state there). Episodes end at terminated OR truncated, but only
    `terminated` is a true terminal.
  * Because envs auto-reset, obs[t + 1] after a finished step belongs to the next
    episode. next_obs[t] is stored for every row, so the last transition of
    each episode stays learnable (it is the only place the terminal obs lives).

Sampling
  * `sample(batch_size, length)` -> dict of [B, L, ...] tensors: obs, next_obs (float32),
    action, reward, terminated, truncated, is_first, mask. Window starts are uniform
    over all envs and all stored steps.
  * cross_episodes=True  (DreamerV3): windows may span episode boundaries; mask is all ones.
    cross_episodes=False (TD-MPC2):  mask[b, t] = 0 for every step after the first
                                     episode end in the window (the ending step itself
                                     is kept).
"""

import torch


class SequenceBuffer:
    def __init__(self, num_envs, capacity_per_env, obs_dim, action_dim=4, device="cuda"):
        self.num_envs = num_envs
        self.cap_per_env = capacity_per_env
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = torch.device(device)
        self.capacity = num_envs * capacity_per_env

        shape = (num_envs, capacity_per_env)
        self.buffer = {
            "obs": torch.zeros(*shape, obs_dim, dtype=torch.float16, device=self.device),
            "next_obs": torch.zeros(*shape, obs_dim, dtype=torch.float16, device=self.device),
            "action": torch.zeros(*shape, action_dim, dtype=torch.float32, device=self.device),
            "reward": torch.zeros(*shape, dtype=torch.float32, device=self.device),
            "terminated": torch.zeros(*shape, dtype=torch.bool, device=self.device),
            "truncated": torch.zeros(*shape, dtype=torch.bool, device=self.device),
            "is_first": torch.zeros(*shape, dtype=torch.bool, device=self.device),
        }
        self.ptr = 0  # next write column (oldest column once full)
        self.steps_stored = 0  # columns filled, <= capacity_per_env
        # Device copies read by sample(), so a CUDA-graphed update keeps seeing the growing buffer.
        self._oldest_t = torch.zeros((), dtype=torch.long, device=self.device)
        self._stored_t = torch.zeros((), dtype=torch.long, device=self.device)
        # The first step every env records starts an episode.
        self.needs_first = torch.ones(num_envs, dtype=torch.bool, device=self.device)

    def add(self, obs, action, reward, terminated, truncated, next_obs):
        """Append one vector step (all N envs). Tensors shaped [N, ...]."""
        i = self.ptr
        terminated = torch.as_tensor(terminated, device=self.device, dtype=torch.bool)
        truncated = torch.as_tensor(truncated, device=self.device, dtype=torch.bool)
        self.buffer["obs"][:, i] = torch.as_tensor(obs, device=self.device)
        self.buffer["next_obs"][:, i] = torch.as_tensor(next_obs, device=self.device)
        self.buffer["action"][:, i] = torch.as_tensor(action, device=self.device)
        self.buffer["reward"][:, i] = torch.as_tensor(reward, device=self.device)
        self.buffer["terminated"][:, i] = terminated
        self.buffer["truncated"][:, i] = truncated
        self.buffer["is_first"][:, i] = self.needs_first

        self.needs_first = terminated | truncated
        self.ptr = (self.ptr + 1) % self.cap_per_env
        self.steps_stored = min(self.steps_stored + 1, self.cap_per_env)
        self._stored_t.fill_(self.steps_stored)
        self._oldest_t.fill_(self.ptr if self.steps_stored == self.cap_per_env else 0)

    def sample(self, batch_size, length, cross_episodes=True):
        """Return a dict of [B, L, ...] tensors (see module docstring)."""
        if batch_size <= 0 or length <= 0:
            raise ValueError("batch_size and length must be positive")
        if self.steps_stored < length:
            raise ValueError(f"have {self.steps_stored} steps per env, need sequences of length {length}")

        # Sample chronological offsets, then map them into ring positions, so a
        # window never wraps from the newest data into the oldest. Bounds come from
        # device tensors, so no host values are baked into a captured CUDA graph.
        env_idx = torch.randint(self.num_envs, (batch_size, 1), device=self.device)
        num_starts = self._stored_t - length + 1
        start = (torch.rand(batch_size, 1, device=self.device) * num_starts).long().clamp_(max=num_starts - 1)
        time_idx = (self._oldest_t + start + torch.arange(length, device=self.device)) % self.cap_per_env

        batch = {k: v[env_idx, time_idx] for k, v in self.buffer.items()}
        batch["obs"] = batch["obs"].float()
        batch["next_obs"] = batch["next_obs"].float()

        if cross_episodes:
            batch["mask"] = torch.ones(batch_size, length, device=self.device)
        else:
            ended = (batch["terminated"] | batch["truncated"]).int()
            ended_before = ended.cumsum(1) - ended  # episode ends strictly before t
            batch["mask"] = (ended_before == 0).float()
        return batch

    def __len__(self):
        """Total number of stored transitions across all envs."""
        return self.steps_stored * self.num_envs
