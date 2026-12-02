"""
Latent-space MPPI planner of TD-MPC2.

For each of N envs in parallel, starting from z_0 = encode(obs):

    1. Sample trajectories of length H (= 3):
         * num_pi_trajs (24) from the policy prior: roll a_t = pi(z_t), z_t+1 = next(z_t, a_t)
         * the rest from N(mean, std^2), clipped to [-1, 1]
    2. Score each trajectory:
         G = sum_t gamma^t * reward(z_t, a_t) + gamma^H * Q(z_H, pi(z_H))
         using the average of 2 random Q heads, and two_hot_inv for scalars. In
         episodic mode, reward and value stop counting after a predicted terminal.
    3. Take the top 64 elites, compute weights softmax(temperature * (G - max G)), and set
         mean = weighted mean of the elite actions, std = weighted std clipped to [min_std, max_std]
    4. Repeat for `iterations`. Act with the first action:
         deterministic=True  -> the highest-scoring elite
         deterministic=False -> an elite sampled by weight, plus N(0, std) exploration noise
    5. Warm start: keep `mean` for each env and shift it left by one step for the
       next call. reset(mask) clears the envs that started a new episode.

Shapes: samples [N, S, H, A], folded to [N*S, ...] for the network calls.

Warm-start state is kept per env-set size (lazily allocated from obs.shape[0]),
so the training envs and an eval env set with a different N don't overwrite
each other's plans. reset(mask) applies to the set whose size is len(mask).

Optional extension (NOT enabled; it would not be the paper-faithful comparison):
scoring trajectories with the true simulator plus task.outcome instead of the
latent model gives "MPPI with the exact model", an upper bound close to the
original MPPI forest experiment.
"""

import torch

from baselines.tdmpc2.networks import two_hot_inv


class Planner:
    def __init__(self, world_model, action_dim, num_envs, cfg):
        self.model = world_model
        self.action_dim = action_dim
        self.cfg = cfg
        self._means = {}  # N -> warm-start mean [N, H, A]
        self.reset_size(num_envs)

    def reset_size(self, n):
        device = self.model.bins.device
        self._means[n] = torch.zeros(n, self.cfg.horizon, self.action_dim, device=device)

    def reset(self, mask=None):
        """Clear the warm-start mean for envs in mask (None = all envs of every set)."""
        if mask is None:
            for mean in self._means.values():
                mean.zero_()
            return
        mean = self._means.get(mask.shape[0])
        if mean is not None:
            mean[mask.to(mean.device)] = 0.0

    @torch.no_grad()
    def estimate_value(self, z, actions):
        """z [M, L], actions [M, H, A] -> discounted return estimate [M]."""
        m, c = self.model, self.cfg
        G = torch.zeros(z.shape[0], device=z.device)
        discount = 1.0
        alive = torch.ones_like(G)
        for t in range(actions.shape[1]):
            r = two_hot_inv(m.reward(z, actions[:, t]), m.bins)
            z = m.next(z, actions[:, t])
            G = G + discount * alive * r
            discount *= c.discount
            if c.episodic:
                alive = alive * (m.termination(z) < 0).float()  # predicted p(terminal) < 0.5
        action, _, _ = m.pi(z)
        return G + discount * alive * m.Q(z, action, return_type="avg")

    @torch.no_grad()
    def plan(self, obs, deterministic=False):
        """obs [N, obs_dim] -> action [N, A] in [-1, 1]."""
        m, c = self.model, self.cfg
        N, H, A = obs.shape[0], c.horizon, self.action_dim
        S, P, K = c.num_samples, c.num_pi_trajs, c.num_elites
        if N not in self._means:
            self.reset_size(N)
        z0 = m.encode(obs)

        actions = torch.empty(N, S, H, A, device=obs.device)
        if P > 0:
            z = z0.repeat_interleave(P, 0)
            for t in range(H):
                a, _, _ = m.pi(z)
                actions[:, :P, t] = a.view(N, P, A)
                if t < H - 1:
                    z = m.next(z, a)

        mean = torch.zeros(N, H, A, device=obs.device)
        mean[:, :-1] = self._means[N][:, 1:]
        std = torch.full((N, H, A), c.max_std, device=obs.device)
        z = z0.repeat_interleave(S, 0)

        for _ in range(c.iterations):
            noise = torch.randn(N, S - P, H, A, device=obs.device)
            actions[:, P:] = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-1, 1)
            value = self.estimate_value(z, actions.view(N * S, H, A)).view(N, S).nan_to_num(0.0)
            elite_value, elite_idx = value.topk(K, dim=1)
            elite_actions = actions.gather(1, elite_idx[:, :, None, None].expand(-1, -1, H, A))
            score = torch.softmax(c.temperature * (elite_value - elite_value[:, :1]), dim=1)  # topk is sorted
            w = score[:, :, None, None]
            mean = (w * elite_actions).sum(1)
            std = (w * (elite_actions - mean.unsqueeze(1)).pow(2)).sum(1).sqrt().clamp(c.min_std, c.max_std)

        if deterministic:
            choice = torch.zeros(N, dtype=torch.long, device=obs.device)
        else:
            choice = torch.multinomial(score, 1).squeeze(1)
        action = elite_actions[torch.arange(N, device=obs.device), choice, 0]
        if not deterministic:
            action = action + std[:, 0] * torch.randn_like(action)
        self._means[N] = mean
        return action.clamp(-1, 1)
