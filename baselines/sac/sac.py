import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from baselines.sac.actor import Actor
from baselines.sac.critic import Critic

# Argument validation syncs with the host, which CUDA-graph capture forbids.
torch.distributions.Distribution.set_default_validate_args(False)

class SAC():

    def __init__(
        self,
        obs_dim,
        action_dim,
        action_low,
        action_high,
        device="cpu",
        hidden_dim=256,
        gamma=0.99,
        tau=0.005,
        lr=3e-4,
        target_entropy=None,
        critic_layer_norm=True,
    ):

        self.device = torch.device(device)

        self.actor = Actor(obs_dim, action_dim, action_low, action_high, hidden_dim).to(self.device)

        self.critic1 = Critic(obs_dim, action_dim, hidden_dim, critic_layer_norm).to(self.device) #q1
        self.critic2 = Critic(obs_dim, action_dim, hidden_dim, critic_layer_norm).to(self.device) #q2

        self.critic1_target = copy.deepcopy(self.critic1).to(self.device) #q1_target
        self.critic2_target = copy.deepcopy(self.critic2).to(self.device) #q2_target

        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        # capturable=True keeps optimizer state on the GPU so updates can be CUDA-graphed.
        cap = self.device.type == "cuda"
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr, capturable=cap)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=lr, capturable=cap)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=lr, capturable=cap)

        self.log_alpha = torch.tensor(np.log(0.2), requires_grad=True, device=self.device, dtype=torch.float32)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr, capturable=cap)

        self.target_entropy = (
            -float(action_dim) if target_entropy is None else target_entropy
        )

        self.gamma = gamma
        self.tau = tau

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """Batched actions for a tensor of observations [B, obs_dim]."""
        if deterministic:
            mean, _ = self.actor(obs)
            return torch.tanh(mean) * self.actor.action_scale + self.actor.action_bias
        action, _, _ = self.actor.sample(obs)
        return action

    def select_action(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)

        with torch.no_grad():
            if deterministic:
                action = self.actor(obs_t)[0]
                action = torch.tanh(action) * self.actor.action_scale + self.actor.action_bias
            else:
                action, _, _ = self.actor.sample(obs_t)

        return action.cpu().numpy()[0]

    def sample_action(self, state):

        mean, log_std = self.actor(state)
        std = log_std.exp()

        dist = Normal(mean, std)
        z = dist.rsample()
        action = torch.tanh(z)

        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=1, keepdim=True)

        return action, log_prob

    def update(self, obs, action, reward, next_obs, done):
        """
        One SAC update. No host synchronisation, so it can be captured in a
        CUDA graph. Returns detached loss tensors.
        """
        reward, done = reward.reshape(-1, 1), done.reshape(-1, 1)
        critic_params = [*self.critic1.parameters(), *self.critic2.parameters()]
        actor_params = list(self.actor.parameters())

        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.sample(next_obs)

            Q1_next = self.critic1_target(next_obs, next_action)
            Q2_next = self.critic2_target(next_obs, next_action)

            min_q_next = torch.min(Q1_next, Q2_next) - self.alpha * next_log_prob

            target_Q = reward + (1 - done) * self.gamma * min_q_next

        current_Q1 = self.critic1(obs, action)
        current_Q2 = self.critic2(obs, action)

        critic1_loss = F.mse_loss(current_Q1, target_Q)
        critic2_loss = F.mse_loss(current_Q2, target_Q)

        self.critic1_optimizer.zero_grad()
        self.critic2_optimizer.zero_grad()
        (critic1_loss + critic2_loss).backward(inputs=critic_params)
        self.critic1_optimizer.step()
        self.critic2_optimizer.step()

        new_action, log_prob, _ = self.actor.sample(obs)

        Q1 = self.critic1(obs, new_action)
        Q2 = self.critic2(obs, new_action)

        Q = torch.min(Q1, Q2)

        actor_loss = (self.alpha.detach() * log_prob - Q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward(inputs=actor_params)
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward(inputs=[self.log_alpha])
        self.alpha_optimizer.step()

        with torch.no_grad():
            self._soft_update(self.critic1_target, self.critic1)
            self._soft_update(self.critic2_target, self.critic2)

        return {
            "q1_loss": critic1_loss.detach(),
            "q2_loss": critic2_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "alpha": self.alpha.detach(),
            "q_mean": current_Q1.detach().mean(),
        }

    def train(self, batch):
        return {k: float(v) for k, v in self.update(*batch).items()}

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "critic1_target": self.critic1_target.state_dict(),
            "critic2_target": self.critic2_target.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
        }

    def load_state_dict(self, d):
        for name in ("actor", "critic1", "critic2", "critic1_target", "critic2_target"):
            getattr(self, name).load_state_dict(d[name])
        with torch.no_grad():
            self.log_alpha.copy_(d["log_alpha"])

    def _soft_update(self, target, source):
        torch._foreach_lerp_(list(target.parameters()), list(source.parameters()), self.tau)
