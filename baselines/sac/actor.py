import torch.nn as nn
import torch
from torch.distributions import Normal

from baselines.sac.mlp import mlp

class Actor(nn.Module):

    def __init__(self, obs_dim, action_dim, action_low, action_high, hidden_dim=256):
        super().__init__()

        self.net = mlp(obs_dim, hidden_dim, 2 * action_dim)

        action_low = torch.as_tensor(action_low, dtype=torch.float32)
        action_high = torch.as_tensor(action_high, dtype=torch.float32)
        self.register_buffer("action_scale", (action_high - action_low) / 2.0)
        self.register_buffer("action_bias", (action_high + action_low) / 2.0)

    def forward(self, obs):

        mean, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(-5.0, 2.0)

        return mean, log_std

    def sample(self, obs):
        mean, log_std = self(obs)
        std = log_std.exp()
        normal = Normal(mean, std)

        z = normal.rsample()
        y = torch.tanh(z)
        action = y * self.action_scale + self.action_bias

        log_prob = normal.log_prob(z) - torch.log(1 - y.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        mean_action = torch.tanh(mean) * self.action_scale + self.action_bias

        return action, log_prob, mean_action