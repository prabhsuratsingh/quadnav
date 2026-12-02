import torch
import torch.nn as nn

from baselines.sac.mlp import mlp

class Critic(nn.Module):

    def __init__(self, obs_dim, action_dim, hidden_dim=256, layer_norm=True):
        super().__init__()

        self.net = mlp(obs_dim + action_dim, hidden_dim, 1, layer_norm)

    def forward(self, state, action):

        x = torch.cat([state, action], dim=-1)

        return self.net(x)