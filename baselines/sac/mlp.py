import torch.nn as nn

def mlp(in_dim, hidden_dim, out_dim, layer_norm=False):
    """Two hidden layers. LayerNorm after each hidden Linear keeps critics stable at high update-to-data ratios."""
    norm = (lambda: nn.LayerNorm(hidden_dim)) if layer_norm else (lambda: nn.Identity())
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        norm(),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        norm(),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )
