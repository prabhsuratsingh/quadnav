"""
DreamerV3 hyperparameters.

One dataclass `DreamerV3Config` holding every hyperparameter, so train_dreamerv3.py
can build it from CLI args and save it in the run's config.json (like train_mbpo.py does).

Paper defaults (DreamerV3, Hafner et al. 2023, appendix "Hyperparameters"):
  World model
    rssm deter (GRU) size ........ 512 (S) / 1024 (M) / 4096 (XL)
    stoch: 32 categoricals x 32 classes
    hidden units (MLPs) .......... 512 (S) / 640 (M)
    MLP layers (enc/dec/heads) ... 2-3, LayerNorm + SiLU
    unimix ....................... 0.01   (1 % uniform mixed into all categoricals)
    free bits .................... 1.0 nat (clip KL below 1)
    loss scales .................. beta_pred = 1.0, beta_dyn = 0.5, beta_rep = 0.1
    learning rate ................ 1e-4, Adam eps 1e-8, grad clip 1000
  Actor-critic
    imagination horizon .......... 15
    discount gamma ............... 0.997   (horizon ~333 steps)
    lambda ....................... 0.95
    actor lr / critic lr ......... 3e-5 / 3e-5, grad clip 100
    entropy scale eta ............ 3e-4
    return normalisation ......... percentile 5..95, EMA decay 0.99, max(1, S)
    critic EMA (slow target) ..... decay 0.98, regulariser weight 1.0
    two-hot bins ................. 255 in symlog space over [-20, 20]
  Training
    batch size / sequence length . 16 / 64
    replay ratio ................. 512 replayed steps per env step
                                   -> with N parallel envs: gradient steps per vector
                                      step = N * replay_ratio / (B * T)
    pretrain / prefill ........... ~5k random env steps before learning

`DreamerV3Config.preset(size)`:
  small  (GTX 1650 local):  deter 256, hidden 256, stoch 16x16
  large  (vast.ai GPU):     deter 512, hidden 512, stoch 32x32 (paper "S")

Quadrotor-specific notes
  * Observation is the 80-D vector from quadnav.Task (goal dir/dist, vel, rot6d,
    rates, 64 rays). Encoder and decoder are MLPs on symlog(obs). No CNN.
  * Action space is continuous [-1, 1]^4: tanh-squashed Normal actor, trained by
    backpropagating returns through the learned dynamics (see actor_critic.py).
  * The control step is dt = 0.05 s, so gamma = 0.997 sees about 16 s ahead, longer
    than an episode (max 300 steps = 15 s). That's fine, but worth an ablation
    against gamma = 0.99.
"""

from dataclasses import dataclass, replace


@dataclass
class DreamerV3Config:
    # World model
    deter: int = 512
    groups: int = 32
    classes: int = 32
    hidden: int = 512
    mlp_layers: int = 2
    unimix: float = 0.01
    free_bits: float = 1.0
    beta_pred: float = 1.0
    beta_dyn: float = 0.5
    beta_rep: float = 0.1
    model_lr: float = 1e-4
    model_eps: float = 1e-8
    model_grad_clip: float = 1000.0
    num_bins: int = 255
    bin_low: float = -20.0
    bin_high: float = 20.0

    # Actor-critic
    horizon: int = 15
    gamma: float = 0.997
    lam: float = 0.95
    actor_lr: float = 3e-5
    critic_lr: float = 3e-5
    ac_eps: float = 1e-5
    ac_grad_clip: float = 100.0
    entropy_scale: float = 3e-4
    return_norm_decay: float = 0.99
    slow_critic_decay: float = 0.98
    slow_reg: float = 1.0
    actor_min_std: float = 0.1
    actor_max_std: float = 1.0

    # Training
    batch_size: int = 16
    seq_len: int = 64

    @classmethod
    def preset(cls, size="small", **overrides):
        cfg = cls()
        if size == "small":
            cfg = replace(cfg, deter=256, hidden=256, groups=16, classes=16)
        elif size != "large":
            raise ValueError(f"unknown size {size!r}")
        return replace(cfg, **overrides)
