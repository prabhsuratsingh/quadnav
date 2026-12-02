"""
TD-MPC2 hyperparameters.

One dataclass `TDMPC2Config` holding every hyperparameter, so train_tdmpc2.py can
build it from CLI args and save it in the run's config.json (like train_mbpo.py does).

Defaults are the paper's "5M" single-task model (Hansen et al. 2024) and the
official implementation. `TDMPC2Config.preset("small")` gives a model that fits
a GTX 1650:
  small  (local):    latent 128, hidden 256, samples 256, iterations 4
  large  (vast.ai):  paper defaults

Quadrotor-specific notes
  * Planning runs for all N envs in one batch, as samples [N, S, H, 4], fully on the GPU.
  * Action space is [-1, 1]^4 (same as VecQuadEnv).
  * Crashes and goal reaching end episodes, so the termination head of the official
    implementation's episodic mode is on (`episodic=True`). Planning stops
    accumulating reward and value after a predicted terminal.
"""

from dataclasses import dataclass, replace


def heuristic_discount(episode_length, denom=5, lo=0.95, hi=0.995):
    """TD-MPC2's discount from episode length: (L/5 - 1) / (L/5), clipped to [0.95, 0.995]."""
    frac = episode_length / denom
    return min(max((frac - 1) / frac, lo), hi)


@dataclass
class TDMPC2Config:
    # Model
    latent_dim: int = 512
    simnorm_dim: int = 8
    hidden: int = 512
    enc_hidden: int = 256
    enc_layers: int = 2
    num_q: int = 5
    q_dropout: float = 0.01
    num_bins: int = 101
    vmin: float = -10.0  # symlog support of the two-hot bins
    vmax: float = 10.0
    episodic: bool = True  # learn a termination head and stop value accumulation at predicted terminals

    # Training
    horizon: int = 3
    rho: float = 0.5
    batch_size: int = 256
    lr: float = 3e-4
    enc_lr_scale: float = 0.3
    grad_clip: float = 20.0
    consistency_coef: float = 20.0
    reward_coef: float = 0.1
    value_coef: float = 0.1
    termination_coef: float = 1.0
    tau: float = 0.01
    discount: float = 0.983  # heuristic_discount(300)
    entropy_coef: float = 1e-4
    log_std_min: float = -10.0
    log_std_max: float = 2.0
    scale_tau: float = 0.01  # EMA rate of the Q percentile scale

    # Planning (latent MPPI)
    iterations: int = 6
    num_samples: int = 512
    num_elites: int = 64
    num_pi_trajs: int = 24
    temperature: float = 0.5
    min_std: float = 0.05
    max_std: float = 2.0
    act_with_prior: bool = False  # ablation: act with pi(z) only

    @classmethod
    def preset(cls, size="small", **overrides):
        cfg = cls()
        if size == "small":
            cfg = replace(cfg, latent_dim=128, hidden=256, enc_hidden=256, num_samples=256, iterations=4)
        elif size != "large":
            raise ValueError(f"unknown size {size!r}")
        return replace(cfg, **overrides)
