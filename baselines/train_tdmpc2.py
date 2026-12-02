"""
Train TD-MPC2 on a quadrotor navigation stage.

    python -m baselines.train_tdmpc2 --stage stage2_open
    python -m baselines.train_tdmpc2 --stage stage3_cylinders --num-envs 64 --size large

The loop (shared with train_dreamerv3.py, mirroring train_mbpo.py) is in world_model_training.py.
Run dir is "runs/{stage}_tdmpc2_s{seed}_{time}".

  * Random actions for --seed-steps, then planning with agent.act (the expensive part;
    the planning wall-clock per vector step is logged as act_ms).
  * utd * num_envs updates per vector step (fractional credit). Each update samples
    windows of `horizon` transitions with cross_episodes=False: steps after an
    episode end are masked. The latent targets come from next_obs, so a window of H
    transitions covers obs_0..H.
  * When seed steps end, a burst of utd * seed_steps updates (as in the paper).
  * The discount is TD-MPC2's episode-length heuristic (0.983 for 300 steps).

Diagnostic: latent consistency error ||next(z_t, a_t)...|| vs encode(obs_t+k) on eval
episodes, for k = 1..horizon (how well the latent dynamics hold up in forests).
"""

import argparse

import torch

from quadnav.suites import STAGES

from baselines.configs.experiments import add_experiment_args
from baselines.tdmpc2.agent import TDMPC2Agent
from baselines.tdmpc2.config import TDMPC2Config, heuristic_discount
from baselines.world_model_training import episode_windows, run


@torch.no_grad()
def diagnostics(agent, env, episodes):
    H = agent.cfg.horizon
    obs, act = episode_windows(env, episodes, H + 1)
    if obs is None:  # all episodes too short; keep the columns (the CSV header is fixed by the first row)
        return {"consistency_k1": float("nan"), f"consistency_k{H}": float("nan")}
    m = agent.model
    m.eval()
    target = m.encode(obs)
    z, errs = target[:, 0], []
    for t in range(H):
        z = m.next(z, act[:, t])
        errs.append(float((z - target[:, t + 1]).pow(2).mean()))
    return {"consistency_k1": errs[0], f"consistency_k{H}": errs[-1]}


def main(args):
    cfg = TDMPC2Config.preset(args.size, batch_size=args.batch_size, horizon=args.horizon,
                              act_with_prior=args.act_with_prior,
                              discount=heuristic_discount(args.max_episode_steps))
    return run(
        args, "tdmpc2", cfg,
        make_agent=lambda obs_dim, action_dim, n, device: TDMPC2Agent(obs_dim, action_dim, n, cfg, device),
        seq_len=args.horizon,
        cross_episodes=False,
        prefill_steps=args.seed_steps,
        updates_per_step=args.utd * args.num_envs,
        burst_updates=int(args.utd * args.seed_steps),
        diagnostics=diagnostics,
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    # Shared with train_mbpo.py (keep names identical so run_experiments.py can sweep all algorithms).
    p.add_argument("--stage", default="stage2_open", choices=list(STAGES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--run-dir", default=None)
    add_experiment_args(p)
    p.add_argument("--no-cuda-graph", action="store_true", help="eager updates (debugging)")
    p.add_argument("--compile", action="store_true", help="torch.compile the simulator (needs triton, Linux)")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--total-steps", type=int, default=200_000)
    p.add_argument("--max-episode-steps", type=int, default=300)
    p.add_argument("--train-maps", type=int, default=500)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=10_000)
    # TD-MPC2-specific (model hyperparameters live in tdmpc2.config.TDMPC2Config).
    p.add_argument("--size", default="small", choices=["small", "large"], help="model size preset")
    p.add_argument("--seed-steps", type=int, default=5_000)
    p.add_argument("--utd", type=float, default=1.0, help="gradient steps per real transition")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--act-with-prior", action="store_true", help="ablation: act with pi(z), no planning")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
