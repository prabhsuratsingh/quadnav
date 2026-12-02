"""
Train DreamerV3 on a quadrotor navigation stage.

    python -m baselines.train_dreamerv3 --stage stage2_open
    python -m baselines.train_dreamerv3 --stage stage3_cylinders --num-envs 64 --size large

The loop (shared with train_tdmpc2.py, mirroring train_mbpo.py) is in world_model_training.py.
Run dir is "runs/{stage}_dreamerv3_s{seed}_{time}".

Updates per vector step = num_envs * replay_ratio / (batch * seq_len), with fractional credit.
Each update samples sequences with cross_episodes=True (is_first tells the RSSM where to reset).
At the paper's replay ratio 512 one update replays B*T = 1024 steps, so with 16 envs that
is 8 updates per vector step. On a small local GPU, lower --replay-ratio for quick runs.

Diagnostic (the counterpart of MBPO's model_err_k15): open-loop imagined-ray error on eval
episodes. Filter 5 steps with the posterior, then roll the prior for 15 steps with the
logged actions and compare decoded rays with the true ones (mean abs error, rays in [0, 1]).
"""

import argparse

from quadnav.suites import STAGES

from baselines.configs.experiments import add_experiment_args
from baselines.dreamerv3.agent import DreamerV3Agent
from baselines.dreamerv3.config import DreamerV3Config
from baselines.world_model_training import episode_windows, run

CONTEXT, IMAGINE = 5, 15


def diagnostics(agent, env, episodes):
    obs, act = episode_windows(env, episodes, CONTEXT + IMAGINE)
    if obs is None:  # all episodes too short; keep the columns (the CSV header is fixed by the first row)
        errs = [float("nan")] * IMAGINE
    else:
        errs = agent.wm.open_loop_ray_error(obs, act, context=CONTEXT).tolist()
    return {"ray_err_k1": errs[0], "ray_err_k5": errs[4], "ray_err_k15": errs[14]}


def main(args):
    cfg = DreamerV3Config.preset(args.size, batch_size=args.batch_size, seq_len=args.seq_len)
    return run(
        args, "dreamerv3", cfg,
        make_agent=lambda obs_dim, action_dim, n, device: DreamerV3Agent(obs_dim, action_dim, n, cfg, device),
        seq_len=args.seq_len,
        cross_episodes=True,
        prefill_steps=args.prefill_steps,
        updates_per_step=args.num_envs * args.replay_ratio / (args.batch_size * args.seq_len),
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
    # DreamerV3-specific (model hyperparameters live in dreamerv3.config.DreamerV3Config).
    p.add_argument("--size", default="small", choices=["small", "large"], help="model size preset")
    p.add_argument("--prefill-steps", type=int, default=5_000)
    p.add_argument("--replay-ratio", type=float, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=64)
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
