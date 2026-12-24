"""
Train PPO on a quadrotor navigation suite or stage (standard track: observations only).

    python -m baselines.train_ppo --suite Forest
    python -m baselines.train_ppo --suite CrossEmbodiment --total-steps 5000000 --protocol-at 100000 1000000
    python -m baselines.train_ppo --stage stage2_open --num-envs 256 --total-steps 300000   # a quick check

PPO is on-policy: it needs many env steps, and gets them cheaply from thousands of envs on one
GPU. The env, maps, in-training evaluations and final protocol are the same as for the other
baselines (baselines/train_mbpo.py: build_envs, evaluate, run_protocol).
"""

import argparse
import json
import os
import time

import torch

from baselines.common.logger import Logger
from baselines.common.protocol_eval import Milestones, add_milestone_args, run_protocol
from baselines.configs.experiments import add_experiment_args, run_name
from baselines.ppo.ppo import PPO, PPOConfig
from baselines.train_mbpo import build_envs, evaluate, set_seed
from quadnav.suites import STAGES


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    run_dir = args.run_dir or os.path.join("runs", f"{run_name(args)}_ppo_s{args.seed}_{time.strftime('%m%d-%H%M%S')}")
    logger = Logger(run_dir, config=vars(args))
    env, eval_sets = build_envs(args, device)
    print(f"ppo, {env.n} envs, device={device}, run_dir={run_dir}", flush=True)

    cfg = PPOConfig(rollout_steps=args.rollout_steps, epochs=args.epochs, minibatches=args.minibatches, lr=args.lr,
                    gamma=args.gamma, gae_lambda=args.gae_lambda, clip=args.clip, entropy_coef=args.entropy_coef,
                    hidden=args.hidden, target_kl=args.target_kl)
    agent = PPO(env.obs_dim, env.action_dim, env.n, cfg, device, action_prior=env.hover_action)
    policy = lambda obs, env: agent.act(obs, deterministic=True)
    milestones = Milestones(args, "ppo", run_dir, device)

    obs = env.reset()
    steps, next_eval, recent, logs, start = 0, args.eval_every, [], {}, time.time()
    results = {}
    while steps < args.total_steps:
        out = env.step(agent.explore(obs))
        obs = out["obs"]
        steps += env.n
        if out["episode"] is not None:
            recent.append(out["episode"]["success"].float())
        if agent.observe(out):
            logs = agent.update(obs)
        milestones(steps, policy)
        if steps >= next_eval or steps >= args.total_steps:
            next_eval += args.eval_every
            train_success = float(torch.cat(recent).mean()) if recent else float("nan")
            recent = []
            results = evaluate(eval_sets, agent, None, steps, logger, run_dir, save_episodes=0)
            sps = steps / (time.time() - start)
            logger.log("train", steps, train_success=train_success, **logs, sps=sps)
            torch.save({"agent": agent.state_dict(), "steps": steps, "args": vars(args)}, os.path.join(run_dir, "checkpoint.pt"))
            line = " ".join(f"{n}={r['success_rate']:.2f}" for n, r in results.items())
            print(f"[{steps:9d}] {time.time() - start:6.0f}s {sps:7.0f} steps/s train_success={train_success:.2f} {line} "
                  f"std={logs.get('action_std', float('nan')):.3f} kl={logs.get('approx_kl', float('nan')):.4f}", flush=True)
    logger.close()
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(results, f, indent=2)
    run_protocol(args, policy, "ppo", run_dir, device, steps)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="stage2_open", choices=list(STAGES))
    add_experiment_args(p)
    add_milestone_args(p)
    p.add_argument("--policy-rate", choices=["fixed", "scaled"], default=None,
                   help="body-scaled suites: override the suite's policy rate (an ablation; recorded in the result)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--total-steps", type=int, default=5_000_000)
    p.add_argument("--max-episode-steps", type=int, default=300)
    p.add_argument("--start-yaw-noise", type=float, default=None,
                   help="training starts within +-x rad of the goal direction (default: the suite's)")
    p.add_argument("--train-maps", type=int, default=500)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=250_000)

    d = PPOConfig()
    p.add_argument("--rollout-steps", type=int, default=d.rollout_steps)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--minibatches", type=int, default=d.minibatches)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--gae-lambda", type=float, default=d.gae_lambda)
    p.add_argument("--clip", type=float, default=d.clip)
    p.add_argument("--entropy-coef", type=float, default=d.entropy_coef)
    p.add_argument("--hidden", type=int, default=d.hidden)
    p.add_argument("--target-kl", type=float, default=d.target_kl)
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
