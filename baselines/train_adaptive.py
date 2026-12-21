"""
SAC on a cross-embodiment suite, in three variants that differ only in what the policy sees:

    plain      the observation (with the drone's known context). Standard track.
    oracle     also the drone's hidden parameters: what perfect identification would give.
               Privileged track.
    adaptive   also a code inferred from the last --horizon steps (baselines/adaptive/history.py),
               trained by predicting the drone's own motion. Standard track.

    python -m baselines.train_adaptive --variant adaptive --seed 0
    python -m baselines.train_adaptive --variant oracle --train-payload 1.0 1.5
    python -m baselines.train_adaptive --score runs/adaptive/adaptive_s0      # re-run the protocol

The suite's training drones never carry a payload. --train-payload LO HI makes every training
drone's true mass LO to HI times its nominal mass (log-uniform); the test drones do not change.
It is recorded in the result, and variants should be compared under the same setting.
"""

import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch

import quadnav
from quadnav import VecQuadEnv
from quadnav.eval import evaluate_suite, run_episodes, save_result, summarize

from baselines.adaptive.history import DroneIdentifier, HistoryReplayBuffer, HistoryTracker
from baselines.common.cuda_graph import GraphedStep
from baselines.common.logger import Logger
from baselines.common.protocol_eval import budget_for
from baselines.sac.sac import SAC
from baselines.train_mbpo import load_maps, set_seed

VARIANTS = ("plain", "oracle", "adaptive")
ALGORITHM = {"plain": "sac", "oracle": "sac-oracle", "adaptive": "sac-adaptive"}


class Agent:
    """SAC plus, for the adaptive variant, the drone identifier whose code extends the observation."""

    def __init__(self, args, obs_dim, context_slice, device):
        self.identifier = None
        if args.variant == "adaptive":
            self.identifier = DroneIdentifier(args.horizon, context_slice, args.code_dim, device=device)
        dim = obs_dim + (args.code_dim if self.identifier else 0)
        self.sac = SAC(dim, 4, -np.ones(4), np.ones(4), device=str(device), hidden_dim=args.sac_hidden, gamma=args.gamma,
                       tau=args.tau, lr=args.sac_lr)

    def policy(self, deterministic=True):
        """A fresh callable(obs, env) with its own flight history."""
        tracker = HistoryTracker(self.identifier.horizon) if self.identifier else None

        def act(obs, env):
            if tracker is None:
                return self.sac.act(obs, deterministic)
            z = self.identifier.code(tracker.observe(obs, env.steps))
            action = self.sac.act(torch.cat([obs, z], -1), deterministic)
            tracker.record(action)
            return action

        act.tracker = tracker
        return act

    def update(self, b):
        logs, obs, next_obs = {}, b["obs"], b["next_obs"]
        if self.identifier:
            logs["motion_loss"] = self.identifier.update(b)
            obs = torch.cat([obs, self.identifier.code(b["history"])], -1)
            next_obs = torch.cat([next_obs, self.identifier.code(b["next_history"])], -1)
        logs.update(self.sac.update(obs, b["action"], b["reward"], next_obs, b["done"]))
        return logs

    def state_dict(self):
        return {"sac": self.sac.state_dict(), "identifier": self.identifier.state_dict() if self.identifier else None}

    def load_state_dict(self, d):
        self.sac.load_state_dict(d["sac"])
        if self.identifier:
            self.identifier.load_state_dict(d["identifier"])


def make_train_env(args, device):
    suite = quadnav.spec(args.suite)
    if suite.embodiment is None:
        raise SystemExit(f"{suite.id} is not a cross-embodiment suite")
    drones = suite.embodiment
    if args.train_payload:
        drones = dataclasses.replace(drones, mass_mismatch=tuple(args.train_payload))
    maps = load_maps(suite.train_forest, args.train_maps, args.seed, device, suite.train_motion)
    env = VecQuadEnv(maps, args.num_envs, task_cfg=suite.task, max_steps=suite.max_steps, seed=args.seed,
                     episode_schedule=True, start_yaw_noise=suite.train_start_yaw, embodiment=drones,
                     privileged_body=args.variant == "oracle", **suite.dynamics.env_kwargs())
    return suite, env


def score(args, agent, run_dir, device, steps):
    """The full protocol, written to <run_dir>/protocol.json."""
    suite, policies = quadnav.spec(args.suite), {}
    oracle = args.variant == "oracle"

    def policy(obs, env):  # one flight history per split
        return policies.setdefault(id(env), (env, agent.policy()))[1](obs, env)

    result = evaluate_suite(policy, suite, device, episodes=args.protocol_episodes, track="privileged" if oracle else "standard",
                            budget=budget_for(steps), env_steps=steps, seed=args.seed, algorithm=ALGORITHM[args.variant],
                            privileged_body=oracle)
    result["train_payload"] = args.train_payload
    path = save_result(result, os.path.join(run_dir, "protocol.json"))
    print(f"protocol {ALGORITHM[args.variant]} [{result['track']}] score={result['score']:.3f} "
          + " ".join(f"{k}={v['success_rate']:.2f}" for k, v in result["splits"].items()) + f" -> {path}", flush=True)
    return result


def main(args):
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if args.score:
        ckpt = torch.load(os.path.join(args.score, "checkpoint.pt"), map_location=device, weights_only=False)
        run = argparse.Namespace(**{**ckpt["args"], "protocol_episodes": args.protocol_episodes})
        env = quadnav.make(run.suite, num_envs=1, split="in_dist", device=device, privileged_body=run.variant == "oracle")
        agent = Agent(run, env.obs_dim, known_context(env), device)
        agent.load_state_dict(ckpt["agent"])
        return score(run, agent, args.score, device, ckpt["steps"])

    set_seed(args.seed)
    run_dir = args.run_dir or os.path.join("runs", "adaptive", f"{args.variant}{'_payload' if args.train_payload else ''}_s{args.seed}")
    logger = Logger(run_dir, config=vars(args))
    suite, env = make_train_env(args, device)
    agent = Agent(args, env.obs_dim, known_context(env), device)
    horizon = args.horizon if args.variant == "adaptive" else 0
    buffer = HistoryReplayBuffer(args.total_steps + args.num_envs, env.n, horizon, device, obs_dim=env.obs_dim)
    train_step = GraphedStep(lambda: agent.update(buffer.sample(args.batch_size)),
                             enabled=device.type == "cuda" and not args.no_cuda_graph)
    print(f"{ALGORITHM[args.variant]} on {suite.id}, device={device}, run_dir={run_dir}", flush=True)

    obs, fly = env.reset(), agent.policy(deterministic=False)
    steps, credit, next_eval, recent, logs, start = 0, 0.0, args.eval_every, [], {}, time.time()
    while steps < args.total_steps:
        if steps < args.warmup_steps:
            action = torch.rand(env.n, 4, device=device) * 2 - 1
            m = env.thrust_dims  # random but mostly airborne
            action[:, m] = 0.3 * action[:, m] + env.hover_action[m]
            if fly.tracker:
                fly.tracker.observe(obs, env.steps)
                fly.tracker.record(action)
        else:
            action = fly(obs, env)
        out = env.step(action)
        obs = out["obs"]
        buffer.add_batch(state=out["state"], action=out["action"], reward=out["reward"], next_state=out["next_state"],
                         done=out["terminated"].float(), map_id=out["map_id"], goal=out["goal"], t=out["t"],
                         obs=out["obs_before"], next_obs=out["next_obs"])
        steps += env.n
        if out["episode"] is not None:
            recent.append(out["episode"]["success"].float().cpu())
        if steps >= args.warmup_steps:
            if agent.identifier and not logs:
                agent.identifier.set_scale(buffer.data["obs"][:steps].float(), buffer.data["next_obs"][:steps].float())
            credit += args.utd * env.n
            for _ in range(int(credit)):
                logs = train_step()
            credit -= int(credit)

        if steps >= next_eval or steps >= args.total_steps:
            next_eval += args.eval_every
            row = {k: float(v) for k, v in logs.items()}
            row["train_success"] = float(torch.cat(recent).mean()) if recent else float("nan")
            recent = []
            for split in args.eval_splits:
                test = quadnav.make(suite.id, num_envs=args.eval_episodes, split=split, device=device,
                                    privileged_body=args.variant == "oracle")
                row[split] = summarize(run_episodes(test, agent.policy(), torch.arange(test.n)))["success_rate"]
            logger.log("train", steps, **row, sps=steps / (time.time() - start))
            torch.save({"agent": agent.state_dict(), "steps": steps, "args": vars(args)}, os.path.join(run_dir, "checkpoint.pt"))
            print(f"[{steps:8d}] {time.time() - start:6.0f}s " + " ".join(f"{k}={v:.3g}" for k, v in row.items()), flush=True)
    logger.close()
    return score(args, agent, run_dir, device, steps)


def known_context(env):
    """The slice of the observation that holds the known context (the hidden parameters, if any, follow it)."""
    start = env.task.obs_layout["context"].start
    return slice(start, start + 4)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, default="adaptive")
    p.add_argument("--suite", default="CrossEmbodiment")
    p.add_argument("--train-payload", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--score", default=None, metavar="RUN_DIR", help="only re-run the protocol for this run's checkpoint")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--horizon", type=int, default=16, help="history length in env steps")
    p.add_argument("--code-dim", type=int, default=16)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--total-steps", type=int, default=100_000)
    p.add_argument("--warmup-steps", type=int, default=5_000)
    p.add_argument("--train-maps", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=20_000)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--eval-splits", nargs="*", default=["in_dist", "payload"])
    p.add_argument("--protocol-episodes", type=int, default=None, help="episodes per split (debugging only)")
    p.add_argument("--sac-hidden", type=int, default=256)
    p.add_argument("--sac-lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--utd", type=float, default=1.0)
    p.add_argument("--no-cuda-graph", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
