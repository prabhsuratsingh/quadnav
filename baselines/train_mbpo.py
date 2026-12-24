"""
Train MBPO (or the model-free SAC baseline) on a quadrotor navigation stage.

    python -m baselines.train_mbpo --stage stage2_open
    python -m baselines.train_mbpo --stage stage2_open --model-free
    python -m baselines.train_mbpo --stage stage3_cylinders --num-envs 256 --utd 0.5 --compile
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch

import quadnav
from quadnav import VecQuadEnv
from quadnav.eval import best_episode, run_episodes, save_episode, summarize
from quadnav.suites import STAGES

from baselines.common.logger import Logger
from baselines.common.model_diagnostics import kstep_error, prediction_fans
from baselines.common.protocol_eval import Milestones, add_milestone_args, run_protocol
from baselines.common.replay_buffer import ReplayBuffer
from baselines.configs.experiments import add_experiment_args, resolve_stage, run_name
from baselines.dynamics.ensemble import EnsembleDynamics
from baselines.mbpo.mbpo import MBPO, MBPOConfig
from baselines.sac.sac import SAC

MAP_CACHE = "runs/cache"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_maps(forest_cfg, num_maps, seed, device, motion_cfg=None, cache_dir=MAP_CACHE):
    """Generate (or load cached) feasible maps for a forest config (and obstacle motion)."""
    return quadnav.load_maps(forest_cfg, num_maps, seed, device, motion_cfg, cache_dir=cache_dir)


def build_envs(args, device):
    """
    Train env + eval env sets for a suite, stage or YAML experiment. Shared by all trainers,
    so every algorithm gets identical maps (train: seed; eval sets: a suite's frozen test
    splits, else eval set i from seed 10_000 + i) and, through the episode schedule, the
    identical sequence of episodes per env slot.
    """
    spec = resolve_stage(args)
    dyn = spec["dynamics"].env_kwargs()
    if "suite" in spec:
        suite = spec["suite"]
        train_maps = load_maps(suite.train_forest, args.train_maps, args.seed, device, suite.train_motion)
        yaw = getattr(args, "start_yaw_noise", None)
        emb = {} if suite.embodiment is None else {"embodiment": suite.embodiment}  # cross-embodiment suites
        env = VecQuadEnv(train_maps, args.num_envs, task_cfg=spec["task"], max_steps=args.max_episode_steps,
                         seed=args.seed, compile=args.compile, episode_schedule=True,
                         start_yaw_noise=suite.train_start_yaw if yaw is None else yaw, **dyn, **emb)
        eval_sets = {}
        for name in suite.test_splits:
            bank = suite.load_split(name, device)
            n = min(args.eval_episodes, len(bank))
            drones = suite.load_drones(name, device)
            emb = {} if drones is None else {"embodiment": drones.index(slice(0, n))}  # drone i flies map i
            eval_sets[name] = VecQuadEnv(bank, n, task_cfg=spec["task"], max_steps=args.max_episode_steps,
                                         start_pos_noise=0.0, start_yaw_noise=0.0, seed=1, **dyn, **emb)
        return env, eval_sets
    train_maps = load_maps(spec["train"], args.train_maps, args.seed, device, spec["motion"])
    env = VecQuadEnv(train_maps, args.num_envs, task_cfg=spec["task"], max_steps=args.max_episode_steps,
                     seed=args.seed, compile=args.compile, episode_schedule=True,
                     start_yaw_noise=3.1416 if getattr(args, "start_yaw_noise", None) is None else args.start_yaw_noise, **dyn)
    eval_sets = {
        name: VecQuadEnv(load_maps(forest, args.eval_episodes, 10_000 + i, device, motion), args.eval_episodes,
                         task_cfg=spec["task"], max_steps=args.max_episode_steps, start_pos_noise=0.0,
                         start_yaw_noise=0.0, seed=1, **dyn)
        for i, (name, (forest, motion)) in enumerate(spec["eval"].items())
    }
    return env, eval_sets


def evaluate(eval_sets, sac, dynamics, step, logger, run_dir, save_episodes=2):
    policy = lambda obs, env: sac.act(obs, deterministic=True)
    results = {}
    for name, env in eval_sets.items():
        episodes = run_episodes(env, policy, torch.arange(env.n))
        summary = summarize(episodes)
        if dynamics is not None and dynamics.trained:
            errs = kstep_error(dynamics, episodes[:8], k=15)
            summary.update({"model_err_k1": errs[0], "model_err_k5": errs[4], "model_err_k15": errs[14]})
        logger.log(f"eval_{name}", step, **summary)
        results[name] = summary

        ep_dir = os.path.join(run_dir, "episodes", f"{step:08d}")
        os.makedirs(ep_dir, exist_ok=True)
        to_save = [(f"{i:02d}", ep) for i, ep in enumerate(episodes[:save_episodes])] + [("best", best_episode(episodes))]
        for tag, ep in to_save:
            extra = {}
            if dynamics is not None and dynamics.trained:
                extra["pred_fans"] = prediction_fans(dynamics, ep["states"], ep["actions"], k=10)
            save_episode(os.path.join(ep_dir, f"{name}_{tag}.npz"), ep, **extra)
    return results


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    algo = "sac" if args.model_free else "mbpo"
    run_dir = args.run_dir or os.path.join("runs", f"{run_name(args)}_{algo}_s{args.seed}_{time.strftime('%m%d-%H%M%S')}")
    logger = Logger(run_dir, config=vars(args))
    print(f"device={device} run_dir={run_dir}")

    env, eval_sets = build_envs(args, device)
    task = env.task
    if env.bodies is not None and not args.model_free:
        raise SystemExit("MBPO's model rollouts do not pass each drone's radius and scale to the task functions yet; "
                         "use --model-free on cross-embodiment suites")

    cfg = MBPOConfig(
        model_free=args.model_free,
        batch_size=args.batch_size,
        utd=args.utd,
        real_ratio=args.real_ratio,
        model_train_freq=args.model_train_freq,
        model_batch_size=args.model_batch,
        model_max_epochs=args.model_max_epochs,
        rollout_batch_size=args.rollout_batch,
        rollout_schedule=(args.k_start_step, args.k_end_step, 1, args.max_k),
        cuda_graph=not args.no_cuda_graph,
        rollout_motion=args.rollout_motion,
    )
    sac = SAC(env.obs_dim, env.action_dim, -np.ones(4), np.ones(4), device=str(device),
              hidden_dim=args.sac_hidden, gamma=args.gamma, tau=args.tau, lr=args.sac_lr,
              critic_layer_norm=not args.no_critic_ln)
    dynamics = None if args.model_free else EnsembleDynamics(ensemble_size=args.ensemble_size, num_elites=args.num_elites,
                                                             hidden_dim=args.model_hidden, lr=args.model_lr, device=str(device))
    env_buffer = ReplayBuffer(min(args.total_steps, args.buffer_size) + args.num_envs, device, obs_dim=env.obs_dim)
    model_buffer = ReplayBuffer(1 if args.model_free else cfg.model_buffer_capacity(), device, obs_dim=env.obs_dim)
    mbpo = MBPO(task, dynamics, sac, env_buffer, model_buffer, cfg)

    milestones = Milestones(args, algo, run_dir, device)
    obs = env.reset()
    steps, next_model_train, next_eval = 0, args.warmup_steps, args.eval_every
    recent, sac_logs, t_start = [], None, time.time()

    while steps < args.total_steps:
        if steps < args.warmup_steps:
            action = torch.rand(env.n, 4, device=device) * 2 - 1
            m = env.thrust_dims  # random but mostly airborne
            action[:, m] = 0.3 * action[:, m] + env.hover_action[m]  # each env's own hover command
        else:
            action = sac.act(obs)
        out = env.step(action)
        obs = out["obs"]
        env_buffer.add_batch(
            state=out["state"], action=out["action"], reward=out["reward"], next_state=out["next_state"],
            done=out["terminated"].float(), map_id=out["map_id"], goal=out["goal"], t=out["t"],
            obs=out["obs_before"], next_obs=out["next_obs"],
        )
        steps += env.n
        if out["episode"] is not None:
            recent.append({k: v.float().cpu() for k, v in out["episode"].items()})

        if not args.model_free and steps >= next_model_train:
            t0 = time.time()
            model_logs = mbpo.train_dynamics()
            roll_logs = mbpo.generate_model_data(mbpo.rollout_length(steps))
            logger.log("model", steps, **model_logs, **roll_logs, model_time=time.time() - t0)
            next_model_train += cfg.model_train_freq

        if steps >= args.warmup_steps:
            sac_logs = mbpo.train_policy(env.n) or sac_logs
        milestones(steps, lambda obs, env: sac.act(obs, deterministic=True))

        if steps >= next_eval or steps >= args.total_steps:
            next_eval += args.eval_every
            train_stats = {}
            if recent:
                cat = {k: torch.cat([r[k] for r in recent]) for k in recent[0]}
                train_stats = {f"train_{k}": float(v.mean()) for k, v in cat.items() if k != "map_id"}
                recent = []
            results = evaluate(eval_sets, sac, dynamics, steps, logger, run_dir)
            logger.log("train", steps, **train_stats, **(sac_logs or {}), sps=steps / (time.time() - t_start))
            torch.save({"sac": sac.state_dict(), "dynamics": dynamics.state_dict() if dynamics else None,
                        "steps": steps, "args": vars(args)}, os.path.join(run_dir, "checkpoint.pt"))
            line = " ".join(f"{n}:succ={r['success_rate']:.2f},coll={r['collision_rate']:.2f},ret={r['return']:.1f}"
                            for n, r in results.items())
            extra = f" model_k15={results[next(iter(results))].get('model_err_k15', float('nan')):.3f}" if dynamics else ""
            print(f"[{steps:8d}] {time.time() - t_start:6.0f}s train_succ={train_stats.get('train_success', float('nan')):.2f} "
                  f"{line}{extra} alpha={(sac_logs or {}).get('alpha', float('nan')):.3f}", flush=True)

    logger.close()
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(results, f, indent=2)
    run_protocol(args, lambda obs, env: sac.act(obs, deterministic=True), algo, run_dir, device, steps)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="stage2_open", choices=list(STAGES))
    add_experiment_args(p)
    add_milestone_args(p)
    p.add_argument("--model-free", action="store_true", help="plain SAC baseline")
    p.add_argument("--policy-rate", choices=["fixed", "scaled"], default=None,
                   help="body-scaled suites: override the suite's policy rate (an ablation; recorded in the result)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-cuda-graph", action="store_true", help="eager SAC updates (debugging)")

    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--total-steps", type=int, default=200_000)
    p.add_argument("--warmup-steps", type=int, default=5_000)
    p.add_argument("--max-episode-steps", type=int, default=300)
    p.add_argument("--start-yaw-noise", type=float, default=None,
                   help="training starts face a uniform yaw in [-x, x] rad around the goal direction "
                        "(default: the suite's train_start_yaw, +-30 deg in v1; pi for research stages). "
                        "Evaluation always starts at yaw 0")
    p.add_argument("--train-maps", type=int, default=500)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=10_000)

    p.add_argument("--sac-hidden", type=int, default=256)
    p.add_argument("--sac-lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--utd", type=float, default=1.0, help="SAC updates per real transition")
    p.add_argument("--buffer-size", type=int, default=1_000_000, help="replay capacity in transitions (oldest dropped)")
    p.add_argument("--no-critic-ln", action="store_true", help="disable critic LayerNorm")

    p.add_argument("--ensemble-size", type=int, default=7)
    p.add_argument("--num-elites", type=int, default=5)
    p.add_argument("--model-hidden", type=int, default=200)
    p.add_argument("--model-lr", type=float, default=1e-3)
    p.add_argument("--model-train-freq", type=int, default=1000)
    p.add_argument("--model-batch", type=int, default=256)
    p.add_argument("--model-max-epochs", type=int, default=50)
    p.add_argument("--rollout-batch", type=int, default=20_000)
    p.add_argument("--real-ratio", type=float, default=0.05)
    p.add_argument("--max-k", type=int, default=15)
    p.add_argument("--k-start-step", type=int, default=20_000)
    p.add_argument("--k-end-step", type=int, default=150_000)
    p.add_argument("--rollout-motion", default="exact", choices=["exact", "frozen"],
                   help="moving obstacles in model rollouts: true future poses, or frozen at the branch point")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
