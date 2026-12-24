"""
Training loop shared by train_dreamerv3.py and train_tdmpc2.py. It mirrors train_mbpo.py
so all four algorithms are directly comparable:

  * same maps and eval sets (main.build_envs: train seed, eval seeds 10_000 + i) and the
    same per-slot episode schedule, for a built-in --stage or a YAML --experiment
  * same Logger stream names (eval_<set>.csv, train.csv), so scripts/plot_results.py
    overlays MBPO, SAC, DreamerV3 and TD-MPC2
  * same checkpoint / episode dump / final.json layout

Loop:
    1. obs = env.reset(); agent.reset()
    2. While steps < total_steps:
         a. action = random (hover-biased, as in train_mbpo.py) during prefill, else agent.act(obs)
         b. out = env.step(action); seq_buffer.add(...)
         c. agent.reset(terminated | truncated)   # new episodes start fresh
         d. Past prefill: an optional one-off burst of updates, then
            `updates_per_step` updates per vector step with fractional credit (like
            MBPO.train_policy). Each update samples from the buffer and runs
            agent.update_tensors, captured as one CUDA graph.
         e. Every eval_every steps: log train stats, evaluate every eval set with a
            deterministic policy, run the algorithm's model diagnostics, checkpoint,
            and save 2 episodes per set for 3D replay.
    3. Write final.json.
"""

import dataclasses
import json
import math
import os
import time

import torch

from quadnav.eval import best_episode, run_episodes, save_episode, summarize

from baselines.common.cuda_graph import GraphedStep
from baselines.common.logger import Logger
from baselines.common.protocol_eval import run_protocol
from baselines.common.sequence_buffer import SequenceBuffer
from baselines.configs.experiments import run_name
from baselines.train_mbpo import build_envs, set_seed


def episode_obs(env, ep):
    """Recompute the observations of a recorded episode ([T+1, obs_dim]) from its states."""
    states = torch.as_tensor(ep["states"], device=env.device)
    n = states.shape[0]
    goal = torch.as_tensor(ep["goal"], device=env.device).expand(n, 3)
    map_id = torch.full((n,), ep["map_id"], dtype=torch.long, device=env.device)
    return env.task.obs(states, goal, map_id, torch.arange(n, device=env.device))


def episode_windows(env, episodes, length, max_windows=64):
    """Non-overlapping windows (obs [W, length, O], action [W, length, A]) from recorded episodes."""
    obs, act = [], []
    for ep in episodes:
        o = episode_obs(env, ep)
        a = torch.as_tensor(ep["actions"], device=env.device)
        for t0 in range(0, len(a) - length + 1, length):
            obs.append(o[t0 : t0 + length])
            act.append(a[t0 : t0 + length])
    if not obs:
        return None, None
    return torch.stack(obs[:max_windows]), torch.stack(act[:max_windows])


def evaluate(eval_sets, agent, step, logger, run_dir, diagnostics=None, save_episodes=2):
    policy = lambda obs, env: agent.act(obs, deterministic=True)
    results = {}
    for name, env in eval_sets.items():
        agent.reset(torch.ones(env.n, dtype=torch.bool, device=env.device))
        episodes = run_episodes(env, policy, torch.arange(env.n))
        summary = summarize(episodes)
        if diagnostics is not None:
            summary.update(diagnostics(agent, env, episodes))
        logger.log(f"eval_{name}", step, **summary)
        results[name] = summary

        ep_dir = os.path.join(run_dir, "episodes", f"{step:08d}")
        os.makedirs(ep_dir, exist_ok=True)
        for i, ep in enumerate(episodes[:save_episodes]):
            save_episode(os.path.join(ep_dir, f"{name}_{i:02d}.npz"), ep)
        save_episode(os.path.join(ep_dir, f"{name}_best.npz"), best_episode(episodes))
    return results


def run(args, algo, agent_cfg, make_agent, seq_len, cross_episodes, prefill_steps, updates_per_step,
        burst_updates=0, diagnostics=None):
    """
    make_agent(obs_dim, action_dim, num_envs, device) -> agent with reset / act / update_tensors / state_dict.
    updates_per_step: gradient steps per vector step (fractional credit carried over).
    burst_updates: extra updates run once when prefill ends (TD-MPC2's seed-step burst).
    diagnostics(agent, env, episodes) -> dict of extra eval metrics.
    """
    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    run_dir = args.run_dir or os.path.join("runs", f"{run_name(args)}_{algo}_s{args.seed}_{time.strftime('%m%d-%H%M%S')}")
    logger = Logger(run_dir, config={**vars(args), "agent_cfg": dataclasses.asdict(agent_cfg)})
    print(f"device={device} run_dir={run_dir}")

    env, eval_sets = build_envs(args, device)

    agent = make_agent(env.obs_dim, env.action_dim, env.n, device)
    buffer = SequenceBuffer(env.n, math.ceil(args.total_steps / env.n) + 1, env.obs_dim, env.action_dim, device)
    updater = GraphedStep(lambda: agent.update_tensors(buffer.sample(args.batch_size, seq_len, cross_episodes)),
                          enabled=device.type == "cuda" and not args.no_cuda_graph)

    obs = env.reset()
    agent.reset()
    steps, next_eval, credit, burst_pending = 0, args.eval_every, 0.0, burst_updates
    recent, update_out, num_updates, results = [], None, 0, {}
    act_time, act_calls, update_time, t_start = 0.0, 0, 0.0, time.time()

    while steps < args.total_steps:
        if steps < prefill_steps:
            action = torch.rand(env.n, env.action_dim, device=device) * 2 - 1
            m = env.thrust_dims  # random but mostly airborne
            action[:, m] = 0.3 * action[:, m] + env.hover_action[m]  # each env's own hover command
        else:
            if device.type == "cuda":
                torch.cuda.synchronize()  # don't time the queued updates
            t0 = time.time()
            action = agent.act(obs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            act_time += time.time() - t0
            act_calls += 1
        out = env.step(action)
        buffer.add(obs=out["obs_before"], action=out["action"], reward=out["reward"],
                   terminated=out["terminated"], truncated=out["truncated"], next_obs=out["next_obs"])
        agent.reset(out["terminated"] | out["truncated"])
        obs = out["obs"]
        steps += env.n
        if out["episode"] is not None:
            recent.append({k: v.float().cpu() for k, v in out["episode"].items()})

        if steps >= prefill_steps and buffer.steps_stored >= seq_len:
            credit += updates_per_step
            n = int(credit) + burst_pending
            credit -= int(credit)
            burst_pending = 0
            t0 = time.time()
            for _ in range(n):
                update_out = updater()
            update_time += time.time() - t0
            num_updates += n

        if steps >= next_eval or steps >= args.total_steps:
            next_eval += args.eval_every
            train_stats = {}
            if recent:
                cat = {k: torch.cat([r[k] for r in recent]) for k in recent[0]}
                train_stats = {f"train_{k}": float(v.mean()) for k, v in cat.items() if k != "map_id"}
                recent = []
            update_logs = {k: float(v) for k, v in update_out.items()} if update_out is not None else {}
            results = evaluate(eval_sets, agent, steps, logger, run_dir, diagnostics)
            if any(e.n == env.n for e in eval_sets.values()):
                agent.reset(torch.ones(env.n, dtype=torch.bool, device=device))  # eval shared the acting state
            elapsed = time.time() - t_start
            act_ms = 1000 * act_time / max(act_calls, 1)
            logger.log("train", steps, **train_stats, **update_logs, updates=num_updates, sps=steps / elapsed,
                       act_ms=act_ms, update_s=update_time)
            torch.save({"agent": agent.state_dict(), "steps": steps, "args": vars(args),
                        "agent_cfg": dataclasses.asdict(agent_cfg)}, os.path.join(run_dir, "checkpoint.pt"))
            line = " ".join(f"{n}:succ={r['success_rate']:.2f},coll={r['collision_rate']:.2f},ret={r['return']:.1f}"
                            for n, r in results.items())
            print(f"[{steps:8d}] {elapsed:6.0f}s train_succ={train_stats.get('train_success', float('nan')):.2f} "
                  f"{line} updates={num_updates} act={act_ms:.1f}ms", flush=True)

    logger.close()
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(results, f, indent=2)
    run_protocol(args, lambda obs, e: agent.act(obs, deterministic=True), algo, run_dir, device, steps,
                 reset=lambda e: agent.reset(torch.ones(e.n, dtype=torch.bool, device=e.device)))
    return results
