"""
Evaluate a trained checkpoint on any stage's evaluation sets.

    python -m baselines.evaluate --run runs/s5_mbpo --test-stage stage5_generalize --episodes 100
    python -m baselines.evaluate --run runs/s5_mbpo --test-stage stage5_generalize --videos 2
"""

import argparse
import json
import os

import numpy as np
import torch

from quadnav import VecQuadEnv
from quadnav.eval import run_episodes, save_episode, summarize
from quadnav.suites import STAGES

from baselines.common.model_diagnostics import kstep_error, prediction_fans
from baselines.dynamics.ensemble import EnsembleDynamics
from baselines.sac.sac import SAC
from baselines.train_mbpo import load_maps


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(os.path.join(args.run, "checkpoint.pt"), map_location=device, weights_only=False)
    train_args = ckpt["args"]
    test_stage = args.test_stage or train_args["stage"]

    sac, dynamics = None, None
    out_dir = os.path.join(args.run, f"eval_{test_stage}")
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for i, (name, cfg) in enumerate(STAGES[test_stage]["eval"].items()):
        # Held-out maps: different seeds from training (seed 20_000+) and from in-training eval (10_000+).
        bank = load_maps(cfg, args.episodes, 20_000 + i, device)
        env = VecQuadEnv(bank, args.episodes, max_steps=train_args["max_episode_steps"],
                         start_pos_noise=0.0, start_yaw_noise=0.0, seed=2)
        if sac is None:
            sac = SAC(env.obs_dim, 4, -np.ones(4), np.ones(4), device=device, hidden_dim=train_args["sac_hidden"],
                      critic_layer_norm=not train_args.get("no_critic_ln", False))
            sac.load_state_dict(ckpt["sac"])
            if ckpt["dynamics"] is not None:
                dynamics = EnsembleDynamics(ensemble_size=train_args["ensemble_size"], num_elites=train_args["num_elites"],
                                            hidden_dim=train_args["model_hidden"], device=device)
                dynamics.load_state_dict(ckpt["dynamics"])

        episodes = run_episodes(env, lambda o, e: sac.act(o, deterministic=True), torch.arange(env.n))
        summary = summarize(episodes)
        if dynamics is not None:
            errs = kstep_error(dynamics, episodes[:16], k=15)
            summary.update({"model_err_k1": errs[0], "model_err_k5": errs[4], "model_err_k15": errs[14]})
        results[name] = summary
        print(f"{name:18s} succ={summary['success_rate']:.2f} coll={summary['collision_rate']:.2f} "
              f"clear={summary['min_clearance']:.2f} t={summary['time_to_goal']:.1f}s")

        for j, ep in enumerate(episodes[: max(args.save, args.videos)]):
            extra = {"pred_fans": prediction_fans(dynamics, ep["states"], ep["actions"], k=10)} if dynamics else {}
            path = os.path.join(out_dir, f"{name}_{j:02d}.npz")
            save_episode(path, ep, **extra)
            if j < args.videos:
                from quadnav.viz.replay import render_video

                render_video({**ep, **extra}, path.replace(".npz", ".mp4"))

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", os.path.join(out_dir, "results.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--test-stage", default=None, choices=list(STAGES))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--save", type=int, default=4)
    p.add_argument("--videos", type=int, default=0)
    main(p.parse_args())
