"""
M5 check: fly the obstacle-blind scripted controller through generated forests,
save the episodes and render videos.

    python -m scripts.demo_scripted --mix cylinder --maps 16 --out runs/demo_cyl
    python -m scripts.demo_scripted --mix mixed --maps 16 --out runs/demo_mixed
    python -m scripts.demo_scripted --suite ShapeOOD --split spheres --maps 8 --out runs/demo_spheres
    python -m scripts.demo_scripted --suite Forest --dynamics crazyflie-realistic --out runs/demo_cf

With --suite, it flies the first --maps maps of a suite's frozen test split (default in_dist),
under the suite's dynamics or a --dynamics preset.
"""

import argparse
import json
import os

import torch

import quadnav
from quadnav import ForestConfig, MapBank, VecQuadEnv
from quadnav.eval import run_episodes, save_episode, summarize

from baselines.scripted import ScriptedController

MIXES = {
    "cylinder": {"cylinder": 1.0},
    "mixed": {"cylinder": 0.3, "box": 0.2, "sphere": 0.2, "ellipsoid": 0.15, "capsule": 0.15},
}


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    if args.suite:
        env = quadnav.make(args.suite, num_envs=args.maps, device=device, split=args.split, dynamics=args.dynamics)
    else:
        bank = MapBank.generate(ForestConfig(shape_mix=MIXES[args.mix], density=args.density), args.maps,
                                seed=args.seed, device=device)
        env = VecQuadEnv(bank, args.maps, start_pos_noise=0.0, seed=args.seed,
                         **quadnav.get_dynamics(args.dynamics).env_kwargs())
    ctrl = ScriptedController(env.quad.p)
    episodes = run_episodes(env, lambda obs, e: ctrl(e.state, e.goal), torch.arange(args.maps))

    summary = summarize(episodes)
    print(json.dumps(summary, indent=2))
    for i, ep in enumerate(episodes):
        save_episode(os.path.join(args.out, f"episode_{i:03d}.npz"), ep)

    if args.videos:
        from quadnav.viz.replay import render_video

        picks = {}
        for i, ep in enumerate(episodes):
            key = "success" if ep["success"] else ("collision" if ep["collision"] else "other")
            picks.setdefault(key, i)
        for key, i in picks.items():
            path = os.path.join(args.out, f"{key}_{i:03d}.mp4")
            render_video(episodes[i], path, show_rays=args.rays)
            print("video:", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mix", default="cylinder", choices=list(MIXES))
    p.add_argument("--suite", default=None, help="fly a suite's frozen test maps instead, e.g. Forest or ShapeOOD")
    p.add_argument("--split", default="in_dist", help="test split of --suite")
    p.add_argument("--dynamics", default=None, help=f"dynamics preset, one of {sorted(quadnav.DYNAMICS_PRESETS)}")
    p.add_argument("--maps", type=int, default=16)
    p.add_argument("--density", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/demo")
    p.add_argument("--no-videos", dest="videos", action="store_false")
    p.add_argument("--rays", action="store_true")
    main(p.parse_args())
