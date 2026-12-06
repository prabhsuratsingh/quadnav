"""Env throughput: python -m scripts.bench_env --num-envs 4096 [--dynamics crazyflie-realistic | all] [--obs-mode depth | all]"""

import argparse
import time

import torch

from quadnav import DYNAMICS_PRESETS, ForestConfig, MapBank, TaskConfig, VecQuadEnv, get_dynamics

MIXED = {"cylinder": 0.4, "box": 0.2, "sphere": 0.2, "ellipsoid": 0.1, "capsule": 0.1}


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank = MapBank.generate(ForestConfig(shape_mix=MIXED), args.maps, seed=0, device=device)
    names = list(DYNAMICS_PRESETS) if args.dynamics == "all" else [args.dynamics]
    modes = ["rays", "depth", "state+map"] if args.obs_mode == "all" else [args.obs_mode]
    for name in names:
        for mode in modes:
            bench(bank, name, mode, device, args)


def bench(bank, name, mode, device, args):
    env = VecQuadEnv(bank, args.num_envs, compile=args.compile, task_cfg=TaskConfig(obs_mode=mode),
                     **get_dynamics(name).env_kwargs())
    env.reset()
    a = env.hover_action.expand(args.num_envs, 4).clone()

    for _ in range(5):
        env.step(a)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        env.step(a + 0.1 * torch.randn_like(a))
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"{device} {name:20s} {mode:9s} (obs {env.obs_dim:4d}): {args.num_envs} envs x {args.steps} steps -> "
          f"{args.num_envs * args.steps / dt:,.0f} steps/s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--maps", type=int, default=32)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--dynamics", default="default", help=f"a preset ({sorted(DYNAMICS_PRESETS)}) or all")
    p.add_argument("--obs-mode", default="rays", help="rays, depth, state+map, or all")
    main(p.parse_args())
