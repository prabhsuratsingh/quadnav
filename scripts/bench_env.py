"""Env throughput: python -m scripts.bench_env --num-envs 4096"""

import argparse
import time

import torch

from quadnav import ForestConfig, MapBank, VecQuadEnv

MIXED = {"cylinder": 0.4, "box": 0.2, "sphere": 0.2, "ellipsoid": 0.1, "capsule": 0.1}


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank = MapBank.generate(ForestConfig(shape_mix=MIXED), args.maps, seed=0, device=device)
    env = VecQuadEnv(bank, args.num_envs, compile=args.compile)
    env.reset()
    a = torch.zeros(args.num_envs, 4, device=device)
    a[:, 0] = env.quad.p.hover_action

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
    print(f"{device}: {args.num_envs} envs x {args.steps} steps -> {args.num_envs * args.steps / dt:,.0f} steps/s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--maps", type=int, default=32)
    p.add_argument("--compile", action="store_true")
    main(p.parse_args())
