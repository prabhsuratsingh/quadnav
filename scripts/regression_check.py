"""
Regression check: QuadNav must reproduce the original research code.

A fixed set of CPU rollouts (maps, observations, rewards, terminations, episode
returns) is recorded as a fingerprint. The reference fingerprint in
tests/data/regression_reference.npz was produced by the original code
(quadrotor_obstace_nav_mbpo, branch world-model-alg), and tests/test_regression.py
compares quadnav against it.

On the machine that recorded it the match is bit for bit (--exact). Elsewhere, float results
differ in the last bits (other math kernels, CPU instruction sets or torch builds), and over a
150-step rollout that drift grows, so `compare` allows a per-quantity tolerance (TOLERANCES).
Integer and boolean arrays (terminations, resets, map ids, episode lengths) must match exactly.

How the tolerances were chosen (2026-12-24): adding 1-ulp relative noise to the outputs of every
sin, cos, sqrt, exp, log, norm, einsum and cross call drifts observations by up to 1e-3 (the
range-rate inputs and rays that graze an obstacle edge amplify it), rewards by 3e-5 and episode
returns by 1.2e-4, and flips no termination; 8-ulp noise uses at most 0.41 of each tolerance.
Small real changes all fail by a factor of 3.8 or more: drag +1%, gravity -0.03%, thrust-to-weight
+0.5%, drone radius +0.5%, reward weights +1%, range-rate scale +1%.

    # fingerprint of the installed quadnav package
    python -m scripts.regression_check --out quadnav.npz
    # fingerprint of the original code (top-level `envs` package in that repo)
    python -m scripts.regression_check --legacy-root ../quadrotor_obstace_nav_mbpo --out legacy.npz
    # compare two fingerprints
    python -m scripts.regression_check --compare legacy.npz quadnav.npz [--exact]

This file must not import quadnav at module level, so that it can also run
against the original code.
"""

import argparse
import importlib
import sys
from types import SimpleNamespace

import numpy as np
import torch

NUM_MAPS = 4
NUM_ENVS = 8
STEPS = 150  # > max_steps, so time-outs and auto-resets are covered
MAX_STEPS = 120


def load_api(legacy_root=None):
    """The classes the fingerprint needs, from quadnav or from the original top-level modules."""
    if legacy_root is None:
        import quadnav

        return SimpleNamespace(ForestConfig=quadnav.ForestConfig, MotionConfig=quadnav.MotionConfig,
                               TaskConfig=quadnav.TaskConfig, MapBank=quadnav.MapBank, VecQuadEnv=quadnav.VecQuadEnv)
    sys.path.insert(0, legacy_root)
    forest = importlib.import_module("envs.forest")
    motion = importlib.import_module("envs.motion")
    task = importlib.import_module("envs.task")
    quad_env = importlib.import_module("envs.quad_env")
    return SimpleNamespace(ForestConfig=forest.ForestConfig, MotionConfig=motion.MotionConfig,
                           TaskConfig=task.TaskConfig, MapBank=forest.MapBank, VecQuadEnv=quad_env.VecQuadEnv)


def cases(api):
    """(name, ForestConfig, MotionConfig, TaskConfig): static, spinning and moving obstacles."""
    all_shapes = {"cylinder": 0.3, "box": 0.2, "sphere": 0.2, "ellipsoid": 0.15, "capsule": 0.15}
    static = api.MotionConfig()
    return [
        ("static", api.ForestConfig(shape_mix=all_shapes), static, api.TaskConfig()),
        ("spin", api.ForestConfig(shape_mix={"box": 0.5, "capsule": 0.25, "ellipsoid": 0.25}, box_half_x=(0.8, 1.8),
                                  box_half_y=(0.1, 0.25), density=0.08),
         api.MotionConfig(mode="spin"), api.TaskConfig(range_rate_obs=True)),
        ("move", api.ForestConfig(shape_mix=all_shapes, density=0.11),
         api.MotionConfig(mode="move", swept_spacing=False), api.TaskConfig(range_rate_obs=True)),
    ]


@torch.no_grad()
def fingerprint(api):
    out = {}
    for name, forest, motion, task in cases(api):
        bank = api.MapBank.generate(forest, NUM_MAPS, seed=7, device="cpu", motion=motion)
        env = api.VecQuadEnv(bank, NUM_ENVS, task_cfg=task, max_steps=MAX_STEPS, seed=3, episode_schedule=True)
        out[f"{name}/obstacles"] = bank.obstacles.numpy()
        out[f"{name}/starts"] = bank.starts.numpy()
        out[f"{name}/goals"] = bank.goals.numpy()
        for k, v in (bank.motion or {}).items():
            out[f"{name}/motion_{k}"] = v.numpy()

        # Actions: hover thrust plus noise. The first half of the envs gets little noise and
        # mostly times out; the second half tumbles into obstacles, the floor or out of bounds.
        gen = torch.Generator().manual_seed(11)
        scale = torch.tensor([0.02] * (NUM_ENVS // 2) + [1.0] * (NUM_ENVS - NUM_ENVS // 2))[:, None]
        obs = [env.reset()]
        rec = {k: [] for k in ("reward", "terminated", "truncated", "next_obs", "map_id", "t")}
        returns, lengths = [], []
        for _ in range(STEPS):
            a = (torch.rand(NUM_ENVS, 4, generator=gen) * 2 - 1) * scale
            a[:, 0] = 0.3 * a[:, 0] + env.quad.p.hover_action
            o = env.step(a)
            obs.append(o["obs"])
            for k in rec:
                rec[k].append(o[k])
            if o["episode"] is not None:
                returns.append(o["episode"]["return"])
                lengths.append(o["episode"]["length"])
        out[f"{name}/obs"] = torch.stack(obs).numpy()
        for k, v in rec.items():
            out[f"{name}/{k}"] = torch.stack(v).numpy()
        out[f"{name}/episode_return"] = torch.cat(returns).numpy()
        out[f"{name}/episode_length"] = torch.cat(lengths).numpy()
    return out


# Absolute tolerance per quantity (the part of the key after "<case>/"); every float also gets
# RTOL times its reference value. Anything not listed (maps, motion parameters) uses DEFAULT_ATOL.
TOLERANCES = {"obs": 5e-3, "next_obs": 5e-3, "reward": 1e-3, "episode_return": 1e-3}
DEFAULT_ATOL = 1e-5
RTOL = 1e-5


def compare(ref, new, exact=False):
    """-> list of mismatch messages (empty if the fingerprints agree).

    exact=True demands bit-identical arrays (same machine and torch build as the reference)."""
    errors = []
    for k in sorted(set(ref) | set(new)):
        if k not in ref or k not in new:
            errors.append(f"{k}: only in {'reference' if k in ref else 'new'}")
            continue
        a, b = np.asarray(ref[k]), np.asarray(new[k])
        if a.shape != b.shape:
            errors.append(f"{k}: shape {a.shape} != {b.shape}")
        elif a.dtype.kind in "fc" and not exact:
            atol = TOLERANCES.get(k.split("/")[-1], DEFAULT_ATOL)
            if not np.allclose(b, a, rtol=RTOL, atol=atol, equal_nan=True):
                errors.append(f"{k}: max abs diff {np.nanmax(np.abs(a - b)):.3g} (tolerance {atol:g} + {RTOL:g} x |ref|)")
        elif a.dtype.kind in "fc" and not np.array_equal(a, b, equal_nan=True):
            errors.append(f"{k}: max abs diff {np.nanmax(np.abs(a - b)):.3g} (exact match required)")
        elif not np.array_equal(a, b):
            errors.append(f"{k}: {int((a != b).sum())} entries differ")
    return errors


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--legacy-root", default=None, help="path to the original repo (default: use quadnav)")
    p.add_argument("--out", default=None, help="write the fingerprint to this .npz")
    p.add_argument("--compare", nargs=2, metavar=("REF", "NEW"), help="compare two fingerprint files")
    p.add_argument("--exact", action="store_true", help="with --compare: require bit-identical arrays")
    args = p.parse_args(argv)
    if args.compare:
        ref, new = (dict(np.load(f)) for f in args.compare)
        errors = compare(ref, new, exact=args.exact)
        print("\n".join(errors) if errors else f"OK: {len(ref)} arrays match")
        sys.exit(1 if errors else 0)
    fp = fingerprint(load_api(args.legacy_root))
    if args.out:
        np.savez_compressed(args.out, **fp)
        print(f"wrote {len(fp)} arrays -> {args.out}")


if __name__ == "__main__":
    main()
