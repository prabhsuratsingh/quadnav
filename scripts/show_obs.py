"""
Look at what a policy observes: fly the scripted controller on a suite's test maps and
save a figure of the observations over one episode.

    python -m scripts.show_obs --suite Forest --obs-mode depth --out runs/obs_depth.png
    python -m scripts.show_obs --suite Dynamic --obs-mode depth --out runs/obs_dynamic.png   # + closing speed
    python -m scripts.show_obs --suite ShapeOOD --split spheres --obs-mode rays --out runs/obs_rays.png
    python -m scripts.show_obs --suite Forest --obs-mode state+map --out runs/obs_map.png

depth: one image per frame (bright = near). rays: the 64 ranges over time. state+map:
the nearest obstacles' positions relative to the drone (top view) per frame.
Needs matplotlib (the `baselines` extra).
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import quadnav

from baselines.scripted import ScriptedController

MAP_FEATURES = 21


def record(args):
    env = quadnav.make(args.suite, num_envs=1, split=args.split, obs_mode=args.obs_mode, dynamics=args.dynamics)
    ctrl = ScriptedController(env.quad.p)
    obs = env.reset(torch.tensor([args.map]))
    frames = [obs[0].clone()]
    for _ in range(env.max_steps):
        out = env.step(ctrl(env.state, env.goal))
        frames.append(out["next_obs"][0].clone())
        if out["episode"] is not None:
            ep = out["episode"]
            outcome = "success" if ep["success"][0] else "collision" if ep["collision"][0] else "oob/timeout"
            break
    else:
        outcome = "running"
    return env, torch.stack(frames), outcome


def main(args):
    env, frames, outcome = record(args)
    lay, cfg = env.task.obs_layout, env.task.cfg
    picks = torch.linspace(0, len(frames) - 1, args.frames).round().long().tolist()
    title = f"{env.spec.id} / {args.split} / map {args.map}: {args.obs_mode} ({len(frames) - 1} steps, {outcome})"

    if args.obs_mode == "depth":
        h, w = env.task.depth_shape
        rows = 2 if "closing" in lay else 1
        fig, axes = plt.subplots(rows, len(picks), figsize=(2.2 * len(picks), 2.0 * rows + 0.6), squeeze=False)
        for j, k in enumerate(picks):
            near = frames[k, lay["depth"]].view(h, w)  # 1 - depth / depth_max
            axes[0, j].imshow(near.numpy(), cmap="magma", vmin=0, vmax=1)
            axes[0, j].set_title(f"t={k}  min {cfg.depth_max * (1 - near.max()):.1f} m", fontsize=8)
            if rows == 2:
                axes[1, j].imshow(frames[k, lay["closing"]].view(h, w).numpy(), cmap="coolwarm", vmin=-1, vmax=1)
                axes[1, j].set_title("closing speed", fontsize=8)
        for ax in axes.flat:
            ax.set_xticks([]), ax.set_yticks([])
    elif args.obs_mode == "rays":
        fig, ax = plt.subplots(figsize=(10, 3.5))
        im = ax.imshow(frames[:, lay["rays"]].T.numpy(), aspect="auto", cmap="magma", vmin=0, vmax=1)
        ax.set_xlabel("step"), ax.set_ylabel("ray (Fibonacci sphere, world frame)")
        fig.colorbar(im, ax=ax, label="1 - range / ray_max")
    else:
        fig, axes = plt.subplots(1, len(picks), figsize=(2.4 * len(picks), 2.8), squeeze=False)
        for j, k in enumerate(picks):
            blocks = frames[k, lay["map"]].view(cfg.map_obstacles, MAP_FEATURES)
            act = blocks[:, 17] > 0.5
            rel = blocks[act, 0:3] * cfg.map_scale
            size = blocks[act, 3:5].max(-1).values
            ax = axes[0, j]
            ax.scatter(rel[:, 0], rel[:, 1], s=(size * 60) ** 2, alpha=0.5)
            ax.scatter([0], [0], marker="x", color="k")
            g = frames[k, 0:2] / frames[k, 0:2].norm().clamp(min=1e-6) * 4.0  # goal direction (top view)
            ax.annotate("", xy=(g[0], g[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="g", lw=1.5))
            ax.set_xlim(-6, 6), ax.set_ylim(-6, 6), ax.set_aspect("equal")
            ax.set_title(f"t={k}", fontsize=8)
            ax.tick_params(labelsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"{title}\nobs_dim={env.obs_dim} layout={ {k: (v.start, v.stop) for k, v in lay.items()} }\nwrote {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="Forest")
    p.add_argument("--split", default="in_dist")
    p.add_argument("--map", type=int, default=0, help="which of the split's maps")
    p.add_argument("--obs-mode", default="depth", choices=["rays", "depth", "state+map"])
    p.add_argument("--dynamics", default=None)
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--out", default="runs/obs.png")
    main(p.parse_args())
