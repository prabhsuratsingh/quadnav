"""
Render the best final-evaluation episode of every experiment / algorithm / eval set of a sweep.

    python -m scripts.record_best runs/experiments/full
    python -m scripts.record_best runs/experiments/smoke --experiments c_moving --layout chase

Looks in <root>/<experiment>/<algorithm>/s<seed>/episodes/<last step>/<set>_*.npz (the saved
episodes of the final evaluation, including <set>_best.npz), across seeds, and picks the
successful episode with the highest return (else the highest-return one).

Writes <root>/videos/<experiment>/<algorithm>_<set>.mp4 and <root>/videos/index.md.
On a headless Linux box MUJOCO_GL defaults to egl.
"""

import argparse
import glob
import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quadnav.eval import load_episode  # noqa: E402


def outcome(ep):
    if ep["success"]:
        return "success"
    return "collision" if ep["collision"] else ("out of bounds" if ep["oob"] else "timeout")


def candidates(root, experiments=None):
    """{(experiment, algorithm, eval set): [(seed, path)]} from each seed's final evaluation."""
    out = {}
    for run_dir in sorted(glob.glob(os.path.join(root, "*", "*", "s*"))):
        rel = os.path.relpath(run_dir, root).replace(os.sep, "/").split("/")
        exp, algo, seed = rel[0], rel[1], rel[2]
        if experiments and exp not in experiments:
            continue
        steps = sorted(glob.glob(os.path.join(run_dir, "episodes", "*")))
        if not steps:
            continue
        for path in sorted(glob.glob(os.path.join(steps[-1], "*.npz"))):
            eval_set = os.path.basename(path).rsplit("_", 1)[0]
            out.setdefault((exp, algo, eval_set), []).append((seed, path))
    return out


def pick_best(files):
    best = None
    for seed, path in files:
        ep = load_episode(path)
        key = (bool(ep["success"]), float(ep["rewards"].sum()))
        if best is None or key > best[0]:
            best = (key, seed, path, ep)
    return best[1:]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("root", help="sweep root for one profile, e.g. runs/experiments/full")
    p.add_argument("--experiments", nargs="+", default=None)
    p.add_argument("--layout", default="both", choices=["both", "chase", "overview"])
    p.add_argument("--rays", action="store_true")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    args = p.parse_args(argv)

    from quadnav.viz.replay import render_video

    found = candidates(args.root, args.experiments)
    if not found:
        raise SystemExit(f"no saved episodes under {args.root}/<experiment>/<algorithm>/s<seed>/episodes/")
    rows = []
    for (exp, algo, eval_set), files in sorted(found.items()):
        seed, path, ep = pick_best(files)
        video = os.path.join(args.root, "videos", exp, f"{algo}_{eval_set}.mp4")
        os.makedirs(os.path.dirname(video), exist_ok=True)
        try:
            render_video(ep, video, args.width, args.height, show_rays=args.rays, layout=args.layout)
        except Exception as e:  # one broken render must not lose the others
            print(f"FAILED {video}: {e!r}", flush=True)
            continue
        steps, ret = len(ep["actions"]), float(ep["rewards"].sum())
        rows.append(f"| {exp} | {algo} | {eval_set} | {seed} | {outcome(ep)} | {steps} | {ret:.1f} | "
                    f"{os.path.relpath(video, os.path.join(args.root, 'videos')).replace(os.sep, '/')} | "
                    f"{os.path.relpath(path, args.root).replace(os.sep, '/')} |")
        print(f"wrote {video}  ({seed}, {outcome(ep)}, {steps} steps)", flush=True)

    index = os.path.join(args.root, "videos", "index.md")
    with open(index, "w", encoding="utf-8") as f:
        f.write("Best final-evaluation episode per experiment, algorithm and eval set "
                "(success first, then highest return).\n\n")
        f.write("| experiment | algorithm | eval set | seed | outcome | steps | return | video | episode |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        f.write("\n".join(rows) + "\n")
    print("wrote", index)


if __name__ == "__main__":
    main()
