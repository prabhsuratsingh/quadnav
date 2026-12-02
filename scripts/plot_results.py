"""
Learning curves for one or more runs (e.g. MBPO vs SAC), per eval set.

    python -m scripts.plot_results runs/s2_mbpo runs/s2_sac --out runs/s2_curves.png
"""

import argparse
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = [("success_rate", "success rate"), ("collision_rate", "collision rate"), ("return", "return"), ("model_err_k15", "model 15-step pos err [m]")]


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) if r[k] not in ("", "nan") else float("nan") for r in rows] for k in rows[0]} if rows else {}


def main(args):
    eval_sets = sorted({os.path.basename(p)[5:-4] for run in args.runs for p in glob.glob(os.path.join(run, "eval_*.csv"))})
    fig, axes = plt.subplots(len(eval_sets), len(METRICS), figsize=(4.2 * len(METRICS), 3.2 * len(eval_sets)), squeeze=False)
    colors = {run: f"C{k}" for k, run in enumerate(args.runs)}
    for i, name in enumerate(eval_sets):
        for run in args.runs:
            path = os.path.join(run, f"eval_{name}.csv")
            if not os.path.exists(path):
                continue
            d = read_csv(path)
            for j, (key, label) in enumerate(METRICS):
                if key in d:
                    axes[i, j].plot(d["step"], d[key], marker="o", ms=3, label=os.path.basename(run.rstrip("/\\")), color=colors[run])
                axes[i, j].set_title(f"{name}: {label}", fontsize=10)
                axes[i, j].set_xlabel("real env steps")
                axes[i, j].grid(alpha=0.3)
        axes[i, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print("wrote", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="runs/curves.png")
    main(p.parse_args())
