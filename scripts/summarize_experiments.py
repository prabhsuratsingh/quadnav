"""
Aggregate a run_experiments.py sweep: mean +- std over seeds per experiment, eval set
and algorithm, plus learning curves.

    python -m scripts.summarize_experiments runs/experiments/full
    python -m scripts.summarize_experiments runs/experiments/smoke --out runs/experiments/smoke

Expects <root>/<experiment>/<algorithm>/s<seed>/eval_<set>.csv (and train.csv).
Writes <out>/summary.csv, <out>/summary.md and <out>/curves_<experiment>.png.

Metrics (per seed, then mean +- std over seeds):
    final_success     mean success rate of the last 3 evaluations
    final_collision   mean collision rate of the last 3 evaluations
    success_auc       mean success over all evaluations (normalised area under the curve)
    steps_to_80       first eval step with success >= 0.8 (seeds that never get there are excluded;
                      `reached_80` counts how many did)
    hours             wall-clock of the run
    act_ms            acting cost per vector step (world-model agents log it)
"""

import argparse
import csv
import glob
import os

import numpy as np

ALGO_ORDER = ["mbpo", "dreamerv3", "tdmpc2", "sac"]
METRICS = ["final_success", "final_collision", "success_auc", "steps_to_80", "hours", "act_ms"]


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows]) for k in rows[0]} if rows else {}


def seed_metrics(run_dir, eval_set):
    ev = read_csv(os.path.join(run_dir, f"eval_{eval_set}.csv"))
    if not ev:
        return None
    succ = ev["success_rate"]
    hit = np.nonzero(succ >= 0.8)[0]
    train = read_csv(os.path.join(run_dir, "train.csv")) if os.path.exists(os.path.join(run_dir, "train.csv")) else {}
    return {
        "final_success": float(np.mean(succ[-3:])),
        "final_collision": float(np.mean(ev["collision_rate"][-3:])),
        "success_auc": float(np.mean(succ)),
        "steps_to_80": float(ev["step"][hit[0]]) if len(hit) else np.nan,
        "hours": float(ev["time"][-1]) / 3600,
        "act_ms": float(train["act_ms"][-1]) if "act_ms" in train else np.nan,
        "curve": (ev["step"], succ),
    }


def collect(root):
    """{experiment: {eval_set: {algo: [seed metrics]}}}"""
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "s*", "eval_*.csv"))):
        run_dir = os.path.dirname(path)
        algo_dir = os.path.dirname(run_dir)
        exp, algo = os.path.basename(os.path.dirname(algo_dir)), os.path.basename(algo_dir)
        eval_set = os.path.basename(path)[len("eval_") : -len(".csv")]
        m = seed_metrics(run_dir, eval_set)
        if m is not None:
            out.setdefault(exp, {}).setdefault(eval_set, {}).setdefault(algo, []).append(m)
    return out


def _algos(d):
    return sorted(d, key=lambda a: (ALGO_ORDER.index(a) if a in ALGO_ORDER else len(ALGO_ORDER), a))


def table(results):
    rows = []
    for exp in sorted(results):
        for eval_set in sorted(results[exp]):
            for algo in _algos(results[exp][eval_set]):
                seeds = results[exp][eval_set][algo]
                row = {"experiment": exp, "eval_set": eval_set, "algorithm": algo, "seeds": len(seeds)}
                for k in METRICS:
                    v = np.array([s[k] for s in seeds], dtype=float)
                    ok = v[np.isfinite(v)]
                    row[f"{k}_mean"] = float(ok.mean()) if len(ok) else np.nan
                    row[f"{k}_std"] = float(ok.std()) if len(ok) else np.nan
                row["reached_80"] = int(np.isfinite([s["steps_to_80"] for s in seeds]).sum())
                rows.append(row)
    return rows


def _fmt(row, k, scale=1.0, digits=2):
    m, s = row[f"{k}_mean"], row[f"{k}_std"]
    if not np.isfinite(m):
        return "-"
    return f"{m * scale:.{digits}f} ± {s * scale:.{digits}f}" if row["seeds"] > 1 else f"{m * scale:.{digits}f}"


def markdown(rows):
    head = "| experiment | eval set | algorithm | seeds | final success | final collision | success AUC | steps to 80% (k) | reached 80% | hours | act ms |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        lines.append(
            f"| {r['experiment']} | {r['eval_set']} | {r['algorithm']} | {r['seeds']} | {_fmt(r, 'final_success')} | "
            f"{_fmt(r, 'final_collision')} | {_fmt(r, 'success_auc')} | {_fmt(r, 'steps_to_80', 1e-3, 0)} | "
            f"{r['reached_80']}/{r['seeds']} | {_fmt(r, 'hours', 1, 1)} | {_fmt(r, 'act_ms', 1, 0)} |"
        )
    return "\n".join(lines) + "\n"


def plot(results, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for exp, sets in sorted(results.items()):
        names = sorted(sets)
        fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 3.6), squeeze=False)
        for ax, eval_set in zip(axes[0], names):
            for algo in _algos(sets[eval_set]):
                curves = [s["curve"] for s in sets[eval_set][algo]]
                n = min(len(c[0]) for c in curves)
                steps = curves[0][0][:n]
                succ = np.stack([c[1][:n] for c in curves])
                mean, std = succ.mean(0), succ.std(0)
                (line,) = ax.plot(steps, mean, marker="o", ms=3, label=f"{algo} (n={len(curves)})")
                ax.fill_between(steps, mean - std, mean + std, color=line.get_color(), alpha=0.2)
            ax.set_title(f"{exp}: {eval_set}", fontsize=10)
            ax.set_xlabel("real env steps")
            ax.set_ylabel("success rate")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        path = os.path.join(out_dir, f"curves_{exp}.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("root", help="sweep root for one profile, e.g. runs/experiments/full")
    p.add_argument("--out", default=None, help="output directory (default: root)")
    args = p.parse_args(argv)
    out = args.out or args.root
    results = collect(args.root)
    if not results:
        raise SystemExit(f"no runs under {args.root}/<experiment>/<algorithm>/s<seed>/")
    os.makedirs(out, exist_ok=True)
    rows = table(results)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = markdown(rows)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    for path in plot(results, out):
        print("wrote", path)


if __name__ == "__main__":
    main()
