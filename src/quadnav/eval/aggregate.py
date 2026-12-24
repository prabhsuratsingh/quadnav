"""
Aggregate protocol results over seeds, rliable style (Agarwal et al., 2021).

For one (algorithm, suite, track, budget) the scores form a matrix [runs, splits] of
success rates. The interquartile mean (IQM) is the mean of the middle 50% of all its
entries. Confidence intervals come from a stratified bootstrap: each split's runs are
resampled with replacement independently, and the percentile interval of the statistic
over the resamples is reported.

    python -m quadnav.eval.aggregate results/**/*.json            # markdown table
    python -m quadnav.eval.aggregate results/**/*.json --json out.json
"""

import argparse
import glob
import json
import math
import warnings
from collections import defaultdict

import numpy as np

from quadnav.eval.protocol import PROTOCOL, load_result


def iqm(scores):
    """Interquartile mean of all entries (scipy.stats.trim_mean(x, 0.25) on the flattened array)."""
    x = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    cut = int(0.25 * x.size)
    return float(x[cut : x.size - cut].mean())


def mean(scores):
    return float(np.mean(scores))


def median(scores):
    return float(np.median(scores))


def stratified_bootstrap_ci(scores, statistic=iqm, reps=None, confidence=None, seed=0):
    """
    scores: [runs, tasks]. Resample runs with replacement, independently for each task (column).
    Returns (low, high), the percentile interval of `statistic` over `reps` resamples.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[:, None]
    reps = reps or PROTOCOL.bootstrap_reps
    confidence = confidence or PROTOCOL.confidence
    rng = np.random.default_rng(seed)
    runs, tasks = scores.shape
    idx = rng.integers(0, runs, size=(reps, runs, tasks))
    resampled = np.take_along_axis(scores[None].repeat(reps, 0), idx, axis=1)  # [reps, runs, tasks]
    stats = np.array([statistic(r) for r in resampled])
    alpha = (1.0 - confidence) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


def score_matrix(results, metric=None):
    """Results of one group (same suite) -> (matrix [runs, splits], split names)."""
    metric = metric or PROTOCOL.score_metric
    splits = list(results[0]["splits"])
    for r in results:
        if list(r["splits"]) != splits:
            raise ValueError(f"results disagree on splits: {list(r['splits'])} vs {splits}")
    m = np.array([[r["splits"][s][metric] if r["splits"][s][metric] is not None else math.nan for s in splits]
                  for r in results])
    return m, splits


def group_results(results):
    groups = defaultdict(list)
    for r in results:
        key = (r.get("algorithm") or "?", r["suite"], r["suite_version"], r["track"], r.get("budget"),
               r.get("dynamics", "default") + ("" if r.get("suite_policy_rate", True) else f", {r['policy_rate']} rate"),
               r.get("obs_mode", "rays"))
        groups[key].append(r)
    return groups


def aggregate(results, metric=None, seed=0):
    """
    -> list of rows, one per (algorithm, suite, version, track, budget, dynamics, obs mode), each with the IQM and
    mean of the score over runs and splits, their confidence intervals, and per-split means.
    """
    rows = []
    for (algo, suite, version, track, budget, dyn, obs_mode), group in sorted(group_results(results).items(), key=str):
        m, splits = score_matrix(group, metric)
        n = len(group)
        if n < PROTOCOL.min_seeds:
            warnings.warn(f"{algo}/{suite}/{track}/{budget}: {n} seeds < the protocol's minimum of {PROTOCOL.min_seeds}")
        partial = any(r.get("partial") for r in group)
        own_dynamics = all(r.get("suite_dynamics", True) and r.get("suite_policy_rate", True) for r in group)
        ood = [i for i, s in enumerate(splits) if s != "in_dist"]
        rows.append({
            "algorithm": algo, "suite": suite, "suite_version": version, "track": track, "budget": budget,
            "dynamics": dyn, "obs_mode": obs_mode, "seeds": n, "partial": partial,
            "valid": n >= PROTOCOL.min_seeds and not partial and own_dynamics,
            "ranked": track in PROTOCOL.ranked_tracks,
            "iqm": iqm(m), "iqm_ci": stratified_bootstrap_ci(m, iqm, seed=seed),
            "mean": mean(m), "mean_ci": stratified_bootstrap_ci(m, mean, seed=seed),
            "ood_iqm": iqm(m[:, ood]) if ood else None,
            "splits": {s: float(np.nanmean(m[:, i])) for i, s in enumerate(splits)},
        })
    return rows


def markdown_table(rows):
    lines = ["| Algorithm | Suite | Obs | Track | Budget | Seeds | IQM success [95% CI] | Mean success [95% CI] | OOD IQM |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        flag = ("" if r["valid"] else " \\*") + ("" if r.get("ranked", True) else " †")
        ood = "-" if r["ood_iqm"] is None else f"{r['ood_iqm']:.3f}"
        dyn = "" if r.get("dynamics", "default") == "default" else f" ({r['dynamics']})"
        lines.append(
            f"| {r['algorithm']}{flag} | {r['suite']}-{r['suite_version']}{dyn} | {r.get('obs_mode', 'rays')} | {r['track']} | {r['budget'] or '-'} | {r['seeds']} "
            f"| {r['iqm']:.3f} [{r['iqm_ci'][0]:.3f}, {r['iqm_ci'][1]:.3f}] "
            f"| {r['mean']:.3f} [{r['mean_ci'][0]:.3f}, {r['mean_ci'][1]:.3f}] | {ood} |"
        )
    if any(not r["valid"] for r in rows):
        lines.append("")
        lines.append(f"\\* not a valid benchmark result: fewer than {PROTOCOL.min_seeds} seeds, partial evaluations, "
                     "or dynamics other than the suite's.")
    if any(not r.get("ranked", True) for r in rows):
        lines.append("")
        lines.append(f"† listed for reference, not ranked: only the {', '.join(PROTOCOL.ranked_tracks)} track is ranked in "
                     f"{PROTOCOL.version}.")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Aggregate QuadNav protocol results (IQM + bootstrap CIs).")
    p.add_argument("paths", nargs="+", help="result JSON files or glob patterns")
    p.add_argument("--metric", default=None, help=f"per-split metric to aggregate (default {PROTOCOL.score_metric})")
    p.add_argument("--json", default=None, help="also write the rows to this JSON file")
    args = p.parse_args(argv)
    files = sorted({f for pat in args.paths for f in (glob.glob(pat, recursive=True) or [pat])})
    rows = aggregate([load_result(f) for f in files], args.metric)
    print(markdown_table(rows))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
