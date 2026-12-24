"""
Grids of training runs for scripts/grid.py (and scripts/vast_run.sh on a rented GPU machine).

adaptive  The adaptive-baseline comparison (EMBODIMENT.md, section 7): plain, oracle and adaptive
          SAC on CrossEmbodiment, 5 seeds; 500k steps with payload training, 100k with and without.
budget    Learning curves under the full protocol, to choose the sample budgets (PLAN.md, open
          decision 5): SAC to 5M and PPO to 20M env steps on Forest and CrossEmbodiment, 3 seeds,
          scored at every milestone (protocol_<steps>.json).
"""

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from quadnav import spec


@dataclass
class Run:
    dir: Path
    kind: str
    args: list
    steps: int
    seed: int
    suite: str
    extra_seconds: float = 0.0  # time not proportional to steps, e.g. protocol runs at milestones


@dataclass
class Kind:
    name: str
    module: str
    bench_args: Callable  # i -> args of the i-th short test run
    bench_useful: float = 1.0  # fraction of a test run's steps that are representative
    levels: tuple = (4, 8, 12, 16)  # runs per GPU to try
    ram_gb: float = 2.5


@dataclass
class Grid:
    out: str
    kinds: list
    runs: Callable
    summary: Callable
    train_maps: int = 500


def _fmt(v, w=17, p=2):
    return f"{statistics.mean(v):.{p}f} ({min(v):.2f}-{max(v):.2f})".rjust(w) if v else "-".rjust(w)


# ---------------------------------------------------------------- adaptive baseline
ADAPTIVE_OUT = "runs/adaptive"
ADAPTIVE_VARIANTS = ("plain", "oracle", "adaptive")
ADAPTIVE_STAGES = {"long": (500_000, ("payload",)), "short": (100_000, ("suite", "payload"))}
# "suite" reproduces the suite's drones before they got a payload (decision 8, 2026-12-22)
ADAPTIVE_SETTINGS = {"suite": ["--train-payload", "1.0", "1.0"], "payload": ["--train-payload", "1.0", "1.5"]}


def adaptive_runs():
    for stage, (steps, settings) in ADAPTIVE_STAGES.items():
        for seed in range(5):
            for setting in settings:
                for variant in ADAPTIVE_VARIANTS:
                    yield Run(Path(ADAPTIVE_OUT) / f"{steps // 1000}k_{setting}_{variant}_s{seed}", "sac-variants",
                              ["--variant", variant, "--seed", str(seed), "--total-steps", str(steps), "--train-maps", "500",
                               "--eval-every", str(max(20_000, steps // 10)), *ADAPTIVE_SETTINGS[setting]],
                              steps, seed, "CrossEmbodiment")


def adaptive_summary(runs):
    splits = spec("CrossEmbodiment").test_splits
    print(f"\n{'steps':>5s} {'training':8s} {'policy':9s} {'seeds':>5s} {'score':>18s} " + " ".join(f"{s:>17s}" for s in splits))
    groups = {}
    for r in runs:
        if (r.dir / "protocol.json").exists():
            steps, setting, variant = r.dir.name.split("_")[:3]
            groups.setdefault((r.steps, setting, variant), []).append(json.loads((r.dir / "protocol.json").read_text()))
    for (steps, setting, variant), rs in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1] != "suite",
                                                                               ADAPTIVE_VARIANTS.index(g[0][2]))):
        print(f"{steps // 1000:4d}k {setting:8s} {variant:9s} {len(rs):5d} {_fmt([r['score'] for r in rs], 18, 3)} "
              + " ".join(_fmt([r["splits"][s]["success_rate"] for r in rs]) for s in splits))
    print("mean over seeds, with the lowest and highest seed in brackets")


ADAPTIVE_KIND = Kind(
    "sac-variants", "baselines.train_adaptive",
    lambda i: ["--variant", ADAPTIVE_VARIANTS[i % 3], "--seed", "0", "--total-steps", "6000", "--warmup-steps", "1000",
               "--eval-splits", "--eval-every", "999999999", "--protocol-episodes", "2", "--train-maps", "500"],
    bench_useful=1 - 1000 / 6000)


# ---------------------------------------------------------------- sample budgets
BUDGET_OUT = "runs/budget"
BUDGET_SUITES = ("Forest", "CrossEmbodiment")
BUDGET_SEEDS = (0, 1, 2)
SAC_STEPS, PPO_STEPS = 5_000_000, 20_000_000
MILESTONES = (100_000, 250_000, 500_000, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 10_000_000)
PROTOCOL_SECONDS = 90  # a full protocol run, roughly


def budget_runs():
    for suite in BUDGET_SUITES:
        for seed in BUDGET_SEEDS:
            ms = [m for m in MILESTONES if m < SAC_STEPS]
            yield Run(Path(BUDGET_OUT) / f"{suite}_sac_s{seed}", "sac",
                      ["--model-free", "--suite", suite, "--seed", str(seed), "--total-steps", str(SAC_STEPS),
                       "--eval-every", "250000", "--train-maps", "500", "--protocol-at", *map(str, ms)],
                      SAC_STEPS, seed, suite, PROTOCOL_SECONDS * (len(ms) + 1))
            ms = [m for m in MILESTONES if m < PPO_STEPS]
            yield Run(Path(BUDGET_OUT) / f"{suite}_ppo_s{seed}", "ppo",
                      ["--suite", suite, "--seed", str(seed), "--total-steps", str(PPO_STEPS),
                       "--eval-every", "1000000", "--train-maps", "500", "--protocol-at", *map(str, ms)],
                      PPO_STEPS, seed, suite, PROTOCOL_SECONDS * (len(ms) + 1))


def budget_summary(runs):
    """Suite score at each milestone: mean over seeds (lowest-highest seed)."""
    rows = {}
    for r in runs:
        algo = r.dir.name.split("_")[-2]
        for f in r.dir.glob("protocol*.json"):
            res = json.loads(f.read_text())
            m = res["env_steps"] if f.name == "protocol.json" else int(f.stem.split("_")[1])
            rows.setdefault((r.suite, algo), {}).setdefault(m, []).append(res)
    for (suite, algo), by_m in sorted(rows.items()):
        splits = spec(suite).test_splits
        print(f"\n{suite}, {algo}")
        print(f"{'env steps':>10s} {'seeds':>5s} {'score':>17s} " + " ".join(f"{s:>17s}" for s in splits))
        for m, rs in sorted(by_m.items()):
            print(f"{m:10,d} {len(rs):5d} {_fmt([x['score'] for x in rs])} "
                  + " ".join(_fmt([x["splits"][s]["success_rate"] for x in rs]) for s in splits))
    print("\nmean over seeds, with the lowest and highest seed in brackets")


SAC_KIND = Kind(
    "sac", "baselines.train_mbpo",
    lambda i: ["--model-free", "--suite", BUDGET_SUITES[i % len(BUDGET_SUITES)], "--seed", "0", "--total-steps", "6000",
               "--warmup-steps", "1000", "--eval-every", "999999999", "--eval-episodes", "2", "--protocol-episodes", "2",
               "--train-maps", "500"],
    bench_useful=1 - 1000 / 6000)

PPO_KIND = Kind(
    "ppo", "baselines.train_ppo",
    lambda i: ["--suite", BUDGET_SUITES[i % len(BUDGET_SUITES)], "--seed", "0", "--total-steps", "400000",
               "--eval-every", "999999999", "--eval-episodes", "2", "--protocol-episodes", "2", "--train-maps", "500"],
    levels=(1, 2, 3, 4, 6), ram_gb=3.0)


GRIDS = {
    "adaptive": Grid(ADAPTIVE_OUT, [ADAPTIVE_KIND], adaptive_runs, adaptive_summary),
    "budget": Grid(BUDGET_OUT, [PPO_KIND, SAC_KIND], budget_runs, budget_summary),
}
