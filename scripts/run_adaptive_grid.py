"""
Run the adaptive-baseline comparison (baselines/train_adaptive.py) on one or more GPUs.

    python -m scripts.run_adaptive_grid                      # everything, tuned to this machine
    python -m scripts.run_adaptive_grid --plan               # measure the speed, print the time estimate, stop
    python -m scripts.run_adaptive_grid --stages short --settings payload --seeds 0 --jobs 2
    python -m scripts.run_adaptive_grid --summary            # the results so far

Stages:    "long" is 500k steps, training with payload only; "short" is 100k steps, both settings.
Settings:  "suite" trains without payload (the suite's drones before decision 8), "payload" gives every training drone a hidden
           payload (true mass 1.0 to 1.5 times nominal).

Finished runs are skipped, so the same command continues an interrupted grid (a run that was
cut off starts again from zero). A failed run is tried once more. On a rented Linux machine use
scripts/vast_adaptive.sh, which also sets up the environment.
"""

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from quadnav import spec
from baselines.train_adaptive import VARIANTS

STAGES = {"long": (500_000, ("payload",)), "short": (100_000, ("suite", "payload"))}  # longest first: no idle tail
# "suite" reproduces the suite's drones before they got a payload (decision 8, 2026-12-22)
SETTINGS = {"suite": ["--train-payload", "1.0", "1.0"], "payload": ["--train-payload", "1.0", "1.5"]}
RAM_PER_RUN_GB, BENCH_STEPS, BENCH_WARMUP = 2.5, 6000, 1000


def grid(args):
    for stage, (steps, settings) in STAGES.items():
        if stage in args.stages:
            for seed in args.seeds:
                for setting in settings:
                    if setting in args.settings:
                        for variant in args.variants:
                            yield stage, steps, setting, variant, seed, Path(args.out) / f"{steps // 1000}k_{setting}_{variant}_s{seed}"


def finished(run_dir):
    return (run_dir / "protocol.json").exists()


# ---------------------------------------------------------------- the machine
def _read(path):
    try:
        return Path(path).read_text().split()
    except OSError:
        return []


def cpu_cores():
    """Cores this process may use; a rented container often sees all of the host's cores but gets a share."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    quota = _read("/sys/fs/cgroup/cpu.max")
    if len(quota) == 2 and quota[0] != "max":
        n = min(n, max(1, round(int(quota[0]) / int(quota[1]))))
    return n


def free_ram_gb():
    info = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines()) if os.path.exists("/proc/meminfo") else {}
    free = int(info["MemAvailable"].split()[0]) / 2**20 if info else float("inf")
    limit, used = _read("/sys/fs/cgroup/memory.max"), _read("/sys/fs/cgroup/memory.current")
    if limit and used and limit[0] != "max":
        free = min(free, (int(limit[0]) - int(used[0])) / 2**30)
    return free


def launch(gpu, run_dir, variant, seed, steps, extra):
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "log.txt", "w")
    cmd = [sys.executable, "-m", "baselines.train_adaptive", "--variant", variant, "--seed", str(seed), "--run-dir", str(run_dir),
           "--total-steps", str(steps), *extra]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    env.setdefault("OMP_NUM_THREADS", "1")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def bench(per_gpu, gpus, args):
    """Env steps per second of the whole machine with per_gpu runs on each GPU, or None if a run failed."""
    root = Path(args.out) / "bench"
    shutil.rmtree(root, ignore_errors=True)
    dirs = [root / f"r{i}" for i in range(per_gpu * len(gpus))]
    procs = [launch(gpus[i % len(gpus)], d, VARIANTS[i % 3], 0, BENCH_STEPS, [
        "--warmup-steps", str(BENCH_WARMUP), "--eval-splits", "--eval-every", "999999999", "--protocol-episodes", "2",
        "--train-maps", str(args.train_maps)]) for i, d in enumerate(dirs)]
    ok = [p.wait() == 0 for p in procs]
    if not all(ok):
        return None
    # warm-up steps are nearly free: count only the steps that train
    return sum(float(list(csv.DictReader(open(d / "train.csv")))[-1]["sps"]) * (1 - BENCH_WARMUP / BENCH_STEPS) for d in dirs)


def tune(args, gpus):
    """(runs per GPU, env steps per second), measured and cached in <out>/speed.json."""
    cache = Path(args.out) / "speed.json"
    names = [torch.cuda.get_device_name(g) for g in gpus]
    if cache.exists():
        d = json.loads(cache.read_text())
        if d["gpus"] == names and args.jobs in (0, d["per_gpu"]):
            return d["per_gpu"], d["steps_per_second"]
    cores, ram = cpu_cores(), free_ram_gb()
    limit = max(1, int(min(cores, ram / RAM_PER_RUN_GB) // len(gpus)))
    print(f"{len(gpus)} x {names[0]}, {cores} CPU cores, {ram:.0f} GB of free RAM: at most {limit} runs per GPU", flush=True)
    levels = [args.jobs] if args.jobs else sorted({min(k, limit) for k in (4, 8, 12, 16)})
    best = None
    for k in levels:
        speed = bench(k, gpus, args)
        print(f"  {k:2d} runs per GPU: " + ("failed (out of memory?)" if speed is None else f"{speed:6.0f} steps/s in total"), flush=True)
        if speed is None or (best and speed < 1.1 * best[1]):
            break
        best = (k, speed)
    shutil.rmtree(Path(args.out) / "bench", ignore_errors=True)
    if best is None:
        sys.exit(f"no test run finished; look for errors with: python -m baselines.train_adaptive --total-steps {BENCH_STEPS}")
    cache.write_text(json.dumps({"gpus": names, "per_gpu": best[0], "steps_per_second": best[1]}))
    return best


def estimate_hours(todo, jobs, speed):
    """Time to work through the queue with `jobs` slots, plus 15 % for evaluations and start-up."""
    slots = [0.0] * jobs
    for r in todo:
        i = slots.index(min(slots))
        slots[i] += r[1] / (speed / jobs) * 1.15
    return max(slots) / 3600


# ---------------------------------------------------------------- results
def summary(args):
    splits = spec("CrossEmbodiment").test_splits
    print(f"\n{'steps':>5s} {'training':8s} {'policy':9s} {'seeds':>5s} {'score':>18s} " + " ".join(f"{s:>17s}" for s in splits))
    groups = {}
    for _, steps, setting, variant, _, d in grid(args):
        if finished(d):
            groups.setdefault((steps, setting, variant), []).append(json.loads((d / "protocol.json").read_text()))
    fmt = lambda v, w, p: f"{statistics.mean(v):.{p}f} ({min(v):.2f}-{max(v):.2f})".rjust(w)
    for (steps, setting, variant), rs in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1] != "suite", VARIANTS.index(g[0][2]))):
        print(f"{steps // 1000:4d}k {setting:8s} {variant:9s} {len(rs):5d} {fmt([r['score'] for r in rs], 18, 3)} "
              + " ".join(fmt([r["splits"][s]["success_rate"] for r in rs], 17, 2) for s in splits))
    print("mean over seeds, with the lowest and highest seed in brackets")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--train-maps", type=int, default=500)
    p.add_argument("--jobs", type=int, default=0, help="runs at the same time on each GPU (default: measure the best)")
    p.add_argument("--out", default="runs/adaptive")
    p.add_argument("--plan", action="store_true", help="measure and estimate only")
    p.add_argument("--summary", action="store_true", help="only print the results so far")
    args = p.parse_args(argv)
    if args.summary:
        return summary(args)
    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU found")
    todo = [r for r in grid(args) if not finished(r[5])]
    if not todo:
        print("every run is already finished")
        return summary(args)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    gpus = list(range(torch.cuda.device_count()))
    for seed in sorted({r[4] for r in todo}):  # before the runs, so that they do not all write the same cache file
        subprocess.run([sys.executable, "-c", "from quadnav import spec; from baselines.train_mbpo import load_maps; "
                        f"s = spec('CrossEmbodiment'); load_maps(s.train_forest, {args.train_maps}, {seed}, 'cuda', s.train_motion)"], check=True)
    per_gpu, speed = tune(args, gpus)
    jobs = per_gpu * len(gpus)
    print(f"{len(todo)} runs, {jobs} at a time. Estimated time: {estimate_hours(todo, jobs, speed):.1f} hours", flush=True)
    if args.plan:
        return

    slots, active, attempts, failed, start = [g for g in gpus for _ in range(per_gpu)], [], {}, [], time.time()
    try:
        while todo or active:
            while todo and slots:
                r, gpu = todo.pop(0), slots.pop(0)
                _, steps, setting, variant, seed, d = r
                attempts[d] = attempts.get(d, 0) + 1
                active.append((r, gpu, launch(gpu, d, variant, seed, steps, [
                    "--train-maps", str(args.train_maps), "--eval-every", str(max(20_000, steps // 10)), *SETTINGS[setting]])))
            time.sleep(2)
            for job in [j for j in active if j[2].poll() is not None]:
                active.remove(job)
                r, gpu, proc = job
                slots.append(gpu)
                ok = proc.returncode == 0 and finished(r[5])
                if not ok:
                    shutil.copy(r[5] / "log.txt", r[5] / f"log_failed_{attempts[r[5]]}.txt")
                    (todo if attempts[r[5]] < 2 else failed).append(r)
                print(f"[{(time.time() - start) / 3600:5.2f} h] {'done  ' if ok else 'FAILED'} {r[5].name}  "
                      f"({len(active)} running, {len(todo)} waiting)", flush=True)
    finally:
        for _, _, proc in active:
            proc.terminate()
    summary(args)
    if failed:
        sys.exit("failed twice (see log.txt in each): " + ", ".join(str(r[5]) for r in failed))


if __name__ == "__main__":
    main()
