"""
Run a grid of training runs on all GPUs of one machine: measure how many runs fit side by side,
estimate the time, then work through the queue. Grids are defined in scripts/grids.py.

    python -m scripts.grid budget                 # everything, tuned to this machine
    python -m scripts.grid budget --plan          # measure the speed, print the time estimate, stop
    python -m scripts.grid budget --summary       # the results so far
    python -m scripts.grid adaptive --seeds 0 --jobs 2

Runs are grouped by kind (off-policy runs with a few envs each, or PPO with thousands): each kind
is measured on its own, and the kinds run one after the other, longest runs first. Finished runs
(protocol.json written) are skipped, so the same command continues an interrupted grid; a run
that was cut off starts again from zero. A failed run is tried once more. On a rented Linux
machine use scripts/vast_run.sh, which also sets up the environment.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from scripts.grids import GRIDS


def finished(run):
    return (run.dir / "protocol.json").exists()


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


def launch(gpu, run_dir, module, args):
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "log.txt", "w")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    env.setdefault("OMP_NUM_THREADS", "1")
    return subprocess.Popen([sys.executable, "-m", module, "--run-dir", str(run_dir), *args],
                            stdout=log, stderr=subprocess.STDOUT, env=env)


def bench(kind, per_gpu, gpus, out):
    """Env steps per second of the whole machine with per_gpu runs of this kind on each GPU, or None if a run failed."""
    root = out / "bench"
    shutil.rmtree(root, ignore_errors=True)
    dirs = [root / f"r{i}" for i in range(per_gpu * len(gpus))]
    procs = [launch(gpus[i % len(gpus)], d, kind.module, kind.bench_args(i)) for i, d in enumerate(dirs)]
    if not all(p.wait() == 0 for p in procs):
        return None
    # the first steps (warm-up, compilation) are not representative: count the rest
    return sum(float(list(csv.DictReader(open(d / "train.csv")))[-1]["sps"]) * kind.bench_useful for d in dirs)


def tune(kind, gpus, out, jobs, runs=10**9):
    """(runs per GPU, env steps per second) for one kind of run, measured and cached in <out>/speed.json."""
    cache = out / "speed.json"
    names = [torch.cuda.get_device_name(g) for g in gpus]
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    d = saved.get(kind.name)
    if d and d["gpus"] == names and jobs in (0, d["per_gpu"]) and d["per_gpu"] <= max(1, -(-runs // len(gpus))):
        return d["per_gpu"], d["steps_per_second"]
    cores, ram = cpu_cores(), free_ram_gb()
    limit = max(1, int(min(cores, ram / kind.ram_gb) // len(gpus)))
    limit = min(limit, -(-runs // len(gpus)))  # no point measuring more runs than the grid has
    print(f"{kind.name}: {len(gpus)} x {names[0]}, {cores} CPU cores, {ram:.0f} GB of free RAM: at most {limit} runs per GPU",
          flush=True)
    levels = [jobs] if jobs else sorted({min(k, limit) for k in kind.levels})
    best = None
    for k in levels:
        speed = bench(kind, k, gpus, out)
        print(f"  {k:2d} runs per GPU: " + ("failed (out of memory?)" if speed is None else f"{speed:7.0f} steps/s in total"),
              flush=True)
        if speed is None or (best and speed < 1.1 * best[1]):
            break
        best = (k, speed)
    shutil.rmtree(out / "bench", ignore_errors=True)
    if best is None:
        sys.exit(f"no {kind.name} test run finished; look for errors in a run's log.txt (python -m {kind.module} ...)")
    saved[kind.name] = {"gpus": names, "per_gpu": best[0], "steps_per_second": best[1]}
    cache.write_text(json.dumps(saved, indent=1))
    return best


def estimate_hours(todo, jobs, speed):
    """Time to work through one kind's queue with `jobs` slots, plus 15 % for evaluations and start-up."""
    slots = [0.0] * jobs
    for r in sorted(todo, key=lambda r: -r.steps):
        i = slots.index(min(slots))
        slots[i] += r.steps / (speed / jobs) * 1.15 + r.extra_seconds
    return max(slots) / 3600


def prefetch_maps(grid, todo, out):
    """Generate the training maps once, before the runs, so that they do not all write the same cache file."""
    for suite, seed in sorted({(r.suite, r.seed) for r in todo}):
        subprocess.run([sys.executable, "-c", "from quadnav import spec; from baselines.train_mbpo import load_maps; "
                        f"s = spec({suite!r}); load_maps(s.train_forest, {grid.train_maps}, {seed}, 'cuda', s.train_motion)"],
                       check=True)


def run_kind(kind, todo, gpus, out, jobs, start, runs):
    """Work through one kind's queue. Returns the runs that failed twice."""
    per_gpu, _ = tune(kind, gpus, out, jobs, runs)
    queue = sorted(todo, key=lambda r: -r.steps)
    slots, active, attempts, failed = [g for g in gpus for _ in range(per_gpu)], [], {}, []
    try:
        while queue or active:
            while queue and slots:
                r, gpu = queue.pop(0), slots.pop(0)
                attempts[r.dir] = attempts.get(r.dir, 0) + 1
                active.append((r, gpu, launch(gpu, r.dir, kind.module, r.args)))
            time.sleep(2)
            for job in [j for j in active if j[2].poll() is not None]:
                active.remove(job)
                r, gpu, proc = job
                slots.append(gpu)
                ok = proc.returncode == 0 and finished(r)
                if not ok:
                    shutil.copy(r.dir / "log.txt", r.dir / f"log_failed_{attempts[r.dir]}.txt")
                    (queue if attempts[r.dir] < 2 else failed).append(r)
                print(f"[{(time.time() - start) / 3600:5.2f} h] {'done  ' if ok else 'FAILED'} {r.dir.name}  "
                      f"({len(active)} running, {len(queue)} waiting)", flush=True)
    finally:
        for _, _, proc in active:
            proc.terminate()
    return failed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("grid", choices=list(GRIDS))
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="only these seeds")
    p.add_argument("--only", nargs="+", default=None, help="only runs whose name contains one of these strings")
    p.add_argument("--jobs", type=int, default=0, help="runs at the same time on each GPU (default: measure the best)")
    p.add_argument("--plan", action="store_true", help="measure and estimate only")
    p.add_argument("--summary", action="store_true", help="only print the results so far")
    args = p.parse_args(argv)
    grid = GRIDS[args.grid]
    out = Path(grid.out)
    runs = [r for r in grid.runs() if (args.seeds is None or r.seed in args.seeds)
            and (args.only is None or any(s in r.dir.name for s in args.only))]
    if args.summary:
        return grid.summary(runs)
    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU found")
    todo = [r for r in runs if not finished(r)]
    if not todo:
        print("every run is already finished")
        return grid.summary(runs)

    out.mkdir(parents=True, exist_ok=True)
    gpus = list(range(torch.cuda.device_count()))
    prefetch_maps(grid, todo, out)
    kinds = [k for k in grid.kinds if any(r.kind == k.name for r in todo)]
    hours = 0.0
    for k in kinds:
        mine = [r for r in todo if r.kind == k.name]
        per_gpu, speed = tune(k, gpus, out, args.jobs, len([r for r in runs if r.kind == k.name]))
        h = estimate_hours(mine, per_gpu * len(gpus), speed)
        print(f"{k.name}: {len(mine)} runs, {per_gpu * len(gpus)} at a time: about {h:.1f} hours", flush=True)
        hours += h
    print(f"{len(todo)} runs. Estimated time: {hours:.1f} hours", flush=True)
    if args.plan:
        return

    start, failed = time.time(), []
    for k in kinds:
        failed += run_kind(k, [r for r in todo if r.kind == k.name], gpus, out, args.jobs, start,
                           len([r for r in runs if r.kind == k.name]))
    grid.summary(runs)
    if failed:
        sys.exit("failed twice (see log.txt in each): " + ", ".join(str(r.dir) for r in failed))


if __name__ == "__main__":
    main()
