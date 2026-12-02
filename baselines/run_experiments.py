"""
Run the experiment sweep defined in baselines/configs/experiments.yaml.

    python -m baselines.run_experiments --profile smoke
    python -m baselines.run_experiments --profile full --parallel 3
    python -m baselines.run_experiments --profile full --experiments b_rotating --algos tdmpc2 --seeds 0 --dry-run

Jobs are (seed, experiment, algorithm), ordered seed-major so run i of every algorithm
finishes before run i + 1 starts. Each job is a subprocess running the algorithm's module with
--exp-config/--experiment/--seed/--run-dir plus the YAML args, logging to
<run_dir>/log.txt. Jobs whose run dir already holds final.json are skipped, so an
interrupted sweep resumes where it stopped.

Run dirs: <root>/<profile>/<experiment>/<algorithm>/s<seed>
"""

import argparse
import os
import subprocess
import sys
import time

from baselines.configs.experiments import DEFAULT_CONFIG, load_config


def cli_args(args):
    out = []
    for key, value in args.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            out.append(flag)
        elif value is False or value is None:
            continue
        else:
            out += [flag, str(value)]
    return out


def build_jobs(cfg, profile, config_path, root, experiments=None, algos=None, seeds=None):
    prof = cfg["profiles"][profile]
    experiments = experiments or list(cfg["experiments"])
    algos = algos or list(cfg["algorithms"])
    seeds = seeds if seeds is not None else prof["seeds"]
    for name in experiments:
        if name not in cfg["experiments"]:
            raise ValueError(f"unknown experiment {name!r}")
    jobs = []
    for seed in seeds:
        for exp in experiments:
            for algo in algos:
                spec = cfg["algorithms"][algo]
                args = {**prof.get("args", {}), **spec.get("args", {}), **spec.get("profiles", {}).get(profile, {})}
                run_dir = os.path.join(root, profile, exp, algo, f"s{seed}")
                cmd = [sys.executable, "-m", spec["module"], "--exp-config", config_path, "--experiment", exp,
                       "--seed", str(seed), "--run-dir", run_dir, *cli_args(args)]
                jobs.append({"name": f"{exp}/{algo}/s{seed}", "run_dir": run_dir, "cmd": cmd})
    return jobs


def run_jobs(jobs, parallel):
    pending = [j for j in jobs if not os.path.exists(os.path.join(j["run_dir"], "final.json"))]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} already done, {len(pending)} to run ({parallel} at a time)")
    running, failed = [], []
    while pending or running:
        while pending and len(running) < parallel:
            job = pending.pop(0)
            os.makedirs(job["run_dir"], exist_ok=True)
            log = open(os.path.join(job["run_dir"], "log.txt"), "w")
            proc = subprocess.Popen(job["cmd"], stdout=log, stderr=subprocess.STDOUT)
            running.append((job, proc, log, time.time()))
            print(f"[{time.strftime('%H:%M:%S')}] start {job['name']}", flush=True)
        for item in list(running):
            job, proc, log, t0 = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            status = "done" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
            if proc.returncode != 0:
                failed.append(job)
            print(f"[{time.strftime('%H:%M:%S')}] {status} {job['name']} in {(time.time() - t0) / 60:.1f} min", flush=True)
        time.sleep(2)
    for job in failed:
        print(f"failed: {job['name']} -> {os.path.join(job['run_dir'], 'log.txt')}")
    return not failed


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--profile", default="smoke")
    p.add_argument("--experiments", nargs="+", default=None)
    p.add_argument("--algos", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--root", default="runs/experiments")
    p.add_argument("--parallel", type=int, default=1, help="jobs sharing the GPU at once")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    jobs = build_jobs(cfg, args.profile, args.config, args.root, args.experiments, args.algos, args.seeds)
    if args.dry_run:
        for job in jobs:
            print(" ".join(job["cmd"]))
        return
    sys.exit(0 if run_jobs(jobs, args.parallel) else 1)


if __name__ == "__main__":
    main()
