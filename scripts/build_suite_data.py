"""
Generate the shipped test maps of a suite version and write its manifest.

    python -m scripts.build_suite_data --version v1 --workers 4          # (re)build everything
    python -m scripts.build_suite_data --version v1 --check              # regenerate and compare, write nothing

Maps are generated on CPU (feasibility check included), so anyone can reproduce them.
Each split's maps come from its own fixed seed (quadnav/suites/<version>.py). The
manifest stores, per split, the file's SHA-256, a hash of the array contents, the seed,
the number of maps and the hash of the split's configuration.

Rebuilding a frozen version is only legitimate before its release. After that, a
different result means the generator changed: define a new version instead.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time


def _build_one(job):
    import numpy as np
    import torch

    from quadnav import embodiment as emb
    from quadnav import MapBank
    from quadnav.suites import arrays_sha256, file_sha256, get_suite, manifest

    name, version, split, episodes, threads, check, drones_only = job
    torch.set_num_threads(threads)
    suite = get_suite(name, version)
    t0 = time.time()
    path = suite.data_file(split)
    if drones_only:  # keep the shipped maps, after checking that the split still generates them
        old = manifest(version)["splits"][f"{name}/{split}"]
        if file_sha256(path) != old["sha256"]:
            raise RuntimeError(f"{name}/{split}: the map file does not match its manifest checksum")
        bank, fresh = MapBank.load(str(path)), suite.generate_split(split, 1)
        same = torch.equal(fresh.obstacles[0], bank.obstacles[0]) and torch.equal(fresh.starts[0], bank.starts[0]) \
            and torch.equal(fresh.goals[0], bank.goals[0])
        if not same or suite.split(split).seed != old["seed"]:
            raise RuntimeError(f"{name}/{split}: the split's maps changed too; rebuild without --drones-only")
    else:
        bank = suite.generate_split(split, episodes)
    entry = {
        "file": f"{name}/{split}.npz",
        "arrays_sha256": arrays_sha256(bank),
        "seed": suite.split(split).seed,
        "num_maps": len(bank),
        "config_hash": suite.split(split).config_hash(),
        "mean_obstacles": float((bank.obstacles[..., 16] > 0.5).sum(1).float().mean()),
        "dynamic": bank.dynamic,
    }
    if not check:
        if not drones_only:
            os.makedirs(path.parent, exist_ok=True)
            bank.save(str(path))
        entry["sha256"] = file_sha256(path)
    drones = suite.split(split).drones
    if drones is not None:  # cross-embodiment: the split's test drones ship next to its maps
        bodies = suite.split(split).make_drones(len(bank))
        entry["drones_arrays_sha256"] = emb.bodies_sha256(bodies)
        entry["drones"] = "presets: " + ", ".join(drones) if isinstance(drones, tuple) else "distribution"
        entry["median_drone_radius"] = float(bodies.radius.median())
        if not check:
            emb.save_bodies(str(suite.drones_file(split)), bodies)
            entry["drones_sha256"] = file_sha256(suite.drones_file(split))
    return f"{name}/{split}", entry, time.time() - t0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v1")
    p.add_argument("--suites", nargs="+", default=None, help="only these suites (default: all of the version)")
    p.add_argument("--splits", nargs="+", default=None, help="only these test splits of the chosen suites")
    p.add_argument("--episodes", type=int, default=None, help="maps per split (default: the protocol's)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--drones-only", action="store_true",
                   help="rebuild only the test drones of cross-embodiment splits, keeping their verified maps")
    p.add_argument("--check", action="store_true", help="regenerate and compare with the manifest, write nothing")
    args = p.parse_args(argv)

    import numpy as np
    import torch

    import quadnav
    from quadnav.eval.protocol import PROTOCOL
    from quadnav.suites import base, list_suites

    episodes = args.episodes or PROTOCOL.episodes_per_split
    names = args.suites or list_suites(args.version)
    from quadnav.suites import get_suite

    threads = max(1, (os.cpu_count() or 4) // args.workers)
    jobs = [(n, args.version, s, episodes, threads, args.check, args.drones_only) for n in names for s in get_suite(n, args.version).test_splits
            if (args.splits is None or s in args.splits)
            and (not args.drones_only or get_suite(n, args.version).split(s).drones is not None)]
    print(f"{len(jobs)} splits x {episodes} maps, {args.workers} workers x {threads} threads", flush=True)
    results = {}
    with mp.Pool(args.workers) as pool:
        for key, entry, dt in pool.imap_unordered(_build_one, jobs):
            results[key] = entry
            print(f"  {key:28s} {dt:6.0f}s  mean obstacles {entry['mean_obstacles']:.1f}", flush=True)

    manifest_path = base.DATA_DIR / args.version / "manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"splits": {}}
    if args.check:
        bad = [k for k, e in results.items() if any(old["splits"].get(k, {}).get(h) != e.get(h)
                                                    for h in ("arrays_sha256", "drones_arrays_sha256"))]
        print("OK: regenerated maps match the manifest" if not bad else f"MISMATCH: {bad}")
        sys.exit(1 if bad else 0)

    splits = {**old.get("splits", {}), **results}
    manifest = {
        "version": args.version,
        "episodes_per_split": episodes,
        "generated_with": {"quadnav": quadnav.__version__, "torch": torch.__version__, "numpy": np.__version__,
                           "check_device": "cpu", "date": time.strftime("%Y-%m-%d")},
        "splits": {k: splits[k] for k in sorted(splits)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("wrote", manifest_path)


if __name__ == "__main__":
    main()
