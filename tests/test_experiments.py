"""baselines/configs/experiments.yaml, its loader, the sweep runner and the results summary."""

import argparse
import csv
import os

import pytest

from quadnav.core.forest import ForestConfig

from baselines.configs.experiments import experiment, load_config, resolve_stage, run_name
from baselines.run_experiments import build_jobs, cli_args
from scripts.summarize_experiments import collect, main as summarize_main, table

CFG = load_config()


def test_yaml_experiments_build_configs():
    assert set(CFG["experiments"]) == {"a_static", "b_rotating", "c_moving"}
    a, b, c = (experiment(CFG, n) for n in ("a_static", "b_rotating", "c_moving"))
    assert not a["motion"].dynamic and not a["task"].range_rate_obs
    assert b["motion"].mode == "spin" and b["task"].range_rate_obs
    assert c["motion"].mode == "move" and c["task"].range_rate_obs
    assert isinstance(b["train"], ForestConfig) and b["train"].box_half_x == (0.8, 1.8)
    # eval sets override the experiment's forest / motion and inherit the rest
    assert a["eval"]["dense"][0].density == 0.18 and a["eval"]["dense"][0].shape_mix == a["train"].shape_mix
    assert b["eval"]["fast_spin"][1].spin_speed == (1.0, 1.8) and b["eval"]["in_dist"][1] == b["motion"]
    assert c["eval"]["fast"][1].max_speed == 1.8 and c["eval"]["fast"][1].components == c["motion"].components


def test_unknown_fields_are_rejected():
    bad = {"experiments": {"x": {"forest": {"densty": 0.1}}}}
    with pytest.raises(ValueError, match="densty"):
        experiment(bad, "x")


def test_suite_resolves_to_its_frozen_splits():
    args = argparse.Namespace(suite="ShapeOOD", experiment=None, stage="stage2_open", exp_config=None)
    spec = resolve_stage(args)
    assert spec["suite"].id == "QuadNav-ShapeOOD-v1" and spec["eval"]["spheres"][0].shape_mix == {"sphere": 1.0}
    assert run_name(args) == "QuadNav-ShapeOOD-v1"


def test_builtin_stage_still_resolves():
    args = argparse.Namespace(stage="stage3_cylinders", experiment=None, exp_config=None)
    spec = resolve_stage(args)
    assert not spec["motion"].dynamic and set(spec["eval"]) == {"cylinders", "cylinders_dense"}


def test_jobs_are_seed_major_and_share_env_args():
    jobs = build_jobs(CFG, "full", "baselines/configs/experiments.yaml", "runs/x")
    assert len(jobs) == 3 * 3 * 3
    seeds = [int(j["name"].split("/s")[-1]) for j in jobs]
    assert seeds == sorted(seeds)  # run i of every algorithm before run i + 1
    for j in jobs:
        cmd = j["cmd"]
        assert cmd[cmd.index("--num-envs") + 1] == str(CFG["profiles"]["full"]["args"]["num_envs"])
        assert cmd[cmd.index("--experiment") + 1] == j["name"].split("/")[0]
    smoke = build_jobs(CFG, "smoke", "baselines/configs/experiments.yaml", "runs/x", algos=["dreamerv3"])
    cmd = smoke[0]["cmd"]
    assert cmd[cmd.index("--size") + 1] == "small" and cmd[cmd.index("--replay-ratio") + 1] == "128"


def test_cli_args():
    assert cli_args({"total_steps": 5, "compile": True, "no_x": False, "y": None}) == ["--total-steps", "5", "--compile"]


def test_summary_aggregates_seeds(tmp_path):
    for algo, succ in (("mbpo", [0.2, 0.9, 0.9, 1.0]), ("tdmpc2", [0.0, 0.1, 0.3, 0.5])):
        for seed, shift in ((0, 0.0), (1, -0.1)):
            d = tmp_path / "a_static" / algo / f"s{seed}"
            os.makedirs(d)
            with open(d / "eval_in_dist.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["step", "time", "success_rate", "collision_rate"])
                for i, s in enumerate(succ):
                    w.writerow([(i + 1) * 10000, (i + 1) * 900, max(s + shift, 0), 0.1])
    rows = {r["algorithm"]: r for r in table(collect(str(tmp_path)))}
    assert rows["mbpo"]["seeds"] == 2 and rows["mbpo"]["reached_80"] == 2
    assert abs(rows["mbpo"]["final_success_mean"] - (0.9333 + 0.8333) / 2) < 1e-3
    assert rows["mbpo"]["steps_to_80_mean"] == 20000 and rows["tdmpc2"]["reached_80"] == 0
    summarize_main([str(tmp_path)])
    assert (tmp_path / "summary.md").exists() and (tmp_path / "curves_a_static.png").exists()
