"""The evaluation protocol (evaluate_suite) and the rliable-style aggregation."""

import json

import numpy as np
import pytest
import torch

from baselines.scripted import ScriptedController
from quadnav.eval import PROTOCOL, aggregate, evaluate_suite, iqm, markdown_table, save_result, stratified_bootstrap_ci
from quadnav.eval.aggregate import main as aggregate_cli

CTRL = ScriptedController()
SCRIPTED = lambda obs, env: CTRL(env.state, env.goal)  # privileged: uses the true state
HOVER = lambda obs, env: torch.tensor([[-0.2, 0.0, 0.0, 0.0]], device=env.device).expand(env.n, 4)


def test_protocol_constants():
    assert PROTOCOL.episodes_per_split == 100 and PROTOCOL.min_seeds >= 5
    assert PROTOCOL.budgets == {"sample_efficiency": 100_000, "asymptotic": 5_000_000}
    assert PROTOCOL.tracks == ("standard", "privileged")


def test_evaluate_open_suite_with_scripted_controller():
    r = evaluate_suite(SCRIPTED, "Open", episodes=8, track="privileged", algorithm="scripted", seed=0)
    assert r["suite"] == "Open" and r["env_id"] == "QuadNav-Open-v1" and r["partial"]
    assert r["splits"]["in_dist"]["episodes"] == 8
    assert r["score"] > 0.9  # flying straight works without obstacles
    assert 0.9 < r["splits"]["in_dist"]["path_ratio"] < 1.3
    assert r["ood_success"] is None and r["generalization_gap"] is None  # Open has no OOD split
    json.dumps(r, allow_nan=False)  # strict JSON: NaNs became null


def test_evaluate_reports_every_split_and_the_gap():
    r = evaluate_suite(HOVER, "Forest", episodes=3, splits=None)
    assert set(r["splits"]) == {"in_dist", "dense"}
    for s in r["splits"].values():
        assert set(PROTOCOL.metrics) <= set(s)
        assert s["success_rate"] == 0.0 and s["time_to_goal"] is None  # hovering never arrives
    assert r["generalization_gap"] == 0.0
    json.dumps(r, allow_nan=False)


def test_deterministic_starts():
    a = evaluate_suite(SCRIPTED, "Mixed", episodes=4, splits=["in_dist"], track="privileged")
    b = evaluate_suite(SCRIPTED, "Mixed", episodes=4, splits=["in_dist"], track="privileged")
    assert a["splits"] == b["splits"]


def test_budget_and_track_are_checked():
    with pytest.raises(ValueError, match="exceed"):
        evaluate_suite(HOVER, "Open", episodes=1, budget="sample_efficiency", env_steps=100_001)
    with pytest.raises(ValueError, match="track"):
        evaluate_suite(HOVER, "Open", episodes=1, track="oracle")
    with pytest.raises(ValueError, match="budget"):
        evaluate_suite(HOVER, "Open", episodes=1, budget="1M")


def test_reset_hook_runs_per_split():
    seen = []
    evaluate_suite(HOVER, "Forest", episodes=2, reset=lambda env: seen.append(env.split))
    assert seen == ["in_dist", "dense"]


# ---------------------------------------------------------------------------
# Aggregation.
# ---------------------------------------------------------------------------

def test_iqm():
    assert iqm(np.arange(8)) == 3.5  # mean of the middle four: 2, 3, 4, 5
    assert iqm([[0.0, 1.0], [1.0, 1.0]]) == 1.0
    assert iqm(np.ones(5) * 0.3) == pytest.approx(0.3)


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    scores = rng.uniform(size=(10, 4))
    lo, hi = stratified_bootstrap_ci(scores, iqm, reps=500, seed=1)
    assert lo <= iqm(scores) <= hi and hi - lo < 0.5
    assert (lo, hi) == stratified_bootstrap_ci(scores, iqm, reps=500, seed=1)  # deterministic
    assert stratified_bootstrap_ci(np.full((6, 3), 0.7), iqm, reps=100) == pytest.approx((0.7, 0.7))


def _result(algo, seed, successes, suite="Forest", partial=False):
    return {"algorithm": algo, "seed": seed, "suite": suite, "suite_version": "v1", "track": "standard",
            "budget": "sample_efficiency", "partial": partial,
            "splits": {k: {"success_rate": v} for k, v in successes.items()}}


def test_aggregate_groups_and_flags_invalid_results(tmp_path):
    results = [_result("a", s, {"in_dist": 0.8 + 0.02 * s, "dense": 0.5}) for s in range(5)]
    results += [_result("b", s, {"in_dist": 0.3, "dense": 0.1}) for s in range(3)]
    with pytest.warns(UserWarning, match="3 seeds"):
        rows = aggregate(results)
    by = {r["algorithm"]: r for r in rows}
    assert by["a"]["valid"] and not by["b"]["valid"]
    assert by["a"]["seeds"] == 5 and by["a"]["splits"]["dense"] == pytest.approx(0.5)
    assert by["a"]["iqm_ci"][0] <= by["a"]["iqm"] <= by["a"]["iqm_ci"][1]
    assert by["a"]["ood_iqm"] == pytest.approx(0.5)
    table = markdown_table(rows)
    assert "| a |" in table and "| b \\* |" in table

    for r in results[:5]:
        save_result(r, str(tmp_path / f"a_s{r['seed']}.json"))
    aggregate_cli([str(tmp_path / "*.json"), "--json", str(tmp_path / "rows.json")])
    assert json.loads((tmp_path / "rows.json").read_text())[0]["algorithm"] == "a"


def test_privileged_track_is_listed_but_not_ranked():
    results = [_result("std", s, {"in_dist": 0.8, "dense": 0.5}) for s in range(5)]
    results += [{**_result("priv", s, {"in_dist": 0.9, "dense": 0.7}), "track": "privileged"} for s in range(5)]
    rows = {r["algorithm"]: r for r in aggregate(results)}
    assert PROTOCOL.ranked_tracks == ("standard",)
    assert rows["std"]["ranked"] and not rows["priv"]["ranked"]
    assert rows["priv"]["valid"]  # a sound result, just not on the ranking
    table = markdown_table(list(rows.values()))
    assert "| std |" in table and "| priv † |" in table and "† listed for reference, not ranked" in table
    assert "†" not in markdown_table([rows["std"]])


def test_aggregate_rejects_mismatched_splits():
    with pytest.raises(ValueError, match="disagree"):
        aggregate([_result("a", 0, {"in_dist": 1.0}), _result("a", 1, {"in_dist": 1.0, "dense": 0.0})])
