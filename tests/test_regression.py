"""
quadnav reproduces the original research code (quadrotor_obstace_nav_mbpo, branch
world-model-alg): same maps, observations, rewards, terminations and returns on a
fixed CPU rollout. The reference was recorded from the original code with

    python -m scripts.regression_check --legacy-root ../quadrotor_obstace_nav_mbpo \
        --out tests/data/regression_reference.npz

Floats are compared with the per-quantity tolerances in scripts/regression_check.py, so the
test passes on other CPUs and torch builds; integer and boolean arrays must match exactly.
"""

import os

import numpy as np
import pytest

from scripts.regression_check import DEFAULT_ATOL, RTOL, TOLERANCES, compare, fingerprint, load_api

REFERENCE = os.path.join(os.path.dirname(__file__), "data", "regression_reference.npz")


@pytest.fixture(scope="module")
def ref():
    return dict(np.load(REFERENCE))


def test_matches_original_code(ref):
    errors = compare(ref, fingerprint(load_api()))
    assert not errors, "\n".join(errors)


def _shifted(ref, key, delta):
    new = dict(ref)
    new[key] = ref[key] + np.asarray(delta, dtype=ref[key].dtype)
    return new


def test_identical_fingerprints_pass_even_when_exact(ref):
    assert compare(ref, dict(ref)) == []
    assert compare(ref, dict(ref), exact=True) == []


@pytest.mark.parametrize("quantity", sorted(TOLERANCES))
def test_float_drift_below_the_tolerance_passes(ref, quantity):
    key = f"move/{quantity}"
    new = _shifted(ref, key, 0.5 * TOLERANCES[quantity])
    assert compare(ref, new) == []
    assert compare(ref, new, exact=True)  # but not bit for bit


@pytest.mark.parametrize("quantity", sorted(TOLERANCES))
def test_float_drift_above_the_tolerance_fails(ref, quantity):
    key = f"move/{quantity}"
    new = dict(ref)
    new[key] = ref[key].copy()
    new[key].flat[0] += 2 * (TOLERANCES[quantity] + RTOL * abs(float(ref[key].flat[0])))
    errors = compare(ref, new)
    assert len(errors) == 1 and errors[0].startswith(key)


def test_maps_get_the_tight_default_tolerance(ref):
    assert compare(ref, _shifted(ref, "static/obstacles", 0.5 * DEFAULT_ATOL)) == []
    assert compare(ref, _shifted(ref, "static/obstacles", 1e-3))


@pytest.mark.parametrize("key", ["static/terminated", "spin/map_id", "move/episode_length", "static/t"])
def test_one_discrete_change_fails(ref, key):
    new = dict(ref)
    new[key] = ref[key].copy()
    flat = new[key].reshape(-1)
    flat[0] = (not flat[0]) if flat.dtype == bool else flat[0] + 1
    errors = compare(ref, new)
    assert len(errors) == 1 and "1 entries differ" in errors[0]


def test_missing_or_reshaped_arrays_fail(ref):
    new = dict(ref)
    del new["spin/reward"]
    new["move/obs"] = ref["move/obs"][:-1]
    errors = compare(ref, new)
    assert any("spin/reward: only in reference" in e for e in errors)
    assert any(e.startswith("move/obs: shape") for e in errors)
