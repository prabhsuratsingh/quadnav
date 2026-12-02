"""
quadnav reproduces the original research code (quadrotor_obstace_nav_mbpo, branch
world-model-alg): same maps, observations, rewards, terminations and returns on a
fixed CPU rollout. The reference was recorded from the original code with

    python -m scripts.regression_check --legacy-root ../quadrotor_obstace_nav_mbpo \
        --out tests/data/regression_reference.npz
"""

import os

import numpy as np

from scripts.regression_check import compare, fingerprint, load_api

REFERENCE = os.path.join(os.path.dirname(__file__), "data", "regression_reference.npz")


def test_matches_original_code():
    ref = dict(np.load(REFERENCE))
    errors = compare(ref, fingerprint(load_api()))
    assert not errors, "\n".join(errors)
