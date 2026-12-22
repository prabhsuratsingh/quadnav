"""The frozen v1 suites: definitions, shipped maps, checksums, and the drift guard against the generator."""

import dataclasses

import pytest
import torch

import quadnav
from quadnav.core import geometry as geo
from quadnav.suites import IN_DIST, Split, Suite, base, get_suite, list_suites, manifest

V1 = [get_suite(n, "v1") for n in list_suites("v1")]
ALL_SPLITS = [(s.name, split) for s in V1 for split in s.test_splits]


def test_v1_definitions():
    assert {s.name for s in V1} == {"Open", "Forest", "Mixed", "ShapeOOD", "DensityOOD", "Dynamic", "CrossEmbodiment"}
    seeds = [s.split(n).seed for s in V1 for n in s.test_splits]
    assert len(seeds) == len(set(seeds)), "every test split needs its own seed"
    assert min(seeds) >= 100_000, "test seeds must stay clear of run seeds"
    for s in V1:
        assert s.test_splits[0] == IN_DIST and s.id == f"QuadNav-{s.name}-v1" and s.id in quadnav.list_envs()
        assert s.task.range_rate_obs == s.train_motion.dynamic
    # in_dist uses the train distribution (maps and, for cross-embodiment, drones); OOD splits differ from it
    for s in V1:
        assert s.split(IN_DIST).forest == s.train_forest and s.split(IN_DIST).motion == s.train_motion
        # cross-embodiment: in_dist flies the training drones without their payload
        assert s.split(IN_DIST).drones == (s.embodiment and dataclasses.replace(s.embodiment, mass_mismatch=(1.0, 1.0)))
        for n in s.ood_splits:
            sp = s.split(n)
            assert (sp.forest, sp.motion, sp.drones) != (s.train_forest, s.train_motion, s.embodiment), f"{s.name}/{n}"


def test_manifest_covers_every_split():
    m = manifest("v1")
    assert m["version"] == "v1" and m["episodes_per_split"] == quadnav.eval.PROTOCOL.episodes_per_split
    assert set(m["splits"]) == {f"{n}/{s}" for n, s in ALL_SPLITS}
    for (name, split) in ALL_SPLITS:
        suite = get_suite(name, "v1")
        entry = m["splits"][f"{name}/{split}"]
        assert entry["config_hash"] == suite.split(split).config_hash()
        assert entry["seed"] == suite.split(split).seed and entry["num_maps"] == 100
        assert base.file_sha256(suite.data_file(split)) == entry["sha256"]


@pytest.mark.parametrize("name,split", ALL_SPLITS)
def test_load_split(name, split):
    suite = get_suite(name, "v1")
    bank = suite.load_split(split)
    entry = manifest("v1")["splits"][f"{name}/{split}"]
    assert len(bank) == 100 and bank.dynamic == suite.train_motion.dynamic
    assert base.arrays_sha256(bank) == entry["arrays_sha256"]
    # the maps contain exactly the split's shapes
    active = bank.obstacles[..., geo.I_ACTIVE] > 0.5
    types = {geo.SHAPE_NAMES[int(t)] for t in bank.obstacles[..., geo.I_TYPE][active].unique()}
    assert types <= set(suite.split(split).forest.shape_mix)
    if suite.split(split).forest.density > 0:
        assert active.sum(1).float().mean() > 5


@pytest.mark.parametrize("name,split", ALL_SPLITS)
def test_shipped_maps_match_the_generator(name, split):
    """Drift guard: the current generator must reproduce the shipped maps. If this fails, the
    generator changed: v1 data must not be regenerated; the change belongs in a new version."""
    suite = get_suite(name, "v1")
    fresh = suite.generate_split(split, 1)
    shipped = suite.load_split(split)
    assert torch.equal(fresh.obstacles[0], shipped.obstacles[0])
    assert torch.equal(fresh.starts[0], shipped.starts[0]) and torch.equal(fresh.goals[0], shipped.goals[0])
    for k in fresh.motion or {}:
        assert torch.equal(fresh.motion[k][0], shipped.motion[k][0])


def test_changed_definition_is_rejected():
    forest = get_suite("Forest", "v1")
    tampered = dataclasses.replace(forest, splits={**forest.splits, IN_DIST: dataclasses.replace(
        forest.split(IN_DIST), seed=forest.split(IN_DIST).seed + 1)})
    with pytest.raises(RuntimeError, match="no longer matches"):
        tampered.load_split(IN_DIST)


def test_corrupted_file_is_rejected():
    path = str(get_suite("Open", "v1").data_file(IN_DIST))
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        base._verify_checksum(path, "0" * 64)


def test_custom_suite_generates_its_test_maps():
    empty = quadnav.ForestConfig(density=0.0, max_obstacles=1)
    suite = Suite("TinyOpen", "custom", train_forest=empty, splits={IN_DIST: Split(empty, seed=5)})
    quadnav.register(suite, override=True)
    bank = suite.load_split(IN_DIST, num_maps=2)
    assert len(bank) == 2
    env = quadnav.make("QuadNav-TinyOpen-custom", num_envs=2, num_maps=2)
    assert env.spec is suite


def test_suites_must_agree_on_motion():
    with pytest.raises(ValueError, match="moving vs static"):
        Suite("Bad", "custom", train_forest=quadnav.ForestConfig(),
              splits={IN_DIST: Split(quadnav.ForestConfig(), quadnav.MotionConfig(mode="spin"), seed=1)})

def test_train_starts_near_the_goal_heading_and_tests_face_it():
    """v1 trains from a yaw within +-30 deg of the goal direction; tests start facing it."""
    import math
    from quadnav import state_rot

    assert all(get_suite(n).train_start_yaw == pytest.approx(math.radians(30.0)) for n in list_suites())
    yaw = lambda env: torch.atan2(state_rot(env.state)[:, 1, 0], state_rot(env.state)[:, 0, 0])
    train = quadnav.make("QuadNav-Forest-v1", num_envs=256, num_maps=4)
    train.reset()
    y = yaw(train)
    assert y.abs().max() <= math.radians(30.0) + 1e-5 and y.abs().max() > math.radians(20.0)
    test = quadnav.make("QuadNav-Forest-v1", num_envs=4, split="in_dist")
    test.reset()
    assert torch.allclose(yaw(test), torch.zeros(4), atol=1e-6)
