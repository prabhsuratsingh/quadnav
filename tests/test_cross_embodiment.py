"""The CrossEmbodiment suite: shipped test drones, make(), the protocol's size bins, and validation."""

import dataclasses

import pytest
import torch

import quadnav
from quadnav import embodiment as emb
from quadnav.core.dynamics import CRAZYFLIE, FPV5, HUMMINGBIRD
from quadnav.eval import evaluate_suite
from quadnav.suites import IN_DIST, Split, Suite, base, get_suite, manifest

SUITE = get_suite("CrossEmbodiment")
HOVER = torch.tensor([emb.hover_action(), 0.0, 0.0, 0.0])


def hover(obs, env):
    return HOVER.to(obs.device).expand(env.n, 4)


def test_definition():
    assert SUITE.embodiment == dataclasses.replace(emb.EmbodimentConfig(), mass_mismatch=(1.0, 1.5))
    assert SUITE.split(IN_DIST).drones == emb.EmbodimentConfig()  # the training drones without payload
    assert SUITE.task.body_scaling == "froude" and SUITE.task.policy_rate == "scaled"
    assert SUITE.test_splits == ["in_dist", "real_presets", "extrapolate_small", "extrapolate_large", "payload"]
    lo, hi = SUITE.embodiment.arm
    assert SUITE.split("extrapolate_small").drones.arm[1] <= lo and SUITE.split("extrapolate_large").drones.arm[0] >= hi
    assert SUITE.split("payload").drones.mass_mismatch[0] > 1.0
    # every split flies the training map distribution: only the drones differ
    assert all(SUITE.split(n).forest == SUITE.train_forest for n in SUITE.test_splits)


@pytest.mark.parametrize("split", SUITE.test_splits)
def test_shipped_drones_are_verified_and_match_the_sampler(split):
    entry = manifest("v1")["splits"][f"CrossEmbodiment/{split}"]
    shipped = SUITE.load_drones(split)
    assert len(shipped) == 100 and emb.bodies_sha256(shipped) == entry["drones_arrays_sha256"]
    assert base.file_sha256(SUITE.drones_file(split)) == entry["drones_sha256"]
    fresh = SUITE.split(split).make_drones(100)  # drift guard, like the maps
    for f in dataclasses.fields(emb.Bodies):
        assert torch.allclose(getattr(fresh, f.name), getattr(shipped, f.name), rtol=1e-6), f.name


def test_real_presets_take_turns():
    b = SUITE.load_drones("real_presets")
    for i, p in enumerate((CRAZYFLIE, FPV5, HUMMINGBIRD)):
        assert torch.allclose(b.mass[i::3], torch.tensor(p.mass)) and torch.allclose(b.arm[i::3], torch.tensor(p.arm_length))


def test_hummingbird_matches_rotors():
    # rotors_description/urdf/hummingbird.xacro: kf 8.54858e-06, w_max 838 rad/s, mass 0.68 kg
    assert 4 * HUMMINGBIRD.max_thrust / 4 == pytest.approx(4 * 8.54858e-06 * 838 ** 2, rel=1e-6)
    assert HUMMINGBIRD.thrust_to_weight == pytest.approx(3.600, abs=1e-3)
    assert HUMMINGBIRD.drag[0] == pytest.approx(4 * 8.06428e-05 * (0.68 * 9.81 / 4 / 8.54858e-06) ** 0.5)


def test_test_drones_are_out_of_range_where_they_should_be():
    lo, hi = SUITE.embodiment.arm
    assert (SUITE.load_drones("extrapolate_small").arm < lo).all()
    assert (SUITE.load_drones("extrapolate_large").arm > hi).all()
    p = SUITE.load_drones("payload")
    assert (p.mass / p.mass_nominal >= 1.2 - 1e-5).all()


def test_changed_drones_are_rejected():
    other = dataclasses.replace(SUITE.embodiment, arm=(0.04, 0.25))
    tampered = dataclasses.replace(SUITE, embodiment=other, splits={
        **SUITE.splits, IN_DIST: dataclasses.replace(SUITE.split(IN_DIST), drones=other)})
    with pytest.raises(RuntimeError, match="no longer matches"):
        tampered.load_drones(IN_DIST)


def test_make_train_and_test():
    train = quadnav.make(SUITE.id, num_envs=8, num_maps=4)
    assert isinstance(train.embodiment, emb.EmbodimentConfig) and train.task.cfg.body_scaling == "froude"
    assert train.obs_dim == 80 + 4  # rays + the known context
    test = quadnav.make(SUITE.id, num_envs=6, split="real_presets")
    assert torch.allclose(test.bodies.mass, SUITE.load_drones("real_presets").mass[:6])
    test.reset(map_ids=torch.arange(6))
    for _ in range(3):
        test.step(hover(test.obs, test))
    assert torch.allclose(test.bodies.mass, SUITE.load_drones("real_presets").mass[:6])  # pinned, never redrawn
    with pytest.raises(ValueError, match="test drones"):
        quadnav.make(SUITE.id, num_envs=101, split="in_dist")
    with pytest.raises(ValueError, match="no dynamics preset"):
        quadnav.make(SUITE.id, num_envs=2, split="in_dist", dynamics="crazyflie")


def test_protocol_reports_success_by_size():
    r = evaluate_suite(hover, SUITE, episodes=8, splits=["in_dist", "extrapolate_large"])
    assert r["embodiment"] and not r["privileged_body"] and r["partial"]
    for split in ("in_dist", "extrapolate_large"):
        bins = r["splits"][split]["by_size"]
        assert sum(b["n"] for b in bins.values()) == 8
    assert r["splits"]["extrapolate_large"]["by_size"]["r>=0.28"]["n"] == 8
    rp = evaluate_suite(hover, SUITE, episodes=6, splits=["real_presets"])["splits"]["real_presets"]["by_preset"]
    assert {k: v["n"] for k, v in rp.items()} == {"crazyflie": 2, "fpv5": 2, "hummingbird": 2}
    with pytest.raises(ValueError, match="privileged_body"):
        evaluate_suite(hover, SUITE, episodes=2, splits=["in_dist"], privileged_body=True)
    seen = {}
    evaluate_suite(lambda obs, env: seen.setdefault("dim", obs.shape[1]) and hover(obs, env), SUITE, episodes=2,
                   splits=["in_dist"], track="privileged", privileged_body=True)
    assert seen["dim"] == 80 + 4 + 9  # the hidden parameters too


def test_suite_validation():
    f = quadnav.ForestConfig(density=0.0, max_obstacles=1)
    with pytest.raises(ValueError, match="test drones in every split"):
        Suite("Bad", "custom", train_forest=f, splits={IN_DIST: Split(f, seed=1)}, embodiment=emb.EmbodimentConfig())
    with pytest.raises(ValueError, match="no embodiment"):
        Suite("Bad", "custom", train_forest=f, splits={IN_DIST: Split(f, seed=1, drones=emb.EmbodimentConfig())})
    custom = Suite("TinyEmb", "custom", train_forest=f, embodiment=emb.EmbodimentConfig(),
                   splits={IN_DIST: Split(f, seed=7, drones=("crazyflie",))})
    assert torch.allclose(custom.load_drones(IN_DIST, num=3).mass, torch.tensor(CRAZYFLIE.mass))  # generated, not shipped


def test_plain_suites_have_no_drones():
    forest = get_suite("Forest")
    assert forest.embodiment is None and forest.load_drones(IN_DIST) is None
    assert quadnav.make(forest.id, num_envs=2, split="in_dist").bodies is None


def test_policy_rate_override_is_recorded_and_flagged():
    from quadnav.eval.aggregate import aggregate

    env = quadnav.make(SUITE.id, num_envs=3, split="in_dist", policy_rate="fixed")
    assert env.task.cfg.policy_rate == "fixed" and torch.allclose(env.control_dt, torch.full((3,), 0.05))
    own = evaluate_suite(hover, SUITE, episodes=2, splits=["in_dist"], seed=0, algorithm="hover")
    ablation = evaluate_suite(hover, SUITE, episodes=2, splits=["in_dist"], seed=0, algorithm="hover",
                              policy_rate="fixed")
    assert own["policy_rate"] == "scaled" and own["suite_policy_rate"]
    assert ablation["policy_rate"] == "fixed" and not ablation["suite_policy_rate"]
    with pytest.warns(UserWarning):
        rows = aggregate([own, ablation])
    assert len(rows) == 2 and {r["dynamics"] for r in rows} == {"default", "default, fixed rate"}
