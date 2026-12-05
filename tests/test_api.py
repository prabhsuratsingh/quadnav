"""The public API: quadnav.make, the registry, the gymnasium adapters, and the baselines/package boundary."""

import pathlib
import re

import numpy as np
import pytest
import torch

import quadnav
from quadnav.eval import run_episodes, summarize

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_registry():
    ids = quadnav.list_envs()
    assert {f"QuadNav-{n}-v1" for n in ("Open", "Forest", "Mixed", "ShapeOOD", "DensityOOD", "Dynamic")} <= set(ids)
    s = quadnav.spec("QuadNav-ShapeOOD-v1")
    assert s.test_splits[0] == "in_dist" and "spheres" in s.test_splits
    assert quadnav.spec("ShapeOOD") is s  # bare name = latest version
    with pytest.raises(ValueError, match="unknown env id"):
        quadnav.make("QuadNav-Nope-v1")
    with pytest.raises(ValueError, match="already registered"):
        quadnav.register(s)


def test_make_train_env():
    env = quadnav.make("QuadNav-Forest-v1", num_envs=4, num_maps=3, seed=5)
    assert isinstance(env, quadnav.VecQuadEnv) and env.n == 4 and len(env.maps) == 3
    assert env.episode_schedule and env.spec.id == "QuadNav-Forest-v1" and env.split == "train"
    obs = env.reset()
    assert obs.shape == (4, env.obs_dim) and env.action_dim == quadnav.ACTION_DIM
    out = env.step(torch.zeros(4, 4))
    assert out["reward"].shape == (4,) and out["obs"].shape == obs.shape


def test_make_train_and_test_maps():
    """Train maps come from the run seed; test splits are the shipped, frozen maps."""
    s = quadnav.spec("QuadNav-Forest-v1")
    train = quadnav.make("QuadNav-Forest-v1", num_envs=2, num_maps=2, seed=3)
    assert torch.equal(train.maps.obstacles, quadnav.MapBank.generate(s.train_forest, 2, seed=3).obstacles)
    ev = quadnav.make("QuadNav-Forest-v1", num_envs=2, split="dense")
    assert len(ev.maps) == 100 and torch.equal(ev.maps.obstacles, s.load_split("dense").obstacles)
    assert ev.start_pos_noise == 0.0 and ev.start_yaw_noise == 0.0 and not ev.episode_schedule
    dyn = quadnav.make("QuadNav-Dynamic-v1", num_envs=2, split="fast")
    assert dyn.maps.dynamic and dyn.task.cfg.range_rate_obs and dyn.obs_dim == 16 + 2 * 64


def test_make_eval_split_runs_episodes():
    env = quadnav.make("QuadNav-Open-v1", num_envs=3, split="in_dist", max_steps=20)
    eps = run_episodes(env, lambda obs, e: torch.zeros(e.n, 4), torch.arange(3))
    assert summarize(eps)["episodes"] == 3
    with pytest.raises(ValueError, match="no test split"):
        quadnav.make("QuadNav-Open-v1", split="cylinders")


def test_make_caches_maps(tmp_path):
    a = quadnav.make("QuadNav-Mixed-v1", num_envs=1, num_maps=2, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("maps_*.npz"))) == 1
    b = quadnav.make("QuadNav-Mixed-v1", num_envs=1, num_maps=2, cache_dir=tmp_path)
    assert torch.equal(a.maps.obstacles, b.maps.obstacles)


def test_gymnasium_vector_env():
    gym = pytest.importorskip("gymnasium")
    from quadnav.wrappers import make_vec

    envs = make_vec("QuadNav-Forest-v1", num_envs=4, num_maps=2, max_steps=10)
    assert isinstance(envs, gym.vector.VectorEnv)
    obs, info = envs.reset(seed=0)
    assert obs.shape == (4, envs.single_observation_space.shape[0]) and obs.dtype == np.float32
    assert envs.single_action_space.shape == (4,)
    saw_final = False
    for _ in range(12):
        obs, rew, term, trunc, info = envs.step(envs.action_space.sample())
        assert obs.shape == (4, envs.single_observation_space.shape[0]) and rew.shape == (4,)
        assert info["_clearance"].all()
        if (term | trunc).any():
            saw_final = True
            done = term | trunc
            assert np.array_equal(info["_final_obs"], done)
            assert all(info["final_obs"][i].shape == obs.shape[1:] for i in np.flatnonzero(done))
            assert np.array_equal(info["final_info"]["_return"], done)
    assert saw_final  # every env times out at step 10 at the latest

    # Reseeding restarts the episode schedule: same seed, same first observation.
    a, _ = envs.reset(seed=7)
    b, _ = envs.reset(seed=7)
    np.testing.assert_array_equal(a, b)


def test_gymnasium_vector_env_torch_mode():
    pytest.importorskip("gymnasium")
    from quadnav.wrappers import make_vec

    envs = make_vec("QuadNav-Open-v1", num_envs=2, num_maps=1, numpy=False)
    obs, _ = envs.reset()
    assert isinstance(obs, torch.Tensor)
    obs, rew, *_ = envs.step(torch.zeros(2, 4))
    assert isinstance(rew, torch.Tensor)


def test_gymnasium_single_env():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    from quadnav.wrappers import make_env

    env = make_env("QuadNav-Forest-v1", num_maps=2, max_steps=15)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=1, options={"map_id": 1})
    assert env.env.map_id.item() == 1
    for _ in range(15):
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        assert obs.shape == env.observation_space.shape and isinstance(rew, float)
        if term or trunc:
            assert "episode" in info and info["episode"]["map_id"] == 1
            break
    else:
        raise AssertionError("episode should end within max_steps")


def test_baselines_use_only_public_api():
    """baselines/ and scripts/ must not reach into quadnav.core (see docs/PLAN.md, Phase 1)."""
    pattern = re.compile(r"^\s*(from|import)\s+quadnav\.core\b", re.M)
    offenders = [str(p.relative_to(ROOT)) for d in ("baselines", "scripts") for p in (ROOT / d).rglob("*.py")
                 if pattern.search(p.read_text(encoding="utf-8"))]
    assert not offenders, offenders
