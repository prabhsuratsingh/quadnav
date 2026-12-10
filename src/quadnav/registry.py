"""
Environment ids and `quadnav.make`.

Every registered id is a suite (quadnav.suites): "QuadNav-<Suite>-<version>", for example
"QuadNav-ShapeOOD-v1". `make(id, split="train")` generates train maps from the run seed;
`make(id, split=<test split>)` loads the split's frozen, checksum-verified maps.
"""

from dataclasses import replace

import torch

from quadnav.core.dynamics import get_dynamics
from quadnav.core.forest import load_maps
from quadnav.core.quad_env import VecQuadEnv
from quadnav.eval.protocol import PROTOCOL
from quadnav.suites import LATEST, Suite, v1

_REGISTRY: dict[str, Suite] = {}


def register(suite: Suite, override=False):
    """Register a suite under suite.id. Custom suites without shipped data generate their test maps."""
    if suite.id in _REGISTRY and not override:
        raise ValueError(f"{suite.id} is already registered")
    _REGISTRY[suite.id] = suite
    return suite


def spec(env_id) -> Suite:
    """The Suite behind an env id. A bare suite name ("Forest") means its latest version."""
    if env_id not in _REGISTRY and f"QuadNav-{env_id}-{LATEST}" in _REGISTRY:
        env_id = f"QuadNav-{env_id}-{LATEST}"
    if env_id not in _REGISTRY:
        raise ValueError(f"unknown env id {env_id!r}; registered: {list(_REGISTRY)}")
    return _REGISTRY[env_id]


def list_envs():
    return list(_REGISTRY)


def _device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def make(env_id, num_envs=1, device="cpu", *, split="train", num_maps=None, seed=0, cache_dir=None, dynamics=None,
         obs_mode=None, policy_rate=None, **env_kwargs):
    """
    Build the native batched torch env (VecQuadEnv) for a registered id.

    split:      "train", or one of the suite's test splits (suite.test_splits).
    num_maps:   train maps to generate (default: the protocol's 1000). Ignored for test
                splits, which always hold their shipped maps.
    seed:       env seed; also the train maps' seed.
    cache_dir:  save generated train maps there and reuse them on later calls.
    dynamics:   a preset name ("crazyflie", "fpv5-realistic", ... see quadnav.DYNAMICS_PRESETS), a
                Dynamics or a QuadParams. Default: the suite's (the v1 suites: the default dynamics).
    obs_mode:   "rays" (default), "depth" or "state+map" (privileged); see quadnav.core.task.
    policy_rate: body-scaled suites: "scaled" or "fixed" instead of the suite's (an ablation).
    env_kwargs: VecQuadEnv overrides (max_steps, start_pos_noise, episode_schedule, task_cfg, ...).

    Cross-embodiment suites (suite.embodiment): train envs draw a new drone per episode from
    the suite's distribution; test envs fly the split's shipped drones, drone i in env i
    (pinned to map i by evaluation). They take no other dynamics.

    Train envs use the reproducible episode schedule (episode_schedule=True) and start at a
    yaw within the suite's train_start_yaw (v1: +-30 deg) of the goal direction. Test envs
    start every episode exactly at the map's start, facing the goal, as the protocol requires. Pin one map
    per env with env.reset(map_ids=...), or use quadnav.eval.run_episodes / evaluate_suite.
    """
    suite = spec(env_id)
    device = _device(device)
    dyn = suite.dynamics if dynamics is None else get_dynamics(dynamics)
    task_cfg = suite.task if obs_mode is None else replace(suite.task, obs_mode=obs_mode)
    if policy_rate is not None:
        task_cfg = replace(task_cfg, policy_rate=policy_rate)
    kwargs = dict(task_cfg=task_cfg, max_steps=suite.max_steps, seed=seed, **dyn.env_kwargs())
    if suite.embodiment is not None:
        if dyn != suite.dynamics:
            raise ValueError(f"{suite.id} samples its own drones; it takes no dynamics preset")
        if split == "train":
            kwargs["embodiment"] = suite.embodiment
        else:
            bodies = suite.load_drones(split, device)
            if num_envs > len(bodies):
                raise ValueError(f"{suite.id}/{split} has {len(bodies)} test drones, one per map; got num_envs={num_envs}")
            kwargs["embodiment"] = bodies.index(slice(0, num_envs))
    if split == "train":
        maps = load_maps(suite.train_forest, num_maps or PROTOCOL.train_maps, seed, device, suite.train_motion,
                         cache_dir=cache_dir)
        kwargs.update(episode_schedule=True, start_yaw_noise=suite.train_start_yaw)
    else:
        maps = suite.load_split(split, device)
        kwargs.update(start_pos_noise=0.0, start_yaw_noise=0.0)
    kwargs.update(env_kwargs)
    env = VecQuadEnv(maps, num_envs, **kwargs)
    env.spec = suite
    env.split = split
    env.dynamics = dyn
    return env


for _suite in v1.SUITES:
    register(_suite)
del _suite

__all__ = ["list_envs", "make", "register", "spec"]
