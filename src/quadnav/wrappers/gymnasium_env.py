"""
Gymnasium adapters for the native torch env.

QuadNavVectorEnv   gymnasium.vector.VectorEnv over all envs of a VecQuadEnv (CleanRL, TorchRL, ...).
QuadNavEnv         gymnasium.Env over a single env (Stable-Baselines3, or anything that wants one env).

Both return numpy arrays by default. QuadNavVectorEnv(numpy=False) keeps torch tensors
on the env's device, for GPU pipelines that should not copy to the host.

Autoreset follows gymnasium's SAME_STEP mode, which is what VecQuadEnv does natively:
when an env finishes, `step` returns the first observation of its next episode, and
the terminal observation is in info["final_obs"] (with mask info["_final_obs"]).
info["final_info"] holds the finished episodes' statistics (return, length, success,
collision, oob, timeout, min_clearance, map_id).
"""

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from quadnav.core.quad_env import VecQuadEnv
from quadnav.registry import make

STEP_INFO_KEYS = ("success", "collision", "oob", "clearance", "goal_dist")
EPISODE_KEYS = ("return", "length", "success", "collision", "oob", "timeout", "min_clearance", "map_id")


def _spaces(env: VecQuadEnv):
    obs = gym.spaces.Box(-np.inf, np.inf, (env.obs_dim,), np.float32)
    act = gym.spaces.Box(-1.0, 1.0, (env.action_dim,), np.float32)
    return obs, act


def _reseed(env: VecQuadEnv, seed):
    """Restart the env's random streams (start noise and, with episode_schedule, the episode sequence)."""
    env.seed = int(seed)
    env.rng.manual_seed(int(seed))
    env.episode_count.zero_()


def _to_numpy(x):
    return x.detach().cpu().numpy()


class QuadNavVectorEnv(VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP, "render_modes": []}

    def __init__(self, env: VecQuadEnv, numpy=True):
        self.env = env
        self.numpy = numpy
        self.num_envs = env.n
        self.single_observation_space, self.single_action_space = _spaces(env)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.spec = None
        self.quadnav_spec = getattr(env, "spec", None)
        self.render_mode = None
        self.closed = False

    def _out(self, x):
        return _to_numpy(x) if self.numpy else x

    def reset(self, *, seed=None, options=None):
        """options: {"map_ids": [num_envs] ints} pins each env to a map for all its episodes."""
        if seed is not None:
            _reseed(self.env, seed)
        map_ids = (options or {}).get("map_ids")
        obs = self.env.reset(map_ids=map_ids)
        return self._out(obs), {}

    def step(self, actions):
        out = self.env.step(torch.as_tensor(np.asarray(actions) if self.numpy else actions))
        n = self.num_envs
        infos = {}
        for k in STEP_INFO_KEYS:
            infos[k] = self._out(out["info"][k])
            infos[f"_{k}"] = np.ones(n, dtype=bool)
        done = out["terminated"] | out["truncated"]
        if out["episode"] is not None:
            idx = _to_numpy(done.nonzero(as_tuple=True)[0])
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            final_obs = np.full(n, None, dtype=object)
            terminal = out["next_obs"][done]
            for j, i in enumerate(idx):
                final_obs[i] = self._out(terminal[j])
            final_info = {}
            for k in EPISODE_KEYS:
                v = _to_numpy(out["episode"][k])
                full = np.zeros(n, dtype=v.dtype)
                full[idx] = v
                final_info[k], final_info[f"_{k}"] = full, mask.copy()
            infos.update(final_obs=final_obs, _final_obs=mask, final_info=final_info, _final_info=mask.copy())
        return (self._out(out["obs"]), self._out(out["reward"]), self._out(out["terminated"]),
                self._out(out["truncated"]), infos)

    def close_extras(self, **kwargs):
        pass


class QuadNavEnv(gym.Env):
    """
    One drone. Wraps a VecQuadEnv with num_envs=1. When an episode ends, `step` returns
    its terminal observation and info["episode"] (the episode statistics); call reset()
    to start the next one.
    """

    metadata = {"render_modes": []}

    def __init__(self, env: VecQuadEnv):
        if env.n != 1:
            raise ValueError(f"QuadNavEnv needs a VecQuadEnv with num_envs=1, got {env.n}")
        self.env = env
        self.observation_space, self.action_space = _spaces(env)
        self.quadnav_spec = getattr(env, "spec", None)

    def reset(self, *, seed=None, options=None):
        """options: {"map_id": int} pins the env to that map for all its episodes."""
        super().reset(seed=seed)
        if seed is not None:
            _reseed(self.env, seed)
        map_id = (options or {}).get("map_id")
        obs = self.env.reset(map_ids=None if map_id is None else [map_id])
        return _to_numpy(obs[0]), {}

    def step(self, action):
        a = torch.as_tensor(np.asarray(action, dtype=np.float32)).reshape(1, -1)
        out = self.env.step(a)
        info = {k: _to_numpy(out["info"][k][0]).item() for k in STEP_INFO_KEYS}
        if out["episode"] is not None:
            info["episode"] = {k: _to_numpy(v[0]).item() for k, v in out["episode"].items()}
        return (_to_numpy(out["next_obs"][0]), float(out["reward"][0]), bool(out["terminated"][0]),
                bool(out["truncated"][0]), info)


def make_vec(env_id, num_envs, device="cpu", numpy=True, **make_kwargs):
    """quadnav.make(...) wrapped as a gymnasium VectorEnv."""
    return QuadNavVectorEnv(make(env_id, num_envs=num_envs, device=device, **make_kwargs), numpy=numpy)


def make_env(env_id, device="cpu", **make_kwargs):
    """quadnav.make(..., num_envs=1) wrapped as a single gymnasium Env."""
    return QuadNavEnv(make(env_id, num_envs=1, device=device, **make_kwargs))
