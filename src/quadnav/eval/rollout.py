"""
Run one episode per environment (each pinned to a map) and record full
trajectories. Used for evaluation, demos and replay logs.
"""

import math

import numpy as np
import torch

from quadnav.core import geometry as geo


def _metric_map(env, mid, s):
    """The map an env with body scale s actually flew, in metres: the canonical map with lengths
    times s and its motion slowed by sqrt(s) (see quadnav.core.task). s = 1 returns it unchanged."""
    obs = env.maps.obstacles[mid].cpu().numpy().copy()
    motion = env.maps.motion_of(mid)
    out = {"obstacles": obs, "start": env.maps.starts[mid].cpu().numpy() * s, "goal": env.maps.goals[mid].cpu().numpy() * s,
           "z_range": np.array(env.maps.z_range) * s, "xy_bounds": np.array(env.maps.xy_bounds) * s, **motion}
    if s != 1.0:
        obs[:, geo.I_CENTER] *= s
        obs[:, geo.I_HALF] *= s
        obs[:, geo.I_BRAD] *= s
        if motion:
            out["motion_amp"] = motion["motion_amp"] * s
            out["motion_freq"] = motion["motion_freq"] / math.sqrt(s)
            out["motion_omega"] = motion["motion_omega"] / math.sqrt(s)
            out["motion_phase"] = motion["motion_phase"]
    return out


@torch.no_grad()
def run_episodes(env, policy, map_ids):
    """
    env:     VecQuadEnv with env.n == len(map_ids)
    policy:  callable(obs, env) -> action tensor [N, 4]
    returns: list of per-episode dicts of numpy arrays
    """
    map_ids = torch.as_tensor(map_ids, device=env.device).long()
    assert map_ids.numel() == env.n, "one env per map"
    obs = env.reset(map_ids=map_ids)
    n = env.n
    scale = getattr(env, "body_scale", None)
    scale = None if scale is None else scale.clone().cpu().numpy()  # the drones of these episodes
    limit = int(env.step_limit.max()) if hasattr(env, "step_limit") else env.max_steps
    dts = env.control_dt.cpu().numpy() if hasattr(env, "control_dt") else np.full(n, env.dt)  # per-drone policy rate

    states = [env.state.clone()]
    actions, rewards, clearances = [], [], []
    finished_at = torch.full((n,), -1, dtype=torch.long, device=env.device)
    outcome = {k: torch.zeros(n, dtype=torch.bool, device=env.device) for k in ("success", "collision", "oob", "timeout")}

    for t in range(limit):
        out = env.step(policy(obs, env))
        obs = out["obs"]
        states.append(out["next_state"])
        actions.append(out["action"])
        rewards.append(out["reward"])
        clearances.append(out["info"]["clearance"])

        done = out["terminated"] | out["truncated"]
        newly = done & (finished_at < 0)
        finished_at[newly] = t
        for k in ("success", "collision", "oob"):
            outcome[k][newly] = out["info"][k][newly]
        outcome["timeout"][newly] = out["truncated"][newly]
        if (finished_at >= 0).all():
            break

    states = torch.stack(states, 1).cpu().numpy()  # [N, T+1, 15]
    actions = torch.stack(actions, 1).cpu().numpy()
    rewards = torch.stack(rewards, 1).cpu().numpy()
    clearances = torch.stack(clearances, 1).cpu().numpy()
    finished_at = finished_at.cpu().numpy()

    episodes = []
    for i in range(n):
        length = int(finished_at[i]) + 1 if finished_at[i] >= 0 else actions.shape[1]
        mid = int(map_ids[i])
        flags = {k: bool(v[i]) for k, v in outcome.items()}
        s = 1.0 if scale is None else float(scale[i])
        episodes.append(
            {
                "map_id": mid,
                **_metric_map(env, mid, s),  # body scaling: the scaled map this drone flew, in metres
                "body_scale": s,
                "dt": float(dts[i]),
                "states": states[i, : length + 1],
                "actions": actions[i, :length],
                "rewards": rewards[i, :length],
                "clearance": clearances[i, :length],
                **flags,
            }
        )
    return episodes


def summarize(episodes):
    def mean(key):
        return float(np.mean([e[key] for e in episodes]))

    lengths = np.array([len(e["actions"]) for e in episodes])
    path = np.array([np.linalg.norm(np.diff(e["states"][:, :3], axis=0), axis=1).sum() for e in episodes])
    straight = np.array([np.linalg.norm(e["goal"] - e["states"][0, :3]) for e in episodes])
    succ = np.array([e["success"] for e in episodes])
    return {
        "episodes": len(episodes),
        "success_rate": mean("success"),
        "collision_rate": mean("collision"),
        "oob_rate": mean("oob"),
        "timeout_rate": mean("timeout"),
        "return": float(np.mean([e["rewards"].sum() for e in episodes])),
        "min_clearance": float(np.mean([e["clearance"].min() for e in episodes])),
        "path_length": float(np.mean(path)),
        "time_to_goal": float(np.mean((lengths * np.array([e["dt"] for e in episodes]))[succ])) if succ.any()
        else float("nan"),
        # Flown path length over the straight start-goal distance, successful episodes only (1 = straight line).
        "path_ratio": float(np.mean(path[succ] / np.maximum(straight[succ], 1e-6))) if succ.any() else float("nan"),
        "control_effort": float(np.mean([(e["actions"][:, 1:] ** 2).sum(-1).mean() for e in episodes])),
    }


def best_episode(episodes):
    """The successful episode with the highest return, else the highest-return episode."""
    return max(episodes, key=lambda e: (bool(e["success"]), float(e["rewards"].sum())))


def save_episode(path, episode, **extra):
    np.savez_compressed(path, **episode, **extra)


def load_episode(path):
    f = np.load(path, allow_pickle=False)
    return {k: f[k] for k in f.files}
