"""
The QuadNav evaluation protocol (v1). docs/PROTOCOL.md is the human-readable version.

    from quadnav.eval import evaluate_suite
    result = evaluate_suite(policy, "ShapeOOD", device="cuda", track="standard",
                            budget="sample_efficiency", env_steps=100_000, seed=0, algorithm="my-agent")
    save_result(result, "results/my-agent/ShapeOOD_s0.json")

A policy is a callable policy(obs, env) -> actions [N, 4] in [-1, 1]. On the standard
track it may only use `obs`. On the privileged track it may also use the env's true state,
its maps and its task functions (env.state, env.maps, env.task), as the hybrid MBPO does,
and the privileged "state+map" observation.

Each test split runs one episode on each of its shipped maps (100), from the map's start
exactly (no position or yaw noise), for at most 300 steps. The per-split summary holds the
metrics of quadnav.eval.summarize. A run's suite score is its mean success rate over the
test splits; aggregate scores over at least 5 seeds with quadnav.eval.aggregate.
"""

import json
import math
import os
from dataclasses import asdict, dataclass, field

import torch

from quadnav.eval.rollout import run_episodes, summarize

TRACKS = ("standard", "privileged")
PRIVILEGED_OBS = ("state+map",)


@dataclass(frozen=True)
class Protocol:
    version: str = "v1"
    episodes_per_split: int = 100  # one per shipped map
    deterministic_starts: bool = True  # start exactly at the map's start, yaw 0
    max_steps: int = 300
    train_maps: int = 1000  # default number of generated train maps (map seed = run seed)
    budgets: dict = field(default_factory=lambda: {"sample_efficiency": 100_000, "asymptotic": 5_000_000})
    min_seeds: int = 5
    tracks: tuple = TRACKS
    # Decision 3: privileged-track results are listed next to the ranking for reference, not ranked,
    # until there is a privileged baseline that is a credible upper bound.
    ranked_tracks: tuple = ("standard",)
    metrics: tuple = ("success_rate", "collision_rate", "oob_rate", "timeout_rate", "time_to_goal",
                      "min_clearance", "path_ratio", "return")
    score_metric: str = "success_rate"
    # Cross-embodiment suites also report success per drone size (collision radius, metres; doubling bins).
    size_bins: tuple = (0.0, 0.07, 0.14, 0.28, float("inf"))
    bootstrap_reps: int = 2000
    confidence: float = 0.95


PROTOCOL = Protocol()


def _jsonable(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


@torch.no_grad()
def evaluate_suite(policy, suite, device="cpu", *, splits=None, episodes=None, track="standard", budget=None,
                   env_steps=None, seed=None, algorithm=None, version=None, reset=None, dynamics=None,
                   obs_mode=None, privileged_body=False, policy_rate=None):
    """
    Run the protocol for one trained agent on one suite. Returns a JSON-serializable result.

    suite:     a Suite or its name ("ShapeOOD"); version picks a suite version (default latest).
    splits:    test splits to run (default: all). A result with fewer splits is marked partial.
    episodes:  episodes per split (default: the protocol's 100). Fewer is for debugging only;
               such a result is marked partial and is not a valid benchmark result.
    track:     "standard" or "privileged" (see the module docstring).
    budget:    "sample_efficiency" (100k env steps), "asymptotic" (5M), or None. With env_steps,
               a run over its budget is rejected.
    reset:     optional callable(env), called before each split's episodes (to reset a
               recurrent policy's state for that split's batch of envs).
    dynamics:  evaluate under other dynamics than the suite's (a preset name, Dynamics or
               QuadParams). The result records it and is not a result on the suite itself.
    obs_mode:  the observation the policy takes: "rays" (the suite's default), "depth", or
               "state+map" (privileged track only). Recorded in the result.
    policy_rate: body-scaled suites: run the policy at a "fixed" or "scaled" rate instead of the
               suite's. Recorded; like other dynamics, such a result is not a result on the suite.
    privileged_body: cross-embodiment suites: also observe each drone's hidden parameters
               (privileged track only). Every result there reports success per drone size.
    """
    from quadnav.core.dynamics import dynamics_name, get_dynamics
    from quadnav.registry import make  # avoid an import cycle (registry -> suites -> protocol)
    from quadnav.suites import LATEST, Suite, get_suite

    if not isinstance(suite, Suite):
        suite = get_suite(suite, version or LATEST)
    if track not in TRACKS:
        raise ValueError(f"track must be one of {TRACKS}, got {track!r}")
    if budget is not None:
        if budget not in PROTOCOL.budgets:
            raise ValueError(f"budget must be one of {list(PROTOCOL.budgets)}, got {budget!r}")
        if env_steps is not None and env_steps > PROTOCOL.budgets[budget]:
            raise ValueError(f"{env_steps} env steps exceed the {budget} budget of {PROTOCOL.budgets[budget]}")
    obs_mode = obs_mode or suite.task.obs_mode
    if obs_mode in PRIVILEGED_OBS and track != "privileged":
        raise ValueError(f"the {obs_mode!r} observation is privileged; use track='privileged'")
    if privileged_body and (track != "privileged" or suite.embodiment is None):
        raise ValueError("privileged_body needs a cross-embodiment suite and track='privileged'")
    splits = list(splits or suite.test_splits)
    n = episodes or PROTOCOL.episodes_per_split
    dyn = suite.dynamics if dynamics is None else get_dynamics(dynamics)

    per_split = {}
    for name in splits:
        extra = {"privileged_body": True} if privileged_body else {}
        env = make(suite.id, num_envs=n, device=device, split=name, dynamics=dyn, obs_mode=obs_mode,
                   policy_rate=policy_rate, **extra)
        if reset is not None:
            reset(env)
        eps = run_episodes(env, policy, torch.arange(n))
        per_split[name] = summarize(eps)
        if env.bodies is not None:
            per_split[name]["by_size"] = success_by_size(env.bodies.radius.cpu(), eps)
            presets = suite.split(name).drones
            if isinstance(presets, tuple):  # named real drones, assigned to the maps in turn
                per_split[name]["by_preset"] = {
                    p: {"n": len(eps[i::len(presets)]),
                        "success_rate": sum(bool(e["success"]) for e in eps[i::len(presets)]) / max(len(eps[i::len(presets)]), 1)}
                    for i, p in enumerate(presets)}

    successes = {k: v[PROTOCOL.score_metric] for k, v in per_split.items()}
    ood = [successes[s] for s in suite.ood_splits if s in successes]
    in_dist = successes.get("in_dist")
    from quadnav import __version__

    result = {
        "protocol": PROTOCOL.version,
        "quadnav_version": __version__,
        "suite": suite.name,
        "suite_version": suite.version,
        "env_id": suite.id,
        "algorithm": algorithm,
        "seed": seed,
        "track": track,
        "budget": budget,
        "env_steps": env_steps,
        "episodes_per_split": n,
        "dynamics": dynamics_name(dyn),
        "suite_dynamics": dyn == suite.dynamics,
        "obs_mode": obs_mode,
        "embodiment": suite.embodiment is not None,
        "policy_rate": policy_rate or suite.task.policy_rate,
        "suite_policy_rate": (policy_rate or suite.task.policy_rate) == suite.task.policy_rate,
        "privileged_body": privileged_body,
        "partial": n != PROTOCOL.episodes_per_split or set(splits) != set(suite.test_splits),
        "score": sum(successes.values()) / len(successes),
        "in_dist_success": in_dist,
        "ood_success": sum(ood) / len(ood) if ood else None,
        "generalization_gap": (in_dist - sum(ood) / len(ood)) if ood and in_dist is not None else None,
        "splits": per_split,
    }
    return _jsonable(result)


def success_by_size(radius, episodes, bins=None):
    """{"r 0.07-0.14": {"n": ..., "success_rate": ...}, ...} over the protocol's drone-size bins."""
    bins = bins or PROTOCOL.size_bins
    ok = torch.tensor([bool(e["success"]) for e in episodes])
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (radius >= lo) & (radius < hi)
        label = f"r<{hi:g}" if lo == 0 else (f"r>={lo:g}" if math.isinf(hi) else f"r {lo:g}-{hi:g}")
        out[label] = {"n": int(m.sum()), "success_rate": float(ok[m].float().mean()) if m.any() else None}
    return out


def save_result(result, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return path


def load_result(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def protocol_dict():
    return asdict(PROTOCOL)
