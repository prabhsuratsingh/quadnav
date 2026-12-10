"""
Final benchmark evaluation of a trained baseline on a QuadNav suite (docs/PROTOCOL.md).

Tracks of the reference agents: SAC, DreamerV3 and TD-MPC2 act from observations only
(standard track). MBPO's hybrid model rollouts call the exact task functions and query the
maps, so MBPO results belong to the privileged track.
"""

import os

import quadnav
from quadnav.eval import PROTOCOL, evaluate_suite, save_result

TRACKS = {"sac": "standard", "mbpo": "privileged", "dreamerv3": "standard", "tdmpc2": "standard"}


def track_for(algo, obs_mode=None):
    """An agent that observes the privileged state+map is on the privileged track, whatever the algorithm."""
    return "privileged" if obs_mode == "state+map" else TRACKS[algo]


def budget_for(env_steps):
    """The smallest protocol budget the run fits in, or None if it exceeds all of them."""
    fitting = [(b, n) for b, n in PROTOCOL.budgets.items() if env_steps <= n]
    return min(fitting, key=lambda x: x[1])[0] if fitting else None


def run_protocol(args, policy, algo, run_dir, device, env_steps, reset=None):
    """With --suite, run the full protocol and write <run_dir>/protocol.json. Returns the result or None."""
    if not getattr(args, "suite", None):
        return None
    suite = quadnav.spec(args.suite)
    obs_mode = getattr(args, "obs_mode", None)
    result = evaluate_suite(policy, suite, device, episodes=getattr(args, "protocol_episodes", None),
                            track=track_for(algo, obs_mode), budget=budget_for(env_steps), env_steps=env_steps, seed=args.seed,
                            algorithm=algo, reset=reset, dynamics=getattr(args, "dynamics", None),
                            obs_mode=obs_mode, policy_rate=getattr(args, "policy_rate", None))
    path = save_result(result, os.path.join(run_dir, "protocol.json"))
    splits = " ".join(f"{k}={v['success_rate']:.2f}" for k, v in result["splits"].items())
    print(f"protocol {suite.id} [{result['track']}, {result['budget']}, {result['dynamics']} dynamics, {result['obs_mode']}]: score={result['score']:.3f} {splits} -> {path}")
    return result
