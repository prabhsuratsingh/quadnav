"""
Final benchmark evaluation of a trained baseline on a QuadNav suite (docs/PROTOCOL.md).

Tracks of the reference agents: SAC, DreamerV3 and TD-MPC2 act from observations only
(standard track). MBPO's hybrid model rollouts call the exact task functions and query the
maps, so MBPO results belong to the privileged track.
"""

import os

import quadnav
from quadnav.eval import PROTOCOL, evaluate_suite, save_result

TRACKS = {"sac": "standard", "mbpo": "privileged", "dreamerv3": "standard", "tdmpc2": "standard", "ppo": "standard"}


def track_for(algo, obs_mode=None):
    """An agent that observes the privileged state+map is on the privileged track, whatever the algorithm."""
    return "privileged" if obs_mode == "state+map" else TRACKS[algo]


def budget_for(env_steps):
    """The smallest protocol budget the run fits in, or None if it exceeds all of them."""
    fitting = [(b, n) for b, n in PROTOCOL.budgets.items() if env_steps <= n]
    return min(fitting, key=lambda x: x[1])[0] if fitting else None


def run_protocol(args, policy, algo, run_dir, device, env_steps, reset=None, filename="protocol.json"):
    """With --suite, run the full protocol and write <run_dir>/<filename>. Returns the result or None."""
    if not getattr(args, "suite", None):
        return None
    suite = quadnav.spec(args.suite)
    obs_mode = getattr(args, "obs_mode", None)
    result = evaluate_suite(policy, suite, device, episodes=getattr(args, "protocol_episodes", None),
                            track=track_for(algo, obs_mode), budget=budget_for(env_steps), env_steps=env_steps, seed=args.seed,
                            algorithm=algo, reset=reset, dynamics=getattr(args, "dynamics", None),
                            obs_mode=obs_mode, policy_rate=getattr(args, "policy_rate", None))
    path = save_result(result, os.path.join(run_dir, filename))
    splits = " ".join(f"{k}={v['success_rate']:.2f}" for k, v in result["splits"].items())
    print(f"protocol {suite.id} [{result['track']}, {result['budget']}, {result['dynamics']} dynamics, {result['obs_mode']}]: score={result['score']:.3f} {splits} -> {path}")
    return result


class Milestones:
    """
    The full protocol at chosen env-step counts during training (--protocol-at), each written to
    <run_dir>/protocol_<steps>.json: one run then gives the whole learning curve under the
    protocol, which is what choosing a sample budget needs. The final protocol.json is separate.
    """

    def __init__(self, args, algo, run_dir, device):
        self.args, self.algo, self.run_dir, self.device = args, algo, run_dir, device
        self.todo = sorted(getattr(args, "protocol_at", None) or [])

    def __call__(self, steps, policy, reset=None):
        """Call after every env step with the env steps so far; runs the protocol at each passed milestone."""
        while self.todo and steps >= self.todo[0]:
            m = self.todo.pop(0)
            name = f"protocol_{m}.json"
            if os.path.exists(os.path.join(self.run_dir, name)):
                continue
            # recorded at `steps`, the steps really taken (>= m, by less than one vector step)
            run_protocol(self.args, policy, self.algo, self.run_dir, self.device, steps, reset=reset, filename=name)


def add_milestone_args(p):
    p.add_argument("--protocol-at", type=int, nargs="*", default=None,
                   help="also run the full protocol at these env steps (protocol_<steps>.json), e.g. for a learning curve")
