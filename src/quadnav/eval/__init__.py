"""
Evaluation: run pinned-map episodes, record trajectories, summarize metrics, run the
benchmark protocol on a suite, and aggregate results over seeds.
"""

from quadnav.eval.aggregate import aggregate, iqm, markdown_table, stratified_bootstrap_ci
from quadnav.eval.protocol import PROTOCOL, TRACKS, Protocol, evaluate_suite, load_result, save_result
from quadnav.eval.rollout import best_episode, load_episode, run_episodes, save_episode, summarize

__all__ = [
    "best_episode", "load_episode", "run_episodes", "save_episode", "summarize",
    "PROTOCOL", "TRACKS", "Protocol", "evaluate_suite", "load_result", "save_result",
    "aggregate", "iqm", "markdown_table", "stratified_bootstrap_ci",
]
