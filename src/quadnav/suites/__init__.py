"""
Task suites: which obstacle distribution to train on and which to test on.

Phase 1 exposes the research stages as they are. Phase 2 of docs/PLAN.md
freezes them into versioned suites with shipped evaluation maps.
"""

from quadnav.suites.stages import ALL_SHAPES, STAGES

__all__ = ["ALL_SHAPES", "STAGES"]
