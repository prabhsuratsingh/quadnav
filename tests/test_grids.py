"""The run grids for scripts/grid.py: well-formed, unique, and accepted by their trainers."""

from pathlib import Path

import pytest

from scripts.grid import estimate_hours
from scripts.grids import GRIDS


@pytest.mark.parametrize("name", list(GRIDS))
def test_grid_is_well_formed(name):
    g = GRIDS[name]
    runs = list(g.runs())
    kinds = {k.name: k for k in g.kinds}
    assert runs and len({r.dir for r in runs}) == len(runs)
    assert all(r.kind in kinds and r.dir.parent == Path(g.out) for r in runs)
    for r in runs:
        if "--protocol-at" in r.args:
            ms = [int(a) for a in r.args[r.args.index("--protocol-at") + 1:] if a.isdigit()]
            assert ms and all(m < r.steps for m in ms)


@pytest.mark.parametrize("name", list(GRIDS))
def test_trainers_accept_the_arguments(name):
    """Every run's and test run's arguments parse in its trainer, so a typo cannot cost a rented machine."""
    import importlib

    g = GRIDS[name]
    for k in g.kinds:
        parse = importlib.import_module(k.module).parse_args
        parse(["--run-dir", "x", *k.bench_args(0)])
        for r in g.runs():
            if r.kind == k.name:
                parse(["--run-dir", "x", *r.args])


def test_budget_grid_covers_both_algorithms_and_suites():
    runs = list(GRIDS["budget"].runs())
    assert {(r.suite, r.kind) for r in runs} == {(s, k) for s in ("Forest", "CrossEmbodiment") for k in ("sac", "ppo")}


def test_estimate_packs_longest_first():
    class R:
        def __init__(self, steps):
            self.steps, self.extra_seconds = steps, 0.0
    # two slots at 1 step/s per slot (speed 2 in total): 3 + 1 | 2 + 2 -> 4 s, times 1.15
    assert estimate_hours([R(1), R(2), R(2), R(3)], 2, 2.0) * 3600 == pytest.approx(4 * 1.15)
