"""
Task suites: named train distributions with frozen test splits.

    from quadnav.suites import get_suite
    suite = get_suite("ShapeOOD")             # latest version, or get_suite("ShapeOOD", "v1")
    bank = suite.load_split("spheres")         # shipped, checksum-verified maps

The v1 suites are defined in quadnav/suites/v1.py and their test maps ship in
quadnav/suites/data/v1/. The research stages of the original code (STAGES) remain for
the baselines' --stage option.
"""

from quadnav.suites import v1
from quadnav.suites.base import IN_DIST, Split, Suite, arrays_sha256, file_sha256, manifest, shipped_versions
from quadnav.suites.stages import ALL_SHAPES, STAGES

LATEST = "v1"
_SUITES = {(s.name, s.version): s for s in v1.SUITES}


def get_suite(name, version=LATEST) -> Suite:
    key = (name, version)
    if key not in _SUITES:
        raise ValueError(f"unknown suite {name!r} version {version!r}; have {sorted(_SUITES)}")
    return _SUITES[key]


def list_suites(version=LATEST):
    return [name for (name, v) in _SUITES if v == version]


__all__ = ["ALL_SHAPES", "IN_DIST", "LATEST", "STAGES", "Split", "Suite", "get_suite", "list_suites",
           "manifest", "shipped_versions", "arrays_sha256", "file_sha256"]
