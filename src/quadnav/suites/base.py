"""
Suites: a named train distribution plus named test splits whose maps ship as data files.

A test split's maps are generated once from the split's own fixed seed, saved to
quadnav/suites/data/<version>/<Suite>/<split>.npz, and listed in that version's
manifest.json with a SHA-256 checksum of the file and a hash of the split's configuration.
Loading checks both, so a corrupted file or a suite definition that changed without new
data fails loudly instead of silently changing the test set.

Train maps are not shipped: they are generated from the run's seed (see quadnav.make).
"""

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

from quadnav.core.dynamics import Dynamics
from quadnav.core.forest import ForestConfig, MapBank
from quadnav.core.motion import MotionConfig
from quadnav.core.task import TaskConfig

DATA_DIR = Path(__file__).parent / "data"
IN_DIST = "in_dist"


@dataclass(frozen=True)
class Split:
    """One test split: an obstacle distribution and the fixed seed its maps are generated from."""

    forest: ForestConfig
    motion: MotionConfig = field(default_factory=MotionConfig)
    seed: int = 0
    description: str = ""

    def config_hash(self):
        """Hash of everything that determines the maps (not the description)."""
        desc = json.dumps({"forest": dataclasses.asdict(self.forest), "motion": dataclasses.asdict(self.motion),
                           "seed": self.seed}, sort_keys=True, default=list)
        return hashlib.sha256(desc.encode()).hexdigest()[:16]


@dataclass
class Suite:
    name: str
    version: str
    train_forest: ForestConfig
    splits: dict  # test split name -> Split; IN_DIST (same distribution as train) comes first
    train_motion: MotionConfig = field(default_factory=MotionConfig)
    task: TaskConfig = None  # default: range-rate rays iff the obstacles move
    max_steps: int = 300
    description: str = ""
    frozen: bool = False  # frozen suites load only shipped, verified test maps
    dynamics: Dynamics = field(default_factory=Dynamics)  # the drone and its disturbances (not part of the maps)
    # Training episodes start at a uniform yaw in [-train_start_yaw, train_start_yaw] rad around the
    # goal direction; test episodes always start facing it (yaw 0). +-30 deg keeps some heading variety
    # without asking a body-fixed camera to search for the goal, a skill the tests never use.
    train_start_yaw: float = math.radians(30.0)

    def __post_init__(self):
        if "train" in self.splits:
            raise ValueError("'train' is reserved for the train split")
        if self.task is None:
            self.task = TaskConfig(range_rate_obs=self.train_motion.dynamic)
        dyn = {s.motion.dynamic for s in self.splits.values()} | {self.train_motion.dynamic}
        if len(dyn) > 1:
            raise ValueError(f"{self.name}: train and test splits must agree on moving vs static obstacles "
                             "(they share one observation layout)")

    @property
    def id(self):
        return f"QuadNav-{self.name}-{self.version}"

    @property
    def test_splits(self):
        return list(self.splits)

    @property
    def ood_splits(self):
        return [s for s in self.splits if s != IN_DIST]

    def split(self, name) -> Split:
        if name not in self.splits:
            raise ValueError(f"{self.id} has no test split {name!r}; splits: {self.test_splits}")
        return self.splits[name]

    # ------------------------------------------------------------------
    def data_file(self, name):
        return DATA_DIR / self.version / self.name / f"{name}.npz"

    def generate_split(self, name, num_maps, device="cpu"):
        """Regenerate a split's maps from its seed (how the shipped files were made, on CPU)."""
        s = self.split(name)
        return MapBank.generate(s.forest, num_maps, seed=s.seed, device=device, check_device="cpu", motion=s.motion)

    def load_split(self, name, device="cpu", num_maps=None):
        """
        The split's maps. A frozen suite loads its shipped data, verified against the
        manifest. A suite that is not frozen (e.g. a custom one) generates the split from its
        seed: num_maps maps, by default the protocol's number of episodes.
        """
        s = self.split(name)
        entry = manifest(self.version).get("splits", {}).get(f"{self.name}/{name}")
        if entry is None:
            if self.frozen:
                raise FileNotFoundError(f"{self.id}/{name}: no shipped maps in the {self.version} manifest "
                                        f"({DATA_DIR / self.version / 'manifest.json'})")
            from quadnav.eval.protocol import PROTOCOL

            n = num_maps or PROTOCOL.episodes_per_split
            return MapBank.generate(s.forest, n, seed=s.seed, device=device, motion=s.motion)
        if entry["config_hash"] != s.config_hash():
            raise RuntimeError(
                f"{self.id}/{name}: the split's definition no longer matches the shipped maps "
                f"(config hash {s.config_hash()} != {entry['config_hash']}). Frozen suites must not change: "
                f"define a new suite version instead (see docs/PROTOCOL.md)."
            )
        path = self.data_file(name)
        _verify_checksum(str(path), entry["sha256"])
        return MapBank.load(path, device)


# ---------------------------------------------------------------------------
# Manifests and checksums.
# ---------------------------------------------------------------------------

def shipped_versions():
    return sorted(p.name for p in DATA_DIR.iterdir() if (p / "manifest.json").exists()) if DATA_DIR.exists() else []


@cache
def manifest(version):
    path = DATA_DIR / version / "manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arrays_sha256(bank: MapBank):
    """Hash of a map bank's contents (independent of how the .npz file was compressed)."""
    h = hashlib.sha256()
    arrays = [bank.obstacles, bank.starts, bank.goals] + [bank.motion[k] for k in sorted(bank.motion or {})]
    for a in arrays:
        h.update(np.ascontiguousarray(a.cpu().numpy()).tobytes())
    return h.hexdigest()


@cache
def _verify_checksum(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise RuntimeError(f"checksum mismatch for {path}: {actual} != {expected} (corrupted or modified data file)")
    return True
