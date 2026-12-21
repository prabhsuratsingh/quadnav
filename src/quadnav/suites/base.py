"""
Suites: a named train distribution plus named test splits whose maps ship as data files.

A test split's maps are generated once from the split's own fixed seed, saved to
quadnav/suites/data/<version>/<Suite>/<split>.npz, and listed in that version's
manifest.json with a SHA-256 checksum of the file and a hash of the split's configuration.
Loading checks both, so a corrupted file or a suite definition that changed without new
data fails loudly instead of silently changing the test set.

Train maps are not shipped: they are generated from the run's seed (see quadnav.make).

Cross-embodiment suites (Suite.embodiment set) also fix the test drones: each split's
`drones` is a distribution (EmbodimentConfig) or a tuple of preset names, and its 100
drones ship next to its maps in <split>.drones.npz, drone i flying map i. They are
checked like the maps (file SHA-256 and the split's configuration hash, which covers the
drones), so a change to the sampler cannot silently change the test set.
"""

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import torch

from quadnav.core import embodiment as emb
from quadnav.core.dynamics import Dynamics, get_dynamics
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
    # Cross-embodiment: the test drones, an EmbodimentConfig (sampled from `seed`) or a tuple of
    # preset names ("crazyflie", "fpv5"), assigned to the maps in turn. None: no embodiment.
    drones: object = None

    def config_hash(self):
        """Hash of everything that determines the maps and drones (not the description)."""
        d = {"forest": dataclasses.asdict(self.forest), "motion": dataclasses.asdict(self.motion), "seed": self.seed}
        if self.drones is not None:  # absent for the plain suites, so their hashes are unchanged
            d["drones"] = _drones_desc(self.drones)
        desc = json.dumps(d, sort_keys=True, default=list)
        return hashlib.sha256(desc.encode()).hexdigest()[:16]

    def make_drones(self, n):
        """The split's n test drones, generated on CPU (how the shipped files were made)."""
        if isinstance(self.drones, emb.EmbodimentConfig):
            return emb.sample_bodies(n, self.drones, torch.Generator().manual_seed(self.seed))
        quads = [get_dynamics(name).quad for name in self.drones]
        return emb.Bodies.cat([emb.fixed_bodies(quads[i % len(quads)], 1) for i in range(n)])


def _drones_desc(drones):
    if isinstance(drones, emb.EmbodimentConfig):
        return {"distribution": dataclasses.asdict(drones)}
    if isinstance(drones, tuple) and all(isinstance(d, str) for d in drones):
        return {"presets": [{name: dataclasses.asdict(get_dynamics(name).quad)} for name in drones]}
    raise TypeError(f"Split.drones must be an EmbodimentConfig or a tuple of preset names, got {drones!r}")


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
    # Cross-embodiment: the training distribution of drones (every split must then fix its test drones).
    embodiment: emb.EmbodimentConfig = None

    def __post_init__(self):
        if "train" in self.splits:
            raise ValueError("'train' is reserved for the train split")
        if self.task is None:
            self.task = TaskConfig(range_rate_obs=self.train_motion.dynamic)
        dyn = {s.motion.dynamic for s in self.splits.values()} | {self.train_motion.dynamic}
        if len(dyn) > 1:
            raise ValueError(f"{self.name}: train and test splits must agree on moving vs static obstacles "
                             "(they share one observation layout)")
        with_drones = {name for name, s in self.splits.items() if s.drones is not None}
        if self.embodiment is not None and with_drones != set(self.splits):
            raise ValueError(f"{self.name}: a cross-embodiment suite needs test drones in every split")
        if self.embodiment is None and with_drones:
            raise ValueError(f"{self.name}: splits {sorted(with_drones)} have drones but the suite has no embodiment")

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

    def drones_file(self, name):
        return DATA_DIR / self.version / self.name / f"{name}.drones.npz"

    def load_drones(self, name, device="cpu", num=None):
        """
        The split's test drones (a Bodies batch, drone i for map i), or None without an embodiment.
        Frozen suites load the shipped file, verified against the manifest; others generate
        them from the split's seed (num drones, by default the protocol's number of episodes).
        """
        s = self.split(name)
        if s.drones is None:
            return None
        entry = manifest(self.version).get("splits", {}).get(f"{self.name}/{name}")
        if entry is None or "drones_sha256" not in entry:
            if self.frozen:
                raise FileNotFoundError(f"{self.id}/{name}: no shipped drones in the {self.version} manifest")
            from quadnav.eval.protocol import PROTOCOL

            b = s.make_drones(num or PROTOCOL.episodes_per_split)
            return emb.Bodies(**{f.name: getattr(b, f.name).to(device) for f in dataclasses.fields(emb.Bodies)})
        if entry["config_hash"] != s.config_hash():
            raise RuntimeError(f"{self.id}/{name}: the split's definition no longer matches the shipped drones "
                               f"(config hash {s.config_hash()} != {entry['config_hash']})")
        path = self.drones_file(name)
        _verify_checksum(str(path), entry["drones_sha256"])
        return emb.load_bodies(path, device)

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
