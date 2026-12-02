"""
Environment ids and `quadnav.make`.

An EnvSpec names a train obstacle distribution and a set of evaluation splits. The
ids registered here are the research stages of quadnav.suites.STAGES under their
planned suite names. They are provisional: Phase 2 of docs/PLAN.md freezes the
suites, ships the eval maps as data files, and may change these definitions.

Map seeds follow the original training code, so `make` builds the same maps:
the train split uses `seed`, and eval split i (in spec order) uses 10_000 + i.
"""

from dataclasses import dataclass, field

import torch

from quadnav.core.forest import ForestConfig, load_maps
from quadnav.core.motion import MotionConfig
from quadnav.core.quad_env import VecQuadEnv
from quadnav.core.task import TaskConfig
from quadnav.suites.stages import STAGES

EVAL_SEED_BASE = 10_000
DEFAULT_TRAIN_MAPS = 500


@dataclass
class EnvSpec:
    id: str
    train: ForestConfig
    eval: dict  # split name -> (ForestConfig, MotionConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)  # train split
    task: TaskConfig = None  # default: TaskConfig with range-rate rays iff obstacles move
    max_steps: int = 300
    description: str = ""

    def __post_init__(self):
        if "train" in self.eval:
            raise ValueError("'train' is reserved for the train split")
        if self.task is None:
            self.task = TaskConfig(range_rate_obs=self.motion.dynamic)

    @property
    def splits(self):
        return ("train", *self.eval)

    def split(self, name):
        """-> (ForestConfig, MotionConfig, map seed offset) of a split."""
        if name == "train":
            return self.train, self.motion, 0
        if name not in self.eval:
            raise ValueError(f"{self.id} has no split {name!r}; splits: {list(self.splits)}")
        forest, motion = self.eval[name]
        return forest, motion, EVAL_SEED_BASE + list(self.eval).index(name)


_REGISTRY: dict[str, EnvSpec] = {}


def register(spec: EnvSpec, override=False):
    if spec.id in _REGISTRY and not override:
        raise ValueError(f"{spec.id} is already registered")
    _REGISTRY[spec.id] = spec
    return spec


def spec(env_id) -> EnvSpec:
    if env_id not in _REGISTRY:
        raise ValueError(f"unknown env id {env_id!r}; registered: {list(_REGISTRY)}")
    return _REGISTRY[env_id]


def list_envs():
    return list(_REGISTRY)


def _device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def make(env_id, num_envs=1, device="cpu", *, split="train", num_maps=None, seed=0, cache_dir=None, **env_kwargs):
    """
    Build the native batched torch env (VecQuadEnv) for a registered id.

    split:      "train" or one of the spec's eval splits.
    num_maps:   maps in the bank (default: 500 for train, num_envs for an eval split).
    seed:       env seed; also the train maps' seed. Eval maps have fixed seeds.
    cache_dir:  save generated maps there and reuse them on later calls.
    env_kwargs: VecQuadEnv overrides (max_steps, start_pos_noise, episode_schedule, task_cfg, ...).

    Train envs default to the reproducible episode schedule (episode_schedule=True).
    Eval envs default to deterministic starts (no start noise). Pin one map per env
    with env.reset(map_ids=...), or use quadnav.eval.run_episodes.
    """
    s = spec(env_id)
    forest, motion, seed_offset = s.split(split)
    is_train = split == "train"
    if num_maps is None:
        num_maps = DEFAULT_TRAIN_MAPS if is_train else num_envs
    map_seed = seed if is_train else seed_offset
    device = _device(device)
    maps = load_maps(forest, num_maps, map_seed, device, motion, cache_dir=cache_dir)
    kwargs = dict(task_cfg=s.task, max_steps=s.max_steps, seed=seed)
    if is_train:
        kwargs["episode_schedule"] = True
    else:
        kwargs.update(start_pos_noise=0.0, start_yaw_noise=0.0)
    kwargs.update(env_kwargs)
    env = VecQuadEnv(maps, num_envs, **kwargs)
    env.spec = s
    env.split = split
    return env


# ---------------------------------------------------------------------------
# Built-in ids (provisional until the Phase 2 freeze).
# ---------------------------------------------------------------------------

def _from_stage(env_id, stage, description):
    st = STAGES[stage]
    static = MotionConfig()
    return EnvSpec(env_id, train=st["train"], eval={n: (f, static) for n, f in st["eval"].items()},
                   motion=static, description=f"{description} (stage {stage})")


for _args in [
    ("QuadNav-Open-v1", "stage2_open", "No obstacles: fly to the goal"),
    ("QuadNav-Forest-v1", "stage3_cylinders", "Cylinder forest"),
    ("QuadNav-Mixed-v1", "stage4_mixed", "Mixed geometry: cylinders, boxes and spheres"),
    ("QuadNav-ShapeOOD-v1", "stage5_generalize", "Train on cylinders and boxes, test on unseen shapes"),
]:
    register(_from_stage(*_args))

__all__ = ["EnvSpec", "list_envs", "make", "register", "spec"]
del _args
