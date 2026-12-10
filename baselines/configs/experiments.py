"""
Experiment definitions from baselines/configs/experiments.yaml.

An experiment is a train forest + obstacle motion + named eval sets (each an
override of the train forest/motion) + task overrides. Every trainer resolves its
environment through `resolve_stage(args)`: from a benchmark suite (--suite, whose eval
sets are the suite's frozen test splits), a YAML experiment (--exp-config, --experiment),
or a built-in research stage in quadnav.suites.STAGES (--stage).
"""

import dataclasses
from dataclasses import replace

import yaml

import quadnav
from quadnav import ForestConfig, MotionConfig, TaskConfig
from quadnav.suites import STAGES

DEFAULT_CONFIG = "baselines/configs/experiments.yaml"  # relative to the repo root


def load_config(path=DEFAULT_CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def _tuples(d):
    """YAML lists -> tuples (the dataclasses use tuples for ranges)."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


def _build(cls, base, overrides):
    fields = {f.name for f in dataclasses.fields(cls)}
    merged = {**base, **(overrides or {})}
    unknown = set(merged) - fields
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    return cls(**_tuples(merged))


def experiment(cfg, name):
    """-> {"train": ForestConfig, "motion": MotionConfig, "eval": {name: (ForestConfig, MotionConfig)}, "task": TaskConfig}"""
    exps = cfg["experiments"]
    if name not in exps:
        raise ValueError(f"unknown experiment {name!r}; have {list(exps)}")
    e = exps[name]
    forest, motion = e.get("forest", {}), e.get("motion", {})
    train_motion = _build(MotionConfig, motion, None)
    evals = {
        set_name: (_build(ForestConfig, forest, (o or {}).get("forest")), _build(MotionConfig, motion, (o or {}).get("motion")))
        for set_name, o in e.get("eval", {"in_dist": {}}).items()
    }
    # Moving obstacles need the range-rate channel; every env of an experiment shares the obs layout.
    task = _build(TaskConfig, {"range_rate_obs": train_motion.dynamic}, e.get("task"))
    return {"train": _build(ForestConfig, forest, None), "motion": train_motion, "eval": evals, "task": task}


def resolve_stage(args):
    """Environment spec for a trainer's args (suite, else YAML experiment, else a built-in stage)."""
    spec = _resolve_stage(args)
    if getattr(args, "obs_mode", None):
        spec["task"] = replace(spec["task"], obs_mode=args.obs_mode)
    if getattr(args, "policy_rate", None):
        spec["task"] = replace(spec["task"], policy_rate=args.policy_rate)
    return spec


def _resolve_stage(args):
    if getattr(args, "suite", None):
        suite = quadnav.spec(args.suite)
        return {"train": suite.train_forest, "motion": suite.train_motion, "task": suite.task, "suite": suite,
                "eval": {n: (s.forest, s.motion) for n, s in suite.splits.items()}, "dynamics": dynamics(args, suite)}
    if getattr(args, "experiment", None):
        return {**experiment(load_config(args.exp_config), args.experiment), "dynamics": dynamics(args)}
    stage = STAGES[args.stage]
    static = MotionConfig()
    return {"train": stage["train"], "motion": static, "eval": {n: (f, static) for n, f in stage["eval"].items()},
            "task": TaskConfig(), "dynamics": dynamics(args)}


def dynamics(args, suite=None):
    """The run's Dynamics: --dynamics, else the suite's, else the default."""
    if getattr(args, "dynamics", None):
        return quadnav.get_dynamics(args.dynamics)
    return suite.dynamics if suite is not None else quadnav.Dynamics()


def run_name(args):
    if getattr(args, "suite", None):
        return quadnav.spec(args.suite).id
    return args.experiment or args.stage


def add_experiment_args(p):
    p.add_argument("--exp-config", default=DEFAULT_CONFIG, help="YAML with experiment definitions")
    p.add_argument("--experiment", default=None, help="experiment name in --exp-config (overrides --stage)")
    p.add_argument("--suite", default=None,
                   help="benchmark suite, e.g. ShapeOOD or QuadNav-ShapeOOD-v1 (overrides --experiment and --stage). "
                        "In-training evals use the first --eval-episodes maps of each frozen test split, and the "
                        "full protocol runs at the end (protocol.json)")
    p.add_argument("--dynamics", default=None,
                   help=f"dynamics preset for training and evaluation, one of {sorted(quadnav.DYNAMICS_PRESETS)} "
                        "(default: the suite's, i.e. the v1 default dynamics)")
    p.add_argument("--obs-mode", default=None, choices=["rays", "depth", "state+map"],
                   help="observation: rays (default), a depth image, or the privileged state+map")
    p.add_argument("--protocol-episodes", type=int, default=None,
                   help="episodes per split in the final protocol run (default: the protocol's; fewer = debugging)")
