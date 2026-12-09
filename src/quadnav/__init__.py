"""
QuadNav: GPU-batched quadrotor navigation in procedural 3D obstacle fields, in pure PyTorch.

    import quadnav
    env = quadnav.make("QuadNav-Forest-v1", num_envs=1024, device="cuda")
    obs = env.reset()
    out = env.step(actions)          # dict: obs, reward, terminated, truncated, info, episode, ...

The names exported here are the public API. Also public: quadnav.eval (episode
rollouts, metrics, the benchmark protocol and aggregation), quadnav.suites, quadnav.wrappers (gymnasium adapters,
needs the `gym` extra) and quadnav.viz (MuJoCo replay, needs the `viz` extra).
quadnav.core is the implementation and may change without notice.
"""

from importlib.metadata import PackageNotFoundError, version

from quadnav.core import embodiment, geometry
from quadnav.core.dynamics import PRESETS as DYNAMICS_PRESETS
from quadnav.core.dynamics import Dynamics, Randomization, SensorNoise, Wind, get_dynamics
from quadnav.core.embodiment import Bodies, EmbodimentConfig
from quadnav.core.forest import ForestConfig, ForestGenerator, MapBank, load_maps
from quadnav.core.motion import MotionConfig
from quadnav.core.quad_env import VecQuadEnv
from quadnav.core.quadrotor import (
    ACTION_DIM,
    STATE_DIM,
    QuadParams,
    Quadrotor,
    orthonormalize_state,
    rot6d_to_rot,
    rot_to_quat,
    sim_to_state,
    state_rot,
    state_to_sim,
)
from quadnav.core.task import Task, TaskConfig, to_canonical
from quadnav.registry import list_envs, make, register, spec
from quadnav.suites import Split, Suite, get_suite, list_suites

try:
    __version__ = version("quadnav")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0+unknown"

__all__ = [
    # environments
    "make", "list_envs", "spec", "register", "VecQuadEnv",
    # task suites (frozen train/test splits)
    "Suite", "Split", "get_suite", "list_suites",
    # maps and obstacles
    "ForestConfig", "ForestGenerator", "MapBank", "MotionConfig", "load_maps", "geometry",
    # task functions (observation, reward, termination)
    "Task", "TaskConfig", "to_canonical",
    # cross-embodiment: drone distributions, per-env bodies, the action interface (quadnav.embodiment)
    "EmbodimentConfig", "Bodies", "embodiment",
    # dynamics and state conventions
    "Quadrotor", "QuadParams", "STATE_DIM", "ACTION_DIM",
    "Dynamics", "Randomization", "SensorNoise", "Wind", "get_dynamics", "DYNAMICS_PRESETS",
    "sim_to_state", "state_to_sim", "state_rot", "rot6d_to_rot", "rot_to_quat", "orthonormalize_state",
]
