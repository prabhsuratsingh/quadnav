"""
QuadNav-v1 task suites.

FROZEN: these definitions and the maps in data/v1/ form the v1 benchmark. Any change to
a split's obstacle distribution or seed fails the manifest check (Suite.load_split).
Changes to dynamics, reward, observations or maps go into a new version (v2) instead;
see docs/PROTOCOL.md.

Every suite trains on one distribution and is tested on named splits. The "in_dist"
split uses the train distribution with held-out maps; the other splits are
out-of-distribution (unseen shapes, more clutter, or faster motion).
"""

from dataclasses import replace

from quadnav.core.embodiment import EmbodimentConfig
from quadnav.core.forest import ForestConfig
from quadnav.core.motion import MotionConfig
from quadnav.core.task import TaskConfig
from quadnav.suites.base import IN_DIST, Split, Suite

VERSION = "v1"

ALL_SHAPES = {"cylinder": 0.3, "box": 0.2, "sphere": 0.2, "ellipsoid": 0.15, "capsule": 0.15}
MIX3 = {"cylinder": 0.5, "box": 0.25, "sphere": 0.25}
CYL_BOX = {"cylinder": 0.6, "box": 0.4}

OPEN = ForestConfig(density=0.0, max_obstacles=1)
CYLINDERS = ForestConfig(shape_mix={"cylinder": 1.0})
MIXED = ForestConfig(shape_mix=MIX3)
SHAPE_TRAIN = ForestConfig(shape_mix=CYL_BOX)
DENSITY_TRAIN = ForestConfig(shape_mix=MIX3, density=0.12, max_obstacles=64)
DYNAMIC_FOREST = ForestConfig(shape_mix=ALL_SHAPES, density=0.11)
STATIC = MotionConfig()
MOVING = MotionConfig(mode="move", translate_amplitude=(1.0, 1.0, 0.6), translate_freq=(0.03, 0.15), components=2,
                      tumble_speed=(0.0, 0.8), max_speed=1.0, swept_spacing=False)

DRONES = EmbodimentConfig()  # arm 3.5-25 cm, ~28 g to 2 kg (quadnav.core.embodiment)
# Training drones also carry a hidden payload, up to 1.5 times their nominal mass (decided
# 2026-12-22: it raised the payload split without lowering the others). The test drones of
# in_dist and the extrapolation splits carry none; the payload split carries 1.2-1.5.
TRAIN_DRONES = replace(DRONES, mass_mismatch=(1.0, 1.5))

# Seeds: one fixed seed per test split, far from small training seeds (MapBank.generate
# draws raw seeds seed * 1_000_003 + k, so these ranges never overlap a run seed < 100_000).
SUITES = [
    Suite(
        "Open", VERSION, train_forest=OPEN,
        splits={IN_DIST: Split(OPEN, seed=100_100, description="no obstacles")},
        frozen=True,
        description="No obstacles: basic control, a sanity check.",
    ),
    Suite(
        "Forest", VERSION, train_forest=CYLINDERS,
        splits={
            IN_DIST: Split(CYLINDERS, seed=100_200, description="cylinders, density 0.12"),
            "dense": Split(replace(CYLINDERS, density=0.18), seed=100_201, description="cylinders, density 0.18"),
        },
        frozen=True,
        description="Cylinder forest: obstacle avoidance.",
    ),
    Suite(
        "Mixed", VERSION, train_forest=MIXED,
        splits={
            IN_DIST: Split(MIXED, seed=100_300, description="cylinders, boxes, spheres"),
            "all_shapes": Split(ForestConfig(shape_mix=ALL_SHAPES), seed=100_301,
                                description="all five shapes (adds ellipsoids and capsules)"),
        },
        frozen=True,
        description="Mixed geometry.",
    ),
    Suite(
        "ShapeOOD", VERSION, train_forest=SHAPE_TRAIN,
        splits={
            IN_DIST: Split(SHAPE_TRAIN, seed=100_400, description="cylinders and boxes"),
            "spheres": Split(ForestConfig(shape_mix={"sphere": 1.0}), seed=100_401, description="only spheres"),
            "ellipsoids": Split(ForestConfig(shape_mix={"ellipsoid": 1.0}), seed=100_402,
                                description="only ellipsoids"),
            "capsules": Split(ForestConfig(shape_mix={"capsule": 1.0}), seed=100_403, description="only capsules"),
            "all_shapes": Split(ForestConfig(shape_mix=ALL_SHAPES), seed=100_404, description="all five shapes"),
            "all_shapes_dense": Split(ForestConfig(shape_mix=ALL_SHAPES, density=0.18), seed=100_405,
                                      description="all five shapes, density 0.18"),
        },
        frozen=True,
        description="Train on cylinders and boxes, test on unseen shapes.",
    ),
    Suite(
        "DensityOOD", VERSION, train_forest=DENSITY_TRAIN,
        splits={
            IN_DIST: Split(DENSITY_TRAIN, seed=100_500, description="density 0.12"),
            "dense": Split(replace(DENSITY_TRAIN, density=0.18), seed=100_501, description="density 0.18"),
            "very_dense": Split(replace(DENSITY_TRAIN, density=0.24), seed=100_502, description="density 0.24"),
        },
        frozen=True,
        description="Train at density 0.12, test in more clutter.",
    ),
    Suite(
        "Dynamic", VERSION, train_forest=DYNAMIC_FOREST, train_motion=MOVING,
        splits={
            IN_DIST: Split(DYNAMIC_FOREST, MOVING, seed=100_600, description="drifting, tumbling obstacles"),
            "fast": Split(DYNAMIC_FOREST, replace(MOVING, max_speed=1.8, translate_freq=(0.1, 0.3)), seed=100_601,
                          description="faster translation (up to 1.8 m/s, 0.1-0.3 Hz)"),
            "fast_tumble": Split(DYNAMIC_FOREST, replace(MOVING, tumble_speed=(0.8, 1.6)), seed=100_602,
                                 description="faster tumbling (0.8-1.6 rad/s)"),
        },
        frozen=True,
        description="Moving obstacles (range-rate observations), test on held-out motion parameters.",
    ),
    Suite(
        "CrossEmbodiment", VERSION, train_forest=MIXED,
        splits={
            IN_DIST: Split(MIXED, seed=100_700, drones=DRONES,
                           description="held-out drones from the train distribution, without payload"),
            "real_presets": Split(MIXED, seed=100_701, drones=("crazyflie", "fpv5", "hummingbird"),
                                  description="Crazyflie 2.x, a 5-inch FPV quad and an AscTec Hummingbird, in turn"),
            "extrapolate_small": Split(MIXED, seed=100_702, drones=replace(DRONES, arm=(0.025, 0.035)),
                                       description="smaller than any training drone (arm 2.5-3.5 cm)"),
            "extrapolate_large": Split(MIXED, seed=100_703, drones=replace(DRONES, arm=(0.25, 0.35)),
                                       description="larger than any training drone (arm 25-35 cm)"),
            "payload": Split(MIXED, seed=100_704, drones=replace(DRONES, mass_mismatch=(1.2, 1.5)),
                             description="hidden payload: 20-50 % more mass than the controller assumes"),
        },
        embodiment=TRAIN_DRONES, task=TaskConfig(body_scaling="froude", policy_rate="scaled"),
        frozen=True,
        description="One policy for many drones: train on sampled drones, test on held-out, real, "
                    "out-of-range and payload-carrying ones, each in a world scaled to its size.",
    ),
]
