"""
Experiment stages: which obstacle distribution to train on and which to test on.
"""

from quadnav.core.forest import ForestConfig

ALL_SHAPES = {"cylinder": 0.3, "box": 0.2, "sphere": 0.2, "ellipsoid": 0.15, "capsule": 0.15}

OPEN = ForestConfig(density=0.0, max_obstacles=1)
CYLINDERS = ForestConfig(shape_mix={"cylinder": 1.0})
TRAIN_MIXED = ForestConfig(shape_mix={"cylinder": 0.5, "box": 0.25, "sphere": 0.25})
TRAIN_CYL_BOX = ForestConfig(shape_mix={"cylinder": 0.6, "box": 0.4})

STAGES = {
    # Stage 2: no obstacles, learn to fly to the goal.
    "stage2_open": {
        "train": OPEN,
        "eval": {"open": OPEN},
    },
    # Stage 3: the MPPI-style cylinder forest.
    "stage3_cylinders": {
        "train": CYLINDERS,
        "eval": {
            "cylinders": CYLINDERS,
            "cylinders_dense": ForestConfig(shape_mix={"cylinder": 1.0}, density=0.18),
        },
    },
    # Stage 4: mixed geometry.
    "stage4_mixed": {
        "train": TRAIN_MIXED,
        "eval": {
            "train_mix": TRAIN_MIXED,
            "all_shapes": ForestConfig(shape_mix=ALL_SHAPES),
        },
    },
    # Stage 5: train on {cylinder, box}, test on unseen shapes.
    "stage5_generalize": {
        "train": TRAIN_CYL_BOX,
        "eval": {
            "train_mix": TRAIN_CYL_BOX,
            "spheres": ForestConfig(shape_mix={"sphere": 1.0}),
            "ellipsoids": ForestConfig(shape_mix={"ellipsoid": 1.0}),
            "capsules": ForestConfig(shape_mix={"capsule": 1.0}),
            "all_shapes": ForestConfig(shape_mix=ALL_SHAPES),
            "all_shapes_dense": ForestConfig(shape_mix=ALL_SHAPES, density=0.18),
        },
    },
}
