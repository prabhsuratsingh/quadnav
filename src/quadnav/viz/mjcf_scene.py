"""
Build a MuJoCo scene (MJCF) from a map's obstacle tensor. MuJoCo is used here
only for rendering. The drone is a mocap body whose pose is set from logged states.

With moving=True every obstacle is its own mocap body (after the drone, so the
drone is mocap 0 and obstacle i is mocap 1 + i) and the replay poses it per frame.
"""

import numpy as np
import torch

from quadnav.core import geometry as geo
from quadnav.core.quadrotor import rot_to_quat

SHAPE_GEOM = {
    geo.CYLINDER: "cylinder",
    geo.BOX: "box",
    geo.SPHERE: "sphere",
    geo.ELLIPSOID: "ellipsoid",
    geo.CAPSULE: "capsule",
}
SHAPE_RGBA = {
    geo.CYLINDER: "0.45 0.32 0.20 1",
    geo.BOX: "0.55 0.57 0.60 1",
    geo.SPHERE: "0.30 0.50 0.30 1",
    geo.ELLIPSOID: "0.25 0.42 0.55 1",
    geo.CAPSULE: "0.60 0.45 0.25 1",
}
DRONE_GEOMS = ["drone_body", "drone_arm1", "drone_arm2", "rotor0", "rotor1", "rotor2", "rotor3", "drone_nose"]


def _fmt(v):
    return " ".join(f"{float(x):.5f}" for x in v)


def _geom_size(shape, half):
    hx, hy, hz = half
    if shape == geo.SPHERE:
        return [hx]
    if shape in (geo.CYLINDER, geo.CAPSULE):
        return [hx, hz]
    return [hx, hy, hz]


def build_scene_xml(obstacles, start, goal, z_range, xy_bounds, goal_radius=0.5, probe_radius=0.2, moving=False):
    (x_lo, x_hi), (y_lo, y_hi) = xy_bounds
    cx, cy = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2
    sx, sy = (x_hi - x_lo) / 2 + 3, (y_hi - y_lo) / 2 + 3

    active = obstacles[obstacles[:, geo.I_ACTIVE] > 0.5]
    rots = torch.as_tensor(active[:, geo.I_ROT].reshape(-1, 3, 3), dtype=torch.float32)
    quats = rot_to_quat(rots).numpy() if len(active) else np.zeros((0, 4))

    geoms, bodies = [], []
    for i, (row, q) in enumerate(zip(active, quats)):
        shape = int(row[geo.I_TYPE])
        attrs = f'type="{SHAPE_GEOM[shape]}" size="{_fmt(_geom_size(shape, row[geo.I_HALF]))}" rgba="{SHAPE_RGBA[shape]}"'
        if moving:
            bodies.append(
                f'<body name="obsbody{i}" mocap="true" pos="{_fmt(row[geo.I_CENTER])}" quat="{_fmt(q)}">'
                f'<geom name="obs{i}" {attrs}/></body>'
            )
        else:
            geoms.append(f'<geom name="obs{i}" {attrs} pos="{_fmt(row[geo.I_CENTER])}" quat="{_fmt(q)}"/>')

    return f"""
<mujoco model="forest">
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.80" rgb2="0.74 0.77 0.72" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="{sx:.1f} {sy:.1f}"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.62 0.75 0.90" rgb2="0.95 0.97 1.0" width="512" height="512"/>
  </asset>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <light pos="{cx} {cy} 25" dir="0.2 0.1 -1" directional="true" castshadow="true" diffuse="0.6 0.6 0.6"/>
    <geom name="floor" type="plane" size="{sx} {sy} 0.1" pos="{cx} {cy} {z_range[0]}" material="grid"/>
    <geom name="start" type="sphere" size="0.15" pos="{_fmt(start)}" rgba="0.2 0.4 1 0.6"/>
    <geom name="goal" type="sphere" size="{goal_radius}" pos="{_fmt(goal)}" rgba="0.1 0.9 0.2 0.35"/>
    {chr(10).join("    " + g for g in geoms)}
    <body name="drone" mocap="true" pos="{_fmt(start)}">
      <geom name="drone_body" type="box" size="0.06 0.06 0.025" rgba="0.15 0.15 0.18 1"/>
      <geom name="drone_arm1" type="capsule" fromto="-0.12 -0.12 0 0.12 0.12 0" size="0.012" rgba="0.2 0.2 0.22 1"/>
      <geom name="drone_arm2" type="capsule" fromto="-0.12 0.12 0 0.12 -0.12 0" size="0.012" rgba="0.2 0.2 0.22 1"/>
      <geom name="rotor0" type="cylinder" pos="0.12 0.12 0.02" size="0.06 0.004" rgba="0.9 0.5 0.1 0.8"/>
      <geom name="rotor1" type="cylinder" pos="-0.12 0.12 0.02" size="0.06 0.004" rgba="0.9 0.5 0.1 0.8"/>
      <geom name="rotor2" type="cylinder" pos="-0.12 -0.12 0.02" size="0.06 0.004" rgba="0.9 0.5 0.1 0.8"/>
      <geom name="rotor3" type="cylinder" pos="0.12 -0.12 0.02" size="0.06 0.004" rgba="0.9 0.5 0.1 0.8"/>
      <geom name="drone_nose" type="sphere" pos="0.08 0 0" size="0.02" rgba="1 0.1 0.1 1"/>
      <geom name="drone_probe" type="sphere" size="{probe_radius}" rgba="0 0 0 0"/>
    </body>
    {chr(10).join("    " + b for b in bodies)}
  </worldbody>
</mujoco>
"""
