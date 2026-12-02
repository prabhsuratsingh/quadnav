"""
Replay logged episodes in MuJoCo.

    python -m quadnav.viz.replay runs/demo/episode_000.npz                 # interactive viewer
    python -m quadnav.viz.replay runs/demo/episode_000.npz --video out.mp4 # offscreen render

On a headless Linux box (vast.ai) set MUJOCO_GL=egl before rendering video.

Overlays:
  * flown path, coloured by clearance (green = far, red = touching)
  * lidar rays (--rays)
  * ensemble prediction fans (if the log contains `pred_fans` [T, E, k, 3])
"""

import argparse
import time

import mujoco
import numpy as np
import torch

from quadnav.core import geometry as geo
from quadnav.core.motion import MOTION_KEYS, pose_at
from quadnav.core.quadrotor import rot6d_to_rot, rot_to_quat
from quadnav.eval.rollout import load_episode
from quadnav.viz.mjcf_scene import DRONE_GEOMS, build_scene_xml


class EpisodeScene:
    def __init__(self, ep, num_rays=64, ray_max=5.0):
        self.ep = ep
        self.moving = "motion_omega" in ep
        self.model = mujoco.MjModel.from_xml_string(
            build_scene_xml(ep["obstacles"], ep["start"], ep["goal"], ep["z_range"], ep["xy_bounds"], moving=self.moving)
        )
        self.data = mujoco.MjData(self.model)
        states = torch.as_tensor(ep["states"], dtype=torch.float32)
        self.pos = ep["states"][:, :3]
        self.quat = rot_to_quat(rot6d_to_rot(states[:, 6:12])).numpy()
        self.T = len(self.pos)
        self.clearance = np.concatenate([[ep["clearance"][0]], ep["clearance"]]) if len(ep["clearance"]) else np.ones(self.T)
        self.crashed = bool(ep["collision"]) or bool(ep["oob"])
        self.drone_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in DRONE_GEOMS]
        self.drone_rgba = self.model.geom_rgba[self.drone_geom_ids].copy()

        # Obstacle poses for every frame (episodes start at step 0).
        obs = torch.as_tensor(ep["obstacles"])[None].expand(self.T, -1, -1)
        if self.moving:
            motion = {k: torch.as_tensor(ep[f"motion_{k}"])[None].expand(self.T, *ep[f"motion_{k}"].shape)
                      for k in MOTION_KEYS}
            seconds = torch.arange(self.T, dtype=torch.float32) * float(ep["dt"])
            obs = pose_at(obs, motion, seconds, tuple(ep["z_range"]))
            active = ep["obstacles"][:, geo.I_ACTIVE] > 0.5
            self.obs_pos = obs[:, active][..., geo.I_CENTER].numpy()
            self.obs_quat = rot_to_quat(obs[:, active][..., geo.I_ROT].reshape(-1, 3, 3)).reshape(self.T, -1, 4).numpy()

        # Lidar rays for every frame, recomputed from the exact geometry.
        dirs = geo.fibonacci_dirs(num_rays)
        t = geo.raycast(torch.as_tensor(self.pos, dtype=torch.float32), dirs, obs, ray_max, tuple(ep["z_range"]))
        self.ray_dirs, self.ray_t, self.ray_max = dirs.numpy(), t.numpy(), ray_max
        self.pred_fans = ep.get("pred_fans")

    def set_frame(self, t):
        t = min(t, self.T - 1)
        self.data.mocap_pos[0] = self.pos[t]
        self.data.mocap_quat[0] = self.quat[t]
        if self.moving:  # obstacle i is mocap body 1 + i
            self.data.mocap_pos[1:] = self.obs_pos[t]
            self.data.mocap_quat[1:] = self.obs_quat[t]
        hit = self.crashed and t == self.T - 1
        self.model.geom_rgba[self.drone_geom_ids] = [1, 0.1, 0.1, 1] if hit else self.drone_rgba
        mujoco.mj_forward(self.model, self.data)

    def decorate(self, scn, t, show_rays=False, path_stride=1):
        t = min(t, self.T - 1)
        for i in range(0, t, path_stride):
            c = float(np.clip(self.clearance[i + 1] / 1.0, 0.0, 1.0))
            _line(scn, self.pos[i], self.pos[min(i + path_stride, t)], [1 - c, 0.2 + 0.7 * c, 0.15, 1.0], 0.02)
        if show_rays:
            for d, dist in zip(self.ray_dirs, self.ray_t[t]):
                if dist < self.ray_max - 1e-3:
                    _line(scn, self.pos[t], self.pos[t] + d * dist, [1.0, 0.85, 0.1, 0.5], 0.004)
        if self.pred_fans is not None and t < len(self.pred_fans):
            for member in self.pred_fans[t]:
                pts = np.concatenate([self.pos[t][None], member], axis=0)
                for a, b in zip(pts[:-1], pts[1:]):
                    _line(scn, a, b, [0.2, 0.5, 1.0, 0.6], 0.008)


def _line(scn, a, b, rgba, width):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, np.float64), np.asarray(b, np.float64))
    scn.ngeom += 1


def _chase_camera(scene, t, cam):
    t = min(t, scene.T - 1)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = scene.pos[t]
    cam.distance = 3.0
    cam.elevation = -18
    lo = max(0, t - 10)
    vel = scene.pos[t] - scene.pos[lo]
    target = np.degrees(np.arctan2(vel[1], vel[0])) if np.linalg.norm(vel[:2]) > 0.05 else 0.0
    cam.azimuth = target


def _overview_camera(scene, cam):
    (x_lo, x_hi), (y_lo, y_hi) = scene.ep["xy_bounds"]
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [(x_lo + x_hi) / 2, (y_lo + y_hi) / 2, 0.5]
    cam.distance = 1.05 * max(x_hi - x_lo, y_hi - y_lo)
    cam.elevation = -55
    cam.azimuth = 90


def render_video(ep, path, width=960, height=540, fps=None, show_rays=False, layout="both"):
    import imageio.v2 as imageio

    scene = EpisodeScene(ep)
    fps = fps or int(round(1.0 / float(ep["dt"])))
    renderer = mujoco.Renderer(scene.model, height, width, max_geom=20000)
    chase, over = mujoco.MjvCamera(), mujoco.MjvCamera()
    _overview_camera(scene, over)

    frames = []
    hold = fps  # hold the last frame for one second
    for t in range(scene.T + hold):
        scene.set_frame(t)
        panels = []
        if layout in ("chase", "both"):
            _chase_camera(scene, t, chase)
            renderer.update_scene(scene.data, chase)
            scene.decorate(renderer.scene, t, show_rays)
            panels.append(renderer.render())
        if layout in ("overview", "both"):
            renderer.update_scene(scene.data, over)
            scene.decorate(renderer.scene, t, False, path_stride=2)
            panels.append(renderer.render())
        frames.append(np.concatenate(panels, axis=1))
    renderer.close()
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
    return path


def interactive(ep, show_rays=False, speed=1.0):
    import mujoco.viewer

    scene = EpisodeScene(ep)
    dt = float(ep["dt"]) / speed
    with mujoco.viewer.launch_passive(scene.model, scene.data) as viewer:
        _overview_camera(scene, viewer.cam)
        while viewer.is_running():
            for t in range(scene.T + int(1.0 / dt)):
                if not viewer.is_running():
                    break
                tic = time.perf_counter()
                scene.set_frame(t)
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    scene.decorate(viewer.user_scn, t, show_rays)
                viewer.sync()
                time.sleep(max(0.0, dt - (time.perf_counter() - tic)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("episode", help="episode .npz written by eval.rollout.save_episode")
    p.add_argument("--video", default=None)
    p.add_argument("--rays", action="store_true")
    p.add_argument("--layout", default="both", choices=["both", "chase", "overview"])
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    args = p.parse_args()

    ep = load_episode(args.episode)
    outcome = "success" if ep["success"] else ("collision" if ep["collision"] else ("oob" if ep["oob"] else "timeout"))
    print(f"map {int(ep['map_id'])}: {len(ep['actions'])} steps, outcome={outcome}")
    if args.video:
        print("wrote", render_video(ep, args.video, args.width, args.height, show_rays=args.rays, layout=args.layout))
    else:
        interactive(ep, args.rays, args.speed)


if __name__ == "__main__":
    main()
