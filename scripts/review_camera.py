"""
Review the depth camera's settings (tilt, field of view, resolution, range) against how
the drone actually flies, under the v1 dynamics and under `crazyflie-realistic`.

    python -m scripts.review_camera                  # markdown report
    python -m scripts.review_camera --json runs/camera_review.json

1. Flight attitude. A privileged pilot flies the test maps: it steers around obstacles
   with a potential field on the true map, and yaws to face where it flies (as any
   useful depth policy must; the camera looks along body x). For every step in flight,
   the direction of travel is expressed in the body frame. A drone accelerates by
   tilting, so the direction of travel is usually above the body's x axis; a camera
   tilted up by that angle looks where the drone goes.
2. Path in view. For each tilt and field of view: how often the drone's position 0.5 s
   and 1 s later lies inside the image (the part of the world it is about to fly into).
3. Resolution and range. Rays sample the image at pixel centers, so an obstacle thinner
   than the gap between two rays can be missed. For each resolution: the range out to
   which the thinnest obstacles of the suites are always hit, compared with the
   distance the drone needs to stop.
"""

import argparse
import json
import math

import torch

import quadnav
from quadnav import geometry as geo
from quadnav import state_rot

SUITES = ["Forest", "Dynamic"]
DYNAMICS = ["default", "crazyflie-realistic"]
SPEEDS = [2.0, 4.0, 6.0]  # pilot cruise speed [m/s]
TILTS = [0, 10, 20, 30, 40]  # camera tilt up from body x [deg]
HFOVS = [90, 110]
ASPECT = 24 / 32
HORIZONS = [0.5, 1.0]  # s
RESOLUTIONS = [(16, 12), (32, 24), (48, 36), (64, 48)]
THIN = {"capsule (thinnest, 0.30 m)": 0.30, "cylinder (0.40 m)": 0.40}  # min obstacle widths in the v1 suites


class Pilot:
    """Goal-seeking PD controller with potential-field obstacle avoidance on the true map
    and yaw toward the direction of travel. Outputs ctbr actions."""

    def __init__(self, env, speed, k_rep=2.5, d0=1.6, look_ahead=0.4, kv=2.5, k_att=8.0, k_yaw=3.0):
        self.env, self.p = env, env.quad.p
        self.speed, self.k_rep, self.d0, self.look_ahead = speed, k_rep, d0, look_ahead
        self.kv, self.k_att, self.k_yaw = kv, k_att, k_yaw
        self.max_acc = 0.6 * self.p.gravity * math.sqrt(self.p.thrust_to_weight ** 2 - 1)

    def clearance_grad(self, pts, near):
        """Distance to the nearest surface (obstacles, floor, ceiling) and its gradient, at pts [B, 3]."""
        e = 0.05
        offs = torch.tensor([[0, 0, 0], [e, 0, 0], [-e, 0, 0], [0, e, 0], [0, -e, 0], [0, 0, e], [0, 0, -e]],
                            dtype=torch.float32, device=pts.device)
        d = geo.sdf(pts[:, None, :] + offs, near, self.env.maps.z_range)
        grad = torch.stack([d[:, 1] - d[:, 2], d[:, 3] - d[:, 4], d[:, 5] - d[:, 6]], -1) / (2 * e)
        return d[:, 0], grad / grad.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    def __call__(self):
        env, p = self.env, self.p
        state = env.state
        pos, vel = state[:, 0:3], state[:, 3:6]
        rot = state_rot(state)
        near = env.task._near(pos, env.map_id, env.steps)

        to_goal = env.goal - pos
        v_des = to_goal * (self.speed / to_goal.norm(dim=-1, keepdim=True).clamp(min=self.speed))
        ahead = pos + vel * self.look_ahead
        d, g = self.clearance_grad(ahead, near)
        push = (self.k_rep * self.speed * ((self.d0 - d) / self.d0).clamp(min=0.0) ** 2)[:, None] * g
        v_des = v_des + push
        v_des = v_des * (self.speed / v_des.norm(dim=-1, keepdim=True).clamp(min=self.speed))

        a_des = self.kv * (v_des - vel)
        a_des = a_des * (self.max_acc / a_des.norm(dim=-1, keepdim=True).clamp(min=self.max_acc))
        f = p.mass * (a_des + torch.tensor([0.0, 0.0, p.gravity], device=pos.device))
        b3 = rot[:, :, 2]
        thrust = (f * b3).sum(-1).clamp(min=0.0)
        z_des = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        rates = self.k_att * torch.einsum("bji,bj->bi", rot, torch.cross(b3, z_des, dim=-1))

        # Yaw: point body x (projected on the ground) along the horizontal velocity (or v_des when slow).
        head = torch.where((vel[:, :2].norm(dim=-1, keepdim=True) > 0.3), vel[:, :2], v_des[:, :2])
        want = torch.atan2(head[:, 1], head[:, 0])
        have = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        err = torch.remainder(want - have + math.pi, 2 * math.pi) - math.pi
        rates[:, 2] = self.k_yaw * err

        max_rate = torch.tensor(p.max_rate, device=pos.device)
        return torch.cat([(2.0 * thrust / p.max_thrust - 1.0)[:, None], rates / max_rate], -1).clamp(-1.0, 1.0)


def fly(suite, dynamics, speed, episodes, device):
    """One episode per test map; returns per-step body-frame travel directions and outcomes."""
    env = quadnav.make(suite, num_envs=episodes, split="in_dist", dynamics=dynamics, device=device)
    pilot = Pilot(env, speed)
    env.reset(torch.arange(episodes) % len(env.maps))
    dt = env.quad.p.dt
    alive = torch.ones(episodes, dtype=torch.bool, device=device)
    pos, rot, vel, alive_log = [], [], [], []
    outcome = {"success": 0, "collision": 0, "other": 0}
    for _ in range(env.max_steps):
        st = env.state
        pos.append(st[:, 0:3].clone()); vel.append(st[:, 3:6].clone()); rot.append(state_rot(st).clone())
        alive_log.append(alive.clone())
        out = env.step(pilot())
        done = out["terminated"] | out["truncated"]
        if out["episode"] is not None:
            ep = out["episode"]
            idx = done.nonzero(as_tuple=True)[0]
            for j, i in enumerate(idx.tolist()):
                if alive[i]:
                    key = "success" if ep["success"][j] else "collision" if ep["collision"][j] else "other"
                    outcome[key] += 1
        alive &= ~done
        if not alive.any():
            break
    pos, vel, rot, alive_log = torch.stack(pos), torch.stack(vel), torch.stack(rot), torch.stack(alive_log)
    return {"pos": pos, "vel": vel, "rot": rot, "alive": alive_log, "dt": dt, "outcome": outcome}


def body_dirs(run, horizon):
    """Unit direction to the position `horizon` seconds later, in the body frame, for steps in flight."""
    k = round(horizon / run["dt"])
    T = run["pos"].shape[0]
    if T <= k:
        return torch.zeros(0, 3)
    disp = run["pos"][k:] - run["pos"][:-k]
    valid = run["alive"][k:] & run["alive"][:-k] & (run["vel"][:-k].norm(dim=-1) > 0.5) & (disp.norm(dim=-1) > 0.2)
    d = torch.einsum("tbji,tbj->tbi", run["rot"][:-k], disp)[valid]
    return d / d.norm(dim=-1, keepdim=True)


def in_view(d, tilt_deg, hfov_deg, aspect=ASPECT):
    th = math.radians(tilt_deg)
    axis = torch.tensor([math.cos(th), 0.0, math.sin(th)])
    up = torch.tensor([-math.sin(th), 0.0, math.cos(th)])
    xc, yc, zc = d @ axis, d[:, 1], d @ up
    tx = math.tan(math.radians(hfov_deg) / 2)
    return ((xc > 0) & (yc.abs() <= tx * xc) & (zc.abs() <= tx * aspect * xc)).float().mean().item()


def resolution_table(dynamics):
    rows = []
    for w, h in RESOLUTIONS:
        pitch = math.radians(90.0) / w  # angle between neighbouring pixel rays at 90 deg hfov (center)
        row = {"res": f"{w}x{h}", "pixel_deg": math.degrees(pitch), "rays": w * h}
        for name, width in THIN.items():
            row[name] = width / (2 * math.tan(pitch / 2))
        rows.append(row)
    stop = {}
    for name in dynamics:
        d = quadnav.get_dynamics(name)
        p = d.quad
        lag = d.action_latency + p.motor_tau + 0.05  # + one control period to react
        a = 0.6 * p.gravity * math.sqrt(p.thrust_to_weight ** 2 - 1)  # the pilot's braking acceleration
        stop[name] = {v: v * lag + v * v / (2 * a) + 0.2 for v in SPEEDS}  # + drone radius
    return rows, stop


def main(args):
    device = args.device
    report = {"attitude": {}, "view": {}}
    print("# Depth camera review\n")
    print(f"Pilot: potential-field avoidance on the true map, yaw toward travel; {args.episodes} episodes "
          f"per suite (in_dist test maps), suites {', '.join(SUITES)}.\n")
    print("## 1. Direction of travel relative to body x (elevation, degrees; positive = above the x axis)\n")
    print("| Dynamics | Speed | Success / collision | Median | 10th-90th percentile | Azimuth 10th-90th |")
    print("|---|---|---|---|---|---|")
    dirs = {}
    for dyn in DYNAMICS:
        for v in SPEEDS:
            runs = [fly(s, dyn, v, args.episodes, device) for s in SUITES]
            outc = {k: sum(r["outcome"][k] for r in runs) for k in ("success", "collision", "other")}
            d = {h: torch.cat([body_dirs(r, h) for r in runs]).cpu() for h in HORIZONS}
            dirs[(dyn, v)] = d
            vel_dirs = torch.cat([torch.einsum("tbji,tbj->tbi", r["rot"], r["vel"])[r["alive"] & (r["vel"].norm(dim=-1) > 0.5)]
                                  for r in runs]).cpu()
            vel_dirs = vel_dirs / vel_dirs.norm(dim=-1, keepdim=True)
            elev = torch.rad2deg(torch.atan2(vel_dirs[:, 2], vel_dirs[:, :2].norm(dim=-1)))
            azim = torch.rad2deg(torch.atan2(vel_dirs[:, 1], vel_dirs[:, 0]))
            q = lambda x, a: x.quantile(a).item()
            n = sum(outc.values())
            report["attitude"][f"{dyn}@{v}"] = {"elev_median": q(elev, 0.5), "elev_p10": q(elev, 0.1), "elev_p90": q(elev, 0.9),
                                                "azim_p10": q(azim, 0.1), "azim_p90": q(azim, 0.9), "outcome": outc}
            print(f"| {dyn} | {v} m/s | {outc['success']}/{n} / {outc['collision']}/{n} | {q(elev, 0.5):.1f} | "
                  f"{q(elev, 0.1):.1f} to {q(elev, 0.9):.1f} | {q(azim, 0.1):.1f} to {q(azim, 0.9):.1f} |")

    print("\n## 2. Path in view: share of in-flight steps where the position 0.5 s / 1 s later is inside the image\n")
    for hfov in HFOVS:
        print(f"Horizontal field of view {hfov}° (vertical {math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * ASPECT)):.0f}° at 4:3):\n")
        print("| Dynamics | Speed | " + " | ".join(f"tilt {t}°" for t in TILTS) + " |")
        print("|---|---|" + "---|" * len(TILTS))
        for (dyn, v), d in dirs.items():
            cells = []
            for t in TILTS:
                a, b = in_view(d[0.5], t, hfov), in_view(d[1.0], t, hfov)
                report["view"][f"{dyn}@{v}/hfov{hfov}/tilt{t}"] = {"0.5s": a, "1.0s": b}
                cells.append(f"{a:.0%} / {b:.0%}")
            print(f"| {dyn} | {v} m/s | " + " | ".join(cells) + " |")
        print()

    rows, stop = resolution_table(DYNAMICS)
    print("## 3. Resolution and range (90° horizontal field of view)\n")
    print("Range out to which an obstacle of the given width is always hit by at least one pixel ray:\n")
    print("| Resolution | Rays | Pixel spacing | " + " | ".join(THIN) + " |")
    print("|---|---|---|" + "---|" * len(THIN))
    for r in rows:
        print(f"| {r['res']} | {r['rays']} | {r['pixel_deg']:.1f}° | " + " | ".join(f"{r[k]:.1f} m" for k in THIN) + " |")
    fib = math.degrees(math.sqrt(4 * math.pi / 64))
    print(f"| (rays mode: 64 on a sphere) | 64 | about {fib:.0f}° | "
          + " | ".join(f"{w / (2 * math.tan(math.radians(fib) / 2)):.1f} m" for w in THIN.values()) + " |")
    print("\nStopping distance (reaction: latency + motor lag + one control period; braking at the pilot's "
          "acceleration; + drone radius):\n")
    for name, s in stop.items():
        print(f"- {name}: " + ", ".join(f"{s[v]:.2f} m at {v} m/s" for v in SPEEDS))
    report["resolution"], report["stopping"] = rows, {k: {str(v): x for v, x in s.items()} for k, s in stop.items()}
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--json", default=None)
    main(p.parse_args())
