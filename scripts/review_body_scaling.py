"""
Does body scaling give every drone size a comparable task? (TaskConfig.body_scaling)

Flies one fixed pilot over drones drawn from EmbodimentConfig and bins the outcomes by
drone size, in both modes:

    none     every drone flies the shipped maps in metres (gaps sized for a 0.2 m radius)
    froude   each drone flies the maps scaled to its size (lengths * s, speeds * sqrt(s))

The pilot is defined in body-relative terms: a goal-seeking PD controller with potential-
field avoidance on the true map, flying the canonical frame (the metric frame with s = 1
under "none"). It outputs mass-normalized CTBR actions, so the same pilot flies every drone.
If the task is fair across sizes, success under "froude" should be roughly flat across the
size bins; under "none" it should fall with size.

    python -m scripts.review_body_scaling                       # Forest in_dist, 1000 drones
    python -m scripts.review_body_scaling --suite Mixed --split all_shapes --drones 2000
"""

import argparse
import json
import math
import os

import torch

from quadnav import EmbodimentConfig, QuadParams, TaskConfig, VecQuadEnv, get_suite, state_rot, to_canonical
from quadnav import embodiment as emb
from quadnav import geometry as geo

C_MAX, GRAVITY, MAX_RATE = emb.C_MAX, emb.GRAVITY, emb.MAX_RATE


class CanonicalPilot:
    """Goal-seeking PD with potential-field avoidance, in the canonical frame of each drone."""

    def __init__(self, env, speed=2.5, k_rep=2.5, d0=1.4, look_ahead=0.4, kv=2.5, k_att=8.0, k_yaw=3.0):
        self.env = env
        self.speed, self.k_rep, self.d0, self.look_ahead = speed, k_rep, d0, look_ahead
        self.kv, self.k_att, self.k_yaw = kv, k_att, k_yaw

    def frame(self):
        """(canonical state, goal, time, own radius, scale) of every env."""
        env = self.env
        s = env.body_scale
        if s is None:  # unscaled: the metric frame, the drone's true radius
            one = torch.ones(env.n, device=env.device)
            return env.state, env.goal, env.steps.float(), env.bodies.radius, one
        t = env.steps.float() if env.scaled_rate else env.steps * s.rsqrt()  # canonical time, in steps of dt
        return to_canonical(env.state, s), env.goal / s[:, None], t, torch.full_like(s, env.task.cfg.drone_radius), s

    def clearance_grad(self, pts, near, radius):
        e = 0.05
        offs = torch.tensor([[0, 0, 0], [e, 0, 0], [-e, 0, 0], [0, e, 0], [0, -e, 0], [0, 0, e], [0, 0, -e]],
                            dtype=torch.float32, device=pts.device)
        d = geo.sdf(pts[:, None, :] + offs, near, self.env.maps.z_range)
        grad = torch.stack([d[:, 1] - d[:, 2], d[:, 3] - d[:, 4], d[:, 5] - d[:, 6]], -1) / (2 * e)
        return d[:, 0] - radius, grad / grad.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    def __call__(self):
        env = self.env
        state, goal, t, radius, s = self.frame()
        pos, vel = state[:, 0:3], state[:, 3:6]
        rot = state_rot(state)
        near = env.task._near(pos, env.map_id, t)

        to_goal = goal - pos
        v_des = to_goal * (self.speed / to_goal.norm(dim=-1, keepdim=True).clamp(min=self.speed))
        d, g = self.clearance_grad(pos + vel * self.look_ahead, near, radius)
        v_des = v_des + (self.k_rep * self.speed * ((self.d0 - d) / self.d0).clamp(min=0.0) ** 2)[:, None] * g
        v_des = v_des * (self.speed / v_des.norm(dim=-1, keepdim=True).clamp(min=self.speed))

        # Accelerations are the same in both frames (Froude): cap them by the drone's nominal T/W.
        b = env.bodies
        twr = 4 * b.f_max_nominal / (b.mass_nominal * GRAVITY)
        max_acc = (0.6 * GRAVITY * (twr ** 2 - 1).clamp(min=0.0).sqrt()).clamp(max=0.7 * C_MAX)[:, None]
        a_des = self.kv * (v_des - vel)
        a_des = a_des * (max_acc / a_des.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
        f = a_des + torch.tensor([0.0, 0.0, GRAVITY], device=pos.device)  # specific force
        b3 = rot[:, :, 2]
        c = (f * b3).sum(-1).clamp(min=0.0)
        z_des = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        rates = self.k_att * torch.einsum("bji,bj->bi", rot, torch.cross(b3, z_des, dim=-1))
        head = torch.where(vel[:, :2].norm(dim=-1, keepdim=True) > 0.3, vel[:, :2], v_des[:, :2])
        err = torch.atan2(head[:, 1], head[:, 0]) - torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        rates[:, 2] = self.k_yaw * torch.atan2(torch.sin(err), torch.cos(err))
        rates = rates / s.sqrt()[:, None]  # canonical -> physical body rates
        max_rate = torch.tensor(MAX_RATE, device=pos.device)
        return torch.cat([(2 * c / C_MAX - 1)[:, None], rates / max_rate], -1).clamp(-1, 1)


MODES = {"none": TaskConfig(), "froude": TaskConfig(body_scaling="froude"),
         "froude-rate": TaskConfig(body_scaling="froude", policy_rate="scaled")}


@torch.no_grad()
def fly(bank, n, scaling, speed, seed, device, dt=0.05, max_steps=300):
    quad = QuadParams(dt=dt, substeps=max(1, round(dt / 0.01)))
    env = VecQuadEnv(bank, n, MODES[scaling], quad, max_steps=max_steps, seed=seed,
                     episode_schedule=True, embodiment=EmbodimentConfig(), start_pos_noise=0.0, start_yaw_noise=0.0)
    env.reset(map_ids=torch.arange(n, device=device) % len(bank))
    radius = env.bodies.radius.clone()
    scale = radius / env.task.cfg.drone_radius
    control_dt = env.control_dt.clone()  # of these drones (bodies are redrawn at reset)
    pilot = CanonicalPilot(env, speed=speed)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    res = {k: torch.zeros(n, dtype=torch.bool, device=device) for k in ("success", "collision", "oob", "timeout")}
    length = torch.zeros(n, device=device)
    while not done.all():
        out = env.step(pilot())
        new = (out["terminated"] | out["truncated"]) & ~done
        for k in ("success", "collision", "oob"):
            res[k] |= new & out["info"][k]
        res["timeout"] |= new & out["truncated"]
        length = torch.where(new, out["t"].float() + 1, length)
        done |= new
    seconds = length * control_dt
    return {"radius": radius.cpu(), "scale": scale.cpu(), "seconds": seconds.cpu(),
            **{k: v.cpu() for k, v in res.items()}}


def bin_table(r, bins):
    q = torch.quantile(r["radius"], torch.linspace(0, 1, bins + 1))
    rows = []
    for i in range(bins):
        m = (r["radius"] >= q[i]) & (r["radius"] <= q[i + 1])
        ok = m & r["success"]
        row = {"radius_lo": float(q[i]), "radius_hi": float(q[i + 1]), "n": int(m.sum())}
        for k in ("success", "collision", "oob", "timeout"):
            row[k] = float(r[k][m].float().mean())
        # Time to goal in metres-seconds and in canonical seconds (t / sqrt(s)): equal across bins if similar.
        row["time_s"] = float(r["seconds"][ok].mean()) if ok.any() else None
        row["time_canonical"] = float((r["seconds"][ok] / r["scale"][ok].sqrt()).mean()) if ok.any() else None
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="Forest")
    p.add_argument("--split", default="in_dist")
    p.add_argument("--drones", type=int, default=1000)
    p.add_argument("--bins", type=int, default=5)
    p.add_argument("--speeds", type=float, nargs="+", default=[2.0, 3.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--modes", nargs="+", default=["none", "froude", "froude-rate"], choices=list(MODES))
    p.add_argument("--dt", type=float, default=0.05, help="control period [s] (diagnostic)")
    p.add_argument("--max-steps", type=int, default=300, help="episode limit in env steps (diagnostic)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="runs/body_scaling_review.json")
    args = p.parse_args()

    bank = get_suite(args.suite).load_split(args.split, device=args.device)
    report = {"suite": args.suite, "split": args.split, "drones": args.drones, "results": {}}
    for scaling in args.modes:
        for speed in args.speeds:
            r = fly(bank, args.drones, scaling, speed, args.seed, args.device, args.dt, args.max_steps)
            rows = bin_table(r, args.bins)
            key = f"{scaling}/speed{speed:g}"
            report["results"][key] = {"overall_success": float(r["success"].float().mean()), "bins": rows}
            print(f"\n{key}  overall success {report['results'][key]['overall_success']:.2f}")
            print(f"{'radius [m]':>15} {'succ':>5} {'coll':>5} {'oob':>5} {'tout':>5} {'t [s]':>6} {'t/sqrt(s)':>9}")
            for row in rows:
                ts = "-" if row["time_s"] is None else f"{row['time_s']:.1f}"
                tc = "-" if row["time_canonical"] is None else f"{row['time_canonical']:.1f}"
                print(f"{row['radius_lo']:6.3f}-{row['radius_hi']:6.3f}  {row['success']:5.2f} {row['collision']:5.2f} "
                      f"{row['oob']:5.2f} {row['timeout']:5.2f} {ts:>6} {tc:>9}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
