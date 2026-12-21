"""
Measure the dynamics presets and check them against the numbers they were built from.

    python -m scripts.validate_dynamics            # markdown table, as in docs/DYNAMICS.md
    python -m scripts.validate_dynamics --json out.json

Everything is measured by simulation: hover drift, the motor step response (63 % rise
time), the body-rate step response (10-90 % rise time, overshoot), the maximum vertical
acceleration and the horizontal speed limit set by drag at 30 degrees of tilt.
These are consistency checks of the model against its sources. The comparison with
measured Crazyflie flight data is scripts/validate_flight_data.py.
"""

import argparse
import json
import math
from dataclasses import replace

import torch

from quadnav import QuadParams, Quadrotor, get_dynamics

BODIES = {name: get_dynamics(name).quad for name in ("default", "crazyflie", "fpv5", "hummingbird")}
# Published reference values: (quantity, value, source).
REFERENCES = {
    "crazyflie": ("hover rpm per motor", 14468.429, "Genesis CF2X model (hover_rpm), from the same kf"),
    "fpv5": ("max static thrust [N]", 33.0, "NeuroBEM platform, Bauersfeld et al. 2021"),
    "hummingbird": ("max static thrust [N]", 4 * 8.54858e-06 * 838.0 ** 2,
                    "RotorS hummingbird.xacro: 4 kf w_max^2, from the same constants"),
}


def fine(p):
    """Same body, 1 ms integration steps, so step responses resolve the motor lag."""
    return replace(p, dt=0.001, substeps=1)


def hover_drift(p, seconds=5.0):
    q = Quadrotor(p)
    x0 = q.hover_state(1, torch.tensor([[0.0, 0.0, 2.0]]))
    x = x0
    for _ in range(round(seconds / p.dt)):
        x = q.step(x, q.hover_command[None])
    return (x[0, :3] - x0[0, :3]).norm().item()


def motor_rise_time(p):
    """Time for the motors to cover 63 % of a hover -> full thrust step (rotor mode)."""
    pr = fine(replace(p, action_mode="rotor"))
    if pr.motor_tau == 0:
        return 0.0
    q = Quadrotor(pr)
    x = q.hover_state(1)
    f0, f1 = x[0, 13].item(), pr.max_thrust / 4
    for k in range(1, 2000):
        x = q.step(x, torch.ones(1, 4))
        if (x[0, 13].item() - f0) / (f1 - f0) >= 1 - math.exp(-1):
            return k * pr.dt
    return float("nan")


def rate_step(p, frac=0.5, seconds=1.0):
    """Roll-rate step to frac * max_rate at hover thrust: (10-90 % rise time, overshoot, final rate)."""
    pf = fine(p)
    q = Quadrotor(pf)
    target = frac * pf.max_rate[0]
    a = torch.tensor([[pf.hover_action, frac, 0.0, 0.0]])
    x, rates = q.hover_state(1), []
    for _ in range(round(seconds / pf.dt)):
        x = q.step(x, a)
        rates.append(x[0, 10].item())
    t10 = next(i for i, r in enumerate(rates) if r >= 0.1 * target)
    t90 = next((i for i, r in enumerate(rates) if r >= 0.9 * target), None)
    rise = (t90 - t10) * pf.dt if t90 is not None else float("nan")
    return rise, max(0.0, max(rates) / target - 1), rates[-1]


def max_vertical_acc(p):
    return p.max_thrust / p.mass - p.gravity


def speed_limit(p, tilt_deg=30.0):
    """Steady horizontal speed at a constant tilt with altitude held: m g tan(tilt) = k_x v."""
    kx = p.drag[0] if isinstance(p.drag, (tuple, list)) else p.drag
    return p.mass * p.gravity * math.tan(math.radians(tilt_deg)) / kx


def reference_check(name, p):
    if name not in REFERENCES:
        return None
    what, ref, src = REFERENCES[name]
    if name == "crazyflie":
        value = math.sqrt(p.mass * p.gravity / 4 / 3.16e-10)
    else:
        value = p.max_thrust
    return {"quantity": what, "model": value, "reference": ref, "error": value / ref - 1, "source": src}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    rows = {}
    for name, p in BODIES.items():
        rise, overshoot, final = rate_step(p)
        rows[name] = {
            "mass_kg": p.mass, "thrust_to_weight": p.thrust_to_weight, "hover_action": p.hover_action,
            "hover_drift_m_5s": hover_drift(p), "motor_tau_s": p.motor_tau, "motor_rise_63_s": motor_rise_time(p),
            "rate_rise_10_90_s": rise, "rate_overshoot": overshoot, "rate_final_over_target": final / (0.5 * p.max_rate[0]),
            "max_vertical_acc": max_vertical_acc(p), "speed_limit_30deg": speed_limit(p),
            "reference": reference_check(name, p),
        }
    print("| Preset | Mass | T/W | Hover action | Hover drift (5 s) | Motor tau / measured 63 % | "
          "Roll-rate rise 10-90 % | Overshoot | Max vertical acc | Speed at 30 deg tilt |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, r in rows.items():
        print(f"| {name} | {r['mass_kg']:.3f} kg | {r['thrust_to_weight']:.2f} | {r['hover_action']:+.3f} "
              f"| {r['hover_drift_m_5s'] * 1000:.2f} mm | {r['motor_tau_s'] * 1000:.0f} / {r['motor_rise_63_s'] * 1000:.0f} ms "
              f"| {r['rate_rise_10_90_s'] * 1000:.0f} ms | {r['rate_overshoot'] * 100:.1f} % "
              f"| {r['max_vertical_acc']:.1f} m/s2 | {r['speed_limit_30deg']:.1f} m/s |")
    print()
    for name, r in rows.items():
        ref = r["reference"]
        if ref:
            print(f"{name}: {ref['quantity']}: model {ref['model']:.3f}, reference {ref['reference']:.3f} "
                  f"({ref['error'] * 100:+.2f} %), {ref['source']}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
