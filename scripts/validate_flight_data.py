"""
Check the Crazyflie model against real flight data (NanoBench, Crazyflie 2.1, Vicon).

    python -m scripts.validate_flight_data --download            # fetch the 12 flights used (about 50 MB)
    python -m scripts.validate_flight_data                       # identify, replay, print the report
    python -m scripts.validate_flight_data --plot runs/flight_check.png --json runs/flight_check.json

Data: NanoBench (Syed et al. 2026, https://github.com/syediu/nanobench, BSD-3-Clause),
172 flights of a stock brushed Crazyflie 2.1 carrying Vicon markers and a charging
deck (40.85 g instead of 27 g), logged at 100 Hz: motor PWM, battery voltage, IMU and
Vicon pose, velocity and angular velocity. The flights used here are downloaded to
--data (default: ../datasets/nanobench next to the repo), outside the repository.

Two parts:
1. Identification by least squares on the logged signals. The thrust slope, the input
   delay and motor lag, and the roll and pitch torque gains come from the multisine
   excitation flight (fitted on rep 1, scored on rep 2); linear drag from four flights,
   scored on two others.
2. Replay through quadnav's own `Quadrotor` (rotor mode, the flown mass and the
   identified gains): start from the measured state, feed the logged motor commands
   open loop and compare the predicted body rates 0.1 s later with the gyro. The model
   variants differ only in their input lag, so the replay shows which lag matches.

Preprocessing, applied equally to every model: the motor commands are band-limited to
8 Hz (above it they are not coherent with the measured motion on any flight), and their
slowly varying imbalance (below 0.5 Hz: center-of-mass offset, motors warming up,
battery sag, all held by the controller's integrator) is equalized, because an ideal
symmetric model would read it as a torque.

Motors: NanoBench numbers them M1 front-right, M2 rear-right, M3 rear-left, M4 front-left;
quadnav's order is front-left, rear-left, rear-right, front-right (= M4, M3, M2, M1).
"""

import argparse
import json
import math
import os
import urllib.request
from dataclasses import replace

import numpy as np
import torch

from quadnav import QuadParams, Quadrotor, get_dynamics

URL = "https://raw.githubusercontent.com/syediu/nanobench/main/datasets/dataset/"
SYSID_TRAIN = ["A1b_multisine_sysid_rep1"]  # the excitation flights (multisine)
SYSID_TEST = ["A1b_multisine_sysid_rep2"]
TRAIN = ["A1b_multisine_sysid_rep1", "B3_figure8_fast_rep1", "B9_trefoil_fast_rep1", "C4_battery_drain_rep1"]
TEST = ["A1b_multisine_sysid_rep2", "B11_random_waypoints_rep1"]
EXTRA = ["C4_battery_drain_rep2", "B12_staircase_climb_rep1", "B6_linear_ramp_rep1", "B2_circle_fast_rep1",
         "B8_star_fast_rep1", "B10_lissajous_fast_rep1"]
FLIGHTS = TRAIN + TEST + EXTRA

MASS = 0.04085  # flown mass [kg] (NanoBench paper)
STOCK_MASS = 0.027
G = 9.81
DT = 0.01  # NanoBench time base
TO_QUADNAV = [3, 2, 1, 0]  # quadnav motor i = NanoBench column TO_QUADNAV[i]
ROLL = np.array([-1.0, -1.0, 1.0, 1.0])  # sign of each NanoBench motor's roll torque (left = +)
PITCH = np.array([-1.0, 1.0, 1.0, -1.0])  # and pitch torque (front = -)
DELAYS = [0, 1, 2, 3, 4, 5, 6]  # samples (10 ms)
TAUS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
POWERS = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
MOTOR_BAND_HZ = 8.0
TRIM_HZ = 0.5


# ---------------------------------------------------------------------------
# Data.
# ---------------------------------------------------------------------------

def download(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    for name in FLIGHTS:
        for suffix in (".csv", "_metadata.yaml"):
            path = os.path.join(data_dir, name + suffix)
            if not os.path.exists(path):
                print(f"downloading {name + suffix}")
                urllib.request.urlretrieve(URL + name + suffix, path)
    lic = os.path.join(data_dir, "LICENSE")
    if not os.path.exists(lic):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/syediu/nanobench/main/LICENSE", lic)


def quat_rot(qw, qx, qy, qz):
    r = np.empty((len(qw), 3, 3))
    r[:, 0, 0] = 1 - 2 * (qy**2 + qz**2); r[:, 0, 1] = 2 * (qx * qy - qw * qz); r[:, 0, 2] = 2 * (qx * qz + qw * qy)
    r[:, 1, 0] = 2 * (qx * qy + qw * qz); r[:, 1, 1] = 1 - 2 * (qx**2 + qz**2); r[:, 1, 2] = 2 * (qy * qz - qw * qx)
    r[:, 2, 0] = 2 * (qx * qz - qw * qy); r[:, 2, 1] = 2 * (qy * qz + qw * qx); r[:, 2, 2] = 1 - 2 * (qx**2 + qy**2)
    return r


def sg_deriv(x, half=4):
    """Savitzky-Golay first derivative (quadratic, 9 samples, centered)."""
    k = np.arange(-half, half + 1)
    return np.convolve(x, (k / (k**2).sum() / DT)[::-1], mode="same")


def lowpass(x, cutoff, axis=0):
    """Zero-phase 2nd-order Butterworth low-pass (run forward and backward: no phase shift,
    so it does not bias the identified delay)."""
    w = math.tan(math.pi * cutoff * DT)
    k = 1.0 + math.sqrt(2.0) * w + w * w
    b0 = w * w / k
    a1, a2 = 2.0 * (w * w - 1.0) / k, (1.0 - math.sqrt(2.0) * w + w * w) / k

    def run(u):
        y = np.empty_like(u)
        y[0] = y[1] = u[0]
        for n in range(2, len(u)):
            y[n] = b0 * (u[n] + 2.0 * u[n - 1] + u[n - 2]) - a1 * y[n - 1] - a2 * y[n - 2]
        return y

    x = np.moveaxis(np.asarray(x, dtype=float), axis, 0)
    out = np.stack([run(run(c)[::-1])[::-1] for c in x.reshape(len(x), -1).T], 1).reshape(x.shape)
    return np.moveaxis(out, 0, axis)


def load(data_dir, name, trim=50):
    path = os.path.join(data_dir, name + ".csv")
    with open(path) as f:
        cols = f.readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    d = {c: a[:, i] for i, c in enumerate(cols)}
    pwm = np.stack([d[f"motor_motor_m{i}"] for i in range(1, 5)], 1)
    flying = pwm.min(1) > 20000
    idx = np.flatnonzero(flying)
    sel = np.zeros(len(pwm), bool)
    sel[idx[0] + trim: idx[-1] - trim] = True  # skip take-off and landing
    rot = quat_rot(d["qw"], d["qx"], d["qy"], d["qz"])
    vel = np.stack([d["vx"], d["vy"], d["vz"]], 1)
    gyro = np.stack([d["imu_gyro_x"], d["imu_gyro_y"], d["imu_gyro_z"]], 1)
    return {
        "name": name,
        # Motor voltage [V] (PWM duty x battery), band-limited: above about 8 Hz the logged motor
        # commands are not coherent with the measured motion on any flight (radio logging at
        # about 77 Hz, resampled to 100 Hz), so they would only add noise to fits and replays.
        "uV": lowpass(pwm.clip(min=0) / 65535.0 * d["pwr_pm_vbat"].clip(min=0)[:, None], MOTOR_BAND_HZ),
        "vbat": d["pwr_pm_vbat"],
        "sel": sel & flying,
        "pos": np.stack([d["px"], d["py"], d["pz"]], 1),
        "vel": vel,
        "quat": np.stack([d["qw"], d["qx"], d["qy"], d["qz"]], 1),
        "rot": rot,
        "v_body": np.einsum("nji,nj->ni", rot, vel),
        "acc": np.stack([d["imu_acc_x"], d["imu_acc_y"], d["imu_acc_z"]], 1) * G,  # specific force, body
        "gyro": gyro,
        "wdot": np.stack([sg_deriv(gyro[:, i]) for i in range(3)], 1),
    }


# ---------------------------------------------------------------------------
# Identification.
# ---------------------------------------------------------------------------

def lag(u, tau):
    """First-order lag with the exact discretization quadnav uses."""
    if tau <= 0:
        return u.copy()
    alpha = -math.expm1(-DT / tau)
    y = np.empty_like(u)
    y[0] = u[0]
    for k in range(1, len(u)):
        y[k] = y[k - 1] + alpha * (u[k] - y[k - 1])
    return y


def delay(x, k):
    return x if k == 0 else np.concatenate([np.repeat(x[:1], k, 0), x[:-k]], 0)


def fit(train, test, design):
    """Least squares on the train flights; returns (coefficients, test R^2, test RMSE)."""
    xs, ys = zip(*(design(f) for f in train))
    c, *_ = np.linalg.lstsq(np.concatenate(xs), np.concatenate(ys), rcond=None)
    xs, ys = zip(*(design(f) for f in test))
    x, y = np.concatenate(xs), np.concatenate(ys)
    r = y - x @ c
    return c, 1.0 - (r**2).mean() / y.var(), math.sqrt((r**2).mean())


def motor_trim(f):
    """Per-motor efficiency factors over time [T, 4] that equalize the slowly varying part
    (below TRIM_HZ) of the motor commands. The real drone balances an off-center center of
    mass and motor-to-motor differences that drift as the motors warm up and the battery
    sags; its controller's integrator follows them. An ideal symmetric model replayed open
    loop would read that balance as a torque, so it is removed; only faster changes, the
    response this check is about, remain."""
    slow = lowpass(f["uV"], TRIM_HZ)
    return slow.mean(1, keepdims=True) / np.maximum(slow, 1e-3)


def thrust_design(f, k=4, tau=0.0, power=1.0, bias=True):
    s = f["sel"]
    cols = [lag(delay(f["uV"] ** power, k).sum(1), tau), f["v_body"][:, 2]] + ([np.ones(len(s))] if bias else [])
    return np.stack(cols, 1)[s], MASS * f["acc"][s, 2]


def identify(flights):
    sys_tr, sys_te = [flights[n] for n in SYSID_TRAIN], [flights[n] for n in SYSID_TEST]
    train, test = [flights[n] for n in TRAIN], [flights[n] for n in TEST]
    out = {}

    # Thrust slope around hover [N per motor-volt], from the excitation flight.
    c, r2, rmse = fit(sys_tr, sys_te, thrust_design)
    hover_uV = float(np.concatenate([f["uV"][f["sel"]] for f in sys_tr]).mean())
    # Power law f = c (u V)^n through the origin: n from the same flight.
    powers = {}
    for n in POWERS:
        _, r2n, _ = fit(sys_tr, sys_te, lambda f: thrust_design(f, power=n, bias=False))
        powers[n] = r2n
    n_best = max(powers, key=powers.get)
    out["thrust"] = {"slope": c[0], "test_r2": r2, "test_rmse_mps2": rmse / MASS, "hover_uV": hover_uV,
                     "power": n_best, "power_r2": powers}
    slope = c[0]

    # Input delay and motor lag, and the roll and pitch torque gains (arm / sqrt2 / J):
    # wdot = gain * pattern . lag(delay(slope * u V)) + b, on the excitation flight.
    grid = []
    for k in DELAYS:
        for tau in TAUS:
            row = {"delay_s": k * DT, "tau_s": tau}
            for axis, pat, key in ((0, ROLL, "roll"), (1, PITCH, "pitch")):
                def design(f):
                    s = f["sel"]
                    u = lag(delay(slope * f["uV"], k) @ pat, tau)
                    return np.stack([u, np.ones(len(u))], 1)[s], f["wdot"][s, axis]
                cg, r2g, _ = fit(sys_tr, sys_te, design)
                row[f"{key}_gain"], row[f"{key}_r2"] = cg[0], r2g
            grid.append(row)
    best = max(grid, key=lambda r: r["roll_r2"] + r["pitch_r2"])
    near = [r for r in grid if r["roll_r2"] + r["pitch_r2"] > best["roll_r2"] + best["pitch_r2"] - 0.02]
    out["lag"] = {"best": best, "grid": grid,
                  "total_lag_range_s": [min(r["delay_s"] + r["tau_s"] for r in near),
                                        max(r["delay_s"] + r["tau_s"] for r in near)]}

    # Linear drag in the body frame (rotor drag dominates at these speeds), from all training flights.
    drag = []
    for axis in (0, 1):
        def design(f):
            s = f["sel"]
            return np.stack([f["v_body"][:, axis], np.ones(len(s))], 1)[s], MASS * f["acc"][s, axis]
        cd, r2d, _ = fit(train, test, design)
        drag.append({"d": -cd[0], "test_r2": r2d})
    out["drag"] = drag
    return out


def motor_thrusts(f, slope):
    """Per-motor thrust [N], linearized at the flight's own hover: the level makes the mean
    thrust match the mean measured specific force, the slope comes from identification."""
    s = f["sel"]
    level = MASS * f["acc"][s, 2].mean() / 4.0
    return level + slope * (f["uV"] - f["uV"][s].mean())


# ---------------------------------------------------------------------------
# Replay through quadnav's Quadrotor.
# ---------------------------------------------------------------------------

F_MAX = 0.25  # N per motor in the replay model, above any logged thrust


def flown_params(ident, motor_tau, arm=0.0397):
    """quadnav QuadParams for the flown drone, in rotor mode, stepping at the data's 100 Hz."""
    best = ident["lag"]["best"]
    r = arm / math.sqrt(2.0)
    jx, jy = r / best["roll_gain"], r / best["pitch_gain"]
    d = ident["drag"]
    return QuadParams(
        mass=MASS, inertia=(jx, jy, 1.55 * jx),  # Jz: yaw is barely excited in these flights; stock ratio
        gravity=G, thrust_to_weight=4 * F_MAX / (MASS * G), drag=(d[0]["d"], d[1]["d"], 0.0),
        dt=DT, substeps=1, arm_length=arm,
        torque_coeff=-0.0251,  # the Crazyflie's propellers spin opposite to quadnav's default layout
        motor_tau=motor_tau, action_mode="rotor",
    )


def replay(p, f, delay_steps, horizon, stride=5):
    """Open-loop rollouts of `horizon` steps from every `stride`-th sample, compared with the data."""
    q = Quadrotor(p)
    f_cmd = delay(f["thrust"][:, TO_QUADNAV], delay_steps)
    f_motor = np.stack([lag(f_cmd[:, i], p.motor_tau) for i in range(4)], 1)  # the model's own motor state
    sel = f["sel"]
    starts = np.array([k for k in range(0, len(sel) - horizon, stride) if sel[k: k + horizon + 1].all()])
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    x = torch.cat([t(f["pos"][starts]), t(f["vel"][starts]), t(f["quat"][starts]), t(f["gyro"][starts]),
                   t(f_motor[starts])], 1)
    for h in range(horizon):
        x = q.step(x, 2.0 * t(f_cmd[starts + h]) / F_MAX - 1.0)
    end = starts + horizon
    sq = lambda e: float((e**2).sum())
    return {
        "rate": sq(x[:, 10:12].numpy() - f["gyro"][end, :2]), "rate_hold": sq(f["gyro"][starts, :2] - f["gyro"][end, :2]),
        "n": len(starts), "trace": (starts, x[:, 10:13].numpy()),
    }


def pooled(rs, key, dims):
    return math.sqrt(sum(r[key] for r in rs) / (dims * sum(r["n"] for r in rs)))


def variants(ident):
    best = ident["lag"]["best"]
    cf, real = get_dynamics("crazyflie"), get_dynamics("crazyflie-realistic")
    return {
        "no lag": (0.0, 0),
        f"`crazyflie` (tau {cf.quad.motor_tau * 1000:.0f} ms)": (cf.quad.motor_tau, 0),
        f"`crazyflie-realistic` (latency {real.action_latency * 1000:.0f} ms + tau {real.quad.motor_tau * 1000:.0f} ms)":
            (real.quad.motor_tau, round(real.action_latency / DT)),
        f"identified (delay {best['delay_s'] * 1000:.0f} ms + tau {best['tau_s'] * 1000:.0f} ms)":
            (best["tau_s"], round(best["delay_s"] / DT)),
    }


# ---------------------------------------------------------------------------

def main(args):
    if args.download:
        download(args.data)
    missing = [n for n in FLIGHTS if not os.path.exists(os.path.join(args.data, n + ".csv"))]
    if missing:
        raise SystemExit(f"missing flights in {args.data}: {missing[:3]}... run with --download")
    flights = {n: load(args.data, n) for n in FLIGHTS}
    trims = {}
    for n, f in flights.items():
        t = motor_trim(f)
        f["uV"] = f["uV"] * t
        trims[n] = t[f["sel"]].mean(0)
    trim = np.mean(list(trims.values()), 0)
    ident = identify(flights)
    ident["motor_trim"] = {n: t.tolist() for n, t in trims.items()}
    th, best, d = ident["thrust"], ident["lag"]["best"], ident["drag"]
    for f in flights.values():
        f["thrust"] = motor_thrusts(f, th["slope"])
    cf = get_dynamics("crazyflie").quad

    print("# Crazyflie model vs NanoBench flight data\n")
    print(f"Flown mass {MASS * 1000:.2f} g. Thrust slope, lag and torque gains: fitted on {SYSID_TRAIN[0]}, "
          f"scored on {SYSID_TEST[0]}. Drag: fitted on {', '.join(TRAIN)}, scored on {', '.join(TEST)}.\n")
    print("## Identified\n")
    spread = np.ptp(np.stack(list(trims.values())), 0)
    print(f"- Motor trim (factors M1..M4 equalizing the commands below {TRIM_HZ} Hz; mean over flights): "
          f"{np.round(trim, 3).tolist()}, spread between flights {np.round(spread, 3).tolist()}")
    hover = MASS * G / 4
    print(f"- Thrust: hover at {th['hover_uV']:.2f} V per motor (PWM duty x battery voltage). Slope around hover "
          f"{th['slope']:.4f} N/V (test R^2 {th['test_r2']:.2f}); through the origin the best power law is "
          f"f ~ (uV)^{th['power']:.1f} (test R^2 {th['power_r2'][th['power']]:.2f}).")
    lo_t = 4 * hover * 4.2 / th["hover_uV"]
    hi_t = 4 * hover * (4.2 / th["hover_uV"]) ** th["power"]
    print(f"  Max thrust at full PWM and 4.2 V: {lo_t:.2f} N (linear) to {hi_t:.2f} N (power law); "
          f"preset {cf.max_thrust:.3f} N; NanoBench reports about 0.6 N.")
    lo, hi = ident["lag"]["total_lag_range_s"]
    print(f"- Input lag: best delay {best['delay_s'] * 1000:.0f} ms + motor tau {best['tau_s'] * 1000:.0f} ms "
          f"(roll R^2 {best['roll_r2']:.2f}, pitch R^2 {best['pitch_r2']:.2f}). Delay and tau trade off; "
          f"their sum is {lo * 1000:.0f}-{hi * 1000:.0f} ms within 0.02 R^2 of the best.")
    r = cf.arm_length / math.sqrt(2.0)
    print(f"- Torque gain (arm/sqrt2 / J): roll {best['roll_gain']:.0f}, pitch {best['pitch_gain']:.0f} rad/s^2 per N "
          f"(stock preset {r / cf.inertia[0]:.0f}; the flown drone carries 14 g of markers and deck).")
    rotor = math.sqrt(STOCK_MASS / MASS)  # hover rotor speed, stock / flown
    print(f"- Drag: x {d[0]['d']:.4f}, y {d[1]['d']:.4f} N s/m (test R^2 {d[0]['test_r2']:.2f}, {d[1]['test_r2']:.2f}); "
          f"scaled to the stock drone's hover rotor speed (x{rotor:.2f}): {np.mean([d[0]['d'], d[1]['d']]) * rotor:.4f} "
          f"(preset {cf.drag[0]:.4f}).")

    groups = {"excitation (held out)": SYSID_TEST, "tracking and hover": [n for n in TEST + EXTRA if n not in SYSID_TEST]}
    print("\n## Replay through quadnav's Quadrotor (open loop, logged motor commands)\n")
    print("Roll and pitch rate RMSE [rad/s], 0.1 s ahead of the measured state.\n")
    print("| Model | " + " | ".join(groups) + " |")
    print("|---|" + "---|" * len(groups))
    results = {}
    for label, (tau, k) in variants(ident).items():
        p = flown_params(ident, tau)
        row = {}
        for g, names in groups.items():
            r = [replay(p, flights[n], k, 10) for n in names]
            row[g] = {"rate_rmse": pooled(r, "rate", 2), "hold_rmse": pooled(r, "rate_hold", 2)}
        results[label] = row
        print(f"| {label} | " + " | ".join(f"{row[g]['rate_rmse']:.3f}" for g in groups) + " |")
    print("| (baseline: the rates stay as they are) | " + " | ".join(f"{row[g]['hold_rmse']:.3f}" for g in groups) + " |")

    if args.plot:
        plot(args.plot, ident, flights[SYSID_TEST[0]])
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        ident["lag"].pop("grid")
        ident["thrust"]["power_r2"] = {str(k): v for k, v in ident["thrust"]["power_r2"].items()}
        with open(args.json, "w") as fh:
            json.dump({"identified": ident, "replay": results}, fh, indent=2, default=float)
        print(f"\nwrote {args.json}")


def plot(path, ident, f, seconds=(30.0, 34.0)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k0, k1 = int(seconds[0] / DT), int(seconds[1] / DT)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for ax, axis, name in ((axes[0], 0, "roll"), (axes[1], 1, "pitch")):
        ax.plot(np.arange(k0, k1) * DT, f["gyro"][k0:k1, axis], "k", lw=2, label="measured (gyro)")
        for label, (tau, k) in variants(ident).items():
            starts, w = replay(flown_params(ident, tau), f, k, 10, stride=1)["trace"]
            m = (starts + 10 >= k0) & (starts + 10 < k1)
            ax.plot((starts[m] + 10) * DT, w[m, axis], lw=1, label=label.replace("`", ""))
        ax.set_ylabel(f"{name} rate [rad/s]")
    axes[0].legend(fontsize=7, loc="upper right", ncol=2)
    axes[1].set_xlabel(f"time [s] ({f['name']})")
    fig.suptitle("Body rates predicted 0.1 s ahead from the logged motor commands, vs measured", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(os.path.dirname(here), "datasets", "nanobench"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--plot", default=None)
    p.add_argument("--json", default=None)
    main(p.parse_args())
