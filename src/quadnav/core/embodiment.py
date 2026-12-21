"""
Cross-embodiment quadrotors: a sampler of physically consistent drones and a batched
step in which every env flies its own drone.

Why a separate model: `Quadrotor` holds one set of scalar parameters, and its per-env
randomization only scales five of them (mass, inertia, thrust, drag, motor lag). Arm
length, the mixer, the torque limits and the rate gains stay shared. A Crazyflie and a
5-inch quad differ in all of those, so here every parameter is a per-env tensor.

Bodies are drawn from scaling laws in the arm length L, with log-normal spread, so that
the samples look like drones that exist instead of independent uniform draws:

    mass        m   = c_m L^b_m                  (fit through the Crazyflie, the NeuroBEM
                                                  5-inch quad and a typical 450 mm frame)
    inertia     Ixx = c_I m L^2,  Izz = r_z Ixx  (geometric similarity)
    yaw torque  k   = c_k L                       (yaw-to-thrust ratio ~ prop diameter)
    drag        d   = (d/m) m,  d_z = r_d d_xy    (rotor drag, per unit mass)
    radius          = L (1 + prop overhang)       (collision sphere = half-span)

Thrust-to-weight and the motor time constant depend on the build class more than on
size, so they are drawn independently of L. Every range is an assumption to be checked
against more platforms; the two presets must fall inside the distribution
(tests/test_embodiment.py checks this).

Action interface ("mass-normalized CTBR"): the same action means the same physical
command on every drone, which is what the onboard rate loop of a real drone
(Crazyflie firmware, Betaflight, PX4) provides:

    a[0]   -> specific thrust c = (a0 + 1)/2 * C_MAX   [m/s^2], the same for all drones
    a[1:4] -> body rates a[1:4] * MAX_RATE             [rad/s]

The onboard controller turns c into thrust with the *nominal* mass and runs its rate loop
with the *nominal* inertia. Payloads and battery sag make the true values differ from the
nominal ones, so the same action then gives a different acceleration. That mismatch is
what a policy has to adapt to; it is hidden. What an operator knows about a drone (size,
nominal mass, nominal thrust-to-weight) is the known context.

The hover action is a0 = 2 g / C_MAX - 1 for every drone whose nominal mass is right.
"""

import hashlib
import math
from dataclasses import dataclass, fields

import numpy as np
import torch

from quadnav.core.quadrotor import MOTOR_SPIN, QuadParams, _integrate_quat, quat_to_rot, yaw_quat

GRAVITY = 9.81
C_MAX = 30.0  # specific thrust at a[0] = 1 [m/s^2], about 3 g
MAX_RATE = (10.0, 10.0, 5.0)  # body rates at |a| = 1 [rad/s]
SIM_DIM = 17  # p(3) v(3) q(4) w(3) motor thrusts f(4)


@dataclass(frozen=True)
class EmbodimentConfig:
    """Distribution of drones. Ranges are (lo, hi); `*_sigma` are log-normal spreads."""

    arm: tuple = (0.035, 0.25)  # center to motor [m], log-uniform: Crazyflie to a 500 mm frame
    # Mass law m = c_m L^b_m. Least squares through (L, m) = (0.0397, 0.027) Crazyflie,
    # (0.12, 0.752) NeuroBEM 5-inch, (0.225, ~1.3) typical F450 build; residual sd ~0.4.
    mass_coeff: float = 59.0
    mass_exp: float = 2.32
    mass_sigma: float = 0.4
    inertia_coeff: float = 0.27  # Ixx = c_I m L^2; presets: 0.33 (Crazyflie), 0.23 (5-inch), 0.28 (v1)
    inertia_sigma: float = 0.2
    inertia_y_ratio: tuple = (0.8, 1.0)  # Iyy / Ixx
    inertia_z_ratio: tuple = (1.4, 2.0)  # Izz / Ixx; presets 1.55, 1.72-2.05, 1.75
    thrust_to_weight: tuple = (1.8, 5.0)  # log-uniform; presets 2.25, 4.5
    motor_tau: tuple = (0.015, 0.06)  # [s], log-uniform; presets 0.030, 0.033
    drag_per_mass: tuple = (0.15, 0.7)  # horizontal drag / mass [1/s], log-uniform; presets 0.50, 0.33
    drag_z_ratio: tuple = (0.0, 0.8)  # presets 0.46, 0.60, 0 (the Hummingbird model has no axial drag)
    torque_coeff_per_arm: tuple = (0.08, 0.65)  # yaw torque per newton / arm; presets 0.63, 0.13, 0.094
    # Onboard rate loop, tuned to the motors: k_p * motor_tau, roll and pitch (yaw gain is half).
    # A P loop on a first-order motor has damping 1 / (2 sqrt(k_p tau)); presets 0.60 and 0.66.
    rate_kp_tau: tuple = (0.45, 0.8)  # damping 0.56 to 0.75
    prop_overhang: tuple = (0.4, 0.7)  # half-span = arm (1 + overhang)
    # Hidden mismatch between the true drone and what its onboard controller assumes.
    mass_mismatch: tuple = (1.0, 1.0)  # true / nominal mass (payload), log-uniform
    inertia_mismatch: tuple = (1.0, 1.0)
    thrust_mismatch: tuple = (1.0, 1.0)  # true / nominal max thrust (battery sag)
    min_true_thrust_to_weight: float = 1.3  # resample bodies that could barely hover


@dataclass
class Bodies:
    """A batch of N drones. Every field is a float tensor [N] or [N, 3] on one device."""

    arm: torch.Tensor
    radius: torch.Tensor  # collision sphere [m]
    mass: torch.Tensor  # true
    mass_nominal: torch.Tensor  # what the onboard controller assumes
    inertia: torch.Tensor  # [N, 3] true
    inertia_nominal: torch.Tensor  # [N, 3]
    f_max: torch.Tensor  # true max thrust per motor [N]
    f_max_nominal: torch.Tensor
    torque_coeff: torch.Tensor  # yaw reaction torque per newton [m]
    motor_tau: torch.Tensor  # [s]
    drag: torch.Tensor  # [N, 3] body axes [N s/m]
    rate_kp: torch.Tensor  # [N, 3]

    def __len__(self):
        return self.arm.shape[0]

    @property
    def device(self):
        return self.arm.device

    @property
    def max_torque(self):
        """[N, 3] torque limits of the onboard controller, from the nominal motors (as in the presets)."""
        f = self.f_max_nominal
        return torch.stack([math.sqrt(2) * self.arm * f, math.sqrt(2) * self.arm * f, 2 * self.torque_coeff * f], -1)

    def known_context(self):
        """[N, 4] what an operator knows, normalized: log arm, log nominal mass, nominal T/W, log radius."""
        twr = 4 * self.f_max_nominal / (self.mass_nominal * GRAVITY)
        return torch.stack([torch.log(self.arm / 0.1), torch.log(self.mass_nominal / 0.3), twr / 3.0,
                            torch.log(self.radius / 0.15)], -1)

    def hidden_params(self):
        """[N, 9] everything the policy must infer (for a privileged teacher or adaptation targets)."""
        return torch.stack([
            torch.log(self.mass / self.mass_nominal),
            torch.log(self.inertia[:, 0] / self.inertia_nominal[:, 0]),
            torch.log(self.f_max / self.f_max_nominal),
            torch.log(self.motor_tau / 0.03),
            torch.log((self.drag[:, 0] / self.mass).clamp(min=1e-3)),
            self.drag[:, 2] / self.drag[:, 0].clamp(min=1e-9),  # a plain ratio: it can be 0 (no axial drag)
            torch.log(self.torque_coeff / self.arm),
            torch.log(self.rate_kp[:, 0] * self.motor_tau / 0.6),
            torch.log(self.inertia[:, 0] / (self.mass * self.arm ** 2)),
        ], -1)

    def index(self, idx):
        return Bodies(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    @staticmethod
    def cat(parts):
        return Bodies(**{f.name: torch.cat([getattr(p, f.name) for p in parts]) for f in fields(Bodies)})

    @staticmethod
    def from_params(p: QuadParams, n=1, radius=None, device="cpu"):
        """N copies of a fixed drone, e.g. a preset (motor lag 0 becomes 1 us: effectively instant)."""
        t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=device)
        rep = lambda v: t(v).expand(n).clone() if t(v).dim() == 0 else t(v).expand(n, 3).clone()
        drag = p.drag if isinstance(p.drag, (tuple, list)) else (p.drag,) * 3
        f_max = p.max_thrust / 4
        return Bodies(
            arm=rep(p.arm_length), radius=rep(radius if radius is not None else p.arm_length * 1.55),
            mass=rep(p.mass), mass_nominal=rep(p.mass), inertia=rep(p.inertia), inertia_nominal=rep(p.inertia),
            f_max=rep(f_max), f_max_nominal=rep(f_max), torque_coeff=rep(p.torque_coeff),
            motor_tau=rep(max(p.motor_tau, 1e-6)), drag=rep(drag), rate_kp=rep(p.rate_kp),
        )


# Every random quantity of a body has its own uniform stream, so adding or reordering
# draws never shifts the others (and the env can feed them from its episode hash).
BODY_STREAMS = ("arm", "mass_a", "mass_b", "inertia_a", "inertia_b", "inertia_y", "inertia_z", "thrust_to_weight",
                "mass_mismatch", "inertia_mismatch", "thrust_mismatch", "drag", "drag_z", "motor_tau", "rate_kp_tau",
                "torque_coeff", "prop_overhang")
NUM_BODY_STREAMS = len(BODY_STREAMS)
MAX_BODY_ATTEMPTS = 8  # redraws for bodies that could barely hover; attempt k uses streams + k * NUM_BODY_STREAMS


def _draw(cfg: EmbodimentConfig, u):
    """Bodies from per-stream uniforms: u(name) -> [n] in [0, 1)."""
    def loguni(r, name):
        lo, hi = math.log(r[0]), math.log(r[1])
        return torch.exp(lo + (hi - lo) * u(name))

    def uni(r, name):
        return r[0] + (r[1] - r[0]) * u(name)

    def lognormal(sigma, name, clip=2.0):  # Box-Muller from two streams, clipped at +-clip sd
        a, b = u(name + "_a").clamp(min=1e-12), u(name + "_b")
        z = torch.sqrt(-2 * torch.log(a)) * torch.cos(2 * math.pi * b)
        return torch.exp(sigma * z.clamp(-clip, clip))

    L = loguni(cfg.arm, "arm")
    m_nom = cfg.mass_coeff * L ** cfg.mass_exp * lognormal(cfg.mass_sigma, "mass")
    ixx = cfg.inertia_coeff * m_nom * L ** 2 * lognormal(cfg.inertia_sigma, "inertia")
    j_nom = torch.stack([ixx, ixx * uni(cfg.inertia_y_ratio, "inertia_y"), ixx * uni(cfg.inertia_z_ratio, "inertia_z")], -1)
    f_nom = loguni(cfg.thrust_to_weight, "thrust_to_weight") * m_nom * GRAVITY / 4
    m = m_nom * loguni(cfg.mass_mismatch, "mass_mismatch")
    d_xy = loguni(cfg.drag_per_mass, "drag") * m
    tau = loguni(cfg.motor_tau, "motor_tau")
    kp = uni(cfg.rate_kp_tau, "rate_kp_tau") / tau
    return Bodies(
        arm=L, radius=L * (1 + uni(cfg.prop_overhang, "prop_overhang")),
        mass=m, mass_nominal=m_nom,
        inertia=j_nom * loguni(cfg.inertia_mismatch, "inertia_mismatch")[:, None], inertia_nominal=j_nom,
        f_max=f_nom * loguni(cfg.thrust_mismatch, "thrust_mismatch"), f_max_nominal=f_nom,
        torque_coeff=L * loguni(cfg.torque_coeff_per_arm, "torque_coeff"),
        motor_tau=tau,
        drag=torch.stack([d_xy, d_xy, d_xy * uni(cfg.drag_z_ratio, "drag_z")], -1),
        rate_kp=torch.stack([kp, kp, 0.5 * kp], -1),
    )


def draw_bodies(cfg: EmbodimentConfig, stream_uniform) -> Bodies:
    """
    Bodies from uniform streams: stream_uniform(j) -> [n] uniforms in [0, 1) for stream
    index j (deterministic in j). Bodies whose true thrust-to-weight is below
    cfg.min_true_thrust_to_weight are redrawn row-wise from the next block of streams;
    after MAX_BODY_ATTEMPTS the last draw is kept, with its true thrust raised to the minimum.
    """
    idx = {name: i for i, name in enumerate(BODY_STREAMS)}
    body = None
    for k in range(MAX_BODY_ATTEMPTS):
        b = _draw(cfg, lambda name: stream_uniform(k * NUM_BODY_STREAMS + idx[name]))
        if body is None:
            body = b
        else:  # replace only the rejected rows
            body = Bodies(**{f.name: torch.where(bad.view(-1, *[1] * (getattr(b, f.name).dim() - 1)),
                                                 getattr(b, f.name), getattr(body, f.name)) for f in fields(b)})
        bad = 4 * body.f_max / (body.mass * GRAVITY) < cfg.min_true_thrust_to_weight
        if not bad.any():
            return body
    body.f_max = torch.maximum(body.f_max, cfg.min_true_thrust_to_weight * body.mass * GRAVITY / 4)
    return body


def sample_bodies(n, cfg: EmbodimentConfig = EmbodimentConfig(), generator=None, device="cpu") -> Bodies:
    """N drones from `cfg`, drawn on CPU from `generator` (a torch.Generator) and moved to `device`."""
    g = generator if generator is not None else torch.Generator().manual_seed(0)
    cache = {}

    def stream(j):
        if j not in cache:
            cache[j] = torch.rand(n, generator=g)
        return cache[j]

    b = draw_bodies(cfg, stream)
    return Bodies(**{f.name: getattr(b, f.name).to(device) for f in fields(b)})


def save_bodies(path, bodies: Bodies):
    """Write a batch of drones to a compressed .npz (one array per Bodies field)."""
    np.savez_compressed(path, **{f.name: getattr(bodies, f.name).cpu().numpy() for f in fields(Bodies)})


def load_bodies(path, device="cpu") -> Bodies:
    f = np.load(path)
    return Bodies(**{fl.name: torch.as_tensor(f[fl.name], dtype=torch.float32, device=device) for fl in fields(Bodies)})


def bodies_sha256(bodies: Bodies):
    """Hash of a batch of drones' contents (independent of file compression)."""
    h = hashlib.sha256()
    for f in fields(Bodies):
        h.update(np.ascontiguousarray(getattr(bodies, f.name).cpu().numpy()).tobytes())
    return h.hexdigest()


def fixed_bodies(p: QuadParams, n, radius=None, device="cpu") -> Bodies:
    """N copies of one drone (a preset), on `device`."""
    return Bodies.from_params(p, n, radius=radius, device=device)


# ---------------------------------------------------------------------------
# Dynamics: every env its own drone.
# ---------------------------------------------------------------------------

def hover_action():
    return 2 * GRAVITY / C_MAX - 1


def hover_state(bodies: Bodies, position=None, yaw=None):
    """[N, SIM_DIM]: level (heading `yaw`), at rest, motors at the true hover thrust (within their limits)."""
    n = len(bodies)
    x = torch.zeros(n, SIM_DIM, device=bodies.device)
    x[:, 6] = 1.0
    if position is not None:
        x[:, 0:3] = position
    if yaw is not None:
        x[:, 6:10] = yaw_quat(yaw)
    x[:, 13:17] = torch.minimum(bodies.mass * GRAVITY / 4, bodies.f_max)[:, None]
    return x


def _mix(bodies):
    """Per-env X-frame mixer A [N, 4, 4], (T, tau) = A f, and its analytic inverse."""
    n, dev = len(bodies), bodies.device
    r = bodies.arm / math.sqrt(2)
    k = bodies.torque_coeff
    xs = torch.tensor([1.0, -1.0, -1.0, 1.0], device=dev)  # sign of each motor's x (times r)
    ys = torch.tensor([1.0, 1.0, -1.0, -1.0], device=dev)
    s = torch.tensor(MOTOR_SPIN, device=dev)
    A = torch.stack([torch.ones(n, 4, device=dev), r[:, None] * ys, -r[:, None] * xs, -k[:, None] * s], 1)
    # Rows of A are orthogonal with squared norms (4, 4r^2, 4r^2, 4k^2): A^-1 = A^T diag(1/norms).
    norms = torch.stack([torch.full_like(r, 4.0), 4 * r ** 2, 4 * r ** 2, 4 * k ** 2], -1)
    return A, A.transpose(1, 2) / norms[:, None, :]


class EmbodiedQuadrotor:
    """Batched dynamics with per-env bodies, in the mass-normalized CTBR interface."""

    def __init__(self, dt=0.05, substeps=5):
        self.dt, self.substeps = dt, substeps

    def step(self, x, action, bodies: Bodies, wind=None, dt=None):
        """
        One control period. x [N, 17]; action [N, 4] or [substeps, N, 4]; wind [N, 3] or None.
        dt: per-env control period [N] (each env integrates `substeps` steps of dt / substeps), or
        None for self.dt in every env.
        """
        dev = x.device
        if dt is None:
            h = self.dt / self.substeps
            alpha = -torch.expm1(-h / bodies.motor_tau)[:, None]
        else:
            h = (dt / self.substeps)[:, None]  # [N, 1]
            alpha = -torch.expm1(-h / bodies.motor_tau[:, None])
        A, A_inv = _mix(bodies)
        g = torch.tensor([0.0, 0.0, -GRAVITY], device=dev)
        max_rate = torch.tensor(MAX_RATE, device=dev)
        J, J_nom = bodies.inertia, bodies.inertia_nominal
        tmax = bodies.max_torque
        for j in range(self.substeps):
            a = (action[j] if action.dim() == 3 else action).clamp(-1.0, 1.0)
            pos, vel, q, w, f = x[:, 0:3], x[:, 3:6], x[:, 6:10], x[:, 10:13], x[:, 13:17]
            rot = quat_to_rot(q)
            # Onboard controller: nominal mass and inertia.
            thrust_cmd = (a[:, 0:1] + 1.0) * 0.5 * C_MAX * bodies.mass_nominal[:, None]
            torque_cmd = J_nom * bodies.rate_kp * (a[:, 1:4] * max_rate - w) + torch.cross(w, J_nom * w, dim=-1)
            torque_cmd = torch.maximum(torch.minimum(torque_cmd, tmax), -tmax)
            f_cmd = torch.einsum("nij,nj->ni", A_inv, torch.cat([thrust_cmd, torque_cmd], -1))
            f_cmd = torch.minimum(f_cmd.clamp(min=0.0), bodies.f_max[:, None])  # true motors
            f = f + alpha * (f_cmd - f)
            wrench = torch.einsum("nij,nj->ni", A, f)
            thrust, torque = wrench[:, 0:1], wrench[:, 1:4]
            # Physics: true mass, inertia and drag (per body axis, on the air-relative velocity).
            v_air = vel if wind is None else vel - wind
            f_drag = torch.einsum("nij,nj->ni", rot, bodies.drag * torch.einsum("nji,nj->ni", rot, v_air))
            acc = rot[:, :, 2] * thrust / bodies.mass[:, None] + g - f_drag / bodies.mass[:, None]
            vel = vel + acc * h
            pos = pos + vel * h
            w = w + (torque - torch.cross(w, J * w, dim=-1)) / J * h
            q = _integrate_quat(q, w, h)
            x = torch.cat([pos, vel, q, w, f], -1)
        return x


def to_quadrotor_action(action, p: QuadParams):
    """
    The `Quadrotor` (ctbr) action that commands the same thrust and rates as `action` in the
    mass-normalized interface, for a drone `p`. Needs p.max_rate == MAX_RATE.
    """
    thrust = (action[..., 0:1] + 1.0) * 0.5 * C_MAX * p.mass
    a0 = 2 * thrust / p.max_thrust - 1
    rates = action[..., 1:4] * torch.tensor(MAX_RATE, device=action.device) / torch.tensor(p.max_rate, device=action.device)
    return torch.cat([a0, rates], -1)