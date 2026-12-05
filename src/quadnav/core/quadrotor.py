"""
Batched quadrotor rigid-body dynamics.

Internal simulator state, x [N, sim_dim]:  p(3) v(3) q(4, wxyz, body->world) w(3, body rates)
    and, with a motor model, the four motor thrusts f(4) [N]: sim_dim = 13 or 17.
State seen by the learned model, s [N, 15]:  p(3) v(3) rot6d(6) w(3)

rot6d is the first two columns of R, as in Zhou et al. 2019. It is continuous,
so the ensemble can predict deltas without angle wrap-around.

Action a in [-1, 1]^4, two modes (QuadParams.action_mode):
    "ctbr" (default), collective thrust and body rates:
        a[0]   -> collective thrust in [0, T_max]
        a[1:4] -> desired body rates in [-max_rate, max_rate]
        An inner P-controller turns the desired rates into clamped body torques.
    "rotor", individual motor thrusts:
        a[i]   -> thrust command of motor i in [0, T_max / 4]

Motor model (on when motor_tau > 0 or action_mode == "rotor"): the commanded
thrust and torques are allocated to the four motors of an X frame, clipped to
[0, T_max / 4], and each motor follows its command with a first-order lag:
    f' = (f_cmd - f) / motor_tau
Motor layout (x forward, y left, z up; arm = distance from the center to a motor):
    0: front-left (+x, +y), spins CCW      1: rear-left (-x, +y), spins CW
    2: rear-right (-x, -y), spins CCW      3: front-right (+x, -y), spins CW
A CCW rotor produces a CW (negative z) reaction torque: tau_z = torque_coeff * sum(-s_i f_i).

Drag acts on the velocity relative to the air (wind): a scalar `drag` is isotropic,
a 3-tuple is per body axis. Without a motor model, randomization or wind, step()
runs the original v1 code path, unchanged.
"""

import math
from dataclasses import dataclass

import torch

STATE_DIM = 15
SIM_DIM = 13
ACTION_DIM = 4
ACTION_MODES = ("ctbr", "rotor")
MOTOR_SPIN = (1.0, -1.0, 1.0, -1.0)  # +1 = CCW seen from above


@dataclass
class QuadParams:
    mass: float = 1.0
    inertia: tuple = (0.008, 0.008, 0.014)
    gravity: float = 9.81
    thrust_to_weight: float = 2.5
    max_rate: tuple = (6.0, 6.0, 3.0)
    rate_kp: tuple = (20.0, 20.0, 10.0)
    max_torque: tuple = (0.5, 0.5, 0.15)
    drag: float = 0.2  # linear drag [N s / m]: a scalar (isotropic) or a 3-tuple (body x, y, z)
    dt: float = 0.05  # control period
    substeps: int = 5
    # Motors (used by the motor model only).
    arm_length: float = 0.17  # center to motor [m]
    torque_coeff: float = 0.016  # yaw reaction torque per newton of thrust [m]
    motor_tau: float = 0.0  # first-order motor time constant [s]; 0 = thrust changes instantly
    action_mode: str = "ctbr"

    def __post_init__(self):
        if self.action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}, got {self.action_mode!r}")
        if self.motor_tau < 0:
            raise ValueError("motor_tau must be >= 0")

    @property
    def max_thrust(self):
        return self.thrust_to_weight * self.mass * self.gravity

    @property
    def hover_action(self):
        """The thrust action that hovers (a[0] in ctbr mode, every a[i] in rotor mode)."""
        return 2.0 / self.thrust_to_weight - 1.0

    @property
    def hover_command(self):
        """The full 4-D action that hovers, level and at rest."""
        h = self.hover_action
        return (h, h, h, h) if self.action_mode == "rotor" else (h, 0.0, 0.0, 0.0)

    @property
    def motor_model(self):
        return self.motor_tau > 0 or self.action_mode == "rotor"

    @property
    def sim_dim(self):
        return SIM_DIM + 4 if self.motor_model else SIM_DIM


def mixer_matrix(arm_length, torque_coeff):
    """[4, 4] matrix A with (T, tau_x, tau_y, tau_z) = A @ f for the motor layout above."""
    r = arm_length / math.sqrt(2.0)
    xs, ys = (r, -r, -r, r), (r, r, -r, -r)
    return torch.tensor([
        [1.0, 1.0, 1.0, 1.0],
        list(ys),  # tau_x = sum y_i f_i
        [-x for x in xs],  # tau_y = -sum x_i f_i
        [-torque_coeff * s for s in MOTOR_SPIN],
    ], dtype=torch.float64)


# ---------------------------------------------------------------------------
# Rotation utilities.
# ---------------------------------------------------------------------------

def quat_to_rot(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def rot_to_quat(r):
    """Rotation matrices [..., 3, 3] -> unit quaternions [..., 4] (wxyz). Shepperd's method."""
    m = r
    tr = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    # Four candidate solutions, each well conditioned when its pivot is largest.
    cands = torch.stack(
        [
            torch.stack([1 + tr, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1),
            torch.stack([m[..., 2, 1] - m[..., 1, 2], 1 + 2 * m[..., 0, 0] - tr, m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0]], -1),
            torch.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0], 1 + 2 * m[..., 1, 1] - tr, m[..., 1, 2] + m[..., 2, 1]], -1),
            torch.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 + 2 * m[..., 2, 2] - tr], -1),
        ],
        dim=-2,
    )  # [..., 4, 4]
    pivots = torch.stack([tr, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], -1)
    best = pivots.argmax(-1)
    q = cands.gather(-2, best[..., None, None].expand(*best.shape, 1, 4)).squeeze(-2)
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def yaw_quat(yaw):
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], dim=-1)


def axis_angle_quat(v):
    """Rotation vectors [..., 3] (axis * angle) -> unit quaternions [..., 4]."""
    half = 0.5 * v
    angle = torch.linalg.vector_norm(half, dim=-1, keepdim=True)
    axis_sin = torch.where(angle > 1e-9, torch.sin(angle) / angle.clamp(min=1e-9), torch.ones_like(angle))
    return torch.cat([torch.cos(angle), half * axis_sin], dim=-1)


def rot_to_6d(r):
    return torch.cat([r[..., :, 0], r[..., :, 1]], dim=-1)


def rot6d_to_rot(d6):
    """Gram-Schmidt. Columns of the result are (b1, b2, b1 x b2)."""
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = a1 / torch.linalg.vector_norm(a1, dim=-1, keepdim=True).clamp(min=1e-8)
    a2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = a2 / torch.linalg.vector_norm(a2, dim=-1, keepdim=True).clamp(min=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def orthonormalize_state(s):
    """Project the rot6d part of model states back onto SO(3)."""
    r = rot6d_to_rot(s[..., 6:12])
    return torch.cat([s[..., :6], rot_to_6d(r), s[..., 12:15]], dim=-1)


def sim_to_state(x):
    return torch.cat([x[..., 0:6], rot_to_6d(quat_to_rot(x[..., 6:10])), x[..., 10:13]], dim=-1)


def state_to_sim(s):
    return torch.cat([s[..., 0:6], rot_to_quat(rot6d_to_rot(s[..., 6:12])), s[..., 12:15]], dim=-1)


def state_rot(s):
    return rot6d_to_rot(s[..., 6:12])


# ---------------------------------------------------------------------------
# Dynamics.
# ---------------------------------------------------------------------------

# Per-env parameter scales accepted by Quadrotor.step (see quadnav.core.dynamics.Randomization).
SCALE_KEYS = ("mass", "inertia", "thrust", "drag", "motor_tau")


class Quadrotor:
    def __init__(self, params: QuadParams = QuadParams(), device="cpu"):
        self.p = params
        self.device = torch.device(device)
        t = lambda v: torch.tensor(v, dtype=torch.float32, device=self.device)
        self.J = t(params.inertia)
        self.max_rate = t(params.max_rate)
        self.rate_kp = t(params.rate_kp)
        self.max_torque = t(params.max_torque)
        self.g = t([0.0, 0.0, -params.gravity])
        self.sim_dim = params.sim_dim
        self.hover_command = t(params.hover_command)
        self.drag_iso = not isinstance(params.drag, (tuple, list))
        self.drag = t(params.drag if not self.drag_iso else [params.drag] * 3)
        mix = mixer_matrix(params.arm_length, params.torque_coeff)
        self.mix = mix.float().to(self.device)
        self.mix_inv = torch.linalg.inv(mix).float().to(self.device)
        # The original v1 path: no motor model, isotropic drag, no wind, no randomization.
        self.simple = not params.motor_model and self.drag_iso

    def action_to_command(self, action):
        a = action.clamp(-1.0, 1.0)
        thrust = (a[..., 0] + 1.0) * 0.5 * self.p.max_thrust
        rates = a[..., 1:4] * self.max_rate
        return thrust, rates

    # -- the original v1 dynamics ---------------------------------------
    def _substep(self, x, thrust, rates_des, dt):
        pos, vel, q, w = x[..., 0:3], x[..., 3:6], x[..., 6:10], x[..., 10:13]
        rot = quat_to_rot(q)

        acc = rot[..., :, 2] * (thrust / self.p.mass)[..., None] + self.g - self.p.drag / self.p.mass * vel
        vel = vel + acc * dt
        pos = pos + vel * dt

        jw = self.J * w
        gyro = torch.cross(w, jw, dim=-1)
        torque = self.J * self.rate_kp * (rates_des - w) + gyro
        torque = torch.maximum(torch.minimum(torque, self.max_torque), -self.max_torque)
        w = w + (torque - gyro) / self.J * dt

        q = _integrate_quat(q, w, dt)
        return torch.cat([pos, vel, q, w], dim=-1)

    # -- the general dynamics -------------------------------------------
    def _coeffs(self, n, scale):
        """Per-env physical coefficients, each [N, 1] or [N, 3]."""
        one = torch.ones(n, 1, device=self.device)
        s = lambda k: scale[k].reshape(n, 1).float() if scale is not None and k in scale else one
        p = self.p
        h = p.dt / p.substeps
        tau = p.motor_tau * s("motor_tau")
        return {
            "mass": p.mass * s("mass"),
            "J": self.J * s("inertia"),
            "f_max": p.max_thrust / 4.0 * s("thrust"),  # nominal motors; mass scaling does not change them
            "drag": self.drag * s("drag"),
            "alpha": torch.where(tau > 0, -torch.expm1(-h / tau.clamp(min=1e-9)), one),  # exact first-order step
        }

    def _general_substep(self, x, a, c, wind, dt):
        p = self.p
        pos, vel, q, w = x[..., 0:3], x[..., 3:6], x[..., 6:10], x[..., 10:13]
        rot = quat_to_rot(q)
        J = c["J"]
        gyro = torch.cross(w, J * w, dim=-1)

        if p.action_mode == "rotor":
            f_cmd = (a + 1.0) * 0.5 * c["f_max"]
        else:
            thrust = (a[..., 0:1] + 1.0) * 0.5 * 4.0 * c["f_max"]
            torque = J * self.rate_kp * (a[..., 1:4] * self.max_rate - w) + gyro
            torque = torch.maximum(torch.minimum(torque, self.max_torque), -self.max_torque)
            if p.motor_model:
                f_cmd = torch.cat([thrust, torque], -1) @ self.mix_inv.T
        if p.motor_model:
            f_cmd = torch.minimum(f_cmd.clamp(min=0.0), c["f_max"])
            f = x[..., 13:17]
            f = f + c["alpha"] * (f_cmd - f)
            wrench = f @ self.mix.T
            thrust, torque = wrench[..., 0:1], wrench[..., 1:4]

        v_air = vel if wind is None else vel - wind
        if self.drag_iso:
            f_drag = c["drag"] * v_air
        else:  # per body axis: R diag(k) R^T v
            f_drag = torch.einsum("nij,nj->ni", rot, c["drag"] * torch.einsum("nji,nj->ni", rot, v_air))
        acc = rot[..., :, 2] * (thrust / c["mass"]) + self.g - f_drag / c["mass"]
        vel = vel + acc * dt
        pos = pos + vel * dt
        w = w + (torque - gyro) / J * dt
        q = _integrate_quat(q, w, dt)
        out = [pos, vel, q, w] + ([f] if p.motor_model else [])
        return torch.cat(out, dim=-1)

    def step(self, x, action, scale=None, wind=None):
        """
        One control period. x [N, sim_dim]; action [N, 4], or [substeps, N, 4] for a
        command that changes within the period (action latency).
        scale: optional dict of per-env parameter multipliers [N] (keys in SCALE_KEYS).
        wind: optional air velocity [N, 3] in the world frame.
        """
        dt = self.p.dt / self.p.substeps
        if self.simple and scale is None and wind is None and action.dim() == 2:
            thrust, rates_des = self.action_to_command(action)
            for _ in range(self.p.substeps):
                x = self._substep(x, thrust, rates_des, dt)
            return x
        c = self._coeffs(x.shape[0], scale)
        for j in range(self.p.substeps):
            a = (action[j] if action.dim() == 3 else action).clamp(-1.0, 1.0)
            x = self._general_substep(x, a, c, wind, dt)
        return x

    def hover_state(self, n, position=None, yaw=None, mass_scale=None, thrust_scale=None):
        """Level and at rest; motors (if modelled) at the thrust that hovers, within their limits."""
        x = torch.zeros(n, self.sim_dim, device=self.device)
        x[:, 6] = 1.0
        if position is not None:
            x[:, 0:3] = position
        if yaw is not None:
            x[:, 6:10] = yaw_quat(yaw)
        if self.p.motor_model:
            f = torch.full((n,), self.p.mass * self.p.gravity / 4.0, device=self.device)
            f_max = torch.full_like(f, self.p.max_thrust / 4.0)
            if mass_scale is not None:
                f = f * mass_scale
            if thrust_scale is not None:
                f_max = f_max * thrust_scale
            x[:, 13:17] = torch.minimum(f, f_max)[:, None]
        return x


def _integrate_quat(q, w, dt):
    half = 0.5 * w * dt
    angle = torch.linalg.vector_norm(half, dim=-1, keepdim=True)
    axis_sin = torch.where(angle > 1e-9, torch.sin(angle) / angle.clamp(min=1e-9), torch.ones_like(angle))
    dq = torch.cat([torch.cos(angle), half * axis_sin], dim=-1)
    q = quat_mul(q, dq)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
