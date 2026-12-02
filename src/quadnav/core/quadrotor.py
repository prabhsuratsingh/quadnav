"""
Batched quadrotor rigid-body dynamics driven by collective thrust + body rates.

Internal simulator state, x [N, 13]:  p(3) v(3) q(4, wxyz, body->world) w(3, body rates)
State seen by the learned model, s [N, 15]:  p(3) v(3) rot6d(6) w(3)

rot6d is the first two columns of R, as in Zhou et al. 2019. It is continuous,
so the ensemble can predict deltas without angle wrap-around.

Action a in [-1, 1]^4:
    a[0]   -> collective thrust in [0, T_max]
    a[1:4] -> desired body rates in [-max_rate, max_rate]
An inner P-controller turns the desired rates into clamped body torques.
"""

from dataclasses import dataclass

import torch

STATE_DIM = 15
SIM_DIM = 13
ACTION_DIM = 4


@dataclass
class QuadParams:
    mass: float = 1.0
    inertia: tuple = (0.008, 0.008, 0.014)
    gravity: float = 9.81
    thrust_to_weight: float = 2.5
    max_rate: tuple = (6.0, 6.0, 3.0)
    rate_kp: tuple = (20.0, 20.0, 10.0)
    max_torque: tuple = (0.5, 0.5, 0.15)
    drag: float = 0.2  # linear drag coefficient [N s / m]
    dt: float = 0.05  # control period
    substeps: int = 5

    @property
    def max_thrust(self):
        return self.thrust_to_weight * self.mass * self.gravity

    @property
    def hover_action(self):
        return 2.0 / self.thrust_to_weight - 1.0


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

    def action_to_command(self, action):
        a = action.clamp(-1.0, 1.0)
        thrust = (a[..., 0] + 1.0) * 0.5 * self.p.max_thrust
        rates = a[..., 1:4] * self.max_rate
        return thrust, rates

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

        half = 0.5 * w * dt
        angle = torch.linalg.vector_norm(half, dim=-1, keepdim=True)
        axis_sin = torch.where(angle > 1e-9, torch.sin(angle) / angle.clamp(min=1e-9), torch.ones_like(angle))
        dq = torch.cat([torch.cos(angle), half * axis_sin], dim=-1)
        q = quat_mul(q, dq)
        q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)

        return torch.cat([pos, vel, q, w], dim=-1)

    def step(self, x, action):
        """x [N, 13], action [N, 4] -> x' [N, 13] after one control period."""
        thrust, rates_des = self.action_to_command(action)
        dt = self.p.dt / self.p.substeps
        for _ in range(self.p.substeps):
            x = self._substep(x, thrust, rates_des, dt)
        return x

    def hover_state(self, n, position=None, yaw=None):
        x = torch.zeros(n, SIM_DIM, device=self.device)
        x[:, 6] = 1.0
        if position is not None:
            x[:, 0:3] = position
        if yaw is not None:
            x[:, 6:10] = yaw_quat(yaw)
        return x
