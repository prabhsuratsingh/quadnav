"""
Dynamics configurations: physical presets, domain randomization, sensor noise,
action latency and wind, bundled as a `Dynamics` that quadnav.make and the suites take.

Every option is off by default: `Dynamics()` is the v1 dynamics. See docs/DYNAMICS.md
for the model, the sources of the preset parameters, and what is not modelled.
"""

from dataclasses import asdict, dataclass, field, replace

from quadnav.core.quadrotor import QuadParams


@dataclass(frozen=True)
class Randomization:
    """
    Per-episode multiplicative ranges (lo, hi) on the nominal parameters, drawn
    uniformly at every reset. `thrust` scales the motors' maximum thrust (the thrust
    coefficient); `mass` does not change the motors, so a heavier drone hovers at a
    higher thrust action.
    """

    mass: tuple = (1.0, 1.0)
    inertia: tuple = (1.0, 1.0)
    thrust: tuple = (1.0, 1.0)
    drag: tuple = (1.0, 1.0)
    motor_tau: tuple = (1.0, 1.0)

    def ranges(self):
        return {k: tuple(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class SensorNoise:
    """
    Zero-mean Gaussian noise, drawn independently at every step, on what the policy
    observes. Position noise moves the observed goal vector; rays are cast from the
    true pose and their ranges are perturbed. A dropped ray returns no hit (max range).
    The reward and terminations always use the true state.
    """

    pos: float = 0.0  # m
    vel: float = 0.0  # m/s
    att: float = 0.0  # rad, rotation about a random axis
    rate: float = 0.0  # rad/s
    ray: float = 0.0  # m
    ray_dropout: float = 0.0  # probability per ray and step

    @property
    def active(self):
        return any(v > 0 for v in asdict(self).values())


@dataclass(frozen=True)
class Wind:
    """
    Air velocity = a mean wind drawn per episode (horizontal, uniform direction,
    speed uniform in `speed`) + gusts, an Ornstein-Uhlenbeck process per axis with
    stationary std `gust_std` (scaled by `vertical` on z) and correlation time
    `gust_tau`. It acts through drag on the velocity relative to the air.
    """

    speed: tuple = (0.0, 0.0)  # m/s
    gust_std: float = 0.0  # m/s
    gust_tau: float = 1.0  # s
    vertical: float = 0.3


@dataclass(frozen=True)
class Dynamics:
    """Everything about the drone's motion and sensing that is not the task."""

    quad: QuadParams = field(default_factory=QuadParams)
    randomization: Randomization = None
    sensor_noise: SensorNoise = None
    wind: Wind = None
    action_latency: float = 0.0  # s between choosing an action and the motors receiving it

    def env_kwargs(self):
        """Keyword arguments for VecQuadEnv."""
        return {"quad_params": self.quad, "randomization": self.randomization, "sensor_noise": self.sensor_noise,
                "wind": self.wind, "action_latency": self.action_latency}

    @property
    def is_default(self):
        return self == Dynamics()


# ---------------------------------------------------------------------------
# Physical presets. Sources and assumptions: docs/DYNAMICS.md.
# ---------------------------------------------------------------------------

def _crazyflie():
    mass, g, twr, arm = 0.027, 9.81, 2.25, 0.0397
    kf, km = 3.16e-10, 7.94e-12  # thrust and torque per rpm^2 (gym-pybullet-drones cf2x.urdf)
    f_max = twr * mass * g / 4
    # Rotor drag (drag_coeff * sum of rotor speeds in rad/s), linearized at hover: kept for z.
    hover_rads = 4 * (mass * g / 4 / kf) ** 0.5 * 2 * 3.141592653589793 / 60
    # Horizontal drag identified from NanoBench flights (scripts/validate_flight_data.py):
    # 0.0167 N s/m at the flown 40.85 g, scaled to the stock drone's hover rotor speed.
    drag_xy = 0.0136
    return QuadParams(
        mass=mass, inertia=(1.4e-5, 1.4e-5, 2.17e-5), gravity=g, thrust_to_weight=twr,
        max_rate=(10.0, 10.0, 5.0), rate_kp=(20.0, 20.0, 10.0),
        max_torque=(2 ** 0.5 * arm * f_max, 2 ** 0.5 * arm * f_max, 2 * km / kf * f_max),
        drag=(drag_xy, drag_xy, 10.311e-7 * hover_rads),
        arm_length=arm, torque_coeff=km / kf, motor_tau=0.03,
    )


def _fpv5():
    mass, g, twr, arm, c = 0.752, 9.81, 4.5, 0.12, 0.016
    f_max = twr * mass * g / 4
    return QuadParams(
        mass=mass, inertia=(0.0025, 0.0021, 0.0043), gravity=g, thrust_to_weight=twr,
        max_rate=(10.0, 10.0, 6.0), rate_kp=(20.0, 20.0, 10.0),
        max_torque=(2 ** 0.5 * arm * f_max, 2 ** 0.5 * arm * f_max, 2 * c * f_max),
        drag=(0.25, 0.25, 0.15), arm_length=arm, torque_coeff=c, motor_tau=0.033,
    )


def _hummingbird():
    # AscTec Hummingbird as modelled in RotorS (Furrer et al. 2016, ethz-asl/rotors_simulator,
    # rotors_description/urdf/hummingbird.xacro): mass, inertia, arm, motor constant kf (thrust =
    # kf w^2), moment constant (yaw torque per newton), max rotor speed, rotor drag coefficient
    # (drag = c_d * w * v, per rotor, perpendicular to the rotor axis) and the motor time constants.
    mass, g, arm = 0.68, 9.81, 0.17
    kf, c_moment, w_max, c_drag = 8.54858e-06, 0.016, 838.0, 8.06428e-05
    f_max = kf * w_max ** 2  # 6.003 N per motor
    twr = 4 * f_max / (mass * g)  # 3.60
    hover_w = (mass * g / 4 / kf) ** 0.5  # 441.7 rad/s
    drag_xy = 4 * c_drag * hover_w  # rotor drag linearized at hover: 0.142 N s/m; RotorS has no axial drag
    tau = 0.5 * (0.0125 + 0.025)  # RotorS spins up with 12.5 ms and down with 25 ms; QuadNav's lag is symmetric
    kp = 0.6 / tau  # assumed, like the other presets: k_p * tau = 0.6
    return QuadParams(
        mass=mass, inertia=(0.007, 0.007, 0.012), gravity=g, thrust_to_weight=twr,
        max_rate=(10.0, 10.0, 5.0), rate_kp=(kp, kp, 0.5 * kp),
        max_torque=(2 ** 0.5 * arm * f_max, 2 ** 0.5 * arm * f_max, 2 * c_moment * f_max),
        drag=(drag_xy, drag_xy, 0.0), arm_length=arm, torque_coeff=c_moment, motor_tau=tau,
    )


CRAZYFLIE = _crazyflie()
FPV5 = _fpv5()
HUMMINGBIRD = _hummingbird()

# A moderate set of disturbances for sim-to-real-minded training (assumed values, not identified).
REALISTIC_RANDOMIZATION = Randomization(mass=(0.9, 1.1), inertia=(0.85, 1.15), thrust=(0.9, 1.1), drag=(0.7, 1.3),
                                        motor_tau=(0.7, 1.3))
REALISTIC_NOISE = SensorNoise(pos=0.02, vel=0.05, att=0.02, rate=0.05, ray=0.03, ray_dropout=0.01)
REALISTIC_WIND = Wind(speed=(0.0, 2.0), gust_std=0.5, gust_tau=1.0)
REALISTIC_LATENCY = 0.02


def realistic(dyn: Dynamics, motor_tau=0.03):
    """`dyn` plus the realistic disturbances (and a motor lag if its body has none)."""
    quad = dyn.quad if dyn.quad.motor_tau > 0 else replace(dyn.quad, motor_tau=motor_tau)
    return replace(dyn, quad=quad, randomization=REALISTIC_RANDOMIZATION, sensor_noise=REALISTIC_NOISE,
                   wind=REALISTIC_WIND, action_latency=REALISTIC_LATENCY)


_BODIES = {"default": Dynamics(), "crazyflie": Dynamics(CRAZYFLIE), "fpv5": Dynamics(FPV5),
           "hummingbird": Dynamics(HUMMINGBIRD)}
PRESETS = {**_BODIES, **{f"{k}-realistic": realistic(v) for k, v in _BODIES.items()}}


def get_dynamics(d=None) -> Dynamics:
    """A Dynamics from a preset name, a Dynamics, a QuadParams, or None (the default)."""
    if d is None:
        return Dynamics()
    if isinstance(d, Dynamics):
        return d
    if isinstance(d, QuadParams):
        return Dynamics(d)
    if d not in PRESETS:
        raise ValueError(f"unknown dynamics preset {d!r}; presets: {sorted(PRESETS)}")
    return PRESETS[d]


def dynamics_name(d: Dynamics):
    """The preset name of a Dynamics, or "custom"."""
    return next((k for k, v in PRESETS.items() if v == d), "custom")
