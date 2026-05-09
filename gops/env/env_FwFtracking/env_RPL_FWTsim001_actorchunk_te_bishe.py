from typing import Optional, Sequence, Tuple

import numpy as np

from gops.env.env_FwFtracking.env_RPL_FWTsim import (
    BALL_SPEED,
    ToRwheelsimSeqScanEnv,
    _circle_pos_vel,
    _line_pos_vel,
    _rounded_rect_perimeter,
    _rounded_rect_pos_vel,
    _s_curve_pos_vel,
)
from gops.env.env_gen_ocp.pyth_base import Context, ContextState


BISHE_TRAJ_TYPES = (
    "rounded_rect",
    "line_forward",
    "line_lateral",
    "line_diagonal",
    "circle",
    "s_curve",
    "ellipse",
    "hyperbola",
    "figure_eight",
    "complex",
)


def _parse_traj_type_list(value) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",")]
    else:
        items = [str(item).strip() for item in value]
    return tuple(item for item in items if item)


def _ellipse_pos_vel(t: float, speed: float = BALL_SPEED) -> Tuple[float, float, float, float]:
    a = 1.75
    b = 0.95
    omega = speed / max(0.5 * (a + b), 1e-6)
    theta = omega * t
    return (
        float(a * np.cos(theta)),
        float(b * np.sin(theta)),
        float(-a * omega * np.sin(theta)),
        float(b * omega * np.cos(theta)),
    )


def _hyperbola_pos_vel(t: float, speed: float = BALL_SPEED) -> Tuple[float, float, float, float]:
    # Bounded hyperbola-like path, not an unbounded mathematical branch.
    a = 0.95
    b = 0.42
    u_max = 1.35
    omega = speed / 1.15
    theta = omega * t
    u = u_max * np.sin(theta)
    du = u_max * omega * np.cos(theta)
    return (
        float(a * np.sinh(u)),
        float(b * (np.cosh(u) - 1.0) - 0.25),
        float(a * np.cosh(u) * du),
        float(b * np.sinh(u) * du),
    )


def _figure_eight_pos_vel(t: float, speed: float = BALL_SPEED) -> Tuple[float, float, float, float]:
    a = 1.45
    b = 0.95
    omega = speed / 1.15
    theta = omega * t
    return (
        float(a * np.sin(theta)),
        float(b * np.sin(theta) * np.cos(theta)),
        float(a * omega * np.cos(theta)),
        float(b * omega * np.cos(2.0 * theta)),
    )


def _complex_pos_vel(t: float, speed: float = BALL_SPEED) -> Tuple[float, float, float, float]:
    # Mixed-curvature path for generalization tests.
    omega = speed / 1.10
    theta = omega * t
    return (
        float(1.65 * np.sin(theta) + 0.22 * np.sin(3.0 * theta + 0.4)),
        float(0.95 * np.sin(2.0 * theta) + 0.18 * np.sin(5.0 * theta)),
        float(1.65 * omega * np.cos(theta) + 0.66 * omega * np.cos(3.0 * theta + 0.4)),
        float(1.90 * omega * np.cos(2.0 * theta) + 0.90 * omega * np.cos(5.0 * theta)),
    )


def bishe_trajectory_period(traj_type: str, t_total: float) -> float:
    traj = str(traj_type or "rounded_rect").lower()
    if traj in {"rounded_rect", "round_rect", "rect", "default"}:
        return _rounded_rect_perimeter() / BALL_SPEED
    if traj in {"circle", "circular"}:
        return 2.0 * np.pi * 1.2 / BALL_SPEED
    if traj in {"ellipse", "oval"}:
        return 2.0 * np.pi * (0.5 * (1.75 + 0.95)) / BALL_SPEED
    if traj in {"hyperbola", "hyperbolic"}:
        return 2.0 * np.pi * 1.15 / BALL_SPEED
    if traj in {"figure_eight", "eight", "lemniscate"}:
        return 2.0 * np.pi * 1.15 / BALL_SPEED
    if traj in {"complex", "complex_mix", "mixed"}:
        return 2.0 * np.pi * 1.10 / BALL_SPEED
    if traj in {"s_curve", "sine", "s"}:
        return 2.4 / BALL_SPEED
    return max(float(t_total), 1.0)


def bishe_ref_state_by_type(
    t: float, t_total: float, traj_type: str = "rounded_rect"
) -> Tuple[float, float, float, float]:
    traj = str(traj_type or "rounded_rect").lower()
    if traj in {"rounded_rect", "round_rect", "rect", "default"}:
        s = (t % (_rounded_rect_perimeter() / BALL_SPEED)) * BALL_SPEED
        return _rounded_rect_pos_vel(s)
    if traj in {"line_forward", "line_x", "straight", "straight_x"}:
        return _line_pos_vel(t, direction=(1.0, 0.0), start=(-1.8, 0.0))
    if traj in {"line_lateral", "line_y", "lateral", "straight_y"}:
        return _line_pos_vel(t, direction=(0.0, 1.0), start=(0.0, -1.8))
    if traj in {"line_diagonal", "diag", "diagonal"}:
        return _line_pos_vel(t, direction=(1.0, 1.0), start=(-1.3, -1.3))
    if traj in {"circle", "circular"}:
        return _circle_pos_vel(t)
    if traj in {"s_curve", "sine", "s"}:
        return _s_curve_pos_vel(t)
    if traj in {"ellipse", "oval"}:
        return _ellipse_pos_vel(t)
    if traj in {"hyperbola", "hyperbolic"}:
        return _hyperbola_pos_vel(t)
    if traj in {"figure_eight", "eight", "lemniscate"}:
        return _figure_eight_pos_vel(t)
    if traj in {"complex", "complex_mix", "mixed"}:
        return _complex_pos_vel(t)
    raise ValueError(f"unsupported bishe traj_type: {traj_type}")


class BisheRefContext(Context):
    def __init__(self, dt: float, t_total: float, traj_type: str = "rounded_rect"):
        self.dt = dt
        self.t_total = t_total
        self.traj_type = str(traj_type or "rounded_rect")
        self.ref_time = 0.0
        self.state = ContextState(reference=np.zeros(4, dtype=np.float32), t=0)

    def reference_at(self, ref_time: float) -> Tuple[float, float, float, float]:
        return bishe_ref_state_by_type(ref_time, self.t_total, self.traj_type)

    def sample_ref_time(self, np_random) -> float:
        period = bishe_trajectory_period(self.traj_type, self.t_total)
        return float(period * np_random.uniform(0.0, 1.0))

    def reset(self, ref_time: float = 0.0, traj_type: Optional[str] = None):
        if traj_type is not None:
            self.traj_type = str(traj_type)
        self.ref_time = ref_time
        self.state = ContextState(reference=np.array(self.reference_at(self.ref_time), dtype=np.float32), t=0)
        return self.state

    def step(self):
        self.ref_time += self.dt
        self.state = ContextState(reference=np.array(self.reference_at(self.ref_time), dtype=np.float32), t=0)
        return self.state

    def get_zero_state(self):
        return ContextState(reference=np.zeros(4, dtype=np.float32), t=0)


class BisheMultiPathEnv(ToRwheelsimSeqScanEnv):
    def __init__(
        self,
        *,
        traj_type: str = "rounded_rect",
        train_traj_types: Optional[Sequence[str]] = None,
        randomize_traj_on_reset: bool = True,
        **kwargs,
    ):
        super().__init__(traj_type=traj_type, **kwargs)
        self.context = BisheRefContext(dt=self.dt, t_total=self.t_total, traj_type=traj_type)
        parsed = _parse_traj_type_list(train_traj_types) or BISHE_TRAJ_TYPES
        self.train_traj_types = parsed
        self.randomize_traj_on_reset = bool(randomize_traj_on_reset and parsed)
        self.traj_type = str(traj_type)

    def reset(self, seed=None, options=None, init_state=None, ref_time=None):
        if seed is not None:
            self.seed(seed)
        if options is not None and options.get("traj_type") is not None:
            self.context.traj_type = str(options["traj_type"])
        elif self.randomize_traj_on_reset and ref_time is None:
            self.context.traj_type = str(self.np_random.choice(self.train_traj_types))
        self.traj_type = self.context.traj_type
        return super().reset(seed=None, options=None, init_state=init_state, ref_time=ref_time)


def env_creator(**kwargs):
    kwargs.setdefault("action_horizon", 3)
    kwargs.setdefault("include_prev_plan_in_obs", True)
    kwargs.setdefault("prev_plan_obs_steps", 2)
    kwargs.setdefault("plan_shift_weight", 0.010)
    kwargs.setdefault("temporal_ensemble_alpha", 0.35)
    kwargs.setdefault("temporal_ensemble_decay", 0.50)

    kwargs.setdefault("yaw_huber_weight", 8.0)
    kwargs.setdefault("yaw_cos_weight", 4.5)
    kwargs.setdefault("yaw_progress_weight", 4.5)

    kwargs.setdefault("mode1_proto_peak_weight", 3.9)
    kwargs.setdefault("mode1_target_pen_weight", 1.55)
    kwargs.setdefault("mode1_spread_pen_weight", 0.90)
    kwargs.setdefault("mode1_speed_pen_weight", 0.30)

    kwargs.setdefault("mode1_safe_target_weight", 0.32)
    kwargs.setdefault("mode1_safe_speed_weight", 0.12)
    kwargs.setdefault("mode1_safe_steer_weight", 0.14)
    kwargs.setdefault("mode2_proto_scale", 0.55)

    kwargs.setdefault("train_traj_types", BISHE_TRAJ_TYPES)
    kwargs.setdefault("randomize_traj_on_reset", True)

    return BisheMultiPathEnv(**kwargs)
