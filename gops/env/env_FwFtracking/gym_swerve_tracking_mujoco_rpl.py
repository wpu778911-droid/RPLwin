from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gym
import numpy as np
from gym import spaces
from gym.utils import seeding

try:
    import mujoco
except Exception as exc:  # pragma: no cover - handled when env is constructed.
    mujoco = None
    _MUJOCO_IMPORT_ERROR = exc
else:
    _MUJOCO_IMPORT_ERROR = None

from gops.env.env_FwFtracking.env_RPL_FWTsim import (
    BALL_SPEED,
    STEER_LIMIT,
    STEER_RATE_MAX,
    WHEEL_ACC_MAX,
    WHEEL_ORDER,
    WHEEL_POS,
    _rounded_rect_perimeter,
    compute_scan_follow_target,
    get_ref_state_by_type,
    wrap_to_pi,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_XML_PATH = REPO_ROOT / "mujoco_xml" / "chassis_car_sim_swerve_mpc_robot_calibrated.xml"

WHEEL_RADIUS = 0.12
STEER_JOINTS = {
    "FR": "steer_fr",
    "RR": "steer_rr",
    "RL": "steer_rl",
    "FL": "steer_fl",
}
DRIVE_JOINTS = {
    "FR": "drive_fr",
    "RR": "drive_rr",
    "RL": "drive_rl",
    "FL": "drive_fl",
}
STEER_ACTUATORS = {
    "FR": "act_steer_fr",
    "RR": "act_steer_rr",
    "RL": "act_steer_rl",
    "FL": "act_steer_fl",
}
DRIVE_ACTUATORS = {
    "FR": "act_drive_fr",
    "RR": "act_drive_rr",
    "RL": "act_drive_rl",
    "FL": "act_drive_fl",
}


def clip(x: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(x, low), high)


def huber_loss(x: float, delta: float = 0.25) -> float:
    ax = abs(float(x))
    if ax <= delta:
        return 0.5 * ax * ax
    return delta * (ax - 0.5 * delta)


def world_to_body(px: float, py: float, yaw: float, xw: float, yw: float) -> Tuple[float, float]:
    dx = xw - px
    dy = yw - py
    c = np.cos(yaw)
    s = np.sin(yaw)
    xb = c * dx + s * dy
    yb = -s * dx + c * dy
    return float(xb), float(yb)


class SwerveMujocoRPLEnv(gym.Env):
    metadata = {"render.modes": ["human", "rgb_array"]}

    def __init__(
        self,
        *,
        xml_path: Optional[str] = None,
        frame_skip: int = 10,
        episode_steps: int = 800,
        follow_dist: float = 0.3,
        traj_type: str = "rounded_rect",
        reset_dist_jitter: float = 0.08,
        reset_tangential_jitter: float = 0.12,
        reset_yaw_jitter: float = 0.12,
        terminate_ball_dist: float = 3.5,
        enable_flip: bool = True,
        enable_mode_reward: bool = False,
        enable_safety_reward: bool = False,
        enable_smooth_reward: bool = True,
        enable_task_gate: bool = False,
        enable_safety_gate: bool = False,
        vel_reward_weight: float = 4.0,
        ref_along_vel_weight: float = 0.6,
        lag_growth_penalty_weight: float = 2.0,
        stall_penalty_weight: float = 0.5,
        stall_speed_threshold: float = 0.03,
        stall_error_threshold: float = 0.10,
        v_wheel_max: float = 0.35,
        w_max: float = 1.5,
        v_max: float = 0.35,
        a_max: float = 0.35,
        steer_rate_max: Optional[float] = None,
        wheel_acc_max: Optional[float] = None,
        safety_margin_ratio: float = 0.12,
        action_mode: str = "rate",
        action_horizon: int = 1,
        chunk_execute_length: Optional[int] = None,
        include_prev_plan_in_obs: bool = False,
        prev_plan_obs_steps: int = 2,
        plan_shift_weight: float = 0.0,
        gamma: float = 0.99,
        terminate_on_timeout: bool = False,
        is_render: bool = False,
        **kwargs,
    ):
        if mujoco is None:
            raise ImportError("mujoco is required for gym_swerve_tracking_mujoco_rpl") from _MUJOCO_IMPORT_ERROR

        self.xml_path = str(Path(xml_path).expanduser()) if xml_path else str(DEFAULT_XML_PATH)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        self.frame_skip = int(frame_skip)
        self.dt = float(self.model.opt.timestep * self.frame_skip)
        self.t_total = float(kwargs.get("t_total", 45.0))
        self.max_episode_steps = int(episode_steps)
        self.follow_dist = float(follow_dist)
        self.traj_type = str(traj_type)
        self.reset_dist_jitter = float(reset_dist_jitter)
        self.reset_tangential_jitter = float(reset_tangential_jitter)
        self.reset_yaw_jitter = float(reset_yaw_jitter)
        self.terminate_ball_dist = float(terminate_ball_dist)
        self.enable_flip = bool(enable_flip)
        self.enable_mode_reward = bool(enable_mode_reward)
        self.enable_safety_reward = bool(enable_safety_reward)
        self.enable_smooth_reward = bool(enable_smooth_reward)
        self.enable_task_gate = bool(enable_task_gate)
        self.enable_safety_gate = bool(enable_safety_gate)
        self.vel_reward_weight = float(vel_reward_weight)
        self.ref_along_vel_weight = float(ref_along_vel_weight)
        self.lag_growth_penalty_weight = float(lag_growth_penalty_weight)
        self.stall_penalty_weight = float(stall_penalty_weight)
        self.stall_speed_threshold = float(stall_speed_threshold)
        self.stall_error_threshold = float(stall_error_threshold)
        self.v_wheel_max = float(v_wheel_max)
        self.w_max = float(w_max)
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.steer_rate_max = STEER_RATE_MAX if steer_rate_max is None else float(steer_rate_max)
        self.wheel_acc_max = WHEEL_ACC_MAX if wheel_acc_max is None else float(wheel_acc_max)
        self.safety_margin_ratio = float(safety_margin_ratio)
        self.action_mode = str(action_mode or "rate").lower()
        if self.action_mode not in {"rate", "target"}:
            raise ValueError("action_mode must be 'rate' or 'target'.")
        self.action_horizon = int(action_horizon)
        if self.action_horizon < 1:
            raise ValueError("action_horizon must be >= 1.")
        self.action_dim_per_step = 8
        self.chunk_execute_length = (
            self.action_horizon if chunk_execute_length is None else int(chunk_execute_length)
        )
        if self.chunk_execute_length < 1 or self.chunk_execute_length > self.action_horizon:
            raise ValueError("chunk_execute_length must be in [1, action_horizon].")
        self.include_prev_plan_in_obs = bool(include_prev_plan_in_obs)
        self.prev_plan_obs_steps = int(max(0, min(prev_plan_obs_steps, self.action_horizon - 1)))
        if not self.include_prev_plan_in_obs:
            self.prev_plan_obs_steps = 0
        self.plan_shift_weight = float(plan_shift_weight)
        self.gamma = float(gamma)
        self.terminate_on_timeout = bool(terminate_on_timeout)
        self.is_render = bool(is_render)

        obs_dim = 32 + self.prev_plan_obs_steps * self.action_dim_per_step
        self.observation_space = spaces.Box(
            low=np.array([-np.inf] * obs_dim, dtype=np.float32),
            high=np.array([np.inf] * obs_dim, dtype=np.float32),
            dtype=np.float32,
        )
        if self.action_mode == "target":
            low_step = np.array([-STEER_LIMIT, -self.v_wheel_max] * 4, dtype=np.float32)
            high_step = np.array([STEER_LIMIT, self.v_wheel_max] * 4, dtype=np.float32)
        else:
            low_step = np.array([-self.steer_rate_max, -self.wheel_acc_max] * 4, dtype=np.float32)
            high_step = np.array([self.steer_rate_max, self.wheel_acc_max] * 4, dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.tile(low_step, self.action_horizon),
            high=np.tile(high_step, self.action_horizon),
            dtype=np.float32,
        )

        self._qpos_adr = self._joint_qpos_adrs(["joint_x", "joint_y", "joint_yaw"])
        self._qvel_adr = self._joint_qvel_adrs(["joint_x", "joint_y", "joint_yaw"])
        self._steer_qpos = {name: self._joint_qpos_adr(STEER_JOINTS[name]) for name in WHEEL_ORDER}
        self._drive_qvel = {name: self._joint_qvel_adr(DRIVE_JOINTS[name]) for name in WHEEL_ORDER}
        self._steer_act = {name: self._actuator_id(STEER_ACTUATORS[name]) for name in WHEEL_ORDER}
        self._drive_act = {name: self._actuator_id(DRIVE_ACTUATORS[name]) for name in WHEEL_ORDER}
        self._target_mocap_id = self._mocap_id("target_ball")
        self._follow_mocap_id = self._mocap_id("follow_ref")

        self._steer_targets = {name: 0.0 for name in WHEEL_ORDER}
        self._speed_targets = {name: 0.0 for name in WHEEL_ORDER}
        self._last_exec_action = np.zeros(8, dtype=np.float32)
        self._prev_action_seq = np.zeros((self.action_horizon, self.action_dim_per_step), dtype=np.float32)
        self._prev_action_seq_valid = False
        self._prev_ref_pos_err = 0.0
        self._prev_ref_vel_err = 0.0
        self._prev_yaw_err = 0.0
        self._prev_w_body = 0.0
        self._prev_speed_sign = np.zeros(4, dtype=np.float32)
        self._flip_counters = {name: 0 for name in WHEEL_ORDER}
        self._flip_total = 0
        self._elapsed_steps = 0
        self._ref_time = 0.0
        self._renderer = None
        self.additional_info = {}
        if self.chunk_execute_length > 1:
            self.additional_info = {
                "discount_steps": {"shape": (), "dtype": np.float32},
                "chunk_executed_steps": {"shape": (), "dtype": np.float32},
            }
        self.seed()

    def _joint_id(self, name: str) -> int:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise KeyError(f"Missing MuJoCo joint: {name}")
        return int(joint_id)

    def _joint_qpos_adr(self, name: str) -> int:
        return int(self.model.jnt_qposadr[self._joint_id(name)])

    def _joint_qvel_adr(self, name: str) -> int:
        return int(self.model.jnt_dofadr[self._joint_id(name)])

    def _joint_qpos_adrs(self, names: Sequence[str]) -> Tuple[int, ...]:
        return tuple(self._joint_qpos_adr(name) for name in names)

    def _joint_qvel_adrs(self, names: Sequence[str]) -> Tuple[int, ...]:
        return tuple(self._joint_qvel_adr(name) for name in names)

    def _actuator_id(self, name: str) -> int:
        actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator_id < 0:
            raise KeyError(f"Missing MuJoCo actuator: {name}")
        return int(actuator_id)

    def _mocap_id(self, body_name: str) -> int:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            return -1
        return int(self.model.body_mocapid[body_id])

    def seed(self, seed: Optional[int] = None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    @property
    def state(self) -> np.ndarray:
        return np.array(self._chassis_state(), dtype=np.float32)

    def _ref_state(self, t: Optional[float] = None) -> Tuple[float, float, float, float]:
        return get_ref_state_by_type(self._ref_time if t is None else float(t), self.t_total, self.traj_type)

    def _chassis_state(self) -> Tuple[float, float, float]:
        xadr, yadr, yawadr = self._qpos_adr
        return (
            float(self.data.qpos[xadr]),
            float(self.data.qpos[yadr]),
            float(wrap_to_pi(float(self.data.qpos[yawadr]))),
        )

    def _chassis_vel_world(self) -> Tuple[float, float, float]:
        vxadr, vyadr, wzadr = self._qvel_adr
        return (
            float(self.data.qvel[vxadr]),
            float(self.data.qvel[vyadr]),
            float(self.data.qvel[wzadr]),
        )

    def _wheel_steer(self, name: str) -> float:
        return float(wrap_to_pi(float(self.data.qpos[self._steer_qpos[name]])))

    def _wheel_speed(self, name: str) -> float:
        return float(self.data.qvel[self._drive_qvel[name]] * WHEEL_RADIUS)

    def _set_joint_pose(self, x: float, y: float, yaw: float) -> None:
        xadr, yadr, yawadr = self._qpos_adr
        self.data.qpos[xadr] = x
        self.data.qpos[yadr] = y
        self.data.qpos[yawadr] = yaw

    def _set_markers(self) -> None:
        bx, by, bdx, bdy = self._ref_state()
        rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, self.follow_dist)
        if self._target_mocap_id >= 0:
            self.data.mocap_pos[self._target_mocap_id] = np.array([bx, by, 0.38], dtype=np.float64)
            self.data.mocap_quat[self._target_mocap_id] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if self._follow_mocap_id >= 0:
            self.data.mocap_pos[self._follow_mocap_id] = np.array([rx, ry, 0.38], dtype=np.float64)
            self.data.mocap_quat[self._follow_mocap_id] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _apply_controls(self) -> None:
        for name in WHEEL_ORDER:
            steer_ctrl = float(np.clip(self._steer_targets[name], -STEER_LIMIT, STEER_LIMIT))
            drive_ctrl = float(np.clip(self._speed_targets[name] / WHEEL_RADIUS, -3.0, 3.0))
            self.data.ctrl[self._steer_act[name]] = steer_ctrl
            self.data.ctrl[self._drive_act[name]] = drive_ctrl

    def _action_norm(self) -> np.ndarray:
        if self.action_mode == "target":
            return np.array([STEER_LIMIT, self.v_wheel_max] * 4, dtype=np.float32)
        return np.array([self.steer_rate_max, self.wheel_acc_max] * 4, dtype=np.float32)

    def _split_action(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        expected_dim = self.action_horizon * self.action_dim_per_step
        if action.shape[0] != expected_dim:
            raise ValueError(
                f"{self.__class__.__name__} expects {expected_dim}D action, got {action.shape}"
            )
        action = clip(action, self.action_space.low, self.action_space.high)
        action_seq = action.reshape(self.action_horizon, self.action_dim_per_step)
        return action_seq, action_seq[0].copy()

    def _remaining_action_seq(self, action_seq: np.ndarray, start_idx: int) -> np.ndarray:
        tail = action_seq[start_idx:]
        if tail.shape[0] >= self.action_horizon:
            return tail[: self.action_horizon]
        pad = np.repeat(tail[-1:, :], self.action_horizon - tail.shape[0], axis=0)
        return np.concatenate([tail, pad], axis=0)

    def _resolve_action_targets(self, action_exec: np.ndarray) -> Tuple[int, np.ndarray]:
        flip_count = 0
        resolved = np.asarray(action_exec, dtype=np.float32).copy()
        for i, name in enumerate(WHEEL_ORDER):
            if self.action_mode == "target":
                steer = float(resolved[2 * i])
                speed = float(resolved[2 * i + 1])
            else:
                steer = self._steer_targets[name] + float(resolved[2 * i]) * self.dt
                speed = self._speed_targets[name] + float(resolved[2 * i + 1]) * self.dt
            speed = float(np.clip(speed, -self.v_wheel_max, self.v_wheel_max))
            steer, speed, flipped = self._maybe_flip(name, steer, speed)
            flip_count += int(flipped)
            self._steer_targets[name] = steer
            self._speed_targets[name] = speed
            if self.action_mode == "target":
                resolved[2 * i] = steer
                resolved[2 * i + 1] = speed
        return flip_count, resolved

    def _simulate_one_control_interval(self) -> None:
        self._apply_controls()
        for _ in range(self.frame_skip):
            self._set_markers()
            mujoco.mj_step(self.model, self.data)

    def _maybe_flip(self, name: str, steer: float, speed: float) -> Tuple[float, float, bool]:
        if not self.enable_flip:
            return float(np.clip(wrap_to_pi(steer), -STEER_LIMIT, STEER_LIMIT)), speed, False

        steer = float(np.clip(wrap_to_pi(steer), -STEER_LIMIT, STEER_LIMIT))
        margin = np.deg2rad(5.0)
        near_limit = abs(steer) > (STEER_LIMIT - margin)
        cooldown_steps = int(max(1.0, 0.3 / self.dt))
        can_flip = self._flip_counters[name] == 0
        if can_flip and near_limit:
            self._flip_counters[name] = cooldown_steps
            steer = float(np.clip(wrap_to_pi(steer + np.pi), -STEER_LIMIT, STEER_LIMIT))
            return steer, -speed, True
        if self._flip_counters[name] > 0:
            self._flip_counters[name] -= 1
        return steer, speed, False

    def _split_body_vel(self) -> Tuple[float, float, float]:
        _, _, yaw = self._chassis_state()
        vx_w, vy_w, wz = self._chassis_vel_world()
        c = np.cos(yaw)
        s = np.sin(yaw)
        vx_b = float(c * vx_w + s * vy_w)
        vy_b = float(-s * vx_w + c * vy_w)
        return vx_b, vy_b, float(wz)

    def _task_geometry(self) -> Dict[str, float]:
        px, py, yaw = self._chassis_state()
        bx, by, bdx, bdy = self._ref_state()
        speed = float(np.hypot(bdx, bdy))
        if speed > 1e-6:
            ux, uy = bdx / speed, bdy / speed
        else:
            ux, uy = 1.0, 0.0
        rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, self.follow_dist)
        x_r_body, y_r_body = world_to_body(px, py, yaw, rx, ry)
        x_b_body, y_b_body = world_to_body(px, py, yaw, bx, by)
        c = np.cos(yaw)
        s = np.sin(yaw)
        vx_w, vy_w, wz = self._chassis_vel_world()
        v_ref_bx = float(c * bdx + s * bdy)
        v_ref_by = float(-s * bdx + c * bdy)
        v_cur_bx = float(c * vx_w + s * vy_w)
        v_cur_by = float(-s * vx_w + c * vy_w)
        ref_pos_err = float(np.hypot(x_r_body, y_r_body) / max(self.follow_dist, 1e-6))
        ref_vel_err = float(np.hypot(v_cur_bx - v_ref_bx, v_cur_by - v_ref_by) / max(self.v_max, 1e-6))
        yaw_face = float(np.arctan2(by - py, bx - px))
        yaw_err = float(wrap_to_pi(yaw - yaw_face))
        return {
            "bx": float(bx),
            "by": float(by),
            "bdx": float(bdx),
            "bdy": float(bdy),
            "rx": float(rx),
            "ry": float(ry),
            "ux": float(ux),
            "uy": float(uy),
            "x_B_body": float(x_b_body),
            "y_B_body": float(y_b_body),
            "x_R_body": float(x_r_body),
            "y_R_body": float(y_r_body),
            "v_ref_bx": v_ref_bx,
            "v_ref_by": v_ref_by,
            "v_cur_bx": v_cur_bx,
            "v_cur_by": v_cur_by,
            "wz": float(wz),
            "ref_pos_err": ref_pos_err,
            "ref_vel_err": ref_vel_err,
            "yaw_face": yaw_face,
            "yaw_err": yaw_err,
        }

    def _future_ref_preview_body(self, steps: int = 3) -> np.ndarray:
        px, py, yaw = self._chassis_state()
        preview = []
        for k in range(1, steps + 1):
            bx, by, bdx, bdy = self._ref_state(self._ref_time + k * self.dt)
            rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, self.follow_dist)
            xr, yr = world_to_body(px, py, yaw, rx, ry)
            preview.extend([xr, yr])
        return np.array(preview, dtype=np.float32)

    def _compute_wheel_metrics(self) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        vx_b, vy_b, wz = self._split_body_vel()
        slip = []
        util = []
        margins = []
        vmax = max(self.v_wheel_max, 1e-6)
        for name in WHEEL_ORDER:
            x_i, y_i = WHEEL_POS[name]
            steer = self._wheel_steer(name)
            wheel_vx = vx_b - wz * y_i
            wheel_vy = vy_b + wz * x_i
            slip_i = (-np.sin(steer) * wheel_vx + np.cos(steer) * wheel_vy) / vmax
            util_i = abs(self._wheel_speed(name)) / vmax
            margin_i = (STEER_LIMIT - abs(steer)) / max(STEER_LIMIT, 1e-6)
            slip.append(float(slip_i))
            util.append(float(util_i))
            margins.append(float(margin_i))
        vx_for_slip = vx_b if abs(vx_b) >= 1e-6 else 1e-6
        sideslip = float(np.arctan2(vy_b, vx_for_slip))
        return (
            np.array(slip, dtype=np.float32),
            np.array(util, dtype=np.float32),
            sideslip,
            np.array(margins, dtype=np.float32),
        )

    def _get_obs(self) -> np.ndarray:
        _, _, yaw = self._chassis_state()
        geom = self._task_geometry()
        preview_body = self._future_ref_preview_body(steps=3)
        _, _, _, margins = self._compute_wheel_metrics()
        wheel_feats = []
        for i, name in enumerate(WHEEL_ORDER):
            steer = self._wheel_steer(name)
            speed = self._wheel_speed(name)
            wheel_feats.extend(
                [
                    np.cos(steer),
                    np.sin(steer),
                    speed / max(self.v_wheel_max, 1e-6),
                    margins[i],
                ]
            )

        prev_plan_feats = []
        if self.prev_plan_obs_steps > 0:
            if self._prev_action_seq_valid:
                tail = self._prev_action_seq[1 : 1 + self.prev_plan_obs_steps]
            else:
                tail = np.zeros((0, self.action_dim_per_step), dtype=np.float32)
            if tail.shape[0] < self.prev_plan_obs_steps:
                pad = np.zeros(
                    (self.prev_plan_obs_steps - tail.shape[0], self.action_dim_per_step),
                    dtype=np.float32,
                )
                tail = np.vstack([tail, pad])
            tail_norm = tail / np.maximum(self._action_norm(), 1e-6)
            prev_plan_feats = np.clip(tail_norm, -1.0, 1.0).reshape(-1).tolist()

        obs = np.array(
            [
                geom["x_B_body"],
                geom["y_B_body"],
                geom["x_R_body"],
                geom["y_R_body"],
                wrap_to_pi(yaw - geom["yaw_face"]),
                geom["v_ref_bx"],
                geom["v_ref_by"],
                geom["v_cur_bx"],
                geom["v_cur_by"],
                geom["wz"],
                *preview_body.tolist(),
                *wheel_feats,
                *prev_plan_feats,
            ],
            dtype=np.float32,
        )
        return obs

    def _mode_reward(self, margins: np.ndarray, slip: np.ndarray) -> Tuple[float, Dict[str, float]]:
        geom = self._task_geometry()
        tangent = np.array([geom["v_ref_bx"], geom["v_ref_by"]], dtype=np.float32)
        tan_norm = np.linalg.norm(tangent)
        if tan_norm < 1e-6:
            tangent = np.array([1.0, 0.0], dtype=np.float32)
        else:
            tangent = tangent / tan_norm
        steer_angles = np.array([self._wheel_steer(n) for n in WHEEL_ORDER], dtype=np.float32)
        speeds = np.array([self._wheel_speed(n) / max(self.v_wheel_max, 1e-6) for n in WHEEL_ORDER], dtype=np.float32)
        steer_vecs = np.stack([np.cos(steer_angles), np.sin(steer_angles)], axis=1)
        align = float(np.mean(steer_vecs @ tangent))
        consistency = float(np.mean(steer_vecs @ np.mean(steer_vecs, axis=0)))
        speed_consistency = float(np.mean((speeds - np.mean(speeds)) ** 2))
        mode_raw = 0.9 * align + 1.5 * consistency - 1.8 * speed_consistency

        task_gate = 1.0
        if self.enable_task_gate:
            pos_gate = float(np.clip(1.0 - geom["ref_pos_err"] / 0.30, 0.0, 1.0))
            yaw_gate = float(np.clip(1.0 - abs(geom["yaw_err"]) / 0.18, 0.0, 1.0))
            task_gate = float(0.15 + 0.85 * pos_gate * yaw_gate)

        safety_gate = 1.0
        if self.enable_safety_gate:
            margin_gate = float(np.clip((float(np.min(margins)) - 0.08) / 0.32, 0.0, 1.0))
            slip_gate = float(np.clip(1.0 - float(np.sqrt(np.mean(slip**2))) / 0.35, 0.0, 1.0))
            safety_gate = float(0.20 + 0.80 * margin_gate * slip_gate)

        steer_usage = float(np.mean(np.abs(steer_angles) / max(STEER_LIMIT, 1e-6)))
        r_mode = 0.28 * task_gate * safety_gate * mode_raw - 0.10 * steer_usage**2
        return float(r_mode), {
            "reward_mode": float(r_mode),
            "mode_raw": float(mode_raw),
            "mode_task_gate": float(task_gate),
            "mode_safety_gate": float(safety_gate),
            "mode_align": float(align),
        }

    def _compute_reward(
        self,
        action_seq: np.ndarray,
        action_exec: np.ndarray,
        flip_count: int,
        *,
        update_cache: bool = True,
    ) -> Tuple[float, Dict[str, float]]:
        geom = self._task_geometry()
        pos_err = float(geom["ref_pos_err"])
        vel_err = float(geom["ref_vel_err"])
        yaw_err = float(abs(geom["yaw_err"]))
        r_pos = -7.5 * huber_loss(pos_err, delta=0.30)
        r_vel = -self.vel_reward_weight * huber_loss(vel_err, delta=0.20)
        r_yaw = -5.5 * huber_loss(yaw_err, delta=0.08) - 3.0 * (1.0 - np.cos(yaw_err))
        r_prog = (
            1.2 * (self._prev_ref_pos_err - pos_err)
            + 0.4 * (self._prev_ref_vel_err - vel_err)
            + 3.0 * (abs(self._prev_yaw_err) - yaw_err)
        )
        ref_speed = float(np.hypot(geom["bdx"], geom["bdy"]))
        if ref_speed > 1e-6:
            along_vel = (geom["v_cur_bx"] * geom["v_ref_bx"] + geom["v_cur_by"] * geom["v_ref_by"]) / (
                ref_speed * max(self.v_max, 1e-6)
            )
        else:
            along_vel = 0.0
        r_along = self.ref_along_vel_weight * float(np.clip(along_vel, -1.0, 1.0))
        lag_growth = max(0.0, pos_err - self._prev_ref_pos_err)
        r_lag = -self.lag_growth_penalty_weight * lag_growth
        speed_now = float(np.hypot(geom["v_cur_bx"], geom["v_cur_by"]))
        stalled = speed_now < self.stall_speed_threshold and pos_err > self.stall_error_threshold
        r_stall = -self.stall_penalty_weight if stalled else 0.0
        r_task = r_pos + r_vel + r_yaw + r_prog + r_along + r_lag + r_stall

        slip, _, sideslip, margins = self._compute_wheel_metrics()
        r_mode, mode_terms = self._mode_reward(margins, slip) if self.enable_mode_reward else (0.0, {"reward_mode": 0.0})

        near_penalty = float(np.sum(np.square(np.clip(0.2 - margins, 0.0, None))))
        slip_rms = float(np.sqrt(np.mean(slip**2)))
        outward_penalty = 0.0
        thr = 1.0 - self.safety_margin_ratio
        for i, name in enumerate(WHEEL_ORDER):
            steer = self._wheel_steer(name)
            cmd_steer = float(action_exec[2 * i])
            if self.action_mode == "target":
                outward = abs(cmd_steer) > abs(steer) and steer * cmd_steer > 0.0
                if abs(steer) > thr * STEER_LIMIT and outward:
                    outward_penalty += abs(cmd_steer - steer) / max(STEER_LIMIT, 1e-6)
            else:
                if abs(steer) > thr * STEER_LIMIT and steer * cmd_steer > 0.0:
                    outward_penalty += abs(cmd_steer) / max(self.steer_rate_max, 1e-6)
        cur_sign = np.array([np.sign(self._wheel_speed(n)) for n in WHEEL_ORDER], dtype=np.float32)
        sign_changed = (cur_sign != 0.0) & (self._prev_speed_sign != 0.0) & (cur_sign != self._prev_speed_sign)
        reverse_penalty = float(np.sum(sign_changed.astype(np.float32)))
        side_penalty = float(sideslip**2 + 0.5 * np.mean(slip**2))
        r_safe = (
            -0.45 * near_penalty
            -0.25 * outward_penalty
            -0.6 * float(flip_count)
            -0.05 * reverse_penalty
            -0.12 * side_penalty
        ) if self.enable_safety_reward else 0.0

        act_norm = self._action_norm()
        action_n = action_exec / np.maximum(act_norm, 1e-6)
        delta_n = (action_exec - self._last_exec_action) / np.maximum(act_norm, 1e-6)
        seq_pen = 0.0
        for k in range(action_seq.shape[0] - 1):
            ak = action_seq[k] / np.maximum(act_norm, 1e-6)
            ak1 = action_seq[k + 1] / np.maximum(act_norm, 1e-6)
            seq_pen += float(np.sum((ak1 - ak) ** 2))
        plan_shift_pen = 0.0
        if self.plan_shift_weight > 0.0 and self._prev_action_seq_valid and action_seq.shape[0] > 1:
            prev_tail = self._prev_action_seq[1:]
            curr_head = action_seq[:-1]
            n_shift = min(prev_tail.shape[0], curr_head.shape[0])
            for k in range(n_shift):
                weight = 1.0 if k == 0 else 0.5
                prev_k = prev_tail[k] / np.maximum(act_norm, 1e-6)
                curr_k = curr_head[k] / np.maximum(act_norm, 1e-6)
                plan_shift_pen += float(weight * np.sum((curr_k - prev_k) ** 2))
        _, _, wz = self._chassis_vel_world()
        yaw_acc = (wz - self._prev_w_body) / max(self.dt, 1e-6)
        r_smooth = (
            -0.012 * float(np.sum(action_n**2))
            -0.015 * float(np.sum(delta_n**2))
            -0.008 * float(seq_pen)
            -self.plan_shift_weight * float(plan_shift_pen)
            -0.004 * float((wz / max(self.w_max, 1e-6)) ** 2 + 0.2 * yaw_acc**2)
        ) if self.enable_smooth_reward else 0.0

        total = float(r_task + r_mode + r_safe + r_smooth)
        terms = {
            "reward_task": float(r_task),
            "reward_pos": float(r_pos),
            "reward_vel": float(r_vel),
            "reward_yaw": float(r_yaw),
            "reward_progress": float(r_prog),
            "reward_along_vel": float(r_along),
            "reward_lag": float(r_lag),
            "reward_stall": float(r_stall),
            "reward_safe": float(r_safe),
            "reward_smooth": float(r_smooth),
            "ref_pos_error": float(pos_err),
            "ref_vel_error": float(vel_err),
            "yaw_error": float(yaw_err),
            "min_margin": float(np.min(margins)),
            "slip_rms": float(slip_rms),
            "seq_action_pen": float(seq_pen),
            "plan_shift_pen": float(plan_shift_pen),
            "flip_count": float(flip_count),
            "target_x": float(geom["bx"]),
            "target_y": float(geom["by"]),
            "follow_x": float(geom["rx"]),
            "follow_y": float(geom["ry"]),
        }
        terms.update(mode_terms)

        if update_cache:
            self._prev_ref_pos_err = pos_err
            self._prev_ref_vel_err = vel_err
            self._prev_yaw_err = yaw_err
            self._prev_speed_sign = cur_sign
            self._prev_w_body = float(wz)
            self._last_exec_action = action_exec.copy()
            self._prev_action_seq = action_seq.copy()
            self._prev_action_seq_valid = True
        return total, terms

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
        init_state: Optional[Sequence[float]] = None,
        ref_time: Optional[float] = None,
    ):
        if seed is not None:
            self.seed(seed)

        mujoco.mj_resetData(self.model, self.data)
        self._elapsed_steps = 0
        self._flip_total = 0
        self._last_exec_action = np.zeros(8, dtype=np.float32)
        self._prev_action_seq = np.zeros((self.action_horizon, self.action_dim_per_step), dtype=np.float32)
        self._prev_action_seq_valid = False
        self._prev_speed_sign = np.zeros(4, dtype=np.float32)
        self._prev_w_body = 0.0
        self._steer_targets = {name: 0.0 for name in WHEEL_ORDER}
        self._speed_targets = {name: 0.0 for name in WHEEL_ORDER}
        self._flip_counters = {name: 0 for name in WHEEL_ORDER}

        if ref_time is not None:
            self._ref_time = float(ref_time)
        else:
            if self.traj_type.lower() in {"rounded_rect", "round_rect", "rect", "default"}:
                reset_period = _rounded_rect_perimeter() / BALL_SPEED
            else:
                reset_period = self.t_total
            self._ref_time = float(self.np_random.uniform(0.0, reset_period))
        bx, by, bdx, bdy = self._ref_state()
        speed = float(np.hypot(bdx, bdy))
        if speed > 1e-6:
            ux, uy = bdx / speed, bdy / speed
        else:
            ux, uy = 1.0, 0.0
        right_normal = np.array([uy, -ux], dtype=np.float32)

        if init_state is None:
            dist0 = self.follow_dist + self.np_random.uniform(-self.reset_dist_jitter, self.reset_dist_jitter)
            tangential = self.np_random.uniform(-self.reset_tangential_jitter, self.reset_tangential_jitter)
            px0 = bx + dist0 * right_normal[0] + tangential * ux
            py0 = by + dist0 * right_normal[1] + tangential * uy
            yaw0 = np.arctan2(by - py0, bx - px0) + self.np_random.uniform(-self.reset_yaw_jitter, self.reset_yaw_jitter)
        else:
            px0, py0, yaw0 = np.asarray(init_state, dtype=np.float64).tolist()

        self._set_joint_pose(float(px0), float(py0), float(yaw0))
        self._set_markers()
        self._apply_controls()
        mujoco.mj_forward(self.model, self.data)

        geom = self._task_geometry()
        self._prev_ref_pos_err = float(geom["ref_pos_err"])
        self._prev_ref_vel_err = float(geom["ref_vel_err"])
        self._prev_yaw_err = float(abs(geom["yaw_err"]))
        obs = self._get_obs()
        info = self._get_info({"reset_ref_time": float(self._ref_time)})
        if self.chunk_execute_length > 1:
            info["discount_steps"] = np.float32(1.0)
            info["chunk_executed_steps"] = np.float32(0.0)
        return obs, info

    def step(self, action: np.ndarray):
        action_seq, _ = self._split_action(action)
        total_reward = 0.0
        done = False
        final_terms: Dict[str, float] = {}
        term_sums: Dict[str, float] = {}
        executed_steps = 0

        for chunk_idx in range(self.chunk_execute_length):
            action_exec = action_seq[chunk_idx].copy()
            remaining_action_seq = self._remaining_action_seq(action_seq, chunk_idx)
            flip_count, resolved_action = self._resolve_action_targets(action_exec)

            self._simulate_one_control_interval()
            self._ref_time += self.dt
            self._elapsed_steps += 1
            self._flip_total += int(flip_count)
            self._set_markers()

            reward, terms = self._compute_reward(
                remaining_action_seq,
                resolved_action,
                flip_count,
                update_cache=True,
            )
            out_of_range = self._out_of_range()
            timeout = self._elapsed_steps >= self.max_episode_steps
            done = bool(out_of_range or (self.terminate_on_timeout and timeout))
            total_reward += (self.gamma ** chunk_idx) * float(reward)
            final_terms = terms
            executed_steps += 1
            for key, value in terms.items():
                term_sums[key] = term_sums.get(key, 0.0) + float(value)
            if done:
                break

        if executed_steps > 1:
            final_terms = {key: value / executed_steps for key, value in term_sums.items()}
        obs = self._get_obs()
        info = self._get_info(final_terms)
        if self.chunk_execute_length > 1:
            info["discount_steps"] = np.float32(executed_steps if executed_steps > 0 else 1.0)
            info["chunk_executed_steps"] = np.float32(executed_steps)
            info["chunk_execute_length"] = int(self.chunk_execute_length)
            info["chunk_reward_discount"] = float(self.gamma)
        info["TimeLimit.truncated"] = False
        if self.is_render:
            self.render()
        return obs, float(total_reward), done, info

    def _out_of_range(self) -> bool:
        px, py, _ = self._chassis_state()
        bx, by, _, _ = self._ref_state()
        dist_to_ball = float(np.hypot(px - bx, py - by))
        return bool(dist_to_ball > self.terminate_ball_dist)

    def _get_info(self, extra: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        x, y, yaw = self._chassis_state()
        vx, vy, wz = self._chassis_vel_world()
        info = {
            "x": float(x),
            "y": float(y),
            "yaw": float(yaw),
            "vx": float(vx),
            "vy": float(vy),
            "wz": float(wz),
            "elapsed_steps": int(self._elapsed_steps),
            "ref_time": float(self._ref_time),
            "flip_total": int(self._flip_total),
            "TimeLimit.truncated": False,
        }
        for name in WHEEL_ORDER:
            key = name.lower()
            info[f"steer_{key}"] = float(self._wheel_steer(name))
            info[f"speed_{key}"] = float(self._wheel_speed(name))
            info[f"steer_target_{key}"] = float(self._steer_targets[name])
            info[f"speed_target_{key}"] = float(self._speed_targets[name])
        if extra:
            info.update(extra)
        return info

    def render(self, mode: str = "human"):
        if mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        if mode == "human":
            try:
                import mujoco.viewer
            except Exception:
                return None
            mujoco.viewer.launch(self.model, self.data)
            return None
        raise NotImplementedError(f"Unsupported render mode: {mode}")

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def env_creator(**kwargs):
    return SwerveMujocoRPLEnv(**kwargs)
