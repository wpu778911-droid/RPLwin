#!/usr/bin/env python

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gops.env.env_FwFtracking.env_RPL_FWTsim import (
    BALL_SPEED,
    STEER_LIMIT,
    WHEEL_ACC_MAX,
    WHEEL_ORDER,
    WHEEL_POS,
    ToRwheelsimSeqScanEnv,
    compute_scan_follow_target,
    get_ref_state_by_type,
    wrap_to_pi,
)


TASK_TRAJECTORIES = (
    "line_forward",
    "line_lateral",
    "line_diagonal",
    "circle",
    "s_curve",
    "rounded_rect",
)


@dataclass
class RunResult:
    traj_type: str
    steps: int
    mean_pos_err: float
    max_pos_err: float
    rms_pos_err: float
    mean_abs_yaw_err_deg: float
    max_abs_yaw_err_deg: float
    mean_speed: float
    max_speed: float
    output_dir: str


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def angle_diff(target: float, current: float) -> float:
    return float(wrap_to_pi(target - current))


def unwrap_near(angle: float, ref: float) -> float:
    return float(ref + wrap_to_pi(angle - ref))


def build_linear_model(dt: float) -> Tuple[np.ndarray, np.ndarray]:
    # State: [x, y, yaw, vx, vy, w], control: [ax, ay, alpha].
    a = np.eye(6, dtype=np.float64)
    a[0, 3] = dt
    a[1, 4] = dt
    a[2, 5] = dt

    b = np.zeros((6, 3), dtype=np.float64)
    b[0, 0] = 0.5 * dt * dt
    b[1, 1] = 0.5 * dt * dt
    b[2, 2] = 0.5 * dt * dt
    b[3, 0] = dt
    b[4, 1] = dt
    b[5, 2] = dt
    return a, b


def condensed_dynamics(a: np.ndarray, b: np.ndarray, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    nx, nu = b.shape
    sx = np.zeros((horizon * nx, nx), dtype=np.float64)
    su = np.zeros((horizon * nx, horizon * nu), dtype=np.float64)
    a_powers = [np.eye(nx, dtype=np.float64)]
    for _ in range(horizon):
        a_powers.append(a_powers[-1] @ a)

    for i in range(horizon):
        sx[i * nx : (i + 1) * nx, :] = a_powers[i + 1]
        for j in range(i + 1):
            block = a_powers[i - j] @ b
            su[i * nx : (i + 1) * nx, j * nu : (j + 1) * nu] = block
    return sx, su


class ChassisMPC:
    def __init__(self, dt: float, horizon: int, a_max: float, alpha_max: float):
        self.dt = float(dt)
        self.horizon = int(horizon)
        self.a_max = float(a_max)
        self.alpha_max = float(alpha_max)
        a, b = build_linear_model(self.dt)
        self.sx, self.su = condensed_dynamics(a, b, self.horizon)

        q = np.diag([80.0, 80.0, 18.0, 8.0, 8.0, 1.5])
        qf = np.diag([160.0, 160.0, 36.0, 12.0, 12.0, 2.0])
        r = np.diag([0.35, 0.35, 0.45])

        q_blocks = [q for _ in range(self.horizon)]
        q_blocks[-1] = qf
        self.qbar = block_diag(q_blocks)
        self.rbar = block_diag([r for _ in range(self.horizon)])

        # Smooth the command sequence a little so the IK targets do not chatter.
        d = np.zeros(((self.horizon - 1) * 3, self.horizon * 3), dtype=np.float64)
        for k in range(self.horizon - 1):
            d[k * 3 : (k + 1) * 3, k * 3 : (k + 1) * 3] = -np.eye(3)
            d[k * 3 : (k + 1) * 3, (k + 1) * 3 : (k + 2) * 3] = np.eye(3)
        self.smooth = 0.08 * (d.T @ d)
        self.eye_reg = 1e-8 * np.eye(self.horizon * 3)

    def solve(self, state: np.ndarray, ref_stack: np.ndarray) -> np.ndarray:
        y = self.sx @ state - ref_stack.reshape(-1)
        h = self.su.T @ self.qbar @ self.su + self.rbar + self.smooth + self.eye_reg
        f = self.su.T @ self.qbar @ y
        try:
            u = -np.linalg.solve(h, f)
        except np.linalg.LinAlgError:
            u = -np.linalg.lstsq(h, f, rcond=None)[0]
        u0 = u[:3]
        u0[0] = np.clip(u0[0], -self.a_max, self.a_max)
        u0[1] = np.clip(u0[1], -self.a_max, self.a_max)
        u0[2] = np.clip(u0[2], -self.alpha_max, self.alpha_max)
        return u0


def block_diag(blocks: Sequence[np.ndarray]) -> np.ndarray:
    rows = sum(block.shape[0] for block in blocks)
    cols = sum(block.shape[1] for block in blocks)
    out = np.zeros((rows, cols), dtype=np.float64)
    r0 = 0
    c0 = 0
    for block in blocks:
        r1 = r0 + block.shape[0]
        c1 = c0 + block.shape[1]
        out[r0:r1, c0:c1] = block
        r0 = r1
        c0 = c1
    return out


def target_at(t: float, traj_type: str, t_total: float, follow_dist: float) -> Tuple[float, float, float, float, float, float, float]:
    bx, by, bdx, bdy = get_ref_state_by_type(t, t_total, traj_type)
    rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, follow_dist)
    yaw = float(np.arctan2(by - ry, bx - rx))
    return float(rx), float(ry), float(yaw), float(bx), float(by), float(bdx), float(bdy)


def reference_stack(
    start_t: float,
    traj_type: str,
    t_total: float,
    follow_dist: float,
    dt: float,
    horizon: int,
    yaw_ref: float,
) -> np.ndarray:
    refs: List[np.ndarray] = []
    prev_yaw = float(yaw_ref)
    prev_ref = target_at(start_t, traj_type, t_total, follow_dist)
    for k in range(1, horizon + 1):
        t = start_t + k * dt
        rx, ry, yaw, *_ = target_at(t, traj_type, t_total, follow_dist)
        yaw = unwrap_near(yaw, prev_yaw)
        prev_yaw = yaw

        rx_next, ry_next, yaw_next, *_ = target_at(t + dt, traj_type, t_total, follow_dist)
        yaw_next = unwrap_near(yaw_next, yaw)
        vx_ref = (rx_next - rx) / dt
        vy_ref = (ry_next - ry) / dt
        w_ref = (yaw_next - yaw) / dt
        refs.append(np.array([rx, ry, yaw, vx_ref, vy_ref, w_ref], dtype=np.float64))
        prev_ref = (rx, ry, yaw, *prev_ref[3:])
    return np.stack(refs, axis=0)


def choose_signed_wheel_target(target_steer: float, target_speed: float, current_steer: float) -> Tuple[float, float]:
    steer_a = float(wrap_to_pi(target_steer))
    speed_a = float(target_speed)
    steer_b = float(wrap_to_pi(target_steer + np.pi))
    speed_b = -float(target_speed)

    if abs(angle_diff(steer_b, current_steer)) < abs(angle_diff(steer_a, current_steer)):
        steer, speed = steer_b, speed_b
    else:
        steer, speed = steer_a, speed_a

    steer = float(np.clip(steer, -STEER_LIMIT, STEER_LIMIT))
    return steer, speed


def inverse_wheels_from_twist(
    vx_body: float,
    vy_body: float,
    w_body: float,
    current_steer: Dict[str, float],
    v_wheel_max: float,
    allow_flip: bool,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    steer_targets: Dict[str, float] = {}
    speed_targets: Dict[str, float] = {}
    for name in WHEEL_ORDER:
        x_i, y_i = WHEEL_POS[name]
        vx_i = vx_body - w_body * y_i
        vy_i = vy_body + w_body * x_i
        speed = float(np.hypot(vx_i, vy_i))
        steer = float(np.arctan2(vy_i, vx_i)) if speed > 1e-8 else float(current_steer[name])
        if allow_flip:
            steer, signed_speed = choose_signed_wheel_target(steer, speed, current_steer[name])
        else:
            steer = float(np.clip(wrap_to_pi(steer), -STEER_LIMIT, STEER_LIMIT))
            signed_speed = speed
        steer_targets[name] = steer
        speed_targets[name] = float(np.clip(signed_speed, -v_wheel_max, v_wheel_max))
    return steer_targets, speed_targets


def wheel_action_to_targets(env: ToRwheelsimSeqScanEnv, steer_targets: Dict[str, float], speed_targets: Dict[str, float]) -> np.ndarray:
    action = np.zeros(8, dtype=np.float32)
    for i, name in enumerate(WHEEL_ORDER):
        cur_steer = float(env.robot._steer[name])
        cur_speed = float(env.robot._speed[name])
        d_steer = angle_diff(steer_targets[name], cur_steer) / env.dt
        d_speed = (speed_targets[name] - cur_speed) / env.dt
        action[2 * i] = float(np.clip(d_steer, -env.robot.steer_rate_max, env.robot.steer_rate_max))
        action[2 * i + 1] = float(np.clip(d_speed, -env.robot.wheel_acc_max, env.robot.wheel_acc_max))
    return action


def make_env(args: argparse.Namespace, traj_type: str) -> ToRwheelsimSeqScanEnv:
    return ToRwheelsimSeqScanEnv(
        dt=args.dt,
        t_total=args.t_total,
        follow_dist=args.follow_dist,
        traj_type=traj_type,
        episode_steps=args.episode_steps,
        v_wheel_max=args.v_wheel_max,
        w_max=args.w_max,
        v_max=args.v_max,
        a_max=args.a_max,
        steer_rate_max=np.deg2rad(args.steer_rate_max_deg),
        wheel_acc_max=args.wheel_acc_max,
    )


def get_current_target(env: ToRwheelsimSeqScanEnv) -> Tuple[float, float, float, float, float, float, float]:
    bx, by, bdx, bdy = env.context.state.reference
    rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, env.follow_dist)
    px, py, _ = env.robot.state
    yaw_ref = float(np.arctan2(by - py, bx - px))
    return float(rx), float(ry), float(yaw_ref), float(bx), float(by), float(bdx), float(bdy)


def run_one(args: argparse.Namespace, traj_type: str, save_dir: str) -> RunResult:
    ensure_dir(save_dir)
    env = make_env(args, traj_type)
    env.reset(seed=args.seed, ref_time=args.ref_time)
    mpc = ChassisMPC(args.dt, args.horizon, args.a_max, args.alpha_max)

    histories: Dict[str, List] = {
        "time": [],
        "pose": [],
        "vel": [],
        "ref": [],
        "target": [],
        "yaw_ref": [],
        "steer": [],
        "speed": [],
        "steer_target": [],
        "speed_target": [],
        "action": [],
        "cmd_world": [],
        "cmd_body": [],
        "slip": [],
        "util": [],
        "pos_err": [],
        "yaw_err": [],
    }

    for step in range(args.episode_steps):
        px, py, yaw = [float(v) for v in env.robot.state]
        vx_w, vy_w = [float(v) for v in env.robot.vel_world]
        w_body = float(env.robot.w_body)
        rx, ry, yaw_ref, bx, by, bdx, bdy = get_current_target(env)

        yaw_ref_unwrapped = unwrap_near(yaw_ref, yaw)
        x0 = np.array([px, py, yaw, vx_w, vy_w, w_body], dtype=np.float64)
        refs = reference_stack(
            env.context.ref_time,
            traj_type,
            args.t_total,
            args.follow_dist,
            args.dt,
            args.horizon,
            yaw_ref_unwrapped,
        )
        u0 = mpc.solve(x0, refs)
        vx_des = vx_w + u0[0] * args.dt
        vy_des = vy_w + u0[1] * args.dt
        speed_norm = float(np.hypot(vx_des, vy_des))
        if speed_norm > args.v_max and speed_norm > 1e-9:
            scale = args.v_max / speed_norm
            vx_des *= scale
            vy_des *= scale
        w_des = float(np.clip(w_body + u0[2] * args.dt, -args.w_max, args.w_max))

        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        vx_body = c * vx_des + s * vy_des
        vy_body = -s * vx_des + c * vy_des
        current_steer = {name: float(env.robot._steer[name]) for name in WHEEL_ORDER}
        steer_targets, speed_targets = inverse_wheels_from_twist(
            vx_body,
            vy_body,
            w_des,
            current_steer,
            env.robot.v_wheel_max,
            args.allow_wheel_flip,
        )
        action8 = wheel_action_to_targets(env, steer_targets, speed_targets)
        action_seq = np.tile(action8, env.action_horizon).astype(np.float32)

        env.step(action_seq)

        steer = np.array([env.robot._steer[name] for name in WHEEL_ORDER], dtype=np.float32)
        speed = np.array([env.robot._speed[name] for name in WHEEL_ORDER], dtype=np.float32)
        slip, util, _, _ = env._compute_wheel_metrics()
        steer_target_arr = np.array([steer_targets[name] for name in WHEEL_ORDER], dtype=np.float32)
        speed_target_arr = np.array([speed_targets[name] for name in WHEEL_ORDER], dtype=np.float32)

        rx_new, ry_new, yaw_ref_new, bx_new, by_new, *_ = get_current_target(env)
        px_new, py_new, yaw_new = [float(v) for v in env.robot.state]
        histories["time"].append(float(env.context.ref_time))
        histories["pose"].append((px_new, py_new, yaw_new))
        histories["vel"].append(tuple(float(v) for v in env.robot.vel_world))
        histories["ref"].append((bx_new, by_new))
        histories["target"].append((rx_new, ry_new))
        histories["yaw_ref"].append(yaw_ref_new)
        histories["steer"].append(steer)
        histories["speed"].append(speed)
        histories["steer_target"].append(steer_target_arr)
        histories["speed_target"].append(speed_target_arr)
        histories["action"].append(action8.copy())
        histories["cmd_world"].append((float(vx_des), float(vy_des), float(w_des), float(u0[0]), float(u0[1]), float(u0[2])))
        histories["cmd_body"].append((float(vx_body), float(vy_body), float(w_des)))
        histories["slip"].append(np.asarray(slip, dtype=np.float32).copy())
        histories["util"].append(np.asarray(util, dtype=np.float32).copy())
        histories["pos_err"].append(float(np.hypot(px_new - rx_new, py_new - ry_new)))
        histories["yaw_err"].append(float(wrap_to_pi(yaw_new - yaw_ref_new)))

    save_csv(save_dir, histories)
    save_plots(save_dir, histories, traj_type)
    if args.save_gif:
        save_gif(save_dir, histories, traj_type, args.gif_stride, args.gif_fps)

    pos_err = np.asarray(histories["pos_err"], dtype=np.float64)
    yaw_err = np.asarray(histories["yaw_err"], dtype=np.float64)
    speed = np.linalg.norm(np.asarray(histories["vel"], dtype=np.float64), axis=1)
    return RunResult(
        traj_type=traj_type,
        steps=len(pos_err),
        mean_pos_err=float(np.mean(pos_err)),
        max_pos_err=float(np.max(pos_err)),
        rms_pos_err=float(np.sqrt(np.mean(pos_err**2))),
        mean_abs_yaw_err_deg=float(np.rad2deg(np.mean(np.abs(yaw_err)))),
        max_abs_yaw_err_deg=float(np.rad2deg(np.max(np.abs(yaw_err)))),
        mean_speed=float(np.mean(speed)),
        max_speed=float(np.max(speed)),
        output_dir=os.path.abspath(save_dir),
    )


def save_csv(save_dir: str, histories: Dict[str, List]) -> None:
    path = os.path.join(save_dir, "episode_000_timeseries.csv")
    fields = [
        "time_s",
        "robot_x",
        "robot_y",
        "robot_yaw_rad",
        "robot_vx",
        "robot_vy",
        "ref_x",
        "ref_y",
        "target_x",
        "target_y",
        "pos_err",
        "yaw_err_rad",
        "yaw_err_deg",
        "cmd_vx_world",
        "cmd_vy_world",
        "cmd_w",
        "cmd_ax_world",
        "cmd_ay_world",
        "cmd_alpha",
        "cmd_vx_body",
        "cmd_vy_body",
    ]
    for name in WHEEL_ORDER:
        fields.append(f"{name}_steer_deg")
    for name in WHEEL_ORDER:
        fields.append(f"{name}_steer_target_deg")
    for name in WHEEL_ORDER:
        fields.append(f"{name}_wheel_speed")
    for name in WHEEL_ORDER:
        fields.append(f"{name}_wheel_speed_target")
    for name in WHEEL_ORDER:
        fields.append(f"{name}_steer_rate")
    for name in WHEEL_ORDER:
        fields.append(f"{name}_wheel_acc")
    for name in WHEEL_ORDER:
        fields.append(f"{name}_slip")
    for name in WHEEL_ORDER:
        fields.append(f"{name}_util")

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in range(len(histories["time"])):
            pose = histories["pose"][i]
            vel = histories["vel"][i]
            ref = histories["ref"][i]
            target = histories["target"][i]
            cmd_world = histories["cmd_world"][i]
            cmd_body = histories["cmd_body"][i]
            row = {
                "time_s": histories["time"][i],
                "robot_x": pose[0],
                "robot_y": pose[1],
                "robot_yaw_rad": pose[2],
                "robot_vx": vel[0],
                "robot_vy": vel[1],
                "ref_x": ref[0],
                "ref_y": ref[1],
                "target_x": target[0],
                "target_y": target[1],
                "pos_err": histories["pos_err"][i],
                "yaw_err_rad": histories["yaw_err"][i],
                "yaw_err_deg": float(np.rad2deg(histories["yaw_err"][i])),
                "cmd_vx_world": cmd_world[0],
                "cmd_vy_world": cmd_world[1],
                "cmd_w": cmd_world[2],
                "cmd_ax_world": cmd_world[3],
                "cmd_ay_world": cmd_world[4],
                "cmd_alpha": cmd_world[5],
                "cmd_vx_body": cmd_body[0],
                "cmd_vy_body": cmd_body[1],
            }
            steer = histories["steer"][i]
            steer_target = histories["steer_target"][i]
            speed = histories["speed"][i]
            speed_target = histories["speed_target"][i]
            action = histories["action"][i]
            slip = histories["slip"][i]
            util = histories["util"][i]
            for j, name in enumerate(WHEEL_ORDER):
                row[f"{name}_steer_deg"] = float(np.rad2deg(steer[j]))
                row[f"{name}_steer_target_deg"] = float(np.rad2deg(steer_target[j]))
                row[f"{name}_wheel_speed"] = float(speed[j])
                row[f"{name}_wheel_speed_target"] = float(speed_target[j])
                row[f"{name}_steer_rate"] = float(action[2 * j])
                row[f"{name}_wheel_acc"] = float(action[2 * j + 1])
                row[f"{name}_slip"] = float(slip[j])
                row[f"{name}_util"] = float(util[j])
            writer.writerow(row)


def save_plots(save_dir: str, histories: Dict[str, List], traj_type: str) -> None:
    time = np.asarray(histories["time"], dtype=np.float64)
    pose = np.asarray(histories["pose"], dtype=np.float64)
    ref = np.asarray(histories["ref"], dtype=np.float64)
    target = np.asarray(histories["target"], dtype=np.float64)
    steer = np.rad2deg(np.asarray(histories["steer"], dtype=np.float64))
    steer_target = np.rad2deg(np.asarray(histories["steer_target"], dtype=np.float64))
    speed = np.asarray(histories["speed"], dtype=np.float64)
    speed_target = np.asarray(histories["speed_target"], dtype=np.float64)
    cmd_world = np.asarray(histories["cmd_world"], dtype=np.float64)
    cmd_body = np.asarray(histories["cmd_body"], dtype=np.float64)
    pos_err = np.asarray(histories["pos_err"], dtype=np.float64)
    yaw_err_deg = np.rad2deg(np.asarray(histories["yaw_err"], dtype=np.float64))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(ref[:, 0], ref[:, 1], "--", label="ball/reference")
    ax.plot(target[:, 0], target[:, 1], ":", label="follow target")
    ax.plot(pose[:, 0], pose[:, 1], label="MPC chassis")
    ax.scatter(pose[0, 0], pose[0, 1], s=30, label="start")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.legend()
    ax.set_title(f"MPC chassis inverse tracking | {traj_type}")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "episode_000_trajectory.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for j, name in enumerate(WHEEL_ORDER):
        axes[0].plot(time, steer[:, j], label=name)
        axes[1].plot(time, steer_target[:, j], label=f"{name} target")
    axes[0].set_ylabel("actual steer deg")
    axes[1].set_ylabel("target steer deg")
    axes[1].set_xlabel("time s")
    for ax in axes:
        ax.grid(True)
        ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "episode_000_steer_deg.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for j, name in enumerate(WHEEL_ORDER):
        axes[0].plot(time, speed[:, j], label=name)
        axes[1].plot(time, speed_target[:, j], label=f"{name} target")
    axes[0].set_ylabel("actual wheel speed m/s")
    axes[1].set_ylabel("target wheel speed m/s")
    axes[1].set_xlabel("time s")
    for ax in axes:
        ax.grid(True)
        ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "episode_000_wheel_speed.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(time, pos_err, label="position error")
    axes[1].plot(time, yaw_err_deg, label="yaw error deg")
    axes[2].plot(time, cmd_world[:, 0], label="cmd vx world")
    axes[2].plot(time, cmd_world[:, 1], label="cmd vy world")
    axes[2].plot(time, cmd_body[:, 0], "--", label="cmd vx body")
    axes[2].plot(time, cmd_body[:, 1], "--", label="cmd vy body")
    axes[2].plot(time, cmd_world[:, 2], label="cmd w")
    axes[0].set_ylabel("m")
    axes[1].set_ylabel("deg")
    axes[2].set_ylabel("velocity")
    axes[2].set_xlabel("time s")
    for ax in axes:
        ax.grid(True)
        ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "episode_000_tracking_and_cmd.png"), dpi=160)
    plt.close(fig)

    save_eval_style_plot(save_dir, histories)


def save_eval_style_plot(save_dir: str, histories: Dict[str, List]) -> None:
    idx = np.arange(len(histories["time"]))
    pose = np.asarray(histories["pose"], dtype=np.float64)
    ref = np.asarray(histories["ref"], dtype=np.float64)
    target = np.asarray(histories["target"], dtype=np.float64)
    steer = np.rad2deg(np.asarray(histories["steer"], dtype=np.float64))
    action = np.asarray(histories["action"], dtype=np.float64)
    steer_rate = action[:, 0::2]
    wheel_acc = action[:, 1::2]
    speed = np.asarray(histories["speed"], dtype=np.float64)
    slip = np.asarray(histories["slip"], dtype=np.float64)
    util = np.asarray(histories["util"], dtype=np.float64)
    pos_err = np.asarray(histories["pos_err"], dtype=np.float64)
    yaw_err = np.asarray(histories["yaw_err"], dtype=np.float64)

    fig, axes = plt.subplots(4, 2, figsize=(12, 12))

    ax = axes[0, 0]
    ax.plot(pose[:, 0], pose[:, 1], label="robot")
    ax.plot(target[:, 0], target[:, 1], label="reference R")
    ax.plot(ref[:, 0], ref[:, 1], "--", label="target ball B")
    ax.set_title("Trajectory")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(idx, pos_err, label="position error")
    ax.plot(idx, yaw_err, label="yaw error")
    ax.set_title("Tracking Error")
    ax.grid(True)
    ax.legend()

    series_specs = [
        (axes[1, 0], steer, "Steer Angles (deg)", "deg"),
        (axes[1, 1], steer_rate, "Steer Rates", ""),
        (axes[2, 0], speed, "Wheel Speeds", ""),
        (axes[2, 1], wheel_acc, "Wheel Accelerations", ""),
        (axes[3, 0], slip, "Wheel Slip (normalized lateral)", ""),
        (axes[3, 1], util, "Wheel Utilization |speed|/v_max", ""),
    ]
    for ax, data, title, ylabel in series_specs:
        for j, name in enumerate(WHEEL_ORDER):
            ax.plot(idx, data[:, j], label=name)
        ax.set_title(title)
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "episode_000.png"), dpi=160)
    plt.close(fig)


def robot_artists(ax, pose: np.ndarray, steer: np.ndarray) -> None:
    px, py, yaw = pose
    length = 0.48
    width = 0.35
    corner = np.array([-length / 2.0, -width / 2.0])
    rect = Rectangle(corner, length, width, facecolor="white", edgecolor="tab:red", linewidth=1.5)
    t = (
        matplotlib.transforms.Affine2D()
        .rotate(float(yaw))
        .translate(float(px), float(py))
        + ax.transData
    )
    rect.set_transform(t)
    ax.add_patch(rect)

    wheel_shape = np.array(
        [[-0.05, -0.018], [0.05, -0.018], [0.05, 0.018], [-0.05, 0.018]],
        dtype=np.float64,
    )
    rot_body = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for j, name in enumerate(WHEEL_ORDER):
        x_i, y_i = WHEEL_POS[name]
        center = np.array([px, py]) + rot_body @ np.array([x_i, y_i])
        theta = yaw + steer[j]
        rot_wheel = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        poly_xy = (rot_wheel @ wheel_shape.T).T + center
        ax.add_patch(Polygon(poly_xy, closed=True, facecolor="tab:blue", edgecolor="black", alpha=0.85))


def save_gif(save_dir: str, histories: Dict[str, List], traj_type: str, stride: int, fps: int) -> None:
    pose = np.asarray(histories["pose"], dtype=np.float64)
    ref = np.asarray(histories["ref"], dtype=np.float64)
    target = np.asarray(histories["target"], dtype=np.float64)
    steer = np.asarray(histories["steer"], dtype=np.float64)
    time = np.asarray(histories["time"], dtype=np.float64)
    pos_err = np.asarray(histories["pos_err"], dtype=np.float64)

    frames: List[Image.Image] = []
    xmin = min(ref[:, 0].min(), target[:, 0].min(), pose[:, 0].min()) - 0.6
    xmax = max(ref[:, 0].max(), target[:, 0].max(), pose[:, 0].max()) + 0.6
    ymin = min(ref[:, 1].min(), target[:, 1].min(), pose[:, 1].min()) - 0.6
    ymax = max(ref[:, 1].max(), target[:, 1].max(), pose[:, 1].max()) + 0.6

    for idx in range(0, len(time), max(1, stride)):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(ref[:, 0], ref[:, 1], "--", color="gray", linewidth=1.0, label="ball/ref")
        ax.plot(target[:, 0], target[:, 1], ":", color="tab:blue", linewidth=1.0, label="follow target")
        ax.plot(pose[: idx + 1, 0], pose[: idx + 1, 1], color="tab:red", linewidth=1.8, label="MPC chassis")
        ax.scatter(ref[idx, 0], ref[idx, 1], s=24, color="black")
        ax.scatter(target[idx, 0], target[idx, 1], s=24, color="tab:blue")
        robot_artists(ax, pose[idx], steer[idx])
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.35)
        ax.set_title(f"{traj_type} | t={time[idx]:.2f}s | pos_err={pos_err[idx]:.3f}m")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.canvas.draw()
        image = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(image[:, :, :3]).convert("P", palette=Image.ADAPTIVE))
        plt.close(fig)

    if frames:
        path = os.path.join(save_dir, "episode_000.gif")
        duration_ms = int(1000 / max(1, fps))
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)


def write_summary(save_dir: str, results: List[RunResult]) -> None:
    path = os.path.join(save_dir, "mpc_chassis_inverse_summary.csv")
    fields = [
        "traj_type",
        "steps",
        "mean_pos_err",
        "max_pos_err",
        "rms_pos_err",
        "mean_abs_yaw_err_deg",
        "max_abs_yaw_err_deg",
        "mean_speed",
        "max_speed",
        "output_dir",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow(result.__dict__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run chassis-level MPC and inverse-kinematics wheel tracking.")
    parser.add_argument("--output-dir", type=str, default="GraduateResult/MPCChassisInverse")
    parser.add_argument(
        "--traj-types",
        nargs="+",
        default=["rounded_rect"],
        choices=TASK_TRAJECTORIES,
    )
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--ref-time", type=float, default=0.0)
    parser.add_argument("--episode-steps", type=int, default=1500)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--t-total", type=float, default=30.0)
    parser.add_argument("--follow-dist", type=float, default=0.3)
    parser.add_argument("--v-wheel-max", type=float, default=0.3)
    parser.add_argument("--wheel-acc-max", type=float, default=WHEEL_ACC_MAX)
    parser.add_argument("--steer-rate-max-deg", type=float, default=120.0)
    parser.add_argument("--v-max", type=float, default=0.3)
    parser.add_argument("--w-max", type=float, default=1.5)
    parser.add_argument("--a-max", type=float, default=0.3)
    parser.add_argument("--alpha-max", type=float, default=2.0)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument(
        "--allow-wheel-flip",
        action="store_true",
        help="Allow equivalent steer+180deg and negative wheel-speed IK solutions.",
    )
    parser.add_argument("--save-gif", action="store_true", default=True)
    parser.add_argument("--no-save-gif", action="store_false", dest="save_gif")
    parser.add_argument("--gif-stride", type=int, default=5)
    parser.add_argument("--gif-fps", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    results: List[RunResult] = []
    for traj_type in args.traj_types:
        save_dir = os.path.join(args.output_dir, traj_type)
        print(f"Running chassis MPC inverse tracking: traj={traj_type}, output={os.path.abspath(save_dir)}")
        result = run_one(args, traj_type, save_dir)
        results.append(result)
        print(
            f"Done {traj_type}: mean_pos={result.mean_pos_err:.4f}, "
            f"mean_abs_yaw={result.mean_abs_yaw_err_deg:.3f}deg, steps={result.steps}"
        )
    write_summary(args.output_dir, results)
    print(f"Summary saved: {os.path.abspath(os.path.join(args.output_dir, 'mpc_chassis_inverse_summary.csv'))}")


if __name__ == "__main__":
    main()
