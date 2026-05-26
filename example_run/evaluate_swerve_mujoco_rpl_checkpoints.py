import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gops.create_pkg.create_alg import create_alg
from gops.create_pkg.create_env import create_env


REPO_ROOT = Path(__file__).resolve().parents[1]
STEER_LIMIT_DEG = 170.0
DEFAULT_CHECKPOINTS = (
    REPO_ROOT
    / "results"
    / "gym_swerve_tracking_mujoco_rpl_chunk_histstack003_v1"
    / "apprfunc"
    / "apprfunc_1180000_opt.pkl",
    REPO_ROOT
    / "results"
    / "gym_swerve_tracking_mujoco_rpl_actorchunk_mode1yaw_v1"
    / "apprfunc"
    / "apprfunc_1250000_opt.pkl",
)
WHEEL_NAMES = ("FR", "RR", "RL", "FL")


def str_or_none(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    return value or None


def load_train_args(checkpoint: Path) -> Tuple[Dict, Path]:
    result_dir = checkpoint.resolve().parents[1]
    config_path = result_dir / "config.json"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        args = json.load(f)
    return args, result_dir


def prepare_args_for_eval(args: Dict, episode_steps: Optional[int], traj_type: Optional[str]) -> Dict:
    eval_args = dict(args)
    eval_args["enable_cuda"] = False
    eval_args["use_gpu"] = False
    eval_args["vector_env_num"] = None
    eval_args["is_render"] = False
    eval_args["ray_local_mode"] = False
    if episode_steps is not None:
        eval_args["episode_steps"] = int(episode_steps)
    if traj_type is not None:
        eval_args["traj_type"] = traj_type
    return eval_args


def complete_alg_args(env, args: Dict) -> Dict:
    alg_args = dict(args)
    torch.set_num_threads(4)
    alg_args["enable_cuda"] = False
    alg_args["use_gpu"] = False
    alg_args["cnn_shared"] = alg_args.get("cnn_shared", False)
    alg_args["obsv_dim"] = env.observation_space.shape[0]
    alg_args["action_type"] = "continu"
    alg_args["action_dim"] = env.action_space.shape[0]
    alg_args["action_high_limit"] = env.action_space.high.astype("float32")
    alg_args["action_low_limit"] = env.action_space.low.astype("float32")
    return alg_args


def policy_action(networks, obs: np.ndarray) -> np.ndarray:
    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = networks.policy(obs_t)
        act_dist = networks.create_action_distributions(logits)
        if hasattr(act_dist, "mode"):
            act = act_dist.mode()
        else:
            act = act_dist.mean
    return act.squeeze(0).cpu().numpy()


def safe_float(value, default: float = float("nan")) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_step_out(env, action: np.ndarray):
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        done = bool(terminated or truncated)
        return obs, float(reward), done, bool(terminated), bool(truncated), info
    obs, reward, done, info = out
    return obs, float(reward), bool(done), bool(done), False, info


def reset_env(env, seed: int, ref_time: Optional[float]):
    if ref_time is None:
        out = env.reset(seed=seed)
    else:
        out = env.reset(seed=seed, ref_time=ref_time)
    if isinstance(out, tuple) and len(out) == 2:
        return out
    return out, {}


def summarize(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray([v for v in values if not math.isnan(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_overview(out_dir: Path, traces: List[List[Dict]], label: str, max_plot_episodes: int) -> None:
    if not traces:
        return
    selected = traces[:max_plot_episodes]
    if not selected:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for idx, rows in enumerate(selected):
        if not rows:
            continue
        t = np.asarray([safe_float(r.get("time_s")) for r in rows], dtype=np.float64)
        x = np.asarray([safe_float(r.get("x")) for r in rows], dtype=np.float64)
        y = np.asarray([safe_float(r.get("y")) for r in rows], dtype=np.float64)
        fx = np.asarray([safe_float(r.get("follow_x")) for r in rows], dtype=np.float64)
        fy = np.asarray([safe_float(r.get("follow_y")) for r in rows], dtype=np.float64)
        pos = np.asarray([safe_float(r.get("ref_pos_error_m")) for r in rows], dtype=np.float64)
        yaw = np.asarray([safe_float(r.get("yaw_error_deg")) for r in rows], dtype=np.float64)
        axes[0].plot(fx, fy, "--", linewidth=1.0, alpha=0.55)
        axes[0].plot(x, y, linewidth=1.2, label=f"ep{idx + 1}")
        axes[1].plot(t, pos, linewidth=1.0)
        axes[2].plot(t, np.abs(yaw), linewidth=1.0)
    axes[0].set_title("trajectory")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].axis("equal")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].set_title("position error")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("error [m]")
    axes[2].set_title("yaw error")
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylabel("abs error [deg]")
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(out_dir / "overview.png", dpi=160)
    plt.close(fig)


def base_env_of(env):
    base = getattr(env, "unwrapped", env)
    for _ in range(20):
        inner = getattr(base, "env", None)
        if inner is None:
            break
        base = inner
    return base


def current_wheel_metrics(env) -> Tuple[np.ndarray, np.ndarray, float]:
    base = base_env_of(env)
    if hasattr(base, "_compute_wheel_metrics"):
        metrics = base._compute_wheel_metrics()
        if len(metrics) >= 3:
            return (
                np.asarray(metrics[0], dtype=np.float32),
                np.asarray(metrics[1], dtype=np.float32),
                float(metrics[2]),
            )
    return (
        np.full(len(WHEEL_NAMES), np.nan, dtype=np.float32),
        np.full(len(WHEEL_NAMES), np.nan, dtype=np.float32),
        float("nan"),
    )


def rows_to_array(rows: List[Dict], keys: List[str]) -> np.ndarray:
    return np.asarray([[safe_float(row.get(key)) for key in keys] for row in rows], dtype=np.float32)


def write_rpl_style_timeseries(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    wheel_names = ("FR", "RR", "RL", "FL")
    fieldnames = [
        "time_s",
        "robot_x",
        "robot_y",
        "robot_yaw_rad",
        "robot_vx",
        "robot_vy",
        "robot_speed",
        "ref_x",
        "ref_y",
        "target_x",
        "target_y",
        "pos_err",
        "yaw_err_rad",
        "yaw_err_deg",
    ]
    for wheel in wheel_names:
        fieldnames.append(f"{wheel}_steer_deg")
    for wheel in wheel_names:
        fieldnames.append(f"{wheel}_steer_rate")
    for wheel in wheel_names:
        fieldnames.append(f"{wheel}_wheel_speed")
    for wheel in wheel_names:
        fieldnames.append(f"{wheel}_wheel_acc")

    prev_steer_rad: Optional[np.ndarray] = None
    prev_speed: Optional[np.ndarray] = None
    prev_time: Optional[float] = None
    out_rows: List[Dict] = []
    for row in rows:
        vx = safe_float(row.get("vx"), 0.0)
        vy = safe_float(row.get("vy"), 0.0)
        time_s = safe_float(row.get("time_s"), float("nan"))
        steer_deg = np.asarray(
            [safe_float(row.get(f"steer_{wheel.lower()}_deg")) for wheel in wheel_names],
            dtype=np.float64,
        )
        steer_rad = np.deg2rad(steer_deg)
        speed = np.asarray(
            [safe_float(row.get(f"speed_{wheel.lower()}")) for wheel in wheel_names],
            dtype=np.float64,
        )
        if prev_steer_rad is None or prev_speed is None or prev_time is None:
            dt = float("nan")
        else:
            dt = time_s - prev_time
        if dt and not math.isnan(dt) and dt > 0.0:
            steer_rate = (steer_rad - prev_steer_rad) / dt
            wheel_acc = (speed - prev_speed) / dt
        else:
            steer_rate = np.zeros(len(wheel_names), dtype=np.float64)
            wheel_acc = np.zeros(len(wheel_names), dtype=np.float64)

        out_row = {
            "time_s": time_s,
            "robot_x": safe_float(row.get("x")),
            "robot_y": safe_float(row.get("y")),
            "robot_yaw_rad": safe_float(row.get("yaw")),
            "robot_vx": vx,
            "robot_vy": vy,
            "robot_speed": float(math.hypot(vx, vy)),
            "ref_x": safe_float(row.get("follow_x")),
            "ref_y": safe_float(row.get("follow_y")),
            "target_x": safe_float(row.get("target_x")),
            "target_y": safe_float(row.get("target_y")),
            "pos_err": safe_float(row.get("ref_pos_error_m")),
            "yaw_err_rad": safe_float(row.get("yaw_error_rad")),
            "yaw_err_deg": safe_float(row.get("yaw_error_deg")),
        }
        for idx, wheel in enumerate(wheel_names):
            out_row[f"{wheel}_steer_deg"] = float(steer_deg[idx])
        for idx, wheel in enumerate(wheel_names):
            out_row[f"{wheel}_steer_rate"] = float(steer_rate[idx])
        for idx, wheel in enumerate(wheel_names):
            out_row[f"{wheel}_wheel_speed"] = float(speed[idx])
        for idx, wheel in enumerate(wheel_names):
            out_row[f"{wheel}_wheel_acc"] = float(wheel_acc[idx])
        out_rows.append(out_row)
        prev_steer_rad = steer_rad
        prev_speed = speed
        prev_time = time_s
    write_csv(path, out_rows)


def write_rpl_style_summary(path: Path, rows: List[Dict]) -> None:
    out_rows = []
    for row in rows:
        out_rows.append(
            {
                "episode": row.get("episode"),
                "episode_return": row.get("return"),
                "mean_pos_err": row.get("mean_pos_error_m"),
                "max_pos_err": row.get("max_pos_error_m"),
                "rms_pos_err": row.get("rms_pos_error_m"),
                "mean_abs_yaw_err": math.radians(safe_float(row.get("mean_abs_yaw_error_deg"))),
                "max_abs_yaw_err": math.radians(safe_float(row.get("max_abs_yaw_error_deg"))),
                "mean_speed": row.get("mean_speed_mps"),
                "max_speed": row.get("max_speed_mps"),
                "steps_taken": row.get("elapsed_steps"),
                "completed_full": row.get("completed_full"),
                "mean_ctrl_energy": row.get("mean_ctrl_energy"),
            }
        )
    write_csv(path, out_rows)


def plot_rpl_style_episode(out_dir: Path, ep: int, rows: List[Dict]) -> None:
    if not rows:
        return
    wheel_lower = [name.lower() for name in WHEEL_NAMES]
    robot = rows_to_array(rows, ["x", "y"])
    ref = rows_to_array(rows, ["follow_x", "follow_y"])
    ball = rows_to_array(rows, ["target_x", "target_y"])
    step = np.asarray([safe_float(row.get("elapsed_steps")) for row in rows], dtype=np.float32)
    pos_err = np.asarray([safe_float(row.get("ref_pos_error_m")) for row in rows], dtype=np.float32)
    yaw_err = np.asarray([safe_float(row.get("yaw_error_rad")) for row in rows], dtype=np.float32)
    steer_deg = rows_to_array(rows, [f"steer_{name}_deg" for name in wheel_lower])
    steer_cmd_deg = rows_to_array(rows, [f"steer_target_{name}_deg" for name in wheel_lower])
    speed = rows_to_array(rows, [f"speed_{name}" for name in wheel_lower])
    speed_cmd = rows_to_array(rows, [f"speed_target_{name}" for name in wheel_lower])
    slip = rows_to_array(rows, [f"slip_{name}" for name in wheel_lower])
    util = rows_to_array(rows, [f"util_{name}" for name in wheel_lower])
    reward = np.asarray([safe_float(row.get("reward")) for row in rows], dtype=np.float32)
    sideslip = np.asarray([safe_float(row.get("sideslip_rad")) for row in rows], dtype=np.float32)
    time = np.asarray([safe_float(row.get("time_s")) for row in rows], dtype=np.float32)
    vel = rows_to_array(rows, ["vx", "vy"])
    speed_norm = np.linalg.norm(vel, axis=1) if vel.size else np.zeros(1, dtype=np.float32)
    reward_task = np.asarray([safe_float(row.get("reward_task")) for row in rows], dtype=np.float32)
    reward_mode = np.asarray([safe_float(row.get("reward_mode")) for row in rows], dtype=np.float32)
    reward_safe = np.asarray([safe_float(row.get("reward_safe")) for row in rows], dtype=np.float32)
    reward_smooth = np.asarray([safe_float(row.get("reward_smooth")) for row in rows], dtype=np.float32)

    fig = plt.figure(figsize=(12, 12))
    ax1 = fig.add_subplot(4, 2, 1)
    ax1.plot(robot[:, 0], robot[:, 1], label="robot")
    ax1.plot(ref[:, 0], ref[:, 1], label="reference R")
    ax1.plot(ball[:, 0], ball[:, 1], label="target ball B", linestyle="--")
    ax1.set_title("Trajectory")
    ax1.set_aspect("equal")
    ax1.grid(True)
    ax1.legend()

    ax2 = fig.add_subplot(4, 2, 2)
    ax2.plot(step, pos_err, label="position error")
    ax2.plot(step, yaw_err, label="yaw error")
    ax2.set_title("Tracking Error")
    ax2.grid(True)
    ax2.legend()

    ax3 = fig.add_subplot(4, 2, 3)
    ax3.plot(step, steer_deg, label=WHEEL_NAMES)
    ax3.set_title("Steer Angles (deg)")
    ax3.set_ylabel("deg")
    ax3.grid(True)
    ax3.legend()

    ax4 = fig.add_subplot(4, 2, 4)
    ax4.plot(step, steer_cmd_deg, label=WHEEL_NAMES)
    ax4.set_title("Steer Target Commands (deg)")
    ax4.grid(True)
    ax4.legend()

    ax5 = fig.add_subplot(4, 2, 5)
    ax5.plot(step, speed, label=WHEEL_NAMES)
    ax5.set_title("Wheel Speeds")
    ax5.grid(True)
    ax5.legend()

    ax6 = fig.add_subplot(4, 2, 6)
    ax6.plot(step, speed_cmd, label=WHEEL_NAMES)
    ax6.set_title("Wheel Speed Target Commands")
    ax6.grid(True)
    ax6.legend()

    ax7 = fig.add_subplot(4, 2, 7)
    ax7.plot(step, slip, label=WHEEL_NAMES)
    ax7.set_title("Wheel Slip (normalized lateral)")
    ax7.grid(True)
    ax7.legend()

    ax8 = fig.add_subplot(4, 2, 8)
    ax8.plot(step, util, label=WHEEL_NAMES)
    ax8.set_title("Wheel Utilization |speed|/v_max")
    ax8.grid(True)
    ax8.legend()

    fig.tight_layout()
    fig.savefig(out_dir / f"episode_{ep:03d}.png", dpi=120)
    plt.close(fig)

    fig2 = plt.figure(figsize=(8, 4))
    ax = fig2.add_subplot(2, 1, 1)
    ax.plot(step, reward)
    ax.set_title("Reward")
    ax.grid(True)
    ax2 = fig2.add_subplot(2, 1, 2)
    ax2.plot(step, sideslip)
    ax2.set_title("Body Sideslip Angle (rad)")
    ax2.grid(True)
    fig2.tight_layout()
    fig2.savefig(out_dir / f"episode_{ep:03d}_reward.png", dpi=120)
    plt.close(fig2)

    fig_breakdown = plt.figure(figsize=(10, 8))
    ax1 = fig_breakdown.add_subplot(3, 1, 1)
    ax1.plot(step, reward, label="reward_total", color="tab:blue")
    ax1.set_title("Reward Total")
    ax1.grid(True)
    ax1.legend()

    ax2 = fig_breakdown.add_subplot(3, 1, 2)
    ax2.plot(step, reward_task, label="reward_task")
    ax2.plot(step, reward_mode, label="reward_mode")
    ax2.plot(step, reward_safe, label="reward_safe")
    ax2.plot(step, reward_smooth, label="reward_smooth")
    ax2.set_title("Reward Breakdown")
    ax2.grid(True)
    ax2.legend()

    ax3 = fig_breakdown.add_subplot(3, 1, 3)
    reward_stack = np.vstack([reward_task, reward_mode, reward_safe, reward_smooth]).T
    ax3.plot(step, np.cumsum(reward_stack[:, 0]), label="cum_task")
    ax3.plot(step, np.cumsum(reward_stack[:, 1]), label="cum_mode")
    ax3.plot(step, np.cumsum(reward_stack[:, 2]), label="cum_safe")
    ax3.plot(step, np.cumsum(reward_stack[:, 3]), label="cum_smooth")
    ax3.set_title("Cumulative Reward Breakdown")
    ax3.grid(True)
    ax3.legend()
    fig_breakdown.tight_layout()
    fig_breakdown.savefig(out_dir / f"episode_{ep:03d}_reward_breakdown.png", dpi=120)
    plt.close(fig_breakdown)

    fig3 = plt.figure(figsize=(10, 5))
    ax = fig3.add_subplot(1, 1, 1)
    ax.plot(step, steer_deg, label=WHEEL_NAMES)
    ax.set_title("Actual Wheel Steering Angles (deg)")
    ax.set_xlabel("step")
    ax.set_ylabel("deg")
    ax.grid(True)
    ax.legend()
    fig3.tight_layout()
    fig3.savefig(out_dir / f"episode_{ep:03d}_steer_deg.png", dpi=120)
    plt.close(fig3)

    fig4 = plt.figure(figsize=(10, 6))
    ax1 = fig4.add_subplot(2, 1, 1)
    ax1.plot(time, vel[:, 0], label="vx")
    ax1.plot(time, vel[:, 1], label="vy")
    ax1.plot(time, speed_norm, label="speed")
    ax1.set_title("Robot Velocity")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("m/s")
    ax1.grid(True)
    ax1.legend()

    ax2 = fig4.add_subplot(2, 1, 2)
    ax2.plot(time, pos_err, label="position error")
    ax2.plot(time, np.rad2deg(yaw_err), label="yaw error (deg)")
    ax2.set_title("Tracking Error")
    ax2.set_xlabel("time (s)")
    ax2.grid(True)
    ax2.legend()
    fig4.tight_layout()
    fig4.savefig(out_dir / f"episode_{ep:03d}_task1_velocity_error.png", dpi=120)
    plt.close(fig4)


def evaluate_checkpoint(
    checkpoint: Path,
    out_dir: Path,
    episodes: int,
    seed: int,
    episode_steps: Optional[int],
    traj_type: Optional[str],
    ref_time: Optional[float],
    max_plot_episodes: int,
    rpl_style_only: bool = False,
) -> Dict:
    train_args, result_dir = load_train_args(checkpoint)
    eval_args = prepare_args_for_eval(train_args, episode_steps, traj_type)
    env = create_env(**eval_args)
    alg_args = complete_alg_args(env, eval_args)
    alg = create_alg(**alg_args)
    state_dict = torch.load(str(checkpoint), map_location="cpu")
    alg.load_state_dict(state_dict)
    alg.eval()

    follow_dist = safe_float(eval_args.get("follow_dist"), 0.3)
    v_max = safe_float(eval_args.get("v_max"), 0.35)
    target_steps = int(eval_args.get("episode_steps", episode_steps or 0))
    dt = safe_float(eval_args.get("frame_skip"), float("nan"))
    if not math.isnan(dt):
        dt = safe_float(getattr(getattr(env, "unwrapped", env), "dt", None), float("nan"))

    out_dir.mkdir(parents=True, exist_ok=True)
    episode_rows: List[Dict] = []
    all_traces: List[List[Dict]] = []

    for ep in range(episodes):
        obs, reset_info = reset_env(env, seed + ep, ref_time)
        done = False
        ep_return = 0.0
        outer_steps = 0
        final_info = dict(reset_info)
        trace_rows: List[Dict] = []
        while not done:
            action = policy_action(alg.networks, np.asarray(obs, dtype=np.float32))
            action_energy = float(np.sum(np.square(np.asarray(action, dtype=np.float32))))
            obs, reward, done, terminated, truncated, info = get_step_out(env, action)
            outer_steps += 1
            ep_return += reward
            final_info = dict(info)
            elapsed = int(safe_float(info.get("elapsed_steps"), outer_steps))
            ref_pos_norm = safe_float(info.get("ref_pos_error"))
            ref_vel_norm = safe_float(info.get("ref_vel_error"))
            min_margin = safe_float(info.get("min_margin"))
            slip, util, sideslip = current_wheel_metrics(env)
            yaw_error_rad = safe_float(info.get("yaw_error"), 0.0)
            row = {
                "episode": ep,
                "outer_step": outer_steps,
                "elapsed_steps": elapsed,
                "time_s": elapsed * dt if not math.isnan(dt) else float("nan"),
                "reward": reward,
                "x": safe_float(info.get("x")),
                "y": safe_float(info.get("y")),
                "yaw": safe_float(info.get("yaw")),
                "vx": safe_float(info.get("vx")),
                "vy": safe_float(info.get("vy")),
                "wz": safe_float(info.get("wz")),
                "target_x": safe_float(info.get("target_x")),
                "target_y": safe_float(info.get("target_y")),
                "follow_x": safe_float(info.get("follow_x")),
                "follow_y": safe_float(info.get("follow_y")),
                "ref_pos_error_norm": ref_pos_norm,
                "ref_pos_error_m": ref_pos_norm * follow_dist,
                "ref_vel_error_norm": ref_vel_norm,
                "ref_vel_error_mps": ref_vel_norm * v_max,
                "yaw_error_rad": yaw_error_rad,
                "yaw_error_deg": math.degrees(yaw_error_rad),
                "min_margin_norm": min_margin,
                "min_margin_deg": min_margin * STEER_LIMIT_DEG,
                "slip_rms": safe_float(info.get("slip_rms")),
                "sideslip_rad": sideslip,
                "reward_task": safe_float(info.get("reward_task"), 0.0),
                "reward_mode": safe_float(info.get("reward_mode"), 0.0),
                "reward_safe": safe_float(info.get("reward_safe"), 0.0),
                "reward_smooth": safe_float(info.get("reward_smooth"), 0.0),
                "flip_total": safe_float(info.get("flip_total"), 0.0),
                "action_energy": action_energy,
                "terminated": float(terminated),
                "truncated": float(truncated),
            }
            for idx, wheel in enumerate(WHEEL_NAMES):
                key = wheel.lower()
                row[f"steer_{key}_deg"] = math.degrees(safe_float(info.get(f"steer_{key}")))
                row[f"speed_{key}"] = safe_float(info.get(f"speed_{key}"))
                if f"speed_raw_{key}" in info:
                    row[f"speed_raw_{key}"] = safe_float(info.get(f"speed_raw_{key}"))
                row[f"steer_target_{key}_deg"] = math.degrees(
                    safe_float(info.get(f"steer_target_{key}"))
                )
                row[f"speed_target_{key}"] = safe_float(info.get(f"speed_target_{key}"))
                row[f"slip_{key}"] = float(slip[idx]) if idx < len(slip) else float("nan")
                row[f"util_{key}"] = float(util[idx]) if idx < len(util) else float("nan")
            trace_rows.append(row)
            if outer_steps > target_steps + 10:
                raise RuntimeError(
                    f"evaluation did not stop near episode_steps for {checkpoint}: outer_steps={outer_steps}"
                )

        completed = int(safe_float(final_info.get("elapsed_steps"), 0.0) >= target_steps)
        pos_values = [r["ref_pos_error_m"] for r in trace_rows]
        yaw_values = [abs(r["yaw_error_deg"]) for r in trace_rows]
        slip_values = [r["slip_rms"] for r in trace_rows]
        margin_values = [r["min_margin_deg"] for r in trace_rows]
        speed_values = [
            math.hypot(safe_float(r.get("vx"), 0.0), safe_float(r.get("vy"), 0.0))
            for r in trace_rows
        ]
        action_energy_values = [r["action_energy"] for r in trace_rows]
        episode_rows.append(
            {
                "label": out_dir.name,
                "checkpoint": str(checkpoint),
                "result_dir": str(result_dir),
                "env_id": eval_args.get("env_id"),
                "episode": ep,
                "return": ep_return,
                "outer_steps": outer_steps,
                "elapsed_steps": int(safe_float(final_info.get("elapsed_steps"), 0.0)),
                "completed_full": completed,
                "done_reason": "completed" if completed else "early_stop",
                "mean_pos_error_m": float(np.mean(pos_values)),
                "rms_pos_error_m": float(np.sqrt(np.mean(np.square(pos_values)))),
                "max_pos_error_m": float(np.max(pos_values)),
                "mean_abs_yaw_error_deg": float(np.mean(yaw_values)),
                "max_abs_yaw_error_deg": float(np.max(yaw_values)),
                "mean_speed_mps": float(np.mean(speed_values)),
                "max_speed_mps": float(np.max(speed_values)),
                "mean_slip_rms": float(np.mean(slip_values)),
                "max_slip_rms": float(np.max(slip_values)),
                "min_steer_margin_deg": float(np.min(margin_values)),
                "final_flip_total": safe_float(final_info.get("flip_total"), 0.0),
                "mean_ctrl_energy": float(np.mean(action_energy_values)),
            }
        )
        if not rpl_style_only:
            write_csv(out_dir / f"trace_episode_{ep:02d}.csv", trace_rows)
        write_rpl_style_timeseries(out_dir / f"episode_{ep:03d}_timeseries.csv", trace_rows)
        plot_rpl_style_episode(out_dir, ep, trace_rows)
        all_traces.append(trace_rows)
        print(
            f"{out_dir.name} ep {ep + 1}/{episodes}: "
            f"return={ep_return:.2f}, completed={completed}, "
            f"mean_pos={episode_rows[-1]['mean_pos_error_m']:.3f}m, "
            f"mean_yaw={episode_rows[-1]['mean_abs_yaw_error_deg']:.2f}deg"
        )

    if hasattr(env, "close"):
        env.close()

    if not rpl_style_only:
        write_csv(out_dir / "episodes.csv", episode_rows)
    write_rpl_style_summary(out_dir / "summary.csv", episode_rows)
    if not rpl_style_only:
        plot_overview(out_dir, all_traces, out_dir.name, max_plot_episodes)

    metrics = {
        "label": out_dir.name,
        "checkpoint": str(checkpoint),
        "result_dir": str(result_dir),
        "env_id": eval_args.get("env_id"),
        "episodes": episodes,
        "episode_steps": target_steps,
        "traj_type": eval_args.get("traj_type"),
        "completion_rate": float(np.mean([r["completed_full"] for r in episode_rows])),
        "return_mean": summarize(r["return"] for r in episode_rows)["mean"],
        "return_std": summarize(r["return"] for r in episode_rows)["std"],
        "mean_pos_error_m": summarize(r["mean_pos_error_m"] for r in episode_rows)["mean"],
        "rms_pos_error_m": summarize(r["rms_pos_error_m"] for r in episode_rows)["mean"],
        "max_pos_error_m": summarize(r["max_pos_error_m"] for r in episode_rows)["max"],
        "mean_abs_yaw_error_deg": summarize(r["mean_abs_yaw_error_deg"] for r in episode_rows)[
            "mean"
        ],
        "max_abs_yaw_error_deg": summarize(r["max_abs_yaw_error_deg"] for r in episode_rows)[
            "max"
        ],
        "mean_speed_mps": summarize(r["mean_speed_mps"] for r in episode_rows)["mean"],
        "mean_slip_rms": summarize(r["mean_slip_rms"] for r in episode_rows)["mean"],
        "max_slip_rms": summarize(r["max_slip_rms"] for r in episode_rows)["max"],
        "min_steer_margin_deg": summarize(r["min_steer_margin_deg"] for r in episode_rows)[
            "min"
        ],
        "flip_total_mean": summarize(r["final_flip_total"] for r in episode_rows)["mean"],
        "mean_ctrl_energy": summarize(r["mean_ctrl_energy"] for r in episode_rows)["mean"],
    }
    if not rpl_style_only:
        with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    return metrics


def checkpoint_label(checkpoint: Path) -> str:
    result_name = checkpoint.parents[1].name
    return f"{result_name}_{checkpoint.stem}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate MuJoCo swerve RPL checkpoints with deterministic policy actions."
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="Checkpoint path. Can be repeated. Defaults to the two current MuJoCo RPL checkpoints.",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--episode-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--traj-type", type=str_or_none, default=None)
    parser.add_argument("--ref-time", type=float, default=None)
    parser.add_argument("--save-root", type=str, default=None)
    parser.add_argument("--max-plot-episodes", type=int, default=5)
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Write a single checkpoint directly into --save-root instead of a label subdirectory.",
    )
    parser.add_argument(
        "--rpl-style-only",
        action="store_true",
        help="Write only run_ToRwheelsism-style outputs: summary.csv, episode CSV, and episode figures.",
    )
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    checkpoints = [Path(p).resolve() for p in (cli.checkpoint or DEFAULT_CHECKPOINTS)]
    if cli.save_root is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_root = REPO_ROOT / "results" / "mujoco_rpl_checkpoint_eval" / stamp
    else:
        save_root = Path(cli.save_root).resolve()
    save_root.mkdir(parents=True, exist_ok=True)
    if cli.flat_output and len(checkpoints) != 1:
        raise ValueError("--flat-output requires exactly one --checkpoint")

    rows: List[Dict] = []
    for checkpoint in checkpoints:
        label = checkpoint_label(checkpoint)
        print(f"Evaluating {checkpoint}")
        out_dir = save_root if cli.flat_output else save_root / label
        metrics = evaluate_checkpoint(
            checkpoint=checkpoint,
            out_dir=out_dir,
            episodes=cli.episodes,
            seed=cli.seed,
            episode_steps=cli.episode_steps,
            traj_type=cli.traj_type,
            ref_time=cli.ref_time,
            max_plot_episodes=cli.max_plot_episodes,
            rpl_style_only=cli.rpl_style_only,
        )
        rows.append(metrics)

    if not cli.rpl_style_only:
        write_csv(save_root / "comparison_summary.csv", rows)
        with (save_root / "run_config.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoints": [str(p) for p in checkpoints],
                    "episodes": cli.episodes,
                    "episode_steps": cli.episode_steps,
                    "seed": cli.seed,
                    "traj_type": cli.traj_type,
                    "ref_time": cli.ref_time,
                    "save_root": str(save_root),
                },
                f,
                indent=2,
            )
        print(f"Saved comparison summary to: {save_root / 'comparison_summary.csv'}")
    else:
        print(f"Saved RPL-style evaluation outputs to: {save_root}")


if __name__ == "__main__":
    main()
