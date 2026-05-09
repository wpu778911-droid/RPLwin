import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gops.create_pkg.create_alg import create_alg
from gops.create_pkg.create_env import create_env
from gops.env.env_FwFtracking.env_RPL_FWTsim import (
    STEER_LIMIT,
    WHEEL_ORDER,
    WHEEL_POS,
    ToRwheelsimSeqScanEnv,
    compute_scan_follow_target,
    get_ref_state_by_type,
    wrap_to_pi,
)
from example_run.run_ToRwheelsism import policy_act_deterministic, prepare_eval_args
from example_run.run_mpc_chassis_inverse import (
    ChassisMPC,
    inverse_wheels_from_twist,
    reference_stack,
    unwrap_near,
    wheel_action_to_targets,
)
from example_run.chapter5_plot_zoom import add_trajectory_inset


DATA_DIR = Path("chapter5data")
PICTURE_DIR = Path("chapter5picture")
DSACT_CKPT = Path("results/RPL_FWTsim001_yaw_v7_fresh/apprfunc/apprfunc_1472500_opt.pkl")
AC_DSACT_CKPT = Path("results/RPL_FWTsim001_actorchunk_mode1yaw_v1/apprfunc/apprfunc_1085000_opt.pkl")

DT = 0.05
EPISODE_STEPS = 1500
T_TOTAL = 30.0
FOLLOW_DIST = 0.3
TRAJ_TYPE = "rounded_rect"
SEED = 12345
REF_TIME = 0.0
V_WHEEL_MAX = 0.3
W_MAX = 1.5
V_MAX = 0.3
A_MAX = 0.3
STEER_RATE_MAX = math.radians(120.0)
WHEEL_ACC_MAX = 1.0


METHOD_FILES = {
    "PID + IK": "pid_ik_basic_eval.csv",
    "MPC + IK": "mpc_ik_basic_eval.csv",
    "DSACT": "dsact_basic_eval.csv",
    "AC-DSACT": "ac_dsact_basic_eval.csv",
}

METHOD_COLORS = {
    "PID + IK": "#D55E00",
    "MPC + IK": "#009E73",
    "DSACT": "#CC79A7",
    "AC-DSACT": "#0072B2",
}
REFERENCE_COLOR = "#111111"
GRID_COLOR = "#D8DDE6"
CONTROL_PERIOD_MS = 50.0
COMPUTE_TIME_YLIM_MS = (0.0, 5.0)
METHOD_ORDER = ("PID + IK", "MPC + IK", "DSACT", "AC-DSACT")
NEED_ONLINE_OPTIMIZATION = {
    "PID + IK": "No",
    "MPC + IK": "Yes",
    "DSACT": "No",
    "AC-DSACT": "No",
}
NEED_IK = {
    "PID + IK": "Yes",
    "MPC + IK": "Yes",
    "DSACT": "No",
    "AC-DSACT": "No",
}


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def angle_diff(target: float, current: float) -> float:
    return float(wrap_to_pi(target - current))


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PICTURE_DIR.mkdir(parents=True, exist_ok=True)


def make_base_env() -> ToRwheelsimSeqScanEnv:
    return ToRwheelsimSeqScanEnv(
        dt=DT,
        t_total=T_TOTAL,
        follow_dist=FOLLOW_DIST,
        traj_type=TRAJ_TYPE,
        episode_steps=EPISODE_STEPS,
        v_wheel_max=V_WHEEL_MAX,
        w_max=W_MAX,
        v_max=V_MAX,
        a_max=A_MAX,
        steer_rate_max=STEER_RATE_MAX,
        wheel_acc_max=WHEEL_ACC_MAX,
    )


def get_common_init_state() -> np.ndarray:
    env = make_base_env()
    env.reset(seed=SEED, ref_time=REF_TIME)
    init_state = np.asarray(env.robot.state, dtype=np.float32).copy()
    return init_state


def current_reference(env) -> Tuple[float, float, float, float, float, float, float, float, float]:
    bx, by, bdx, bdy = [float(v) for v in env.context.state.reference]
    rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, env.follow_dist)
    px, py, _ = [float(v) for v in env.robot.state]
    yaw_ref = float(math.atan2(by - py, bx - px))
    speed = math.hypot(bdx, bdy)
    if speed > 1e-8:
        ux, uy = bdx / speed, bdy / speed
    else:
        ux, uy = 1.0, 0.0
    return float(rx), float(ry), yaw_ref, bx, by, bdx, bdy, ux, uy


def reference_velocity(t: float) -> Tuple[float, float]:
    bx, by, bdx, bdy = get_ref_state_by_type(t, T_TOTAL, TRAJ_TYPE)
    rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, FOLLOW_DIST)
    bx2, by2, bdx2, bdy2 = get_ref_state_by_type(t + DT, T_TOTAL, TRAJ_TYPE)
    rx2, ry2 = compute_scan_follow_target(bx2, by2, bdx2, bdy2, FOLLOW_DIST)
    return float((rx2 - rx) / DT), float((ry2 - ry) / DT)


def action_from_twist(env, vx_world_des: float, vy_world_des: float, w_des: float, allow_flip: bool) -> np.ndarray:
    yaw = float(env.robot.state[2])
    c = math.cos(yaw)
    s = math.sin(yaw)
    vx_body = c * vx_world_des + s * vy_world_des
    vy_body = -s * vx_world_des + c * vy_world_des
    current_steer = {name: float(env.robot._steer[name]) for name in WHEEL_ORDER}
    steer_targets, speed_targets = inverse_wheels_from_twist(
        vx_body,
        vy_body,
        w_des,
        current_steer,
        env.robot.v_wheel_max,
        allow_flip,
    )
    action8 = wheel_action_to_targets(env, steer_targets, speed_targets)
    return np.tile(action8, env.action_horizon).astype(np.float32)


def pid_ik_action(env, ctrl_state: Dict[str, np.ndarray]) -> np.ndarray:
    rx, ry, yaw_ref, _, _, _, _, _, _ = current_reference(env)
    px, py, yaw = [float(v) for v in env.robot.state]
    vx_ref, vy_ref = reference_velocity(env.context.ref_time)
    err = np.array([rx - px, ry - py], dtype=np.float64)
    ctrl_state["int_xy"] += err * DT
    ctrl_state["int_xy"] = np.clip(ctrl_state["int_xy"], -0.25, 0.25)
    derr = (err - ctrl_state["prev_err"]) / DT
    ctrl_state["prev_err"] = err.copy()
    v_des = np.array([vx_ref, vy_ref], dtype=np.float64) + 2.4 * err + 0.03 * ctrl_state["int_xy"] + 0.12 * derr
    speed = float(np.linalg.norm(v_des))
    if speed > V_MAX:
        v_des *= V_MAX / max(speed, 1e-9)

    yaw_err = angle_diff(yaw_ref, yaw)
    ctrl_state["int_yaw"] = float(np.clip(ctrl_state["int_yaw"] + yaw_err * DT, -0.5, 0.5))
    dyaw = (yaw_err - float(ctrl_state["prev_yaw_err"])) / DT
    ctrl_state["prev_yaw_err"] = yaw_err
    w_des = float(np.clip(3.2 * yaw_err + 0.05 * ctrl_state["int_yaw"] + 0.08 * dyaw, -W_MAX, W_MAX))
    return action_from_twist(env, float(v_des[0]), float(v_des[1]), w_des, allow_flip=True)


def mpc_ik_action(env, mpc: ChassisMPC) -> np.ndarray:
    px, py, yaw = [float(v) for v in env.robot.state]
    vx_w, vy_w = [float(v) for v in env.robot.vel_world]
    w_body = float(env.robot.w_body)
    _, _, yaw_ref, *_ = current_reference(env)
    yaw_ref_unwrapped = unwrap_near(yaw_ref, yaw)
    state = np.array([px, py, yaw, vx_w, vy_w, w_body], dtype=np.float64)
    refs = reference_stack(env.context.ref_time, TRAJ_TYPE, T_TOTAL, FOLLOW_DIST, DT, 12, yaw_ref_unwrapped)
    u0 = mpc.solve(state, refs)
    vx_des = vx_w + float(u0[0]) * DT
    vy_des = vy_w + float(u0[1]) * DT
    speed = float(np.hypot(vx_des, vy_des))
    if speed > V_MAX:
        vx_des *= V_MAX / max(speed, 1e-9)
        vy_des *= V_MAX / max(speed, 1e-9)
    w_des = float(np.clip(w_body + float(u0[2]) * DT, -W_MAX, W_MAX))
    return action_from_twist(env, vx_des, vy_des, w_des, allow_flip=True)


def collect_row(env, method_name: str, compute_time: float) -> Dict[str, float]:
    rx, ry, yaw_ref, bx, by, bdx, bdy, _, _ = current_reference(env)
    px, py, yaw = [float(v) for v in env.robot.state]
    vx, vy = [float(v) for v in env.robot.vel_world]
    pos_error = float(np.hypot(px - rx, py - ry))
    yaw_error = float(abs(wrap_to_pi(yaw - yaw_ref)))
    vel_error = float(np.hypot(vx - bdx, vy - bdy))
    return {
        "time": float(env.context.ref_time),
        "x_ref": rx,
        "y_ref": ry,
        "x_robot": px,
        "y_robot": py,
        "yaw_ref": yaw_ref,
        "yaw_robot": yaw,
        "pos_error": pos_error,
        "yaw_error": yaw_error,
        "step_compute_time": float(compute_time),
        "method_name": method_name,
        "vel_error": vel_error,
        "x_ball": bx,
        "y_ball": by,
    }


def run_traditional(method_name: str, init_state: np.ndarray) -> pd.DataFrame:
    env = make_base_env()
    env.reset(seed=SEED, ref_time=REF_TIME, init_state=init_state)
    rows: List[Dict[str, float]] = []
    ctrl_state = {
        "int_xy": np.zeros(2, dtype=np.float64),
        "prev_err": np.zeros(2, dtype=np.float64),
        "int_yaw": 0.0,
        "prev_yaw_err": 0.0,
    }
    mpc = ChassisMPC(DT, horizon=12, a_max=A_MAX, alpha_max=2.5)
    for _ in range(EPISODE_STEPS):
        t0 = time.perf_counter()
        if method_name == "PID + IK":
            action = pid_ik_action(env, ctrl_state)
        elif method_name == "MPC + IK":
            action = mpc_ik_action(env, mpc)
        else:
            raise ValueError(method_name)
        compute_time = time.perf_counter() - t0
        env.step(action)
        rows.append(collect_row(env, method_name, compute_time))
    return pd.DataFrame(rows)


def checkpoint_config_path(checkpoint: Path) -> Path:
    return checkpoint.parent.parent / "config.json"


def run_policy(method_name: str, checkpoint: Path, init_state: np.ndarray) -> pd.DataFrame:
    with checkpoint_config_path(checkpoint).open("r", encoding="utf-8") as f:
        args = json.load(f)
    args.update(
        {
            "save_folder": None,
            "enable_cuda": False,
            "use_gpu": False,
            "dt": DT,
            "t_total": T_TOTAL,
            "follow_dist": FOLLOW_DIST,
            "traj_type": TRAJ_TYPE,
            "episode_steps": EPISODE_STEPS,
            "v_wheel_max": V_WHEEL_MAX,
            "w_max": W_MAX,
            "v_max": V_MAX,
            "a_max": A_MAX,
            "steer_rate_max": STEER_RATE_MAX,
        }
    )
    env = create_env(**args)
    args = prepare_eval_args(env, args)
    alg = create_alg(**args)
    alg.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    alg.eval()
    obs, _ = env.reset(seed=SEED, ref_time=REF_TIME, init_state=init_state)
    base_env = getattr(env, "unwrapped", env)

    rows: List[Dict[str, float]] = []
    for _ in range(EPISODE_STEPS):
        t0 = time.perf_counter()
        action = policy_act_deterministic(alg.networks, obs)
        compute_time = time.perf_counter() - t0
        step_out = env.step(action)
        if len(step_out) == 5:
            obs = step_out[0]
        else:
            obs = step_out[0]
        rows.append(collect_row(base_env, method_name, compute_time))
    return pd.DataFrame(rows)


def save_method_csv(method_name: str, df: pd.DataFrame) -> Path:
    path = DATA_DIR / METHOD_FILES[method_name]
    fields = [
        "time",
        "x_ref",
        "y_ref",
        "x_robot",
        "y_robot",
        "yaw_ref",
        "yaw_robot",
        "pos_error",
        "yaw_error",
        "step_compute_time",
        "method_name",
        "vel_error",
    ]
    df.to_csv(path, columns=fields, index=False)
    return path


def stats_for(method_name: str, df: pd.DataFrame) -> Dict[str, float]:
    pos = df["pos_error"].to_numpy(dtype=float)
    yaw = df["yaw_error"].to_numpy(dtype=float)
    vel = df["vel_error"].to_numpy(dtype=float) if "vel_error" in df.columns else None
    out = {
        "method_name": method_name,
        "mean_position_error": float(np.mean(pos)),
        "max_position_error": float(np.max(pos)),
        "rmse_position_error": float(np.sqrt(np.mean(pos**2))),
        "mean_yaw_error": float(np.mean(yaw)),
        "max_yaw_error": float(np.max(yaw)),
        "rmse_yaw_error": float(np.sqrt(np.mean(yaw**2))),
    }
    if vel is not None:
        out["rmse_velocity_error"] = float(np.sqrt(np.mean(vel**2)))
    return out


def style_axis(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID_COLOR, linewidth=0.8, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig: plt.Figure, stem: str, outputs: List[Path]) -> None:
    png = PICTURE_DIR / f"{stem}.png"
    pdf = PICTURE_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    outputs.extend([png, pdf])
    plt.close(fig)


def resolve_method_csv(method_name: str) -> Path:
    expected = DATA_DIR / METHOD_FILES[method_name]
    if expected.is_file():
        return expected
    hits = sorted(Path(".").rglob(METHOD_FILES[method_name]))
    if not hits:
        raise FileNotFoundError(f"cannot find {METHOD_FILES[method_name]}")
    return hits[0]


def load_existing_data() -> Tuple[Dict[str, pd.DataFrame], List[Path]]:
    data: Dict[str, pd.DataFrame] = {}
    paths: List[Path] = []
    required = {
        "time",
        "x_ref",
        "y_ref",
        "x_robot",
        "y_robot",
        "yaw_ref",
        "yaw_robot",
        "pos_error",
        "yaw_error",
        "step_compute_time",
        "method_name",
    }
    for method in METHOD_ORDER:
        path = resolve_method_csv(method)
        df = pd.read_csv(path)
        missing = required.difference(df.columns)
        if missing:
            raise RuntimeError(f"{path} misses columns: {sorted(missing)}")
        data[method] = df
        paths.append(path)
    return data, paths


def plot_trajectory(dfs: Dict[str, pd.DataFrame], outputs: List[Path]) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ref_df = next(iter(dfs.values()))
    zoom_series = [
        {
            "x": ref_df["x_ref"],
            "y": ref_df["y_ref"],
            "color": REFERENCE_COLOR,
            "linestyle": "--",
            "linewidth": 1.7,
        }
    ]
    ax.plot(
        ref_df["x_ref"],
        ref_df["y_ref"],
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=2.0,
        label="Reference path",
    )
    for method in METHOD_ORDER:
        df = dfs[method]
        ax.plot(df["x_robot"], df["y_robot"], color=METHOD_COLORS[method], linewidth=2.0, label=method)
        zoom_series.append(
            {
                "x": df["x_robot"],
                "y": df["y_robot"],
                "color": METHOD_COLORS[method],
                "linewidth": 1.6,
            }
        )
    add_trajectory_inset(
        ax,
        zoom_series,
        xlim=(2.36, 2.86),
        ylim=(1.06, 1.72),
        loc="upper left",
        label="top corner detail",
    )
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_aspect("equal", adjustable="box")
    style_axis(ax)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=9,
    )
    save_fig(fig, "fig5_6_method_trajectory_compare", outputs)


def plot_corner_zoom(dfs: Dict[str, pd.DataFrame], outputs: List[Path]) -> None:
    ref_df = next(iter(dfs.values()))
    x_ref = ref_df["x_ref"].to_numpy(dtype=float)
    y_ref = ref_df["y_ref"].to_numpy(dtype=float)
    heading = np.unwrap(np.arctan2(np.gradient(y_ref), np.gradient(x_ref)))
    turn_rate = np.abs(np.gradient(heading))
    candidates = np.where(turn_rate > 0.35 * float(np.max(turn_rate)))[0]
    candidates = candidates[candidates > 30]
    idx = int(candidates[0]) if len(candidates) else int(np.argmax(turn_rate))
    lo = max(0, idx - 70)
    hi = min(len(ref_df), idx + 140)

    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.plot(
        ref_df["x_ref"].iloc[lo:hi],
        ref_df["y_ref"].iloc[lo:hi],
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=2.0,
        label="Reference path",
    )
    xs = [ref_df["x_ref"].iloc[lo:hi].to_numpy()]
    ys = [ref_df["y_ref"].iloc[lo:hi].to_numpy()]
    for method in METHOD_ORDER:
        df = dfs[method]
        seg = df.iloc[lo:hi]
        ax.plot(seg["x_robot"], seg["y_robot"], color=METHOD_COLORS[method], linewidth=2.0, label=method)
        xs.append(seg["x_robot"].to_numpy())
        ys.append(seg["y_robot"].to_numpy())
    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    preferred_xlim = (2.45, 2.95)
    preferred_ylim = (-1.75, -0.35)
    inside = (
        (x_ref >= preferred_xlim[0])
        & (x_ref <= preferred_xlim[1])
        & (y_ref >= preferred_ylim[0])
        & (y_ref <= preferred_ylim[1])
    )
    if int(np.sum(inside)) >= 20:
        ax.set_xlim(*preferred_xlim)
        ax.set_ylim(*preferred_ylim)
    else:
        x_mid = 0.5 * (float(np.min(x_all)) + float(np.max(x_all)))
        y_mid = 0.5 * (float(np.min(y_all)) + float(np.max(y_all)))
        half_span = 0.5 * max(float(np.ptp(x_all)), float(np.ptp(y_all))) + 0.06
        ax.set_xlim(x_mid - half_span, x_mid + half_span)
        ax.set_ylim(y_mid - half_span, y_mid + half_span)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_aspect("equal", adjustable="box")
    style_axis(ax)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=9,
    )
    save_fig(fig, "fig5_7_method_corner_zoom_compare", outputs)


def plot_error(dfs: Dict[str, pd.DataFrame], field: str, ylabel: str, stem: str, outputs: List[Path]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for method in METHOD_ORDER:
        df = dfs[method]
        ax.plot(df["time"], df[field], color=METHOD_COLORS[method], linewidth=1.7, label=method)
    ax.set_xlabel("time / s")
    ax.set_ylabel(ylabel)
    style_axis(ax)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    save_fig(fig, stem, outputs)


def compute_time_ms(df: pd.DataFrame) -> np.ndarray:
    raw = df["step_compute_time"].to_numpy(dtype=float)
    mean_raw = float(np.mean(raw))
    max_raw = float(np.max(raw))
    # Unit rule:
    # - The timers in this repo are usually recorded by time.perf_counter(), so
    #   very small values (mean < 0.1 and max < 1) are treated as seconds and
    #   converted to ms.
    # - If values are already in a typical millisecond range (mean < 1 and
    #   max < 10, but not tiny enough to be seconds), keep them as ms.
    # - Larger values are also kept as ms to avoid double conversion.
    if mean_raw < 0.1 and max_raw < 1.0:
        return raw * 1000.0
    return raw


def write_compute_stats(dfs: Dict[str, pd.DataFrame]) -> Tuple[Path, List[Dict[str, object]], Dict[str, np.ndarray]]:
    time_by_method: Dict[str, np.ndarray] = {}
    rows: List[Dict[str, object]] = []
    for method in METHOD_ORDER:
        values_ms = compute_time_ms(dfs[method])
        time_by_method[method] = values_ms
        mean_ms = float(np.mean(values_ms))
        rows.append(
            {
                "method_name": method,
                "mean_step_time_ms": mean_ms,
                "std_step_time_ms": float(np.std(values_ms)),
                "max_step_time_ms": float(np.max(values_ms)),
                "min_step_time_ms": float(np.min(values_ms)),
                "control_period_ms": CONTROL_PERIOD_MS,
                "real_time_ratio": mean_ms / CONTROL_PERIOD_MS,
                "need_online_optimization": NEED_ONLINE_OPTIMIZATION[method],
                "need_ik": NEED_IK[method],
            }
        )
    path = DATA_DIR / "table5_4_method_compute_time_stats.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path, rows, time_by_method


def plot_compute_time(time_by_method: Dict[str, np.ndarray], outputs: List[Path]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    data = [time_by_method[method] for method in METHOD_ORDER]
    means = [float(np.mean(values)) for values in data]
    enough_samples = all(len(values) > 1 for values in data)
    if enough_samples:
        box = ax.boxplot(
            data,
            labels=METHOD_ORDER,
            showfliers=False,
            patch_artist=True,
            widths=0.55,
        )
        for patch, method in zip(box["boxes"], METHOD_ORDER):
            patch.set_facecolor(METHOD_COLORS[method])
            patch.set_alpha(0.55)
            patch.set_edgecolor(METHOD_COLORS[method])
        for element in ["whiskers", "caps", "medians"]:
            for item in box[element]:
                item.set_color("#333333")
                item.set_linewidth(1.1)
    else:
        stds = [float(np.std(values)) for values in data]
        ax.bar(METHOD_ORDER, means, yerr=stds, color=[METHOD_COLORS[m] for m in METHOD_ORDER], alpha=0.75)
    x_positions = np.arange(1, len(METHOD_ORDER) + 1)
    ax.scatter(x_positions, means, color="#222222", marker="D", s=22, zorder=3)
    for x, mean_ms in zip(x_positions, means):
        label_y = min(mean_ms + 0.16, COMPUTE_TIME_YLIM_MS[1] - 0.18)
        ax.text(x, label_y, f"{mean_ms:.2f}", ha="center", va="bottom", fontsize=8, color="#222222")
    ax.set_ylim(*COMPUTE_TIME_YLIM_MS)
    ax.set_yticks(np.arange(COMPUTE_TIME_YLIM_MS[0], COMPUTE_TIME_YLIM_MS[1] + 0.1, 1.0))
    ax.set_ylabel("computation time / ms")
    style_axis(ax)
    save_fig(fig, "fig5_10_method_compute_time_compare", outputs)


def write_tracking_latex(stats_path: Path) -> Path:
    df = pd.read_csv(stats_path)
    path = DATA_DIR / "table5_3_basic_tracking_error_stats_latex.txt"
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"方法 & $\bar e_p$/m & $e_{p,\max}$/m & RMSE($e_p$)/m & RMSE($e_\psi$)/rad \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"{row['method_name']} & {row['mean_position_error']:.4f} & "
            f"{row['max_position_error']:.4f} & {row['rmse_position_error']:.4f} & "
            f"{row['rmse_yaw_error']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_compute_latex(compute_rows: List[Dict[str, object]]) -> Path:
    path = DATA_DIR / "table5_4_method_compute_time_stats_latex.txt"
    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"方法 & $\bar t_c$/ms & $t_{c,\max}$/ms & 是否在线优化 & 是否使用IK & 实时性比例 \\",
        r"\midrule",
    ]
    for row in compute_rows:
        lines.append(
            f"{row['method_name']} & {row['mean_step_time_ms']:.3f} & "
            f"{row['max_step_time_ms']:.3f} & {row['need_online_optimization']} & "
            f"{row['need_ik']} & {row['real_time_ratio']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    ensure_dirs()
    data, csv_paths = load_existing_data()

    figure_paths: List[Path] = []
    plot_trajectory(data, figure_paths)
    plot_corner_zoom(data, figure_paths)
    plot_error(data, "pos_error", "position error / m", "fig5_8_method_position_error_compare", figure_paths)
    plot_error(data, "yaw_error", "yaw error / rad", "fig5_9_method_yaw_error_compare", figure_paths)

    stats = [stats_for(method, data[method]) for method in METHOD_ORDER]
    stats_path = DATA_DIR / "table5_3_basic_tracking_error_stats.csv"
    with stats_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        writer.writeheader()
        writer.writerows(stats)

    compute_stats_path, compute_rows, time_by_method = write_compute_stats(data)
    plot_compute_time(time_by_method, figure_paths)
    tracking_latex_path = write_tracking_latex(stats_path)
    compute_latex_path = write_compute_latex(compute_rows)

    print("CSV paths:")
    for path in csv_paths:
        print(path.resolve())
    print("Figure paths:")
    for path in figure_paths:
        print(path.resolve())
    print("table5_3_basic_tracking_error_stats.csv:")
    print(stats_path.read_text(encoding="utf-8").strip())
    print("table5_4_method_compute_time_stats.csv:")
    print(compute_stats_path.read_text(encoding="utf-8").strip())
    print("LaTeX table paths:")
    print(tracking_latex_path.resolve())
    print(compute_latex_path.resolve())
    print("Statistics rows:")
    for row in stats:
        print(row)
    print(stats_path.resolve())
    print(compute_stats_path.resolve())


if __name__ == "__main__":
    main()
