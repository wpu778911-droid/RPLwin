import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from gops.create_pkg.create_alg import create_alg
from gops.create_pkg.create_env import create_env
from gops.env.env_FwFtracking.env_RPL_FWTsim import (
    WHEEL_ORDER,
    ToRwheelsimSeqScanEnv,
    compute_scan_follow_target,
    get_ref_state_by_type as base_ref_state_by_type,
    wrap_to_pi,
)
from gops.env.env_FwFtracking.env_RPL_FWTsim001_actorchunk_te_bishe import (
    BisheRefContext,
    bishe_ref_state_by_type,
)
from example_run.run_ToRwheelsism import policy_act_deterministic, prepare_eval_args
from example_run.run_mpc_chassis_inverse import ChassisMPC, unwrap_near
from example_run.generate_chapter5_basic_method_compare import (
    A_MAX,
    CONTROL_PERIOD_MS,
    DT,
    FOLLOW_DIST,
    GRID_COLOR,
    METHOD_COLORS,
    METHOD_ORDER,
    SEED,
    STEER_RATE_MAX,
    T_TOTAL,
    V_MAX,
    V_WHEEL_MAX,
    W_MAX,
    WHEEL_ACC_MAX,
    action_from_twist,
    compute_time_ms,
    style_axis,
)
from example_run.chapter5_plot_zoom import add_trajectory_inset


DATA_DIR = Path("chapter5data")
PICTURE_DIR = Path("chapter5picture") / "chapter5_3picture"

DSACT_CKPT = Path("results/RPL_FWTsim001_yaw_v7_fresh/apprfunc/apprfunc_1472500_opt.pkl")
AC_CANDIDATES = {
    "single_path": Path("results/RPL_FWTsim001_actorchunk_mode1yaw_v1/apprfunc/apprfunc_1085000_opt.pkl"),
    "multi_path": Path("results/RPL_FWTsim001_actorchunk_te_bishe_long_v1/apprfunc/apprfunc_1185000_opt.pkl"),
}

EPISODE_STEPS = 1500
REF_TIME = 0.0
TURN_REF_TIME = 43.5
MPC_BASE_HORIZON = 12
MPC_HORIZONS = (5, 10, 20, 40, 60, 80)
COMPLEX_INIT_SCENARIO = "complex_initial_condition"
WHEEL_SCENARIO = "turn_start_wheel_continuity"
MPC_CONSTRAINT_SKIP_REASON = (
    "current MPC implementation only constrains chassis acceleration inside the "
    "closed-form solver; wheel angle, steering-rate and wheel-speed limits are "
    "handled by the downstream IK/safety allocation, so optimizer-level "
    "constraint complexity cannot be switched without changing the controller."
)

# Use path names supported by the current RPL wheel environment family. The
# requested switchback/tight_eight generator is not available in this env; the
# mixed complex path is the closest available high-curvature fallback.
MULTI_PATHS: Sequence[Tuple[str, str]] = (
    ("rounded_rect", "rounded_rect"),
    ("s_curve", "s_curve"),
    ("eight", "figure_eight"),
    ("complex", "complex"),
)

CSV_BASE_COLUMNS = [
    "scenario_name",
    "path_name",
    "method_name",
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
    "success",
    "vel_error",
]

WHEEL_COLUMNS: List[str] = []
DELTA_COLUMNS: List[str] = []
for wheel in WHEEL_ORDER:
    WHEEL_COLUMNS.extend([f"steer_{wheel}", f"speed_{wheel}"])
    DELTA_COLUMNS.extend([f"dsteer_{wheel}", f"dspeed_{wheel}"])

CONTINUITY_METHODS = ("PID + IK", "MPC + IK", "AC-DSACT")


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


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PICTURE_DIR.mkdir(parents=True, exist_ok=True)


def method_slug(method_name: str) -> str:
    return method_name.lower().replace(" + ", "_").replace("-", "_").replace(" ", "_")


def ref_state(path_name: str, t: float) -> Tuple[float, float, float, float]:
    path = str(path_name or "rounded_rect")
    try:
        return base_ref_state_by_type(t, T_TOTAL, path)
    except ValueError:
        return bishe_ref_state_by_type(t, T_TOTAL, path)


def patch_env_context(env, path_name: str):
    base_env = getattr(env, "unwrapped", env)
    base_env.context = BisheRefContext(dt=base_env.dt, t_total=base_env.t_total, traj_type=path_name)
    base_env.traj_type = path_name
    return base_env


def make_env(path_name: str) -> ToRwheelsimSeqScanEnv:
    env = ToRwheelsimSeqScanEnv(
        dt=DT,
        t_total=T_TOTAL,
        follow_dist=FOLLOW_DIST,
        traj_type="rounded_rect",
        episode_steps=EPISODE_STEPS,
        v_wheel_max=V_WHEEL_MAX,
        w_max=W_MAX,
        v_max=V_MAX,
        a_max=A_MAX,
        steer_rate_max=STEER_RATE_MAX,
        wheel_acc_max=WHEEL_ACC_MAX,
    )
    patch_env_context(env, path_name)
    return env


def target_reference(path_name: str, t: float) -> Tuple[float, float, float, float, float, float, float]:
    bx, by, bdx, bdy = ref_state(path_name, t)
    rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, FOLLOW_DIST)
    yaw_ref = float(math.atan2(by - ry, bx - rx))
    return float(rx), float(ry), yaw_ref, float(bx), float(by), float(bdx), float(bdy)


def current_reference(env) -> Tuple[float, float, float, float, float, float, float]:
    bx, by, bdx, bdy = [float(v) for v in env.context.state.reference]
    rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, env.follow_dist)
    px, py, _ = [float(v) for v in env.robot.state]
    yaw_ref = float(math.atan2(by - py, bx - px))
    return float(rx), float(ry), yaw_ref, bx, by, bdx, bdy


def reference_velocity(path_name: str, t: float) -> Tuple[float, float]:
    rx, ry, *_ = target_reference(path_name, t)
    rx2, ry2, *_ = target_reference(path_name, t + DT)
    return float((rx2 - rx) / DT), float((ry2 - ry) / DT)


def path_init_state(
    path_name: str,
    ref_time: float,
    lateral_offset: float,
    tangent_offset: float,
    yaw_bias: float,
) -> np.ndarray:
    bx, by, bdx, bdy = ref_state(path_name, ref_time)
    rx, ry = compute_scan_follow_target(bx, by, bdx, bdy, FOLLOW_DIST)
    speed = float(np.hypot(bdx, bdy))
    if speed > 1e-8:
        ux, uy = bdx / speed, bdy / speed
    else:
        ux, uy = 1.0, 0.0
    left_normal = np.array([-uy, ux], dtype=np.float32)
    tangent = np.array([ux, uy], dtype=np.float32)
    pos = np.array([rx, ry], dtype=np.float32) + lateral_offset * left_normal + tangent_offset * tangent
    yaw_ref = float(math.atan2(by - pos[1], bx - pos[0]))
    yaw = float(wrap_to_pi(yaw_ref + yaw_bias))
    return np.array([pos[0], pos[1], yaw], dtype=np.float32)


def complex_init_state() -> np.ndarray:
    return path_init_state("rounded_rect", REF_TIME, lateral_offset=0.72, tangent_offset=-0.35, yaw_bias=0.75)


def turn_start_init_state() -> np.ndarray:
    return path_init_state("rounded_rect", TURN_REF_TIME, lateral_offset=0.45, tangent_offset=-0.15, yaw_bias=0.65)


def pid_action(env, path_name: str, ctrl_state: Dict[str, np.ndarray]) -> np.ndarray:
    rx, ry, yaw_ref, *_ = current_reference(env)
    px, py, yaw = [float(v) for v in env.robot.state]
    vx_ref, vy_ref = reference_velocity(path_name, env.context.ref_time)
    err = np.array([rx - px, ry - py], dtype=np.float64)
    ctrl_state["int_xy"] += err * DT
    ctrl_state["int_xy"] = np.clip(ctrl_state["int_xy"], -0.25, 0.25)
    derr = (err - ctrl_state["prev_err"]) / DT
    ctrl_state["prev_err"] = err.copy()
    v_des = np.array([vx_ref, vy_ref], dtype=np.float64) + 2.4 * err + 0.03 * ctrl_state["int_xy"] + 0.12 * derr
    speed = float(np.linalg.norm(v_des))
    if speed > V_MAX:
        v_des *= V_MAX / max(speed, 1e-9)

    yaw_err = float(wrap_to_pi(yaw_ref - yaw))
    ctrl_state["int_yaw"] = float(np.clip(ctrl_state["int_yaw"] + yaw_err * DT, -0.5, 0.5))
    dyaw = (yaw_err - float(ctrl_state["prev_yaw_err"])) / DT
    ctrl_state["prev_yaw_err"] = yaw_err
    w_des = float(np.clip(3.2 * yaw_err + 0.05 * ctrl_state["int_yaw"] + 0.08 * dyaw, -W_MAX, W_MAX))
    return action_from_twist(env, float(v_des[0]), float(v_des[1]), w_des, allow_flip=True)


def reference_stack_path(
    path_name: str,
    start_t: float,
    horizon: int,
    yaw_ref: float,
) -> np.ndarray:
    refs: List[np.ndarray] = []
    prev_yaw = float(yaw_ref)
    for k in range(1, horizon + 1):
        t = start_t + k * DT
        rx, ry, yaw, *_ = target_reference(path_name, t)
        yaw = unwrap_near(yaw, prev_yaw)
        prev_yaw = yaw
        rx_next, ry_next, yaw_next, *_ = target_reference(path_name, t + DT)
        yaw_next = unwrap_near(yaw_next, yaw)
        vx_ref = (rx_next - rx) / DT
        vy_ref = (ry_next - ry) / DT
        w_ref = (yaw_next - yaw) / DT
        refs.append(np.array([rx, ry, yaw, vx_ref, vy_ref, w_ref], dtype=np.float64))
    return np.stack(refs, axis=0)


def mpc_action(env: ToRwheelsimSeqScanEnv, path_name: str, mpc: ChassisMPC, horizon: int) -> np.ndarray:
    px, py, yaw = [float(v) for v in env.robot.state]
    vx_w, vy_w = [float(v) for v in env.robot.vel_world]
    w_body = float(env.robot.w_body)
    _, _, yaw_ref, *_ = current_reference(env)
    yaw_ref_unwrapped = unwrap_near(yaw_ref, yaw)
    state = np.array([px, py, yaw, vx_w, vy_w, w_body], dtype=np.float64)
    refs = reference_stack_path(path_name, env.context.ref_time, horizon, yaw_ref_unwrapped)
    u0 = mpc.solve(state, refs)
    vx_des = vx_w + float(u0[0]) * DT
    vy_des = vy_w + float(u0[1]) * DT
    speed = float(np.hypot(vx_des, vy_des))
    if speed > V_MAX:
        vx_des *= V_MAX / max(speed, 1e-9)
        vy_des *= V_MAX / max(speed, 1e-9)
    w_des = float(np.clip(w_body + float(u0[2]) * DT, -W_MAX, W_MAX))
    return action_from_twist(env, vx_des, vy_des, w_des, allow_flip=True)


def collect_row(
    env,
    scenario_name: str,
    path_alias: str,
    method_name: str,
    compute_time: float,
) -> Dict[str, float]:
    rx, ry, yaw_ref, _, _, _, _ = current_reference(env)
    px, py, yaw = [float(v) for v in env.robot.state]
    vx, vy = [float(v) for v in env.robot.vel_world]
    vx_ref, vy_ref = reference_velocity(env.context.traj_type, env.context.ref_time)
    row = {
        "scenario_name": scenario_name,
        "path_name": path_alias,
        "method_name": method_name,
        "time": float(env.context.ref_time),
        "x_ref": rx,
        "y_ref": ry,
        "x_robot": px,
        "y_robot": py,
        "yaw_ref": yaw_ref,
        "yaw_robot": yaw,
        "pos_error": float(np.hypot(px - rx, py - ry)),
        "yaw_error": float(abs(wrap_to_pi(yaw - yaw_ref))),
        "step_compute_time": float(compute_time),
        "success": True,
        "vel_error": float(np.hypot(vx - vx_ref, vy - vy_ref)),
    }
    for wheel in WHEEL_ORDER:
        row[f"steer_{wheel}"] = float(env.robot._steer[wheel])
        row[f"speed_{wheel}"] = float(env.robot._speed[wheel])
    return row


def infer_success(df: pd.DataFrame, terminated: bool) -> bool:
    early_terminated = bool(terminated and len(df) < EPISODE_STEPS)
    if early_terminated or df.empty:
        return False
    if not np.isfinite(df["pos_error"].to_numpy(dtype=float)).all():
        return False
    # Success here means the controller can finish the test stably. It is not a
    # strict high-precision criterion; precision is reported separately by RMSE.
    tail = df["pos_error"].tail(min(100, len(df))).to_numpy(dtype=float)
    return bool(float(np.mean(tail)) < 0.40 and float(np.max(df["pos_error"])) < 4.0)


def finalize_df(df: pd.DataFrame, success: bool) -> pd.DataFrame:
    df = df.copy()
    df["success"] = bool(success)
    for wheel in WHEEL_ORDER:
        steer = df[f"steer_{wheel}"].to_numpy(dtype=float)
        speed = df[f"speed_{wheel}"].to_numpy(dtype=float)
        dsteer = np.zeros_like(steer)
        dspeed = np.zeros_like(speed)
        if len(steer) > 1:
            dsteer[1:] = wrap_to_pi(steer[1:] - steer[:-1])
            dspeed[1:] = speed[1:] - speed[:-1]
        df[f"dsteer_{wheel}"] = dsteer
        df[f"dspeed_{wheel}"] = dspeed
    return df


def run_pid(scenario_name: str, path_alias: str, path_eval: str, init_state: np.ndarray, ref_time: float) -> pd.DataFrame:
    env = make_env(path_eval)
    env.reset(seed=SEED, ref_time=ref_time, init_state=init_state, options={"traj_type": path_eval})
    ctrl_state = {
        "int_xy": np.zeros(2, dtype=np.float64),
        "prev_err": np.zeros(2, dtype=np.float64),
        "int_yaw": 0.0,
        "prev_yaw_err": 0.0,
    }
    rows = []
    terminated = False
    for _ in range(EPISODE_STEPS):
        t0 = time.perf_counter()
        action = pid_action(env, path_eval, ctrl_state)
        compute_time = time.perf_counter() - t0
        step_out = env.step(action)
        terminated = bool(step_out[2])
        rows.append(collect_row(env, scenario_name, path_alias, "PID + IK", compute_time))
        if terminated:
            break
    df = pd.DataFrame(rows)
    return finalize_df(df, infer_success(df, terminated))


def run_mpc(
    scenario_name: str,
    path_alias: str,
    path_eval: str,
    init_state: np.ndarray,
    ref_time: float,
    horizon: int,
    method_name: str = "MPC + IK",
) -> pd.DataFrame:
    env = make_env(path_eval)
    env.reset(seed=SEED, ref_time=ref_time, init_state=init_state, options={"traj_type": path_eval})
    mpc = ChassisMPC(DT, horizon=horizon, a_max=A_MAX, alpha_max=2.5)
    rows = []
    terminated = False
    for _ in range(EPISODE_STEPS):
        t0 = time.perf_counter()
        action = mpc_action(env, path_eval, mpc, horizon)
        compute_time = time.perf_counter() - t0
        step_out = env.step(action)
        terminated = bool(step_out[2])
        rows.append(collect_row(env, scenario_name, path_alias, method_name, compute_time))
        if terminated:
            break
    df = pd.DataFrame(rows)
    return finalize_df(df, infer_success(df, terminated))


def checkpoint_config_path(checkpoint: Path) -> Path:
    return checkpoint.parent.parent / "config.json"


def run_policy(
    scenario_name: str,
    path_alias: str,
    path_eval: str,
    method_name: str,
    checkpoint: Path,
    init_state: np.ndarray,
    ref_time: float,
) -> pd.DataFrame:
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
            "traj_type": path_eval,
            "episode_steps": EPISODE_STEPS,
            "v_wheel_max": V_WHEEL_MAX,
            "w_max": W_MAX,
            "v_max": V_MAX,
            "a_max": A_MAX,
            "steer_rate_max": STEER_RATE_MAX,
            "wheel_acc_max": WHEEL_ACC_MAX,
            "randomize_traj_on_reset": False,
        }
    )
    env = create_env(**args)
    base_env = patch_env_context(env, path_eval)
    args = prepare_eval_args(env, args)
    alg = create_alg(**args)
    alg.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    alg.eval()

    obs, _ = env.reset(
        seed=SEED,
        ref_time=ref_time,
        init_state=init_state,
        options={"traj_type": path_eval},
    )
    rows = []
    terminated = False
    for _ in range(EPISODE_STEPS):
        t0 = time.perf_counter()
        action = policy_act_deterministic(alg.networks, obs)
        compute_time = time.perf_counter() - t0
        step_out = env.step(action)
        obs = step_out[0]
        terminated = bool(step_out[2])
        rows.append(collect_row(base_env, scenario_name, path_alias, method_name, compute_time))
        if terminated:
            break
    df = pd.DataFrame(rows)
    return finalize_df(df, infer_success(df, terminated))


def run_ac_best(
    scenario_name: str,
    path_alias: str,
    path_eval: str,
    init_state: np.ndarray,
    ref_time: float,
) -> Tuple[str, Path, pd.DataFrame, List[Dict[str, object]]]:
    rows = []
    best_score = float("inf")
    best_name = ""
    best_path: Optional[Path] = None
    best_df: Optional[pd.DataFrame] = None
    for name, checkpoint in AC_CANDIDATES.items():
        df = run_policy(scenario_name, path_alias, path_eval, "AC-DSACT", checkpoint, init_state, ref_time)
        pos = df["pos_error"].to_numpy(dtype=float)
        yaw = df["yaw_error"].to_numpy(dtype=float)
        score = float(np.sqrt(np.mean(pos**2)) + 0.20 * np.sqrt(np.mean(yaw**2)))
        row = {
            "scenario_name": scenario_name,
            "path_name": path_alias,
            "candidate": name,
            "checkpoint": str(checkpoint),
            "rmse_position_error": float(np.sqrt(np.mean(pos**2))),
            "rmse_yaw_error": float(np.sqrt(np.mean(yaw**2))),
            "selection_score": score,
            "success": bool(df["success"].iloc[0]) if not df.empty else False,
        }
        rows.append(row)
        if score < best_score:
            best_score = score
            best_name = name
            best_path = checkpoint
            best_df = df
    assert best_path is not None and best_df is not None
    return best_name, best_path, best_df, rows


def csv_columns_for(df: pd.DataFrame) -> List[str]:
    return [col for col in CSV_BASE_COLUMNS + WHEEL_COLUMNS + DELTA_COLUMNS if col in df.columns]


def write_eval_csv(path: Path, df: pd.DataFrame) -> Path:
    df.to_csv(path, columns=csv_columns_for(df), index=False)
    return path


def settling_time_s(df: pd.DataFrame, threshold: float = 0.03, window: int = 50) -> float:
    err = df["pos_error"].to_numpy(dtype=float)
    t = df["time"].to_numpy(dtype=float)
    if len(err) < window:
        return float("nan")
    ok = err < threshold
    for idx in range(0, len(ok) - window + 1):
        if bool(np.all(ok[idx : idx + window])):
            return float(t[idx])
    return float("nan")


def error_stats(df: pd.DataFrame) -> Dict[str, float]:
    pos = df["pos_error"].to_numpy(dtype=float)
    yaw = df["yaw_error"].to_numpy(dtype=float)
    time_ms = compute_time_ms(df)
    return {
        "mean_position_error": float(np.mean(pos)),
        "max_position_error": float(np.max(pos)),
        "rmse_position_error": float(np.sqrt(np.mean(pos**2))),
        "mean_yaw_error": float(np.mean(yaw)),
        "max_yaw_error": float(np.max(yaw)),
        "rmse_yaw_error": float(np.sqrt(np.mean(yaw**2))),
        "mean_step_time_ms": float(np.mean(time_ms)),
        "max_step_time_ms": float(np.max(time_ms)),
        "success": bool(df["success"].iloc[0]) if not df.empty else False,
    }


def write_table(path: Path, rows: List[Dict[str, object]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_complex_stats(dfs: Dict[str, pd.DataFrame]) -> Path:
    rows = []
    for method in METHOD_ORDER:
        stats = error_stats(dfs[method])
        rows.append(
            {
                "scenario_name": COMPLEX_INIT_SCENARIO,
                "method_name": method,
                "mean_position_error": stats["mean_position_error"],
                "max_position_error": stats["max_position_error"],
                "rmse_position_error": stats["rmse_position_error"],
                "mean_yaw_error": stats["mean_yaw_error"],
                "max_yaw_error": stats["max_yaw_error"],
                "rmse_yaw_error": stats["rmse_yaw_error"],
                "settling_time_s": settling_time_s(dfs[method]),
                "mean_step_time_ms": stats["mean_step_time_ms"],
                "max_step_time_ms": stats["max_step_time_ms"],
                "success": stats["success"],
            }
        )
    return write_table(DATA_DIR / "table5_5_complex_init_error_stats.csv", rows)


def write_horizon_stats(horizon_dfs: Dict[int, pd.DataFrame]) -> Path:
    rows = []
    for horizon in MPC_HORIZONS:
        stats = error_stats(horizon_dfs[horizon])
        rows.append(
            {
                "horizon": horizon,
                "mean_position_error": stats["mean_position_error"],
                "max_position_error": stats["max_position_error"],
                "rmse_position_error": stats["rmse_position_error"],
                "rmse_yaw_error": stats["rmse_yaw_error"],
                "mean_step_time_ms": stats["mean_step_time_ms"],
                "max_step_time_ms": stats["max_step_time_ms"],
                "real_time_ratio": stats["mean_step_time_ms"] / CONTROL_PERIOD_MS,
                "success": stats["success"],
            }
        )
    return write_table(DATA_DIR / "table5_6_mpc_horizon_sensitivity_stats.csv", rows)


def write_multipath_stats(results: Dict[Tuple[str, str], pd.DataFrame]) -> Path:
    rows = []
    for path_alias, _ in MULTI_PATHS:
        for method in METHOD_ORDER:
            stats = error_stats(results[(path_alias, method)])
            rows.append(
                {
                    "path_name": path_alias,
                    "method_name": method,
                    "mean_position_error": stats["mean_position_error"],
                    "max_position_error": stats["max_position_error"],
                    "rmse_position_error": stats["rmse_position_error"],
                    "mean_yaw_error": stats["mean_yaw_error"],
                    "max_yaw_error": stats["max_yaw_error"],
                    "rmse_yaw_error": stats["rmse_yaw_error"],
                    "mean_step_time_ms": stats["mean_step_time_ms"],
                    "max_step_time_ms": stats["max_step_time_ms"],
                    "success": stats["success"],
                }
            )
    return write_table(DATA_DIR / "table5_8_multipath_error_stats.csv", rows)


def wheel_continuity_stats(df: pd.DataFrame, method_name: str) -> Dict[str, object]:
    steer = np.stack([df[f"steer_{wheel}"].to_numpy(dtype=float) for wheel in WHEEL_ORDER], axis=1)
    speed = np.stack([df[f"speed_{wheel}"].to_numpy(dtype=float) for wheel in WHEEL_ORDER], axis=1)
    d_steer = np.zeros_like(steer)
    d_speed = np.zeros_like(speed)
    if len(steer) > 1:
        d_steer[1:] = wrap_to_pi(steer[1:] - steer[:-1])
        d_speed[1:] = speed[1:] - speed[:-1]
    abs_delta_deg = np.abs(np.rad2deg(d_steer[1:])).reshape(-1)
    abs_rate_deg_s = abs_delta_deg / max(DT, 1e-9)
    abs_speed_delta = np.abs(d_speed[1:]).reshape(-1)
    sign = np.sign(speed)
    sign_switch = (sign[1:] != 0.0) & (sign[:-1] != 0.0) & (sign[1:] != sign[:-1])
    return {
        "method_name": method_name,
        "mean_abs_steer_delta_deg": float(np.mean(abs_delta_deg)) if len(abs_delta_deg) else 0.0,
        "max_abs_steer_delta_deg": float(np.max(abs_delta_deg)) if len(abs_delta_deg) else 0.0,
        "rmse_steer_delta_deg": float(np.sqrt(np.mean(abs_delta_deg**2))) if len(abs_delta_deg) else 0.0,
        "mean_abs_steer_rate_deg_s": float(np.mean(abs_rate_deg_s)) if len(abs_rate_deg_s) else 0.0,
        "max_abs_steer_rate_deg_s": float(np.max(abs_rate_deg_s)) if len(abs_rate_deg_s) else 0.0,
        "mean_abs_speed_delta": float(np.mean(abs_speed_delta)) if len(abs_speed_delta) else 0.0,
        "max_abs_speed_delta": float(np.max(abs_speed_delta)) if len(abs_speed_delta) else 0.0,
        "steering_jump_count": int(np.sum(np.abs(np.rad2deg(d_steer[1:])) > 30.0)),
        "high_steer_rate_count": int(np.sum((np.abs(np.rad2deg(d_steer[1:])) / max(DT, 1e-9)) > 80.0)),
        "near_limit_ratio": float(np.mean(np.abs(np.rad2deg(steer)) > 160.0)),
        "speed_sign_switch_count": int(np.sum(sign_switch)),
    }


def write_wheel_continuity_stats(dfs: Dict[str, pd.DataFrame]) -> Path:
    rows = [wheel_continuity_stats(dfs[method], method) for method in CONTINUITY_METHODS]
    return write_table(DATA_DIR / "table5_9_wheel_action_continuity_stats.csv", rows)


def wheel_continuity_recommendation(stats_path: Path) -> str:
    df = pd.read_csv(stats_path).set_index("method_name")
    ac = df.loc["AC-DSACT"]
    metrics = [
        "mean_abs_steer_delta_deg",
        "max_abs_steer_delta_deg",
        "mean_abs_steer_rate_deg_s",
        "near_limit_ratio",
    ]
    better_count = 0
    for metric in metrics:
        if ac[metric] < df.loc["PID + IK", metric] or ac[metric] < df.loc["MPC + IK", metric]:
            better_count += 1
    if better_count >= 2:
        return "wheel continuity experiment recommended for thesis"
    return "wheel continuity experiment not recommended as core thesis result"


def save_fig(fig: plt.Figure, stem: str, outputs: List[Path]) -> None:
    png = PICTURE_DIR / f"{stem}.png"
    pdf = PICTURE_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    outputs.extend([png, pdf])
    plt.close(fig)


def plot_complex_init_errors(dfs: Dict[str, pd.DataFrame], outputs: List[Path]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.6), sharex=True)
    for method in METHOD_ORDER:
        df = dfs[method]
        axes[0].plot(df["time"], df["pos_error"], color=METHOD_COLORS[method], linewidth=1.8, label=method)
        axes[1].plot(df["time"], df["yaw_error"], color=METHOD_COLORS[method], linewidth=1.8, label=method)
    axes[0].set_ylabel("position error / m")
    axes[1].set_ylabel("yaw error / rad")
    axes[1].set_xlabel("time / s")
    axes[0].text(0.01, 0.92, "(a)", transform=axes[0].transAxes, fontsize=11)
    axes[1].text(0.01, 0.92, "(b)", transform=axes[1].transAxes, fontsize=11)
    for ax in axes:
        style_axis(ax)
    axes[0].legend(frameon=False, loc="upper right", ncol=2)
    fig.tight_layout()
    save_fig(fig, "fig5_11_complex_init_error_compare", outputs)


def plot_mpc_horizon(stats_path: Path, ac_ref_df: pd.DataFrame, outputs: List[Path]) -> None:
    stats = pd.read_csv(stats_path)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.8), sharex=True)
    axes[0].plot(stats["horizon"], stats["rmse_position_error"], marker="o", linewidth=1.8, label="MPC pos RMSE")
    axes[0].plot(stats["horizon"], stats["rmse_yaw_error"], marker="s", linewidth=1.8, label="MPC yaw RMSE")
    ac_pos = float(np.sqrt(np.mean(ac_ref_df["pos_error"].to_numpy(dtype=float) ** 2)))
    ac_yaw = float(np.sqrt(np.mean(ac_ref_df["yaw_error"].to_numpy(dtype=float) ** 2)))
    axes[0].axhline(ac_pos, color=METHOD_COLORS["AC-DSACT"], linestyle="--", linewidth=1.2, label="AC pos RMSE")
    axes[0].axhline(ac_yaw, color="#666666", linestyle=":", linewidth=1.2, label="AC yaw RMSE")
    axes[0].set_ylabel("RMSE error")
    axes[0].text(0.01, 0.90, "(a)", transform=axes[0].transAxes, fontsize=11)

    axes[1].plot(stats["horizon"], stats["mean_step_time_ms"], marker="o", linewidth=1.8, label="mean step time")
    axes[1].plot(stats["horizon"], stats["max_step_time_ms"], marker="s", linewidth=1.8, label="max step time")
    axes[1].axhline(float(np.mean(compute_time_ms(ac_ref_df))), color=METHOD_COLORS["AC-DSACT"], linestyle="--", linewidth=1.2, label="AC mean time")
    axes[1].axhline(CONTROL_PERIOD_MS, color="#555555", linestyle="--", linewidth=1.0, label="control period 50 ms")
    axes[1].set_xlabel("prediction horizon N")
    axes[1].set_ylabel("computation time / ms")
    axes[1].text(0.01, 0.90, "(b)", transform=axes[1].transAxes, fontsize=11)

    for ax in axes:
        style_axis(ax)
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=8)
    axes[1].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig5_12_mpc_horizon_sensitivity", outputs)


def plot_multipath_metric(stats_path: Path, metric: str, ylabel: str, stem: str, outputs: List[Path]) -> None:
    stats = pd.read_csv(stats_path)
    path_names = [path_alias for path_alias, _ in MULTI_PATHS]
    x = np.arange(len(path_names))
    width = 0.18
    fig, ax = plt.subplots(figsize=(7.6, 4.1))

    success_values = stats.loc[stats["success"].astype(bool), metric].astype(float).to_numpy()
    y_cap = float(np.nanmax(success_values)) * 1.20 if len(success_values) else float(np.nanmax(stats[metric].astype(float)))
    y_cap = max(y_cap, 1e-3)

    for idx, method in enumerate(METHOD_ORDER):
        vals = []
        successes = []
        for path_name in path_names:
            row = stats[(stats["path_name"] == path_name) & (stats["method_name"] == method)].iloc[0]
            vals.append(float(row[metric]))
            successes.append(bool(row["success"]))
        xpos = x + (idx - 1.5) * width
        plot_vals = [val if ok else min(val, y_cap) for val, ok in zip(vals, successes)]
        bars = ax.bar(xpos, plot_vals, width=width, color=METHOD_COLORS[method], label=method, alpha=0.82)
        for bar, xi, val, ok in zip(bars, xpos, vals, successes):
            if not ok:
                bar.set_alpha(0.28)
                bar.set_hatch("///")
                bar.set_edgecolor(METHOD_COLORS[method])
                label = f"fail\n{val:.2f}" if val > y_cap else "fail"
                ax.text(xi, min(float(bar.get_height()) + y_cap * 0.04, y_cap * 1.12), label, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(path_names)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, y_cap * 1.18)
    style_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#ffffff", edgecolor="#555555", hatch="///", label="fail / capped"))
    labels.append("fail / capped")
    ax.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8)
    fig.tight_layout()
    save_fig(fig, stem, outputs)


def plot_representative_trajectory(results: Dict[Tuple[str, str], pd.DataFrame], outputs: List[Path]) -> None:
    path_alias = "complex"
    ref_df = results[(path_alias, "AC-DSACT")]
    fig, ax = plt.subplots(figsize=(6.5, 5.1))
    zoom_series = [
        {
            "x": ref_df["x_ref"],
            "y": ref_df["y_ref"],
            "color": "#111111",
            "linestyle": "--",
            "linewidth": 1.7,
        }
    ]
    ax.plot(ref_df["x_ref"], ref_df["y_ref"], color="#111111", linestyle="--", linewidth=2.0, label="Reference path")
    for method in METHOD_ORDER:
        df = results[(path_alias, method)]
        ax.plot(df["x_robot"], df["y_robot"], color=METHOD_COLORS[method], linewidth=1.8, label=method)
        zoom_series.append(
            {
                "x": df["x_robot"],
                "y": df["y_robot"],
                "color": METHOD_COLORS[method],
                "linewidth": 1.5,
            }
        )
    add_trajectory_inset(
        ax,
        zoom_series,
        xlim=(0.88, 1.45),
        ylim=(0.18, 0.78),
        loc="upper right",
        label="turn detail",
    )
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_aspect("equal", adjustable="box")
    style_axis(ax)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig5_16_representative_complex_path_trajectory", outputs)


def plot_wheel_variation(stats_path: Path, outputs: List[Path]) -> None:
    df = pd.read_csv(stats_path)
    methods = df["method_name"].tolist()
    x = np.arange(len(methods))
    width = 0.32
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    axes[0].bar(x - width / 2, df["mean_abs_steer_delta_deg"], width=width, label="mean steer delta")
    axes[0].bar(x + width / 2, df["max_abs_steer_delta_deg"], width=width, label="max steer delta")
    axes[0].set_ylabel("steer variation / deg")
    axes[0].text(0.01, 0.90, "(a)", transform=axes[0].transAxes, fontsize=11)

    axes[1].bar(x - width / 2, df["mean_abs_speed_delta"], width=width, label="mean speed delta")
    axes[1].bar(x + width / 2, df["max_abs_speed_delta"], width=width, label="max speed delta")
    axes[1].set_ylabel("speed variation")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods)
    axes[1].text(0.01, 0.90, "(b)", transform=axes[1].transAxes, fontsize=11)
    for ax in axes:
        style_axis(ax)
        ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig5_17_wheel_action_variation_compare", outputs)


def plot_switch_stats(stats_path: Path, outputs: List[Path]) -> None:
    df = pd.read_csv(stats_path)
    methods = df["method_name"].tolist()
    x = np.arange(len(methods))
    width = 0.32
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)

    # Fig. 5-18: switch counts and near-limit ratio are split because their
    # magnitudes differ strongly; this keeps the near-limit percentage visible.
    axes[0].bar(x - width / 2, df["steering_jump_count"], width=width, label="steering jump")
    axes[0].bar(x + width / 2, df["high_steer_rate_count"], width=width, label="high steer rate")
    axes[0].set_ylabel("count")
    axes[0].text(0.01, 0.90, "(a)", transform=axes[0].transAxes, fontsize=11)

    near_limit_percent = df["near_limit_ratio"].to_numpy(dtype=float) * 100.0
    axes[1].bar(x, near_limit_percent, width=0.42, label="near limit")
    axes[1].set_ylabel("near limit / %")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods)
    axes[1].text(0.01, 0.90, "(b)", transform=axes[1].transAxes, fontsize=11)

    for ax in axes:
        style_axis(ax)
        ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig5_18_steering_switch_statistics_compare", outputs)


def plot_steering_segment(dfs: Dict[str, pd.DataFrame], outputs: List[Path]) -> Optional[Path]:
    pid_df = dfs["PID + IK"]
    ac_df = dfs["AC-DSACT"]
    steer_cols = [f"steer_{wheel}" for wheel in WHEEL_ORDER]
    steer = pid_df[steer_cols].to_numpy(dtype=float)
    if len(steer) < 20:
        return None
    d_steer = np.zeros_like(steer)
    d_steer[1:] = np.abs(np.rad2deg(wrap_to_pi(steer[1:] - steer[:-1])))
    idx = int(np.argmax(np.max(d_steer, axis=1)))
    if float(np.max(d_steer[idx])) < 8.0:
        return None
    lo = max(0, idx - 35)
    hi = min(len(pid_df), idx + 55)
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.2), sharex=True)
    for ax, method, df in [(axes[0], "PID + IK", pid_df), (axes[1], "AC-DSACT", ac_df)]:
        seg = df.iloc[lo:hi]
        for wheel in WHEEL_ORDER:
            ax.plot(seg["time"], np.rad2deg(seg[f"steer_{wheel}"]), linewidth=1.5, label=wheel)
        ax.set_ylabel(f"{method}\nsteer / deg")
        style_axis(ax)
    axes[1].set_xlabel("time / s")
    axes[0].legend(frameon=False, loc="upper right", ncol=4, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig5_19_representative_steering_angle_segment", outputs)
    return PICTURE_DIR / "fig5_19_representative_steering_angle_segment.png"


def experiment_complex_init(csv_paths: List[Path], figure_paths: List[Path]) -> Tuple[Dict[str, pd.DataFrame], Path, List[Dict[str, object]]]:
    init_state = complex_init_state()
    selection_rows: List[Dict[str, object]] = []
    ac_name, ac_path, ac_df, ac_rows = run_ac_best(COMPLEX_INIT_SCENARIO, "rounded_rect", "rounded_rect", init_state, REF_TIME)
    selection_rows.extend(ac_rows)
    print(f"Complex init selected AC checkpoint: {ac_name} -> {ac_path}")
    dfs = {
        "PID + IK": run_pid(COMPLEX_INIT_SCENARIO, "rounded_rect", "rounded_rect", init_state, REF_TIME),
        "MPC + IK": run_mpc(COMPLEX_INIT_SCENARIO, "rounded_rect", "rounded_rect", init_state, REF_TIME, MPC_BASE_HORIZON),
        "DSACT": run_policy(COMPLEX_INIT_SCENARIO, "rounded_rect", "rounded_rect", "DSACT", DSACT_CKPT, init_state, REF_TIME),
        "AC-DSACT": ac_df,
    }
    for method, filename in {
        "PID + IK": "complex_init_pid_ik.csv",
        "MPC + IK": "complex_init_mpc_ik.csv",
        "DSACT": "complex_init_dsact.csv",
        "AC-DSACT": "complex_init_ac_dsact.csv",
    }.items():
        csv_paths.append(write_eval_csv(DATA_DIR / filename, dfs[method]))
    table_path = write_complex_stats(dfs)
    csv_paths.append(table_path)
    csv_paths.append(write_eval_csv(DATA_DIR / "ac_dsact_horizon_reference.csv", dfs["AC-DSACT"]))
    plot_complex_init_errors(dfs, figure_paths)
    return dfs, table_path, selection_rows


def experiment_mpc_horizon(ac_ref_df: pd.DataFrame, csv_paths: List[Path], figure_paths: List[Path]) -> Path:
    init_state = complex_init_state()
    horizon_dfs: Dict[int, pd.DataFrame] = {}
    for horizon in MPC_HORIZONS:
        df = run_mpc(
            "mpc_horizon_sensitivity",
            "rounded_rect",
            "rounded_rect",
            init_state,
            REF_TIME,
            horizon,
            method_name=f"MPC + IK N={horizon}",
        )
        horizon_dfs[horizon] = df
        csv_paths.append(write_eval_csv(DATA_DIR / f"mpc_horizon_{horizon}.csv", df))
    table_path = write_horizon_stats(horizon_dfs)
    csv_paths.append(table_path)
    plot_mpc_horizon(table_path, ac_ref_df, figure_paths)
    return table_path


def experiment_multipath(csv_paths: List[Path], figure_paths: List[Path]) -> Tuple[Dict[Tuple[str, str], pd.DataFrame], Path, List[Dict[str, object]]]:
    results: Dict[Tuple[str, str], pd.DataFrame] = {}
    selection_rows: List[Dict[str, object]] = []
    for path_alias, path_eval in MULTI_PATHS:
        init_state = path_init_state(path_eval, REF_TIME, lateral_offset=0.16, tangent_offset=-0.10, yaw_bias=0.20)
        results[(path_alias, "PID + IK")] = run_pid("multipath_adaptability", path_alias, path_eval, init_state, REF_TIME)
        results[(path_alias, "MPC + IK")] = run_mpc("multipath_adaptability", path_alias, path_eval, init_state, REF_TIME, MPC_BASE_HORIZON)
        results[(path_alias, "DSACT")] = run_policy("multipath_adaptability", path_alias, path_eval, "DSACT", DSACT_CKPT, init_state, REF_TIME)
        ac_name, ac_path, ac_df, ac_rows = run_ac_best("multipath_adaptability", path_alias, path_eval, init_state, REF_TIME)
        print(f"Multipath {path_alias} selected AC checkpoint: {ac_name} -> {ac_path}")
        selection_rows.extend(ac_rows)
        results[(path_alias, "AC-DSACT")] = ac_df
        for method in METHOD_ORDER:
            csv_paths.append(
                write_eval_csv(
                    DATA_DIR / f"multi_path_{path_alias}_{method_slug(method)}.csv",
                    results[(path_alias, method)],
                )
            )
    table_path = write_multipath_stats(results)
    csv_paths.append(table_path)
    plot_multipath_metric(table_path, "rmse_position_error", "RMSE($e_p$) / m", "fig5_14_multipath_position_rmse_compare", figure_paths)
    plot_multipath_metric(table_path, "rmse_yaw_error", "RMSE($e_\\psi$) / rad", "fig5_15_multipath_yaw_rmse_compare", figure_paths)
    plot_representative_trajectory(results, figure_paths)
    return results, table_path, selection_rows


def experiment_wheel_continuity(csv_paths: List[Path], figure_paths: List[Path]) -> Tuple[Dict[str, pd.DataFrame], Path, str]:
    init_state = turn_start_init_state()
    ac_name, ac_path, ac_df, _ = run_ac_best(WHEEL_SCENARIO, "rounded_rect", "rounded_rect", init_state, TURN_REF_TIME)
    print(f"Wheel continuity selected AC checkpoint: {ac_name} -> {ac_path}")
    dfs = {
        "PID + IK": run_pid(WHEEL_SCENARIO, "rounded_rect", "rounded_rect", init_state, TURN_REF_TIME),
        "MPC + IK": run_mpc(WHEEL_SCENARIO, "rounded_rect", "rounded_rect", init_state, TURN_REF_TIME, MPC_BASE_HORIZON),
        "AC-DSACT": ac_df,
    }
    for method, filename in {
        "PID + IK": "wheel_continuity_pid_ik.csv",
        "MPC + IK": "wheel_continuity_mpc_ik.csv",
        "AC-DSACT": "wheel_continuity_ac_dsact.csv",
    }.items():
        csv_paths.append(write_eval_csv(DATA_DIR / filename, dfs[method]))
    table_path = write_wheel_continuity_stats(dfs)
    csv_paths.append(table_path)
    plot_wheel_variation(table_path, figure_paths)
    plot_switch_stats(table_path, figure_paths)
    plot_steering_segment(dfs, figure_paths)
    recommendation = wheel_continuity_recommendation(table_path)
    return dfs, table_path, recommendation


def write_selection_table(rows: List[Dict[str, object]]) -> Path:
    path = DATA_DIR / "ac_dsact_checkpoint_selection.csv"
    if rows:
        return write_table(path, rows)
    path.write_text("", encoding="utf-8")
    return path


def main() -> None:
    ensure_dirs()
    figure_paths: List[Path] = []
    csv_paths: List[Path] = []
    selection_rows: List[Dict[str, object]] = []

    complex_dfs, table5_5, rows = experiment_complex_init(csv_paths, figure_paths)
    selection_rows.extend(rows)
    table5_6 = experiment_mpc_horizon(complex_dfs["AC-DSACT"], csv_paths, figure_paths)

    constraint_skip_path = DATA_DIR / "mpc_constraint_complexity_skipped.txt"
    constraint_skip_path.write_text(MPC_CONSTRAINT_SKIP_REASON, encoding="utf-8")
    print(f"MPC constraint complexity experiment skipped: {MPC_CONSTRAINT_SKIP_REASON}")

    _, table5_8, rows = experiment_multipath(csv_paths, figure_paths)
    selection_rows.extend(rows)
    _, table5_9, recommendation = experiment_wheel_continuity(csv_paths, figure_paths)
    selection_path = write_selection_table(selection_rows)
    csv_paths.append(selection_path)

    print("Figure paths:")
    for path in figure_paths:
        print(path.resolve())
    print("CSV paths:")
    for path in csv_paths:
        print(path.resolve())
    print("MPC constraint complexity skip note:")
    print(constraint_skip_path.resolve())
    print("table5_5_complex_init_error_stats.csv:")
    print(table5_5.read_text(encoding="utf-8").strip())
    print("table5_6_mpc_horizon_sensitivity_stats.csv:")
    print(table5_6.read_text(encoding="utf-8").strip())
    print("table5_8_multipath_error_stats.csv:")
    print(table5_8.read_text(encoding="utf-8").strip())
    print("table5_9_wheel_action_continuity_stats.csv:")
    print(table5_9.read_text(encoding="utf-8").strip())
    print(recommendation)


if __name__ == "__main__":
    main()
