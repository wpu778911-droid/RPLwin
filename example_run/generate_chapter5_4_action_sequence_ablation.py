import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from gops.create_pkg.create_alg import create_alg
from gops.create_pkg.create_env import create_env
from gops.env.env_FwFtracking.env_RPL_FWTsim import WHEEL_ORDER, wrap_to_pi
from example_run.run_ToRwheelsism import policy_act_deterministic, prepare_eval_args
from example_run.generate_chapter5_3_adaptability import (
    A_MAX,
    DT,
    EPISODE_STEPS,
    FOLLOW_DIST,
    SEED,
    STEER_RATE_MAX,
    T_TOTAL,
    V_MAX,
    V_WHEEL_MAX,
    WHEEL_ACC_MAX,
    W_MAX,
    collect_row,
    finalize_df,
    patch_env_context,
    style_axis,
)
from example_run.chapter5_plot_zoom import add_trajectory_inset


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "chapter5data"
FIG_DIR = ROOT / "chapter5picture" / "chapter5_4picture"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PATHS: Tuple[Tuple[str, str], ...] = (
    ("rounded_rect", "rounded_rect"),
    ("complex", "complex"),
)
REPRESENTATIVE_PATH = "complex"

METHOD_ORDER = ["DSACT", "AC-DSACT-E1", "AC-DSACT-E2", "AC-DSACT-E3"]
METHOD_COLORS = {
    "DSACT": "#cc79a7",
    "AC-DSACT-E1": "#0072b2",
    "AC-DSACT-E2": "#009e73",
    "AC-DSACT-E3": "#d55e00",
}


METHODS = {
    "DSACT": {
        "checkpoint": ROOT / "results/RPL_FWTsim001_yaw_v7_fresh/apprfunc/apprfunc_1472500_opt.pkl",
        "chunk_length": 1,
        "execution_steps": 1,
        "checkpoint_source": "trained_no_chunk_baseline",
        "env_overrides": {},
    },
    "AC-DSACT-E1": {
        "checkpoint": ROOT / "results/RPL_FWTsim001_actorchunk_te_bishe_long_v1/apprfunc/apprfunc_1185000_opt.pkl",
        "chunk_length": 3,
        "execution_steps": 1,
        "checkpoint_source": "trained_h3_execute_first_step_temporal_ensemble_multipath",
        "env_overrides": {},
    },
    "AC-DSACT-E2": {
        "checkpoint": ROOT / "results/RPL_FWTsim_chunk_histstack003_mode12proto_v1/apprfunc/apprfunc_865000_opt.pkl",
        "chunk_length": 3,
        "execution_steps": 2,
        "checkpoint_source": "eval_override_from_E3_no_independent_E2_checkpoint_found",
        "env_overrides": {"chunk_execute_length": 2},
    },
    "AC-DSACT-E3": {
        "checkpoint": ROOT / "results/RPL_FWTsim_chunk_histstack003_mode12proto_v1/apprfunc/apprfunc_865000_opt.pkl",
        "chunk_length": 3,
        "execution_steps": 3,
        "checkpoint_source": "trained_h3_execute_three_steps",
        "env_overrides": {},
    },
}


def checkpoint_config_path(checkpoint: Path) -> Path:
    return checkpoint.parent.parent / "config.json"


def method_slug(method_name: str) -> str:
    return method_name.lower().replace("ac-dsact-", "").replace("dsact", "dsact").replace("-", "_")


def compute_action_features(action: np.ndarray, prev_action: Optional[np.ndarray]) -> Tuple[float, float]:
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(action))
    if prev_action is None:
        return norm, 0.0
    n = min(len(action), len(prev_action))
    return norm, float(np.linalg.norm(action[:n] - prev_action[:n]))


def infer_success_ablation(df: pd.DataFrame, env, terminated: bool) -> bool:
    if df.empty:
        return False
    elapsed_steps = int(getattr(env, "_elapsed_steps", len(df)))
    early_terminated = bool(terminated and elapsed_steps < EPISODE_STEPS)
    if early_terminated:
        return False
    if not np.isfinite(df["pos_error"].to_numpy(dtype=float)).all():
        return False
    tail = df["pos_error"].tail(min(100, len(df))).to_numpy(dtype=float)
    return bool(float(np.mean(tail)) < 0.40 and float(np.max(df["pos_error"])) < 4.0)


def save_ch54_fig(fig: plt.Figure, stem: str, outputs: List[Path]) -> None:
    png = FIG_DIR / f"{stem}.png"
    pdf = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    outputs.extend([png, pdf])
    plt.close(fig)


def run_method(
    method_name: str,
    path_alias: str,
    path_eval: str,
    init_state: np.ndarray,
    ref_time: float,
) -> pd.DataFrame:
    spec = METHODS[method_name]
    checkpoint = Path(spec["checkpoint"])
    if not checkpoint.exists():
        print(f"missing checkpoint: {method_name} -> {checkpoint}")
        return pd.DataFrame()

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
    args.update(spec["env_overrides"])

    env = create_env(**args)
    base_env = patch_env_context(env, path_eval)
    args = prepare_eval_args(env, args)
    alg = create_alg(**args)
    alg.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    alg.eval()

    obs, _ = env.reset(seed=SEED, ref_time=ref_time, init_state=init_state, options={"traj_type": path_eval})
    rows: List[Dict[str, object]] = []
    terminated = False
    prev_action: Optional[np.ndarray] = None
    for _ in range(EPISODE_STEPS):
        t0 = time.perf_counter()
        action = policy_act_deterministic(alg.networks, obs)
        compute_time = time.perf_counter() - t0
        action_norm, action_delta_norm = compute_action_features(action, prev_action)
        prev_action = np.asarray(action, dtype=np.float64).reshape(-1).copy()

        step_out = env.step(action)
        obs = step_out[0]
        terminated = bool(step_out[2])

        row = collect_row(base_env, "action_sequence_ablation", path_alias, method_name, compute_time)
        row["chunk_length"] = int(spec["chunk_length"])
        row["execution_steps"] = int(spec["execution_steps"])
        row["checkpoint"] = str(checkpoint)
        row["checkpoint_source"] = str(spec["checkpoint_source"])
        row["action_norm"] = action_norm
        row["action_delta_norm"] = action_delta_norm
        rows.append(row)
        if terminated:
            break

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return finalize_df(df, infer_success_ablation(df, base_env, terminated))


def error_stats(df: pd.DataFrame) -> Dict[str, object]:
    pos = df["pos_error"].to_numpy(dtype=float)
    yaw = df["yaw_error"].to_numpy(dtype=float)
    step_ms = compute_time_ms(df)
    return {
        "mean_position_error": float(np.mean(pos)),
        "max_position_error": float(np.max(pos)),
        "rmse_position_error": float(np.sqrt(np.mean(pos**2))),
        "mean_yaw_error": float(np.mean(yaw)),
        "max_yaw_error": float(np.max(yaw)),
        "rmse_yaw_error": float(np.sqrt(np.mean(yaw**2))),
        "mean_step_time_ms": float(np.mean(step_ms)),
        "max_step_time_ms": float(np.max(step_ms)),
        "success": bool(df["success"].iloc[0]),
    }


def compute_time_ms(df: pd.DataFrame) -> np.ndarray:
    raw = df["step_compute_time"].to_numpy(dtype=float)
    if raw.size == 0:
        return raw
    # Measured with perf_counter in seconds; convert to ms.
    return raw * 1000.0


def wheel_smoothness_stats(df: pd.DataFrame, method_name: str) -> Dict[str, object]:
    steer_cols = [f"steer_{wheel}" for wheel in WHEEL_ORDER]
    speed_cols = [f"speed_{wheel}" for wheel in WHEEL_ORDER]
    steer = df[steer_cols].to_numpy(dtype=float)
    speed = df[speed_cols].to_numpy(dtype=float)
    d_steer = np.zeros_like(steer)
    d_speed = np.zeros_like(speed)
    if len(steer) > 1:
        d_steer[1:] = np.rad2deg(wrap_to_pi(steer[1:] - steer[:-1]))
        d_speed[1:] = speed[1:] - speed[:-1]
    action_delta = df["action_delta_norm"].to_numpy(dtype=float)
    spec = METHODS[method_name]
    return {
        "method_name": method_name,
        "chunk_length": int(spec["chunk_length"]),
        "execution_steps": int(spec["execution_steps"]),
        "mean_abs_steer_delta_deg": float(np.mean(np.abs(d_steer[1:])) if len(d_steer) > 1 else 0.0),
        "max_abs_steer_delta_deg": float(np.max(np.abs(d_steer[1:])) if len(d_steer) > 1 else 0.0),
        "rmse_steer_delta_deg": float(np.sqrt(np.mean(d_steer[1:] ** 2)) if len(d_steer) > 1 else 0.0),
        "mean_abs_speed_delta": float(np.mean(np.abs(d_speed[1:])) if len(d_speed) > 1 else 0.0),
        "max_abs_speed_delta": float(np.max(np.abs(d_speed[1:])) if len(d_speed) > 1 else 0.0),
        "mean_action_delta_norm": float(np.mean(action_delta[1:]) if len(action_delta) > 1 else 0.0),
        "max_action_delta_norm": float(np.max(action_delta[1:]) if len(action_delta) > 1 else 0.0),
        "mean_step_time_ms": float(np.mean(compute_time_ms(df))),
        "success": bool(df["success"].iloc[0]),
    }


def write_csv(df: pd.DataFrame, path: Path, outputs: List[Path]) -> None:
    df.to_csv(path, index=False)
    outputs.append(path)


def write_error_table(results: Dict[Tuple[str, str], pd.DataFrame], outputs: List[Path]) -> Path:
    rows: List[Dict[str, object]] = []
    for path_alias, _ in PATHS:
        for method in METHOD_ORDER:
            df = results.get((path_alias, method), pd.DataFrame())
            if df.empty:
                continue
            spec = METHODS[method]
            row = {
                "path_name": path_alias,
                "method_name": method,
                "chunk_length": int(spec["chunk_length"]),
                "execution_steps": int(spec["execution_steps"]),
                "checkpoint_source": str(spec["checkpoint_source"]),
            }
            row.update(error_stats(df))
            rows.append(row)
    table_path = DATA_DIR / "table5_9_execution_step_ablation_stats.csv"
    pd.DataFrame(rows).to_csv(table_path, index=False)
    outputs.append(table_path)
    return table_path


def write_smoothness_table(results: Dict[Tuple[str, str], pd.DataFrame], outputs: List[Path]) -> Path:
    rows = []
    for method in METHOD_ORDER:
        df = results.get((REPRESENTATIVE_PATH, method), pd.DataFrame())
        if not df.empty:
            rows.append(wheel_smoothness_stats(df, method))
    table_path = DATA_DIR / "table5_10_action_sequence_smoothness_stats.csv"
    pd.DataFrame(rows).to_csv(table_path, index=False)
    outputs.append(table_path)
    return table_path


def capped_bar_values(vals: List[float], successes: List[bool]) -> Tuple[List[float], float]:
    success_vals = [v for v, ok in zip(vals, successes) if ok and np.isfinite(v)]
    cap = max(max(success_vals) * 1.25 if success_vals else max(vals), 1e-3)
    return [v if ok else min(v, cap) for v, ok in zip(vals, successes)], cap


def plot_rmse_compare(table_path: Path, outputs: List[Path]) -> None:
    stats = pd.read_csv(table_path)
    x = np.arange(len(METHOD_ORDER))
    width = 0.34
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True)
    metrics = [
        ("rmse_position_error", "RMSE($e_p$) / m", "(a)"),
        ("rmse_yaw_error", "RMSE($e_\\psi$) / rad", "(b)"),
    ]
    for ax, (metric, ylabel, tag) in zip(axes, metrics):
        for pidx, (path_alias, _) in enumerate(PATHS):
            vals = []
            successes = []
            for method in METHOD_ORDER:
                row = stats[(stats["path_name"] == path_alias) & (stats["method_name"] == method)].iloc[0]
                vals.append(float(row[metric]))
                successes.append(bool(row["success"]))
            plot_vals, cap = capped_bar_values(vals, successes)
            offset = (pidx - 0.5) * width
            bars = ax.bar(x + offset, plot_vals, width=width, label=path_alias, alpha=0.82)
            for bar, val, ok in zip(bars, vals, successes):
                if not ok:
                    bar.set_hatch("///")
                    bar.set_alpha(0.30)
                    ax.text(bar.get_x() + bar.get_width() / 2, min(bar.get_height() + cap * 0.04, cap * 1.08), f"fail\n{val:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_ylabel(ylabel)
        ax.text(0.01, 0.88, tag, transform=ax.transAxes, fontsize=11)
        style_axis(ax)
        ax.legend(frameon=False, loc="upper right")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(METHOD_ORDER, rotation=10)
    fig.tight_layout()
    save_ch54_fig(fig, "fig5_18_execution_step_rmse_compare", outputs)


def plot_error_curves(results: Dict[Tuple[str, str], pd.DataFrame], outputs: List[Path]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.2), sharex=True)
    for method in METHOD_ORDER:
        df = results.get((REPRESENTATIVE_PATH, method), pd.DataFrame())
        if df.empty:
            continue
        axes[0].plot(df["time"], df["pos_error"], linewidth=1.8, color=METHOD_COLORS[method], label=method)
        axes[1].plot(df["time"], df["yaw_error"], linewidth=1.8, color=METHOD_COLORS[method], label=method)
    axes[0].set_ylabel("position error / m")
    axes[1].set_ylabel("yaw error / rad")
    axes[1].set_xlabel("time / s")
    axes[0].text(0.01, 0.88, "(a)", transform=axes[0].transAxes, fontsize=11)
    axes[1].text(0.01, 0.88, "(b)", transform=axes[1].transAxes, fontsize=11)
    for ax in axes:
        style_axis(ax)
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=8)
    fig.tight_layout()
    save_ch54_fig(fig, "fig5_19_execution_step_error_curves", outputs)


def plot_trajectory(results: Dict[Tuple[str, str], pd.DataFrame], outputs: List[Path]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ref_df = next((results[(REPRESENTATIVE_PATH, m)] for m in METHOD_ORDER if (REPRESENTATIVE_PATH, m) in results), None)
    zoom_series = []
    if ref_df is not None:
        ax.plot(ref_df["x_ref"], ref_df["y_ref"], linestyle="--", color="#111111", linewidth=2.0, label="Reference path")
        zoom_series.append(
            {
                "x": ref_df["x_ref"],
                "y": ref_df["y_ref"],
                "color": "#111111",
                "linestyle": "--",
                "linewidth": 1.7,
            }
        )
    for method in METHOD_ORDER:
        df = results.get((REPRESENTATIVE_PATH, method), pd.DataFrame())
        if df.empty:
            continue
        ax.plot(df["x_robot"], df["y_robot"], linewidth=1.8, color=METHOD_COLORS[method], label=method)
        zoom_series.append(
            {
                "x": df["x_robot"],
                "y": df["y_robot"],
                "color": METHOD_COLORS[method],
                "linewidth": 1.5,
            }
        )
    if zoom_series:
        add_trajectory_inset(
            ax,
            zoom_series,
            xlim=(1.00, 1.48),
            ylim=(0.20, 0.80),
            loc="upper left",
            label="turn detail",
        )
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_aspect("equal", adjustable="box")
    style_axis(ax)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8)
    fig.tight_layout()
    save_ch54_fig(fig, "fig5_20_execution_step_trajectory_compare", outputs)


def plot_smoothness(table_path: Path, outputs: List[Path]) -> None:
    stats = pd.read_csv(table_path)
    x = np.arange(len(stats))
    width = 0.32
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True)
    axes[0].bar(x - width / 2, stats["mean_abs_steer_delta_deg"], width=width, label="mean steer delta")
    axes[0].bar(x + width / 2, stats["max_abs_steer_delta_deg"], width=width, label="max steer delta")
    axes[0].set_ylabel("steer variation / deg")
    axes[0].text(0.01, 0.88, "(a)", transform=axes[0].transAxes, fontsize=11)

    axes[1].bar(x - width / 2, stats["mean_action_delta_norm"], width=width, label="mean action delta")
    axes[1].bar(x + width / 2, stats["max_action_delta_norm"], width=width, label="max action delta")
    axes[1].set_ylabel("action variation")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(stats["method_name"].tolist(), rotation=10)
    axes[1].text(0.01, 0.88, "(b)", transform=axes[1].transAxes, fontsize=11)

    for ax in axes:
        style_axis(ax)
        ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save_ch54_fig(fig, "fig5_21_action_sequence_smoothness_compare", outputs)


def summarize_judgement(error_table: Path, smooth_table: Path) -> Dict[str, object]:
    err = pd.read_csv(error_table)
    smooth = pd.read_csv(smooth_table)
    rep = err[err["path_name"] == REPRESENTATIVE_PATH].copy()
    ac_rows = rep[rep["method_name"].str.startswith("AC-DSACT")]
    dsact = rep[rep["method_name"] == "DSACT"].iloc[0]
    best_tracking = ac_rows.sort_values(["rmse_position_error", "rmse_yaw_error"]).iloc[0]
    best_smooth = smooth.sort_values(["mean_abs_steer_delta_deg", "mean_action_delta_norm"]).iloc[0]
    e3 = rep[rep["method_name"] == "AC-DSACT-E3"].iloc[0]
    e1 = rep[rep["method_name"] == "AC-DSACT-E1"].iloc[0]
    return {
        "action_chunking_better_than_dsact_on_representative_path": bool(best_tracking["rmse_position_error"] < dsact["rmse_position_error"]),
        "best_tracking_method": str(best_tracking["method_name"]),
        "best_smoothness_method": str(best_smooth["method_name"]),
        "e3_error_accumulation_risk": bool(e3["rmse_position_error"] > e1["rmse_position_error"] * 1.20),
        "recommended_figures": "fig5_18, fig5_19, fig5_20; use fig5_21 only if discussing action smoothness caveats",
        "not_recommended_as_core": "E2 is eval override from E3, not an independently trained checkpoint",
    }


def main() -> None:
    outputs_fig: List[Path] = []
    outputs_csv: List[Path] = []
    results: Dict[Tuple[str, str], pd.DataFrame] = {}

    for path_alias, path_eval in PATHS:
        for method in METHOD_ORDER:
            df = run_method(method, path_alias, path_eval, init_state=None, ref_time=0.0)
            if df.empty:
                continue
            results[(path_alias, method)] = df
            out = DATA_DIR / f"ablation_exec_{method_slug(method)}_{path_alias}.csv"
            write_csv(df, out, outputs_csv)

    error_table = write_error_table(results, outputs_csv)
    smooth_table = write_smoothness_table(results, outputs_csv)

    for method in METHOD_ORDER:
        df = results.get((REPRESENTATIVE_PATH, method), pd.DataFrame())
        if df.empty:
            continue
        out = DATA_DIR / f"ablation_action_continuity_{method_slug(method)}.csv"
        write_csv(df, out, outputs_csv)

    plot_rmse_compare(error_table, outputs_fig)
    plot_error_curves(results, outputs_fig)
    plot_trajectory(results, outputs_fig)
    plot_smoothness(smooth_table, outputs_fig)

    judgement = summarize_judgement(error_table, smooth_table)
    judgement_path = DATA_DIR / "table5_10_action_sequence_judgement.json"
    judgement_path.write_text(json.dumps(judgement, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs_csv.append(judgement_path)

    print("Figure paths:")
    for path in outputs_fig:
        print(path)
    print("CSV paths:")
    for path in outputs_csv:
        print(path)
    print("table5_9_execution_step_ablation_stats.csv:")
    print(pd.read_csv(error_table).to_csv(index=False).strip())
    print("table5_10_action_sequence_smoothness_stats.csv:")
    print(pd.read_csv(smooth_table).to_csv(index=False).strip())
    print("Judgement:")
    for key, value in judgement.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
