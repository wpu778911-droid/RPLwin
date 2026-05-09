import csv
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("results/RPL_FWTsim001_actorchunk_mode1yaw_v1")
CHASSIS_DIR = ROOT / "eval_apprfunc_1085000_opt_robot_init4"
TARGET_DIR = ROOT / "eval_apprfunc_1085000_opt_target_init4"
OUT_DIR = Path("chapter5picture")


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 1.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

GRID_COLOR = "#D8DDE6"
TARGET_COLOR = "#2CA02C"
REFERENCE_COLOR = "#E69F00"
CHASSIS_COLOR = "#111111"
TARGET_INIT_COLOR = "#D62728"
CASE_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
CASE_STYLES = ["-", "--", "-.", ":"]


def read_episode(eval_dir: Path, ep: int) -> pd.DataFrame:
    path = eval_dir / f"episode_{ep:03d}_timeseries.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def save_figure(fig: plt.Figure, stem: str, outputs: List[Path]) -> None:
    png = OUT_DIR / f"{stem}.png"
    pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    outputs.extend([png, pdf])
    plt.close(fig)


def style_axis(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID_COLOR, linewidth=0.8, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_direction_arrows(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str) -> None:
    idxs = np.linspace(100, len(x) - 120, 5, dtype=int)
    for idx in idxs:
        dx = x[idx + 12] - x[idx]
        dy = y[idx + 12] - y[idx]
        ax.annotate(
            "",
            xy=(x[idx] + dx, y[idx] + dy),
            xytext=(x[idx], y[idx]),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
        )


def equal_limits(ax: plt.Axes, xs: List[np.ndarray], ys: List[np.ndarray], pad: float = 0.25) -> None:
    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    ax.set_xlim(float(np.min(x_all) - pad), float(np.max(x_all) + pad))
    ax.set_ylim(float(np.min(y_all) - pad), float(np.max(y_all) + pad))
    ax.set_aspect("equal", adjustable="box")


def load_chassis_init_points() -> pd.DataFrame:
    return pd.read_csv(CHASSIS_DIR / "scenario_initializations.csv")


def target_init_points() -> List[tuple]:
    points = []
    for ep in range(4):
        df = read_episode(TARGET_DIR, ep)
        points.append((float(df["target_x"].iloc[0]), float(df["target_y"].iloc[0])))
    return points


def settling_step(pos_err: np.ndarray, window: int = 50, threshold: float = 0.03) -> float:
    below = pos_err < threshold
    if len(below) < window:
        return float("nan")
    kernel = np.ones(window, dtype=int)
    counts = np.convolve(below.astype(int), kernel, mode="valid")
    hits = np.where(counts == window)[0]
    if len(hits) == 0:
        return float("nan")
    return float(hits[0])


def episode_stats(case_type: str, case_id: str, df: pd.DataFrame) -> dict:
    pos = df["pos_err"].to_numpy(dtype=float)
    yaw = np.abs(df["yaw_err_rad"].to_numpy(dtype=float))
    return {
        "case_type": case_type,
        "case_id": case_id,
        "mean_position_error": float(np.mean(pos)),
        "max_position_error": float(np.max(pos)),
        "rmse_position_error": float(np.sqrt(np.mean(pos**2))),
        "mean_yaw_error": float(np.mean(yaw)),
        "max_yaw_error": float(np.max(yaw)),
        "rmse_yaw_error": float(np.sqrt(np.mean(yaw**2))),
        "settling_step": settling_step(pos),
    }


def fig5_1(outputs: List[Path]) -> None:
    # Figure 5-1: task trajectory and the two random initialization settings.
    base = read_episode(CHASSIS_DIR, 0)
    chassis_init = load_chassis_init_points()
    target_init = target_init_points()

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.plot(
        base["target_x"],
        base["target_y"],
        linestyle="--",
        color=TARGET_COLOR,
        linewidth=2.0,
        label="target ball B",
    )
    ax.plot(
        base["ref_x"],
        base["ref_y"],
        color=REFERENCE_COLOR,
        linewidth=2.2,
        label="reference R",
    )
    ax.scatter(
        chassis_init["init_x"],
        chassis_init["init_y"],
        s=42,
        color=CHASSIS_COLOR,
        label="chassis init",
        zorder=5,
    )
    ax.scatter(
        [p[0] for p in target_init],
        [p[1] for p in target_init],
        s=46,
        color=TARGET_INIT_COLOR,
        label="target init",
        zorder=5,
    )
    for i, row in chassis_init.iterrows():
        ax.text(row["init_x"] + 0.04, row["init_y"] + 0.04, f"L{i + 1}", fontsize=9)
    for i, (x, y) in enumerate(target_init):
        ax.text(x + 0.04, y + 0.04, f"T{i + 1}", fontsize=9, color=TARGET_INIT_COLOR)

    add_direction_arrows(ax, base["target_x"].to_numpy(), base["target_y"].to_numpy(), TARGET_COLOR)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    style_axis(ax)
    ax.legend(frameon=False, loc="best")
    equal_limits(
        ax,
        [base["target_x"].to_numpy(), base["ref_x"].to_numpy(), chassis_init["init_x"].to_numpy()],
        [base["target_y"].to_numpy(), base["ref_y"].to_numpy(), chassis_init["init_y"].to_numpy()],
    )
    save_figure(fig, "fig5_1_random_initialization_setting", outputs)


def trajectory_figure(eval_dir: Path, prefix: str, stem: str, outputs: List[Path]) -> None:
    # Figure 5-2 / 5-4: 2x2 trajectory tracking results under random initialization.
    dfs = [read_episode(eval_dir, ep) for ep in range(4)]
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.4))
    axes_flat = axes.ravel()
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]
    legend_handles = None

    for i, (ax, df) in enumerate(zip(axes_flat, dfs)):
        target_line, = ax.plot(
            df["target_x"],
            df["target_y"],
            "--",
            color=TARGET_COLOR,
            linewidth=1.5,
            label="target ball B",
        )
        ref_line, = ax.plot(
            df["ref_x"],
            df["ref_y"],
            color=REFERENCE_COLOR,
            linewidth=1.7,
            label="reference R",
        )
        robot_line, = ax.plot(
            df["robot_x"],
            df["robot_y"],
            color=CASE_COLORS[0],
            linestyle="-",
            linewidth=1.8,
            label="robot trajectory",
        )
        start_scatter = ax.scatter(
            df["robot_x"].iloc[0],
            df["robot_y"].iloc[0],
            color=CASE_COLORS[0],
            s=28,
            marker="o",
            label="robot start",
            zorder=5,
        )
        end_scatter = ax.scatter(
            df["robot_x"].iloc[-1],
            df["robot_y"].iloc[-1],
            color=CASE_COLORS[0],
            s=42,
            marker="^",
            label="robot end",
            zorder=5,
        )

        xs = [df["target_x"].to_numpy(), df["ref_x"].to_numpy(), df["robot_x"].to_numpy()]
        ys = [df["target_y"].to_numpy(), df["ref_y"].to_numpy(), df["robot_y"].to_numpy()]
        handles = [target_line, ref_line, robot_line, start_scatter, end_scatter]
        if prefix == "T":
            target_init = ax.scatter(
                df["target_x"].iloc[0],
                df["target_y"].iloc[0],
                color=TARGET_INIT_COLOR,
                s=34,
                marker="o",
                label="target init",
                zorder=6,
            )
            handles.append(target_init)
            xs.append(np.array([df["target_x"].iloc[0]]))
            ys.append(np.array([df["target_y"].iloc[0]]))

        if legend_handles is None:
            legend_handles = handles

        ax.text(0.03, 0.92, panel_tags[i], transform=ax.transAxes, fontsize=11)
        ax.set_title(f"{prefix}-Case {i + 1}", fontsize=11, pad=4)
        if i in (0, 2):
            ax.set_ylabel("y / m")
        if i in (2, 3):
            ax.set_xlabel("x / m")
        style_axis(ax)
        equal_limits(ax, xs, ys, pad=0.18)

    labels = [h.get_label() for h in legend_handles]
    fig.legend(
        legend_handles,
        labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    save_figure(fig, stem, outputs)


def error_figure(eval_dir: Path, prefix: str, stem: str, outputs: List[Path]) -> None:
    # Figure 5-3 / 5-5: position and yaw tracking errors under random initialization.
    dfs = [read_episode(eval_dir, ep) for ep in range(4)]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    for i, df in enumerate(dfs):
        x = df["time_s"] if "time_s" in df.columns else np.arange(len(df))
        label = f"{prefix}-Case {i + 1}"
        axes[0].plot(x, df["pos_err"], color=CASE_COLORS[i], linestyle=CASE_STYLES[i], linewidth=1.5, label=label)
        axes[1].plot(
            x,
            np.abs(df["yaw_err_rad"]),
            color=CASE_COLORS[i],
            linestyle=CASE_STYLES[i],
            linewidth=1.5,
            label=label,
        )
    axes[0].set_ylabel("position error / m")
    axes[1].set_ylabel("yaw error / rad")
    axes[1].set_xlabel("time / s" if "time_s" in dfs[0].columns else "step")
    axes[0].text(0.01, 0.92, "(a)", transform=axes[0].transAxes, fontsize=11)
    axes[1].text(0.01, 0.92, "(b)", transform=axes[1].transAxes, fontsize=11)
    for ax in axes:
        style_axis(ax)
        ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    save_figure(fig, stem, outputs)


def write_stats(outputs: List[Path]) -> None:
    stats = []
    for ep in range(4):
        stats.append(episode_stats("chassis_random", f"L-Case {ep + 1}", read_episode(CHASSIS_DIR, ep)))
    for ep in range(4):
        stats.append(episode_stats("target_random", f"T-Case {ep + 1}", read_episode(TARGET_DIR, ep)))

    stats_path = OUT_DIR / "table5_1_random_init_error_stats.csv"
    fieldnames = list(stats[0].keys())
    with stats_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stats)
    outputs.append(stats_path)

    summary_rows = []
    for case_type in ["chassis_random", "target_random"]:
        rows = [row for row in stats if row["case_type"] == case_type]
        settling = np.array([row["settling_step"] for row in rows], dtype=float)
        summary_rows.append(
            {
                "case_type": case_type,
                "mean_position_error_avg": float(np.mean([row["mean_position_error"] for row in rows])),
                "max_position_error_max": float(np.max([row["max_position_error"] for row in rows])),
                "rmse_position_error_avg": float(np.mean([row["rmse_position_error"] for row in rows])),
                "mean_yaw_error_avg": float(np.mean([row["mean_yaw_error"] for row in rows])),
                "max_yaw_error_max": float(np.max([row["max_yaw_error"] for row in rows])),
                "rmse_yaw_error_avg": float(np.mean([row["rmse_yaw_error"] for row in rows])),
                "settling_step_avg": float(np.nanmean(settling)) if np.any(~np.isnan(settling)) else float("nan"),
            }
        )
    summary_path = OUT_DIR / "table5_1_random_init_error_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    outputs.append(summary_path)

    print("Per-case statistics:")
    for row in stats:
        print(row)
    print("Summary statistics:")
    for row in summary_rows:
        print(row)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []
    fig5_1(outputs)
    trajectory_figure(CHASSIS_DIR, "L", "fig5_2_chassis_random_trajectory", outputs)
    error_figure(CHASSIS_DIR, "L", "fig5_3_chassis_random_error", outputs)
    trajectory_figure(TARGET_DIR, "T", "fig5_4_target_random_trajectory", outputs)
    error_figure(TARGET_DIR, "T", "fig5_5_target_random_error", outputs)
    write_stats(outputs)

    print("Generated files:")
    for path in outputs:
        print(path.resolve())


if __name__ == "__main__":
    main()
