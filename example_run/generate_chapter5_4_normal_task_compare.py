"""Generate normal rounded-rectangle task comparison for Chapter 5.4.

This script reuses the already evaluated Chapter 5.4 ablation CSV files and
creates a focused comparison for the normal trajectory-tracking task only.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from example_run.chapter5_plot_zoom import add_trajectory_inset


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "chapter5data"
PIC_DIR = ROOT / "chapter5picture" / "chapter5_4picture"
PIC_DIR.mkdir(parents=True, exist_ok=True)

METHOD_FILES = {
    "DSACT": DATA_DIR / "ablation_exec_dsact_rounded_rect.csv",
    "AC-DSACT-E1": DATA_DIR / "ablation_exec_e1_rounded_rect.csv",
    "AC-DSACT-E2": DATA_DIR / "ablation_exec_e2_rounded_rect.csv",
    "AC-DSACT-E3": DATA_DIR / "ablation_exec_e3_rounded_rect.csv",
}

METHOD_COLORS = {
    "DSACT": "#cc79a7",
    "AC-DSACT-E1": "#0072b2",
    "AC-DSACT-E2": "#009e73",
    "AC-DSACT-E3": "#d55e00",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.color": "#d0d0d0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


def save_fig(fig: plt.Figure, stem: str, outputs: list[Path]) -> None:
    png = PIC_DIR / f"{stem}.png"
    pdf = PIC_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    outputs.extend([png, pdf])


def load_results() -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    missing = []
    for method, path in METHOD_FILES.items():
        if not path.exists():
            missing.append(str(path))
            continue
        results[method] = pd.read_csv(path)
    if missing:
        raise FileNotFoundError("Missing normal-task eval CSV files:\n" + "\n".join(missing))
    return results


def rmse(values: pd.Series) -> float:
    arr = values.to_numpy(dtype=float)
    return float(np.sqrt(np.mean(arr * arr)))


def build_stats(results: dict[str, pd.DataFrame]) -> Path:
    rows = []
    for method, df in results.items():
        step_time = df["step_compute_time"].to_numpy(dtype=float)
        # Existing eval files store seconds when values are tiny; convert to ms.
        if np.nanmean(step_time) < 0.1:
            step_time_ms = step_time * 1000.0
        else:
            step_time_ms = step_time
        rows.append(
            {
                "path_name": "rounded_rect",
                "method_name": method,
                "chunk_length": int(df["chunk_length"].iloc[0]),
                "execution_steps": int(df["execution_steps"].iloc[0]),
                "checkpoint_source": str(df["checkpoint_source"].iloc[0]),
                "mean_position_error": float(df["pos_error"].mean()),
                "max_position_error": float(df["pos_error"].max()),
                "rmse_position_error": rmse(df["pos_error"]),
                "mean_yaw_error": float(df["yaw_error"].mean()),
                "max_yaw_error": float(df["yaw_error"].max()),
                "rmse_yaw_error": rmse(df["yaw_error"]),
                "mean_step_time_ms": float(np.nanmean(step_time_ms)),
                "max_step_time_ms": float(np.nanmax(step_time_ms)),
                "success": bool(df["success"].iloc[-1]),
            }
        )
    table = DATA_DIR / "table5_11_normal_task_method_compare_stats.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    return table


def plot_trajectory(results: dict[str, pd.DataFrame], outputs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ref = next(iter(results.values()))
    zoom_series = [
        {
            "x": ref["x_ref"],
            "y": ref["y_ref"],
            "color": "k",
            "linestyle": "--",
            "linewidth": 1.7,
        }
    ]
    ax.plot(ref["x_ref"], ref["y_ref"], "k--", lw=2.0, label="Reference path")
    for method, df in results.items():
        ax.plot(
            df["x_robot"],
            df["y_robot"],
            lw=2.0,
            color=METHOD_COLORS[method],
            label=method,
        )
        zoom_series.append(
            {
                "x": df["x_robot"],
                "y": df["y_robot"],
                "color": METHOD_COLORS[method],
                "linewidth": 1.6,
            }
        )
        ax.plot(df["x_robot"].iloc[0], df["y_robot"].iloc[0], "o", ms=4, color=METHOD_COLORS[method])
        ax.plot(df["x_robot"].iloc[-1], df["y_robot"].iloc[-1], "^", ms=5, color=METHOD_COLORS[method])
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
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=True)
    save_fig(fig, "fig5_22_normal_task_trajectory_compare", outputs)


def plot_error_curves(results: dict[str, pd.DataFrame], outputs: list[Path]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True)
    for method, df in results.items():
        axes[0].plot(df["time"], df["pos_error"], lw=1.8, color=METHOD_COLORS[method], label=method)
        axes[1].plot(df["time"], df["yaw_error"], lw=1.8, color=METHOD_COLORS[method], label=method)
    axes[0].set_ylabel("position error / m")
    axes[1].set_ylabel("yaw error / rad")
    axes[1].set_xlabel("time / s")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=4, frameon=True)
    save_fig(fig, "fig5_23_normal_task_error_curves", outputs)


def plot_rmse(stats_path: Path, outputs: list[Path]) -> None:
    stats = pd.read_csv(stats_path)
    methods = list(stats["method_name"])
    x = np.arange(len(methods))
    width = 0.36
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)
    axes[0].bar(x, stats["rmse_position_error"], width=0.55, color=[METHOD_COLORS[m] for m in methods])
    axes[1].bar(x, stats["rmse_yaw_error"], width=0.55, color=[METHOD_COLORS[m] for m in methods])
    axes[0].set_ylabel("RMSE($e_p$) / m")
    axes[1].set_ylabel("RMSE($e_\\psi$) / rad")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=12)
    save_fig(fig, "fig5_24_normal_task_rmse_compare", outputs)


def main() -> None:
    setup_style()
    outputs: list[Path] = []
    results = load_results()
    stats_path = build_stats(results)
    plot_trajectory(results, outputs)
    plot_error_curves(results, outputs)
    plot_rmse(stats_path, outputs)

    print("Generated normal-task figures:")
    for path in outputs:
        print(path)
    print("Generated normal-task table:")
    print(stats_path)
    print(pd.read_csv(stats_path).to_csv(index=False).strip())


if __name__ == "__main__":
    main()
