#!/usr/bin/env python

import argparse
import csv
import os
import sys
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from example_run.run_ToRwheelsism import EvalConfig, build_default_save_dir, evaluate_policy


TASK1_TRAJECTORIES = [
    "line_forward",
    "line_lateral",
    "line_diagonal",
    "circle",
    "s_curve",
    "rounded_rect",
]


def _mean(values: List[float]) -> float:
    arr = np.asarray(values, dtype=np.float32)
    return float(np.mean(arr)) if arr.size else 0.0


def _std(values: List[float]) -> float:
    arr = np.asarray(values, dtype=np.float32)
    return float(np.std(arr)) if arr.size else 0.0


def write_task_summary(save_dir: str, rows: List[Dict[str, float]]) -> None:
    fieldnames = [
        "traj_type",
        "episodes",
        "completed_full_rate",
        "mean_pos_err",
        "std_pos_err",
        "max_pos_err",
        "rms_pos_err",
        "mean_abs_yaw_err_deg",
        "max_abs_yaw_err_deg",
        "mean_speed",
        "max_speed",
        "mean_ctrl_energy",
        "mean_steps_taken",
    ]
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "task1_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run task-1 Python ideal-simulation tracking experiments for the DSACT four-wheel steering policy."
    )
    parser.add_argument("--checkpoint", type=str, default=EvalConfig.checkpoint_path)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--episode-steps", type=int, default=EvalConfig.episode_steps)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--ref-time", type=float, default=0.0)
    parser.add_argument(
        "--traj-types",
        nargs="+",
        default=TASK1_TRAJECTORIES,
        choices=TASK1_TRAJECTORIES,
        help="Trajectories to evaluate.",
    )
    parser.add_argument("--save-anim", action="store_true", help="Also save animations for every task.")
    parser.add_argument("--anim-format", choices=["gif", "mp4"], default="gif")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_save_dir = args.save_dir or f"{build_default_save_dir(args.checkpoint)}_task1_basic_tracking"
    summary_rows: List[Dict[str, float]] = []

    for idx, traj_type in enumerate(args.traj_types):
        task_save_dir = os.path.join(base_save_dir, f"{idx + 1:02d}_{traj_type}")
        cfg = EvalConfig(
            checkpoint_path=args.checkpoint,
            save_dir=task_save_dir,
            traj_type=traj_type,
            seed=args.seed,
            ref_time=args.ref_time,
            episode_steps=args.episode_steps,
            num_episodes=args.episodes,
            render=False,
            save_fig=True,
            save_anim=args.save_anim,
            anim_format=args.anim_format,
            open_dir=False,
        )
        print(f"\n=== Task 1 trajectory: {traj_type} ===")
        result = evaluate_policy(cfg)
        summary_rows.append(
            {
                "traj_type": traj_type,
                "episodes": int(args.episodes),
                "completed_full_rate": _mean(result["completed_full"]),
                "mean_pos_err": _mean(result["mean_pos_err"]),
                "std_pos_err": _std(result["mean_pos_err"]),
                "max_pos_err": _mean(result["max_pos_err"]),
                "rms_pos_err": _mean(result["rms_pos_err"]),
                "mean_abs_yaw_err_deg": float(np.rad2deg(_mean(result["mean_abs_yaw_err"]))),
                "max_abs_yaw_err_deg": float(np.rad2deg(_mean(result["max_abs_yaw_err"]))),
                "mean_speed": _mean(result["mean_speed"]),
                "max_speed": _mean(result["max_speed"]),
                "mean_ctrl_energy": _mean(result["mean_ctrl_energy"]),
                "mean_steps_taken": _mean(result["steps_taken"]),
            }
        )

    write_task_summary(base_save_dir, summary_rows)
    print(f"\nTask-1 summary saved to: {os.path.abspath(os.path.join(base_save_dir, 'task1_summary.csv'))}")


if __name__ == "__main__":
    main()
