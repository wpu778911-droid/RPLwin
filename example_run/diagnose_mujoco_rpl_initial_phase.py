import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from gops.create_pkg.create_alg import create_alg
from gops.create_pkg.create_env import create_env
from gops.env.env_FwFtracking.env_RPL_FWTsim import (
    BALL_SPEED,
    CORNER_R,
    RECT_H,
    RECT_W,
    _rounded_rect_perimeter,
    get_ref_state_by_type,
)

from example_run.evaluate_swerve_mujoco_rpl_checkpoints import (
    DEFAULT_CHECKPOINTS,
    WHEEL_NAMES,
    checkpoint_label,
    complete_alg_args,
    current_wheel_metrics,
    get_step_out,
    load_train_args,
    policy_action,
    prepare_args_for_eval,
    reset_env,
    safe_float,
    write_csv,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def finite(values: Iterable[float]) -> List[float]:
    out = []
    for value in values:
        try:
            value_f = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isnan(value_f):
            out.append(value_f)
    return out


def mean(values: Iterable[float]) -> float:
    vals = finite(values)
    return float(np.mean(vals)) if vals else float("nan")


def rms(values: Iterable[float]) -> float:
    vals = finite(values)
    return float(np.sqrt(np.mean(np.square(vals)))) if vals else float("nan")


def std(values: Iterable[float]) -> float:
    vals = finite(values)
    return float(np.std(vals)) if vals else float("nan")


def max_or_nan(values: Iterable[float]) -> float:
    vals = finite(values)
    return float(np.max(vals)) if vals else float("nan")


def min_or_nan(values: Iterable[float]) -> float:
    vals = finite(values)
    return float(np.min(vals)) if vals else float("nan")


def rounded_rect_period() -> float:
    return float(_rounded_rect_perimeter() / BALL_SPEED)


def rounded_rect_segment(ref_time: float) -> Tuple[str, float]:
    s = (ref_time % rounded_rect_period()) * BALL_SPEED
    straight_x = 2.0 * (RECT_W - CORNER_R)
    straight_y = 2.0 * (RECT_H - CORNER_R)
    arc = 0.5 * math.pi * CORNER_R
    segments = [
        ("bottom_straight", straight_x),
        ("bottom_right_corner", arc),
        ("right_straight", straight_y),
        ("top_right_corner", arc),
        ("top_straight", straight_x),
        ("top_left_corner", arc),
        ("left_straight", straight_y),
        ("bottom_left_corner", arc),
    ]
    cursor = 0.0
    for name, length in segments:
        if s <= cursor + length:
            local = (s - cursor) / max(length, 1e-9)
            return name, float(np.clip(local, 0.0, 1.0))
        cursor += length
    return segments[-1][0], 1.0


def delta_mean(rows: List[Dict], cols: List[str]) -> float:
    if len(rows) < 2:
        return float("nan")
    values = []
    for i in range(1, len(rows)):
        for col in cols:
            values.append(abs(safe_float(rows[i].get(col)) - safe_float(rows[i - 1].get(col))))
    return mean(values)


def first_row_mean_abs(row: Dict, cols: List[str]) -> float:
    return mean(abs(safe_float(row.get(col))) for col in cols)


def first_row_saturation_ratio(row: Dict, cols: List[str], threshold: float) -> float:
    values = [abs(safe_float(row.get(col))) for col in cols]
    values = finite(values)
    if not values:
        return float("nan")
    return float(np.mean([value > threshold for value in values]))


def summarize_window(rows: List[Dict], t0: float, t1: float) -> Dict:
    wr = [row for row in rows if t0 < safe_float(row.get("time_s")) <= t1]
    if not wr:
        return {
            "n": 0,
            "pos_mean": float("nan"),
            "pos_rms": float("nan"),
            "pos_max": float("nan"),
            "yaw_abs_mean": float("nan"),
            "yaw_abs_max": float("nan"),
            "reward_mean": float("nan"),
            "reward_std": float("nan"),
            "reward_task_mean": float("nan"),
            "reward_mode_mean": float("nan"),
            "reward_safe_mean": float("nan"),
            "reward_safe_min": float("nan"),
            "reward_smooth_mean": float("nan"),
            "slip_mean": float("nan"),
            "slip_max": float("nan"),
            "flip_increment": float("nan"),
            "target_steer_delta_mean_deg": float("nan"),
            "target_speed_delta_mean": float("nan"),
            "actual_steer_delta_mean_deg": float("nan"),
            "actual_speed_delta_mean": float("nan"),
        }

    steer_target_cols = [f"steer_target_{wheel.lower()}_deg" for wheel in WHEEL_NAMES]
    speed_target_cols = [f"speed_target_{wheel.lower()}" for wheel in WHEEL_NAMES]
    steer_cols = [f"steer_{wheel.lower()}_deg" for wheel in WHEEL_NAMES]
    speed_cols = [f"speed_{wheel.lower()}" for wheel in WHEEL_NAMES]
    prev_flip = max_or_nan(
        safe_float(row.get("flip_total"), 0.0)
        for row in rows
        if safe_float(row.get("time_s"), -1.0) <= t0
    )
    if math.isnan(prev_flip):
        prev_flip = 0.0
    return {
        "n": len(wr),
        "pos_mean": mean(safe_float(row.get("ref_pos_error_m")) for row in wr),
        "pos_rms": rms(safe_float(row.get("ref_pos_error_m")) for row in wr),
        "pos_max": max_or_nan(safe_float(row.get("ref_pos_error_m")) for row in wr),
        "yaw_abs_mean": mean(abs(safe_float(row.get("yaw_error_deg"))) for row in wr),
        "yaw_abs_max": max_or_nan(abs(safe_float(row.get("yaw_error_deg"))) for row in wr),
        "reward_mean": mean(safe_float(row.get("reward")) for row in wr),
        "reward_std": std(safe_float(row.get("reward")) for row in wr),
        "reward_task_mean": mean(safe_float(row.get("reward_task")) for row in wr),
        "reward_mode_mean": mean(safe_float(row.get("reward_mode")) for row in wr),
        "reward_safe_mean": mean(safe_float(row.get("reward_safe")) for row in wr),
        "reward_safe_min": min_or_nan(safe_float(row.get("reward_safe")) for row in wr),
        "reward_smooth_mean": mean(safe_float(row.get("reward_smooth")) for row in wr),
        "slip_mean": mean(safe_float(row.get("slip_rms")) for row in wr),
        "slip_max": max_or_nan(safe_float(row.get("slip_rms")) for row in wr),
        "flip_increment": max_or_nan(safe_float(row.get("flip_total")) for row in wr) - prev_flip,
        "target_steer_delta_mean_deg": delta_mean(wr, steer_target_cols),
        "target_speed_delta_mean": delta_mean(wr, speed_target_cols),
        "actual_steer_delta_mean_deg": delta_mean(wr, steer_cols),
        "actual_speed_delta_mean": delta_mean(wr, speed_cols),
    }


def collect_trace_rows(
    env,
    networks,
    seed: int,
    ref_time: float,
    target_steps: int,
    follow_dist: float,
    v_max: float,
    dt: float,
) -> Tuple[List[Dict], Dict, float]:
    obs, reset_info = reset_env(env, seed, ref_time)
    rows: List[Dict] = []
    ep_return = 0.0
    outer_steps = 0
    final_info = dict(reset_info)
    while True:
        action = policy_action(networks, np.asarray(obs, dtype=np.float32))
        obs, reward, done, terminated, truncated, info = get_step_out(env, action)
        outer_steps += 1
        ep_return += float(reward)
        final_info = dict(info)
        elapsed = int(safe_float(info.get("elapsed_steps"), outer_steps))
        ref_pos_norm = safe_float(info.get("ref_pos_error"))
        ref_vel_norm = safe_float(info.get("ref_vel_error"))
        min_margin = safe_float(info.get("min_margin"))
        slip, util, sideslip = current_wheel_metrics(env)
        yaw_error_rad = safe_float(info.get("yaw_error"), 0.0)
        row = {
            "outer_step": outer_steps,
            "elapsed_steps": elapsed,
            "time_s": elapsed * dt if not math.isnan(dt) else float("nan"),
            "reward": float(reward),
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
            "min_margin_deg": min_margin * 170.0,
            "slip_rms": safe_float(info.get("slip_rms")),
            "sideslip_rad": sideslip,
            "reward_task": safe_float(info.get("reward_task"), 0.0),
            "reward_mode": safe_float(info.get("reward_mode"), 0.0),
            "reward_safe": safe_float(info.get("reward_safe"), 0.0),
            "reward_smooth": safe_float(info.get("reward_smooth"), 0.0),
            "flip_total": safe_float(info.get("flip_total"), 0.0),
            "terminated": float(terminated),
            "truncated": float(truncated),
        }
        for idx, wheel in enumerate(WHEEL_NAMES):
            key = wheel.lower()
            row[f"steer_{key}_deg"] = math.degrees(safe_float(info.get(f"steer_{key}")))
            row[f"speed_{key}"] = safe_float(info.get(f"speed_{key}"))
            row[f"steer_target_{key}_deg"] = math.degrees(
                safe_float(info.get(f"steer_target_{key}"))
            )
            row[f"speed_target_{key}"] = safe_float(info.get(f"speed_target_{key}"))
            row[f"slip_{key}"] = float(slip[idx]) if idx < len(slip) else float("nan")
            row[f"util_{key}"] = float(util[idx]) if idx < len(util) else float("nan")
        rows.append(row)
        if done or elapsed >= target_steps:
            break
        if outer_steps > target_steps + 10:
            raise RuntimeError(f"evaluation did not stop: outer_steps={outer_steps}")
    return rows, final_info, ep_return


def badness_score(row: Dict) -> float:
    return float(
        10.0 * safe_float(row.get("early_pos_mean_m"), 0.0)
        + 0.02 * safe_float(row.get("early_yaw_abs_mean_deg"), 0.0)
        + 0.015 * safe_float(row.get("early_flip_increment"), 0.0)
        + 0.45 * max(0.0, -safe_float(row.get("early_reward_safe_mean"), 0.0))
        + 0.02 * safe_float(row.get("early_target_steer_delta_mean_deg"), 0.0)
    )


def evaluate_checkpoint_phases(
    checkpoint: Path,
    save_dir: Path,
    phase_count: int,
    seeds_per_phase: int,
    seed: int,
    early_window: float,
    episode_steps: Optional[int],
    traj_type: Optional[str],
    save_worst_traces: int,
) -> List[Dict]:
    train_args, _ = load_train_args(checkpoint)
    eval_args = prepare_args_for_eval(train_args, episode_steps, traj_type)
    env = create_env(**eval_args)
    alg_args = complete_alg_args(env, eval_args)
    alg = create_alg(**alg_args)
    state_dict = torch.load(str(checkpoint), map_location="cpu")
    alg.load_state_dict(state_dict)
    alg.eval()

    env_raw = getattr(env, "unwrapped", env)
    dt = safe_float(getattr(env_raw, "dt", None), 0.05)
    follow_dist = safe_float(eval_args.get("follow_dist"), 0.3)
    v_max = safe_float(eval_args.get("v_max"), 0.35)
    target_steps = int(eval_args.get("episode_steps", episode_steps or 800))
    period = rounded_rect_period()
    model_dir = save_dir / checkpoint_label(checkpoint)
    model_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    trace_cache: List[Tuple[float, int, List[Dict]]] = []
    steer_target_cols = [f"steer_target_{wheel.lower()}_deg" for wheel in WHEEL_NAMES]
    speed_target_cols = [f"speed_target_{wheel.lower()}" for wheel in WHEEL_NAMES]

    for phase_idx in range(phase_count):
        ref_time = period * phase_idx / phase_count
        ref_x, ref_y, ref_dx, ref_dy = get_ref_state_by_type(ref_time, eval_args.get("t_total", 45.0), "rounded_rect")
        segment, segment_fraction = rounded_rect_segment(ref_time)
        per_seed_rows: List[Dict] = []
        for seed_offset in range(seeds_per_phase):
            run_seed = seed + seed_offset
            trace_rows, final_info, ep_return = collect_trace_rows(
                env=env,
                networks=alg.networks,
                seed=run_seed,
                ref_time=ref_time,
                target_steps=target_steps,
                follow_dist=follow_dist,
                v_max=v_max,
                dt=dt,
            )
            early = summarize_window(trace_rows, 0.0, early_window)
            mid = summarize_window(trace_rows, early_window, 2.0 * early_window)
            late = summarize_window(trace_rows, 2.0 * early_window, target_steps * dt)
            first = trace_rows[0] if trace_rows else {}
            completed = int(safe_float(final_info.get("elapsed_steps"), 0.0) >= target_steps)
            phase_row = {
                "label": checkpoint_label(checkpoint),
                "checkpoint": str(checkpoint),
                "env_id": eval_args.get("env_id"),
                "phase_index": phase_idx,
                "phase_count": phase_count,
                "phase_fraction": phase_idx / max(phase_count, 1),
                "ref_time_s": ref_time,
                "segment": segment,
                "segment_fraction": segment_fraction,
                "ref_x": ref_x,
                "ref_y": ref_y,
                "ref_dx": ref_dx,
                "ref_dy": ref_dy,
                "seed": run_seed,
                "return": ep_return,
                "completed_full": completed,
                "elapsed_steps": int(safe_float(final_info.get("elapsed_steps"), 0.0)),
                "outer_steps": int(trace_rows[-1]["outer_step"]) if trace_rows else 0,
                "first_target_abs_steer_mean_deg": first_row_mean_abs(first, steer_target_cols),
                "first_target_steer_gt150_ratio": first_row_saturation_ratio(first, steer_target_cols, 150.0),
                "first_target_abs_speed_mean": first_row_mean_abs(first, speed_target_cols),
            }
            for prefix, summary in (("early", early), ("mid", mid), ("late", late)):
                phase_row[f"{prefix}_n"] = summary["n"]
                phase_row[f"{prefix}_pos_mean_m"] = summary["pos_mean"]
                phase_row[f"{prefix}_pos_rms_m"] = summary["pos_rms"]
                phase_row[f"{prefix}_pos_max_m"] = summary["pos_max"]
                phase_row[f"{prefix}_yaw_abs_mean_deg"] = summary["yaw_abs_mean"]
                phase_row[f"{prefix}_yaw_abs_max_deg"] = summary["yaw_abs_max"]
                phase_row[f"{prefix}_reward_mean"] = summary["reward_mean"]
                phase_row[f"{prefix}_reward_std"] = summary["reward_std"]
                phase_row[f"{prefix}_reward_task_mean"] = summary["reward_task_mean"]
                phase_row[f"{prefix}_reward_mode_mean"] = summary["reward_mode_mean"]
                phase_row[f"{prefix}_reward_safe_mean"] = summary["reward_safe_mean"]
                phase_row[f"{prefix}_reward_safe_min"] = summary["reward_safe_min"]
                phase_row[f"{prefix}_reward_smooth_mean"] = summary["reward_smooth_mean"]
                phase_row[f"{prefix}_slip_mean"] = summary["slip_mean"]
                phase_row[f"{prefix}_slip_max"] = summary["slip_max"]
                phase_row[f"{prefix}_flip_increment"] = summary["flip_increment"]
                phase_row[f"{prefix}_target_steer_delta_mean_deg"] = summary[
                    "target_steer_delta_mean_deg"
                ]
                phase_row[f"{prefix}_target_speed_delta_mean"] = summary["target_speed_delta_mean"]
                phase_row[f"{prefix}_actual_steer_delta_mean_deg"] = summary[
                    "actual_steer_delta_mean_deg"
                ]
                phase_row[f"{prefix}_actual_speed_delta_mean"] = summary["actual_speed_delta_mean"]
            phase_row["early_late_pos_ratio"] = safe_float(phase_row["early_pos_mean_m"]) / max(
                safe_float(phase_row["late_pos_mean_m"]), 1e-9
            )
            phase_row["badness_score"] = badness_score(phase_row)
            rows.append(phase_row)
            per_seed_rows.append(phase_row)
            trace_cache.append((phase_row["badness_score"], len(rows) - 1, trace_rows))
        print(
            f"{checkpoint_label(checkpoint)} phase {phase_idx + 1}/{phase_count} "
            f"{segment}: early_pos={mean(r['early_pos_mean_m'] for r in per_seed_rows):.3f}m, "
            f"early_safe={mean(r['early_reward_safe_mean'] for r in per_seed_rows):.3f}, "
            f"early_flip={mean(r['early_flip_increment'] for r in per_seed_rows):.1f}"
        )

    if hasattr(env, "close"):
        env.close()

    write_csv(model_dir / "phase_summary.csv", rows)
    ranked = sorted(rows, key=lambda row: safe_float(row.get("badness_score")), reverse=True)
    write_csv(model_dir / "phase_summary_ranked.csv", ranked)

    for rank, (_, row_index, trace_rows) in enumerate(sorted(trace_cache, reverse=True)[:save_worst_traces], start=1):
        row = rows[row_index]
        trace_out = []
        for trace_row in trace_rows:
            out_row = dict(trace_row)
            out_row["phase_index"] = row["phase_index"]
            out_row["phase_fraction"] = row["phase_fraction"]
            out_row["ref_time_s"] = row["ref_time_s"]
            out_row["segment"] = row["segment"]
            out_row["rank_by_badness"] = rank
            trace_out.append(out_row)
        write_csv(
            model_dir / f"worst_rank_{rank:02d}_phase_{int(row['phase_index']):02d}_trace.csv",
            trace_out,
        )

    plot_phase_summary(model_dir, rows, checkpoint_label(checkpoint))
    return rows


def collapse_plot_rows(rows: List[Dict]) -> List[Dict]:
    grouped: Dict[int, List[Dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["phase_index"]), []).append(row)
    collapsed = []
    for phase_index, group in grouped.items():
        first = group[0]
        collapsed.append(
            {
                "phase_index": phase_index,
                "phase_fraction": safe_float(first["phase_fraction"]),
                "ref_x": safe_float(first["ref_x"]),
                "ref_y": safe_float(first["ref_y"]),
                "early_pos_mean_m": mean(row["early_pos_mean_m"] for row in group),
                "late_pos_mean_m": mean(row["late_pos_mean_m"] for row in group),
                "early_reward_safe_mean": mean(row["early_reward_safe_mean"] for row in group),
                "early_flip_increment": mean(row["early_flip_increment"] for row in group),
                "early_target_steer_delta_mean_deg": mean(
                    row["early_target_steer_delta_mean_deg"] for row in group
                ),
                "badness_score": mean(row["badness_score"] for row in group),
            }
        )
    return sorted(collapsed, key=lambda row: int(row["phase_index"]))


def plot_phase_summary(model_dir: Path, rows: List[Dict], label: str) -> None:
    rows_sorted = collapse_plot_rows(rows)
    phase = np.asarray([safe_float(row["phase_fraction"]) for row in rows_sorted], dtype=np.float64)
    early_pos = np.asarray([safe_float(row["early_pos_mean_m"]) for row in rows_sorted], dtype=np.float64)
    late_pos = np.asarray([safe_float(row["late_pos_mean_m"]) for row in rows_sorted], dtype=np.float64)
    safe = np.asarray([safe_float(row["early_reward_safe_mean"]) for row in rows_sorted], dtype=np.float64)
    flip = np.asarray([safe_float(row["early_flip_increment"]) for row in rows_sorted], dtype=np.float64)
    target_delta = np.asarray(
        [safe_float(row["early_target_steer_delta_mean_deg"]) for row in rows_sorted], dtype=np.float64
    )
    score = np.asarray([safe_float(row["badness_score"]) for row in rows_sorted], dtype=np.float64)

    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True)
    axes[0].plot(phase, early_pos, marker="o", label="0-10s")
    axes[0].plot(phase, late_pos, marker=".", label="20s+")
    axes[0].set_ylabel("pos err [m]")
    axes[0].set_title(label)
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(phase, safe, marker="o", color="tab:green")
    axes[1].set_ylabel("safe reward")
    axes[1].grid(True)

    axes[2].bar(phase, flip, width=0.8 / max(len(rows_sorted), 1), color="tab:red", alpha=0.75)
    axes[2].set_ylabel("0-10s flips")
    axes[2].grid(True)

    axes[3].plot(phase, target_delta, marker="o", label="target steer delta")
    axes[3].plot(phase, score, marker=".", label="badness score")
    axes[3].set_ylabel("delta / score")
    axes[3].set_xlabel("initial phase fraction")
    axes[3].grid(True)
    axes[3].legend()
    fig.tight_layout()
    fig.savefig(model_dir / "phase_sweep_metrics.png", dpi=140)
    plt.close(fig)

    fig2, ax = plt.subplots(figsize=(7, 6))
    x = np.asarray([safe_float(row["ref_x"]) for row in rows_sorted], dtype=np.float64)
    y = np.asarray([safe_float(row["ref_y"]) for row in rows_sorted], dtype=np.float64)
    sc = ax.scatter(x, y, c=score, s=50 + 250 * np.clip(early_pos / max(np.nanmax(early_pos), 1e-9), 0, 1), cmap="magma")
    for row in rows_sorted:
        ax.text(safe_float(row["ref_x"]), safe_float(row["ref_y"]), str(int(row["phase_index"])), fontsize=7)
    ax.set_title(f"{label} initial phase badness")
    ax.set_xlabel("target x at reset")
    ax.set_ylabel("target y at reset")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    fig2.colorbar(sc, ax=ax, label="badness score")
    fig2.tight_layout()
    fig2.savefig(model_dir / "phase_path_badness.png", dpi=140)
    plt.close(fig2)


def aggregate_rows(rows: List[Dict]) -> List[Dict]:
    out = []
    grouped: Dict[Tuple[str, int], List[Dict]] = {}
    for row in rows:
        grouped.setdefault((row["label"], int(row["phase_index"])), []).append(row)
    for (label, phase_index), group in grouped.items():
        first = group[0]
        out.append(
            {
                "label": label,
                "phase_index": phase_index,
                "phase_count": first["phase_count"],
                "phase_fraction": first["phase_fraction"],
                "ref_time_s": first["ref_time_s"],
                "segment": first["segment"],
                "segment_fraction": first["segment_fraction"],
                "ref_x": first["ref_x"],
                "ref_y": first["ref_y"],
                "early_pos_mean_m": mean(row["early_pos_mean_m"] for row in group),
                "early_pos_rms_m": mean(row["early_pos_rms_m"] for row in group),
                "early_pos_max_m": max_or_nan(row["early_pos_max_m"] for row in group),
                "early_yaw_abs_mean_deg": mean(row["early_yaw_abs_mean_deg"] for row in group),
                "early_reward_mean": mean(row["early_reward_mean"] for row in group),
                "early_reward_safe_mean": mean(row["early_reward_safe_mean"] for row in group),
                "early_reward_safe_min": min_or_nan(row["early_reward_safe_min"] for row in group),
                "early_flip_increment": mean(row["early_flip_increment"] for row in group),
                "early_target_steer_delta_mean_deg": mean(
                    row["early_target_steer_delta_mean_deg"] for row in group
                ),
                "first_target_steer_gt150_ratio": mean(row["first_target_steer_gt150_ratio"] for row in group),
                "late_pos_mean_m": mean(row["late_pos_mean_m"] for row in group),
                "badness_score": mean(row["badness_score"] for row in group),
            }
        )
    return sorted(out, key=lambda row: (row["label"], int(row["phase_index"])))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep fixed initial reference phases for MuJoCo RPL checkpoint diagnosis."
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="Checkpoint path. Can be repeated. Defaults to the two current MuJoCo RPL checkpoints.",
    )
    parser.add_argument("--phase-count", type=int, default=32)
    parser.add_argument("--seeds-per-phase", type=int, default=1)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--early-window", type=float, default=10.0)
    parser.add_argument("--episode-steps", type=int, default=None)
    parser.add_argument("--traj-type", type=str, default=None)
    parser.add_argument("--save-root", type=str, default=None)
    parser.add_argument("--save-worst-traces", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoints = [Path(path) for path in args.checkpoint] if args.checkpoint else list(DEFAULT_CHECKPOINTS)
    if args.save_root:
        save_root = Path(args.save_root)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_root = REPO_ROOT / "results" / "mujoco_rpl_phase_diagnosis" / f"phase_sweep_{stamp}"
    save_root.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict] = []
    for checkpoint in checkpoints:
        rows = evaluate_checkpoint_phases(
            checkpoint=checkpoint,
            save_dir=save_root,
            phase_count=args.phase_count,
            seeds_per_phase=args.seeds_per_phase,
            seed=args.seed,
            early_window=args.early_window,
            episode_steps=args.episode_steps,
            traj_type=args.traj_type,
            save_worst_traces=args.save_worst_traces,
        )
        all_rows.extend(rows)

    write_csv(save_root / "phase_summary_all_runs.csv", all_rows)
    aggregated = aggregate_rows(all_rows)
    write_csv(save_root / "phase_summary_by_phase.csv", aggregated)
    write_csv(
        save_root / "phase_summary_by_phase_ranked.csv",
        sorted(aggregated, key=lambda row: safe_float(row.get("badness_score")), reverse=True),
    )
    meta = {
        "checkpoints": [str(path) for path in checkpoints],
        "phase_count": args.phase_count,
        "seeds_per_phase": args.seeds_per_phase,
        "seed": args.seed,
        "early_window": args.early_window,
        "episode_steps": args.episode_steps,
        "traj_type": args.traj_type,
        "period_s": rounded_rect_period(),
        "save_root": str(save_root),
    }
    with (save_root / "phase_sweep_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"phase diagnosis saved to: {save_root}")


if __name__ == "__main__":
    main()
