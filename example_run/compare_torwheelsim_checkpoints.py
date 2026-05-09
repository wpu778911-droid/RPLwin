import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from gops.create_pkg.create_alg import create_alg
from gops.create_pkg.create_env import create_env

from run_ToRwheelsism import (
    action_to_rates,
    compute_wheel_metrics,
    extract_env_ref,
    get_reward_terms,
    get_velocity,
    get_wheel_state,
    policy_act_deterministic,
    prepare_eval_args,
    wrap_to_pi,
)


@dataclass
class CompareConfig:
    checkpoints: List[str]
    save_dir: str
    env_id: Optional[str] = None
    algorithm: str = "DSACT"
    seed: int = 12345
    ref_time: float = 0.0
    episode_steps: int = 1500
    episodes: int = 1
    dt: float = 0.05
    t_total: float = 30.0
    follow_dist: float = 0.3
    v_wheel_max: float = 0.3
    w_max: float = 1.5
    v_max: float = 0.3
    a_max: float = 0.3
    steer_rate_max: Optional[float] = None


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_eval_args(config: CompareConfig, checkpoint_path: str) -> Dict:
    args = {
        "algorithm": config.algorithm,
        "seed": config.seed,
        "trainer": "off_serial_trainer",
        "sampler_name": "off_sampler",
        "buffer_name": "replay_buffer",
        "sample_batch_size": 20,
        "replay_batch_size": 256,
        "buffer_warm_size": 10000,
        "buffer_max_size": 200000,
        "sample_interval": 1,
        "save_folder": None,
        "log_save_interval": 10000,
        "apprfunc_save_interval": 50000,
        "dt": config.dt,
        "t_total": config.t_total,
        "follow_dist": config.follow_dist,
        "episode_steps": config.episode_steps,
        "v_wheel_max": config.v_wheel_max,
        "w_max": config.w_max,
        "v_max": config.v_max,
        "a_max": config.a_max,
        "steer_rate_max": config.steer_rate_max,
        "enable_cuda": False,
    }
    if config.env_id is not None:
        args["env_id"] = config.env_id
    result_dir = os.path.dirname(os.path.dirname(checkpoint_path))
    config_path = os.path.join(result_dir, "config.json")
    if os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            train_args = json.load(f)
        merged = dict(train_args)
        for key, value in args.items():
            if value is None:
                continue
            merged[key] = value
        args = merged
    return args


def build_env_and_alg(config: CompareConfig, checkpoint_path: str):
    args = load_eval_args(config, checkpoint_path)
    env = create_env(**args)
    args = prepare_eval_args(env, args)
    alg = create_alg(**args)

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    alg.load_state_dict(state_dict)
    alg.eval()
    return env, alg


def summarize_episode(metrics: Dict[str, List[float]]) -> Dict[str, float]:
    pos_err = np.asarray(metrics["pos_err"], dtype=np.float32)
    yaw_err = np.asarray(metrics["yaw_err"], dtype=np.float32)
    ctrl = np.asarray(metrics["ctrl_energy"], dtype=np.float32)
    reward_mode = np.asarray(metrics["reward_mode"], dtype=np.float32)
    reward_task = np.asarray(metrics["reward_task"], dtype=np.float32)
    reward_safe = np.asarray(metrics["reward_safe"], dtype=np.float32)
    reward_smooth = np.asarray(metrics["reward_smooth"], dtype=np.float32)
    slip_abs = np.asarray(metrics["slip_abs"], dtype=np.float32)
    sideslip_abs = np.asarray(metrics["sideslip_abs"], dtype=np.float32)
    steer_std_deg = np.asarray(metrics["steer_std_deg"], dtype=np.float32)
    speed_std = np.asarray(metrics["speed_std"], dtype=np.float32)
    steer_rate_rms = np.asarray(metrics["steer_rate_rms"], dtype=np.float32)
    wheel_acc_rms = np.asarray(metrics["wheel_acc_rms"], dtype=np.float32)

    return {
        "steps": float(len(pos_err)),
        "episode_return": float(np.sum(np.asarray(metrics["reward_total"], dtype=np.float32))),
        "mean_pos_err": float(np.mean(pos_err)),
        "rms_pos_err": float(np.sqrt(np.mean(pos_err**2))),
        "max_pos_err": float(np.max(pos_err)),
        "mean_abs_yaw_err": float(np.mean(np.abs(yaw_err))),
        "mean_ctrl_energy": float(np.mean(ctrl)),
        "mean_reward_mode": float(np.mean(reward_mode)),
        "mean_reward_task": float(np.mean(reward_task)),
        "mean_reward_safe": float(np.mean(reward_safe)),
        "mean_reward_smooth": float(np.mean(reward_smooth)),
        "mean_abs_slip": float(np.mean(slip_abs)),
        "mean_abs_sideslip": float(np.mean(sideslip_abs)),
        "mean_steer_std_deg": float(np.mean(steer_std_deg)),
        "mean_speed_std": float(np.mean(speed_std)),
        "mean_steer_rate_rms": float(np.mean(steer_rate_rms)),
        "mean_wheel_acc_rms": float(np.mean(wheel_acc_rms)),
    }


def circular_steer_spread_deg(steer_angle: np.ndarray) -> float:
    steer_angle = np.asarray(steer_angle, dtype=np.float32).reshape(-1)
    if steer_angle.size == 0:
        return 0.0
    center = np.angle(np.mean(np.exp(1j * steer_angle)))
    diffs = np.angle(np.exp(1j * (steer_angle - center)))
    return float(np.rad2deg(np.sqrt(np.mean(diffs**2))))


def evaluate_checkpoint(config: CompareConfig, checkpoint_path: str) -> Dict[str, float]:
    env, alg = build_env_and_alg(config, checkpoint_path)
    episode_summaries: List[Dict[str, float]] = []

    for ep in range(config.episodes):
        obs, _ = env.reset(seed=config.seed + ep, ref_time=config.ref_time)
        done = False
        metrics = {
            "reward_total": [],
            "reward_task": [],
            "reward_mode": [],
            "reward_safe": [],
            "reward_smooth": [],
            "pos_err": [],
            "yaw_err": [],
            "ctrl_energy": [],
            "slip_abs": [],
            "sideslip_abs": [],
            "steer_std_deg": [],
            "speed_std": [],
            "steer_rate_rms": [],
            "wheel_acc_rms": [],
        }

        while not done:
            action = policy_act_deterministic(alg.networks, obs)
            step_out = env.step(action)
            if len(step_out) == 5:
                obs, reward, terminated, truncated, step_info = step_out
                done = terminated or truncated
            else:
                obs, reward, done, step_info = step_out

            robot_state, ref, target_ref, yaw_ref = extract_env_ref(env)
            px, py, yaw = robot_state
            bx, by, bdx, bdy = ref
            rx, ry = target_ref
            vx, vy = get_velocity(env)
            _ = (bx, by)

            pos_err = float(np.hypot(px - rx, py - ry))
            yaw_err = float(wrap_to_pi(yaw - yaw_ref))

            steer_rate, wheel_acc = action_to_rates(np.asarray(action))
            steer_angle, wheel_speed = get_wheel_state(env)
            slip_norm, _, sideslip = compute_wheel_metrics(env)
            reward_terms = get_reward_terms(step_info)

            metrics["reward_total"].append(float(reward))
            metrics["reward_task"].append(reward_terms["reward_task"])
            metrics["reward_mode"].append(reward_terms["reward_mode"])
            metrics["reward_safe"].append(reward_terms["reward_safe"])
            metrics["reward_smooth"].append(reward_terms["reward_smooth"])
            metrics["pos_err"].append(pos_err)
            metrics["yaw_err"].append(yaw_err)
            metrics["ctrl_energy"].append(float(np.sum(np.asarray(action, dtype=np.float32) ** 2)))
            metrics["slip_abs"].append(float(np.mean(np.abs(slip_norm))))
            metrics["sideslip_abs"].append(float(abs(sideslip)))
            metrics["steer_std_deg"].append(circular_steer_spread_deg(steer_angle))
            metrics["speed_std"].append(float(np.std(np.asarray(wheel_speed, dtype=np.float32))))
            metrics["steer_rate_rms"].append(
                float(np.sqrt(np.mean(np.asarray(steer_rate, dtype=np.float32) ** 2)))
            )
            metrics["wheel_acc_rms"].append(
                float(np.sqrt(np.mean(np.asarray(wheel_acc, dtype=np.float32) ** 2)))
            )

        episode_summaries.append(summarize_episode(metrics))

    env.close()
    keys = list(episode_summaries[0].keys())
    summary = {
        key: float(np.mean([ep_summary[key] for ep_summary in episode_summaries]))
        for key in keys
    }
    summary["checkpoint"] = os.path.basename(checkpoint_path)
    return summary


def format_value(key: str, value: float) -> str:
    if key == "checkpoint":
        return str(value)
    if key == "steps":
        return str(int(round(value)))
    return f"{value:.4f}"


def build_markdown_table(rows: List[Dict[str, float]], columns: List[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(format_value(col, row[col]) for col in columns) + " |")
    return "\n".join([header, sep] + body)


def write_csv(path: str, rows: List[Dict[str, float]], columns: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare multiple ToRwheelsim checkpoints on the same trajectory."
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=[
            "results/RPL_FWTsim_chunk_histstack001_gamma2_clean_v1/apprfunc/apprfunc_550000.pkl",
            "results/RPL_FWTsim_chunk_histstack001_gamma2_clean_v1/apprfunc/apprfunc_597500_opt.pkl",
            "results/RPL_FWTsim_chunk_histstack001_gamma2_clean_v1/apprfunc/apprfunc_600000.pkl",
        ],
        help="Checkpoint paths to compare in order.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="results/RPL_FWTsim_chunk_histstack001_gamma2_clean_v1/compare_checkpoints_ref0_seed12345",
        help="Directory to save comparison tables.",
    )
    parser.add_argument("--seed", type=int, default=12345, help="Evaluation seed.")
    parser.add_argument("--ref-time", type=float, default=0.0, help="Fixed reference start time.")
    parser.add_argument("--episodes", type=int, default=1, help="Episodes per checkpoint.")
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    config = CompareConfig(
        checkpoints=cli_args.checkpoints,
        save_dir=cli_args.save_dir,
        seed=cli_args.seed,
        ref_time=cli_args.ref_time,
        episodes=cli_args.episodes,
    )
    ensure_dir(config.save_dir)

    rows: List[Dict[str, float]] = []
    for checkpoint_path in config.checkpoints:
        print(f"Evaluating {checkpoint_path}")
        row = evaluate_checkpoint(config, checkpoint_path)
        rows.append(row)

    columns = [
        "checkpoint",
        "steps",
        "episode_return",
        "mean_pos_err",
        "rms_pos_err",
        "max_pos_err",
        "mean_abs_yaw_err",
        "mean_reward_mode",
        "mean_reward_task",
        "mean_reward_safe",
        "mean_reward_smooth",
        "mean_abs_slip",
        "mean_abs_sideslip",
        "mean_steer_std_deg",
        "mean_speed_std",
        "mean_ctrl_energy",
        "mean_steer_rate_rms",
        "mean_wheel_acc_rms",
    ]
    markdown = build_markdown_table(rows, columns)
    csv_path = os.path.join(config.save_dir, "checkpoint_comparison.csv")
    md_path = os.path.join(config.save_dir, "checkpoint_comparison.md")
    write_csv(csv_path, rows, columns)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown + "\n")

    meta = {
        "seed": config.seed,
        "ref_time": config.ref_time,
        "episodes": config.episodes,
        "env_id": config.env_id,
        "checkpoints": config.checkpoints,
    }
    with open(os.path.join(config.save_dir, "checkpoint_comparison_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\nComparison table:\n")
    print(markdown)
    print(f"\nSaved CSV to: {os.path.abspath(csv_path)}")
    print(f"Saved Markdown to: {os.path.abspath(md_path)}")


if __name__ == "__main__":
    main()
