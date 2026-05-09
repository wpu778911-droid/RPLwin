import argparse
import csv
from pathlib import Path

from example_run.run_ToRwheelsism import EvalConfig, evaluate_policy


BISHE_EVAL_PATHS = (
    "rounded_rect",
    "ellipse",
    "hyperbola",
    "s_curve",
    "figure_eight",
    "complex",
    "line_forward",
    "line_lateral",
    "line_diagonal",
    "circle",
)


def parse_path_list(value: str):
    if not value:
        return list(BISHE_EVAL_PATHS)
    return [item.strip() for item in value.split(",") if item.strip()]


def default_eval_root(checkpoint: Path) -> Path:
    result_dir = checkpoint.parents[1]
    return result_dir / f"eval_{checkpoint.stem}_bishe_paths"


def read_one_summary(summary_path: Path):
    with summary_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"empty summary: {summary_path}")
    return rows[0]


def write_benchmark(path: Path, rows):
    fieldnames = [
        "traj_type",
        "episode_return",
        "mean_pos_err",
        "max_pos_err",
        "rms_pos_err",
        "mean_abs_yaw_err",
        "max_abs_yaw_err",
        "mean_speed",
        "steps_taken",
        "completed_full",
        "mean_ctrl_energy",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an RPL thesis checkpoint on fixed paths.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--save-root", default=None)
    parser.add_argument("--env-id", default="env_RPL_FWTsim001_actorchunk_te_bishe")
    parser.add_argument("--algorithm", default="DSACTBishe")
    parser.add_argument("--paths", default=",".join(BISHE_EVAL_PATHS))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--episode-steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--ref-time", type=float, default=0.0)
    parser.add_argument("--save-anim", dest="save_anim", action="store_true")
    parser.add_argument("--no-save-anim", dest="save_anim", action="store_false")
    parser.set_defaults(save_anim=True)
    parser.add_argument("--save-fig", dest="save_fig", action="store_true")
    parser.add_argument("--no-save-fig", dest="save_fig", action="store_false")
    parser.set_defaults(save_fig=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    save_root = Path(args.save_root).resolve() if args.save_root else default_eval_root(checkpoint)
    paths = parse_path_list(args.paths)
    save_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for traj_type in paths:
        out_dir = save_root / traj_type
        print(f"evaluate {traj_type} -> {out_dir}")
        if args.dry_run:
            continue
        config = EvalConfig(
            checkpoint_path=str(checkpoint),
            save_dir=str(out_dir),
            env_id=args.env_id,
            algorithm=args.algorithm,
            traj_type=traj_type,
            seed=args.seed,
            ref_time=args.ref_time,
            num_episodes=args.episodes,
            episode_steps=args.episode_steps,
            render=False,
            save_fig=args.save_fig,
            save_anim=args.save_anim,
            anim_format="gif",
        )
        evaluate_policy(config)
        summary = read_one_summary(out_dir / "summary.csv")
        summary["traj_type"] = traj_type
        rows.append(summary)

    if not args.dry_run:
        benchmark_path = save_root / "benchmark_table.csv"
        write_benchmark(benchmark_path, rows)
        print(f"Saved benchmark table to: {benchmark_path}")


if __name__ == "__main__":
    main()
