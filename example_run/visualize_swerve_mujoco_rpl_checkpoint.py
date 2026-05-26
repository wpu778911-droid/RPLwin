import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from example_run.evaluate_swerve_mujoco_rpl_checkpoints import (  # noqa: E402
    complete_alg_args,
    get_step_out,
    load_train_args,
    policy_action,
    prepare_args_for_eval,
    reset_env,
)
from gops.create_pkg.create_alg import create_alg  # noqa: E402
from gops.create_pkg.create_env import create_env  # noqa: E402


DEFAULT_EVAL_ROOT = REPO_ROOT / "results" / "mujoco_rpl_checkpoint_eval"


def read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_eval_dir(path: Optional[str], label_contains: Optional[str]) -> Path:
    base = Path(path).resolve() if path else DEFAULT_EVAL_ROOT
    if (base / "summary.json").is_file():
        return base

    candidates = [p.parent for p in base.rglob("summary.json")]
    if label_contains:
        lowered = label_contains.lower()
        filtered = [p for p in candidates if lowered in p.name.lower()]
        if filtered:
            candidates = filtered
    if not candidates:
        raise FileNotFoundError(f"no summary.json found under {base}")
    return max(candidates, key=lambda p: (p / "summary.json").stat().st_mtime)


def load_eval_defaults(eval_dir: Path) -> Dict:
    summary = read_json(eval_dir / "summary.json")
    defaults = {
        "checkpoint": summary.get("checkpoint"),
        "episode_steps": summary.get("episode_steps"),
        "traj_type": summary.get("traj_type"),
    }
    run_config_path = eval_dir.parent / "run_config.json"
    if run_config_path.is_file():
        run_config = read_json(run_config_path)
        for key in ("seed", "ref_time", "episode_steps", "traj_type"):
            if run_config.get(key) is not None:
                defaults[key] = run_config[key]
    return defaults


def build_env_and_alg(
    checkpoint: Path,
    episode_steps: Optional[int],
    traj_type: Optional[str],
    override_env_id: Optional[str] = None,
    override_xml_path: Optional[str] = None,
    override_follow_dist: Optional[float] = None,
    override_terminate_ball_dist: Optional[float] = None,
) -> Tuple[object, object, Dict]:
    train_args, _ = load_train_args(checkpoint)
    eval_args = prepare_args_for_eval(train_args, episode_steps, traj_type)
    if override_env_id:
        eval_args["env_id"] = override_env_id
    if override_xml_path:
        eval_args["xml_path"] = str(Path(override_xml_path).resolve())
    if override_follow_dist is not None:
        eval_args["follow_dist"] = float(override_follow_dist)
    if override_terminate_ball_dist is not None:
        eval_args["terminate_ball_dist"] = float(override_terminate_ball_dist)
    eval_args["is_render"] = False
    env = create_env(**eval_args)
    alg_args = complete_alg_args(env, eval_args)
    alg = create_alg(**alg_args)
    state_dict = torch.load(str(checkpoint), map_location="cpu")
    alg.load_state_dict(state_dict)
    alg.eval()
    return env, alg, eval_args


def get_unwrapped(env):
    return getattr(env, "unwrapped", env)


def sync_viewer(viewer) -> bool:
    if viewer is None:
        return True
    if not viewer.is_running():
        return False
    viewer.sync()
    return True


def replay_episode(
    env,
    alg,
    seed: int,
    episode_index: int,
    ref_time: Optional[float],
    speed: float,
    viewer=None,
) -> Dict:
    obs, reset_info = reset_env(env, seed + episode_index, ref_time)
    sync_viewer(viewer)
    done = False
    ep_return = 0.0
    outer_steps = 0
    final_info = dict(reset_info)
    dt = float(getattr(get_unwrapped(env), "dt", 0.05))
    start_time = time.perf_counter()

    while not done:
        if viewer is not None and not viewer.is_running():
            break
        action = policy_action(alg.networks, np.asarray(obs, dtype=np.float32))
        obs, reward, done, _terminated, _truncated, info = get_step_out(env, action)
        ep_return += reward
        outer_steps += 1
        final_info = dict(info)
        if not sync_viewer(viewer):
            break

        elapsed_steps = int(info.get("elapsed_steps", outer_steps))
        target_time = elapsed_steps * dt / max(speed, 1e-6)
        sleep_s = start_time + target_time - time.perf_counter()
        if sleep_s > 0:
            time.sleep(min(sleep_s, 0.05))

    final_info["return"] = float(ep_return)
    final_info["outer_steps"] = int(outer_steps)
    return final_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay a trained MuJoCo RPL checkpoint in the interactive MuJoCo viewer."
    )
    parser.add_argument(
        "--eval-dir",
        default=None,
        help="Evaluation leaf dir containing summary.json, or a parent dir to search.",
    )
    parser.add_argument(
        "--label-contains",
        default="actorchunk",
        help="When --eval-dir is a parent, prefer a summary dir whose name contains this text.",
    )
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path.")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episode-steps", type=int, default=None)
    parser.add_argument("--traj-type", default=None)
    parser.add_argument("--override-env-id", default=None)
    parser.add_argument("--override-xml-path", default=None)
    parser.add_argument("--override-follow-dist", type=float, default=None)
    parser.add_argument("--override-terminate-ball-dist", type=float, default=None)
    parser.add_argument("--ref-time", type=float, default=None)
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument("--loop", action="store_true", help="Replay the episode until the viewer closes.")
    parser.add_argument("--headless", action="store_true", help="Load and step once without opening viewer.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint and args.eval_dir is None:
        eval_dir = None
        defaults = {}
    else:
        eval_dir = find_eval_dir(args.eval_dir, args.label_contains)
        defaults = load_eval_defaults(eval_dir)
    checkpoint = Path(args.checkpoint or defaults["checkpoint"]).resolve()
    seed = int(args.seed if args.seed is not None else defaults.get("seed", 12345))
    episode_steps = args.episode_steps if args.episode_steps is not None else defaults.get("episode_steps")
    traj_type = args.traj_type if args.traj_type is not None else defaults.get("traj_type")
    ref_time = args.ref_time if args.ref_time is not None else defaults.get("ref_time")

    env, alg, eval_args = build_env_and_alg(
        checkpoint,
        episode_steps,
        traj_type,
        override_env_id=args.override_env_id,
        override_xml_path=args.override_xml_path,
        override_follow_dist=args.override_follow_dist,
        override_terminate_ball_dist=args.override_terminate_ball_dist,
    )
    print(f"eval_dir={eval_dir if eval_dir is not None else '<direct checkpoint>'}")
    print(f"checkpoint={checkpoint}")
    print(f"env_id={eval_args.get('env_id')}")
    print(f"xml_path={eval_args.get('xml_path')}")
    print(f"follow_dist={eval_args.get('follow_dist')}, terminate_ball_dist={eval_args.get('terminate_ball_dist')}")
    print(f"episode_index={args.episode_index}, seed={seed + args.episode_index}")
    print(f"episode_steps={eval_args.get('episode_steps')}, traj_type={eval_args.get('traj_type')}")

    try:
        if args.headless:
            final_info = replay_episode(
                env=env,
                alg=alg,
                seed=seed,
                episode_index=args.episode_index,
                ref_time=ref_time,
                speed=args.speed,
                viewer=None,
            )
            print(
                "headless replay complete: "
                f"elapsed_steps={final_info.get('elapsed_steps')}, "
                f"outer_steps={final_info.get('outer_steps')}, "
                f"return={final_info.get('return'):.3f}"
            )
            return

        import mujoco.viewer

        if not hasattr(mujoco.viewer, "launch_passive"):
            raise RuntimeError("mujoco.viewer.launch_passive is not available in this mujoco install")

        print("opening MuJoCo viewer; close the viewer window to stop playback")
        with mujoco.viewer.launch_passive(get_unwrapped(env).model, get_unwrapped(env).data) as viewer:
            while viewer.is_running():
                final_info = replay_episode(
                    env=env,
                    alg=alg,
                    seed=seed,
                    episode_index=args.episode_index,
                    ref_time=ref_time,
                    speed=args.speed,
                    viewer=viewer,
                )
                print(
                    "episode replay complete: "
                    f"elapsed_steps={final_info.get('elapsed_steps')}, "
                    f"outer_steps={final_info.get('outer_steps')}, "
                    f"return={final_info.get('return'):.3f}"
                )
                if not args.loop:
                    while viewer.is_running():
                        viewer.sync()
                        time.sleep(0.05)
                time.sleep(0.5)
    finally:
        if hasattr(env, "close"):
            env.close()


if __name__ == "__main__":
    main()
