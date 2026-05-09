import argparse
import json
import os
import shutil
from datetime import datetime

import numpy as np

from gops.create_pkg.create_alg import create_alg
from gops.create_pkg.create_buffer import create_buffer
from gops.create_pkg.create_env import create_env
from gops.create_pkg.create_evaluator import create_evaluator
from gops.create_pkg.create_sampler import create_sampler
from gops.create_pkg.create_trainer import create_trainer
from gops.utils.init_args import init_args
from gops.utils.plot_evaluation import plot_all
from gops.utils.tensorboard_setup import save_tb_to_csv, start_tensorboard


def build_args(cli_args):
    return {
        "env_id": cli_args.env_id,
        "algorithm": "DSACT",
        "enable_cuda": False,
        "seed": cli_args.seed,
        "reward_scale": 1.0,
        "is_render": False,
        "is_adversary": False,
        "value_func_name": "ActionValueDistri",
        "value_func_type": "MLP",
        "value_hidden_sizes": [256, 256, 256],
        "value_hidden_activation": "gelu",
        "value_output_activation": "linear",
        "policy_func_name": "StochaPolicy",
        "policy_func_type": "MLP",
        "policy_act_distribution": "TanhGaussDistribution",
        "policy_hidden_sizes": [256, 256, 256],
        "policy_hidden_activation": "gelu",
        "policy_output_activation": "linear",
        "policy_min_log_std": -20,
        "policy_max_log_std": 0.5,
        "value_learning_rate": 1e-4,
        "policy_learning_rate": 1e-4,
        "alpha_learning_rate": 3e-4,
        "gamma": 0.99,
        "tau": 0.005,
        "auto_alpha": True,
        "delay_update": 2,
        "trainer": "off_serial_trainer",
        "max_iteration": cli_args.max_iteration,
        "ini_network_dir": cli_args.ini_network_dir,
        "buffer_name": "replay_buffer",
        "buffer_warm_size": cli_args.buffer_warm_size,
        "buffer_max_size": 1000000,
        "replay_batch_size": 256,
        "sample_interval": 1,
        "sampler_name": "off_sampler",
        "sample_batch_size": 20,
        "noise_params": None,
        "evaluator_name": "evaluator",
        "num_eval_episode": 10,
        "eval_interval": 2500,
        "eval_save": False,
        "save_folder": cli_args.save_folder,
        "apprfunc_save_interval": cli_args.apprfunc_save_interval,
        "log_save_interval": cli_args.log_save_interval,
        "save_env_snapshot": True,
        "dry_run": cli_args.dry_run,
    }


def save_snapshot(args):
    stamp = datetime.now().strftime("%y%m%d-%H%M%S")
    snapshot_dir = os.path.join(args["save_folder"], "env_snapshots", stamp)
    os.makedirs(snapshot_dir, exist_ok=True)

    env_wrappers = {
        "env_RPL_FWTsim001_actorchunk_mode1yaw_slipturn": (
            "gops/env/env_FwFtracking/env_RPL_FWTsim001_actorchunk_mode1yaw_slipturn.py"
        ),
        "env_RPL_FWTsim001_actorchunk_te_mode1yaw_slipturn": (
            "gops/env/env_FwFtracking/env_RPL_FWTsim001_actorchunk_te_mode1yaw_slipturn.py"
        ),
    }
    paths = [
        env_wrappers.get(args["env_id"], ""),
        "gops/env/env_FwFtracking/_rpl_turn_slip_penalty.py",
        "gops/env/env_FwFtracking/env_RPL_FWTsim.py",
        "gops/algorithm/dsact.py",
        "example_train/dsact/train_RPL_actorchunk_slipturn.py",
        "example_run/run_ToRwheelsism.py",
    ]
    for path in paths:
        if path and os.path.isfile(path):
            shutil.copy2(path, os.path.join(snapshot_dir, os.path.basename(path)))

    def _json_default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    with open(os.path.join(snapshot_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(args, f, indent=2, ensure_ascii=False, default=_json_default)
    return snapshot_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Train RPL actor-chunking turn-slip constrained policy.")
    parser.add_argument("--env-id", default="env_RPL_FWTsim001_actorchunk_mode1yaw_slipturn")
    parser.add_argument("--save-folder", default="results/RPL_FWTsim001_actorchunk_mode1yaw_slipturn_v1")
    parser.add_argument("--max-iteration", type=int, default=1500000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--buffer-warm-size", type=int, default=10000)
    parser.add_argument("--apprfunc-save-interval", type=int, default=50000)
    parser.add_argument("--log-save-interval", type=int, default=10000)
    parser.add_argument("--ini-network-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = build_args(parse_args())
    dry_run = bool(args.pop("dry_run", False))
    if dry_run:
        print(json.dumps(args, indent=2, ensure_ascii=False))
        return

    env = create_env(**args)
    args = init_args(env, **args)
    snapshot_dir = save_snapshot(args)
    print(f"Saved slip-turn experiment snapshot to: {snapshot_dir}")

    start_tensorboard(args["save_folder"])
    alg = create_alg(**args)
    sampler = create_sampler(**args)
    buffer = create_buffer(**args)
    evaluator = create_evaluator(**args)
    trainer = create_trainer(alg, sampler, buffer, evaluator, **args)
    trainer.train()
    print("Training is finished!")
    plot_all(args["save_folder"])
    save_tb_to_csv(args["save_folder"])
    print("Plot & Save are finished!")


if __name__ == "__main__":
    main()
