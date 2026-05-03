#  Copyright (c). All Rights Reserved.
#  General Optimal control Problem Solver (GOPS)
#  Intelligent Driving Lab(iDLab), Tsinghua University
#
#  Creator: OpenAI Codex
#  Description: example for DSACT + gym_swerve_tracking_mujoco_rpl + MLP + off-serial

import argparse
from distutils.util import strtobool

from gops.create_pkg.create_alg import create_alg
from gops.create_pkg.create_buffer import create_buffer
from gops.create_pkg.create_env import create_env
from gops.create_pkg.create_evaluator import create_evaluator
from gops.create_pkg.create_sampler import create_sampler
from gops.create_pkg.create_trainer import create_trainer
from gops.utils.init_args import init_args
from gops.utils.plot_evaluation import plot_all
from gops.utils.tensorboard_setup import save_tb_to_csv, start_tensorboard


def str2bool(value):
    if isinstance(value, bool):
        return value
    return bool(strtobool(value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--env_id",
        type=str,
        default="gym_swerve_tracking_mujoco_rpl",
        help="id of environment",
    )
    parser.add_argument("--algorithm", type=str, default="DSACT", help="RL algorithm")
    parser.add_argument("--enable_cuda", default=False, help="Enable CUDA")
    parser.add_argument("--seed", default=12345, help="Global seed")

    parser.add_argument(
        "--xml_path",
        type=str,
        default="/home/wangpu/GOPS/chassis_car_sim_swerve_mpc_robot (副本).xml",
        help="Path to the MuJoCo XML file.",
    )
    parser.add_argument("--frame_skip", type=int, default=10)
    parser.add_argument("--episode_steps", type=int, default=3200)
    parser.add_argument("--follow_dist", type=float, default=0.3)
    parser.add_argument("--reset_dist_jitter", type=float, default=0.15)
    parser.add_argument("--reset_tangential_jitter", type=float, default=0.25)
    parser.add_argument("--reset_yaw_jitter", type=float, default=0.25)
    parser.add_argument("--terminate_ball_dist", type=float, default=6.0)
    parser.add_argument("--enable_flip", type=str2bool, default=True)
    parser.add_argument("--enable_mode_reward", type=str2bool, default=True)
    parser.add_argument("--enable_safety_reward", type=str2bool, default=True)
    parser.add_argument("--enable_smooth_reward", type=str2bool, default=True)
    parser.add_argument("--enable_task_gate", type=str2bool, default=True)
    parser.add_argument("--enable_safety_gate", type=str2bool, default=True)
    parser.add_argument("--vel_reward_weight", type=float, default=1.2)
    parser.add_argument("--ref_along_vel_weight", type=float, default=0.0)
    parser.add_argument("--lag_growth_penalty_weight", type=float, default=0.0)
    parser.add_argument("--stall_penalty_weight", type=float, default=0.0)
    parser.add_argument("--stall_speed_threshold", type=float, default=0.03)
    parser.add_argument("--stall_error_threshold", type=float, default=0.15)
    parser.add_argument("--vector_env_num", type=int, default=1, help="Number of vector envs")
    parser.add_argument("--vector_env_type", type=str, default="sync", help="Options: sync/async")
    parser.add_argument("--gym2gymnasium", type=str2bool, default=True, help="Convert Gym-style env to Gymnasium-style")
    parser.add_argument("--reward_scale", type=float, default=1.0, help="reward scale factor")
    parser.add_argument("--is_render", type=str2bool, default=False, help="Draw environment animation")
    parser.add_argument("--is_adversary", type=str2bool, default=False, help="Adversary training")

    parser.add_argument(
        "--value_func_name",
        type=str,
        default="ActionValueDistri",
        help="Options: StateValue/ActionValue/ActionValueDis/ActionValueDistri",
    )
    parser.add_argument("--value_func_type", type=str, default="MLP", help="Options: MLP/CNN/CNN_SHARED/RNN/POLY/GAUSS")
    parser.add_argument("--value_hidden_sizes", type=list, default=[256, 256, 256])
    parser.add_argument(
        "--value_hidden_activation",
        type=str,
        default="gelu",
        help="Options: relu/gelu/elu/selu/sigmoid/tanh",
    )
    parser.add_argument("--value_output_activation", type=str, default="linear", help="Options: linear/tanh")

    parser.add_argument(
        "--policy_func_name",
        type=str,
        default="StochaPolicy",
        help="Options: None/DetermPolicy/FiniteHorizonPolicy/StochaPolicy",
    )
    parser.add_argument(
        "--policy_func_type",
        type=str,
        default="MLP",
        help="Options: MLP/CNN/CNN_SHARED/RNN/POLY/GAUSS",
    )
    parser.add_argument(
        "--policy_act_distribution",
        type=str,
        default="TanhGaussDistribution",
        help="Options: default/TanhGaussDistribution/GaussDistribution",
    )
    parser.add_argument("--policy_hidden_sizes", type=list, default=[256, 256, 256])
    parser.add_argument(
        "--policy_hidden_activation",
        type=str,
        default="gelu",
        help="Options: relu/gelu/elu/selu/sigmoid/tanh",
    )
    parser.add_argument("--policy_output_activation", type=str, default="linear", help="Options: linear/tanh")
    parser.add_argument("--policy_min_log_std", type=int, default=-20)
    parser.add_argument("--policy_max_log_std", type=int, default=0.5)

    parser.add_argument("--value_learning_rate", type=float, default=1e-4)
    parser.add_argument("--policy_learning_rate", type=float, default=1e-4)
    parser.add_argument("--alpha_learning_rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--auto_alpha", type=str2bool, default=True)
    parser.add_argument(
        "--target_entropy",
        type=float,
        default=None,
        help="Target entropy for auto-alpha; defaults to -action_dim when omitted.",
    )
    parser.add_argument("--delay_update", type=int, default=2)

    parser.add_argument(
        "--trainer",
        type=str,
        default="off_serial_trainer",
        help="Options: on_serial_trainer, on_sync_trainer, off_serial_trainer, off_async_trainer",
    )
    parser.add_argument("--max_iteration", type=int, default=1500000)
    parser.add_argument("--ini_network_dir", type=str, default=None)

    parser.add_argument(
        "--buffer_name",
        type=str,
        default="replay_buffer",
        help="Options: replay_buffer/prioritized_replay_buffer",
    )
    parser.add_argument("--buffer_warm_size", type=int, default=20000)
    parser.add_argument("--buffer_max_size", type=int, default=1000000)
    parser.add_argument("--replay_batch_size", type=int, default=128)
    parser.add_argument("--sample_interval", type=int, default=1)

    parser.add_argument("--sampler_name", type=str, default="off_sampler", help="Options: on_sampler/off_sampler")
    parser.add_argument("--sample_batch_size", type=int, default=32)
    parser.add_argument("--noise_params", type=dict, default=None)

    parser.add_argument("--evaluator_name", type=str, default="evaluator")
    parser.add_argument("--num_eval_episode", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=2500)
    parser.add_argument("--eval_save", type=str2bool, default=False, help="save evaluation data")

    parser.add_argument(
        "--save_folder",
        type=str,
        default="/home/wangpu/GOPS/results/gym_swerve_tracking_mujoco_rpl",
    )
    parser.add_argument("--apprfunc_save_interval", type=int, default=5000)
    parser.add_argument("--log_save_interval", type=int, default=5000)

    args = vars(parser.parse_args())
    env = create_env(**{**args, "vector_env_num": None})
    args = init_args(env, **args)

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
