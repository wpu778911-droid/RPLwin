#  Copyright (c). All Rights Reserved.
#  General Optimal control Problem Solver (GOPS)
#  Intelligent Driving Lab(iDLab), Tsinghua University
#
#  Description: DSACT + gym_swerve_tracking_mujoco_rpl + MLP + off-serial

import argparse
from distutils.util import strtobool
from pathlib import Path

from gops.create_pkg.create_alg import create_alg
from gops.create_pkg.create_buffer import create_buffer
from gops.create_pkg.create_env import create_env
from gops.create_pkg.create_evaluator import create_evaluator
from gops.create_pkg.create_sampler import create_sampler
from gops.create_pkg.create_trainer import create_trainer
from gops.utils.init_args import init_args
from gops.utils.plot_evaluation import plot_all
from gops.utils.tensorboard_setup import save_tb_to_csv, start_tensorboard

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XML_PATH = REPO_ROOT / "mujoco_xml" / "chassis_car_sim_swerve_mpc_robot_calibrated.xml"
DEFAULT_SAVE_FOLDER = REPO_ROOT / "results" / "gym_swerve_tracking_mujoco_rpl" / "xml_calibrated_v5_fromscratch_1500k_seed12345"
ENV_OPTIONAL_ARGS = {
    "action_mode",
    "action_horizon",
    "chunk_execute_length",
    "include_prev_plan_in_obs",
    "prev_plan_obs_steps",
    "plan_shift_weight",
    "terminate_on_timeout",
    "history_length",
}


def str2bool(value):
    if isinstance(value, bool):
        return value
    return bool(strtobool(str(value)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--env_id", type=str, default="gym_swerve_tracking_mujoco_rpl", help="id of environment")
    parser.add_argument("--algorithm", type=str, default="DSACT", help="RL algorithm")
    parser.add_argument("--enable_cuda", type=str2bool, default=False, help="Enable CUDA")
    parser.add_argument("--seed", type=int, default=12345, help="Global seed")

    parser.add_argument("--xml_path", type=str, default=str(DEFAULT_XML_PATH), help="Path to the MuJoCo XML file.")
    parser.add_argument("--frame_skip", type=int, default=10)
    parser.add_argument("--episode_steps", type=int, default=800)
    parser.add_argument("--follow_dist", type=float, default=0.3)
    parser.add_argument("--traj_type", type=str, default="rounded_rect")
    parser.add_argument("--reset_dist_jitter", type=float, default=0.08)
    parser.add_argument("--reset_tangential_jitter", type=float, default=0.12)
    parser.add_argument("--reset_yaw_jitter", type=float, default=0.12)
    parser.add_argument("--terminate_ball_dist", type=float, default=3.5)
    parser.add_argument("--enable_flip", type=str2bool, default=True)
    parser.add_argument("--enable_mode_reward", type=str2bool, default=False)
    parser.add_argument("--enable_safety_reward", type=str2bool, default=False)
    parser.add_argument("--enable_smooth_reward", type=str2bool, default=True)
    parser.add_argument("--enable_task_gate", type=str2bool, default=False)
    parser.add_argument("--enable_safety_gate", type=str2bool, default=False)
    parser.add_argument("--mode_reward_style", type=str, default="mujoco", choices=["mujoco", "rpl"])
    parser.add_argument("--enable_yaw_ref_smoothing", type=str2bool, default=False)
    parser.add_argument("--action_mode", type=str, default=None, choices=["rate", "target"])
    parser.add_argument("--action_horizon", type=int, default=None)
    parser.add_argument("--chunk_execute_length", type=int, default=None)
    parser.add_argument("--include_prev_plan_in_obs", type=str2bool, default=None)
    parser.add_argument("--prev_plan_obs_steps", type=int, default=None)
    parser.add_argument("--plan_shift_weight", type=float, default=None)
    parser.add_argument("--terminate_on_timeout", type=str2bool, default=None)
    parser.add_argument("--history_length", type=int, default=None)
    parser.add_argument("--vel_reward_weight", type=float, default=4.0)
    parser.add_argument("--yaw_huber_weight", type=float, default=5.5)
    parser.add_argument("--yaw_cos_weight", type=float, default=3.0)
    parser.add_argument("--yaw_progress_weight", type=float, default=3.0)
    parser.add_argument("--ref_along_vel_weight", type=float, default=0.6)
    parser.add_argument("--lag_growth_penalty_weight", type=float, default=2.0)
    parser.add_argument("--stall_penalty_weight", type=float, default=0.5)
    parser.add_argument("--stall_speed_threshold", type=float, default=0.03)
    parser.add_argument("--stall_error_threshold", type=float, default=0.10)
    parser.add_argument("--mode_reward_weight", type=float, default=0.28)
    parser.add_argument("--mode_motion_weight", type=float, default=0.10)
    parser.add_argument("--mode2_proto_scale", type=float, default=1.0)
    parser.add_argument("--mode1_proto_peak_weight", type=float, default=3.4)
    parser.add_argument("--mode1_target_pen_weight", type=float, default=1.15)
    parser.add_argument("--mode1_spread_pen_weight", type=float, default=0.65)
    parser.add_argument("--mode1_speed_pen_weight", type=float, default=0.25)
    parser.add_argument("--mode1_safe_target_weight", type=float, default=0.18)
    parser.add_argument("--mode1_safe_speed_weight", type=float, default=0.10)
    parser.add_argument("--mode1_safe_steer_weight", type=float, default=0.08)
    parser.add_argument("--track_pos_weight", type=float, default=7.5)
    parser.add_argument("--track_pos_huber_delta", type=float, default=0.30)
    parser.add_argument("--track_pos_excess_threshold", type=float, default=0.0)
    parser.add_argument("--track_pos_excess_weight", type=float, default=0.0)
    parser.add_argument("--smooth_action_weight", type=float, default=0.012)
    parser.add_argument("--smooth_delta_weight", type=float, default=0.015)
    parser.add_argument("--smooth_seq_weight", type=float, default=0.008)
    parser.add_argument("--smooth_yaw_weight", type=float, default=0.004)
    parser.add_argument("--safe_near_weight", type=float, default=0.45)
    parser.add_argument("--safe_speed_near_weight", type=float, default=0.0)
    parser.add_argument("--safe_outward_weight", type=float, default=0.25)
    parser.add_argument("--safe_flip_weight", type=float, default=0.60)
    parser.add_argument("--safe_reverse_weight", type=float, default=0.05)
    parser.add_argument("--safe_side_weight", type=float, default=0.12)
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
    parser.add_argument("--value_hidden_activation", type=str, default="gelu")
    parser.add_argument("--value_output_activation", type=str, default="linear")

    parser.add_argument("--policy_func_name", type=str, default="StochaPolicy")
    parser.add_argument("--policy_func_type", type=str, default="MLP")
    parser.add_argument("--policy_act_distribution", type=str, default="TanhGaussDistribution")
    parser.add_argument("--policy_hidden_sizes", type=list, default=[256, 256, 256])
    parser.add_argument("--policy_hidden_activation", type=str, default="gelu")
    parser.add_argument("--policy_output_activation", type=str, default="linear")
    parser.add_argument("--policy_min_log_std", type=int, default=-20)
    parser.add_argument("--policy_max_log_std", type=float, default=0.5)

    parser.add_argument("--value_learning_rate", type=float, default=1e-4)
    parser.add_argument("--policy_learning_rate", type=float, default=1e-4)
    parser.add_argument("--alpha_learning_rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--auto_alpha", type=str2bool, default=True)
    parser.add_argument("--target_entropy", type=float, default=None)
    parser.add_argument("--delay_update", type=int, default=2)

    parser.add_argument("--trainer", type=str, default="off_serial_trainer")
    parser.add_argument("--max_iteration", type=int, default=1500000)
    parser.add_argument("--ini_network_dir", type=str, default=None)
    parser.add_argument("--ray_local_mode", type=str2bool, default=False)
    parser.add_argument("--ray_num_cpus", type=int, default=None)

    parser.add_argument("--buffer_name", type=str, default="replay_buffer")
    parser.add_argument("--buffer_warm_size", type=int, default=8000)
    parser.add_argument("--buffer_max_size", type=int, default=600000)
    parser.add_argument("--replay_batch_size", type=int, default=128)
    parser.add_argument("--sample_interval", type=int, default=1)

    parser.add_argument("--sampler_name", type=str, default="off_sampler")
    parser.add_argument("--sample_batch_size", type=int, default=32)
    parser.add_argument("--noise_params", type=dict, default=None)

    parser.add_argument("--evaluator_name", type=str, default="evaluator")
    parser.add_argument("--num_eval_episode", type=int, default=20)
    parser.add_argument("--eval_interval", type=int, default=10000)
    parser.add_argument("--eval_save", type=str2bool, default=False)

    parser.add_argument("--save_folder", type=str, default=str(DEFAULT_SAVE_FOLDER))
    parser.add_argument("--apprfunc_save_interval", type=int, default=10000)
    parser.add_argument("--log_save_interval", type=int, default=5000)
    parser.add_argument("--smoke_check", type=str2bool, default=False)
    parser.add_argument("--smoke_steps", type=int, default=5)

    args = {
        key: value
        for key, value in vars(parser.parse_args()).items()
        if not (key in ENV_OPTIONAL_ARGS and value is None)
    }
    if args.pop("smoke_check"):
        smoke_steps = int(args.pop("smoke_steps"))
        env = create_env(
            **{
                **args,
                "vector_env_num": None,
                "gym2gymnasium": False,
                "action_scale": False,
            }
        )
        obs, info = env.reset(seed=args["seed"])
        reward_sum = 0.0
        for _ in range(smoke_steps):
            obs, reward, done, info = env.step(env.action_space.sample())
            reward_sum += float(reward)
            if done:
                obs, info = env.reset()
        print(
            "Smoke check passed: obs_shape={}, action_shape={}, steps={}, reward_sum={:.4f}".format(
                obs.shape,
                env.action_space.shape,
                smoke_steps,
                reward_sum,
            )
        )
        env.close()
        raise SystemExit(0)

    args.pop("smoke_steps")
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
