from gops.env.env_FwFtracking.gym_swerve_tracking_mujoco_rpl_chunk_histstack003 import (
    SwerveMujocoRPLChunkHistStackEnv,
)


def env_creator(**kwargs):
    kwargs.setdefault("action_mode", "target")
    kwargs.setdefault("action_horizon", 3)
    kwargs.setdefault("chunk_execute_length", 3)
    kwargs.setdefault("history_length", 4)
    kwargs.setdefault("terminate_on_timeout", True)

    kwargs.setdefault("episode_steps", 1500)
    kwargs.setdefault("reset_dist_jitter", 0.15)
    kwargs.setdefault("reset_tangential_jitter", 0.25)
    kwargs.setdefault("reset_yaw_jitter", 0.25)
    kwargs.setdefault("terminate_ball_dist", 6.0)

    kwargs.setdefault("enable_mode_reward", True)
    kwargs.setdefault("enable_safety_reward", True)
    kwargs.setdefault("enable_smooth_reward", True)
    kwargs.setdefault("enable_task_gate", True)
    kwargs.setdefault("enable_safety_gate", True)
    kwargs.setdefault("mode_reward_style", "rpl")
    kwargs.setdefault("enable_yaw_ref_smoothing", True)

    kwargs.setdefault("vel_reward_weight", 1.2)
    kwargs.setdefault("ref_along_vel_weight", 0.0)
    kwargs.setdefault("lag_growth_penalty_weight", 0.0)
    kwargs.setdefault("stall_penalty_weight", 0.0)
    kwargs.setdefault("stall_error_threshold", 0.15)

    return SwerveMujocoRPLChunkHistStackEnv(**kwargs)
