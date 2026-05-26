from gops.env.env_FwFtracking.gym_swerve_tracking_mujoco_rpl_urdf1500 import (
    SwerveMujocoRPLUrdf1500Env,
    apply_urdf1500_defaults,
)


def env_creator(**kwargs):
    kwargs = apply_urdf1500_defaults(kwargs)
    kwargs.setdefault("action_mode", "target")
    kwargs.setdefault("action_horizon", 3)
    kwargs.setdefault("chunk_execute_length", 1)
    kwargs.setdefault("include_prev_plan_in_obs", True)
    kwargs.setdefault("prev_plan_obs_steps", 2)
    kwargs.setdefault("plan_shift_weight", 0.012)
    kwargs.setdefault("terminate_on_timeout", False)

    kwargs.setdefault("episode_steps", 1500)
    kwargs.setdefault("reset_dist_jitter", 0.20)
    kwargs.setdefault("reset_tangential_jitter", 0.30)
    kwargs.setdefault("reset_yaw_jitter", 0.25)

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
    kwargs.setdefault("stall_error_threshold", 0.18)

    kwargs.setdefault("yaw_huber_weight", 8.0)
    kwargs.setdefault("yaw_cos_weight", 4.5)
    kwargs.setdefault("yaw_progress_weight", 4.5)
    kwargs.setdefault("mode1_proto_peak_weight", 3.9)
    kwargs.setdefault("mode1_target_pen_weight", 1.55)
    kwargs.setdefault("mode1_spread_pen_weight", 0.90)
    kwargs.setdefault("mode1_speed_pen_weight", 0.30)
    kwargs.setdefault("mode1_safe_target_weight", 0.32)
    kwargs.setdefault("mode1_safe_speed_weight", 0.12)
    kwargs.setdefault("mode1_safe_steer_weight", 0.14)
    kwargs.setdefault("mode2_proto_scale", 0.55)

    return SwerveMujocoRPLUrdf1500Env(**kwargs)
