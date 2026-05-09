from gops.env.env_FwFtracking.gym_swerve_tracking_mujoco_rpl import SwerveMujocoRPLEnv


def env_creator(**kwargs):
    # MuJoCo version of env_RPL_FWTsim001_actorchunk_mode1yaw:
    # actor outputs a 3-step wheel target sequence, but the env executes only
    # the first target each control cycle.
    kwargs.setdefault("action_mode", "target")
    kwargs.setdefault("action_horizon", 3)
    kwargs.setdefault("chunk_execute_length", 1)
    kwargs.setdefault("include_prev_plan_in_obs", True)
    kwargs.setdefault("prev_plan_obs_steps", 2)
    kwargs.setdefault("plan_shift_weight", 0.012)
    kwargs.setdefault("enable_mode_reward", True)
    kwargs.setdefault("enable_safety_reward", True)
    kwargs.setdefault("enable_smooth_reward", True)
    kwargs.setdefault("enable_task_gate", True)
    kwargs.setdefault("enable_safety_gate", True)
    kwargs.setdefault("terminate_on_timeout", False)
    return SwerveMujocoRPLEnv(**kwargs)
