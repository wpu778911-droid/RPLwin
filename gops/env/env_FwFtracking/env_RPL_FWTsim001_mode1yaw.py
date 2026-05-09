from gops.env.env_FwFtracking.env_RPL_FWTsim import ToRwheelsimSeqScanEnv


def env_creator(**kwargs):
    # This variant removes the unused 2-step action tail: actor outputs one
    # executable 8D wheel command per environment step.
    kwargs.setdefault("action_horizon", 1)

    # Put more pressure on tracking orientation and straight-line Mode1 quality.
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

    # Mode2 is kept as a soft hint, but reduced so it does not dominate straight
    # segments while we focus this experiment on Mode1 and yaw tracking.
    kwargs.setdefault("mode2_proto_scale", 0.55)

    return ToRwheelsimSeqScanEnv(**kwargs)
