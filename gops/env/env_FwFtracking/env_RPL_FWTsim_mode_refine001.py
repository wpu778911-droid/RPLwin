from gops.env.env_FwFtracking.env_RPL_FWTsim_mode_refine import ToRwheelsimModeRefineEnv


def env_creator(**kwargs):
    return ToRwheelsimModeRefineEnv(**kwargs)
