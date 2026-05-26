from pathlib import Path
from typing import Dict, Tuple

from gops.env.env_FwFtracking.gym_swerve_tracking_mujoco_rpl import (
    REPO_ROOT,
    SwerveMujocoRPLEnv,
)


URDF1500_XML_PATH = REPO_ROOT / "mujoco_xml" / "chassis_car_sim_swerve_mpc_robot_urdf1500.xml"
LEGACY_XML_PATH = REPO_ROOT / "mujoco_xml" / "chassis_car_sim_swerve_mpc_robot_calibrated.xml"
URDF1500_WHEEL_RADIUS = 0.07
URDF1500_WHEEL_POS: Dict[str, Tuple[float, float]] = {
    "FR": (0.230000, -0.218000),
    "RR": (-0.228603, -0.209768),
    "RL": (-0.231397, 0.209768),
    "FL": (0.230000, 0.218000),
}
URDF1500_DRIVE_SIGNS = {
    "FR": 1.0,
    "RR": 1.0,
    "RL": -1.0,
    "FL": -1.0,
}


def apply_urdf1500_defaults(kwargs: dict) -> dict:
    kwargs = dict(kwargs)
    xml_path = kwargs.get("xml_path")
    if xml_path is None or Path(xml_path).resolve() == LEGACY_XML_PATH.resolve():
        kwargs["xml_path"] = str(URDF1500_XML_PATH)
    kwargs.setdefault("wheel_radius", URDF1500_WHEEL_RADIUS)
    kwargs.setdefault("wheel_pos", URDF1500_WHEEL_POS)
    kwargs.setdefault("drive_signs", URDF1500_DRIVE_SIGNS)
    kwargs.setdefault("drive_ctrl_max", 5.0)
    kwargs.setdefault("wheel_speed_feedback_mode", "target")
    kwargs.setdefault("follow_dist", 1.0)
    kwargs.setdefault("terminate_ball_dist", 8.0)
    return kwargs


class SwerveMujocoRPLUrdf1500Env(SwerveMujocoRPLEnv):
    """URDF1500 robot model with the existing four-swerve tracking interface."""

    def __init__(self, **kwargs):
        super().__init__(**apply_urdf1500_defaults(kwargs))


def env_creator(**kwargs):
    return SwerveMujocoRPLUrdf1500Env(**kwargs)
