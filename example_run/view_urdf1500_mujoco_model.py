from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML = REPO_ROOT / "mujoco_xml" / "chassis_car_sim_swerve_mpc_robot_urdf1500.xml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the URDF1500 MuJoCo model in the native viewer.")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--headless", action="store_true", help="Load and step the model without opening a window.")
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    xml_path = args.xml.resolve()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(
        "LOAD_OK "
        f"xml={xml_path} "
        f"nbody={model.nbody} njnt={model.njnt} nu={model.nu} "
        f"ngeom={model.ngeom} nmesh={model.nmesh} nq={model.nq} nv={model.nv}",
        flush=True,
    )

    if args.headless:
        for _ in range(max(0, int(args.steps))):
            mujoco.mj_step(model, data)
        print("HEADLESS_STEP_OK", flush=True)
        return

    from mujoco import viewer as mujoco_viewer

    with mujoco_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)


if __name__ == "__main__":
    main()
