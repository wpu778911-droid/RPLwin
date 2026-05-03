# XML calibrated v5 from scratch, 1500k, seed 12345

This folder records the code and configuration used for the MuJoCo RPL swerve-tracking training run:

`results/gym_swerve_tracking_mujoco_rpl/xml_calibrated_v5_fromscratch_1500k_seed12345`

Included files:

- `config.json`: archived GOPS runtime configuration from the completed run.
- `../../mujoco_xml/chassis_car_sim_swerve_mpc_robot_calibrated.xml`: calibrated MuJoCo robot XML.
- `../../gops/env/env_FwFtracking/gym_swerve_tracking_mujoco_rpl.py`: MuJoCo RPL tracking environment.
- `../../example_train/dsact/dsact_mlp_swerve_mujoco_rpl_vecoffserial.py`: DSACT training entrypoint.
- `../../example_run/run_xml_calibrated_v5_fromscratch_1500k.sh`: reproducible launcher matching this run's key parameters.
- `../../example_run/run_dsact_swerve_mujoco_rpl_ablation.sh`: broader RPL experiment launcher that this run was derived from.

Run from the repository root:

```bash
PYTHON_BIN=/home/wangpu/miniconda3/envs/gops/bin/python \
  example_run/run_xml_calibrated_v5_fromscratch_1500k.sh
```

The original `config.json` stores the absolute XML path from the GOPS workspace. The launcher above uses the XML file committed in this repository.
