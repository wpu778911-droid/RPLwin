# XML calibrated v5 from scratch, 1500k, seed 12345

This folder records the MuJoCo RPL swerve-tracking experiment imported from
`https://github.com/wpu778911-droid/RPLwin`.

Current GOPS-local files:

- `mujoco_xml/chassis_car_sim_swerve_mpc_robot_calibrated.xml`
- `gops/env/env_FwFtracking/gym_swerve_tracking_mujoco_rpl.py`
- `gops/env/env_FwFtracking/gym_swerve_tracking_mujoco_rpl_actorchunk_mode1yaw.py`
- `gops/env/env_FwFtracking/gym_swerve_tracking_mujoco_rpl_chunk_histstack003.py`
- `example_train/dsact/dsact_mlp_swerve_mujoco_rpl_vecoffserial.py`
- `example_run/run_xml_calibrated_v5_fromscratch_1500k.cmd`
- `example_run/run_mujoco_actorchunk_mode1yaw.cmd`
- `example_run/run_mujoco_chunk_histstack003.cmd`

Run from the repository root on this Windows workspace:

```bat
example_run\run_xml_calibrated_v5_fromscratch_1500k.cmd
```

The two action-chunking MuJoCo variants can be checked or trained with:

```bat
example_run\run_mujoco_actorchunk_mode1yaw.cmd --smoke_check true
example_run\run_mujoco_chunk_histstack003.cmd --smoke_check true
```

Remove `--smoke_check true` to launch the corresponding DSACT training run.
Both variants use direct MuJoCo target commands: each 8D action step is four
steering-angle targets plus four wheel-speed targets. The actor-chunk variant
outputs a 3-step sequence and executes only step 1. The histstack variant outputs
a 3-step sequence and executes all 3 steps, with 4-frame observation history.

The original RPLwin XML referenced Linux-only mesh files. The GOPS-local XML
uses primitive chassis/wheel geometry so MuJoCo can load it directly here.
