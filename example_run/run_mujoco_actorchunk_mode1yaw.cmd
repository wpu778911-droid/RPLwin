@echo off
setlocal

set "REPO_ROOT=%~dp0.."
pushd "%REPO_ROOT%" || exit /b 1

if "%PYTHON_BIN%"=="" set "PYTHON_BIN=E:\StudyApp\Conda\envs\gops\python.exe"
if "%SAVE_FOLDER%"=="" set "SAVE_FOLDER=%REPO_ROOT%\results\gym_swerve_tracking_mujoco_rpl_actorchunk_mode1yaw_v1"
if "%XML_PATH%"=="" set "XML_PATH=%REPO_ROOT%\mujoco_xml\chassis_car_sim_swerve_mpc_robot_calibrated.xml"

set "PYTHONPATH=%REPO_ROOT%;%PYTHONPATH%"
"%PYTHON_BIN%" example_train\dsact\dsact_mlp_swerve_mujoco_rpl_vecoffserial.py ^
  --env_id gym_swerve_tracking_mujoco_rpl_actorchunk_mode1yaw ^
  --algorithm DSACT ^
  --enable_cuda false ^
  --seed 12345 ^
  --xml_path "%XML_PATH%" ^
  --frame_skip 10 ^
  --episode_steps 800 ^
  --follow_dist 0.3 ^
  --traj_type rounded_rect ^
  --reset_dist_jitter 0.08 ^
  --reset_tangential_jitter 0.12 ^
  --reset_yaw_jitter 0.12 ^
  --terminate_ball_dist 3.5 ^
  --enable_flip true ^
  --enable_mode_reward true ^
  --enable_safety_reward true ^
  --enable_smooth_reward true ^
  --enable_task_gate true ^
  --enable_safety_gate true ^
  --action_mode target ^
  --action_horizon 3 ^
  --chunk_execute_length 1 ^
  --include_prev_plan_in_obs true ^
  --prev_plan_obs_steps 2 ^
  --plan_shift_weight 0.012 ^
  --terminate_on_timeout false ^
  --vel_reward_weight 4.0 ^
  --ref_along_vel_weight 0.6 ^
  --lag_growth_penalty_weight 2.0 ^
  --stall_penalty_weight 0.5 ^
  --stall_speed_threshold 0.03 ^
  --stall_error_threshold 0.10 ^
  --value_learning_rate 1e-4 ^
  --policy_learning_rate 1e-4 ^
  --alpha_learning_rate 3e-4 ^
  --max_iteration 1500000 ^
  --buffer_warm_size 10000 ^
  --buffer_max_size 1000000 ^
  --replay_batch_size 256 ^
  --sample_batch_size 20 ^
  --num_eval_episode 20 ^
  --eval_interval 10000 ^
  --eval_save false ^
  --save_folder "%SAVE_FOLDER%" ^
  --apprfunc_save_interval 10000 ^
  --log_save_interval 5000 ^
  %*

set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%
