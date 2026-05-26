@echo off
setlocal

set "REPO_ROOT=%~dp0..\.."
if "%SAVE_FOLDER%"=="" set "SAVE_FOLDER=%REPO_ROOT%\results\URDF1500\actorchunk_mode1yaw_fromscratch_rebase_trackassist_follow060_precision_stable_v1"

call "%~dp0train_mujoco_actorchunk_mode1yaw_urdf1500_trackassist_follow060.cmd" ^
  --track_pos_weight 7.5 ^
  --track_pos_huber_delta 0.30 ^
  --track_pos_excess_threshold 0.08 ^
  --track_pos_excess_weight 25.0 ^
  --smooth_action_weight 0.012 ^
  --smooth_delta_weight 0.030 ^
  --smooth_seq_weight 0.014 ^
  --smooth_yaw_weight 0.006 ^
  --plan_shift_weight 0.020 ^
  --safe_near_weight 0.70 ^
  --safe_speed_near_weight 0.18 ^
  --safe_outward_weight 0.35 ^
  --safe_flip_weight 0.80 ^
  --safe_reverse_weight 0.08 ^
  --safe_side_weight 0.14 ^
  --target_entropy -12 ^
  --alpha_learning_rate 1e-4 ^
  %*

exit /b %ERRORLEVEL%
