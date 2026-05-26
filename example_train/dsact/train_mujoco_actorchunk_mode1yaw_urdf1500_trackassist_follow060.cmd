@echo off
setlocal

set "REPO_ROOT=%~dp0..\.."
if "%SAVE_FOLDER%"=="" set "SAVE_FOLDER=%REPO_ROOT%\results\URDF1500\actorchunk_mode1yaw_fromscratch_rebase_trackassist_follow060_v1"

call "%~dp0train_mujoco_actorchunk_mode1yaw_urdf1500.cmd" ^
  --follow_dist 0.60 ^
  --buffer_max_size 500000 ^
  --ref_along_vel_weight 0.25 ^
  --lag_growth_penalty_weight 0.8 ^
  --stall_penalty_weight 0.2 ^
  %*

exit /b %ERRORLEVEL%
