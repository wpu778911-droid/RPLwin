@echo off
setlocal

set "REPO_ROOT=%~dp0..\.."
if "%SAVE_FOLDER%"=="" set "SAVE_FOLDER=%REPO_ROOT%\results\URDF1500\chunk_histstack003_fromscratch_rebase_trackassist_v1"

call "%~dp0train_mujoco_chunk_histstack003_urdf1500.cmd" ^
  --ref_along_vel_weight 0.25 ^
  --lag_growth_penalty_weight 0.8 ^
  --stall_penalty_weight 0.2 ^
  --yaw_huber_weight 7.0 ^
  --yaw_cos_weight 4.0 ^
  --yaw_progress_weight 4.0 ^
  %*

exit /b %ERRORLEVEL%
