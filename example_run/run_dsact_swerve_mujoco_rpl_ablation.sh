#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ $# -lt 1 ]]; then
  cat <<'EOF'
Usage:
  example_run/run_dsact_swerve_mujoco_rpl_ablation.sh <exp_name> [extra args...]

Experiments:
  baseline
  reset_easy
  terminate_tight
  no_flip
  stage1_track
  stage1_track_continue_300k
  stage1_track_continue_450k
  stage1_track_retrain_1500k
  stage1_track_vel_reward

Examples:
  example_run/run_dsact_swerve_mujoco_rpl_ablation.sh baseline
  example_run/run_dsact_swerve_mujoco_rpl_ablation.sh reset_easy --seed 12346
  example_run/run_dsact_swerve_mujoco_rpl_ablation.sh no_flip --max_iteration 200000
  example_run/run_dsact_swerve_mujoco_rpl_ablation.sh stage1_track
  example_run/run_dsact_swerve_mujoco_rpl_ablation.sh stage1_track_continue_300k
  example_run/run_dsact_swerve_mujoco_rpl_ablation.sh stage1_track_continue_450k
  example_run/run_dsact_swerve_mujoco_rpl_ablation.sh stage1_track_retrain_1500k
  example_run/run_dsact_swerve_mujoco_rpl_ablation.sh stage1_track_vel_reward
EOF
  exit 1
fi

EXP_NAME="$1"
shift

RESULT_ROOT="$REPO_ROOT/results/gym_swerve_tracking_mujoco_rpl_ablation"
SAVE_FOLDER="$RESULT_ROOT/${EXP_NAME}"
PYTHON_BIN="${PYTHON_BIN:-python}"

COMMON_ARGS=(
  --max_iteration 150000
  --num_eval_episode 10
  --eval_interval 2500
  --log_save_interval 5000
  --apprfunc_save_interval 5000
  --buffer_warm_size 20000
  --buffer_max_size 1000000
  --alpha_learning_rate 1e-4
  --save_folder "$SAVE_FOLDER"
)

case "$EXP_NAME" in
  baseline)
    EXP_ARGS=()
    ;;
  reset_easy)
    EXP_ARGS=(
      --reset_dist_jitter 0.05
      --reset_tangential_jitter 0.08
      --reset_yaw_jitter 0.10
    )
    ;;
  terminate_tight)
    EXP_ARGS=(
      --terminate_ball_dist 3.5
    )
    ;;
  no_flip)
    EXP_ARGS=(
      --enable_flip false
    )
    ;;
  stage1_track)
    EXP_ARGS=(
      --episode_steps 800
      --terminate_ball_dist 3.5
      --buffer_warm_size 4000
      --buffer_max_size 200000
      --reset_dist_jitter 0.08
      --reset_tangential_jitter 0.12
      --reset_yaw_jitter 0.12
    )
    ;;
  stage1_track_continue_300k)
    EXP_ARGS=(
      --episode_steps 800
      --terminate_ball_dist 3.5
      --buffer_warm_size 4000
      --buffer_max_size 200000
      --reset_dist_jitter 0.08
      --reset_tangential_jitter 0.12
      --reset_yaw_jitter 0.12
      --ini_network_dir "$RESULT_ROOT/stage1_track/apprfunc/apprfunc_150000.pkl"
    )
    ;;
  stage1_track_continue_450k)
    EXP_ARGS=(
      --max_iteration 150000
      --episode_steps 800
      --terminate_ball_dist 3.5
      --buffer_warm_size 4000
      --buffer_max_size 200000
      --reset_dist_jitter 0.08
      --reset_tangential_jitter 0.12
      --reset_yaw_jitter 0.12
      --ini_network_dir "$RESULT_ROOT/stage1_track_continue_300k/apprfunc/apprfunc_150000.pkl"
    )
    ;;
  stage1_track_retrain_1500k)
    EXP_ARGS=(
      --max_iteration 1500000
      --episode_steps 800
      --terminate_ball_dist 3.5
      --buffer_warm_size 4000
      --buffer_max_size 200000
      --reset_dist_jitter 0.08
      --reset_tangential_jitter 0.12
      --reset_yaw_jitter 0.12
    )
    ;;
  stage1_track_vel_reward)
    EXP_ARGS=(
      --episode_steps 800
      --terminate_ball_dist 3.5
      --buffer_warm_size 4000
      --buffer_max_size 200000
      --reset_dist_jitter 0.08
      --reset_tangential_jitter 0.12
      --reset_yaw_jitter 0.12
      --vel_reward_weight 4.0
      --ref_along_vel_weight 0.6
      --lag_growth_penalty_weight 2.0
      --stall_penalty_weight 0.5
      --stall_speed_threshold 0.03
      --stall_error_threshold 0.10
    )
    ;;
  *)
    echo "Unknown experiment: $EXP_NAME" >&2
    exit 2
    ;;
esac

PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
"$PYTHON_BIN" example_train/dsact/dsact_mlp_swerve_mujoco_rpl_vecoffserial.py \
  "${COMMON_ARGS[@]}" \
  "${EXP_ARGS[@]}" \
  "$@"
