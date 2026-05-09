# GOPS-dev Project Rules

## Project Goal

- This repository is a local GOPS development workspace for reinforcement-learning-based optimal control.
- The main project focus is four-wheel steering / four-wheel drive path tracking under GOPS, especially the custom environments under `gops/env/env_FwFtracking/`.
- Treat saved result folders under `results/` as experiment provenance. When checking whether code matches a trained policy, start from the exact `save_folder` and its `config.json`, then inspect any saved snapshots.

## Four-Wheel RL Control Approach

- The current discrete branch control line is centered on `env_paThi_sim2`.
- `env_paThi_sim2` uses four wheels ordered as `FL`, `FR`, `RR`, `RL`, with active steering wheels indexed `[0, 2]` and passive wheels indexed `[1, 3]`.
- Its action is a 4-way discrete branch choice from `BRANCH_BITS = ((0, 0), (0, 1), (1, 0), (1, 1))`.
- Compare three behavior modes when evaluating: `nearest_angle`, `rule_preview`, and `rl`.
- The preview/rule layer estimates branch feasibility, future cost, steering margin, and predicted limit hits; the RL policy should learn when to choose better branches rather than collapse to one branch.
- Keep the control objective balanced: tracking quality, steering-limit safety, branch diversity, smooth steering/speed changes, and completion rate all matter.
- Do not treat a visually smooth trajectory as enough. Check wheel angles, active steering margins, branch selection, and failure reasons.

## Common Parameters

- Current primary training environment: `env_paThi_sim2`.
- Common training entry: `example_train/ppo/ppo_mlp_paThi_sim2.py`.
- Common evaluation entry: `example_run/run_4limi.py`.
- Current representative result folder: `results/PPO_paThi_sim2_gen_v1`.
- Representative checkpoint: `results/PPO_paThi_sim2_gen_v1/apprfunc/apprfunc_550_opt.pkl`.
- Representative evaluation output folder: `results/PPO_paThi_sim2_gen_v1/eval_apprfunc_550_opt_three_paths`.
- Common algorithm: `PPO`.
- Common seed: `12345`.
- Common time settings: `dt = 0.05`, `t_total = 45.0`, `episode_steps = 900` for current saved run/evaluation.
- Common motion limits: `v_wheel_max = 0.35`, `w_max = 1.5`, `v_max = 0.35`, `a_max = 0.35`.
- Common steering limits: `STEER_LIMIT = 170 deg`, `STEER_RATE_MAX = 120 deg/s`, `WHEEL_ACC_MAX = 1.0`.
- Common preview/safety parameters: `n_preview = 5`, `preview_cost_scale = 0.2`, `danger_margin_deg = 12.0`, evaluation near-limit threshold `10.0 deg`.
- Current `env_paThi_sim2` observation/action facts from saved config: `obsv_dim = 38`, `action_type = discret`, `action_num = 4`.
- Current PPO shape: value/policy hidden sizes `[256, 256, 256]`, activation `tanh`, learning rate `3e-4`, `gamma = 0.99`, `clip = 0.2`, entropy coefficient `0.01`.
- Current PPO batch relation must hold: `num_mini_batch * mini_batch_size == sample_batch_size`.

## Code Modification Principles

- Keep changes scoped to the user request. Do not refactor unrelated GOPS framework code just because it is nearby.
- Preserve experiment reproducibility. If behavior changes in an environment or training script, note which saved result folders may no longer match the working tree.
- Do not silently change training defaults, result paths, or checkpoint paths. State the expected impact on future training and existing saved runs.
- Already-running Python training jobs do not reload edited Python files. Code edits affect future launches unless a process is restarted.
- Prefer small, verifiable changes in the custom environment, run script, or training script over broad changes in shared GOPS internals.
- When changing reward or termination logic, inspect both the scalar reward and the diagnostic terms returned in `info`.
- When modifying plotting/evaluation scripts, preserve existing output files such as `summary.csv`, `summary.json`, `benchmark_table.csv`, `branch_diagnostics.csv`, and comparison plots unless the user asks otherwise.
- Do not modify `C:\Users\WangPu\.codex\config.toml` unless the user explicitly asks for a Codex configuration change.

## MuJoCo / GOPS Checks

- GOPS environments are created through `create_env(**args)` and initialized through `init_args(env, **args)` before algorithms are created.
- For training scripts, verify argument consistency before running long jobs, especially environment id, action dimensions, observation dimensions, batch sizes, save folder, and CUDA setting.
- For evaluation scripts, verify the checkpoint exists and that the paired `config.json` is loaded from the same result folder.
- For MuJoCo-related examples, confirm dependencies and environment availability before assuming a failure is caused by algorithm code.
- On Windows, prefer the known GOPS conda interpreter path `E:\StudyApp\Conda\envs\gops\python.exe` for VS Code/process tasks when activation hooks are unreliable.
- If terminal behavior is involved, verify shell family first. Do not force PowerShell when the user's expected prompt indicates a Git Bash-like workflow.

## File Reading Rules

- Do not read huge files all at once.
- Prefer `rg` / `rg --files` for search and file discovery.
- Prefer `Select-String` for targeted matches in PowerShell.
- Prefer `Get-Content -TotalCount`, `Select-Object -First`, and `Select-Object -Skip` for segmented reads.
- When inspecting result folders, start from `results/<save_folder>/config.json`, then inspect targeted files under the result folder instead of scanning all outputs.
- For snapshot comparisons, use targeted file paths and `git diff --no-index` where useful.

## Handoff Rules

- Maintain `.codex/HANDOFF.md` during long tasks.
- After each completed phase in a long task, update `.codex/HANDOFF.md` with current task state, changed files, commands run, test results, blockers, and next steps.
- Keep handoff content current enough that a resumed Codex session can continue without rereading large logs or rediscovering basic project context.

## Final Reporting Rules

- Reply to the user in clear, direct Chinese.
- Explain what was done and what finally happened, not every internal implementation detail.
- Before reporting completion, verify the work with available tools whenever feasible.
- If verification cannot be run, say exactly what could not be verified and why.
- Separate confirmed facts from assumptions.
- When the user asks about impact on training, explicitly say whether already-running jobs need restart or whether only future launches are affected.
