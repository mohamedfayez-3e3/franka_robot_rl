# Final pre-training audit — Progress 2 custom robot environment

**Audit date:** 2026-12-03  
**Scope:** Read-only review of saved validation evidence and active environment code. This report does not approve provisional settings. No training was run.

## Executive findings

Saved evidence supports the reported eight validation checks and provisional 30-case random-policy summary. Independent recomputation from the per-case CSV gives exactly 30 episodes, 0 successes, mean return `-7.3844`, sample standard deviation `17.8090`, and mean length `398.13` steps. The result MAT file agrees and records `NoTrainingStarted=true`.

The active environment is a seven-joint, kinematic obstacle task. It controls joint increments, uses `link7` as the task end-effector and fixes the gripper closed. Evidence includes 20 reset samples, positive and negative oversized action clipping, actual joint-limit/obstacle/self-collision terminations, and two scripted sequences replayed through the environment transition function.

Key qualification: the original professor starter has blank placeholders for `posTol`, `oriTolDeg`, `dwellSteps`, `budgetSteps`, and `numEvalCases`. The reviewed project files do not establish the official brief values. Current config values such as `posTol=0.02`, `budgetSteps=300000`, and `numEvalCases=30` must not be presented as instructor-approved until confirmed. `oriTolDeg` and `dwellSteps` are absent from the current success logic.

## Evidence reviewed

Paths are relative to `C:\Projects\progress2`.

| Evidence | Finding |
|---|---|
| `panda_rl_starter_code.m:17-44` | Task field blank at line 17; fixed settings at 18-21; brief-derived placeholders at 24-27; RNG instructions at 30-35; network size at 38-44. |
| `environment/task_config.m`; `environment/provisional_test_config.m` | Active config plus test-only starts, obstacle/target, reward and evaluation filters. Several task fields remain provisional or blank. |
| `environment/create_environment.m:5-21` | 17-element observation, 7-element bounded action, `rlFunctionEnv` callbacks. |
| `functions/construct_observation.m:1-8`; `functions/robot_joint_info.m:6-34` | Observation order and custom arm/gripper joint mapping/limits. |
| `functions/reset_environment.m:9-64`; `functions/step_environment.m:3-46` | Reset sampling, gripper enforcement, action update, collision/termination and `LoggedSignals` history. |
| `functions/calculate_reward.m:4-18` | Reward components and terminal status logic. |
| `functions/check_robot_self_collision.m:7-8`; `functions/check_robot_obstacle_collision.m:7-18` | Exhaustive self/world collision calls. |
| `tests/run_robot_environment_tests.m`; `tests/test_joint_limit_termination.m`; `tests/test_obstacle_collision_termination.m`; `tests/test_self_collision_termination.m` | Validation orchestration and actual termination fixtures. |
| `tests/generate_provisional_evaluation_cases.m:11 onward`; `tests/run_provisional_random_policy.m:33-60` | Separate evaluation-case and random-action seeds for the saved provisional baseline. |
| `tests/test_random_policy.m:18-41` | Separate case/action RNG state handling in the legacy official-run helper; it did not produce the saved provisional baseline. |
| `results/logs/robot_environment_validation.log`; `results/logs/robot_environment_validation.mat` | Validation run record; MAT report says all required checks passed and no training started. |
| `results/tables/robot_environment_test_summary.csv` | Eight validation outcomes. |
| `results/tables/provisional_reset_validation_20.csv`; `results/tables/action_clipping_evidence.csv` | Reset sample and clipping evidence. |
| `results/tables/provisional_evaluation_cases_30.csv`; `results/tables/provisional_random_policy_30_cases.csv` | Fixed case set and per-case baseline evidence. |
| `results/logs/handcrafted_action_sequences.mat`; `results/figures/handcrafted_action_sequences.png` | Saved two-sequence outcomes and plot. |
| `results/figures/provisional_random_policy_30_cases.png` | Baseline plot agrees with row data. |
| `results/logs/joint_limit_test_fixture.mat`; `results/logs/obstacle_collision_test_fixture.mat`; `results/logs/self_collision_test_fixture.mat` | Saved fixtures for termination paths. |

## Validation evidence findings

- **20 resets:** `provisional_reset_validation_20.csv` has 20 individual valid rows. Each succeeded on its first attempt and records arm/gripper values plus validity/collision checks.
- **Action clipping:** requested vector `[0.20, -0.30, 0.12, -0.50, 0.08, -0.07, 1.00]` contains positive and negative oversized entries. Applied increments are clipped at `+/-0.01 rad` with matching arm deltas.
- **Termination:** the saved joint-limit fixture reaches `joint_limit`; obstacle and self-collision fixtures each reach `collision` through the real step path.
- **Two sequences:** both replay through `step_environment`. One test-generated route succeeds at step 100, reducing distance from `0.4685 m` to `0.0188 m`; the other reaches joint-limit termination on its first action. These are scripted deterministic sequences, not learned behavior.
- **Baseline:** exactly 30 unique case IDs and 30 unique target positions. Independent metric recomputation matches the saved MAT report: 0/30 success, mean return `-7.3844`, sample SD `17.8090`, mean episode length `398.13`.
- **Reproducible streams:** cases use `evalSeed=123`; baseline actions use separate `policySeed=271828`. The fixed case set is supplied to each episode, so policy action draws do not generate evaluation cases. The legacy official helper also switches separate RNG states. No training or tuning occurred and these evaluation cases were not used for either. Future tuning must preserve that separation.
- **Plots:** both plots visually agree with row-level files: no random successes and mostly time-limit-length episodes; route sequence succeeds and second sequence reaches joint limit.
- **Discrepancy:** no arithmetic mismatch in the reported baseline. The discrepancy is parameter authority: README/current config language treats some settings as fixed although the professor starter leaves brief-derived values blank. Label this as a **provisional** baseline, not an official benchmark.

## Settings and their authority

The starter's fixed values `dt=0.05 s`, `maxSteps=400`, `maxIncrement=0.01 rad`, and workspace box (`panda_rl_starter_code.m:18-21`) match active `environment/task_config.m`. The configured task is `obstacle`, but the starter's task field is blank at line 17; confirm task name from the official brief.

| Value | Current state | Required confirmation |
|---|---|---|
| `posTol` | Configured `0.02 m` | Starter line 24 blank; verify brief. |
| `oriTolDeg` | Absent from active success logic | Confirm whether this task requires orientation tolerance; do not invent. |
| `dwellSteps` | Absent from active success logic | Confirm whether success must persist; do not invent. |
| `budgetSteps` | Configured `300000` | Starter line 27 blank; verify brief. |
| `numEvalCases` | Configured 30; current provisional files contain 30 | Verify official count; starter line 27 blank. |
| Seeds | Active `trainSeed=42`, `evalSeed=123` | Distinct and compliant with separation; exact values require project confirmation. |

## Environment formulation

### Observation: 17 values

`create_environment.m:5-9` declares an unbounded `17 x 1` observation. `construct_observation.m:1-8` builds:

| Indices | Meaning | Units |
|---|---|---|
| 1-7 | Arm joint1..joint7 positions | radians |
| 8-10 | `link7` end-effector X/Y/Z | meters, robot base frame |
| 11-13 | Obstacle center X/Y/Z | meters, robot base frame |
| 14-16 | Target X/Y/Z | meters, robot base frame |
| 17 | Obstacle radius | meters |

No joint velocities, end-effector orientation, previous action or remaining-time value is observed. The active custom path uses `link7`; `panda_hand` remains in the historical professor starter/reference, not the active custom environment path.

### Action, robot and gripper

`create_environment.m:8-9` declares a `7 x 1` action bounded by `[-maxIncrement,+maxIncrement]`. Component i requests a joint-i angular increment in radians per step. This is a kinematic position increment, not torque or velocity. With `dt=0.05 s`, the environment steps at 20 Hz; each increment is capped at `0.01 rad`. `step_environment.m:3-14` validates shape/finiteness, clips each component, updates the seven arm joints and enforces imported joint limits. `robot_joint_info.m:6-34` supplies mapping and limits.

The gripper joints are not actions and stay fixed at `finger1_joint=-0.036 m`, `finger2_joint=+0.036 m`, enforced at reset and transition.

### Reward, success and termination

`calculate_reward.m:4-18` computes:

`progressScale * (previousDistance - distance) - stepPenalty`

Collision and joint-limit termination subtract positive configured penalty magnitudes; success at `distance <= posTol` adds `successBonus`. Invalid geometry terminates without a separate configured invalid-geometry penalty. Otherwise the episode ends at `maxSteps` with `time_limit`. Signs are consistent: approach is rewarded, retreat and step/collision/limit costs reduce return, success increases return. Reward magnitudes in `provisional_test_config.m` are provisional.

`step_environment.m:17-33` updates the robot, checks collision, gets `link7` FK and distance, calculates reward/status. `isDone` is set for every non-running status. Success is immediate and position-only. Confirm terminal-condition priority for simultaneous events if relevant. Do not change self-collision exclusions: current exhaustive check uses `SkippedSelfCollisions='parent'`, not `'adjacent'`. Obstacle/world checking includes the robot geometry. The saved fixtures verify actual branch execution.

### Reset and `LoggedSignals`

`reset_environment.m:9-37` samples start configurations, fixes the gripper and rejects self/world collisions; it selects a reachable target outside the obstacle radius. Lines 50-64 initialize `LoggedSignals` with joint state, target, obstacle, step/time counts, previous distance, reset attempts, status and history. `step_environment.m:34-46` appends requested/applied actions, joint/end-effector state, distance, reward, status, done, collision, limit and validity fields. Twenty successful samples do not establish all-configuration coverage.

## Missing confirmations and pre-training gates

1. Get the official brief and source/page for task, `posTol`, `oriTolDeg`, `dwellSteps`, `budgetSteps`, `numEvalCases`, seeds and task-specific reward/obstacle/start/evaluation requirements.
2. Confirm whether orientation and dwell are required. If so, the active position-only success logic is a formulation gap to resolve before training.
3. Confirm official start/target ranges, obstacle geometry, reward magnitudes and evaluation construction; current baseline uses provisional settings.
4. Keep final evaluation cases isolated from training, tuning, exploration and checkpoint selection. Use training evidence or a separately approved validation set for iterative decisions.
5. Saved evidence verifies checks and baseline arithmetic; it does not establish task learnability or RL-agent performance.
