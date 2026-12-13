# Task 01 configuration audit · Team 10

The working environment configuration is `working_task_config(robot)`. It loads the current custom URDF by default, derives limits from the imported joints, and deterministically reconstructs the existing engineering settings. Its values remain pending team and instructor approval. Task 02 can begin as a source review of the actor and critic. A MATLAB rerun and review of the task parameters are pending before a training run.

## Scope and sources

The local branch `work` started clean at `ca0d3cc6a94cb6a1863f1a5f6d2c960ff2b49986`. A read of GitHub `refs/heads/main` reported `e5f76f0485bc0f03293e1e16c4cb007f8bb155b1`. This audit uses the local checkout. It covers the configuration, environment callbacks, observations, reward and contact diagnostics, custom URDF and loader, validation and baseline generators, DDPG configuration, and Live Scripts.

The standalone Project Description and Lab 1 were absent from the checkout and shared files. The starter was inspected directly. Brief values and position-only success are attributed to the page references recorded in the repository's provenance note and corroborated by the supplied assignment where applicable. Confirm against the original brief before treating those attributions as verified independently. The starter gives the built-in Panda frame and pose, while the active custom arm uses its own frames and joint limits. [Starter](../panda_rl_starter_code.m) · [Recorded sources](progress2_configuration_values.md) · [Frame analysis](coordinate_frame_compatibility.md)

Live Script review found that `code/progress2.mlx` documents a legacy workflow, `start.mlx` generates evaluation data and runs the random baseline, and `New folder/untitled.mlx` contains runnable DDPG commands. Use the batch commands below for Task 01.

## Working parameters

| Parameter | Value | Authority |
|---|---|---|
| Task | Team 10 obstacle avoidance | Project assignment |
| Arm and action | Seven revolute joints, `joint1` to `joint7`, seven angular increments | Custom URDF and environment |
| Observation | 17 elements in order: arm positions, link7 XYZ, obstacle XYZ, target XYZ, obstacle radius | Project implementation |
| Increment, sample time, episode cap | ±0.01 rad per joint, 0.05 s, 400 steps (20 s simulated) | Starter |
| Position success | Error ≤0.02 m with valid, collision-free geometry and no joint-limit violation | Brief as recorded and supplied assignment. Orientation and dwell are inapplicable according to the recorded brief interpretation |
| Frames | `link7` end effector, `link0` task frame, `world` URDF root | Active model and project frame convention |
| Arm joint limits, rad, in joint order | [-3.14, 3.14], [-1.49, 2.70], [-3.14, 3.14], [-2.10, 0.60], [-3.14, 3.14], [-2.40, 2.40], [-3.14, 3.14] | Custom URDF |
| Fixed gripper | [-0.036, +0.036] m. Imported limits [-0.036, 0] and [0, 0.036] m | Custom URDF and project convention |
| Workspace XYZ, m | [0.30, 0.65], [-0.30, 0.30], [0.15, 0.60] | Starter box applied in `link0` |
| Ready pose, rad | [1.15730302, 2.32168201, -0.18525602, -0.28530680, 1.61501767, 0.19445194, 0.69220000] | Engineering working value |
| Start ranges, rad | Per joint, ready ±0.01 rad clipped to imported limits. Exact rule in `cfg.startConfigRanges` | Engineering working value |
| Central target joint pose, rad | [1.93181576, 1.87588983, -0.09473852, -1.03460058, 1.74220120, 0.82444732, 0.69220000] | Engineering working value |
| Target bounds XYZ, m | Approximately [0.30074941, 0.32557835], [-0.29963158, -0.25726255], [0.55543333, 0.59848513] from the archived config. Runtime derives bounds from the samples with a 1 µm pad clipped to the workspace | Engineering working values |
| Reachable training targets | 30 seeded FK samples (`42017`), generated with ±0.04 rad perturbations around the central target pose, x < 0.40 m, at least 0.005 m apart and outside the sphere by >0.005 m. Joint limits and both collision checks apply | Engineering working values |
| Static sphere | Center approximately [0.46997809, -0.24814787, 0.56743950] m in `link0`, radius 0.05 m. Center derived from the same FK segment, at 55% projection and 0.035 m offset | Engineering working values |
| Reward | Progress 10, success 100, collision cap 100, joint limit 100, step cost 0.01 | Engineering working values |
| Collision | Mandatory termination for validly detected contact. Penalty band 0.001 m, dimensionless scale 0.05 | Task constraint and engineering penalty parameters |
| Initial budget | 300,000 environment steps, subject to calibration | Brief as recorded and supplied assignment |
| Initial hidden layers | Two fully connected 128-unit ReLU layers for the actor and critic | Starter |
| Training, tuning, final seeds | 42, 43, 123 respectively. Seed 43 is the existing DDPG validation choice | Project reproducibility choices |
| Final evaluation | 30 cases. Archived random policy seed 271828 | Brief as recorded for case count, project choice for baseline policy seed |

## Inconsistencies and resolutions

| Finding | Resolution |
|---|---|
| Shared `task_config` contains placeholders, while training and tests used the numerical values in a test-named function | `working_task_config` now builds the complete engineering configuration. The requirements template remains available to legacy checks and isolated fixtures. The old function delegates to the working entry point. |
| DDPG repeated the budget, seeds, and network metadata, and its nonprovisional fallback tried to prepare unfilled placeholders | DDPG reads shared defaults and requires an explicit environment configuration for the nonprovisional path. Current architecture and hyperparameters retain their existing values. |
| Collision severity could disable termination. Defaults and the penalty cap were repeated | Reward status now terminates on detected contact regardless of severity. The cap comes from `reward.collisionPenalty`. A legacy threshold has no effect. Existing termination labels remain readable by logs and viewers. |
| Fallback FK target generation checked self-collision only. Reset ignored the combined check's self-collision flag | Fallback generation checks both kinds of collision and excludes points inside the sphere. Reset rejects contact from either check. The working configuration continues to use its seeded target set. |
| DDPG tuning reused the `evalSeed` field with a substituted value | The generator now accepts a case seed and count explicitly. Training uses the tuning seed and rejects supplied cases marked with the final seed. Supplied case sets still require provenance review if seed metadata is missing. |
| Reset evidence omitted configured start and target bounds and per-case pass flags | The MATLAB runner writes a 20-row table with arm and target values, bounds checks, collision check validity and flags, observation validity, and overall pass. It also records sphere checks and reset errors. |
| The archived submission report says “Training started: 1” | The packager printed the Boolean `NoTrainingStarted` under the opposite label. Future packaging prints the correct label. The archived report and baseline remain preserved. |

## Reward and transition audit

For each transition, `r = 10 × (previousDistance − currentDistance) − 0.01 + successBonus − collisionPenalty − jointLimitPenalty`. The success bonus is 100 for a successful status, otherwise zero. The joint-limit cost is 100 when the joint limit determines the terminal status, otherwise zero. Invalid geometry has first priority and ends the episode. Joint-limit termination takes priority over the contact status, and the separately computed contact penalty still applies if geometry is valid. The isolated termination fixtures instead use progress 1, success 10, collision cap 10, joint limit 10, and step cost 0.01.

The collision penalty is zero without contact. For valid detected contact it is `clamp(100 × (1 − exp(−0.05 × severity / 0.001)), 0, 100)`. For tolerance `t = 0.001 m`, severity is `t × (number of distinct mapped contact pairs) + Σ(t − d)` over checked pairs with finite separation `0 ≤ d < t`. R2023a reports contact pairs as NaN separation entries. These contribute one tolerance band each. The result estimates contact and nearby clearance burden without measuring penetration. Checks cover the imported robot with MATLAB's parent-child exclusion and a sphere transformed from `link0` to `world`. Invalid checks or inconsistent contact mappings end the episode as `invalid_geometry`. [Penalty details](graded_collision_penalty.md)

The step callback clips the incoming action, checks the candidate against imported limits, fixes the finger coordinates, and checks collision and position. A valid collision-free step without success ends at step 400. The loop applies the supplied action directly. The deterministic test generates its route outside the environment callback. The collision checks evaluate sampled configurations at each step. They do not certify swept-volume clearance between samples.

## Validation and reproduction

The historical R2023a submission has nine passing checks, including 20/20 resets and a 131-step route ending at 0.0179 m. The preserved random baseline reports 30 cases and 0% success. These are archived results. The current Linux machine returns `matlab: command not found`; it cannot run the new 20-reset check, validate collision behavior, or produce fresh MATLAB evidence. The source audit, URDF and archived configuration comparisons, and Git whitespace check ran locally. [Archived summary](../submission/progress2_20261204_234438/validation_run/tables/robot_environment_test_summary.csv) · [Archived report](../submission/progress2_20261204_234438/REPORT.md)

In MATLAB R2023a with Robotics System Toolbox 4.2 and Reinforcement Learning Toolbox 2.4, run from the checkout root:

```matlab
addpath('code','environment','functions','tests','training');
out = fullfile(pwd,'results',['task01_' char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))]);
assert(~isfolder(out), 'Choose a fresh Task 01 output directory.');
report = run_robot_environment_tests(out,false,false);
disp(report.Checks);
assert(report.AllRequiredChecksPassed, 'Review the Task 01 validation evidence.');

ddpg = ddpg_config();
assert(isequaln(ddpg.EnvironmentConfig,report.Configuration));
assert(ddpg.TrainingSteps == 300000 && isequal(ddpg.Network.HiddenUnits,[128 128]));
assert(isequal([ddpg.TrainSeed ddpg.ValidationSeed ddpg.FinalEvalSeed],[42 43 123]));
save(fullfile(out,'logs','ddpg_configuration_check.mat'),'ddpg');
```

The runner writes `tables/provisional_reset_validation_20.csv`, `tables/robot_environment_test_summary.csv`, `logs/robot_environment_validation.log`, and MAT evidence under `results/task01_<timestamp>/`. The second argument excludes held-out data and the third disables plots. Keep the archived 30 final cases and baseline outside training, tuning, curriculum design, and model selection.

## Files

- Added `environment/working_task_config.m` and this audit.
- Updated `environment/task_config.m`, `environment/provisional_test_config.m`, `environment/prepare_task_config.m`, and `environment/validate_task_parameters.m`.
- Updated `functions/calculate_reward.m`, `functions/reset_environment.m`, `training/ddpg_config.m`, and `training/train_ddpg.m`.
- Updated `tests/run_robot_environment_tests.m`, `tests/test_fixture_config.m`, `tests/test_graded_collision_penalty.m`, and `tests/generate_provisional_evaluation_cases.m`.
- Updated `README.md`, `docs/graded_collision_penalty.md`, and `scripts/package_progress2_evidence.m`.
