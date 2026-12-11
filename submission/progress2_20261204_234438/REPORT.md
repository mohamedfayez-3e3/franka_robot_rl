# Progress 2 — Environment Implemented and Validated

**Team:** 10 — Obstacle Avoidance  
**Robot:** Franka Panda custom URDF (7 arm joints + 2 gripper joints)  
**End-effector frame:** `link7`  
**MATLAB:** 9.14.0.2206163 (R2023a)  
**Robotics System Toolbox:** 4.2  
**Reinforcement Learning Toolbox:** 2.4  

## 1. Environment and validation

The environment uses `rlFunctionEnv` with reset and step callbacks carrying the episode state in `LoggedSignals`. The observation has 17 values and the action has 7 joint increments. The gripper is held fixed.

| Validation item | Result | Evidence detail |
|---|---|---|
| Reachable target and obstacle placement in link0 workspace | PASS | target [0.3132 -0.2893 0.5794] m; start-target 0.3551 m; sphere intersects segment at t=0.550 with 0.0350 m offset |
| Approved base transform, custom robot, link7 FK and rlFunctionEnv | PASS | 7 arm + 2 gripper joints; observation=17; action=7; model=C:\Projects\franka_robot_rl\robot\URDF\urdf\URDF.urdf |
| 20 independent valid resets | PASS | 20/20 valid; range +/- 0.010 rad |
| Action clipping and closed gripper | PASS | all 7 increments clipped to +/- 0.010 rad |
| Joint-limit termination | PASS | joint 1; status=joint_limit |
| Obstacle collision termination | PASS | step 3; pairs=link6/obstacle; severity=0.001 m; penalty=0.4877; terminated |
| Self collision termination | PASS | step 1; pairs=link5/link7; severity=0.001 m; penalty=0.4877; terminated |
| Graded penalty formula, limits, and pair mapping | PASS | minor 4.877; severe 91.79; max 100; pairs mapped |
| Two deterministic action sequences | PASS | route 131 steps, 0.3544 m to 0.0179 m, success; boundary sequence joint_limit |

**Overall validation:** 1 — all required checks passed.  
**Training started:** 1 (expected 0 for Progress 2).

## 2. Hand-constructed action sequences

The obstacle-avoiding sequence reached the target in 131 steps, reducing the end-effector position error from 0.3544 m to 0.0179 m (within the 0.02 m tolerance). The second sequence terminated on a joint-limit violation. The reward and termination plots are included in `validation_run/figures/`.

## 3. Random-policy baseline

| Metric | Result |
|---|---:|
| Evaluation cases | 30 |
| Success rate | 0.00% |
| Mean return | -5.4834 |
| Return standard deviation | 1.0014 |
| Mean episode length | 148.77 steps |
| Evaluation seed | 123 |
| Random-action policy seed | 271828 |

### Termination distribution

| Termination reason | Cases |
|---|---:|
| severe_collision | 24 |
| time_limit | 6 |

**Reported return:** -5.4834 ± 1.0014 (mean ± sample standard deviation).

## 4. Configuration provenance and limitations

The run used the custom URDF and the working configuration in `configuration/provisional_test_config.m`. The numerical values for the ready pose/start range, target sampling region, obstacle geometry, and reward coefficients are engineering working assumptions derived and validated against the imported custom robot; they have **not** been confirmed as official Team 10 values by the instructor. Fixed starter settings and their sources are documented in `configuration/progress2_configuration_values.md`. The baseline is therefore a reproducible provisional baseline, not a final instructor-approved benchmark.

The random policy achieved 0% success in this 30-case run. This is the required untrained baseline, not a claim of learned performance. Training was not part of Progress 2 and was not started.

## 5. Evidence contents

- `validation_run/`: complete output folder from `run_robot_environment_tests([],false,true)`, including logs, CSV tables, MAT reports, and the handcrafted-sequence plots.
- `random_policy_baseline/`: fixed 30-case evaluation set, per-case results, MAT reports, and random-policy plot.
- `robot/URDF/`: copy of the custom URDF package and referenced mesh assets used for the run.
- `configuration/`: configuration and provenance snapshots.
- `evidence_manifest.csv`: list of the collected package files.

## 6. Reproducibility

Validation results source: `base_frame_validation_20261204_225035`  
Random-policy report source: `provisional_random_policy_30_cases.mat`  
Package generated: 2026-12-04 23:44:38
