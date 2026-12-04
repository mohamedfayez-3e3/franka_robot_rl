# Progress 2 configuration values and provenance

This note records the values that can be sourced from the supplied project starter,
the project description, and Lab 1. It deliberately separates built-in Panda
reference values from the active SolidWorks-exported custom URDF.

## Values recorded in `environment/task_config.m`

| Field | Value | Source / authority |
|---|---:|---|
| `task` | `obstacle` | Team 10 assignment / current project scope |
| `dt` | 0.05 s | `panda_rl_starter_code.m`, section A |
| `maxSteps` | 400 per episode | Starter, section A |
| `maxIncrement` | 0.01 rad per joint per step | Starter, section A |
| `box` | X [0.30, 0.65], Y [-0.30, 0.30], Z [0.15, 0.60] m | Starter, section A |
| `posTol` | 0.02 m | Project Description, Common Simulation Requirements, page 2 |
| `budgetSteps` | 300,000 initial steps per run | Project Description, page 2; explicitly subject to calibration |
| `numEvalCases` | 30 unseen cases | Project Description, Evaluation Protocol, page 3 |
| `netSize` | 2 fully connected layers, 128 units, ReLU | Starter, section B |
| `trainSeed` | 42 | Selected project seed; not a lab-prescribed value |
| `evalSeed` | 123 | Selected project seed; not a lab-prescribed value |

The starter leaves task-specific start ranges, obstacle position/radius, reward
coefficients, training/evaluation seeds, and several fields blank for the team to
supply or choose. The chosen seed values 42 and 123 remain project choices, not
values claimed to come from Lab 1.

## Built-in Franka Panda reference values

The supplied `Project.zip/panda_rl_starter_code.m`, section C, specifies:

- Robot loader: `loadrobot('frankaEmikaPanda','DataFormat','row')`
- End-effector frame: `panda_hand`
- Seven-joint ready pose:
  `[0, -0.785, 0, -2.356, 0, 1.571, 0.785]` rad
- Fixed gripper opening: 0.04 m

The `Lab_1.zip/Lab_1.mlx` output for section 3.3 contains a `pandaLimits`
table with these built-in Panda limits (radians for arm joints; metres for
prismatic finger joints):

| Joint | Lower | Upper |
|---|---:|---:|
| panda_joint1 | -2.8973 | 2.8973 |
| panda_joint2 | -1.7628 | 1.7628 |
| panda_joint3 | -2.8973 | 2.8973 |
| panda_joint4 | -3.0718 | -0.0698 |
| panda_joint5 | -2.8973 | 2.8973 |
| panda_joint6 | -0.0175 | 3.7525 |
| panda_joint7 | -2.8973 | 2.8973 |
| panda_finger_joint1 | 0 | 0.04 |
| panda_finger_joint2 | 0 | 0.04 |

These values are stored under `cfg.pandaReference` and are reference-only.

## Why the built-in ready pose was not copied into the active configuration

The active runtime in this repository imports `robot/URDF/urdf/URDF.urdf`
through `code/load_progress2_robot.m`; it is not the built-in
`loadrobot('frankaEmikaPanda')` model.

The active custom URDF has different arm joint limits:

| Joint | Custom URDF lower | Custom URDF upper |
|---|---:|---:|
| joint1 | -3.14 | 3.14 |
| joint2 | -1.49 | 2.70 |
| joint3 | -3.14 | 3.14 |
| joint4 | -2.10 | 0.60 |
| joint5 | -3.14 | 3.14 |
| joint6 | -2.40 | 2.40 |
| joint7 | -3.14 | 3.14 |

In particular, the starter Panda ready-pose value for joint 4 is -2.356 rad,
which is below the custom URDF lower limit -2.10 rad. It would fail the active
custom robot limit check. Therefore `cfg.qReady` remains unset pending a
custom-URDF-compatible Team 10 ready pose.

The custom gripper coordinates `[-0.036, +0.036]` are retained for the active
URDF. They are not the same coordinate convention/value as the built-in
Panda's 0.04 m opening.

## Values still not supplied by the inspected sources

The following remain unresolved and must not be replaced with guesses:

- `startConfigRanges`: seven joint-specific minimum/maximum start ranges.
- A Team 10-approved custom-URDF `qReady`.
- `targetXYZRanges`: task-specific target sampling region. The starter gives
  a workspace box but not a distinct Team 10 target sampling range. The current
  fallback to the full box is explicitly marked provisional.
- `obstacleCenter` and `obstacleRadius`: one stationary sphere between the
  start and target regions, with feasible clearance.
- Reward coefficients: `progressScale`, `successBonus`,
  `collisionPenalty`, `jointLimitPenalty`, `stepPenalty`.

The general description says the target is sampled from a small validated
reachable region in front of the robot using Team Configuration ranges
(Project Description, page 2); it does not specify numerical target limits,
obstacle coordinates/radius, or reward magnitudes.

## Task-specific success conditions

For Team 10 obstacle avoidance, the project description says orientation is
unrestricted (page 1). The common position tolerance is 2 cm (page 2). No
dwell/hold requirement is specified for this task. Therefore the orientation
tolerance and dwell settings from other task types are not applicable to this
task.

## Progress 2 safety status

The values above record sourced information; they do not by themselves make
the environment fully official. Keep test fixtures labelled provisional until
the missing Team 10 task geometry and reward settings are obtained or approved.
