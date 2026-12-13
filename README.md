# Progress 2: Custom Robot Environment Validation

This is the MATLAB R2023a Progress 2 obstacle-avoidance project, migrated from the Panda runtime to `robot/URDF/urdf/URDF.urdf`. The intended toolboxes are Robotics System Toolbox 4.2 and Reinforcement Learning Toolbox 2.4. DDPG training code is prepared under `training/`. No training was run during the current setup-only verification. Any earlier smoke-run files are separate from the preserved environment-validation evidence.

Graded collision behavior and its severity estimate are described in
[`docs/graded_collision_penalty.md`](docs/graded_collision_penalty.md).

Project history and Panda reference assets remain in place. Pre-edit snapshots are preserved under `backup/`, including `backup/before_environment_validation_20261203/`.

## Robot and environment mapping

- Active loader: `code/load_progress2_robot.m`; active runtime loads the custom URDF.
- Controlled arm: revolute `joint1` through `joint7`, in that order.
- Gripper: prismatic `finger1_joint` and `finger2_joint`, fixed at `[-0.036, +0.036]` m.
- Task end-effector: `link7` throughout configuration, forward kinematics, observations, and tests.
- Action: seven arm increments; each is clipped to `+/-0.01` rad per step.
- Observation: 17 values: seven arm positions, link7 XYZ in the link0 task frame, obstacle XYZ and target XYZ in that same frame, and obstacle radius.
- Collision checks cover the whole imported robot. MATLAB's parent-child exclusions are retained with `SkippedSelfCollisions='parent'`; the broader adjacent-link exclusion is not used.
- The current implementation uses position-only success; orientation and dwell behavior are not implemented. Confirm applicability and values from the official brief before training.

## Coordinate-frame compatibility

The professor starter gives a reachable-workspace box while using MATLAB's Panda model, whose task measurements follow that model's robot-base convention. The pre-world-joint custom URDF likewise had `link0` as the tree root, and the saved pre-change audit identifies the XYZ observations as robot-base coordinates. The starter does not explicitly name the frame; this project preserves the existing robot-base convention as `link0` based on those sources. Team 10 should confirm it if a more explicit official brief exists. See `docs/coordinate_frame_compatibility.md` for the evidence, conversion, provisional fixtures, and validation run.

The approved URDF now roots the tree at `world` and attaches `link0` with the fixed `world_to_link0` transform. Environment targets, the workspace box, obstacle settings, end-effector observations and distances remain in `link0` task coordinates. The environment converts the obstacle pose into `world` for collision checks, and the viewers convert scene points and the workspace box for display. The official workspace boundaries and URDF transform are unchanged. See `docs/coordinate_frame_compatibility.md` for the evidence and validation run.

## Settings recorded in the project configuration (verify against the brief)

`environment/task_config.m` records the task name, fixed simulation settings, workspace, network-size requirement, position tolerance, training budget, case count, and seeds. The professor starter `panda_rl_starter_code.m` leaves the task and brief-derived fields `posTol`, `oriTolDeg`, `dwellSteps`, `budgetSteps`, and `numEvalCases` blank. Confirm those values against the official brief before treating them as approved. The current environment's success condition is position-only; it has no orientation or dwell requirement implemented.

The 17-value observation, seven arm-joint increment action, `link7` end-effector and fixed closed gripper remain as described above. Existing collision checks and environment code are preserved by the viewer/training observer.
## Provisional values that still need official approval

The complete engineering configuration is built by `environment/working_task_config.m`. See the Task 01 audit for parameter provenance and reproducible validation commands. `provisional_test_config.m` remains the compatibility entry point for older scripts. These settings are pending team and instructor approval. [Task 01 audit](docs/task01_configuration_audit.md)

- `qReady = [1.15730302, 2.32168201, -0.18525602, -0.28530680, 1.61501767, 0.19445194, 0.69220000]` rad; reset range is `qReady +/- 0.01 rad`, clipped to the URDF limits.
- Candidate target arm configuration: `[1.93181576, 1.87588983, -0.09473852, -1.03460058, 1.74220120, 0.82444732, 0.69220000]` rad; its actual `link7` FK target is task `[0.3100, -0.2800, 0.5800]` m and world `[0.3100, 0.5800, -0.0200]` m.
- Start-to-target distance is `0.3551 m`. The candidate radius-`0.05 m` sphere is computed at 55% of the actual FK segment with `0.035 m` perpendicular offset; its task center is approximately `[0.4700, -0.2481, 0.5674]` m.
- Reward magnitudes remain progress scale `10`, success bonus `100`, collision penalty `100`, joint-limit penalty `100`, and step penalty `0.01`. The formula is `10*(previousDistance-distance) - 0.01`, plus the success bonus or minus the relevant terminal penalty.

Team 10/instructor confirmation is still needed for the task frame, ready pose and start-state distribution, target region, obstacle geometry/location, reward coefficients, and any success tolerance/orientation/dwell requirements. The fixed starter settings above remain unchanged unless the official brief is revised. See `docs/coordinate_frame_compatibility.md` for the frame analysis and current numerical validation.
## Validation run (MATLAB R2023a)

Run from the project root:

    addpath('C:\Projects\progress2\code');
    addpath('C:\Projects\progress2\environment');
    addpath('C:\Projects\progress2\functions');
    addpath('C:\Projects\progress2\tests');
    report = run_robot_environment_tests();

The latest base-frame-compatible suite passed on 2026-12-03 with MATLAB R2023a, Robotics System Toolbox 4.2, and Reinforcement Learning Toolbox 2.4:

- Custom URDF import, seven controlled joints, two fixed gripper joints, `link7` FK, and `rlFunctionEnv` dimensions: observation 17, action 7.
- 20/20 reset samples valid, within the unchanged workspace and joint limits, and free of self/world collision.
- Oversized positive and negative actions clipped to `+/-0.01` rad on all seven axes; gripper stayed closed.
- Joint-limit, obstacle-collision, and self-collision termination each reproduced.
- The collision-free scripted route completed in 131 steps, reducing distance from `0.3551` m to `0.0183` m; the other deterministic sequence terminated at a joint limit.
- The random-policy baseline from the earlier configuration remains historical provisional evidence only. It was not rerun in this pass, and final held-out cases were not loaded.

The current evidence is `results/positioning_validation_20261203_204752/`. Coordinate values and the task/world round-trip are in `logs/positioning_frame_numeric_evidence.txt`; test records are under `logs/` and `tables/`; static viewer previews are under `figures/`. MATLAB exported the validation results and previews, then exited with Windows heap-corruption status `0xc0000374` during graphics shutdown. No training was started and no checkpoint was resumed. See `docs/coordinate_frame_compatibility.md` for the detailed diagnosis and evidence paths.
## Panda references and history

`code/load_panda.m`, `functions/panda_joint_info.m`, `functions/compare_panda_models.m`, the supplied Franka description, the professor starter, backups, and the legacy Panda runtime test remain as historical/reference assets. The active loader, environment, and current validation runner use the custom URDF and `robot_joint_info()`.

## DDPG training and playback

`training/ddpg_config.m` is the run configuration. `TrainingSteps` defaults to `300000` as recorded in the project configuration; confirm the final team calibration before a full run. It also controls visualization frequency, logging cadence, checkpoints, validation-set size, and DDPG options. `run_ddpg` uses the project's `working_task_config.m` by default because Team 10's ready pose, obstacle, reward and sampling values are not confirmed. These remain explicitly marked provisional; no official environment or URDF values are changed.

For the standalone viewer or playback in a fresh MATLAB R2023a session, set the project folder and add its runtime folders:

```matlab
cd('C:\Projects\progress2');
addpath('code','environment','functions','tests','training','visualization');
```

Open the standalone viewer:

```matlab
viewer = view_robot_environment();
```

For training, `run_ddpg` is a root-level launcher that adds the required folders itself. **Do not use the default provisional configuration for project training until Team 10 approves the task frame and provisional start/target/obstacle/reward settings.** Once the team has supplied a complete approved environment structure and a separate validation-case set, start a fresh 300,000-step run (no checkpoint resume) with:

```matlab
approvedEnvironmentConfig = ...; % Complete Team 10-approved environment structure
approvedValidationCases = ...;   % Separate validation cases; never final held-out cases

ddpgReport = run_ddpg(struct( ...
    'TrainingSteps',300000, ...
    'UseProvisionalEnvironment',false, ...
    'EnvironmentConfig',approvedEnvironmentConfig, ...
    'ValidationCaseSet',approvedValidationCases, ...
    'ResumeAgentFile',''));
```

The default `run_ddpg` command below still uses provisional test settings and starts training, so it must not be used as a substitute for the approved configuration. It opens MATLAB's training progress window and live robot viewer by default:

```matlab
ddpgReport = run_ddpg;
```

Playback the saved trained policy after training completes; exploration is disabled:

```matlab
playbackReport = play_trained_episode(ddpgReport.AgentFile);
```

Resume from the latest checkpoint, for another configured training budget:

```matlab
resumeReport = run_ddpg('ResumeAgentFile', ...
    'C:\Projects\progress2\results\ddpg\run_<timestamp>\agent_latest_checkpoint.mat', ...
    'TrainingSteps',300000);
```

For a safer stop, press **Ctrl+C** in MATLAB's Command Window. A checkpoint is saved every `CheckpointEveryEpisodes` completed episodes. If Ctrl+C interrupts between checkpoints, resume from the most recent periodic checkpoint; handled training errors also save the latest agent state. The training progress figure also offers its stop control; the same checkpoint behavior applies.

Each run creates a unique directory under `results/ddpg/` containing the agent, resumable checkpoints, config snapshot, `episode_log.csv`, per-step `reward_components.csv`, `training_session.log`, validation cases/results and training-result MAT files. Validation uses a separate seed (43 by default); the final held-out seed/case files (123) are not loaded by training. The training budget is treated as an upper bound: because R2023a checks its global-step stopping criterion at episode boundaries, the threshold is set one maximum episode shorter to prevent exceeding the configured cap.

### Pending team confirmations

- Approved custom-robot ready pose and start distribution.
- Approved obstacle position/size and target sampling.
- Approved reward magnitudes and any success/tolerance/dwell requirements.
- Final authority for the 300,000-step budget and evaluation protocol.
- Approved validation-set construction. The default seed-43 cases are provisional and separate from final evaluation.








