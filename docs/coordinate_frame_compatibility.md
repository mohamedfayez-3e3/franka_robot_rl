# Coordinate frame and target/obstacle positioning audit

**Project:** `C:\Projects\progress2`  
**Verified:** 2026-12-03, MATLAB R2023a / Robotics System Toolbox 4.2  
**Scope:** Current custom-robot environment and visualization. All candidate poses remain provisional; this document does not establish Team 10 approval.

## Frame findings

The imported `rigidBodyTree` root is `world`. The URDF fixed joint `world_to_link0` remains exactly at translation `[0, 0, -0.3]` m and RPY `[-pi/2, 0, 0]`. MATLAB FK `getTransform(robot,q,'link7')` returns the `link7` pose in the tree base/world frame.

The environment task configuration, workspace box, obstacle center and target samples are in the custom robot's `link0` frame. The observed homogeneous transform is:

```text
T_world_link0 = [ 1   0   0    0  ]
                [ 0   0   1    0  ]
                [ 0  -1   0   -0.3]
                [ 0   0   0    1  ]
```

For points this gives `worldX = taskX`, `worldY = taskZ`, and `worldZ = -taskY - 0.3`. This is why changing task-frame Z does not raise an object in world Z. `world_to_task_points` and `task_to_world_points` are inverse conversions; the tested round-trip maximum error was `5.55e-17 m`. The loader adds no second base transform. Both viewers convert scene points from task to world once; the obstacle collision helper transforms the task-frame sphere to world once before calling `checkCollision`. The robot itself is already displayed in the imported world frame.

The starter workspace box does not explicitly name its frame. The selected `link0` task frame preserves the robot-base convention in the professor starter and the pre-world-joint custom URDF. It is an evidence-based continuity choice; Team 10 should confirm it against any more explicit official brief. No URDF transform, official workspace boundary, collision exclusion, or reward was changed.

## Cause of the low/misaligned target

The approved world transform was not the source of a double transformation. The former `environment/provisional_test_config.m` first computed target XYZ from FK for `targetArm`, then added `0.2 m` directly to `cfg.reachableTargetSamples(:,3)`. That separated the displayed/environment target from the actual FK endpoint by exactly `0.200 m`. Under the approved rotation, task Z maps to world Y rather than world vertical Z, so this edit did not raise the marker in world height. The previous obstacle was also manually positioned against the altered marker rather than derived from the actual start-to-target FK segment.

The artificial target offset has been removed. The new target sample is now the exact `link7` FK point for its target arm configuration. Both viewers also include the world-root origin and current robot body-frame origins when setting world-axis limits, so the displayed robot base is not excluded by limits derived only from the workspace box.

## Current provisional fixture

These values exist only in `environment/provisional_test_config.m` for deterministic environment tests; they are not official project parameters:

- Start arm (`joint1`–`joint7`): `[1.15730302, 2.32168201, -0.18525602, -0.28530680, 1.61501767, 0.19445194, 0.69220000]` rad.
- Reset range: each arm joint within `qReady +/- 0.01 rad`, clipped to its URDF limits.
- Target arm: `[1.93181576, 1.87588983, -0.09473852, -1.03460058, 1.74220120, 0.82444732, 0.69220000]` rad.
- Start `link7` position: task `[0.640000003, -0.195000007, 0.480000002]` m; world `[0.640000003, 0.480000002, -0.104999993]` m.
- Target `link7` FK: task `[0.309999998, -0.280000001, 0.580000003]` m; world `[0.309999998, 0.580000003, -0.019999999]` m. It lies inside the unchanged workspace box and is about `0.085 m` above the start EE in world Z, while being `0.100 m` farther in world Y.
- Start-target distance: `0.355140821 m`.
- Gripper remains closed at `finger1_joint=-0.036 m`, `finger2_joint=+0.036 m`.

The radius remains `0.05 m`. The center is computed from the actual FK segment: projection fraction `t=0.55`, center-to-line offset `0.035 m`, and a fixed perpendicular direction selected from a finite 24-direction scan. This yields task center `[0.469978085, -0.248147869, 0.567439498]` m and world center `[0.469978085, 0.567439498, -0.051852131]` m. The sphere intersects the straight start-target segment without intersecting the robot at either endpoint.

At the exact ready and target configurations, minimum obstacle surface clearance is `0.015575 m` and `0.017959 m`, respectively; both configurations pass self-collision and joint-limit checks. Across the 20 saved reset samples, all remained within the workspace and collision-free; sampled obstacle surface clearance ranged from `0.009779 m` to `0.023059 m`.

## Validation evidence

The current run is `results/positioning_validation_20261203_204752/`:

- `tables/robot_environment_test_summary.csv` and `logs/robot_environment_validation.log`: eight validation categories passed—URDF/joint mapping and `rlFunctionEnv` dimensions; reachable target/workspace and obstacle placement; 20 valid resets; action clipping; joint-limit termination; obstacle-collision termination; self-collision termination; and two hand-crafted sequences.
- `tables/provisional_reset_validation_20.csv`: 20/20 valid samples, workspace-valid, limit-valid, self-collision-free and obstacle-collision-free.
- `tables/action_clipping_evidence.csv`: positive and negative oversized increments clipped to `+/-0.01 rad` on all seven joints.
- `logs/positioning_frame_numeric_evidence.txt` and `.mat`: transform, start/target/obstacle coordinates in both frames, segment projection, clearances, collision checks and round-trip error.
- `logs/handcrafted_action_sequences.mat` and `figures/handcrafted_action_sequences.png`: the route succeeded in 131 steps, reducing distance from `0.3551 m` to `0.0183 m`; the boundary sequence terminated at a joint limit.
- `figures/environment_viewer_preview.png` and `figures/training_viewer_preview.png`: exported static previews of the custom robot and scene. No training episode was started.

The validation runner skipped the random-policy baseline and did not load the held-out evaluation cases. No DDPG training or checkpoint resume occurred. MATLAB produced the validation files and both preview images, then reported a Windows heap-corruption exit (`0xc0000374`) while shutting down after graphics export. This is an abnormal process exit to investigate separately; the saved validation log shows all eight checks passed before shutdown.

## Team 10 confirmations still required

Confirm the task-frame convention explicitly, plus the official start region/configuration distribution, target region and sampling, obstacle placement and size, reward coefficients, any orientation/dwell requirements, and the final evaluation/training protocol. The fixture above is a verified engineering test setup only. Keep the final held-out cases out of training and tuning.
