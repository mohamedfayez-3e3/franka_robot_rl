# Progress 2 evidence package

This folder contains the Progress 2 report and a MATLAB utility that assembles the actual local result files.

## Create the evidence package on the MATLAB computer

The result files are generated locally and are intentionally not committed to Git. From the MATLAB Command Window, in the project root, run:

```matlab
addpath('scripts');
packageDir = package_progress2_evidence();
fprintf('Package: %s\n', packageDir);
```

The package script does **not** rerun tests and does **not** train an agent. It searches for the latest successful validation folder and the 30-case random-policy report, copies the supporting evidence, copies the active custom URDF package and mesh files, writes `REPORT.md`, and creates `evidence_manifest.csv`.

Before running the packager, make sure these have already been run successfully:

```matlab
report = run_robot_environment_tests([], false, true);

[robot, modelInfo] = load_progress2_robot();
cfg = provisional_test_config(robot);
[caseSet, targetSamples, generation] = ...
    generate_provisional_evaluation_cases(robot, cfg);
randomReport = run_provisional_random_policy(robot, cfg, caseSet);
```

The report values documented in this folder reflect the test output recorded during this work. The package script reads the saved MATLAB structs rather than hard-coding the summary values.

## Configuration-status note

The current robot model and environment were exercised successfully, but some Team 10 task-specific settings remain provisional. See `REPORT.md` and `../docs/progress2_configuration_values.md`. Do not describe those values as instructor-approved until they are confirmed.
