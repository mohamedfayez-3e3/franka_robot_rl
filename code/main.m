% MAIN Load and display the custom robot without starting RL training.
project = setup_project(); %#ok<NASGU>
cfg = task_config();
[robot, modelInfo] = load_progress2_robot();
joints = robot_joint_info(robot);
q = homeConfiguration(robot);
q(joints.FingerIndices) = cfg.gripperPositions;
show(robot, q, 'Visuals', 'on', 'Collisions', 'on');
axis equal; view(135, 25); title('Custom seven-axis robot');
disp(modelInfo);
disp(getTransform(robot, q, cfg.eeName));
try
    validate_task_parameters(cfg);
catch err
    if strcmp(err.identifier, 'Progress2:MissingTaskParameters')
        fprintf('%s\n', err.message);
    else
        rethrow(err);
    end
end