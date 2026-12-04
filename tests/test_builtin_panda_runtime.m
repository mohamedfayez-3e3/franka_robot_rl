function report = test_builtin_panda_runtime()
%TEST_BUILTIN_PANDA_RUNTIME Validate MATLAB's built-in Panda without Xacro/ROS.
project = setup_project();
logDirectory = fullfile(project.Results, 'logs');
figureDirectory = fullfile(project.Results, 'figures');
if ~isfolder(logDirectory), mkdir(logDirectory); end
if ~isfolder(figureDirectory), mkdir(figureDirectory); end
logPath = fullfile(logDirectory, 'panda_builtin_runtime.txt');
logId = fopen(logPath, 'w');
if logId < 0, error('Panda:LogOpen', 'Could not open %s.', logPath); end
logCleanup = onCleanup(@() fclose(logId));
fprintf(logId, 'MATLAB built-in Franka Panda runtime validation\n');
fprintf(logId, 'No generated URDF, Xacro, or ROS dependency.\n\n');

try
    [robot, modelInfo] = load_panda();
    cfg = task_config();
    modelTest = test_robot_model(robot, cfg, modelInfo);
    collisionTest = test_collision(robot, cfg);
    details = evalc('showdetails(robot)');
    fprintf('%s\n', details);
    fprintf(logId, 'Robot details:\n%s\n', details);

    qReady = modelTest.ReadyConfiguration;
    visualFigure = figure('Name', 'Built-in Franka Panda visuals', 'Visible', 'off');
    visualAxes = axes('Parent', visualFigure);
    show(robot, qReady, 'Visuals', 'on', 'Collisions', 'off', 'Parent', visualAxes);
    title('MATLAB built-in Franka Panda: visual geometry');
    axis equal; view(135, 20); grid on; drawnow;
    visualPath = fullfile(figureDirectory, 'panda_builtin_visual.png');
    exportgraphics(visualFigure, visualPath, 'Resolution', 150);
    close(visualFigure);

    collisionFigure = figure('Name', 'Built-in Franka Panda collisions', 'Visible', 'off');
    collisionAxes = axes('Parent', collisionFigure);
    show(robot, qReady, 'Visuals', 'off', 'Collisions', 'on', 'Parent', collisionAxes);
    title('MATLAB built-in Franka Panda: collision geometry');
    axis equal; view(135, 20); grid on; drawnow;
    collisionPath = fullfile(figureDirectory, 'panda_builtin_collision.png');
    exportgraphics(collisionFigure, collisionPath, 'Resolution', 150);
    close(collisionFigure);

    report = struct('ModelInfo', modelInfo, 'ModelTest', modelTest, ...
        'CollisionTest', collisionTest, 'VisualFigure', visualPath, ...
        'CollisionFigure', collisionPath, 'LogPath', logPath);
    fprintf(logId, 'RESULT: PASS\n');
    fprintf(logId, 'Model source: %s\n', modelInfo.ModelSource);
    fprintf(logId, 'Configuration size: %d (%d arm + %d finger joints)\n', ...
        modelInfo.ConfigurationSize, modelInfo.ArmDOF, modelInfo.HandDOF);
    fprintf(logId, 'Arm joints: %s\n', strjoin(cellstr(modelInfo.ArmJointNames), ', '));
    fprintf(logId, 'Finger joints: %s\n', strjoin(cellstr(modelInfo.FingerJointNames), ', '));
    fprintf(logId, 'End-effector transform at qReady:\n%s\n', ...
        mat2str(modelTest.HandTransform, 8));
    fprintf(logId, 'Visual geometry count: %d\nCollision geometry count: %d\n', ...
        modelInfo.VisualGeometryCount, modelInfo.CollisionGeometryCount);
    fprintf(logId, 'Self collision result at qReady: %d\n', ...
        collisionTest.SelfCollisionAtReady);
    fprintf(logId, 'Self NaN separation entries recorded: %d\n', ...
        collisionTest.SelfNaNSeparationCount);
    fprintf(logId, 'Distant world fixture collision: %d\n', ...
        collisionTest.DistantFixtureCollision);
    fprintf(logId, 'World NaN separation entries recorded: %d\n', ...
        collisionTest.WorldNaNSeparationCount);
    fprintf(logId, 'Visual figure: %s\nCollision figure: %s\n', ...
        visualPath, collisionPath);
    fprintf(logId, 'NaN separation values are not used to invalidate the model.\n');
    fprintf('Built-in Panda runtime checks passed. Log: %s\n', logPath);
catch testError
    fprintf(logId, 'RESULT: FAIL\nIdentifier: %s\nMessage: %s\n', ...
        testError.identifier, testError.message);
    for k = 1:numel(testError.stack)
        fprintf(logId, '  at %s (line %d)\n', testError.stack(k).name, testError.stack(k).line);
    end
    rethrow(testError);
end
end
