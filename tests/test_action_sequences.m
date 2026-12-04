function report = test_action_sequences(robot, varargin)
%TEST_ACTION_SEQUENCES Run explicit test-only success and constraint episodes.
% Sequence 1 reaches an FK target through bounded joint increments. Sequence 2
% is produced by test_joint_limit_termination. These are provisional test
% fixtures, not official Team 10 obstacle-task validation.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
[successCfg, successAction] = make_success_sequence(robot);
successShared = struct('Robot', robot, 'Config', successCfg, ...
    'JointInfo', robot_joint_info(robot));
[~, successLogged] = reset_environment(successShared);
for k = 1:size(successAction,1)
    [~, reward, isDone, successLogged] = step_environment( ...
        successAction(k,:), successLogged, successShared);
    if isDone, break; end
end
if ~isDone || successLogged.Status ~= "success"
    error('Progress2:SuccessSequenceFailed', ...
        'The hand-constructed test sequence did not terminate in target success.');
end
successCase = make_case('target_success', successLogged, reward, successCfg);

constraint = test_joint_limit_termination(robot);
constraintCase = struct('Name', 'joint_limit_constraint', ...
    'Status', constraint.Status, 'IsDone', constraint.IsDone, ...
    'History', constraint.History, 'Target', constraint.Target, ...
    'ObstacleCenter', constraint.ObstacleCenter, 'ObstacleRadius', constraint.ObstacleRadius, ...
    'ConfigurationLabel', constraint.ConfigurationLabel);
if ~constraintCase.IsDone || constraintCase.Status ~= "joint_limit"
    error('Progress2:ConstraintSequenceFailed', ...
        'The hand-constructed constraint sequence did not end at a joint limit.');
end

cases = {successCase; constraintCase};
project = setup_project();
figureDirectory = fullfile(project.Results, 'figures');
if ~isfolder(figureDirectory), mkdir(figureDirectory); end
cfgPlot = task_config();
fig = figure('Name', 'Hand-constructed Progress 2 test sequences');
tiledlayout(fig, 2, 4);
for k = 1:2
    data = cases{k}; history = data.History;
    nexttile;
    plot3(history.EE(:,1), history.EE(:,2), history.EE(:,3), '-o'); hold on;
    scatter3(data.Target(1), data.Target(2), data.Target(3), 70, 'g', 'filled');
    scatter3(data.ObstacleCenter(1), data.ObstacleCenter(2), ...
        data.ObstacleCenter(3), 60, 'r', 'filled');
    axis equal; grid on; xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
    title(sprintf('%s: %s', data.Name, data.Status), 'Interpreter', 'none');
    nexttile;
    plot(0:numel(history.Distance)-1, history.Distance, '-o'); hold on;
    yline(cfgPlot.posTol, '--', 'Position tolerance');
    xlabel('Step'); ylabel('Target distance (m)'); grid on;
    nexttile;
    stairs(1:numel(history.Reward), history.Reward, '-o');
    xlabel('Step'); ylabel('Reward'); grid on;
    nexttile;
    stairs(1:numel(history.IsDone), double(history.IsDone), '-o'); ylim([-0.1 1.1]);
    xlabel('Step'); ylabel('isDone'); grid on;
end
figurePath = fullfile(figureDirectory, 'action_sequences_test_fixtures.png');
exportgraphics(fig, figurePath, 'Resolution', 150);

report = struct('Cases', {cases}, 'Figure', figurePath, ...
    'ConfigurationLabel', successCfg.provenance.configurationLabel, ...
    'OfficialTaskValidationComplete', false);
logDirectory = fullfile(project.Results, 'logs');
if ~isfolder(logDirectory), mkdir(logDirectory); end
save(fullfile(logDirectory, 'action_sequences_test_fixtures.mat'), 'report');
end

function [cfg, actionSequence] = make_success_sequence(robot)
starterCfg = task_config();
joints = robot_joint_info(robot);
qStart = homeConfiguration(robot);
safeArmQ = find_test_collision_free_configuration(robot, 7063);
qStart(joints.ArmIndices) = safeArmQ;
qStart(joints.FingerIndices) = starterCfg.gripperPositions;
TStart = getTransform(robot, qStart, starterCfg.eeName);
startTaskPoint = world_to_task_points(robot,TStart(1:3,4)');
found = false;
obstacleFixture = struct('Center', [10 10 10], 'Radius', 0.05);

for jointIndex = 1:7
    for direction = [-1 1]
        for steps = 3:20
            qGoal = qStart;
            qGoal(joints.ArmIndices(jointIndex)) = ...
                qGoal(joints.ArmIndices(jointIndex)) + direction*steps*starterCfg.maxIncrement;
            armGoal = qGoal(joints.ArmIndices);
            if armGoal(jointIndex) < joints.ArmLower(jointIndex) || ...
                    armGoal(jointIndex) > joints.ArmUpper(jointIndex)
                continue;
            end
            self = check_robot_self_collision(robot, qGoal);
            if ~self.Valid || self.Collision, continue; end
            obstacle = collisionSphere(obstacleFixture.Radius);
            obstacle.Pose(1:3,4) = obstacleFixture.Center(:);
            world = check_robot_obstacle_collision(robot, qGoal, obstacle);
            if ~world.Valid || world.Collision, continue; end
            TGoal = getTransform(robot, qGoal, starterCfg.eeName);
            target = world_to_task_points(robot,TGoal(1:3,4)');
            if any(target < starterCfg.targetXYZRanges(:,1)') || ...
                    any(target > starterCfg.targetXYZRanges(:,2)') || ...
                norm(startTaskPoint - target) <= 1.5*starterCfg.posTol
                continue;
            end
            pathQ = qStart; pathSafe = true;
            for pathStep = 1:steps
                pathQ(joints.ArmIndices(jointIndex)) = ...
                    pathQ(joints.ArmIndices(jointIndex)) + direction*starterCfg.maxIncrement;
                pathSelf = check_robot_self_collision(robot, pathQ);
                pathWorld = check_robot_obstacle_collision(robot, pathQ, obstacle);
                if ~pathSelf.Valid || pathSelf.Collision || ~pathWorld.Valid || pathWorld.Collision
                    pathSafe = false;
                    break;
                end
            end
            if ~pathSafe, continue; end
            found = true;
            break;
        end
        if found, break; end
    end
    if found, break; end
end
if ~found
    error('Progress2:SuccessSequenceFixtureNotFound', ...
        'No safe FK goal at least 1.5 position tolerances from the test start was found in the starter box.');
end
[cfg, ~] = test_fixture_config(robot, safeArmQ, target, obstacleFixture);
actionSequence = zeros(steps,7);
actionSequence(:,jointIndex) = direction*cfg.maxIncrement;
end

function data = make_case(name, logged, lastReward, cfg)
history = logged.History;
if isempty(history.Reward) || history.Reward(end) ~= lastReward
    error('Progress2:HistoryRewardMismatch', 'The final returned reward is missing from LoggedSignals history.');
end
data = struct('Name', name, 'Status', logged.Status, ...
    'IsDone', history.IsDone(end), 'History', history, ...
    'Target', logged.Target, 'ObstacleCenter', logged.ObstacleCenter, ...
    'ObstacleRadius', cfg.obstacleRadius, ...
    'ConfigurationLabel', cfg.provenance.configurationLabel);
end
