function report = test_joint_limit_termination(robot)
%TEST_JOINT_LIMIT_TERMINATION Drive a valid test start just beyond a limit.
% All selected starts are provisional test fixtures; starter qReady is untouched.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng));
rng(7001, 'twister');
baseCfg = task_config();
joints = robot_joint_info(robot);
testObstacle = struct('Center', [10 10 10], 'Radius', 0.05);
boxCorners = make_box_corners(baseCfg.targetXYZRanges);
found = false;

for jointIndex = 1:7
    for direction = [-1 1]
        limit = joints.ArmLower(jointIndex);
        if direction > 0, limit = joints.ArmUpper(jointIndex); end
        for attempt = 1:50
            qStart = joints.ArmLower + rand(1,7) .* (joints.ArmUpper-joints.ArmLower);
            qStart(jointIndex) = limit - direction*0.5*baseCfg.maxIncrement;
            qLimit = qStart;
            qLimit(jointIndex) = limit;
            q0 = make_full_configuration(robot, joints, qStart, baseCfg.gripperPositions);
            q1 = make_full_configuration(robot, joints, qLimit, baseCfg.gripperPositions);
            self0 = check_robot_self_collision(robot, q0);
            self1 = check_robot_self_collision(robot, q1);
            if ~self0.Valid || ~self1.Valid || self0.Collision || self1.Collision, continue; end
            obstacle = collisionSphere(testObstacle.Radius);
            obstacle.Pose(1:3,4) = testObstacle.Center(:);
            world0 = check_robot_obstacle_collision(robot, q0, obstacle);
            world1 = check_robot_obstacle_collision(robot, q1, obstacle);
            if ~world0.Valid || ~world1.Valid || world0.Collision || world1.Collision, continue; end

            T0 = getTransform(robot, q0, baseCfg.eeName);
            T1 = getTransform(robot, q1, baseCfg.eeName);
            points = world_to_task_points(robot, ...
                [T0(1:3,4)'; T1(1:3,4)']);
            target = farthest_box_corner(boxCorners, points);
            if min(vecnorm(points - target, 2, 2)) <= baseCfg.posTol
                continue;
            end
            [cfg, shared] = test_fixture_config(robot, qStart, target, testObstacle);
            [~, logged] = reset_environment(shared);
            action = zeros(1,7); action(jointIndex) = direction*cfg.maxIncrement;
            [~, reward, isDone, logged] = step_environment(action, logged, shared);
            if isDone && logged.Status == "joint_limit" && ...
                    logged.History.JointLimitViolation(end)
                found = true;
                break;
            end
        end
        if found, break; end
    end
    if found, break; end
end
if ~found
    error('Progress2:JointLimitFixtureNotFound', ...
        'No collision-free start near an arm limit was found for the joint-limit termination fixture.');
end
report = struct('Status', logged.Status, 'IsDone', isDone, 'Reward', reward, ...
    'JointIndex', jointIndex, 'Direction', direction, 'InitialArmConfiguration', qStart, ...
    'FinalArmConfiguration', logged.Q(joints.ArmIndices), ...
    'Target', logged.Target, 'ObstacleCenter', logged.ObstacleCenter, ...
    'ObstacleRadius', cfg.obstacleRadius, ...
    'EndEffectorPosition', logged.History.EE(end,:), 'History', logged.History, ...
    'ConfigurationLabel', cfg.provenance.configurationLabel);
project = setup_project();
logDirectory = fullfile(project.Results, 'logs');
if ~isfolder(logDirectory), mkdir(logDirectory); end
save(fullfile(logDirectory, 'joint_limit_test_fixture.mat'), 'report');
end

function q = make_full_configuration(robot, joints, armQ, fingerOpening)
q = homeConfiguration(robot);
q(joints.ArmIndices) = armQ;
q(joints.FingerIndices) = fingerOpening;
end

function corners = make_box_corners(box)
corners = zeros(8,3);
for mask = 0:7
    for axisIndex = 1:3
        bit = bitget(mask, axisIndex);
        corners(mask+1,axisIndex) = box(axisIndex,1+bit);
    end
end
end

function target = farthest_box_corner(corners, points)
minimumDistances = zeros(size(corners,1),1);
for k = 1:size(corners,1)
    minimumDistances(k) = min(vecnorm(points - corners(k,:), 2, 2));
end
[~, index] = max(minimumDistances);
target = corners(index,:);
end
