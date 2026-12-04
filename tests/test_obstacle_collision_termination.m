function report = test_obstacle_collision_termination(robot)
%TEST_OBSTACLE_COLLISION_TERMINATION Verify obstacle contact terminates an episode.
% The sphere is a test-only fixed fixture, not the official Team 10 obstacle.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng));
rng(7027, 'twister');
baseCfg = task_config();
joints = robot_joint_info(robot);
safeArmQ = find_test_collision_free_configuration(robot, 7057);
qStart = make_full_configuration(robot, joints, safeArmQ, baseCfg.gripperPositions);
found = false;
maxSearchSteps = 120;

for jointIndex = 1:7
    for direction = [-1 1]
        q = qStart;
        pathActions = zeros(maxSearchSteps,7);
        pathEE = zeros(maxSearchSteps+1,3);
        T0 = getTransform(robot, q, baseCfg.eeName);
        pathEE(1,:) = world_to_task_points(robot,T0(1:3,4)');
        for stepIndex = 1:maxSearchSteps
            action = zeros(1,7); action(jointIndex) = direction*baseCfg.maxIncrement;
            proposed = q(joints.ArmIndices) + action;
            if any(proposed < joints.ArmLower) || any(proposed > joints.ArmUpper), break; end
            q(joints.ArmIndices) = proposed;
            self = check_robot_self_collision(robot, q);
            if ~self.Valid || self.Collision, break; end
            pathActions(stepIndex,:) = action;
            T = getTransform(robot, q, baseCfg.eeName);
            pathEE(stepIndex+1,:) = world_to_task_points(robot,T(1:3,4)');
            if stepIndex < 10 || mod(stepIndex,5) ~= 0, continue; end

            fixture = struct('Center', world_to_task_points(robot,T(1:3,4)'), 'Radius', 0.03);
            obstacle = collisionSphere(fixture.Radius);
            obstacle.Pose(1:3,4) = fixture.Center(:);
            clearAtStart = check_robot_obstacle_collision(robot, qStart, obstacle);
            collidesHere = check_robot_obstacle_collision(robot, q, obstacle);
            if ~clearAtStart.Valid || ~collidesHere.Valid || ...
                    clearAtStart.Collision || ~collidesHere.Collision
                continue;
            end
            target = farthest_box_corner(baseCfg.targetXYZRanges, pathEE(1:stepIndex+1,:));
            if min(vecnorm(pathEE(1:stepIndex+1,:) - target, 2, 2)) <= baseCfg.posTol
                continue;
            end
            [cfg, shared] = test_fixture_config(robot, ...
                qStart(joints.ArmIndices), target, fixture);
            [~, logged] = reset_environment(shared);
            collisionDetected = false;
            for replayStep = 1:stepIndex
                [~, reward, isDone, logged] = step_environment( ...
                    pathActions(replayStep,:), logged, shared);
                if logged.History.ObstacleCollision(end) && ~logged.History.SelfCollision(end)
                    collisionStep = replayStep;
                    collisionPairs = logged.History.CollidingBodyPairs(end);
                    severity = logged.History.CollisionSeverityEstimateM(end);
                    appliedPenalty = logged.History.CollisionPenalty(end);
                    collisionDetected = true;
                    if isDone && logged.Status == "severe_collision"
                        found = true;
                    end
                    break;
                end
                if isDone, break; end
            end
            if found, break; end
            if collisionDetected, continue; end
        end
        if found, break; end
    end
    if found, break; end
end

if ~found
    error('Progress2:ObstacleFixtureNotFound', ...
        ['No stationary test sphere producing obstacle-only severe_collision termination ' ...
         'was found within the bounded search. This is not official Team 10 validation.']);
end

report = struct('Status', logged.Status, 'IsDone', isDone, 'Reward', reward, ...
    'FixtureCenter', fixture.Center, 'FixtureRadius', fixture.Radius, ...
    'SelfCollision', false, 'ObstacleCollision', true, ...
    'Recovered', false, 'CollisionTerminated', true, ...
    'CollisionStep', collisionStep, 'CollisionPairs', collisionPairs, ...
    'SeverityEstimateM', severity, 'AppliedCollisionPenalty', appliedPenalty, ...
    'History', logged.History, 'ConfigurationLabel', cfg.provenance.configurationLabel, ...
    'FixtureLabel', 'test-only stationary sphere; not an official task obstacle');

project = setup_project();
logDirectory = fullfile(project.Results,'logs');
if ~isfolder(logDirectory), mkdir(logDirectory); end
save(fullfile(logDirectory,'obstacle_collision_test_fixture.mat'),'report');
end

function q = make_full_configuration(robot, joints, armQ, fingerOpening)
q = homeConfiguration(robot);
q(joints.ArmIndices) = armQ;
q(joints.FingerIndices) = fingerOpening;
end

function target = farthest_box_corner(box, points)
corners = zeros(8,3);
for mask = 0:7
    for axisIndex = 1:3
        corners(mask+1,axisIndex) = box(axisIndex,1+bitget(mask,axisIndex));
    end
end
distances = zeros(8,1);
for k = 1:8, distances(k) = min(vecnorm(points-corners(k,:),2,2)); end
[~, k] = max(distances);
target = corners(k,:);
end
