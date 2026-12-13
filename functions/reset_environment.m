function [observation, logged] = reset_environment(shared)
%RESET_ENVIRONMENT Sample a valid arm start and one target for the episode.
robot = shared.Robot; cfg = shared.Config; joints = shared.JointInfo;
if isfield(shared,'TaskFrameTransform')
    taskFrame = shared.TaskFrameTransform;
else
    taskFrame = task_frame_transform(robot);
end
obstacleEnabled = ~isfield(cfg,'obstacleEnabled') || cfg.obstacleEnabled;
obstacle = [];
if obstacleEnabled
    obstacle = collisionSphere(cfg.obstacleRadius);
    obstacle.Pose(1:3,4) = cfg.obstacleCenter(:);
end

accepted = false;
lastSelfCollision = false; lastWorldCollision = false;
for attempt = 1:cfg.reachabilityMaxAttempts
    q = homeConfiguration(robot);
    q(joints.ArmIndices) = cfg.startConfigRanges(:,1)' + ...
        rand(1,7) .* (cfg.startConfigRanges(:,2) - cfg.startConfigRanges(:,1))';
    q(joints.FingerIndices) = cfg.gripperPositions;

    self = check_robot_self_collision(robot, q);
    if ~self.Valid
        error('Progress2:SelfCollisionCheckFailed', ...
            'Reset self-collision check failed: %s', self.Error);
    end
    lastSelfCollision = self.Collision;
    if self.Collision, continue; end

    if obstacleEnabled
        world = check_robot_obstacle_collision(robot, q, obstacle, taskFrame);
        if ~world.Valid
            error('Progress2:ObstacleCollisionCheckFailed', ...
                'Reset robot/world check failed: %s', world.Error);
        end
        lastWorldCollision = world.Collision;
        if world.SelfCollision || world.Collision, continue; end
    end
    accepted = true;
    break;
end
if ~accepted
    error('Progress2:NoValidResetConfiguration', ...
        ['Could not sample a valid, collision-free start inside cfg.startConfigRanges ' ...
         'after %d attempts (last self collision=%d, last world collision=%d).'], ...
        cfg.reachabilityMaxAttempts, lastSelfCollision, lastWorldCollision);
end

targets = cfg.reachableTargetSamples;
eligible = 1:size(targets,1);
if obstacleEnabled
    eligible = find(vecnorm(targets - cfg.obstacleCenter, 2, 2) > cfg.obstacleRadius);
end
if isempty(eligible)
    error('Progress2:ObstacleBlocksAllTargets', ...
        'The obstacle leaves no reachable target sample outside its radius.');
end
target = targets(eligible(randi(numel(eligible))),:);
T = getTransform(robot, q, cfg.eeName);
ee = world_to_task_points(robot, T(1:3,4)', taskFrame);
distance = norm(ee - target);
logged = struct('Robot', robot, 'Config', cfg, 'JointInfo', joints, ...
    'Q', q, 'InitialQ', q, 'Target', target, ...
    'ObstacleCenter', cfg.obstacleCenter, 'Obstacle', obstacle, ...
    'StepCount', 0, 'ElapsedTime', 0, 'PreviousDistance', distance, ...
    'ResetAttempts', attempt, 'ResetRejectedAttempts', attempt-1, ...
    'Status', "running", 'History', struct( ...
        'RequestedAction', zeros(0,7), 'Action', zeros(0,7), ...
        'EE', ee, 'Q', q, 'Distance', distance, ...
        'Reward', zeros(0,1), 'Status', strings(0,1), 'IsDone', false(0,1), ...
        'ElapsedTime', zeros(0,1), 'SelfCollision', false(0,1), ...
        'ObstacleCollision', false(0,1), 'JointLimitViolation', false(0,1), ...
        'GeometryValid', false(0,1), 'CollidingBodyPairs', strings(0,1), ...
        'CollisionSeverityEstimateM', zeros(0,1), 'CollisionPenalty', zeros(0,1), ...
        'CollisionDetectionValid', false(0,1)));
observation = construct_observation(q(joints.ArmIndices), ee, ...
    cfg.obstacleCenter, target, cfg.obstacleRadius);
end
