function cfg = prepare_task_config(robot, cfg)
%PREPARE_TASK_CONFIG Validate configuration against the imported custom robot.
% Supply defaults for configurations saved before the shared fields existed.
defaults = task_config();
fields = {'taskFrame','tuningSeed','collisionMode','collisionTolerance','collisionPenaltyScale'};
for k = 1:numel(fields)
    name = fields{k};
    if ~isfield(cfg,name), cfg.(name) = defaults.(name); end
end
validate_task_parameters(cfg);
% Expose the legacy alias in prepared configurations for existing consumers.
cfg.collisionPenaltyMax = cfg.reward.collisionPenalty;
cfg.obstacleCenter = reshape(cfg.obstacleCenter, 1, 3);
joints = robot_joint_info(robot);
cfg.armJointLimits = [joints.ArmLower(:), joints.ArmUpper(:)];
cfg.fingerJointLimits = [joints.FingerLower(:), joints.FingerUpper(:)];
task_frame_transform(robot);
cfg.qReady = reshape(cfg.qReady, 1, 7);
if ~any(strcmp(robot.BodyNames, cfg.eeName))
    error('Progress2:EndEffector', 'Configured end-effector frame %s is absent from the custom robot.', cfg.eeName);
end
if numel(cfg.qReady) ~= 7 || any(~isfinite(cfg.qReady))
    error('Progress2:InvalidReadyPose', 'cfg.qReady must contain seven finite arm angles.');
end
if any(cfg.qReady < joints.ArmLower) || any(cfg.qReady > joints.ArmUpper)
    error('Progress2:ReadyPoseLimits', 'cfg.qReady violates custom robot arm joint limits.');
end
if any(cfg.startConfigRanges(:,1) < joints.ArmLower') || ...
        any(cfg.startConfigRanges(:,2) > joints.ArmUpper')
    error('Progress2:StartRangeLimits', ...
        'cfg.startConfigRanges must lie within custom robot arm joint limits.');
end
if any(cfg.gripperPositions < joints.FingerLower) || any(cfg.gripperPositions > joints.FingerUpper)
    error('Progress2:GripperLimits', 'Configured closed gripper positions violate imported finger limits.');
end
if ~isfield(cfg, 'reachableTargetSamples') || isempty(cfg.reachableTargetSamples)
    if isfield(cfg,'obstacleEnabled') && ~cfg.obstacleEnabled
        error('Progress3:Stage1TargetRequired','Supply the fixed FK target for Stage 1.');
    end
    cfg.reachableTargetSamples = build_reachable_targets(robot, cfg, joints);
end
if ~isnumeric(cfg.reachableTargetSamples) || size(cfg.reachableTargetSamples,2) ~= 3 || ...
        isempty(cfg.reachableTargetSamples) || any(~isfinite(cfg.reachableTargetSamples), 'all') || ...
        any(cfg.reachableTargetSamples < cfg.targetXYZRanges(:,1)', 'all') || ...
        any(cfg.reachableTargetSamples > cfg.targetXYZRanges(:,2)', 'all')
    error('Progress2:InvalidReachableTargetSamples', ...
        'cfg.reachableTargetSamples must be finite XYZ rows inside cfg.targetXYZRanges.');
end
end

function targets = build_reachable_targets(robot, cfg, joints)
% Retain FK targets that satisfy both collision checks and the target bounds.
obstacle = collisionSphere(cfg.obstacleRadius);
obstacle.Pose(1:3,4) = cfg.obstacleCenter(:);
targets = zeros(cfg.reachabilitySampleCount, 3);
accepted = 0;
q = homeConfiguration(robot);
q(joints.FingerIndices) = cfg.gripperPositions;
for attempt = 1:cfg.reachabilityMaxAttempts
    q(joints.ArmIndices) = joints.ArmLower + rand(1,7) .* (joints.ArmUpper - joints.ArmLower);
    self = check_robot_self_collision(robot, q);
    if ~self.Valid || self.Collision, continue; end
    world = check_robot_obstacle_collision(robot, q, obstacle);
    if ~world.Valid || world.SelfCollision || world.Collision, continue; end
    T = getTransform(robot, q, cfg.eeName);
    point = world_to_task_points(robot, T(1:3,4)');
    if all(point >= cfg.targetXYZRanges(:,1)') && all(point <= cfg.targetXYZRanges(:,2)') && ...
            norm(point - cfg.obstacleCenter) > cfg.obstacleRadius
        accepted = accepted + 1;
        targets(accepted,:) = point;
        if accepted == cfg.reachabilitySampleCount, break; end
    end
end
if accepted == 0
    error('Progress2:NoReachableTargets', ...
        'No collision-free FK samples fell within the configured target ranges.');
end
targets = targets(1:accepted,:);
end
