function cfg = prepare_task_config(robot, cfg)
%PREPARE_TASK_CONFIG Validate configuration against the imported custom robot.
% Collision controls are technical defaults selected by the user. The maximum
% defaults to the existing collisionPenalty coefficient, which now acts as a
% cap; the official task_config reward values remain untouched.
if ~isfield(cfg,'collisionMode'), cfg.collisionMode='penalty'; end
if ~isfield(cfg,'collisionTolerance'), cfg.collisionTolerance=0.001; end
if ~isfield(cfg,'collisionPenaltyScale'), cfg.collisionPenaltyScale=0.05; end
if ~isfield(cfg,'collisionTerminationSeverity'), cfg.collisionTerminationSeverity=cfg.collisionTolerance; end
if ~isfield(cfg,'collisionPenaltyMax')
    if isfield(cfg,'reward') && isfield(cfg.reward,'collisionPenalty')
        cfg.collisionPenaltyMax=cfg.reward.collisionPenalty;
    else
        cfg.collisionPenaltyMax=NaN;
    end
end
validate_task_parameters(cfg);
cfg.obstacleCenter = reshape(cfg.obstacleCenter, 1, 3);
joints = robot_joint_info(robot);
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
% FK targets are retained only inside the official starter workspace box.
targets = zeros(cfg.reachabilitySampleCount, 3);
accepted = 0;
q = homeConfiguration(robot);
q(joints.FingerIndices) = cfg.gripperPositions;
for attempt = 1:cfg.reachabilityMaxAttempts
    q(joints.ArmIndices) = joints.ArmLower + rand(1,7) .* (joints.ArmUpper - joints.ArmLower);
    self = check_robot_self_collision(robot, q);
    if ~self.Valid || self.Collision, continue; end
    T = getTransform(robot, q, cfg.eeName);
    point = world_to_task_points(robot, T(1:3,4)');
    if all(point >= cfg.targetXYZRanges(:,1)') && all(point <= cfg.targetXYZRanges(:,2)')
        accepted = accepted + 1;
        targets(accepted,:) = point;
        if accepted == cfg.reachabilitySampleCount, break; end
    end
end
if accepted == 0
    error('Progress2:NoReachableTargets', ...
        'No self-collision-free FK samples fell within the configured workspace box.');
end
targets = targets(1:accepted,:);
end
