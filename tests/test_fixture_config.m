function [cfg, shared] = test_fixture_config(robot, startQ, targetSamples, obstacleFixture)
%TEST_FIXTURE_CONFIG Build explicitly provisional values for isolated tests.
% These values are test fixtures only and must never be presented as Team 10 settings.
if nargin < 2 || isempty(startQ)
    startQ = find_test_collision_free_configuration(robot, 7043);
end
if nargin < 3, targetSamples = []; end
if nargin < 4 || isempty(obstacleFixture)
    obstacleFixture = struct('Center', [10 10 10], 'Radius', 0.05);
end
cfg = task_config();
joints = robot_joint_info(robot);
startQ = double(startQ(:)');
if numel(startQ) ~= 7 || any(~isfinite(startQ))
    error('Progress2:TestFixtureStart', 'Test fixture startQ must contain seven finite arm values.');
end
if isempty(targetSamples)
    qInitial = homeConfiguration(robot);
    qInitial(joints.ArmIndices) = startQ;
    qInitial(joints.FingerIndices) = cfg.gripperPositions;
    T = getTransform(robot, qInitial, cfg.eeName);
    candidate = world_to_task_points(robot, T(1:3,4)');
    if all(candidate >= cfg.targetXYZRanges(:,1)') && ...
            all(candidate <= cfg.targetXYZRanges(:,2)')
        targetSamples = candidate;
    else
        targetSamples = mean(cfg.targetXYZRanges, 2)';
    end
end
cfg.startConfigRanges = [startQ(:) startQ(:)];
cfg.qReady = startQ;
cfg.obstacleCenter = reshape(obstacleFixture.Center, 1, 3);
cfg.obstacleRadius = obstacleFixture.Radius;
cfg.reward = struct('progressScale', 1, 'successBonus', 10, ...
    'collisionPenalty', 10, 'jointLimitPenalty', 10, 'stepPenalty', 0.01);
cfg.collisionMode='penalty';
cfg.collisionTolerance=0.001;
cfg.collisionPenaltyMax=cfg.reward.collisionPenalty;
cfg.collisionPenaltyScale=0.05;
% Progress 2 collision violations terminate after the graded penalty is applied.
cfg.collisionTerminationSeverity=cfg.collisionTolerance;
cfg.reachableTargetSamples = targetSamples;
cfg.provenance.provisionalFields = {'startConfigRanges','qReady','obstacleCenter', ...
    'obstacleRadius','reward','reachableTargetSamples'};
cfg.provenance.configurationLabel = ...
    'TEST ONLY: provisional fixture values; not official Team 10 configuration';
cfg = prepare_task_config(robot, cfg);
shared = struct('Robot', robot, 'Config', cfg, 'JointInfo', joints);
end
