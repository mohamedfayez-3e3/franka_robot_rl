function [caseSet, targetSamples, generation] = generate_provisional_evaluation_cases(robot, cfg, caseSeed, count)
%GENERATE_PROVISIONAL_EVALUATION_CASES Generate a reproducible fixed test set.
% By default this generates held-out cases. Callers can supply a distinct
% case seed and count for tuning without changing the environment config.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
if nargin < 2 || isempty(cfg), cfg = provisional_test_config(robot); end
if nargin < 3 || isempty(caseSeed), caseSeed = cfg.evalSeed; end
if nargin < 4 || isempty(count), count = cfg.provisional.evaluationCaseCount; end
joints = robot_joint_info(robot);
oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng));
rng(caseSeed,'twister');
obstacle = collisionSphere(cfg.obstacleRadius);
obstacle.Pose(1:3,4) = cfg.obstacleCenter(:);

targetSamples = zeros(0,3);
targetArms = zeros(0,7);
targetAttempts = 0;
maxAttempts = 20000;
goal = cfg.provisional.targetArmConfiguration;
while size(targetSamples,1) < count && targetAttempts < maxAttempts
    targetAttempts = targetAttempts+1;
    arm = goal + (2*rand(1,7)-1)*cfg.provisional.targetJointPerturbationRad;
    if any(arm < joints.ArmLower) || any(arm > joints.ArmUpper), continue; end
    q = homeConfiguration(robot);
    q(joints.ArmIndices) = arm;
    q(joints.FingerIndices) = cfg.gripperPositions;
    self = check_robot_self_collision(robot,q);
    world = check_robot_obstacle_collision(robot,q,obstacle);
    if ~self.Valid || self.Collision || ~world.Valid || world.Collision, continue; end
    T = getTransform(robot,q,cfg.eeName);
    point = world_to_task_points(robot, T(1:3,4)');
    % Keep held-out targets inside the same configured task target region
    % used by provisional_test_config. The previous generator checked only
    % the starter workspace and x<0.40, which could produce points outside
    % cfg.targetXYZRanges and fail prepare_task_config during evaluation.
    if any(point < cfg.box(:,1)') || any(point > cfg.box(:,2)') || ...
            any(point < cfg.targetXYZRanges(:,1)') || ...
            any(point > cfg.targetXYZRanges(:,2)') || ...
            point(1) >= cfg.provisional.targetMaxX || ...
            norm(point-cfg.obstacleCenter) <= cfg.obstacleRadius+cfg.provisional.targetMinimumSeparationM
        continue;
    end
    if ~isempty(targetSamples) && any(vecnorm(targetSamples-point,2,2) < cfg.provisional.targetMinimumSeparationM), continue; end
    targetSamples(end+1,:) = point; %#ok<AGROW>
    targetArms(end+1,:) = arm; %#ok<AGROW>
end
if size(targetSamples,1) ~= count
    error('Progress2:EvaluationTargetGenerationFailed', ...
        'Only %d of %d distinct collision-free far-side targets were generated in %d attempts.', ...
        size(targetSamples,1),count,targetAttempts);
end

caseSet = repmat(struct('CaseId',0,'Seed',caseSeed, ...
    'InitialArmConfiguration',zeros(1,7),'Target',zeros(1,3), ...
    'ObstacleCenter',cfg.obstacleCenter,'ObstacleRadius',cfg.obstacleRadius, ...
    'TargetArmConfiguration',zeros(1,7)),count,1);
startAttempts = 0; rejectedStarts = 0; maxStartAttempts = 5000;
acceptedStarts = zeros(0,7);
for k = 1:count
    accepted = false;
    while ~accepted && startAttempts < maxStartAttempts
        startAttempts = startAttempts+1;
        arm = cfg.startConfigRanges(:,1)' + ...
            rand(1,7).*(cfg.startConfigRanges(:,2)-cfg.startConfigRanges(:,1))';
        if any(arm < joints.ArmLower) || any(arm > joints.ArmUpper)
            rejectedStarts = rejectedStarts+1; continue;
        end
        q = homeConfiguration(robot);
        q(joints.ArmIndices) = arm;
        q(joints.FingerIndices) = cfg.gripperPositions;
        self = check_robot_self_collision(robot,q);
        world = check_robot_obstacle_collision(robot,q,obstacle);
        if ~self.Valid || self.Collision || ~world.Valid || world.Collision
            rejectedStarts = rejectedStarts+1; continue;
        end
        if ~isempty(acceptedStarts) && any(vecnorm(acceptedStarts-arm,2,2)<0.005)
            rejectedStarts = rejectedStarts+1; continue;
        end
        accepted = true;
        acceptedStarts(end+1,:) = arm; %#ok<AGROW>
        caseSet(k).CaseId = k;
        caseSet(k).InitialArmConfiguration = arm;
        caseSet(k).Target = targetSamples(k,:);
        caseSet(k).TargetArmConfiguration = targetArms(k,:);
    end
end
if size(acceptedStarts,1) ~= count
    error('Progress2:EvaluationStartGenerationFailed', ...
        'Only %d of %d distinct valid start states were generated.',size(acceptedStarts,1),count);
end
role = 'tuning';
if caseSeed == cfg.evalSeed, role = 'final held-out evaluation'; end
generation = struct('CaseCount',count,'CaseSeed',caseSeed,'EvalSeed',cfg.evalSeed, ...
    'SetRole',role, ...
    'TargetAttempts',targetAttempts,'StartAttempts',startAttempts, ...
    'RejectedStarts',rejectedStarts, ...
    'TargetRegion',cfg.targetXYZRanges, ...
    'CaseSetIsSeparateFromTraining',true);
end
