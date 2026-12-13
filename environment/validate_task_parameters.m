function validate_task_parameters(cfg)
%VALIDATE_TASK_PARAMETERS Check fixed starter settings and required Team 10 values.
if ~isfield(cfg, 'task') || ~strcmp(cfg.task, 'obstacle')
    error('Progress2:InvalidTask', 'This project environment is configured for task="obstacle".');
end
fixed = {'dt',0.05; 'maxSteps',400; 'maxIncrement',0.01; 'posTol',0.02; ...
    'budgetSteps',300000; 'numEvalCases',30};
% The standard task remains the default for saved Progress 2 configurations.
stage1 = isfield(cfg,'curriculumStage') && isequal(cfg.curriculumStage,1);
stage2 = isfield(cfg,'curriculumStage') && isequal(cfg.curriculumStage,2);
trainSeed = 42;
if stage1
    fixed{4,2} = 0.05;
    fixed{5,2} = 40000;
    if ~isfield(cfg,'obstacleEnabled') || ~isequal(cfg.obstacleEnabled,false)
        error('Progress3:Stage1Obstacle','Stage 1 requires obstacleEnabled=false.');
    end
elseif stage2
    fixed{4,2} = 0.05;
    % Stage 2 permits an experimental total allocation. All physical
    % parameters and the original Stage 1 and full-task budgets stay fixed.
    fixed(5,:) = [];
    validateattributes(cfg.budgetSteps,{'numeric'}, ...
        {'scalar','real','finite','integer','positive','<=',flintmax},mfilename,'budgetSteps');
    trainSeed = 44;
    longDistance = isfield(cfg,'stage2Variant') && strcmp(cfg.stage2Variant,'long-distance');
    if ~longDistance
        assert(isfield(cfg,'maxIncrement') && isa(cfg.maxIncrement,'double') && ...
            isscalar(cfg.maxIncrement) && ismember(cfg.maxIncrement,[0.01 0.02]), ...
            'Progress3:MaxJointIncrement','Stage 2 maxIncrement must be 0.01 or 0.02 rad.');
        fixed(3,:) = [];
    end
    if ~isfield(cfg,'obstacleEnabled') || ~isequal(cfg.obstacleEnabled,~longDistance) || ...
            ~isfield(cfg,'obstacleRadius') || ~isequal(cfg.obstacleRadius,0.05)
        error('Progress3:Stage2Obstacle', ...
            'Stage 2 requires the original obstacle geometry and the selected obstacle mode.');
    end
elseif isfield(cfg,'obstacleEnabled') && ~isequal(cfg.obstacleEnabled,true)
    error('Progress2:ObstacleRequired','The full task requires the obstacle.');
end
for k = 1:size(fixed,1)
    name = fixed{k,1}; expected = fixed{k,2};
    if ~isfield(cfg, name) || ~isnumeric(cfg.(name)) || ~isscalar(cfg.(name)) || cfg.(name) ~= expected
        error('Progress2:StarterSettingMismatch', 'cfg.%s must equal the official starter value %g.', name, expected);
    end
end
expectedBox = [0.30 0.65; -0.30 0.30; 0.15 0.60];
if ~isfield(cfg, 'box') || ~isnumeric(cfg.box) || ~isequal(size(cfg.box), [3 2]) || ...
        any(~isfinite(cfg.box), 'all') || any(abs(cfg.box - expectedBox) > 10*eps, 'all')
    error('Progress2:StarterSettingMismatch', 'cfg.box must match the official starter workspace box.');
end
if ~isfield(cfg,'netSize') || ~isfield(cfg.netSize,'architecture') || ...
        ~isfield(cfg.netSize,'hiddenUnits') || ~isfield(cfg.netSize,'numLayers') || ...
        ~isfield(cfg.netSize,'activation') || ...
        ~strcmp(cfg.netSize.architecture,'fullyConnected') || ...
        ~isscalar(cfg.netSize.hiddenUnits) || ~isscalar(cfg.netSize.numLayers) || ...
        cfg.netSize.hiddenUnits ~= 128 || cfg.netSize.numLayers ~= 2 || ...
        ~strcmp(cfg.netSize.activation,'relu')
    error('Progress2:StarterSettingMismatch', ...
        'Network must start with two fully connected 128-unit hidden layers and ReLU.');
end
if ~isfield(cfg, 'eeName') || ~strcmp(cfg.eeName, 'link7')
    error('Progress2:RobotSettingMismatch', 'cfg.eeName must identify the custom robot end-effector link7.');
end
if ~isfield(cfg, 'taskFrame') || ~strcmp(cfg.taskFrame, 'link0')
    error('Progress2:RobotSettingMismatch', 'The task frame must be link0.');
end
if ~isfield(cfg, 'gripperPositions') || ~isequal(cfg.gripperPositions, [-0.036 0.036])
    error('Progress2:RobotSettingMismatch', ...
        'Gripper positions must remain finger1=-0.036 m and finger2=+0.036 m.');
end
if ~isfield(cfg,'collisionMode') || ~strcmpi(string(cfg.collisionMode),'penalty')
    error('Progress2:CollisionMode','collisionMode must be "penalty" for graded collision handling.');
end
if ~isfield(cfg,'collisionTolerance') || ~isnumeric(cfg.collisionTolerance) || ...
        ~isscalar(cfg.collisionTolerance) || ~isfinite(cfg.collisionTolerance) || cfg.collisionTolerance<=0
    error('Progress2:CollisionTolerance','collisionTolerance must be a positive finite distance in metres.');
end
if ~isfield(cfg,'collisionPenaltyScale') || ~isnumeric(cfg.collisionPenaltyScale) || ...
        ~isscalar(cfg.collisionPenaltyScale) || ~isfinite(cfg.collisionPenaltyScale) || cfg.collisionPenaltyScale<=0
    error('Progress2:CollisionPenaltyScale','collisionPenaltyScale must be a positive finite dimensionless value.');
end
if ~isfield(cfg, 'trainSeed') || ~isequal(cfg.trainSeed,trainSeed) || ...
        ~isfield(cfg, 'tuningSeed') || ~isequal(cfg.tuningSeed,43) || ...
        ~isfield(cfg, 'evalSeed') || ~isequal(cfg.evalSeed,123)
    error('Progress2:SeedMismatch', 'Use trainSeed=%d, tuningSeed=43 and evalSeed=123.',trainSeed);
end
if ~isfield(cfg, 'reachabilitySampleCount') || ~isscalar(cfg.reachabilitySampleCount) || ...
        cfg.reachabilitySampleCount < 1 || cfg.reachabilitySampleCount ~= floor(cfg.reachabilitySampleCount) || ...
        ~isfield(cfg, 'reachabilityMaxAttempts') || ~isscalar(cfg.reachabilityMaxAttempts) || ...
        cfg.reachabilityMaxAttempts < cfg.reachabilitySampleCount || ...
        cfg.reachabilityMaxAttempts ~= floor(cfg.reachabilityMaxAttempts)
    error('Progress2:InvalidReachabilitySampling', 'Reachability sample counts must be positive integers.');
end
if any(cfg.box(:,1) >= cfg.box(:,2))
    error('Progress2:InvalidWorkspaceBox', 'Each workspace axis must have a strict [min max] interval.');
end
if ~isfield(cfg, 'targetXYZRanges') || ~isnumeric(cfg.targetXYZRanges) || ...
        ~isequal(size(cfg.targetXYZRanges), [3 2]) || any(~isfinite(cfg.targetXYZRanges), 'all') || ...
        any(cfg.targetXYZRanges(:,1) >= cfg.targetXYZRanges(:,2))
    error('Progress2:InvalidTargetRanges', ...
        'cfg.targetXYZRanges must be a finite 3-by-2 matrix of strict [min max] intervals.');
end
if any(cfg.targetXYZRanges(:,1) < cfg.box(:,1)) || any(cfg.targetXYZRanges(:,2) > cfg.box(:,2))
    error('Progress2:TargetRangeOutsideBox', ...
        'cfg.targetXYZRanges must remain inside the official starter workspace cfg.box.');
end

missing = strings(9,1);
missingCount = 0;
if ~isfield(cfg, 'startConfigRanges') || ~isnumeric(cfg.startConfigRanges) || ...
        ~isequal(size(cfg.startConfigRanges), [7 2]) || any(~isfinite(cfg.startConfigRanges), 'all')
    missingCount = missingCount + 1;
    missing(missingCount) = "cfg.startConfigRanges (7-by-2 arm-joint min/max ranges)";
elseif any(cfg.startConfigRanges(:,1) > cfg.startConfigRanges(:,2))
    error('Progress2:InvalidStartConfigRanges', ...
        'Each row of cfg.startConfigRanges must satisfy min <= max.');
end
if ~isfield(cfg, 'qReady') || ~isnumeric(cfg.qReady) || numel(cfg.qReady) ~= 7 || any(~isfinite(cfg.qReady), 'all')
    missingCount = missingCount + 1;
    missing(missingCount) = "cfg.qReady (7-joint custom-robot ready pose)";
end
if ~isfield(cfg, 'obstacleCenter') || ~isnumeric(cfg.obstacleCenter) || numel(cfg.obstacleCenter) ~= 3 || ...
        any(~isfinite(cfg.obstacleCenter), 'all')
    missingCount = missingCount + 1;
    missing(missingCount) = "cfg.obstacleCenter (one stationary XYZ position)";
end
if stage1 && (~isfield(cfg,'obstacleCenter') || ~isequal(cfg.obstacleCenter,[0 0 0]) || ...
        ~isfield(cfg,'obstacleRadius') || ~isequal(cfg.obstacleRadius,0))
    error('Progress3:Stage1ObstacleEncoding','Use zero XYZ and radius for the disabled obstacle.');
end
if ~isfield(cfg, 'obstacleRadius') || ~isnumeric(cfg.obstacleRadius) || ~isscalar(cfg.obstacleRadius) || ...
        ~isfinite(cfg.obstacleRadius) || (~stage1 && cfg.obstacleRadius <= 0)
    missingCount = missingCount + 1;
    missing(missingCount) = "cfg.obstacleRadius (positive metres)";
end
rewardNames = {'progressScale','successBonus','collisionPenalty','jointLimitPenalty','stepPenalty'};
for k = 1:numel(rewardNames)
    name = rewardNames{k};
    if ~isfield(cfg, 'reward') || ~isfield(cfg.reward, name) || ~isnumeric(cfg.reward.(name)) || ...
            ~isscalar(cfg.reward.(name)) || ~isfinite(cfg.reward.(name))
        missingCount = missingCount + 1;
        missing(missingCount) = "cfg.reward." + string(name);
    end
end
if missingCount > 0
    missing = missing(1:missingCount);
    error('Progress2:MissingTaskParameters', ...
        'Missing official/team configuration values: %s', strjoin(missing, ', '));
end
if cfg.reward.collisionPenalty <= 0
    error('Progress2:CollisionPenaltyMaximum', 'The collision penalty cap must be positive.');
end
end

