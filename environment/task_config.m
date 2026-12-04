function cfg = task_config(overrides)
%TASK_CONFIG Fixed Progress 2 settings and explicitly missing Team 10 values.
cfg = struct();
cfg.task = 'obstacle';
cfg.dt = 0.05;
cfg.maxSteps = 400;
cfg.maxIncrement = 0.01;
cfg.box = [0.30 0.65; -0.30 0.30; 0.15 0.60];
cfg.targetXYZRanges = cfg.box;
cfg.startConfigRanges = NaN(7,2);
cfg.qReady = NaN(1,7); % Custom-robot ready pose must be supplied/approved.
cfg.posTol = 0.02;
cfg.budgetSteps = 300000;
cfg.numEvalCases = 30;
cfg.netSize = struct('architecture','fullyConnected','hiddenUnits',128, ...
    'numLayers',2,'activation','relu');
cfg.eeName = 'link7';
cfg.gripperPositions = [-0.036 0.036];
cfg.trainSeed = 42;
cfg.evalSeed = 123;
cfg.obstacleCenter = [NaN NaN NaN];
cfg.obstacleRadius = NaN;
cfg.reward = struct('progressScale', NaN, 'successBonus', NaN, ...
    'collisionPenalty', NaN, 'jointLimitPenalty', NaN, 'stepPenalty', NaN);
cfg.provenance = struct( ...
    'starterFields', {{'task','dt','maxSteps','maxIncrement','box', ...
        'targetXYZRanges','posTol','budgetSteps','numEvalCases','netSize'}}, ...
    'teamProvidedFields', {{'startConfigRanges','qReady','obstacleCenter', ...
        'obstacleRadius','reward'}}, ...
    'provisionalFields', {{}}, ...
    'configurationLabel', 'custom robot migration; Team 10 values missing');
cfg.reachabilitySampleCount = 500;
cfg.reachabilityMaxAttempts = 10000;
if nargin > 0 && ~isempty(overrides)
    names = fieldnames(overrides);
    for k = 1:numel(names), cfg.(names{k}) = overrides.(names{k}); end
end
end
