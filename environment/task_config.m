function cfg = task_config(overrides)
%TASK_CONFIG Shared requirements and template for team-supplied configurations.
% Use working_task_config for the complete engineering configuration.
cfg = struct();
cfg.task = 'obstacle';

% Fixed numerical settings copied from panda_rl_starter_code.m.
cfg.dt = 0.05;
cfg.maxSteps = 400;
cfg.maxIncrement = 0.01;
cfg.box = [0.30 0.65; -0.30 0.30; 0.15 0.60]; % Workspace bounds [x;y;z], metres.

% The starter gives a workspace box, not a separate target-sampling range.
% Using the whole box here is only a provisional fallback until Team 10 bounds
% are supplied. Keep it out of the official/starter-derived field list below.
cfg.targetXYZRanges = cfg.box;

% These are the active custom-URDF task fields. Do not copy the built-in
% Panda ready pose into cfg.qReady: its joint-4 value violates this URDF's
% joint-4 lower limit. The reference Panda values are retained separately.
cfg.startConfigRanges = NaN(7,2);
cfg.qReady = NaN(1,7); % Custom-URDF ready pose still requires a valid approved value.
cfg.eeName = 'link7';
cfg.taskFrame = 'link0';
cfg.gripperPositions = [-0.036 0.036];

% Task and evaluation requirements stated in the project description.
cfg.posTol = 0.02;       % metres
cfg.budgetSteps = 300000; % initial budget; confirm after calibration
cfg.numEvalCases = 30;

% Common initial network size from the starter code.
cfg.netSize = struct('architecture','fullyConnected','hiddenUnits',128, ...
    'numLayers',2,'activation','relu');

% These are the project's selected reproducibility seeds, not lab-prescribed
% constants. Keep them distinct and fixed across the project.
cfg.trainSeed = 42;
cfg.evalSeed = 123;
cfg.tuningSeed = 43; % existing DDPG validation seed; selected by the project

% Shared engineering controls for the graded penalty.
cfg.collisionMode = 'penalty';
cfg.collisionTolerance = 0.001; % m
cfg.collisionPenaltyScale = 0.05;

% Team 10 task geometry and reward parameters remain unfilled.
cfg.obstacleCenter = [NaN NaN NaN];
cfg.obstacleRadius = NaN;
cfg.reward = struct('progressScale', NaN, 'successBonus', NaN, ...
    'collisionPenalty', NaN, 'jointLimitPenalty', NaN, 'stepPenalty', NaN);

% Reference-only values from the supplied Project starter and Franka Panda
% description. These apply to loadrobot("frankaEmikaPanda"), not the active
% SolidWorks-exported custom URDF. Do not use them as cfg.qReady or custom
% joint limits without switching and validating the robot model.
cfg.pandaReference = struct( ...
    'modelSource','MATLAB loadrobot("frankaEmikaPanda")', ...
    'eeName','panda_hand', ...
    'qReady',[0 -0.785 0 -2.356 0 1.571 0.785], ...
    'gripperOpening',0.04, ...
    'armJointLower',[-2.8973 -1.7628 -2.8973 -3.0718 -2.8973 -0.0175 -2.8973], ...
    'armJointUpper',[ 2.8973  1.7628  2.8973 -0.0698  2.8973  3.7525  2.8973], ...
    'appliesToActiveCustomURDF',false);

cfg.provenance = struct( ...
    'starterFields', {{'task','dt','maxSteps','maxIncrement','box', ...
        'netSize'}}, ...
    'briefFields', {{'posTol','budgetSteps','numEvalCases'}}, ...
    'teamProvidedFields', {{'targetXYZRanges','startConfigRanges','qReady', ...
        'obstacleCenter','obstacleRadius','reward'}}, ...
    'provisionalFields', {{'targetXYZRanges'}}, ...
    'configurationLabel', 'fixed starter values recorded; Team 10 values still missing');

cfg.reachabilitySampleCount = 500;
cfg.reachabilityMaxAttempts = 10000;
if nargin > 0 && ~isempty(overrides)
    names = fieldnames(overrides);
    for k = 1:numel(names), cfg.(names{k}) = overrides.(names{k}); end
end
end
