function report = display_progress2_demo(pauseSeconds)
%DISPLAY_PROGRESS2_DEMO Animate the Progress 2 obstacle-avoidance environment.
% This is a deterministic visualization demo, NOT RL training.
% It replays a collision-free joint-space route from the fixed provisional
% start pose to the central FK target while rendering the actual environment.
if nargin < 1 || isempty(pauseSeconds), pauseSeconds = 0.03; end
if ~isnumeric(pauseSeconds) || ~isscalar(pauseSeconds) || ...
        ~isfinite(pauseSeconds) || pauseSeconds < 0
    error('Progress2:InvalidDisplayPause','pauseSeconds must be a finite nonnegative scalar.');
end

project = setup_project();
addpath(fullfile(project.Root,'visualization'));
[robot,modelInfo] = load_progress2_robot();
cfg = provisional_test_config(robot);
joints = robot_joint_info(robot);

required = {'targetArmConfiguration','routeSeed','resetSeed'};
for k=1:numel(required)
    if ~isfield(cfg.provisional,required{k})
        error('Progress2:DisplayConfigMissing','Missing cfg.provisional.%s.',required{k});
    end
end

% Pin the display episode to the known start and central target so that the
% route produced below and the target rendered by the environment are equal.
qStart = cfg.qReady(:)';
qGoal = cfg.provisional.targetArmConfiguration(:)';
qGoalFull = homeConfiguration(robot);
qGoalFull(joints.ArmIndices) = qGoal;
qGoalFull(joints.FingerIndices) = cfg.gripperPositions;
TGoal = getTransform(robot,qGoalFull,cfg.eeName);
targetTask = world_to_task_points(robot,TGoal(1:3,4)');

demoCfg = cfg;
demoCfg.startConfigRanges = [qStart(:) qStart(:)];
demoCfg.reachableTargetSamples = targetTask;
if any(targetTask < demoCfg.targetXYZRanges(:,1)') || ...
        any(targetTask > demoCfg.targetXYZRanges(:,2)')
    error('Progress2:DisplayTargetOutsideRegion', ...
        'The central FK target is outside the configured target range.');
end
demoCfg = prepare_task_config(robot,demoCfg);

obstacle = collisionSphere(demoCfg.obstacleRadius);
obstacle.Pose(1:3,4) = demoCfg.obstacleCenter(:);
[actions,waypoints,routeInfo] = find_collision_free_joint_route( ...
    robot,qStart,qGoal,obstacle,demoCfg.provisional.routeSeed,2500);
if ~routeInfo.Found || isempty(actions)
    error('Progress2:DisplayRouteNotFound', ...
        'No collision-free demonstration route was found for the current custom URDF.');
end
if size(actions,1) > demoCfg.maxSteps
    error('Progress2:DisplayRouteTooLong', ...
        'The display route has %d steps; the environment limit is %d.', ...
        size(actions,1),demoCfg.maxSteps);
end

shared = struct('Robot',robot,'Config',demoCfg,'JointInfo',joints);
rng(demoCfg.provisional.resetSeed,'twister');
[~,logged] = reset_environment(shared);
if max(abs(logged.Q(joints.ArmIndices)-qStart)) > 1e-12 || ...
        norm(logged.Target-targetTask) > 1e-9
    error('Progress2:DisplayResetMismatch', ...
        'Display reset did not reproduce the fixed start and central target.');
end

viewer = view_robot_environment(demoCfg);
episodeReturn = 0;
initialDistance = logged.PreviousDistance;
viewer.UpdateLogged(logged,1,0,0);
pause(max(pauseSeconds,0.15));

for stepIndex=1:size(actions,1)
    [~,stepReward,isDone,logged] = step_environment(actions(stepIndex,:),logged,shared);
    episodeReturn = episodeReturn + stepReward;
    viewer.UpdateLogged(logged,1,stepReward,episodeReturn);
    if pauseSeconds>0, pause(pauseSeconds); else, drawnow; end
    if isDone, break; end
end

report = struct('RobotModel',modelInfo.ModelSource, ...
    'Episode',1,'Status',logged.Status,'IsDone',logged.Status~="running", ...
    'Steps',logged.StepCount,'InitialDistance',initialDistance, ...
    'FinalDistance',logged.History.Distance(end), ...
    'EpisodeReturn',episodeReturn,'SuccessTolerance',demoCfg.posTol, ...
    'RouteInfo',routeInfo,'Waypoints',waypoints,'History',logged.History, ...
    'Figure',viewer.Figure,'TrainingStarted',false, ...
    'ConfigurationLabel',demoCfg.provenance.configurationLabel);
fprintf('Progress 2 display finished: %s in %d steps; error %.4f m (tolerance %.4f m).\n', ...
    report.Status,report.Steps,report.FinalDistance,report.SuccessTolerance);
fprintf('This was a deterministic route replay; no RL agent was trained.\n');
end
