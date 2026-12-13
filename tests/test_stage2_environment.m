function report = test_stage2_environment(checkpoint,gpuIndex)
%TEST_STAGE2_ENVIRONMENT Exercise the Stage 2 task without training.
if nargin < 2, gpuIndex = 1; end
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'),fullfile(root,'tests'));
oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng)); %#ok<NASGU>
robot = load_progress2_robot();
cfg = stage2_config(robot);
base = working_task_config(robot);
assert(cfg.trainSeed == 44 && cfg.budgetSteps == 60000 && cfg.posTol == 0.05);
assert(cfg.maxSteps == 400 && cfg.maxIncrement == 0.01 && cfg.dt == 0.05);
assert(cfg.obstacleEnabled && cfg.obstacleRadius == 0.05 && ...
    isequal(cfg.obstacleCenter,base.obstacleCenter));
assert(isequal(cfg.reward,base.reward) && isequal(cfg.gripperPositions,base.gripperPositions));
joints = robot_joint_info(robot);
shared = struct('Robot',robot,'Config',cfg,'JointInfo',joints);
cached = shared;
cached.TaskFrameTransform = task_frame_transform(robot);

rng(cfg.trainSeed,'twister');
for k = 1:20
    [obs,logged] = reset_environment(shared);
    assert(isequal(size(obs),[17 1]) && all(isfinite(obs)));
    assert(isequal(logged.Q(joints.ArmIndices),base.qReady));
    assert(isequal(logged.Q(joints.FingerIndices),base.gripperPositions));
    assert(isequal(logged.Target,cfg.reachableTargetSamples) && logged.PreviousDistance > cfg.posTol);
    assert(isequal(obs(11:13)',base.obstacleCenter) && obs(17) == 0.05);
    self = check_robot_self_collision(robot,logged.Q);
    world = check_robot_obstacle_collision(robot,logged.Q,logged.Obstacle);
    assert(self.Valid && ~self.Collision && world.Valid && ~world.SelfCollision && ~world.Collision);
end

start = obs(8:10)';
segment = logged.Target-start;
projection = dot(cfg.obstacleCenter-start,segment)/dot(segment,segment);
offset = norm(cfg.obstacleCenter-(start+projection*segment));
assert(projection > 0 && projection < 1 && offset < cfg.obstacleRadius, ...
    'The sphere must intersect the direct Cartesian route to the fixed target.');

[uncachedObs,uncachedReward,uncachedDone,clipped] = step_environment(ones(1,7),logged,shared);
[cachedObs,cachedReward,cachedDone,cachedStep] = step_environment(ones(1,7),logged,cached);
assert(isequaln(uncachedObs,cachedObs) && uncachedReward == cachedReward && ...
    uncachedDone == cachedDone && isequaln(clipped.History,cachedStep.History));
assert(all(clipped.History.Action(end,:) == 0.01));
[routeActions,routeWaypoints,routeInfo] = find_collision_free_joint_route(robot, ...
    cfg.qReady,cfg.provisional.targetArmConfiguration,logged.Obstacle,cfg.provisional.routeSeed,2500);
assert(routeInfo.Found && ~isempty(routeActions) && size(routeActions,1) <= cfg.maxSteps);
for k = 1:size(routeActions,1)
    [~,~,done,logged] = step_environment(routeActions(k,:),logged,cached);
    assert(logged.History.GeometryValid(end) && ~logged.History.SelfCollision(end) && ...
        ~logged.History.ObstacleCollision(end) && ~logged.History.JointLimitViolation(end));
    assert(isequal(logged.Q(joints.FingerIndices),base.gripperPositions));
    if done, break; end
end
assert(done && logged.Status == "success" && logged.StepCount <= cfg.maxSteps);

folder = fullfile(root,'results','progress3','ddpg','stage_02', ...
    ['validation_' char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))]);
assert(~isfolder(folder),'Stage 2 validation directory already exists.');
mkdir(folder);
previousResults = getenv('PROGRESS2_RESULTS_ROOT');
resultsCleanup = onCleanup(@() setenv('PROGRESS2_RESULTS_ROOT',previousResults)); %#ok<NASGU>
setenv('PROGRESS2_RESULTS_ROOT',folder);
obstacleTest = test_obstacle_collision_termination(robot);
selfTest = test_self_collision_termination(robot);
limitTest = test_joint_limit_termination(robot);
assert(obstacleTest.IsDone && obstacleTest.ObstacleCollision);
assert(selfTest.IsDone && selfTest.Status == "severe_collision");
assert(limitTest.IsDone && limitTest.Status == "joint_limit");

env = create_environment(robot,cfg,[],2);
reset(env);
[~,~,doneBeforeBudget] = step(env,zeros(7,1));
[~,~,doneAtBudget] = step(env,zeros(7,1));
assert(~doneBeforeBudget && doneAtBudget,'The second transition should exhaust the step budget.');
try
    step(env,zeros(7,1));
    error('Progress3:ExpectedStepBudgetError','The environment accepted a third transition.');
catch cause
    assert(strcmp(cause.identifier,'Progress3:StepBudgetExceeded') || ...
        contains(cause.message,'The environment step budget is exhausted.'),cause.message);
end
obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);
assert(isequal(obsInfo.Dimension,[17 1]) && isequal(actInfo.Dimension,[7 1]));
assert(all(actInfo.LowerLimit == -0.01) && all(actInfo.UpperLimit == 0.01));
hardware = stage1_device('gpu',gpuIndex,false);
[agent,transfer] = load_stage2_agent(checkpoint,hardware.Resolved);
actor = getActor(agent);
critic = getCritic(agent);
hardware = verify_ddpg_device(agent,obs,hardware);
action = ddpg_cpu_value(getAction(actor,{obs}));
qValue = ddpg_cpu_value(getValue(critic,{obs},{action}));
assert(isequal(size(action),[7 1]) && all(isfinite(action)) && ...
    all(abs(action) <= 0.01+1e-9) && isscalar(qValue) && isfinite(qValue));
assert(agent.ExperienceBuffer.Length == 0 && transfer.ActorWeightsPreserved && ...
    transfer.CriticWeightsPreserved && agent.UseExplorationPolicy);
report = struct('Passed',true,'ResetCount',20,'RouteSteps',logged.StepCount, ...
    'FinalDistance',logged.PreviousDistance,'OutputDirectory',folder, ...
    'Hardware',hardware,'Transfer',transfer);
save(fullfile(folder,'validation_report.mat'),'report','cfg','routeInfo', ...
    'routeWaypoints','routeActions','logged');
end
