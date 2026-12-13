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

[~,~,~,clipped] = step_environment(ones(1,7),logged,shared);
assert(all(clipped.History.Action(end,:) == 0.01));
[routeActions,routeWaypoints,routeInfo] = find_collision_free_joint_route(robot, ...
    cfg.qReady,cfg.provisional.targetArmConfiguration,logged.Obstacle,cfg.provisional.routeSeed,2500);
assert(routeInfo.Found && ~isempty(routeActions) && size(routeActions,1) <= cfg.maxSteps);
for k = 1:size(routeActions,1)
    [~,~,done,logged] = step_environment(routeActions(k,:),logged,shared);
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

env = create_environment(robot,cfg);
obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);
assert(isequal(obsInfo.Dimension,[17 1]) && isequal(actInfo.Dimension,[7 1]));
assert(all(actInfo.LowerLimit == -0.01) && all(actInfo.UpperLimit == 0.01));
hardware = stage1_device('gpu',gpuIndex,false);
[agent,transfer] = load_stage2_agent(checkpoint,hardware.Resolved);
actor = getActor(agent);
critic = getCritic(agent);
hardware.ActorUseDevice = char(actor.UseDevice);
hardware.CriticUseDevice = char(critic.UseDevice);
action = numeric_value(getAction(actor,{obs}));
qValue = numeric_value(getValue(critic,{obs},{action}));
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

function value = numeric_value(value)
if iscell(value), value = value{1}; end
if isa(value,'dlarray'), value = extractdata(value); end
if isa(value,'gpuArray'), value = gather(value); end
value = double(value);
end
