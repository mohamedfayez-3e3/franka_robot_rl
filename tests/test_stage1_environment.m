function report = test_stage1_environment(device,gpuIndex)
%TEST_STAGE1_ENVIRONMENT Validate Stage 1 without training an agent.
if nargin < 1, device = 'cpu'; end
if nargin < 2, gpuIndex = 1; end
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng)); %#ok<NASGU>
robot = load_progress2_robot();
base = working_task_config(robot);
cfg = stage1_config(robot);
assert(~cfg.obstacleEnabled && cfg.posTol == 0.05 && cfg.budgetSteps == 40000);
assert(cfg.trainSeed == 42 && cfg.maxSteps == 400 && cfg.dt == 0.05);
assert(cfg.maxIncrement == 0.01 && isequal(cfg.reward,base.reward) && ...
    isequal(cfg.gripperPositions,base.gripperPositions));
assert(base.obstacleRadius > 0 && base.posTol == 0.02 && base.budgetSteps == 300000);
joints = robot_joint_info(robot);
shared = struct('Robot',robot,'Config',cfg,'JointInfo',joints);
full = shared;
full.Config = base;
[~,fullReset] = reset_environment(full);
assert(isa(fullReset.Obstacle,'collisionSphere'));

rng(cfg.trainSeed,'twister');
for k = 1:20
    [obs,logged] = reset_environment(shared);
    assert(isequal(size(obs),[17 1]) && all(isfinite(obs)));
    assert(isequal(logged.Q(joints.ArmIndices),cfg.qReady) && ...
        isequal(logged.Q(joints.FingerIndices),cfg.gripperPositions));
    assert(isequal(logged.Target,cfg.reachableTargetSamples) && ...
        logged.PreviousDistance > cfg.posTol && logged.PreviousDistance <= 0.12);
    assert(isempty(logged.Obstacle) && all(obs([11:13 17]) == 0));
    check = check_robot_self_collision(robot,logged.Q);
    assert(check.Valid && ~check.Collision);
end
[~,~,~,clipped] = step_environment(ones(1,7),logged,shared);
assert(all(clipped.History.Action(end,:) == 0.01));
assert(~clipped.History.ObstacleCollision(end));

% Replay the checked FK prefix with external test actions only.
increment = (cfg.stage1TargetArm-cfg.qReady)/cfg.stage1PathSteps;
for k = 1:cfg.stage1PathSteps
    [~,~,done,logged] = step_environment(increment,logged,shared);
    assert(~logged.History.SelfCollision(end) && ~logged.History.JointLimitViolation(end));
    if done, break; end
end
assert(done && logged.Status == "success");

[~,logged] = reset_environment(shared);
logged.Q(joints.ArmIndices(1)) = joints.ArmUpper(1);
[~,~,done,limited] = step_environment([0.01 zeros(1,6)],logged,shared);
assert(done && limited.History.JointLimitViolation(end));
[~,logged] = reset_environment(shared);
logged.Q(joints.ArmIndices) = [-1.3050820838 1.0238710776 2.3995996225 0.0174588419 ...
    2.7210001032 -1.6874816357 -2.2346783865];
[~,~,done,contact] = step_environment([0 0 0 0 0 -0.01 0],logged,shared);
assert(done && contact.History.SelfCollision(end) && ~contact.History.ObstacleCollision(end));

env = create_environment(robot,cfg,[],2);
obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);
assert(isequal(obsInfo.Dimension,[17 1]) && isequal(actInfo.Dimension,[7 1]));
assert(all(actInfo.LowerLimit == -0.01) && all(actInfo.UpperLimit == 0.01));
initialObs = reset(env);
[~,~,doneBefore] = step(env,zeros(7,1));
[~,~,doneAtBudget] = step(env,zeros(7,1));
assert(~doneBefore && doneAtBudget);
try
    step(env,zeros(7,1));
    error('Progress3:MissingBudgetGuard','A step after the budget was accepted.');
catch cause
    assert(strcmp(cause.identifier,'Progress3:StepBudgetExceeded') || ...
        contains(cause.message,'The environment step budget is exhausted.'));
end

hardware = stage1_device(device,gpuIndex,false);
agent = create_ddpg_agent(obsInfo,actInfo,cfg,struct('UseDevice',hardware.Resolved));
actor = getActor(agent);
critic = getCritic(agent);
assert(strcmpi(actor.UseDevice,hardware.Resolved) && strcmpi(critic.UseDevice,hardware.Resolved));
action = numeric_action(getAction(actor,{initialObs}));
qValue = numeric_action(getValue(critic,{initialObs},{action}));
assert(numel(action) == 7 && all(isfinite(action)) && isscalar(qValue) && isfinite(qValue));
file = [tempname '.mat'];
cleanupFile = onCleanup(@() delete(file)); %#ok<NASGU>
save(file,'agent');
snapshot = load(file,'agent');
loadedActor = getActor(snapshot.agent);
restoredAction = numeric_action(getAction(loadedActor,{initialObs}));
assert(all(abs(action-restoredAction) <= 1e-7));
report = struct('Passed',true,'ResetCount',20,'InitialDistance',norm(initialObs(8:10)-initialObs(14:16)), ...
    'ActorDevice',char(actor.UseDevice),'CriticDevice',char(critic.UseDevice), ...
    'Target',cfg.reachableTargetSamples,'CheckpointReloadVerified',true);
end

function value = numeric_action(value)
if iscell(value), value = value{1}; end
if isa(value,'dlarray'), value = extractdata(value); end
if isa(value,'gpuArray'), value = gather(value); end
value = double(value);
end
