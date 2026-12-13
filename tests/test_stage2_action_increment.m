function report = test_stage2_action_increment(checkpoint,gpuIndex,runSmoke)
%TEST_STAGE2_ACTION_INCREMENT Validate the original obstacle task at 0.02 rad.
% Pass true to also run a fresh-critic smoke test for exactly 256 transitions.
if nargin < 2, gpuIndex = 1; end
if nargin < 3, runSmoke = false; end
validateattributes(runSmoke,{'logical'},{'scalar'});
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
cpuRng = rng;
cpuCleanup = onCleanup(@() rng(cpuRng)); %#ok<NASGU>
gpuRng = parallel.gpu.rng;
gpuCleanup = onCleanup(@() parallel.gpu.rng(gpuRng)); %#ok<NASGU>

robot = load_progress2_robot();
baseline = stage2_config(robot);
cfg = stage2_config(robot,[],'original',0.02);
assert(baseline.maxIncrement == 0.01 && cfg.maxIncrement == 0.02);
assert(cfg.dt == 0.05 && cfg.maxSteps == 400 && cfg.trainSeed == 44);
expected = baseline;
expected.maxIncrement = 0.02;
assert(isequaln(cfg,expected),'The environment changed beyond the action limit.');
invalid = cfg;
invalid.maxIncrement = 0.015;
try
    validate_task_parameters(invalid);
    error('Progress3:ExpectedInvalidIncrement','Expected the unsupported action limit to be rejected.');
catch cause
    if ~strcmp(cause.identifier,'Progress3:MaxJointIncrement'), rethrow(cause); end
end

shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot), ...
    'TaskFrameTransform',task_frame_transform(robot));
[obs,logged] = reset_environment(shared);
verify_clipping(shared,logged);
route = verify_route(shared,logged);
verify_joint_limit(shared);
witness = verify_intermediate_collision(shared);
hardware = verify_initialization(checkpoint,baseline,shared,obs,gpuIndex);
report = struct('Passed',true,'Route',route,'IntermediateCollision',witness, ...
    'Hardware',hardware,'Smoke',[]);
if runSmoke, report.Smoke = verify_smoke(checkpoint,cfg,gpuIndex); end
end

function verify_clipping(shared,logged)
cfg = shared.Config;
requested = 0.2*[1 -1 1 -1 1 -1 1];
clipped = cfg.maxIncrement*sign(requested);
[~,~,~,stepped] = step_environment(requested,logged,shared);
assert(isequal(stepped.History.RequestedAction(end,:),requested));
assert(isequal(stepped.History.Action(end,:),clipped));
env = create_environment(shared.Robot,cfg);
assert_action_spec(getActionInfo(env),cfg.maxIncrement);
before = reset(env);
after = step(env,requested(:));
assert(max(abs(after(1:7)-before(1:7)-clipped(:))) < 1e-12, ...
    'The RL environment did not apply the configured action limit.');
end

function result = verify_route(shared,logged)
cfg = shared.Config;
joints = shared.JointInfo;
[actions,~,route] = find_collision_free_joint_route(shared.Robot,cfg.qReady, ...
    cfg.provisional.targetArmConfiguration,logged.Obstacle,cfg.provisional.routeSeed,2500,cfg.maxIncrement);
assert(route.Found && ~isempty(actions) && size(actions,1) <= cfg.maxSteps);
assert(all(abs(actions) <= cfg.maxIncrement + eps,'all'));
checked = 0;
for k = 1:size(actions,1)
    before = logged.Q;
    [~,~,done,logged] = step_environment(actions(k,:),logged,shared);
    h = logged.History;
    assert(h.GeometryValid(end) && ~h.SelfCollision(end) && ...
        ~h.ObstacleCollision(end) && ~h.JointLimitViolation(end));
    delta = logged.Q-before;
    segments = ceil(max(abs(delta))/0.001);
    for j = 1:segments-1
        q = before+(j/segments)*delta;
        assert(all(q(joints.ArmIndices) >= joints.ArmLower & q(joints.ArmIndices) <= joints.ArmUpper));
        contact = check_robot_obstacle_collision(shared.Robot,q,logged.Obstacle,shared.TaskFrameTransform);
        assert(contact.Valid && ~contact.SelfCollision && ~contact.Collision, ...
            'Route has an intermediate collision or invalid geometry at transition %d.',k);
        checked = checked+1;
    end
    if done, break; end
end
assert(logged.Status == "success" && logged.StepCount <= cfg.maxSteps);
result = struct('Steps',logged.StepCount,'FinalDistanceM',logged.PreviousDistance, ...
    'InteriorSamplesChecked',checked,'MaxSampleSpacingRad',0.001);
end

function verify_joint_limit(shared)
cfg = shared.Config;
joints = shared.JointInfo;
arm = cfg.qReady;
arm(1) = joints.ArmLower(1)+cfg.maxIncrement/2;
shared.Config.startConfigRanges = [arm(:) arm(:)];
[~,logged] = reset_environment(shared);
action = zeros(1,7);
action(1) = -cfg.maxIncrement;
[~,~,done,logged] = step_environment(action,logged,shared);
assert(done && logged.Status == "joint_limit" && logged.History.JointLimitViolation(end));
assert(logged.Q(joints.ArmIndices(1)) == joints.ArmLower(1));
end

function witness = verify_intermediate_collision(shared)
% Fixed fixture from a convex-geometry check of the unmodified URDF and sphere.
arm = [1.3669928680428 2.3625493250087 -0.1417411896086 -0.6188267446058 ...
    1.5938838552299 0.4408534423324 0.8356937660701];
action = [0.0145819566804 0.0102744984816 0.0174799037183 -0.0008838083066 ...
    -0.0014746369937 -0.0002559257858 0.01999998];
shared.Config.startConfigRanges = [arm(:) arm(:)];
[~,logged] = reset_environment(shared);
assert(isequal(logged.Q(shared.JointInfo.ArmIndices),arm));
[~,~,wideDone,endpoint] = step_environment(action,logged,shared);
assert(~wideDone && endpoint.History.GeometryValid(end) && ...
    ~endpoint.History.ObstacleCollision(end) && ~endpoint.History.SelfCollision(end));
shared.Config.maxIncrement = 0.01;
[~,~,halfDone,midpoint] = step_environment(action/2,logged,shared);
assert(halfDone && midpoint.Status == "severe_collision" && ...
    midpoint.History.ObstacleCollision(end) && ~midpoint.History.SelfCollision(end) && ...
    any(split(midpoint.History.CollidingBodyPairs(end),";") == "link6|obstacle"), ...
    'The half-step should detect the link6 contact missed by the full step.');
witness = struct('StartArm',arm,'Action',action,'FullStepStatus',endpoint.Status, ...
    'HalfStepStatus',midpoint.Status,'HalfStepCollisionPairs',midpoint.History.CollidingBodyPairs(end));
end

function hardware = verify_initialization(checkpoint,baseline,shared,obs,gpuIndex)
hardware = stage1_device('gpu',gpuIndex,false);
settings = struct('Stage1Steps',12414,'Environment','original','LearningRate','original', ...
    'CriticInitialization','fresh');
rng(44,'twister');
parallel.gpu.rng(44);
[control,baselineTransfer] = initialize_stage2_recovery(checkpoint,baseline,settings);
rng(44,'twister');
parallel.gpu.rng(44);
[agent,transfer] = initialize_stage2_recovery(checkpoint,shared.Config,settings);
assert(baselineTransfer.ActorWeightsPreserved && ~baselineTransfer.CriticWeightsPreserved && ...
    ~baselineTransfer.ActorOutputScaleChanged);
assert(transfer.ActorWeightsPreserved && ~transfer.CriticWeightsPreserved && transfer.ActorOutputScaleChanged);
assert(agent.ExperienceBuffer.Length == 0 && agent.AgentOptions.ResetExperienceBufferBeforeTraining);
assert(agent.AgentOptions.SampleTime == 0.05 && ...
    agent.AgentOptions.ExperienceBufferLength == control.AgentOptions.ExperienceBufferLength);
assert(isequaln(ddpg_exploration_settings(agent),ddpg_exploration_settings(control)));
assert(transfer.ActorLearnRate == baselineTransfer.ActorLearnRate && ...
    transfer.CriticLearnRate == baselineTransfer.CriticLearnRate);
actor = getActor(agent);
limit = shared.Config.maxIncrement;
critic = getCritic(agent);

assert_action_spec(actor.ActionInfo,limit);
assert_action_spec(critic.ActionInfo,limit);
assert(isequal(ddpg_parameters(actor),ddpg_parameters(getActor(control))));
assert(isequal(ddpg_parameters(getCritic(agent)),ddpg_parameters(getCritic(control))), ...
    'Critic initialization should match the fresh 0.01 rad arm at the same seed.');
model = getModel(actor);
controlModel = getModel(getActor(control));
assert(isequal({model.Layers.Name},{controlModel.Layers.Name}) && ...
    isequal(model.Connections,controlModel.Connections));
assert(abs(double(model.Layers(end).Scale)-limit) <= 1e-9);
action = ddpg_cpu_value(getAction(actor,{obs}));
controlAction = ddpg_cpu_value(getAction(getActor(control),{obs}));
assert(all(abs(action) <= limit+1e-9) && max(abs(action-2*controlAction)) <= 1e-8);
[evaluation,trace] = evaluate_stage2_policy(agent,shared);
assert(evaluation.ActionAtLimitFraction == mean(abs(trace.Action) >= 0.99*limit,'all'));
hardware = verify_ddpg_device(agent,obs,hardware);
end

function report = verify_smoke(checkpoint,cfg,gpuIndex)
report = run_ddpg_stage2_recovery(checkpoint,'Environment','original','CriticInitialization','fresh', ...
    'LearningRate','original','Seed',44,'MaxJointIncrement',cfg.maxIncrement,'Steps',256,'GPUIndex',gpuIndex);
assert(report.ActualSteps == 256 && report.ReloadVerified && report.MaxJointIncrement == cfg.maxIncrement);
assert(report.Transfer.ReplayLengthBeforeTraining == 0 && report.Transfer.ActorWeightsPreserved && ...
    ~report.Transfer.CriticWeightsPreserved && report.Transfer.ExplorationEnabledAtTrain);
assert(report.Hardware.ActorModelOutputOnGPU && report.Hardware.CriticModelOutputOnGPU);
saved = load(fullfile(report.OutputDirectory,'trained_agent.mat'),'agent','cfg','accounting');
assert(isequaln(saved.cfg,cfg) && saved.accounting.SegmentSteps == 256);
assert(saved.agent.ExperienceBuffer.Length == report.Transfer.ReplayLengthAfterTraining);
savedActor = getActor(saved.agent);
savedCritic = getCritic(saved.agent);

assert_action_spec(savedActor.ActionInfo,cfg.maxIncrement);
assert_action_spec(savedCritic.ActionInfo,cfg.maxIncrement);
model = getModel(getActor(saved.agent));
assert(abs(double(model.Layers(end).Scale)-cfg.maxIncrement) <= 1e-9);
stats = load(fullfile(report.OutputDirectory,'training_stats.mat'),'trainingRng','trainOptions');
assert(stats.trainingRng.CPU.Seed == 44 && stats.trainingRng.GPU.Seed == 44);
assert(strcmp(stats.trainOptions.Plots,'training-progress') && stats.trainOptions.MaxStepsPerEpisode == 400);
end

function assert_action_spec(spec,limit)
assert(isequal(spec.Dimension,[7 1]) && all(spec.LowerLimit == -limit) && all(spec.UpperLimit == limit));
end
