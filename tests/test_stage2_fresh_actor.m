function report = test_stage2_fresh_actor(checkpoint,gpuIndex,runSmoke)
%TEST_STAGE2_FRESH_ACTOR Check the actor comparison without training by default.
% Pass true for an independent 256-transition fresh actor/critic smoke run.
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
hardware = stage1_device('gpu',gpuIndex,false);
robot = load_progress2_robot();
cfg = stage2_config(robot);
assert(cfg.maxIncrement == 0.01 && cfg.dt == 0.05 && cfg.maxSteps == 400 && cfg.obstacleEnabled);
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot));
observation = reset_environment(shared);
settings = struct('Stage1Steps',12414,'Environment','original','LearningRate','original', ...
    'CriticInitialization','fresh');
seed_streams();
[control,controlTransfer] = initialize_stage2_recovery(checkpoint,cfg,settings);
assert(controlTransfer.ActorWeightsPreserved && ~controlTransfer.CriticWeightsPreserved);
settings.ActorInitialization = 'fresh';
seed_streams();
[fresh,transfer] = initialize_stage2_recovery(checkpoint,cfg,settings);
seed_streams();
repeat = initialize_stage2_recovery(checkpoint,cfg,settings);
assert(~transfer.ActorWeightsPreserved && ~transfer.CriticWeightsPreserved);
assert(strcmp(transfer.ActorInitialization,'fresh') && strcmp(transfer.OptimizerState,'new in both arms'));
assert(isequal(ddpg_parameters(getActor(fresh)),ddpg_parameters(getActor(repeat))), ...
    'Fresh actor initialization is not reproducible at seed 44.');
assert(isequal(ddpg_parameters(getCritic(fresh)),ddpg_parameters(getCritic(repeat))));
assert(isequal(ddpg_parameters(getCritic(fresh)),ddpg_parameters(getCritic(control))), ...
    'The matched arms must receive identical fresh critic weights.');
assert(~isequal(ddpg_parameters(getActor(fresh)),ddpg_parameters(getActor(control))));
assert(isequaln(ddpg_exploration_settings(fresh),ddpg_exploration_settings(control)));
assert(transfer.ActorLearnRate == controlTransfer.ActorLearnRate && ...
    transfer.CriticLearnRate == controlTransfer.CriticLearnRate);
assert(fresh.AgentOptions.ExperienceBufferLength == control.AgentOptions.ExperienceBufferLength && ...
    fresh.AgentOptions.MiniBatchSize == control.AgentOptions.MiniBatchSize && ...
    fresh.AgentOptions.SampleTime == 0.05);
assert(fresh.ExperienceBuffer.Length == 0 && fresh.AgentOptions.ResetExperienceBufferBeforeTraining);
a = getModel(getActor(fresh));
b = getModel(getActor(control));
assert(isequal({a.Layers.Name},{b.Layers.Name}) && isequal(a.Connections,b.Connections));
assert(all(cellfun(@(x,y)isequal(size(x),size(y)), ...
    ddpg_parameters(getActor(fresh)),ddpg_parameters(getActor(control)))));
action = ddpg_cpu_value(getAction(getActor(fresh),{observation}));
spec = getActionInfo(fresh);
assert(all(spec.LowerLimit == -0.01) && all(spec.UpperLimit == 0.01));
assert(all(isfinite(action)) && all(abs(action) <= cfg.maxIncrement+1e-9));
hardware = verify_ddpg_device(fresh,observation,hardware);
[evaluation,trace] = evaluate_stage2_policy(fresh,shared);
assert(evaluation.MinimumDistanceM == min(trace.Distance));
assert(all(abs(trace.GreedyAction) <= cfg.maxIncrement+1e-9,'all'));
assert(fresh.ExperienceBuffer.Length == 0,'Deterministic evaluation inserted training experience.');

file = [tempname '.mat'];
fileCleanup = onCleanup(@() delete(file)); %#ok<NASGU>
agent = fresh;
save(file,'agent','cfg','transfer','-v7.3');
restored = load(file,'agent','cfg','transfer');
assert(isequaln(restored.cfg,cfg) && strcmp(restored.transfer.ActorInitialization,'fresh'));
assert(isequal(ddpg_parameters(getActor(restored.agent)),ddpg_parameters(getActor(fresh))));
assert(isequal(ddpg_parameters(getCritic(restored.agent)),ddpg_parameters(getCritic(fresh))));
assert(restored.agent.ExperienceBuffer.Length == 0);
report = struct('Passed',true,'Hardware',hardware,'InitialDeterministic',evaluation,'Smoke',[]);
if runSmoke, report.Smoke = verify_smoke(checkpoint,gpuIndex); end
end

function seed_streams()
rng(44,'twister');
parallel.gpu.rng(44);
end

function report = verify_smoke(checkpoint,gpuIndex)
cpuRng = rng;
gpuRng = parallel.gpu.rng;
report = run_ddpg_stage2_recovery(checkpoint,'ActorInitialization','fresh', ...
    'CriticInitialization','fresh','Environment','original','MaxJointIncrement',0.01, ...
    'LearningRate','original','Seed',44,'Steps',256,'GPUIndex',gpuIndex,'Stage1Steps',12414);
assert(isequal(rng,cpuRng),'Recovery changed the caller CPU RNG.');
assert(isequal(parallel.gpu.rng,gpuRng),'Recovery changed the caller GPU RNG.');
assert(report.ActualSteps == 256 && report.ReloadVerified && strcmp(report.ActorInitialization,'fresh'));
assert(~report.Transfer.ActorWeightsPreserved && ~report.Transfer.CriticWeightsPreserved && ...
    report.Transfer.ReplayLengthBeforeTraining == 0 && report.Transfer.ExplorationEnabledAtTrain);
assert(report.Hardware.ActorModelOutputOnGPU && report.Hardware.CriticModelOutputOnGPU);
assert(report.Accounting.OfficialStageSteps == 0 && contains(report.OutputDirectory,'actor_fresh'));
saved = load(fullfile(report.OutputDirectory,'trained_agent.mat'),'agent','transfer','accounting');
assert(strcmp(saved.transfer.ActorInitialization,'fresh') && saved.accounting.SegmentSteps == 256);
assert(saved.agent.ExperienceBuffer.Length == report.Transfer.ReplayLengthAfterTraining);
stats = load(fullfile(report.OutputDirectory,'training_stats.mat'),'trainOptions','trainingRng');
assert(strcmp(stats.trainOptions.Plots,'training-progress') && ...
    stats.trainingRng.CPU.Seed == 44 && stats.trainingRng.GPU.Seed == 44);
metrics = readtable(fullfile(report.OutputDirectory,'episode_metrics.csv'),'TextType','string');
assert(all(metrics.ActorInitialization == "fresh") && all(isfinite(metrics.MinimumDistanceM)) && ...
    all(metrics.MinimumDistanceM <= metrics.FinalDistanceM));
assert(all(isfinite(metrics.AppliedAtLimitFraction)) && sum(metrics.EpisodeSteps) == 256);
distribution = readtable(fullfile(report.OutputDirectory,'initial_action_distribution.csv'));
assert(height(distribution) == 7 && all(distribution.AtLimitFraction >= 0 & distribution.AtLimitFraction <= 1));
counts = readtable(fullfile(report.OutputDirectory,'termination_counts.csv'));
assert(sum(counts.Count) == height(metrics));
end
