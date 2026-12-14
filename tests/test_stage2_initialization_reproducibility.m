function report = test_stage2_initialization_reproducibility(checkpoint,gpuIndex)
%TEST_STAGE2_INITIALIZATION_REPRODUCIBILITY No training or replay insertion.
if nargin < 2, gpuIndex = 1; end
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
cpuRng = rng;
cpuCleanup = onCleanup(@() rng(cpuRng)); %#ok<NASGU>
gpuRng = parallel.gpu.rng;
gpuCleanup = onCleanup(@() parallel.gpu.rng(gpuRng)); %#ok<NASGU>
stage1_device('gpu',gpuIndex,false);
robot = load_progress2_robot();
cfg = stage2_config(robot);
settings = struct('Stage1Steps',12414,'Environment','original','LearningRate','original', ...
    'CriticInitialization','fresh','ActorInitialization','fresh','Seed',44);
rng(44,'twister');
parallel.gpu.rng(44);
[direct,a] = initialize_stage2_recovery(checkpoint,cfg,settings);
% Production validates an rlFunctionEnv before loading the recovery agent.
rng(44,'twister');
parallel.gpu.rng(44);
env = create_environment(robot,cfg,[],5000); %#ok<NASGU>
beforeCPU = rng;
beforeGPU = parallel.gpu.rng;
[production,b] = initialize_stage2_recovery(checkpoint,cfg,settings);
assert(isequal(beforeCPU,rng),'Initialization changed the caller CPU RNG.');
assert(isequal(beforeGPU,parallel.gpu.rng),'Initialization changed the caller GPU RNG.');
assert(strcmp(a.ActorFingerprint,b.ActorFingerprint) && strcmp(a.CriticFingerprint,b.CriticFingerprint));
assert(isequal(ddpg_parameters(getActor(direct)),ddpg_parameters(getActor(production))));
assert(isequal(ddpg_parameters(getCritic(direct)),ddpg_parameters(getCritic(production))));
% Arbitrary caller consumption must not change the seed-44 models.
rand(17,11);
rand(7,5,'gpuArray');
[~,c] = initialize_stage2_recovery(checkpoint,cfg,settings);
assert(strcmp(a.ActorFingerprint,c.ActorFingerprint) && strcmp(a.CriticFingerprint,c.CriticFingerprint));
settings.ActorInitialization = 'preserve';
[~,d] = initialize_stage2_recovery(checkpoint,cfg,settings);
assert(strcmp(a.CriticFingerprint,d.CriticFingerprint) && ~strcmp(a.ActorFingerprint,d.ActorFingerprint));
settings.ActorInitialization = 'fresh';
settings.Seed = 45;
[~,different] = initialize_stage2_recovery(checkpoint,cfg,settings);
assert(~strcmp(a.ActorFingerprint,different.ActorFingerprint) && ...
    ~strcmp(a.CriticFingerprint,different.CriticFingerprint));
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot));
[x,trace] = evaluate_stage2_policy(direct,shared);
[y,repeat] = evaluate_stage2_policy(production,shared);
assert(isequaln(x,y) && isequaln(trace.Action,repeat.Action));
assert(direct.ExperienceBuffer.Length == 0 && production.ExperienceBuffer.Length == 0);
report = struct('Passed',true,'Direct',a,'Production',b,'Preserved',d,'Evaluation',x);
end
