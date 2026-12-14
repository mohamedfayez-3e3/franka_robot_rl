function [agent,transfer] = initialize_stage2_recovery(checkpoint,cfg,settings)
%INITIALIZE_STAGE2_RECOVERY Rebuild the agent with fresh optimizers and replay.
% Isolate model initialization from environment construction and caller draws.
cpuRng = rng;
cpuCleanup = onCleanup(@() rng(cpuRng)); %#ok<NASGU>
gpuRng = parallel.gpu.rng;
gpuCleanup = onCleanup(@() parallel.gpu.rng(gpuRng)); %#ok<NASGU>
seed = cfg.trainSeed;
if isfield(settings,'Seed'), seed = settings.Seed; end
rng(seed,'twister');
parallel.gpu.rng(seed);
if ~isfield(settings,'ActorInitialization'), settings.ActorInitialization = 'preserve'; end
settings.ActorInitialization = validatestring(settings.ActorInitialization,{'preserve','fresh'});
freshActor = strcmp(settings.ActorInitialization,'fresh');
assert(~freshActor || (cfg.maxIncrement == 0.01 && strcmp(settings.Environment,'original') && ...
    strcmp(settings.CriticInitialization,'fresh') && strcmp(settings.LearningRate,'original')), ...
    'Progress3:FreshActorComparison','Fresh actor recovery requires the original task and a fresh critic.');
metadata = load(checkpoint,'-regexp','^(cfg|accounting)$');
assert(isfield(metadata,'cfg') && isfield(metadata.cfg,'curriculumStage'), ...
    'Expected a final Stage 1 or long-distance recovery checkpoint.');
if metadata.cfg.curriculumStage == 1
    [source,transfer] = load_stage2_agent(checkpoint,'gpu');
else
    expected = cfg;
    expected.obstacleEnabled = false;
    expected.stage2Variant = 'long-distance';
    assert(strcmp(settings.Environment,'original') && isfield(metadata,'accounting') && ...
        strcmp(metadata.accounting.Mode,'recovery') && ...
        isequaln(metadata.cfg,expected) && metadata.accounting.ParentStage1Steps == settings.Stage1Steps, ...
        'An intermediate checkpoint must be a compatible long-distance recovery run.');
    saved = load(checkpoint,'agent');
    assert(isfield(saved,'agent') && isa(saved.agent,'rl.agent.rlDDPGAgent'), ...
        'Expected the final intermediate DDPG agent.');
    source = saved.agent;
    transfer = struct('ParentCheckpoint',checkpoint,'ParentOfficialSteps',settings.Stage1Steps, ...
        'ReplayLengthLoaded',source.ExperienceBuffer.Length, ...
        'ParentRecoverySteps',metadata.accounting.SegmentSteps);
end
actor = getActor(source);
savedCritic = getCritic(source);
assert(strcmpi(actor.UseDevice,'gpu') && strcmpi(savedCritic.UseDevice,'gpu'), ...
    'Recovery requires a GPU Stage 1 or intermediate checkpoint.');
actorWeights = ddpg_parameters(actor);
criticWeights = ddpg_parameters(savedCritic);
obsInfo = getObservationInfo(source);
actInfo = getActionInfo(source);
transfer.SourceMaxJointIncrement = metadata.cfg.maxIncrement;
transfer.MaxJointIncrement = cfg.maxIncrement;
transfer.ActorOutputScaleChanged = cfg.maxIncrement ~= metadata.cfg.maxIncrement;
transfer.ActorInitialization = settings.ActorInitialization;
transfer.CriticInitialization = settings.CriticInitialization;
if freshActor
    assert(metadata.cfg.curriculumStage == 1,'Progress3:FreshActorCheckpoint', ...
        'The actor comparison requires an independent Stage 1 checkpoint.');
    actor = initialize_fresh_actor(obsInfo,actInfo,cfg.maxIncrement);
end
if transfer.ActorOutputScaleChanged
    assert(metadata.cfg.curriculumStage == 1 && strcmp(settings.CriticInitialization,'fresh') && ...
        strcmp(settings.LearningRate,'original'),'Progress3:ActionIncrementTransfer', ...
        'Changing the action limit requires a Stage 1 checkpoint, fresh critic and original learning rates.');
    actInfo = joint_increment_action_spec(cfg.maxIncrement);
    actor = rescale_actor(actor,obsInfo,actInfo,cfg.maxIncrement);
end
sourceExploration = ddpg_exploration_settings(source);
opts = source.AgentOptions;
transfer.OriginalActorLearnRate = opts.ActorOptimizerOptions.LearnRate;
transfer.OriginalCriticLearnRate = opts.CriticOptimizerOptions.LearnRate;
switch settings.LearningRate
    case 'actor-lower'
        optimizer = opts.ActorOptimizerOptions;
        optimizer.LearnRate = 5e-5;
        opts.ActorOptimizerOptions = optimizer;
    case 'critic-lower'
        optimizer = opts.CriticOptimizerOptions;
        optimizer.LearnRate = 3e-4;
        opts.CriticOptimizerOptions = optimizer;
end
opts.SaveExperienceBufferWithAgent = true;
opts.ResetExperienceBufferBeforeTraining = true;
critic = savedCritic;
if strcmp(settings.CriticInitialization,'fresh')
    previousRng = rng;
    rngCleanup = onCleanup(@() rng(previousRng));
    critic = create_ddpg_critic(obsInfo,actInfo,'gpu');
    clear rngCleanup
end
agent = rlDDPGAgent(actor,critic,opts);
agent.UseExplorationPolicy = source.UseExplorationPolicy;
transfer.ActorWeightsPreserved = isequal(actorWeights,ddpg_parameters(getActor(agent)));
transfer.CriticWeightsPreserved = isequal(criticWeights,ddpg_parameters(getCritic(agent)));
assert(transfer.ActorWeightsPreserved == ~freshActor && ...
    transfer.CriticWeightsPreserved == strcmp(settings.CriticInitialization,'preserve') && ...
    agent.ExperienceBuffer.Length == 0 && ...
    isequaln(sourceExploration,ddpg_exploration_settings(agent)), ...
    'Recovery initialization changed a controlled factor.');
transfer.TargetInitialization = 'synchronized to supplied online models by DDPG constructor';
transfer.OptimizerState = 'new in both arms';
transfer.ReplayLengthBeforeTraining = 0;
transfer.ActorLearnRate = opts.ActorOptimizerOptions.LearnRate;
transfer.CriticLearnRate = opts.CriticOptimizerOptions.LearnRate;
transfer.InitializationSeed = seed;
transfer.ActorFingerprint = ddpg_parameter_fingerprint(getActor(agent));
transfer.CriticFingerprint = ddpg_parameter_fingerprint(getCritic(agent));
end

function actor = initialize_fresh_actor(obsInfo,actInfo,maxJointIncrement)
% Preserve both streams so the matched fresh-critic arm uses the same weights.
cpuRng = rng;
cpuCleanup = onCleanup(@() rng(cpuRng)); %#ok<NASGU>
gpuRng = parallel.gpu.rng;
gpuCleanup = onCleanup(@() parallel.gpu.rng(gpuRng)); %#ok<NASGU>
actor = create_ddpg_actor(obsInfo,actInfo,maxJointIncrement,'gpu');
end

function actor = rescale_actor(source,obsInfo,actInfo,maxJointIncrement)
% Stage 1 uses a sequential network ending in tanh and a fixed scale.
% Keep reconstruction from advancing the RNG used to initialize the critic.
cpuRng = rng;
cpuCleanup = onCleanup(@() rng(cpuRng)); %#ok<NASGU>
gpuRng = parallel.gpu.rng;
gpuCleanup = onCleanup(@() parallel.gpu.rng(gpuRng)); %#ok<NASGU>
model = getModel(source);
graph = layerGraph(model.Layers);
scale = scalingLayer('Name','actionScale','Scale',maxJointIncrement);
graph = replaceLayer(graph,'actionScale',scale);
actor = rlContinuousDeterministicActor(dlnetwork(graph),obsInfo,actInfo, ...
    'ObservationInputNames',{'observation'});
actor.UseDevice = source.UseDevice;
actor = setLearnableParameters(actor,getLearnableParameters(source));
end
