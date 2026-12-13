function [agent,transfer] = initialize_stage2_recovery(checkpoint,cfg,settings)
%INITIALIZE_STAGE2_RECOVERY Rebuild both arms with identical target/reset rules.
% A new DDPG constructor initializes targets from the supplied online models
% and starts fresh optimizers and replay. The only model difference is critic weights.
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
    critic = create_ddpg_critic(getObservationInfo(source),getActionInfo(source),'gpu');
    clear rngCleanup
end
agent = rlDDPGAgent(actor,critic,opts);
agent.UseExplorationPolicy = source.UseExplorationPolicy;
transfer.ActorWeightsPreserved = isequal(actorWeights,ddpg_parameters(getActor(agent)));
transfer.CriticWeightsPreserved = isequal(criticWeights,ddpg_parameters(getCritic(agent)));
assert(transfer.ActorWeightsPreserved && ...
    transfer.CriticWeightsPreserved == strcmp(settings.CriticInitialization,'preserve') && ...
    agent.ExperienceBuffer.Length == 0 && ...
    isequaln(sourceExploration,ddpg_exploration_settings(agent)), ...
    'Recovery initialization changed a controlled factor.');
transfer.TargetInitialization = 'synchronized to supplied online models by DDPG constructor';
transfer.OptimizerState = 'new in both arms';
transfer.ReplayLengthBeforeTraining = 0;
transfer.ActorLearnRate = opts.ActorOptimizerOptions.LearnRate;
transfer.CriticLearnRate = opts.CriticOptimizerOptions.LearnRate;
end
