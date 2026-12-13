function [agent,transfer,parentSteps,priorStageSteps] = resume_stage2_agent(checkpoint,device,cfg)
%RESUME_STAGE2_AGENT Read a final official Stage 2 checkpoint with verified replay.
checkpoint = char(checkpoint);
saved = load(checkpoint,'-regexp','^(agent|cfg|accounting|transfer)$');
assert(isfield(saved,'agent') && isa(saved.agent,'rl.agent.rlDDPGAgent') && ...
    isfield(saved,'cfg') && isfield(saved.cfg,'budgetSteps') && ...
    isequaln(rmfield(saved.cfg,'budgetSteps'),rmfield(cfg,'budgetSteps')), ...
    'Resume requires a final Stage 2 agent with the current Stage 2 configuration.');
validateattributes(saved.cfg.budgetSteps,{'numeric'},{'scalar','real','finite','integer','positive'});
validateattributes(cfg.budgetSteps,{'numeric'}, ...
    {'scalar','real','finite','integer','>=',saved.cfg.budgetSteps},mfilename,'StageBudgetSteps');
earlierFailedSteps = [];
% Reconcile the final checkpoint against the episode statistics in its run folder.
folder = fileparts(checkpoint);
stats = load(fullfile(folder,'training_stats.mat'),'trainingStats');
segmentSteps = max([0; reshape([stats.trainingStats.TotalAgentSteps],[],1)]);
if isfield(saved,'accounting')
    accounting = saved.accounting;
    assert(strcmp(accounting.Mode,'official') && accounting.SegmentSteps == segmentSteps && ...
        accounting.OfficialStageSteps == accounting.PriorStageSteps + segmentSteps, ...
        'Checkpoint does not have consistent official Stage 2 accounting.');
    parentSteps = accounting.ParentStage1Steps;
    priorStageSteps = accounting.OfficialStageSteps;
    if isfield(accounting,'StageBudgetSteps')
        assert(accounting.StageBudgetSteps == saved.cfg.budgetSteps, ...
            'Saved Stage 2 budget disagrees with checkpoint accounting.');
    end
    if isfield(accounting,'EarlierFailedAttempt')
        earlierFailedSteps = accounting.EarlierFailedAttempt.Steps;
    end
else
    % Final checkpoints from the original Stage 2 runner lack accounting.
    metadata = load(fullfile(folder,'stage_config.mat'),'settings','parentSteps','budget');
    assert(strcmpi(metadata.settings.Mode,'official') && metadata.budget == saved.cfg.budgetSteps, ...
        'Legacy checkpoint metadata does not describe an official Stage 2 run.');
    parentSteps = metadata.parentSteps;
    priorStageSteps = segmentSteps;
end
validateattributes(parentSteps,{'numeric'},{'scalar','integer','>=',1,'<=',40000});
validateattributes(segmentSteps,{'numeric'},{'scalar','integer','positive'});
validateattributes(priorStageSteps,{'numeric'},{'scalar','integer','>=',segmentSteps,'<=',saved.cfg.budgetSteps});
agent = saved.agent;
actor = getActor(agent);
critic = getCritic(agent);
assert(strcmpi(actor.UseDevice,device) && strcmpi(critic.UseDevice,device), ...
    'Resume must use the device saved on both approximators.');
actorWeights = ddpg_parameters(actor);
criticWeights = ddpg_parameters(critic);
opts = agent.AgentOptions;
capacity = opts.ExperienceBufferLength;
exploration = ddpg_exploration_settings(agent);
startLength = agent.ExperienceBuffer.Length;
assert(opts.SaveExperienceBufferWithAgent && isfield(saved,'transfer') && ...
    isfield(saved.transfer,'ReplayLengthAfterTraining') && ...
    startLength == saved.transfer.ReplayLengthAfterTraining && startLength > 0, ...
    'The checkpoint did not restore the recorded Stage 2 replay buffer.');
assert(startLength <= min(opts.ExperienceBufferLength,priorStageSteps), ...
    'Saved replay length exceeds the official Stage 2 steps or replay capacity.');
if opts.ResetExperienceBufferBeforeTraining
    opts.ResetExperienceBufferBeforeTraining = false;
    agent.AgentOptions = opts;
end
transfer = struct('ResumeCheckpoint',checkpoint,'ReplayLengthLoaded',startLength, ...
    'PreviousStageBudgetSteps',saved.cfg.budgetSteps,'EarlierFailedAttemptSteps',earlierFailedSteps, ...
    'PriorStageSteps',priorStageSteps,'ActorWeightsPreserved', ...
    isequal(actorWeights,ddpg_parameters(getActor(agent))),'CriticWeightsPreserved', ...
    isequal(criticWeights,ddpg_parameters(getCritic(agent))));
assert(transfer.ActorWeightsPreserved && transfer.CriticWeightsPreserved && ...
    ~agent.AgentOptions.ResetExperienceBufferBeforeTraining && ...
    agent.AgentOptions.ExperienceBufferLength == capacity && ...
    agent.ExperienceBuffer.Length == startLength && ...
    isequaln(exploration,ddpg_exploration_settings(agent)), ...
    'Resume preparation changed saved weights, replay or exploration settings.');
end
