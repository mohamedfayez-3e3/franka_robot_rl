function [agent, transfer] = load_stage2_agent(checkpoint, device)
%LOAD_STAGE2_AGENT Continue the saved agent on the same approximator device.
if nargin < 2, device = 'gpu'; end
device = validatestring(device,{'cpu','gpu'});
checkpoint = char(checkpoint);
if ~isfile(checkpoint)
    error('Progress3:Stage1CheckpointMissing','Stage 1 checkpoint not found: %s',checkpoint);
end
saved = load(checkpoint,'-regexp','^(agent|cfg|accounting)$');
if ~isfield(saved,'agent') || ~isa(saved.agent,'rl.agent.rlDDPGAgent') || ...
        ~isfield(saved,'cfg') || ~isfield(saved.cfg,'curriculumStage') || ...
        saved.cfg.curriculumStage ~= 1
    error('Progress3:InvalidStage1Checkpoint','Expected a final Stage 1 DDPG agent checkpoint.');
end
agent = saved.agent;
actor = getActor(agent);
critic = getCritic(agent);
assert(strcmpi(actor.UseDevice,device) && strcmpi(critic.UseDevice,device), ...
    ['The saved actor and critic must already use the requested device. ' ...
     'Use the approved GPU checkpoint in GPU mode to preserve the agent state.']);
actorBefore = ddpg_parameters(actor);
criticBefore = ddpg_parameters(critic);
opts = agent.AgentOptions;
assert(opts.SampleTime == 0.05,'Stage 1 checkpoint has an incompatible sample time.');
assert(isprop(opts,'ResetExperienceBufferBeforeTraining') && ...
    isprop(opts,'SaveExperienceBufferWithAgent'), ...
    'Required MATLAB replay buffer options are unavailable.');
if ~opts.ResetExperienceBufferBeforeTraining || ~opts.SaveExperienceBufferWithAgent
    opts.ResetExperienceBufferBeforeTraining = true;
    opts.SaveExperienceBufferWithAgent = true;
    agent.AgentOptions = opts;
end
buffer = agent.ExperienceBuffer;
transfer.ParentCheckpoint = checkpoint;
transfer.ParentOfficialSteps = parent_official_steps(saved,checkpoint);
transfer.ReplayLengthLoaded = buffer.Length;
reset(buffer);
transfer.ReplayLengthBeforeTraining = agent.ExperienceBuffer.Length;
assert(transfer.ReplayLengthBeforeTraining == 0,'Stage 1 replay was not cleared.');
transfer.ActorWeightsPreserved = isequal(actorBefore,ddpg_parameters(getActor(agent)));
transfer.CriticWeightsPreserved = isequal(criticBefore,ddpg_parameters(getCritic(agent)));
assert(transfer.ActorWeightsPreserved && transfer.CriticWeightsPreserved, ...
    'Stage 2 preparation changed the learned actor or critic parameters.');
agent.UseExplorationPolicy = true;
transfer.Exploration = ddpg_exploration_settings(agent);
end

function count = parent_official_steps(saved,checkpoint)
count = [];
if isfield(saved,'accounting')
    accounting = saved.accounting;
    assert(strcmp(accounting.Mode,'official') && accounting.PriorStageSteps == 0 && ...
        accounting.OfficialStageSteps == accounting.SegmentSteps, ...
        'Expected an official Stage 1 checkpoint.');
    count = accounting.OfficialStageSteps;
else
    folder = fileparts(checkpoint);
    configFile = fullfile(folder,'stage_config.mat');
    statsFile = fullfile(folder,'training_stats.mat');
    if isfile(configFile) && isfile(statsFile)
        metadata = load(configFile,'settings');
        assert(strcmpi(metadata.settings.Mode,'official'),'Expected an official Stage 1 checkpoint.');
        stats = load(statsFile,'trainingStats');
        count = max([0; reshape([stats.trainingStats.TotalAgentSteps],[],1)]);
    end
end
end
