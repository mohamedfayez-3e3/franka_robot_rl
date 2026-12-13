function [agent, transfer] = load_stage2_agent(checkpoint, device)
%LOAD_STAGE2_AGENT Continue the saved agent on the same approximator device.
if nargin < 2, device = 'gpu'; end
device = validatestring(device,{'cpu','gpu'});
checkpoint = char(checkpoint);
if ~isfile(checkpoint)
    error('Progress3:Stage1CheckpointMissing','Stage 1 checkpoint not found: %s',checkpoint);
end
saved = load(checkpoint,'agent','cfg');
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
transfer.ReplayLengthLoaded = buffer.Length;
reset(buffer);
transfer.ReplayLengthBeforeTraining = agent.ExperienceBuffer.Length;
assert(transfer.ReplayLengthBeforeTraining == 0,'Stage 1 replay was not cleared.');
transfer.ActorWeightsPreserved = isequal(actorBefore,ddpg_parameters(getActor(agent)));
transfer.CriticWeightsPreserved = isequal(criticBefore,ddpg_parameters(getCritic(agent)));
assert(transfer.ActorWeightsPreserved && transfer.CriticWeightsPreserved, ...
    'Stage 2 preparation changed the learned actor or critic parameters.');
agent.UseExplorationPolicy = true;
noise = opts.NoiseOptions;
transfer.Exploration = struct('Enabled',agent.UseExplorationPolicy,'Model',class(noise), ...
    'InitialAction',noise.InitialAction,'Mean',noise.Mean, ...
    'MeanAttractionConstant',noise.MeanAttractionConstant, ...
    'StandardDeviation',noise.StandardDeviation, ...
    'StandardDeviationMin',noise.StandardDeviationMin, ...
    'StandardDeviationDecayRate',noise.StandardDeviationDecayRate);
end
