function report = diagnose_ddpg_stage2(episodeCsv,splitEpisode,checkpoint,gpuIndex)
%DIAGNOSE_DDPG_STAGE2 Compare two logged windows and optionally replay a policy.
% This function reads prior results and executes at most one greedy episode.
if nargin < 2, splitEpisode = 296; end
if nargin < 3, checkpoint = ''; end
if nargin < 4, gpuIndex = 1; end
checkpoint = char(checkpoint);
validateattributes(splitEpisode,{'numeric'},{'scalar','integer','positive'});
episodes = readtable(episodeCsv,'TextType','string');
columns = {'Episode','EpisodeReward','EpisodeQ0','EpisodeSteps','Status'};
assert(all(ismember(columns,episodes.Properties.VariableNames)), ...
    'Expected a curriculum episode_metrics.csv.');
first = episodes(episodes.Episode >= splitEpisode-60 & episodes.Episode <= splitEpisode,:);
last = episodes(episodes.Episode > splitEpisode & episodes.Episode <= splitEpisode+60,:);
assert(~isempty(first) && ~isempty(last),'The CSV needs episodes on both sides of the split.');
report = struct('ThroughSplit',summarize_episodes(first),'AfterSplit',summarize_episodes(last));
if isempty(checkpoint), return; end

root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
oldRng = rng;
cleanup = onCleanup(@() rng(oldRng)); %#ok<NASGU>
saved = load(checkpoint,'agent');
assert(isfield(saved,'agent') && isa(saved.agent,'rl.agent.rlDDPGAgent'), ...
    'Checkpoint must contain a curriculum DDPG agent.');
agent = saved.agent;
actor = getActor(agent);
critic = getCritic(agent);
hardware = stage1_device(actor.UseDevice,gpuIndex,false);
robot = load_progress2_robot();
cfg = stage2_config(robot);
rng(cfg.trainSeed,'twister');
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot), ...
    'TaskFrameTransform',task_frame_transform(robot));
[observation,logged] = reset_environment(shared);
report.CheckpointHardware = verify_ddpg_device(agent,observation,hardware);
report.CheckpointNoiseOptions = ddpg_exploration_settings(agent);
report.CheckpointReplayLength = agent.ExperienceBuffer.Length;
report.CheckpointReplayCapacity = agent.AgentOptions.ExperienceBufferLength;
report.MiniBatchSize = agent.AgentOptions.MiniBatchSize;

% Calling the actor directly gives the deterministic action without noise.
action = ddpg_cpu_value(getAction(actor,{observation}));
q0 = ddpg_cpu_value(getValue(critic,{observation},{action}));
done = false;
while ~done && logged.StepCount < cfg.maxSteps
    action = ddpg_cpu_value(getAction(actor,{observation}));
    [observation,~,done,logged] = step_environment(action,logged,shared);
end
discounts = agent.AgentOptions.DiscountFactor.^(0:logged.StepCount-1)';
discountedReturn = sum(discounts.*logged.History.Reward);
report.GreedyRollout = struct('Status',logged.Status,'Steps',logged.StepCount, ...
    'Reward',sum(logged.History.Reward),'CriticQ0',q0,'DiscountedReturn',discountedReturn, ...
    'Q0MinusDiscountedReturn',q0-discountedReturn,'FinalDistanceM',logged.PreviousDistance, ...
    'ActionAtLimitFraction',mean(abs(logged.History.Action) >= 0.99*cfg.maxIncrement,'all'), ...
    'CollisionPenalty',sum(logged.History.CollisionPenalty));
end

function summary = summarize_episodes(rows)
status = string(rows.Status);
reasons = unique(status);
counts = arrayfun(@(k)sum(status == reasons(k)),(1:numel(reasons))');
summary = struct('EpisodeRange',[min(rows.Episode) max(rows.Episode)], ...
    'MeanReward',mean(rows.EpisodeReward,'omitnan'),'MeanQ0',mean(rows.EpisodeQ0,'omitnan'), ...
    'MeanSteps',mean(rows.EpisodeSteps,'omitnan'), ...
    'Terminations',table(reasons,counts,'VariableNames',{'Status','Count'}));
fields = {'SelfCollision','ObstacleCollision','JointLimit','InvalidGeometry', ...
    'RequestedAtLimitFraction','AppliedAtLimitFraction','RequestedOutOfBoundsFraction', ...
    'RequestedActionRMSRad','FinalDistanceM','TerminalReward','EpisodeCollisionPenalty', ...
    'Q0MinusDiscountedReturn','ReplayLengthBeforeTerminalInsert'};
for k = 1:numel(fields)
    name = fields{k};
    if ismember(name,rows.Properties.VariableNames)
        values = rows.(name);
        if isstring(values) || iscellstr(values)
            values = double(strcmpi(string(values),"true"));
        end
        summary.(name) = mean(values,'omitnan');
    end
end
end
