function report = diagnose_ddpg_stage2(episodeCsv,splitEpisode,checkpoint,gpuIndex)
%DIAGNOSE_DDPG_STAGE2 Summarize a run and optionally compare greedy and noisy rollouts.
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
assert(~isempty(episodes),'Episode metrics are empty.');
report = struct('AllEpisodes',summarize_episodes(episodes), ...
    'ThroughSplit',summarize_episodes(first),'AfterSplit',summarize_episodes(last));
if isempty(checkpoint), return; end

root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
oldRng = rng;
cleanup = onCleanup(@() rng(oldRng)); %#ok<NASGU>
saved = load(checkpoint,'-regexp','^(agent|cfg)$');
assert(isfield(saved,'agent') && isa(saved.agent,'rl.agent.rlDDPGAgent'), ...
    'Checkpoint must contain a curriculum DDPG agent.');
agent = saved.agent;
actor = getActor(agent);
hardware = stage1_device(actor.UseDevice,gpuIndex,false);
robot = load_progress2_robot();
maxJointIncrement = [];
if isfield(saved,'cfg') && isfield(saved.cfg,'maxIncrement')
    maxJointIncrement = saved.cfg.maxIncrement;
end
cfg = stage2_config(robot,[],'original',maxJointIncrement);
report.MaxJointIncrement = cfg.maxIncrement;
rng(cfg.trainSeed,'twister');
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot), ...
    'TaskFrameTransform',task_frame_transform(robot));
observation = reset_environment(shared);
report.CheckpointHardware = verify_ddpg_device(agent,observation,hardware);
report.CheckpointNoiseOptions = ddpg_exploration_settings(agent);
report.CheckpointReplayLength = agent.ExperienceBuffer.Length;
report.CheckpointReplayCapacity = agent.AgentOptions.ExperienceBufferLength;
report.MiniBatchSize = agent.AgentOptions.MiniBatchSize;
[report.GreedyRollout,report.GreedyTrace] = evaluate_stage2_policy(agent,shared);
if strcmp(hardware.Resolved,'gpu')
    previousGpuRng = parallel.gpu.rng;
    restoreGpu = onCleanup(@() parallel.gpu.rng(previousGpuRng)); %#ok<NASGU>
    parallel.gpu.rng(cfg.trainSeed);
end
[report.ExploratoryRollout,report.ExploratoryTrace] = evaluate_stage2_policy(agent,shared,true);
assert(agent.ExperienceBuffer.Length == report.CheckpointReplayLength, ...
    'Rollout unexpectedly changed the replay length.');
end

function summary = summarize_episodes(rows)
summary = struct();
if isempty(rows), return; end
status = string(rows.Status);
reasons = unique(status);
counts = arrayfun(@(k)sum(status == reasons(k)),(1:numel(reasons))');
summary = struct('EpisodeRange',[min(rows.Episode) max(rows.Episode)], ...
    'MeanReward',mean(rows.EpisodeReward,'omitnan'),'MeanQ0',mean(rows.EpisodeQ0,'omitnan'), ...
    'MeanSteps',mean(rows.EpisodeSteps,'omitnan'),'SuccessRate',mean(status=="success"), ...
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
            values = string(values);
            if any(strcmpi(values,"true") | strcmpi(values,"false"))
                values = double(strcmpi(values,"true"));
            else
                values = str2double(values);
            end
        end
        summary.(name) = mean(values,'omitnan');
    end
end
if all(ismember({'DiscountedReturn','Q0MinusDiscountedReturn'},rows.Properties.VariableNames))
    summary.MeanDiscountedReturn = mean(rows.DiscountedReturn,'omitnan');
    summary.ByTermination = groupsummary(rows,'Status','mean', ...
        {'EpisodeSteps','EpisodeReward','EpisodeQ0','DiscountedReturn','Q0MinusDiscountedReturn'});
end
if ismember('EpisodeCollisionPenalty',rows.Properties.VariableNames)
    collision = status == "severe_collision" & isfinite(rows.EpisodeCollisionPenalty);
    if any(collision)
        contacts = rows(collision,:);
        [~,order] = sort(contacts.EpisodeCollisionPenalty);
        low = contacts(order(1:ceil(height(contacts)/4)),:);
        summary.LowPenaltyCollisions = struct('Count',height(low), ...
            'MaximumPenalty',max(low.EpisodeCollisionPenalty), ...
            'MeanSteps',mean(low.EpisodeSteps),'MeanReward',mean(low.EpisodeReward), ...
            'MeanQ0',mean(low.EpisodeQ0));
        if ismember('DiscountedReturn',rows.Properties.VariableNames)
            summary.LowPenaltyCollisions.MeanDiscountedReturn = mean(low.DiscountedReturn,'omitnan');
        end
    end
end
end
