function report = train_ddpg_stage1(varargin)
%TRAIN_DDPG_STAGE1 Run Stage 1 with a fresh agent and a hard step budget.
p = inputParser;
addParameter(p,'Mode','',@(x)ischar(x) || isstring(x));
addParameter(p,'Device','cpu',@(x)ischar(x) || isstring(x));
addParameter(p,'GPUIndex',1,@is_positive_integer);
addParameter(p,'AllowCPUFallback',false,@(x)islogical(x) && isscalar(x));
addParameter(p,'Visualize',false,@(x)islogical(x) && isscalar(x));
addParameter(p,'ShowTrainingProgress',true,@(x)islogical(x) && isscalar(x));
addParameter(p,'VisualizationFrequency',10,@is_positive_integer);
addParameter(p,'CheckpointEveryEpisodes',10,@is_positive_integer);
parse(p,varargin{:});
settings = p.Results;
mode = validatestring(settings.Mode,{'smoke','benchmark','official'});
hardware = stage1_device(settings.Device,settings.GPUIndex,settings.AllowCPUFallback);

root = fileparts(fileparts(mfilename('fullpath')));
robot = load_progress2_robot();
cfg = stage1_config(robot);
if strcmp(mode,'official')
    budget = cfg.budgetSteps;
else
    budget = 1000;
end
folder = fullfile(root,'results','progress3','ddpg','stage_01', ...
    sprintf('%s_%s_%s',mode,hardware.Resolved, ...
    char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))));
assert(~isfolder(folder),'Results directory already exists.');
mkdir(folder);
checkpointDir = fullfile(folder,'checkpoints');
mkdir(checkpointDir);

oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng)); %#ok<NASGU>
rng(cfg.trainSeed,'twister');
actualSteps = 0;
episodeReturns = zeros(budget,1);
episodeStatus = strings(budget,1);
selfContacts = false(budget,1);
jointViolations = false(budget,1);
invalidGeometry = false(budget,1);
robotFigure = [];
robotAxes = [];
if settings.Visualize
    robotFigure = figure('Name','Stage 1 basic reaching');
    robotAxes = axes('Parent',robotFigure);
end
env = create_environment(robot,cfg,@observe,budget);
[agent,agentOptions,networkSpec] = create_ddpg_agent( ...
    getObservationInfo(env),getActionInfo(env),cfg,struct('UseDevice',hardware.Resolved));

actor = getActor(agent);
critic = getCritic(agent);
hardware.ActorUseDevice = char(actor.UseDevice);
hardware.CriticUseDevice = char(critic.UseDevice);
assert(strcmpi(hardware.ActorUseDevice,hardware.Resolved) && ...
    strcmpi(hardware.CriticUseDevice,hardware.Resolved), ...
    'Stage 1 actor and critic must both use the resolved device.');
hardware.SaveExperienceBufferWithAgent = isprop(agent.AgentOptions,'SaveExperienceBufferWithAgent');
hardware.ResetExperienceBufferBeforeTraining = isprop(agent.AgentOptions,'ResetExperienceBufferBeforeTraining');
if hardware.SaveExperienceBufferWithAgent || hardware.ResetExperienceBufferBeforeTraining
    opts = agent.AgentOptions;
    if hardware.SaveExperienceBufferWithAgent, opts.SaveExperienceBufferWithAgent = true; end
    if hardware.ResetExperienceBufferBeforeTraining, opts.ResetExperienceBufferBeforeTraining = true; end
    agent.AgentOptions = opts;
    agentOptions = opts;
end

initialActor = parameter_snapshot(getActor(agent));
initialCritic = parameter_snapshot(getCritic(agent));
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot));
referenceObservation = reset_environment(shared);
referenceAction = getAction(actor,{referenceObservation});
referenceQ = getValue(critic,{referenceObservation},{to_cpu(referenceAction)});
assert(all(isfinite(to_cpu(referenceAction))) && isscalar(to_cpu(referenceQ)) && ...
    isfinite(to_cpu(referenceQ)),'Initial actor or critic inference was invalid.');
writelines(string(jsonencode(hardware,'PrettyPrint',true)),fullfile(folder,'hardware_info.txt'));
save(fullfile(folder,'stage_config.mat'),'cfg','settings','hardware','budget','networkSpec','agentOptions');

plotMode = 'none';
if settings.ShowTrainingProgress, plotMode = 'training-progress'; end
trainOptions = rlTrainingOptions('MaxEpisodes',budget,'MaxStepsPerEpisode',cfg.maxSteps, ...
    'ScoreAveragingWindowLength',20,'StopTrainingCriteria','GlobalStepCount', ...
    'StopTrainingValue',budget,'SaveAgentCriteria','EpisodeCount', ...
    'SaveAgentValue',settings.CheckpointEveryEpisodes,'SaveAgentDirectory',checkpointDir, ...
    'Plots',plotMode,'UseParallel',false,'Verbose',false);

timer = tic;
try
    trainingStats = train(agent,env,trainOptions);
catch cause
    save(fullfile(checkpointDir,'interrupted_agent.mat'),'agent','actualSteps','-v7.3');
    rethrow(cause);
end
elapsedSeconds = toc(timer);

actorChanged = parameters_changed(initialActor,getActor(agent));
criticChanged = parameters_changed(initialCritic,getCritic(agent));
trainingSteps = max([0; reshape([trainingStats.TotalAgentSteps],[],1)]);
assert(trainingSteps == actualSteps && actualSteps <= budget, ...
    'The training statistics and environment transition counts disagree.');
rows = numel([trainingStats.EpisodeIndex]);
episodes = table(reshape([trainingStats.EpisodeIndex],[],1), ...
    reshape([trainingStats.EpisodeReward],[],1), ...
    reshape([trainingStats.AverageReward],[],1), ...
    reshape([trainingStats.EpisodeQ0],[],1), ...
    reshape([trainingStats.EpisodeSteps],[],1), ...
    reshape([trainingStats.TotalAgentSteps],[],1),episodeStatus(1:rows), ...
    episodeStatus(1:rows)=="success",selfContacts(1:rows), ...
    jointViolations(1:rows),invalidGeometry(1:rows), ...
    'VariableNames',{'Episode','EpisodeReward','AverageReward','EpisodeQ0', ...
    'EpisodeSteps','TotalAgentSteps','Status','Success','SelfCollision','JointLimit','InvalidGeometry'});
episodes.RollingSuccessRate = movmean(double(episodes.Success),[19 0]);
episodes.RollingCollisionRate = movmean(double(episodes.SelfCollision),[19 0]);
episodes.RollingConstraintRate = movmean(double(episodes.SelfCollision | ...
    episodes.JointLimit | episodes.InvalidGeometry),[19 0]);
stable = rows >= 20 && episodes.RollingSuccessRate(end) >= 0.90 && ...
    episodes.RollingConstraintRate(end) <= 0.05;

agent.UseExplorationPolicy = false;
save(fullfile(folder,'trained_agent.mat'),'agent','cfg','agentOptions','hardware','-v7.3');
save(fullfile(folder,'training_stats.mat'),'trainingStats','trainOptions','-v7.3');
writetable(episodes,fullfile(folder,'episode_metrics.csv'));

restored = load(fullfile(folder,'trained_agent.mat'),'agent');
finalActor = getActor(agent);
restoredActor = getActor(restored.agent);
expected = to_cpu(getAction(finalActor,{referenceObservation}));
actual = to_cpu(getAction(restoredActor,{referenceObservation}));
reloadVerified = all(isfinite(actual)) && max(abs(expected-actual),[],'all') <= 1e-7;
report = struct('OutputDirectory',folder,'Mode',mode,'RequestedSteps',budget, ...
    'ActualSteps',actualSteps,'Overshoot',max(0,actualSteps-budget), ...
    'Seconds',elapsedSeconds,'StepsPerSecond',actualSteps/max(elapsedSeconds,eps), ...
    'ActorChanged',actorChanged,'CriticChanged',criticChanged, ...
    'ProposedStabilityCriterionMet',stable,'ReloadVerified',reloadVerified, ...
    'DiagnosticPassed',actualSteps == budget && actorChanged && criticChanged && reloadVerified, ...
    'Hardware',hardware);
writelines(string(jsonencode(report,'PrettyPrint',true)),fullfile(folder,'training_summary.txt'));
save_curves(folder,episodes);
assert(reloadVerified,'The reloaded agent did not reproduce the deterministic action.');
if ~strcmp(mode,'official')
    assert(report.DiagnosticPassed, ...
        'Diagnostic did not complete its budget or did not update both networks. See training_summary.txt.');
end

    function observe(event,episode,logged,reward,totalSteps)
        if strcmp(event,'step')
            actualSteps = totalSteps;
            episodeReturns(episode) = episodeReturns(episode)+reward;
            episodeStatus(episode) = logged.Status;
            selfContacts(episode) = selfContacts(episode) || logged.History.SelfCollision(end);
            jointViolations(episode) = jointViolations(episode) || logged.History.JointLimitViolation(end);
            invalidGeometry(episode) = invalidGeometry(episode) || ~logged.History.GeometryValid(end);
        end
        if ~isempty(robotFigure) && isgraphics(robotFigure) && (strcmp(event,'reset') || ...
                mod(totalSteps,settings.VisualizationFrequency)==0)
            show(robot,logged.Q,'Parent',robotAxes,'PreservePlot',false,'Frames','off');
            hold(robotAxes,'on');
            target = task_to_world_points(robot,logged.Target);
            ee = task_to_world_points(robot,logged.History.EE(end,:));
            scatter3(robotAxes,target(1),target(2),target(3),70,'g','filled');
            scatter3(robotAxes,ee(1),ee(2),ee(3),45,'b','filled');
            window = max(1,episode-19):episode;
            title(robotAxes,sprintf(['Stage 1 | Episode %d | Step %d | Distance %.3f m\n' ...
                'Return %.1f | Success %.0f%% | Self-contact %.0f%%'], ...
                episode,totalSteps,logged.PreviousDistance,episodeReturns(episode), ...
                100*mean(episodeStatus(window)=="success"),100*mean(selfContacts(window))));
            drawnow limitrate;
        end
    end
end

function tf = is_positive_integer(value)
tf = isnumeric(value) && isscalar(value) && isfinite(value) && value >= 1 && value == fix(value);
end

function values = parameter_snapshot(approximator)
values = cellfun(@to_cpu,getLearnableParameters(approximator),'UniformOutput',false);
end

function tf = parameters_changed(initial,approximator)
current = parameter_snapshot(approximator);
assert(all(cellfun(@(x)all(isfinite(x),'all'),current)),'Nonfinite learned parameters.');
tf = ~isequal(initial,current);
end

function value = to_cpu(value)
if iscell(value), value = value{1}; end
if isa(value,'dlarray'), value = extractdata(value); end
if isa(value,'gpuArray'), value = gather(value); end
value = double(value);
end

function save_curves(folder,episodes)
fig = figure('Visible','off');
figCleanup = onCleanup(@() close(fig)); %#ok<NASGU>
ax = axes('Parent',fig);
plot(ax,episodes.Episode,episodes.EpisodeReward,episodes.Episode,episodes.AverageReward);
xlabel(ax,'Episode'); ylabel(ax,'Reward'); legend(ax,'Episode','Average','Location','best');
exportgraphics(ax,fullfile(folder,'reward_curve.png'));
cla(ax);
plot(ax,episodes.Episode,episodes.RollingSuccessRate);
xlabel(ax,'Episode'); ylabel(ax,'Rolling success rate'); ylim(ax,[0 1]);
exportgraphics(ax,fullfile(folder,'success_rate.png'));
cla(ax);
plot(ax,episodes.Episode,episodes.RollingCollisionRate);
xlabel(ax,'Episode'); ylabel(ax,'Rolling self-collision rate'); ylim(ax,[0 1]);
exportgraphics(ax,fullfile(folder,'collision_rate.png'));
end
