function report = train_ddpg_curriculum_stage(stage,checkpoint,varargin)
%TRAIN_DDPG_CURRICULUM_STAGE Shared runner for the approved Stage 1 and Stage 2 tasks.
validateattributes(stage,{'numeric'},{'scalar','integer','>=',1,'<=',2});
defaultDevice = 'cpu';
if stage == 2, defaultDevice = 'gpu'; end
p = inputParser;
addParameter(p,'Mode','',@(x)ischar(x) || isstring(x));
addParameter(p,'Device',defaultDevice,@(x)ischar(x) || isstring(x));
addParameter(p,'GPUIndex',1,@is_positive_integer);
addParameter(p,'AllowCPUFallback',false,@(x)islogical(x) && isscalar(x));
addParameter(p,'Visualize',false,@(x)islogical(x) && isscalar(x));
addParameter(p,'ShowTrainingProgress',true,@(x)islogical(x) && isscalar(x));
addParameter(p,'VisualizationFrequency',10,@is_positive_integer);
addParameter(p,'CheckpointEveryEpisodes',10,@is_positive_integer);
addParameter(p,'Stage1Steps',[],@(x)isempty(x) || is_positive_integer(x));
parse(p,varargin{:});
settings = p.Results;
mode = validatestring(settings.Mode,{'smoke','benchmark','official'});
hardware = stage1_device(settings.Device,settings.GPUIndex,settings.AllowCPUFallback);

root = fileparts(fileparts(mfilename('fullpath')));
robot = load_progress2_robot();
transfer = struct();
parentSteps = 0;
if stage == 1
    cfg = stage1_config(robot);
else
    if isempty(settings.Stage1Steps) || settings.Stage1Steps > 40000
        error('Progress3:Stage1StepsRequired','Supply the actual official Stage 1 steps (1–40000).');
    end
    parentSteps = settings.Stage1Steps;
    [agent,transfer] = load_stage2_agent(checkpoint,hardware.Resolved);
    cfg = stage2_config(robot);
end
if strcmp(mode,'official')
    budget = cfg.budgetSteps;
else
    budget = 1000;
end
folder = fullfile(root,'results','progress3','ddpg',sprintf('stage_%02d',stage), ...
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
obstacleContacts = false(budget,1);
jointViolations = false(budget,1);
invalidGeometry = false(budget,1);
robotFigure = [];
robotAxes = [];
if settings.Visualize
    robotFigure = figure('Name',sprintf('Stage %d DDPG training',stage));
    robotAxes = axes('Parent',robotFigure);
end
env = create_environment(robot,cfg,@observe,budget);
if stage == 1
    [agent,~,networkSpec] = create_ddpg_agent(getObservationInfo(env), ...
        getActionInfo(env),cfg,struct('UseDevice',hardware.Resolved));
else
    networkSpec = cfg.netSize;
    observations = getObservationInfo(agent);
    actions = getActionInfo(agent);
    actionSpec = getActionInfo(env);
    assert(isequal(observations.Dimension,[17 1]) && isequal(actions.Dimension,[7 1]) && ...
        isequal(actions.LowerLimit,actionSpec.LowerLimit) && ...
        isequal(actions.UpperLimit,actionSpec.UpperLimit), ...
        'Stage 1 checkpoint specs do not match the Stage 2 environment.');
end

actor = getActor(agent);
critic = getCritic(agent);
hardware.ActorUseDevice = char(actor.UseDevice);
hardware.CriticUseDevice = char(critic.UseDevice);
assert(strcmpi(hardware.ActorUseDevice,hardware.Resolved) && ...
    strcmpi(hardware.CriticUseDevice,hardware.Resolved), ...
    'Actor and critic must both use the resolved device.');
hardware.SaveExperienceBufferWithAgent = isprop(agent.AgentOptions,'SaveExperienceBufferWithAgent');
hardware.ResetExperienceBufferBeforeTraining = isprop(agent.AgentOptions,'ResetExperienceBufferBeforeTraining');
if stage == 1 && (hardware.SaveExperienceBufferWithAgent || hardware.ResetExperienceBufferBeforeTraining)
    opts = agent.AgentOptions;
    if hardware.SaveExperienceBufferWithAgent, opts.SaveExperienceBufferWithAgent = true; end
    if hardware.ResetExperienceBufferBeforeTraining, opts.ResetExperienceBufferBeforeTraining = true; end
    agent.AgentOptions = opts;
end
agentOptions = agent.AgentOptions;

initialActor = ddpg_parameters(getActor(agent));
initialCritic = ddpg_parameters(getCritic(agent));
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot));
referenceObservation = reset_environment(shared);
referenceAction = getAction(actor,{referenceObservation});
referenceQ = getValue(critic,{referenceObservation},{to_cpu(referenceAction)});
assert(all(isfinite(to_cpu(referenceAction))) && isscalar(to_cpu(referenceQ)) && ...
    isfinite(to_cpu(referenceQ)),'Initial actor or critic inference was invalid.');
writelines(string(jsonencode(hardware,'PrettyPrint',true)),fullfile(folder,'hardware_info.txt'));
save(fullfile(folder,'stage_config.mat'),'cfg','settings','hardware','budget','networkSpec','agentOptions','transfer','parentSteps');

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
if stage == 2
    transfer.ReplayLengthAfterTraining = agent.ExperienceBuffer.Length;
    assert(transfer.ReplayLengthAfterTraining <= actualSteps, ...
        'Stage 2 replay contains more transitions than the current run produced.');
end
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
    episodeStatus(1:rows)=="success",selfContacts(1:rows),obstacleContacts(1:rows), ...
    jointViolations(1:rows),invalidGeometry(1:rows), ...
    'VariableNames',{'Episode','EpisodeReward','AverageReward','EpisodeQ0', ...
    'EpisodeSteps','TotalAgentSteps','Status','Success','SelfCollision','ObstacleCollision','JointLimit','InvalidGeometry'});
episodes.RollingSuccessRate = movmean(double(episodes.Success),[19 0]);
episodes.RollingCollisionRate = movmean(double(episodes.SelfCollision | episodes.ObstacleCollision),[19 0]);
episodes.RollingConstraintRate = movmean(double(episodes.SelfCollision | episodes.ObstacleCollision | ...
    episodes.JointLimit | episodes.InvalidGeometry),[19 0]);
stable = rows >= 20 && episodes.RollingSuccessRate(end) >= 0.90 && ...
    episodes.RollingConstraintRate(end) <= 0.05;

agent.UseExplorationPolicy = false;
save(fullfile(folder,'trained_agent.mat'),'agent','cfg','agentOptions','hardware','transfer','-v7.3');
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
if stage == 2
    report.Transfer = transfer;
    report.ParentStage1Steps = parentSteps;
    report.CumulativeOfficialSteps = parentSteps + actualSteps*strcmp(mode,'official');
    report.DiagnosticPassed = report.DiagnosticPassed && transfer.ReplayLengthAfterTraining > 0;
end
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
            obstacleContacts(episode) = obstacleContacts(episode) || logged.History.ObstacleCollision(end);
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
            if ~isempty(logged.Obstacle)
                [x,y,z] = sphere(20);
                center = task_to_world_points(robot,logged.ObstacleCenter);
                radius = logged.Obstacle.Radius;
                surf(robotAxes,center(1)+radius*x,center(2)+radius*y,center(3)+radius*z, ...
                    'EdgeColor','none','FaceColor',[0.8 0.2 0.1],'FaceAlpha',0.35);
            end
            window = max(1,episode-19):episode;
            title(robotAxes,sprintf(['Stage %d | Episode %d | Step %d | Distance %.3f m\n' ...
                'Return %.1f | Success %.0f%% | Contact %.0f%%'], ...
                stage,episode,totalSteps,logged.PreviousDistance,episodeReturns(episode), ...
                100*mean(episodeStatus(window)=="success"),100*mean(selfContacts(window) | obstacleContacts(window))));
            drawnow limitrate;
        end
    end
end

function tf = is_positive_integer(value)
tf = isnumeric(value) && isscalar(value) && isfinite(value) && value >= 1 && value == fix(value);
end

function tf = parameters_changed(initial,approximator)
tf = ~isequal(initial,ddpg_parameters(approximator));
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
xlabel(ax,'Episode'); ylabel(ax,'Rolling collision rate'); ylim(ax,[0 1]);
exportgraphics(ax,fullfile(folder,'collision_rate.png'));
end
