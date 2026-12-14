function report = train_ddpg_curriculum_stage(stage,checkpoint,varargin)
%TRAIN_DDPG_CURRICULUM_STAGE Shared runner for the approved Stage 1 and Stage 2 tasks.
validateattributes(stage,{'numeric'},{'scalar','integer','>=',1,'<=',2});
checkpoint = char(checkpoint);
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
addParameter(p,'CheckpointEveryEpisodes',0,@is_nonnegative_integer);
addParameter(p,'BenchmarkSteps',512,@(x)is_positive_integer(x) && x >= 256 && x <= 1000);
addParameter(p,'Profile',false,@(x)islogical(x) && isscalar(x));
addParameter(p,'SaveCurves',[],@(x)isempty(x) || (islogical(x) && isscalar(x)));
addParameter(p,'ResumeStage2',false,@(x)islogical(x) && isscalar(x));
addParameter(p,'StageBudgetSteps',[],@(x)isequal(x,[]) || (is_positive_integer(x) && isreal(x)));
addParameter(p,'EarlierFailedAttemptSteps',[],@(x)isequal(x,[]) || (is_nonnegative_integer(x) && isreal(x)));
addParameter(p,'Recovery',[],@(x)isempty(x) || isscalar(x) && isstruct(x));
addParameter(p,'Stage1Steps',[],@(x)isempty(x) || is_positive_integer(x));
parse(p,varargin{:});
settings = p.Results;
settings.Mode = validatestring(settings.Mode,{'smoke','benchmark','official','recovery'});
recovery = strcmp(settings.Mode,'recovery');
assert(recovery == ~isempty(settings.Recovery),'Use run_ddpg_stage2_recovery for recovery experiments.');
if recovery
    assert(stage == 2 && ~settings.ResumeStage2 && ~isempty(checkpoint) && ...
        isempty(settings.StageBudgetSteps) && ~settings.Visualize && settings.ShowTrainingProgress && ...
        strcmpi(settings.Device,'gpu') && ~settings.AllowCPUFallback, ...
        'Recovery requires an independent checkpoint load in Stage 2 GPU fast mode.');
    validateattributes(settings.Recovery.Steps,{'numeric'}, ...
        {'scalar','real','integer','>=',1,'<=',5000});
end
assert(stage == 2 || (isempty(settings.StageBudgetSteps) && isempty(settings.EarlierFailedAttemptSteps)), ...
    'StageBudgetSteps and EarlierFailedAttemptSteps apply only to Stage 2.');
assert(~settings.ResumeStage2 || (stage == 2 && ~isempty(checkpoint)), ...
    'ResumeStage2 requires a final Stage 2 checkpoint.');
if recovery
    % The environment retains nested observers from run_training. Keep the
    % caller RNG guards here so their lifetime ends with this call.
    callerCpuRng = rng;
    cpuRngCleanup = onCleanup(@() rng(callerCpuRng)); %#ok<NASGU>
    try
        callerGpuRng = parallel.gpu.rng;
    catch cause
        error('Progress3:GPUUnavailable','Could not capture the GPU RNG state: %s',cause.message);
    end
    gpuRngCleanup = onCleanup(@() parallel.gpu.rng(callerGpuRng)); %#ok<NASGU>
end
report = run_training(stage,checkpoint,settings);
end

function report = run_training(stage,checkpoint,settings)
mode = settings.Mode;
benchmark = strcmp(mode,'benchmark');
official = strcmp(mode,'official');
recovery = strcmp(mode,'recovery');
if recovery && ~isfield(settings.Recovery,'ActorInitialization')
    settings.Recovery.ActorInitialization = 'preserve';
end
if isempty(settings.SaveCurves), settings.SaveCurves = ~benchmark && ~settings.ResumeStage2 && ~recovery; end
fresh = stage == 1 || (stage == 2 && benchmark && isempty(checkpoint));
hardware = stage1_device(settings.Device,settings.GPUIndex,settings.AllowCPUFallback);

root = fileparts(fileparts(mfilename('fullpath')));
robot = load_progress2_robot();
transfer = struct();
parentSteps = 0;
priorStageSteps = 0;
if stage == 1
    cfg = stage1_config(robot);
else
    if settings.ResumeStage2 && isempty(settings.StageBudgetSteps)
        previous = load(checkpoint,'cfg');
        settings.StageBudgetSteps = previous.cfg.budgetSteps;
    end
    variant = 'original';
    maxJointIncrement = [];
    if recovery
        variant = settings.Recovery.Environment;
        if isfield(settings.Recovery,'MaxJointIncrement')
            maxJointIncrement = settings.Recovery.MaxJointIncrement;
        end
    end
    cfg = stage2_config(robot,settings.StageBudgetSteps,variant,maxJointIncrement);
    settings.StageBudgetSteps = cfg.budgetSteps;
    if settings.ResumeStage2
        [agent,transfer,parentSteps,priorStageSteps] = resume_stage2_agent(checkpoint,hardware.Resolved,cfg);
        assert(isempty(settings.Stage1Steps) || settings.Stage1Steps == parentSteps, ...
            'Stage1Steps disagrees with the saved curriculum accounting.');
        if isempty(settings.EarlierFailedAttemptSteps)
            settings.EarlierFailedAttemptSteps = transfer.EarlierFailedAttemptSteps;
        end
    elseif recovery
        validateattributes(settings.Stage1Steps,{'numeric'},{'scalar','integer','>=',1,'<=',40000});
        parentSteps = settings.Stage1Steps;
    elseif ~fresh
        if isempty(settings.Stage1Steps) || settings.Stage1Steps > 40000
            error('Progress3:Stage1StepsRequired','Supply the actual official Stage 1 steps (1–40000).');
        end
        parentSteps = settings.Stage1Steps;
        [agent,transfer] = load_stage2_agent(checkpoint,hardware.Resolved);
        assert(isempty(transfer.ParentOfficialSteps) || transfer.ParentOfficialSteps == parentSteps, ...
            'Stage1Steps disagrees with the checkpoint or its training statistics.');
    end
end
remaining = cfg.budgetSteps - priorStageSteps;
assert(remaining > 0,'This checkpoint already completed the official Stage 2 allocation.');
if recovery
    budget = settings.Recovery.Steps;
elseif official
    budget = remaining;
elseif benchmark
    budget = min(settings.BenchmarkSteps,remaining);
else
    budget = min(1000,remaining);
end
folder = fullfile(root,'results','progress3','ddpg',sprintf('stage_%02d',stage), ...
    sprintf('%s_%s_%s',mode,hardware.Resolved, ...
    char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))));
if recovery
    label = sprintf('%s_%s_%s',settings.Recovery.Environment, ...
        settings.Recovery.CriticInitialization,settings.Recovery.LearningRate);
    if strcmp(settings.Recovery.ActorInitialization,'fresh')
        label = [label '_actor_fresh'];
    end
    if cfg.maxIncrement ~= 0.01
        label = sprintf('%s_max_increment_%.3f',label,cfg.maxIncrement);
    end
    folder = fullfile(fileparts(folder),'recovery',label, ...
        char(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
end
assert(~isfolder(folder),'Results directory already exists.');
mkdir(folder);
if recovery
    recoveryProgress = Stage2RecoveryAccounting(folder,checkpoint,settings.Recovery,budget);
    recoveryCleanup = recoveryProgress.flushOnExit(); %#ok<NASGU>
    recoveryProgress.write();
end
checkpointDir = fullfile(folder,'checkpoints');
mkdir(checkpointDir);

seed = cfg.trainSeed;
if recovery
    seed = settings.Recovery.Seed;
else
    oldRng = rng;
    rngCleanup = onCleanup(@() rng(oldRng)); %#ok<NASGU>
end
rng(seed,'twister');
if strcmp(hardware.Resolved,'gpu')
    if ~recovery
        previousGpuRng = parallel.gpu.rng;
        gpuRngCleanup = onCleanup(@() parallel.gpu.rng(previousGpuRng)); %#ok<NASGU>
    end
    parallel.gpu.rng(seed);
end
actualSteps = 0;
episodeReturns = zeros(budget,1);
episodeStatus = strings(budget,1);
selfContacts = false(budget,1);
obstacleContacts = false(budget,1);
jointViolations = false(budget,1);
invalidGeometry = false(budget,1);
episodeDiagnostics = NaN(budget,8);
episodeMinDistance = NaN(budget,1);
discountedReturns = NaN(budget,1);
environmentSeconds = 0;
loggingSeconds = 0;
renderingSeconds = 0;
robotFigure = [];
robotAxes = [];
if settings.Visualize
    robotFigure = figure('Name',sprintf('Stage %d DDPG training',stage));
    robotAxes = axes('Parent',robotFigure);
end
env = create_environment(robot,cfg,@observe,budget,@record_environment_time);
if recovery
    [agent,transfer] = initialize_stage2_recovery(checkpoint,cfg,settings.Recovery);
    assert(isempty(transfer.ParentOfficialSteps) || transfer.ParentOfficialSteps == parentSteps, ...
        'Stage1Steps disagrees with the checkpoint accounting.');
    % Start the training RNG streams at the same seed after initialization.
    rng(seed,'twister');
    parallel.gpu.rng(seed);
end
if fresh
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
        'Checkpoint specs do not match the Stage 2 environment.');
end

if fresh
    opts = agent.AgentOptions;
    opts.SaveExperienceBufferWithAgent = true;
    opts.ResetExperienceBufferBeforeTraining = true;
    agent.AgentOptions = opts;
end
agentOptions = agent.AgentOptions;
agent.UseExplorationPolicy = true;
transfer.Exploration = ddpg_exploration_settings(agent);
transfer.ReplayCapacity = agentOptions.ExperienceBufferLength;
transfer.MiniBatchSize = agentOptions.MiniBatchSize;
transfer.DiscountFactor = agentOptions.DiscountFactor;
transfer.ReplayLengthBeforeTraining = agent.ExperienceBuffer.Length;

initialActor = ddpg_parameters(getActor(agent));
initialCritic = ddpg_parameters(getCritic(agent));
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot));
referenceObservation = reset_environment(shared);
hardware = verify_ddpg_device(agent,referenceObservation,hardware);
if recovery
    recoveryProgress.Phase = 'initial_evaluation';
    recoveryProgress.write();
    [initialEvaluation,initialTrace] = evaluate_stage2_policy(agent,shared);
    % One deterministic rollout of the untrained recovery policy at the fixed task.
    initialActions = initialTrace.GreedyAction;
    initialDistribution = table((1:7)',initialActions(1,:)',mean(initialActions,1)', ...
        std(initialActions,0,1)',min(initialActions,[],1)',max(initialActions,[],1)', ...
        mean(abs(initialActions) >= 0.99*cfg.maxIncrement,1)', ...
        'VariableNames',{'Joint','FirstActionRad','MeanRad','StdRad','MinRad','MaxRad','AtLimitFraction'});
    writetable(initialDistribution,fullfile(folder,'initial_action_distribution.csv'));
    writetable(array2table(initialActions,'VariableNames',compose('Joint%d',1:7)), ...
        fullfile(folder,'initial_deterministic_actions.csv'));
    recoveryProgress.Phase = 'training_setup';
    recoveryProgress.write();
end
writelines(string(jsonencode(hardware,'PrettyPrint',true)),fullfile(folder,'hardware_info.txt'));
save(fullfile(folder,'stage_config.mat'),'cfg','settings','hardware','budget','networkSpec', ...
    'agentOptions','transfer','parentSteps','priorStageSteps','remaining');

plotMode = 'none';
if settings.ShowTrainingProgress, plotMode = 'training-progress'; end
trainOptions = rlTrainingOptions('MaxEpisodes',budget,'MaxStepsPerEpisode',cfg.maxSteps, ...
    'ScoreAveragingWindowLength',20,'StopTrainingCriteria','GlobalStepCount', ...
    'StopTrainingValue',budget,'SaveAgentCriteria','none', ...
    'SaveAgentDirectory',checkpointDir,'Plots',plotMode,'UseParallel',false,'Verbose',false);
if settings.CheckpointEveryEpisodes > 0
    trainOptions.SaveAgentCriteria = 'EpisodeCount';
    trainOptions.SaveAgentValue = settings.CheckpointEveryEpisodes;
end

if settings.Profile
    profile clear
    profile on
    profileCleanup = onCleanup(@() profile('off')); %#ok<NASGU>
end
if recovery
    recoveryProgress.Phase = 'pre_training_gpu_wait';
    recoveryProgress.write();
end
if strcmp(hardware.Resolved,'gpu'), wait(gpuDevice); end
try
    if recovery
        recoveryProgress.Phase = 'train';
        recoveryProgress.write();
    end
    timer = tic;
    agent.UseExplorationPolicy = true;
    if recovery
        transfer.ExplorationEnabledAtTrain = agent.UseExplorationPolicy;
        % Give matched arms the same training streams after all setup and IO.
        rng(seed,'twister');
        parallel.gpu.rng(seed);
        trainingRng = struct('CPU',rng,'GPU',parallel.gpu.rng);
        save(fullfile(folder,'initialization_evidence.mat'),'transfer','trainingRng');
        rng(trainingRng.CPU);
        parallel.gpu.rng(trainingRng.GPU);
    end
    trainingStats = train(agent,env,trainOptions);
    if recovery
        recoveryProgress.Phase = 'post_training_gpu_wait';
        recoveryProgress.write();
    end
    if strcmp(hardware.Resolved,'gpu'), wait(gpuDevice); end
catch cause
    if recovery
        recoveryProgress.Status = 'training_error';
        recoveryProgress.write();
    end
    if settings.Profile, clear profileCleanup; end
    try
        save(fullfile(checkpointDir,'interrupted_agent.mat'),'agent','actualSteps','-v7.3');
    catch snapshotCause
        cause = addCause(cause,snapshotCause);
    end
    rethrow(cause);
end
elapsedSeconds = toc(timer);
if recovery
    recoveryProgress.Status = 'postprocessing';
    recoveryProgress.Phase = 'postprocessing';
    recoveryProgress.write();
end
if settings.Profile
    clear profileCleanup
    profileInfo = profile('info');
    save(fullfile(folder,'matlab_profile.mat'),'profileInfo','-v7.3');
end

actorChanged = parameters_changed(initialActor,getActor(agent));
criticChanged = parameters_changed(initialCritic,getCritic(agent));
transfer.ReplayLengthAfterTraining = agent.ExperienceBuffer.Length;
assert(transfer.ReplayLengthAfterTraining >= transfer.ReplayLengthBeforeTraining && ...
    transfer.ReplayLengthAfterTraining <= min(transfer.ReplayCapacity, ...
    transfer.ReplayLengthBeforeTraining + actualSteps), ...
    'Replay length is inconsistent with the saved buffer and current transitions.');
trainingSteps = max([0; reshape([trainingStats.TotalAgentSteps],[],1)]);
rows = numel([trainingStats.EpisodeIndex]);
if trainingSteps ~= actualSteps || actualSteps > budget || ...
        ~isequal(reshape([trainingStats.EpisodeIndex],[],1),(1:rows)') || ...
        sum([trainingStats.EpisodeSteps]) ~= actualSteps
    save(fullfile(checkpointDir,'interrupted_agent.mat'), ...
        'agent','actualSteps','trainingStats','-v7.3');
    error('Progress3:StepAccountingMismatch', ...
        'MATLAB training statistics disagree with environment counts. Saved recovery evidence.');
end
if rows > 0 && episodeStatus(rows) == "running"
    episodeStatus(rows) = "training_stopped";
end
assert(all(episodeStatus(1:rows) ~= "" & episodeStatus(1:rows) ~= "running"), ...
    'An episode ended without a recorded termination.');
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
diagnostics = array2table(episodeDiagnostics(1:rows,:),'VariableNames', ...
    {'RequestedAtLimitFraction','AppliedAtLimitFraction','RequestedOutOfBoundsFraction', ...
    'RequestedActionRMSRad','FinalDistanceM','TerminalReward','EpisodeCollisionPenalty','ReplayLengthBeforeTerminalInsert'});
episodes = [episodes diagnostics];
if recovery
    episodes.MinimumDistanceM = episodeMinDistance(1:rows);
    episodes.ActorInitialization = repmat(string(settings.Recovery.ActorInitialization),rows,1);
end
episodes.Q0MinusDiscountedReturn = episodes.EpisodeQ0 - discountedReturns(1:rows);
episodes.DiscountedReturn = discountedReturns(1:rows);
episodes.RollingSuccessRate = movmean(double(episodes.Success),[19 0]);
episodes.RollingCollisionRate = movmean(double(episodes.SelfCollision | episodes.ObstacleCollision),[19 0]);
episodes.RollingConstraintRate = movmean(double(episodes.SelfCollision | episodes.ObstacleCollision | ...
    episodes.JointLimit | episodes.InvalidGeometry),[19 0]);
stable = rows >= 20 && episodes.RollingSuccessRate(end) >= 0.90 && ...
    episodes.RollingConstraintRate(end) <= 0.05;

agent.UseExplorationPolicy = false;
accounting = struct('Mode',mode,'ParentStage1Steps',parentSteps,'PriorStageSteps',priorStageSteps, ...
    'SegmentSteps',actualSteps,'OfficialStageSteps',priorStageSteps + actualSteps*official);
if stage == 2
    accounting.StageBudgetSteps = cfg.budgetSteps;
    accounting.RemainingStepsAtStart = remaining;
    accounting.RemainingStepsAfterTraining = cfg.budgetSteps - accounting.OfficialStageSteps;
    accounting.CumulativeCurriculumSteps = parentSteps + accounting.OfficialStageSteps;
    accounting.EarlierFailedAttempt = struct('Steps',settings.EarlierFailedAttemptSteps, ...
        'CountKnown',~isempty(settings.EarlierFailedAttemptSteps),'IncludedInOfficialTotals',false);
end
save(fullfile(folder,'trained_agent.mat'),'agent','cfg','agentOptions','hardware','transfer','accounting','-v7.3');
if recovery
    save(fullfile(folder,'training_stats.mat'),'trainingStats','trainOptions','trainingRng','-v7.3');
else
    save(fullfile(folder,'training_stats.mat'),'trainingStats','trainOptions','-v7.3');
end
writetable(episodes,fullfile(folder,'episode_metrics.csv'));

restored = load(fullfile(folder,'trained_agent.mat'),'agent');
finalActor = getActor(agent);
restoredActor = getActor(restored.agent);
expected = ddpg_cpu_value(getAction(finalActor,{referenceObservation}));
actual = ddpg_cpu_value(getAction(restoredActor,{referenceObservation}));
expectedQ = ddpg_cpu_value(getValue(getCritic(agent),{referenceObservation},{expected}));
actualQ = ddpg_cpu_value(getValue(getCritic(restored.agent),{referenceObservation},{expected}));
reloadVerified = all(isfinite(actual)) && max(abs(expected-actual),[],'all') <= 1e-7 && ...
    isfinite(actualQ) && abs(expectedQ-actualQ) <= 1e-6*max(1,abs(expectedQ)) && ...
    restored.agent.ExperienceBuffer.Length == transfer.ReplayLengthAfterTraining;
timings = struct('EnvironmentSeconds',environmentSeconds,'ObserverLoggingSeconds',loggingSeconds, ...
    'RobotRenderingSeconds',renderingSeconds,'OtherTrainSeconds', ...
    max(0,elapsedSeconds-environmentSeconds-loggingSeconds-renderingSeconds), ...
    'MATLABProfilerEnabled',settings.Profile);
report = struct('OutputDirectory',folder,'Mode',mode,'RequestedSteps',budget, ...
    'ActualSteps',actualSteps,'Overshoot',max(0,actualSteps-budget), ...
    'Seconds',elapsedSeconds,'StepsPerSecond',actualSteps/max(elapsedSeconds,eps), ...
    'ActorChanged',actorChanged,'CriticChanged',criticChanged, ...
    'ProposedStabilityCriterionMet',stable,'ReloadVerified',reloadVerified, ...
    'DiagnosticPassed',actualSteps == budget && actorChanged && criticChanged && reloadVerified, ...
    'Hardware',hardware,'Timing',timings,'Transfer',transfer,'Accounting',accounting);
if recovery
    recoveryProgress.Phase = 'final_evaluation';
    recoveryProgress.write();
    finalEvaluation = evaluate_stage2_policy(restored.agent,shared);
    recoveryProgress.Phase = 'postprocessing';
    recoveryProgress.write();
    evaluations = addvars(struct2table([initialEvaluation;finalEvaluation]), ...
        ["initial";"final"],'Before',1,'NewVariableNames','Checkpoint');
    writetable(evaluations,fullfile(folder,'deterministic_evaluation.csv'));
    report.InitialDeterministic = initialEvaluation;
    report.FinalDeterministic = finalEvaluation;
    report.MaxJointIncrement = cfg.maxIncrement;
    report.ActorInitialization = settings.Recovery.ActorInitialization;
    report.CriticInitialization = settings.Recovery.CriticInitialization;
    report.MinimumTrainingDistanceM = min(episodes.MinimumDistanceM);
    reasons = unique(episodes.Status);
    counts = arrayfun(@(k)sum(episodes.Status == reasons(k)),(1:numel(reasons))');
    writetable(table(reasons,counts,'VariableNames',{'Status','Count'}), ...
        fullfile(folder,'termination_counts.csv'));
    report.TrainingRates = struct('Success',mean(episodes.Success), ...
        'ConstraintViolation',mean(episodes.SelfCollision | episodes.ObstacleCollision | ...
        episodes.JointLimit | episodes.InvalidGeometry), ...
        'JointLimit',mean(episodes.JointLimit),'SelfCollision',mean(episodes.SelfCollision), ...
        'ObstacleCollision',mean(episodes.ObstacleCollision),'InvalidGeometry',mean(episodes.InvalidGeometry));
end
if stage == 2
    report.ParentStage1Steps = parentSteps;
    report.StageBudgetSteps = cfg.budgetSteps;
    report.PriorStage2Steps = priorStageSteps;
    report.AdditionalStage2Steps = actualSteps * official;
    report.CumulativeStage2Steps = accounting.OfficialStageSteps;
    report.CumulativeOfficialSteps = accounting.CumulativeCurriculumSteps;
end
writelines(string(jsonencode(report,'PrettyPrint',true)),fullfile(folder,'training_summary.txt'));
if settings.SaveCurves, save_curves(folder,episodes); end
assert(reloadVerified,'Saved actor, critic or replay length failed the round-trip check.');
if recovery
    if actualSteps == budget
        recoveryProgress.Status = 'completed';
    else
        recoveryProgress.Status = 'stopped_early';
    end
    recoveryProgress.Phase = 'finished';
    clear recoveryCleanup
elseif ~official
    if budget >= agentOptions.MiniBatchSize
        assert(report.DiagnosticPassed, ...
            'Diagnostic did not complete its budget or did not update both networks. See training_summary.txt.');
    else
        assert(actualSteps == budget,'Diagnostic ended before its requested step count.');
    end
end

    function record_environment_time(seconds)
        environmentSeconds = environmentSeconds + seconds;
    end

    function observe(event,episode,logged,reward,totalSteps)
        loggingTimer = tic;
        if strcmp(event,'step')
            if settings.ResumeStage2 && totalSteps == 1
                assert(agent.ExperienceBuffer.Length == transfer.ReplayLengthBeforeTraining, ...
                    'Training reset the Stage 2 replay buffer before the first transition.');
            end
            actualSteps = totalSteps;
            if recovery, recoveryProgress.recordStep(totalSteps); end
            episodeReturns(episode) = episodeReturns(episode)+reward;
            episodeStatus(episode) = logged.Status;
            selfContacts(episode) = selfContacts(episode) || logged.History.SelfCollision(end);
            obstacleContacts(episode) = obstacleContacts(episode) || logged.History.ObstacleCollision(end);
            jointViolations(episode) = jointViolations(episode) || logged.History.JointLimitViolation(end);
            invalidGeometry(episode) = invalidGeometry(episode) || ~logged.History.GeometryValid(end);
            if recovery
                episodeDiagnostics(episode,5) = logged.PreviousDistance;
                episodeMinDistance(episode) = min(logged.History.Distance);
            end
            if logged.Status ~= "running" || recovery
                requested = logged.History.RequestedAction;
                applied = logged.History.Action;
                limit = cfg.maxIncrement;
                episodeDiagnostics(episode,:) = [mean(abs(requested) >= 0.99*limit,'all'), ...
                    mean(abs(applied) >= 0.99*limit,'all'),mean(abs(requested) > limit + 1e-8,'all'), ...
                    sqrt(mean(requested.^2,'all')),logged.PreviousDistance,reward, ...
                    sum(logged.History.CollisionPenalty),agent.ExperienceBuffer.Length];
                discounts = agentOptions.DiscountFactor.^(0:logged.StepCount-1)';
                discountedReturns(episode) = sum(discounts.*logged.History.Reward);
            end
        end
        loggingSeconds = loggingSeconds + toc(loggingTimer);
        if ~isempty(robotFigure) && isgraphics(robotFigure) && (strcmp(event,'reset') || ...
                mod(totalSteps,settings.VisualizationFrequency)==0)
            renderTimer = tic;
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
            renderingSeconds = renderingSeconds + toc(renderTimer);
        end
    end
end

function tf = is_positive_integer(value)
tf = isnumeric(value) && isscalar(value) && isfinite(value) && value >= 1 && value == fix(value);
end

function tf = parameters_changed(initial,approximator)
tf = ~isequal(initial,ddpg_parameters(approximator));
end

function tf = is_nonnegative_integer(value)
tf = isnumeric(value) && isscalar(value) && isfinite(value) && value >= 0 && value == fix(value);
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
