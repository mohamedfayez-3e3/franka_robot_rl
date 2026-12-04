function report = test_random_policy(robot,cfg,policySeed)
%TEST_RANDOM_POLICY Evaluate a random baseline with separate case and action streams.
% Requires official Team 10 obstacle/range/reward configuration. evalSeed controls
% only reset-generated evaluation cases; policySeed controls random actions.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
if nargin < 2 || isempty(cfg), cfg = task_config(); end
if nargin < 3 || isempty(policySeed) || ~isscalar(policySeed) || ~isfinite(policySeed)
    error('Progress2:RandomPolicySeedRequired', ...
        'Pass a separate reproducible policySeed; evalSeed is reserved for evaluation cases.');
end
if isfield(cfg,'provenance') && ~isempty(cfg.provenance.provisionalFields)
    error('Progress2:ProvisionalRandomBaseline', ...
        'The official random-policy baseline cannot use provisional test-fixture settings.');
end
cfg = prepare_task_config(robot,cfg);
oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng));
rng(cfg.evalSeed,'twister');
caseRng = rng;
rng(policySeed,'twister');
policyRng = rng;
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot));
caseCount = cfg.numEvalCases;
status = strings(caseCount,1); lengths = zeros(caseCount,1); returns = zeros(caseCount,1);
initialArm = strings(caseCount,1); targets = strings(caseCount,1);
histories = cell(caseCount,1);
for episode = 1:caseCount
    rng(caseRng);
    [~,logged] = reset_environment(shared);
    caseRng = rng;
    initialArm(episode) = string(mat2str(logged.InitialQ(shared.JointInfo.ArmIndices),8));
    targets(episode) = string(mat2str(logged.Target,8));
    episodeReturn = 0;
    rng(policyRng);
    while logged.StepCount < cfg.maxSteps
        action = (2*rand(1,7)-1).*cfg.maxIncrement;
        [~,stepReward,done,logged] = step_environment(action,logged,shared);
        episodeReturn = episodeReturn+stepReward;
        if done, break; end
    end
    policyRng = rng;
    status(episode) = logged.Status;
    lengths(episode) = logged.StepCount;
    returns(episode) = episodeReturn;
    histories{episode} = logged.History;
end
success = status == "success";
failure = ~success;
records = table((1:caseCount)',repmat(cfg.evalSeed,caseCount,1), ...
    repmat(policySeed,caseCount,1),initialArm,targets,status,success,failure,lengths,returns, ...
    'VariableNames',{'Episode','EvalSeed','PolicySeed','InitialArmConfiguration', ...
    'TargetXYZ','Status','Success','Failure','EpisodeLength','Return'});
project = setup_project();
tableDirectory = fullfile(project.Results,'tables');
if ~isfolder(tableDirectory), mkdir(tableDirectory); end
csvPath = fullfile(tableDirectory,'random_policy_30_cases.csv');
writetable(records,csvPath);
categories = ["success","collision","joint_limit","invalid_geometry", ...
    "time_limit","other_failure"];
categoryCounts = zeros(numel(categories),1);
for k = 1:numel(categories)-1, categoryCounts(k) = nnz(status == categories(k)); end
categoryCounts(end) = nnz(~ismember(status,categories(1:end-1)));
fig = figure('Visible','off','Name','Random policy baseline'); tiledlayout(fig,1,3);
nexttile; bar(categorical(categories),categoryCounts); ylabel('Episodes');
nexttile; histogram(lengths,'BinMethod','integers'); xlabel('Episode length'); ylabel('Cases');
nexttile; histogram(returns); xlabel('Episode return'); ylabel('Cases');
figureDirectory = fullfile(project.Results,'figures');
if ~isfolder(figureDirectory), mkdir(figureDirectory); end
exportgraphics(fig,fullfile(figureDirectory,'random_policy_baseline.png')); close(fig);
report = struct('Count',caseCount,'EvalSeed',cfg.evalSeed,'PolicySeed',policySeed, ...
    'SuccessCount',nnz(success),'FailureCount',nnz(failure), ...
    'SuccessRate',mean(success),'MeanReturn',mean(returns), ...
    'ReturnStandardDeviation',std(returns),'MeanEpisodeLength',mean(lengths), ...
    'Returns',returns,'Status',status,'EpisodeLengths',lengths,'Records',records, ...
    'StepHistories',{histories},'ConfigurationLabel',cfg.provenance.configurationLabel, ...
    'OfficialConfigurationUsed',true,'BaselineCompleted',true, ...
    'EvaluationCasesUsedForTrainingOrTuning',false);
logDirectory = fullfile(project.Results,'logs');
if ~isfolder(logDirectory), mkdir(logDirectory); end
save(fullfile(logDirectory,'random_policy_30_cases.mat'),'report');
fprintf('Official random-policy records saved to %s. Eval seed %d; policy seed %d.\n', ...
    csvPath,cfg.evalSeed,policySeed);
end

