function report = run_provisional_random_policy(robot, cfg, caseSet, options)
%RUN_PROVISIONAL_RANDOM_POLICY Evaluate a random baseline on a fixed case set.
% Optional options.Visualize=true shows the actual robot during all episodes.
% Visualization only replays the same baseline; it does not train an agent.
if nargin < 4 || isempty(options), options = struct(); end
defaults = struct('Visualize',false,'VisualizationFrequency',10, ...
    'PauseSeconds',0.015,'EpisodePauseSeconds',0.30);
optionNames = fieldnames(options);
for optionIndex = 1:numel(optionNames)
    defaults.(optionNames{optionIndex}) = options.(optionNames{optionIndex});
end
options = defaults;
if ~islogical(options.Visualize) || ~isscalar(options.Visualize) || ...
        ~isnumeric(options.VisualizationFrequency) || ...
        ~isscalar(options.VisualizationFrequency) || ...
        ~isfinite(options.VisualizationFrequency) || ...
        options.VisualizationFrequency < 1 || ...
        options.VisualizationFrequency ~= floor(options.VisualizationFrequency) || ...
        ~isnumeric(options.PauseSeconds) || ~isscalar(options.PauseSeconds) || ...
        ~isfinite(options.PauseSeconds) || options.PauseSeconds < 0 || ...
        ~isnumeric(options.EpisodePauseSeconds) || ~isscalar(options.EpisodePauseSeconds) || ...
        ~isfinite(options.EpisodePauseSeconds) || options.EpisodePauseSeconds < 0
    error('Progress2:InvalidRandomPolicyDisplayOptions', ...
        'Display must be logical; visualization frequency must be a positive integer; pauses must be nonnegative.');
end
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
if nargin < 2 || isempty(cfg), cfg = provisional_test_config(robot); end
if nargin < 3 || isempty(caseSet)
    [caseSet, targetSamples, generation] = generate_provisional_evaluation_cases(robot,cfg);
else
    targetSamples = vertcat(caseSet.Target);
    generation = struct('CaseCount',numel(caseSet),'EvalSeed',cfg.evalSeed, ...
        'TargetAttempts',NaN,'StartAttempts',NaN,'RejectedStarts',NaN, ...
        'TargetRegion','x < 0.40 m','CaseSetIsSeparateFromTraining',true, ...
        'Note','Caller supplied saved fixed case set.');
end
project = setup_project();
addpath(fullfile(project.Root,'visualization'));
viewer = [];
if options.Visualize
    viewer = view_robot_environment(cfg);
end
caseDirectory = fullfile(project.Results,'tables');
logDirectory = fullfile(project.Results,'logs');
figureDirectory = fullfile(project.Results,'figures');
if ~isfolder(caseDirectory), mkdir(caseDirectory); end
if ~isfolder(logDirectory), mkdir(logDirectory); end
if ~isfolder(figureDirectory), mkdir(figureDirectory); end

caseRows = table((1:numel(caseSet))',repmat(cfg.evalSeed,numel(caseSet),1), ...
    strings(numel(caseSet),1),strings(numel(caseSet),1), ...
    'VariableNames',{'CaseId','EvalSeed','InitialArmConfiguration','TargetXYZ'});
for k = 1:numel(caseSet)
    caseRows.InitialArmConfiguration(k) = string(mat2str(caseSet(k).InitialArmConfiguration,8));
    caseRows.TargetXYZ(k) = string(mat2str(caseSet(k).Target,8));
end
writetable(caseRows,fullfile(caseDirectory,'provisional_evaluation_cases_30.csv'));
save(fullfile(logDirectory,'provisional_evaluation_cases_30.mat'), ...
    'caseSet','targetSamples','generation');

oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng)); %#ok<NASGU>
policySeed = cfg.provisional.evaluationPolicySeed;
rng(policySeed,'twister');
count = numel(caseSet);
success = false(count,1); totalReturn = zeros(count,1); steps = zeros(count,1);
finalError = zeros(count,1); reason = strings(count,1);
startText = strings(count,1); targetText = strings(count,1);
histories = cell(count,1);
robotInfo = robot_joint_info(robot);
for k = 1:count
    caseCfg = cfg;
    arm = caseSet(k).InitialArmConfiguration;
    caseCfg.startConfigRanges = [arm(:) arm(:)];
    caseCfg.reachableTargetSamples = caseSet(k).Target;
    caseCfg.obstacleCenter = caseSet(k).ObstacleCenter;
    caseCfg.obstacleRadius = caseSet(k).ObstacleRadius;
    caseCfg = prepare_task_config(robot,caseCfg);
    shared = struct('Robot',robot,'Config',caseCfg,'JointInfo',robotInfo);
    [obs,logged] = reset_environment(shared);
    if options.Visualize
        viewer.UpdateLogged(logged,k,0,0);
        drawnow;
        if options.PauseSeconds > 0, pause(options.PauseSeconds); end
    end
    if numel(obs) ~= 17 || any(~isfinite(obs)) || ...
            max(abs(logged.Q(robotInfo.ArmIndices)-arm)) > 1e-12
        error('Progress2:EvaluationResetMismatch','Evaluation reset %d did not reproduce its fixed case.',k);
    end
    episodeReturn = 0;
    while logged.StepCount < cfg.maxSteps
        action = (2*rand(1,7)-1)*cfg.maxIncrement;
        [~,r,done,logged] = step_environment(action,logged,shared);
        if ~isfinite(r), error('Progress2:NonfiniteEvaluationReward','Case %d returned a nonfinite reward.',k); end
        episodeReturn = episodeReturn+r;
        if options.Visualize && ...
                (mod(logged.StepCount,options.VisualizationFrequency)==0 || done)
            viewer.UpdateLogged(logged,k,r,episodeReturn);
            if done
                if options.EpisodePauseSeconds > 0
                    pause(options.EpisodePauseSeconds);
                end
            elseif options.PauseSeconds > 0
                pause(options.PauseSeconds);
            else
                drawnow limitrate;
            end
        end
        if done, break; end
    end
    if logged.Status == "running"
        error('Progress2:EvaluationNoTermination','Case %d did not terminate by maxSteps.',k);
    end
    success(k) = logged.Status == "success";
    totalReturn(k) = episodeReturn;
    steps(k) = logged.StepCount;
    finalError(k) = logged.History.Distance(end);
    reason(k) = logged.Status;
    startText(k) = string(mat2str(arm,8));
    targetText(k) = string(mat2str(caseSet(k).Target,8));
    histories{k} = logged.History;
    fprintf('Random episode %02d/%02d: %-18s steps=%3d return=% .4f finalError=%.4f m\\n', ...
        k,count,char(reason(k)),steps(k),totalReturn(k),finalError(k));
end
records = table((1:count)',success,totalReturn,steps,finalError,reason,startText,targetText, ...
    repmat(cfg.evalSeed,count,1),repmat(policySeed,count,1), ...
    'VariableNames',{'CaseId','Success','TotalReturn','NumSteps','FinalPositionError', ...
    'TerminationReason','InitialArmConfiguration','TargetXYZ','EvalSeed','PolicySeed'});
writetable(records,fullfile(caseDirectory,'provisional_random_policy_30_cases.csv'));
report = struct('CaseCount',count,'EvalSeed',cfg.evalSeed,'PolicySeed',policySeed, ...
    'SuccessRate',mean(success),'MeanReturn',mean(totalReturn), ...
    'ReturnStandardDeviation',std(totalReturn),'MeanEpisodeLength',mean(steps), ...
    'Success',success,'TotalReturn',totalReturn,'NumSteps',steps, ...
    'FinalPositionError',finalError,'TerminationReason',reason,'Records',records, ...
    'CaseSet',caseSet,'StepHistories',{histories},'Generation',generation, ...
    'Provenance',cfg.provenance.configurationLabel, ...
    'Visualized',options.Visualize, ...
    'VisualizationFrequency',options.VisualizationFrequency);
save(fullfile(logDirectory,'provisional_random_policy_30_cases.mat'),'report');
fig=figure('Visible','off','Name','Provisional random-policy baseline');
tiledlayout(fig,1,3);
nexttile; bar(success); ylim([0 1]); xlabel('Case'); ylabel('Success');
nexttile; histogram(totalReturn); xlabel('Total return'); ylabel('Cases');
nexttile; histogram(steps,'BinMethod','integers'); xlabel('Episode steps'); ylabel('Cases');
exportgraphics(fig,fullfile(figureDirectory,'provisional_random_policy_30_cases.png'),'Resolution',150);
close(fig);
fprintf('Random policy: %d cases; success %.1f%%; mean return %.4f; mean length %.2f.\n', ...
    count,100*report.SuccessRate,report.MeanReturn,report.MeanEpisodeLength);
end