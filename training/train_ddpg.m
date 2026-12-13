function report = train_ddpg(config)
%TRAIN_DDPG Run configured Progress 2 DDPG training with live telemetry.
% Run from MATLAB with: cd('C:\Projects\progress2'); run_ddpg
% Training budget and settings are read from training/ddpg_config.m.
if nargin<1 || isempty(config), config=ddpg_config(); end
if ~isstruct(config) || ~isscalar(config), error('Progress2:BadDDPGConfig','Config must be a scalar struct.'); end
projectRoot=fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(projectRoot,'code'),fullfile(projectRoot,'environment'), ...
    fullfile(projectRoot,'functions'),fullfile(projectRoot,'tests'), ...
    fullfile(projectRoot,'training'),fullfile(projectRoot,'visualization'));
setup_project();
robot=load_progress2_robot();
envCfg=prepare_task_config(robot,config.EnvironmentConfig);
jointInfo=robot_joint_info(robot);
if numel(jointInfo.ArmIndices)~=7
    error('Progress2:ActionSpec','Custom robot must expose seven controlled arm joints.');
end
if ~config.UseProvisionalEnvironment && isempty(config.ValidationCaseSet)
    error('Progress2:ValidationSetRequired', ...
        'Supply a separate team-approved ValidationCaseSet when using non-provisional environment settings.');
end

stamp=char(datetime('now','Format','yyyyMMdd_HHmmss'));
runFolder=['run_' stamp];
outputDir=fullfile(config.OutputRoot,runFolder);
suffix=1;
while isfolder(outputDir)
    runFolder=sprintf('run_%s_%02d',char(datetime('now','Format','yyyyMMdd_HHmmss')),suffix);
    outputDir=fullfile(config.OutputRoot,runFolder);
    suffix=suffix+1;
end
if ~isfolder(outputDir), mkdir(outputDir); end
checkpointDir=fullfile(outputDir,'checkpoints');
if ~isfolder(checkpointDir), mkdir(checkpointDir); end
stepLogPath=fullfile(outputDir,'reward_components.csv');
episodeLogPath=fullfile(outputDir,'episode_log.csv');
sessionLogPath=fullfile(outputDir,'training_session.log');
write_header(sessionLogPath,'Progress 2 DDPG session log');
append_lines(sessionLogPath,{sprintf('Started %s',char(datetime('now'))), ...
    sprintf('Training step cap: %d',config.TrainingSteps), ...
    sprintf('Environment provenance: %s',config.EnvironmentProvenance)});
write_header(stepLogPath,['Episode,Step,TrainingStep,Reward,ProgressReward,StepPenalty,' ...
    'SuccessBonus,CollisionPenaltyApplied,JointLimitPenalty,Distance,Status,SelfCollision,' ...
    'ObstacleCollision,JointLimitViolation,GeometryValid,CollisionSeverityEstimateM,' ...
    'CollisionDetectionValid,CollidingBodyPairs']);
write_header(episodeLogPath,['Episode,TotalReward,EpisodeLength,FinalDistance,Success,' ...
    'TerminationReason,SelfCollision,ObstacleCollision,JointLimitViolation,' ...
    'InvalidGeometry,CollisionSteps,MovingAverageReward,SuccessRate,MaxCollisionSeverityEstimateM,' ...
    'TotalCollisionPenalty,CollisionDetectionValid,CollidingBodyPairs']);

% The final held-out evaluation seed/cases are not loaded by this function.
if config.UseProvisionalEnvironment
    if config.ValidationSeed == envCfg.evalSeed
        error('Progress2:FinalEvaluationSeedReserved','Use a separate seed for tuning cases.');
    end
    [validationCases,~,validationGeneration]=generate_provisional_evaluation_cases( ...
        robot,envCfg,config.ValidationSeed,config.ValidationCaseCount);
    validationGeneration.SetRole='separate provisional validation only';
    validationGeneration.ValidationSeed=config.ValidationSeed;
    validationGeneration.FinalEvalSeedReserved=config.FinalEvalSeed;
else
    validationCases=config.ValidationCaseSet;
    if isfield(validationCases,'Seed') && any([validationCases.Seed] == envCfg.evalSeed)
        error('Progress2:HeldOutValidationCases','Final evaluation cases cannot be used for tuning.');
    end
    validationGeneration=struct('SetRole','team-provided validation set', ...
        'ValidationSeed',config.ValidationSeed,'FinalEvalSeedReserved',config.FinalEvalSeed);
end
save(fullfile(outputDir,'validation_cases.mat'),'validationCases','validationGeneration');
write_case_table(validationCases,fullfile(outputDir,'validation_cases.csv'),config.ValidationSeed);

obsInfo=rlNumericSpec([17 1],'LowerLimit',-inf(17,1),'UpperLimit',inf(17,1));
actInfo=rlNumericSpec([7 1],'LowerLimit',-envCfg.maxIncrement*ones(7,1), ...
    'UpperLimit',envCfg.maxIncrement*ones(7,1));
settings=struct('OUInitialStd',config.OUInitialStd,'OUMinStd',config.OUMinStd, ...
    'OUStdDecayRate',config.OUStdDecayRate,'ReplayBufferLength',config.ReplayBufferLength, ...
    'MiniBatchSize',config.MiniBatchSize,'DiscountFactor',config.DiscountFactor, ...
    'ActorLearnRate',config.ActorLearnRate,'CriticLearnRate',config.CriticLearnRate, ...
    'GradientThreshold',config.GradientThreshold,'TargetSmoothFactor',config.TargetSmoothFactor, ...
    'TargetUpdateFrequency',config.TargetUpdateFrequency);
rng(config.TrainSeed,'twister');
[agent,agentOptions,networkSpec]=create_ddpg_agent(obsInfo,actInfo,envCfg,settings);
if strlength(string(config.ResumeAgentFile))>0
    if ~isfile(config.ResumeAgentFile), error('Progress2:ResumeAgentMissing','Resume agent not found.'); end
    resumed=load(config.ResumeAgentFile,'agent');
    if ~isfield(resumed,'agent'), error('Progress2:ResumeAgentInvalid','Resume file must contain variable agent.'); end
    agent=resumed.agent;
end
agent.UseExplorationPolicy=true;

configSnapshot=struct('RunConfig',config,'EnvironmentConfig',envCfg, ...
    'EnvironmentProvenance',config.EnvironmentProvenance, ...
    'TrainingSeed',config.TrainSeed,'ValidationSeed',config.ValidationSeed, ...
    'FinalEvaluationSeedReserved',config.FinalEvalSeed, ...
    'NetworkSpec',networkSpec,'MATLABVersion',version, ...
    'Note','Final held-out evaluation data is not read or used.');
save(fullfile(outputDir,'ddpg_config_snapshot.mat'),'configSnapshot','agentOptions','networkSpec','-v7.3');

if config.Visualize, liveView=view_training_live(config); else, liveView=[]; end
stepLines={};
episodeRows=struct('EpisodeNumber',{},'TotalReward',{},'EpisodeLength',{}, ...
    'FinalDistance',{},'Success',{},'TerminationReason',{},'SelfCollision',{}, ...
    'ObstacleCollision',{},'JointLimitViolation',{},'InvalidGeometry',{}, ...
    'CollisionSteps',{},'MovingAverageReward',{},'SuccessRate',{}, ...
    'MaxCollisionSeverityEstimateM',{},'TotalCollisionPenalty',{}, ...
    'CollisionDetectionValid',{},'CollidingBodyPairs',{});
trainingStepCount=0;
currentEpisode=0;
currentEpisodeReward=0;
trainingActive=false;
trainingComplete=false;

stepObserver=@observe_environment;
env=create_environment(robot,envCfg,stepObserver);
stopThreshold=max(1,config.TrainingSteps-envCfg.maxSteps);
maxEpisodes=config.TrainingSteps;
if config.ShowTrainingProgress, plotMode='training-progress'; else, plotMode='none'; end
trainOptions=rlTrainingOptions('MaxEpisodes',maxEpisodes, ...
    'MaxStepsPerEpisode',envCfg.maxSteps,'StopTrainingCriteria','GlobalStepCount', ...
    'StopTrainingValue',stopThreshold,'ScoreAveragingWindowLength',config.MovingAverageWindow, ...
    'SaveAgentCriteria','EpisodeCount','SaveAgentValue',config.CheckpointEveryEpisodes, ...
    'SaveAgentDirectory',checkpointDir,'Verbose',true,'Plots',plotMode,'UseParallel',false);


fprintf('DDPG training uses %s\n',config.EnvironmentProvenance);
fprintf('Requested training-step cap: %d; episode-boundary stop threshold: %d.\n', ...
    config.TrainingSteps,stopThreshold);
fprintf('Training seed %d; separate validation seed %d; final evaluation seed %d reserved.\n', ...
    config.TrainSeed,config.ValidationSeed,config.FinalEvalSeed);
trainingActive=true;
try
    trainingResult=train(agent,env,trainOptions); % R2023a returns one rlTrainingResult array.
    trainingComplete=true;
catch err
    trainingActive=false;
    append_lines(sessionLogPath,{['Interrupted/error: ' err.message]});
    flush_step_log();
    save_latest_checkpoint();
    rethrow(err);
end
trainingActive=false;
flush_step_log();
if ~isempty(trainingResult), totalAgentSteps=max([trainingResult.TotalAgentSteps]);
else, totalAgentSteps=trainingStepCount; end
agent.UseExplorationPolicy=false;
validationResults=evaluate_cases(agent,robot,envCfg,validationCases);
validationSummary=struct('CaseCount',numel(validationCases), ...
    'ValidationSeed',config.ValidationSeed,'SuccessRate',mean(validationResults.Success), ...
    'MeanReturn',mean(validationResults.TotalReward),'MeanSteps',mean(validationResults.Steps), ...
    'FinalEvaluationCasesUsed',false,'ExplorationDisabled',true);
writetable(validationResults,fullfile(outputDir,'validation_results.csv'));
runInfo=struct('TrainingStepCap',config.TrainingSteps,'AgentSteps',totalAgentSteps, ...
    'ObserverTrainingTransitions',trainingStepCount,'EpisodeCount',numel(episodeRows), ...
    'StopThreshold',stopThreshold,'BudgetIsUpperBound',true, ...
    'EnvironmentProvenance',config.EnvironmentProvenance, ...
    'FinalEvaluationDataUsed',false,'TrainingComplete',true,'FinishedAt',datetime('now'));
save(fullfile(outputDir,'agent_latest.mat'),'agent','configSnapshot','agentOptions', ...
    'trainOptions','trainingResult','networkSpec','episodeRows','validationSummary', ...
    'validationResults','runInfo','-v7.3');
save(fullfile(outputDir,'training_summary.mat'),'configSnapshot','trainingResult', ...
    'episodeRows','validationSummary','runInfo','-v7.3');
report=struct('AgentFile',fullfile(outputDir,'agent_latest.mat'), ...
    'OutputDirectory',outputDir,'AgentSteps',totalAgentSteps, ...
    'ValidationSummary',validationSummary,'RunInfo',runInfo, ...
    'EnvironmentProvenance',config.EnvironmentProvenance);
fprintf('DDPG training completed: %d agent steps. Agent and logs saved under %s\n', ...
    totalAgentSteps,outputDir);
append_lines(sessionLogPath,{sprintf('Completed %s',char(datetime('now'))), ...
    sprintf('Agent steps: %d',totalAgentSteps)});


    function observe_environment(event,~,logged,reward,~)
        if ~trainingActive, return; end
        if strcmp(event,'reset')
            currentEpisode=currentEpisode+1;
            currentEpisodeReward=0;
            if config.Visualize
                liveView.Update(logged,currentEpisode,trainingStepCount,0,0, ...
                    current_moving_average(),current_success_rate(),episodeRows,true);
            end
            return;
        end
        trainingStepCount=trainingStepCount+1;
        currentEpisodeReward=currentEpisodeReward+reward;
        h=logged.History;
        if numel(h.Distance)>1, prevDistance=h.Distance(end-1); else, prevDistance=h.Distance(end); end
        parts=reward_components_from_transition(prevDistance,logged,envCfg,reward);
        stepLines{end+1,1}=sprintf('%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%s,%d,%d,%d,%d', ...
            currentEpisode,logged.StepCount,trainingStepCount,reward,parts.Progress, ...
            -envCfg.reward.stepPenalty,parts.SuccessBonus,parts.AppliedCollisionPenalty, ...
            parts.JointLimitPenalty,parts.Distance,char(parts.Status),parts.SelfCollision, ...
            parts.ObstacleCollision,parts.JointLimitViolation,parts.GeometryValid);
        stepLines{end}=sprintf('%s,%.12g,%d,%s',stepLines{end}, ...
            parts.CollisionSeverityEstimateM,parts.CollisionDetectionValid, ...
            char(parts.CollidingBodyPairs));
        if numel(stepLines)>=config.LogFlushFrequency || logged.Status~="running"
            flush_step_log();
        end
        episodeReward=currentEpisodeReward;
        completed=logged.Status~="running";
        if completed
            episodeRows(end+1)=make_episode_row(currentEpisode,logged,episodeReward,config.MovingAverageWindow,episodeRows);
            append_lines(episodeLogPath,{episode_row_csv(episodeRows(end))});
        end
        drawRobot=mod(trainingStepCount,config.VisualizationFrequency)==0 || completed;
        if config.Visualize && (drawRobot || completed)
            liveView.Update(logged,currentEpisode,trainingStepCount,reward,episodeReward, ...
                current_moving_average(),current_success_rate(),episodeRows,drawRobot);
        end
        if completed && mod(currentEpisode,config.CheckpointEveryEpisodes)==0
            save_latest_checkpoint();
        end
    end

    function value=current_moving_average()
        if isempty(episodeRows), value=NaN; return; end
        first=max(1,numel(episodeRows)-config.MovingAverageWindow+1);
        value=mean([episodeRows(first:end).TotalReward]);
    end

    function value=current_success_rate()
        if isempty(episodeRows), value=0; else, value=mean([episodeRows.Success]); end
    end

    function flush_step_log()
        if isempty(stepLines), return; end
        append_lines(stepLogPath,stepLines);
        stepLines={};
    end

    function save_latest_checkpoint()
        try
            flush_step_log();
            checkpoint=fullfile(outputDir,'agent_latest_checkpoint.mat');
            save(checkpoint,'agent','configSnapshot','agentOptions','networkSpec', ...
                'episodeRows','trainingStepCount','trainingComplete','-v7.3');
            if ~trainingComplete
                append_lines(sessionLogPath,{sprintf('Checkpoint saved at %d observer steps',trainingStepCount)});
            end
            if ~isempty(episodeRows)
                save(fullfile(outputDir,'episode_log.mat'),'episodeRows','-v7.3');
            end
        catch saveError
            warning('Progress2:CheckpointSaveFailed','Checkpoint save failed: %s',saveError.message);
        end
    end
end

function write_header(path,header)
fid=fopen(path,'w');
if fid<0, error('Progress2:LogOpenFailed','Cannot create log: %s',path); end
cleanup=onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',header);
end

function append_lines(path,lines)
if isempty(lines), return; end
fid=fopen(path,'a');
if fid<0, error('Progress2:LogAppendFailed','Cannot append log: %s',path); end
cleanup=onCleanup(@() fclose(fid));
for k=1:numel(lines), fprintf(fid,'%s\n',char(lines{k})); end
end

function write_case_table(cases,path,seed)
count=numel(cases);
rows=table((1:count)',repmat(seed,count,1),strings(count,1),strings(count,1), ...
    'VariableNames',{'CaseId','ValidationSeed','InitialArmConfiguration','TargetXYZ'});
for k=1:count
    rows.InitialArmConfiguration(k)=string(mat2str(cases(k).InitialArmConfiguration,8));
    rows.TargetXYZ(k)=string(mat2str(cases(k).Target,8));
end
writetable(rows,path);
end

function row=make_episode_row(episode,logged,episodeReturn,window,previousRows)
h=logged.History;
selfAny=any(h.SelfCollision);
obstacleAny=any(h.ObstacleCollision);
limitAny=any(h.JointLimitViolation);
invalidAny=any(~h.GeometryValid);
collisionSteps=sum(h.SelfCollision | h.ObstacleCollision);
collidingPairSteps=h.CollidingBodyPairs(h.CollidingBodyPairs~="");
if isempty(collidingPairSteps), collidingPairText="";
else, collidingPairText=strjoin(unique(split(strjoin(collidingPairSteps,";"),";")),";"); end
validSeverity=h.CollisionSeverityEstimateM(isfinite(h.CollisionSeverityEstimateM));
if isempty(validSeverity), maxSeverity=0; else, maxSeverity=max(validSeverity); end
collisionDetectionValid=all(h.CollisionDetectionValid);
totalCollisionPenalty=sum(h.CollisionPenalty);
previousRewards=[];
previousSuccess=[];
if ~isempty(previousRows)
    previousRewards=[previousRows.TotalReward];
    previousSuccess=[previousRows.Success];
end
allRewards=[previousRewards episodeReturn];
first=max(1,numel(allRewards)-window+1);
allSuccess=[previousSuccess logical(logged.Status=="success")];
row=struct('EpisodeNumber',episode,'TotalReward',episodeReturn, ...
    'EpisodeLength',logged.StepCount,'FinalDistance',h.Distance(end), ...
    'Success',logical(logged.Status=="success"), ...
    'TerminationReason',string(logged.Status),'SelfCollision',logical(selfAny), ...
    'ObstacleCollision',logical(obstacleAny),'JointLimitViolation',logical(limitAny), ...
    'InvalidGeometry',logical(invalidAny),'CollisionSteps',collisionSteps, ...
    'MovingAverageReward',mean(allRewards(first:end)), ...
    'SuccessRate',mean(allSuccess),'MaxCollisionSeverityEstimateM',maxSeverity, ...
    'TotalCollisionPenalty',totalCollisionPenalty, ...
    'CollisionDetectionValid',logical(collisionDetectionValid), ...
    'CollidingBodyPairs',collidingPairText);
end

function line=episode_row_csv(row)
line=sprintf('%d,%.12g,%d,%.12g,%d,%s,%d,%d,%d,%d,%d,%.12g,%.12g', ...
    row.EpisodeNumber,row.TotalReward,row.EpisodeLength,row.FinalDistance, ...
    row.Success,char(row.TerminationReason),row.SelfCollision,row.ObstacleCollision, ...
    row.JointLimitViolation,row.InvalidGeometry,row.CollisionSteps, ...
    row.MovingAverageReward,row.SuccessRate);
line=sprintf('%s,%.12g,%.12g,%d,%s',line,row.MaxCollisionSeverityEstimateM, ...
    row.TotalCollisionPenalty,row.CollisionDetectionValid,char(row.CollidingBodyPairs));
end
function results=evaluate_cases(agent,robot,cfg,cases)
count=numel(cases);
results=table((1:count)',false(count,1),zeros(count,1),zeros(count,1), ...
    zeros(count,1),strings(count,1),'VariableNames', ...
    {'CaseId','Success','TotalReward','Steps','FinalDistance','TerminationStatus'});
joints=robot_joint_info(robot);
agent.UseExplorationPolicy=false;
for k=1:count
    caseCfg=cfg;
    arm=cases(k).InitialArmConfiguration;
    caseCfg.startConfigRanges=[arm(:) arm(:)];
    caseCfg.reachableTargetSamples=cases(k).Target;
    caseCfg.obstacleCenter=cases(k).ObstacleCenter;
    caseCfg.obstacleRadius=cases(k).ObstacleRadius;
    caseCfg=prepare_task_config(robot,caseCfg);
    shared=struct('Robot',robot,'Config',caseCfg,'JointInfo',joints);
    [observation,logged]=reset_environment(shared);
    episodeReturn=0;
    while logged.StepCount<cfg.maxSteps
        action=getAction(agent,observation);
        if iscell(action), action=action{1}; end
        [observation,reward,done,logged]=step_environment(action,logged,shared);
        episodeReturn=episodeReturn+reward;
        if done, break; end
    end
    results.Success(k)=logged.Status=="success";
    results.TotalReward(k)=episodeReturn;
    results.Steps(k)=logged.StepCount;
    results.FinalDistance(k)=logged.History.Distance(end);
    results.TerminationStatus(k)=logged.Status;
end
end







