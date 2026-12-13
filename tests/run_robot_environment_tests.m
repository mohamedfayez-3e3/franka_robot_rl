function report = run_robot_environment_tests(resultsRoot, includeHeldOutBaseline, makePlots)
%RUN_ROBOT_ENVIRONMENT_TESTS Validate the custom robot environment before training.
% Validate the working engineering config without creating or training an agent.
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(projectRoot,'code'),'-begin');
addpath(fullfile(projectRoot,'environment'),'-begin');
addpath(fullfile(projectRoot,'functions'),'-begin');
addpath(fullfile(projectRoot,'tests'),'-begin');
if nargin < 1 || isempty(resultsRoot), resultsRoot = getenv('PROGRESS2_RESULTS_ROOT'); end
if isempty(resultsRoot)
    resultsBase=fullfile(projectRoot,'results');
    stamp=char(datetime('now','Format','yyyyMMdd_HHmmss'));
    resultsRoot=fullfile(resultsBase,['base_frame_validation_' stamp]);
    suffix=1;
    while isfolder(resultsRoot)
        resultsRoot=fullfile(resultsBase,sprintf('base_frame_validation_%s_%02d',stamp,suffix));
        suffix=suffix+1;
    end
end
if nargin < 2 || isempty(includeHeldOutBaseline), includeHeldOutBaseline = false; end
if nargin < 3 || isempty(makePlots), makePlots = true; end
if ~islogical(makePlots) || ~isscalar(makePlots)
    error('Progress2:InvalidPlotOption','makePlots must be a logical scalar.');
end
oldResultsRoot = getenv('PROGRESS2_RESULTS_ROOT');
setenv('PROGRESS2_RESULTS_ROOT',resultsRoot);
resultsCleanup = onCleanup(@() setenv('PROGRESS2_RESULTS_ROOT',oldResultsRoot));
project = struct('Root',projectRoot,'Urdf',fullfile(projectRoot,'robot','URDF','urdf','URDF.urdf'), ...
    'Results',resultsRoot);
logDir = fullfile(project.Results,'logs');
tableDir = fullfile(project.Results,'tables');
figureDir = fullfile(project.Results,'figures');
if ~isfolder(logDir), mkdir(logDir); end
if ~isfolder(tableDir), mkdir(tableDir); end
if ~isfolder(figureDir), mkdir(figureDir); end
logPath = fullfile(logDir,'robot_environment_validation.log');
diary(logPath);
diaryCleanup = onCleanup(@() diary('off'));
results = struct('Test',{},'Status',{},'Detail',{});
metadata = struct('MatlabVersion',version,'ProjectRoot',project.Root, ...
    'UrdfPath',fullfile(project.Root,'robot','URDF','urdf','URDF.urdf'),'Timestamp',datetime('now'),'TrainingStarted',false);
metadata.RoboticsSystemToolbox = toolbox_version('Robotics System Toolbox');
metadata.ReinforcementLearningToolbox = toolbox_version('Reinforcement Learning Toolbox');
fprintf('Progress 2 custom robot environment validation\n');
fprintf('MATLAB %s\nURDF %s\n',metadata.MatlabVersion,metadata.UrdfPath);
fprintf('Robotics System Toolbox %s; Reinforcement Learning Toolbox %s\n', ...
    metadata.RoboticsSystemToolbox,metadata.ReinforcementLearningToolbox);

robot=[]; cfg=[]; joints=[]; frameReport=struct();
try
    [robot,modelInfo]=load_progress2_robot();
    cfg=working_task_config(robot);
    joints=robot_joint_info(robot);
    assert(modelInfo.ArmDOF==7 && modelInfo.GripperDOF==2);
    assert(isequal(joints.JointNames(joints.ArmIndices),"joint"+(1:7)'));
    assert(isequal(joints.JointNames(joints.FingerIndices),["finger1_joint";"finger2_joint"]));
    assert(any(strcmp(robot.BodyNames,'link7')));
    assert(isequal(cfg.gripperPositions,[-0.036 0.036]));
    assert(all(isfinite([joints.ArmLower joints.ArmUpper])) && all(joints.ArmLower<joints.ArmUpper));
    modelReport=test_robot_model(robot,cfg,modelInfo);
    approvedBaseTransform = [1 0 0 0; 0 0 1 0; 0 -1 0 -0.3; 0 0 0 1];
    actualBaseTransform = task_frame_transform(robot);
    assert(max(abs(actualBaseTransform- approvedBaseTransform),[],'all')<1e-10, ...
        'Imported world_to_link0 transform differs from the approved configuration.');
    assert(all(cfg.reachableTargetSamples(1,:) >= cfg.box(:,1)') && ...
        all(cfg.reachableTargetSamples(1,:) <= cfg.box(:,2)'), ...
        'Provisional FK target is outside the fixed starter workspace box in link0.');
    assert(cfg.provisional.StartTargetDistanceM > cfg.posTol, ...
        'Provisional start-to-target separation is not greater than posTol.');
    frameReport=struct('TaskFrame','link0','ModelBase',robot.Base.Name, ...
        'WorldToLink0',actualBaseTransform,'WorkspaceBoxFrame','link0', ...
        'FrameEvidence','Starter robot-base convention; pre-change custom URDF root link0.', ...
        'StartTargetDistanceM',cfg.provisional.StartTargetDistanceM, ...
        'ObstacleProjectionFraction',cfg.provisional.ObstacleSegmentProjection, ...
        'ObstacleDistanceToStartTargetSegmentM',cfg.provisional.ObstacleSegmentClearanceM, ...
        'StartObstacleSurfaceClearanceM',cfg.provisional.StartObstacleClearanceM, ...
        'TargetObstacleSurfaceClearanceM',cfg.provisional.TargetObstacleClearanceM);
    results=add_result(results,'Reachable target and obstacle placement in link0 workspace','PASS', ...
        sprintf('target [%.4f %.4f %.4f] m; start-target %.4f m; sphere intersects segment at t=%.3f with %.4f m offset', ...
        cfg.reachableTargetSamples(1,:),cfg.provisional.StartTargetDistanceM, ...
        cfg.provisional.ObstacleSegmentProjection,cfg.provisional.ObstacleSegmentClearanceM));
    env=create_environment(robot,cfg);
    obsInfo=getObservationInfo(env); actInfo=getActionInfo(env);
    obsDimension=prod(obsInfo.Dimension); actionDimension=prod(actInfo.Dimension);
    assert(obsDimension==17 && actionDimension==7);
    initialObservation=reset(env);
    assert(numel(initialObservation)==obsDimension && all(isfinite(initialObservation)));
    results=add_result(results,'Approved base transform, custom robot, link7 FK and rlFunctionEnv','PASS', ...
        sprintf('7 arm + 2 gripper joints; observation=%d; action=%d; model=%s', ...
        obsDimension,actionDimension,modelInfo.ModelSource));
    save(fullfile(logDir,'robot_model_validation.mat'),'modelInfo','modelReport', ...
        'obsInfo','actInfo','initialObservation','metadata','cfg');
    fprintf('PASS model/environment: observation %d, action %d\n',obsDimension,actionDimension);
catch err
    modelReport=struct('Error',getReport(err,'extended','hyperlinks','off'));
    obsInfo=[];actInfo=[];initialObservation=[];
    results=add_result(results,'Robot import, joints, gripper, link7 FK and rlFunctionEnv','FAIL',modelReport.Error);
    fprintf('FAIL model/environment: %s\n',err.message);
end

limitReport=struct();obstacleReport=struct();selfReport=struct();gradedReport=struct();
sequence1Report=struct();sequence2Report=struct();randomReport=struct();caseGeneration=struct();
if ~isempty(robot) && ~isempty(cfg) && ~isempty(joints)
    try
        oldRng=rng;resetCleanup=onCleanup(@() rng(oldRng));
        rng(cfg.provisional.resetSeed,'twister');
        count=20;caseId=(1:count)';configurations=NaN(count,7);targets=NaN(count,3);
        limitValid=false(count,1);startWorkspaceValid=false(count,1);
        startWithinRanges=false(count,1);targetWithinRanges=false(count,1);
        targetReachable=false(count,1);stationarySphere=false(count,1);
        obstacleClearance=NaN(count,1);selfValid=false(count,1);selfCollision=false(count,1);
        obstacleValid=false(count,1);obstacleCollision=false(count,1);
        observationValid=false(count,1);attempts=zeros(count,1);caseError=strings(count,1);
        shared=struct('Robot',robot,'Config',cfg,'JointInfo',joints);
        for k=1:count
            try
                [obs,logged]=reset_environment(shared);
            catch err
                caseError(k)=string(err.message);
                continue;
            end
            arm=logged.Q(joints.ArmIndices);
            configurations(k,:)=arm;
            targets(k,:)=logged.Target;
            startWithinRanges(k)=all(arm >= cfg.startConfigRanges(:,1)' & ...
                arm <= cfg.startConfigRanges(:,2)');
            targetWithinRanges(k)=all(logged.Target >= cfg.targetXYZRanges(:,1)' & ...
                logged.Target <= cfg.targetXYZRanges(:,2)');
            targetReachable(k)=ismember(logged.Target,cfg.reachableTargetSamples,'rows');
            expectedPose=eye(4);
            expectedPose(1:3,4)=cfg.obstacleCenter(:);
            stationarySphere(k)=isa(logged.Obstacle,'collisionSphere') && ...
                isequal(logged.Obstacle.Pose,expectedPose) && logged.Obstacle.Radius==cfg.obstacleRadius;
            limitValid(k)=all(logged.Q(joints.ArmIndices)>=joints.ArmLower & ...
                logged.Q(joints.ArmIndices)<=joints.ArmUpper);
            startWorkspaceValid(k)=all(obs(8:10)'>=cfg.box(:,1)') && ...
                all(obs(8:10)'<=cfg.box(:,2)');
            s=check_robot_self_collision(robot,logged.Q);
            o=check_robot_obstacle_collision(robot,logged.Q,logged.Obstacle);
            if o.Valid
                obstacleSeparations=o.Separation(:,end);
                obstacleSeparations=obstacleSeparations(isfinite(obstacleSeparations));
                if ~isempty(obstacleSeparations), obstacleClearance(k)=min(obstacleSeparations); end
            end
            selfValid(k)=s.Valid;selfCollision(k)=s.Collision;
            obstacleCollision(k)=o.Collision;
            obstacleValid(k)=o.Valid && o.SelfCollision==s.Collision;
            expectedEE=getTransform(robot,logged.Q,cfg.eeName);
            expectedTaskEE=world_to_task_points(robot,expectedEE(1:3,4)');
            observationValid(k)=numel(obs)==17 && all(isfinite(obs)) && ...
                max(abs(obs(1:7)'-logged.Q(joints.ArmIndices)))<1e-12 && ...
                max(abs(obs(8:10)'-expectedTaskEE))<1e-12 && ...
                max(abs(obs(11:13)'-cfg.obstacleCenter))<1e-12 && ...
                max(abs(obs(14:16)'-logged.Target))<1e-12 && ...
                abs(obs(17)-cfg.obstacleRadius)<1e-12 && ...
                all(logged.Q(joints.FingerIndices)==cfg.gripperPositions);
            if isfield(logged,'ResetAttempts'),attempts(k)=logged.ResetAttempts;end
        end
        overallPass=limitValid & startWithinRanges & targetWithinRanges & targetReachable & ...
            startWorkspaceValid & stationarySphere & obstacleClearance>0 & selfValid & ...
            ~selfCollision & obstacleValid & ~obstacleCollision & observationValid;
        resetTable=table(caseId,configurations,targets,limitValid,startWithinRanges, ...
            targetWithinRanges,selfCollision,obstacleCollision,observationValid,overallPass, ...
            startWorkspaceValid,targetReachable,stationarySphere,obstacleClearance,selfValid, ...
            obstacleValid,attempts,caseError, ...
            'VariableNames',{'CaseID','InitialArmConfiguration','TargetXYZ','JointLimitsValid', ...
            'StartWithinConfigRanges','TargetWithinConfigRanges','SelfCollision', ...
            'ObstacleCollision','ObservationValid','OverallPass','StartWorkspaceValid', ...
            'TargetInReachableSamples','StationarySphere','ObstacleSurfaceClearanceM', ...
            'SelfCheckValid','ObstacleCheckValid','Attempts','ResetError'});
        writetable(resetTable,fullfile(tableDir,'provisional_reset_validation_20.csv'));
        allResetPass=all(overallPass);
        save(fullfile(logDir,'provisional_reset_validation_20.mat'),'resetTable','allResetPass');
        assert(allResetPass,'At least one generated reset configuration failed validation.');
        results=add_result(results,'20 independent valid resets','PASS', ...
            sprintf('%d/20 valid; range +/- %.3f rad',count,cfg.provisional.startHalfWidthRad));
        fprintf('PASS resets: %d/20\n',count);
    catch err
        results=add_result(results,'20 independent valid resets','FAIL',getReport(err,'extended','hyperlinks','off'));
        fprintf('FAIL resets: %s\n',err.message);
    end

    try
        clipCfg=cfg;clipCfg.startConfigRanges=[cfg.qReady(:) cfg.qReady(:)];
        clipCfg.reachableTargetSamples=cfg.reachableTargetSamples(1,:);
        clipEnv=create_environment(robot,clipCfg);obs0=reset(clipEnv);
        requested=[0.20 -0.30 0.12 -0.50 0.08 -0.07 1.00];
        expected=min(max(requested,-cfg.maxIncrement),cfg.maxIncrement);
        [obs1,envReward,envDone]=step(clipEnv,requested(:));
        measured=obs1(1:7)'-obs0(1:7)';
        assert(max(abs(measured-expected))<1e-10);
        shared=struct('Robot',robot,'Config',clipCfg,'JointInfo',joints);
        [~,logged0]=reset_environment(shared);
        [~,directReward,directDone,logged1]=step_environment(requested,logged0,shared);
        assert(isequal(logged1.History.RequestedAction(end,:),requested));
        assert(max(abs(logged1.History.Action(end,:)-expected))<1e-12);
        assert(all(logged1.Q(joints.FingerIndices)==cfg.gripperPositions));
        assert(all(isfinite([envReward directReward])));
        actionTable=table((1:7)',requested(:),expected(:),measured(:), ...
            'VariableNames',{'JointIndex','RequestedIncrementRad','AppliedIncrementRad','ObservedIncrementRad'});
        writetable(actionTable,fullfile(tableDir,'action_clipping_evidence.csv'));
        save(fullfile(logDir,'action_clipping_evidence.mat'),'requested','expected', ...
            'measured','logged0','logged1','envReward','directReward','envDone','directDone','actionTable');
        results=add_result(results,'Action clipping and closed gripper','PASS', ...
            sprintf('all 7 increments clipped to +/- %.3f rad',cfg.maxIncrement));
        fprintf('PASS action clipping\n');
    catch err
        results=add_result(results,'Action clipping and closed gripper','FAIL',getReport(err,'extended','hyperlinks','off'));
        fprintf('FAIL action clipping: %s\n',err.message);
    end

    try
        limitReport=test_joint_limit_termination(robot);
        assert(limitReport.IsDone && limitReport.Status=="joint_limit" && ...
            limitReport.History.JointLimitViolation(end));
        results=add_result(results,'Joint-limit termination','PASS', ...
            sprintf('joint %d; status=%s',limitReport.JointIndex,limitReport.Status));
        fprintf('PASS joint-limit termination\n');
    catch err
        limitReport=struct('Error',getReport(err,'extended','hyperlinks','off'));
        results=add_result(results,'Joint-limit termination','FAIL',limitReport.Error);
        fprintf('FAIL joint-limit termination: %s\n',err.message);
    end
    try
        obstacleReport=test_obstacle_collision_termination(robot);
        assert(obstacleReport.IsDone && obstacleReport.CollisionTerminated && ...
            obstacleReport.Status=="severe_collision" && ...
            obstacleReport.ObstacleCollision && ~obstacleReport.SelfCollision && ...
            obstacleReport.AppliedCollisionPenalty>0 && ...
            obstacleReport.SeverityEstimateM>0);
        results=add_result(results,'Obstacle collision termination','PASS', ...
            sprintf('step %d; pairs=%s; severity=%.4g m; penalty=%.4g; terminated', ...
            obstacleReport.CollisionStep,obstacleReport.CollisionPairs, ...
            obstacleReport.SeverityEstimateM,obstacleReport.AppliedCollisionPenalty));
        fprintf('PASS obstacle collision termination\n');
    catch err
        obstacleReport=struct('Error',getReport(err,'extended','hyperlinks','off'));
        results=add_result(results,'Obstacle collision termination','FAIL',obstacleReport.Error);
        fprintf('FAIL obstacle collision penalty and recovery: %s\n',err.message);
    end
    try
        selfReport=test_self_collision_termination(robot);
        assert(selfReport.IsDone && selfReport.CollisionTerminated && ...
            selfReport.Status=="severe_collision" && ...
            selfReport.SelfCollision && ~selfReport.ObstacleCollision && ...
            selfReport.AppliedCollisionPenalty>0 && ...
            selfReport.SeverityEstimateM>0);
        results=add_result(results,'Self collision termination','PASS', ...
            sprintf('step %d; pairs=%s; severity=%.4g m; penalty=%.4g; terminated', ...
            selfReport.CollisionStep,selfReport.CollisionPairs, ...
            selfReport.SeverityEstimateM,selfReport.AppliedCollisionPenalty));
        fprintf('PASS self collision termination\n');
    catch err
        selfReport=struct('Error',getReport(err,'extended','hyperlinks','off'));
        results=add_result(results,'Self collision termination','FAIL',selfReport.Error);
        fprintf('FAIL self collision penalty and recovery: %s\n',err.message);
    end

    try
        gradedReport=test_graded_collision_penalty(robot,cfg);
        assert(gradedReport.AllChecksPassed);
        results=add_result(results,'Graded penalty formula, limits, and pair mapping','PASS', ...
            sprintf('minor %.4g; severe %.4g; max %.4g; pairs mapped', ...
            gradedReport.MinorPenalty,gradedReport.SeverePenalty,gradedReport.MaximumPenalty));
        fprintf('PASS graded collision penalty and pair mapping\n');
    catch err
        gradedReport=struct('Error',getReport(err,'extended','hyperlinks','off'));
        results=add_result(results,'Graded penalty formula, limits, and pair mapping','FAIL',gradedReport.Error);
        fprintf('FAIL graded collision penalty: %s\n',err.message);
    end

    try
        shared=struct('Robot',robot,'Config',cfg,'JointInfo',joints);
        [~,log]=reset_environment(shared);
        assert(log.PreviousDistance > cfg.posTol);
        log.StepCount=cfg.maxSteps-2;
        [~,~,doneBefore,log]=step_environment(zeros(7,1),log,shared);
        [~,~,doneAt,log]=step_environment(zeros(7,1),log,shared);
        assert(~doneBefore && doneAt && log.Status=="time_limit" && ...
            log.StepCount==400 && abs(log.ElapsedTime-20)<1e-12);
        save(fullfile(logDir,'episode_limit_evidence.mat'),'log','doneBefore','doneAt');
        results=add_result(results,'400-step episode limit','PASS', ...
            'Zero action at steps 399 and 400; time_limit at 20 s.');
    catch err
        results=add_result(results,'400-step episode limit','FAIL', ...
            getReport(err,'extended','hyperlinks','off'));
    end

    try
        obstacle=collisionSphere(cfg.obstacleRadius);
        obstacle.Pose(1:3,4)=cfg.obstacleCenter(:);
        [routeActions,routeWaypoints,routeInfo]=find_collision_free_joint_route( ...
            robot,cfg.qReady,cfg.provisional.targetArmConfiguration,obstacle, ...
            cfg.provisional.routeSeed,2500);
        assert(routeInfo.Found && ~isempty(routeActions));
        sequenceCfg=cfg;
        sequenceCfg.startConfigRanges=[cfg.qReady(:) cfg.qReady(:)];
        sequenceCfg.reachableTargetSamples=cfg.reachableTargetSamples(1,:);
        sequenceCfg=prepare_task_config(robot,sequenceCfg);
        shared=struct('Robot',robot,'Config',sequenceCfg,'JointInfo',joints);
        oldRng=rng;sequenceCleanup=onCleanup(@() rng(oldRng));
        rng(cfg.provisional.routeSeed,'twister');
        [~,sequence1]=reset_environment(shared);
        initialDistance=sequence1.PreviousDistance;
        done=false;
        for k=1:size(routeActions,1)
            [~,~,done,sequence1]=step_environment(routeActions(k,:),sequence1,shared);
            if done,break;end
        end
        assert(sequence1.Status=="success" && done, ...
            'Obstacle-avoiding route did not reach the position-tolerance success condition.');
        sequence1Report=struct('Name','Obstacle-avoiding progress route', ...
            'Status',sequence1.Status,'InitialDistance',initialDistance, ...
            'FinalDistance',sequence1.History.Distance(end),'Waypoints',routeWaypoints, ...
            'Actions',routeActions,'RouteInfo',routeInfo,'History',sequence1.History, ...
            'ObstacleCenter',cfg.obstacleCenter,'ObstacleRadius',cfg.obstacleRadius);
        sequence2Report=limitReport;
        sequence2Report.Name='Joint-limit boundary failure';
        assert(sequence2Report.IsDone && sequence2Report.Status=="joint_limit");
        sequenceFigure=fullfile(figureDir,'handcrafted_action_sequences.png');
        if makePlots
            plot_handcrafted_sequences(sequence1Report,sequence2Report,sequenceFigure);
        end
        save(fullfile(logDir,'handcrafted_action_sequences.mat'), ...
            'sequence1Report','sequence2Report','routeInfo','routeWaypoints','routeActions');
        results=add_result(results,'Two deterministic action sequences','PASS', ...
            sprintf('route %d steps, %.4f m to %.4f m, success; boundary sequence joint_limit', ...
            size(routeActions,1),initialDistance,sequence1Report.FinalDistance));
        fprintf('PASS action sequences: route %d steps; boundary failure\n',size(routeActions,1));
    catch err
        sequence1Report=struct('Error',getReport(err,'extended','hyperlinks','off'));
        sequence2Report=limitReport;
        sequence2Report.Name='Joint-limit boundary failure';
        results=add_result(results,'Two deterministic action sequences','FAIL',sequence1Report.Error);
        fprintf('FAIL action sequences: %s\n',err.message);
    end

    if includeHeldOutBaseline
    try
        [caseSet,~,caseGeneration]=generate_provisional_evaluation_cases(robot,cfg);
        cachedPath=fullfile(logDir,'provisional_random_policy_30_cases.mat');
        reuseCached=false;
        if isfile(cachedPath)
            cached=load(cachedPath,'report');
            reuseCached=isfield(cached,'report') && cached.report.CaseCount==30 && ...
                cached.report.EvalSeed==cfg.evalSeed && ...
                cached.report.PolicySeed==cfg.provisional.evaluationPolicySeed && ...
                isequal(cached.report.CaseSet,caseSet);
        end
        if reuseCached
            randomReport=cached.report;
            fprintf('Reusing matching saved 30-case random-policy evaluation.\n');
        else
            randomReport=run_provisional_random_policy(robot,cfg,caseSet);
        end
        assert(randomReport.CaseCount==30 && all(isfinite(randomReport.TotalReturn)) && ...
            all(isfinite(randomReport.FinalPositionError)));
        results=add_result(results,'Random-policy baseline on 30 fixed cases','PASS', ...
            sprintf('success %.1f%%; mean return %.4f; std %.4f; mean length %.2f', ...
            100*randomReport.SuccessRate,randomReport.MeanReturn, ...
            randomReport.ReturnStandardDeviation,randomReport.MeanEpisodeLength));
        fprintf('PASS random baseline: %d cases, success %.1f%%, mean return %.4f\n', ...
            randomReport.CaseCount,100*randomReport.SuccessRate,randomReport.MeanReturn);
    catch err
        randomReport=struct('Error',getReport(err,'extended','hyperlinks','off'));
        caseGeneration=struct();
        results=add_result(results,'Random-policy baseline on 30 fixed cases','FAIL',randomReport.Error);
        fprintf('FAIL random baseline: %s\n',err.message);
    end
    else
        fprintf('SKIP random baseline: includeHeldOutBaseline=false; no evaluation cases were loaded.\n');
    end
end
statusTable=struct2table(results);
report=struct('Metadata',metadata,'Configuration',cfg,'Checks',statusTable, ...
    'AllRequiredChecksPassed',all(string(statusTable.Status)=="PASS"), ...
    'NoTrainingStarted',true,'HeldOutEvaluationCasesUsed',includeHeldOutBaseline, ...
    'GraphicsGenerated',makePlots, ...
    'TaskFrameReport',frameReport,'LogPath',logPath,'ResultsRoot',resultsRoot);
save(fullfile(logDir,'robot_environment_validation.mat'),'report','metadata', ...
    'modelReport','obsInfo','actInfo','initialObservation','limitReport', ...
    'obstacleReport','selfReport','gradedReport','sequence1Report','sequence2Report','randomReport', ...
    'caseGeneration','-v7.3');
writetable(statusTable,fullfile(tableDir,'robot_environment_test_summary.csv'));
disp(statusTable);
fprintf('Validation complete. All checks passed: %d. No training was started.\n', ...
    report.AllRequiredChecksPassed);
end

function versions=toolbox_version(productName)
v=ver;idx=find(strcmp({v.Name},productName),1);
if isempty(idx),versions='not installed';else,versions=v(idx).Version;end
end

function results=add_result(results,name,status,detail)
results(end+1)=struct('Test',string(name),'Status',string(status),'Detail',string(detail));
end

function plot_handcrafted_sequences(first,second,path)
fig=figure('Visible','off','Name','Handcrafted environment sequences');
tiledlayout(fig,2,4);items={first,second};
for r=1:2
    item=items{r};h=item.History;n=numel(h.Reward);step=(1:n)';
    nexttile;plot(step,h.Reward,'-o');xlabel('Step');ylabel('Reward');title(item.Name,'Interpreter','none');grid on;
    nexttile;plot(step,cumsum(h.Reward),'-o');xlabel('Step');ylabel('Cumulative reward');grid on;
    nexttile;stairs(step,double(h.IsDone),'-o');ylim([-0.1 1.1]);xlabel('Step');ylabel('Terminated');grid on;
    nexttile;plot(0:numel(h.Distance)-1,h.Distance,'-o');xlabel('Step');ylabel('Position error (m)');grid on;
end
exportgraphics(fig,path,'Resolution',150);close(fig);
end



