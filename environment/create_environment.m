function env = create_environment(robot, cfg, stepObserver, stepBudget, timingObserver)
%CREATE_ENVIRONMENT Build the seven-action continuous RL environment.
% Optional stepObserver(event,episode,logged,reward,totalSteps) is a
% read-only visualization/logging hook; it does not change transitions.
% Optional timingObserver(seconds) measures each reset and step separately.
if nargin < 3, stepObserver = []; end
if nargin < 4, stepBudget = Inf; end
if nargin < 5, timingObserver = []; end
validateattributes(stepBudget,{'numeric'},{'scalar','positive'});
if isfinite(stepBudget) && stepBudget ~= floor(stepBudget)
    error('Progress3:InvalidStepBudget','The step budget must be an integer.');
end
cfg = prepare_task_config(robot, cfg);
joints = robot_joint_info(robot);
obsInfo = rlNumericSpec([17 1], 'LowerLimit', -inf(17,1), 'UpperLimit', inf(17,1));
obsInfo.Name = 'Arm state, link0-frame end-effector/obstacle/target, radius';
actInfo = rlNumericSpec([7 1], 'LowerLimit', -cfg.maxIncrement*ones(7,1), ...
    'UpperLimit', cfg.maxIncrement*ones(7,1));
actInfo.Name = 'Seven arm joint increments';
% link0 is fixed relative to the base of this robot.
shared = struct('Robot', robot, 'Config', cfg, 'JointInfo', joints, ...
    'TaskFrameTransform',task_frame_transform(robot));
episodeCount = 0;
totalSteps = 0;
initializing = true;
env = rlFunctionEnv(obsInfo, actInfo, @step_callback, @reset_callback);
initializing = false;

    function [observation, reward, isDone, loggedOut] = step_callback(action, loggedIn)
        if totalSteps >= stepBudget
            error('Progress3:StepBudgetExceeded','The environment step budget is exhausted.');
        end
        if ~isempty(timingObserver), timer = tic; end
        [observation,reward,isDone,loggedOut] = ...
            step_environment(action,loggedIn,shared);
        if initializing && isfinite(stepBudget), return; end
        if ~isempty(timingObserver), timingObserver(toc(timer)); end
        totalSteps = totalSteps + 1;
        if totalSteps == stepBudget && ~isDone
            isDone = true;
            loggedOut.Status = "stage_budget";
            loggedOut.History.Status(end) = loggedOut.Status;
            loggedOut.History.IsDone(end) = true;
        end
        if ~isempty(stepObserver)
            stepObserver('step',episodeCount,loggedOut,reward,totalSteps);
        end
    end

    function [observation, loggedOut] = reset_callback()
        if ~isempty(timingObserver), timer = tic; end
        [observation,loggedOut] = reset_environment(shared);
        if initializing && isfinite(stepBudget), return; end
        if ~isempty(timingObserver), timingObserver(toc(timer)); end
        episodeCount = episodeCount + 1;
        if ~isempty(stepObserver)
            stepObserver('reset',episodeCount,loggedOut,0,totalSteps);
        end
    end
end
