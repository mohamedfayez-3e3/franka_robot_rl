function env = create_environment(robot, cfg, stepObserver)
%CREATE_ENVIRONMENT Build the seven-action continuous RL environment.
% Optional stepObserver(event,episode,logged,reward,totalSteps) is a
% read-only visualization/logging hook; it does not change transitions.
if nargin < 3, stepObserver = []; end
cfg = prepare_task_config(robot, cfg);
joints = robot_joint_info(robot);
obsInfo = rlNumericSpec([17 1], 'LowerLimit', -inf(17,1), 'UpperLimit', inf(17,1));
obsInfo.Name = 'Arm state, link0-frame end-effector/obstacle/target, radius';
actInfo = rlNumericSpec([7 1], 'LowerLimit', -cfg.maxIncrement*ones(7,1), ...
    'UpperLimit', cfg.maxIncrement*ones(7,1));
actInfo.Name = 'Seven arm joint increments';
shared = struct('Robot', robot, 'Config', cfg, 'JointInfo', joints);
episodeCount = 0;
totalSteps = 0;
env = rlFunctionEnv(obsInfo, actInfo, @step_callback, @reset_callback);

    function [observation, reward, isDone, loggedOut] = step_callback(action, loggedIn)
        [observation,reward,isDone,loggedOut] = ...
            step_environment(action,loggedIn,shared);
        totalSteps = totalSteps + 1;
        if ~isempty(stepObserver)
            stepObserver('step',episodeCount,loggedOut,reward,totalSteps);
        end
    end

    function [observation, loggedOut] = reset_callback()
        [observation,loggedOut] = reset_environment(shared);
        episodeCount = episodeCount + 1;
        if ~isempty(stepObserver)
            stepObserver('reset',episodeCount,loggedOut,0,totalSteps);
        end
    end
end
