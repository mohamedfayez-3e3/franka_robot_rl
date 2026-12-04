function report = play_trained_episode(agentFile,varargin)
%PLAY_TRAINED_EPISODE Simulate a saved DDPG policy in the real environment.
% Actions come from the trained agent. The actual environment LoggedSignals
% are rendered after every transition; exploration is explicitly disabled.
p=inputParser;
addParameter(p,'Visualize',true,@(x)islogical(x)&&isscalar(x));
addParameter(p,'SaveVideo',false,@(x)islogical(x)&&isscalar(x));
addParameter(p,'VideoFile','',@(x)ischar(x)||isstring(x));
addParameter(p,'Seed',42023,@(x)isnumeric(x)&&isscalar(x)&&isfinite(x));
parse(p,varargin{:}); opt=p.Results;
if opt.SaveVideo && ~opt.Visualize
    error('Progress2:VideoNeedsVisualization','Set Visualize=true to record rendered video frames.');
end
if nargin<1 || strlength(string(agentFile))==0
    error('Progress2:AgentFileRequired','Supply the path to a saved ddpg_agent.mat file.');
end
project=setup_project();
addpath(fullfile(project.Root,'training'));
addpath(fullfile(project.Root,'visualization'));
agentFile=char(agentFile);
if ~isfile(agentFile), error('Progress2:AgentFileNotFound','Agent file not found: %s',agentFile); end
saved=load(agentFile,'agent','configSnapshot');
if ~isfield(saved,'agent') || ~isfield(saved,'configSnapshot')
    error('Progress2:InvalidAgentFile','File must contain agent and configSnapshot.');
end
agent=saved.agent;
cfg=saved.configSnapshot.EnvironmentConfig;
robot=load_progress2_robot();
cfg=prepare_task_config(robot,cfg);
agent.UseExplorationPolicy=false;
rng(opt.Seed,'twister');

if opt.Visualize, viewer=view_robot_environment(cfg); else, viewer=[]; end
video=[]; videoPath='';
if opt.SaveVideo
    if strlength(string(opt.VideoFile))==0
        [folder,~,~]=fileparts(agentFile);
        videoPath=fullfile(folder,'playback_episode.mp4');
    else
        videoPath=char(opt.VideoFile);
    end
    video=VideoWriter(videoPath,'MPEG-4');
    open(video);
end
episodeLog=struct('Episode',{},'Step',{},'Reward',{},'EpisodeReturn',{}, ...
    'Distance',{},'Status',{},'CollidingBodyPairs',{}, ...
    'CollisionSeverityEstimateM',{},'CollisionPenalty',{},'CollisionDetectionValid',{});
env=create_environment(robot,cfg,@playback_observer);
simOptions=rlSimulationOptions('MaxSteps',cfg.maxSteps, ...
    'NumSimulations',1,'UseParallel',false,'StopOnError','on');
% This invokes the saved policy against the actual rlFunctionEnv callbacks.
try
    sim(env,agent,simOptions);
catch playbackError
    close_video();
    rethrow(playbackError);
end
close_video();
if isempty(episodeLog)
    error('Progress2:PlaybackNoTransitions','The environment simulation produced no transition callbacks.');
end
logTable=struct2table(episodeLog);
outputFolder=fileparts(agentFile);
writetable(logTable,fullfile(outputFolder,'playback_episode.csv'));
report=struct('AgentFile',agentFile,'ExplorationDisabled',true, ...
    'PlaybackSeed',opt.Seed,'Steps',episodeLog(end).Step, ...
    'EpisodeReturn',episodeLog(end).EpisodeReturn, ...
    'FinalDistance',episodeLog(end).Distance,'TerminationStatus',episodeLog(end).Status, ...
    'VideoFile',videoPath,'LogFile',fullfile(outputFolder,'playback_episode.csv'));
save(fullfile(outputFolder,'playback_episode.mat'),'report','episodeLog','logTable');
fprintf('Playback: %d steps, return %.4f, final distance %.4f m, status %s.\n', ...
    report.Steps,report.EpisodeReturn,report.FinalDistance,report.TerminationStatus);

    function playback_observer(event,episode,logged,reward,~)
        if strcmp(event,'reset')
            episodeLog(end+1)=struct('Episode',episode,'Step',0,'Reward',0, ...
                'EpisodeReturn',0,'Distance',logged.PreviousDistance, ...
                'Status',string(logged.Status),'CollidingBodyPairs',"", ...
                'CollisionSeverityEstimateM',0,'CollisionPenalty',0, ...
                'CollisionDetectionValid',true);
            if opt.Visualize, viewer.UpdateLogged(logged,episode,0,0); end
            return;
        end
        h=logged.History;
        currentReturn=sum(h.Reward);
        collisionPairs=string(h.CollidingBodyPairs(end));
        episodeLog(end+1)=struct('Episode',episode,'Step',logged.StepCount, ...
            'Reward',reward,'EpisodeReturn',currentReturn,'Distance',h.Distance(end), ...
            'Status',string(logged.Status),'CollidingBodyPairs',collisionPairs, ...
            'CollisionSeverityEstimateM',h.CollisionSeverityEstimateM(end), ...
            'CollisionPenalty',h.CollisionPenalty(end), ...
            'CollisionDetectionValid',h.CollisionDetectionValid(end));
        if opt.Visualize
            viewer.UpdateLogged(logged,episode,reward,currentReturn);
        end
        if opt.SaveVideo
            if ~opt.Visualize
                error('Progress2:VideoNeedsVisualization','Set Visualize=true to record rendered video frames.');
            end
            writeVideo(video,getframe(viewer.Figure));
        end
    end

    function close_video()
        if ~isempty(video)
            try
                close(video);
            catch
            end
        end
    end
end


