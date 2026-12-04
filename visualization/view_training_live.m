function viewer = view_training_live(runCfg,options)
%VIEW_TRAINING_LIVE Live custom-robot view and DDPG training metrics.
% UPDATE(logged,episode,totalSteps,stepReward,episodeReward,movingAverage,
% successRate,episodeLog,drawRobot) receives actual environment state.
if nargin<1 || isempty(runCfg), runCfg=ddpg_config(); end
if nargin<2 || isempty(options), options=struct(); end
if ~isfield(options,'Visible'), options.Visible='on'; end
if isfield(runCfg,'EnvironmentConfig')
    cfg=runCfg.EnvironmentConfig;
    label=runCfg.EnvironmentProvenance;
else
    cfg=runCfg;
    label='PROJECT ENVIRONMENT CONFIGURATION';
end
robot=load_progress2_robot();
joints=robot_joint_info(robot);
fig=figure('Name','Progress 2 | Live DDPG training','Color','w', ...
    'NumberTitle','off','Position',[80 80 1320 820],'Visible',options.Visible);
robotAx=axes('Parent',fig,'Position',[0.04 0.10 0.64 0.84]);
info=uicontrol(fig,'Style','text','Units','normalized','Position',[0.72 0.66 0.25 0.30], ...
    'HorizontalAlignment','left','BackgroundColor','w','FontName','Consolas', ...
    'FontSize',11,'String','Waiting for environment reset...');
rewardAx=axes('Parent',fig,'Position',[0.72 0.38 0.25 0.22]);
successAx=axes('Parent',fig,'Position',[0.72 0.09 0.25 0.22]);
lastChartEpisode=0;
q0=homeConfiguration(robot);
q0(joints.ArmIndices)=cfg.qReady;
q0(joints.FingerIndices)=cfg.gripperPositions;
render_robot(q0,cfg.reachableTargetSamples(1,:),cfg.obstacleCenter,cfg.obstacleRadius);
viewer=struct('Figure',fig,'RobotAxes',robotAx,'RewardAxes',rewardAx, ...
    'SuccessAxes',successAx,'Update',@update);

    function update(logged,episode,totalSteps,stepReward,episodeReward,movingAverage,successRate,episodeLog,drawRobot)
        if ~isgraphics(fig), return; end
        if nargin<9, drawRobot=true; end
        h=logged.History;
        if isempty(h.Distance), distance=logged.PreviousDistance; else, distance=h.Distance(end); end
        if isempty(h.Status), status=string(logged.Status); else, status=string(h.Status(end)); end
        collisionPairs=""; collisionSeverity=0; collisionPenalty=0; collisionValid=true;
        if ~isempty(h.CollidingBodyPairs)
            collisionPairs=string(h.CollidingBodyPairs(end));
            collisionSeverity=h.CollisionSeverityEstimateM(end);
            collisionPenalty=h.CollisionPenalty(end);
            collisionValid=h.CollisionDetectionValid(end);
        end
        if drawRobot
            render_robot(logged.Q,logged.Target,logged.ObstacleCenter, ...
                logged.Config.obstacleRadius,collisionPairs);
        end
        if isempty(episodeLog), collisionText='none recorded';
        else
            last=episodeLog(end);
            collisionText=sprintf('self=%d, obstacle=%d, limit=%d', ...
                last.SelfCollision,last.ObstacleCollision,last.JointLimitViolation);
        end
        set(info,'String',sprintf(['%s\nEpisode: %d\nStep: %d\nTotal training steps: %d\n' ...
            'Target distance: %.4f m\nStep reward: %.4f\nEpisode reward: %.4f\n' ...
            'Moving average (%d): %.4f\nSuccess rate: %.1f%%\nStatus: %s\n' ...
            'Last episode collision: %s\nCurrent collision pairs: %s\n' ...
            'Severity estimate: %.4g m | penalty: %.4g | detector valid: %d'], ...
            label,episode,logged.StepCount,totalSteps,distance,stepReward,episodeReward, ...
            runCfg.MovingAverageWindow,movingAverage,100*successRate,char(status), ...
            collisionText,char(collisionPairs),collisionSeverity,collisionPenalty,collisionValid));
        if ~isempty(episodeLog) && episodeLog(end).EpisodeNumber>lastChartEpisode
            episodes=[episodeLog.EpisodeNumber];
            rewards=[episodeLog.TotalReward];
            averages=[episodeLog.MovingAverageReward];
            rates=[episodeLog.SuccessRate];
            cla(rewardAx); plot(rewardAx,episodes,rewards,'Color',[0.65 0.72 0.88]); hold(rewardAx,'on');
            plot(rewardAx,episodes,averages,'b-','LineWidth',1.6); hold(rewardAx,'off');
            grid(rewardAx,'on'); xlabel(rewardAx,'Episode'); ylabel(rewardAx,'Reward');
            legend(rewardAx,{'Episode','Moving average'},'Location','best');
            cla(successAx); plot(successAx,episodes,100*rates,'g-','LineWidth',1.6);
            ylim(successAx,[0 100]); grid(successAx,'on');
            xlabel(successAx,'Episode'); ylabel(successAx,'Success rate (%)');
            lastChartEpisode=episodeLog(end).EpisodeNumber;
        end
        drawnow limitrate;
    end

    function render_robot(q,target,obstacleCenter,obstacleRadius,collisionPairs)
        if ~isgraphics(robotAx), return; end
        if nargin<5, collisionPairs=""; end
        q=double(q(:)');
        if numel(q)~=numel(homeConfiguration(robot))
            error('Progress2:ViewerConfigurationSize','Expected nine actual custom-robot joint values.');
        end
        q(joints.FingerIndices)=cfg.gripperPositions;
        cla(robotAx);
        show(robot,q,'Parent',robotAx,'Visuals','on','Collisions','off', ...
            'Frames','on','PreservePlot',false,'FastUpdate',false);
        hold(robotAx,'on');
        [sx,sy,sz]=sphere(24);
        targetWorld=task_to_world_points(robot,target);
        obstacleWorld=task_to_world_points(robot,obstacleCenter);
        surf(robotAx,obstacleWorld(1)+obstacleRadius*sx, ...
            obstacleWorld(2)+obstacleRadius*sy,obstacleWorld(3)+obstacleRadius*sz, ...
            'FaceColor',[0.88 0.18 0.12],'EdgeColor','none','FaceAlpha',0.40);
        scatter3(robotAx,targetWorld(1),targetWorld(2),targetWorld(3),100,[0.05 0.68 0.20], ...
            'filled','Marker','pentagram');
        mark_colliding_bodies(q,collisionPairs);
        TWorldLink0=task_frame_transform(robot); origin=TWorldLink0(1:3,4);
        R=TWorldLink0(1:3,1:3); scale=0.10;
        quiver3(robotAx,origin(1),origin(2),origin(3),scale*R(1,1),scale*R(2,1),scale*R(3,1),0,'Color',[0.85 0.1 0.1],'LineWidth',2);
        quiver3(robotAx,origin(1),origin(2),origin(3),scale*R(1,2),scale*R(2,2),scale*R(3,2),0,'Color',[0.1 0.6 0.1],'LineWidth',2);
        quiver3(robotAx,origin(1),origin(2),origin(3),scale*R(1,3),scale*R(2,3),scale*R(3,3),0,'Color',[0.1 0.2 0.9],'LineWidth',2);
        text(robotAx,origin(1),origin(2),origin(3),' link0 task frame','FontWeight','bold');
        hold(robotAx,'off'); axis(robotAx,'equal'); grid(robotAx,'on'); view(robotAx,135,24);
        worldBox=task_frame_box_world_corners(robot,cfg.box);
        robotPoints=zeros(numel(robot.BodyNames)+1,3);
for bodyIndex=1:numel(robot.BodyNames)
    TBody=getTransform(robot,q,robot.BodyNames{bodyIndex});
    robotPoints(bodyIndex+1,:)=TBody(1:3,4)';
end
robotPoints(1,:)=[0 0 0]; % imported rigidBodyTree world-root origin
scenePoints=[worldBox; obstacleWorld; targetWorld; robotPoints]; pad=0.15;
        xlim(robotAx,[min(scenePoints(:,1))-pad,max(scenePoints(:,1))+pad]);
        ylim(robotAx,[min(scenePoints(:,2))-pad,max(scenePoints(:,2))+pad]);
        zlim(robotAx,[min(scenePoints(:,3))-pad,max(scenePoints(:,3))+pad]);
        xlabel(robotAx,'World X (m)'); ylabel(robotAx,'World Y (m)'); zlabel(robotAx,'World Z (m)');
        title(robotAx,'Custom 7-DOF robot | link7');
    end

    function mark_colliding_bodies(q,collisionPairs)
        % Red markers identify colliding link frames; exact contact points are
        % not available from R2023a checkCollision's NaN separation entries.
        if strlength(string(collisionPairs))==0, return; end
        pairList=split(string(collisionPairs),";");
        bodyList=strings(0,1);
        for pairIndex=1:numel(pairList)
            names=split(pairList(pairIndex),"|");
            bodyList=[bodyList;names(:)]; %#ok<AGROW>
        end
        bodyList=unique(bodyList);
        for bodyIndex=1:numel(robot.BodyNames)
            if any(bodyList==string(robot.BodyNames{bodyIndex}))
                TBody=getTransform(robot,q,robot.BodyNames{bodyIndex});
                point=TBody(1:3,4);
                scatter3(robotAx,point(1),point(2),point(3),95,[0.95 0.02 0.02], ...
                    'filled','Marker','o','MarkerEdgeColor','w','LineWidth',0.8);
            end
        end
    end
end

