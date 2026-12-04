function viewer = view_robot_environment(cfg, options)
%VIEW_ROBOT_ENVIRONMENT Open the custom Progress 2 robot viewer.
% VIEWER = VIEW_ROBOT_ENVIRONMENT() opens the explicitly provisional test scene.
% VIEWER.Update(q,episode,step,distance,reward,episodeReturn) displays a
% recorded nine-joint configuration. VIEWER.UpdateLogged(logged,...) consumes
% the actual reset/step state, target and obstacle returned by the environment.
if nargin < 1, cfg = []; end
if nargin < 2 || isempty(options), options = struct(); end
if isempty(cfg)
    cfg = provisional_test_config();
    isProvisional = true;
else
    robot0 = load_progress2_robot();
    cfg = prepare_task_config(robot0,cfg);
    isProvisional = isfield(cfg,'provenance') && ...
        ((isfield(cfg.provenance,'provisionalFields') && ~isempty(cfg.provenance.provisionalFields)) || ...
        (isfield(cfg.provenance,'configurationLabel') && ...
        contains(string(cfg.provenance.configurationLabel),'PROVISIONAL','IgnoreCase',true)) || ...
        (isfield(cfg.provenance,'configurationLabel') && ...
        contains(string(cfg.provenance.configurationLabel),'WORKING DRAFT','IgnoreCase',true)));
end
robot = load_progress2_robot();
joints = robot_joint_info(robot);
if ~isfield(options,'Visible'), options.Visible = 'on'; end
fig = figure('Name','Progress 2 | Custom Robot Environment', ...
    'Color','w','NumberTitle','off','Visible',options.Visible);
ax = axes('Parent',fig,'Position',[0.04 0.08 0.72 0.86]);
status = uicontrol(fig,'Style','text','Units','normalized', ...
    'Position',[0.78 0.55 0.20 0.38],'HorizontalAlignment','left', ...
    'BackgroundColor','w','FontName','Consolas','FontSize',11, ...
    'String','Preparing scene...');
if isProvisional, provenanceText='CONFIG: PROVISIONAL TEST VALUES';
else, provenanceText='CONFIG: supplied project configuration'; end
q0=homeConfiguration(robot);
q0(joints.ArmIndices)=cfg.qReady;
q0(joints.FingerIndices)=cfg.gripperPositions;
render(q0,0,0,NaN,0,0);
viewer=struct('Figure',fig,'Axes',ax,'Robot',robot,'Config',cfg, ...
    'IsProvisional',isProvisional,'Update',@render,'UpdateLogged',@render_logged);

    function render_logged(logged,episode,reward,episodeReturn)
        if isempty(logged.History.Distance)
            distance=logged.PreviousDistance; step=logged.StepCount;
        else
            distance=logged.History.Distance(end); step=logged.StepCount;
        end
        collisionPairs=""; severity=0; penalty=0; detectionValid=true;
        if ~isempty(logged.History.CollidingBodyPairs)
            collisionPairs=string(logged.History.CollidingBodyPairs(end));
            severity=logged.History.CollisionSeverityEstimateM(end);
            penalty=logged.History.CollisionPenalty(end);
            detectionValid=logged.History.CollisionDetectionValid(end);
        end
        if isempty(logged.History.Reward), reward=0; end
        render(logged.Q,episode,step,distance,reward,episodeReturn, ...
            logged.Target,logged.ObstacleCenter,logged.Config.obstacleRadius, ...
            collisionPairs,severity,penalty,detectionValid);
    end

    function render(q,episode,step,distance,reward,episodeReturn,varargin)
        if ~isgraphics(fig), return; end
        q=double(q(:)');
        if numel(q)~=numel(homeConfiguration(robot))
            error('Progress2:ViewerConfigurationSize', ...
                'Viewer needs all 9 actual joint positions in rigidBodyTree order.');
        end
        targetTask=cfg.reachableTargetSamples(1,:);
        obstacleTask=cfg.obstacleCenter; obstacleRadius=cfg.obstacleRadius;
        if numel(varargin)>=1 && ~isempty(varargin{1}), targetTask=varargin{1}; end
        if numel(varargin)>=2 && ~isempty(varargin{2}), obstacleTask=varargin{2}; end
        if numel(varargin)>=3 && ~isempty(varargin{3}), obstacleRadius=varargin{3}; end
        collisionPairs=""; severity=0; penalty=0; detectionValid=true;
        if numel(varargin)>=4 && ~isempty(varargin{4}), collisionPairs=string(varargin{4}); end
        if numel(varargin)>=5 && ~isempty(varargin{5}), severity=varargin{5}; end
        if numel(varargin)>=6 && ~isempty(varargin{6}), penalty=varargin{6}; end
        if numel(varargin)>=7 && ~isempty(varargin{7}), detectionValid=varargin{7}; end
        target=task_to_world_points(robot,targetTask);
        obstacleCenter=task_to_world_points(robot,obstacleTask);
        q(joints.FingerIndices)=cfg.gripperPositions;
        cla(ax);
        show(robot,q,'Parent',ax,'Visuals','on','Collisions','off', ...
            'Frames','on','PreservePlot',false,'FastUpdate',false);
        hold(ax,'on');
        [sx,sy,sz]=sphere(28);
        surf(ax,obstacleCenter(1)+obstacleRadius*sx, ...
            obstacleCenter(2)+obstacleRadius*sy,obstacleCenter(3)+obstacleRadius*sz, ...
            'FaceColor',[0.88 0.20 0.16],'EdgeColor','none','FaceAlpha',0.42);
        scatter3(ax,target(1),target(2),target(3),100,[0.08 0.68 0.22], ...
            'filled','Marker','pentagram');
        mark_colliding_bodies(q,collisionPairs);
        % Show the actual link0 task-frame axes in the world-rendered scene.
        TWorldLink0=task_frame_transform(robot); origin=TWorldLink0(1:3,4);
        R=TWorldLink0(1:3,1:3); scale=0.10;
        quiver3(ax,origin(1),origin(2),origin(3),scale*R(1,1),scale*R(2,1),scale*R(3,1),0,'Color',[0.85 0.1 0.1],'LineWidth',2,'MaxHeadSize',0.6);
        quiver3(ax,origin(1),origin(2),origin(3),scale*R(1,2),scale*R(2,2),scale*R(3,2),0,'Color',[0.1 0.6 0.1],'LineWidth',2,'MaxHeadSize',0.6);
        quiver3(ax,origin(1),origin(2),origin(3),scale*R(1,3),scale*R(2,3),scale*R(3,3),0,'Color',[0.1 0.25 0.9],'LineWidth',2,'MaxHeadSize',0.6);
        text(ax,origin(1),origin(2),origin(3),'  link0 task frame','FontWeight','bold','Color',[0.1 0.1 0.1]);
        hold(ax,'off');
        worldBox=task_frame_box_world_corners(robot,cfg.box);
        robotPoints=zeros(numel(robot.BodyNames)+1,3);
for bodyIndex=1:numel(robot.BodyNames)
    TBody=getTransform(robot,q,robot.BodyNames{bodyIndex});
    robotPoints(bodyIndex+1,:)=TBody(1:3,4)';
end
robotPoints(1,:)=[0 0 0]; % imported rigidBodyTree world-root origin
scenePoints=[worldBox; obstacleCenter; target; robotPoints];
        pad=0.15;
        xlim(ax,[min(scenePoints(:,1))-pad,max(scenePoints(:,1))+pad]);
        ylim(ax,[min(scenePoints(:,2))-pad,max(scenePoints(:,2))+pad]);
        zlim(ax,[min(scenePoints(:,3))-pad,max(scenePoints(:,3))+pad]);
        axis(ax,'equal'); grid(ax,'on'); view(ax,135,24);
        xlabel(ax,'World X (m)'); ylabel(ax,'World Y (m)'); zlabel(ax,'World Z (m)');
        if isfinite(distance), distanceText=sprintf('%.4f m',distance); else, distanceText='n/a'; end
        if ~isfinite(reward), rewardText='n/a'; else, rewardText=sprintf('%.4f',reward); end
        set(status,'String',sprintf(['%s\nEpisode: %d\nStep: %d\nTarget distance: %s\n' ...
            'Step reward: %s\nEpisode return: %.4f\nCollision pairs: %s\n' ...
            'Severity estimate: %.4g m\nApplied penalty: %.4g\nDetector valid: %d\n\n' ...
            'Green: target\nRed sphere: obstacle\nRed link marker: colliding body'], ...
            provenanceText,episode,step,distanceText,rewardText,episodeReturn, ...
            char(collisionPairs),severity,penalty,detectionValid));
        title(ax,'Custom 7-DOF robot | link7 target');
        drawnow limitrate;
    end

    function mark_colliding_bodies(q,collisionPairs)
        if strlength(string(collisionPairs))==0, return; end
        pairList=split(string(collisionPairs),";"); bodyList=strings(0,1);
        for pairIndex=1:numel(pairList)
            names=split(pairList(pairIndex),"|"); bodyList=[bodyList;names(:)]; %#ok<AGROW>
        end
        bodyList=unique(bodyList);
        for bodyIndex=1:numel(robot.BodyNames)
            if any(bodyList==string(robot.BodyNames{bodyIndex}))
                TBody=getTransform(robot,q,robot.BodyNames{bodyIndex}); point=TBody(1:3,4);
                scatter3(ax,point(1),point(2),point(3),95,[0.95 0.02 0.02], ...
                    'filled','Marker','o','MarkerEdgeColor','w','LineWidth',0.8);
            end
        end
    end
end
