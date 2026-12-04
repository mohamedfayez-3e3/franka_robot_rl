function report = test_graded_collision_penalty(robot,cfg)
%TEST_GRADED_COLLISION_PENALTY Verify formula, policy, and pair diagnostics.
if nargin<1 || isempty(robot), robot=load_progress2_robot(); end
if nargin<2 || isempty(cfg), cfg=provisional_test_config(robot); end
joints=robot_joint_info(robot);

% Pure formula checks: no contact, a one-pair minor contact, increasing
% severity, and the configured maximum bound.
noCollision=calculate_collision_penalty(false,0,cfg);
minor=calculate_collision_penalty(true,cfg.collisionTolerance,cfg);
moderate=calculate_collision_penalty(true,5*cfg.collisionTolerance,cfg);
severe=calculate_collision_penalty(true,50*cfg.collisionTolerance,cfg);
maximum=calculate_collision_penalty(true,1e6*cfg.collisionTolerance,cfg);
assert(noCollision==0);
assert(minor>0 && minor<0.1*cfg.collisionPenaltyMax);
assert(moderate>minor && severe>moderate && maximum>=severe && maximum<=cfg.collisionPenaltyMax);

% The selected penalty policy continues after a minor collision. An optional
% configured severe threshold provides a separately testable safety policy.
[~,minorStatus]=calculate_reward(0.2,0.21,true,cfg.collisionTolerance, ...
    false,true,1,cfg);
assert(minorStatus=="running");
severeCfg=cfg; severeCfg.collisionTerminationSeverity=cfg.collisionTolerance;
[~,severeStatus]=calculate_reward(0.2,0.21,true,cfg.collisionTolerance, ...
    false,true,1,severeCfg);
assert(severeStatus=="severe_collision");
[~,invalidStatus]=calculate_reward(0.2,0.21,false,NaN,false,false,1,cfg);
assert(invalidStatus=="invalid_geometry");

% Known custom-robot self-contact fixture must map to link5|link7.
armBefore=[-1.72476853 -0.9837259254 0.2744501972 -0.6171816895 ...
    0.826679751 2.235974006 -0.1306024907];
qSelf=homeConfiguration(robot);
qSelf(joints.ArmIndices)=armBefore;
qSelf(joints.ArmIndices(6))=qSelf(joints.ArmIndices(6))+0.01;
qSelf(joints.FingerIndices)=cfg.gripperPositions;
self=check_robot_self_collision(robot,qSelf);
assert(self.Valid && self.Collision && any(self.CollisionPairs=="link5|link7"));

% A fixed sphere at link7 FK verifies the separate robot/obstacle mapping.
safeArm=find_test_collision_free_configuration(robot,7079);
qObstacle=homeConfiguration(robot);
qObstacle(joints.ArmIndices)=safeArm;
qObstacle(joints.FingerIndices)=cfg.gripperPositions;
Tee=getTransform(robot,qObstacle,cfg.eeName);
obstacle=collisionSphere(0.03);
obstacle.Pose(1:3,4)=world_to_task_points(robot,Tee(1:3,4)');
world=check_robot_obstacle_collision(robot,qObstacle,obstacle);
assert(world.Valid && world.Collision && ~world.SelfCollision);
assert(~isempty(world.ObstacleCollisionPairs));
for k=1:numel(world.ObstacleCollisionPairs)
    fields=split(world.ObstacleCollisionPairs(k),"|");
    assert(numel(fields)==2 && fields(2)=="obstacle" && ...
        any(string(robot.BodyNames)==fields(1)));
end
safeSelf=check_robot_self_collision(robot,qObstacle);
estimate=estimate_collision_severity(safeSelf,world,cfg);
assert(estimate.Valid && estimate.Collision && estimate.SeverityEstimateM>0);
bad=safeSelf; bad.Valid=false;
invalidEstimate=estimate_collision_severity(bad,world,cfg);
assert(~invalidEstimate.Valid && ~invalidEstimate.Collision);

report=struct('AllChecksPassed',true,'NoCollisionPenalty',noCollision, ...
    'MinorPenalty',minor,'ModeratePenalty',moderate,'SeverePenalty',severe, ...
    'MaximumPenalty',maximum, ...
    'SelfCollisionPairs',self.CollisionPairs, ...
    'ObstacleCollisionPairs',world.ObstacleCollisionPairs, ...
    'ObstacleSeverityEstimateM',estimate.SeverityEstimateM, ...
    'MinorStatus',minorStatus,'SevereStatus',severeStatus, ...
    'InvalidGeometryStatus',invalidStatus, ...
    'PenetrationDepthMeasured',false);
end
