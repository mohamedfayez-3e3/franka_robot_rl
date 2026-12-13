function report = test_graded_collision_penalty(robot,cfg)
%TEST_GRADED_COLLISION_PENALTY Verify graded reward and collision termination.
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

% Old saved configs may contain a severity threshold. Contact is terminal
% even when that legacy field is present and set to Inf.
legacyCfg=cfg;
legacyCfg.collisionTerminationSeverity=Inf;
[~,legacyStatus]=calculate_reward(0.01,0.21,true,cfg.collisionTolerance, ...
    false,true,1,legacyCfg);
[~,terminationStatus]=calculate_reward(0.2,0.21,true,cfg.collisionTolerance, ...
    false,true,1,cfg);
assert(legacyStatus=="severe_collision" && terminationStatus=="severe_collision");
[~,invalidStatus]=calculate_reward(0.01,0.21,false,NaN,false,false,1,cfg);
assert(invalidStatus=="invalid_geometry");
[~,successStatus]=calculate_reward(cfg.posTol,0.21,false,0,false,true,1,cfg);
[~,beforeLimit]=calculate_reward(0.2,0.21,false,0,false,true,cfg.maxSteps-1,cfg);
[~,atLimit]=calculate_reward(0.2,0.21,false,0,false,true,cfg.maxSteps,cfg);
assert(successStatus=="success" && beforeLimit=="running" && atLimit=="time_limit");

% Updated custom-URDF self-contact fixture must map to link5|link7.
armBefore=[-1.3050820838 1.0238710776 2.3995996225 0.0174588419 ...
    2.7210001032 -1.6874816357 -2.2346783865];
armAfter=armBefore;
armAfter(6)=armAfter(6)-0.01;
qSelf=homeConfiguration(robot);
qSelf(joints.ArmIndices)=armAfter;
qSelf(joints.FingerIndices)=cfg.gripperPositions;
self=check_robot_self_collision(robot,qSelf);
assert(self.Valid && self.Collision && any(self.CollisionPairs=="link5|link7"));

% A fixed sphere at link7 FK verifies separate robot/obstacle collision mapping.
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
    'MaximumPenalty',maximum,'LegacyThresholdStatus',legacyStatus, ...
    'TerminationStatus',terminationStatus, ...
    'SelfCollisionPairs',self.CollisionPairs, ...
    'ObstacleCollisionPairs',world.ObstacleCollisionPairs, ...
    'ObstacleSeverityEstimateM',estimate.SeverityEstimateM, ...
    'InvalidGeometryStatus',invalidStatus,'PenetrationDepthMeasured',false);
end
