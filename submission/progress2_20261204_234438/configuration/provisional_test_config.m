function cfg = provisional_test_config(robot)
%PROVISIONAL_TEST_CONFIG Working custom-URDF configuration for Progress 2 tests.
% Every team-specific numeric choice below is an engineering DRAFT, not an
% instructor-supplied value. Promote it only after Team 10 review/approval.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
cfg = task_config();
joints = robot_joint_info(robot);

% Candidate ready pose previously validated against the active custom URDF.
qReady = [1.15730302 2.32168201 -0.18525602 -0.28530680 ...
          1.61501767 0.19445194 0.69220000];
targetArm = [1.93181576 1.87588983 -0.09473852 -1.03460058 ...
             1.74220120 0.82444732 0.69220000];

cfg.qReady = qReady;
startHalfWidth = 0.01; % rad; narrow initial start region, subject to team review
cfg.startConfigRanges = [max(joints.ArmLower(:),qReady(:)-startHalfWidth), ...
    min(joints.ArmUpper(:),qReady(:)+startHalfWidth)];

% Candidate obstacle and reward design choices. These are not stated in the
% labs or the project description; keep their provenance explicit.
cfg.obstacleRadius = 0.05; % m
cfg.reward = struct('progressScale',10,'successBonus',100, ...
    'collisionPenalty',100,'jointLimitPenalty',100,'stepPenalty',0.01);
cfg.collisionMode = 'penalty'; % apply a graded penalty AND terminate on actual contact
cfg.collisionTolerance = 0.001; % m proximity band used by the severity estimate
cfg.collisionPenaltyMax = cfg.reward.collisionPenalty;
cfg.collisionPenaltyScale = 0.05;
cfg.collisionTerminationSeverity = cfg.collisionTolerance; % any detected contact terminates

% Establish the central FK route used to place one stationary sphere between
% the start and target regions. The sphere intersects the straight-line segment;
% the validated route must go around it.
qStartFull = homeConfiguration(robot);
qStartFull(joints.ArmIndices) = qReady;
qStartFull(joints.FingerIndices) = cfg.gripperPositions;
qTargetFull = homeConfiguration(robot);
qTargetFull(joints.ArmIndices) = targetArm;
qTargetFull(joints.FingerIndices) = cfg.gripperPositions;

TStart = getTransform(robot,qStartFull,cfg.eeName);
TTarget = getTransform(robot,qTargetFull,cfg.eeName);
startPoint = world_to_task_points(robot,TStart(1:3,4)');
centralTarget = world_to_task_points(robot,TTarget(1:3,4)');
centralDistance = norm(centralTarget-startPoint);
if ~isfinite(centralDistance) || centralDistance <= 5*cfg.posTol
    error('Progress2:DegenerateProvisionalRoute', ...
        'Candidate start and central target must be separated by more than 5*posTol.');
end

segment = centralTarget-startPoint;
unitSegment = segment/centralDistance;
referenceAxis = [0 0 1];
normal1 = cross(unitSegment,referenceAxis);
if norm(normal1) <= 1e-8
    referenceAxis = [0 1 0];
    normal1 = cross(unitSegment,referenceAxis);
end
normal1 = normal1/norm(normal1);
normal2 = cross(unitSegment,normal1);
normal2 = normal2/norm(normal2);
obstacleDirectionIndex = 17;
obstacleAngle = 2*pi*obstacleDirectionIndex/24;
obstacleNormal = cos(obstacleAngle)*normal1+sin(obstacleAngle)*normal2;
obstacleFraction = 0.55;
obstacleOffset = 0.035;
cfg.obstacleCenter = startPoint + obstacleFraction*segment + obstacleOffset*obstacleNormal;

projection = dot(cfg.obstacleCenter-startPoint,segment)/dot(segment,segment);
closest = startPoint+projection*segment;
centralClearance = norm(cfg.obstacleCenter-closest);
if projection <= 0 || projection >= 1 || centralClearance >= cfg.obstacleRadius
    error('Progress2:ProvisionalObstaclePlacement', ...
        'Candidate sphere is not between the central start/target points.');
end

% Build a set of distinct FK-reachable targets around the central target
% configuration. Reset samples one of these targets each episode. The target
% candidates are checked against the custom URDF, the fixed obstacle and the
% starter workspace. x<0.40 m preserves the project's existing front-region
% candidate rule; the final bounds are computed from the accepted samples.
cfg.provisional = struct( ...
    'targetArmConfiguration',targetArm, ...
    'startHalfWidthRad',startHalfWidth, ...
    'resetSeed',60603, ...
    'routeSeed',19073, ...
    'evaluationPolicySeed',271828, ...
    'evaluationCaseCount',30, ...
    'targetSamplingSeed',42017, ...
    'targetSampleCount',30, ...
    'targetJointPerturbationRad',0.04, ...
    'targetRegionDescription','FK-generated targets in front region x < 0.40 m', ...
    'StartTargetDistanceM',centralDistance, ...
    'ObstacleProjectionFraction',projection, ...
    'ObstacleSegmentProjection',projection, ...
    'ObstacleSegmentClearanceM',centralClearance, ...
    'ObstacleOffsetM',obstacleOffset, ...
    'ObstacleDirectionIndex',obstacleDirectionIndex);

[targets,targetArms,targetRanges,targetGeneration] = build_provisional_target_samples( ...
    robot,cfg,targetArm,cfg.obstacleCenter,cfg.obstacleRadius);
cfg.reachableTargetSamples = targets;
cfg.targetXYZRanges = targetRanges;
cfg.provisional.TargetArmConfigurations = targetArms;
cfg.provisional.TargetGeneration = targetGeneration;

cfg.provenance.provisionalFields = {'qReady','startConfigRanges','targetXYZRanges', ...
    'obstacleCenter','obstacleRadius','reward','reachableTargetSamples'};
cfg.provenance.configurationLabel = ...
    'TEAM 10 WORKING DRAFT - custom-URDF settings; not instructor approved';

% Verify the ready pose and sphere geometry against the active custom URDF.
if any(cfg.qReady < joints.ArmLower) || any(cfg.qReady > joints.ArmUpper)
    error('Progress2:ProvisionalReadyPoseLimits','Candidate qReady violates custom-URDF joint limits.');
end
if any(cfg.startConfigRanges(:,1) > cfg.startConfigRanges(:,2))
    error('Progress2:ProvisionalStartRange','Candidate start ranges are invalid.');
end
obstacle = collisionSphere(cfg.obstacleRadius);
obstacle.Pose(1:3,4) = cfg.obstacleCenter(:);
self = check_robot_self_collision(robot,qStartFull);
world = check_robot_obstacle_collision(robot,qStartFull,obstacle);
if ~self.Valid || self.Collision || ~world.Valid || world.Collision
    error('Progress2:ProvisionalReadyPoseCollision', ...
        'Candidate ready pose is not clear of self-collision and the fixed sphere.');
end
startSeparations=world.Separation(:,end);
startSeparations=startSeparations(isfinite(startSeparations) & startSeparations>=0);
if isempty(startSeparations)
    error('Progress2:MissingStartObstacleClearance','Could not compute start-to-obstacle clearance.');
end
cfg.provisional.StartObstacleClearanceM=min(startSeparations);

targetClearances=zeros(size(targetArms,1),1);
for targetIndex=1:size(targetArms,1)
    qSample=homeConfiguration(robot);
    qSample(joints.ArmIndices)=targetArms(targetIndex,:);
    qSample(joints.FingerIndices)=cfg.gripperPositions;
    sampleWorld=check_robot_obstacle_collision(robot,qSample,obstacle);
    if ~sampleWorld.Valid || sampleWorld.SelfCollision || sampleWorld.Collision
        error('Progress2:ProvisionalTargetCollision', ...
            'Generated target sample %d failed final obstacle collision validation.',targetIndex);
    end
    sampleSeparations=sampleWorld.Separation(:,end);
    sampleSeparations=sampleSeparations(isfinite(sampleSeparations) & sampleSeparations>=0);
    if isempty(sampleSeparations)
        error('Progress2:MissingTargetObstacleClearance', ...
            'Could not compute obstacle clearance for target sample %d.',targetIndex);
    end
    targetClearances(targetIndex)=min(sampleSeparations);
end
cfg.provisional.TargetObstacleClearanceM=min(targetClearances);

targetSelf = check_robot_self_collision(robot,qTargetFull);
targetWorld = check_robot_obstacle_collision(robot,qTargetFull,obstacle);
if ~targetSelf.Valid || targetSelf.Collision || ~targetWorld.Valid || targetWorld.Collision
    error('Progress2:ProvisionalTargetCollision', ...
        'Central FK target configuration collides with the robot or fixed sphere.');
end
cfg = prepare_task_config(robot,cfg);
end

function [targets,targetArms,targetRanges,generation] = ...
    build_provisional_target_samples(robot,cfg,goalArm,obstacleCenter,obstacleRadius)
%BUILD_PROVISIONAL_TARGET_SAMPLES Generate distinct, FK-reachable draft targets.
% This is a test/configuration helper only. It never plans actions or runs IK
% inside the RL environment; it samples joint poses and keeps collision-free
% FK end-effector positions inside the configured workspace.
seed=cfg.provisional.targetSamplingSeed;
count=cfg.provisional.targetSampleCount;
perturbation=cfg.provisional.targetJointPerturbationRad;
joints=robot_joint_info(robot);
oldRng=rng;
rngCleanup=onCleanup(@() rng(oldRng)); %#ok<NASGU>
rng(seed,'twister');
obstacle=collisionSphere(obstacleRadius);
obstacle.Pose(1:3,4)=obstacleCenter(:);
targets=zeros(0,3);
targetArms=zeros(0,7);
attempts=0;
maxAttempts=20000;
while size(targets,1)<count && attempts<maxAttempts
    attempts=attempts+1;
    arm=goalArm+(2*rand(1,7)-1)*perturbation;
    if any(arm<joints.ArmLower) || any(arm>joints.ArmUpper), continue; end
    q=homeConfiguration(robot);
    q(joints.ArmIndices)=arm;
    q(joints.FingerIndices)=cfg.gripperPositions;
    self=check_robot_self_collision(robot,q);
    if ~self.Valid || self.Collision, continue; end
    world=check_robot_obstacle_collision(robot,q,obstacle);
    if ~world.Valid || world.SelfCollision || world.Collision, continue; end
    T=getTransform(robot,q,cfg.eeName);
    point=world_to_task_points(robot,T(1:3,4)');
    if any(point<cfg.box(:,1)') || any(point>cfg.box(:,2)'), continue; end
    if point(1)>=0.40, continue; end
    if norm(point-obstacleCenter)<=obstacleRadius+0.005, continue; end
    if ~isempty(targets) && any(vecnorm(targets-point,2,2)<0.005), continue; end
    targets(end+1,:)=point; %#ok<AGROW>
    targetArms(end+1,:)=arm; %#ok<AGROW>
end
if size(targets,1)~=count
    error('Progress2:ProvisionalTargetsNotGenerated', ...
        'Generated %d/%d distinct collision-free targets in %d attempts.', ...
        size(targets,1),count,attempts);
end
lower=max(cfg.box(:,1)',min(targets,[],1)-1e-6);
upper=min(cfg.box(:,2)',max(targets,[],1)+1e-6);
if any(lower>=upper)
    error('Progress2:DegenerateProvisionalTargetRange', ...
        'Generated target samples did not span a nonzero range on every Cartesian axis.');
end
targetRanges=[lower(:) upper(:)];
generation=struct('Seed',seed,'RequestedCount',count,'AcceptedCount',size(targets,1), ...
    'Attempts',attempts,'JointPerturbationRad',perturbation, ...
    'TargetRegionRule','FK targets inside starter workspace and task-frame x < 0.40 m', ...
    'MinimumSeparationM',0.005,'AllSelfCollisionFree',true, ...
    'AllObstacleCollisionFree',true,'AllInsideWorkspace',true, ...
    'ConfigurationLabel','PROVISIONAL engineering samples; not Team 10 approved');
end
