function cfg = provisional_test_config(robot)
%PROVISIONAL_TEST_CONFIG Explicit working settings for the custom URDF.
% All team-specific numeric values in this file are engineering drafts only.
% They are not presented as instructor/Team 10 approved settings.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
cfg = task_config();
joints = robot_joint_info(robot);

% Candidate start pose previously validated with the active custom URDF.
qReady = [1.15730302 2.32168201 -0.18525602 -0.28530680 ...
          1.61501767 0.19445194 0.69220000];
targetArm = [1.93181576 1.87588983 -0.09473852 -1.03460058 ...
             1.74220120 0.82444732 0.69220000];
cfg.qReady = qReady;
startHalfWidth = 0.01; % rad; provisional narrow start distribution
cfg.startConfigRanges = [max(joints.ArmLower(:),qReady(:)-startHalfWidth), ...
    min(joints.ArmUpper(:),qReady(:)+startHalfWidth)];

% Candidate stationary sphere and reward values; all remain provisional.
cfg.obstacleRadius = 0.05; % m
cfg.reward = struct('progressScale',10,'successBonus',100, ...
    'collisionPenalty',100,'jointLimitPenalty',100,'stepPenalty',0.01);
cfg.collisionMode = 'penalty';
cfg.collisionTolerance = 0.001;
cfg.collisionPenaltyMax = cfg.reward.collisionPenalty;
cfg.collisionPenaltyScale = 0.05;
cfg.collisionTerminationSeverity = Inf; % Keep the user's current collision policy unchanged.

% Start and central goal transforms in the established link0 task frame.
qStartFull = homeConfiguration(robot);
qStartFull(joints.ArmIndices) = qReady;
qStartFull(joints.FingerIndices) = cfg.gripperPositions;
qTarget = homeConfiguration(robot);
qTarget(joints.ArmIndices) = targetArm;
qTarget(joints.FingerIndices) = cfg.gripperPositions;
TStart = getTransform(robot,qStartFull,cfg.eeName);
TTarget = getTransform(robot,qTarget,cfg.eeName);
startPoint = world_to_task_points(robot,TStart(1:3,4)');
centralTarget = world_to_task_points(robot,TTarget(1:3,4)');
centralDistance = norm(centralTarget-startPoint);
if ~isfinite(centralDistance) || centralDistance <= 5*cfg.posTol
    error('Progress2:DegenerateProvisionalRoute', ...
        'Candidate start and central target must be separated by more than 5*posTol.');
end

% Put one fixed sphere across the straight start-to-central-target segment.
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
closestPoint = startPoint+projection*segment;
centralClearance = norm(cfg.obstacleCenter-closestPoint);
if projection<=0 || projection>=1 || centralClearance>=cfg.obstacleRadius
    error('Progress2:ProvisionalObstacleNotBetween', ...
        'Candidate sphere must intersect the straight central start-to-target segment.');
end

% Deterministic provisional task generation. Keep the central target first:
% the existing obstacle-avoiding scripted route test uses this first target.
cfg.provisional = struct( ...
    'targetArmConfiguration',targetArm, ...
    'startHalfWidthRad',startHalfWidth, ...
    'resetSeed',60603, ...
    'routeSeed',19073, ...
    'evaluationPolicySeed',271828, ...
    'evaluationCaseCount',30, ...
    'targetSamplingSeed',42017, ...
    'targetSampleCount',20, ...
    'targetJointPerturbationRad',0.04, ...
    'targetRegionDescription','FK-generated front-region targets inside starter box (x < 0.40 m)', ...
    'StartTargetDistanceM',centralDistance, ...
    'ObstacleProjectionFraction',projection, ...
    'ObstacleSegmentProjection',projection, ...
    'ObstacleSegmentClearanceM',centralClearance, ...
    'ObstacleOffsetM',obstacleOffset, ...
    'ObstacleDirectionIndex',obstacleDirectionIndex);

[targets,targetArms,targetRanges,targetClearances,targetGeneration] = ...
    build_provisional_target_samples(robot,cfg,targetArm,startPoint, ...
    centralTarget,cfg.obstacleCenter,cfg.obstacleRadius);
cfg.reachableTargetSamples = targets;
cfg.targetXYZRanges = targetRanges;
cfg.provisional.TargetArmConfigurations = targetArms;
cfg.provisional.TargetObstacleClearancesM = targetClearances;
cfg.provisional.TargetObstacleClearanceM = min(targetClearances);
cfg.provisional.TargetGeneration = targetGeneration;

cfg.provenance.provisionalFields = {'qReady','startConfigRanges', ...
    'targetXYZRanges','obstacleCenter','obstacleRadius','reward', ...
    'reachableTargetSamples'};
cfg.provenance.configurationLabel = ...
    'TEAM 10 WORKING DRAFT - custom-URDF settings; not instructor approved';

% Verify start pose and start-to-obstacle clearance after constructing the sphere.
if any(cfg.qReady<joints.ArmLower) || any(cfg.qReady>joints.ArmUpper)
    error('Progress2:ProvisionalReadyPoseLimits','Candidate qReady violates custom-URDF joint limits.');
end
if any(cfg.startConfigRanges(:,1)>cfg.startConfigRanges(:,2))
    error('Progress2:ProvisionalStartRange','Candidate start ranges are invalid.');
end
obstacle = collisionSphere(cfg.obstacleRadius);
obstacle.Pose(1:3,4) = cfg.obstacleCenter(:);
selfStart = check_robot_self_collision(robot,qStartFull);
worldStart = check_robot_obstacle_collision(robot,qStartFull,obstacle);
if ~selfStart.Valid || selfStart.Collision || ~worldStart.Valid || ...
        worldStart.SelfCollision || worldStart.Collision
    error('Progress2:ProvisionalReadyPoseCollision', ...
        'Candidate ready pose is not clear of self-collision and the fixed sphere.');
end
startSeparations = worldStart.Separation(:,end);
startSeparations = startSeparations(isfinite(startSeparations) & startSeparations>=0);
if isempty(startSeparations)
    error('Progress2:MissingStartObstacleClearance', ...
        'Could not calculate start-to-obstacle clearance.');
end
cfg.provisional.StartObstacleClearanceM = min(startSeparations);

% Verify that the first target is the central FK target used by the route test.
if norm(cfg.reachableTargetSamples(1,:)-centralTarget)>1e-10
    error('Progress2:CentralTargetOrder','Central route target must remain the first sample.');
end
if cfg.provisional.ObstacleSegmentProjection<=0 || ...
        cfg.provisional.ObstacleSegmentProjection>=1 || ...
        cfg.provisional.ObstacleSegmentClearanceM>=cfg.obstacleRadius
    error('Progress2:ProvisionalObstacleNotBetween', ...
        'Candidate sphere does not intersect the central straight start-to-target segment.');
end
cfg = prepare_task_config(robot,cfg);
end

function [targets,targetArms,targetRanges,targetClearances,generation] = ...
    build_provisional_target_samples(robot,cfg,goalArm,startPoint, ...
    centralTarget,obstacleCenter,obstacleRadius)
%BUILD_PROVISIONAL_TARGET_SAMPLES Generate unique, collision-free FK targets.
% It samples joint configurations and applies FK; it does not call an IK solver.
seed = cfg.provisional.targetSamplingSeed;
count = cfg.provisional.targetSampleCount;
jointPerturbation = cfg.provisional.targetJointPerturbationRad;
joints = robot_joint_info(robot);
oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng)); %#ok<NASGU>
rng(seed,'twister');

obstacle = collisionSphere(obstacleRadius);
obstacle.Pose(1:3,4) = obstacleCenter(:);
targets = centralTarget;             % Preserve existing scripted route endpoint.
targetArms = goalArm;
targetClearances = NaN(1,1);
attempts = 0;
maxAttempts = 20000;

% Validate the preserved central target using the current URDF and sphere.
qCentral = homeConfiguration(robot);
qCentral(joints.ArmIndices) = goalArm;
qCentral(joints.FingerIndices) = cfg.gripperPositions;
centralSelf = check_robot_self_collision(robot,qCentral);
centralWorld = check_robot_obstacle_collision(robot,qCentral,obstacle);
if ~centralSelf.Valid || centralSelf.Collision || ~centralWorld.Valid || ...
        centralWorld.SelfCollision || centralWorld.Collision
    error('Progress2:CentralTargetCollision', ...
        'The central FK target is not collision-free with the current URDF and sphere.');
end
centralSeparations = centralWorld.Separation(:,end);
centralSeparations = centralSeparations(isfinite(centralSeparations) & centralSeparations>=0);
if isempty(centralSeparations)
    error('Progress2:CentralTargetClearance','Central target obstacle clearance could not be calculated.');
end
targetClearances(1) = min(centralSeparations);

while size(targets,1)<count && attempts<maxAttempts
    attempts = attempts+1;
    arm = goalArm+(2*rand(1,7)-1)*jointPerturbation;
    if any(arm<joints.ArmLower) || any(arm>joints.ArmUpper), continue; end

    q = homeConfiguration(robot);
    q(joints.ArmIndices) = arm;
    q(joints.FingerIndices) = cfg.gripperPositions;
    self = check_robot_self_collision(robot,q);
    if ~self.Valid || self.Collision, continue; end
    world = check_robot_obstacle_collision(robot,q,obstacle);
    if ~world.Valid || world.SelfCollision || world.Collision, continue; end

    T = getTransform(robot,q,cfg.eeName);
    point = world_to_task_points(robot,T(1:3,4)');
    if any(point<cfg.box(:,1)') || any(point>cfg.box(:,2)'), continue; end
    if point(1)>=0.40, continue; end % Existing provisional front-region rule.
    if norm(point-startPoint)<=2*cfg.posTol, continue; end
    if norm(point-obstacleCenter)<=obstacleRadius+0.005, continue; end
    if any(vecnorm(targets-point,2,2)<0.005), continue; end

    separations = world.Separation(:,end);
    separations = separations(isfinite(separations) & separations>=0);
    if isempty(separations), continue; end
    targets(end+1,:) = point; %#ok<AGROW>
    targetArms(end+1,:) = arm; %#ok<AGROW>
    targetClearances(end+1,1) = min(separations); %#ok<AGROW>
end

if size(targets,1)~=count
    error('Progress2:ProvisionalTargetsNotGenerated', ...
        'Generated %d/%d distinct collision-free FK targets in %d attempts.', ...
        size(targets,1),count,attempts);
end

% Use the sampled target cloud as a narrow task-specific target region.
padding = 1e-6;
lower = max(cfg.box(:,1)',min(targets,[],1)-padding);
upper = min(cfg.box(:,2)',max(targets,[],1)+padding);
if any(lower>=upper)
    error('Progress2:DegenerateProvisionalTargetRange', ...
        'Target samples did not span a nonzero range on every Cartesian axis.');
end
targetRanges = [lower(:) upper(:)];
generation = struct('Seed',seed,'RequestedCount',count, ...
    'AcceptedCount',size(targets,1),'AdditionalTargetCount',size(targets,1)-1, ...
    'Attempts',attempts,'JointPerturbationRad',jointPerturbation, ...
    'MinimumTargetSeparationM',0.005,'MaximumTargetSamples',count, ...
    'TargetRegionRule','FK targets inside starter box and task-frame x < 0.40 m', ...
    'AllTargetsSelfCollisionFree',true,'AllTargetsObstacleCollisionFree',true, ...
    'AllTargetsReachableByConstruction',true, ...
    'ConfigurationLabel','Provisional generated targets; not Team 10 approved');
end
