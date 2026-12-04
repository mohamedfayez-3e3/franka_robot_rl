function cfg = provisional_test_config(robot)
%PROVISIONAL_TEST_CONFIG Explicit engineering assumptions for validation only.
% Official task_config() is not modified or bypassed. All fields below this
% comment are provisional and are never instructor/Team 10 approved values.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
cfg = task_config();
joints = robot_joint_info(robot);

% Inherited test fixtures are defined in link0 task coordinates, matching the
% professor starter and the pre-world-joint custom URDF. These remain
% provisional and do not replace official task parameters.
qReady = [1.15730302 2.32168201 -0.18525602 -0.28530680 1.61501767 0.19445194 0.69220000];
targetArm = [1.93181576 1.87588983 -0.09473852 -1.03460058 1.74220120 0.82444732 0.69220000];
cfg.qReady = qReady;
halfWidth = 0.01;
cfg.startConfigRanges = [max(joints.ArmLower(:),qReady(:)-halfWidth), ...
    min(joints.ArmUpper(:),qReady(:)+halfWidth)];

% User-supplied provisional obstacle and reward assumptions.
% Candidate sphere center is derived below from the actual FK route segment.
cfg.obstacleRadius = 0.05;
cfg.reward = struct('progressScale',10,'successBonus',100, ...
    'collisionPenalty',100,'jointLimitPenalty',100,'stepPenalty',0.01);
cfg.collisionMode='penalty';
cfg.collisionTolerance=0.001; % user-selected 1 mm proximity/contact band
cfg.collisionPenaltyMax=cfg.reward.collisionPenalty; % provisional cap in reward units
cfg.collisionPenaltyScale=0.05; % provisional dimensionless smoothness factor
cfg.collisionTerminationSeverity=Inf; % penalty mode: no collision-only termination

% A reachable target-side test point is derived from this checked arm pose.
qTarget = homeConfiguration(robot);
qTarget(joints.ArmIndices) = targetArm;
qTarget(joints.FingerIndices) = cfg.gripperPositions;
TTarget = getTransform(robot,qTarget,cfg.eeName);
cfg.reachableTargetSamples = world_to_task_points(robot,TTarget(1:3,4)');

cfg.provisional = struct('targetArmConfiguration',targetArm, ...
    'startHalfWidthRad',halfWidth,'resetSeed',60603,'routeSeed',19073, ...
    'evaluationPolicySeed',271828,'evaluationCaseCount',30, ...
    'targetRegionDescription','provisional forward target near start end-effector world height');
qStartFull = homeConfiguration(robot);
qStartFull(joints.ArmIndices) = qReady;
qStartFull(joints.FingerIndices) = cfg.gripperPositions;
TStart = getTransform(robot,qStartFull,cfg.eeName);
startPoint = world_to_task_points(robot,TStart(1:3,4)');
% Derive the candidate sphere from the actual FK segment in link0 task coordinates.
targetPoint = cfg.reachableTargetSamples(1,:);
segment = targetPoint - startPoint;
segmentLength = norm(segment);
if ~isfinite(segmentLength) || segmentLength <= eps
    error('Progress2:DegenerateProvisionalRoute','Start and target FK points must differ.');
end
unitSegment = segment / segmentLength;
referenceAxis = [0 0 1];
normal1 = cross(unitSegment, referenceAxis);
if norm(normal1) <= 1e-8
    referenceAxis = [0 1 0];
    normal1 = cross(unitSegment, referenceAxis);
end
normal1 = normal1 / norm(normal1);
normal2 = cross(unitSegment, normal1);
normal2 = normal2 / norm(normal2);
% Finite deterministic direction selected from a 24-direction clearance scan.
obstacleDirectionIndex = 17;
obstacleAngle = 2*pi*obstacleDirectionIndex/24;
obstacleNormal = cos(obstacleAngle)*normal1 + sin(obstacleAngle)*normal2;
obstacleFraction = 0.55;
obstacleOffset = 0.035;
cfg.obstacleCenter = startPoint + obstacleFraction*segment + obstacleOffset*obstacleNormal;
segmentFraction = dot(cfg.obstacleCenter-startPoint,segment) / dot(segment,segment);
segmentProjection = startPoint + segmentFraction*segment;
cfg.provisional.StartTargetDistanceM = segmentLength;
cfg.provisional.ObstacleProjectionFraction = segmentFraction;
cfg.provisional.ObstacleSegmentProjection = segmentFraction;
cfg.provisional.ObstacleSegmentClearanceM = norm(cfg.obstacleCenter-segmentProjection);
cfg.provisional.ObstacleOffsetM = obstacleOffset;
cfg.provisional.ObstacleDirectionIndex = obstacleDirectionIndex;
cfg.provenance.provisionalFields = {'targetXYZRanges','qReady','startConfigRanges', ...
    'obstacleCenter','obstacleRadius','reward','reachableTargetSamples'};
cfg.provenance.configurationLabel = ...
    'PROVISIONAL ENGINEERING ASSUMPTIONS - NOT INSTRUCTOR APPROVED';

% Reject a stale or unsafe provisional pose immediately.
if any(cfg.qReady < joints.ArmLower) || any(cfg.qReady > joints.ArmUpper)
    error('Progress2:ProvisionalReadyPoseLimits','Provisional qReady violates URDF joint limits.');
end
if any(cfg.startConfigRanges(:,1) > cfg.startConfigRanges(:,2))
    error('Progress2:ProvisionalStartRange','Provisional start ranges are invalid.');
end
qReadyFull = homeConfiguration(robot);
qReadyFull(joints.ArmIndices) = cfg.qReady;
qReadyFull(joints.FingerIndices) = cfg.gripperPositions;
obstacle = collisionSphere(cfg.obstacleRadius);
obstacle.Pose(1:3,4) = cfg.obstacleCenter(:);
self = check_robot_self_collision(robot,qReadyFull);
world = check_robot_obstacle_collision(robot,qReadyFull,obstacle);
if ~self.Valid || self.Collision || ~world.Valid || world.Collision
    error('Progress2:ProvisionalReadyPoseCollision', ...
        'The selected provisional ready pose is not clear of self-collision and the candidate obstacle.');
end
startObstacleSeparations = world.Separation(:,end);
startObstacleSeparations = startObstacleSeparations(isfinite(startObstacleSeparations));
cfg.provisional.StartObstacleClearanceM = min(startObstacleSeparations);
if any(cfg.reachableTargetSamples < cfg.box(:,1)') || ...
        any(cfg.reachableTargetSamples > cfg.box(:,2)')
    error('Progress2:ProvisionalTargetOutsideBox','The provisional target is outside the starter box.');
end
targetSelf = check_robot_self_collision(robot,qTarget);
targetWorld = check_robot_obstacle_collision(robot,qTarget,obstacle);
if ~targetSelf.Valid || targetSelf.Collision || ~targetWorld.Valid || targetWorld.Collision
    error('Progress2:ProvisionalTargetCollision','The provisional target configuration is not collision-free.');
end
targetObstacleSeparations = targetWorld.Separation(:,end);
targetObstacleSeparations = targetObstacleSeparations(isfinite(targetObstacleSeparations));
cfg.provisional.TargetObstacleClearanceM = min(targetObstacleSeparations);
if cfg.provisional.ObstacleSegmentProjection <= 0 || ...
        cfg.provisional.ObstacleSegmentProjection >= 1 || ...
        cfg.provisional.ObstacleSegmentClearanceM >= cfg.obstacleRadius
    error('Progress2:ProvisionalObstacleNotBetween', ...
        'The provisional sphere must intersect the straight start-to-target segment.');
end
cfg = prepare_task_config(robot,cfg);
end
