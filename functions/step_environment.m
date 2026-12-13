function [observation, reward, isDone, logged] = step_environment(action, logged, shared)
%STEP_ENVIRONMENT Apply seven clipped angle increments; test limits and collisions.
requestedAction = double(action(:)');
if numel(requestedAction) ~= 7 || any(~isfinite(requestedAction))
    error('Progress2:InvalidAction', 'Action must contain seven finite joint increments.');
end
cfg = shared.Config; robot = shared.Robot; joints = shared.JointInfo;
if isfield(shared,'TaskFrameTransform')
    taskFrame = shared.TaskFrameTransform;
else
    taskFrame = task_frame_transform(robot);
end
action = min(max(requestedAction, -cfg.maxIncrement), cfg.maxIncrement);
candidate = logged.Q;
candidate(joints.ArmIndices) = candidate(joints.ArmIndices) + action;
jointViolation = any(candidate(joints.ArmIndices) < joints.ArmLower) || ...
    any(candidate(joints.ArmIndices) > joints.ArmUpper);
candidate(joints.ArmIndices) = min(max(candidate(joints.ArmIndices), joints.ArmLower), joints.ArmUpper);
candidate(joints.FingerIndices) = cfg.gripperPositions;
logged.StepCount = logged.StepCount + 1;
logged.ElapsedTime = logged.StepCount * cfg.dt;
self = check_robot_self_collision(robot, candidate);
if isempty(logged.Obstacle) && isfield(cfg,'obstacleEnabled') && ~cfg.obstacleEnabled
    environment = struct('Valid',true,'Collision',false,'SelfCollision',self.Collision, ...
        'ObstacleCollisionPairs',strings(0,1));
else
    environment = check_robot_obstacle_collision(robot, candidate, logged.Obstacle, taskFrame);
end
T = getTransform(robot, candidate, cfg.eeName);
ee = world_to_task_points(robot, T(1:3,4)', taskFrame);
distance = norm(ee - logged.Target);
collisionDiagnostics=estimate_collision_severity(self,environment,cfg);
geometryValid = self.Valid && environment.Valid && collisionDiagnostics.Valid;
collision = geometryValid && collisionDiagnostics.Collision;
severityEstimateM=NaN; collidingBodyPairs=strings(0,1);
if geometryValid
    severityEstimateM=collisionDiagnostics.SeverityEstimateM;
    collidingBodyPairs=collisionDiagnostics.CollidingBodyPairs;
end
if ~geometryValid
    selfError = ''; obstacleError = '';
    if isfield(self, 'Error'), selfError = self.Error; end
    if isfield(environment, 'Error'), obstacleError = environment.Error; end
    logged.GeometryErrors = struct('Self', selfError, 'Obstacle', obstacleError, ...
        'Diagnostics',collisionDiagnostics.Error);
end
[reward, status, rewardParts] = calculate_reward(distance, logged.PreviousDistance, ...
    collision, severityEstimateM, jointViolation, geometryValid, logged.StepCount, cfg);
logged.Q = candidate; logged.PreviousDistance = distance; logged.Status = status;
isDone = status ~= "running";
logged.History.RequestedAction(end+1,:) = requestedAction;
logged.History.Action(end+1,:) = action;
logged.History.EE(end+1,:) = ee;
logged.History.Q(end+1,:) = candidate;
logged.History.Distance(end+1,1) = distance;
logged.History.Reward(end+1,1) = reward;
logged.History.Status(end+1,1) = status;
logged.History.IsDone(end+1,1) = isDone;
logged.History.ElapsedTime(end+1,1) = logged.ElapsedTime;
logged.History.SelfCollision(end+1,1) = self.Collision;
logged.History.ObstacleCollision(end+1,1) = environment.Collision;
logged.History.CollidingBodyPairs(end+1,1) = strjoin(collidingBodyPairs,";");
logged.History.CollisionSeverityEstimateM(end+1,1) = severityEstimateM;
logged.History.CollisionPenalty(end+1,1) = rewardParts.CollisionPenalty;
logged.History.CollisionDetectionValid(end+1,1) = geometryValid;
logged.History.JointLimitViolation(end+1,1) = jointViolation;
logged.History.GeometryValid(end+1,1) = geometryValid;
observation = construct_observation(candidate(joints.ArmIndices), ee, ...
    logged.ObstacleCenter, logged.Target, cfg.obstacleRadius);
end
