function [reward, status, components] = calculate_reward(distance, previousDistance, ...
    collision, severityEstimateM, jointViolation, geometryValid, stepCount, cfg)
%CALCULATE_REWARD Apply progress and outcomes with a graded collision penalty.
progressReward=cfg.reward.progressScale*(previousDistance-distance);
stepPenalty=-cfg.reward.stepPenalty;
collisionPenalty=0; jointLimitPenalty=0; successBonus=0;
if geometryValid && collision
    collisionPenalty=calculate_collision_penalty(true,severityEstimateM,cfg);
end
reward=progressReward+stepPenalty-collisionPenalty;
status = "running";
if ~geometryValid
    status = "invalid_geometry";
elseif jointViolation
    jointLimitPenalty=cfg.reward.jointLimitPenalty;
    reward=reward-jointLimitPenalty;
    status = "joint_limit";
elseif collision && severityEstimateM >= cfg.collisionTerminationSeverity
    status = "severe_collision";
elseif ~collision && distance <= cfg.posTol
    successBonus=cfg.reward.successBonus;
    reward = reward + successBonus;
    status = "success";
elseif stepCount >= cfg.maxSteps
    status = "time_limit";
end
components=struct('ProgressReward',progressReward,'StepPenalty',stepPenalty, ...
    'SuccessBonus',successBonus,'CollisionPenalty',collisionPenalty, ...
    'JointLimitPenalty',jointLimitPenalty,'CollisionSeverityEstimateM',severityEstimateM, ...
    'CollisionDetectionValid',logical(geometryValid));
end
