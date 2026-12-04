function penalty = calculate_collision_penalty(collision, severityEstimateM, cfg)
%CALCULATE_COLLISION_PENALTY Smooth graded penalty from estimated severity.
% severityEstimateM is a proximity/contact-burden proxy, not penetration depth.
% A collision-free state always receives zero penalty. For a collision, the
% bounded penalty is Pmax*(1-exp(-scale*severity/tolerance)).
if ~collision
    penalty = 0;
    return;
end
if ~isfinite(severityEstimateM) || severityEstimateM <= 0
    error('Progress2:InvalidCollisionSeverity', ...
        'A detected collision requires a positive finite severity estimate in metres.');
end
if ~isfield(cfg,'collisionPenaltyMax') || ~isfinite(cfg.collisionPenaltyMax) || ...
        cfg.collisionPenaltyMax <= 0 || ~isfield(cfg,'collisionTolerance') || ...
        ~isfinite(cfg.collisionTolerance) || cfg.collisionTolerance <= 0 || ...
        ~isfield(cfg,'collisionPenaltyScale') || ~isfinite(cfg.collisionPenaltyScale) || ...
        cfg.collisionPenaltyScale <= 0
    error('Progress2:InvalidCollisionPenaltyConfig', ...
        'Collision maximum, tolerance, and scale must be finite and valid.');
end
ratio = cfg.collisionPenaltyScale * severityEstimateM / cfg.collisionTolerance;
penalty = cfg.collisionPenaltyMax * (-expm1(-ratio));
penalty = min(max(penalty,0),cfg.collisionPenaltyMax);
end
