function diagnostics = estimate_collision_severity(self, environment, cfg)
%ESTIMATE_COLLISION_SEVERITY Estimate collision burden from geometry pairs.
% MATLAB R2023a returns NaN separation for colliding pairs rather than
% penetration depth. Each colliding pair is therefore assigned one configured
% tolerance band (metres); non-colliding pairs within that band contribute
% their remaining clearance. The result is a proximity/contact-burden proxy,
% not a measurement of overlap or penetration depth.
diagnostics = struct('Valid',false,'Collision',false, ...
    'SeverityEstimateM',NaN,'CollidingBodyPairs',strings(0,1), ...
    'NearbyBodyPairs',strings(0,1),'Error','');
if ~isfield(self,'Valid') || ~self.Valid || ~isfield(environment,'Valid') || ~environment.Valid
    diagnostics.Error = 'One or more collision API checks are invalid.';
    return;
end
if ~isfield(cfg,'collisionTolerance') || ~isscalar(cfg.collisionTolerance) || ...
        ~isfinite(cfg.collisionTolerance) || cfg.collisionTolerance <= 0
    diagnostics.Error = 'collisionTolerance must be a positive finite distance in metres.';
    return;
end
if ~isfield(self,'CollisionPairs') || ~isfield(environment,'ObstacleCollisionPairs')
    diagnostics.Error = 'Collision pair mappings are unavailable.';
    return;
end
if ~isfield(environment,'SelfCollision') || ...
        logical(environment.SelfCollision)~=logical(self.Collision)
    diagnostics.Error = 'Separate and combined self-collision checks disagreed.';
    return;
end
collidingPairs = [string(self.CollisionPairs(:)); string(environment.ObstacleCollisionPairs(:))];
collidingPairs = unique(collidingPairs(collidingPairs ~= ""),'stable');
nearbyPairs = strings(0,1);
nearbyDistance = zeros(0,1);

if isfield(self,'NearPairs') && ~isempty(self.NearPairs)
    nearNames = string(self.NearPairs.Pairs(:));
    nearDistances = double(self.NearPairs.SeparationM(:));
    take = isfinite(nearDistances) & nearDistances >= 0 & nearDistances < cfg.collisionTolerance;
    nearbyPairs = [nearbyPairs; nearNames(take)];
    nearbyDistance = [nearbyDistance; nearDistances(take)];
end
if isfield(environment,'ObstacleNearPairs') && ~isempty(environment.ObstacleNearPairs)
    nearNames = string(environment.ObstacleNearPairs.Pairs(:));
    nearDistances = double(environment.ObstacleNearPairs.SeparationM(:));
    take = isfinite(nearDistances) & nearDistances >= 0 & nearDistances < cfg.collisionTolerance;
    nearbyPairs = [nearbyPairs; nearNames(take)];
    nearbyDistance = [nearbyDistance; nearDistances(take)];
end

collision = logical(self.Collision) || logical(environment.Collision);
if collision && isempty(collidingPairs)
    diagnostics.Error = 'Collision flag was true but no colliding body pair could be mapped.';
    return;
elseif ~collision && ~isempty(collidingPairs)
    diagnostics.Error = 'Mapped colliding body pairs disagreed with the collision flags.';
    return;
end
% One tolerance band per actual contact pair is a bookkeeping proxy. Nearby
% finite clearances add smoothly as surfaces enter the tolerance band.
severity = numel(collidingPairs)*cfg.collisionTolerance + ...
    sum(max(0,cfg.collisionTolerance-nearbyDistance));
if collision && severity <= 0
    diagnostics.Error = 'Detected collision produced a nonpositive severity estimate.';
    return;
end
diagnostics.Valid = true;
diagnostics.Collision = collision;
diagnostics.SeverityEstimateM = severity;
diagnostics.CollidingBodyPairs = collidingPairs;
diagnostics.NearbyBodyPairs = nearbyPairs;
end
