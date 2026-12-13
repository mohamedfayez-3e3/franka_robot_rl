function result = check_robot_obstacle_collision(robot, q, obstacle, TWorldLink0)
%CHECK_ROBOT_OBSTACLE_COLLISION Check body/obstacle pairs in the task frame.
% R2023a returns [selfCollision, obstacleCollision] and an N-by-(N+1)
% separation array for one external sphere. NaN entries identify contacts;
% they do not encode penetration depth.
bodyNames = [robot.BodyNames, {robot.BaseName}];
n = numel(bodyNames);
try
    % Configured obstacles use the Progress 2 link0 task frame. RigidBodyTree
    % uses world as its base after world_to_link0 was added to the URDF.
    if nargin < 4, TWorldLink0 = task_frame_transform(robot); end
    worldObstacle = collisionSphere(obstacle.Radius);
    worldObstacle.Pose = TWorldLink0 * obstacle.Pose;
    worldObjects = {worldObstacle};
    [isColliding, separation, witness] = checkCollision(robot, q, worldObjects, ...
        'Exhaustive', 'on', 'SkippedSelfCollisions', 'parent');
    isColliding = logical(isColliding(:));
    if numel(isColliding) ~= 2 || ~isequal(size(separation),[n n+1])
        error('Progress2:CollisionOutputSize', ...
            'Expected two flags and an N-by-(N+1) separation array from R2023a checkCollision.');
    end
    selfMask=triu(isnan(separation(:,1:n)),1);
    [selfRow,selfCol]=find(selfMask);
    selfPairs=strings(numel(selfRow),1);
    for k=1:numel(selfRow)
        selfPairs(k)=string(bodyNames{selfRow(k)})+"|"+string(bodyNames{selfCol(k)});
    end
    obstacleMask=isnan(separation(:,n+1));
    obstacleRow=find(obstacleMask);
    obstaclePairs=strings(numel(obstacleRow),1);
    for k=1:numel(obstacleRow)
        obstaclePairs(k)=string(bodyNames{obstacleRow(k)})+"|obstacle";
    end
    if isColliding(1) ~= ~isempty(selfPairs) || isColliding(2) ~= ~isempty(obstaclePairs)
        error('Progress2:CollisionPairMapping', ...
            'R2023a collision flags did not agree with the mapped NaN body pairs.');
    end
    nearMask=isfinite(separation(:,n+1)) & separation(:,n+1)>=0;
    nearRow=find(nearMask); nearPairs=strings(numel(nearRow),1);
    nearDistance=zeros(numel(nearRow),1);
    for k=1:numel(nearRow)
        nearPairs(k)=string(bodyNames{nearRow(k)})+"|obstacle";
        nearDistance(k)=separation(nearRow(k),n+1);
    end
    result = struct('Valid', true, 'SelfCollision', isColliding(1), ...
        'Collision', isColliding(2), 'SelfCollisionPairs',selfPairs, ...
        'ObstacleCollisionPairs',obstaclePairs, ...
        'ObstacleNearPairs',struct('Pairs',nearPairs,'SeparationM',nearDistance), ...
        'BodyNames',{bodyNames}, ...
        'Separation', separation, 'WitnessPoints', witness, ...
        'NaNSeparationPairs', isnan(separation), ...
        'InfiniteSeparationPairs', isinf(separation));
catch err
    result = struct('Valid', false, 'SelfCollision', false, ...
        'Collision', false, 'SelfCollisionPairs',strings(0,1), ...
        'ObstacleCollisionPairs',strings(0,1), ...
        'ObstacleNearPairs',struct('Pairs',strings(0,1),'SeparationM',zeros(0,1)), ...
        'BodyNames',{bodyNames},'Separation', [], ...
        'WitnessPoints', [], 'NaNSeparationPairs', [], ...
        'InfiniteSeparationPairs', [], 'Error', err.message);
end
end
