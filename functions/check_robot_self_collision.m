function result = check_robot_self_collision(robot, q)
%CHECK_ROBOT_SELF_COLLISION Check geometry and map colliding body pairs.
% R2023a reports NaN separation for colliding pairs, not penetration depth.
bodyNames = [robot.BodyNames, {robot.BaseName}];
n = numel(bodyNames);
try
    [isCollision, separation] = checkCollision(robot, q, 'Exhaustive', 'on', ...
        'SkippedSelfCollisions', 'parent');
    if numel(isCollision) ~= 1 || ~isequal(size(separation),[n n])
        error('Progress2:SelfCollisionOutputSize', ...
            'R2023a returned unexpected self-collision flag or separation dimensions.');
    end
    collisionMask = triu(isnan(separation),1);
    [row,col] = find(collisionMask);
    pairs = strings(numel(row),1);
    for k=1:numel(row), pairs(k)=string(bodyNames{row(k)})+"|"+string(bodyNames{col(k)}); end
    collision = logical(isCollision);
    if collision ~= ~isempty(pairs)
        error('Progress2:SelfCollisionPairMapping', ...
            'Collision flag did not agree with NaN body-pair entries.');
    end
    nearMask = triu(isfinite(separation) & separation >= 0,1);
    [nearRow,nearCol] = find(nearMask);
    nearPairs = strings(numel(nearRow),1); nearDistance=zeros(numel(nearRow),1);
    for k=1:numel(nearRow)
        nearPairs(k)=string(bodyNames{nearRow(k)})+"|"+string(bodyNames{nearCol(k)});
        nearDistance(k)=separation(nearRow(k),nearCol(k));
    end
    result = struct('Valid',true,'Collision',collision,'Separation',separation, ...
        'BodyNames',{bodyNames},'CollisionPairs',pairs, ...
        'NearPairs',struct('Pairs',nearPairs,'SeparationM',nearDistance), ...
        'NaNSeparationPairs',isnan(separation), ...
        'InfiniteSeparationPairs',isinf(separation));
catch err
    result = struct('Valid', false, 'Collision', false, 'Separation', [], ...
        'BodyNames',{bodyNames},'CollisionPairs',strings(0,1), ...
        'NearPairs',struct('Pairs',strings(0,1),'SeparationM',zeros(0,1)), ...
        'NaNSeparationPairs', [], 'InfiniteSeparationPairs', [], 'Error', err.message);
end
end
