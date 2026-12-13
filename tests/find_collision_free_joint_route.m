function [actions, waypoints, info] = find_collision_free_joint_route( ...
    robot, startArm, goalArm, obstacle, seed, maxIterations, maxJointIncrement)
%FIND_COLLISION_FREE_JOINT_ROUTE Test-only deterministic route search.
% This helper is used outside the RL environment to verify that a fixed obstacle
% admits a route. It is never called by create_environment, reset, or step.
if nargin < 5, seed = 19073; end
if nargin < 6, maxIterations = 2500; end
if nargin < 7, maxJointIncrement = 0.01; end
validateattributes(maxJointIncrement,{'double'},{'scalar','real','finite','positive'});
edgeResolution = 0.04;
if maxJointIncrement > 0.01, edgeResolution = 0.005; end
joints = robot_joint_info(robot);
startArm = double(startArm(:)');
goalArm = double(goalArm(:)');
if numel(startArm) ~= 7 || numel(goalArm) ~= 7 || ...
        any(startArm < joints.ArmLower) || any(startArm > joints.ArmUpper) || ...
        any(goalArm < joints.ArmLower) || any(goalArm > joints.ArmUpper)
    error('Progress2:RouteEndpointLimits', 'Route endpoints must be seven in-limit arm configurations.');
end
oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng)); %#ok<NASGU>
rng(seed, 'twister');
qBase = homeConfiguration(robot);
qBase(joints.FingerIndices) = [-0.036 0.036];
if ~is_free(startArm) || ~is_free(goalArm)
    error('Progress2:RouteEndpointCollision', 'A route endpoint collides with the robot or obstacle.');
end
treeA = struct('Nodes', startArm, 'Parent', 0);
treeB = struct('Nodes', goalArm, 'Parent', 0);
treeAIsStart = true;
connected = false; idxA = 0; idxB = 0; iterations = 0;
stepSize = 0.20;
for iterations = 1:maxIterations
    if rand < 0.15
        sample = treeB.Nodes(1,:);
    else
        sample = joints.ArmLower + rand(1,7).*(joints.ArmUpper-joints.ArmLower);
    end
    delta = sample - treeA.Nodes(nearest(treeA.Nodes, sample),:);
    nearA = nearest(treeA.Nodes, sample);
    normDelta = max(abs(delta));
    if normDelta < 1e-10, continue; end
    qNew = treeA.Nodes(nearA,:) + delta*min(1,stepSize/normDelta);
    if ~edge_is_free(treeA.Nodes(nearA,:), qNew), continue; end
    treeA.Nodes(end+1,:) = qNew;
    treeA.Parent(end+1,1) = nearA;
    idxA = size(treeA.Nodes,1);
    [treeB, idxB, reached] = connect_tree(treeB, qNew, stepSize);
    if reached
        connected = true;
        break;
    end
    temp = treeA; treeA = treeB; treeB = temp;
    treeAIsStart = ~treeAIsStart;
end
if ~connected
    actions = zeros(0,7); waypoints = zeros(0,7);
    info = struct('Found',false,'Iterations',iterations, ...
        'StartTreeNodes',size(treeA.Nodes,1),'GoalTreeNodes',size(treeB.Nodes,1), ...
        'ActionSteps',0,'Seed',seed);
    return;
end
pathA = trace_tree(treeA, idxA);
pathB = trace_tree(treeB, idxB);
waypoints = [pathA; flipud(pathB(1:end-1,:))];
if ~treeAIsStart, waypoints = flipud(waypoints); end
% Shortcut only after validating each replacement edge against full geometry.
for k = 1:150
    if size(waypoints,1) < 3, break; end
    pair = sort(randperm(size(waypoints,1),2));
    i = pair(1); j = pair(2);
    if j <= i+1, continue; end
    if edge_is_free(waypoints(i,:), waypoints(j,:))
        waypoints = [waypoints(1:i,:); waypoints(j:end,:)];
    end
end
actions = zeros(0,7);
for k = 1:size(waypoints,1)-1
    delta = waypoints(k+1,:) - waypoints(k,:);
    n = max(1,ceil(max(abs(delta))/maxJointIncrement));
    actions = [actions; repmat(delta/n,n,1)]; %#ok<AGROW>
end
info = struct('Found',true,'Iterations',iterations, ...
    'StartTreeNodes',size(treeA.Nodes,1),'GoalTreeNodes',size(treeB.Nodes,1), ...
    'Waypoints',size(waypoints,1),'ActionSteps',size(actions,1),'Seed',seed);
if size(actions,1) > 400
    error('Progress2:RouteExceedsEpisode', ...
        'The verified obstacle-avoiding route requires %d steps, above maxSteps=400.',size(actions,1));
end

    function yes = is_free(arm)
        q = qBase; q(joints.ArmIndices) = arm;
        self = check_robot_self_collision(robot,q);
        world = check_robot_obstacle_collision(robot,q,obstacle);
        yes = self.Valid && ~self.Collision && world.Valid && ~world.Collision;
    end
    function yes = edge_is_free(a,b)
        n = max(1,ceil(max(abs(b-a))/edgeResolution));
        yes = true;
        for z = 1:n
            if ~is_free(a+(b-a)*(z/n)), yes=false; return; end
        end
    end
    function idx = nearest(nodes,target)
        scale = joints.ArmUpper-joints.ArmLower;
        d = sum(((nodes-target)./scale).^2,2);
        [~,idx] = min(d);
    end
    function [tree,idx,reached] = connect_tree(tree,target,maxStep)
        reached = false;
        idx = nearest(tree.Nodes,target);
        for z = 1:100
            current = tree.Nodes(idx,:);
            delta = target-current;
            distance = max(abs(delta));
            if distance < 1e-9, reached=true; return; end
            next = current + delta*min(1,maxStep/distance);
            if ~edge_is_free(current,next), return; end
            tree.Nodes(end+1,:) = next;
            tree.Parent(end+1,1) = idx;
            idx = size(tree.Nodes,1);
            if max(abs(target-next)) < 1e-9, reached=true; return; end
        end
    end
    function path = trace_tree(tree,idx)
        indices = idx;
        while tree.Parent(indices(1)) ~= 0
            indices = [tree.Parent(indices(1)); indices]; %#ok<AGROW>
        end
        path = tree.Nodes(indices,:);
    end
end
