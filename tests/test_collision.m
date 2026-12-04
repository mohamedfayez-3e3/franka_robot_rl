function report = test_collision(robot, cfg)
%TEST_COLLISION Exercise custom robot self/world collision checks.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
if nargin < 2 || isempty(cfg), cfg = task_config(); end
joints = robot_joint_info(robot);
safeArmQ = find_test_collision_free_configuration(robot, 7079);
q = homeConfiguration(robot);
q(joints.ArmIndices) = safeArmQ;
q(joints.FingerIndices) = cfg.gripperPositions;
self = check_robot_self_collision(robot, q);
if ~self.Valid
    error('Progress2:CollisionCheckFailed', 'Self check failed: %s', self.Error);
end
obstacle = collisionSphere(0.05);
obstacle.Pose(1:3,4) = [10; 10; 10];
world = check_robot_obstacle_collision(robot, q, obstacle);
if ~world.Valid
    error('Progress2:CollisionCheckFailed', 'Robot/world check failed: %s', world.Error);
end
if world.SelfCollision ~= self.Collision
    error('Progress2:CollisionFlagOrder', ...
        'World check self flag does not agree with the separate self-collision check.');
end
if world.Collision
    error('Progress2:UnexpectedWorldCollision', 'The distant test sphere was reported in collision.');
end
assert(self.Valid && world.Valid);
report = struct('SelfCheckValid', self.Valid, 'SelfCollisionAtTestPose', self.Collision, ...
    'SelfNaNSeparationCount', nnz(self.NaNSeparationPairs), ...
    'SelfInfiniteSeparationCount', nnz(self.InfiniteSeparationPairs), ...
    'WorldCheckSelfCollision', world.SelfCollision, 'WorldCheckValid', world.Valid, ...
    'DistantFixtureCollision', world.Collision, ...
    'WorldNaNSeparationCount', nnz(world.NaNSeparationPairs), ...
    'WorldInfiniteSeparationCount', nnz(world.InfiniteSeparationPairs), ...
    'WorldSeparation', world.Separation, ...
    'Note', 'Test-only distant sphere; NaN/Inf separation values remain pair-level diagnostics.');
end