function cfg = stage2_config(robot,stageBudgetSteps,variant,maxJointIncrement)
%STAGE2_CONFIG Fixed-target reaching with the original task obstacle.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
if nargin < 2 || isempty(stageBudgetSteps), stageBudgetSteps = 60000; end
if nargin < 3, variant = 'original'; end
variant = validatestring(variant,{'original','long-distance'});
cfg = working_task_config(robot);
if nargin >= 4 && ~isempty(maxJointIncrement), cfg.maxIncrement = maxJointIncrement; end
cfg.curriculumStage = 2;
cfg.budgetSteps = stageBudgetSteps;
cfg.trainSeed = 44;
cfg.posTol = 0.05;
cfg.obstacleEnabled = strcmp(variant,'original');
if ~cfg.obstacleEnabled, cfg.stage2Variant = variant; end
cfg.startConfigRanges = [cfg.qReady(:) cfg.qReady(:)];
cfg.targetXYZRanges = cfg.box;

joints = robot_joint_info(robot);
obstacle = collisionSphere(cfg.obstacleRadius);
obstacle.Pose(1:3,4) = cfg.obstacleCenter(:);
arms = [cfg.qReady; cfg.provisional.targetArmConfiguration];
points = zeros(2,3);
q = homeConfiguration(robot);
q(joints.FingerIndices) = cfg.gripperPositions;
for k = 1:2
    arm = arms(k,:);
    assert(all(arm >= joints.ArmLower & arm <= joints.ArmUpper), ...
        'Stage 2 endpoint violates arm joint limits.');
    q(joints.ArmIndices) = arm;
    self = check_robot_self_collision(robot,q);
    world = check_robot_obstacle_collision(robot,q,obstacle);
    assert(self.Valid && ~self.Collision && world.Valid && ...
        ~world.SelfCollision && ~world.Collision,'Stage 2 endpoint is not collision-free.');
    T = getTransform(robot,q,cfg.eeName);
    points(k,:) = world_to_task_points(robot,T(1:3,4)');
end
assert(norm(points(2,:)-points(1,:)) > cfg.posTol, ...
    'Stage 2 must start outside the success tolerance.');
assert(norm(points(2,:)-cfg.obstacleCenter) > cfg.obstacleRadius, ...
    'The Stage 2 target is inside the obstacle.');
cfg.reachableTargetSamples = points(2,:);
cfg = prepare_task_config(robot,cfg);
cfg.budgetSteps = double(cfg.budgetSteps);
end
