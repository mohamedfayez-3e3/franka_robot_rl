function report = test_self_collision_termination(robot)
%TEST_SELF_COLLISION_TERMINATION Verify a self-contact is penalized and recoverable.
% The arm configurations below are test-only collision fixtures, not task starts.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
baseCfg = task_config();
joints = robot_joint_info(robot);
% Re-discovered against the updated link7 collision box in URDF commit
% urdf_update. Safe start has no self-contact; a -0.01 rad step on joint6
% produces the link5|link7 collision pair.
armBefore = [-1.3050820838 1.0238710776 2.3995996225 0.0174588419 ...
    2.7210001032 -1.6874816357 -2.2346783865];
action = zeros(1,7); action(6) = -baseCfg.maxIncrement;
armAfter = armBefore + action;
target = [0.65 0.30 0.60];
fixture = struct('Center',[10 10 10],'Radius',0.05);
obstacle = collisionSphere(fixture.Radius);
obstacle.Pose(1:3,4) = fixture.Center(:);
qBefore = make_full_configuration(robot,joints,armBefore,baseCfg.gripperPositions);
qAfter = make_full_configuration(robot,joints,armAfter,baseCfg.gripperPositions);
selfBefore = check_robot_self_collision(robot,qBefore);
selfAfter = check_robot_self_collision(robot,qAfter);
worldBefore = check_robot_obstacle_collision(robot,qBefore,obstacle);
worldAfter = check_robot_obstacle_collision(robot,qAfter,obstacle);
if ~selfBefore.Valid || ~selfAfter.Valid || selfBefore.Collision || ~selfAfter.Collision || ...
        ~any(string(selfAfter.CollisionPairs) == "link5|link7")
    error('Progress2:SelfCollisionFixtureInvalid', ...
        'The updated one-step fixture must be clear before the action and produce link5|link7 contact after it.');
end
if ~worldBefore.Valid || ~worldAfter.Valid || worldBefore.Collision || worldAfter.Collision
    error('Progress2:SelfCollisionFixtureWorldCollision', ...
        'The self-collision fixture also collides with the remote test sphere.');
end
T0 = getTransform(robot,qBefore,baseCfg.eeName);
T1 = getTransform(robot,qAfter,baseCfg.eeName);
point0 = world_to_task_points(robot,T0(1:3,4)');
point1 = world_to_task_points(robot,T1(1:3,4)');
if min(norm(point0-target),norm(point1-target)) <= baseCfg.posTol
    error('Progress2:SelfCollisionFixtureTargetTooClose', ...
        'The fixture target must not cause success before the collision is checked.');
end
[cfg,shared] = test_fixture_config(robot,armBefore,target,fixture);
[~,logged] = reset_environment(shared);
[~,reward,isDone,logged] = step_environment(action,logged,shared);
collisionStep=logged.StepCount;
collisionPairs=logged.History.CollidingBodyPairs(end);
severity=logged.History.CollisionSeverityEstimateM(end);
appliedPenalty=logged.History.CollisionPenalty(end);
collisionSelf=logged.History.SelfCollision(end);
collisionObstacle=logged.History.ObstacleCollision(end);
if isDone || logged.Status ~= "running" || ...
        ~logged.History.SelfCollision(end) || logged.History.ObstacleCollision(end)
    error('Progress2:SelfCollisionPenaltyFailed', ...
        'A minor self-collision did not remain recoverable in penalty mode.');
end
[~,recoveryReward,recoveryDone,logged] = step_environment(-action,logged,shared);
if recoveryDone || logged.History.SelfCollision(end) || ...
        ~logged.History.CollisionDetectionValid(end)
    error('Progress2:SelfCollisionRecoveryFailed', ...
        'The robot did not move out of the self-collision on the reverse action.');
end
report = struct('Status',logged.Status,'IsDone',isDone,'Reward',reward, ...
    'Action',action,'InitialArmConfiguration',armBefore, ...
    'FinalArmConfiguration',logged.Q(joints.ArmIndices), ...
    'SelfCollision',collisionSelf,'ObstacleCollision',collisionObstacle, ...
    'RecoveryReward',recoveryReward,'Recovered',true,'CollisionStep',collisionStep, ...
    'CollisionPairs',collisionPairs,'SeverityEstimateM',severity, ...
    'AppliedCollisionPenalty',appliedPenalty,'History',logged.History,'FixtureCenter',fixture.Center, ...
    'FixtureRadius',fixture.Radius,'EndEffectorFrame',cfg.eeName, ...
    'ConfigurationLabel',cfg.provenance.configurationLabel, ...
    'FixtureLabel','fixed one-step collision test; not an official task pose');
project = setup_project();
logDirectory = fullfile(project.Results,'logs');
if ~isfolder(logDirectory), mkdir(logDirectory); end
save(fullfile(logDirectory,'self_collision_test_fixture.mat'),'report');
end

function q = make_full_configuration(robot,joints,armQ,fingerOpening)
q = homeConfiguration(robot);
q(joints.ArmIndices) = armQ;
q(joints.FingerIndices) = fingerOpening;
end
