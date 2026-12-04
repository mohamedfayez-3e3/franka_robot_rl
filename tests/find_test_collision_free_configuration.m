function armQ = find_test_collision_free_configuration(robot, seed)
%FIND_TEST_COLLISION_FREE_CONFIGURATION Find a provisional safe test start.
% Uniform sampling over imported model limits is used only to prepare isolated
% tests. It is not Team 10's official initial-state distribution.
if nargin < 2, seed = 7039; end
oldRng = rng;
rngCleanup = onCleanup(@() rng(oldRng));
rng(seed, 'twister');
joints = robot_joint_info(robot);
maxAttempts = 1000;
limitMargin = 0.05;
samplingLower = joints.ArmLower + limitMargin;
samplingUpper = joints.ArmUpper - limitMargin;
if any(samplingLower >= samplingUpper)
    error('Progress2:TestSamplingRange', ...
        'Imported joint limits leave no interior range for test-fixture sampling.');
end
for attempt = 1:maxAttempts
    armQ = samplingLower + rand(1,7) .* (samplingUpper-samplingLower);
    q = homeConfiguration(robot);
    q(joints.ArmIndices) = armQ;
    cfg = task_config();
    q(joints.FingerIndices) = cfg.gripperPositions;
    result = check_robot_self_collision(robot, q);
    if ~result.Valid
        error('Progress2:TestSelfCollisionCheckFailed', ...
            'Could not classify a candidate test pose: %s', result.Error);
    end
    if ~result.Collision, return; end
end
error('Progress2:NoTestSafeConfiguration', ...
    'No collision-free provisional start was found in %d imported-limit samples.', maxAttempts);
end
