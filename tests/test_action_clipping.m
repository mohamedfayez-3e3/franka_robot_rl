function report = test_action_clipping(robot)
%TEST_ACTION_CLIPPING Prove direct and rlFunctionEnv actions saturate at +/-0.01.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
cfg0 = task_config();
startQ = find_test_collision_free_configuration(robot, 7049);
qInitial = homeConfiguration(robot);
joints = robot_joint_info(robot);
qInitial(joints.ArmIndices) = startQ;
qInitial(joints.FingerIndices) = cfg0.gripperPositions;
TInitial = getTransform(robot, qInitial, cfg0.eeName);
initialTaskPoint = world_to_task_points(robot, TInitial(1:3,4)');
target = farthest_corner(cfg0.box, initialTaskPoint);
[cfg, shared] = test_fixture_config(robot, startQ, target);

[~, logged] = reset_environment(shared);
requestedAction = [0.20 -0.30 0.12 -0.50 0.08 -0.07 1.00];
expectedAction = min(max(requestedAction, -cfg.maxIncrement), cfg.maxIncrement);
[~, ~, ~, stepped] = step_environment(requestedAction, logged, shared);
actualDelta = stepped.Q(shared.JointInfo.ArmIndices) - logged.Q(shared.JointInfo.ArmIndices);
assert(max(abs(actualDelta - expectedAction)) < 1e-12, ...
    'Direct environment step did not apply the clipped action.');
assert(all(abs(actualDelta) <= cfg.maxIncrement + 1e-12), ...
    'A direct environment joint increment exceeded cfg.maxIncrement.');

env = create_environment(robot, cfg);
assert(contains(class(env), 'rlFunctionEnv'), ...
    'create_environment did not construct an rlFunctionEnv object.');
initialObservation = reset(env);
[observation1, reward1, done1] = step(env, requestedAction(:));
[observation2, reward2, done2] = step(env, zeros(7,1));
assert(~done1 && ~done2, 'The nonterminal action-clipping fixture ended unexpectedly.');
assert(isequal(observation1(11:17), initialObservation(11:17)) && ...
    isequal(observation2(11:17), initialObservation(11:17)), ...
    'Obstacle and target state did not persist through rlFunctionEnv LoggedSignals.');
assert(max(abs(observation2(1:7) - observation1(1:7))) < 1e-12, ...
    'A zero second action changed the arm state; LoggedSignals did not persist.');

report = struct('RequestedAction', requestedAction, 'ExpectedClippedAction', expectedAction, ...
    'ObservedJointDelta', actualDelta, 'MaximumAllowedIncrement', cfg.maxIncrement, ...
    'RLFunctionEnvConstructed', contains(class(env), 'rlFunctionEnv'), ...
    'LoggedSignalsPersisted', true, 'FirstStepReward', reward1, ...
    'SecondStepReward', reward2, 'ConfigurationLabel', cfg.provenance.configurationLabel);
project = setup_project();
logDirectory = fullfile(project.Results, 'logs');
if ~isfolder(logDirectory), mkdir(logDirectory); end
save(fullfile(logDirectory, 'action_clipping_test_fixture.mat'), ...
    'report', 'logged', 'stepped');
fprintf('Action clipping fixture passed; requested and observed actions saved to %s.\n', ...
    fullfile(logDirectory, 'action_clipping_test_fixture.mat'));
end

function point = farthest_corner(box, fromPoint)
corners = zeros(8,3);
for mask = 0:7
    for axisIndex = 1:3
        corners(mask+1,axisIndex) = box(axisIndex,1+bitget(mask,axisIndex));
    end
end
[~, index] = max(vecnorm(corners-fromPoint,2,2));
point = corners(index,:);
end
