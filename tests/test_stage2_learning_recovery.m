function report = test_stage2_learning_recovery(checkpoint,gpuIndex)
%TEST_STAGE2_LEARNING_RECOVERY Validate both task variants and model initialization.
% Runs policy inference and route replay, with no training.
if nargin < 2, gpuIndex = 1; end
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
oldRng = rng;
cleanup = onCleanup(@() rng(oldRng)); %#ok<NASGU>
hardware = stage1_device('gpu',gpuIndex,false);
robot = load_progress2_robot();
original = stage2_config(robot);
distance = stage2_config(robot,[],'long-distance');
expected = original;
expected.obstacleEnabled = false;
assert(isequaln(rmfield(distance,'stage2Variant'),expected));
assert(original.obstacleRadius == 0.05 && original.posTol == 0.05);
shared = struct('Robot',robot,'Config',original,'JointInfo',robot_joint_info(robot));
[obs,logged] = reset_environment(shared);
start = obs(8:10)';
target = logged.Target;
segment = target-start;
t = dot(original.obstacleCenter-start,segment)/dot(segment,segment);
assert(t > 0 && t < 1 && norm(start+t*segment-original.obstacleCenter) < original.obstacleRadius);
[actions,~,route] = find_collision_free_joint_route(robot,original.qReady, ...
    original.provisional.targetArmConfiguration,logged.Obstacle,original.provisional.routeSeed,2500);
assert(route.Found && ~isempty(actions) && size(actions,1) <= original.maxSteps);
routeSteps = zeros(1,2);
configs = {original,distance};
for k = 1:2
    shared.Config = configs{k};
    [startObservation,logged] = reset_environment(shared);
    assert(isequal(startObservation,obs) && isempty(logged.Obstacle) == (k == 2));
    for step = 1:size(actions,1)
        [~,~,done,logged] = step_environment(actions(step,:),logged,shared);
        assert(logged.History.GeometryValid(end) && ~logged.History.SelfCollision(end) && ...
            ~logged.History.ObstacleCollision(end) && ~logged.History.JointLimitViolation(end));
        if done, break; end
    end
    assert(logged.Status=="success" && logged.StepCount <= original.maxSteps);
    routeSteps(k) = logged.StepCount;
end

settings = struct('Stage1Steps',12414,'Environment','original','LearningRate','original', ...
    'CriticInitialization','preserve');
rng(44,'twister');
[control,c] = initialize_stage2_recovery(checkpoint,original,settings);
settings.CriticInitialization = 'fresh';
rng(44,'twister');
[fresh,f] = initialize_stage2_recovery(checkpoint,original,settings);
assert(c.ActorWeightsPreserved && c.CriticWeightsPreserved && ...
    f.ActorWeightsPreserved && ~f.CriticWeightsPreserved);
assert(control.ExperienceBuffer.Length == 0 && fresh.ExperienceBuffer.Length == 0);
assert(isequaln(ddpg_exploration_settings(control),ddpg_exploration_settings(fresh)));
assert(c.ActorLearnRate == f.ActorLearnRate && c.CriticLearnRate == f.CriticLearnRate);
assert(isequal(ddpg_cpu_value(getAction(getActor(control),{obs})), ...
    ddpg_cpu_value(getAction(getActor(fresh),{obs}))));
verify_ddpg_device(control,obs,hardware);
verify_ddpg_device(fresh,obs,hardware);
report = struct('Passed',true,'OriginalRouteSteps',routeSteps(1), ...
    'LongDistanceRouteSteps',routeSteps(2),'Control',c,'FreshCritic',f);
end
