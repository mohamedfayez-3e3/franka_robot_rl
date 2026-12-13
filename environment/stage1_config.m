function cfg = stage1_config(robot)
%STAGE1_CONFIG Fixed, obstacle-free reaching derived from the validated task.
if nargin < 1 || isempty(robot), robot = load_progress2_robot(); end
cfg = working_task_config(robot);
cfg.curriculumStage = 1;
cfg.budgetSteps = 40000;
cfg.posTol = 0.05;
cfg.obstacleEnabled = false;
cfg.obstacleCenter = [0 0 0];
cfg.obstacleRadius = 0;
cfg.startConfigRanges = [cfg.qReady(:) cfg.qReady(:)];
cfg.targetXYZRanges = cfg.box;

% Check a joint-space prefix of the existing FK fixture at half the action
% limit. Select the first suitably near, in-bounds target on that prefix.
joints = robot_joint_info(robot);
q = homeConfiguration(robot);
q(joints.ArmIndices) = cfg.qReady;
q(joints.FingerIndices) = cfg.gripperPositions;
origin = task_position(robot,q,cfg.eeName);
delta = cfg.provisional.targetArmConfiguration - cfg.qReady;
segments = ceil(max(abs(delta))/(cfg.maxIncrement/2));
for k = 1:segments
    arm = cfg.qReady + (k/segments)*delta;
    if any(arm < joints.ArmLower | arm > joints.ArmUpper), break; end
    q(joints.ArmIndices) = arm;
    self = check_robot_self_collision(robot,q);
    if ~self.Valid || self.Collision, break; end
    target = task_position(robot,q,cfg.eeName);
    distance = norm(target-origin);
    if distance >= 0.07 && distance <= 0.12 && ...
            all(target >= cfg.box(:,1)' & target <= cfg.box(:,2)')
        cfg.reachableTargetSamples = target;
        cfg.stage1TargetArm = arm;
        cfg.stage1PathSteps = k;
        cfg = prepare_task_config(robot,cfg);
        return;
    end
end
error('Progress3:Stage1TargetUnavailable', ...
    'No nearby target passed the joint-limit, collision and workspace checks.');
end

function point = task_position(robot,q,eeName)
T = getTransform(robot,q,eeName);
point = world_to_task_points(robot,T(1:3,4)');
end
