function info = robot_joint_info(robot)
%ROBOT_JOINT_INFO Map rigidBodyTree configuration indices to arm and gripper joints.
info = struct('ArmIndices', [], 'FingerIndices', [], 'ArmLower', [], 'ArmUpper', [], ...
    'FingerLower', [], 'FingerUpper', [], 'JointNames', strings(0,1), 'JointTypes', strings(0,1));
index = 0;
for k = 1:numel(robot.Bodies)
    joint = robot.Bodies{k}.Joint;
    if strcmpi(joint.Type, 'fixed'), continue; end
    index = index + 1;
    info.JointNames(end+1,1) = string(joint.Name);
    info.JointTypes(end+1,1) = string(joint.Type);
    if strcmpi(joint.Type, 'revolute')
        info.ArmIndices(end+1) = index;
        info.ArmLower(end+1) = joint.PositionLimits(1);
        info.ArmUpper(end+1) = joint.PositionLimits(2);
    elseif strcmpi(joint.Type, 'prismatic')
        info.FingerIndices(end+1) = index;
        info.FingerLower(end+1) = joint.PositionLimits(1);
        info.FingerUpper(end+1) = joint.PositionLimits(2);
    else
        error('Progress2:UnsupportedJointType', 'Unsupported nonfixed joint type %s.', joint.Type);
    end
end
expectedArm = "joint" + (1:7)';
expectedGripper = ["finger1_joint"; "finger2_joint"];
if numel(info.ArmIndices) ~= 7 || numel(info.FingerIndices) ~= 2 || ...
        ~isequal(info.JointNames(info.ArmIndices), expectedArm) || ...
        ~isequal(info.JointNames(info.FingerIndices), expectedGripper)
    error('Progress2:JointLayout', ...
        'Expected arm joints joint1..joint7 followed by finger1_joint and finger2_joint.');
end
if numel(homeConfiguration(robot)) ~= index
    error('Progress2:ConfigurationSize', 'Configuration size differs from nonfixed joint count.');
end
end