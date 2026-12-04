function info = panda_joint_info(robot)
%PANDA_JOINT_INFO Map row-configuration indices to arm and hand joints.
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
        error('Panda:UnsupportedJointType', 'Unsupported nonfixed joint type %s.', joint.Type);
    end
end
if numel(info.ArmIndices) ~= 7 || numel(info.FingerIndices) ~= 2
    error('Panda:JointLayout', 'Expected seven arm joints and two finger joints.');
end
if numel(homeConfiguration(robot)) ~= index
    error('Panda:ConfigurationSize', 'Configuration size differs from nonfixed joint count.');
end
end
