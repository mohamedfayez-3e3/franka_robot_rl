function [robot, info] = load_panda()
%LOAD_PANDA Load the MATLAB Robotics System Toolbox Franka Panda model.
% The supplied official Franka description is retained as a reference only.
robot = loadrobot("frankaEmikaPanda", "DataFormat", "row");
if ~strcmp(robot.DataFormat, 'row')
    error('Panda:DataFormat', 'loadrobot did not return DataFormat="row".');
end

joints = panda_joint_info(robot);
expectedArm = "panda_joint" + (1:7)';
expectedFingers = ["panda_finger_joint1"; "panda_finger_joint2"];
if ~isequal(joints.JointNames(joints.ArmIndices), expectedArm)
    error('Panda:ArmJointNames', 'Built-in model arm joints/order differ from the starter Panda.');
end
if ~isequal(joints.JointNames(joints.FingerIndices), expectedFingers)
    error('Panda:FingerJointNames', 'Built-in model hand joints/order differ from the starter Panda.');
end
if ~any(strcmp(robot.BodyNames, 'panda_hand'))
    error('Panda:EndEffector', 'Built-in model does not contain the required panda_hand frame.');
end

qHome = homeConfiguration(robot);
if numel(qHome) ~= numel(joints.JointNames)
    error('Panda:ConfigurationSize', ...
        'Full configuration length does not match the imported nonfixed joint count.');
end
visualCount = numel(robot.Base.Visuals);
collisionCount = numel(robot.Base.Collisions);
for k = 1:numel(robot.Bodies)
    visualCount = visualCount + numel(robot.Bodies{k}.Visuals);
    collisionCount = collisionCount + numel(robot.Bodies{k}.Collisions);
end
if visualCount == 0 || collisionCount == 0
    error('Panda:GeometryMissing', ...
        'Built-in Panda has no visual or collision geometry in the entire model.');
end

info = struct('ModelSource', 'MATLAB loadrobot("frankaEmikaPanda")', ...
    'ConfigurationSize', numel(qHome), 'ArmDOF', numel(joints.ArmIndices), ...
    'HandDOF', numel(joints.FingerIndices), 'JointNames', joints.JointNames, ...
    'JointTypes', joints.JointTypes, ...
    'ArmJointNames', joints.JointNames(joints.ArmIndices), ...
    'FingerJointNames', joints.JointNames(joints.FingerIndices), ...
    'ArmLowerLimits', joints.ArmLower, 'ArmUpperLimits', joints.ArmUpper, ...
    'FingerLowerLimits', joints.FingerLower, 'FingerUpperLimits', joints.FingerUpper, ...
    'EndEffector', 'panda_hand', 'VisualGeometryCount', visualCount, ...
    'CollisionGeometryCount', collisionCount, 'HomeConfiguration', qHome);
end
