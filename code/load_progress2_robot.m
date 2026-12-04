function [robot, info] = load_progress2_robot()
%LOAD_PROGRESS2_ROBOT Import the custom seven-axis arm and fixed gripper from URDF.
projectRoot = fileparts(fileparts(mfilename('fullpath')));
robotPackage = fullfile(projectRoot, 'robot', 'URDF');
urdfPath = fullfile(robotPackage, 'urdf', 'URDF.urdf');
if ~isfile(urdfPath)
    error('Progress2:UrdfNotFound', 'Custom robot URDF not found: %s', urdfPath);
end
robot = importrobot(urdfPath, 'DataFormat', 'row', 'MeshPath', robotPackage);

disp(robot.Base.Children)
disp(robot.Bodies{1}.Joint.Type)

if ~strcmp(robot.DataFormat, 'row')
    error('Progress2:DataFormat', 'importrobot did not return DataFormat="row".');
end
joints = robot_joint_info(robot);
qHome = homeConfiguration(robot);
if numel(qHome) ~= 9
    error('Progress2:ConfigurationSize', 'Expected nine nonfixed joints in the custom URDF.');
end
visualCount = numel(robot.Base.Visuals);
collisionCount = numel(robot.Base.Collisions);
for k = 1:numel(robot.Bodies)
    visualCount = visualCount + numel(robot.Bodies{k}.Visuals);
    collisionCount = collisionCount + numel(robot.Bodies{k}.Collisions);
end
if visualCount == 0 || collisionCount == 0
    error('Progress2:GeometryMissing', ...
        'Imported custom robot must contain visual and collision geometry.');
end
info = struct('ModelSource', urdfPath, 'ConfigurationSize', numel(qHome), ...
    'ArmDOF', numel(joints.ArmIndices), 'GripperDOF', numel(joints.FingerIndices), ...
    'JointNames', joints.JointNames, 'JointTypes', joints.JointTypes, ...
    'ArmJointNames', joints.JointNames(joints.ArmIndices), ...
    'FingerJointNames', joints.JointNames(joints.FingerIndices), ...
    'ArmLowerLimits', joints.ArmLower, 'ArmUpperLimits', joints.ArmUpper, ...
    'FingerLowerLimits', joints.FingerLower, 'FingerUpperLimits', joints.FingerUpper, ...
    'EndEffector', 'link7', 'VisualGeometryCount', visualCount, ...
    'CollisionGeometryCount', collisionCount, 'HomeConfiguration', qHome);
end