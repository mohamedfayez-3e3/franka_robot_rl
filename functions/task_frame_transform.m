function TWorldLink0 = task_frame_transform(robot)
%TASK_FRAME_TRANSFORM Return the current robot's world-to-link0 pose.
% Progress 2 task coordinates remain in link0, the robot-base frame used by
% the professor starter and the pre-world-joint project URDF. The current
% rigidBodyTree is rooted at world, so this transform bridges task and model.
if ~any(strcmp(robot.BodyNames, 'link0'))
    error('Progress2:TaskFrameMissing', ...
        'The custom robot must contain link0 as the Progress 2 task frame.');
end
q = homeConfiguration(robot);
TWorldLink0 = getTransform(robot, q, 'link0');
if ~isequal(size(TWorldLink0), [4 4]) || any(~isfinite(TWorldLink0), 'all')
    error('Progress2:TaskFrameTransform', 'The world-to-link0 transform is invalid.');
end
end
