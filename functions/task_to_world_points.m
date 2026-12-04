function xyzWorld = task_to_world_points(robot, xyzTask)
%TASK_TO_WORLD_POINTS Express link0 task-frame XYZ rows in the model world.
if ~isnumeric(xyzTask) || size(xyzTask, 2) ~= 3 || any(~isfinite(xyzTask), 'all')
    error('Progress2:TaskPointShape', 'Input must be a finite N-by-3 XYZ array.');
end
TWorldLink0 = task_frame_transform(robot);
xyzWorld = TWorldLink0 * [double(xyzTask)'; ones(1, size(xyzTask, 1))];
xyzWorld = xyzWorld(1:3, :)';
end
