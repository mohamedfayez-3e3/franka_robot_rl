function xyzTask = world_to_task_points(robot, xyzWorld, TWorldLink0)
%WORLD_TO_TASK_POINTS Express world-frame XYZ rows in the link0 task frame.
if ~isnumeric(xyzWorld) || size(xyzWorld, 2) ~= 3 || any(~isfinite(xyzWorld), 'all')
    error('Progress2:TaskPointShape', 'Input must be a finite N-by-3 XYZ array.');
end
if nargin < 3, TWorldLink0 = task_frame_transform(robot); end
xyzTask = TWorldLink0 \ [double(xyzWorld)'; ones(1, size(xyzWorld, 1))];
xyzTask = xyzTask(1:3, :)';
end
