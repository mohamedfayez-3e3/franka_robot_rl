function worldCorners = task_frame_box_world_corners(robot, box)
%TASK_FRAME_BOX_WORLD_CORNERS Transform link0-frame box corners to model world.
if ~isnumeric(box) || ~isequal(size(box), [3 2]) || any(~isfinite(box), 'all')
    error('Progress2:TaskBoxShape', 'Box must be a finite 3-by-2 min/max array.');
end
taskCorners = zeros(8,3);
for mask = 0:7
    for axisIndex = 1:3
        taskCorners(mask+1,axisIndex) = box(axisIndex,1+bitget(mask,axisIndex));
    end
end
worldCorners = task_to_world_points(robot, taskCorners);
end
