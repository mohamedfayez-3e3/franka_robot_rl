function cfg = provisional_test_config(robot)
%PROVISIONAL_TEST_CONFIG Compatibility entry point for Progress 2 callers.
if nargin < 1, robot = []; end
cfg = working_task_config(robot);
end
