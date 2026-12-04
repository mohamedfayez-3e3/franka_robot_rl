function report = test_resets(robot, cfg, count)
%TEST_RESETS Generate and record collision-free reset states.
if nargin < 3, count = 20; end
if isfield(cfg, 'provenance') && ~isempty(cfg.provenance.provisionalFields)
    error('Progress2:ProvisionalResetValidation', ...
        'Official reset validation cannot use provisional test-fixture settings.');
end
cfg = prepare_task_config(robot, cfg);
joints = robot_joint_info(robot);
shared = struct('Robot', robot, 'Config', cfg, 'JointInfo', joints);
records = table((1:count)', strings(count,1), false(count,1), false(count,1), ...
    strings(count,1), strings(count,1), strings(count,1), strings(count,1), ...
    'VariableNames', {'Case','Status','SelfCollision','ObstacleCollision', ...
    'InitialConfiguration','TargetXYZ','ObstacleCenterXYZ','Error'});
for k = 1:count
    try
        [~, logged] = reset_environment(shared);
        self = check_robot_self_collision(robot, logged.Q);
        world = check_robot_obstacle_collision(robot, logged.Q, logged.Obstacle);
        valid = self.Valid && world.Valid && ~self.Collision && ~world.Collision;
        if valid, records.Status(k) = "valid"; else, records.Status(k) = "invalid"; end
        records.SelfCollision(k) = self.Collision;
        records.ObstacleCollision(k) = world.Collision;
        records.InitialConfiguration(k) = string(mat2str(logged.Q, 8));
        records.TargetXYZ(k) = string(mat2str(logged.Target, 8));
        records.ObstacleCenterXYZ(k) = string(mat2str(logged.ObstacleCenter, 8));
    catch err
        records.Status(k) = "error";
        records.Error(k) = string(err.message);
    end
end
project = setup_project(); out = fullfile(project.Results, 'tables');
if ~isfolder(out), mkdir(out); end
writetable(records, fullfile(out, 'reset_validation.csv'));
report = struct('Count', count, 'ValidCount', nnz(records.Status == "valid"), ...
    'Records', records, 'Passed', all(records.Status == "valid"), ...
    'OfficialConfigurationUsed', true, ...
    'ConfigurationLabel', cfg.provenance.configurationLabel);
end
