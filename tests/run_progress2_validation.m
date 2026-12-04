% Run after loading the project and supplying official task configuration.
project = setup_project();
cfg = task_config();
validate_task_parameters(cfg);
[robot, modelInfo] = load_progress2_robot();
rng(cfg.trainSeed, 'twister');
modelReport = test_robot_model(robot, cfg);
cfg = prepare_task_config(robot, cfg);
test_environment = create_environment(robot, cfg);
collisionReport = test_collision(robot, cfg);
resetReport = test_resets(robot, cfg, 20);
actionReport = test_action_sequences(robot, cfg);
baselinePolicySeed = 271828; % Separate reproducibility seed; not a task-brief value.
randomReport = test_random_policy(robot,cfg,baselinePolicySeed);
if ~isfolder(fullfile(project.Results, 'logs')), mkdir(fullfile(project.Results, 'logs')); end
save(fullfile(project.Results, 'logs', 'validation_report.mat'), ...
    'modelReport','collisionReport','resetReport','actionReport','randomReport');
disp(resetReport); disp(actionReport); disp(randomReport);

