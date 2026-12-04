function report = test_configuration_requirements()
%TEST_CONFIGURATION_REQUIREMENTS Show which approved Team 10 fields are absent.
% This read-only config check does not need MATLAB toolboxes or a robot model.
setup_project();
cfg = task_config();
try
    validate_task_parameters(cfg);
catch err
    if ~strcmp(err.identifier, 'Progress2:MissingTaskParameters')
        rethrow(err);
    end
    report = struct('Complete', false, 'ErrorIdentifier', err.identifier, ...
        'MissingConfigurationMessage', err.message, ...
        'OfficialStarterSettingsRetained', true);
    fprintf('%s\n', err.message);
    project = setup_project();
    logDirectory = fullfile(project.Results, 'logs');
    if ~isfolder(logDirectory), mkdir(logDirectory); end
    save(fullfile(logDirectory, 'missing_team_configuration.mat'), 'report');
    return;
end
error('Progress2:ExpectedMissingConfiguration', ...
    'The current task_config unexpectedly contains every Team 10 parameter.');
end
