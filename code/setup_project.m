function project = setup_project()
%SETUP_PROJECT Add project folders to the MATLAB path and return paths.
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(projectRoot, 'code')));
addpath(genpath(fullfile(projectRoot, 'environment')));
addpath(genpath(fullfile(projectRoot, 'functions')));
addpath(genpath(fullfile(projectRoot, 'tests')));
resultsRoot = getenv('PROGRESS2_RESULTS_ROOT');
if isempty(resultsRoot), resultsRoot = fullfile(projectRoot, 'results'); end
project = struct('Root', projectRoot, ...
    'Urdf', fullfile(projectRoot, 'robot', 'URDF', 'urdf', 'URDF.urdf'), ...
    'RobotPackage', fullfile(projectRoot, 'robot', 'URDF'), ...
    'TaskConfig', fullfile(projectRoot, 'environment', 'task_config.m'), ...
    'Results', resultsRoot);
end
