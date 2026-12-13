function report = run_ddpg_stage1(varargin)
%RUN_DDPG_STAGE1 Run an explicitly selected Stage 1 diagnostic or training run.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
report = train_ddpg_stage1(varargin{:});
end
