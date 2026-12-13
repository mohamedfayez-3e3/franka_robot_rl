function report = run_ddpg_stage2(checkpoint,varargin)
%RUN_DDPG_STAGE2 Continue a saved Stage 1 agent in the Stage 2 environment.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
report = train_ddpg_stage2(checkpoint,varargin{:});
end
