function report = run_ddpg_stage2(checkpoint,varargin)
%RUN_DDPG_STAGE2 Train, benchmark, or resume the Stage 2 curriculum.
% StageBudgetSteps is the total Stage 2 allocation, including prior official
% steps. Use 'ResumeStage2',true,'StageBudgetSteps',200000 to extend a run.
% EarlierFailedAttemptSteps is optional and excluded from official totals.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
report = train_ddpg_stage2(checkpoint,varargin{:});
end
