function report = train_ddpg_stage2(checkpoint,varargin)
%TRAIN_DDPG_STAGE2 Run Stage 2 from a fresh load of the Stage 1 checkpoint.
report = train_ddpg_curriculum_stage(2,checkpoint,varargin{:});
end
