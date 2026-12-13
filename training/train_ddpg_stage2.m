function report = train_ddpg_stage2(checkpoint,varargin)
%TRAIN_DDPG_STAGE2 Run a Stage 2 curriculum segment.
report = train_ddpg_curriculum_stage(2,checkpoint,varargin{:});
end
