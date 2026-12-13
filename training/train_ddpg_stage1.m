function report = train_ddpg_stage1(varargin)
%TRAIN_DDPG_STAGE1 Run Stage 1 with a fresh agent.
report = train_ddpg_curriculum_stage(1,'',varargin{:});
end
