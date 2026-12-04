function report = train_ddpg_live(varargin)
%TRAIN_DDPG_LIVE Compatibility alias for the configured train_ddpg workflow.
% New runs should call run_ddpg. Legacy names are mapped to ddpg_config fields.
p=inputParser;
addParameter(p,'MaxTrainingSteps',300000,@(x)isnumeric(x)&&isscalar(x)&&x>=1);
addParameter(p,'Visualize',true,@(x)islogical(x)&&isscalar(x));
addParameter(p,'VisualizationFrequency',10,@(x)isnumeric(x)&&isscalar(x)&&x>=1);
addParameter(p,'ShowTrainingProgress',true,@(x)islogical(x)&&isscalar(x));
parse(p,varargin{:}); o=p.Results;
cfg=ddpg_config(struct('TrainingSteps',o.MaxTrainingSteps, ...
    'Visualize',o.Visualize,'VisualizationFrequency',o.VisualizationFrequency, ...
    'ShowTrainingProgress',o.ShowTrainingProgress));
report=train_ddpg(cfg);
end
