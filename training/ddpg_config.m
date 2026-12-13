function cfg = ddpg_config(overrides)
%DDPG_CONFIG DDPG run settings and source labels for Progress 2.
% Default environment values come from the team's working engineering config.
if nargin<1, overrides=struct(); end
project=setup_project();
robot=load_progress2_robot();
defaults=task_config();
base=struct();
base.TrainingSteps=defaults.budgetSteps; % project-config value; verify final Team 10 budget
base.UseProvisionalEnvironment=true;
base.TrainSeed=defaults.trainSeed;
base.ValidationSeed=defaults.tuningSeed; % separate from trainSeed and final evalSeed
base.ValidationCaseCount=10;
base.FinalEvalSeed=defaults.evalSeed; % metadata only; never used by this trainer
base.VisualizationFrequency=10;
base.MovingAverageWindow=10;
base.LogFlushFrequency=250;
base.CheckpointEveryEpisodes=10;
base.ReplayBufferLength=100000;
base.MiniBatchSize=128;
base.DiscountFactor=0.99;
base.ActorLearnRate=1e-4;
base.CriticLearnRate=1e-3;
base.GradientThreshold=1;
base.TargetSmoothFactor=0.001;
base.TargetUpdateFrequency=1;
base.OUInitialStd=0.003;
base.OUMinStd=0.001;
base.OUStdDecayRate=1e-5;
base.OutputRoot=fullfile(project.Results,'ddpg');
base.ResumeAgentFile='';
base.ValidationCaseSet=[];
base.ShowTrainingProgress=true;
base.Visualize=true;
if ~isstruct(overrides) || ~isscalar(overrides)
    error('Progress2:InvalidDDPGConfig','Overrides must be a scalar structure.');
end
names=fieldnames(overrides);
for k=1:numel(names), base.(names{k})=overrides.(names{k}); end
if isfield(overrides,'EnvironmentConfig')
    if ~isfield(overrides,'UseProvisionalEnvironment'), base.UseProvisionalEnvironment=false; end
    base.EnvironmentConfig=overrides.EnvironmentConfig;
    base.EnvironmentConfig=prepare_task_config(robot,base.EnvironmentConfig);
    base.EnvironmentProvenance='User-supplied project environment configuration; verify authority';
elseif base.UseProvisionalEnvironment
    base.EnvironmentConfig=working_task_config(robot);
    base.EnvironmentProvenance='PROVISIONAL ENGINEERING ASSUMPTIONS - NOT INSTRUCTOR APPROVED';
else
    error('Progress2:EnvironmentConfigRequired', ...
        'Supply EnvironmentConfig when UseProvisionalEnvironment is false.');
end
base.ProjectRoot=project.Root;
base.RobotUrdf=project.Urdf;
net=base.EnvironmentConfig.netSize;
base.Network=struct('Architecture',net.architecture, ...
    'HiddenUnits',repmat(net.hiddenUnits,1,net.numLayers), ...
    'Activation',net.activation,'ActorType','deterministic','CriticCount',1);
base.AgentSettingsProvenance='DDPG hyperparameters are design proposals; confirm with team before full run.';
base.BudgetProvenance='300000 is the value recorded in task_config.m; final approval/calibration remains required.';
integerFields={'TrainingSteps','ValidationCaseCount','VisualizationFrequency', ...
    'MovingAverageWindow','LogFlushFrequency','CheckpointEveryEpisodes', ...
    'ReplayBufferLength','MiniBatchSize'};
for k=1:numel(integerFields)
    value=base.(integerFields{k});
    if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value) || value<1 || value~=floor(value)
        error('Progress2:InvalidDDPGIntegerSetting','%s must be a positive integer.',integerFields{k});
    end
end
if base.TrainingSteps<base.EnvironmentConfig.maxSteps
    error('Progress2:TrainingBudgetTooSmall', ...
        'TrainingSteps must be at least maxSteps to enforce a no-overshoot episode-boundary cap.');
end
if ~isequal(base.FinalEvalSeed,defaults.evalSeed)
    error('Progress2:FinalEvaluationSeedReserved','Final evaluation seed 123 is reserved.');
end
if base.TrainSeed==base.ValidationSeed || base.TrainSeed==base.FinalEvalSeed || ...
        base.ValidationSeed==base.FinalEvalSeed
    error('Progress2:DDPGSeedOverlap','Training, validation, and final evaluation seeds must be distinct.');
end
if base.VisualizationFrequency<1 || base.VisualizationFrequency~=floor(base.VisualizationFrequency)
    error('Progress2:BadVisualizationFrequency','VisualizationFrequency must be a positive integer.');
end
cfg=base;
end



