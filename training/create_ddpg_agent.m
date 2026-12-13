function [agent,options,spec] = create_ddpg_agent(obsInfo,actInfo,envCfg,settings)
%CREATE_DDPG_AGENT Build the R2023a DDPG actor/critic for Progress 2.
% Both networks have two 128-unit fully connected ReLU hidden layers.
if nargin<4 || isempty(settings), settings=struct(); end
defaults=struct('OUInitialStd',0.003,'OUMinStd',0.001,'OUStdDecayRate',1e-5, ...
    'ReplayBufferLength',100000,'MiniBatchSize',128,'DiscountFactor',0.99, ...
    'ActorLearnRate',1e-4,'CriticLearnRate',1e-3,'GradientThreshold',1, ...
    'TargetSmoothFactor',0.001,'TargetUpdateFrequency',1,'UseDevice','cpu');
names=fieldnames(settings);
for k=1:numel(names), defaults.(names{k})=settings.(names{k}); end

actorLayers=[featureInputLayer(17,'Normalization','none','Name','observation')
    fullyConnectedLayer(128,'Name','actor_fc1')
    reluLayer('Name','actor_relu1')
    fullyConnectedLayer(128,'Name','actor_fc2')
    reluLayer('Name','actor_relu2')
    fullyConnectedLayer(7,'Name','actor_fc_out')
    tanhLayer('Name','actor_tanh')
    scalingLayer('Scale',envCfg.maxIncrement,'Name','actionScale')];
actorNet=dlnetwork(layerGraph(actorLayers));
actor=rlContinuousDeterministicActor(actorNet,obsInfo,actInfo, ...
    'ObservationInputNames',{'observation'});

criticGraph=layerGraph();
criticGraph=addLayers(criticGraph,featureInputLayer(17,'Normalization','none','Name','observation'));
criticGraph=addLayers(criticGraph,featureInputLayer(7,'Normalization','none','Name','action'));
criticGraph=addLayers(criticGraph,concatenationLayer(1,2,'Name','stateAction'));
criticGraph=addLayers(criticGraph,fullyConnectedLayer(128,'Name','critic_fc1'));
criticGraph=addLayers(criticGraph,reluLayer('Name','critic_relu1'));
criticGraph=addLayers(criticGraph,fullyConnectedLayer(128,'Name','critic_fc2'));
criticGraph=addLayers(criticGraph,reluLayer('Name','critic_relu2'));
criticGraph=addLayers(criticGraph,fullyConnectedLayer(1,'Name','q_value'));
criticGraph=connectLayers(criticGraph,'observation','stateAction/in1');
criticGraph=connectLayers(criticGraph,'action','stateAction/in2');
criticGraph=connectLayers(criticGraph,'stateAction','critic_fc1');
criticGraph=connectLayers(criticGraph,'critic_fc1','critic_relu1');
criticGraph=connectLayers(criticGraph,'critic_relu1','critic_fc2');
criticGraph=connectLayers(criticGraph,'critic_fc2','critic_relu2');
criticGraph=connectLayers(criticGraph,'critic_relu2','q_value');
criticNet=dlnetwork(criticGraph);
critic=rlQValueFunction(criticNet,obsInfo,actInfo, ...
    'ObservationInputNames',{'observation'},'ActionInputNames',{'action'});

device = validatestring(defaults.UseDevice,{'cpu','gpu'});
actor.UseDevice = device;
critic.UseDevice = device;

% The OU model uses the agent sample time in R2023a.
noise=rl.option.OrnsteinUhlenbeckActionNoise;
noise.InitialAction=zeros(7,1);
noise.Mean=zeros(7,1);
noise.StandardDeviation=defaults.OUInitialStd*ones(7,1);
noise.StandardDeviationMin=defaults.OUMinStd*ones(7,1);
noise.StandardDeviationDecayRate=defaults.OUStdDecayRate;
options=rlDDPGAgentOptions('SampleTime',envCfg.dt, ...
    'DiscountFactor',defaults.DiscountFactor, ...
    'MiniBatchSize',defaults.MiniBatchSize, ...
    'ExperienceBufferLength',defaults.ReplayBufferLength, ...
    'TargetSmoothFactor',defaults.TargetSmoothFactor, ...
    'TargetUpdateFrequency',defaults.TargetUpdateFrequency);
options.ActorOptimizerOptions=rlOptimizerOptions( ...
    'LearnRate',defaults.ActorLearnRate,'GradientThreshold',defaults.GradientThreshold);
options.CriticOptimizerOptions=rlOptimizerOptions( ...
    'LearnRate',defaults.CriticLearnRate,'GradientThreshold',defaults.GradientThreshold);
options.NoiseOptions=noise;
agent=rlDDPGAgent(actor,critic,options);
spec=struct('ActorHiddenUnits',[128 128],'ActorActivations',{{'relu','relu'}}, ...
    'CriticHiddenUnits',[128 128],'CriticActivations',{{'relu','relu'}}, ...
    'ActorType','deterministic','CriticCount',1, ...
    'ActionBounds',[-envCfg.maxIncrement envCfg.maxIncrement], ...
    'OUInitialStdRad',defaults.OUInitialStd,'OUMinStdRad',defaults.OUMinStd, ...
    'OUDecayRate',defaults.OUStdDecayRate, ...
    'ReplayBufferLength',defaults.ReplayBufferLength,'MiniBatchSize',defaults.MiniBatchSize, ...
    'DiscountFactor',defaults.DiscountFactor,'ActorLearnRate',defaults.ActorLearnRate, ...
    'CriticLearnRate',defaults.CriticLearnRate,'GradientThreshold',defaults.GradientThreshold, ...
    'Provenance','DDPG hyperparameters are proposals; not from the official project brief');
end
