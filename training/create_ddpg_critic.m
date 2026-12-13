function critic = create_ddpg_critic(obsInfo,actInfo,device)
%CREATE_DDPG_CRITIC Initialize the validated two-layer DDPG Q network.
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
critic.UseDevice = device;
end
