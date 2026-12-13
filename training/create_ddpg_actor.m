function actor = create_ddpg_actor(obsInfo,actInfo,maxJointIncrement,device)
%CREATE_DDPG_ACTOR Build the shared two-layer deterministic DDPG actor.
actorLayers=[featureInputLayer(17,'Normalization','none','Name','observation')
    fullyConnectedLayer(128,'Name','actor_fc1')
    reluLayer('Name','actor_relu1')
    fullyConnectedLayer(128,'Name','actor_fc2')
    reluLayer('Name','actor_relu2')
    fullyConnectedLayer(7,'Name','actor_fc_out')
    tanhLayer('Name','actor_tanh')
    scalingLayer('Scale',maxJointIncrement,'Name','actionScale')];
actorNet=dlnetwork(layerGraph(actorLayers));
actor=rlContinuousDeterministicActor(actorNet,obsInfo,actInfo, ...
    'ObservationInputNames',{'observation'});

actor.UseDevice = validatestring(device,{'cpu','gpu'});
end
