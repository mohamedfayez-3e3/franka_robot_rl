function report = test_ddpg_agent_architecture()
%TEST_DDPG_AGENT_ARCHITECTURE Construct and exercise an untrained DDPG agent.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
oldRng = rng;
oldResultsRoot = getenv('PROGRESS2_RESULTS_ROOT');
cleanup = onCleanup(@() restore_session(oldRng,oldResultsRoot)); %#ok<NASGU>
stamp = char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'));
outputDir = fullfile(root,'results',['task02_ddpg_architecture_' stamp]);
assert(~isfolder(outputDir),'Task 02 results directory already exists.');
mkdir(outputDir);
setenv('PROGRESS2_RESULTS_ROOT',outputDir);

config = ddpg_config();
robot = load_progress2_robot();
cfg = working_task_config(robot);
assert(isequaln(config.EnvironmentConfig,cfg),'DDPG and working configurations differ.');
assert(cfg.dt == 0.05 && cfg.maxSteps == 400 && cfg.maxIncrement == 0.01);
assert(config.TrainingSteps == cfg.budgetSteps && config.TrainingSteps == 300000);
assert(isequal([config.TrainSeed config.ValidationSeed config.FinalEvalSeed],[42 43 123]));

% The observer allows the test to inspect the finger joints and terminal status.
last = [];
joints = robot_joint_info(robot);
env = create_environment(robot,cfg,@observe);
obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);
assert(isequal(obsInfo.Dimension,[17 1]) && isequal(actInfo.Dimension,[7 1]));
assert(all(actInfo.LowerLimit == -0.01) && all(actInfo.UpperLimit == 0.01));
rng(config.TrainSeed,'twister');
[agent,options] = create_ddpg_agent(obsInfo,actInfo,cfg,config);
agent.UseExplorationPolicy = false;
assert(agent.AgentOptions.SampleTime == cfg.dt && options.SampleTime == cfg.dt);
assert(options.DiscountFactor == config.DiscountFactor && ...
    options.ExperienceBufferLength == config.ReplayBufferLength && ...
    options.MiniBatchSize == config.MiniBatchSize && ...
    options.TargetSmoothFactor == config.TargetSmoothFactor && ...
    options.TargetUpdateFrequency == config.TargetUpdateFrequency);
assert(options.ActorOptimizerOptions.LearnRate == config.ActorLearnRate && ...
    options.CriticOptimizerOptions.LearnRate == config.CriticLearnRate && ...
    options.ActorOptimizerOptions.GradientThreshold == config.GradientThreshold && ...
    options.CriticOptimizerOptions.GradientThreshold == config.GradientThreshold);
noise = options.NoiseOptions;
assert(isa(noise,'rl.option.OrnsteinUhlenbeckActionNoise'));
assert(isequal(noise.StandardDeviation,config.OUInitialStd*ones(7,1)) && ...
    isequal(noise.StandardDeviationMin,config.OUMinStd*ones(7,1)) && ...
    noise.StandardDeviationDecayRate == config.OUStdDecayRate);

actor = getActor(agent);
critic = getCritic(agent);
assert(isscalar(critic),'Expected exactly one DDPG critic.');
actorNet = getModel(actor);
criticNet = getModel(critic);
a = actorNet.Layers;
c = criticNet.Layers;
assert_layer_property(a,'observation','InputSize',17);
assert_layer_property(c,'observation','InputSize',17);
assert_layer_property(c,'action','InputSize',7);
assert_layer_property(a,'actor_fc_out','OutputSize',7);
assert_layer_property(c,'q_value','OutputSize',1);
assert_layer_property(a,'actionScale','Scale',cfg.maxIncrement);
assert_layer_property(a,'actionScale','Bias',0);
for i = 1:2
    assert_layer_property(a,sprintf('actor_fc%d',i),'OutputSize',128);
    assert_layer_property(c,sprintf('critic_fc%d',i),'OutputSize',128);
    assert(isa(a(strcmp({a.Name},sprintf('actor_relu%d',i))),'nnet.cnn.layer.ReLULayer'));
    assert(isa(c(strcmp({c.Name},sprintf('critic_relu%d',i))),'nnet.cnn.layer.ReLULayer'));
end
assert(isa(a(strcmp({a.Name},'actor_tanh')),'nnet.cnn.layer.TanhLayer'));
assert_layer_property(c,'stateAction','NumInputs',2);
assert_layer_property(c,'stateAction','Dim',1);
assert(isequal(string(a(end).Name),"actionScale"));
assert(isequal(string(c(end).Name),"q_value"));
hasEdge = @(net,source,dest) any(string(net.Connections.Source)==source & ...
    string(net.Connections.Destination)==dest);
assert(hasEdge(actorNet,"actor_tanh","actionScale"));
assert(hasEdge(criticNet,"observation","stateAction/in1") && ...
    hasEdge(criticNet,"action","stateAction/in2"));

[aLayers,aParameters] = layer_summary(actorNet);
[cLayers,cParameters] = layer_summary(criticNet);
assert(aParameters == 19719 && cParameters == 19841);
writetable(aLayers,fullfile(outputDir,'actor_layers.csv'));
writetable(cLayers,fullfile(outputDir,'critic_layers.csv'));
writetable(actorNet.Connections,fullfile(outputDir,'actor_connections.csv'));
writetable(criticNet.Connections,fullfile(outputDir,'critic_connections.csv'));
save(fullfile(outputDir,'networks.mat'),'actorNet','criticNet');

observations = zeros(0,17);
actions = zeros(0,7);
qValues = zeros(0,1);
rewards = zeros(0,1);
terminal = false(0,1);
episodeIDs = zeros(0,1);
stepIDs = zeros(0,1);
for episode = 1:5
    observation = reset(env);
    assert_gripper();
    for k = 1:5
        assert_observation(observation);
        action = unwrap(getAction(agent,{observation}));
        actorAction = unwrap(getAction(actor,{observation}));
        assert(isnumeric(action) && isreal(action) && isequal(size(action),[7 1]) && ...
            all(isfinite(action)),'Invalid deterministic action.');
        assert(all(action >= actInfo.LowerLimit - 1e-9 & ...
            action <= actInfo.UpperLimit + 1e-9),'Action exceeded environment bounds.');
        assert(max(abs(double(action)-double(actorAction))) <= 1e-9, ...
            'Agent action differs from its deterministic actor.');

        % Compare physical actions with the actual pre-scaling tanh output.
        u = predict(actorNet,dlarray(single(observation),'CB'),'Outputs','actor_tanh');
        u = double(extractdata(u(:)));
        assert(max(abs(double(action)-cfg.maxIncrement*u)) <= 1e-8, ...
            'The actor did not apply physical action scaling exactly once.');
        qValue = unwrap(getValue(critic,{observation},{action}));
        assert(isnumeric(qValue) && isreal(qValue) && isscalar(qValue) && isfinite(qValue), ...
            'Critic must return one finite Q-value.');
        [nextObservation,reward,done] = step(env,action);
        assert_observation(nextObservation);
        assert(isnumeric(reward) && isreal(reward) && isscalar(reward) && isfinite(reward));
        assert(isscalar(done) && (done == 0 || done == 1) && logical(done) == (last.Status ~= "running"));
        assert(last.History.GeometryValid(end),'Inference transition had invalid collision geometry.');
        assert_gripper();

        observations(end+1,:) = observation(:)'; %#ok<AGROW>
        actions(end+1,:) = action(:)'; %#ok<AGROW>
        qValues(end+1,1) = qValue; %#ok<AGROW>
        rewards(end+1,1) = reward; %#ok<AGROW>
        terminal(end+1,1) = done; %#ok<AGROW>
        episodeIDs(end+1,1) = episode; %#ok<AGROW>
        stepIDs(end+1,1) = k; %#ok<AGROW>
        if done, break; end
        observation = nextObservation;
    end
end

test_action_clipping(robot);
jointLimit = test_joint_limit_termination(robot);
selfContact = test_self_collision_termination(robot);
obstacleContact = test_obstacle_collision_termination(robot);
assert(jointLimit.IsDone && jointLimit.Status == "joint_limit");
assert(selfContact.IsDone && selfContact.Status == "severe_collision");
assert(obstacleContact.IsDone && obstacleContact.Status == "severe_collision");
shared = struct('Robot',robot,'Config',cfg,'JointInfo',joints);
[~,atLimit] = reset_environment(shared);
assert(atLimit.PreviousDistance > cfg.posTol);
atLimit.StepCount = cfg.maxSteps - 2;
[~,~,doneBefore,atLimit] = step_environment(zeros(7,1),atLimit,shared);
[~,~,doneAt,atLimit] = step_environment(zeros(7,1),atLimit,shared);
assert(~doneBefore && doneAt && atLimit.Status == "time_limit" && atLimit.StepCount == 400);
save(fullfile(outputDir,'episode_limit.mat'),'doneBefore','doneAt','atLimit');

transitions = table(episodeIDs,stepIDs,observations,actions,qValues,rewards,terminal, ...
    'VariableNames',{'Episode','Step','Observation','ActionRad','QValue','Reward','Terminal'});
writetable(transitions,fullfile(outputDir,'inference_transitions.csv'));
report = struct('Passed',true,'OutputDirectory',outputDir,'MATLABVersion',version, ...
    'Toolboxes',ver,'ResetCount',5,'TransitionCount',height(transitions), ...
    'ActorTrainableParameters',aParameters,'CriticTrainableParameters',cParameters, ...
    'SampleTime',options.SampleTime,'OUTheta',noise.MeanAttractionConstant, ...
    'ExplorationDisabled',~agent.UseExplorationPolicy,'TrainingPerformed',false);
save(fullfile(outputDir,'report.mat'),'report','options','cfg');
disp(report);

    function observe(~,~,logged,~,~)
        last = logged;
    end

    function assert_gripper()
        assert(isequal(last.Q(joints.FingerIndices),cfg.gripperPositions), ...
            'The fixed finger coordinates changed.');
    end
end

function assert_layer_property(layers,name,property,expected)
layer = layers(strcmp({layers.Name},name));
assert(isscalar(layer),'Expected one layer named %s.',name);
assert(isequal(double(layer.(property)),expected),'Unexpected %s on %s.',property,name);
end

function value = unwrap(value)
if iscell(value)
    assert(isscalar(value),'Expected one channel.');
    value = value{1};
end
end

function assert_observation(observation)
assert(isnumeric(observation) && isreal(observation) && ...
    isequal(size(observation),[17 1]) && all(isfinite(observation)), ...
    'Invalid environment observation.');
end

function [summary,total] = layer_summary(net)
layers = net.Layers;
names = string({layers.Name})';
types = strings(numel(layers),1);
details = strings(numel(layers),1);
parameters = zeros(numel(layers),1);
learnables = net.Learnables;
for i = 1:numel(layers)
    layer = layers(i);
    types(i) = string(class(layer));
    if isprop(layer,'InputSize')
        details(i) = "InputSize=" + mat2str(layer.InputSize);
    elseif isprop(layer,'OutputSize')
        details(i) = "OutputSize=" + mat2str(layer.OutputSize);
    elseif isprop(layer,'Scale')
        details(i) = "Scale=" + mat2str(layer.Scale) + ", Bias=" + mat2str(layer.Bias);
    elseif isprop(layer,'NumInputs') && isprop(layer,'Dim')
        details(i) = "Inputs=" + layer.NumInputs + ", Dim=" + layer.Dim;
    end
    rows = string(learnables.Layer) == names(i);
    parameters(i) = sum(cellfun(@numel,learnables.Value(rows)));
end
total = sum(parameters);
summary = table(names,types,details,parameters, ...
    'VariableNames',{'Layer','Type','Details','TrainableParameters'});
end

function restore_session(oldRng,oldResultsRoot)
rng(oldRng);
setenv('PROGRESS2_RESULTS_ROOT',oldResultsRoot);
end
