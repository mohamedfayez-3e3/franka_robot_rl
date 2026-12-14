function report = audit_ddpg_learning_failure(stage1,varargin)
%AUDIT_DDPG_LEARNING_FAILURE Offline inference, differentiation and route replay.
% Never calls train, learn, or the held-out final evaluation cases.
p = inputParser;
addParameter(p,'GPUIndex',1);
addParameter(p,'Checkpoints',{});
addParameter(p,'RandomEpisodes',10,@(x)isnumeric(x) && isscalar(x) && x >= 1 && x <= 50 && x == fix(x));
parse(p,varargin{:});
opt = p.Results;
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'code'),fullfile(root,'environment'),fullfile(root,'functions'), ...
    fullfile(root,'training'),fullfile(root,'tests'));
cpuRng = rng;
cpuCleanup = onCleanup(@() rng(cpuRng)); %#ok<NASGU>
gpuRng = parallel.gpu.rng;
gpuCleanup = onCleanup(@() parallel.gpu.rng(gpuRng)); %#ok<NASGU>
hardware = stage1_device('gpu',opt.GPUIndex,false);
robot = load_progress2_robot();
cfg = stage2_config(robot);
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot), ...
    'TaskFrameTransform',task_frame_transform(robot));
folder = fullfile(root,'results','progress3','ddpg','stage_02','audit', ...
    char(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(folder));
mkdir(folder);
report = struct('OutputDirectory',folder,'Hardware',hardware,'TrainingTransitions',0, ...
    'OfficialStage2StepsAdded',0,'Seed',44,'MATLABVersion',version);
settings = struct('Stage1Steps',12414,'Environment','original','LearningRate','original', ...
    'CriticInitialization','fresh','ActorInitialization','fresh','Seed',44);
report.Reproducibility = audit_initialization(stage1,shared,settings,folder);
[agent,transfer] = initialize_stage2_recovery(stage1,cfg,settings);
report.Transfer = transfer;
report.Exploration = ddpg_exploration_settings(agent);
save(fullfile(folder,'checkpoint_exploration.mat'),'opt','cfg','transfer','report');
writelines(string(jsonencode(report.Exploration,'PrettyPrint',true)),fullfile(folder,'checkpoint_exploration.json'));

% All tasks below use the training reset and offline test-only routes.
seed_streams();
[obs,logged] = reset_environment(shared);
[actions,waypoints,route] = find_collision_free_joint_route(robot,cfg.qReady, ...
    cfg.provisional.targetArmConfiguration,logged.Obstacle,cfg.provisional.routeSeed,2500,cfg.maxIncrement);
assert(route.Found && ~isempty(actions));
[feasible,states] = rollout(shared,actions,[],false);
assert(feasible.Status == "success",'The existing route failed through the actual environment.');
[zero,~] = rollout(shared,zeros(cfg.maxSteps,7),[],false);
assert(zero.Status == "time_limit");
delta = cfg.provisional.targetArmConfiguration-cfg.qReady;
n = ceil(max(abs(delta))/cfg.maxIncrement);
[collision,~] = rollout(shared,repmat(delta/n,n,1),[],false);
assert(collision.Status == "severe_collision" && any(collision.History.ObstacleCollision));
limitTask = shared;
arm = cfg.qReady;
arm(1) = shared.JointInfo.ArmLower(1)+cfg.maxIncrement/2;
limitTask.Config.startConfigRanges = [arm(:) arm(:)];
limitActions = zeros(1,7);
limitActions(1) = -cfg.maxIncrement;
[limit,~] = rollout(limitTask,limitActions,[],false);
assert(limit.Status == "joint_limit");
returns = [return_row("feasible_route",feasible,agent);return_row("zero_timeout",zero,agent); ...
    return_row("early_obstacle",collision,agent);return_row("joint_limit_fixture",limit,agent)];
traces = {feasible.History,zero.History,collision.History,limit.History};
seed_streams();
for k = 1:opt.RandomEpisodes
    randomActions = cfg.maxIncrement*(2*rand(cfg.maxSteps,7)-1);
    [random,visited] = rollout(shared,randomActions,[],false);
    returns = [returns;return_row("random_"+k,random,agent)]; %#ok<AGROW>
    traces{end+1} = random.History; %#ok<AGROW>
    states = [states visited]; %#ok<AGROW>
end
writetable(returns,fullfile(folder,'returns.csv'));
save(fullfile(folder,'reward_traces.mat'),'traces','actions','waypoints','route','returns');
report.Returns = returns;
report.Curriculum = audit_curriculum(shared,actions,folder);
states = states(:,unique(round(linspace(1,size(states,2),min(128,size(states,2))))));
featureNames = [compose('Joint%dRad',1:7),compose('EEM%d',1:3), ...
    compose('ObstacleM%d',1:3),compose('TargetM%d',1:3),"RadiusM"]';
ranges = table(featureNames,min(states,[],2),max(states,[],2),mean(states,2),std(states,0,2), ...
    'VariableNames',{'Feature','Min','Max','Mean','Std'});
writetable(ranges,fullfile(folder,'observation_ranges.csv'));
save(fullfile(folder,'representative_states.mat'),'states','featureNames');
report.Networks = audit_network(agent,states,"initial_fresh",folder);
evaluations = struct2table(evaluate_stage2_policy(agent,shared));
evaluations.Model = "initial_fresh";
settings.ActorInitialization = 'preserve';
control = initialize_stage2_recovery(stage1,cfg,settings);
report.Networks = [report.Networks;audit_network(control,states,"initial_preserved",folder)];
row = struct2table(evaluate_stage2_policy(control,shared));
row.Model = "initial_preserved";
evaluations = [evaluations;row];
checkpoints = cellstr(string(opt.Checkpoints));
for k = 1:numel(checkpoints)
    saved = load(checkpoints{k},'agent');
    assert(isfield(saved,'agent'));
    spec = getActionInfo(saved.agent);
    assert(all(spec.UpperLimit == cfg.maxIncrement), ...
        'Audit trained checkpoints with 0.01 rad action bounds.');
    report.Networks = [report.Networks;audit_network(saved.agent,states,"trained_"+k,folder)];
    row = struct2table(evaluate_stage2_policy(saved.agent,shared));
    row.Model = "trained_"+k;
    evaluations = [evaluations;row]; %#ok<AGROW>
end
writetable(report.Networks,fullfile(folder,'network_summary.csv'));
writetable(evaluations,fullfile(folder,'deterministic_policy_evaluations.csv'));
report.ExplorationRollouts = audit_exploration(stage1,shared,settings,folder,opt.RandomEpisodes);
report.StartDistanceM = norm(obs(8:10)-obs(14:16));
stage1metadata = load(stage1,'cfg');
report.Stage1DistanceM = norm(obs(8:10)-stage1metadata.cfg.reachableTargetSamples(:));
report.ZeroTimeoutExact = struct('Undiscounted',-cfg.maxSteps*cfg.reward.stepPenalty, ...
    'Discounted',-cfg.reward.stepPenalty*(1-agent.AgentOptions.DiscountFactor^cfg.maxSteps)/ ...
    (1-agent.AgentOptions.DiscountFactor));
assert(abs(zero.PreviousDistance-zero.History.Distance(1)) < 1e-12);
assert(agent.ExperienceBuffer.Length == 0 && control.ExperienceBuffer.Length == 0);
save(fullfile(folder,'audit_report.mat'),'report','-v7.3');
writelines(string(jsonencode(report,'PrettyPrint',true)),fullfile(folder,'audit_report.json'));
end

function result = audit_initialization(checkpoint,shared,settings,folder)
seed_streams();
before = struct('CPU',rng,'GPU',parallel.gpu.rng);
env = create_environment(shared.Robot,shared.Config,[],5000); %#ok<NASGU>
after = struct('CPU',rng,'GPU',parallel.gpu.rng);
[production,p] = initialize_stage2_recovery(checkpoint,shared.Config,settings);
seed_streams();
[validation,v] = initialize_stage2_recovery(checkpoint,shared.Config,settings);
assert(strcmp(p.ActorFingerprint,v.ActorFingerprint) && strcmp(p.CriticFingerprint,v.CriticFingerprint));
settings.ActorInitialization = 'preserve';
[control,c] = initialize_stage2_recovery(checkpoint,shared.Config,settings);
assert(strcmp(c.CriticFingerprint,p.CriticFingerprint));
% Emulate the existing pre-training reset/probe/evaluation schedule for both arms.
a = pretraining_state(production,shared);
b = pretraining_state(control,shared);
assert(isequal(a,b),'Matched arms have different training RNG states.');
result = struct('EnvironmentConsumesCPU',~isequal(before.CPU,after.CPU), ...
    'EnvironmentConsumesGPU',~isequal(before.GPU,after.GPU), ...
    'Production',p,'Validation',v,'PreservedActor',c,'TrainingRng',a);
save(fullfile(folder,'rng_and_fingerprints.mat'),'before','after','result');
end

function state = pretraining_state(agent,shared)
seed_streams();
obs = reset_environment(shared);
actor = getActor(agent);
action = ddpg_cpu_value(getAction(actor,{obs}));
getValue(getCritic(agent),{obs},{action});
evaluate_stage2_policy(agent,shared);
seed_streams(); % Production now starts a separate training interval here.
state = struct('CPU',rng,'GPU',parallel.gpu.rng);
end

function [logged,states] = rollout(shared,actions,agent,explore)
[obs,logged] = reset_environment(shared);
states = zeros(17,0);
for k = 1:shared.Config.maxSteps
    states(:,end+1) = obs; %#ok<AGROW> % Only reset or nonterminal valid states.
    if isempty(agent)
        if k > size(actions,1), break; end
        action = actions(k,:)';
    elseif explore
        action = ddpg_cpu_value(getAction(agent,{obs}));
    else
        action = ddpg_cpu_value(getAction(getActor(agent),{obs}));
    end
    [obs,~,done,logged] = step_environment(action,logged,shared);
    if done, break; end
end
end

function row = return_row(name,logged,agent)
h = logged.History;
gamma = agent.AgentOptions.DiscountFactor;
rewards = h.Reward(:);
row = table(string(name),logged.Status,numel(rewards),sum(rewards), ...
    sum(gamma.^(0:numel(rewards)-1)'.*rewards),min(h.Distance),logged.PreviousDistance, ...
    sum(h.CollisionPenalty),any(h.ObstacleCollision),any(h.JointLimitViolation), ...
    'VariableNames',{'Scenario','Status','Steps','Return','DiscountedReturn','MinimumDistanceM', ...
    'FinalDistanceM','CollisionPenalty','ObstacleCollision','JointLimit'});
end

function rows = audit_curriculum(shared,actions,folder)
[~,logged] = reset_environment(shared);
for k = 1:size(actions,1)
    [~,~,done,logged] = step_environment(actions(k,:),logged,shared);
    if done, break; end
end
origin = logged.History.EE(1,:);
fullDistance = norm(shared.Config.reachableTargetSamples-origin);
rows = table();
validatedRoutes = {};
% Choose endpoints from a feasible path by Cartesian distance from reset.
for fraction = [0.25 0.5 0.75]
    distances = vecnorm(logged.History.EE-origin,2,2);
    eligible = find(distances > shared.Config.posTol & ...
        all(logged.History.EE >= shared.Config.box(:,1)' & ...
        logged.History.EE <= shared.Config.box(:,2)',2) & ...
        vecnorm(logged.History.EE-shared.Config.obstacleCenter,2,2) > shared.Config.obstacleRadius);
    assert(~isempty(eligible),'No in-workspace intermediate route endpoint.');
    [~,j] = min(abs(distances(eligible)-fraction*fullDistance));
    endpoint = eligible(j);
    candidate = shared;
    candidate.Config.reachableTargetSamples = logged.History.EE(endpoint,:);
    [trial,~] = rollout(candidate,actions(1:endpoint-1,:),[],false);
    assert(trial.Status == "success",'An intermediate target failed route replay.');
    row = table(fraction,norm(candidate.Config.reachableTargetSamples-origin),trial.StepCount, ...
        trial.PreviousDistance,string(trial.Status),'VariableNames', ...
        {'RequestedDistanceFraction','DistanceM','RouteSteps','FinalDistanceM','Status'});
    rows = [rows;row]; %#ok<AGROW>
    validatedRoutes{end+1} = struct('Target',candidate.Config.reachableTargetSamples, ...
        'Actions',actions(1:trial.StepCount,:),'History',trial.History); %#ok<AGROW>
end
writetable(rows,fullfile(folder,'intermediate_targets.csv'));
save(fullfile(folder,'intermediate_routes.mat'),'validatedRoutes','rows');
end

function summary = audit_network(agent,states,label,folder)
actor = dlupdate(@gather,getModel(getActor(agent)));
critic = dlupdate(@gather,getModel(getCritic(agent)));
x = dlarray(single(states),'CB');
a = predict(actor,x);
z = predict(actor,x,'Outputs','actor_fc_out');
[q,dqda,actorGradient] = dlfeval(@gradients,actor,critic,x);
physical = ddpg_cpu_value(a);
logits = ddpg_cpu_value(z);
actionGradient = ddpg_cpu_value(dqda);
actorNorm = sqrt(sum(cellfun(@(v)sum(ddpg_cpu_value(v).^2,'all'),actorGradient.Value)));
spec = getActionInfo(agent);
limit = double(spec.UpperLimit(1));
finiteDifference = zeros(7,size(states,2));
fullRange = zeros(7,size(states,2));
h = 1e-5;
for j = 1:7
    upper = physical;
    lower = physical;
    upper(j,:) = min(limit,upper(j,:)+h);
    lower(j,:) = max(-limit,lower(j,:)-h);
    finiteDifference(j,:) = (critic_values(critic,x,upper)-critic_values(critic,x,lower))./ ...
        (upper(j,:)-lower(j,:));
    upper(j,:) = limit;
    lower(j,:) = -limit;
    fullRange(j,:) = critic_values(critic,x,upper)-critic_values(critic,x,lower);
end
joint = (1:7)';
statistics = table(joint,mean(logits,2),std(logits,0,2),min(logits,[],2),max(logits,[],2), ...
    mean(abs(physical) >= 0.99*limit,2),mean(abs(actionGradient),2),mean(abs(finiteDifference),2), ...
    mean(abs(fullRange),2),'VariableNames',{'Joint','PreTanhMean','PreTanhStd','PreTanhMin', ...
    'PreTanhMax','Saturation','MeanAbsDQDA','MeanAbsFiniteDifference','MeanAbsQFullActionSwing'});
writetable(statistics,fullfile(folder,char(label+"_network.csv")));
parameterGradients = table(string(actorGradient.Layer),string(actorGradient.Parameter), ...
    cellfun(@(v)sqrt(sum(ddpg_cpu_value(v).^2,'all')),actorGradient.Value), ...
    'VariableNames',{'Layer','Parameter','GradientL2'});
writetable(parameterGradients,fullfile(folder,char(label+"_actor_gradients.csv")));
save(fullfile(folder,char(label+"_network.mat")),'physical','logits','actionGradient', ...
    'finiteDifference','fullRange','states','q','statistics','parameterGradients');
summary = table(label,string(ddpg_parameter_fingerprint(getActor(agent))), ...
    string(ddpg_parameter_fingerprint(getCritic(agent))),size(states,2),mean(ddpg_cpu_value(q),'all'), ...
    mean(abs(physical) >= 0.99*limit,'all'), ...
    max(abs(logits),[],'all'),mean(abs(actionGradient),'all'),actorNorm, ...
    max(abs(actionGradient-finiteDifference),[],'all'), ...
    'VariableNames',{'Model','ActorSHA256','CriticSHA256','States','MeanQ','Saturation','MaxAbsPreTanh','MeanAbsDQDA', ...
    'ActorLossGradientL2','MaxGradientFiniteDifferenceGap'});
end

function [q,dqda,actorGradient] = gradients(actor,critic,x)
a = forward(actor,x);
q = forward_critic(critic,x,a);
dqda = dlgradient(sum(q,'all'),a,'RetainData',true);
actorGradient = dlgradient(-mean(q,'all'),actor.Learnables);
end

function q = forward_critic(critic,x,a)
[found,order] = ismember(critic.InputNames,{'observation','action'});
assert(all(found) && numel(order) == 2);
inputs = {x,a};
q = forward(critic,inputs{order});
end

function values = critic_values(critic,x,actions)
values = ddpg_cpu_value(forward_critic(critic,x,dlarray(single(actions),'CB')));
end

function summary = audit_exploration(checkpoint,shared,settings,folder,episodes)
summary = table();
for arm = ["preserve" "fresh"]
    settings.ActorInitialization = char(arm);
    agent = initialize_stage2_recovery(checkpoint,shared.Config,settings);
    agent.UseExplorationPolicy = true;
    seed_streams();
    requested = zeros(0,7); applied = zeros(0,7); greedy = zeros(0,7);
    coverage = zeros(17,0);
    outcomes = strings(episodes,1);
    episodeReturns = table();
    histories = cell(episodes,1);
    for k = 1:episodes
        % Public agent reset matches episode boundaries and resets OU state.
        reset(agent);
        [logged,states] = rollout(shared,[],agent,true);
        actor = dlupdate(@gather,getModel(getActor(agent)));
        g = ddpg_cpu_value(predict(actor,dlarray(single(states),'CB')));
        requested = [requested;logged.History.RequestedAction]; %#ok<AGROW>
        applied = [applied;logged.History.Action]; %#ok<AGROW>
        greedy = [greedy;g']; %#ok<AGROW>
        coverage = [coverage states]; %#ok<AGROW>
        outcomes(k) = logged.Status;
        histories{k} = logged.History;
        episodeReturns = [episodeReturns;return_row(arm+"_OU_"+k,logged,agent)]; %#ok<AGROW>
    end
    limit = shared.Config.maxIncrement;
    row = table(arm,height(requested),sqrt(mean((requested-greedy).^2,'all')), ...
        mean(abs(requested) >= 0.99*limit,'all'),mean(abs(requested) > limit+1e-8,'all'), ...
        mean(abs(requested-applied) > 1e-8,'all'),mean(abs(applied) >= 0.99*limit,'all'), ...
        'VariableNames',{'Actor','Steps','ObservableNoiseRMSRad','RequestedAtLimit', ...
        'RequestedOutOfBounds','EnvironmentClippedFraction','AppliedAtLimit'});
    summary = [summary;row]; %#ok<AGROW>
    distribution = table((1:7)',mean(requested,1)',std(requested,0,1)',min(requested,[],1)', ...
        max(requested,[],1)',mean(applied,1)',std(applied,0,1)', ...
        'VariableNames',{'Joint','RequestedMean','RequestedStd','RequestedMin','RequestedMax','AppliedMean','AppliedStd'});
    writetable(distribution,fullfile(folder,char(arm+"_exploration_distribution.csv")));
    ranges = table((1:17)',min(coverage,[],2),max(coverage,[],2),std(coverage,0,2), ...
        'VariableNames',{'Feature','Min','Max','Std'});
    writetable(ranges,fullfile(folder,char(arm+"_exploration_coverage.csv")));
    writetable(episodeReturns,fullfile(folder,char(arm+"_exploration_returns.csv")));
    eeBins = unique(floor(coverage(8:10,:)'/0.02),'rows');
    save(fullfile(folder,char(arm+"_exploration.mat")),'requested','applied','greedy', ...
        'coverage','eeBins','outcomes','histories','row');
    assert(agent.ExperienceBuffer.Length == 0);
end
writetable(summary,fullfile(folder,'exploration_summary.csv'));
end

function seed_streams()
rng(44,'twister');
parallel.gpu.rng(44);
end
