function [result,trace] = evaluate_stage2_policy(agent,shared,explore)
%EVALUATE_STAGE2_POLICY Evaluate a fixed task without updating agent or replay.
if nargin < 3, explore = false; end
previousRng = rng;
rngCleanup = onCleanup(@() rng(previousRng)); %#ok<NASGU>
rng(shared.Config.trainSeed,'twister');
previousExploration = agent.UseExplorationPolicy;
explorationCleanup = onCleanup( ...
    @() restore_exploration(agent,previousExploration)); %#ok<NASGU>
agent.UseExplorationPolicy = explore;
actor = getActor(agent);
critic = getCritic(agent);
if strcmpi(actor.UseDevice,'gpu') || strcmpi(critic.UseDevice,'gpu')
    previousGpuRng = parallel.gpu.rng;
    gpuRngCleanup = onCleanup(@() parallel.gpu.rng(previousGpuRng)); %#ok<NASGU>
end
cfg = shared.Config;
[observation,logged] = reset_environment(shared);
greedy = ddpg_cpu_value(getAction(actor,{observation}));
q0 = ddpg_cpu_value(getValue(critic,{observation},{greedy}));
initialDistance = logged.PreviousDistance;
greedyActions = zeros(cfg.maxSteps,7);
done = false;
while ~done && logged.StepCount < cfg.maxSteps
    greedy = ddpg_cpu_value(getAction(actor,{observation}));
    greedyActions(logged.StepCount+1,:) = greedy(:)';
    action = greedy;
    if explore, action = ddpg_cpu_value(getAction(agent,{observation})); end
    if logged.StepCount == 0
        firstActionQ = ddpg_cpu_value(getValue(critic,{observation},{action}));
    end
    [observation,~,done,logged] = step_environment(action,logged,shared);
end
h = logged.History;
greedyActions = greedyActions(1:logged.StepCount,:);
discounts = agent.AgentOptions.DiscountFactor.^(0:logged.StepCount-1)';
discounted = sum(discounts.*h.Reward);
% Discounted distance reductions telescope to at most the start distance.
returnUpperBound = cfg.reward.successBonus + cfg.reward.progressScale*initialDistance;
result = struct('Status',logged.Status,'Success',logged.Status=="success", ...
    'Steps',logged.StepCount,'Reward',sum(h.Reward),'CriticQ0',q0,'FirstActionQ',firstActionQ, ...
    'DiscountedReturn',discounted,'Q0MinusDiscountedReturn',q0-discounted, ...
    'ReturnUpperBound',returnUpperBound,'Q0AboveReturnBound',q0-returnUpperBound, ...
    'InitialDistanceM',initialDistance,'FinalDistanceM',logged.PreviousDistance, ...
    'MinimumDistanceM',min(h.Distance), ...
    'ActionAtLimitFraction',mean(abs(h.Action) >= 0.99*cfg.maxIncrement,'all'), ...
    'RequestedMinusGreedyRMS',sqrt(mean((h.RequestedAction-greedyActions).^2,'all')), ...
    'JointLimit',any(h.JointLimitViolation),'SelfCollision',any(h.SelfCollision), ...
    'ObstacleCollision',any(h.ObstacleCollision),'InvalidGeometry',any(~h.GeometryValid), ...
    'CollisionPenalty',sum(h.CollisionPenalty));
trace = h;
trace.GreedyAction = greedyActions;
end

function restore_exploration(agent,previousExploration)
agent.UseExplorationPolicy = previousExploration;
end
