function report = run_ddpg_stage2_recovery(checkpoint,varargin)
%RUN_DDPG_STAGE2_RECOVERY Run a capped GPU experiment from an independent load.
% See docs/stage2_learning_recovery.md for the comparison and commands.
p = inputParser;
addParameter(p,'Environment','original');
addParameter(p,'ActorInitialization','preserve');
addParameter(p,'CriticInitialization','preserve');
addParameter(p,'LearningRate','original');
addParameter(p,'MaxJointIncrement',0.01);
addParameter(p,'Steps',5000);
addParameter(p,'Seed',44);
addParameter(p,'GPUIndex',1);
addParameter(p,'Stage1Steps',12414);
parse(p,varargin{:});
settings = p.Results;
settings.Environment = validatestring(settings.Environment,{'original','long-distance'});
settings.ActorInitialization = validatestring(settings.ActorInitialization,{'preserve','fresh'});
settings.CriticInitialization = validatestring(settings.CriticInitialization,{'preserve','fresh'});
settings.LearningRate = validatestring(settings.LearningRate,{'original','actor-lower','critic-lower'});
validateattributes(settings.MaxJointIncrement,{'double'},{'scalar','real','finite'});
assert(ismember(settings.MaxJointIncrement,[0.01 0.02]),'Progress3:MaxJointIncrement', ...
    'MaxJointIncrement must be 0.01 or 0.02 rad.');
if strcmp(settings.ActorInitialization,'fresh')
    assert(strcmp(settings.Environment,'original') && strcmp(settings.CriticInitialization,'fresh') && ...
        strcmp(settings.LearningRate,'original') && settings.MaxJointIncrement == 0.01, ...
        'Progress3:FreshActorComparison', ...
        'Fresh actor recovery requires the original 0.01 rad environment, fresh critic and original learning rates.');
end
if settings.MaxJointIncrement == 0.02
    assert(strcmp(settings.Environment,'original') && strcmp(settings.CriticInitialization,'fresh') && ...
        strcmp(settings.LearningRate,'original'),'Progress3:ActionIncrementComparison', ...
        'The 0.02 rad recovery uses the original obstacle and learning rates with a fresh critic.');
end
validateattributes(settings.Steps,{'numeric'},{'scalar','real','integer','>=',1,'<=',5000});
validateattributes(settings.Seed,{'numeric'},{'scalar','real','integer','>=',0,'<=',2^32-1});
report = run_ddpg_stage2(checkpoint,'Mode','recovery','Recovery',settings, ...
    'Stage1Steps',settings.Stage1Steps,'Device','gpu','GPUIndex',settings.GPUIndex, ...
    'Visualize',false,'ShowTrainingProgress',true);
end
