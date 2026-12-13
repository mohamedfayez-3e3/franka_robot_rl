function report = test_stage2_resume(checkpoint,gpuIndex)
%TEST_STAGE2_RESUME Check an extended resume on a separately loaded GPU agent.
% Runs up to 256 diagnostic transitions locally. Keep the original checkpoint
% as the source for the subsequent official call.
if nargin < 2, gpuIndex = 1; end
addpath(fileparts(fileparts(mfilename('fullpath'))));
source = load(checkpoint,'-regexp','^(cfg|transfer|accounting)$');
if isfield(source,'accounting')
    prior = source.accounting.OfficialStageSteps;
    parent = source.accounting.ParentStage1Steps;
else
    folder = fileparts(checkpoint);
    stats = load(fullfile(folder,'training_stats.mat'),'trainingStats');
    metadata = load(fullfile(folder,'stage_config.mat'),'parentSteps');
    totals = [stats.trainingStats.TotalAgentSteps];
    prior = totals(end);
    parent = metadata.parentSteps;
end
total = 200000;
remaining = total - prior;
assert(remaining > 0,'The selected run has already reached the experimental allocation.');
probe = run_ddpg_stage2(checkpoint,'ResumeStage2',true,'StageBudgetSteps',total, ...
    'Mode','benchmark','BenchmarkSteps',256,'Device','gpu','GPUIndex',gpuIndex, ...
    'Visualize',false,'ShowTrainingProgress',false);
plan = load(fullfile(probe.OutputDirectory,'stage_config.mat'), ...
    'cfg','agentOptions','priorStageSteps','remaining','budget');
expected = source.cfg;
expected.budgetSteps = total;
assert(isequaln(plan.cfg,expected) && plan.priorStageSteps == prior && ...
    plan.remaining == remaining && plan.budget == min(256,remaining));
assert(probe.ActualSteps == plan.budget && probe.Overshoot == 0 && probe.ReloadVerified);
assert(probe.PriorStage2Steps == prior && probe.AdditionalStage2Steps == 0 && ...
    probe.CumulativeStage2Steps == prior && probe.CumulativeOfficialSteps == parent + prior && ...
    probe.Accounting.RemainingStepsAtStart == remaining && ...
    probe.Accounting.RemainingStepsAfterTraining == remaining && ...
    ~probe.Accounting.EarlierFailedAttempt.IncludedInOfficialTotals);
transfer = probe.Transfer;
initial = source.transfer.ReplayLengthAfterTraining;
assert(transfer.ActorWeightsPreserved && transfer.CriticWeightsPreserved && ...
    transfer.Exploration.Enabled && ~plan.agentOptions.ResetExperienceBufferBeforeTraining);
assert(transfer.ReplayCapacity == 100000 && transfer.ReplayLengthBeforeTraining == initial && ...
    transfer.ReplayLengthAfterTraining == min(100000,initial + probe.ActualSteps));
assert(strcmpi(probe.Hardware.ActorUseDevice,'gpu') && strcmpi(probe.Hardware.CriticUseDevice,'gpu'));
report = struct('Passed',true,'PriorStage2Steps',prior,'RemainingSteps',remaining, ...
    'DiagnosticSteps',probe.ActualSteps,'OutputDirectory',probe.OutputDirectory);
end
