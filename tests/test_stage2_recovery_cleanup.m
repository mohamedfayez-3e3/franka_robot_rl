function report = test_stage2_recovery_cleanup(checkpoint,gpuIndex,runSmoke)
%TEST_STAGE2_RECOVERY_CLEANUP Validate cleanup without training by default.
% Pass true as the third argument to run each recovery arm for 256 steps.
if nargin < 2, gpuIndex = 1; end
if nargin < 3, runSmoke = false; end
validateattributes(runSmoke,{'logical'},{'scalar'});
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'code'),fullfile(root,'environment'), ...
    fullfile(root,'functions'),fullfile(root,'training'));
verify_accounting_cleanup();
cpuRng = rng;
cpuCleanup = onCleanup(@() rng(cpuRng)); %#ok<NASGU>
gpuRng = parallel.gpu.rng;
gpuCleanup = onCleanup(@() parallel.gpu.rng(gpuRng)); %#ok<NASGU>
stage1_device('gpu',gpuIndex,false);
verify_evaluation_cleanup(checkpoint);
verify_recovery_rng_on_error(gpuIndex);
report = struct('Passed',true,'Smoke',[]);
if runSmoke
    report.Smoke = struct();
    [report.Smoke.Control,controlRng] = verify_smoke(checkpoint,gpuIndex,'preserve');
    [report.Smoke.FreshCritic,freshRng] = verify_smoke(checkpoint,gpuIndex,'fresh');
    assert(isequal(controlRng.CPU,freshRng.CPU),'Smoke arms entered training with different CPU RNG states.');
    assert(isequal(controlRng.GPU,freshRng.GPU),'Smoke arms entered training with different GPU RNG states.');
end
end

function verify_evaluation_cleanup(checkpoint)
robot = load_progress2_robot();
cfg = stage2_config(robot);
shared = struct('Robot',robot,'Config',cfg,'JointInfo',robot_joint_info(robot));
settings = struct('Stage1Steps',12414,'Environment','original','LearningRate','original', ...
    'CriticInitialization','preserve');
agent = initialize_stage2_recovery(checkpoint,cfg,settings);
agent.UseExplorationPolicy = true;
actor = ddpg_parameters(getActor(agent));
critic = ddpg_parameters(getCritic(agent));
replayLength = agent.ExperienceBuffer.Length;
cpuRng = rng;
gpuRng = parallel.gpu.rng;

[output,result] = evalc('evaluate_stage2_policy(agent,shared)');
assert_no_cleanup_warning(output);
assert(result.Steps > 0 && result.Steps <= cfg.maxSteps && result.RequestedMinusGreedyRMS == 0);
assert(agent.UseExplorationPolicy,'Evaluation failed to restore enabled exploration.');
assert_rng_restored(cpuRng,gpuRng,'Deterministic evaluation');

% Force a known reset error after the evaluator sets exploration to false.
badShared = shared;
badShared.Config.reachabilityMaxAttempts = 0;
output = evalc(['expect_error(@() evaluate_stage2_policy(agent,badShared),' ...
    '''Progress2:NoValidResetConfiguration'');']);
assert_no_cleanup_warning(output);
assert(agent.UseExplorationPolicy,'Evaluation failed to restore exploration on error.');
assert_rng_restored(cpuRng,gpuRng,'Deterministic evaluation after reset error');

agent.UseExplorationPolicy = false;
output = evalc('evaluate_stage2_policy(agent,shared);');
assert_no_cleanup_warning(output);
assert(~agent.UseExplorationPolicy,'Evaluation failed to preserve disabled exploration.');
assert_rng_restored(cpuRng,gpuRng,'Evaluation with exploration already disabled');
assert(agent.ExperienceBuffer.Length == replayLength && ...
    isequal(ddpg_parameters(getActor(agent)),actor) && ...
    isequal(ddpg_parameters(getCritic(agent)),critic), ...
    'Deterministic evaluation changed replay or learnable parameters.');
end

function verify_accounting_cleanup()
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder,'s')); %#ok<NASGU>
output = evalc('exercise_accounting(folder,256,''completed'');');
assert_no_cleanup_warning(output);
progress = read_accounting(folder);
assert(progress.ActualSteps == 256 && strcmp(progress.Status,'completed'));

output = evalc('exercise_accounting(folder,253,''stopped_early'');');
assert_no_cleanup_warning(output);
progress = read_accounting(folder);
assert(progress.ActualSteps == 253 && strcmp(progress.Status,'stopped_early'));

output = evalc('expect_error(@() exercise_accounting(folder,253,''error''),''Progress3:InjectedRecoveryFailure'');');
assert_no_cleanup_warning(output);
progress = read_accounting(folder);
assert(progress.ActualSteps == 253 && strcmp(progress.Status,'incomplete') && ...
    strcmp(progress.Phase,'train') && progress.RequestedSteps == 256 && ...
    progress.OfficialStage2StepsAdded == 0);

% An unwritable accounting destination must preserve the injected error.
warningState = warning('error','Progress3:RecoveryAccountingWrite');
warningCleanup = onCleanup(@() warning(warningState)); %#ok<NASGU>
missing = fullfile(folder,'missing');
output = evalc('expect_error(@() exercise_failed_write(missing),''Progress3:InjectedRecoveryFailure'');');
assert_no_cleanup_warning(output);
end

function exercise_accounting(folder,finalSteps,status)
state = Stage2RecoveryAccounting(folder,'test-checkpoint.mat',struct('Seed',44),256);
cleanup = state.flushOnExit(); %#ok<NASGU>
state.Phase = 'train';
state.write();
for step = 1:finalSteps
    observe(step);
    if step == 249 || step == 250 || step == finalSteps
        progress = read_accounting(folder);
        assert(progress.ActualSteps == 250*floor(step/250));
    end
end
if strcmp(status,'error'), error('Progress3:InjectedRecoveryFailure','Intentional recovery error.'); end
state.Status = status;
state.Phase = 'finished';

    function observe(step)
        state.recordStep(step);
    end
end

function exercise_failed_write(folder)
state = Stage2RecoveryAccounting(folder,'test-checkpoint.mat',struct(),256);
cleanup = state.flushOnExit(); %#ok<NASGU>
error('Progress3:InjectedRecoveryFailure','Intentional recovery error.');
end

function verify_recovery_rng_on_error(gpuIndex)
% Force checkpoint loading to fail after the runner seeds both streams.
invalidCheckpoint = [tempname '.mat'];
cfg = struct('curriculumStage',1);
save(invalidCheckpoint,'cfg');
cleanup = onCleanup(@() delete(invalidCheckpoint)); %#ok<NASGU>
cpuRng = rng;
gpuRng = parallel.gpu.rng;
output = evalc(['expect_error(@() run_ddpg_stage2_recovery(invalidCheckpoint,' ...
    '''GPUIndex'',gpuIndex,''Seed'',137,''Steps'',1),''Progress3:InvalidStage1Checkpoint'');']);
assert_no_cleanup_warning(output);
assert_rng_restored(cpuRng,gpuRng,'Recovery after checkpoint load error');
end

function [run,trainingRng] = verify_smoke(checkpoint,gpuIndex,criticInitialization)
gpuProbe = gpuArray(single(1));
cpuRng = rng;
gpuRng = parallel.gpu.rng;
[output,run] = evalc(['run_ddpg_stage2_recovery(checkpoint,''GPUIndex'',gpuIndex,' ...
    '''Steps'',256,''CriticInitialization'',criticInitialization)']);
assert_no_cleanup_warning(output);
assert_rng_restored(cpuRng,gpuRng,sprintf('Recovery smoke (%s critic)',criticInitialization));
assert(gather(gpuProbe) == 1,'Recovery reset the active GPU.');
assert(run.Transfer.ExplorationEnabledAtTrain && run.Transfer.ReplayLengthBeforeTraining == 0);
assert(run.Transfer.ActorWeightsPreserved && ...
    run.Transfer.CriticWeightsPreserved == strcmp(criticInitialization,'preserve'));
assert(run.ActualSteps == 256 && run.ReloadVerified && ...
    run.InitialDeterministic.Steps > 0 && run.FinalDeterministic.Steps > 0);
progress = read_accounting(run.OutputDirectory);
assert(progress.ActualSteps == run.ActualSteps && progress.RequestedSteps == 256 && ...
    progress.OfficialStage2StepsAdded == 0 && strcmp(progress.Status,'completed') && ...
    strcmp(progress.Phase,'finished'));
saved = load(fullfile(run.OutputDirectory,'training_stats.mat'),'trainOptions','trainingStats','trainingRng');
assert(strcmp(saved.trainOptions.Plots,'training-progress') && ...
    max([saved.trainingStats.TotalAgentSteps]) == run.ActualSteps);
trainingRng = saved.trainingRng;
assert(trainingRng.CPU.Seed == 44,'Recovery used an unexpected CPU training seed.');
assert(trainingRng.GPU.Seed == 44,'Recovery used an unexpected GPU training seed.');
end

function assert_rng_restored(cpuRng,gpuRng,context)
cpuRestored = isequal(rng,cpuRng);
gpuRestored = isequal(parallel.gpu.rng,gpuRng);
assert(cpuRestored,'Progress3:RecoveryCPURngChanged', ...
    '%s changed the caller CPU RNG. GPU RNG restored: %d.',context,gpuRestored);
assert(gpuRestored,'Progress3:RecoveryGPURngChanged','%s changed the caller GPU RNG.',context);
end

function progress = read_accounting(folder)
progress = jsondecode(fileread(fullfile(folder,'recovery_accounting.json')));
end

function expect_error(action,expectedIdentifier)
try
    action();
catch cause
    if ~strcmp(cause.identifier,expectedIdentifier), rethrow(cause); end
    return
end
error('Progress3:ExpectedExceptionMissing','Expected exception %s.',expectedIdentifier);
end

function assert_no_cleanup_warning(output)
assert(~contains(output,{'already-destroyed variable','onCleanup','RecoveryAccountingWrite'}, ...
    'IgnoreCase',true),'Unexpected cleanup warning: %s',output);
end
