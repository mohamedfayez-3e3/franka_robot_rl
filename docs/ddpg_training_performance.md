# DDPG training performance and Stage 2 diagnosis

## Step accounting and run status

Stage 2 defaults to 60,000 **environment transitions**. See [the experimental 200,000-transition extension](task03_stage2_training.md#extend-an-existing-stage-2-run) for the resume command and short validation. The native Training Progress field for maximum episodes shows the segment budget because the runner sets `MaxEpisodes` equal to the transition budget. Each episode takes at least one transition and can take up to 400. `StopTrainingCriteria='GlobalStepCount'` and `StopTrainingValue` stop training at the segment budget. The environment marks the last permitted transition terminal if needed, and rejects any later step. The runner compares both MATLAB's cumulative and per-episode transition counts against its callback count.

The runner cross-checks the supplied Stage 1 count when the checkpoint or its companion files provide official counts. With 12,414 approved Stage 1 steps, the original Stage 2 allocation brings the official cumulative total to 72,414 and the extension brings it to 212,414. A resumed Stage 2 segment has only the remaining steps. The final checkpoint records the prior Stage 2 steps, the segment's observed count, and the total official Stage 2 steps. Smoke and benchmark steps never increase the official total. The segment budget boundary can introduce a terminal sample in replay.

The reported 357 episodes in 752 seconds is about 0.47 episodes/s. Use the `TotalAgentSteps` column to calculate steps/s for that run. The episode count alone cannot give training throughput, especially if premature terminations become more frequent. CPU utilization aggregates cores and the Windows GPU 3D counter does not measure CUDA compute. Look at the GPU compute engine or `nvidia-smi -l 1` during the run and use steps/s for the device comparison.

## Short CPU and GPU benchmark

From the repository root in MATLAB R2023a, run two fresh, 512-transition Stage 2 benchmarks. Both start with the same environment seed and agent initialization settings. Different devices can produce different trajectories and first-run compilation costs. Repeat in reverse order if the results are close.

```matlab
args = {'Mode','benchmark','BenchmarkSteps',512,'Visualize',false, ...
    'ShowTrainingProgress',false,'CheckpointEveryEpisodes',0,'SaveCurves',false};
cpu = run_ddpg_stage2('','Device','cpu',args{:});
gpu = run_ddpg_stage2('','Device','gpu','GPUIndex',1,args{:});
disp(table([cpu.ActualSteps;gpu.ActualSteps],[cpu.StepsPerSecond;gpu.StepsPerSecond], ...
    'VariableNames',{'Transitions','TransitionsPerSecond'},'RowNames',{'CPU','GPU'}));
disp(cpu.Timing); disp(gpu.Timing); disp(gpu.Hardware);
```

Both actor and critic must report the resolved `UseDevice`. The runner first exercises `getAction` and `getValue`, then runs the saved `dlnetwork` models returned by `getModel` with device-resident `dlarray` inputs. In GPU mode both model outputs must reside on the GPU. The benchmark also checks that both networks learn, that the final deterministic actor output and critic estimate survive a save/load cycle, and that the replay length survives it. The GPU check exercises actual model inference. Measuring GPU utilization or attributing individual update kernels requires device telemetry during training.

The runner caches the fixed world-to-link0 transform. Both collision queries, their agreement check, reward computation, and joint-limit enforcement still execute. Live robot rendering is off by default. The native Training Progress window remains on by default and can be toggled independently. There are no visualization pauses in the curriculum runner. Periodic native agent saves are off by default to avoid repeated replay serialization. Set `CheckpointEveryEpisodes` explicitly to opt into the toolbox's `EpisodeCount` save criterion. A final checkpoint is written on normal completion, and an interruption snapshot is attempted on training error. A hard kill can lose progress since the last save.

### Profiling

Measure throughput with profiling off. Take a separate bounded profile with the same settings.

```matlab
p = run_ddpg_stage2('','Device','gpu','GPUIndex',1,args{:},'Profile',true);
data = load(fullfile(p.OutputDirectory,'matlab_profile.mat'),'profileInfo');
f = data.profileInfo.FunctionTable;
calls = table(string({f.FunctionName})',[f.TotalTime]',[f.NumCalls]', ...
    'VariableNames',{'Function','Seconds','Calls'});
disp(head(sortrows(calls,'Seconds','desc'),25));
disp(p.Timing);
```

- Inspect `step_environment` and `reset_environment` for total environment work, `getTransform` and `world_to_task_points` for forward kinematics and frame conversion, and `checkCollision` and its wrappers for geometry work. The history writes appear in the executed line timings for `step_environment`.
- Look at training and learning functions in the profile for actor/critic updates, inference and replay sampling. MATLAB Profiler shows host time and inclusive call times. Do not sum nested entries, and use CUDA telemetry for device timing. `OtherTrainSeconds` also includes toolbox control, any native progress UI, and any native saves. Treat it as a remainder, not pure network time.
- The report separately times environment calls, observer logging and live robot rendering. Run another short case with `Visualize=true` if you need to measure the rendering cost. Toggle only `ShowTrainingProgress` for the native UI comparison. Throughput includes the synchronous training call and GPU completion. It excludes initialization, final saves, reload checks and curve export.

## Investigate the reward drop

A 400-step timeout contributes approximately −4 from the per-step penalty, plus net progress. A joint-limit failure incurs −100. The graded collision penalty can also approach −100. The change from roughly −4.5 to −100 is consistent with a shift from long unsuccessful episodes to constraint failures. Check the termination mix, episode lengths and final distance before calling it a learning regression. A positive Q0 of 80.921 alongside negative returns warrants a critic calibration check. Q0 is a learned estimate, while the episode reward is an undiscounted realized return under exploration.

```matlab
runFolder = 'C:\Projects\franka_robot_rl\results\progress3\ddpg\stage_02\YOUR_RUN';
csv = fullfile(runFolder,'episode_metrics.csv');
d = diagnose_ddpg_stage2(csv,296);
disp(d.ThroughSplit); disp(d.AfterSplit);
% Repeat on a completed checkpoint for one greedy episode with no learning.
d = diagnose_ddpg_stage2(csv,296,fullfile(runFolder,'trained_agent.mat'),1);
disp(d.GreedyRollout); disp(d.CheckpointNoiseOptions);
```

The comparison uses up to 60 episodes on each side. If a known good earlier checkpoint exists, run the same greedy diagnostic on it and compare both outcomes. The actor scales tanh output to ±0.01 rad and the environment clips to the same bounds. Per-episode telemetry records the action arriving at the environment, near-limit fractions at 99% of the bound, excess above the bound, terminal reward and collision penalties. MATLAB may clip its exploratory action before the callback. The requested action therefore cannot recover the raw OU noise. A high saturation fraction on the greedy rollout implicates the actor, whereas saturation that rises only during training suggests checking exploration or the changing policy. The checkpoint records the public OU options, including its standard deviation, floor, decay and mean attraction, plus replay occupancy and minibatch size. It does not expose the private OU state or the fraction of failed experiences sampled in a batch.

Compare `EpisodeQ0` with `DiscountedReturn` or `Q0MinusDiscountedReturn` within the new run. A persistent gap after conditioning on termination reason is stronger evidence than one episode. The greedy rollout also compares the initial critic estimate and actual discounted return with exploration absent. The original CSV can resolve the termination mix if it was saved, but it cannot recover telemetry that was never logged. Reward coefficients and network architecture are unchanged.

## Checkpoint continuation

Run the test and a short transfer benchmark from the approved Stage 1 checkpoint first. These commands read the source checkpoint and create new result directories. Stage 1 replay is intentionally cleared at the Stage 2 boundary due to the changed environment and observation distribution. The same loaded agent object is used, with both actor and critic weights checked before and after preparation. The public R2023a API does not verify the contents of serialized optimizer moments, target networks, or OU state. Resuming via a new `train` call also starts a new RNG sequence and episode, so it is not a bit-for-bit continuation.

```matlab
parent = 'C:\Projects\franka_robot_rl\results\progress3\ddpg\stage_01\official_gpu_20261213_161446_579\trained_agent.mat';
addpath('tests');
v = test_stage2_environment(parent,1);
assert(v.Passed);
probe = run_ddpg_stage2(parent,'Mode','benchmark','BenchmarkSteps',512, ...
    'Stage1Steps',12414,'Device','gpu','GPUIndex',1,'ShowTrainingProgress',false);
assert(probe.DiagnosticPassed && probe.CumulativeOfficialSteps == 12414);
```

With approval to spend the official allocation, begin Stage 2 from the same Stage 1 source. For an existing official Stage 2 run, choose a final `trained_agent.mat` with its sibling `training_stats.mat` and, for a legacy run, `stage_config.mat`. Inspect the previous run before resuming. Resume checks the saved configuration, device, official counts, and restored replay length, then disables automatic replay reset. It rejects diagnostic artifacts and standalone recovery snapshots.

```matlab
% Start official Stage 2 from the approved Stage 1 parent.
official = run_ddpg_stage2(parent,'Mode','official','Stage1Steps',12414, ...
    'Device','gpu','GPUIndex',1,'Visualize',false,'ShowTrainingProgress',true);

% Or resume a cleanly stopped official Stage 2 run with unused allocation.
stage2 = fullfile(runFolder,'trained_agent.mat');
resumeProbe = run_ddpg_stage2(stage2,'ResumeStage2',true,'Mode','benchmark', ...
    'BenchmarkSteps',512,'Device','gpu','GPUIndex',1,'ShowTrainingProgress',false);
continued = run_ddpg_stage2(stage2,'ResumeStage2',true,'Mode','official', ...
    'Device','gpu','GPUIndex',1,'Visualize',false,'ShowTrainingProgress',true);
```

An existing checkpoint must match the requested device to avoid replacing the approximators. Use the fresh-agent benchmark to compare CPU and GPU when the only approved checkpoint was saved on GPU. Use **Stop Training** in the native window for a graceful stop and retain the run folder.

## Parallel and memory assessment

Keep `UseParallel=false` for the serial budget guard and observer. Parallel rollout workers would have private callback counters and environment objects. Before enabling experience collection on workers, validate R2023a DDPG worker support, use learner-side accounting, confirm reset and replay semantics, and measure throughput and peak memory. Worker communication can dominate with short episodes. A single 6 GB GPU should not be assigned to several MATLAB workers without measuring the CUDA-context and model memory of each.

At the 100,000-transition capacity, two 17-value observations, seven actions, a reward and a terminal flag are about 33 MiB of raw values assuming doubles. The two online networks total about 40,000 parameters, about 0.15 MiB at single precision. These are lower bounds. MATLAB object overhead, replay copies, target and optimizer state, collision meshes, CUDA libraries and activation buffers affect the actual footprint. Check `gpuDevice.AvailableMemory` and OS process memory before considering parallel rollouts on the 32 GB system.
