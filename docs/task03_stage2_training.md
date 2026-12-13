# Progress 3 · Stage 2 fixed target obstacle avoidance

Stage 2 uses the accepted ready pose and the existing full-task FK goal arm as its fixed start and target. It keeps the original stationary sphere and checks both endpoints for joint limits, self-contact and obstacle contact when constructing the configuration. The validation test checks that the sphere intersects the direct Cartesian segment and replays an independently planned route through the real environment step to verify success within 400 steps. Route generation lives in the test path.

| Setting | Stage 2 |
|---|---|
| Training seed | 44 |
| Position tolerance | 0.05 m |
| Obstacle radius | 0.05 m |
| Original Stage 2 allocation | 60,000 environment transitions |
| Experimental extended allocation | 200,000 total Stage 2 transitions, including completed steps |
| Smoke allocation | 1,000 transitions from an independent checkpoint load |
| Observation and action | 17×1 and 7×1, with ±0.01 rad joint increments |
| Sample time and episode limit | 0.05 s and 400 steps |

The parent is the approved Stage 1 run with 12,414 official transitions, as reported by the user. Stage 2 records the supplied count and parent file path. Official cumulative steps are the parent count plus observed Stage 2 transitions. Diagnostic steps remain in their own runs and are excluded from the cumulative official count. The held-out cases are unused.

For CPU/GPU benchmarking, reward diagnosis, and same-stage resume, see [DDPG training performance](ddpg_training_performance.md).

## Extend an existing Stage 2 run

The extension is an **experimental deviation from the original 300,000-step curriculum allocation**. It adds 140,000 transitions to the original Stage 2 allocation. The full-task baseline remains 300,000. With 12,414 official Stage 1 transitions and 60,000 completed in Stage 2, the continuation requests 140,000 and reaches 212,414 cumulative curriculum transitions if completed.

From the repository root in MATLAB R2023a, locate the latest final official GPU checkpoint by the timestamp in its directory name. Keep its sibling `training_stats.mat` and `stage_config.mat` in place. Check the printed path against the completed run. The episode number in Training Progress and the replay length cannot substitute for cumulative transition counts.

```matlab
runs = dir(fullfile(pwd,'results','progress3','ddpg','stage_02', ...
    'official_gpu_*','trained_agent.mat'));
assert(~isempty(runs),'No final official Stage 2 GPU checkpoint found.');
[~,order] = sort(string({runs.folder}));
checkpoint = fullfile(runs(order(end)).folder,'trained_agent.mat');
disp(checkpoint)

addpath('tests');
check = test_stage2_resume(checkpoint,1);
assert(check.Passed)
disp(check)
```

This short local test loads an independent copy, runs up to 256 benchmark transitions and checks the remaining allocation, agent preparation, device, replay growth and save/load round trip. Its output goes into a separate benchmark folder. Use the original `checkpoint` variable again for the official continuation.

```matlab
continued = run_ddpg_stage2(checkpoint, ...
    'ResumeStage2',true, ...
    'StageBudgetSteps',200000, ...
    'Mode','official', ...
    'Device','gpu', ...
    'GPUIndex',1, ...
    'Visualize',false, ...
    'ShowTrainingProgress',true);
disp(continued.Accounting)
```

`StageBudgetSteps` is the total allocation. Omit it to inherit the saved total on resume or use 60,000 for a new run. The loader accepts an equal or larger allocation, compares every other configuration field and reconciles the source run against its saved statistics. Training stops before creating a new run if the allocation is exhausted. After a partial continuation, use the newest official checkpoint so all previous segments count.

The runner continues the serialized agent on the saved device. It checks both networks' weights and exploration options during preparation, enables training exploration and disables replay reset. The 100,000-transition replay buffer replaces older entries once full. MATLAB controls serialization of target networks and optimizer state. The public checks cannot establish exact restoration of private state or reproduce an uninterrupted random sequence.

Each run writes a new timestamped directory. Periodic saves and curve export default to off for resume. The native progress window stays available. The final `trained_agent.mat` and `training_summary.txt` include these accounting fields.

| Field | Meaning |
|---|---|
| `PriorStageSteps` | Official Stage 2 transitions from the source checkpoint |
| `SegmentSteps` | Actual transitions in the new segment, including an early stop |
| `OfficialStageSteps` | Cumulative official Stage 2 transitions, excluding diagnostic runs |
| `RemainingStepsAtStart` | Total Stage 2 allocation minus prior official Stage 2 steps |
| `RemainingStepsAfterTraining` | Unused allocation after the segment |
| `CumulativeCurriculumSteps` | Official Stage 1 plus cumulative official Stage 2 |
| `EarlierFailedAttempt` | Separate record excluded from official totals |

The earlier failed attempt has no verified transition count in the available evidence. Its `Steps` field defaults to empty and `CountKnown` to false. Supply `'EarlierFailedAttemptSteps',n` with the verified count if available. Later resumes inherit that value. The failed attempt and benchmark steps consume compute but never reduce the remaining allocation of the selected checkpoint.

## Checkpoint transfer and exploration

A new Stage 2 run loads the original Stage 1 MAT file into a separate in-memory agent and continues that same agent. This preserves its serialized target networks and any optimizer state supported by MATLAB. The runner avoids reconstructing the agent or replacing its approximators. Because the approved checkpoint already contains GPU approximators, Stage 2 verifies both saved `UseDevice` values against the selected device and runs actor and critic inference. Device mismatches produce an error. The original checkpoint is read-only in this workflow.

The loader records replay length, calls `reset(agent.ExperienceBuffer)` and verifies zero length through the agent. It requires the R2023a reset-before-training and buffer-save options and enables them if necessary. It compares every actor and critic learnable array before and after preparation. The smoke run checks that Stage 2 populated replay with no more transitions than it actually ran, that both networks learned, and that the saved agent reloads with the same deterministic output. This is a policy round-trip check. The exact serialized contents of the optimizer and target network state are governed by MATLAB.

Training re-enables `UseExplorationPolicy`. The saved Ornstein–Uhlenbeck model, initial action, mean, mean attraction, standard deviation, minimum and decay rate are recorded in the transfer metadata. The runner passes the saved noise options to MATLAB's training loop. Exact continuation of the private noise state across runs has not been verified. The final agent is saved with exploration disabled.

## Run in MATLAB R2023a on Windows

From the repository root:

```matlab
checkpoint = 'C:\Projects\franka_robot_rl\results\progress3\ddpg\stage_01\official_gpu_20261213_161446_579\trained_agent.mat';
addpath('tests','training');
validation = test_stage2_environment(checkpoint,1);
assert(validation.Passed);

% Optional standalone inspection of a fresh transfer, without training.
stage1_device('gpu',1,false);
[stage2Agent,transfer] = load_stage2_agent(checkpoint,'gpu');
disp(transfer);
clear stage2Agent

smoke = run_ddpg_stage2(checkpoint,'Mode','smoke','GPUIndex',1,'Stage1Steps',12414);
assert(smoke.DiagnosticPassed);
```

After validation, a successful smoke, and manager approval:

```matlab
% Fast mode with MATLAB Training Progress.
official = run_ddpg_stage2(checkpoint,'Mode','official','GPUIndex',1,'Stage1Steps',12414);

% Alternative official command with a live robot, target and obstacle.
official = run_ddpg_stage2(checkpoint,'Mode','official','GPUIndex',1,'Stage1Steps',12414, ...
    'Visualize',true,'VisualizationFrequency',10);
```

Use **Stop Training** in MATLAB Training Progress for an early stop with normal final saving. A MATLAB training error instead saves an interruption checkpoint. Each run writes a new timestamped directory under `results/progress3/ddpg/stage_02/` with the final agent, any opted-in periodic checkpoints, training statistics and configuration MAT files, device and transfer evidence, episode metrics and learning curves. The episode CSV includes reward, average reward, Q0, episode steps, cumulative run steps, success, self-contact, obstacle contact, joint-limit and invalid-geometry flags. The existing step-budget guard enforces the final transition, and MATLAB's reported count is checked against the callback count.

MATLAB runtime validation, route replay, replay reset and GPU training verification are pending on the Windows installation with the approved checkpoint.
