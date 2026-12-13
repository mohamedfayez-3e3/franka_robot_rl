# Stage 2 learning recovery

The completed Stage 2 run recorded 60,000 transitions. The continued run reported average reward −72.2696 and Episode Q0 137.6927 without clear success in the displayed curves. This is a reason to test critic calibration. Q0 is a prediction at reset and average reward aggregates undiscounted training returns across episodes. Their difference is not a matched error. The run's CSVs and agent files are needed for the analysis below.

## Diagnose the existing runs

From the repository root in MATLAB R2023a, set these paths to the approved Stage 1 checkpoint and the final Stage 2 folders you want to compare.

```matlab
stage1 = fullfile(pwd,'results','progress3','ddpg','stage_01', ...
    'official_gpu_20261213_161446_579','trained_agent.mat');
originalRun = fullfile(pwd,'results','progress3','ddpg','stage_02', ...
    'official_gpu_20261213_182637_095');
continuedRun = 'C:\path\to\the\continued\Stage_2_run';
original = diagnose_ddpg_stage2(fullfile(originalRun,'episode_metrics.csv'),296, ...
    fullfile(originalRun,'trained_agent.mat'),1);
continued = diagnose_ddpg_stage2(fullfile(continuedRun,'episode_metrics.csv'),296, ...
    fullfile(continuedRun,'trained_agent.mat'),1);
disp(original.AllEpisodes)
disp(continued.AllEpisodes)
disp(original.GreedyRollout)
disp(continued.GreedyRollout)
disp(continued.ExploratoryRollout)
disp(continued.CheckpointNoiseOptions)
```

The first report also gives metrics for up to 60 episodes on each side of the split. Choose a split supported by the continuation curve when analyzing a specific change there. Repeat with any earlier saved critic for a checkpoint comparison. The diagnostic evaluates one greedy and one exploratory episode at the fixed training reset. The greedy rollout compares the initial critic prediction for the greedy action against the discounted realized return. A positive gap signals overestimation on that rollout. For a stronger check, the greedy report also compares the prediction with `100 + 10 × initial distance in metres`. This upper bound follows from nonnegative distances, telescoping discounted progress, at most one success bonus and nonpositive penalties. A prediction above it is too high even for a successful route. The exploratory rollout reports the critic value of its first action separately, plus the RMS difference between the actions requested by the policy and greedy actions at the same observations. The toolbox can clip actions before they reach the environment, so that difference measures observable perturbation and does not recover raw OU noise or its private decay state.

Check `ByTermination` and the separate obstacle, self-collision and joint-limit flags. A joint-limit exit and a collision can occur on the same step, so flags can overlap. Compare exit lengths and returns for the lowest quartile of observed penalties among collision terminations with timeouts and successes. Low-penalty contact can be a cheaper failure than a long timeout under some trajectories, but this comparison only evaluates the incentive hypothesis. It cannot establish what the actor learned. Low-penalty summaries and discounted returns require the corresponding CSV columns. Report occupancy, replay capacity and minibatch size alongside these results. The replay length shows how much experience is available. It cannot reveal the sampled failure mix or establish that replay caused the critic error.

## Validate and run the matched pair

Run the cleanup regression from the MATLAB R2023a desktop before starting the matched pair. The first call checks deterministic evaluation, exploration, and accounting. It also checks CPU and GPU RNG restoration after a deliberately invalid temporary checkpoint produces a zero-transition recovery run. The optional second call opens the native Training Progress window for each arm, loads Stage 1 independently for each, and expects 256 transitions per arm. The smoke test checks restoration of each caller stream separately and compares the full RNG states recorded just before each `train` call in `training_stats.mat`.

```matlab
cd('C:\Projects\franka_robot_rl');
addpath('tests');
stage1 = fullfile(pwd,'results','progress3','ddpg','stage_01', ...
    'official_gpu_20261213_161446_579','trained_agent.mat');
assert(isfile(stage1));
cleanupValidation = test_stage2_recovery_cleanup(stage1,1);
assert(cleanupValidation.Passed);
smoke = test_stage2_recovery_cleanup(stage1,1,true); % Optional, 256 steps per arm
assert(smoke.Passed);
```

Run the matched 5,000-transition experiments after validation.

```matlab
addpath('tests');
validation = test_stage2_learning_recovery(stage1,1);
assert(validation.Passed);

common = {'Environment','original','LearningRate','original', ...
    'Steps',5000,'Seed',44,'GPUIndex',1,'Stage1Steps',12414};
preserved = run_ddpg_stage2_recovery(stage1,common{:},'CriticInitialization','preserve');
fresh = run_ddpg_stage2_recovery(stage1,common{:},'CriticInitialization','fresh');
disp(preserved.TrainingRates)
disp(fresh.TrainingRates)
disp(preserved.FinalDeterministic)
disp(fresh.FinalDeterministic)
```

Each arm independently loads the approved Stage 1 checkpoint. Use the same seed, budget and original obstacle task for the initial pair. The runner re-seeds the CPU and GPU training streams after agent construction. Their trajectories can diverge as learning changes the policy.

| State | Preserve critic | Fresh critic |
|---|---|---|
| Online actor | Stage 1 actor weights | Same Stage 1 actor weights |
| Online critic | Stage 1 critic weights | Randomly initialized with the same two 128-unit ReLU layers |
| Target actor and critic | New targets initialized from the supplied online models by the DDPG constructor | Same rule using the fresh critic |
| Optimizer state | Fresh moments and counters from the new agent | Fresh moments and counters from the new agent |
| Hyperparameters | Saved Stage 1 options, including OU settings and replay capacity | Same |
| Replay and exploration state | Empty replay and new agent exploration process | Same |

Using a newly constructed agent in each arm controls for target initialization and optimizer history. The saved OU parameters are checked, but the private noise state and decay history are fresh. DDPG remains the algorithm. The test replays a planned collision-free route through both environments, then checks actor identity, critic initialization, empty replay, OU parameters and GPU inference without training. Route planning is confined to the test.

## Test Stage 1 actor transfer

`ActorInitialization` defaults to `preserve`. The `fresh` option constructs a new actor with the shared two-layer 128-unit ReLU architecture, tanh output and 0.01 rad scale. It requires the original obstacle task, a fresh critic and original learning rates. Each run independently loads the Stage 1 checkpoint for the saved hyperparameters. A new DDPG agent supplies empty replay, fresh optimizer state and targets synchronized to its online networks. Actor construction preserves the CPU and GPU streams so the fresh-critic initialization matches the preserved-actor comparison at the same seed. Both streams are reseeded after construction using the existing recovery schedule.

Run validation and then the optional 256-transition smoke test from the MATLAB R2023a desktop.

```matlab
cd('C:\Projects\franka_robot_rl');
addpath('tests');
stage1 = fullfile(pwd,'results','progress3','ddpg','stage_01', ...
    'official_gpu_20261213_161446_579','trained_agent.mat');
assert(isfile(stage1));
validation = test_stage2_fresh_actor(stage1,1);
assert(validation.Passed);
smoke = test_stage2_fresh_actor(stage1,1,true);
assert(smoke.Passed && smoke.Smoke.ActualSteps == 256 && smoke.Smoke.ReloadVerified);
```

After the smoke test passes, run the 5,000-transition experiment. Native Training Progress is enabled and robot rendering is disabled.

```matlab
common = {'Environment','original','CriticInitialization','fresh', ...
    'LearningRate','original','MaxJointIncrement',0.01, ...
    'Seed',44,'Steps',5000,'GPUIndex',1,'Stage1Steps',12414};
freshActor = run_ddpg_stage2_recovery(stage1,common{:},'ActorInitialization','fresh');
disp(freshActor.InitialDeterministic)
disp(freshActor.FinalDeterministic)
disp(freshActor.TrainingRates)
% Reproduce the matched baseline if needed.
% preservedActor = run_ddpg_stage2_recovery(stage1,common{:},'ActorInitialization','preserve');
```

Fresh-actor output folders end in `_actor_fresh` before their timestamp. `stage_config.mat`, `trained_agent.mat`, accounting JSON and the summary record the actor initialization. `initial_deterministic_actions.csv` records every action from the initial deterministic rollout at the fixed training task. `initial_action_distribution.csv` summarizes those actions per joint with the first action, mean, standard deviation, range and fraction at 99% of the bound. This distribution follows the initial policy's trajectory and can contain a single step if the policy terminates immediately.

`episode_metrics.csv` records actor initialization, minimum distance including reset, final distance, return, Q0, action saturation and termination for each training episode, including an early-stopped partial episode. `termination_counts.csv` counts those outcomes. `deterministic_evaluation.csv` records the pre/post reward, Q0, minimum and final distance, saturation and termination. Diagnostic training counts stay in recovery accounting with zero official Stage 2 additions. Deterministic evaluation has no learning updates.

Compare the fresh actor with the preserved actor using the same fresh critic, original obstacle, action limit, seed and transition budget. Success, minimum distance and saturation provide evidence about transfer under that comparison. A single seed and 5,000 transitions give a limited comparison, and an unsuccessful fresh actor alone cannot establish that actor transfer caused the previous failures.

## Compare 0.02 rad with the 0.01 rad fresh-critic baseline

`MaxJointIncrement` defaults to `0.01`. Set it to `0.02` with the original obstacle, fresh critic and original learning rates. The runner transfers the Stage 1 actor's learnable parameters, replaces its final scale with 0.02, and constructs the critic with the same seven action bounds as the actor and environment. The sample time is 0.05 seconds and the episode limit is 400 steps. The actor rescaling preserves the checkpoint's public exploration noise parameters in radians. Compare with the **fresh-critic** 0.01 rad recovery to hold critic initialization constant. The 0.02 rad runs use their own results directory label.

From the MATLAB R2023a desktop, run the non-training checks and the 256-transition smoke test before the longer experiment. The smoke test checks inference on the GPU and saves and reloads the trained agent.

```matlab
cd('C:\Projects\franka_robot_rl');
addpath('tests');
stage1 = fullfile(pwd,'results','progress3','ddpg','stage_01', ...
    'official_gpu_20261213_161446_579','trained_agent.mat');
assert(isfile(stage1));
validation = test_stage2_action_increment(stage1,1);
assert(validation.Passed);
disp(validation.IntermediateCollision);
smoke = test_stage2_action_increment(stage1,1,true);
assert(smoke.Passed && smoke.Smoke.ActualSteps == 256 && smoke.Smoke.ReloadVerified);
```

After both checks pass, use the same seed and budget as the existing baseline. Native Training Progress stays enabled with robot rendering disabled.

```matlab
common = {'Environment','original','CriticInitialization','fresh','LearningRate','original', ...
    'Seed',44,'Steps',5000,'GPUIndex',1,'Stage1Steps',12414};
larger = run_ddpg_stage2_recovery(stage1,common{:},'MaxJointIncrement',0.02);
% Reproduce the baseline only if its existing run is unavailable.
% baseline = run_ddpg_stage2_recovery(stage1,common{:},'MaxJointIncrement',0.01);
disp(larger.TrainingRates)
disp(larger.FinalDeterministic.ActionAtLimitFraction)
```

### Intermediate collision check

The step callback checks collision at the joint pose after clipping and applying a whole action. The limit increase doubles the maximum unsampled displacement per joint. An independent Flexible Collision Library (FCL) calculation used the checked-in URDF, convex hulls of its collision meshes, the link7 collision box and the original 0.05 m sphere. It found the following signed separations between `link6` and the sphere along the fixture in `test_stage2_action_increment`. A negative separation indicates overlap.

| Fraction of the action | Signed separation |
|---|---:|
| Start | +0.261 mm |
| Halfway | −0.253 mm |
| End | +0.297 mm |

The full action fits the 0.02 rad bound and has clear endpoints. The first half fits the 0.01 rad bound and samples the contact. The MATLAB fixture checks for that difference using the existing callbacks. In the same offline model, a route from the standard reset to the fixed target fit in 194 steps at 0.02 rad with collision samples at intervals of at most 0.001 rad per joint. The MATLAB validation searches for and replays its own route using the project collision checks and samples the interior of each replayed step. Both checks sample discrete poses, with untested intervals between samples.

## Optional experiments

Change one learning rate after reviewing the initial pair. Run each option from the same Stage 1 checkpoint and use the same critic arm, seed and task as the comparison. The example uses the fresh critic.

```matlab
actorLower = run_ddpg_stage2_recovery(stage1,'CriticInitialization','fresh', ...
    'LearningRate','actor-lower','Steps',5000,'Seed',44);
criticLower = run_ddpg_stage2_recovery(stage1,'CriticInitialization','fresh', ...
    'LearningRate','critic-lower','Steps',5000,'Seed',44);
```

The options set the actor rate to `5e-5` or the critic rate to `3e-4`. The other rate comes from the checkpoint.

For the optional long-distance progression, first train toward the same distant target with the obstacle absent. The 17 observations retain the original obstacle coordinates and radius slots, and the action bounds and 0.05 m success tolerance are shared. The original obstacle environment uses the validated radius and centre, and the intermediate environment uses the existing obstacle-off path with self-collision and joint limits enforced.

```matlab
long = run_ddpg_stage2_recovery(stage1,'Environment','long-distance', ...
    'CriticInitialization','fresh','Steps',5000,'Seed',44);
disp(long.FinalDeterministic)
% Advance only after the fixed-task greedy rollout succeeds.
assert(long.FinalDeterministic.Success);
staged = run_ddpg_stage2_recovery(fullfile(long.OutputDirectory,'trained_agent.mat'), ...
    'Environment','original','CriticInitialization','preserve','Steps',5000,'Seed',44);
```

The follow-up carries the intermediate online actor and critic and applies the same target, optimizer and replay reset rules. Treat it as a separate progression with up to 10,000 transitions across two segments. Compare it with the original-task pair with that difference in training cost visible.

## Evidence and accounting

Each run is capped at 5,000 training transitions, uses GPU with native Training Progress, and writes a separate timestamped directory under `results/progress3/ddpg/stage_02/recovery`. The final checkpoint, episode metrics, training speed and deterministic pre/post evaluation use the fixed training target. Episode metrics include return, Q0, termination, constraint flags, distances, action saturation, collision penalty and replay occupancy. The summary reports success and constraint rates. The final 30 evaluation cases are reserved.

Each directory has a `recovery_accounting.json` file with the actual segment transitions, status, and last phase reached. It updates every 250 transitions, at phase changes, and when the runner exits, including on errors. An abrupt process termination can leave the last written count. If MATLAB appears busy, `Phase` distinguishes the initial evaluation, training setup, GPU waits, native `train` call, and final evaluation. `ActualSteps` reflects completed environment transitions at the last write. The runner attempts to save `checkpoints/interrupted_agent.mat` on a training exception and rethrows the original error. Sum actual steps across all experiment directories, including early stops, unfinished runs and runs with zero success. These diagnostic transitions are separate from official curriculum accounting. Deterministic evaluation and route replay have no learning updates and are reported separately from training. Retain the evidence before considering any longer run.
