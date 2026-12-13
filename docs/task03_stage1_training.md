# Task 03.1 · Stage 1 basic reaching

Stage 1 derives its fixed start from the accepted Task 01 ready pose. It walks a sampled joint-space prefix toward the existing training FK fixture, with angular intervals at most 0.005 rad. It checks limits and self-contact at each sampled pose and selects the first target within the task workspace and 0.07–0.12 m from the initial end effector. This is a deterministic engineering fixture, with sampled rather than continuous collision checks. The training loop receives only the fixed XYZ target, with no planner or scripted actions.

| Setting | Stage 1 value |
|---|---|
| Position tolerance | 0.05 m |
| Official budget and seed | 40,000 environment transitions, seed 42 |
| Diagnostics | 1,000 transitions per fresh agent, seed 42 |
| Sample time and episode limit | 0.05 s, 400 transitions |
| Observation/action sizes | 17×1 and 7×1 |
| Action bounds | ±0.01 rad per joint per transition |
| Obstacle | Explicitly disabled. Slots 11–13 and 17 contain zero. |
| Checkpoint interval | Every 10 episodes by default |
| Proposed review criterion | Success in at least 90% and a constraint violation in at most 5% of the most recent 20 episodes |

The original reward coefficients, joint-limit checks, self-collision checks, fixed fingers, DDPG network architecture and optimizer settings apply. The regular Progress 2 task continues to construct and check its sphere. Stage 1 uses the working training configuration only. Seeds 43 and 123 remain reserved for tuning and final evaluation. The diagnostic result identifies updates from changes to the finite actor and critic learnable parameters.

## MATLAB R2023a commands

Run these from the repository root. GPU mode uses the actor and critic `UseDevice` properties. The selected MATLAB CUDA device performs a small arithmetic probe before agent creation. The runner reads back each approximator's device and executes action and critic inference before training. The robot kinematics, environment steps and collision checks remain on the CPU. GPU failure raises an error by default. Set `'AllowCPUFallback',true` explicitly to allow CPU execution and record the fallback reason.

```matlab
addpath('tests');
cpuCheck = test_stage1_environment('cpu');
gpuCheck = test_stage1_environment('gpu', 1);

% Separate 1,000-transition smoke run. The default keeps the MATLAB plots visible.
smoke = run_ddpg_stage1('Mode','smoke','Device','gpu','GPUIndex',1);
assert(smoke.DiagnosticPassed);

% Same seed, budget, agent settings and hidden plots for the timed benchmarks.
cpu = run_ddpg_stage1('Mode','benchmark','Device','cpu','ShowTrainingProgress',false);
gpu = run_ddpg_stage1('Mode','benchmark','Device','gpu','GPUIndex',1, ...
    'ShowTrainingProgress',false);
assert(cpu.DiagnosticPassed && gpu.DiagnosticPassed);
disp(table(cpu.Seconds,gpu.Seconds,cpu.StepsPerSecond,gpu.StepsPerSecond));
```

Timing measures the MATLAB training call, including CPU-based environment work. Periodic saves are off by default. It excludes device setup, agent creation, the final checkpoint reload and chart export. Compare the recorded device and elapsed time, since this small network may yield limited GPU speedup. The diagnostic agents start fresh and stay under their own timestamped results folders.

After successful local validation, smoke testing and project manager review, choose one of these official commands:

```matlab
% Fast mode keeps MATLAB Training Progress and disables the robot figure.
official = run_ddpg_stage1('Mode','official','Device','gpu','GPUIndex',1);

% Live mode adds the robot, current target, end effector and rolling rates.
official = run_ddpg_stage1('Mode','official','Device','gpu','GPUIndex',1, ...
    'Visualize',true,'VisualizationFrequency',10);
```

MATLAB Training Progress shows Episode Reward, Average Reward, Episode Q0 and step counts. The environment marks the last allowed transition terminal, even if it falls inside an episode, and rejects any subsequent transition. The runner reconciles its count with MATLAB training statistics. An early user stop may leave the allocation under budget. The runner reports the actual count and overshoot in each run summary.

## Evidence and checkpoints

Results appear under `results/progress3/ddpg/stage_01/<mode>_<device>_<timestamp>/`:

- `stage_config.mat`, `hardware_info.txt` and `training_summary.txt` record the setup, actual devices, CUDA name/capability/memory, elapsed time, observed steps and review criterion.
- `episode_metrics.csv` and `training_stats.mat` contain episode returns, average reward, Q0, lengths, statuses, constraint flags and MATLAB statistics.
- `reward_curve.png`, `success_rate.png` and `collision_rate.png` capture the run.
- `checkpoints/` receives MATLAB episode checkpoints when enabled with `CheckpointEveryEpisodes` and an interrupted-agent snapshot if training raises an error. `trained_agent.mat` contains the saved final agent. The runner reloads it and compares deterministic actions on a fixed observation.

Where exposed by R2023a, the runner enables `SaveExperienceBufferWithAgent` and starts the fresh run with `ResetExperienceBufferBeforeTraining` enabled. The agent save uses MATLAB's serialization of learned networks and training state. The round trip checks policy output. Exact optimizer or replay restoration requires separate release-specific verification. For a later stage with different transition dynamics or success criteria, the proposed starting point is to load the prior policy and clear its replay buffer so old transitions do not train the critic on obsolete dynamics or terminal labels.
