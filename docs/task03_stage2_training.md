# Progress 3 · Stage 2 fixed target obstacle avoidance

Stage 2 uses the accepted ready pose and the existing full-task FK goal arm as its fixed start and target. It keeps the original stationary sphere and checks both endpoints for joint limits, self-contact and obstacle contact when constructing the configuration. The validation test checks that the sphere intersects the direct Cartesian segment and replays an independently planned route through the real environment step to verify success within 400 steps. Route generation lives in the test path.

| Setting | Stage 2 |
|---|---|
| Training seed | 44 |
| Position tolerance | 0.05 m |
| Obstacle radius | 0.05 m |
| Official allocation | 60,000 environment transitions after manager approval |
| Smoke allocation | 1,000 transitions from an independent checkpoint load |
| Observation and action | 17×1 and 7×1, with ±0.01 rad joint increments |
| Sample time and episode limit | 0.05 s and 400 steps |

The parent is the approved Stage 1 run with 12,414 official transitions, as reported by the user. Stage 2 records the supplied count and parent file path. Official cumulative steps are the parent count plus observed Stage 2 transitions. Diagnostic steps remain in their own runs and are excluded from the cumulative official count. The held-out cases are unused.

For CPU/GPU benchmarking, reward diagnosis, and same-stage resume, see [DDPG training performance](ddpg_training_performance.md).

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
