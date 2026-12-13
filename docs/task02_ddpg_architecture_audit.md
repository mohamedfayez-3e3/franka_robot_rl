# Progress 3 · Task 02 · DDPG actor and critic review

The review is based on GitHub `main` at `8cf208c269fa6ef8e2bf4858cf4b3dce2e759035`, which contains the Task 01 commit `2091fa6e21e27fa151d0b3abf488c37b30ca0c90`. The Task 01 runtime results were supplied by the user from Windows MATLAB. Task 02 source checks ran in the cloud. Agent creation and inference still need to be verified in R2023a.

## Workflow and compatibility

`run_ddpg` sets up the paths, resolves overrides through `ddpg_config`, and calls `train_ddpg`. The legacy `train_ddpg_live` entry point maps older options to that same workflow. The trainer prepares `working_task_config` by default, creates 17×1 and 7×1 numeric specs matching `create_environment`, seeds the RNG with the training seed, and calls `create_ddpg_agent`. The agent factory uses `dlnetwork`, `rlContinuousDeterministicActor`, `rlQValueFunction`, and `rlDDPGAgent`. The standalone architecture test uses the environment's actual specs and calls the factory directly. It does not enter the trainer.

The compatibility fix removes `SampleTime` from the Ornstein–Uhlenbeck noise object construction. The noise options expose `InitialAction`, `Mean`, `MeanAttractionConstant`, `StandardDeviation`, `StandardDeviationMin`, and `StandardDeviationDecayRate`. The DDPG agent owns the sample time. The factory sets the existing noise values through properties and keeps `SampleTime=0.05` on `rlDDPGAgentOptions`. The R2023a runtime check remains pending. MathWorks documentation requests from the cloud returned HTTP 403. [Noise options](https://www.mathworks.com/help/reinforcement-learning/ref/rl.option.ornsteinuhlenbeckactionnoise.html) · [DDPG options](https://www.mathworks.com/help/reinforcement-learning/ref/rl.option.rlddpgagentoptions.html)

## Actor and critic

The observation is 17×1 and contains seven arm positions, end effector XYZ, obstacle XYZ, target XYZ, and the obstacle radius. Both networks use feature inputs with normalization disabled.

| Network | Actual layers in execution order | Trainable parameters |
|---|---|---:|
| Actor | 17-input observation → FC 128 → ReLU → FC 128 → ReLU → FC 7 → tanh → scaling layer with scale 0.01 and zero bias | 19,719 |
| Critic | 17-input observation and 7-input action → feature-axis concatenation in that order → 24 features → FC 128 → ReLU → FC 128 → ReLU → linear FC 1 | 19,841 |

With `fc_i(x) = W_i x + b_i`, the actor computes `u = tanh(fc_3(ReLU(fc_2(ReLU(fc_1(s))))))` and sends `a = 0.01 × u` in radians per joint per step. This scaling occurs once, after tanh. The environment adds the resulting increments directly to the arm positions. It clips out-of-range requests as a guard and assigns the fixed finger positions on each step. There is no action scale conversion in the critic.

The single DDPG critic estimates `Q(s,a) = fc_3(ReLU(fc_2(ReLU(fc_1([s;a])))))`. Neither input has its own dense layer before the merge. The action input takes the same seven physical increments supplied to the environment. Each FC parameter count is output width times input width plus one bias per output. The test checks these totals from the networks' learnables tables and evaluates finite scalar Q-values on real reset observations.

## Settings and provenance

| Setting | Value | Source |
|---|---:|---|
| Sample time and episode limit | 0.05 s, 400 steps | Starter |
| Action bounds, per joint | ±0.01 rad | Starter |
| Actor and critic initial hidden layers | 2 × 128 ReLU each | Starter |
| Initial budget | 300,000 environment steps | Project requirement. The trainer treats this as a cap and uses an episode boundary stop threshold of 299,600. |
| Training, tuning, final evaluation seeds | 42, 43, 123 | Project selections. Tuning is named validation in the run config. |
| Actor and critic learning rates | 0.0001, 0.001 | Engineering defaults |
| Discount factor | 0.99 | Engineering default |
| Target smooth factor and update frequency | 0.001, 1 step | Engineering defaults |
| Replay buffer and mini batch | 100,000 transitions, 128 samples | Engineering defaults |
| Gradient threshold | 1 for each optimizer | Engineering default |
| Exploration model | Ornstein–Uhlenbeck, zero initial value and mean, toolbox default mean attraction | Engineering choice |
| OU diffusion coefficient, minimum, decay | 0.003, 0.001, 0.00001 per update | Engineering defaults, applied directly in the physical action process |

## Exploration assessment

The actor sends physical increments, and the agent adds OU exploration in that same action space. There is no second multiplication by 0.01. With `dt = 0.05`, the initial standard deviation of each fresh OU innovation is approximately `0.003 × sqrt(0.05) = 0.000671 rad`, or 6.7% of the action half range. The configured floor gives about 0.000224 rad per innovation. The process is correlated. With the documented default attraction of 0.15 and fixed diffusion, its unconstrained stationary standard deviation is approximately 0.00549 rad initially and 0.00183 rad at the floor. Those are analytical estimates before action bounds and episode resets. The floor would first be reached after roughly 109,861 updates if decay is applied once per update.

These settings allow material exploration. Saturation can occur when the actor is near either bound or accumulated noise is large. Actual saturation depends on the actor and state distribution, so it cannot be inferred from the diffusion coefficient alone. Retain the current settings for Task 02. If a later authorized training run shows persistent saturation, log the fraction of commands at each bound and consider changing the diffusion or attraction using those measurements. A normalized action space would require converting the noise along with the policy and critic interface.

The trainer enables exploration during training, then explicitly sets `UseExplorationPolicy=false` for evaluation. Its case evaluator repeats the setting before inference. Playback also sets it before simulation.

## Windows MATLAB validation

From the repository root with the Task 02 changes present, use MATLAB R2023a, Robotics System Toolbox 4.2, Reinforcement Learning Toolbox 2.4, and Deep Learning Toolbox.

```matlab
addpath('tests');
report = test_ddpg_agent_architecture();
assert(report.Passed);
disp(report.OutputDirectory);
```

A passing run writes a MAT report, actual initialized networks, inference transitions, layer summaries, and connection tables to `results/task02_ddpg_architecture_<timestamp>/`. The actuator and critic checks use five resets from the working training configuration and up to five inference steps per reset. The test also invokes the Task 01 clipping, joint-limit, and contact fixtures and checks the 399-to-400 episode boundary. Fixture files go into the new run directory. The test has no training, experience updates, or held-out case access.

To inspect the actual network diagrams in MATLAB after the run:

```matlab
networks = load(fullfile(report.OutputDirectory,'networks.mat'));
analyzeNetwork(networks.actorNet);
analyzeNetwork(networks.criticNet);
```

The CSVs provide the layer types, dimensions, scale, per-layer counts, and graph connections independently of the diagram viewer. Inference evidence from randomly initialized networks establishes interface behavior only. MATLAB is absent from the cloud environment, so no Task 02 runtime evidence or PASS is claimed.
