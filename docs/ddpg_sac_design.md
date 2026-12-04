# DDPG and SAC design plan — Progress 2

**Status:** Design proposal only; no agent code or training.  
**Target:** MATLAB R2023a, Reinforcement Learning Toolbox 2.4.  
**Fair-comparison rule:** Both agents use the same approved environment/reward, total interaction budget, held-out evaluation cases and initial hidden-layer size requirement. Candidate settings are proposals unless labeled as starter requirements or API defaults.

## 1. Preconditions and provenance labels

- **[STARTER]** `dt=0.05 s`, `maxSteps=400`, `maxIncrement=0.01 rad`, workspace box, and two fully connected hidden layers of 128 units with ReLU for the actor and each critic. The starter's task field is blank, so confirm the official task name.
- **[BRIEF REQUIRED]** `posTol`, `oriTolDeg`, `dwellSteps`, `budgetSteps`, `numEvalCases`, task reward/obstacle/start/evaluation definitions and any other task values marked blank in the professor starter. Do not infer these.
- **[PROJECT CONFIG, VERIFY]** Current config records `trainSeed=42`, `evalSeed=123`, `posTol=0.02`, `budgetSteps=300000`, `numEvalCases=30`. The seeds differ, but numeric parameter authority is not established by the starter.
- **[PROVISIONAL]** Test-only q-ready/start ranges, obstacle/target, reward values, evaluation constraints and random-action seed `271828`. These are validation settings, not approved training parameters.
- **[DESIGN PROPOSAL]** Hyperparameters below require agreement before implementation.
- **[R2023a API VERIFIED]** APIs and property availability checked against installed MATLAB R2023a / Reinforcement Learning Toolbox 2.4 and release documentation.

Do not start agents until brief-derived fields are confirmed and the environment matches. Current success is position-only; `oriTolDeg` and `dwellSteps` are not implemented. If required by the brief, resolve the formulation before agent creation.

## 2. Shared environment and network specification

Use the same approved `rlFunctionEnv` for both agents: observation `17 x 1`; action `7 x 1`; each action component is a bounded joint increment in `[-0.01,+0.01]` radians. Control only `joint1`…`joint7`; hold `finger1_joint=-0.036 m` and `finger2_joint=+0.036 m`; use `link7` for task end-effector FK. Keep reward and collision policy unchanged during the comparison.

Required initial size: **two fully connected hidden layers, 128 units each, ReLU**, for every actor and every individual critic. Actor and critic structures need not be identical: actors produce actions/policies, while critics estimate scalar Q values. SAC's two critics are two separate Q estimators, each with this hidden size.

- **Actor observation input:** 17 features.
- **Critic inputs:** 17 observation features and 7 action features.
- **Hidden body:** FC(128) -> ReLU -> FC(128) -> ReLU.
- **DDPG actor head:** FC(7) -> `tanh` -> scale to action-spec bounds.
- **SAC actor heads:** mean (7, linear/unbounded) and standard deviation (7, positive via `softplus`). SAC scales Gaussian-policy actions to the action specification; don't apply another tanh/manual scaling to the mean.
- **Critic head:** fuse observation/action streams, FC(128) -> ReLU -> FC(128) -> ReLU -> FC(1), scalar Q estimate. DDPG uses one critic; SAC uses two independent critics to reduce overestimation.

Use identical observation/action normalization for both. Current observations mix radians and meters and use infinite spec bounds; no normalization is active. **[DECISION REQUIRED]** Agree on a fixed shared transform before training; never fit it from the held-out evaluation set.

## 3. DDPG design

**Actor role:** deterministic mapping from observation to 7-D joint increments. During training, OU process noise perturbs the action. Evaluation uses the unperturbed deterministic actor.

**Critic role:** a single function estimates scalar `Q(s,a)` from the observation and candidate action.

| Setting | Candidate | Provenance / rationale |
|---|---:|---|
| Discount factor | `0.99` | **[PROPOSAL]** Also R2023a default; not from brief. |
| Replay capacity | `100000` | **[PROPOSAL]** Larger than release default 10000 for a 300k-step candidate. |
| Mini-batch | `128` | **[PROPOSAL]** Match SAC. |
| Actor Adam learning rate | `1e-4` | **[PROPOSAL]** Conservative policy updates. |
| Critic Adam learning rate | `1e-3` | **[PROPOSAL]** Faster value fitting. |
| Gradient threshold | `1` | **[PROPOSAL]** Limit large gradients. |
| Target smoothing factor | `0.001` | **[R2023a default, proposed]** Soft-update target actor and critic. |
| Target update frequency | `1` | **[R2023a default, proposed]** Per update. |
| OU noise | Initial std `0.003 rad`, minimum `0.001 rad`, decay `1e-5` | **[PROPOSAL]** R2023a default std `0.3` is far above the `0.01 rad` cap. Explicitly check effective noise after action clipping. |
| Gradient steps per interaction | `1` | **[PROPOSAL]** Keep update ratio comparable to SAC. |

The toolbox may clip exploration actions to the action limits. Verify in a later short smoke check that the agent's effective exploration is not nearly always saturated; do not enlarge the environment action cap to suit noise.

## 4. SAC design

**Actor role:** state-conditioned Gaussian policy over seven joint increments. During training, SAC samples the policy and optimizes reward plus entropy; no separate OU noise is added. Evaluation disables exploration and uses deterministic greedy/max-likelihood policy behavior supported by the R2023a agent.

**Critic role:** two independent Q functions estimate `Q(s,a)`; SAC uses both in targets to reduce overestimation. Keep separate weights, with the same hidden-layer sizes.

| Setting | Candidate | Provenance / rationale |
|---|---:|---|
| Discount factor | `0.99` | **[PROPOSAL]** Also R2023a default. |
| Replay capacity | `100000` | **[PROPOSAL]** Match DDPG. |
| Mini-batch | `128` | **[PROPOSAL]** Match DDPG. |
| Actor Adam learning rate | `3e-4` | **[PROPOSAL]** Not a brief value. |
| Each critic Adam learning rate | `3e-4` | **[PROPOSAL]** Same for both Q critics. |
| Entropy weight | automatic tuning; initial `1`, Adam `3e-4` | **[PROPOSAL]** Explicit alpha-tuning configuration. |
| Target entropy | `-7` | **[PROPOSAL]** Negative action dimension; R2023a default empty value resolves to `-A`. Make explicit. |
| Gradient threshold | `1` | **[PROPOSAL]** Match DDPG clipping. |
| Target smoothing factor | `0.001` | **[R2023a default, proposed]** Soft-update both target critics. |
| Target update frequency | `1` | **[R2023a default, proposed]** Per update. |
| Policy/critic update frequency | `1` / `1` | **[R2023a default, proposed]** |
| Gradient steps per update | `1` | **[R2023a default, proposed]** |
| Warm start | `128` steps | **[PROPOSAL]** SAC exposes `NumWarmStartSteps`; choose batch-size count. |

Use the Gaussian actor's unbounded mean and positive std output. Avoid double-scaling or a second tanh transform.

## 5. Fairness and warm-start decision

Both runs need the same approved environment, reward, interaction-step budget, episode cap, seed policy and evaluation protocol. R2023a DDPG options do **not** expose `NumWarmStartSteps`; SAC options do. Do not set this unsupported property on DDPG. Before comparison, choose whether to accept each algorithm's native replay warm-up or implement a documented common replay-prefill routine. The latter needs separate API validation because replay-buffer injection differs by agent. Count prefill interactions within the same total budget and report update-count differences honestly.

Use the same numeric training seed for each algorithm's independent run, but don't assume identical RNG consumption or bitwise-matched trajectories. The starter says `trainSeed` is shared for network initialization, exploration and training cases; confirm its numeric value. Save seeds, configuration, release, network initialization metadata and training logs.

## 6. Candidate training options

After official `budgetSteps` is confirmed, a supported R2023a pattern is:

```matlab
trainOpts = rlTrainingOptions( ...
    'MaxEpisodes', budgetSteps, ...
    'MaxStepsPerEpisode', maxSteps, ...
    'StopTrainingCriteria', 'GlobalStepCount', ...
    'StopTrainingValue', budgetSteps, ...
    'UseParallel', false, ...
    'Plots', 'none');
```

**[R2023a API VERIFIED]** `GlobalStepCount` is supported. `MaxEpisodes` is a permissive cap; global environment interactions are the intended budget. If saving checkpoints, use supported `SaveAgentCriteria`, `SaveAgentValue`, and `SaveAgentDirectory`, with the same schedule for both; never use final evaluation success to select checkpoints. Sequential CPU execution (`UseParallel=false`) is proposed for clear RNG handling. Current `budgetSteps=300000` is **[PROJECT CONFIG, VERIFY]**, not starter-confirmed.

## 7. Seeds and final evaluation

1. Confirm distinct `trainSeed` and `evalSeed`; current config records 42 and 123.
2. Seed each training run before agent/network construction. A shared seed does not guarantee identical random streams across algorithms.
3. Generate the final fixed cases from `evalSeed` once, using the approved brief-derived protocol. Never use them for training, exploration, hyperparameter tuning, early stopping or checkpoint selection.
4. The provisional baseline's `policySeed=271828` is for random actions, not case generation.
5. Freeze each agent before final evaluation and set `agent.UseExplorationPolicy=false` for both. In R2023a this disables exploratory selection for simulation/inference. Evaluate both on the same saved cases, same environment and one run per case unless the brief specifies otherwise.
6. Report success rate, return and episode length, with exact standard-deviation convention. Do not tune after viewing the held-out results. For iterative tuning, use a separate validation set and keep final eval cases unseen.

The current provisional 30 cases are environment-validation evidence, not automatically the official final evaluation set.

## 8. MATLAB R2023a API compatibility

Installed MATLAB was inspected as R2023a (9.14) with Reinforcement Learning Toolbox 2.4. These APIs are present: `rlFunctionEnv`, `rlTrainingOptions`, `rlDDPGAgent`, `rlDDPGAgentOptions`, `rlSACAgent`, `rlSACAgentOptions`, `rlContinuousDeterministicActor`, `rlContinuousGaussianActor`, `rlQValueFunction`, and `rl.option.OrnsteinUhlenbeckActionNoise`.

Compatibility points checked against installed `help`/`properties` and release docs:

- DDPG options include `NoiseOptions`, actor/critic optimizers, target smoothing/update frequency, replay length, mini-batch, discount factor, sample time and look-ahead steps. **No `NumWarmStartSteps` property exists for DDPG.**
- R2023a OU noise uses `InitialAction`, `Mean`, `MeanAttractionConstant`, `StandardDeviationDecayRate`, `StandardDeviation`, and `StandardDeviationMin`; avoid legacy `Variance` property examples.
- SAC options include warm start, update frequencies, gradient steps, target critics and automatic entropy-weight options.
- Deterministic actors use a `dlnetwork` with observation/action specs; make the final output action-sized and bounded.
- Gaussian actors use named mean/std outputs; std must remain positive. SAC scales actions to action bounds; don't manually scale/tanh the mean again.
- `rlQValueFunction` accepts observation/action inputs and scalar Q output. SAC accepts one or two Q critics; the proposed design uses two separate objects.
- `rlTrainingOptions` supports `StopTrainingCriteria='GlobalStepCount'` and `StopTrainingValue`.
- Evaluation exploration control is the agent property `UseExplorationPolicy=false`, not an `rlSimulationOptions` property.

Release references:

- [R2023a `rlSACAgent`](https://www.mathworks.com/help/releases/R2023a/reinforcement-learning/ref/rl.agent.rlsacagent.html)
- [R2023a `rlSACAgentOptions`](https://www.mathworks.com/help/releases/R2023a/reinforcement-learning/ref/rl.option.rlsacagentoptions.html)
- [R2023a `rlTrainingOptions`](https://www.mathworks.com/help/releases/R2023a/reinforcement-learning/ref/rl.option.rltrainingoptions.html)
- [R2023a deterministic actor](https://www.mathworks.com/help/releases/R2023a/reinforcement-learning/ref/rl.function.rlcontinuousdeterministicactor.html)
- [R2023a Gaussian actor](https://www.mathworks.com/help/releases/R2023a/reinforcement-learning/ref/rl.function.rlcontinuousgaussianactor.html)
- [R2023a Q-value function](https://www.mathworks.com/help/releases/R2023a/reinforcement-learning/ref/rl.function.rlqvaluefunction.html)
- [DDPG agent reference](https://www.mathworks.com/help/reinforcement-learning/ref/rl.agent.rlddpgagent.html)
- [DDPG options reference](https://www.mathworks.com/help/reinforcement-learning/ref/rl.option.rlddpgagentoptions.html)

DDPG details were checked with the installed R2023a help/properties; online DDPG pages resolve to current docs rather than a release-pinned page. Use installed R2023a help as implementation authority.

## 9. MATLAB implementation sequence (future work)

1. Retrieve the official brief; record source/page for task, tolerances, dwell, budget, case count, reward, obstacle/start/evaluation values and seed rules.
2. Resolve whether orientation and dwell are required. If required, first bring the environment into compliance and preserve its existing robot/reference history.
3. Validate the approved environment and retain fresh evidence before agent construction.
4. Build shared spec/network helpers. Assert 17 observations, 7 bounded actions and two 128-unit ReLU hidden layers for every actor and individual critic.
5. Construct DDPG with deterministic actor/one critic; SAC with Gaussian actor/two critics. Use only R2023a-supported properties. Run a brief non-training action-shape/bounds smoke check.
6. Decide warm-start fairness, optimizer/noise settings, normalization, checkpoint policy, replicate count and selection metric before training.
7. Train separate runs with the same approved step budget. Save each config, seed, agent, statistics and toolbox version. Keep held-out cases out of tuning.
8. Freeze both agents and perform deterministic evaluation with exploration disabled on the same unseen saved cases. Derive reported metrics from per-case CSV evidence.

## 10. Risks and unresolved decisions

- Official task and values for `posTol`, `oriTolDeg`, `dwellSteps`, `budgetSteps`, and `numEvalCases` are not established by the inspected starter/evidence.
- Current orientation/dwell behavior is absent. Training unchanged is conditional on the brief confirming position-only success.
- Obstacle, start/target generation and reward values are provisional. Random success of 0% says nothing conclusive about DDPG/SAC learnability.
- Default DDPG OU noise is too large for the action cap; verify practical post-clip exploration.
- Observation has mixed units and no normalization; agree on a common transform.
- A shared seed does not guarantee paired initialization or identical random streams across distinct agents.
- SAC supports warm start but DDPG options do not. Resolve fairness protocol and budget accounting.
- Keep final evaluation cases out of tuning and checkpoint selection; don't silently promote the current provisional set.
- No checkpoint criterion, number of independent training runs or model-selection rule is specified. Decide these before training.
