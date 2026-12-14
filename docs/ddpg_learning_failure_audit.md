# Stage 2 DDPG learning failure audit

The five reported 5,000-transition recoveries all had zero success. The reported fresh actor run moved from 0% to 88.68% deterministic saturation, with 62.32% obstacle collisions, 34.78% joint-limit violations, a minimum training distance of 0.1911 m and final deterministic distance of 0.6679 m. These are user-reported results. The local checkpoint and full transition logs are required to attribute the learning failure. Increasing the action limit and replacing both models did not produce reaching in those runs.

## Confirmed reproducibility defect

Before this change, the runner seeded CPU and GPU streams and then constructed `create_environment` before `initialize_stage2_recovery`. `rlFunctionEnv` validates callbacks during construction. `reset_environment` calls `rand(1,7)` and `randi` even for the fixed reset and target. The fresh-actor test seeded immediately before initialization, skipping environment construction at that point. Consequently, seed 44 referred to different CPU states when the networks were initialized. GPU allocation and checkpoint deserialization are also included in the audited sequence. The original 400-step versus 10-step rollout discrepancy is consistent with this defect. Matching the historical outputs exactly requires their original initial model parameters or fingerprints, which were not saved.

The recovery initializer now captures caller streams, seeds a private initialization interval before checkpoint loading, creates the models and restores the caller streams. The seed defaults to `cfg.trainSeed` and honors `settings.Seed`. Its cleanup callbacks capture explicit values in a standalone function. It records SHA-256 fingerprints of ordered learnable parameter types, shapes and bytes. Actor construction restores both streams before critic construction so the preserved and fresh actor arms receive identical fresh critic weights. Fingerprints cover learnable parameters. Output scaling, architecture and model options are recorded separately in the configuration.

The runner starts a separate seed-44 training interval after setup and saves `initialization_evidence.mat` before `train`, including the fingerprints and actual pre-training RNG states. It restores that snapshot after writing the file, so file IO cannot change the recorded training boundary. Official training configuration follows its existing path. Earlier checkpoints and results remain inputs to the audit.

`rng_and_fingerprints.mat` records whether constructing the environment consumes each stream, compares direct and production initialization, and asserts matched critic fingerprints and matched training RNG snapshots before any learning. `test_stage2_initialization_reproducibility` adds arbitrary intervening CPU/GPU draws, checks another seed, caller restoration and identical deterministic rollouts. The revised initializer can produce different fresh weights from historical runs because the initialization interval now starts at a defined seed boundary. Recovery training also starts at an explicit seed boundary, so future learning trajectories can differ from historical ones.

## Input scale and gradients

The 17 observations concatenate seven joint angles in radians, end-effector XYZ in metres, obstacle XYZ, target XYZ and obstacle radius. Both feature input layers use `Normalization='none'`. Joint angles can have magnitudes near pi while the seven physical action inputs are bounded by 0.01 rad. The critic concatenates these values before its two 128-unit ReLU layers. The scale disparity is present in the source. Small input scale alone does not establish low action sensitivity because the learned action weights can amplify it.

The audit builds a shared pool of up to 128 valid pre-transition states from the feasible route and seeded random rollouts. Each source state passed reset or a nonterminal transition. The fixed target and obstacle are retained. This pool describes observed coverage, and its empirical extrema are not global robot bounds. It is shared across initial preserved/fresh policies and optional trained checkpoints, so policies are compared on the same states.

For each model the audit records the following measurements.

- Per-feature observation minima, maxima, means and standard deviations.
- Per-joint actor `actor_fc_out` pre-tanh means, standard deviations and extrema, raw arrays, and physical action saturation at 99% of the configured bound.
- Autodifferentiated dQ/da in Q units per radian and finite differences within the physical bounds at the actor's action. Full coordinate sweeps compare Q at minus and plus 0.01 rad, holding the other actions fixed.
- Per-layer actor gradient L2 norms for the deterministic objective `-mean(Q(s,actor(s)))`. These are gradients on the selected offline batch. Actual training gradients additionally depend on replay samples, optimizer state, clipping and model state.
- The largest finite-difference/autodiff discrepancy. ReLU activation boundaries and single-precision cancellation can cause differences and should be reviewed alongside the raw arrays.

At `a=0.01*tanh(z)`, da/dz is `0.01*(1-tanh(z)^2)`. At the 99% saturation threshold its magnitude is at most 0.000199, roughly 50 times smaller than at z=0. A policy moving into saturation can therefore attenuate actor gradients even with finite critic action gradients. This is a mechanism supported by the architecture, and the checkpoint measurements determine whether it explains these runs.

An optional future experiment can insert a fixed `1/maxIncrement` scaling on the critic action branch before concatenation. It maps physical actions to [-1,1] while retaining the two 128-unit hidden layers, seven physical actions and environment bounds. The derivative back to physical actions includes the same scale factor. A fresh normalized critic must be trained and compared against a matched fresh unnormalized critic. Inserting the scale into an already trained critic changes its Q function. If preserving its function is desired, multiply the first hidden layer's action columns by `maxIncrement`; that compensation also preserves its physical action sensitivity and supplies a useful equivalence check. This audit proposes the experiment and leaves the critic architecture in production as configured.

## Exact reward and discount accounting

The active Stage 2 coefficients are progress 10 per metre of distance reduction, a 100 success bonus, a 0.01 step cost, a 100 joint-limit penalty, and a collision penalty capped at 100. The existing collision estimate assigns at least one 0.001 m tolerance band per detected contact. With the current severity scale 0.05, one isolated contact band costs `100*(1-exp(-0.05))`, approximately 4.87705755. Additional contact and proximity burden increases the penalty. The status name `severe_collision` does not imply a fixed 100 penalty.

For a trajectory of T transitions, with initial distance d0, terminal distance dT, contact costs Ct and any terminal success bonus B or joint penalty J, the exact undiscounted return is

`10*(d0-dT) - 0.01*T - sum(Ct) + B - J`.

With rewards at t=1,...,T, discounted return is exactly `sum(gamma^(t-1)*rt)`. The progress component equals

`10*(d0 - (1-gamma)*sum(gamma^(t-1)*dt, t=1,...,T-1) - gamma^(T-1)*dT)`.

For the original gamma of 0.99, a zero-action 400-step timeout is exactly -4 undiscounted and approximately -0.982049447 discounted. The discount half-life is approximately 68.97 transitions, or 3.45 seconds at the 0.05 second sample time. At 114 transitions a success bonus receives weight `0.99^113`, approximately 0.3212. The exact route return also includes its actual progress, step costs and termination point.

An immediate isolated obstacle contact costing 4.877 without progress is worse than the zero-action timeout under either return. The reward does not generally favor immediate collision over all unsuccessful exploration. Later heavily discounted failure, substantial progress before a cheap collision, repeated near-zero progress costs, or a larger eventual failure penalty can change the ordering. Compare actual returns on the same reset and account for collision type, timing and progress. Joint-limit and obstacle flags can overlap, causing both costs.

`returns.csv` computes both sums directly from unchanged `step_environment` rewards for the feasible collision-free route, the straight joint interpolation that produces an early obstacle collision, a joint-limit fixture, the zero-action timeout and seeded uniform random trajectories. The joint-limit fixture has a different starting pose and is labeled accordingly. Its return should not be treated as a matched-policy result from the standard reset. `reward_traces.mat` retains every reward, distance, collision penalty and terminal flag, permitting independent recalculation. Route replay and random rollouts insert zero replay transitions and perform zero learning updates. Exact numerical route/collision/random returns await local execution, because the MATLAB collision severity and checkpoint discount factor determine those values.

## Exploration

The audit reads actual public OU settings from the independently loaded Stage 1 checkpoint and writes `checkpoint_exploration.json`. These include initial action, mean, mean attraction, standard deviation, minimum standard deviation and decay rate. Source defaults of 0.003 rad standard deviation and 0.001 rad floor are reference values, not measurements of the unavailable checkpoint. Relative to the 0.01 rad action bound these defaults are 30% and 10% respectively.

Inference-only OU rollouts use `getAction(agent)` with exploration enabled, `reset(agent)` at episode boundaries, seed 44, the original task and no replay insertion. The audit records greedy actions at the same states, requested and applied actions, per-joint distributions, at-limit fractions, out-of-bound fractions and the environment clipping fraction. Observable noise RMS is the difference between the action delivered by the RL agent and its deterministic actor at that observation. Toolbox clipping can occur before the environment, so this measurement does not reconstruct private pre-clipping OU samples or a checkpoint's historical noise decay state. New recovery agents have fresh exploration state. Private training histories cannot be inferred from public saved OU coefficients.

Coverage output includes per-feature ranges, XYZ trajectory samples, occupied 2 cm Cartesian bins and termination reasons. The preserved and fresh actors follow different trajectories; comparing their greedy and exploratory actions at the same individual state avoids confusing policy motion with local perturbation. Uniform random rollouts provide another coverage reference. Inference OU trajectories do not reproduce the changing actor and noise state from a historical 5,000-transition training run.

## Curriculum distance

Stage 1 selects an obstacle-free target 0.07–0.12 m from reset, whereas Stage 2 uses the fixed distant target with the stationary sphere between start and goal. The audit measures the actual ratio and start distances. A simultaneous distance and obstacle change is a plausible difficulty increase. The failed distant obstacle-free experiment indicates that the obstacle alone cannot explain all observed failures.

The audit proposes intermediate endpoints near 25%, 50% and 75% of the original Cartesian start-to-target distance, selecting in-workspace, outside-sphere endpoints from the validated route. For each endpoint it independently resets and replays a route prefix through the unchanged obstacle checks and requires successful reaching within the episode limit. `intermediate_targets.csv` reports actual distances and steps, and `intermediate_routes.mat` stores each target, action sequence and full history. Fractions are requested distances; discretization can produce repeated or nonmonotonic distances, so review the actual values before defining a curriculum. The original final task remains the common endpoint. These are sampled collision checks with the project's existing behavior.

## Priorities from the available evidence

1. Resolve initialization reproducibility before attributing effects to transfer or scaling. Compare fingerprints, initial rollouts and training RNG snapshots using the supplied regression. Historical runs without initial fingerprints cannot prove an identical initialization from their seed labels alone.
2. Run the audit on the final fresh-actor and preserved-actor/fresh-critic checkpoints. Rank small dQ/da, vanishing tanh derivatives and actor gradient norms against valid-state saturation. A low dQ/da would support the optional critic normalization experiment. Large wrong-sign or inconsistent Q swings would instead motivate critic calibration work.
3. Compare exact discounted route returns with measured failures and Q0 gaps. The cheap single-contact proxy and long horizon warrant this check, but the analytic timeout comparison does not establish that early contact is preferred. Preserve reward and penalties while measuring it.
4. Read saved OU coefficients and measure observable exploration and coverage before proposing exploration changes. Near-total saturation can remove effective perturbation in one direction even when configured noise is nonzero.
5. Review independently validated intermediate distances if the correctly initialized policy still explores far from successful routes. A 5,000-transition budget with zero successes may supply little successful return signal. Route plans here support feasibility diagnostics only.

## MATLAB R2023a execution

Run from the MATLAB desktop with the approved Stage 1 GPU checkpoint. This command performs no training.

```matlab
cd('C:\Projects\franka_robot_rl');
addpath('tests');
stage1 = fullfile(pwd,'results','progress3','ddpg','stage_01', ...
    'official_gpu_20261213_161446_579','trained_agent.mat');
assert(isfile(stage1));
repro = test_stage2_initialization_reproducibility(stage1,1);
assert(repro.Passed);
audit = audit_ddpg_learning_failure(stage1,'GPUIndex',1,'RandomEpisodes',10);
disp(audit.Reproducibility)
disp(audit.Returns)
disp(audit.Networks)
disp(audit.Curriculum)
```

To measure trained networks, supply the actual local checkpoint paths in the same call. Each must have physical 0.01 rad bounds; supply preserved-actor/fresh-critic and fresh-actor/fresh-critic outputs for a controlled comparison.

```matlab
trained = {'C:\path\to\preserved_actor_fresh_critic\trained_agent.mat', ...
           'C:\path\to\fresh_actor_fresh_critic\trained_agent.mat'};
audit = audit_ddpg_learning_failure(stage1,'GPUIndex',1, ...
    'Checkpoints',trained,'RandomEpisodes',10);
checkcode('audit_ddpg_learning_failure.m','-id');
checkcode('training/initialize_stage2_recovery.m','-id');
checkcode('training/ddpg_parameter_fingerprint.m','-id');
checkcode('tests/test_stage2_initialization_reproducibility.m','-id');
```

Results go to a fresh timestamped `results/progress3/ddpg/stage_02/audit` directory. The diagnostic uses the fixed training task and offline validation trajectories. The 30 held-out final cases are unused. MATLAB and the checkpoint are unavailable in Cloud, so checkpoint-dependent measurements, gradients and route validations are unexecuted there. Static checks are reported with the pull request.
