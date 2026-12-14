# Reinforcement Learning-Based Obstacle Avoidance for Franka Panda Robot

## Progress 3 engineering report

Ain Shams University

MCT464 – Selected Topics in Robotics & AI

**Student** Mohamed Fayez Mohamed · 22P0078

**Team** 10

**Instructor** Dr. Diaa Emad

**Submission date** 14 December 2026

**Report scope** Training and evaluation of the first DDPG agent, transfer to the stationary obstacle task, and investigation of repeated Stage 2 learning failure.

<!-- page -->

## Abstract

A seven-axis robot arm learned a nearby fixed reaching task in MATLAB R2023a. The manually stopped Stage 1 run used 12,414 transitions. It succeeded in 97.27% of training episodes and in all ten frozen-policy repetitions from the same start. Each repetition ended 0.048828 m from the target, just inside the 0.05 m tolerance. The result establishes a working first agent and a reproducible fixed-task baseline. Generalization across independently selected tasks remains untested. [E04–E05]

The fixed Stage 2 target was 0.3551 m from the start, with a stationary sphere intersecting the straight line between the two end-effector positions. A 60,000-transition run ended with a reported mean reward of −36.3253 and Episode Q0 of 119.6282. A subsequent 10,105-transition resume did not establish successful avoidance. Five independent 5,000-transition recovery experiments all recorded zero training successes. Resetting the critic narrowed its deterministic value-estimation gap. Removing the obstacle shifted failures toward joint limits. Doubling the increment shortened an offline route, but the trained actor saturated on every final deterministic action component. A freshly initialized actor also developed saturation. [E02, E06–E09]

An offline route returned 101.93 reward units, versus −4.00 for a motionless timeout and −4.7348 for an early obstacle collision. These trajectories distinguish reachability from learnability. They also show a limitation of endpoint collision checks: one allowed movement had clear endpoints and an intersecting midpoint. The highest-priority work is to finish the incomplete gradient and exploration audit, verify matched initialization, and validate smaller curriculum advances before extending training. [E10–E13]

**Keywords** Continuous control, deep deterministic policy gradient, robot reaching, collision detection, curriculum learning.

<!-- page -->

## Table of contents

- [Abstract](#abstract) · 2
- [List of figures](#list-of-figures) · 4
- [List of tables](#list-of-tables) · 5
- [1 Introduction and project objectives](#1-introduction-and-project-objectives) · 6
- [2 Robot model and environment](#2-robot-model-and-environment) · 7
- [3 Reinforcement learning formulation](#3-reinforcement-learning-formulation) · 9
- [4 DDPG network architecture](#4-ddpg-network-architecture) · 11
- [5 Curriculum learning strategy](#5-curriculum-learning-strategy) · 13
- [6 Stage 1 training and evaluation](#6-stage-1-training-and-evaluation) · 14
- [7 Stage 2 training and failure analysis](#7-stage-2-training-and-failure-analysis) · 15
- [8 Controlled recovery experiments](#8-controlled-recovery-experiments) · 16
- [9 Action increment investigation](#9-action-increment-investigation) · 20
- [10 Collision detection investigation](#10-collision-detection-investigation) · 21
- [11 Learning failure root cause analysis](#11-learning-failure-root-cause-analysis) · 22
- [12 Reward and exploration analysis](#12-reward-and-exploration-analysis) · 23
- [13 Computational performance](#13-computational-performance) · 25
- [14 Progress 3 requirements compliance](#14-progress-3-requirements-compliance) · 26
- [15 Future work](#15-future-work) · 27
- [16 Conclusion](#16-conclusion) · 28
- [17 References](#17-references) · 28
- [Appendix A Random exploration outcomes](#appendix-a-random-exploration-outcomes) · 29
- [Appendix B Evidence and reproduction](#appendix-b-evidence-and-reproduction) · 30

<!-- page -->

## List of figures

- Figure 1. Custom Franka arm in MATLAB · 7
- Figure 2. Task and world frames · 8
- Figure 3. Fixed Stage 2 geometry · 8
- Figure 4. Environment callback sequence · 9
- Figure 5. Deterministic actor · 11
- Figure 6. State–action critic · 11
- Figure 7. DDPG training flow · 12
- Figure 8. Original curriculum · 13
- Figure 9. Stage 1 learning curves · 14
- Figure 10. Stage 2 transition accounting · 15
- Figure 11. Recovery constraint violations · 16
- Figure 12. Obstacle collisions · 17
- Figure 13. Joint-limit violations · 17
- Figure 14. Final action saturation · 18
- Figure 15. Final deterministic distance · 18
- Figure 16. Q0 estimation gap · 19
- Figure 17. Action increment and route length · 20
- Figure 18. Intermediate collision witness · 21
- Figure 19. Reward and discounted return · 23
- Figure 20. Uniform random trajectories · 24
- Figure 21. Minimum target distances · 24
- Figure 22. Proposed training strategy · 27

<!-- page -->

## List of tables

- Table 1. Custom arm joint limits · 7
- Table 2. Fixed task geometry · 8
- Table 3. Observation components · 9
- Table 4. Terminal outcome precedence · 10
- Table 5. DDPG hyperparameters · 12
- Table 6. Curriculum allocation · 13
- Table 7. Official Stage 1 results · 14
- Table 8. Recovery training outcomes · 16
- Table 9. Deterministic recovery outcomes · 18
- Table 10. Action-increment validation · 20
- Table 11. Collision witness · 21
- Table 12. Reward audit · 23
- Table 13. Computational performance · 25
- Table 14. Requirements compliance · 26
- Table 15. Ten uniform random episodes · 29
- Table 16. Local evidence identifiers · 30

<!-- page -->

## 1 Introduction and project objectives

The engineering objective is to learn continuous joint increments that carry the end effector to a target while avoiding collisions and respecting the robot’s joint limits. A policy that reaches a nearby target demonstrates some of the required control behavior. The obstacle task also requires coordinated motion of the entire arm, including links far from the end effector. An improvement in target distance can therefore coincide with contact or a joint-limit violation.

Progress 3 addresses three questions. Can an agent learn the fixed nearby task? Can the same actor and critic transfer to a more distant target with a sphere in the way? If transfer fails, which controlled changes alter the failure mode? Success, position error, contact, joint-limit incidence, action saturation, and critic calibration answer different parts of those questions. A high predicted return is insufficient evidence of a safe trajectory.

**Evidence and scope.** The implementation reviewed here is GitHub main at 7c2af8d, including merged PRs #8–#19. Saved MATLAB output was extracted from the output XML inside versioned Live Scripts, including earlier revisions whose output cells were subsequently replaced. A repository screenshot preserves the Stage 1 training trace. The author supplied further local measurements for the recovery runs, reward audit and collision witness. The report identifies those measurements in the manifest. No new training or final evaluation was used to produce this report. [E01, E04–E13]

**Interpretation of completion.** Environment development, a verified training budget and successful task performance are distinct milestones. The Stage 2 runner completed its original allocation. The evidence does not establish a learned Stage 2 obstacle-avoidance policy. Stages 3 and 4 remain planned. The original assignment brief was unavailable for independent inspection. Section 14 therefore assesses the requirements stated for this submission against the evidence available.

<!-- page -->

## 2 Robot model and environment

The runtime imports the custom SolidWorks-derived URDF as a MATLAB rigidBodyTree. Seven revolute joints drive the arm. Two prismatic finger joints remain at −0.036 m and +0.036 m throughout each episode. The task measures the origin of link7. This differs from a controller referenced to a fingertip, a selectable tool frame or the starter’s built-in Panda. The custom model has its own limits and ready configuration. In particular, copying the starter Panda pose can violate the imported joint 4 limit. [E01–E03]

![Figure 1. Archived MATLAB rendering of the custom arm. Extracted from the saved viewer output in start.mlx. This earlier validation scene illustrates the model only.](figures/01-robot.png)

*Figure 1. Archived MATLAB rendering of the custom arm. Extracted from the saved viewer output in start.mlx. This earlier validation scene illustrates the model only.*

**Table 1. Revolute joint position limits in the active URDF (rad). [E01]**

| Joint | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lower | −3.14 | −1.49 | −3.14 | −2.10 | −3.14 | −2.40 | −3.14 |
| Upper | 3.14 | 2.70 | 3.14 | 0.60 | 3.14 | 2.40 | 3.14 |

The whole imported collision model participates. The self-collision query skips parent–child pairs. A separate query checks the robot against the spherical obstacle. A collision flag with inconsistent pair mapping makes the geometry invalid. Finger closure, endpoint checks and this fail-closed termination remain active during evaluation. The project uses position-only success. Orientation and dwell are outside the implemented criterion. Instructor approval of these choices is undocumented.

<!-- page -->

### 2.1 Frames and the fixed obstacle task

Forward kinematics returns the world pose of link7. The environment converts its translation to the link0 task frame before computing distance. The sphere is specified in task coordinates, then transformed once into world coordinates for the collision query. The fixed world-to-link0 joint has translation (0, 0, −0.3) m and roll −π/2. The same conversion applies to the viewer, which explains why increasing task z moves the marker along world y. [E02]

![Figure 2. Task-to-world point conversion for the fixed base joint. Coordinate-frame illustration derived from the URDF.](figures/02-frames.png)

*Figure 2. Task-to-world point conversion for the fixed base joint. Coordinate-frame illustration derived from the URDF.*

**Table 2. Fixed Stage 2 geometry in link0 coordinates (m). [E02]**

| Point | x | y | z |
|---|---:|---:|---:|
| Initial link7 | 0.6400 | −0.1950 | 0.4800 |
| Target link7 | 0.3100 | −0.2800 | 0.5800 |
| Sphere center | 0.4700 | −0.2481 | 0.5674 |

![Figure 3. Orthographic projections of the fixed Stage 2 scene. The dashed segment joins task endpoints. It is an illustration of the geometry, not a planned path.](figures/03-scene.png)

*Figure 3. Orthographic projections of the fixed Stage 2 scene. The dashed segment joins task endpoints. It is an illustration of the geometry, not a planned path.*

The workspace bounds are x ∈ [0.30, 0.65], y ∈ [−0.30, 0.30] and z ∈ [0.15, 0.60] m. The center projects 55% along the segment and lies 0.035 m off its line, less than the 0.05 m sphere radius. Both endpoint configurations pass the model’s limit and collision checks. Those checks alone cannot certify the intervening motion.

<!-- page -->

## 3 Reinforcement learning formulation

At each sample the agent observes the state, requests seven angular increments and receives a scalar reward and a termination flag. This is kinematic, position-increment control. There is no commanded joint torque in the action. The 0.05 s sample interval and 400-transition episode cap give a nominal maximum simulated episode duration of 20 s. [E01–E03]

**Table 3. Observation layout and physical units. [E03]**

| MATLAB indices | Quantity | Units and frame |
|---|---|---|
| 1–7 | Arm configuration q | rad, URDF joint order |
| 8–10 | End-effector position | m, link0 |
| 11–13 | Obstacle center | m, link0 |
| 14–16 | Target position | m, link0 |
| 17 | Obstacle radius | m |

The reset callback selects an admissible configuration and target, fixes the fingers, checks collision and initializes distance and history. In the archived environment validation, 20 of 20 reset samples passed the bounds and collision checks. Separate fixtures reproduced clipping, self-contact, obstacle contact and joint-limit termination. The first two curriculum stages use fixed starts and targets. [E01e] Stage 1 disables the sphere and zeros its observation slots. The long-distance recovery variant disables obstacle contact while retaining the original obstacle observation fields. This matters when interpreting the obstacle-removal comparison.

![Figure 4. Callback data flow in the MATLAB function environment. Implementation illustration.](figures/04-environment.png)

*Figure 4. Callback data flow in the MATLAB function environment. Implementation illustration.*

The step callback clips each requested action to [−Δ, +Δ], then adds it to the current arm configuration. It flags any proposed joint-limit crossing before clamping the stored configuration to the URDF bounds. It restores the fixed finger positions, computes endpoint self/world collision and FK, and calculates the new reward. Logged actions are bounded requests, so at a violated limit they may differ from the actual clamped change in q. The terminal state and individual event flags are retained for diagnosis. The baseline Δ is 0.01 rad and the separate increment experiment uses 0.02 rad.

<!-- page -->

### 3.1 Reward and termination

Let dₜ be the Euclidean distance from link7 to the target after transition t. Let Bₜ indicate a successful terminal outcome and Jₜ a joint-limit terminal outcome. For the working curriculum configuration, the exact transition reward is [E03]

$$r_t=10(d_{t-1}-d_t)-0.01+100B_t-100J_t-C_t\tag{1}$$

For valid geometry with detected contact, let n be the number of distinct colliding pairs, τ = 0.001 m, and δᵢ the finite, nonnegative separations of nearby-pair entries used by the detector inside the tolerance band. The implemented mapping is [E03]

$$s_t=n\tau+\sum_i\max(0,\tau-\delta_i)\tag{2}$$

$$C_t=100\left(1-\exp\left[-0.05\,s_t/\tau\right]\right)\quad\text{(valid contact)}\tag{3}$$

When valid contact is absent, Cₜ is zero. The code evaluates the exponential stably and bounds the result to [0, 100]. One colliding pair with no nearby contribution gives 4.8771 reward units of penalty. Severity sₜ is a contact-count and proximity proxy with units of length. MATLAB’s collision flags and mapped body pairs establish contact; the proxy does not measure physical penetration. The signed clearance in Figure 18 comes from a separate geometric calculation.

**Table 4. Terminal decision order in calculate_reward. [E03]**

| Priority | Condition | Outcome and reward consequence |
|---|---|---|
| 1 | Invalid geometry or diagnostics | End with invalid_geometry; retain progress and step cost |
| 2 | Proposed position exceeds joint limits | End with joint_limit; subtract 100 |
| 3 | Valid detected collision | End with severe_collision; apply graded contact cost |
| 4 | Distance ≤ stage tolerance | End with success; add 100 |
| 5 | Step count ≥ 400 | End with time_limit |
| Otherwise | Valid ongoing movement | Continue |

A valid collision cost is computed before the status branch. A simultaneous contact and joint-limit violation can therefore incur both costs while the status reads joint_limit. Contact categories can overlap in episode summaries. The generic task configuration uses a 0.02 m position tolerance; Stages 1 and 2 explicitly use 0.05 m. Section 12 evaluates these equations on the reported trajectories.

<!-- page -->

## 4 DDPG network architecture

The deterministic actor maps the current observation to physical joint increments. Both hidden layers are fully connected with 128 units and ReLU activations. A seven-unit affine head produces pre-tanh activations z. The final scaling layer implements a = Δ tanh(z) component by component. The network, action specification and environment therefore share the same nominal limits. [E07, E14]

![Figure 5. Deterministic actor architecture. The fixed scale maps the tanh output to radians. Implementation illustration.](figures/05-actor.png)

*Figure 5. Deterministic actor architecture. The fixed scale maps the tanh output to radians. Implementation illustration.*

The critic accepts two feature inputs and concatenates them before the first dense layer. A 24-vector passes through two 128-unit ReLU layers and a scalar linear output. It estimates the discounted return from a state/action pair. Both input layers specify no normalization. The small numerical range of physical actions is important for the sensitivity investigation in Section 11.

![Figure 6. Single-critic architecture. The seven physical action inputs enter the same dense layer as the 17 observations. Implementation illustration.](figures/06-critic.png)

*Figure 6. Single-critic architecture. The seven physical action inputs enter the same dense layer as the 17 observations. Implementation illustration.*

DDPG updates the critic against a bootstrapped target and updates the actor in the direction of increasing critic value. For terminal indicator D and target-network parameters denoted by primes, the one-step target is [1], [E14]

$$y=r+\gamma(1-D)\,Q^{\prime}(s^{\prime},\mu^{\prime}(s^{\prime}))\tag{4}$$

A target ending in contact carries its immediate reward without further bootstrapping. For nonterminal transitions the target depends on a learned estimate. Consistently optimistic estimates can influence the policy even if the discounted outcomes of executed actions are poor. The deterministic Q0 gap in Section 8 measures that discrepancy on one rollout, separate from a critic loss averaged over a minibatch.

<!-- page -->

### 4.1 Learning updates and training configuration

![Figure 7. DDPG data collection and parameter update flow. The target networks supply the bootstrap in Equation 4. Implementation illustration.](figures/07-training.png)

*Figure 7. DDPG data collection and parameter update flow. The target networks supply the bootstrap in Equation 4. Implementation illustration.*

**Table 5. Source-configured DDPG settings. The historical MAT options were unavailable in the report workspace. [E14]**

| Setting | Implemented value |
|---|---|
| Actor / critic learning rate | 0.0001 / 0.001 |
| Gradient threshold | 1 for both optimizers |
| Discount factor γ | 0.99 |
| Replay capacity / minibatch | 100,000 transitions / 128 |
| Target smoothing / update frequency | 0.001 / 1 |
| OU initial action / mean | Zero for each joint |
| OU standard deviation / floor | 0.003 / 0.001 (configured in physical action units) |
| OU standard-deviation decay rate | 0.00001 |
| Sample time / score averaging window | 0.05 s / 20 episodes in curriculum training |

Experience replay separates the update batch from the latest sequential experience. The target update mixes a small fraction of online parameters into the lagged target. The behavior policy adds temporally correlated Ornstein–Uhlenbeck (OU) exploration to the actor during training. Deterministic evaluation disables exploration and performs no updates. A source default alone cannot establish the instantaneous noise amplitude in a historical rollout.

The Stage 1 and Stage 2 device records identify GPU 1, a Quadro RTX 3000. MATLAB verified that actor and critic model outputs were on the GPU. Kinematics and collision checks execute on the CPU. The stage runners support the native Training Progress window and can disable robot rendering independently. Table 5 records the common original settings; the recovery options that reduce individual learning rates were outside the five reported comparisons.

<!-- page -->

## 5 Curriculum learning strategy

![Figure 8. Original curriculum allocations in thousands of environment transitions. The final two stages remain planned. Curriculum illustration.](figures/08-curriculum.png)

*Figure 8. Original curriculum allocations in thousands of environment transitions. The final two stages remain planned. Curriculum illustration.*

**Table 6. Training allocation and evidence of attainment. [E01, E04, E06, E15]**

| Stage | Task | Planned transitions | Recorded outcome |
|---|---|---:|---|
| 1 | Fixed nearby target, no obstacle | 40,000 | 12,414; learned, manually stopped |
| 2 | Fixed distant target and sphere | 60,000 | Full original allocation; unsuccessful policy |
| 3 | Variable targets and sphere | 80,000 | Pending |
| 4 | Variable starts, targets and sphere | 120,000 | Pending |

The plan allocates 300,000 transitions. Stage 1 chooses the first reachable, in-box target 0.07–0.12 m from the start along a checked joint-space prefix. The policy observes the target but receives no waypoints or planner actions. The proposed stopping review requires at least 90% success and at most 5% violations over the latest 20 episodes. The archived run met that criterion and the operator used the native Stop Training button.

Stage 2 holds the start and destination fixed. It introduces a 0.3551 m reach, a sphere along the direct segment and a need to coordinate intermediate configurations. The original transfer loaded the Stage 1 agent and cleared replay. The saved transfer output reports 12,414 loaded transitions, zero before Stage 2 training, and exact preservation of the actor and critic learnables. [E06]

The later Stage 2 extension changed the proposed total for that stage to 200,000. A same-stage resume retains the previous official progress, unlike an independent recovery experiment. The 256-step resume validation, smoke runs and five recovery budgets remain diagnostic. The 30 held-out final cases are reserved. No held-out trajectories were used to tune this analysis.

<!-- page -->

## 6 Stage 1 training and evaluation

![Figure 9. Archived MATLAB Training Progress for the official Stage 1 run, including episode reward, rolling reward and Episode Q0. The original screenshot is preserved at native resolution.](figures/09-stage1.png)

*Figure 9. Archived MATLAB Training Progress for the official Stage 1 run, including episode reward, rolling reward and Episode Q0. The original screenshot is preserved at native resolution.*

**Table 7. Official nearby-reaching result. [E04–E05]**

| Measure | Result | Measure | Result |
|---|---:|---|---:|
| Transitions | 12,414 | Episodes | 1,683 |
| Overall success | 97.27% | Last 100 successes | 99% |
| Last 100 violations | 1% | Training time | 1,489.8 s |
| Throughput | 8.3329 steps/s | Final rolling reward | 100.2285 |
| Final Episode Q0 | 93.4351 | Frozen successes | 10/10 |

The stored run output marks both networks as changed and the checkpoint reload as verified. The final Training Progress panel reports a 20-episode averaging window. The last-100 success and violation rates use a different window and come from the episode-metrics summary stored in the historical Live Script. Rare large downward reward excursions remain visible after the initial learning period.

With exploration disabled, each of ten repetitions reached the tolerance in two transitions with final error 0.048828 m. The reported repetitions had no violations. Their common start, target, policy and end state demonstrate repeatability. They provide one tested task for independent tuning coverage. The small margin inside the 0.05 m tolerance makes the result sensitive to a change in the success criterion. The local checkpoint identifier is recorded in Appendix B.

<!-- page -->

## 7 Stage 2 training and failure analysis

The original obstacle run completed 60,000 transitions across a reported 652 episodes in about 1 h 53 min 13 s. The final reported average reward was −36.3253 and final Episode Q0 was 119.6282. The step count and checkpoint identity are corroborated by saved MATLAB output. Episode count, duration and final reward/Q0 for this run are author-reported. The official episode series and a matching learning-curve image were unavailable, so a Stage 2 reward curve cannot be shown. [E06, E08]

![Figure 10. Official Stage 2 transition accounting. The dark bar is the completed run, the green segment its recorded continuation, and the pale portion the unused extended allocation.](figures/10-stage2-accounting.png)

*Figure 10. Official Stage 2 transition accounting. The dark bar is the completed run, the green segment its recorded continuation, and the pale portion the unused extended allocation.*

The resumed segment explicitly loads the completed Stage 2 checkpoint. Its saved accounting reports 10,105 additional official transitions, 70,105 Stage 2 transitions in that lineage, 129,895 remaining and 82,519 cumulative curriculum transitions including Stage 1. This ties the continuation to its parent without combining independent recovery runs. An earlier failed attempt has no verified official step count. A separate Live Script revision records an R2023a SaveAgentValue configuration error on the resume path. That error supplies no evidence that additional learning occurred. [E06]

**Critic interpretation.** A positive initial-state value and a negative mean episode reward are concerning but have different definitions, discounting and averaging. Their difference is not a calibrated Q0 error. The paired deterministic evaluations in Section 8 measure Q0 minus the realized discounted return on the same rollout. In the preserved-critic recovery this gap was 163.6554 reward units, direct evidence of optimistic prediction on that trajectory. High endpoint saturation and frequent constraint events help explain why more transitions alone have not established successful transfer.

<!-- page -->

## 8 Controlled recovery experiments

Each arm ran independently for 5,000 diagnostic transitions with seed 44, fixed start and distant target, 0.05 s sampling and a 400-step cap. Each reconstructed a DDPG agent with empty replay, fresh optimizer state and target networks initialized by the agent constructor. The recovery runner retains the checkpoint’s public exploration settings and original learning rates. The actor was transferred except in the fresh-actor arm; the critic was fresh except in the preserved-critic arm. The sphere and 0.01 rad bound were retained except where named. Target and optimizer internals are toolbox-managed. [E07, E09, E14]

**Table 8. Training outcomes in percent of episodes. Individual contact flags can overlap. [E09]**

| Recovery arm | Success | Any violation | Obstacle | Self | Joint limit |
|---|---:|---:|---:|---:|---:|
| Preserved critic | 0 | 99.85 | 88.68 | 0.15 | 11.03 |
| Fresh critic | 0 | 98.84 | 87.86 | 2.31 | 8.67 |
| No obstacle | 0 | 96.55 | 0 | 6.90 | 89.66 |
| Increment 0.02 | 0 | 99.62 | 81.89 | 1.51 | 16.23 |
| Fresh actor | 0 | 98.55 | 62.32 | 1.45 | 34.78 |

![Figure 11. Constraint violations across five independent recovery arms. Each arm recorded zero successful episodes.](figures/11-violations.png)

*Figure 11. Constraint violations across five independent recovery arms. Each arm recorded zero successful episodes.*

**Preserved critic.** Reusing both networks tested whether Stage 1 estimates still ranked actions appropriately after transfer. Obstacle contact dominated, and the final deterministic distance was 0.6886 m, farther than the start. This control exposes poor calibration on the changed task.

**Fresh critic.** Reinitializing only the critic tested inherited value bias. The gap fell to 19.5376 and final distance to 0.5467 m, but obstacle contact persisted in 87.86% of episodes. Better calibration on a single observed return did not produce a successful policy.

<!-- page -->

### 8.1 Failure modes under task and policy changes

![Figure 12. Training episodes with obstacle contact. Physical obstacle checks were disabled in the no-obstacle arm.](figures/12-obstacle.png)

*Figure 12. Training episodes with obstacle contact. Physical obstacle checks were disabled in the no-obstacle arm.*

![Figure 13. Training episodes with a joint-limit violation. The no-obstacle arm ended at a joint limit in 26 of 29 episodes.](figures/13-joint.png)

*Figure 13. Training episodes with a joint-limit violation. The no-obstacle arm ended at a joint limit in 26 of 29 episodes.*

**No obstacle.** Removing the sphere tested whether obstruction alone prevented distant reaching. Of 29 episodes, 26 ended at a joint limit, two in self-collision and one at the transition budget. None succeeded. The final policy saturated completely and ended 0.8890 m away. The actor still had to coordinate a long reach under unchanged joint and self-collision constraints.

**Larger increment.** Rescaling the preserved actor to 0.02 rad and widening the physical action specification tested limited per-step reach. Hidden layers and learned actor weights were retained, the critic was fresh, and OU parameters stayed in radians. The policy achieved zero success and 100% final saturation. The control changes effective noise relative to the wider bound, which limits attribution to step size alone.

**Fresh actor.** Replacing the Stage 1 actor as well as the critic tested negative transfer. Initial saturation was 0%. The initial deterministic policy hit the obstacle. Training reached a minimum of 0.1911 m and final saturation rose to 88.68%. The final deterministic episode ended at a joint limit. Inherited actor weights are unnecessary for this failure to occur. One seed and a 5,000-step horizon cannot exclude a transfer effect. [E09]

<!-- page -->

### 8.2 Deterministic policy and critic comparisons

**Table 9. Final deterministic outcomes after 5,000 transitions. [E07, E09]**

| Recovery arm | Final distance (m) | Saturation (%) | Q0 − discounted return |
|---|---:|---:|---:|
| Preserved critic | 0.6886 | 85.71 | 163.6554 |
| Fresh critic | 0.5467 | 91.24 | 19.5376 |
| No obstacle | 0.8890 | 100 | 18.2506 |
| Increment 0.02 | 0.5309 | 100 | 38.7406 |
| Fresh actor | 0.6679 | 88.68 | 13.7514 |

![Figure 14. Saturation in the final deterministic rollout. The denominator is the number of joint-action components across all transitions.](figures/14-saturation.png)

*Figure 14. Saturation in the final deterministic rollout. The denominator is the number of joint-action components across all transitions.*

![Figure 15. Final deterministic position error. All five policies ended farther away than the 0.3551 m starting distance.](figures/15-distance.png)

*Figure 15. Final deterministic position error. All five policies ended farther away than the 0.3551 m starting distance.*

The saturation threshold is 99% of the corresponding physical bound. Percentages do not indicate how many joints were limited at every instant. These evaluations are single fixed-task rollouts of five policies. Variation across training seeds and across independent target configurations was unmeasured. The RNG defect discussed in Section 11 further limits how tightly the historical initializations can be paired.

<!-- page -->

### 8.3 Critic calibration on the executed trajectory

![Figure 16. Final deterministic critic estimation gaps. The scalar is predicted Q0 minus realized discounted return, in reward units.](figures/16-q-gap.png)

*Figure 16. Final deterministic critic estimation gaps. The scalar is predicted Q0 minus realized discounted return, in reward units.*

The critic should estimate the discounted return of taking the policy’s first action and then following that policy. Subtracting the observed discounted return from Q(s₀, μ(s₀)) gives a positive gap when the critic overestimates that trajectory’s return. This comparison holds the state, action, policy and task fixed within a rollout. The marginal values in a MATLAB Training Progress panel do not provide that pairing.

The 0.02 rad arm has unusually informative saved output. Before training the transferred actor collided on its first deterministic step. The recorded Q0 was −0.1077 versus a return of −4.6999. After training the policy ended at a joint limit after 91 steps. Its undiscounted return was −102.6673. Discounting gives −42.7818; subtracting that return from the learned Q0 of −4.0412 gives the reported gap of 38.7406. All final action components were at or above 99% of the limit. The archived output independently corroborates this arm of Table 9. [E07]

The fresh actor’s final gap of 13.7514 was the smallest in the five arms, yet that policy still failed and ended 0.6679 m away. A critic can approximate the value of a poor action sequence while supplying an unhelpful direction for policy improvement. Diagnosing that mechanism requires variation of actions at the same state and estimates of the critic’s action gradient. An episode-level Q0 gap cannot supply either measurement.

<!-- page -->

## 9 Action increment investigation

The 0.02 rad comparison asked whether the original action bound imposed too many decisions before useful progress became possible. The widened bound appears in the environment configuration, action specification, actor output scale, critic action input, clipping code and saturation diagnostic. Stage 1 actor learnables were transferred without rescaling the hidden layers. The original 0.01 rad option remains available. No intermediate 0.015 rad experiment is included. [E07, E10]

![Figure 17. Offline route length under each action bound. These are validation trajectories, generated separately from policy learning.](figures/17-increment.png)

*Figure 17. Offline route length under each action bound. These are validation trajectories, generated separately from policy learning.*

**Table 10. Action-increment feasibility checks reported from local MATLAB. [E10]**

| Quantity | Result |
|---|---:|
| Original route | 114 transitions |
| Route with doubled increment | 58 transitions |
| Final position error at 0.02 rad | 0.0448 m |
| Intermediate samples checked | 1,091 |
| Maximum intermediate spacing | 0.001 rad |

The route needed 56 fewer transitions, approximately 49% fewer than the baseline. At 0.05 s per transition, the nominal executed duration fell from 5.7 s to 2.9 s. The sampled route reached the success region. The deterministic learned policy at the wider bound ended 0.5309 m away with every action component saturated. Route feasibility therefore addresses whether one trajectory exists, while training addresses whether the learner can discover and maintain one.

The diagnostic planner is confined to offline validation. It supplies neither demonstrations nor a shaping term to the agent. Sampling along this particular route reduces uncertainty about that route only. The counterexample in Section 10 explains why sampling one route cannot establish continuous collision safety for every allowed action.

<!-- page -->

## 10 Collision detection investigation

For each action the runtime checks the clamped candidate configuration. An endpoint check can detect a colliding candidate, but an arm link can sweep through a sphere between two clear configurations. The action-increment test includes a specific admissible joint movement and compares the original full increment with half of the same movement from the same starting pose. [E03, E10]

![Figure 18. Signed clearances for the collision witness from an independent geometric calculation supplied by the author. Only these three samples are plotted.](figures/18-tunneling.png)

*Figure 18. Signed clearances for the collision witness from an independent geometric calculation supplied by the author. Only these three samples are plotted.*

**Table 11. Collision witness and MATLAB response. [E10]**

| Pose along one action | Signed clearance (mm) | Reported MATLAB result |
|---|---:|---|
| Start | +0.261 | Clear start configuration |
| Midpoint | −0.253 | HalfStepStatus = severe_collision |
| End | +0.297 | FullStepStatus = running |

The body pair at the midpoint was link6 and the obstacle. The independently calculated negative clearance describes overlap for this witness. It is separate from the contact-burden proxy used by the reward in Equation 2. The full-step callback may return running even though the same interpolation contains contact. This is direct evidence of tunneling for one movement; its frequency in the training histories is unknown.

The environment still checks the entire robot at each endpoint. Whole-arm coverage and continuous-time coverage are distinct properties. A future safety investigation should replay logged actions with successively finer joint-space subdivision, measure missed contacts and wall time, and examine swept-volume bounds. Such an investigation requires a separate validation change before any claim of continuous safety. No collision logic or previously reported rates have been altered for this submission.

<!-- page -->

## 11 Learning failure root cause analysis

**Reproducibility defect.** A fresh-actor validation timed out at 400 steps while the production runner initially collided after 10 steps with nominal seed 44. Constructing rlFunctionEnv validates callbacks. Reset draws joint samples even for degenerate fixed ranges and selects a target even for a singleton set. The direct validation seeded immediately before initializing the model, whereas production consumed random draws during environment construction. Equal seed labels therefore did not guarantee equal initial weights. Historical parameter arrays were unavailable for a retrospective identity check. [E12, E13]

PR #19 isolates CPU and GPU model initialization, saves and restores caller RNG states, and seeds training again immediately before learning. Ordered actor and critic learnables are fingerprinted with SHA-256. Recovery records initialization metadata and the pretraining RNG state. The fresh-actor path preserves the critic initialization stream. Matched future arms can compare critic hashes and training-state snapshots; private optimizer state or GPU determinism cannot be inferred from a hash of weights. PR #16 addressed a separate caller-state restoration problem. [E12]

**Gradient and scaling hypotheses.** For each joint a = Δ tanh(z), so da/dz = Δ[1 − tanh²(z)]. At 99% of the physical bound this derivative is 0.0199Δ, about 50 times smaller than at z = 0. The baseline maximum derivative is 0.01 rad per logit. This identity explains how saturation can attenuate actor updates. It is not a measured parameter-gradient magnitude. In the critic, joint angles and metre-valued task features enter beside actions bounded by ±0.01. The network could learn compensating action weights. Its actual sensitivity must be tested with finite differences and automatic differentiation on shared valid states.

**Open diagnostic.** The audit wrote trajectory returns before the reported error “No in-workspace intermediate route endpoint.” Curriculum selection precedes export of observation ranges, network gradients and OU coverage. The inspected main revision retains this assertion. No completed outputs for these later stages were available. Gradient distributions, measured OU coverage and a unique cause of learning failure remain unresolved. [E12–E13]

<!-- page -->

## 12 Reward and exploration analysis

For a trajectory of T transitions the undiscounted progress terms telescope. The total progress reward equals ten times the reduction from initial to terminal distance. The remaining terms are the step cost of 0.01T, the success bonus, and any joint-limit or contact penalties from Equation 1. Discounting instead uses Σ from t = 1 to T of γ raised to (t − 1) times rₜ. A reward delayed until the 114th transition has weight 0.99¹¹³ ≈ 0.3212. The reward can distinguish a good path even when a delayed success offers a weak early learning signal. [E03, E11]

**Table 12. Reported diagnostic returns using the unchanged reward. [E11]**

| Scenario | Steps | Undiscounted | Discounted |
|---|---:|---:|---:|
| Feasible successful route | 114 | 101.93 | 32.821 |
| Zero-action timeout | 400 | −4.0000 | −0.98205 |
| Early obstacle collision | 5 | −4.7348 | −4.5455 |
| Joint-limit fixture | 1 | −99.988 | −99.988 |

![Figure 19. Returns for the four controlled trajectory fixtures. Discounting uses γ = 0.99.](figures/19-rewards.png)

*Figure 19. Returns for the four controlled trajectory fixtures. Discounting uses γ = 0.99.*

The successful route ended at 0.047933 m. Its progress and terminal bonus exceeded its time cost. The exact zero-motion sum is −0.01(1 − 0.99⁴⁰⁰)/(1 − 0.99) ≈ −0.98205. The tested early collision returned less than simply remaining still under either measure. Premature contact was therefore unattractive relative to this timeout. Other trajectories can order differently because distance progress, collision severity and time of termination vary. These samples do not establish global reward optimality.

<!-- page -->

### 12.1 Uniform exploration and policy coverage

![Figure 20. Termination times for ten uniformly random trajectories in the reported reward audit. These samples were independent of the agent’s OU exploration mechanism.](figures/20-random.png)

*Figure 20. Termination times for ten uniformly random trajectories in the reported reward audit. These samples were independent of the agent’s OU exploration mechanism.*

Six episodes ended in obstacle contact and four timed out. No episode reached the target or violated a joint limit. The best minimum distance, 0.34007 m, improved on the 0.3551 m start by only about 0.015 m. The fresh actor’s best training distance was 0.1911 m; even this closer approach remained well outside the tolerance. Figure 21 compares different evidence types and Appendix A preserves every random episode. [E09, E11]

![Figure 21. Closest reported approaches for uniform random and fresh-actor training, with the offline route endpoint for reference. The dashed line marks the 0.05 m tolerance.](figures/21-minima.png)

*Figure 21. Closest reported approaches for uniform random and fresh-actor training, with the offline route endpoint for reference. The dashed line marks the 0.05 m tolerance.*

The training policy uses temporally correlated OU perturbations on actor outputs. Uniform independent action draws cannot identify its effective standard deviation, clipping rate or Cartesian coverage. The diagnostic loads public checkpoint noise options, compares requested and applied actions with greedy actions at matched states, and counts occupied end-effector bins. Post-clipping actions cannot recover a private raw OU sample. The missing local checkpoint and incomplete audit leave actual rollout noise and state coverage unquantified.

<!-- page -->

## 13 Computational performance

The reported workstation used MATLAB R2023a on Windows, an NVIDIA Quadro RTX 3000 with 6 GB VRAM, and 32 GB host RAM. The saved probe identifies compute capability 7.5 and 5.354 × 10⁹ bytes available at probe time. These byte counts describe available memory at that instant. The archived output confirms both actor and critic executed on GPU. It also records Robotics System Toolbox 4.2 and Reinforcement Learning Toolbox 2.4. [E04, E06, E15]

**Table 13. Wall-clock evidence and comparable units. [E04, E06, E08–E09]**

| Run or segment | Transitions | Measured or reported time | Throughput |
|---|---:|---:|---:|
| Stage 1 official | 12,414 | 1,489.8 s | 8.3329 steps/s |
| Stage 2 original | 60,000 | ≈6,793 s | ≈8.83 steps/s, derived |
| No-obstacle recovery | 5,000 | 337.168 s | 14.8294 steps/s |

The short Stage 1 benchmarks in the historical notebook ran 1,000 transitions each. The displayed CPU and GPU times were 50.036 s and 62.519 s, corresponding to 19.986 and 15.995 steps/s. This pair did not show a GPU throughput advantage. Device setup, episode length, reporting and the relative cost of geometry checks differ across runs. The no-obstacle experiment’s higher throughput cannot be attributed solely to hardware.

For the 10,105-step Stage 2 resume, the recorded timing buckets were 854.9083 s for environment work, 0.3830 s for observer logging, zero for robot rendering and 277.5242 s for other training work. The environment accounts for about 75.5% of this subtotal. This decomposition supports profiling collision queries and FK before increasing network capacity. The native learning progress display and a 3-D robot renderer have different costs. The zero rendering bucket in this segment helps isolate those costs. No new timing benchmark was run for this report.

<!-- page -->

## 14 Progress 3 requirements compliance

The starter file leaves brief-dependent fields blank. A full official assignment document, separate Progress 1 and first_step Live Scripts were unavailable. The assessment below uses the supplied requirements and archived implementation evidence. It does not establish instructor approval of the custom model, task parameters or evaluation design. [E01, E15]

**Table 14. Evidence against the supplied Progress 3 criteria.**

| Criterion | Status | Evidence or remaining work |
|---|---|---|
| First trained agent | Completed | Stage 1 checkpoint recorded, weights changed, reload verified |
| Curriculum learning | Partially completed | Stage 1 learned; Stage 2 attempted; Stages 3–4 pending |
| Learning curves | Partially completed | Stage 1 archived; original Stage 2 episode series unavailable |
| Training settings | Completed | Networks, reward, action limits, update and OU settings documented |
| Training seeds | Completed | Stage 1 seed 42 and Stage 2 seed 44; historical RNG-order caveat |
| Step accounting | Partially completed | Official lineage reconciled; earlier failed attempt count unknown |
| Frozen-policy evaluation | Partially completed | Fixed Stage 1 repetitions and Stage 2 diagnostics; broader coverage pending |
| Ten independent tuning cases | Not completed | Ten repetitions cover one fixed Stage 1 task |
| Task errors | Partially completed | Fixed-task errors reported; independent-case distribution pending |
| Constraint violations | Partially completed | Failure rates reported; tuning-case and continuous-path safety unresolved |
| Failure analysis | Partially completed | Controlled comparisons and reward audit; gradient/OU audit incomplete |
| Attempted improvements | Completed | Five diagnostic contrasts and recovery RNG corrections documented |
| Final held-out evaluation | Not completed | Reserved; no use of the 30 final cases in this report |

The recorded allocation and device checks satisfy engineering verification objectives independently of task success. A full submission against the official rubric will require the original brief, a second review of provisional settings, the remaining policy evaluations and a traceable case-selection protocol.

<!-- page -->

## 15 Future work

![Figure 22. Proposed sequence of investigations. Advancement depends on measured outcomes and validation. Planning illustration.](figures/22-strategy.png)

*Figure 22. Proposed sequence of investigations. Advancement depends on measured outcomes and validation. Planning illustration.*

1. **Finish the audit.** Repair the intermediate endpoint selection or decouple it from gradient export. Preserve the original failed audit directory. Compare actor and critic hashes, training RNG states, logits, gradients and action sweeps on shared valid observations.
2. **Test critic action normalization.** Feed u = a/Δ into the critic, giving [−1, 1] at the network input. Keep environment actions in radians and keep both hidden layers. With a trained critic, multiplying its first-layer action columns by Δ preserves its original Q function for an equivalence test. Compare fresh critics in matched seeded runs.
3. **Test observation normalization separately.** Estimate scales on training observations, freeze the transform for evaluation and record units and feature ranges. Avoid tuning on held-out states.
4. **Reduce the curriculum jump.** Consider target distances near 25%, 50% and 75% of 0.3551 m, about 0.089, 0.178 and 0.266 m. These are candidate distances only.
5. **Validate intermediate targets.** Require distinct, admissible targets beyond tolerance and replay each collision-free route from an independent reset before promotion. Preserve the original final obstacle task.
6. **Measure exploration.** Review checkpoint OU parameters, requested and clipped increments, saturation by joint, end-effector coverage and termination distributions before changing the noise.
7. **Evaluate intermediate collision checks.** Validate the link6 witness and measure the cost and miss rate of subdivision or swept-volume checking.
8. **Train and validate Stage 2** after diagnostic and safety checks. Predeclare success and violation criteria and assess multiple training seeds.
9. **Complete Stages 3 and 4** with variable targets and then variable starts on the original task.
10. **Implement and compare TD3** with twin critics, delayed policy updates and a matched budget. [2]
11. **Complete independent evaluation.** Use ten independent tuning cases, freeze the selected policy, and only then conduct the separate final evaluation.

<!-- page -->

## 16 Conclusion

Stage 1 provides the first trained DDPG agent for the custom Franka arm. The official checkpoint reached the nearby target reliably from the trained start, with 99% success in the final 100 training episodes and ten successful fixed-task frozen repetitions. Keeping that distinction explicit defines the boundary of the achievement: robust obstacle avoidance and independent-case generalization remain open.

The original Stage 2 allocation and the recorded continuation establish substantial training effort, but the strongest evidence about behavior comes from the controlled recovery experiments. A fresh critic lowered the observed estimation gap; removing the obstacle exposed joint-limit failures; a larger action increment shortened a valid offline route; and fresh actor initialization delayed saturation without preventing it. None of these changes yielded a successful recovery episode. The working reward clearly favored the tested successful route, so an immediate change to its coefficients has weaker support than investigating how the critic ranks actions and how exploration visits useful states.

Two findings affect the credibility of the next comparison. First, model initialization and training require separate RNG boundaries if validation and production construct the environment in different orders. Second, endpoint collision checks can accept a motion whose midpoint intersects the obstacle. Until the remaining diagnostics, intermediate routes and independent cases are validated, the defensible project status is successful nearby reaching with unresolved Stage 2 learning and path-safety limitations.

## 17 References

[1] T. P. Lillicrap et al., “Continuous control with deep reinforcement learning,” ICLR, 2016. [Paper](https://arxiv.org/abs/1509.02971)

[2] S. Fujimoto, H. van Hoof and D. Meger, “Addressing function approximation error in actor-critic methods,” ICML, 2018, pp. 1587–1596. [Proceedings](https://proceedings.mlr.press/v80/fujimoto18a.html)

[3] M. F. Mohamed, “Franka robot reinforcement learning,” implementation snapshot 7c2af8d, Dec. 2026. [Repository snapshot](https://github.com/mohamedfayez-3e3/franka_robot_rl/tree/7c2af8d04a79b07275f28d743875a56a6f38fa8b)

[4] M. F. Mohamed, MATLAB R2023a local experimental results supplied for Progress 3, Dec. 2026. Transcribed values and corroborating repository artifacts are indexed by E01–E15. [Evidence manifest](evidence_manifest.csv)

<!-- page -->

## Appendix A Random exploration outcomes

**Table 15. Ten reported uniform-action audit episodes. Return values are in reward units. [E11]**

| Episode | Status | Steps | Return | Discounted | Min. distance (m) |
|---|---|---:|---:|---:|---:|
| 1 | Timeout | 400 | −4.1510 | −1.2376 | 0.34313 |
| 2 | Collision | 139 | −6.1366 | −1.9630 | 0.34209 |
| 3 | Collision | 23 | −4.9619 | −3.9916 | 0.34062 |
| 4 | Collision | 35 | −5.0772 | −3.6597 | 0.34015 |
| 5 | Collision | 18 | −4.9073 | −4.1416 | 0.34016 |
| 6 | Timeout | 400 | −4.5995 | −1.2755 | 0.35039 |
| 7 | Timeout | 400 | −4.4517 | −1.2150 | 0.35265 |
| 8 | Collision | 15 | −4.8763 | −4.2365 | 0.34007 |
| 9 | Timeout | 400 | −4.6923 | −1.3379 | 0.34329 |
| 10 | Collision | 27 | −5.0241 | −3.8937 | 0.34285 |

The ten episodes above belong to the Stage 2 reward audit. They use uniformly sampled actions in a fixed training task. They are separate from the provisional Progress 2 random-policy archive, the OU rollouts proposed for measuring exploration, the ten Stage 1 frozen repetitions, and the reserved final evaluation. Each minimum distance is a within-trajectory minimum. It need not equal the distance when the episode terminated.

**Independent numerical checks.** In the no-obstacle recovery, 26/29 = 89.66% joint-limit violations and 2/29 = 6.90% self-collisions. In the wider-increment arm, −4.0412 − (−42.7818) = 38.7406 for the final value gap. For the offline successful route, 10(0.3551 − 0.047933) − 1.14 + 100 ≈ 101.93. Rounding the printed input distances limits this last check. These calculations check internal consistency and do not independently replay MATLAB trajectories.

<!-- page -->

## Appendix B Evidence and reproduction

The GitHub snapshot ends with PR #19. PRs #8–#11 defined the working environment, audited the networks, and introduced the nearby and obstacle stages. PRs #12–#13 added diagnostics and same-stage resume accounting. PRs #14–#16 added recovery, repaired cleanup/accounting and restored caller RNG states. PRs #17–#19 introduced the action-increment comparison, the fresh-actor arm and the learning-failure audit. The [merge ledger](evidence/merged-prs.csv) gives the merge SHA and changed files for every PR.

**Checkpoint and audit identifiers.** These paths are relative to results/progress3/ddpg on the author’s workstation. The local results tree and MAT files were unavailable in the report workspace.

**Table 16. Identifiers of reported local evidence. [E04, E06, E11]**

| Record | Experiment directory or file |
|---|---|
| Stage 1 parent | stage_01/official_gpu_20261213_161446_579/trained_agent.mat |
| Stage 2 completed run | stage_02/official_gpu_20261213_182637_095/trained_agent.mat |
| Stage 2 resume | stage_02/official_gpu_20261213_210849_023 |
| Reward audit | stage_02/audit/20261214_023734_081/ |

**Archive review.** start.mlx contains stored viewer images and output from a previous provisional policy. Only its model illustration is used. code/progress2.mlx documents the earlier Panda reference and has no substantive saved run output. New folder/untitled.mlx contains output for a different training run and cannot supply the missing official Stage 2 curve. untitled2.mlx and historical versions preserve device probes, validation, Stage 1 results, Stage 2 accounting, a cleanup error and the 0.02 rad experiment. The Progress 2 submission and its validation tables provide predecessor checks. The separate Progress 1 and first_step notebooks, complete assignment brief, historical optimizer/OU metadata, complete Stage 2 episode history and checkpoint contents could not be verified locally.

The [evidence manifest](evidence_manifest.csv) identifies the provenance of numerical claims. The [submission README](README.md) documents how to extract stored output and regenerate the figures and both reports without running MATLAB or training. To examine the saved numeric output locally, open the historical text exports under evidence or inspect matlab/output.xml in the cited version of each Live Script. The current audit script can be inspected independently of its incomplete local execution.
