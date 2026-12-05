# Graded collision penalty

The custom robot environment uses collision mode `penalty`: a detected
contact receives a graded reward penalty, and the configured Progress 2
collision threshold also terminates the episode. The existing collision
coefficient is preserved and serves as the configurable maximum penalty
(`collisionPenaltyMax`).

## Severity estimate

MATLAB R2023a `checkCollision` returns `NaN` separation entries for colliding
pairs. Those entries do not contain penetration depth. The environment maps
the `NaN` entries to robot body pairs (upper triangle for self-collision) or
robot-body/obstacle pairs (last separation column for the single sphere).

The implementation therefore records an explicitly estimated proximity and
contact burden, not penetration depth. Each mapped contact pair contributes
one `CollisionTolerance` band. Every non-colliding pair with finite clearance
`d` inside that band contributes the remaining distance `CollisionTolerance-d`.
Thus, for contact set `C` and near-clearance set `N`:

```text
severityEstimateM = |C| * CollisionTolerance
                  + sum over d in N of max(0, CollisionTolerance - d)
```

`CollisionTolerance = 0.001 m` is the configured 1 mm band. It sets the
severity unit assigned to each reported contact pair and the range in which
nearby clearances contribute. It is not a measured penetration or a collision
avoidance margin that changes MATLAB's collision detector.

The smooth penalty magnitude is:

```text
CollisionPenalty = CollisionPenaltyMax *
                   (1 - exp(-CollisionPenaltyScale * severityEstimateM /
                           CollisionTolerance))
```

The penalty is zero when there is no collision, increases monotonically with
the estimate, and is bounded above by `CollisionPenaltyMax`. The provisional
scale is `0.05`, so one mapped contact pair gives approximately 4.88% of the
maximum penalty. The episode reward subtracts this magnitude independently
of progress, step, success, and joint-limit terms.

## Termination and diagnostics

The Progress 2 working configuration sets
`collisionTerminationSeverity = collisionTolerance = 0.001 m`. Therefore
any mapped contact pair reaches the threshold, receives its graded penalty,
and terminates the episode with status `severe_collision`. Setting the
threshold to `Inf` is still possible for diagnostic penalty-only experiments,
but it is not the Progress 2 collision-violation policy. Invalid collision
checks still terminate as `invalid_geometry`; joint-limit, success, and
time-limit handling remain separate.

Step history, reward-component CSV rows, episode CSV/MAT logs, and playback
logs record the self/obstacle flags, mapped pair names, severity estimate,
applied penalty magnitude, and collision-detection validity. Live viewers
write pair names and show red markers at the colliding link frames. Those
markers identify links, not exact contact points.

## Provenance

The 1 mm tolerance and penalty mode were selected for the working custom-URDF
environment. The provisional smoothness scale and threshold are engineering
defaults, not instructor-approved Team 10 settings. Provisional penalty
maxima reuse the existing provisional reward coefficient without changing it.
Official task settings and reward coefficients remain untouched.
