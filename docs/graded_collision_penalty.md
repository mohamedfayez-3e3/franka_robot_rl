# Graded collision penalty

The custom robot environment applies a graded reward penalty on contact.
`reward.collisionPenalty` sets the maximum, exposed as `collisionPenaltyMax`
in the prepared configuration.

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

Every validly detected contact terminates the episode regardless of
estimated severity. The historical `severe_collision` status is retained
for compatibility. Invalid geometry terminates as `invalid_geometry`.
A joint-limit violation has priority over the collision status, with both
penalties applied when both events are detected with valid geometry.

Step history, reward-component CSV rows, episode CSV/MAT logs, and playback
logs record the self/obstacle flags, mapped pair names, severity estimate,
applied penalty magnitude, and collision-detection validity. Live viewers
write pair names and show red markers at the colliding link frames. Those
markers identify links, not exact contact points.

## Provenance

The 1 mm tolerance, scale of 0.05, and working maximum of 100 are
engineering choices for the custom URDF and remain pending team approval.
