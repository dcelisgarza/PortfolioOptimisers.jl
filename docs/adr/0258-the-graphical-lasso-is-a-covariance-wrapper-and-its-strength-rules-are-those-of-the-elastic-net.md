---
status: accepted
---

# The graphical lasso is a covariance wrapper, and its strength rules are those of the elastic net

## Context

The library had no estimator with a sparse precision matrix (#2770). Two forms were asked for, one with
a strength that the user gives and one that picks it by a cross validation. The maintainer ruled on #2926
that the elastic net and the graphical lasso share one family of strength rules.

## Decision

1. **One estimator, `GraphicalLassoCovariance`, wraps any covariance estimator.** It takes the shape of
   `GeodesicShrinkageCovariance`. The gaps, the weights, the masks and the centre are the affair of
   its `ce`. The cross-validated form is a value of its `strength` field, `CrossValidatedStrength`, and not
   a second estimator.
2. **The penalty leaves out the diagonal.** The variances then stay those of `ce`, so `var`, `std` and
   `variance_series` solve nothing. The problem has a solution at each positive strength, because
   `(1 - t) S + t Diag(S)` is a positive definite point of the dual. A penalty on the diagonal is the same
   problem on `S + γ I`, so it needs no option.
3. **The scale is a rule.** `CorrelationScale()`, the default, solves on the correlations, so the answer
   moves with the units of the assets. `nothing` solves the published problem on the covariances, where
   a pair of two quiet assets is cut first. A rule of the user adds a method of `penalty_scale`.
4. **The solver stops at the duality gap.** The gap has no unit and it bounds the error of the
   objective. It is per asset, plus a bound on its rounding that comes from the terms it sums, so
   no tolerance depends on the number type. The columns are lassos on the matrix of their products.
   An exact solve on the sign pattern ends each one, and an active entry is written on its bound. The gap is then
   quadratic in the error of a pass, and 1e-12 per asset takes 4 to 20 passes. Without the two steps
   it stalled near 1e-10 per asset. The connected components of the graph of the entries above the strength are solved
   apart, which changes no digit of the answer.
5. **A path starts from the last solution.** `(1 - t) S + t W` with `t = γ / γ₀` is positive definite and
   inside the bounds of the smaller strength.
6. **The score of a fold is the Gaussian loss of its test matrix on the scale of the problem.** Each part of a fold
   takes its own scales, so a change of volatility between the parts does not enter the score. A
   fold weighs as the observation weights of its test rows times the number of assets that it scores. The grid
   comes from the whole sample.
7. **A sample with no fold to score takes the largest strength and warns.** The estimate is then diagonal, the
   answer with the fewest parameters. The same rule holds for the elastic net by the design of #2926.
8. **A rule that reads the observations says so.** `reads_observations(strength)` is `false` by
   default. An incremental fit keeps the folded matrix alone, so it refuses such a rule, and `Online`
   carries it. `ElasticNet` refuses it until #2933 gives it a score.

## Consequences

- `CrossValidatedStrength`, `StrengthGrid`, `LowestError`, `StandardErrorRule` and `StrengthCurveResult` belong
  to the shared family. #2933 adds the score of the elastic net and the strength for each observation.
- The default grid of the graphical lasso holds 20 strengths down to 1 % of the largest one, because each
  strength is a whole solve for each fold. A `StrengthGrid` in the rule replaces it.
- Nothing breaks. Each name is new.
