```@meta
Description = "Migration: six estimators take a new field, so a positional call of their constructor takes more arguments."
```

# [Six estimators take a field for a fixed factor](@id migration-next-tunable-thresholds)

Before, a fixed factor set the ceiling of the scale ``k``, the default big-M constant, the ridges of the Mahalanobis regime target and the repair of an exponentially weighted covariance after a holiday. Now a field holds each factor, and its default is the old value, so a keyword call gives the same result as before.

A positional call of these constructors takes one more argument, or three for `MahalanobisTarget`. Pass the defaults in their place:

- `ExpWeightedCovariance(decay, min_obs, centring, holiday, cache)`: pass `nothing` as `holiday`.
- `RegimeAdjustedExpWeightedCovariance` takes `holiday` after `debias` and before `cache`: pass `nothing`.
- `MahalanobisTarget(recursion, indefinite, tries, step)`: pass `ScoreIndefiniteBlock(), 3, 10` after `recursion`.
- `RidgeCholeskySquareRoot(ridge, tries, step)`: pass `10`.
- `MaximumRatio(rf, ohf, kmin, rtol, kest)`: pass `ScaleCeilingEstimate()`.
- `RiskBudgeting(opt, r, rba, wi, kmin, kest, fb)`: pass `RiskBudgetingScaleEstimate()` before `fb`.

The entry `:k_cert` of the JuMP model of a ratio in its return form holds the pair of the floor of the certificate and its margin, the field `rtol` of the `MaximumRatio`, where it held the floor alone. Read the floor as `model[:k_cert][1]`.
