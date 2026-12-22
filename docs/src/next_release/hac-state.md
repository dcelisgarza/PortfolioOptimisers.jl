```@meta
Description = "Migration: the HAC lags of the regime-adjusted estimators run in a state of their own, hac_vol replaces hac_vol_before, and hac_floor is removed."
```

# [The HAC lags of the regime-adjusted estimators](@id migration-next-hac-state)

This section applies to `RegimeAdjustedExpWeightedVariance` and `RegimeAdjustedExpWeightedCovariance` with `hac_lags` set. With `hac_lags = nothing`, the default, no result changes.

**The regime multiplier does not read the lags.** Before, the regime statistic divided a return of one period by a variance of many periods. It thus read an autocorrelation as a regime, and the multiplier removed the effect of the lags from the report. On returns with an autocorrelation of 0.3 and five lags, the true ratio of the two variances is 1.653, and the report gave 1.04. It now gives 1.61. The multiplier is the same with and without `hac_lags`.

**Each lagged product is damped.** The weight of a lagged product is now the root of the product of the weights of its two observations. The estimate is thus positive semidefinite where the assets share one history. Before, a variance could be negative on returns with a negative autocorrelation. The estimate moves, most at a short half-life.

## Names that were removed or renamed

| Before | Write instead |
| --- | --- |
| `hac_floor = nothing` | Remove the keyword. |
| `hac_floor = PerTermHacFloor()` | Remove the keyword. The floor made the variance too large, by 16 % at two lags. |
| `hac_vol_before = VolatilityBeforeUpdate()`, the old default | `hac_vol = VolatilityBeforeUpdate()`. The default is now `hac_vol = OwnVolatility()`. |
| `hac_vol_before = VolatilityAfterUpdate()` | Remove the keyword. `OwnVolatility()` divides each deviation by its own volatility after its update. |
| `AbstractHacVolatilityTiming` | `AbstractHacVolatility` |
| `volatility_before_update(rule)` | `hac_standardised_row(rule, ce, cache, inv_sigma)`, the method that a rule of your own needs. It returns the row that the state stores and the factor of the row and of its lags. |
| `AbstractHacFloor`, `hac_floor!` | Nothing replaces them. |

For example, this call of the last release:

```julia
RegimeAdjustedExpWeightedCovariance(; cor_decay = 2^(-1 / 80), hac_lags = 5,
                                    hac_vol_before = VolatilityBeforeUpdate())
```

is now:

```julia
RegimeAdjustedExpWeightedCovariance(; cor_decay = 2^(-1 / 80), hac_lags = 5,
                                    hac_vol = VolatilityBeforeUpdate())
```

`VolatilityBeforeUpdate()` also takes the damping, so its result moves too. Under `holiday = ScaleHolidayPairs()`, the state with lags scales the pairs of an asset at each of its holidays, with no Cholesky test. The read thus shrinks more covariances.

## Positional arguments

The positional constructors lose the arguments of the removed fields.

| Before | After |
| --- | --- |
| `RegimeAdjustedExpWeightedVariance(decay, min_obs, hac_lags, hac_floor, regime_method, …)` | `RegimeAdjustedExpWeightedVariance(decay, min_obs, hac_lags, regime_method, …)` |
| `RegimeAdjustedExpWeightedCovariance(decay, cor_decay, min_obs, hac_lags, hac_floor, hac_vol_before, cor_vol, …)` | `RegimeAdjustedExpWeightedCovariance(decay, cor_decay, min_obs, hac_lags, hac_vol, cor_vol, …)` |

The bias tables no longer read lags, so three functions that a centring or a level recursion of your own extends lose the argument `hac_lags`. The factor of the lagged products takes the decay of the damping, `damp`, and the vector `k` of the Bartlett weights in place of a function of the lag:

| Before | After |
| --- | --- |
| `regime_bias_table(method, decay, K, hac_lags, centring, debias)` | `regime_bias_table(method, decay, K, centring, debias)` |
| `mahalanobis_level_bias(method, decay, Ks, n, hac_lags, centring, debias)` | `mahalanobis_level_bias(method, decay, Ks, n, centring, debias)` |
| `mahalanobis_recursion_ratio(recursion, method, decay, Ks, n, hac_lags, start, Ksat)` | `mahalanobis_recursion_ratio(recursion, method, decay, Ks, n, start, Ksat)` |
| `centring_lag_factor(centring, decay, n, dvalid, records, w, diagonal)` | `centring_lag_factor(centring, decay, damp, n, dvalid, records, k, diagonal)` |

## Saved states

The partial-fit state of the two estimators holds the lagged deviations in a `HacState`, in the field `hac`, in place of the field `ret_buffer`. A state that an earlier release saved does not load. Fit the estimator again.
