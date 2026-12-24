```@meta
Description = "The correlation of a pair in an exponentially weighted covariance reads the variances of the observations that both assets share."
```

# [The correlation of a pair of assets with different histories](@id migration-next-shared-row-correlation)

`ExpWeightedCovariance` and `RegimeAdjustedExpWeightedCovariance` divided the cross product of a pair by the variances of all the observations of each asset. The product itself holds the shared observations alone. After a late listing or a holiday, a change of volatility outside the shared observations moved the correlation, although the true one was the same. The correlation of a pair now reads the variances of the shared observations. The variances of the report do not change.

**These numbers move.** Each covariance and correlation of two assets with different histories moves, and so does a regime multiplier that reads them. A sample in which every asset has the same observations keeps every bit. Write `pair_variance = OwnRowVariance()` for the numbers of the release before:

```julia
ExpWeightedCovariance(; decay = 0.98, pair_variance = OwnRowVariance())
```

**These calls change.**

- **The positional constructors** of the two estimators take `pair_variance` after `holiday`. `ExpWeightedCovariance(decay, min_obs, centring, holiday, cache)` becomes `ExpWeightedCovariance(decay, min_obs, centring, holiday, pair_variance, cache)`. The keyword constructors keep every call.
- **The type parameters** of the two estimators gain one, before the parameter of `cache`. A method that names the parameter of `cache` by its position needs one more `<:Any`.
- **`PortfolioOptimisers.holiday_step!`** takes the squares of the shared observations after the state. A holiday rule of your own must change its method. `V` is `nothing` or a `Ref`. A rule that scales a pair of `S` scales the same pair of `V`, or the correlation of the pair moves. The method of the release before has this signature:

  ```julia
  PortfolioOptimisers.holiday_step!(rule::MyRule, S, stepped, decay)
  ```

  It becomes:

  ```julia
  PortfolioOptimisers.holiday_step!(rule::MyRule, S, V, stepped, decay)
  ```

- **A state and an estimator with different rules.** `cov(ce, state)` reads a state by the rule of `ce`. An estimator with `SharedRowVariance()` refuses a state that one with `OwnRowVariance()` made.
- **A state that you saved** with an earlier release does not load, because the state has one more field.

**These names are new.** `SharedRowVariance`, the default, and `OwnRowVariance` are the two rules of the field `pair_variance`. `AbstractPairVarianceRule` is their root. A rule of your own adds a method to `PortfolioOptimisers.shared_row_squares`, which makes the state of the rule, and one to `PortfolioOptimisers.shared_row_variance`, which reads it.
