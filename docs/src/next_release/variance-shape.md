```@meta
Description = "Each variance and standard deviation of an estimator is a matrix with one row or one column. Take vec where your code reads a vector."
```

# [A variance is a row or a column](@id migration-next-variance-shape)

`var(ve, X; dims)` and `std(ve, X; dims)` now return the shape of `Statistics.var(X; dims)` for each variance estimator and each covariance estimator of the library: `1 × N` at `dims = 1`, and `N × 1` at `dims = 2`. `var(ve)` and `std(ve)`, which read a folded estimator with no data, return the `1 × N` row of `var(ve, X)`.

Before, these calls returned a vector of length `N`:

- `var(ve, X; dims)` and `std(ve, X; dims)`, with and without a `pnl` argument, when `ve` is an [`ExpWeightedVariance`](@ref), a [`RegimeAdjustedExpWeightedVariance`](@ref), or a [`WindowedVariance`](@ref) around one of them
- `var(ve)`, `std(ve)`, `var(ve, state)` and `std(ve, state)` of a folded [`SimpleVariance`](@ref), `ExpWeightedVariance` or `RegimeAdjustedExpWeightedVariance`, and `var(ve)` and `std(ve)` of a folded `WindowedVariance` with a [`SeedWindow`](@ref)
- `var(ve)` and `std(ve)` of a `WindowedVariance` with a [`RollingWindow`](@ref) in an [`Online`](@ref) wrapper, around an `ExpWeightedVariance` or a `RegimeAdjustedExpWeightedVariance`
- `var(ce)` and `std(ce)` of a folded covariance estimator, such as [`Covariance`](@ref), and of one in an `Online` wrapper
- `warmup_variance(ve)` of each estimator whose `var(ve)` changes, which includes a folded covariance estimator and a folded `WindowedVariance` with a `SeedWindow`

**These calls change.** Code that reads the variance as a vector takes `vec` of it:

```julia
ve = ExpWeightedVariance()
s2 = vec(var(ve, X))
```

Before, `var(ve, X)` alone gave the vector.

**An expression of your own can give another shape with no error.** `var(ve, X) .* w`, with a vector `w` of length `N`, was a vector and is now an `N × N` matrix. `X ./ std(ve, X)` threw, or gave a wrong matrix with as many observations as assets, and now divides each asset by its own deviation. An index such as `var(ve, X)[3]` gives the same number as before.

**A call that threw now works.** An [`ImpliedVolatilityRegression`](@ref) takes an `ExpWeightedVariance` or a `RegimeAdjustedExpWeightedVariance` in `ve`, when its `min_obs` is not more than the window `ws`. Before, `cov(ImpliedVolatility(; ppy, alg = ImpliedVolatilityRegression(; ve)), X; iv)` raised a `DimensionMismatch`.

No number moves. The priors, the covariance estimators, the regressions and the variance series read the variance of each asset as before. A variance estimator of your own that returns a vector still works in them.
