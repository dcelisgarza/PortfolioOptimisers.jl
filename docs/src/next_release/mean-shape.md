```@meta
Description = "Each mean of an expected returns estimator is a matrix with one row or one column. Take vec where your code reads a vector."
```

# [A mean is a row or a column](@id migration-next-mean-shape)

`mean(me, X; dims)` now returns the shape of `Statistics.mean(X; dims)` for each expected returns estimator of the library: `1 × N` at `dims = 1`, and `N × 1` at `dims = 2`. `mean(me)`, which reads a folded estimator with no data, returns the `1 × N` row of `mean(me, X)`.

Before, these calls returned a vector of length `N`:

- `mean(EquilibriumExpectedReturns(), X; dims)`
- `mean(ExpWeightedExpectedReturns(), X; dims)`, with and without a `pnl` argument
- `mean(VarianceExpectedReturns(; ce), X; dims)` and `mean(StandardDeviationExpectedReturns(; ce), X; dims)`, when `ce` is an [`ExpWeightedVariance`](@ref) or a [`RegimeAdjustedExpWeightedVariance`](@ref)
- `mean(ExcessExpectedReturns(; me), X; dims)` and `mean(WindowedExpectedReturns(; me), X; dims)` around one of these estimators
- `mean(me)` and `mean(me, state)` of a folded [`ExpWeightedExpectedReturns`](@ref) or [`SimpleExpectedReturns`](@ref)

**These calls change.** Code that reads the mean as a vector takes `vec` of it:

```julia
me = EquilibriumExpectedReturns()
mu = vec(mean(me, X))
```

Before, `mean(me, X)` alone gave the vector.

**An expression of your own can give another shape with no error.** `mean(me, X) .+ v`, with a vector `v` of length `N`, was a vector and is now an `N × N` matrix. `X .- mean(me, X)` threw, or gave a wrong matrix with as many observations as assets, and now subtracts the mean of each asset. An index such as `mean(me, X)[3]` gives the same number as before.

No number moves. The priors, the moment estimators, the uncertainty sets and the portfolio rules read the mean of each asset as before. An expected returns estimator of your own that returns a vector still works in them.
