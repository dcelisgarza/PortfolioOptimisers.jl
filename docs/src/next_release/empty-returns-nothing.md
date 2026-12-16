```@meta
Description = "A solve on a precomputed prior holds no returns data as nothing, not as an empty ReturnsResult."
```

# [No returns data is `nothing`](@id migration-next-empty-returns-nothing)

A solve on a precomputed prior holds no returns data. It held a `ReturnsResult()` whose every field is `nothing`, and now it holds `nothing`.

- **The resolved constraint block of a solve on a precomputed prior**, the constraints that the solve resolves against its prior and its rows, holds `rd = nothing`, for example in `res.jr.jor.cbr.rd` of `optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr)))`. Code that read a field of it, as `cbr.rd.X`, read `nothing` there. Test `isnothing(cbr.rd)` instead.
- **`optimise(opt)` of an optimiser whose prior is a result** solves with `nothing` as its returns data. It is the one form of a solve with no returns data.
- **The keyword `rd` of `factor_risk_contribution`, of `plot_factor_risk_contribution` and of the four plots of a factor attribution** defaults to `nothing`, where it defaulted to `ReturnsResult()`. A call that passes either runs.

## [Calls that now raise](@id migration-next-empty-returns-nothing-raises)

- **`optimise(opt, nothing)` and `optimise(opt, ReturnsResult())`** raise an `IsNothingError` that names `optimise(opt)`. Before this release, `optimise(opt, ReturnsResult())` solved when the prior of `opt` was a result, and a `PreviousWeights` held its weights, while `optimise(opt, nothing)` raised a `MethodError`. A finite allocator, such as `DiscreteAllocation`, gets a text that names `FiniteAllocationInput` instead. Drop the second argument: `optimise(opt)` solves on the prior result, or on the state that `partial_fit!` folded, and `optimise(pw)` holds the weights of a `PreviousWeights`. A `ReturnsResult` that holds some of its fields, such as the factor returns alone, still passes.
- **`prior(pe, nothing)`, and `ucs`, `mu_ucs` and `sigma_ucs` of an estimator with `nothing` as the returns data,** raise an `IsNothingError` that says the fit needs returns data. They raised a `MethodError` before.
- **A `Blend` that runs with no returns data**, as the inner optimiser of a meta head or as a fallback of `optimise(opt)` on a prior result, raises an `IsNothingError` that names the returns matrix. It raised a `MethodError` before. `EqualWeighted`, `RandomWeighted`, `BestConstantRebalancedPortfolio` and `OnlinePortfolioSelection` raise an `IsNothingError` there as before, with a text that names the head.

## [The refusal of a distance reader counts its columns](@id migration-next-empty-returns-nothing-refusal)

- **`DistanceReaderRefusalError` holds a third field, `N`**, the number of columns of the matrix that the distance reader read. A fit on a precomputed prior reads the width of the mask that drops the refused assets from it, because such a fit holds no returns data. Code that raises the error itself passes `N` as the third argument: `DistanceReaderRefusalError(msg, idx, size(D, 2))`.
