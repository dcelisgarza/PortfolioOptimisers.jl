```@meta
Description = "A mask keyword of nothing beside a panel states no mask, so each estimator reads the mask of the panel."
```

# [A mask keyword of `nothing` keeps the mask of the panel](@id migration-next-panel-mask-keywords)

The keywords `amsk = nothing` and `emsk = nothing` now state no mask in each moment estimator. The estimator then reads the mask of the [`AssetPanel`](@ref) of the call.

**Numbers that move with no error.** A mask-aware estimator read `amsk = nothing` as a request for no mask, and it ignored the mask of the panel. A plain estimator read the mask of the panel. The mask-aware estimators are the exponentially weighted ones, the regime-adjusted ones and each estimator with a [`CoveragePolicy`](@ref).

```julia
cov(ExpWeightedCovariance(), X, pnl; amsk = nothing)
cov(Covariance(), X, pnl; amsk = nothing)
```

Both calls now read `pnl.amsk`. Before, only the second one did.

A call that states no mask keyword, or states a matrix, gives the same numbers as before. To fit with no mask, pass no panel:

```julia
cov(ExpWeightedCovariance(), X)
```
