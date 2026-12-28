```@meta
Description = "A weight finaliser and an online rule under an entropic, a Tsallis or a log-barrier geometry read an absent lower bound as zero."
```

# [An absent lower bound under an entropic geometry](@id migration-next-absent-lower-bound)

A geometry whose potential is undefined below zero now reads an absent lower bound as zero. These geometries are [`EntropicProjection`](@ref), [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref). They give no negative weight, so the zero removes no answer. An absent bound is a lower bound of `nothing` or `-Inf`.

**Weights that move.** An optimiser resolves `lb = nothing`, or `wb = nothing`, to one `-Inf` for each asset. [`EntropicWeightFinaliser`](@ref) read that as a negative bound, and gave the Euclidean projection. It now gives the entropic projection, which keeps the ratios of the free weights, as its docstring states. With the weights `[0.9, 0.09, 0.01]` and an upper bound of `0.5`:

| Lower bound | Before | Now |
| --- | --- | --- |
| `nothing` in an optimiser | `[0.5, 0.29, 0.21]` | `[0.5, 0.45, 0.05]` |
| `0` | `[0.5, 0.45, 0.05]` | `[0.5, 0.45, 0.05]` |

To keep the old weights, use [`EuclideanWeightFinaliser`](@ref).

**Calls that no longer fail.** A [`JuMPWeightFinaliser`](@ref) and an [`OnlinePortfolioSelection`](@ref) with one of these geometries raised a `DomainError` under an absent lower bound. They now give the answer of a lower bound of zero.

**Calls that still fail.** A negative lower bound that you state raises the `DomainError`. An asset with an absent lower bound and a negative upper bound raises it too. An [`OnlinePortfolioSelection`](@ref) with bounds that are values now raises it at its construction, and not at the first step.
