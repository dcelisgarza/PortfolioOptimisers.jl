```@meta
Description = "An opinion pool whose data_pe drops observations cuts the factor returns, the panel and the keywords to the observations that it keeps."
```

# [An opinion pool reads one set of observations](@id migration-next-opinion-pool-rows)

The `data_pe` of an [`OpinionPoolingPrior`](@ref) can keep fewer observations than the returns hold. A limit of `max_scenarios` does so, and a [`CrossSectionalFactorPrior`](@ref) does so too. The opinions and `pe` now read the factor returns, the [`AssetPanel`](@ref) and the keywords on the same observations. Before, they read the shorter returns with the whole factor returns, panel and keywords.

```julia
pool = OpinionPoolingPrior(; pes = [EntropyPoolingPrior(; pe = FactorPrior())],
                           data_pe = EmpiricalPrior(; max_scenarios = 40))
prior(pool, X, F)
```

**Calls that failed now give an answer.** With 60 rows in `X` and `F`, the call above raised a `DimensionMismatch`. So did an opinion or a `pe` that reads a mask or the implied volatilities.

**Numbers that move with no error.** A plain moment estimator read the coverage of the panel over all the observations. It gave `NaN` for an asset that is inactive only before the observations that `data_pe` keeps. That asset now has an answer.

A pool with no `data_pe`, or with one that keeps every observation, gives the same numbers as before.
