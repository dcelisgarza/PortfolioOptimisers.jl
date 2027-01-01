```@meta
Description = "An Online wrapper in a part that an online selection head fits again is refused when the part is built."
```

# [An `Online` wrapper in a part that is fitted again](@id migration-next-online-in-a-refit-part)

**A part that the head fits again refuses an [`Online`](@ref) at any depth when you build it.** This changes three types that an [`OnlinePortfolioSelection`](@ref) head can hold: [`ProgrammeAllocationSet`](@ref), [`RiskLoss`](@ref) and [`FollowTheLeader`](@ref). Each of them fits its prior, its risk measure or its optimiser again on the rows that the head holds, so the part folds no row and the wrapper has no meaning there.

Before, most of these calls raised an error at the first step of the head. But a set whose constraints read no prior ran, and it ignored the wrapper and its `max_history`. The constructor now throws an `ArgumentError` that names the field. Remove the wrapper, and state the window with a windowed estimator:

```julia
#! Before: the wrapper had no effect, or the first step raised an error.
ProgrammeAllocationSet(; slv = slv,
                       pe = HighOrderPriorEstimator(;
                                                    pe = Online(EmpiricalPrior();
                                                                max_history = 60)),
                       cbe = cbe)

#! Now: each fit reads the last 60 rows.
ProgrammeAllocationSet(; slv = slv,
                       pe = HighOrderPriorEstimator(;
                                                    pe = EmpiricalPrior(;
                                                                        ce = WindowedCovariance(;
                                                                                                window = 60),
                                                                        me = WindowedExpectedReturns(;
                                                                                                     window = 60)),
                                                    kte = WindowedCokurtosis(; window = 60),
                                                    ske = WindowedCoskewness(; window = 60)),
                       cbe = cbe)
```
