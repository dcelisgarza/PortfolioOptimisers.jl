```@meta
Description = "A seed window in a part of an online selection head that the head fits again at each step raises an ArgumentError. Write RollingWindow() for the same numbers."
```

# [A seed window in an online selection head](@id migration-next-seed-window-in-an-online-selection-head)

An [`OnlinePortfolioSelection`](@ref) fits some of its estimators again over its rows at each step. A [`SeedWindow`](@ref) keeps the window of the first fit, and a new fit has no first fit to remember. Before, such a window rolled with each row, as a [`RollingWindow`](@ref) does, with no message. Now, the constructor raises an `ArgumentError` that names the field.

```julia
mean_of(rule) = WindowedExpectedReturns(; me = ExpWeightedExpectedReturns(), window = 60,
                                        rule = rule)

# Before: the window rolled. Now: an `ArgumentError` that names `me.pe.me.rule`.
ForecastReversion(; me = PriorExpectedReturns(; pe = EmpiricalPrior(; me = mean_of(SeedWindow()))))

# The same numbers as before.
ForecastReversion(; me = PriorExpectedReturns(; pe = EmpiricalPrior(; me = mean_of(RollingWindow()))))
```

Write `RollingWindow()`, or leave out `rule`, for the numbers of the release before. The check applies to these estimators, at any depth:

- the forecaster of [`ForecastReversion`](@ref), [`ForecastTracking`](@ref), [`KernelTrendTracking`](@ref), [`TransactionCostOptimisation`](@ref), [`ShortTermSparsePortfolio`](@ref) or [`ForecastGradient`](@ref), when it does not fold;
- the measures and the prior of a [`RiskLoss`](@ref);
- the prior, the constraints, the risk ceilings and the return floor of a [`ProgrammeAllocationSet`](@ref);
- the optimiser of a [`FollowTheLeader`](@ref), and each member of its fallback chain.

The check also refuses a window in a Descriptor or in the regression `cre` of a [`CrossSectionalFactorPrior`](@ref) in one of these estimators, as [`Online`](@ref) does. That window belongs to one observation, and `RollingWindow()` gives the same numbers there too.

A forecaster that folds, such as `mean_of(SeedWindow())` itself, keeps the window of its first fit, and its numbers do not move.

A [`TimeDependent`](@ref) schedule in one of these estimators is checked too. The constructor checks each value that the schedule states, and the fold checks the value of a function. [`Online`](@ref) now also finds a seed window in a schedule that is a constant function, such as `TimeDependent(Returns(pe))`.
