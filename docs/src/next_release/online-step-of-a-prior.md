```@meta
Description = "Two estimators have one more field for the online step of a prior: mask_record of EmpiricalPrior and rule of PriorExpectedReturns."
```

# [The online step of a prior](@id migration-next-online-step-of-a-prior)

Two estimators have a new field. This breaks their positional constructors, as below. Every call of their keyword constructors stays as it is, and each default keeps the numbers of the release before. Five results can move, and three cases raise a new error, as the paragraphs below state.

Before, `PriorExpectedReturns` took 1 positional argument and `EmpiricalPrior` took 7:

```julia
PriorExpectedReturns(pe)
EmpiricalPrior(ce, me, horizon, fill_limit, max_scenarios, cache, x_src)
```

Now, write the keyword constructor of `PriorExpectedReturns`, and give `EmpiricalPrior` 8 arguments:

```julia
PriorExpectedReturns(; pe = pe)
EmpiricalPrior(ce, me, horizon, fill_limit, max_scenarios, cache, x_src, nothing)
```

- **[`EmpiricalPrior`](@ref)** has a field `mask_record` after `x_src`, so its positional constructor takes one more argument, and the type has one more type parameter at the end. `partial_fit!` now takes an [`AssetPanel`](@ref) whose estimation mask differs from its active mask. Before, it raised an `ArgumentError`. [`RecordEstimationMask`](@ref) stores the estimation mask at each step.
- **[`PriorExpectedReturns`](@ref)** has a field `rule` after `pe`. The default, [`RefitOnRead`](@ref), is the behaviour of the release before. [`FoldOnStep`](@ref) updates the inner prior at each step.

**A head with no prior records the estimation mask.** The online step of [`EqualWeighted`](@ref), [`RandomWeighted`](@ref), [`BestConstantRebalancedPortfolio`](@ref) or a [`Blend`](@ref) can hold a fallback whose prior reads the estimation mask. So can a step of a [`Pipeline`](@ref) that such a head ends. Before, the call with no data gave that prior the active mask in place of the estimation mask, with no message. It now gives the weights of the batch call, so the weights can move when the two masks differ. No setting gives the old weights back.

**A choice of the first fit stays.** A [`CrossSectionalFactorPrior`](@ref) under [`PinnedChoice`](@ref) now keeps the dropped members of its first fit when another prior holds it and fits it again. Examples are `Online(EntropyPoolingPrior(; pe))` and an [`EmpiricalPrior`](@ref) whose expected returns read it. Before, each call with no data chose again, as [`BatchChoice`](@ref) does. Write `choice = BatchChoice()` for the numbers of the release before.

**A seed window that the step cannot keep raises an error.** A prior that folds its observations fits some members again at each call with no data. A [`SeedWindow`](@ref) in such a member read the last rows, as [`RollingWindow`](@ref) does, with no message. The first step now raises an `ArgumentError` that names the field. Write `RollingWindow()` for the numbers of the release before. For a prior in the expected returns, `rule = FoldOnStep()` keeps the window of the first fit.

The same rule holds for a window that an algorithm of a member holds, such as the variance estimator of an [`ImpliedVolatilityRegression`](@ref), which [`Online`](@ref) refuses too. A co-moment beside a prior under `Online(pe; max_history = n)` is such a member too, because the step does not fold it. So is the regression target of a [`TargetReturnForecast`](@ref) in a [`CrossSectionalFactorPrior`](@ref), such as an [`ElasticNet`](@ref) whose variance estimator holds the window. The first step still takes a window in a Descriptor, and `Online` still takes one in the forecaster that an [`OnlinePortfolioSelection`](@ref) folds.

**A step with no observation keeps a seed window.** The first step can hold no observation that a member reads, because each of its observations has a gap in a shared series, such as the benchmark of an [`ExcessSource`](@ref). Before, such a step spent the window of each [`SeedWindow`](@ref), and the next step read all its rows. The window now cuts the first step that holds an observation, so the estimate can move. No setting gives the old numbers back.

**A co-moment with a state raises beside an empty buffer.** [`Online`](@ref) seeds the buffer of a prior before its first step. A [`HighOrderPriorEstimator`](@ref) over such a buffer took a co-moment that already held a state, and folded the new rows onto the rows of that state, with no message. The first step now raises an `ArgumentError`, as it does beside a prior with no buffer. Give the co-moment with its `cache` at `nothing`.

**A high order prior with no data reads the rows as its batch fit does.** This applies to the online step of a [`HighOrderPriorEstimator`](@ref) whose low order prior reads the active mask, such as one with an exponentially weighted mean and covariance, and whose co-moments fold at each step and have no [`CoveragePolicy`](@ref). Over rows in which each asset has a missing return, the call with no data gave finite low order moments and `NaN` co-moments. It now raises an `IsEmptyError`, as the batch fit does. A second case moves too. When the co-moments price no asset and the call does not refuse the rows, it now gives the `NaN` estimate of the batch fit with a warning, so `mu` and `sigma` are `NaN` too. No setting gives the old numbers back.

**The co-moments of a capped prior read its window.** This applies to `HighOrderPriorEstimator(; pe = Online(pe; max_history = n))`. The mean, the covariance and the scenarios read the last `n` observations. A co-moment that folds, such as the default [`Coskewness`](@ref) and [`Cokurtosis`](@ref), read every observation since the first step. It now reads the last `n` too, so `sk`, `V` and `kt` move, and each equals the batch fit of the window. Each call with no data then fits both co-moments over the window. A prior with no `max_history` keeps its numbers. No setting gives the old numbers back.
