```@meta
Description = "Two estimators have one more field for the online step of a prior: mask_record of EmpiricalPrior and rule of PriorExpectedReturns."
```

# [The online step of a prior](@id migration-next-online-step-of-a-prior)

Two estimators have a new field. This breaks their positional constructors, as below. Every call of their keyword constructors stays as it is, and each default keeps the numbers of the release before. Two results can move, and one case raises a new error, as the paragraphs below state.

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
