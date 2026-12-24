```@meta
Description = "Two estimators have one more field for the online step of a prior: mask_record of EmpiricalPrior and rule of PriorExpectedReturns."
```

# [The online step of a prior](@id migration-next-online-step-of-a-prior)

Two estimators have a new field. Every call of their keyword constructors stays as it is, and each default keeps the numbers of the release before.

- **[`EmpiricalPrior`](@ref)** has a field `mask_record` after `x_src`, so its positional constructor takes one more argument, and the type has one more type parameter at the end. `partial_fit!` now takes an [`AssetPanel`](@ref) whose estimation mask differs from its active mask. Before, it raised an `ArgumentError`. [`RecordEstimationMask`](@ref) stores the estimation mask at each step.
- **[`PriorExpectedReturns`](@ref)** has a field `rule` after `pe`. `PriorExpectedReturns(pe)` becomes `PriorExpectedReturns(; pe)`. The default, [`RefitOnRead`](@ref), is the behaviour of the release before. [`FoldOnStep`](@ref) updates the inner prior at each step.
