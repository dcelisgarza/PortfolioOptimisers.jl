```@meta
Description = "Online (b), public API of PortfolioOptimisers.jl: Online, partial_fit!, AbstractWindowRule, RollingWindow, SeedWindow, AbstractChoiceRule, BatchChoice, …"
```

# Online (b)

[`Online`](@ref) wraps an estimator that has no exact incremental fit, and gives it a buffer of the observations it has seen.

```@docs
Online
PortfolioOptimisers.partial_fit!(est::Union{PortfolioOptimisers.AbstractEstimator, StatsBase.CovarianceEstimator}, X::PortfolioOptimisers.VecNum_MatNum; dims::Int = 1)
```

A window rule says which observations the window of a windowed moment estimator keeps on the online step. A choice rule says how a choice that a fit makes over its whole sample behaves on the online step. A prior that holds another prior keeps both rules of the inner one, or refuses the rule by name.

```@docs
PortfolioOptimisers.AbstractWindowRule
RollingWindow
SeedWindow
PortfolioOptimisers.AbstractChoiceRule
BatchChoice
PinnedChoice
```

An asset with constant returns, such as cash, has no factors to choose. A rule in the `constant` field of [`PinnedChoice`](@ref) says which factor set the online step pins for it.

```@docs
PortfolioOptimisers.AbstractConstantChoiceRule
PendingConstantChoice
EmptyConstantChoice
PortfolioOptimisers.constant_factor_set
```

A family that folds states it through `supports_partial_fit`, and an outer estimator asks each of its members before it folds them.

```@docs
PortfolioOptimisers.supports_partial_fit
```

The page also has the supertypes of the allocation sets. An allocation set is the set of allowed weights that an online portfolio selection rule projects its step onto.

```@docs
PortfolioOptimisers.AbstractAllocationSet
PortfolioOptimisers.AbstractProgrammeAllocationSet
```

A [`TimeDependent`](@ref) schedule gives a field of an optimiser, or of an estimator that an optimiser holds, one value for each fold of a backtest. The fold loops read it, and the estimators of the moments take it in their fields, so the page holds the type and the values that it takes.

```@docs
TimeDependent
NoDefault
PreviousWeightsFunction
PortfolioOptimisers.TimeDependentCallable
```
