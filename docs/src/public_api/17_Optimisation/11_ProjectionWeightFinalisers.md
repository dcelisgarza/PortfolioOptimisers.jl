```@meta
Description = "Projection weight finalisers, public API of PortfolioOptimisers.jl: EuclideanWeightFinaliser, EntropicWeightFinaliser, ThresholdWeightFinaliser, …"
```

# Projection weight finalisers

The two weight finalisers below move weights into their bounds by an exact projection, and keep the sum of the weights. Each projection is a clip of the weights at one scalar. A binary search over the kinks of that scalar finds it exactly, so no solver is necessary. The Euclidean projection moves every free weight by the same amount, and it works with any budget and with bounds on long and short weights. The entropic projection scales every free weight by the same factor, so it keeps their ratios, and it is defined for long-only weights. The default [`IterativeWeightFinaliser`](@ref) falls back to the Euclidean projection when its loop cannot reach the bounds.

```@docs
EuclideanWeightFinaliser
EntropicWeightFinaliser
```

The threshold finaliser below removes each held weight under a least absolute weight, holds the bounds, and moves the mass inside each side by a rule of [`AbstractWeightRedistributionAlgorithm`](@ref). It needs no solver. When only the caps bind on a side, the result of [`ProportionalRedistribution`](@ref) with `rtol = 0` is the entropic projection of that side. Each optimiser with a `wf` field resolves its thresholds against the universe of the fit with [`weight_finaliser_constraints`](@ref).

```@docs
ThresholdWeightFinaliser
weight_finaliser_constraints
```

A side of the threshold finaliser can need more mass than it frees, to lift its weights to their floors and their thresholds. When its rule is `nothing` on a side and no rule can fund that deficit, the field `d_src` picks its source. [`NoDeficitSource`](@ref), the default, fails, and the fallback chain runs. [`CashDeficitSource`](@ref) takes the deficit from cash, so the weights can sum above the budget. A source of your own implements [`deficit_from_cash`](@ref).

```@docs
AbstractDeficitSource
NoDeficitSource
CashDeficitSource
deficit_from_cash
```

A side whose last held weight is under its threshold moves it to the nearer of zero and that threshold. The field `retry` states when the finaliser tries the other choice, and which run it keeps. [`FailureRetry`](@ref), the default, tries it after a failure alone. [`BudgetRetry`](@ref) also tries it after a run that moves a mass to cash, and keeps a run that keeps the budget. [`LeastCashRetry`](@ref) keeps the run of the least mass in cash. `retry = nothing` tries no other choice. A rule of your own implements [`retry_cost`](@ref).

```@docs
AbstractRetryRule
FailureRetry
BudgetRetry
LeastCashRetry
retry_cost
```
