```@meta
Description = "BrownianDistanceVariance reads the observation weights of the prior, and its default formulation raises under weights that differ."
```

# [Observation weights in `BrownianDistanceVariance`](@id migration-next-brownian-distance-weights)

This change is for you when you use [`BrownianDistanceVariance`](@ref) with a prior that holds observation weights, put two of these measures in one model, or read its entries of the model.

**The measure reads the observation weights.** It has the new field `w`, and a prior with weights fills it, as on the other risk measures. Before, the measure ignored them. The risk and the optimal weights thus move under a prior whose weights are not all equal, such as an [`EntropyPoolingPrior`](@ref). With no weights, or with weights that are all equal, no number moves.

**The default formulation raises an `ArgumentError` under weights that differ.** A sorting network has no exact form of the weighted risk. Name another formulation in `alg2`:

```julia
BrownianDistanceVariance(; alg2 = ExactOrderedWeightsArray())
```

[`InequalityBrownianDistanceVariance`](@ref), [`NormOneConeBrownianDistanceVariance`](@ref) and [`ExactOrderedWeightsArray`](@ref) are all exact, and the last one solves fastest on many assets. Each one holds a variable for each pair of observations of positive weight, so the model of a long sample is larger: 499 500 variables at 1000 observations. [`expected_risk`](@ref) and the hierarchical optimisers need no change. To keep the unweighted risk of the last release, give the measure equal weights, `w = uweights(T)`.

**Two measures in one model both count.** Before, the second one logged a warning, and its bound and its scale had no effect. Each measure now builds rows of its own, also with no weights, so a second one adds its variables to the model. With the default formulation that is about 54 000 variables at 1000 observations, so state the same measure one time in a model.

**These names change.**

| Before | Now |
| --- | --- |
| `BrownianDistanceVariance(settings, alg1, alg2)` | `BrownianDistanceVariance(settings, w, alg1, alg2)`. The keyword constructor needs no change. |
| `model[:bdvariance_risk]`, `model[:Dt]` and each other entry of the measure | `model[:bdvariance_risk_1]`, `model[:Dt_1]`, with the index of the measure in the vector of risk measures |
| `model[:bdvariance_risk_ub]` | `model[:bdvariance_risk_1_ub]` |

**These internal functions change.** Each `PortfolioOptimisers.set_brownian_distance_*!` function takes the index of the measure after the model. `set_brownian_distance_mean!` and `set_brownian_distance_pairs!` take the observation weights in place of the number of observations. `set_brownian_distance_bounds_expr!` is gone. `set_unindexed_risk_bounds_and_expression!` takes no `bound_expr` and no `ub`, and `set_tracked_risk_bound!` takes no `bound_expr`.
