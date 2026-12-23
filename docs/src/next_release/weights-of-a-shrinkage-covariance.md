```@meta
Description = "The estimators of CovarianceEstimation.jl take observation weights of every kind, and a Covariance gives them its weights."
```

# [Weights of a shrinkage covariance](@id migration-next-weights-of-a-shrinkage-covariance)

This change is for you when you use an estimator of CovarianceEstimation.jl, or a bare `StatsBase.SimpleCovariance`, with observation weights.

**Weights of every kind work.** `GeneralCovariance(; ce = LinearShrinkage(...), w = eweights(...))` raised an error, because the package takes `FrequencyWeights` alone. Now `LinearShrinkage`, `AnalyticalNonlinearShrinkage` and `WoodburyEstimator` read the weights as the number of equally weighted observations that they are worth, `sum(w)^2 / sum(abs2, w)`. `FrequencyWeights` still state their own count.

**A [`Covariance`](@ref) or a [`WindowedCovariance`](@ref) gives its weights to such an estimator.** Before, `Covariance(; ce = LinearShrinkage(...), w = w)` used `w` for the centre and not for the deviations, with no message. Now both use `w`, so the matrix moves. A prior that passes weights to a `Covariance`, such as [`EntropyPoolingPrior`](@ref), moves too. To keep the deviations without weights, put the weights on the centre alone:

```julia
Covariance(; me = SimpleExpectedReturns(; w = w), ce = LinearShrinkage(DiagonalCommonVariance(), :lw))
```

**Three calls now raise an error.** Each one ignored the weights of the deviations before.

| `ce` of a `Covariance` or a `WindowedCovariance` with weights | What to write |
| --- | --- |
| `BiweightMidcovariance`, which has no weighted form | [`TylerCovariance`](@ref) in place of the `Covariance`, or no weights |
| `WoodburyEstimator` without `σ²`, when the weights are worth fewer than `rank + 1` observations | A longer window, a smaller `rank`, or a value of `σ²` |
| An estimator of your own with no method `cov(ce, X, w)` | Add the method, or drop the weights |

`AnalyticalNonlinearShrinkage` needs at least 12 observations, and it now reads the number that the weights are worth.
