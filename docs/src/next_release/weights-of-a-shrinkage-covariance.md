```@meta
Description = "The estimators of CovarianceEstimation.jl take observation weights of every kind, and a Covariance gives them its weights."
```

# [Weights of a shrinkage covariance](@id migration-next-weights-of-a-shrinkage-covariance)

This change is for you when you use an estimator of CovarianceEstimation.jl, or a bare `StatsBase.SimpleCovariance`, with observation weights.

**Weights of every kind work.** `GeneralCovariance(; ce = LinearShrinkage(...), w = eweights(...))` raised an error, because the package takes `FrequencyWeights` alone. Now `LinearShrinkage`, `AnalyticalNonlinearShrinkage` and `WoodburyEstimator` read the weights as the number of equally weighted observations that they are worth, `sum(w)^2 / sum(abs2, w)`. `FrequencyWeights` still state their own count.

**Each slot gives its weights to such an estimator.** Before, `Covariance(; ce = LinearShrinkage(...), w = w)` used `w` for the centre and not for the deviations, with no message. Now both use `w`, so the matrix moves. The same holds for a [`WindowedCovariance`](@ref), and for a bare estimator in any slot that gets weights from a prior, such as the `ce` of a [`PortfolioOptimisersCovariance`](@ref) or of an [`EmpiricalPrior`](@ref) under an [`EntropyPoolingPrior`](@ref). [`factory`](@ref) with weights now returns the estimator in a [`GeneralCovariance`](@ref) that holds them. To keep the deviations of a `Covariance` without weights, put the weights on the centre alone:

```julia
Covariance(; me = SimpleExpectedReturns(; w = w), ce = LinearShrinkage(DiagonalCommonVariance(), :lw))
```

**Four calls with weights now raise an error.** Each one ignored the weights of the deviations before.

| Estimator in a slot that gets weights | What to write |
| --- | --- |
| `BiweightMidcovariance`, which has no weighted form | [`TylerCovariance`](@ref) in place of the `Covariance`, or no weights |
| `WoodburyEstimator` without `σ²`, when the weights are worth fewer than `rank + 1` observations | A longer window, a smaller `rank`, or a value of `σ²` |
| `AnalyticalNonlinearShrinkage`, when the weights are worth fewer than 12 observations, or fewer than `12 + ddof` with at least 12 assets and a fitted centre | A longer window, or weights that are closer to equal |
| An estimator of your own with no method `cov(ce, X, w)` | Add the method, or drop the weights |

**A sample that is too small raises a [`SingularFitError`](@ref), also with no weights.** A prior then gives its `NaN` estimate with a warning, and a covariance forecast evaluation leaves the step without a score.

| Estimator | Smallest sample | Before |
| --- | --- | --- |
| `WoodburyEstimator` without `σ²` | `rank + 2` rows of positive weight, or `rank + 1` with a given `mean` | A common variance of zero, or one that is negative or not finite |
| `AnalyticalNonlinearShrinkage` | 12 observations, or `12 + ddof` with at least 12 assets and a fitted centre, so 13 by default | An `ArgumentError` or a `DomainError`, which stopped the prior and the evaluation |
