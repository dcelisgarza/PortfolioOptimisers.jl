```@meta
Description = "Elastic net, public API of PortfolioOptimisers.jl: ElasticNet, Lasso, AbstractElasticNetAlgorithm, ElasticNetProblem, factory, regression_target_weights, …"
```

# Elastic net

[`ElasticNet`](@ref) is a penalised regression target. It fits a least-squares regression with a penalty on the ``L_1`` norm and on the squared ``L_2`` norm of the coefficients, and every estimator that takes a regression target can fit it. [`Lasso`](@ref) is the preset with the ``L_1`` norm alone. The `strength` field sets the strength of the penalty, and the `alg` field sets the algorithm that solves the fit. [`CoordinateDescent`](@ref) serves every elastic net, and [`LeastAngleRegression`](@ref) is exact for a lasso. The fit measures its duality gap, and warns when the algorithm stopped before the optimum.

The fit states its effective degrees of freedom, so [`StepwiseRegression`](@ref) can score it under `:aic`, `:aicc` and `:bic`. [`TargetRegression`](@ref) fits it to each asset on every factor.

## Target

```@docs
ElasticNet
Lasso
PortfolioOptimisers.AbstractElasticNetAlgorithm
PortfolioOptimisers.ElasticNetProblem
factory(tgt::ElasticNet, w::ObsWeights)
factory(tgt::ElasticNet, ic::InterceptColumn)
PortfolioOptimisers.regression_target_weights(tgt::ElasticNet)
PortfolioOptimisers.is_constant_preserving(tgt::ElasticNet)
PortfolioOptimisers.StatsAPI.fit(tgt::ElasticNet, X::MatNum, y::VecNum)
PortfolioOptimisers.StatsAPI.predict(m::PortfolioOptimisers.ElasticNetFit, X::MatNum)
PortfolioOptimisers.residual_count(m::PortfolioOptimisers.ElasticNetFit, ::MatNum)
obs_weights_view(tgt::ElasticNet, i)
PortfolioOptimisers.strength_divergence
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
