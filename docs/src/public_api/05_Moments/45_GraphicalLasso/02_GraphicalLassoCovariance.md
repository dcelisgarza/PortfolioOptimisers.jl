```@meta
Description = "Graphical lasso covariance, public API of PortfolioOptimisers.jl: GraphicalLassoCovariance, graphical_lasso, GraphicalLassoResult, cov, var, partial_fit!, …"
```

# Graphical lasso covariance

[`GraphicalLassoCovariance`](@ref) estimates a covariance matrix whose inverse is sparse. A zero in the inverse states that two assets have no partial correlation given all the others. A covariance estimator of your choice computes the matrix to start from. The variances stay as that estimator gives them under an [`OffDiagonalPenalty`](@ref), and they rise with the strength under a [`FullMatrixPenalty`](@ref).

The strength of the penalty comes from a rule: [`MiddleOfPath`](@ref) reads it off the matrix, [`FixedStrength`](@ref) takes it from you, and [`CrossValidatedStrength`](@ref) picks it by a cross validation. [`CorrelationScaler`](@ref) makes the penalty read correlations. A new scale subtypes `AbstractPenaltyScaler` and adds a method of `penalty_scale`.

## Estimator

```@docs
GraphicalLassoCovariance
graphical_lasso
PortfolioOptimisers.GraphicalLassoResult
cov(ce::GraphicalLassoCovariance, X::MatNum; dims::Int = 1, kwargs...)
var(ce::GraphicalLassoCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
PortfolioOptimisers.partial_fit!(ce::PortfolioOptimisers.GraphicalLassoCovariance_NoCache, X::MatNum; dims::Int = 1, kwargs...)
```

## Penalised entries

```@docs
PortfolioOptimisers.AbstractMatrixPenalty
OffDiagonalPenalty
FullMatrixPenalty
PortfolioOptimisers.diagonal_penalty
```

## Constant assets

```@docs
PortfolioOptimisers.AbstractConstantAssetRule
PenalisedConstantAsset
UnpenalisedConstantAsset
PortfolioOptimisers.constant_asset_variance
```

## Penalty scales

```@docs
PortfolioOptimisers.AbstractPenaltyScaler
CorrelationScaler
PortfolioOptimisers.penalty_scale
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
