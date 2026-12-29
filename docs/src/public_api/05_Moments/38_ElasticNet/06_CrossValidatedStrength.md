```@meta
Description = "Cross-validated strength, public API of PortfolioOptimisers.jl: CrossValidatedStrength, AbstractStrengthGrid, EstimatorStrengthGrid, StrengthGrid, …"
```

# Cross-validated strength

[`CrossValidatedStrength`](@ref) sets the strength of a penalty by a cross validation. A [`StrengthGrid`](@ref) states the strengths to try, or [`EstimatorStrengthGrid`](@ref) takes the grid of the estimator, and a selection rule picks one from their mean losses: [`LowestError`](@ref), or [`StandardErrorRule`](@ref), which prefers a stronger penalty when the folds do not separate the two. A new selection rule subtypes `AbstractStrengthSelection` and adds a method of `select_strength`. [`GraphicalLassoCovariance`](@ref) takes the rule.

## Strength rule

```@docs
CrossValidatedStrength
PortfolioOptimisers.AbstractStrengthGrid
EstimatorStrengthGrid
StrengthGrid
PortfolioOptimisers.strength_grid
PortfolioOptimisers.StrengthCurveResult
PortfolioOptimisers.reads_observations
```

## Selection rules

```@docs
PortfolioOptimisers.AbstractStrengthSelection
LowestError
StandardErrorRule
PortfolioOptimisers.select_strength
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
