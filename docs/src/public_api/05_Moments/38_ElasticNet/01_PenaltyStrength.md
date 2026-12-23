```@meta
Description = "Penalty strength, public API of PortfolioOptimisers.jl: AbstractPenaltyStrength, penalty_strength, penalty_strength_gradient, MiddleOfPath, FixedStrength, …"
```

# Penalty strength

The strength of the penalty of an [`ElasticNet`](@ref) comes from a rule: [`MiddleOfPath`](@ref) reads it off the data at the middle of the regularisation path, and [`FixedStrength`](@ref) takes it from you. A new rule subtypes `AbstractPenaltyStrength` and adds a method of `penalty_strength`. [`StrengthDivergence`](@ref) adds the term of a strength that reads the data to the effective degrees of freedom of the fit.

## Strength rules

```@docs
PortfolioOptimisers.AbstractPenaltyStrength
PortfolioOptimisers.penalty_strength
PortfolioOptimisers.penalty_strength_gradient
MiddleOfPath
FixedStrength
```

## Strength divergence

```@docs
PortfolioOptimisers.AbstractStrengthDivergence
StrengthDivergence
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
