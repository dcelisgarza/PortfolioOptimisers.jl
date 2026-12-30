```@meta
Description = "Regime switches, public API of PortfolioOptimisers.jl: ExactDebias, LawDebias, OwnVolatility, VolatilityBeforeUpdate, BiasCorrectedVolatility, …"
```

# Regime switches

## Types

```@docs
ExactDebias
LawDebias
OwnVolatility
VolatilityBeforeUpdate
BiasCorrectedVolatility
RefuseIndefiniteWarmup
ClipIndefiniteBlock
ScoreIndefiniteBlock
```

## Functions

```@docs
debiases
reads_dependence
hac_standardised_row
correlation_variance
indefinite_block
```
