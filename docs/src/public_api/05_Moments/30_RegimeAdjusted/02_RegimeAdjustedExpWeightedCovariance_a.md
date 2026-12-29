```@meta
Description = "Regime adjusted exp weighted covariance (a), public API of PortfolioOptimisers.jl: AbstractRegimeAdjustedTarget, MahalanobisTarget, DiagonalTarget, …"
```

# Regime adjusted exp weighted covariance (a)

## Types

```@docs
AbstractRegimeAdjustedTarget
MahalanobisTarget
DiagonalTarget
PortfolioTarget
RegimeAdjustedExpWeightedCovariance
```

## Functions

```@docs
min_active_assets
regime_statistic
regime_kappa
regime_denom
get_regime_state(::RootMeanSquaredAdjusted, ::AbstractRegimeAdjustedTarget, stats::VecNum, n::Integer, ::Any)
get_regime_state(method::FirstMomentRegimeAdjusted, target::AbstractRegimeAdjustedTarget, stats::VecNum, n::Integer, ::Any)
get_regime_state(method::LogRegimeAdjusted, target::AbstractRegimeAdjustedTarget, stats::VecNum, n::Integer, min_val::Number)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
