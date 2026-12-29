```@meta
Description = "Factor risk contribution, public API of PortfolioOptimisers.jl: AbstractOffFactorAlgorithm, FreeOffFactor, HedgedOffFactor, set_off_factor_constraints!, …"
```

# Factor risk contribution

```@docs
AbstractOffFactorAlgorithm
FreeOffFactor
HedgedOffFactor
set_off_factor_constraints!
FactorRiskContributionResult
FactorRiskContribution
factory(res::FactorRiskContributionResult, fb::Option{<:OptE_Opt_FbChain})
port_opt_view(frc::FactorRiskContribution, i, X::MatNum, args...)
optimise_once(frc::FactorRiskContribution, rd::Option{<:ReturnsResult} = nothing)
needs_previous_weights(opt::FactorRiskContribution)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
