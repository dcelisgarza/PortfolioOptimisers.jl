```@meta
Description = "Empirical Prior, public API of PortfolioOptimisers.jl: EmpiricalPrior, AbstractMaskRecord, RecordEstimationMask, AbstractHorizonLift, CompoundedHorizonLift, …"
```

# Empirical Prior

```@docs
EmpiricalPrior
PortfolioOptimisers.AbstractMaskRecord
RecordEstimationMask
PortfolioOptimisers.AbstractHorizonLift
CompoundedHorizonLift
ScaledHorizonLift
PortfolioOptimisers.one_period_exponent
PortfolioOptimisers.horizon_exponent(hl::PortfolioOptimisers.AbstractHorizonLift, horizon::Nothing)
PortfolioOptimisers.lift_residual
prior(pe::EmpiricalPrior{<:Any, <:Any, Nothing}, X::MatNum, F::Option{<:MatNum} = nothing, pnl::Option{<:AssetPanel} = nothing; dims::Int = 1, kwargs...)
prior(pe::EmpiricalPrior{<:Any, <:Any, <:Number}, X::MatNum, F::Option{<:MatNum} = nothing, pnl::Option{<:AssetPanel} = nothing; dims::Int = 1, kwargs...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
