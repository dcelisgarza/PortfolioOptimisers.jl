```@meta
Description = "Base finite allocation, public API of PortfolioOptimisers.jl: AbstractFiniteAllocationOptimisationEstimator, AbstractCollateralAlgorithm, …"
```

# Base finite allocation

A new finite allocation estimator subtypes `AbstractFiniteAllocationOptimisationEstimator` and adds the methods that its docstring states. A new collateral algorithm subtypes `AbstractCollateralAlgorithm` and adds the two call methods that its docstring states. A new rule that moves the target weight of a mask of assets, such as the assets with no price on the allocation date, subtypes `AbstractWeightRedistributionAlgorithm` and adds the call method that its docstring states.

```@docs
PortfolioOptimisers.AbstractFiniteAllocationOptimisationEstimator
PortfolioOptimisers.AbstractCollateralAlgorithm
ProceedsCollateral
CashCollateral
PortfolioOptimisers.AbstractWeightRedistributionAlgorithm
ProportionalRedistribution
EvenRedistribution
AssetRedistribution
SideRedistribution
PortfolioOptimisers.redistribute_weights
FiniteAllocationInput
port_opt_view(fai::FiniteAllocationInput, i, args...)
port_opt_view(wr::AssetRedistribution, i, args...)
factory(res::AbstractFiniteAllocationOptimisationResult, fb::Option{<:FOptE_FOpt_FbChain})
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
