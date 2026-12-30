```@meta
Description = "Weight redistribution, public API of PortfolioOptimisers.jl: ProportionalRedistribution, EvenRedistribution, AssetRedistribution, SideRedistribution, …"
```

# Weight redistribution

A rule moves the target weight of a mask of assets to the other assets of their side. `AbstractWeightRedistributionAlgorithm`, on the page of the finite allocation, states the interface of a new rule.

```@docs
ProportionalRedistribution
EvenRedistribution
AssetRedistribution
SideRedistribution
PortfolioOptimisers.redistribute_weights
port_opt_view(wr::AssetRedistribution, i, args...)
```
