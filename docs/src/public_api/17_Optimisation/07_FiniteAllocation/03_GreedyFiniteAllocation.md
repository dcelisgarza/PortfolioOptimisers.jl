```@meta
Description = "Greedy finite allocation, public API of PortfolioOptimisers.jl: GreedyAllocationResult, GreedyAllocation, factory, optimise_once."
```

# Greedy finite allocation

```@docs
GreedyAllocationResult
GreedyAllocation
factory(res::GreedyAllocationResult, fb::Option{<:FOptE_FOpt_FbChain})
optimise_once(ga::GreedyAllocation, fai::FiniteAllocationInput)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
