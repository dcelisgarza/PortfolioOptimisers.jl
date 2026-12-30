```@meta
Description = "Weights to shares, public API of PortfolioOptimisers.jl: WeightsToShares."
```

# Weights to shares

A [`WeightsToShares`](@ref) step is the last step of a [`Pipeline`](@ref), after its optimisation step. It turns the target weights of the `opt` slot into share counts at the last price of the `prices` slot, and writes the finite allocation result to the `allocation` slot. So one `fit` goes from price data to share counts, and each fold of a cross-validation allocates at the last price of its training window.

The step holds the allocator whole in `allocator`, and one field for each field of [`FiniteAllocationInput`](@ref) except the weights and the prices, which the slots give. `mws` picks the weights that [`predict`](@ref) scores, the realised weights of the allocation or the target weights of the optimiser, and `in_folds = false` skips the step in the folds. A bare allocator in the steps, such as a [`GreedyAllocation`](@ref), runs as the step. Returns data holds no price, so a pipeline with the step refuses it.

## Types

```@docs
WeightsToShares
```
