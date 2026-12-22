```@meta
Description = "Posdef matrix, private API of PortfolioOptimisers.jl: posdef_accepts, posdef_repair!, clipped_correlation, clipped_repair_holds, assert_posdef_repair, …"
```

# Posdef matrix: private API

`posdef_accepts` and `posdef_repair!` are the two steps of [`posdef!`](@ref) that each algorithm of [`PositiveDefinite`](@ref) owns: the test that leaves a matrix unchanged, and the repair. `clipped_correlation`, `clipped_repair_holds` and `higham_alternating_projections` are the steps of [`ClippedNearestCorrelation`](@ref). `assert_posdef_repair` is the last step of every repair: it refuses a result that is not positive semidefinite to round-off.

`zero_variance_rows!` is the helper of [`posdef!`](@ref) and [`matrix_processing_block!`](@ref) for a constant variable. It sets the row and column of each zero variance to zero, and returns the block of positive variances that the repair works on. `zero_variance_block!` runs a verb on that block and writes it back, so [`posdef!`](@ref), [`denoise!`](@ref) and [`detone!`](@ref) accept a constant variable on every route.

```@docs
PortfolioOptimisers.posdef_accepts
PortfolioOptimisers.posdef_repair!
PortfolioOptimisers.clipped_correlation
PortfolioOptimisers.clipped_repair_holds
PortfolioOptimisers.assert_posdef_repair
PortfolioOptimisers.higham_alternating_projections
PortfolioOptimisers.zero_variance_rows!
PortfolioOptimisers.zero_variance_block!
PortfolioOptimisers.positive_variance_mask
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
