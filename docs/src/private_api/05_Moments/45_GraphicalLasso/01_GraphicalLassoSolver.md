```@meta
Description = "Graphical lasso solver, private API of PortfolioOptimisers.jl: GraphicalLassoFit, graphical_lasso_solve, graphical_lasso_start, graphical_lasso_block, …"
```

# Graphical lasso solver: private API

The solver of [`GraphicalLassoCovariance`](@ref). `graphical_lasso_solve` splits the problem into its connected blocks, `graphical_lasso_block` passes over the columns of one block, and `graphical_lasso_gap` measures how far a pass is from the optimum.

```@docs
PortfolioOptimisers.GraphicalLassoFit
PortfolioOptimisers.graphical_lasso_solve
PortfolioOptimisers.graphical_lasso_start
PortfolioOptimisers.graphical_lasso_block
PortfolioOptimisers.graphical_lasso_cholesky
PortfolioOptimisers.graphical_lasso_column!
PortfolioOptimisers.graphical_lasso_sweep!
PortfolioOptimisers.graphical_lasso_write_column!
PortfolioOptimisers.graphical_lasso_polish!
PortfolioOptimisers.graphical_lasso_precision!
PortfolioOptimisers.graphical_lasso_gap
PortfolioOptimisers.graphical_lasso_rounding
PortfolioOptimisers.offdiagonal_entries
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
