```@meta
Description = "Least angle regression, private API of PortfolioOptimisers.jl: lasso_path, LassoPathFactor, lasso_path_factor, lasso_path_add!, lasso_path_drop!, …"
```

# Least angle regression: private API

`lasso_path` follows the coefficients of a lasso from knot to knot. `LassoPathFactor` holds the orthogonal factor of the active columns, and `LassoPathState` holds the signs and the direction. The functions below update both when a column joins or leaves.

```@docs
PortfolioOptimisers.lasso_path
PortfolioOptimisers.LassoPathFactor
PortfolioOptimisers.lasso_path_factor
PortfolioOptimisers.lasso_path_add!
PortfolioOptimisers.lasso_path_drop!
PortfolioOptimisers.LassoPathState
PortfolioOptimisers.lasso_path_state
PortfolioOptimisers.lasso_path_join!
PortfolioOptimisers.lasso_path_leave!
PortfolioOptimisers.lasso_path_move!
PortfolioOptimisers.LassoPathLine
PortfolioOptimisers.lasso_path_line
PortfolioOptimisers.lasso_path_turn!
PortfolioOptimisers.lasso_path_event
PortfolioOptimisers.lasso_path_coefficients
```
