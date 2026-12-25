```@meta
Description = "Graphical lasso cross validation, private API of PortfolioOptimisers.jl: graphical_lasso_strength, graphical_lasso_fold_scores, GraphicalLassoSample, …"
```

# Graphical lasso cross validation: private API

`graphical_lasso_strength` picks the strength of a [`GraphicalLassoCovariance`](@ref). Under a [`CrossValidatedStrength`](@ref) it scores each strength on each fold with the Gaussian loss of the test rows.

```@docs
PortfolioOptimisers.graphical_lasso_strength
PortfolioOptimisers.graphical_lasso_fold_scores
PortfolioOptimisers.GraphicalLassoSample
PortfolioOptimisers.GraphicalLassoFoldScore
PortfolioOptimisers.graphical_lasso_window
PortfolioOptimisers.states_window_rows
PortfolioOptimisers.assert_fold_windows
PortfolioOptimisers.graphical_lasso_fold_matrix
PortfolioOptimisers.graphical_lasso_fold_assets
PortfolioOptimisers.graphical_lasso_fold_losses
PortfolioOptimisers.graphical_lasso_fold_weight
PortfolioOptimisers.graphical_lasso_fold_rows
```
