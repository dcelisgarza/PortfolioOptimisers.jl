```@meta
Description = "Cross-Sectional Prior Fold (a), private API of PortfolioOptimisers.jl: FoldRegression, StepRows, CrossSectionalCarryState, Base.copy, …"
```

# Cross-Sectional Prior Fold (a): private API

## Types

```@docs
PortfolioOptimisers.FoldRegression
PortfolioOptimisers.StepRows
```

## Functions

```@docs
PortfolioOptimisers.CrossSectionalCarryState
Base.copy(x::PortfolioOptimisers.CrossSectionalCarryState)
PortfolioOptimisers.cross_sectional_forecast_reads_panel
PortfolioOptimisers.cross_sectional_carry_rows
PortfolioOptimisers.cross_sectional_descriptor_carry
PortfolioOptimisers.cross_sectional_window_append
PortfolioOptimisers.cross_sectional_window_trim
PortfolioOptimisers.cross_sectional_fold_variance
PortfolioOptimisers.cross_sectional_fold_factors
PortfolioOptimisers.cross_sectional_factor_prior
PortfolioOptimisers.cross_sectional_fold_regression
PortfolioOptimisers.cross_sectional_previous_variance
PortfolioOptimisers.cross_sectional_fold_pass
PortfolioOptimisers.assert_cross_sectional_no_intercept
PortfolioOptimisers.cross_sectional_fold_mark
PortfolioOptimisers.cross_sectional_fold_factor_returns
PortfolioOptimisers.cross_sectional_dropped_names
PortfolioOptimisers.cross_sectional_fold_choice
PortfolioOptimisers.cross_sectional_fold_sums
PortfolioOptimisers.cross_sectional_fold_rows
PortfolioOptimisers.cross_sectional_fold_refit
PortfolioOptimisers.cross_sectional_fold_step
PortfolioOptimisers.cross_sectional_fold_histories
PortfolioOptimisers.cross_sectional_carry_fold
PortfolioOptimisers.fold_prior_step(pe::CrossSectionalFactorPrior{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:PortfolioOptimisers.Option{<:PortfolioOptimisers.CrossSectionalCarryState}}, rd::ReturnsResult, gaps::PortfolioOptimisers.Option{<:AbstractVector{Bool}})
```
