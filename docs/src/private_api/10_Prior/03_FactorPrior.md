```@meta
Description = "Factor Prior, private API of PortfolioOptimisers.jl: LiftedFactorMoments, ResidualVarianceCounts, ResidualBlockConfiguration, factor_reconstruction, …"
```

# Factor Prior: private API

## Types

```@docs
LiftedFactorMoments
ResidualVarianceCounts
ResidualBlockConfiguration
```

## Functions

```@docs
factor_reconstruction
factor_lift
lifted_covariance
PortfolioOptimisers.factor_covariance_root
PortfolioOptimisers.ready_factor_mask
PortfolioOptimisers.determined_asset_mask
PortfolioOptimisers.factor_determined_view
PortfolioOptimisers.factor_determined_fit
PortfolioOptimisers.ready_factor_view
residual_variance_counts
factor_residual_config
assert_factor_residual_config
coverage_regression
PortfolioOptimisers.factor_no_asset_prior
PortfolioOptimisers.show_fields(::FactorPrior)
```
