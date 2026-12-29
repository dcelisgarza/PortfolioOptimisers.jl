```@meta
Description = "Cross-Sectional Factor Model, private API of PortfolioOptimisers.jl: FactorFillLabels, assert_observed_factor_returns, assert_idiosyncratic_covariance, …"
```

# Cross-Sectional Factor Model: private API

## Types

```@docs
FactorFillLabels
```

## Functions

```@docs
assert_observed_factor_returns
assert_idiosyncratic_covariance
idiosyncratic_covariance_view
assert_idiosyncratic_count
idiosyncratic_variances(rr::AbstractLoadingsRegressionResult)
cross_sectional_history_assets
assert_cross_sectional_history_obs
assert_exposure_history
assert_cross_sectional_regression_assets
assert_return_forecast_assets
assert_row_key_part
assert_row_key_length
row_key_length
assert_cross_sectional_block_rows
has_family_rebasis(csfm::CrossSectionalFactorModel)
factor_axis_positions
factor_table_fields
cross_sectional_design_labels
cross_sectional_design_result
```
