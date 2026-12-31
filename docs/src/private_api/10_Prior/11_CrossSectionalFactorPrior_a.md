```@meta
Description = "Cross-Sectional Factor Prior (a), private API of PortfolioOptimisers.jl: SplitReturnForecast, CalibrationValues, ExposureSeries, Num_SpanShrinkCal, …"
```

# Cross-Sectional Factor Prior (a): private API

## Types

```@docs
PortfolioOptimisers.SplitReturnForecast
PortfolioOptimisers.CalibrationValues
PortfolioOptimisers.ExposureSeries
```

## Functions

```@docs
PortfolioOptimisers.Num_SpanShrinkCal
PortfolioOptimisers.Num_OrthFcScaleCal
PortfolioOptimisers.assert_forecast_history_rule
PortfolioOptimisers.assert_spanned_shrinkage
PortfolioOptimisers.assert_orthogonal_forecast_scale
PortfolioOptimisers.assert_orthogonal_forecast_fit
PortfolioOptimisers.cross_sectional_assemble
PortfolioOptimisers.cross_sectional_calibration
PortfolioOptimisers.cross_sectional_forecast_block
PortfolioOptimisers.cross_sectional_warmup
PortfolioOptimisers.cross_sectional_exposure_stage
PortfolioOptimisers.cross_sectional_exposure_series
PortfolioOptimisers.cross_sectional_history_observed
PortfolioOptimisers.cross_sectional_observed_rebacked
PortfolioOptimisers.cross_sectional_pinned_families
PortfolioOptimisers.cross_sectional_axis_pairs
PortfolioOptimisers.show_fields(::CrossSectionalFactorPrior)
```
