```@meta
Description = "Windowed preamble, private API of PortfolioOptimisers.jl: windowed_preamble, windowed_inner, windowed_rows, windowed_keywords, assert_keyword_rows, …"
```

# [Windowed preamble: private API](@id private-api-windowed-preamble)

## Functions

```@docs
windowed_preamble
windowed_inner
windowed_rows
windowed_keywords
assert_keyword_rows
windowed_panel
assert_panel_rows
windowed_mask_panel
windowed_series_rows
windowed_series_row
panel_series_row
wrapper_series_row
fits_a_variance
windowed_probe
parts_fit
reads_me_beside_mean
part_fits
expanding_panel_series
coverage_variance_series
reads_panel_fields(::Any)
reduces_each_window
variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})
SeedWindowed
seed_window_path(::SeedWindowed)
PortfolioOptimisers.observation_count(est::SeedWindowed)
PortfolioOptimisers.show_fields(est::Union{WindowedExpectedReturns, WindowedCovariance, WindowedVariance, WindowedCoskewness, WindowedCokurtosis})
```
