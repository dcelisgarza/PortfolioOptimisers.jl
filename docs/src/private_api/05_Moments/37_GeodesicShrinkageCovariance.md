```@meta
Description = "Geodesic shrinkage covariance, private API of PortfolioOptimisers.jl: CovarianceShrinkageTarget, assert_shrinkage_target, geodesic_power, geodesic_point, …"
```

# Geodesic shrinkage covariance: private API

These are the helpers of [`GeodesicShrinkageCovariance`](@ref). `geodesic_point` computes the shrunk matrix, and `geodesic_shrinkage!` runs the repair and the shrinkage on the assets with a finite variance.

```@docs
PortfolioOptimisers.CovarianceShrinkageTarget
PortfolioOptimisers.assert_shrinkage_target
PortfolioOptimisers.geodesic_power
PortfolioOptimisers.geodesic_point
PortfolioOptimisers.geodesic_block_mask
PortfolioOptimisers.clear_zero_variances!
PortfolioOptimisers.geodesic_shrinkage!
gap_fill_value(::GeodesicShrinkageCovariance)
PortfolioOptimisers.variance_series(ce::Union{CorrelationCovariance, GeodesicShrinkageCovariance}, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
PortfolioOptimisers.show_fields(::GeodesicShrinkageCovariance)
PortfolioOptimisers.observation_count(ce::GeodesicShrinkageCovariance{<:Any, <:Any, <:Any, <:Any, Nothing})
```
