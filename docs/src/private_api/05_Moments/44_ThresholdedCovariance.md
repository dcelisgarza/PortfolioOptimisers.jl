```@meta
Description = "Thresholded covariance, private API of PortfolioOptimisers.jl: threshold_correlations!, repair_finite_block!, show_fields."
```

# Thresholded covariance: private API

These are the helpers of [`ThresholdedCovariance`](@ref). `threshold_correlations!` writes the zeros, and `repair_finite_block!` repairs the block of the assets with a finite variance.

```@docs
PortfolioOptimisers.threshold_correlations!
PortfolioOptimisers.repair_finite_block!
PortfolioOptimisers.show_fields(::ThresholdedCovariance)
```
