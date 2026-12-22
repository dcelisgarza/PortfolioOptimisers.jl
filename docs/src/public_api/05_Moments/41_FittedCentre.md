```@meta
Description = "Fitted centre, public API of PortfolioOptimisers.jl: centre_is_fitted, fitted_centre_estimator, the centre of a Covariance for an estimator of another package."
```

# Fitted centre

A [`Covariance`](@ref) fits a centre with its field `me`, and gives it to its inner estimator `ce`. An estimator of another package can count the observations differently for an estimated mean and for a known one. The analytical nonlinear shrinkage of CovarianceEstimation.jl does so. The two functions below tell it which one it has. Load CovarianceEstimation.jl, and the extension of the library does the rest.

```@docs
PortfolioOptimisers.centre_is_fitted
PortfolioOptimisers.fitted_centre_estimator
```
