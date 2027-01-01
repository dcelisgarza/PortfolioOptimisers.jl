```@meta
Description = "Covariance forecast step, public API of PortfolioOptimisers.jl: covariance_forecast_step."
```

# Covariance forecast step

[`covariance_forecast_step`](@ref) scores one covariance forecast against the returns that come after it. It takes plain arrays, so you can score a forecast of your own with it. [`covariance_forecast_evaluation`](@ref) calls it at each step of a walk-forward. A constant asset, such as cash, has a forecast variance of zero, and the step then scores the other assets.

```@docs
covariance_forecast_step
```
