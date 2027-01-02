```@meta
Description = "Exp weighted covariance, public API of PortfolioOptimisers.jl: ExpWeightedCovariance, ScaleHolidayPairs, SharedRowVariance, OwnRowVariance, cov, cor, var, …"
```

# Exp weighted covariance

## Types

```@docs
ExpWeightedCovariance
ScaleHolidayPairs
SharedRowVariance
OwnRowVariance
```

## Functions

```@docs
cov(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
cor(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
cov(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
cor(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
var(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
std(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
partial_fit!(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
partial_fit!(ce::ExpWeightedCovariance, x::VecNum; amsk::Option{<:AbstractVector{<:Bool}} = nothing, kwargs...)
cov(ce::ExpWeightedCovariance, state::ExpWeightedCovarianceState; kwargs...)
cov(ce::ExpWeightedCovariance; kwargs...)
cor(ce::ExpWeightedCovariance, state::ExpWeightedCovarianceState; kwargs...)
cor(ce::ExpWeightedCovariance; kwargs...)
merge_states(a::ExpWeightedCovarianceState, b::ExpWeightedCovarianceState)
port_opt_view(x::ExpWeightedCovarianceState, i, args...)
holiday_step!
shared_row_squares
shared_row_variance
```
