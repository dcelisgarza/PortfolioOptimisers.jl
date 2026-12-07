```@meta
Description = "Empirical Prior, private API of PortfolioOptimisers.jl: show_fields, horizon_moments, empirical_prior, buffer_refit_member, buffer_refit_members, warned_no_asset_prior."
```

# Empirical Prior: private API

```@docs
PortfolioOptimisers.show_fields(pe::EmpiricalPrior)
PortfolioOptimisers.horizon_moments
PortfolioOptimisers.empirical_prior(pe::EmpiricalPrior, X::MatNum, F::PortfolioOptimisers.Option{<:MatNum}, pnl::PortfolioOptimisers.Option{<:AssetPanel}, horizon::Nothing; dims::Int = 1, strict::Bool = false, kwargs...)
PortfolioOptimisers.empirical_prior(pe::EmpiricalPrior, X::MatNum, F::PortfolioOptimisers.Option{<:MatNum}, pnl::PortfolioOptimisers.Option{<:AssetPanel}, horizon::Number; dims::Int = 1, strict::Bool = false, kwargs...)
PortfolioOptimisers.buffer_refit_member
PortfolioOptimisers.buffer_refit_members
PortfolioOptimisers.warned_no_asset_prior
```
