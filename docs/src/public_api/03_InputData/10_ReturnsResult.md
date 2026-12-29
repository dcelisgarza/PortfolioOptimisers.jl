```@meta
Description = "Returns result, public API of PortfolioOptimisers.jl: AbstractReturnsResult, ReturnsResult, asset_panel, port_opt_view, benchmark_relative_returns."
```

# Returns result

## Prices to returns

Every optimiser works on returns, except an [`AbstractFiniteAllocationOptimisationEstimator`](@ref), which works on prices. The types and functions below hold returns and compute them from prices.

## Types

A new returns result subtypes `AbstractReturnsResult`, carries the fields `nx`, `X`, `ts` and `pnl`, and adds a method of `port_opt_view`.

```@docs
PortfolioOptimisers.AbstractReturnsResult
ReturnsResult
```

## Functions

```@docs
PortfolioOptimisers.asset_panel(::Nothing, ::Any, ::ReturnsResult, ::Any)
port_opt_view(::ReturnsResult, ::Any)
benchmark_relative_returns
```
