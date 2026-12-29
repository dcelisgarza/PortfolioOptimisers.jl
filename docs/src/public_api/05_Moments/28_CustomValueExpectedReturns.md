```@meta
Description = "Custom value expected returns, public API of PortfolioOptimisers.jl: AbstractCustomExpectedReturnsValueAlgorithm, CustomValueExpectedReturns, mean, …"
```

# Custom value expected returns

```@docs
AbstractCustomExpectedReturnsValueAlgorithm
CustomValueExpectedReturns
mean(me::CustomValueExpectedReturns{<:Number}, X::MatNum; dims::Int = 1, kwargs...)
mean(me::CustomValueExpectedReturns{<:VecNum}, X::MatNum; dims::Int = 1, kwargs...)
mean(me::CustomValueExpectedReturns{<:Union{Function, AbstractCustomExpectedReturnsValueAlgorithm}}, X::MatNum; dims::Int = 1, kwargs...)
port_opt_view(me::CustomValueExpectedReturns{<:VecNum}, i, args...)
```
