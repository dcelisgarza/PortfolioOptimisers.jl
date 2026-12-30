```@meta
Description = "Exp weighted expected returns, private API of PortfolioOptimisers.jl: Int_Warmup, Num_RegimeDecay, ExpWeightedExpectedReturnsState, half_life_count, …"
```

# Exp weighted expected returns: private API

## Types

```@docs
Int_Warmup
Num_RegimeDecay
ExpWeightedExpectedReturnsState
```

## Functions

```@docs
half_life_count
assert_warmup
decay_half_life
process_observation!(cache::ExpWeightedExpectedReturnsState, me::ExpWeightedExpectedReturns, X::VecNum, amsk::Option{<:AbstractVector{<:Bool}})
exp_weighted_pass!(f, est::ExpWeightedExpectedReturns, X::MatNum, dims::Int, amsk::Option{<:AbstractMatrix{<:Bool}}, state::Option{<:ExpWeightedExpectedReturnsState} = nothing)
exp_weighted_moment(cache::ExpWeightedExpectedReturnsState, est::ExpWeightedExpectedReturns)
active_mask_moment
Base.copy(x::PortfolioOptimisers.ExpWeightedExpectedReturnsState)
```
