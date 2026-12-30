```@meta
Description = "Naive optimisation, public API of PortfolioOptimisers.jl: NaiveOptimisationResult, InverseVolatility, EqualWeighted, RandomWeighted, PreviousWeights, …"
```

# Naive optimisation

```@docs
NaiveOptimisationResult
InverseVolatility
EqualWeighted
RandomWeighted
PreviousWeights
BestConstantRebalancedPortfolio
factory(res::NaiveOptimisationResult, fb::Option{<:OptE_Opt_FbChain})
factory(pw::PreviousWeights, w::VecNum)
optimise_once(iv::InverseVolatility, rd::Option{<:ReturnsResult})
optimise_once(ew::EqualWeighted, rd::ReturnsResult)
optimise_once(rw::RandomWeighted, rd::ReturnsResult)
optimise_once(pw::PreviousWeights, rd::Option{<:ReturnsResult} = nothing; kwargs...)
optimise_once(bcrp::BestConstantRebalancedPortfolio, rd::ReturnsResult)
needs_previous_weights(opt::AbstractNaiveOptimisationEstimator)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
