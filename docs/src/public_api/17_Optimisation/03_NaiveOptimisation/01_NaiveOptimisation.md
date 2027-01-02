```@meta
Description = "Naive optimisation, public API of PortfolioOptimisers.jl: NaiveOptimisationResult, InverseVolatility, EqualWeighted, RandomWeighted, …"
```

# Naive optimisation

```@docs
NaiveOptimisationResult
InverseVolatility
EqualWeighted
RandomWeighted
BestConstantRebalancedPortfolio
factory(res::NaiveOptimisationResult, fb::Option{<:OptE_Opt_FbChain})
optimise_once(iv::InverseVolatility, rd::Option{<:ReturnsResult})
optimise_once(ew::EqualWeighted, rd::ReturnsResult)
optimise_once(rw::RandomWeighted, rd::ReturnsResult)
optimise_once(bcrp::BestConstantRebalancedPortfolio, rd::ReturnsResult)
needs_previous_weights(opt::AbstractNaiveOptimisationEstimator)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
