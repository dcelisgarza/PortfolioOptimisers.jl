```@meta
Description = "Near optimal centering (a), public API of PortfolioOptimisers.jl: ConstrainedNearOptimalCentring, UnconstrainedNearOptimalCentring, …"
```

# Near optimal centering (a)

```@docs
ConstrainedNearOptimalCentring
UnconstrainedNearOptimalCentring
NearOptimalCentringResult
NearOptimalCentring
factory(res::NearOptimalCentringResult, fb::Option{<:OptE_Opt_FbChain})
factory(noc::NearOptimalCentring, w::AbstractVector)
port_opt_view(noc::NearOptimalCentring, i, X::MatNum, args...)
needs_previous_weights(opt::NearOptimalCentring)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
