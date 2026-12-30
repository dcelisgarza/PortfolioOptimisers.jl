```@meta
Description = "Schur Complement Hierarchical Risk Parity, public API of PortfolioOptimisers.jl: AbstractSchurComplementAlgorithm, NonMonotonicSchurComplement, …"
```

# Schur Complement Hierarchical Risk Parity

A new Schur complement algorithm subtypes `AbstractSchurComplementAlgorithm` and adds a method of `schur_complement_weights`. It can add a method of `schur_repair_flag`, so that a mix of books shares by its ratios.

```@docs
PortfolioOptimisers.AbstractSchurComplementAlgorithm
NonMonotonicSchurComplement
MonotonicSchurComplement
schur_complement_weights(pr::AbstractPriorResult, items::VecVecInt, wb::WeightBounds, params::SchurComplementParameters{<:Any, <:Any, <:Any, <:NonMonotonicSchurComplement}, gamma::Option{<:Number} = nothing)
schur_complement_weights(pr::AbstractPriorResult, items::VecVecInt, wb::WeightBounds, params::SchurComplementParameters{<:Any, <:Any, <:Any, <:MonotonicSchurComplement})
PortfolioOptimisers.schur_repair_flag
SchurComplementParameters
SchurComplementHierarchicalRiskParityResult
SchurComplementHierarchicalRiskParity
port_opt_view(sp::SchurComplementParameters, i, X::MatNum, args...)
factory(res::SchurComplementHierarchicalRiskParityResult, fb::Option{<:OptE_Opt_FbChain})
port_opt_view(sh::SchurComplementHierarchicalRiskParity, i, X::MatNum, args...)
optimise_once(sh::SchurComplementHierarchicalRiskParity{<:Any, <:Any, <:Any}, rd::Option{<:ReturnsResult} = nothing)
optimise_once(sh::SchurComplementHierarchicalRiskParity{<:Any, <:Any, <:AbstractVector}, rd::Option{<:ReturnsResult} = nothing)
needs_previous_weights(opt::SchurComplementHierarchicalRiskParity)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
