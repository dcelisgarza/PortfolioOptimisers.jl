```@meta
Description = "Optimisation types, public API of PortfolioOptimisers.jl: AbstractOptimisationEstimator, AbstractPortfolioOptimiser, …"
```

# Optimisation types

Every optimiser has a full type name, and many also have a short alias, which the [aliases](@ref aliases) page lists.

```@docs
AbstractOptimisationEstimator
AbstractPortfolioOptimiser
AbstractNonFiniteAllocationOptimisationEstimator
OptimisationSuccess
OptimisationFailure
factory(res::AbstractNonFiniteAllocationOptimisationResult, fb::Option{<:OptE_Opt_FbChain})
factory(opt::OptE_Opt, ::Any)
AbstractBaseOptimisationEstimator
AbstractOptimisationAlgorithm
AbstractOptimisationResult
AbstractNonFiniteAllocationOptimisationResult
AbstractOptimisationReturnCode
AbstractOptimisationModelResult
needs_previous_weights(::OptE_Opt)
```
