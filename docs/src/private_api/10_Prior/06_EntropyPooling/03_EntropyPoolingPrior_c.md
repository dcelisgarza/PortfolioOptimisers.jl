```@meta
Description = "Entropy pooling Prior (c), private API of PortfolioOptimisers.jl: VecEP, show_fields, assert_ep_cvar_levels, assert_ep_views_axis, ep_prior, …"
```

# Entropy pooling Prior (c): private API

```@docs
VecEP
PortfolioOptimisers.show_fields(::EntropyPoolingPrior)
PortfolioOptimisers.assert_ep_cvar_levels
PortfolioOptimisers.assert_ep_views_axis
ep_prior(alg::StagedEP, pe::EntropyPoolingPrior, X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel} = nothing; strict::Bool = false, kwargs...)
ep_prior(alg::H0_EntropyPooling, pe::EntropyPoolingPrior, X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel} = nothing; strict::Bool = false, kwargs...)
embedded_pin_weights
ep_wrapped_prior
PortfolioOptimisers.ep_posterior_result
scenario_factory
PortfolioOptimisers.scenario_factor_result
scenario_prior
prior_probability_factory
assert_scenario_model
assert_scenario_refit
ep_tail_views!
ep_diagnose_tail_view!(::JuMP.Model, ::Any, ::Union{LinearConditionalValueatRiskViewConstraint, ConicEntropicValueatRiskViewConstraint, ConicRelativisticValueatRiskViewConstraint})
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
