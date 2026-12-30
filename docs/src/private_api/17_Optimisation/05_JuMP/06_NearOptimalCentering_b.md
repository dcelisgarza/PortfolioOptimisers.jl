```@meta
Description = "Near optimal centering (b), private API of PortfolioOptimisers.jl: assemble_near_optimal_centring_model!, anchor_cone_scale, solve_near_optimal_centring!, …"
```

# Near optimal centering (b): private API

```@docs
assemble_near_optimal_centring_model!(::UnconstrainedNearOptimalCentring, model::JuMP.Model, noc::NearOptimalCentring, setup::NearOptimalSetup, rd::ReturnsResult)
anchor_cone_scale
solve_near_optimal_centring!(::UnconstrainedNearOptimalCentring, model::JuMP.Model, noc::NearOptimalCentring, setup::NearOptimalSetup)
get_overall_retcode
compute_risk_ubs(model::JuMP.Model, noc::NearOptimalCentring{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:ConstrainedNearOptimalCentring}, pr::AbstractPriorResult, fees::Option{<:Fees}, min_risk_w::VecNum, max_return_w::VecNum, args...)
```
