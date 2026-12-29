```@meta
Description = "Near optimal centering (a), private API of PortfolioOptimisers.jl: AbstractNearOptimalCentringAlgorithm, NearOptimalSetup, …"
```

# Near optimal centering (a): private API

```@docs
AbstractNearOptimalCentringAlgorithm
NearOptimalSetup
near_optimal_centring_td_defaults
near_optimal_centring_risks
near_optimal_centring_setup
frontier_return_terms
return_term_ends
barrier_weight_bounds
set_near_optimal_centring_constraints!
set_near_optimal_objective_function!
solve_noc!
set_noc_anchor_parameters!
set_noc_anchor!
compute_ret_lbs(ret_frontier::VecPair, ::Nothing)
compute_ret_lbs(ret_frontier::VecPair, rt_ends::VecPair)
```
