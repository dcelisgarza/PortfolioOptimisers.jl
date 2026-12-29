```@meta
Description = "Nested Clustered, private API of PortfolioOptimisers.jl: RiskBudgetingOptimiser, nested_clustered_td_defaults, is_time_dependent, …"
```

# Nested Clustered: private API

```@docs
RiskBudgetingOptimiser
nested_clustered_td_defaults
is_time_dependent(opt::NestedClustered)
reset_time_dependent_estimator(opt::NestedClustered)
assert_rc_pl(::Any)
stated_constraint_space_basis
assert_external_lcse
holds_node_reader
assert_outer_readers
assert_estimated_prior
holds_precomputed
assert_external_optimiser(opt::AbstractClusteringOptimisationEstimator)
assert_rc_variance
_update_asset_sets
```
