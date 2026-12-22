```@meta
Description = "Base clustering optimisation, private API of PortfolioOptimisers.jl: BaseClusteringOptimisationEstimator, ClusteringOptimisationEstimator, …"
```

# Base clustering optimisation: private API

```@docs
BaseClusteringOptimisationEstimator
ClusteringOptimisationEstimator
assert_clustering_universe
hierarchical_optimiser_td_defaults
is_time_dependent(opt::ClusteringOptimisationEstimator)
reset_time_dependent_estimator(opt::ClusteringOptimisationEstimator)
is_time_dependent(opt::HierarchicalOptimiser)
assert_internal_optimiser(opt::HierarchicalEqualRiskContribution)
unitary_expected_risks(r::OptimisationRiskMeasure, X::MatNum, fees::Option{<:Fees})
unitary_expected_risks!(wk::VecNum, rk::VecNum, r::OptimisationRiskMeasure, X::MatNum, fees::Option{<:Fees})
normalise_inverse_risks!
inverse_risk_levels
risk_split_factor
PortfolioOptimisers.reader_frames(::PortfolioOptimisers.HierarchicalOptimiser, ::AbstractString, ::Bool)
```
