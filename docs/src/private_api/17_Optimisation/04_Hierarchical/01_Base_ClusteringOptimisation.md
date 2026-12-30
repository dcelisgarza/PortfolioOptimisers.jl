```@meta
Description = "Base clustering optimisation, private API of PortfolioOptimisers.jl: AbstractBaseClusteringOptimisationEstimator, AbstractClusteringOptimisationEstimator, …"
```

# Base clustering optimisation: private API

```@docs
AbstractBaseClusteringOptimisationEstimator
AbstractClusteringOptimisationEstimator
assert_clustering_universe
hierarchical_optimiser_td_defaults
is_time_dependent(opt::AbstractClusteringOptimisationEstimator)
reset_time_dependent_estimator(opt::AbstractClusteringOptimisationEstimator)
is_time_dependent(opt::HierarchicalOptimiser)
assert_internal_optimiser(opt::HierarchicalEqualRiskContribution)
unitary_expected_risks(r::AbstractOptimisationRiskMeasure, X::MatNum, fees::Option{<:Fees})
unitary_expected_risks!(wk::VecNum, rk::VecNum, r::AbstractOptimisationRiskMeasure, X::MatNum, fees::Option{<:Fees})
normalise_inverse_risks!
inverse_risk_levels
risk_split_factor
PortfolioOptimisers.reader_frames(::PortfolioOptimisers.HierarchicalOptimiser, ::AbstractString, ::Bool)
```
