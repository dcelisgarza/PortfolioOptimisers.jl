```@meta
Description = "Cross-Sectional Factor Prior (c), private API of PortfolioOptimisers.jl: LatestCrossSection, FactorPriorSample, FamilyProjection, UnpricedMembers, …"
```

# [Cross-Sectional Factor Prior (c): private API](@id private-api-factor-prior-sample)

The factor prior of a Cross-Sectional Factor Prior reads every member of a constrained family, also the one that the family drops. The functions below take the sample that it reads, and take its moments to the factor axis of the loadings. So the prior does not depend on the dropped member.

## Types

```@docs
PortfolioOptimisers.LatestCrossSection
PortfolioOptimisers.FactorPriorSample
PortfolioOptimisers.FamilyProjection
PortfolioOptimisers.UnpricedMembers
```

## Functions

```@docs
PortfolioOptimisers.latest_cross_section
PortfolioOptimisers.zero_sum_weights
PortfolioOptimisers.cross_sectional_live_sample
PortfolioOptimisers.cross_sectional_prior_sample
PortfolioOptimisers.latest_condition_returns
PortfolioOptimisers.live_factor_returns
PortfolioOptimisers.cross_sectional_factor_moments
PortfolioOptimisers.live_factor_entries
PortfolioOptimisers.factor_axis_moments
PortfolioOptimisers.projected_covariance
PortfolioOptimisers.family_projection
PortfolioOptimisers.family_directions!
PortfolioOptimisers.lift_factor_moments
PortfolioOptimisers.unpriced_loadings
PortfolioOptimisers.unpriced_moments
```
