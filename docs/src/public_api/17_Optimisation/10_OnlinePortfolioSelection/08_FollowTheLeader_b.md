```@meta
Description = "Follow the leader (b), public API of PortfolioOptimisers.jl: FollowTheLeader, ShortTermLossControlPortfolio, LowDimensionEnsemblePortfolio, …"
```

# Follow the leader (b)

These rules solve an optimisation at each period. `FollowTheLeader` solves an optimisation estimator again on the past rows that a sample selector names, and moves the weights part of the way to the solution. The set of allowed weights of `OnlinePortfolioSelection` enters that optimisation as a second block of constraints. `ShortTermLossControlPortfolio` is a follow-the-leader rule over the rank-one covariance, and `LowDimensionEnsemblePortfolio` is one over the low-dimension ensemble prior. `FollowTheLeadingHistory` mixes copies of one rule started at different periods.

```@docs
FollowTheLeader
ShortTermLossControlPortfolio
LowDimensionEnsemblePortfolio
FollowTheLeadingHistory
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
