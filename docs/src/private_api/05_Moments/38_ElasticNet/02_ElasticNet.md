```@meta
Description = "Elastic net, private API of PortfolioOptimisers.jl: ElasticNetFit, StatsAPI.coef, StatsAPI.dof, elastic_net_design, elastic_net_problem, elastic_net_fit, …"
```

# Elastic net: private API

These are the fitted model of [`ElasticNet`](@ref), its counts and scores, and the steps of its fit. `elastic_net_counts` reads the effective degrees of freedom off the equations of the active set, and `elastic_net_gap!` measures how far the fit is from the optimum.

```@docs
PortfolioOptimisers.ElasticNetFit
PortfolioOptimisers.StatsAPI.coef(m::PortfolioOptimisers.ElasticNetFit)
PortfolioOptimisers.StatsAPI.dof(m::PortfolioOptimisers.ElasticNetFit)
PortfolioOptimisers.elastic_net_design
PortfolioOptimisers.elastic_net_problem
PortfolioOptimisers.elastic_net_fit
PortfolioOptimisers.elastic_net_gap!
PortfolioOptimisers.warn_elastic_net_gap
PortfolioOptimisers.ElasticNetCounts
PortfolioOptimisers.elastic_net_counts
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
