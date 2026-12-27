```@meta
Description = "Correlation links, public API of PortfolioOptimisers.jl: AbstractLinkThreshold, AdaptiveLinkThreshold, link_cutoff, AbstractLinkCountRule, …"
```

# Correlation links

[`CorrelationLinks`](@ref) states which pairs of assets join a block of a [`BlockDiagonalCovariance`](@ref), from their correlations alone.

```@docs
PortfolioOptimisers.AbstractLinkThreshold
AdaptiveLinkThreshold
PortfolioOptimisers.link_cutoff
PortfolioOptimisers.AbstractLinkCountRule
SharedObservationCount
OwnObservationCount
CorrelationLinks
```
