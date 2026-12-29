```@meta
Description = "Follow the leader (a), public API of PortfolioOptimisers.jl: AbstractSampleSelector, select_rows, Prefix, LastRows, AbstractPatternMatchSelector, …"
```

# Follow the leader (a)

A `FollowTheLeader` rule solves an optimisation estimator again on the past rows that a sample selector names. This page has the selectors. `Prefix` takes every row so far, and `LastRows` takes the last `window` rows. The five pattern matchers, `HistogramMatch`, `KernelMatch`, `NearestNeighbourMatch`, `CorrelationMatch` and `ClusterMatch`, take the rows whose preceding window resembles the latest one.

```@docs
PortfolioOptimisers.AbstractSampleSelector
PortfolioOptimisers.select_rows
Prefix
LastRows
PortfolioOptimisers.AbstractPatternMatchSelector
PortfolioOptimisers.matched_rows
HistogramMatch
KernelMatch
NearestNeighbourMatch
CorrelationMatch
ClusterMatch
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
