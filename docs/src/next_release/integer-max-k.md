```@meta
Description = "Migration: an integer max_k of OptimalNumberClusters is the ceiling of the number of clusters itself, and no longer lowered to floor(sqrt(N))."
```

# [An integer `max_k` is the ceiling itself](@id migration-next-integer-max-k)

An integer `max_k` of `OptimalNumberClusters` now sets the ceiling of the number of clusters to `max_k`, lowered to the number of assets `N` when it is larger. Before, the ceiling was `min(floor(Int, sqrt(N)), max_k)`, so a `max_k` above `sqrt(N)` had no effect. `max_k = nothing` keeps the ceiling `floor(Int, sqrt(N))`, and a rule in `max_k` keeps its meaning.

So a stated count above `sqrt(N)` now takes effect when `max_k` states it too. At 10 assets, `floor(Int, sqrt(10))` is `3`. This estimator gave 3 clusters before. It now gives 5, when the tree admits a cut into 5 clusters:

```julia
onc = OptimalNumberClusters(; max_k = 5, alg = 5)
```

This one gives 3 clusters, before and now:

```julia
onc = OptimalNumberClusters(; alg = 5)
```

The automatic selections, `SecondOrderDifference` and `SilhouetteScore`, now score every count up to an integer `max_k`. A `max_k` above `sqrt(N)` can then select a larger count than before.

To keep the old ceiling, state `max_k = N -> min(floor(Int, sqrt(N)), k)` in place of `max_k = k`.
