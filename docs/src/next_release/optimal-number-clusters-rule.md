```@meta
Description = "Migration: SecondOrderDifference can name the centre count of a difference, and the max_k of OptimalNumberClusters takes a rule of the number of assets."
```

# [The centre count and a rule for the ceiling of `OptimalNumberClusters`](@id migration-next-optimal-number-clusters-rule)

- **`SecondOrderDifference` takes `centre`.** `SecondOrderDifference(; centre = true)` selects the centre count of the three counts that a second-order difference reads, the discrete curvature at the count that it names. The default `centre = false` selects the smallest of the three counts, as before this change, so the default count does not move.
- **`OptimalNumberClusters` takes a rule in `max_k`.** A `Function` of the number of assets `N` now returns the ceiling, and the selection lowers it to `N` when it is larger. Before this change `max_k` took an integer or `nothing`, and the ceiling was never above `floor(Int, sqrt(N))`. `nothing` keeps that meaning. An integer is now the ceiling itself, lowered to `N` when it is larger.
- **The count of a common implementation of the two-order difference gap statistic.** `OptimalNumberClusters(; max_k = N -> max(7, round(Int, sqrt(N)) - 1), alg = SecondOrderDifference(; alg = MeanValue(), centre = true))` reads the cuts into ``1`` to ``\min(N, \max(8, \mathrm{round}(\sqrt{N})))`` clusters, and it selects the count of that implementation on every tree whose cuts are the same in both.
- **The positional constructor of `SecondOrderDifference` takes two arguments.** `SecondOrderDifference(alg)` is now `SecondOrderDifference(alg, centre)`. The keyword constructor is the same.
