```@meta
Description = "Migration: plot_histogram raises a DomainError at an alpha of 1e-4 or less, because its tail Gini line reads the alpha of the caller."
```

# [The lines of `plot_histogram`](@id migration-next-histogram-figure)

**The tail Gini line reads `alpha`.** Before, the line was the tail Gini at 0.05, whatever `alpha` the call gave, and its label named the `alpha` of the call. The line moves at each other `alpha`.

**An `alpha` of 1e-4 or less raises a `DomainError`.** The tail Gini integrates the conditional value at risk from an inner level of 1e-4 to `alpha`, so it has no value there. `OrderedWeightsArrayTailGini` refuses the same pair. Give an `alpha` above 1e-4.
