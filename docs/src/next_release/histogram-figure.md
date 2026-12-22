```@meta
Description = "Migration: plot_histogram raises for weights with no bias correction and for an alpha of 1e-4 or less, because more of its lines read rw and alpha."
```

# [The lines of `plot_histogram`](@id migration-next-histogram-figure)

**The tail Gini line reads `alpha`.** Before, the line was the tail Gini at 0.05, whatever `alpha` the call gave, and its label named the `alpha` of the call. The line moves at each other `alpha`.

**An `alpha` of 1e-4 or less raises a `DomainError`.** The tail Gini integrates the conditional value at risk from an inner level of 1e-4 to `alpha`, so it has no value there. `OrderedWeightsArrayTailGini` refuses the same pair. Give an `alpha` above 1e-4.

**More of the figure reads `rw`.** The bins, the mean, the standard deviation and the fitted Normal law read the observation weights now. Before, only the mean absolute deviation and the four values at risk did.

**A plain `StatsBase.Weights` raises an `ArgumentError`.** The standard deviation line takes the bias correction of the type of the weights, as `SimpleVariance` does, and this type has none. `StatsBase.eweights` gives this type too. Wrap such weights in a type that has a correction:

```julia
plot_histogram(ret; rw = aweights(collect(eweights(length(ret), 0.05))))
```
