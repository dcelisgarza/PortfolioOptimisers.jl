```@meta
Description = "Migration: more lines of plot_histogram and plot_drawdowns read rw and alpha, and plot_histogram raises for weights with no bias correction and for an alpha of 1e-4 or less."
```

# [The lines of `plot_histogram` and `plot_drawdowns`](@id migration-next-histogram-figure)

**The tail Gini line of `plot_histogram` reads `alpha`.** Before, the line was the tail Gini at 0.05, whatever `alpha` the call gave, and its label named the `alpha` of the call. The line moves at each other `alpha`.

**`plot_histogram` raises a `DomainError` at an `alpha` of 1e-4 or less.** The tail Gini integrates the conditional value at risk from an inner level of 1e-4 to `alpha`, so it has no value there. `OrderedWeightsArrayTailGini` refuses the same pair. Give an `alpha` above 1e-4.

**More of `plot_histogram` reads `rw`.** The bins, the mean, the standard deviation and the fitted Normal law read the observation weights now. Before, only the mean absolute deviation and the four values at risk did.

**Four more lines of `plot_drawdowns` read `rw`.** The drawdown at risk and its conditional, entropic and relativistic forms (DaR, CDaR, EDaR and RLDaR) read the observation weights now, so these lines move when you give `rw`. Before, only the average drawdown and the Ulcer index did.

**`plot_histogram` raises an `ArgumentError` for a plain `StatsBase.Weights`.** The standard deviation line takes the bias correction of the type of the weights, as `SimpleVariance` does, and this type has none. `StatsBase.eweights` gives this type too. Wrap such weights in a type that has a correction:

```julia
plot_histogram(ret; rw = aweights(collect(eweights(length(ret), 0.05))))
```

A `DynamicAbstractWeights` rule of your own has no vector to wrap. Its `get_observation_weights` method must return `aweights` itself, in place of the `eweights` that the docstring of `DynamicAbstractWeights` shows.
