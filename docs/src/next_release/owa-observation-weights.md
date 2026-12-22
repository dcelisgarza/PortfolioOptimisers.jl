```@meta
Description = "Migration: the ordered weights array measures read the observation weights, and their weight fields are named owa, owa_lo and owa_hi."
```

# [The observation weights of the ordered weights array measures](@id migration-next-owa-observation-weights)

This section applies to `OrderedWeightsArray`, `OrderedWeightsArrayRange` and their aliases.

## Renamed fields and keywords

The name `w` now holds the observation weights, as on every other risk measure. The weights of the sorted returns have new names.

| Type | Before | Write instead |
| --- | --- | --- |
| `OrderedWeightsArray` | `w` | `owa` |
| `OrderedWeightsArrayRange` | `w1`, the loss tail, which weighs the smallest returns | `owa_lo` |
| `OrderedWeightsArrayRange` | `w2`, the gain tail, which weighs the largest returns | `owa_hi` |

The gain tail is still held reversed. With no `owa_hi`, the constructor stores the reversal of `owa_lo`. If you give `owa_hi`, give it reversed.

For example, these calls of the last release:

```julia
OrderedWeightsArray(; w = owa_tg)
OrderedWeightsArrayRange(; w1 = owa_cvar, w2 = reverse ∘ owa_wr)
```

are now:

```julia
OrderedWeightsArray(; owa = owa_tg)
OrderedWeightsArrayRange(; owa_lo = owa_cvar, owa_hi = reverse ∘ owa_wr)
```

`OrderedWeightsArray(; w = v)` with a plain vector `v` raises a `TypeError`, because `w` takes a weight type of `StatsBase`.

The positional constructors take the observation weights before the formulation.

| Before | After |
| --- | --- |
| `OrderedWeightsArray(settings, w, alg)` | `OrderedWeightsArray(settings, owa, w, alg)` |
| `OrderedWeightsArrayRange(settings, w1, w2, alg)` | `OrderedWeightsArrayRange(settings, owa_lo, owa_hi, w, alg)` |

## Results that move

**The measures read the observation weights of the prior.** Before, a prior with observation weights did not change these measures. The risk and the optimal weights now move when the prior has weights that are not all equal. With no weights, no result changes.

**The Gini mean difference needs a weight type with a bias correction.** The measure averages over the pairs of distinct observations, and the type of the weights states what a pair is. `OWA_GMD`, and the L-moment of order two, raise an `ArgumentError` for weights of the plain type `StatsBase.Weights` that are not all equal. `StatsBase.eweights` gives that type. Use `StatsBase.aweights(collect(w))`. Weights that hold fewer than two observations raise a `SingularFitError`. In a solve, the fallback chain then runs.

**A sorting network refuses weights that are not all equal.** `SortingNetworkOrderedWeightsArray` raises an `ArgumentError` when the model is built. Use `ExactOrderedWeightsArray`, or the default `ApproximateOrderedWeightsArray`. To keep the unweighted risk of the last release, give the measure equal weights of its own, for example `w = StatsBase.AnalyticWeights(ones(T))` for a sample of `T` observations.

**The figure of `plot_histogram` reads `rw` in two more lines.** The Gini mean difference and the tail Gini read the weights, and their labels no longer say `unweighted`. An `rw` with fewer than two returns of positive weight raises a `SingularFitError`, because the Gini mean difference has no value there.
