```@meta
Description = "A mix of books gives no weight to an asset that a member excludes, under a Euclidean or a threshold finaliser too."
```

# [A mix keeps an asset out when a member excludes it](@id migration-next-mix-excludes-an-asset)

A member of a [`Stacking`](@ref) or a [`Blend`](@ref) can hold an asset with a risk of exactly zero. Its book is then one weight and zeros, and the member keeps the ratios of the zeros for the mix. A member with an upper bound of zero or a threshold on another asset lost these ratios under some finalisers. The mix then read all zeros alike, and gave a weight to the asset that the member excludes.

**Weights that move.** The mix now gives that asset no weight under these finalisers of the member:

- [`EuclideanWeightFinaliser`](@ref), and [`EntropicWeightFinaliser`](@ref) under a negative lower bound.
- [`ThresholdWeightFinaliser`](@ref), with each rule of the library in `wr`, or `nothing`.
- [`JuMPWeightFinaliser`](@ref) with no slot, and with a [`EuclideanProjection`](@ref) or an [`AbsoluteWeightDeviation`](@ref).

One member with the variances `[1, 3, 0]`, `sq = true` and an upper bound of zero on the first asset, in a mix that caps the third asset at `0.2`:

| Before | Now |
| --- | --- |
| `[0.4, 0.4, 0.2]` | `[0, 0.8, 0.2]` |

**Mixes that do not change.** These members give the weights of the last release:

- A [`JuMPWeightFinaliser`](@ref) with a slot or with a [`GramProjection`](@ref).
- A [`ThresholdWeightFinaliser`](@ref) whose rule is a function or a rule of your own.
- A Euclidean projection of a book with two weights or more, when one of them is on its bound. The same holds for a threshold finaliser with an [`AssetRedistribution`](@ref), or with an [`EvenRedistribution`](@ref) of `rtol = 0`.

Set an upper bound of zero on the mix to keep the asset out there.
