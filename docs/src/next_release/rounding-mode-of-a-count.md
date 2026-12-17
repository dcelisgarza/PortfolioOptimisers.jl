```@meta
Description = "Migration: each reader that rounds a fraction, a quantile or a real number to a count takes a RoundingMode, with the default RoundNearestTiesUp."
```

# [A count rounds by a rounding field](@id migration-next-rounding-mode-of-a-count)

Before, each reader that turned a fraction, a quantile or a real number into a count rounded by a fixed rule. The tails of a `RankRule` rounded to the nearest count, and an exact half rounded up. Every other reader rounded the product or the real number with `round`, which sends an exact half to the even count: a fraction of a set, a quantile of hops, the default delay of the Gerber IQ decay, the default warm-up counts of the exponentially weighted estimators, the power ``N^{p}`` of `PowerSubsetSize` and the bin count of `FreedmanDiaconis`, `Scott` and `HacineGharbiRavier`. A product that lands just below a half, such as `0.575 * 100 = 57.49999999999999`, rounded down.

Now each of these readers takes a `rounding` field, a `RoundingMode`, with the default `RoundNearestTiesUp`, so every count of the library rounds by one rule. The default gives the same counts as before, except at an exact half, which now rounds up: `FractionOf(0.5)` of 5 assets gives 3 and not 2, and `PowerSubsetSize(; p = 0.6609640474436812)` on 4 assets, where `4^p` is `2.5`, gives 3 and not 2. `RoundDown` gives the floor, `RoundUp` the ceiling, and `RoundNearest` sends an exact half to the even count. A fraction of a set rounds exactly in every mode, so the product `0.575 * 100 = 57.49999999999999` does not hide a half.

| Type | What `rounding` rounds |
| --- | --- |
| `ActiveAssetsUncertaintyAlgorithm` | the `FractionOf` of `active`, to a count of assets or of long and short pairs |
| `HopCount` | the quantile of the hop separations of a `FractionOf` budget |
| `MultipleRandomised` | a `FractionOf` in `subset_size` or `window_size`, and a `SubsetSizeEstimator` or a `WindowSizeEstimator` there receives it |
| `SubsetResampling` | a `FractionOf` in `subset_size`, and a `SubsetSizeEstimator` there receives it |
| `ExpGerberIQDecay` | the default delay of `e = nothing` |
| `FreedmanDiaconis`, `Scott`, `HacineGharbiRavier` | the bin count of a pair |
| `RankRule` | a `FractionOf` in `best` or `worst` |

`PowerSubsetSize` has no field of its own. It reads the `rounding` of its owner, `SubsetResampling` or `MultipleRandomised`, which `get_subset_size` passes to it. `Knuth` rounds its bin count to the nearest whole number, because its quotient of the range and the width is a whole number up to the last bit.

`ExpWeightedExpectedReturns`, `ExpWeightedVariance`, `ExpWeightedCovariance`, `RegimeAdjustedExpWeightedVariance` and `RegimeAdjustedExpWeightedCovariance` take `rounding` as the last argument of the positional constructor and as a keyword, with the default `RoundNearestTiesUp`. It is not a field. `min_obs` and `regime_min_obs` default to `nothing`, and the constructor turns `nothing` into the warm-up: the half-life of the decay, or half of it, rounded by `rounding`. The resolved count is the field, so `ExpWeightedVariance().min_obs` is still `40`. A stated count does not read `rounding`.

The changes that a call can meet:

- **A positional constructor takes one more argument.** `ActiveAssetsUncertaintyAlgorithm(active)` is now `ActiveAssetsUncertaintyAlgorithm(active, rounding)`, `ExpGerberIQDecay(e, y)` is now `ExpGerberIQDecay(e, y, rounding)`, and `RankRule(best, worst, action)` is now `RankRule(best, worst, action, rounding)`. The positional `MultipleRandomised` and `SubsetResampling` take `rounding` after `seed`. The keyword constructors take `rounding` with its default, so a keyword call does not change. `HopCount(n)` keeps its form, and takes `rounding` as an optional second argument.
- **`gerber_iq_eps` takes the mode as a third argument.** Call `gerber_iq_eps(nothing, X, RoundNearestTiesUp)` for the default delay. A `GerberIQEpsilonEstimator` implements `gerber_iq_eps(e, X, rounding)` in place of `gerber_iq_eps(e, X)`, and receives the `rounding` of its `ExpGerberIQDecay`. A delay estimator that does not round ignores it.
- **A `SubsetSizeEstimator` takes the mode as a second argument.** A subtype implements `(s::MySubsetSize)(rd, rounding::RoundingMode)` in place of `(s::MySubsetSize)(rd)`, and receives the `rounding` of its owner. A subtype that does not round ignores it, and a subtype that keeps only the old call raises an `ArgumentError` that names it. A plain function in `subset_size` keeps the form `f(rd)`. `PowerSubsetSize()(rd)` still works, with the default `RoundNearestTiesUp`.
- **A `WindowSizeEstimator` takes the mode as a second argument.** A subtype implements `(w::MyWindowSize)(rd, rounding::RoundingMode)` in place of `(w::MyWindowSize)(rd)`, and receives the `rounding` of its `MultipleRandomised`. A subtype that does not round ignores it, and a subtype that keeps only the old call raises an `ArgumentError` that names it. A plain function in `window_size` keeps the form `f(rd)`.
- **A `BinWidthBins` rule can state its mode.** `calc_num_bins` rounds the quotient of the range and the width by `bin_rounding(bins)`, whose fallback is `RoundNearestTiesUp`. A rule of your own with a `rounding` field adds `bin_rounding(bins::MyWidth) = bins.rounding`. `FreedmanDiaconis()`, `Scott()` and `HacineGharbiRavier()` keep their form, and a positional call takes the mode: `Scott(RoundDown)`.
- **The positional warm-up estimators take `nothing`.** `ExpWeightedVariance(decay, nothing, centring, cache)` takes the default warm-up, where it raised before. A positional call that states the count does not change.
- **A printed estimator shows the field.** The REPL form of each type in the table has one more line, `rounding`.
