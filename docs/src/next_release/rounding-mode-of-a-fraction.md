```@meta
Description = "A FractionOf states its own rounding mode, and RankRule, MultipleRandomised and SubsetResampling lose their rounding field."
```

# [A fraction states its rounding mode](@id migration-next-rounding-mode-of-a-fraction)

[`FractionOf`](@ref) has a second field, `rounding`. It is a `RoundingMode`, or `nothing`, the default, for the direction of the field that takes the fraction. So `FractionOf(0.25)` and a plain `0.25` give the same counts as before, and `FractionOf(0.25; rounding = RoundUp)` states a mode.

Before, [`RankRule`](@ref), [`MultipleRandomised`](@ref) and [`SubsetResampling`](@ref) held a `rounding` field for the fractions in their other fields. Now they have no such field, and the keyword raises a `MethodError`. State the mode in the fraction:

| Before | Now |
| --- | --- |
| `RankRule(; best = 0.2, rounding = RoundDown)` | `RankRule(; best = FractionOf(0.2; rounding = RoundDown))` |
| `RankRule(; best = 0.2, worst = 0.1, rounding = RoundDown)` | State the mode in each fraction. The two can now differ. |
| `MultipleRandomised(cv; subset_size = 0.5, window_size = 0.8, rounding = RoundDown)` | State the mode in each fraction. |
| `SubsetResampling(; opt, subset_size = 0.5, rounding = RoundDown)` | `SubsetResampling(; opt, subset_size = FractionOf(0.5; rounding = RoundDown))` |
| `x.rounding` of one of the three | `x.best.rounding`, `x.worst.rounding`, `x.subset_size.rounding` or `x.window_size.rounding`, which is `nothing` for a fraction that states no mode |

The positional constructors take one argument less: `RankRule(best, worst, action)`, and `MultipleRandomised` and `SubsetResampling` with no `rounding` after `seed`. A call that sets no `rounding` needs no change. A `CountOf`, and an estimator or a function that computes a size, never read the field.

[`ActiveAssetsUncertaintyAlgorithm`](@ref) and [`HopCount`](@ref) keep their `rounding` field. A mode that the fraction states wins over the field of `ActiveAssetsUncertaintyAlgorithm`. `HopCount` rounds a quantile of the hop separations and not a fraction of a set, so it reads its own field alone.

The type of a fraction has two parameters, so `FractionOf{Float64}` is no longer a concrete type. A method on `::FractionOf` or `::FractionOf{Float64}` still matches.

## The odd count of long and short pairs

An odd `CountOf` in `active` of [`ActiveAssetsUncertaintyAlgorithm`](@ref) states a half number of pairs in a long and short set. Before, it always rounded down, and the equal fraction rounded by the `rounding` field. Now both read the field, whose default rounds a half up. With 10 assets, `CountOf(7)` gives 4 pairs and not 3, as `FractionOf(0.7)` does. To keep the old number, state the even count below it, or `rounding = RoundDown`.
