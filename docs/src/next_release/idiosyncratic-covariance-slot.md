```@meta
Description = "The Cross-Sectional Factor Prior takes any covariance estimator for the correlations of its idiosyncratic returns, and loses the fields t and pdm."
```

# [One slot for the idiosyncratic correlations](@id migration-next-idiosyncratic-covariance-slot)

[`CrossSectionalFactorPrior`](@ref) no longer has the fields `t` and `pdm`. Its field `ce` states the whole rule of the correlations between idiosyncratic returns, and its default is `nothing`.

| Before | Now |
| --- | --- |
| `CrossSectionalFactorPrior(; factors)` | The same call, with the same result |
| `CrossSectionalFactorPrior(; factors, ce)`, where `t` is zero | `CrossSectionalFactorPrior(; factors)`: the prior did not read `ce` |
| `CrossSectionalFactorPrior(; factors, t = 0.5)` | `CrossSectionalFactorPrior(; factors, ce = ThresholdedCovariance(; ce = ExpWeightedCovariance(; centring = PreCentred()), t = 0.5))` |
| `CrossSectionalFactorPrior(; factors, ce, t = 0.5, pdm)` | `CrossSectionalFactorPrior(; factors, ce = ThresholdedCovariance(; ce, t = 0.5, pdm))` |

**A `ce` with no threshold changes meaning.** Before, the prior read `ce` only when `t` was above zero. Now a covariance estimator in `ce` gives the prior a full idiosyncratic covariance. Remove `ce` when you want the diagonal.

**New choices.** [`ThresholdedCovariance`](@ref) is a covariance estimator, so you can also use it outside the prior. [`BlockDiagonalCovariance`](@ref) in `ce` keeps the correlations inside blocks, such as the share classes of one issuer:

```julia
ce = BlockDiagonalCovariance(; group = "issuer", links = nothing, weak = nothing)
CrossSectionalFactorPrior(; factors, ce)
```

Any other covariance estimator gives its correlations with no repair. The prior raises a [`SingularFitError`](@ref) when that block has no square root. `ThresholdedCovariance(; ce, t = 0)` keeps the correlations and repairs the block.

**Results that move.** With an estimator in `ce`, the correlation now reads the idiosyncratic returns in the warm-up of the idiosyncratic variance. Before, it left them out, because the prior publishes no variance there. The numbers move for a sample in which an asset is in its warm-up, which includes the first rows of each sample. With `min_obs = 1` in `ve` they equal the numbers before, up to rounding. The variances, the expected returns and the scenarios do not move. The default prior does not move.

**The refusal of a part that does not fold.** [`FoldOnly`](@ref) refuses a `ce` that does not fold, and its message names `ce`, not `t`. A [`BlockDiagonalCovariance`](@ref) does not fold.
