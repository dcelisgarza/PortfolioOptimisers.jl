```@meta
Description = "The Cross-Sectional Factor Prior takes any covariance estimator for the correlations of its idiosyncratic returns, and loses the fields t and pdm."
```

# [One slot for the idiosyncratic correlations](@id migration-next-idiosyncratic-covariance-slot)

[`CrossSectionalFactorPrior`](@ref) no longer has the fields `t` and `pdm`. Its field `ce` states the whole rule of the correlations between idiosyncratic returns, and its default is `nothing`.

| Before | Now |
| --- | --- |
| `CrossSectionalFactorPrior(; factors)` | The same call, with the same result |
| `CrossSectionalFactorPrior(; factors, ce)`, with no `t` | `CrossSectionalFactorPrior(; factors)`, with `ce = nothing`: the prior did not read `ce` |
| `CrossSectionalFactorPrior(; factors, t = 0.0)` | `CrossSectionalFactorPrior(; factors)`, with `ce = nothing`: the diagonal |
| `CrossSectionalFactorPrior(; factors, pdm)`, with no `t` | `CrossSectionalFactorPrior(; factors)`: with no `t` the block was diagonal, and `pdm` had nothing to repair |
| `CrossSectionalFactorPrior(; factors, t = 0.5)` | `CrossSectionalFactorPrior(; factors, ce = ThresholdedCovariance(; ce = ExpWeightedCovariance(; centring = PreCentred()), t = 0.5))` |
| `CrossSectionalFactorPrior(; factors, ce, t = 0.5, pdm)` | `CrossSectionalFactorPrior(; factors, ce = ThresholdedCovariance(; ce, t = 0.5, pdm))` |

**A `ce` with no threshold changes meaning.** Before, the prior read `ce` only when `t` was above zero. Now a covariance estimator in `ce` gives the prior a full idiosyncratic covariance. Remove `ce` when you want the diagonal.

**Zero changes meaning.** The old `t = 0` gave the diagonal, which is now `ce = nothing`. The threshold of a [`ThresholdedCovariance`](@ref) also has the default `0.0`, and there it keeps every correlation. So a grid such as `t = [0, 0.2, 0.5]` moved to `ce.t` gives a full matrix at zero with no message.

**Moved paths.** `pe.t` is now `pe.ce.t`, and `pe.pdm` is now `pe.ce.pdm`, also in the keys of a tuning grid. Both paths need a [`ThresholdedCovariance`](@ref) in `ce`. With a threshold, the old `pe.ce` is now `pe.ce.ce`. A grid that keeps the key `pe.ce` replaces the whole [`ThresholdedCovariance`](@ref), so each candidate gives a full matrix with no threshold and no repair, and with no message.

**Calls by position, and saved states.** The positional constructor loses the argument `pdm` after `ce` and the argument `t` after `srep`. The type loses the two parameters of these fields. A state of the prior that an earlier release saved does not load.

**New choices.** [`ThresholdedCovariance`](@ref) is a covariance estimator, so you can also use it outside the prior. [`BlockDiagonalCovariance`](@ref) in `ce` keeps the correlations inside blocks, such as the share classes of one issuer:

```julia
ce = BlockDiagonalCovariance(; group = "issuer", links = nothing, weak = nothing)
CrossSectionalFactorPrior(; factors, ce)
```

Any other covariance estimator gives its correlations with no repair. When that block has no square root, the prior warns and gives the `NaN` estimate. `ThresholdedCovariance(; ce)` keeps the correlations and repairs the block.

**Results that move.** With an estimator in `ce`, the correlation now reads the idiosyncratic returns in the warm-up of the idiosyncratic variance. Before, it left them out, because the prior publishes no variance there. This applies to a `ve` with `centring = PreCentred()`, which the default has. A `ve` with another centring still leaves them out. The numbers move for a sample in which an asset is in its warm-up, which includes the first rows of each sample. With `min_obs = 1` in `ve` they equal the numbers before, up to rounding. The variances, the expected returns and the scenarios do not move. The default prior does not move.

**A panel call with the assets in rows.** `cov`, `cor` and [`covariance_blocks`](@ref) of a [`BlockDiagonalCovariance`](@ref) over an Asset Panel with `dims = 2` now turn the returns before the inner estimator reads them. Before, an inner estimator of your own whose `cov` ignores `dims` gave a matrix over the observations and not over the assets. The call now gives the result of the call with `dims = 1`. This fix asks no change of your code.

**The refusal of a part that does not fold.** [`FoldOnly`](@ref) refuses a `ce` that does not fold, and its message names `ce`, not `t`. A [`BlockDiagonalCovariance`](@ref) does not fold.
