```@meta
Description = "A factor prior whose factor prior has a horizon gives asset moments over that horizon, and the uncertainty sets follow the horizon of the prior."
```

# [The horizon of a factor prior](@id migration-next-factor-prior-horizon)

**The moments of a factor prior with a horizon move.** `EmpiricalPrior(; horizon = h)` gives moments over `h` periods. Inside a factor prior it gave the factor moments over `h` periods, and the intercept and the residual variance stayed over one period. The variance of an asset was too small, by a factor of about three over a month and over a year in a model where the residual holds two thirds of the variance. Now `FactorPrior`, `FactorBlackLittermanPrior`, `BayesianBlackLittermanPrior`, `AugmentedBlackLittermanPrior` and `CrossSectionalFactorPrior` lift the factor moments over one period, and compound the asset moments to `h` periods. The answer is exact when the periods are independent. A prior with no horizon does not move.

**The new field `horizon_lift` states the rule.** The default is `CompoundedHorizonLift()`. Write `horizon_lift = ScaledHorizonLift()` to multiply the intercept and the residual block by the horizon instead, which is the first-order form. It is close for a short horizon, and its error grows with the horizon. A call of a factor prior constructor by position needs the new argument. In each type it stands before `ex` or `cache`.

**A `LowOrderPrior` states its horizon.** The new last field `horizon` holds the number of periods that `mu` and `sigma` describe, or `nothing` for one period of the data. The scenarios `X` and the loadings block `rr` always describe one period. So `mu == rr.M * f_pr.mu + rr.b` holds only when `horizon` is `nothing`. A `LowOrderPrior` that you build with a factor prior result `f_pr` needs the `horizon` of `f_pr`, and refuses another one.

**An `AugmentedBlackLittermanPrior` refuses two horizons.** Its two priors `a_pe` and `f_pe` share one joint covariance, so both need the same `horizon`, or none.

**The uncertainty sets of the mean follow the horizon.** An error of the mean over `h` periods is about `h` times the error over one period. The mean set of a `NormalUncertaintySet` grew with the square root of `h`, and is now wider. The draws of an `ARCHUncertaintySet` described one period around a centre over `h` periods, and now each draw is compounded. An `OrthogonalUncertaintySet` reads the residual block over the horizon. A set over a prior with no horizon does not move.

**Entropy pooling and the calibration rules read one period.** The scenarios of a prior with a horizon describe one period. A `prior(...)` reference of an entropy pooling view, and each moment that a stage holds, now read the one-period image of the moments. Before, they read the moments over the horizon, so the solve raised, or moved the posterior by a large factor. A number in a view keeps its meaning. `RadialTailDecay` and the radius rules of a robust measure read the same image.

**The target of a moment measure describes one period.** A `LowOrderMoment` and a `HighOrderMoment` with no `mu` take the mean of the prior as the target of the scenarios. Over a prior with a horizon, they now take its one-period image. Before, a mean over 252 periods stood beside returns of one period, so almost every return was below the target.

**A horizon that has no value gives the `NaN` estimate.** Over a very long horizon a moment can be larger than the largest number of its type. `EmpiricalPrior` gave `Inf` with no message, and now it warns and prices no asset, so a solve runs its fallback chain. A view that moves a mean over the horizon to a loss of the whole investment does the same in a factor prior.

**A factor attribution of a prior with a horizon describes one period.** Compounding is not additive, so the parts of a variance over `h` periods have no sum. `factor_attribution(w, pr)` takes the moments of `pr` to one period, and `ppy` scales the answer as before. The share of the residual no longer goes to zero with the horizon.
