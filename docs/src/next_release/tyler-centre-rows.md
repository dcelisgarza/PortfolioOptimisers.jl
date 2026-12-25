```@meta
Description = "A Tyler fit leaves an observation at the centre out of its bound and its sample size, and it refuses a sample that does not fix one location and one shape."
```

# [An observation at the centre of a Tyler fit](@id migration-next-tyler-centre-rows)

An observation at the centre has no direction, so the shape of a `TylerCovariance` does not read it. A day with no return about a centre of zero is such an observation. Three readers of the same fit counted it. They now read the observations away from the centre alone. The fit with the joint location also refuses a window that does not fix one location and one shape. A fit about a fixed centre with no observation at the centre keeps every bit of its result. So does a joint fit over `p + 3` different observations of `p` assets or more, when no observation lies at its location or near it.

**This fit now has an answer.** The largest weight on an observation at the centre no longer refuses the fit:

```julia
w = pweights([10.0; ones(19)])
X = [zeros(1, 5); randn(19, 5)]
cov(TylerCovariance(; w), X; mean = zeros(1, 5))
```

**So does this one, with the joint location.** A joint location can lie on one heavy observation. The default fit refused each sample in which one observation held more than `1/(p + 1)` of the weight. It now gives the fit of the sample that repeats that observation, as the field `w` states for `StatsBase.FrequencyWeights`:

```julia
w = fweights([5; ones(Int, 19)])
cov(TylerCovariance(; w), X)
```

- When the other observations do not hold the heavy one in balance, no such fit exists. The fit then raises a `SingularFitError` after its iterations, in place of the `DomainError` before them. Weights that no location admits still raise the `DomainError`.
- A fixed intensity of `PenalisedShrinkage` follows the same rule. The `DomainError` names two bounds: the smallest one of any location, and the one of a location on no observation.
- `ConditionNumberIntensity` with `PenalisedShrinkage` and unequal weights can give a smaller intensity under `ClimbJointFit()`, the default, and `BisectJointFit()`. Its search started at the bound of a location on no observation. It now starts at the smallest bound of any location, and gives the intensity of the repeated observations. With one observation of weight 10 beside 19 others of five assets, it gave 0.62, and it gives 0. Exponential weights with a large decay can move too.
- One asset with an observation of more than half of the weight has a smaller intensity too. Its covariance does not change.
- Equal observations count as one here too. With a run of equal observations that the others do not hold in balance, the iterations can stop before they converge. The fit gave that last iterate with a warning. It now raises a `SingularFitError` when the weight of the run admits no fit, as the frequency weight does.

**The joint location is on an observation, or it is off it.** The fit reads this from the balance of the other observations, and not from a distance alone.

- When the location is an observation, `mu` equals that observation. The iterations left it a small distance away, up to 0.01 % of the median distance in `Float64` and 1.9 % in `Float32`. The location thus moves by less than that distance, and the covariance with it.
- When the location is only near an observation, the fit keeps the observation. In `Float32`, `TylerCovariance()`, and one with a shrinkage such as `PenalisedShrinkage`, refused some long windows of two or three assets for this reason, such as 18 of 300 windows of 1,000 observations of two assets. It fits them now. On other windows it left the observation out, and the covariance moves toward the one of `Float64`, by up to 2 % on 100 observations of two assets.
- A small `iters` raised a `SingularFitError` on some of these windows, because an observation was near the last location. When the location reached no observation, it now gives the last iterate with the warning of `iters`, as on other windows.
- Two heavy observations can be near each other and not be equal, such as two rows of weight 10 at `1e-6` of the median distance beside 19 others. When no location holds, the iterations go from one row to the other. The fit left both rows out with no message, and its covariance could be near zero. It now raises a `SingularFitError`. Give the two rows the same value to count them as one.
- With one asset and no weights, the location is the median, as before.
- With unequal weights, equal observations that are half of the window or more could stay in the fit when the location was on them. The covariance now is the one of a single observation with their total weight, or the fit raises.

**A window on which one line or plane holds too many days now raises.** With the joint location on it, a line can hold at most `1/p` of the observations of `p` assets, and a plane at most `2/p`. An example is a window of three assets on which one asset alone moves on 40 % of the days:

```julia
X = 0.01 .* randn(60, 3)
X[1:24, 2:3] .= 0
cov(TylerCovariance(), X)
```

- Most such windows have no fit. The fit left out the days near its location, and gave a covariance of the usual size with no message. That covariance solves no equation of the fit. It now raises a `SingularFitError`. In 1,152 windows of three to eight assets, with 0.9 to 1.4 times this limit on a line or a plane, 37 raised before and 325 raise now. A long run finds no fit on any of them.
- `PenalisedShrinkage` follows the same rule. An intensity `rho` raises the limit by the factor `1 / (1 - rho)`. `TraceNormalisedShrinkage` with a positive intensity has no limit.
- The limit is exact for a location on the line. With its location off the line, a window can have a fit above the limit, and the fit returns it.
- The unit of an asset does not change which observations count as near the location.
- The rule reads a window with an observation near the last location. It reads the last shape of iterations that did not converge too, so some windows that gave the warning of `iters` now raise. With a small `iters`, this can also refuse a window that has a fit. The error names the field, and a larger `iters` finds the fit.
- With no observation near the last location, the fit can still give a volatility near zero, in most cases with the warning of `iters`. One asset of two with no return on more than half of the days gives either result.

Use `shr = TylerShrinkage()`, or remove the assets that do not trade.

The scale of the covariance still counts every observation. With no shrinkage and no `ve`, it is the weighted median of all the squared distances, and an observation at the centre has the distance zero. The observations at the centre thus lower the covariance. With about half of the weight at the centre or more, the scale is zero, and the fit raises a `SingularFitError` that names this cause. It also raises when that weight lies on a few observations nearer to the location than the fit resolves, such as two heavy observations `1e-9` apart. It returned a covariance near zero there. Set `ve`, or use a shrinkage, for such a sample.

**A default fit on a short window now raises.** This is the change that you are most likely to meet. `TylerCovariance()` has no shrinkage and the joint location, `me = nothing`. On a window of `p + 1` or `p + 2` observations of `p` assets, it returned a covariance that depended on the start of its iterations. Another start gave a covariance 30 % to 40 % away in a typical case.

- With `p + 1` observations of positive weight, no location and no shape is unique. The fit raises a `DomainError` before it starts, as it did with `p` observations.
- With `p + 2` observations, the fit is unique only when its location lies on one of them. Otherwise it raises a `SingularFitError`. In 200 normal windows, 183 raise. With unequal weights, it can also raise when such a fit exists.
- Equal observations count as one. A long window of `p + 2` different observations thus follows the same rule.
- When the location lies on an observation, the others must fix the shape, as about a fixed centre below. On some short windows, the fit also left out an observation far from its location, and returned a wrong covariance with no message. It now leaves out the observations at the location alone, or raises.

Use `shr = TylerShrinkage()` or a longer window. A fixed centre, such as `me = MedianExpectedReturns()`, fits when more than `p` observations lie away from it.

**A fit about a fixed centre now raises a `SingularFitError` on some windows.** With no shrinkage, the observations away from the centre must number more than the assets `p`, and none of them can hold `1/p` of their weight or more. The fit counted the observations at the centre too, and returned a shape that does not exist or is not unique:

- With exactly `p` observations away from the centre and equal weights, the shape depended on the start of the iterations.
- With one heavy observation away from the centre, the covariance was almost singular.

Use `shr = TylerShrinkage()` or a longer window.

A prior over the estimator gives its `NaN` estimate with a warning, where it gave these numbers. `Covariance(; ce = TylerCovariance(), alg = SemiMoment())` reads the days with a negative return alone, so it raises when `p` days or fewer have one. An `SCovariance` or an `MMCovariance` with `RobustStartS(; ce = TylerCovariance())`, and a `RobustExpectedReturns(; ce = TylerCovariance())`, raise with the fit that they read.

**These numbers move**, on a sample with observations at the centre:

- The intensity of `SphericityIntensity`, `OracleIntensity` and `AsymptoticIntensity` in a `TylerShrinkage`. Their sample size counts the other observations. With no weights or with frequency weights it falls, so the intensity rises. With probability or analytic weights, a heavy observation at the centre made the effective count too small, and the intensity falls.
- The intensity of `SphericityIntensity` in a `MinimumCovarianceDeterminantShrinkage`, for the same reason. About a fixed centre, the count of the subset leaves out its observations at the centre too, so the intensity rises.
- The intensity of `ConditionNumberIntensity` with `PenalisedShrinkage`, whose search starts at the bound.
- The fit of `ConditionNumberIntensity`, the default `joint_fit = ClimbJointFit()` included, with the joint location on some short windows. These are mostly windows of `p + 1` or `p + 2` observations. The rule kept the intensity zero, where the joint fit is not unique.
  - `ClimbJointFit()` now gives a small positive intensity, with its `@info`.
  - `BisectJointFit()` now gives a small positive intensity.
  - `FixPilotCentre()` now gives the fit at the coordinatewise median, with its `@info`.
  - `joint_fit = nothing` now raises a `SingularFitError`. Use one of the three rules.

**These errors change.**

- Weights such as `[10, 1, 1, 1, 1]` on three assets, with a fixed centre, admit a shape only when the heavy observation lies at the centre. When it does not, the fit raises a `SingularFitError` in place of a `DomainError`. The fit raises it after it computes the centre.
- A fixed intensity of zero in a `TylerShrinkage` meets the conditions of a fit with no shrinkage.
- With the joint location on observations, a fixed intensity meets the bound of the other observations. Below it, the fit gave a warning or an almost singular covariance, and it now raises a `SingularFitError`.
- With `PenalisedShrinkage`, a fixed intensity at or below the bound of the observations away from the centre raises a `SingularFitError`. Many observations at the centre raise that bound.
- The `DomainError` of a fixed intensity with unequal weights names two bounds: the smallest one of any fixed centre, and the one with no observation at the centre.

The readers of the estimator treat a `SingularFitError` as a failed fit of the window, where a `DomainError` of the fit stopped the run. A prior gives its `NaN` estimate, as before. An optimisation over a fold records a failed fold and runs its fallback. An asset selection keeps every asset, with a warning.
