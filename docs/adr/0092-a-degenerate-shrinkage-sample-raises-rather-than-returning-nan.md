---
status: accepted
---

# A degenerate shrinkage sample raises, rather than returning `NaN` or `Inf`

## Context

[#497](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/497), a child of
[#417](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/417), opened on a question the
sweep of [#460](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/460) raised. Three
legal inputs made
[`ShrunkExpectedReturns`](../../src/05_Moments/15_ShrunkExpectedReturns.jl) answer `NaN` or `Inf`
rather than a number or a raise:

```julia
X = randn(StableRNG(987654321), 40, 5) ./ 100

# 1. One asset, JamesStein, GrandMean or VolatilityWeighted.
mean(ShrunkExpectedReturns(; alg = JamesStein()), X[:, 1:1])                              # [NaN]
mean(ShrunkExpectedReturns(; alg = JamesStein(; tgt = VolatilityWeighted())), X[:, 1:1])  # [NaN]

# 2. One asset, BodnarOkhrinParolya, every target.
mean(ShrunkExpectedReturns(; alg = BodnarOkhrinParolya()), X[:, 1:1])                     # [NaN]

# 3. A square returns matrix, BodnarOkhrinParolya.
mean(ShrunkExpectedReturns(; alg = BodnarOkhrinParolya()), X[1:5, :])   # [NaN, NaN, NaN, Inf, NaN]
```

### The cause

Each case is a property of the published closed form, not a translation error. The sweep checked
all nine algorithm-target combinations against hand-computed closed forms and found no
disagreement.

| # | Site | Cause |
| ---: | --- | --- |
| 1 | the `alpha` assignment of the [`JamesStein`](../../src/05_Moments/15_ShrunkExpectedReturns.jl) method | `alpha` divides by `T * dot(mb, mb)`. `GrandMean` and `VolatilityWeighted` both reduce to the sample mean at `N == 1`, so `mb` is the zero vector and the denominator is exactly zero. `alpha` is `-Inf`, and `(1 - alpha) * mu + alpha * b` with `mu == b` is `Inf - Inf`. `MeanSquaredError` never reads the sample mean, so it stays finite. |
| 2 | the `alpha /= u * v - w^2` line of the [`BodnarOkhrinParolya`](../../src/05_Moments/15_ShrunkExpectedReturns.jl) method | `u * v - w^2` is a Cauchy-Schwarz gap in the inner product that `inv(sigma)` induces, so it vanishes exactly when the target is a multiple of the sample mean. At `N == 1` every vector is such a multiple, so the gap is exactly zero under all three targets and `alpha` is `0 / 0`. |
| 3 | the `N / (T - N)` term of the same line | Undefined at `T == N`. The term is positive for `T > N` and negative for `T < N`, so a wide returns matrix silently flips its sign. |

### The two readings

The ticket named both.

 1. **Keep the current behaviour.** A caller who sweeps a grid of universes and drops the `NaN`
    rows today keeps working. The three estimators are exported, so a raise where a number is
    returned today is a behaviour change on public API.
 2. **Guard each degeneracy.** A `NaN` expected-returns vector flows into an optimiser and fails
    far from its cause. Case 3 does not even fail: at `T < N` it produces one finite-looking
    coefficient of the wrong sign, which no caller can detect downstream.

## Decision

**Each degeneracy raises a `DomainError` at its own site.** Reading 2 wins, because the value a
caller receives today is not an answer. Two of the three cases produce a vector that a `NaN` filter
catches, and the third produces one that no filter catches.

Three guards ship, on the `@argcheck` pattern the rest of `src/` uses.

```julia
# JamesStein
mb2 = LinearAlgebra.dot(mb, mb)
@argcheck(!iszero(mb2), DomainError(mb2, "…the $(nameof(typeof(me.alg.tgt))) target equals the sample mean…"))

# BodnarOkhrinParolya, before the coefficients are formed
@argcheck(T > N, DomainError((T, N), "…they need more observations than assets…"))

# BodnarOkhrinParolya, after the three quadratic forms
gap = u * v - w^2
@argcheck(!iszero(gap), DomainError(gap, "…the $(nameof(typeof(me.alg.tgt))) target is a multiple of the sample mean…"))
```

**A `DomainError` is the right error, not an `ArgumentError`.** The input is legal — a returns
matrix of any shape is a well-formed argument. The estimator is not defined on it. That is what
`DomainError` states, and `src/22_Preselection.jl`, `src/06_Detone.jl` and
`src/08_Moments/35_GerberIQCovariance.jl` already use it for the same distinction.

**Each test is exact, not a tolerance.** The three denominators are exactly zero on the degenerate
input, so `iszero` is the whole condition. A near-zero denominator gives a large but finite
coefficient, which is a property of the closed form rather than a degeneracy, and it is documented
under `# Mathematical definition` where it was.

**`T > N` is checked before the coefficients are formed, and the gap after.** The shape guard needs
only `size(X)`, so it fires on a square or wide matrix without solving for `isigma`. The gap guard
needs `u`, `v` and `w`, so it sits after them. A one-asset sample therefore reaches the gap guard,
which is the guard whose message names the cause.

**`BayesStein` gains no guard.** Its denominator is `(N + 2) + T * dot(mb, isigma, mb)`, which is
strictly positive whenever `isigma` is positive semidefinite. It answers a finite vector on all
three degenerate samples.

## Consequences

- **Three exported estimators raise where they returned a number.** That is the whole size of the
  behaviour change, and it is the point of the ADR. A caller who sweeps universes and drops the
  `NaN` rows must catch a `DomainError` instead.
- **No non-degenerate result moves.** Each guard fires on an exact zero or on `T <= N`, so every
  sample that answered a finite vector before answers the same vector, bit for bit.
- **`JamesStein` with `MeanSquaredError` still works at one asset.** That target does not read the
  sample mean, so its denominator is not zero and the first guard does not fire.
- **`BodnarOkhrinParolya` states its own published condition.** `T > N` is the condition the source
  states, and the method now enforces it rather than documenting it.
- **The three docstrings state the raise where a reader looks for it.** Each method gains a
  `# Validation` section, and the sentences that promised a `NaN` or an `Inf` under
  `# Mathematical definition` now name the raise.
- **`test_08_moments.jl` holds the contract.** The sub-testset
  `the degenerate samples the docstrings name`, under `The shrunk expected returns sweep of #460`,
  turns the three `NaN` and `Inf` assertions into `@test_throws DomainError`, pins that the
  one-asset `BodnarOkhrinParolya` raise is the gap guard rather than the shape guard, and adds the
  `T < N` case that returned a finite coefficient of the wrong sign.

## Amendment (2026-12-16)

[#2853](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2853) changes case 1. The guard
raised because the blend was `Inf - Inf`. Since the intensity rules of
[#1784](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1784) landed, the field
`intensity` of `JamesStein` maps the raw intensity, and the default `UnitIntervalIntensity` clamps
it into `[0, 1]`. When the target equals the sample mean, the blend `mu + alpha * (b - mu)` is the
sample mean for every finite `alpha`, so the case has an answer whenever the rule gives a finite
intensity.

**The intensity at a zero distance is the limit of the rule.** Write `c` for the numerator
`N * mean(evals) - 2 * maximum(evals)`. The raw intensity `c / (T * dot(mb, mb))` tends to
`sign(c) * Inf` as the distance tends to zero, and it is zero at every distance when `c` is zero.
The method passes that limit through the rule:

| Rule | `c < 0` (one asset) | `c == 0` | `c > 0` |
| --- | --- | --- | --- |
| `UnitIntervalIntensity` | the sample mean | the sample mean | the sample mean |
| `NonNegativeIntensity` | the sample mean | the sample mean | `DomainError` |
| `nothing` | `DomainError` | the sample mean | `DomainError` |

A finite limit gives the sample mean, and the estimate is continuous there, because the distance of
the blend from the sample mean is `abs(alpha)` times the distance of the target. An infinite limit
gives a blend whose distance from the sample mean is `abs(c) / (T * norm(mb))`, which grows without
a bound as the target nears the sample mean. That estimate has no limit, so the `DomainError` stays,
and its message names the rule.

**An exactly zero covariance gives the sample mean.** At an exactly zero covariance, the intensity
of `JamesStein` and of `BayesStein` has the limit zero under every target and every rule. Both
methods return the sample mean there, before the `VolatilityWeighted` target and the Bayes-Stein
intensity solve against the singular matrix. Before, the solve raised a `SingularException`. A
constant series gives an exactly zero covariance only when the mean of each column is exact, as for
a dyadic value. When a column mean rounds, as it can for `0.03`, the covariance holds entries of the
order of the square of that rounding, so it is not zero, and the solve still raises.
[#2869](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2869) holds that case.

**The two targets that read the sample mean give it exactly when its entries are equal.** The test
of a zero distance is exact, so the target must equal the sample mean exactly where it does so in
exact arithmetic. `GrandMean` and `VolatilityWeighted` are means of the entries of the sample mean,
and a rounded sum can miss a mean of equal entries by a unit in the last place. At one asset, the
`VolatilityWeighted` quotient `(s * mu) / s` missed `mu` on about one sample in ten. `intensity =
nothing` then returned a value of the order of `1e13` in place of its raise, and the gap guard of
`BodnarOkhrinParolya` let a finite value through. Equal means of several assets, as for identical
columns, missed it under `GrandMean` too: `mean(fill(0.1, 3))` is `0.10000000000000002`. There
`intensity = nothing` returned a large value, and `BodnarOkhrinParolya` with `GrandMean` a finite
one, in place of the raise. Both targets now return the common entry when every entry of the sample
mean is equal. That costs one pass over the means, which stops at the first unequal entry, and it
moves no other result.

**A zero numerator passes through the rule.** Where the numerator is zero, the raw intensity is
zero at every distance, so the method passes zero to the rule, as it passes every other intensity.
A user rule that maps zero to a value that is not finite therefore raises at a zero distance.

**Cases 2 and 3 stay.** The `BodnarOkhrinParolya` coefficients have no clamp. When the target is a
multiple of the sample mean, the coefficient of the sample mean tends to `-Inf`, and the estimate
grows without a bound as the gap closes, so the gap guard keeps its raise. `T > N` is the published
condition of the estimator. The clipped weight of `SteinShrinkage` with `BodnarOkhrinParolya`
returns one when the spanned part equals the factor mean, where every weight gives the same blend,
as its `JamesStein` method does. The maintainer ruled the other multiples on
[#2866](https://github.com/dcelisgarza/PortfolioOptimisers.jl/pull/2866) (2026-12-16). At a factor
covariance of rank two or more, another multiple gives the weight zero: the gap closes from above,
and the numerator tends to `-K v / (T - K)`, so the clipped weight tends to zero from every
direction. A factor mean that is zero in the metric of the factor covariance, `W' mu == 0`, gives
the gap zero, and a spanned part that is not zero in that metric gets the weight zero by the same
limit. A gap that rounds below zero takes the same weight, because the gap is never negative in
exact arithmetic. Before, such a gap gave the weight one. Below rank two, the spanned part and
the factor mean lie on one line through the origin in the metric of the factor covariance, and
at rank zero every spanned part is zero in that metric. So no fit near either has a weight, and
the rule raises a cause of its own, which the prior reads to return the `NaN` estimate. At rank
one or more, a spanned part of zero keeps its raise
([#2865](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2865)).

Every non-degenerate result stays the same, bit for bit. A sample whose means are all equal can
move by a unit in the last place, to the exact value.

## Amendment (2026-12-22)

[#2865](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2865) and
[#2870](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2870) change case 2.

**A target of zero gives the minimiser of the loss.** The maintainer ruled this on #2865
(2026-12-18). With `c = N / (T - N)`, the two coefficients of `BodnarOkhrinParolya` minimise the
sample estimate of the quadratic loss, up to a positive factor and a constant term:

```text
L(alpha, beta) = alpha^2 u - 2 alpha (u - c) + 2 alpha beta w - 2 beta w + beta^2 v
```

At a target of zero, `v = w = 0`, so `beta` has no effect, and the loss in `alpha` alone has the
one minimiser `alpha = 1 - c / u`. The `mean` returns `alpha * mu`. The method of `SteinShrinkage`
returns `clamp(1 - (K / (T - K)) / u, 0, 1)`, which is the minimiser over `[0, 1]`, because the loss
is convex. So a `CrossSectionalFactorPrior` with no Return Forecast Estimator, whose spanned part is
zero, takes this rule, at every rank of one or more. No source states this case. The estimate is not
continuous there: near a target of zero the coefficient depends on the direction of the target, and
not on its size. The test of a target of zero is exact.

**A sample mean of zero keeps the raise.** There `u = 0` too, and the loss `2 alpha c` has no lower
bound, so there is no minimiser. Near it the correction `c mu / u` has the size `c / sqrt(u)`
in the metric of `inv(sigma)`, which grows without a bound. This is the reason that keeps the raise of
`JamesStein` with `intensity = nothing` at a zero distance. `SteinShrinkage` has a clip, so it
returns the minimiser over `[0, 1]`, which is zero. When the factor mean is zero itself, it is equal
to the target, and the weight is one, as at every target equal to the factor mean.

**The gap is the square of a residual, and not a difference of products.** `u v` and `w^2` round
apart at a target that is a multiple of the sample mean and not the mean itself. So at one asset
under `MeanSquaredError`, 1228 of the 2000 samples of #2870 returned a value in place of the raise.
Both methods now read the residual `r` of the projection of the sample mean onto the line of the target, and
`q = r' inv(sigma) r`, which is `(u v - w^2) / v`. The estimate is `mu - (c / q) r`, and the weight
of `SteinShrinkage` is `1 - (K / (T - K)) / q`. In the `mean`, every target holds one value at every
asset. The projection is thus the `VolatilityWeighted` mean, which is exact when the entries of the
sample mean are equal, so `r` and `q` are exactly zero there. At a target of zero, nothing is
projected out, so the same expression gives the rule above.

The other form, a raise at `N == 1` before the gap, was not taken. It leaves the equal means of
several assets under `MeanSquaredError`, and the digits that the difference loses near a multiple:
at means that differ by about `1e-6` around `0.05`, the largest relative error of the estimate fell
from `4e-6` to `3e-11`.

**Equal means that round apart get one value first.** The checks stay exact. But the computed means
of several assets can differ in the last digits when the means are equal in exact arithmetic.
Each column sum rounds on its own. The residual is then that rounding, and the estimate is
its reciprocal. Under the residual alone, 185 of 200 samples of three permuted columns of 40 rows
returned a value, up to `2e14`. So `settle_equal_means` gives one value to means that differ by no more than their rounding,
before the checks of the three algorithms read them. `JamesStein` with a rule that keeps an infinite
limit had the same defect.

The bound is measured, and not chosen. The rounding is the distance between the computed mean and
the mean of the same data in the next wider type (`widened_sample_mean`), and the means get one
value when the wide means differ by no more than the largest such distance. The other bound, the worst
case `T u mean(abs, x)` with the unit roundoff `u`, holds for every order of a sum, but the rounding
of a real mean is 1 to 5 of `u mean(abs, x)`. That bound thus raised on 200 of 200 samples whose means
differ by 100 of them at 500 rows, where the estimate has a relative error of 0.4 %. The wide mean
costs a second fit of the mean, so a first test on the norm of the data skips it when the means
differ by more than three times the worst case. That test changes no result.

The library measures the rounding of a mean that `SimpleExpectedReturns` takes from the data, also
inside `ExcessExpectedReturns` and `WindowedExpectedReturns`. A stated mean is exact as it is. The
other estimators go through steps that have no wide form, and their means must be equal bit for bit.

**A non-finite sample mean gives `NaN` at every asset** in the three algorithms, as a non-finite
covariance does. The targets that read the mean raised a bare `ArgumentError` there.

**Results move at the last bits.** On a sample that is not near a multiple, the largest relative
difference between the two forms is of the order of `1e-15`, and the new form is the nearer to the
exact value. The change of the formula is the cause.
