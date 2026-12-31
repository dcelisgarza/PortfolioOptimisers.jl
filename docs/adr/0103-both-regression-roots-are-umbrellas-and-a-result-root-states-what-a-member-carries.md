---
status: accepted
---

# Both regression roots are umbrellas, and a result root states what a member carries

## Context

The library's regression family fits **one model per asset over the observations**.
`AbstractRegressionEstimator` has two members, `StepwiseRegression` and
`DimensionReductionRegression`, and both return a `Regression(M, L, b)` whose loadings matrix `M`
carries one row per asset.

A cross-sectional factor prior needs the transpose of that operation: **one model per observation
across the assets**. The design is a three-dimensional tensor, `observations × assets × factors`,
the target is a matrix of returns, the weights are a matrix of the same shape, and the answer is a
factor-return matrix, a residual matrix and a count of the assets that entered each fit.

[Issue #648](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/648) decided the shape and
[issue #679](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/679) built it. Both sit
under map [#643](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/643), whose governing
rule is that every decision must reproduce the oracle, and may only **add**
capability or **simplify** the design.

Four facts about the library decided the shape.

 1. **Thirty-three sites bind the two roots outside their own file**, and every one of the result
    bounds reads `rr.M`. A plain subtype of the old root would have matched them at once, and every
    one of them would have accepted a value it cannot run.
 2. **One asset index cannot serve both results.** `port_opt_view(re::Regression, i)` takes `i` as
    an asset index and slices the **rows** of `M`. A residual matrix is `observations × assets`, so
    the same index slices its **columns**.
 3. **`regression(re::Regression, args...)` is a greedy passthrough.** It returns its first
    argument for any trailing arguments, so a four-argument `regression` method placed beside it
    would return a loadings result silently instead of raising.
 4. **The fitting geometry and the payload part company.** A root can state how a member was
    fitted, or what a member carries, and the first version of this decision stated both at once:
    a result was "fitted per asset over the observations" **and** "carries the loadings matrix
    `M`". [Issue #649](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/649) found a
    member that meets one criterion and not the other. `CrossSectionalFactorModel` is fitted per
    observation across the assets **and** carries `M`, so under the paired criteria it belonged to
    neither child.

## Decision

### Each root gains two children, and the concrete types re-parent

```julia
abstract type AbstractRegressionEstimator <: AbstractEstimator end                    # umbrella
abstract type AbstractTimeSeriesRegressionEstimator     <: AbstractRegressionEstimator end
abstract type AbstractCrossSectionalRegressionEstimator <: AbstractRegressionEstimator end

abstract type AbstractRegressionResult <: AbstractResult end                          # umbrella
abstract type AbstractLoadingsRegressionResult       <: AbstractRegressionResult end
abstract type AbstractCrossSectionalRegressionResult <: AbstractRegressionResult end
```

`StepwiseRegression` and `DimensionReductionRegression` become time-series estimators, and
`Regression` becomes a loadings result. The umbrella declares **no** interface of its own: the
`# Interfaces` section moved down to each child, because the two families answer different verbs.

None of the four is exported, per `CLAUDE.md`.

### An estimator root states its geometry, and a result root states its payload

Fact 4 forces the two sides apart, and each side takes the criterion its consumers bind.

An estimator carries no payload, so it is named by the verb it answers and the geometry that verb
fits. `AbstractTimeSeriesRegressionEstimator` fits one model per asset over the observations and
answers `regression`. `AbstractCrossSectionalRegressionEstimator` fits one model per observation
across the assets and answers `cross_sectional_regression`.

A result carries a payload, and every consumer of a result binds the payload, so a result root is
named by what a member carries. `AbstractLoadingsRegressionResult` carries the loadings matrix `M`,
one row per asset and one column per factor, whatever geometry fitted it.
`AbstractCrossSectionalRegressionResult` carries no loadings matrix, because the exposures are the
regression's input and an Exposure Estimator produces them.

The cross-sectional result root keeps its name. Its rule already reads on the payload, and
`CrossSectionalRegression` still meets it.

### `RegE_Reg` pairs the loadings result with the time-series estimator

```julia
const RegE_Reg = Union{<:AbstractLoadingsRegressionResult,
                       <:AbstractTimeSeriesRegressionEstimator}
```

Every consumer of the alias reads the loadings matrix. The alias therefore names the two ways a
consumer obtains one: a result that already carries `M`, and an estimator whose verb returns such a
result. The two arms state different criteria, which is fact 4 made concrete, and the alias's
docstring states the asymmetry rather than hiding it.

The estimator arm stays on the time-series root. Renaming it would name an estimator by a payload it
does not hold, and a cross-sectional estimator returns a result that carries no loadings, so the arm
would then have to exclude its own sibling by hand.

The 33 bounds retighten to the two children in the same change, across `12_ConstraintGeneration/`,
`13_Prior/`, `19_RiskMeasures/27_ExpectedRisk.jl` and `20_Optimisation/`.

### The result is a sibling, and `Regression` is untouched

`CrossSectionalRegression(f, eps, n, b)` holds the factor returns, the residuals, the eligible
asset counts and the optional per-observation intercepts. Its `port_opt_view` slices `eps` on its
**second** axis and leaves the other three alone, which is fact 2 above made concrete.

### The verb is its own, and the weights are an argument

`cross_sectional_regression(cre, Z, X, W)`, on fact 3. `W` is an argument rather than a field,
because a two-pass weighting scheme calls the estimator twice on one design with two different
weight matrices, and a policy stored on the estimator would force a second estimator object or a
mutation.

### Two members, and a four-member rank-deficiency policy

`CrossSectionalLinearRegression(alg, intercept)` runs the closed form on the **weighted design**
rather than on the normal matrix, which halves the condition number in the exponent.
`CrossSectionalTargetRegression(tgt, intercept)` fits one external target per observation and hands
it the cross-sectional weights as observation weights through `factory`.

`alg` is one of `PseudoInverseFallback()` (the default), `RankDeficiencyRefusal()`,
`UncheckedSolve()` and `MinimumNormSolve()`. The rank test reads the `R` diagonal of the pivoted
`QR` inline, because `rank(::QRPivoted)` needs Julia 1.12 while `Project.toml` allows 1.11.

The intercept is a `Bool` and it is fitted by demeaning the cross-section by its weighted centroid,
then recovering `b_t = ybar - f_t . xbar`. The oracle's own prior refuses an
intercept, and its regressor is public, so the flag stays: dropping it would remove a mode.

## What the build measured, against the ticket's stated ground truth

Ground truth 3 of #648's resolution states that Julia's `\` returns a **basic** solution for a
rank-deficient non-square design, zeroing the coefficients past the numerical rank. **Measured on
Julia 1.12.7, it does not.** The pivoted-`QR` `ldiv!` follows LAPACK's `xGELSY`: it completes the
orthogonal factorisation and returns the **minimum-norm** solution, which agrees with `pinv` to
round-off.

The four members remain four distinct policies, and the real split is elsewhere:

| Design | `UncheckedSolve` | `PseudoInverseFallback` | `MinimumNormSolve` | `RankDeficiencyRefusal` |
| --- | --- | --- | --- | --- |
| Non-square, rank deficient | minimum norm | minimum norm | minimum norm | refuses, naming the observation |
| Square, exactly singular | throws `SingularException` | minimum norm | minimum norm | refuses, naming the observation |
| Nearly dependent | the `LU` or `QR` answer | the same answer, after a rank test that passes | the pseudo-inverse's truncated answer | the same answer as the fallback |
| Full rank | one factorisation | two factorisations | the pseudo-inverse | two factorisations |

So `UncheckedSolve` buys one factorisation instead of two and pays for it on a **square** singular
design, and `MinimumNormSolve` parts from the other two only where the two tolerances disagree.

## Consequences

- A consumer that reads loadings is now refused at its own signature rather than deep inside a
  factor lift, and the refusal names the type it wanted.
- A cross-sectional estimator cannot reach `regression`, and a time-series one cannot reach
  `cross_sectional_regression`. Neither family names the other's types.
- The umbrellas are extension points. A third regression geometry subtypes a new child of the
  umbrella and inherits no contract it cannot meet.
- A caller who wrote `re::AbstractRegressionEstimator` in their own code and passed a
  `StepwiseRegression` is unaffected, because the umbrella still matches it. A caller who **stored**
  a value under the old root and hands it to a library consumer now meets a `MethodError` at the
  call rather than a silent wrong answer.
- A loadings result fitted by any geometry reaches every loadings consumer with no further
  widening. That is what `CrossSectionalFactorModel` needs, and it is why the result roots split on
  the payload rather than on the geometry.

## Amendment (2026-10-09)

[Issue #1625](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1625) gave the
rank-deficiency policy to both members. `CrossSectionalTargetRegression(tgt, alg, intercept, ex)`
now carries `alg` too, and a member means the same thing under both estimators.

Before, the target saw the full design. `GLM` then dropped a collinear column by its own pivot, and
refused a factor set that is dependent to rounding alone with a `PosDefException`.
[#1620](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1620) made the target drop the
dependent columns by the rank test, always. That gave a dropped factor a return of zero, so a
least-squares target and `CrossSectionalLinearRegression` agreed on the fitted values and not on the
factor returns. On the panel of #1620 the asset `sigma` of the two differed by 9 %.

A fifth member, `DependentColumnDrop()`, is the drop of #1620. Under the linear member it solves the
kept columns with `\`. Each member on a target:

| Member | On a rank-deficient design of a target |
| --- | --- |
| `PseudoInverseFallback()`, the default | Fit the kept columns, then project the answer onto the row space of the weighted design |
| `DependentColumnDrop()` | Fit the kept columns, and give each dropped factor zero |
| `RankDeficiencyRefusal()` | Refuse before the target fits, with the message of the linear member |
| `UncheckedSolve()` | Hand the full design to the target, as before #1620 |
| `MinimumNormSolve()` | Refused by the constructor |

Every coefficient vector that differs from the fit by a vector of the null space gives the same
linear predictor, and the projection is the one of least norm among them. For a least-squares target
it is the answer of the pseudo-inverse: measured on #1625, the two agree to 2.2e-16, and the factor
returns of the two estimators agree to 5.6e-16. `MinimumNormSolve()` would be a second name for the
same answer, because the projection changes nothing at full rank. The projection holds only for a
target that reads the design through the linear predictor alone, which is what `is_basis_invariant`
states. So the constructor refuses `PseudoInverseFallback()` for a target that answers `false`, and
its message names the other three members. Both library targets answer `true`.

The carry fold needs no change. A move solves each rank-deficient row again through the estimator,
so the new `alg` reaches it, and the answer of every member that answers such a row reads the basis.
`RankDeficiencyRefusal()` refuses the stream at the step whose batch fit refuses, with the same rank.
The stream names the position of the observation within its step
([#1629](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1629)).

The positional constructor of `CrossSectionalTargetRegression` takes four arguments in place of
three. A caller who builds it by position must add `alg`.

## Amendment (2026-11-04, #1973)

**The design of a cross-sectional regression is `assets × factors × observations`.** Where the
decision above states the tensor `observations × assets × factors`, read `assets × factors ×
observations`, so that the design of one observation is one contiguous block. A residual matrix
stays `observations × assets`. [ADR
0230](0230-every-rank-3-array-holds-its-observations-on-its-last-axis.md) states the rule and its
reason.

## Amendment (2026-12-30): the rank test reads a design of unit columns (#3192)

The rank test compared each diagonal entry of the pivoted `R` with `min(n, K) * eps * |R[1,1]|`, on
the weighted design in the units of the caller. The rounding of a dependent column grows with the
number of assets. A market and two countries over 1000 assets then kept a rank of three at about one
observation in five, and its factor returns reached 1e11. The unit of a factor moved the rank too.

1. **The factorisation is of the scaled design.** `cross_sectional_qr` divides each column of the
   weighted design by its norm and takes the pivoted `QR`. The type `ScaledDesignQR` holds the
   factorisation and the norms, and it is public, because a solve algorithm of a user reads it.
2. **The tolerance reads the larger dimension**, `max(n, K) * eps`, as `LinearAlgebra.rank` does.
3. **Every reader takes that rank**: the solves, the leverage, the mark of the dropped columns, the
   target regressions, the regression diagnostics and the standard errors of the attribution.
4. **The answer of least norm keeps the units of the caller.** At a lower rank the answer depends on
   the units. The fit takes the columns that `DependentColumnDrop` keeps, and the combination of them
   that gives each other column. The answer follows from a small positive definite system with an
   identity in it. When the combination has large entries, that system loses more than half of its
   digits or fails, and a `QR` of the combination under an identity takes its place. An entry of the
   combination that the rounding of the solve can make is zero. The first form put the norms back
   into the triangular factor. It lost each column that was `1e14` times smaller than another one to
   rounding.
5. **`DependentColumnDrop` prefers the column of the larger norm in the units of the caller**, as
   before. Two residuals that agree to their rounding tie, and the earlier factor stays. Before,
   rounding chose the dropped country of the case above, at 397 of 1000 observations one and at 603
   the other. A column that almost depends on the kept ones is no candidate. The test reads the
   residual of the combination of unit norm, against the geometric mean of the tolerance of the rank
   test and of the last pivot of the rank. So the rounding of a column in large units cannot displace
   a column in small units.

   The first form took each residual above the tolerance itself. The rounding of a dependent column
   can be 3 times the tolerance, and with large units it won the last step. The kept set was then
   singular on 58 of 100 000 random designs in mixed units, and the last bits of the data, and thus
   the CPU, decided it. The plain residual against the geometric mean leaves no such set there. On
   designs whose columns in large units almost depend on each other in a chain it leaves 263 of
   20 000, because the rounding grows with the coefficients of the combination. The residual of unit
   norm leaves none on those two families.

   It is not enough on its own. A kept column just above the bound makes each later combination
   large, and the column that holds the last direction can then fall under the rounding. On designs
   made for that case, one pivot leaves 3318 of 6000 kept sets singular. So the pivot starts again
   when a kept column is not above the first bound. The second bound is the geometric mean of
   `tol / |R_rr|` and one, and the third one is one, so that pivot takes the column that is the
   farthest from dependent. No set is then singular on 22 000 designs of that kind, and on 30 000
   one-hot designs with uneven weights. The repeats move no choice on 38 552 designs of a market,
   industries, countries and styles. Three bounds serve better than a last bound alone: the second
   one still prefers the larger column.
6. **`MinimumNormSolve` goes.** It parted from the other members only where its own cutoff
   disagreed with the rank test. With one rank for every reader it gave the answer of
   `PseudoInverseFallback` to rounding, and it took about 4 times as long. The maintainer ruled its
   removal on 2026-12-30, with no deprecation. The policy has the members `PseudoInverseFallback`,
   `RankDeficiencyRefusal`, `UncheckedSolve`, `DependentColumnDrop` and `NormalEquationsSolve`. The
   tables above that name it state the design of their dates.
7. **Under an intercept, a centred column of rounding is zero.** A factor with one exposure at every
   eligible asset is a multiple of the intercept. Its centred column holds rounding alone, and unit
   norm would make a full factor of it. The centring writes an exact zero column when no centred entry
   exceeds `max(n, K) * eps` times the largest exposure of the factor.

The alternative was the test `|R[i,i]| > tol * norm(R[1:i,i])` on the design in the units of the
caller, with no scaling. It costs less. But the pivot order then depends on the units, and a pivot of
rounding of a large column can come before an independent column in small units.
