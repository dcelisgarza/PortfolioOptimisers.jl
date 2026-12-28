---
status: accepted
---

# An oracle mode is built when a caller cannot reach its output, and ten differences are deliberate

## Context

[Map #1375](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1375) measures the
cross-sectional factor prior and everything around it against an oracle: an independent
implementation of the same models. The oracle has modes that the library does not port.
[Issue #1392](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1392) listed sixteen of
them and decided each one.

A mode of the oracle can be missing from the library in three ways:

1. The library has no route to the mode's output.
2. The library reaches the same output by its own idiom: a composition, a view, a rebuild through a
   checked constructor, or a keyword of a different estimator.
3. The mode contradicts a rule that the library already records.

## Decision

**The library does at least what the oracle does, and never less.** No decision removes a
capability of the oracle. A mode is built when a caller cannot reach its output today. A mode that
a library route reaches gets that route documented, and the build of a convenience surface is
decided mode by mode. The parity target is the output, not the shape of the oracle's call. Where
the library's own rule is better, the library's rule is the default and the oracle's rule stays one
keyword away.

### The deliberate differences are in a default or a form, not in capability

| Mode of the oracle | The library | Why |
| --- | --- | --- |
| A nearest-correlation repair by clipping the correlation eigenvalues at `1e-13`, with one retry at `1e-12` | `Posdef(Newton)` in `f_mp` and `mp` stays the default. The idiosyncratic block of `CrossSectionalFactorPrior` under `th > 0` is the exception: its own field `pdm` takes the clip by default, and `pdm = Posdef()` gives Newton (#1603). The oracle's repair is `ClippedNearestCorrelation`, an algorithm that `Posdef` takes and that owns its acceptance test (#1412). It differs in three places: alternating projections that have not converged after `iter` iterations go on to the clip where the oracle refuses the input, a last result that fails every acceptance is returned when it is positive semidefinite to round-off, where the oracle refuses it, and the symmetry test reads the correlation matrix so that it does not move with the units. | Newton gives the nearest correlation matrix in the Frobenius norm. The oracle's clip is a cheaper approximation of it, and a caller who wants the oracle's numbers selects it. The idiosyncratic block is repaired at each call with no data of the carry fold. There Newton kept a step under `th > 0` about 4 times slower than the oracle's step, and the two repairs differ by at most 1.1e-4 on an entry, so the cheaper repair is the default. That difference is not round-off: on that panel it is 0.16 of the largest entry of `sigma`, and 0.22 in units of correlation on one pair. The diagonal does not move. |
| An inactive-cell policy stored on each field: `NaN`, zero, or the value left as it is | Fields stay finite, and every consumer reads the masks. A read of a field takes the policy as an argument, so the caller chooses it for each read. | ADR 0102 rules that a numeric field's values stay finite. Every computed output keeps the oracle's capability: the descriptors write `NaN` on an inactive cell, and the weights are built over the estimation universe. The one view the oracle gives, a field with its inactive cells blanked, becomes a read, not a stored state. |
| A warning when the regime half-life exceeds 138 observations | The `regime_decay` docstring states the threshold `2^(-1/138)` and its effect | The rule of #1282: the docstring states the condition, and the measure does not change its behaviour. The numbers are the same; only the message at run time differs. |
| An integer `cv`, which means K-fold with that many folds | `cv = KFold(; n)` | No field or verb of the library takes an integer as a short form for an estimator. |
| A Spanned Shrinkage `lambda` of one, which keeps the fitted factor mean | `lambda = PrecisionBlend()` is the default, and `lambda = 1` gives the oracle's mean. Every stored parity case of the Cross-Sectional Factor Prior states `lambda = 1`. | The precision blend weighs the factor mean and the spanned part of the Return Forecast by the error of each. On the known truth of [#1480](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1480) and [#1482](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1482) it had a smaller `Σ⁻¹` error of the mean than `lambda = 1` in every cell, and with no Return Forecast it shrinks the factor mean towards zero, the largest gain measured (83.9 to 16.7 at 20 factors and 60 rows). [#1483](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1483) built it. The Orthogonal Forecast Scale `c` keeps the oracle's `1`, because its rule reads a history that costs minutes to make. |
| A Neutralisation of the Descriptor scores with no intercept | `DescriptorScores` defaults to `cre = CrossSectionalLinearRegression(; intercept = true)`, and `intercept = false` gives the oracle's rule. The parity cases of the Return Forecasts state `intercept = false`. | Without an intercept the residual is orthogonal to each target in the uncentred product alone, so the neutralised score still correlates with a target set that does not span the constant. With an intercept it is uncorrelated with each target under every design, and where the targets span the constant the two rules give the same residual. [#1521](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1521) built it, and it reverses #950. |
| A fitted Return Forecast read as it stands inside the prior | `CrossSectionalFactorPrior` defaults to `ofit = ScoreNeutralisation()`, and `ofit = UnadjustedForecast()` gives the oracle's form. Every stored parity case with a fitted member states `UnadjustedForecast()`. | A fitted member regresses an idiosyncratic return that the cross-sectional regression makes orthogonal to the loadings, so its orthogonal part is under-scaled by `var(s⊥) / var(s)`. The default neutralises its scores against the estimated factors, so the orthogonal part carries the scale of its fit ([ADR 0194](0194-a-fitted-return-forecast-neutralises-its-scores-so-its-orthogonal-part-carries-the-scale-of-its-fit.md)). |
| A residual of a Leverage-One Pair standardised as it stands | `CrossSectionalFactorPrior` defaults to `l1mask = MaskedLeverageOne()`, which writes `NaN` over each pair that `h1` marks before it standardises the idiosyncratic returns. So the scenarios give the pair the average standardised return of its observation, and the idiosyncratic correlation leaves it out. `l1mask = UnmaskedLeverageOne()` gives the oracle's form. | The residual of the pair is zero by construction, so it is not an observation of its idiosyncratic return. Read as it stands, the pair took one of two treatments by the history of its variance alone: a standardised return of zero over a positive variance, which the scenarios and the correlation read as data, and the average over a zero variance. The forecast fit, the idiosyncratic diagnostics and the attribution split already masked the pair, so the default makes the prior agree with them ([#1720](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1720)). The variance history `vs` keeps the pair under both rules, as #1571 decided. |
| A chi-squared radius of a full covariance set at `N²` degrees of freedom | `ChiSqKUncertaintyAlgorithm(; ambient = false)` is the default, and reads the `N(N + 1) / 2` free entries of a symmetric matrix. `ambient = true` gives the oracle's radius. | The error of a symmetric covariance has `N(N + 1) / 2` coordinates, so its squared Mahalanobis distance is chi-squared at that count. At `N²` the set covered `0.999` of the errors at a stated `0.95` when `N = 5`, and all of them from `N = 20` ([ADR 0188](0188-the-chi-squared-radius-of-a-covariance-set-reads-the-free-entries-of-a-symmetric-matrix.md), [#1425](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1425)). |
| A diagonal covariance set that sets each covariance to zero before it builds the shape | `NormalUncertaintySet(; dc = DiagonalOfShape())` is the default, and takes the diagonal of the full shape. `dc = ShapeOfDiagonal()` gives the oracle's rule. | The diagonal of the full shape is the variance of each entry of the sample covariance, `(Σ_ii Σ_jj + Σ_ij²) / T`. The oracle's rule drops `Σ_ij²` on each pair, so its diagonal set contradicts its own full set, by up to 30 % on the parity fixture ([#1522](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1522)). |

The oracle's history cap on its prior truncates the stored histories and the scenarios, and leaves
the moments folded over every observation. The library reaches the scenario cap through
`pe = EmpiricalPrior(; max_scenarios)`, because the cross-sectional prior builds its scenarios from
the last rows of the factor scenarios. That is a route, not a difference. ADR 0136 already
separates a scenario cap from the window of `Online(…; max_history)`.

### The square root of a covariance is a named policy

The library took the square root of a covariance by three unnamed policies: a bare Cholesky that
throws, `covariance_factor` (a Cholesky, else an exact eigen square root of a positive semidefinite
matrix), and `safe_regime_cholesky` (a Cholesky with a ridge that grows tenfold over three tries,
which is the oracle's policy). An algorithm type now names the last two, and a field on
`CrossSectionalFactorPrior` and `FactorPrior` selects one. The field defaults to
`EigenFallbackSquareRoot()`, and `nothing` keeps the bare Cholesky that throws. With the default
repair on, all three agree, because the matrix reaches the Cholesky positive definite. They differ
only when a caller turns the repair off.

Issue #1410 gave the field, named `mtx_sqrt`, to every estimator that takes a square root of a
covariance, and removed `covariance_factor`, which `matrix_square_root` supersedes. The owners are
the two factor priors, `Variance`, `StandardDeviation`, `DistributionValueatRisk`,
`UncertaintySetVariance`, `ArithmeticReturn`, `RelaxedRiskBudgeting`, `Kurtosis`,
`NegativeSkewness` and `NormBallUncertaintySetAlgorithm`. Issue #1732 added the two that the census
of #1410 missed: `FactorBlackLittermanPrior`, whose lift took the keyword default of `factor_lift`,
and `OrthogonalUncertaintySet`, whose mean set took `Base.sqrt` of its scaling and stored a complex
map for an indefinite one. Every one of them defaults to
`EigenFallbackSquareRoot()`, and the oracle's ridge, `RidgeCholeskySquareRoot()`, and the bare
Cholesky, `nothing`, are one keyword away. A square root that feeds only a second-order cone needs
`G' G = Σ`, so a singular positive semidefinite matrix is valid input there.

The eigen square root is the default because it is the only one of the three that is exact on
every valid input. On a positive definite matrix it returns the plain lower Cholesky factor, so no
value changes where the bare Cholesky succeeds. On a positive semidefinite matrix of lower rank it
returns `V max(Λ, 0)^(1/2)`, and `L L' = Σ` holds to round-off. The ridge returns the root of a
different matrix, `Σ + 1e-12 s I`. A bare Cholesky of a singular matrix succeeds only by
round-off, so the pivot of the null direction carries no information. The eigen square root still
refuses an indefinite matrix and a matrix that is not Hermitian, so it hides no data error.

### The calibration warm-up of a fitted forecast is a named rule

Under a cross-validation estimator in `cv`, `TargetReturnForecast` calibrates on out-of-fold
predictions. While the valid samples do not fill the folds of the estimator, as the amendments of
[ADR 0200](0200-a-fitted-forecast-calibrates-on-the-forecasts-it-published.md) state, no prediction
is out of fold, so no out-of-fold slope exists. The library states that with a `NaN` slope,
`NaNWarmup()`, the default. The default of `cv` is `PrequentialCalibration()` since ADR 0200, and
that rule needs no warm-up of its own.
The oracle then calibrates on the in-sample predictions of the fitted model. An in-sample slope
is biased upward, because each prediction comes from a model that trained on its own target. But
it is a biased estimate and not a wrong formula, so `warmup = InSampleWarmup()` gives it
(#1512). On the fixture of 9 valid samples under five folds, the two agree to round-off. With an
explicit cross-validation estimator in that state, the oracle refuses. That refusal rejects
valid input, so no keyword reproduces it.

### A repair returns a positive semidefinite matrix or refuses

Every repair of `Posdef` ends with one test: the smallest eigenvalue of the result is at least
`-n eps max|λ|`, the tolerance of the eigen square root. A result that passes returns with no
message, singular or not. A result that fails raises a `PosdefRepairError` that names the
algorithm, the smallest eigenvalue and the tolerance. A repair returns a matrix that a consumer
factorises or optimises over, and a matrix below the tolerance has a negative variance in some
direction, so a warning before the return would leave the defect in the output. A message on a
result that passes is noise: the Newton repair warned on the singular result of a zero-variance
row, and the clip warned on a result whose smallest eigenvalue is a round-off below zero. The
clip makes a positive semidefinite matrix by construction, so its refusal guards against round-off
alone. Four sites keep a bare
Cholesky with a documented refusal, because each needs an inverse, which a singular matrix does
not have: the whitening of the radial tail calibration, the QLIKE of the covariance forecast
evaluation, the geodesic shrinkage target, and the Gram matrix of `GramProjection`.

### Built

The build tickets are children of map #1375: #1396 to #1408, #1411 and #1412. #1409 decides the
route of the prior onto the online seam, and it keeps reachable both the oracle's window (the
sample is cut once, at the first fit, and every later row is folded in) and the library's window
(always the last rows). #1392 holds the table of all sixteen modes.

### A lost mask is caught by a test, not by a `NaN`

The oracle's default policy makes a consumer that forgets the mask give `NaN`, which a test sees at
once. With finite fields the same defect gives a plausible answer. #1398 is a real case: a windowed
wrapper dropped the active mask of an Asset Panel. So a census test (#1411) writes an extreme value
into every inactive cell and asserts that the answer of every consumer of an Asset Panel does not
change. It gives the safety of the oracle's `NaN` with no cost at run time.

### Three kept differences that no other record owns

[#1416](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1416) gave a last verdict on
every difference from the oracle. Three kept differences had no ADR, so their reasons are stated
here.

- **A windowed variance series rolls with the observation.** Row `t` of `variance_series` on a
  windowed wrapper is the wrapper fitted on rows `max(1, t - w + 1):t`. The oracle's prior cuts its
  window once, at a first call that holds one row, so its `window_size` has no effect there
  (measured difference exactly 0). A window of `w` is the estimate over the last `w` rows, and the
  oracle's own batch fit keeps that definition, so its prior contradicts its own documented
  formula. The oracle's output is the unwrapped estimator in the variance slot.
- **`ConstantExposure` is `NaN` on an inactive cell.** The exposure matrix `B_t` of an
  observation is defined over the universe of that observation, so the model states no loading for
  an asset outside it, the constant included. Every other exposure is `NaN` there, so a row is
  either wholly in the model or wholly `NaN`, and the universe can be read off any column, also
  off a model whose only exposure is the constant. No fitted value moves. The oracle's matrix is
  `ifelse.(amsk, B, 1)` on the constant column.
- **An attribution defaults to `ppy = 1` and `se = false`.** `ppy` only scales a report, and 1 is
  the identity at every data frequency, where the oracle's 252 assumes daily data. A standard error
  of a realised attribution needs the regression weights and the idiosyncratic variance at each
  observation. A block with static loadings records neither, so `se = true` as the default would
  refuse every `FactorPrior` block. `ppy = 252, se = true` gives every number of the oracle.

## Consequences

- A measure ticket of map #1375 that finds a mode the oracle has and the library lacks applies the
  rule above before it asks the maintainer. A design that leaves an oracle output out of reach
  fails the rule, however simple it is.
- A parity test of the nearest-correlation repair compares the oracle with the algorithm of #1412,
  not with Newton. `test/test_07_linear_algebra.jl` measures it on every exit
  path of the repair, and it is the measure of the last box of #1383.
- The premise of #929, that the oracle persists nothing, was wrong. #1399 builds the round trip
  that parity needs.

## Amendment (2026-11-21)

`ChiSqKUncertaintyAlgorithm` has no keyword `ambient` (ADR 0188, amendment of 2026-11-21). The
radius of the oracle on a full covariance set, at `N²` degrees of freedom, stays reachable: a plain
number in the `method` slot of the set algorithm is the radius, so
`method = sqrt(quantile(Chisq(N^2), 1 - q))` gives it. This is the second way of the Context, a
library route that reaches the output of the mode, so the removal keeps every capability of the
oracle. The row of the chi-squared radius in the table above reads that route in place of
`ambient = true`.

## Amendment (2026-12-24)

The fields `t` and `pdm` of `CrossSectionalFactorPrior` are now those of `ThresholdedCovariance`, in the
slot `ce` (ADR 0257). Its repair is still the clip of the oracle by default, and
`pdm = PositiveDefinite()` still gives Newton. One more difference is deliberate: the idiosyncratic
correlation divides each residual by the variance before its warm-up mask, under an exponentially
weighted variance estimator with `centring = PreCentred()` in `ve`, as the default is. The oracle leaves
the returns of the warm-up out. `min_obs = 1` in `ve` gives the rows of the oracle to both. With a
longer warm-up, the output of the oracle stays reachable through the step on the published variances,
which `test/test_12w_parity_prior_point_in_time.jl` compares.

## Amendment (2026-12-25)

The second pass of `BlendedInverseVarianceWeights` is one more deliberate difference (#3128). It
joins the table of *The deliberate differences are in a default or a form*:

| Mode of the oracle | The library | Why |
| --- | --- | --- |
| The variance of a Leverage-One Pair read as it stands in the inverse variance part of the weights | An asset whose lagged variance last read a marked residual takes its capitalisation weight. Both parts of the blend are normalised over the other assets, to the share of those assets in the capitalisation. `CrossSectionalLinearRegression(; leverage = false)` states no mark, and gives the oracle's rule. | The fit reproduces the return of the asset, so its variance is zero or decays towards zero, and it states nothing about the asset. The oracle's rule gives the asset a share of the inverse variance part that grows as that variance falls. The two parts of the blend then hold different totals over the other assets, so the blend coefficient of those assets is not `lambda`. The factor returns moved with a number that states nothing. |

**The scale of the two groups.** Let `s` be the share of the marked asset in the capitalisation of
the observation. Let `q` be the blend of the two parts, each normalised over the other assets, so
`q` sums to one. The rule states two things: the other assets have the ratios of `q`, and the
marked asset has its capitalisation weight. A least-squares fit reads the ratios of a row alone, so
a weight is a share of the total of its row. With the other assets at `k q`, the share of the marked
asset is `s / (s + k)`. It equals `s` for `k = 1 - s` alone. So the row is `s` at the asset and
`(1 - s) q` at the others. It sums to one, and at `lambda = 0` it is the row of the capitalisation
weights. The scale has no effect while the asset is alone in its level, because the fit then
separates. It has one at the observation at which a sibling lists or comes back: the variance that
this observation reads still has the mark, and the level holds two assets.

**The start of a mark.** The mark is that of the lagged variance. So the rule starts one observation
after the asset lost its last sibling: at the first observation where it is alone, its variance last
read a true residual, and the blend reads that variance.

**The end of a mark.** The mark is that of the last residual, and it ends at the next residual that
no Leverage-One Pair gives. An observation reads the mark only where the lagged variance is finite,
so the rule does not depend on what the variance estimator does at a delisting. The exponentially
weighted estimators and `ResetCoverage` drop the history. A finite variance after a new listing then
has read a new residual, and the asset is as one that lists for the first time. `DecayCoverage` and
`ExpireCoverage` keep the history. The variance after a new listing is then that of the residuals
before the delisting, and so is its mark. A rule that ends the mark at each variance that is not
finite is wrong there: it gave an asset with a capitalisation share of 0.25 a weight of 0.73 at
`lambda = 1`.

A variance reads a residual where it is finite and the asset is active. The return of the day of a
delisting can be finite, and a feed can write zeros after it. Such a residual ends no mark, because
no variance read it. So every reader of a mark takes the active mask as an argument, and the block
of the prior holds it (ADR 0219, amendment of 2026-12-26). A rule that reads the finite residuals
alone gave the asset above a weight of 0.75 at `lambda = 1`. Two other rules were refused. A rule
that reads whether the variance is finite in place of the active mask is wrong while
`ExpireCoverage` holds the last variance of an inactive asset. An argument that the caller can leave
out makes the wrong rule the easy one, so the internal readers have no default for it.

The mark of a variance is not the mark of the residual of the same observation. Under
`ExpireCoverage` an inactive asset keeps its variance for some observations, so that variance keeps
the mark while the return there can be a true one. An online step gives the Return Forecast a block
whose mask holds the marks of the variances. The forward target reads the residuals of that block,
so it reads the marks at the active pairs alone, and the step has the targets of the batch fit.

The rule does not hold for a window that is a vector of indices. Its variance reads the residuals at
those indices alone, and the mark follows the last residual of the asset. The mark then ends at a
residual that the variance does not read. The rule for such a window needs the rows of the window,
which the readers of a block do not hold.

An asset with no variance that is alone in its level at an observation takes the rule at that
observation. So an asset that lists for the first time alone in its level takes its capitalisation
weight at once. The maintainer ruled this on 2026-12-26 as the only rule, with no second option. The
reason is the limit of the return of the level as `lambda` goes to one. At each `lambda` below one
the asset has a positive weight, so its level has a return. With no weight at `lambda = 1` the level
has none, and the capitalisation weight gives the limit.

Where an observation reads a mark, the ratios of the other assets are those of a universe without the
asset, so no factor return but that of the level of the asset depends on it. The level keeps a
return at `lambda = 1`, where the asset has no other weight. Two other rules were measured and
refused. A rule that leaves the asset out of the inverse variance part alone gives the level no
return at `lambda = 1`, and the mean variance of the other assets keeps the wrong blend coefficient.

No stored parity case moves. Each stored case of the prior under this policy fits the market and
two styles, so no asset is alone in a level.

The scenarios of the prior are one more difference in a default
([#3116](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3116)). The oracle leaves
`NaN` in the scenarios of an investable asset at each observation at which the asset was not listed.
`CrossSectionalFactorPrior` states the missing standardised residual there by the rule in its field
`residual_fill`, so the scenario is finite. No route gives the gap back, because no consumer of a
scenario can read one (ADR 0118, amendment of 2026-12-25). A parity test compares the scenarios on
the active cells, and it checks the filled cells against their formula.

## Amendment (2026-12-28)

The variance of the second pass reads the residual of a Leverage-One Pair as a gap (#3165). The
amendment of 2026-12-25 kept the zeros in the series and gave a mark to a variance that rests on
such a residual alone. The mark ended at the first true residual, and the variance then rested on
one true residual and on all the zeros before it. In the panel of #3165 an asset with a
capitalisation share of 2.66 % had a weight of 14.09 % one observation after a sibling listed, at
`lambda = 0.5`. With a gap at each marked pair, each finite variance rests on true residuals.

**An asset with no variance.** With the gaps, an asset that was alone from its first observation has
no variance when a sibling lists. So does each new listing. How the blend weighs such an asset is a
modelling choice, because no data state it. The maintainer ruled on 2026-12-28 that it is a type in the
field `inverse_variance_fill` of `BlendedInverseVarianceWeights`, a member of
`AbstractInverseVarianceFillRule`:

| Rule | Weight of an asset with a capitalisation share `g` and no variance | At `lambda = 1` |
| --- | --- | --- |
| `CapitalisationInverseVarianceFill()`, the default | `g` | `g` |
| `ZeroInverseVarianceFill()`, the rule of the oracle | `(1 - lambda) g` | none |

- The rule reads the observation alone, and no history of the asset. A new listing, an asset that was
  alone, and an asset that was alone, delisted and listed again have one answer. Two variance
  estimators that both give no variance have one answer too. A window of indices that reads no true
  residual gives no variance, so its asset takes the rule at each observation (#3166).
- The default has the correct limit as `lambda` goes to one. Take two assets of equal capitalisation in
  one level, with returns of 2 % and -1 % and no variance. The return of the level is 0.5 % at each
  `lambda`. Under the zero rule it is 0.5 % at each `lambda` below one, and the level has no weight at
  `lambda = 1`.
- The weight has a step when the variance arrives. With `S` the capitalisation share of the assets that
  the blend weighs by a variance, that asset included, and `r` its share of their inverse variances,
  the step is `lambda (S r - g)` under the default and `lambda S r` under the zero rule. The first is
  zero for an asset whose variance is the one that its capitalisation implies.
- The default is one more difference from the oracle. It moves the weights of each new listing at
  `lambda > 0` until its variance arrives. The zero rule gives the numbers of the oracle, and the
  stored parity cases state it.

**A rule of history was refused.** The mark of the amendment of 2026-12-25 followed the asset after its
sibling listed, and a carry fold held it in its state. A first form of #3165 kept such a mark while the
asset had no variance. An asset that was alone then had the weight `g` beside a new listing with
`(1 - lambda) g`, and the return of their level was 1 % at `lambda = 0.5` in the example above. No
reader of the weights holds a history now, and the state of a step has no mark. This replaces the
paragraphs on the end of a mark and on a window of indices in that amendment, for the weights.

**An asset that is alone at an observation.** It keeps its capitalisation weight at that observation
under both rules, with a variance or without, as the ruling of 2026-12-26 states. The rule starts at the
first observation where the asset is alone, not one observation after. The factor returns of the other
levels then do not depend on the variance of that asset.

**The variance that the prior reports.** `CrossSectionalFactorPrior` has the field `variance_l1mask`,
which takes the two rules of `l1mask`. `UnmaskedLeverageOne()` is the default and keeps the decision
of #1571: the variance of the return of the level holds the whole variance of an asset that is alone,
so its idiosyncratic variance falls to zero. `MaskedLeverageOne()` reads a gap. The variance of the
asset then stays at the last value that true residuals gave, and it counts beside the variance of the
level. An asset with too few true residuals has no variance, so it is not investable. The block stores
the rule, because a reader must know whether a finite variance can rest on a zero. Each reader leaves
out a variance that states nothing under the default, and keeps each finite variance under the other
rule. Under the default, a variance of exactly zero states nothing when its asset was a
Leverage-One Pair before. That case is the window of indices of #3166 in the reported variance.

**A variance estimator that reads no gap.** A plain `SimpleVariance()` has no answer for a gap. It
raises an `IsNonFiniteError` when a pair has a mark and the weight policy has two passes, or when
`variance_l1mask` is `MaskedLeverageOne()`. The error names the asset and an estimator that reads a
gap. A silent use of the zeros would keep the wrong weight for that estimator.
