---
status: accepted
---

# A Return Forecast is evaluated as a lean pairing, verbs above it, and one columnar summary that is also the comparison

## Context

[Map #931](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/931) built the
out-of-sample evaluation of a **Return Forecast**: the reading a caller performs *before* an
optimiser sees the forecast, which asks whether the forecast ranks the cross-section, whether the
ranking pays as a book, whether the magnitude is right, how long the edge lasts, and what the
forecast is made of. The map closed on 2026-09-09 with its destination met, through eleven tickets
([#932](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/932) to
[#942](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/942) and
[#965](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/965)), and recorded its
decisions in the tickets' resolution comments alone. This ADR states them in one place, as the
sibling maps of the same release did, so that the code is checked against a document rather than
against a thread. It was written by the PR 625 review of the map (piece Q10, 2026-09-14) and
adds no decision the tickets did not take.

The oracle ships the same reading as one entry point of fifteen parameters that
fits the estimator, computes every statistic eagerly, and answers two Result classes — an
evaluation and a comparison — over about twenty-five private helpers, with a free-form parameter
bag and a name on each. The library already held three of its pieces before the map opened:
`forward_mean_returns` (the forward window), the cross-sectional correlation kernels
(`cs_spearman_correlation`, `cs_weighted_correlation`) and the exposure diagnostics
(`exposure_ic`, `exposure_ic_summary`, `exposure_coverage`) of
[map #643](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/643). Two of the four
shipped Return Forecast members publish a history (`hist`) and two do not.

## Decision

### The evaluation is a three-layer hierarchy, bare arrays first

`forecast_evaluation` takes two matrices, then a fitted Result with a carrier and a block, then an
Estimator with the same. The bare layer makes every statistic testable without a fit and scores a
forecast the library did not produce; the Result layer reads `hist` off a fitted member; the
Estimator layer asks `forecast_history` for one. The two carrier-taking layers share one pairing,
`forecast_evaluation_pairing`, which builds the target once and refuses a carrier the forecast was
not fitted on.

### The Result is lean, and every statistic is a verb over it

`ForecastEvaluationResult` carries the forecast history `alpha`, the **Forward Target** `y`, the
universe mask `umsk`, the evaluation `dates`, and the parameters that produced them (`target`,
`horizon`, `lag`, `step`, `min_count`, `ppy`). It computes no statistic. `forecast_ic`,
`forecast_coverage`, `forecast_portfolio`, `forecast_quantile_spread`, `forecast_calibration`,
`forecast_factor_correlation`, `forecast_holding_period` and `forecast_decay` are verbs over it,
each re-parameterisable without a re-pairing; `min_count` and `ppy` are *carried* by the pairing
and *applied* by the verbs. The reason is cost: producing `alpha` can be a rolling refit, so the
pairing is computed once and everything above it — the plots included — reads that pairing rather
than the block. This is the one place the map departs from the shape of map #643, whose plots take
the block and call the verb themselves because every verb there reads a block that is already
fitted.

The universe is carried for the same reason the pairing is. `forecast_coverage` divides the
assets that carry a finite pair at a date by the estimation universe of that date, which is the
oracle's denominator (`n_valid / eligible_count`), and the coverage is read at the Result
layer, where no carrier is in hand. So the pairing cuts the Asset Panel's estimation mask to the
block's rows once, into `umsk`, and every consumer — the coverage, the summary's four coverage
columns, the window tables' `mean_coverage` — reads that one universe; the bare method takes it as
a keyword and defaults it to every asset, and the summary refuses two evaluations whose masks
differ. On a point-in-time panel the mask moves with the listings, so an asset that has not
listed yet, or has delisted, is outside the universe rather than a missed one, and a share of one
means every asset the panel admitted was scored, however few. The count the summary reports
beside the share is what says how few. The alternative — the block-taking method of the coverage
intersecting the weight history with the mask, and the bare and weight-taking methods keeping
every asset — was rejected because it leaves the Result-layer answer wrong by default and grows an
`rd` on every consumer (#1070).

### The evaluation dates bound the sample; they do not filter it

An observation is scorable when some asset carries a finite forecast and a finite target there.
The first and the last such observation bound the evaluation, the dates run between them in
strides of `step`, and a stride of the horizon (the default) gives forward windows that do not
overlap. An unscorable observation inside the bounds is **kept**, with `NaN` statistics, so that
`step` means the same thing everywhere in the sample. The oracle drops such a date, and no
statistic reads the difference: every summary of a per-date series — the coefficients through
`exposure_ic_factor_summary`, the books and spreads through `forecast_hit_rate` — reads a `NaN`
date as one at which nothing was measured, so the kept date is in no denominator, and how often a
date was silenced is the coverage's question.

### The forecast is written onto the universe at the pairing

The oracle masks the forecast by the panel's estimation mask before every statistic. A member
of this family standardises its Descriptors over the estimation universe but writes a score for
every asset whose fields are finite, so an active asset the estimate never reads carried a finite
forecast and entered every statistic here and none there; on the planted fixture of `test_08x`
that is one asset per row, and it moves a factor correlation by up to `0.098` in a cell. The rule
is applied **once**, on the universe the Result already carries: the bare `forecast_evaluation`
writes `NaN` into `alpha` off `umsk` through `forecast_evaluation_mask` and finds the dates on the
masked forecast, so every verb above the pairing reads `fe.alpha` and inherits the universe from
it, and no verb carries a mask of its own. The coverage is the one verb that reads `umsk` itself,
as its denominator. A mask that admits every asset — the bare method's default — hands the
history back as it is, so the pairing carries a caller's matrix rather than a copy; any other mask
answers a copy, and the caller's history is not written to. Issue #1074 measured the divergence,
and this paragraph is its ruling.

### A member that publishes no history is refit along the evaluation grid

`forecast_history` fits the member once and reads its own Result: a `hist` that is given is
returned, and one that is `nothing` is built by refitting the member at every row of a grid
anchored at the block's first observation and striding by `step`. Which path runs is read off the
Result, not off the type, so a member added later needs no method. A refit at observation `tb`
sees the carrier through the row the block's `tb` sits on and the block through its own row `tb`,
cut by `forecast_history_block`, so it reads nothing after the observation it answers for.
`CustomValueReturnForecast` states one cross-section rather than fitting one, so no refit can give
it a path; it is the one permanent refusal, and a caller pairs its stated values through the bare
method. The Estimator layer passes the evaluation's own `step` down, which is what makes every
evaluation date a row that was fitted.

### The Forward Target is a typed family, and the idiosyncratic return is the default

`AbstractForecastTarget` names which history the forward window is taken over:
`IdiosyncraticTarget` (the default — the component a fitted member forecasts inside
`CrossSectionalFactorPrior`), `AssetReturnTarget`, and `PanelFieldTarget(name)`.
`forecast_target_history` is the family's one seam and the one place the two observation axes are
reconciled: the idiosyncratic history lives on the block's rows, the asset returns and the Panel
Fields on the carrier's, and the block is a suffix of the carrier. The horizon and the lag are the
evaluation's parameters, not the target's. The Forecast Unit is not an evaluation parameter,
because every member answers in return units.

### The portfolios reuse `performance_summary`; the spreads do not

`forecast_portfolio` builds the rank-weighted (`:rank`) or z-score-weighted (`:zscore`) book from
the forecast alone — centred and rescaled to 200 % gross by `forecast_centred_weights!`, so every
date is dollar neutral whatever the spread of the forecast — and its return series *is* a
portfolio, so it earns the whole of `performance_summary` (a Sharpe ratio and its standard error,
Sortino, Calmar, the maximum drawdown and the CVaR), which the oracle does not report. The gaps
below `min_count` are dropped before that call, as its Precomputed-returns contract prescribes, so
**`max_drawdown` and `calmar` are of the compressed path**; the docstring carries the caveat and no
guard is applied. A quantile spread is a difference of two means and not a book, so it gets the
three annualisation figures and a hit rate through `forecast_series_summary`. The turnover of the
book is `calc_turnover`, which landed in `src/14_NetReturnsDrawdowns.jl` beside `calc_net_returns`
because a caller who holds a weight path wants its turnover whether a forecast produced it or not;
its first observation is `NaN`, because a path cannot say whether it opened from cash.

### The calibration is pooled, has no intercept, and reads no threshold

`forecast_calibration` is the one reading of a forecast that a rescaling moves. The slope is a
weighted regression of the target on the forecast through the origin, pooled over every scorable
pair of every evaluation date; the intercept is refused rather than fitted, because the
cross-sectional mean of the target is what the factor model is for. The curve and the pooled
moments read every pair alike; the weights reach the slope alone. There is no cross-sectional
count to threshold, so the verb takes no `min_count`.

### A contemporaneous statistic is read on every observation, and the grid is opt-in

`forecast_factor_correlation` correlates the cross-section of the forecast against the
cross-section of each exposure **at the same observation**. Nothing in it looks forward, so it has
no window to mature and nothing to keep disjoint: every observation at which the forecast and an
exposure are both written is a sample of it, and the evaluation grid — which exists to keep the
coefficient's forward windows from overlapping — has no meaning for it. The verb therefore reads
the whole observation axis of `fe.alpha` by default, which is what the oracle reads, and it is
bit-exact with the oracle's kernel and summary on that axis (`test_08x` pins it). A caller who
wants the correlations beside the coefficients of the same dates passes `dates = fe.dates`, and
any other row set is read on the same terms; the row set is a value, not a flag, so the grid is
one spelling of it rather than a second shape. The rows are not filtered: a member that is refit
along the grid carries `NaN` off it, and the whole axis answers `NaN` on every row it was never
asked for, which every figure of the summary reads as an unmeasured row rather than a miss, so
the whole-axis summary of such a member is the summary of the rows it wrote. Under the default
`step = horizon` the grid holds `1 / horizon` of the observations, so the old reading carried a
t-statistic smaller by the root of that ratio for the same forecast; issue #1071 measured it and
this section is its ruling.

### A forward-window table is read on the common dates of its whole grid

`forecast_holding_period` (cumulative windows, `p · h` ahead) and `forecast_decay` (disjoint
windows, `h` ahead at lag `l + (p − 1) h`) rebuild a `ForecastEvaluationResult` per window and read
its row with the coefficient, book and coverage verbs, so no statistic is written twice. A deeper
window matures later, so the dates are intersected across the **whole grid** before any statistic
is taken: a fall down a column is the forecast decaying, not the sample changing under it. The
consequence is that a table read at one depth `n` is internally comparable and is **not**
comparable to a table read at another, and that shortening `n` does not leave the rows that remain.
The table's book columns are annualised at `fe.ppy`, where the oracle reports them per period.

### One columnar summary is also the comparison

`forecast_evaluation_summary` answers `ForecastSummaryResult`, thirty columns whose axis is the
forecast — the ten coefficient figures, the five annualised figures of each book, the six
calibration figures and the four coverage figures, plus the quantile block on request — so a single
evaluation is its length-1 case and the length-2 case *is* the comparison. The oracle's
comparison class is not carried. The vector method refuses evaluations that are not comparable (a
different target, horizon, lag, step, threshold, annualisation, date set or asset axis), which the
oracle does not check. The column names are those of the forward-window tables, so a row of a
table and a row of a summary read on the same terms. Three parts of an evaluation are deliberately
**not** columns, each because its axis is not the forecast: the drawdown family (of the compressed
path), the forward-window tables (axis: the window) and the factor correlations (axis: the factor).

The five hit rates of the summary are taken against **one denominator**, the dates that scored.
Until 2026-09-14 the coefficient hit rates counted against every date, on the reading that a date
the forecast could not rank is a miss, and the book and spread hit rates against the dates that
scored, and the two were kept apart and named apart because `exposure_ic_factor_summary` was
thought to be released surface of map #643. It is not on `main`, and the reading was the odd one
out: it disagreed with the mean, the ratio and the t-statistic printed beside it (over the finite
dates), with `forecast_hit_rate`, with every pairwise kernel of the library, which reads a `NaN`
as unobserved, and with the oracle's evaluation `_hit_rate`, which drops it (its exposure
summary counts the `NaN` as a miss, through a `nanmean` of `ic > 0` whose comparison has already
turned the `NaN` into a `false`, and map #643's oracle in `test_08s` records that as a deliberate
divergence now); and once the coverage
divides by the universe (#1070) and the forecast is masked onto it (#1074), the silenced date is
already reported by the coverage, so a hit rate that counted it too counted the same silence
twice. `exposure_ic_factor_summary` now drops a `NaN` from its hit rate, so the five figures of
every summary of the library sit over the same sample, and the caveat that a refit member's
whole-axis factor correlation had to be summarised on its grid is gone with it.

### Every figure takes the Result, never the block

The eleven figures of the StatsPlots extension take a `ForecastEvaluationResult` (or the summary),
because the pairing may have cost a refit and every figure must read the same one. The summary
figure draws ten of the thirty columns, leaving out the counts that would dwarf a ratio on one
axis, and draws the quantile block only when it was asked for.

### Two parameters of the oracle have a documented absence

Its free-form parameter bag has no home: every parameter is a typed field and a `@concrete` Result
prints them. Its per-evaluation `name` is not a parameter of the evaluation: the names axis lives
on `ForecastSummaryResult` and is supplied to `forecast_evaluation_summary`. Every other one of its
fifteen parameters has a home, tabulated in #932's resolution.

### What was rejected

- **A comparison class of its own.** Collapsed into the columnar summary (above).
- **Recomputing per plot, as map #643 does.** Refused because `alpha` may cost a rolling refit.
- **A `min_count` keyword on the summary.** It would have reached the coefficients only, because
  the book and the spread read the threshold off the Result, so a row would print under two
  thresholds. The summary reads `min_count` and `ppy` off the Result.
- **A Forecast Unit parameter on the evaluation.** The unit is a fitting detail.
- **Reconciling the two hit-rate denominators.** It would move map #643's released surface.
- **A stored oracle for the books.** They are pinned by their invariants (dollar neutral, 200 %
  gross, a perfect forecast earns a positive mean and its negation the exact opposite), and the
  coefficients, calibration, tables and summary are pinned bit for bit against the oracle's own
  methods on two small matrices.

## Consequences

Seventeen names are exported from `src/05_Moments/32_CrossSectionalFactorModel/07_ReturnForecasts/07`–`14`: the three targets,
the two Results, `forecast_evaluation`, `forecast_history`, and the ten level-2 verbs and
summaries; eleven `plot_forecast_*` figures from the extension. `AbstractForecastTarget` is not
exported. `GLOSSARY.md` defines **Forecast Evaluation**, **Forward Target** and **Forecast
Calibration**. Example `7_putting_it_together/07_Forecast_Evaluation.jl` is the page that walks the
reading order.

Two members rarely share an evaluation grid — a member that is refit warms up, one that publishes
its history does not — so the summary refuses them, correctly, and aligning two forecasts was a
hand-written blank through the bare method. The map named it as a fresh effort, and
[#1073](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1073) paid it:
`forecast_evaluation_align` rebuilds each Result on the grid the set shares, `max(lo):step:min(hi)`,
with its pair, universe and parameters untouched, and `forecast_evaluation_summary` takes
`align = true` to call it, so the comparison the map exists for is one call at the Estimator layer.
The grid is anchored at the later start, which is what the blank did, and it also ends at the
earlier finish, which the blank did not.

The review that wrote this ADR found three places where the code at the head read less than the
oracle and the tickets did not say so, and all three are paid. `forecast_coverage` divided by
every asset on the panel rather than by the estimation mask's count at the date
([#1070](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1070)), and the Result now
carries the universe, as the decision above states. `forecast_factor_correlation` read the
evaluation dates only, where a contemporaneous statistic can read every observation
([#1071](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1071)), and it now reads
them all, as the decision above states; its parity run against the oracle measured a fourth
place, the forecast entering every statistic off the estimation mask
([#1074](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1074)), and the pairing now
writes the forecast onto the universe. The oracle's two comparison overlays — several
forecasts' cumulative coefficient and cumulative book return on one axis — had no vector method
([#1072](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1072)), and its own commit
paid it.

A Neutralisation does not decorrelate a forecast from its target, because both Neutralisation
sites fit a cross-sectional regression with no intercept; that is
[#950](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/950)'s, settled by letting a
caller override the regression estimator, and the factor-correlation figure states it.

## Amendment (2026-09-19)

**The t-statistic of every coefficient summary reads the overlap of the forward windows.** The
kernel `exposure_ic_factor_summary` scaled the ratio by ``\sqrt{n}``, which assumes the dates'
coefficients are independent. They are not wherever a forward window is longer than the stride
between two dates: the coefficients of two such dates read the same returns, and under no skill
the series is a moving average of order one less than the number of strides a window spans, so
the plain statistic overstates the evidence by about the root of that number. The stride of the
base evaluation defaults to the horizon, so the base summary was right by default and wrong at
any smaller `step`; `forecast_holding_period` lengthens the window at every row and keeps the
stride, so its row ``p`` was wrong by about ``\sqrt{p}`` at the default, which is where a caller
reads the table to choose a rebalancing frequency; and `exposure_ic_summary` on a block scores
every observation, so it was wrong at any `horizon` above one. The oracle
carries the same defect, and its maintainers were shown a synthetic no-skill forecast reaching
"significance" at half its holding periods.

The decision is to correct the default, not to add an opt-in, because the number was wrong rather
than merely different and no caller has a use for the wrong one. The standard error is now the
long-run one at the exact order the grid implies: the variance plus twice the first ``L``
autocovariances, untapered, every one over the same ``n - 1`` as the variance, so at ``L = 0`` the
statistic is bit for bit the one it was. The order is **derived**, never asked: `forecast_ic_lags`
answers ``\lceil h / s \rceil - 1`` from the window and the stride the evaluation already carries,
each row of the two window tables derives its own, and the block method of `exposure_ic_summary`
derives `horizon - 1`. The bare summaries take `lags` as a keyword defaulting to `0`, for a caller
who summarises a series by hand. The untapered estimate is chosen over a tapered one at the same
order because the order is known from the grid, not estimated from the series, and a taper
under-weights autocovariances that are known to be there and still overstates the statistic, by
about a fifth: under no skill the autocovariances fall linearly across the window, the Bartlett
taper at that order keeps two thirds of their sum in the limit of a long window, and the
statistic is then too large by the root of three halves, `1.15` at a window of two strides and
`1.21` at five on the null of `test_08x`. A long-run variance that a short series sums to a non-positive number
yields a `NaN` statistic, not a clamped one, as a zero standard deviation already did. The
`ic_ir` columns are the per-date ratio and do not read the lag.

`test_08x_forecast_evaluation.jl` pins the kernel against a hand computation at each lag, the
lag derivation, the two tables' per-row lags, and the null: a persistent forecast against an
independent target, over many seeds, whose corrected statistic is dispersed like a unit normal at
every depth of the holding-period table while the plain one widens with the depth. The
oracle-parity literals of the holding-period table at a stride of one are kept as the plain
statistic and asserted as a deliberate divergence, beside the corrected one.

## Amendment (2026-09-25)

**A rank statistic ranks a tie by a named rule, and the default gives equal values their mean
rank.** The rank helper gave the values of a tie consecutive ranks in the order of the asset axis,
so the order of the assets set part of every rank statistic of a tied cross-section: a constant
forecast scored a Spearman coefficient of `1` or `-1`, set by that order alone, where its Pearson
coefficient is `NaN`, and two equal forecasts took two different weights in the `:rank` book.
Issue [#1332](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1332) records it.

The oracle ranks the same way through an unstable sort, so on a tied
cross-section its answer comes from its sort algorithm and not from a rule. A tie block of five
or twelve values kept the asset order, and one of seventeen or more did not, when measured with
one version of the numerical library it runs on. There is therefore no behaviour of the oracle on
tied data that the port can reproduce in general, and on data with no tie the two rules give the
same ranks, so parity there is unchanged bit for bit.

The decision is a `ties::Symbol` choice with two values, `:average` and `:ordinal`, and
`:average` is the default. It is a field of `ForecastEvaluationResult`, set by
`forecast_evaluation`, and `forecast_ic`, `forecast_factor_correlation` and the `:rank` book of
`forecast_portfolio` read it, so every statistic of one evaluation ranks a tie by one rule, as it
reads one `min_count`. The summary refuses two evaluations whose rules differ, as it refuses two
thresholds. The cross-sectional diagnostics, `exposure_ic`, `exposure_ic_summary`, `idio_vol_ic`,
`idio_vol_residual_dependence` and `plot_cumulative_exposure_ic`, take it as a keyword with the
same default. The rule is a named symbol and not a flag, as ADR 0044 decides for a named choice.
`:ordinal` stays so that a caller can reproduce the oracle's numbers where its sort keeps the
asset order, which the parity fixtures of `test_08s` and `test_08t` do.

## Amendment (2026-09-29)

**The book carries its weights over a date with no scorable asset.** The decision that keeps such
a date says that no statistic reads the difference from the oracle, which drops the date. The
parity measure of [#1389](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1389)
found one that did. `forecast_portfolio_weights` left the row of the kept date at zero, so the
turnover of the next date read a trade out of an empty book, the whole gross of the new book, and
`mean_turnover` moved with it. The forecast states nothing at such a date, so the date is no
rebalance: the row now copies the book of the date before it. The return and the turnover of the
kept date stay `NaN`, and the turnover of the next date reads the trade between the two books
around the gap, which is the oracle's number. A date with one asset or a flat signal still holds
no book, because the forecast states no spread there, and the oracle agrees.

The coverage is still the one statistic that reads the kept date, by design: it counts the date as
silenced, so the least coverage of a summary can be `0` where the oracle's, over the dates it
kept, cannot.

`test_08x_forecast_evaluation.jl` pins every per-date series, the forward-window tables,
the calibration curve and the summary against the oracle on nine cases, and the two differences
this ADR rules (the t-statistic of an overlap and the kept date) by identity.

## Amendment (2026-10-07)

[#1416](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1416) kept three rules of
this ADR and asked for the oracle's rule beside each one.
[#1512](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1512) built them.

**A silenced date has coverage zero, and the summary also reports the coverage over the scored
dates.** The stride defines a fixed schedule of dates, and coverage is the share of the universe
scored at each scheduled date. So a scheduled date whose universe is not empty and at which
nothing is scored has coverage zero, and the mean coverage counts it. The oracle drops the date
and averages over the dates it kept, which conditions on success and overstates the coverage. The
summary now also reports `n_silenced`, the count of such dates, and `mean_coverage_scored` and
`min_coverage_scored`, the coverage over the dates that scored an asset. With `J` dates of finite
coverage, `mean_coverage_scored = mean_coverage * J / (J - n_silenced)` exactly, and the two
scored figures are the oracle's coverage.

**The forward-window tables take `ppy`.** Annualisation is a linear rescale: the mean times `p`
and the ratio times `sqrt(p)`. The tables build each window with the `ppy` of the evaluation, so
a table and the summary of one evaluation share their units, and that stays the default. The
oracle's tables are per period whatever its factor is. `forecast_holding_period` and
`forecast_decay` now take `ppy`, so `ppy = 1` gives the oracle's per-period tables from the same
evaluation as an annualised summary.

**A comparison is paired, and a listing is a separate product.** A comparison of skill needs one
estimand (the target, the horizon and the lag), one sample (the dates and the universe) and one
unit (`ppy`). The tests of forecast comparison are defined on a common sample. So the refusal of
evaluations that are not comparable stays the guard of the summary. `paired = false` gives a
listing: it stacks the summary of each evaluation on its own and runs no check, which is the
oracle's table of evaluations. Its `ppy` holds one entry per forecast. A difference between two
rows of a listing is not a difference in skill, and the docstring says so. `align = true`
re-dates the evaluations onto one grid, so it does not give the oracle's rows, and the two
keywords conflict by name.

**The descriptor Neutralisation fits an intercept by default.** The Consequences above state that
both Neutralisation sites fit with no intercept. The site of `DescriptorScores` no longer does:
[#1521](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1521) set its default to
`cre = CrossSectionalLinearRegression(; intercept = true)`, which reverses #950. The residual is
then orthogonal to the constant and to each target, so the score is uncorrelated with each target
under every design. `cre = CrossSectionalLinearRegression(; intercept = false)` gives the oracle's
rule. The Neutralisation of a Factor Exposure reads the `cre` of the prior, and it does not change.

## Amendment (2026-10-12)

**The test of a mean coefficient is a Mean Test, and the default is a fixed-bandwidth wild
bootstrap.** The amendment of 2026-09-19 set the order of the long-run variance to the overlap of
the forward windows. That order reads no dependence past the overlap. A coefficient series that is
persistent past it, such as a factor-like forecast whose coefficient follows a slow regime, was
still overstated, and the normal law is a poor reference for a long-run variance in a short series.
Measured on a no-skill series of 60 dates at the 5% level: an AR(1) series of coefficient 0.5 at a
stride of the horizon, where the order is zero, was rejected 27.9% of the time, and an MA(4)
series at its exact overlap order 10.6% of the time, 20.1% at 24 dates. The untapered sum can also
be negative, and the statistic is then `NaN`.

The decision follows the source `demetrescu2026robust`: a long-run variance at a fixed bandwidth
`B = b * T`, where `T` is the span of the series, with the p-value read off a Gaussian wild
bootstrap of the studentised mean. On the same cases with the Bartlett kernel at `b = 0.4` the
rejection rates are 6.9% and 9.1%, and 5.7% for the AR(1) case at 250 dates, where the overlap rule
still gives 25.4%. The remaining distortion of the MA(4) case is the one the source reports for
strong serial correlation in a short series. A block multiplier of the overlap length moved it from
9.0% to 8.7% and was not adopted.

Every value of the test is a field, and none is fixed in the code:
`WildBootstrapMeanTest(; kernel = BartlettKernel(), b = 0.4, span = FiniteEntrySpan(), n_sim = 1_999,
q = 0.05, min_obs = nothing, min_periods = nothing, rng = Random.default_rng(), seed = nothing)`.

- **The defaults of the kernel, `b` and `n_sim` are those of the source.** Its simulations
  recommend a mid bandwidth and find the Bartlett kernel more powerful than the quadratic spectral
  one, and its application draws 1,999 times. The level `q = 0.05` is the one of the library: the
  source uses 0.1 in its simulations and 0.01 in its application. The source also states the
  residuals of an AR(1) fit as an option for the multipliers, and the test does not take it. A smaller `b` gives more power and a larger distortion: at `b = 0.1` the AR(1) case was
  rejected 10.1% of the time and the power against a shift of 0.6 standard deviations rose from
  0.47 to 0.64.
- **The kernel** is an extension point, `AbstractLongRunKernel` with `long_run_kernel_weight`. The
  library ships `BartlettKernel` and `QuadraticSpectralKernel`, the kernel of equation 2.7 of
  `andrews1991`. The weight of the quadratic spectral kernel reads its Taylor series for
  `|z| < 1`, because the closed form cancels there: at a lag of `1e-4` bandwidths it lost nine
  digits.
- **The draws** are an extension point, the field `alg`, an `AbstractBootstrapDraws`. Every
  algorithm draws the same law, and they differ in cost. `ObservationDraws` draws one multiplier per
  finite entry. Under Bartlett it reads sums of windows, linear in the length of the series, and
  under any other kernel one matrix product per block of draws, quadratic in it. Every kernel reads
  its multipliers in one order, so two kernels compare on the same draws. The statistic of a draw
  reads the multipliers only through the sum of the product and its sums against a factor of the
  matrix of the weights. These sums are jointly Gaussian, so `QuadratureSumDraws` and
  `EigenSumDraws` draw them directly. `QuadratureSumDraws` takes the factor from a Gauss-Legendre
  rule on the band of the quadratic spectral kernel. Its node count depends on `b` alone, is the
  least whose Bernstein-ellipse bound holds at `tol` (`trefethen2019`, Theorem 19.3), and a caller
  can give a count. A fixed count is wrong at a small `b`: 32 nodes err by 0.57 at `b = 0.02`.
  `EigenSumDraws` takes an exact eigen factor, so it reads every kernel. `QuadratureSumDraws` is the
  default of the quadratic spectral kernel: at 5,000 dates and 9,999 draws a test took 22 s under
  `ObservationDraws` and 11 ms under it. `ObservationDraws` is the default of every other kernel.
- **The observed sum** under `QuadratureSumDraws` is its field `form`, an `AbstractLongRunForm`.
  The quadratic spectral kernel weights every lag, so the exact sum, `ExactLongRunForm`, costs
  `O(n^2)`: 1.2 s at 50,000 dates, where the draws cost 0.1 s. The default `FeatureLongRunForm` reads
  the sum through the features of the draws, `‖Φ'd‖²`, at `O(n K)`: 0.8 ms at 50,000 dates and
  `1.3e-14` from the exact sum. The observed statistic then reads the kernel of the draws. A test
  takes 6.8 ms at 1,000 dates, 25 ms at 20,000 and 66 ms at 50,000, linear in the length; the
  oracle takes 14, 57 and 118 ms.
- **The span** that the bandwidth and the history rule read is `FiniteEntrySpan`, the entries from
  the first finite one to the last, or `FullGridSpan`, every position of the grid. A missing entry
  inside the span keeps its position under both.
- **The interval** of the mean is the symmetric percentile-t interval of the bootstrap at the level
  `1 - q`. Its order statistic is read off the same division that gives the p-value, so it excludes
  zero exactly when the p-value is at most `q`. A product `q * (M + 1)` can round below an integer,
  as `0.29 * 100` does, so the order is not read off it.
- **The minimum-data rules** `min_obs` and `min_periods` answer `NaN` for a series with fewer finite
  entries, or with a span that holds fewer windows. The test receives the window of the grid,
  `horizon // step` from `forecast_ic_window`, as an exact ratio, so `T / window` is the count of
  holding periods the history covers, `T * step / horizon`. A test that received only `lags` would
  count windows of `cld(horizon, step)` dates, which is fewer periods whenever the stride does not
  divide the horizon. The summaries keep `lags` and take `window = lags + 1` beside it, and refuse
  two that state different overlaps.
- **The scale of the statistic is the source's by default.** Every autocovariance divides by
  `n - ddof`, with `ddof = 0` the divisor `n` of the source. The divisor scales the observed
  statistic and every bootstrap statistic by one factor, so it moves the t-statistic alone and no
  p-value and no interval. `ddof = 1` gives the divisor `n - 1` of the summary's variance. The sample
  size is the count of finite entries: a missing date keeps its position and is no observation.
- **The generator** follows the convention of the library, resolved once per summary by
  `resolve_rng`, so a seeded test is reproducible and the series of one summary take different
  draws.

The oracle has the same test since v1.8.6: the quadratic spectral kernel at a bandwidth of `0.1` of
the span from the first finite date to the last, the divisor `n`, 9,999 draws at a fixed seed of
the same Gaussian sums as `QuadratureSumDraws`, and `NaN` under 20 dates, under 10 holding periods
or for a series of constant value. `WildBootstrapMeanTest(; kernel = QuadraticSpectralKernel(),
b = 0.1, n_sim = 9_999, seed = 0, min_obs = 20, min_periods = 10)` states each of these. On 181
series of six processes and three lengths, its t-statistic equals the oracle's to `2.4e-13`, and
the p-values and the intervals agree within the Monte Carlo error of two generators. Over 250 to
1,000 no-skill series a cell, the sizes of the two agree within that error in every cell. Three
differences are kept, because each is the
correct rule. The oracle fixes 32 nodes, which holds at its fixed `b = 0.1` alone. Its interval
excludes zero when `p < 0.05`, a test of level `499 / 10,000`, where `p <= q` gives the level `q`.
It calls a series constant when its spread is under `1e-12` of its size, a fixed tolerance. The
library calls a series constant when its largest centred deviation is at most `n * eps(T)` times its
largest absolute entry, with `T` the type of the mean and zero for a `Rational`: the round-off
bound of the sum that the mean reads. A series whose entries are one ulp apart, such as `0.3` and
`0.1 + 0.2`, then answers `NaN`, and not a statistic of the order of `1e16`. The oracle needs one
entry more than the library at a stride above one: it counts the history as the base periods from
the first date to the last, `(T - 1) * step + 1`, where the library counts `T * step`, each entry
as its own stride. The library's count is the number of independent windows with the variance of
the mean of the overlapping ones, and counts `T` windows that do not overlap as `T`. The
default of the library holds its size better under strong dependence: an AR(1) series of
coefficient 0.8 at 60 dates is rejected 11.1% of the time against 16.4% for the oracle's rule, at
a cost of power under weak dependence, 0.61 to 0.66 against 0.71 to 0.74 for independent series.

The rule of 2026-09-19 stays available as `OverlapMeanTest`, with two corrections. The sum `Q` of
the centred products reads deviations from the sample mean, so its expectation is not `n` times the
long-run variance. Under the null hypothesis each entry is a sum of `window` independent periods, so
two entries `j` apart have the correlation `max(1 - j / w, 0)`, and `E[Q] = tr(M W M Σ₀)` with `M`
the centring matrix and `W` the band of width `2L + 1`. The divisor `n - 1` of 2026-09-19 is
unbiased at `L = 0` only. The field `law` sets the divisor and the degrees of freedom of the
Student law. The default `NullMomentLaw` divides by `n tr(M W M Σ₀) / 1'Σ₀1`, which makes the
variance of the mean unbiased at every length and with every gap, and takes the degrees of freedom
of Satterthwaite (1946), `tr(M W M Σ₀)² / tr((M W M Σ₀)²)`, which match the variance of `Q`. Both
read every entry of the band once through two prefix sums of the mask, so a test costs 2 to 15
times a test under `BandCountLaw`: 1.8 ms against 0.12 ms at 5,000 dates and a window of 20, where
the bootstrap default takes 97 ms. `BandCountLaw` keeps `n - 2L - 1` for both. That divisor is almost unbiased for the variance
of the mean, 51 against an exact 51.17 at `L = 4` and 60 dates, because two edge terms of order `L`
cancel. Its degrees of freedom are not: the untapered sum varies as a chi-squared law with 8.1
degrees of freedom there, not 51. Measured on a no-skill series of overlapping windows at the 5%
level, the released rule `n - 1` with the normal law rejected 19.9% at `L = 4` and 24 dates and
10.6% at 60, over 20,000 seeds. Over 100,000 seeds, `BandCountLaw` rejected 11.2% and 7.8%, 5.7% at 250 dates,
and 12.4% at `L = 19` and 120 dates. `NullMomentLaw` rejected 4.1%, 4.9%, 5.0% and 4.5%, and 4.9%
and 4.7% with four and five gaps. At `L = 0` both laws are the classical t-test, and the statistic
is bit for bit the one it was, so the parity of the plain statistic at a stride of the horizon
holds. A series whose span is at most `L + 1` entries has no statistic. No law reads persistence
past the overlap, so the bootstrap test stays the default.

Every summary of an information coefficient takes the test as the keyword `mt`:
`exposure_ic_factor_summary`, `exposure_ic_summary`, `forecast_ic_summary`,
`forecast_holding_period`, `forecast_decay` and `forecast_evaluation_summary`. Each summary gains a
two-sided p-value and the two bounds of the interval beside its t-statistic: `p_value`,
`mean_ci_lower` and `mean_ci_upper` in `ExposureICSummaryResult` and in the `NamedTuple` summaries,
and the same three names behind `spearman_` and `pearson_` in `ForecastSummaryResult` and in the two
forward-window tables. Under the default the t-statistic is not on the scale of the normal law, so
the p-value or the interval is the figure to read. `lags` keeps its meaning, and `window` joins it. The mean, the standard
deviation, the ratio and the hit rate do not change.

The oracle states the plain statistic. The parity fixtures of `test_08x` and `test_08r` that pin a
t-statistic pass `mt = OverlapMeanTest()`, and new testsets pin the default against a hand
computation, the bootstrap against a computation draw by draw on both paths, the interval against
the p-value, and the size against a no-skill series that is persistent past the overlap.

## Amendment (2026-11-02)

**The summary of one evaluation gives scalar fields.** The decision *One columnar summary is also
the comparison* made a single evaluation the length-1 case of the summary.
[ADR 0227](0227-a-performance-summary-gives-one-entry-for-each-series-and-its-shape-follows-the-type-of-the-input.md)
states one rule for every columnar summary of the library: the shape follows the type of the
input. `forecast_evaluation_summary(fe)` now gives scalar fields, equal to entry 1 of the vector
method on `[fe]`, and each quantile spread becomes a vector over the tail fractions. The vector
method gives vectors, also for a vector of one. `covariance_forecast_summary(cfer)` takes the same
rule. The summary is still the comparison: a vector of evaluations is one call, and a caller who
wants a table of one evaluation passes `[fe]`. Issue
[#1934](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1934) made the change. It
breaks the two released methods for one item, because a length-1 vector became a scalar.

## Amendment (2026-12-28)

**A book and a spread are annualised by the length of their window.** A forward target is the mean
of `horizon` returns, and the books read it as the return of one observation. So the annualised
volatility was too small by `sqrt(horizon)`, and each ratio too large by the same factor, in the
books, the spreads, the summary and the two forward-window tables. The oracle has the same rule.
We leave it, because the ratio of a book of independent returns must not depend on the window that
the evaluation reads. A fixture of the parity suite states the oracle's figures at `sqrt(horizon)`.

`forecast_book_summary` summarises the series at `ppy / horizon` windows in a year and scales the
figures by `horizon`. It does not scale the series before the call, because the rule of a constant
series reads the round-off of a return, and a scaled constant book would get a volatility of
round-off and a ratio without meaning.

The number of windows in a year does not depend on `step`. Two figures do. The path of the drawdown
and of the two cumulative figures adds `min(horizon, step)` observations for each date, so
overlapping windows count no return twice. The standard error of the Sharpe ratio reads the count
of dates divided by `forecast_overlap_factor`, the inflation of the variance of the mean of
overlapping windows. In a simulation of 6000 paths of independent returns, with a window of 21
observations at each observation, the spread of the Sharpe ratio was `0.323`. The standard error
was `0.071` with the count of dates and `0.326` with the corrected count.

The factor sums the overlap of the pairs of dates that are present. It is exact for each number of
dates, and a date with no score shares no window. A factor from `horizon` and `step` alone counts the
windows of the missing dates. With a window of two observations and each second date missing, the
spread was `0.358`. The standard error is `0.356` with the pairs, and `0.504` with that factor.

A horizon of one keeps every bit. `summary.ppy` of a book is the number of windows in a year, and
`ppy` of the evaluation and of its summary keeps the observations in a year. Issue
[#3186](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3186) made the change.

## Amendment (2026-12-29): the count of quadrature nodes is a rule (#2923)

The field `tol` of `QuadratureSumDraws` moves into `ToleranceNodeCount(; tol = eps)`, the default of the
field `nodes`. It takes the least count whose bound holds at `tol`, as before. A caller states a count,
a rule with another tolerance, or a function of the largest angle.

## Amendment (2026-12-31): the target decides no weight, no tail and no start (#3250, #3251)

The target of a date is the return after it. Which targets will be missing is not known at the
date, so nothing that the forecast states can depend on it. Three rules of this ADR read the
targets, and each one changes.

**The book and the tails read the forecast alone**
([#3250](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3250)).
`forecast_portfolio_weights` builds the book of a date from each asset with a finite forecast, on
the universe that the pairing wrote into it. Before, an asset also needed a finite target, so it
left the book before a delisting, and the other weights were scaled again to 200 % gross. On 1000
dates and 50 assets with 2 % of the returns missing at random, that added 13 % to the mean turnover
of the `:rank` book. `forecast_quantile_spread` cuts its tails from the same assets.

- A held asset with no target adds zero to the return of the date. That is the rule of a Held Gap in
  the net returns, `filter_held_gaps`. The alternative is to scale the other weights again, which is
  the defect.
- The mean of a tail reads the targets that exist, and a tail with none gives `NaN`. A spread is a
  difference of two means and not a book, so a missing target is no zero there.
- `min_count` still counts the scored pairs, for the book, the spread and the coefficients alike.
- The amendment of 2026-09-29 carries the book over a date with no scorable asset. It now holds only
  where no forecast is finite. A date with forecasts and no target is a rebalance, and it gets the book
  of its forecasts.

The coefficients, the coverage and the calibration are statistics of pairs, and they do not change.

The two rules agree at each date where no held asset lacks a target. The gapped summary of `test_08x`
holds dates where one does. A hand computation pins its book and spread columns, and the stored
literals pin its columns of pairs.

**The dates start at the first forecast**
([#3251](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3251), ruled by the maintainer
on 2026-12-30). The decision *The evaluation dates bound the sample* started them at the first
observation with a pair. With `step > 1`, one missing row of targets at the start then moved each
date, and two evaluations that differ in that row could share no date. The start is now the first
observation with a finite forecast, and the end stays the last observation with a pair. A date at the
start with no target gives `NaN` and is a silenced date, as an inner one is. At `step = 1` an
evaluation gains only such dates.

An evaluation in which no date has a pair raises, as before. With `step > 1` that includes a sample
whose pairs all lie between two dates, and the message names the smaller step that reaches them. A
grid of `NaN` alone was rejected, because every statistic above it would then be empty or raise with
no word about the cause.
