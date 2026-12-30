---
status: accepted
---

# A fitted forecast calibrates on the forecasts it published

## Context

`TargetReturnForecast` fits a regression target on a transformed forward return, so its
prediction has no unit. One exponentially weighted scalar regression of the forward return on the
prediction puts it into return units. The field `cv` chooses the predictions that this regression
reads. Its default was `KFold()` (#1418): five consecutive folds, no purge.

[#1567](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1567) found three faults in
that default.

1. `target_forecast_samples` writes the samples observation by observation, and `KFold` cuts
   consecutive blocks. So the model that predicts an early fold trains on later observations.
   The calibration slope is a measure of skill, and skill is an out-of-time quantity.
2. Under `horizon > 1` the forward windows at the edge of a fold overlap those of the next fold,
   because `purged_size = 0`.
3. A new observation moves every fold edge, so a step of the carry fold of
   `CrossSectionalFactorPrior` cannot fold the member. It must refit every row.

The oracle runs k-fold in its batch fit and predict-then-update in its step. These are two rules,
so its step does not equal its batch fit: on #1567 the calibration coefficient moved by 1.78 times
its own size. The maintainer chose the rule that is "more mathematically correct/justifiable" as
the default.

## Decision

**The default `cv` of `TargetReturnForecast` is `PrequentialCalibration()`.** Under it each matured
observation `t` reads the prediction of the model fitted on the valid samples whose target had
matured at `t`, the observations up to `t - lag - horizon + 1`. That prediction is the forecast the
member publishes at `t`, before its calibration. The batch fit and a step run this one rule.

| `cv` | The predictions that the calibration reads | Folds one row? |
| --- | --- | --- |
| `PrequentialCalibration()`, the default | the forecast of each observation from the targets matured at it | yes, under `LinearModel()` with no keyword argument, the default target. Another target refits every matured row, which is exact |
| a `CrossValidationEstimator`, such as `KFold()` | out of fold, the default before this ADR | no: the carry refits every row, which is exact |
| `nothing` | in sample | no |

**Why it is correct.** No prediction reads a later observation. The forward window of the last
training row, `t - lag - horizon + 1`, ends at `t`, so no training target overlaps the target of
the row it predicts. The rule is the one under which the forecast is used.

**The warm-up.** An observation predicts `NaN` while no valid sample matured before it. This is the
warm-up of the member itself: its forecast is `NaN` until the target of one observation has
matured. The calibration counts its own warm-up in `min_obs`. `warmup` (`NaNWarmup`,
`InSampleWarmup`) still acts under a cross-validation estimator alone.

**The model.** `LinearModel()`, a `LinearModel` with no keyword argument, folds its fit. The member
adds the valid samples of each observation to `X'X` and `X'y` through `normal_equations_add!`, one
sample at a time in the order of the samples, and solves them through a Cholesky factorisation with
pivots. A collinear column takes a zero coefficient, as `GLM.LinearModel` gives it under its
default `dropcollinear = true`. The model of the latest observation is the exported Result
`NormalEquationsFit`, the end of the same fold, which carries `XtX`, `Xty`, `n` and `coef`. A sum
over many ranges, taken one range after the other, is the sum over their union to the last bit,
so a fold that continues from the carried sums equals the batch fit.

Every other regression target, `LinearModel` with keyword arguments among them, fits again on the
matured samples at each observation that adds one. This is exact. It costs one fit for each
observation, where the k-fold rule cost five, so a slow target on a long panel can state
`cv = KFold()`. Under `KFold()` and `nothing` the model stays the fit of the target through
`StatsAPI.fit`, as before.

**Naming.** The type names the rule, `PrequentialCalibration`, after the prequential principle of
statistical forecasting: a forecaster is judged on the forecasts it issued, each from the data
before it. The field keeps its name `cv`, because a cross-validation estimator stays one of its
values.

## Consequences

- Every stored output of a calibrated `TargetReturnForecast` that took the default moves. Each
  oracle case states `cv = KFold()` now, because the oracle calibrates out of fold in its batch
  fit: the cases of `test/test_12z_parity_return_forecasts.jl`, the grid cases `FcTarget` and
  `FcTargetIntercept` of `test/parity_grid.jl`, and the warm-up case of
  `test/test_08x_return_forecasts.jl`. The uncalibrated cases keep the default, so the oracle
  checks `NormalEquationsFit` against its own least squares fit.
- The calibration coefficient can change sign. On the panel of the leverage-one case of
  `test/test_12zb_parity_cs_prior_carry_fold_pairs_and_panel_rows.jl` (1200 rows, 40 assets, two
  `Passthrough` scores), `KFold()` gives 1.874 in the return unit and 0.445 in the Sharpe unit. The
  prequential rule gives -2.020 and -2.069. Out of time, the forecast of those scores has the wrong
  sign over the recent rows that the calibration weighs most. The k-fold rule also trains each fold
  on the rows after it, and its slope is positive.
- `rf.model` of the default is a `NormalEquationsFit`, not a `GLM.LinearModel`. It answers
  `StatsAPI.coef` and `StatsAPI.predict`. Measured on a random design of 1500 samples and 3
  columns, its coefficients equal those of `GLM.LinearModel` to 1.2e-15 relative, and a collinear
  column takes the same zero coefficient.
- `target_forecast_uncalibrated` takes the number of assets as a last argument.
- One function, `return_forecast_step`, runs the rule (#1581) under `LinearModel()` with no keyword
  argument, as `target_forecast_folds` answers. Every other target fits each matured sample again
  through `target_forecast_prequential`, and the carry fold refits the member. The batch fit runs
  `return_forecast_step` over every observation from an empty state. A step of the carry fold of
  `CrossSectionalFactorPrior` runs it over the new observations and the observations whose target
  matures at the step, from the state that the carry keeps: the normal equations, the model, the two
  calibration regressions, and the coefficients that predicted the observations whose target has not
  matured. So the carry keeps the panel rows of the look-back of the Descriptors alone, and the step
  and the batch fit do the same arithmetic. Under `whole_history`, the member trains on the last
  `lag + horizon - 1` rows before the block. When that gap is longer than the lag of the prior, the
  first of those rows are rows of the Descriptor warm-up of the prior, so the carry keeps their
  scores, once, before the scores of its histories (#1588).
- The forecast that the member publishes at an observation is the forecast of a fit through that
  observation. So the carry gives a slot that reads the Return Forecast history the rows of the
  fold, and fits no member again for it.
- [ADR 0186](0186-an-oracle-mode-is-built-when-a-caller-cannot-reach-its-output-and-ten-differences-are-deliberate.md)
  states the warm-up under a cross-validation estimator, and
  [ADR 0194](0194-a-fitted-return-forecast-neutralises-its-scores-so-its-orthogonal-part-carries-the-scale-of-its-fit.md)
  reads `κ⊥` off the same predictions as `κ`, prequential by default.

## Amendment (2026-12-22)

A cross-validation estimator can test a sample in more than one split.
`CombinatorialCrossValidation` tests each sample once on each of its paths, and the windows of a
`MultipleRandomised` can overlap. The member raised for the first, and it kept the prediction of
the last split for the second
([#2967](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2967)).

**The field `paths` states how these predictions enter the calibration, and its default is
`PooledPathCalibration()`.** Each prediction enters the regression once, by the sum of the normal
equations over the paths. The published forecast comes from one model, and so does each prediction
that the regression reads.

**`MeanPathCalibration()` is the second rule.** Each sample enters the regression once, with the mean
of its finite predictions. A path that does not test a sample is out of its mean, and a sample with
no finite prediction does not enter. A sample weighs the same whatever its count of predictions is,
where the pooled rule weighs it by that count. The maintainer ruled both members and the default. When
every sample has the same number of predictions, both rules have the same cross product, and the
square of a mean is at most the mean of the squares. So the slope on the mean is never smaller in
absolute value than the pooled slope. A new rule subtypes `AbstractPathCalibration` and adds a
method of `target_forecast_paths`.

Neither rule is nearer to the published forecast on every target, so both are offered. The table
gives medians over simulated samples with 6 folds and 2 test folds for each split. The variance of
the signal is 0.1 of the variance of the noise for least squares, and 0.5 of it for the nearest
neighbour. *Needed* is the slope of the true signal on the forecast of the model fitted on every
sample, out of sample. *Noise* is the mean squared error against the true signal.

| Target | Pooled slope | Slope on the mean | Needed | Noise: pooled, mean, published |
| --- | --- | --- | --- | --- |
| least squares, 20 scores, 400 samples | 0.553 | 0.612 | 0.651 | 0.082, 0.064, 0.054 |
| nearest neighbour, 2 scores, 300 samples | 0.323 | 0.415 | 0.329 | 1.01, 0.69, 1.01 |

A split trains on fewer samples than the published model. On a least squares target that adds
noise, so both slopes are low and the pooled slope is lower. On a target that changes much with its
sample, the mean removes noise that the published model has, so its slope is too high.

`κ⊥` reads the same predictions. Under the pooled rule the orthogonal split runs on each path by
itself, and under the mean it runs once, on the cross-section of the means.

The warm-up counts two valid samples for each test fold of one path, through
`calibration_fold_count`. The split count of a scheme with more than one path is larger than the
fold count of a path, so it asked for more samples than two for each fold. A scheme that tests each
sample at most once keeps its values to the last bit.

## Amendment (2026-12-23)

[#2984](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2984) and
[#3013](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3013) found two walk-forward
schemes that failed. A walk-forward with a small test window calibrated on a short history and lost
its slope on a longer one. A walk-forward over dates always raised.

**The warm-up ends when the folds of the scheme fit the samples.** The amendment above counted two
valid samples for each fold. The fold count of a walk-forward grows with the samples. With a test
window of one sample, `m` samples have `m - train_size` folds, so `m >= 2 (m - train_size)` is false
for every `m` above `2 train_size`. The slope was finite up to that count, and `NaN` for ever after
it. `calibrates_out_of_fold` now replaces `calibration_fold_count`, and it asks each scheme for the
samples that its own folds need:

| Scheme | The folds fit when |
| --- | --- |
| `KFold` | the smallest fold holds two samples, and more than the purge and the embargo |
| `CombinatorialCrossValidation` | the same, with the purge two times when a training fold can lie between two test folds |
| `IndexWalkForward` | one training window and one test window fit |
| `DateWalkForward` | the dates give one fold that trains on an observation |
| `HindsightSplit` | the samples reach `start` |
| `MultipleRandomised`, no window size | its walk-forward fits the samples |
| `MultipleRandomised` over a scheme that counts samples | the window fits, and its walk-forward fits the window |
| `MultipleRandomised` over a scheme that cuts at dates | the window fits, and one window of that length has such a fold |
| any other scheme | there are two samples for each split |

A plain `KFold` and a plain `CombinatorialCrossValidation` keep the rule of two samples for each fold.
A scheme that raised on a short sample, such as a purged `KFold` with small folds, is in its
warm-up there. A configuration that no longer sample cures still raises. Examples are a `CountOf`
window that is shorter than the training window inside it, a function that asks for a window of fewer
than two samples, which breaks the contract of a window size, and a purge that empties every training
window of a scheme that cuts at dates.

A purged `CombinatorialCrossValidation` with more test folds than training folds also moves the other
way. Its short splits had an empty training set, and least squares gave them the coefficient zero. The
slope was finite on such predictions, and it is `NaN` now until each training set holds a sample.

**A calibration leaves out a fold that no model can use.** A gap in the calendar, such as a closure of
two weeks under a weekly schedule, can leave a date fold with no training observation. No later
observation removes the gap, so a calibration that raised there could not continue. It keeps the
other folds. When no fold trains and the purge is the cause, no later observation helps either, and
the calibration raises. The split of a backtest is unchanged: it raises on each such fold, because a
backtest with a fold less is another backtest.

**A random window of dates is drawn among the windows with a fold.** Two windows of the same length
can differ under a calendar schedule: one holds a fold and the other holds none. The start of a
random window moves with the history, so a rule that reads one draw gives a slope on one day and none
on the next. `calibration_split` draws a window as the split of a backtest does, and keeps it when it
has a usable fold. Otherwise it draws once more, among the windows that have one. With `n` windows,
of which `g` have a usable fold, each of these has the probability `1/n + (n - g)/(n g) = 1/g`. The
scheme is in its warm-up only while no window of the history has a usable fold, and more
observations add such windows and remove none. The maintainer chose this rule on 2026-12-24.

| Rule | What it gives |
| --- | --- |
| Draw, and draw once more among the windows with a fold (chosen) | An exact uniform draw among the windows that calibrate. A draw that worked keeps its bits. The slope does not go away. The search for the windows runs only after a draw with no fold. |
| Find the windows with a fold first, and draw one of them | The same distribution. Every draw changes, and every calibration pays for the search. |
| Draw again up to a count | The count can end with no fold, so the slope can go away by chance, and the count is one more field to set. |
| Leave out a window with no fold | The slope comes and goes as the history grows, when every drawn window has no fold. |
| Raise, as the split of a backtest does | An online stream stops on a day that the caller cannot foresee. |

A schedule that no window can hold, such as twelve months of training in a window of 100 days, stays
in its warm-up. The docstring of `cv` states the length that a window needs.

**A scheme that cuts at dates splits the observations.** A sample is a pair of an observation and an
asset, so `N` samples share one timestamp, and a `ReturnsResult` refuses a repeated timestamp.
`calibration_folds` gives a `DateWalkForward` one row for each matured observation, with its
timestamp, and then gives each fold the valid samples of its observations. No date is on two sides of
a cut. The sizes count dates and the purge counts observations, as they do on returns data. The
purge of a scheme that splits the samples counts samples. A fold with no valid training sample or no
valid test sample is dropped, because the scores of an early observation can be in their own warm-up.

Two other designs were rejected. A refusal in the constructor removes the scheme that states a
calendar schedule, and the timestamps do exist. Returns data with one row for each sample and a repeated
timestamp need a `ReturnsResult` that accepts duplicates, and the purge then counts samples.

**The prior gives the timestamps to a forecast that reads them.** `CrossSectionalFactorPrior` rebuilt
the returns data of its forecast with no `ts`, in the batch fit and in the rows that its carry fold
holds. `reads_timestamps` answers from the estimator tree whether a fit needs the timestamps, as
`reads_exogenous_series` does for the Exogenous Series. The returns-data method of `prior` passes
`ts` to a prior that answers `true`, so a prior that wraps a `CrossSectionalFactorPrior` works too.
A prior that answers `false` does not receive the keyword, because a prior of a caller can state its
keywords and take no other. An `OpinionPoolingPrior` that answers `true` gives the keyword to each of
its members, as it gives them every keyword. An expected returns estimator can hold a prior, as
`PriorExpectedReturns` does, so `reads_timestamps` walks the fields of a moment estimator, and
`EmpiricalPrior` answers for its two estimators. A windowed estimator cuts the timestamps to its
window, and the refit arm of an online selection rule gives them to its forecaster. No other forecast has a new check, and a stream with no timestamps keeps its steps.
The carry fold refuses a step whose timestamps are present on one side alone.

The refit route of the online step keeps no timestamps. `SampleBufferState` has no slot for them, so
`Online(CrossSectionalFactorPrior(…))` and an online step that refits a wrapping prior raise an error
that says so. The slot is a change of its own, because every online estimator shares that buffer.

**The purge of a causal calibration is stated, and the default stays zero.** The target of
observation `s` matures at `s + lag + horizon - 1`. The last training observation of a date fold is
`lo - purge - 1`, with `lo` the first test observation. So every training target has matured at `lo`
when `purge >= lag + horizon - 2` observations. A scheme that counts samples can cut after the last
asset of an observation, so it needs `purge >= N (lag + horizon - 1) - 1` samples. The docstring of
`cv` states both counts. A default that depends on the lag and the horizon would give the scheme
another meaning here than on returns data.

**A caller can state the three answers.** `reads_timestamps`, `splits_by_date` and
`calibrates_out_of_fold` are public, and the interfaces of `AbstractReturnForecastEstimator`,
`AbstractPriorEstimator` and `CrossValidationEstimator` name them as optional methods, as
`carry_folds` is. `CrossValidationEstimator` is public for that reason.

`DateWalkForward` refuses timestamps that are not in increasing order, on returns data and in the
calibration. It finds the rows of a date by a sorted search. `ReturnsResult` does not refuse them,
because a scheme that counts rows reads no order, and such data works there today.

## Amendment (2026-12-24)

**The sample buffer records the timestamps of a prior that reads them.** Issues #3063 and #3064.
The refit route of the online step now has a slot for the timestamps, so `Online` of a
`CrossSectionalFactorPrior`, and of each prior that wraps one, gives the answer of the batch fit
under a `DateWalkForward`. The exception that this ADR stated for the refit route is gone.

- `SampleBufferState` holds `ts`, which is `nothing` for a prior whose `reads_timestamps` answers
  `false`. The type decides it, so any other stream has no new check. The slot follows the rows in
  each operation: the append, the growth, the compaction, the cap, the drop of a Shared Series gap,
  the merge, the copy and the asset view.
- A step whose timestamps do not increase, or do not come after the last row, is refused before the
  buffer changes. A batch fit refuses the same rows, because `ReturnsResult` refuses a repeated
  timestamp and `DateWalkForward` refuses a decreasing one. The carry fold of a
  `CrossSectionalFactorPrior` has the same check, because its buffer records the timestamps of every
  observation, also of one with a Shared Series gap.
- A block whose timestamps have a wider type widens the buffer, for example `DateTime` after `Date`,
  as the concatenation of the two blocks does. A copy into the narrower type cuts the time of day
  with no error.
- `reads_panel_fields` and `reads_exogenous_series` walk the fields of a moment estimator, as
  `reads_timestamps` does, and `EmpiricalPrior` answers for `me` and `ce`.
- The carry of an `EmpiricalPrior` whose `me` holds a prior fits that prior again over the carried
  rows, as it does for each member that does not fold. The carried buffer records the Panel Fields,
  the Exogenous Series and the timestamps that the prior reads.
- The matrix form of `partial_fit!` refuses, by name, a prior that reads one of the three, because a
  matrix carries none of them.

Rejected: the carry folds the prior in `me` with a state of its own, as `BlackLittermanPrior` folds
the prior that it holds. The `EmpiricalPrior` already carries the rows, so a second state holds the
rows, the panel and the series twice. A `WindowedExpectedReturns` between the two has no fold, so it
needs the refit in any case.

## Amendment (2026-12-24, #3074): a prior inside the expected returns takes a step rule

The amendment above rejects a fold of the prior in `me`, because a second state holds the rows twice.
That cost is real, and so is the cost of the refit: each call with no data fits a
`CrossSectionalFactorPrior` again over every row. Which cost is larger depends on how often the caller
reads the estimate. So the choice goes to the caller, behind a type.

- **`PriorExpectedReturns` holds a `rule`.** `RefitOnRead()`, the default, is the form above. The step
  stores nothing more, and no other estimator pays for the rule. `FoldOnStep()` folds the returns data
  of the step into the prior, which keeps a state of its own. Both equal the batch fit up to rounding.
- **The inner prior folds what its batch fit reads.** The step gives it the returns that the member
  reads, `log1p` of them under a horizon, with the panel, the volatilities, the Exogenous Series and
  the timestamps, and no factor returns. An observation with a Shared Series gap reaches it with its
  mark, so its fits drop the row and cut the fixed observation weights, as an outer prior does.
  `fold_prior_step` takes the step and is public, because a prior of a caller adds a method of it.
- **The constructor refuses a prior that does not fold with no `Online`**, with `folds_unwrapped`. The
  message names `RefitOnRead()`. An inner `EmpiricalPrior` folds always, because it fits a member that
  does not fold over its own rows.
- **The rule acts in the `me` of an `EmpiricalPrior` alone.** A window, a shrinkage, a covariance or a
  co-moment around the estimator fits it again. The maintainer ruled that the refusal comes at
  construction where a constructor can know the place (#3074, 2026-12-25). So `assert_fold_rule_place`
  refuses `FoldOnStep()` by name in the constructor of each of the seven priors that hold a moment
  estimator or a regression. The step made no check in four of them, where the rule had no effect. The
  type of the member answers, so a prior with no such rule pays nothing. The exception is a vector whose
  elements have different types, such as `factors`, because the check reads each element. A constructor
  never refuses the direct `me` of an
  `EmpiricalPrior`, at any depth of priors. Whether an outer estimator fits that prior again is a fact
  of the outer step, so the first step keeps its own refusal for it. The other form was a check in each
  of the 13 moment estimators that hold a `me`. It gives the error one constructor earlier, and each
  new moment estimator must then remember the check.
  The forecaster of an online portfolio selection refuses it too. That head folds the returns alone and
  gives its forecaster a first row at which no covariance exists. Under `Online`, and in a batch fit,
  the rule has no effect, as `FoldOnly()` has none there.
- **`carry_folds` stays strict.** A factor prior whose `me` folds a prior answers for that prior, so
  `FoldOnly()` still refuses a step that grows.
- The state of a `CrossSectionalFactorPrior` has no merge and no view of the assets, and an outer prior
  over it under `FoldOnStep()` has neither.

## Amendment (2026-12-25, #3142)

**A column takes a zero coefficient when the factorisation finds it collinear, not whenever it is
collinear.** The sums in `X'X` round, and the default tolerance of the factorisation with pivots
does not bound that rounding. So an exact combination of the other columns can pass the rank test,
and each column of the combination then takes a coefficient. The coefficients differ from those of
a fit that drops the column, and the forecasts agree up to rounding, because each row holds the same
combination. The tolerance does not change.
