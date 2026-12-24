```@meta
Description = "A TargetReturnForecast calibrates under a walk-forward with a small test window and under a DateWalkForward."
```

# [A fitted forecast calibrates under every walk-forward](@id migration-next-forecast-short-folds)

This change corrects the calibration of a `TargetReturnForecast` whose `cv` is a cross-validation estimator. The default, `PrequentialCalibration()`, and `cv = nothing` do not change.

**A walk-forward with a small test window.** Before, the calibration needed two valid samples for each fold. An `IndexWalkForward` with a test window of one sample makes one more fold for each sample. The coefficient was thus finite on a short history, up to two times `train_size` samples, and `NaN` on every longer one, and so was the forecast. Now the calibration starts when the samples hold one training window and one test window, and it stays. The same holds for a `HindsightSplit` and a `MultipleRandomised` scheme. The expected returns of a `CrossSectionalFactorPrior` with such a forecast move from `NaN` to finite.

**A scheme that raised on a short sample.** Before, these configurations raised an error while the samples were few. Now the calibration is in its warm-up, and `warmup` states its value, `NaN` by default:

- A `KFold` or a `CombinatorialCrossValidation` whose purge and embargo take a whole fold.
- An `IndexWalkForward` whose training window is longer than the samples, or whose training window and test window together are.
- A `HindsightSplit` whose `start` is after the last sample.
- A `MultipleRandomised` scheme whose window is longer than the samples.

**A purged combinatorial scheme on a short sample.** A `CombinatorialCrossValidation` with more test folds than training folds can purge a training fold from both sides. Before, some training sets were then empty, and the coefficient was finite on predictions of zero. Now the coefficient is `NaN` until each training set holds a sample. For example, `CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 3, purged_size = 1)` moves from finite to `NaN` on 8 to 11 valid samples. From 12 samples on it does not change.

**A walk-forward over dates.** Before, a `DateWalkForward` in `cv` always raised an `IsNothingError`. Now it works when the returns data carries its timestamps `ts`. Its folds are cut between observations, so its sizes count dates and its purge counts observations. A `CrossSectionalFactorPrior` gives the timestamps to the forecast, in the batch fit and in the online step. Each online step then needs `ts`. The batch fit of a prior that wraps a `CrossSectionalFactorPrior` gives them too, also when a `PriorExpectedReturns` in an `EmpiricalPrior` or in an online selection rule holds it.

A gap in the calendar can leave a fold with no training observation. The calibration leaves that fold out and keeps the others. A `MultipleRandomised` scheme over dates draws its windows among those that hold a fold, so the coefficient does not go away on a longer history. The split of a backtest still raises on such a fold or window.

**A windowed expected returns estimator over a prior.** A `WindowedExpectedReturns` that holds a `PriorExpectedReturns` now cuts the Exogenous Series and the timestamps to its window. Before, it gave the whole Exogenous Series to the prior.

The refit route of `partial_fit!` keeps no timestamps. `Online(CrossSectionalFactorPrior(...))` with such a forecast raises an error that says so, and so does an online step that refits a prior around it. The online steps of `BlackLittermanPrior` and `HighOrderPriorEstimator` fold the prior that they hold, and they work.

**The purge.** The default `purged_size` of a scheme is zero. With `horizon > 1`, state a purge, or the training targets hold returns of the test period. The docstring of `TargetReturnForecast` gives the count for each scheme.

**Timestamps out of order.** A `DateWalkForward` now refuses timestamps that are not in increasing order, with an `ArgumentError`. Before, it searched them as if they were sorted, and gave wrong folds or an error that did not name the cause.

**Your own estimators.** A forecast or a prior that needs `rd.ts` states it with a method of `PortfolioOptimisers.reads_timestamps`. A cross-validation scheme that cuts at dates adds a method of `PortfolioOptimisers.splits_by_date`, and one whose split count grows with the rows adds a method of `PortfolioOptimisers.calibrates_out_of_fold`. Estimators with no such method work as before.

Every other coefficient that was finite before keeps every bit.
