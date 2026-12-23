```@meta
Description = "A TargetReturnForecast calibrates under a walk-forward with a small test window and under a DateWalkForward."
```

# [A fitted forecast calibrates under every walk-forward](@id migration-next-forecast-short-folds)

This change corrects the calibration of a `TargetReturnForecast` whose `cv` is a cross-validation estimator. The default, `PrequentialCalibration()`, and `cv = nothing` do not change.

**A walk-forward with a small test window.** Before, the calibration needed two valid samples for each fold. An `IndexWalkForward` with a test window of one sample makes one more fold for each sample, so the coefficient stayed `NaN`, and so did the forecast. Now the calibration starts when the samples hold one training window and one test window. The same holds for an `Online` walk-forward, a `HindsightSplit` and a `MultipleRandomised` scheme. So the expected returns of a `CrossSectionalFactorPrior` with such a forecast move.

**A scheme that raised on a short sample.** Before, these configurations raised an error while the samples were few. Now the calibration is in its warm-up, and `warmup` states its value, `NaN` by default:

- A `KFold` or a `CombinatorialCrossValidation` whose purge and embargo take a whole fold.
- An `IndexWalkForward` whose training window is longer than the samples.
- A `MultipleRandomised` scheme whose window is longer than the samples.

**A walk-forward over dates.** Before, a `DateWalkForward` in `cv` always raised an `IsNothingError`. Now it works when the returns data carries its timestamps `ts`. Its folds are cut between observations, so its sizes count dates and its purge counts observations. A `CrossSectionalFactorPrior` gives the timestamps to the forecast, in the batch fit and in the online step. Each online step then needs `ts`. A prior that wraps a `CrossSectionalFactorPrior` does not pass the timestamps on, and it raises an error that says so.

A coefficient that was finite before keeps every bit.
