```@meta
Description = "Migration: TargetReturnForecast has a field paths, and it calibrates under a cross-validation scheme that tests a sample more than once."
```

# [The test paths of a `TargetReturnForecast`](@id migration-next-target-forecast-paths)

**`TargetReturnForecast` has a field `paths` after `warmup`, so its positional constructor takes one more argument.** The keyword constructor does not change. The default, `PooledPathCalibration()`, reads each out-of-fold prediction of a sample once. `MeanPathCalibration()` reads the mean of the predictions of a sample once, and its slope is often nearer to the right one for a least squares target.

**`cv = CombinatorialCrossValidation(...)` now gives a calibrated forecast.** Before, it raised an `ArgumentError: invalid index`, or gave `NaN` on a small sample.

**The forecast moves under `cv = MultipleRandomised(...)` with a `window_size`.** The windows can overlap, so a sample can have more than one prediction. Before, the calibration read the prediction of the last split alone. Now it reads each of them. `KFold` and the walk-forward schemes keep their values.

**Under `cv = MultipleRandomised(...)`, with or without a `window_size`, the calibration leaves its warm-up on fewer samples.** It needs two valid samples for each test fold of one path. Before, it needed two for each split. A forecast that was `NaN` on a small sample can now be finite.
