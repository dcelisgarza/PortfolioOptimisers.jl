```@meta
Description = "Migration: the iters and tol keywords of ElasticNet move to its alg field, and an elastic net warns when its fit stops before the optimum."
```

# [The algorithm of an `ElasticNet`](@id migration-next-target-regression-lasso)

**`ElasticNet` takes `alg` in place of `iters` and `tol`.** The two keywords are now the fields `max_iters` and `tol` of the algorithm, `CoordinateDescent`. Each default keeps its value, `10_000` and `1e-10`, and each fit keeps its coefficients, but for the fits that the last paragraph names.

| Before | Now |
| --- | --- |
| `ElasticNet(; iters = 1000, tol = 1e-8)` | `ElasticNet(; alg = CoordinateDescent(; max_iters = 1000, tol = 1e-8))` |
| `tgt.iters`, `tgt.tol` | `tgt.alg.max_iters`, `tgt.alg.tol` |

`KernelTrendPatternTracking` keeps its keywords `iters` and `tol`. The positional constructor of `ElasticNet` takes its arguments in the order of its fields, `theta`, `strength`, `alg`, `gap_tol`, `sdiv`, `ve`, `w` and `ic`.

**The fit of an `ElasticNet` warns when it stops before the optimum.** The fit measures its duality gap, an upper bound on the distance between the objective and its minimum. The warning comes when the gap is above `gap_tol` times the sum of squares of the response around its intercept. Before, such a fit gave no message. The check does not change the coefficients. Give the algorithm more sweeps, or raise `gap_tol` when the gap that the warning states is small enough. The default of `1e-8` is for `Float64`. Over `Float32` at `theta = 1`, the rounding of the coefficients leaves a gap above it, and most fits warn at their optimum. Pass `Float64` data there, or a larger `gap_tol`.

**The walk of the return frames sees each time-series regression.** An optimiser warns when one of its readers reads the raw returns, states no source, and stands beside a reader of the returns in excess of the risk-free rate. `reader_frames` now also finds a regression type of your own that subtypes `AbstractTimeSeriesRegressionEstimator`. The optimiser can therefore warn about that regression for the first time. The fit does not change. To state the source of your type, add a method of `returns_source` to it.

**A factor of zeros and a constant factor get a loading of zero.** At `theta = 1`, a column of zeros gave `NaN` in each coefficient. Beside the intercept, a constant column gave a coefficient near `1e12`, and the intercept cancelled it. Both columns have the coefficient zero now, and the others are those of the fit without the column. When the constant is large beside the factors, the sweeps can stop before that, and the fit warns. The same defect gave coefficients of `1e6` to `1e14` in some fits with more columns than observations, and those fits now return the optimum.
