```@meta
Description = "Migration: the iters and tol keywords of ElasticNet move to its alg field, and an elastic net warns when its fit stops before the optimum."
```

# [The algorithm of an `ElasticNet`](@id migration-next-target-regression-lasso)

**`ElasticNet` takes `alg` in place of `iters` and `tol`.** The two keywords are now the fields of the algorithm, `CoordinateDescent`. Each default keeps its value, and each fit keeps its coefficients.

| Before | Now |
| --- | --- |
| `ElasticNet(; iters = 1000, tol = 1e-8)` | `ElasticNet(; alg = CoordinateDescent(; iters = 1000, tol = 1e-8))` |
| `tgt.iters`, `tgt.tol` | `tgt.alg.iters`, `tgt.alg.tol` |

`KernelTrendPatternTracking` keeps its keywords `iters` and `tol`. The positional constructor of `ElasticNet` takes its arguments in the order of its fields, `theta`, `strength`, `alg`, `gtol`, `sdiv`, `ve`, `w` and `ic`.

**The fit of an `ElasticNet` warns when it stops before the optimum.** The fit measures its duality gap, an upper bound on the distance between the objective and its minimum. The warning comes when the gap is above `gtol` times the sum of squares of the response around its intercept. Before, such a fit gave no message. The coefficients do not change. Give the algorithm more sweeps, or raise `gtol` when the gap that the warning states is small enough.
