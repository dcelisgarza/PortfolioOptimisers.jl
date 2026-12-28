```@meta
Description = "The volatility and the Sharpe ratio of a forecast evaluation read the length of the forward window, so they move at each horizon above one."
```

# [The annual figures of a forecast evaluation](@id migration-next-forecast-evaluation-window)

A forecast evaluation at `horizon = h` scores its books on the mean return of a window of `h` observations. [`forecast_portfolio`](@ref) read that mean as the return of one observation, so its annualised volatility was too small by the square root of `h`, and its Sharpe ratio was too large by the same factor. It now reads the window. No call changes, and an evaluation at `horizon = 1` keeps every bit.

With `ppy = 252` and `horizon = 5`, a Sharpe ratio of `11.4` becomes `5.1`. Correct a ratio that you stored by dividing it by `sqrt(horizon)`, and check each threshold that you set on one.

These numbers move at a horizon above one, written `h`.

| Figure | Change |
| --- | --- |
| `ann_volatility` of the books, `ann_vol` of the spreads | larger by `sqrt(h)` |
| `sharpe` and `sortino` of the books, `ann_ir` of the spreads | smaller by `sqrt(h)` |
| `cvar` of the books | larger by `h`: it is the tail return of one window |
| `max_drawdown` of the books | larger by the smaller of `h` and `step`, so overlapping windows count no return twice |
| `calmar` of the books | smaller by the same number |
| `sharpe_stderr` of the books | smaller by `sqrt(h)` when no windows overlap. With `step < h` it reads the number of independent windows, so it falls less, keeps its value, or rises in a short sample |
| `ppy` of `forecast_portfolio(fe).summary` | `ppy / h`, the number of windows in a year. `fe.ppy` does not change |

The annualised return, the hit rate, the turnover, the information coefficients and the calibration do not move.

The same figures move in [`forecast_quantile_spread`](@ref), [`forecast_evaluation_summary`](@ref), [`forecast_holding_period`](@ref) and [`forecast_decay`](@ref), and in the figures that draw them. In a table of holding periods, each row reads its own window. Before, the Sharpe ratio grew with the depth of the row, also for a book whose returns are independent.

[`plot_forecast_cumulative_returns`](@ref) and [`plot_forecast_quantile_returns`](@ref) draw the returns of the windows. Before, they added one observation for each window, so a path at `step = horizon` was too low by the factor `h`.

## Two evaluations with equal targets

`forecast_evaluation_summary` refused two evaluations whose forward targets are equal but hold two copies of a covariance estimator with observation weights. It named `target` as the difference. It now compares the estimators by value, and it gives the summary.

Two targets whose weights have different types stay two questions. An example is `AnalyticWeights` and `FrequencyWeights` with the same entries.
