```@meta
Description = "The book and the dates of a return forecast evaluation read the forecast alone, so a missing future return moves no weight, no trade and no date."
```

# [The book and the dates of a forecast evaluation](@id migration-next-forecast-evaluation-dates)

**A missing target moves no weight.** [`forecast_portfolio`](@ref) builds the book of a date from each asset with a finite forecast. Before, the book also needed a finite target. The target is the return after the date, so an asset left the book because a future return was missing, for example before a delisting. The other weights grew, and the turnover held two trades that no forecast asked for. No call changes. These figures move when an asset has a forecast and no target at an evaluation date:

| Figure | Now |
| --- | --- |
| `w` and `turnover` of [`forecast_portfolio`](@ref) | No weight depends on the targets. A forecast that never changes makes no trade. The turnover stays `NaN` at a date with no return. |
| `ret` of [`forecast_portfolio`](@ref) | A held asset with no target adds zero, as a held asset with a missing return does in the net returns of a portfolio. |
| `spread` of [`forecast_quantile_spread`](@ref) | The forecasts alone choose the two tails. Each mean reads the targets that exist. A tail with no target gives `NaN`. |
| A date with forecasts and no target | It gets the book of its forecasts. Before, it kept the book of the date before it. Its return stays `NaN`. |

The book columns of [`forecast_evaluation_summary`](@ref), [`forecast_holding_period`](@ref) and [`forecast_decay`](@ref) move in the same way, and so do the figures that draw them. `min_count` still counts the assets with a forecast and a target. The information coefficients, the coverage and the calibration do not move. On 1000 dates and 50 assets with 2 % of the returns missing at random, the mean turnover of the `:rank` book was 0.696, and it is now 0.614, the value with no missing return.

**A missing target at the start moves no evaluation date.** The dates of [`forecast_evaluation`](@ref) start at the first observation with a finite forecast. Before, they started at the first observation with a forecast and a target. With `step > 1`, one missing row of targets at the start then moved each date. Now the first date stays, and its statistics are `NaN`, as they are at an inner date with no target. The end is the last observation that the evaluation can score, as before.

- Only an evaluation whose first forecast has no target for any asset moves. With `step = 1` it gains only the dates at the start that have no target.
- Such a date has a coverage of zero, so it lowers `mean_coverage`, and `n_silenced` counts it. `mean_coverage_scored` leaves it out.
- [`forecast_evaluation`](@ref) raises an [`IsEmptyError`](@ref) when no date has an asset with a forecast and a target. That can occur with `step > 1`, when each pair is between two dates. Write a smaller `step`, or drop the first rows of the two matrices, for the dates of before.
