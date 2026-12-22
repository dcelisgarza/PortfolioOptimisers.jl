```@meta
Description = "Migration: a positive period_offset of a DateWalkForward moves each date of the walk forward, so the folds of a backtest that sets one move."
```

# [A positive offset moves the dates of a walk forward](@id migration-next-date-walk-forward-offset)

A positive `period_offset` of a [`DateWalkForward`](@ref) or an [`OnlineDateWalkForward`](@ref) had no effect when the `adjuster` was the default `identity`. The dates were the dates with no offset. Now each date moves by the offset, as the docstring states, and as a negative offset did before.

```julia
DateWalkForward(2, 1; period = Dates.Day(3), period_offset = Dates.Day(2))
```

For data that hold each day from 2024-01-01 to 2024-01-20, the first dates change:

| Before | Now |
| --- | --- |
| 2024-01-01 | 2024-01-03 |
| 2024-01-04 | 2024-01-06 |
| 2024-01-07 | 2024-01-09 |

The folds of a backtest with a positive offset move. To keep the earlier folds under the default `adjuster`, remove the `period_offset`. Under an `adjuster` that moves each date to an anchor of the calendar, such as the last day of the month, the folds stay when each step reaches the next anchor, as `Dates.Month(1)` does. They can all move when the `period` skips an anchor, as `Dates.Month(3)` does, because the schedule now steps from the first timestamp.

A negative offset in months or years keeps each date that it moves into the data. Before, a schedule that ends near the end of a month could lose its last dates. For example, `Dates.Month(-1)` moves 2024-03-31 to 2024-02-29, and data that end on 2024-02-29 lost that date.
