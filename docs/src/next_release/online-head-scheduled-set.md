```@meta
Description = "Migration: a schedule of the allocation set of an OnlinePortfolioSelection gives the batch weights in an online walk-forward, fold for fold."
```

# [A schedule of the set of an online selection head](@id migration-next-online-head-scheduled-set)

**The weights of an online walk-forward change when an `OnlinePortfolioSelection` holds a `TimeDependent` schedule in `set` or in `alg`, at any depth.** The leader of a `FollowTheLeader` and the views of the prior of a `ProgrammeAllocationSet` are two such places. Fold `i` now runs over every row that it trains on under entry `i`, from the start allocation. Each fold gives the weights of the batch walk-forward `IndexWalkForward(train, test; expand_train = true)`. Before, the online run and the batch run gave different weights, and the same head as a member of a `Blend` ignored its schedule during the step.

Take two assets. The first doubles at each row, and the second is flat. `BuyAndHold()` starts at `[1/2, 1/2]`, the cap of fold 1 is 0.6, and fold 2 has no cap.

| Run | Fold 1 | Fold 2 |
| --- | --- | --- |
| Batch, before and after | `[0.6, 0.4]` | `[8/9, 1/9]` |
| Online, before | `[0.6, 0.4]` | `[3/4, 1/4]` |
| Online in a `Blend`, before | `[4/5, 1/5]` | `[8/9, 1/9]` |
| Online, after, alone and in a `Blend` | `[0.6, 0.4]` | `[8/9, 1/9]` |

Four things can touch your code:

- **The weights.** A run with no schedule in `set` or in `alg` gives the same weights as before. So does a schedule of `fees` or of `fb`.
- **The time.** A fold whose entry changes runs over all its rows again, as the batch fold does. A fold with the entry of the fold before adds only its new rows.
- **The field `opt` of the Result** is a `ScheduledOnlineEstimator` for such a run. Your head is in its field `est`, so `res.opt.set` becomes `res.opt.est.set`.
- **The method `rows_needed(td::TimeDependent)`** is removed, because a head steps with the entry of the fold and never with a schedule. When you call it, take the entry of the fold and call `rows_needed` on that. The other methods of `rows_needed` stay.

The reading that carries one allocation through the sets in their order is not available in this release.
