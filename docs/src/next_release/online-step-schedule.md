```@meta
Description = "Migration: an online walk-forward takes a schedule of priors or of optimisers, and fits a new entry again at the fold where it changes."
```

# [A schedule of priors in an online walk-forward](@id migration-next-online-step-schedule)

**An online walk-forward takes a `TimeDependent` schedule of the prior and of the optimiser itself.** Before, the run threw an `ArgumentError` before the first fold. The same holds for a schedule of the members of a `Blend`, of one member, and of the optimisation step of a `Pipeline` that holds no prior step. At a fold where the entry changes, the loop fits the new entry again from every row that the fold trains on. At every other fold it adds only the new rows. Each fold gives the weights of the batch walk-forward.

**An entry of a schedule can be an `Online`.** `TimeDependent([Online(prior_1), Online(prior_2)])` states a refit prior for each fold, and `TimeDependent(Online(prior))` states one for every fold. Before, the constructor refused both.

**The fallback of an `OnlinePortfolioSelection` takes the same schedules.** Before, `fb = TimeDependent([InverseVolatility(), EqualWeighted()])` raised an error at the first fold whose head failed, and a schedule in the prior of `fb` raised one before the first fold. Now a fold whose head fails gives the weights of the batch walk-forward. The head keeps its rows for such a fallback, and it fits an entry only at a fold that needs it. The head can also be a member of a `Blend`, or of a `Blend` in a `Pipeline`.

Three things can touch your code:

- **A `try` block around such a run** no longer catches an error.
- **The field `opt` of the Result** of such a run is a `ScheduledOnlineEstimator`. Its field `step` holds the estimator of the last fold, and its field `est` holds your configuration. `optimise(res.opt)`, `fit_and_predict(res.opt, rd, nothing, test_idx)`, `partial_fit(res.opt, rows)` and `Resume(res)` take it as it is.
- **A schedule `TimeDependent(Returns(x))` in a run over a part of the assets.** `x` holds one entry for each asset of the full data, as each entry of a vector schedule does, and the run takes the entries of its own assets. Before, the run used the whole of `x` for every subset. Take six assets and `cols = [1, 3, 5]`. The six bounds of `TimeDependent(Returns(wb))` work now, and three bounds that you cut by hand raise a `BoundsError`.

A step that you take by hand, `partial_fit!(opt, rows)`, has no fold to read an entry from. So it still refuses a schedule of the prior and of the optimiser itself. An `OnlinePortfolioSelection` is the exception. Its step by hand takes a schedule in the fallback and reads the `default` of the schedule.
