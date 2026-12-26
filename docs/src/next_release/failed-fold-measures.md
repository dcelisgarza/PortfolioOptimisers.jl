```@meta
Description = "Every risk measure of a path with a failed fold is NaN, in expected_risk, rolling measures, search scores and the performance summary."
```

# [A measure of a path with a failed fold is `NaN`](@id migration-next-failed-fold-measures)

A fold that failed to solve has `NaN` returns, and the series of its path keeps them. Before, a moment measure of the path gave `NaN`, and a tail measure such as [`ConditionalValueatRisk`](@ref) gave a finite number. That number was wrong, because it counted the rows of the failed fold as observations. Now every measure of such a path is `NaN`.

**These results move, for a return series with a `NaN`.** A path in which a fold failed is such a series. So is a series of your own with a gap, and a weight path over a matrix with a gap, also at an asset that the path does not hold.

- [`expected_risk`](@ref) of a prediction, for a tail measure, was a finite number and is now `NaN`.
- [`expected_risk`](@ref) of a weight path that holds the `NaN` weights of a failed fold, for a tail measure, moves in the same way.
- [`rolling_window_measure`](@ref) of a series, and [`plot_rolling_measure`](@ref), give `NaN` at each window that holds a `NaN`, such as a row of a failed fold. The other windows keep their values. A population draws a gap only where no member has a return.
- A search over a [`CombinatorialCrossValidation`](@ref) scores a whole path. A candidate with a failed fold had a finite score under a tail measure, and it could win the search. Its score is now `NaN`, so it cannot win. A search in which every candidate has a failed path now raises an error that names the failure, as it did for a moment measure.
- `cvar` and the measures of `measures` in a [`performance_summary`](@ref) are `NaN`, as the other figures of the returns were.

**The figures of a population keep every observation.** [`plot_drawdowns`](@ref), [`plot_histogram`](@ref) and [`plot_rolling_measure`](@ref) of a [`PopulationPredictionResult`](@ref) draw the mean return of the members at each observation. Before, one failed fold of one member removed its observations from the figure of the whole population. Now the mean at an observation is over the members that have a finite return there. So these three figures move for a population in which a fold of a member failed, and for no other population.

To read a measure over the folds that solved, give it their returns:

```julia
x = mpred.mrd.X
r = ConditionalValueatRisk()
r(x[isfinite.(x)])
```
