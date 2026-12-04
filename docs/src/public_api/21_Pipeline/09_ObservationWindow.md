```@meta
Description = "Observation window, public API of PortfolioOptimisers.jl: ObservationWindow, ObservationWindowResult, observation_window_rows."
```

# Observation window

An [`ObservationWindow`](@ref) is the first step of a [`Pipeline`](@ref). It keeps a window of the rows of the data that the pipeline gets, and every later step fits on that window. The pipeline acts as if it got the data sliced by hand at [`observation_window_rows`](@ref). Several pipelines can then read one data set, and each one fits on its own window, such as the last one, three and five years.

The window is a range of rows with a unit step. Give it a `start`, a `stop` or a `length`, or two of them. A bound is a timestamp or a position. A length is a `CountOf` of rows, a `FractionOf` of the rows, or a period of time. A prediction reads every row of the data that it gets, because a hand slice does not cut the test data.

A window that keeps no row fails the fit of the pipeline. The optimisation step returns a failure, a fallback that is a precomputed result answers, and a search scores the candidate as a failure.

## Types

```@docs
ObservationWindow
ObservationWindowResult
```

## Functions

```@docs
PortfolioOptimisers.observation_window_rows
```
