```@meta
Description = "KeepExactFit reads an observation as on the hyperplanes of an exact fit by the residuals of the fit and the rounding of the observation, so outlier flags can move."
```

# [The observations on the hyperplanes of an exact fit of the MCD](@id migration-next-exact-fit-observations)

This change affects `MinimumCovarianceDeterminant` with `exact_fit = KeepExactFit()` alone, and there an exact fit alone. No call changes. The default, `DropExactFit()`, keeps its values.

An observation on the hyperplanes of the fit has a finite squared distance, and every other one has the distance `Inf`. The bound that decides it now reads the residuals of the fit and the rounding of the observation. Before, it grew with the number of observations.

- **The outlier flags and the distances** move for an observation near the hyperplanes and not on them. With 2000 observations of `Float32`, of which 1500 lie on a hyperplane, the fit read about 80 of the other 500 as on it. They are outliers now. With 2000 observations of `Float64`, only an observation less than about 2e-5 standard deviations from the hyperplanes moves.
- **The raw and the reweighted covariance** move with them, because both read which observations are on the hyperplanes.
- **`Float32` values in a `Float64` array** have a larger rounding than their type states. A few observations on the hyperplanes can then read as outliers. Compute the returns in `Float64` from the start.
