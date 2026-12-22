```@meta
Description = "The raw covariance of an exact fit of the MCD takes its consistency factor at the share of the observations on the hyperplanes, so it is smaller."
```

# [The raw covariance of an exact fit of the MCD](@id migration-next-exact-fit-raw-factor)

This change affects `MinimumCovarianceDeterminant` with `exact_fit = KeepExactFit()` alone. The default, `DropExactFit()`, keeps its values.

The raw fit of an exact fit reads the `h` observations of its subset. They are a share `h / m` of the `m` observations on the hyperplanes, because no observation off the hyperplanes enters the subset. The consistency factor of the raw covariance now reads `h / m`. Before, it read `h / n`, the share of every observation, and the covariance was too large.

- **The raw covariance**, of a fit with `rw = nothing` or `rw = BisquareReweighting()`, is smaller. The change grows with the number of observations off the hyperplanes. With 4 assets and 100 observations, of which 70 lie on a hyperplane, the covariance falls by 31 %. With 20 assets and 250 observations, of which 230 lie on it, it falls by 2.6 %. The squared distances rise by the inverse factor, so the fit can flag more outliers.
- **The covariance after `MinimumCovarianceDeterminantReweighting`**, the default step, keeps its own factor. It can move, because the raw distances choose the observations that the step keeps.
- **A fit with every observation on the hyperplanes** keeps its values, because `m` is then `n`.
