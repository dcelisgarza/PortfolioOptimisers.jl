```@meta
Description = "The bisquare step of the MCD starts from the factor of the raw fit, and mcd_fit returns that factor."
```

# [The bisquare step of the MCD on two assets that are almost equal](@id migration-next-mcd-raw-factor)

`MinimumCovarianceDeterminant` with `rw = BisquareReweighting()` factorised the raw covariance in the units of the data. The rounding of that matrix hides a small difference between two assets. With `exact_fit_test = DeviationRankTest()`, two assets with a relative difference of about `1e-8` raised a `SingularFitError`, or gave wrong distances with no error. The step now starts from the factor of the raw fit, and reads the data in the coordinates of the search.

**These calls change.**

- **`PortfolioOptimisers.mcd_fit`** returns `(fit, C)`. `C` is the Cholesky factorisation of the scatter in the coordinates of `smp.Y`, or `nothing` at an exact fit. Write `first(mcd_fit(...))` for the fit alone.
- **`PortfolioOptimisers.mcd_reweight`** takes `C` as its fifth argument. A reweighting step of your own needs it in its method: `mcd_reweight(rw::MyStep, ce, smp, raw)` becomes `mcd_reweight(rw::MyStep, ce, smp, raw, C)`.

**These numbers move.** The bisquare step stops at a relative change of `sqrt(eps)`, which it now measures in the coordinates of the search. Its results can move by about that size on other data. For `Float32` data, the location and the covariance of the step are now `Float32`, as those of each other step are. They were `Float64`. `MMCovariance` and each other reweighting step keep their values.
