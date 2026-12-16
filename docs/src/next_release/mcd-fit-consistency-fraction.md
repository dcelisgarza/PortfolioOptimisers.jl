```@meta
Description = "The fit of a subset of a MinimumCovarianceDeterminant takes the fraction of its consistency factor, so an exact fit reads the factor at its rank."
```

# [The fit of a subset of an MCD takes the fraction of its consistency factor](@id migration-next-mcd-fit-consistency-fraction)

The consistency factor of a `MinimumCovarianceDeterminant` reads the number of assets and a fraction of the observations: `h / n` for the raw fit, and the quantile `q` of the reweighting step. An exact fit on `k` hyperplanes has the rank `p - k`, and its distances have `p - k` degrees of freedom. So the exact fit of `KeepExactFit()` now takes the factor at the rank `p - k`, and the fit of a subset takes the fraction to compute it. A fit that is not an exact fit does not change.

## [Calls that now raise](@id migration-next-mcd-fit-consistency-fraction-raises)

- **`PortfolioOptimisers.mcd_fit(ce, smp, idx, c, rho, ...)`** raises a `MethodError`. The fraction `a` of the factor `c` comes after `c`: `mcd_fit(ce, smp, idx, c, a, rho, exact, raw)`. Pass `h / n` with the factor of the raw fit, and `1` with a factor of one.

## [A call that now gives another fit](@id migration-next-mcd-fit-consistency-fraction-moves)

- **`PortfolioOptimisers.mcd_fit(ce, smp, idx, c, rho, nothing)`**, with a number `rho` and no rule, does not raise. It reads `rho` as the fraction `a`, and `nothing` as the intensity, so it fits with no shrinkage. Add the fraction: `mcd_fit(ce, smp, idx, c, a, rho, nothing)`.
