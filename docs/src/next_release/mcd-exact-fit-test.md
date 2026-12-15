```@meta
Description = "The test of an exact fit of a MinimumCovarianceDeterminant covers the rounding of the scatter, and a field states the test."
```

# [The test of an exact fit covers the rounding of the scatter](@id migration-next-mcd-exact-fit-test)

The search of `MinimumCovarianceDeterminant` read a scatter as an exact fit when a pivot share of its Cholesky factorisation was at most `p * eps`. The rounding of the scatter of `h` observations is larger than that, so a subset of `h` observations on a hyperplane could pass as a regular subset by chance. The fit then returned a covariance whose least eigenvalue was the rounding. The new field `exact_fit_test` holds the test:

- **`PivotShareTest()`**, the default, reads a share of at most `(h + p) * eps` as zero, which covers the rounding of the formation of the scatter and of its factorisation.
- **`DeviationRankTest()`** reads the QR factorisation of the deviations of the observations. It reads a share as zero only below about the square of that tolerance, so it keeps a regular subset of nearly dependent assets, at about twice the cost of a concentration step.
- **A test of your own** subtypes `PortfolioOptimisers.AbstractExactFitTest`, and adds a method of `PortfolioOptimisers.scatter_factor` and of `PortfolioOptimisers.exact_fit_spectrum`.

The steps of the search, the fit of the subset, the M-step of `BisquareReweighting` and the hyperplanes of `KeepExactFit()` read the test. The S, MM and Tyler estimators read the tolerance of `PivotShareTest()`.

- **A subset of `h` observations on a hyperplane whose share fell between `p * eps` and `(h + p) * eps`** is an exact fit. `DropExactFit()`, the default, now keeps a regular subset in its place, where the fit returned a covariance of rank `p - 1`.
- **Every other fit** keeps its value bit for bit. On 650 fits over windows of SP500 returns, ticked returns with zero returns and normal data, of the MCD with each search, reweighting step and rule, and of the S, MM and Tyler estimators, no result changes.

## [Calls that now raise](@id migration-next-mcd-exact-fit-test-raises)

- **A method of `PortfolioOptimisers.mcd_refine` for a search of your own** takes the test of an exact fit after the rule: `mcd_refine(alg, Z, starts, h, fixed, reg, exact, test)`. A method of seven arguments raises a `MethodError`. Add the argument, and pass it on to the concentration steps.
- **The positional constructor of `MinimumCovarianceDeterminant`** takes `exact_fit_test` after `exact_fit`. A call with the ten old arguments raises a `MethodError`. The keyword constructor is unchanged.
