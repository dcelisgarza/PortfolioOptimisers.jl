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
- **The M-step of `BisquareReweighting`**, in `MMCovariance` and after the MCD, reads each weighted scatter at the test, and its factor serves the next step. A fit that `DeviationRankTest()` reads as regular, such as an asset within `3e-8` of another, gets the M-step where it raised a `SingularFitError`. The step saves a Cholesky factorisation at each iteration, so its fits move in the last bits. The largest relative change of a covariance was `3e-13`, on 1000 days of 20 assets, and no outlier flag changed. A share below the rounding of the raw covariance, about `p * eps`, is still lost, and the M-step still raises.
- **The exact fit of `KeepExactFit()`** reads the residuals from the first observation of its subset, so the rounding of its location no longer shifts them. Under `DeviationRankTest()`, two hyperplanes of exact data far from zero no longer read as one. Its normals and distances can move in the last bits.
- **A start of `FastS`** grows until the I-steps read it as regular, where a draw whose share lay between the two tolerances raised a `SingularFitError`.
- **Every other fit** keeps its value bit for bit. On 650 fits over windows of SP500 returns, ticked returns with zero returns and normal data, of the MCD with each search, reweighting step and rule, and of the S, MM and Tyler estimators, the change of the test moved no result.

## [A method that is no longer called](@id migration-next-mcd-exact-fit-test-refine)

- **A method of `PortfolioOptimisers.mcd_refine` for a search of your own** takes the test of an exact fit after the rule: `mcd_refine(alg, Z, starts, h, fixed, reg, exact, test)`. The search no longer calls a method of seven arguments. It calls the default method, which keeps every start, and it raises no error. Add the argument, and pass it on to the concentration steps.

## [Calls that now raise](@id migration-next-mcd-exact-fit-test-raises)

- **The positional constructor of `MinimumCovarianceDeterminant`** takes `exact_fit_test` after `exact_fit`. A call with the ten old arguments raises a `MethodError`. The keyword constructor is unchanged.
