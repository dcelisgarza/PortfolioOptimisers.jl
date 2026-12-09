```@meta
Description = "Migration: a matrix with no square root at a reader of a solve raises a SingularFitError, so the solve falls back, and a factor prior gives its NaN estimate."
```

# [A covariance matrix with no square root at a solve](@id migration-next-indefinite-covariance-square-root)

A covariance estimator need not give a positive semidefinite matrix. A `DistanceCovariance` does not on a short window. The cone of a risk measure, the ellipsoid and the norm ball of an uncertainty set, a `RelaxedRiskBudgeting` and a factor prior read the square root of such a matrix, and the plain Cholesky factor (`mtx_sqrt = nothing`) has none for a singular matrix either. These readers now raise a `SingularFitError` that names the matrix, its smallest eigenvalue and the remedy: a `PortfolioOptimisersCovariance` wrapper, whose default matrix processing makes the matrix positive definite.

- **`optimise`** returns its fallback over the window, and the failure in `res.fb` names the cause. A solve with no fallback returns an `OptimisationFailure`. Before, the solve raised a `PosDefException`, and no fallback ran. This holds for a prior estimator, an estimator or a prior estimator in the `sigma`, `kt` or `V` slot of a risk measure, a stated matrix, and an uncertainty set.
- **`prior` of a `FactorPrior`, a `FactorBlackLittermanPrior` or a `CrossSectionalFactorPrior`** gives the `NaN` estimate with a warning that names the cause, when a factor or idiosyncratic covariance has no square root under `mtx_sqrt`. Before, it raised a `PosDefException`.
- **A direct call** of the risk measure, of `factory`, of `NormBallUncertaintySet(ucs, mtx_sqrt)` or of the fit of an uncertainty set raises a `SingularFitError` in place of the `PosDefException`. A direct call of `matrix_square_root` keeps the `PosDefException`.

Code that catches the `PosDefException` from these calls catches `err isa SingularFitError` instead.
