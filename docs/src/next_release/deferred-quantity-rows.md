```@meta
Description = "Migration: a risk measure whose estimator in a slot cannot fit the rows of the window raises a NoInvestableAssetError, and a solve over it falls back."
```

# [An estimator in a slot of a risk measure that cannot fit the rows of the window](@id migration-next-deferred-quantity-rows)

A risk measure can hold an estimator in a slot such as `sigma`, `mu`, `sk`, `kt` or `pe`, and fits it at the solve. Some estimators need more observations than the window holds: a robust scatter such as `TylerCovariance`, `MCDCovariance`, `SCovariance` or `MMCovariance`, a `RobustExpectedReturns`, the Bodnar-Okhrin-Parolya `ShrunkExpectedReturns`, and an estimator that holds one of them. A prior estimator over such a window gives the `NaN` estimate. The measure then has no value over the window. The fit of the quantity now reads the row limit of its estimator, and raises a `NoInvestableAssetError` that names the cause. It raises the same error when a prior estimator in the slot prices no asset of the window.

- **`optimise` with such a measure** returns its fallback over the window, and the failure in `res.fb` names the cause. Before, the solve raised the `DomainError` of the estimator, or a `PosDefException` for a prior estimator in the slot, and no fallback ran. This holds for a `JuMPOptimiser` head, a hierarchical head, a risk bound and an online step.
- **A risk ceiling of a `ProgrammeAllocationSet` with such a quantity** holds the step of an online head, and the run goes on. Before, the step raised the error of the estimator, and the run stopped.
- **`expected_risk(r, w, pr)` and `factory(r, pr)`** with a prior estimator in a slot raise a `NoInvestableAssetError` over a window where that prior prices no asset. Before, `Variance`, `StandardDeviation` and `ValueatRisk` with `DistributionValueatRisk` returned a `NaN` risk, and a prior estimator in a `mu` slot raised an `IsNonFiniteError`.
- **The same calls with a moment estimator in a slot** raise a `NoInvestableAssetError` over a window with too few rows, in place of the `DomainError` of the estimator. A direct call of `cov` or `mean` on the estimator keeps its `DomainError`.

Code that reads the `NaN` risk, or catches the `DomainError` from `expected_risk` or `optimise`, catches `err isa NoInvestableAssetError` instead.
