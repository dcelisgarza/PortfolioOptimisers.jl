```@meta
Description = "The Gerber covariance estimators now give a constant asset, such as cash, a variance of exactly zero, and the calls and results that read the old variance change."
```

# [The Gerber variance of a constant asset](@id migration-next-gerber-constant-asset)

[`GerberCovariance`](@ref), [`GerberIQCovariance`](@ref) and [`SmythBrobyCovariance`](@ref) now give a constant asset, such as cash, a variance of exactly zero, as [`Covariance`](@ref) does. Before, the variance was `4.9e-32`, the square of `eps`. The correlation from `cor` keeps its values: 1 with the asset itself and 0 with each other asset.

**Some calls now throw or give `NaN` for a constant asset.**

- An [`EntropyPoolingPrior`](@ref) or a [`MeucciEntropyPoolingPrior`](@ref) over one of these estimators throws a `DomainError` for a correlation, a skewness or a kurtosis view that names a constant asset. None of the three is defined there. Before, the prior accepted a correlation view such as `(A, CASH) == 0.3`. Remove the constant asset from the view.
- A correlation view that takes its target from the prior correlation of a constant asset, such as `(A, B) == prior(A, CASH)`, throws an `ArgumentError`. That prior correlation is now `NaN`. Before, it was 0. Write the number in the view: `(A, B) == 0.0`.
- [`distance`](@ref) of the covariance matrix alone gives `NaN` in the row of a constant asset, and a clustering of those distances refuses the asset. Give the estimator and the returns in place of the matrix:

```julia
#! Before, this gave a finite row for a constant asset. Now the row is NaN.
distance(Distance(), cov(GerberCovariance(), X))
#! This gives a finite row, before and now.
distance(Distance(), GerberCovariance(), X)
```

- A [`GeodesicShrinkageCovariance`](@ref) over one of these estimators gives a constant asset a `NaN` row in `cor`, as it does over [`Covariance`](@ref). Before, the row held rounding noise, up to 0.72 in one sample. The covariance of the other assets keeps its values, except with a [`ConstantCorrelationTarget`](@ref), where it moved by less than 1 %.
- A distance reader over that shrinkage refuses the constant asset. A hierarchical optimiser then leaves the asset out with a warning, so all the weights move. With `strict = true` it throws an `IsNonFiniteError`, and [`clusterise`](@ref) throws a `DistanceReaderRefusalError`. To keep the asset, give the reader the Gerber estimator without the shrinkage, or a [`FixedSeriationResult`](@ref).

**Some results move for a sample with a constant asset.** The numbers come from a sample of 250 observations, with 12 assets and one or two constant assets, unless a bullet states another sample.

- A weight can move when an upper bound cuts the weight of the constant asset. The section [An asset of zero risk gets a weight](@ref migration-next-zero-risk-split) gives the rule: at a risk of exactly zero, the other assets can share the rest equally. With an upper bound of 0.3 and one constant asset, [`InverseVolatility`](@ref) gave the other assets from 0.042 to 0.081, and now gives each one 0.058. [`HierarchicalEqualRiskContribution`](@ref), [`HierarchicalRiskParity`](@ref) and [`SchurComplementHierarchicalRiskParity`](@ref) can move too. With no upper bound that binds, the weights of these four optimisers stay the same to round-off.
- The weights of a JuMP optimiser whose best portfolio has almost no risk can move inside the tolerance of the solver, because many portfolios are then optimal. In a sample with five assets and two constant assets, [`MeanRisk`](@ref) with [`MaximumRatio`](@ref) and no upper bound moved the weights of the two constant assets by up to 0.13. With one constant asset, [`MinimumRisk`](@ref) moved the weight of cash from 0.9914 to 0.9930, and [`RelaxedRiskBudgeting`](@ref) moved it by up to 0.005. [`RiskBudgeting`](@ref) kept its weights.
- A Black-Litterman view that reads several constant assets or factors, such as `CASH1 - CASH2 == 0.001`, now reads the rule of the constants, such as [`VarianceRatioConstants`](@ref). Before, the variances were not zero, so the prior did not read the rule, and the two constants took equal parts of the change. With the ratios 1 and 9, they now take those parts. The default rule, [`EqualVarianceConstants`](@ref), gives the same numbers to round-off, and a view on one constant does too.
- Three steps of [`MatrixProcessing`](@ref) moved the covariance of the other assets when a constant asset joined the sample: [`FixedDenoise`](@ref), [`NonlinearShrinkage`](@ref) and [`LoGo`](@ref). For [`GerberCovariance`](@ref) and [`SmythBrobyCovariance`](@ref) the result is now the result of the sample without the constant asset. The largest move in the sample was 9 %, for [`LoGo`](@ref).
- The radius of a [`NormalKUncertaintyAlgorithm`](@ref) in a [`NormalUncertaintySet`](@ref) gets smaller. The radius for the mean went from 5.32 to 4.77 in the sample. The simulated bounds of a box set for the covariance move too.

**A deviation below `eps` that is not zero also gives a smaller variance.** The returns of a cash account that come from rounded prices are an example. The variance is now the square of the deviation, and not the square of `eps`: `1.1e-32` in place of `4.9e-32` for one such account. It is small and not zero, so a reader that tests for a zero variance does not see the asset. For `Float32` returns the bound is `1.2e-7`, and for `Float16` returns `9.8e-4`. Convert such returns to `Float64`.
