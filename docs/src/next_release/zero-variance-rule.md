```@meta
Description = "A constant asset adds nothing to the others: the radius of an uncertainty set or an ambiguity ball, the loading of a factor, and the Schur optimiser."
```

# [A constant asset adds nothing to the others](@id migration-next-zero-variance-rule)

A constant asset, such as cash at a constant return, has a variance of exactly zero. Its row of the covariance matrix is zero, so the matrix has no inverse. The readers below take the generalised inverse, which leaves the constant asset out. One reader does not do so yet: the evaluation of a covariance forecast, `covariance_forecast_evaluation`, scores no step whose forecast holds a constant asset.

**The chi-squared radius of an uncertainty set gets smaller with a constant asset.** The estimation error of such an asset is zero, so its axis is not a degree of freedom. Before, the radius of `ChiSquaredKUncertaintyAlgorithm` counted it. Cash then made the set of the other assets wider, and the sampled radius of `NormalKUncertaintyAlgorithm` did not do so. Now the radius is the one of the universe without cash. With four assets and cash at `q = 0.05`, the radius of the mean set is 3.08, where it was 3.33. This changes the mean set and the covariance set of:

- an ellipsoid of `NormalUncertaintySet` or `ARCHUncertaintySet`,
- a norm ball of `NormalUncertaintySet`.

**The ambiguity radius of `ConcentrationRadius` and `DimensionalRateRadius` changes with a constant asset.** Both counted the asset as a dimension of the ball, and averaged its dispersion of zero into the scale. Now both read the assets that move, so the radius is the one of the universe without cash. With four assets of one dispersion and cash, the radius of `ConcentrationRadius` at its defaults was 14 % too small. With a stated `scale`, it was 8 % too large. In `DimensionalRateRadius` the exponent goes from 1/5 to 1/4. For a drawdown measure, an asset whose drawdown is always zero counts as constant. A constant loss, such as cash at a negative rate, counts as constant too, also in `DualNormRadius`, which read a dispersion from its drawdown. When every asset is constant, both give a radius of zero. A stated `scale` gave a positive radius there.

A universe with no constant asset keeps its numbers.

**The means of `BayesStein` and `BodnarOkhrinParolya` do not depend on the number of constant assets.** Both read the number of assets, and counted every constant asset. A further constant asset with the same mean then made the shrinkage of the other assets stronger. Now all the constant assets count as one. With 10 assets that move, 60 observations and 10 halted assets, the median weight of `BayesStein` on the target is 0.50, where it was 0.63. The number of observations that `BodnarOkhrinParolya` needs uses the same count, so a shorter window gives an estimate. A universe with one constant asset, or with none, keeps its numbers.

**The `HillTailDecay` and `RadialTailDecay` rules of a drawdown measure leave out a constant loss.** The drawdown of cash at a negative rate falls on a fixed path. The rules read that path as an asset that moves, and the path has no tail. With five assets, 500 days and cash at -0.0003 a day, the tail index at `alpha = 0.05` changed by a factor between 0.40 and 2.13 for `RadialTailDecay`, and between 0.35 and 2.07 for `HillTailDecay`, over 200 samples. Now the deformation parameter is the one of the universe without cash.

**A constant factor has a loading of zero in `DimensionReductionRegression`.** Before, its loading was rounding noise divided by `eps()`, which could be as large as a true loading. The fitted returns were the same, because the factor does not move. The intercept can change with the loading. A pinned choice, `PinnedChoice`, stores a row of zeros for the factor.

**Correction: the weights of `SchurComplementHierarchicalRiskParity` are not a limit.** The section [An asset of zero risk gets a weight](@ref migration-next-zero-risk-split) says that the weights take the limit of the rule. That is not correct for this optimiser at a `gamma` above zero. As the variance of an asset goes to zero, the limit depends on the path of its correlations, so there is no single limit. The rule is the generalised Schur complement, `A - gamma * B * pinv(C) * B'`. At every split, a constant asset adds nothing to the other half. The weights do not change in this release, only the statement does.

**Correction: some estimates at a zero variance are not a limit.** The section [The variance of a constant asset is exactly zero](@ref migration-next-constant-column-mean) says that a list of estimates takes the limit of a zero variance. For the `VolatilityWeighted` target, that is correct for one constant asset. With more than one, the limit depends on the ratio of the variances, and the equal shares are the rule. For `BayesStein` and `BodnarOkhrinParolya`, the limit depends on the path of the correlations when the constant asset has its mean at the target. The value is that of the generalised inverse. No number moves here.
