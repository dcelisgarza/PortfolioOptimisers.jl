```@meta
Description = "A constant asset adds nothing to the other assets: the chi-squared radius of an uncertainty set, the loading of a constant factor, and the rule of the Schur optimiser."
```

# [A constant asset adds nothing to the others](@id migration-next-zero-variance-rule)

A constant asset, such as cash at a constant return, has a variance of exactly zero. Its row of the covariance matrix is zero, so the matrix has no inverse. Each solve now reads the generalised inverse, which leaves the constant asset out.

**The chi-squared radius of an uncertainty set gets smaller with a constant asset.** The estimation error of such an asset is zero, so its axis is not a degree of freedom. Before, the radius of `ChiSquaredKUncertaintyAlgorithm` counted it. Cash then made the set of the other assets wider, and the sampled radius of `NormalKUncertaintyAlgorithm` did not do so. Now the radius is the one of the universe without cash. With four assets and cash at `q = 0.05`, the radius of the mean set is 3.08, where it was 3.33. This changes the mean set and the covariance set of:

- an ellipsoid of `NormalUncertaintySet` or `ARCHUncertaintySet`,
- a norm ball of `NormalUncertaintySet`.

A universe with no constant asset keeps its numbers.

**A constant factor has a loading of zero in `DimensionReductionRegression`.** Before, its loading was rounding noise divided by `eps()`, which could be as large as a true loading. The fitted returns were the same, because the factor does not move. The intercept can change with the loading. A pinned choice, `PinnedChoice`, stores a row of zeros for the factor.

**Correction: the weights of `SchurComplementHierarchicalRiskParity` are not a limit.** The section [An asset of zero risk gets a weight](@ref migration-next-zero-risk-split) says that the weights take the limit of the rule. That is not correct for this optimiser at a `gamma` above zero. As the variance of an asset goes to zero, the limit depends on the path of its correlations, so there is no single limit. The rule is the generalised Schur complement, `A - gamma * B * pinv(C) * B'`. At every split, a constant asset adds nothing to the other half. The weights do not change in this release, only the statement does.
