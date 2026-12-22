```@meta
Description = "Migration: HierarchicalRiskParity and SchurComplementHierarchicalRiskParity give the correct weights when a weight floor or a forced short binds."
```

# [The bounds of a split hold the weights of its halves](@id migration-next-split-weight-bounds)

**A weight floor no longer moves the rest of the portfolio into one asset.** `HierarchicalRiskParity` and `SchurComplementHierarchicalRiskParity` split a part of the assets into two halves, and they apply the weight bounds at each split. When a floor took the whole weight of a part, a rounding error of the other half grew to a weight of order one. The weight finaliser then put the rest of the portfolio in one asset, and the return code was an `OptimisationSuccess`. With a floor of 0.45 on one of eight assets, one other asset could get the remaining 0.55. The rounding error now stays a rounding error, and the rest goes to the assets by their risks.

A bound that forces a short position had a related defect. When the bounds gave a part a weight of zero or less, the split read its bounds in the wrong order or did not read them. The two halves now hold their bounds there too.

A negative risk had the same defect. The risk of an asset can be negative, for example the conditional value at risk of an asset with a high mean return. When the bounds also permit a short position, a part can then get a negative weight. The split read the bounds of such a part in the wrong order, also when no bound binds.

The weights of these two optimisers move in three cases: a lower bound above zero binds, a bound that forces a short position binds, or a part has a negative weight. Under other bounds that bind, they move by a rounding error. In each other case, they do not change.
