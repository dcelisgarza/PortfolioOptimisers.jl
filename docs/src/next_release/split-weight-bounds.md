```@meta
Description = "Migration: HierarchicalRiskParity and SchurComplementHierarchicalRiskParity give the correct weights when a weight floor or a forced short binds."
```

# [The bounds of a split hold the weights of its halves](@id migration-next-split-weight-bounds)

**A weight floor no longer moves the rest of the portfolio into one asset.** `HierarchicalRiskParity` and `SchurComplementHierarchicalRiskParity` split a part of the assets into two halves, and they apply the weight bounds at each split. When a floor took the whole weight of a part, a rounding error of the other half grew to a weight of order one. The weight finaliser then put the rest of the portfolio in one asset, and the return code was an `OptimisationSuccess`. With a floor of 0.45 on one of eight assets, one other asset could get the remaining 0.55. The rounding error now stays a rounding error, and the rest goes to the assets by their risks.

A bound that forces a short position had a related defect. When the bounds gave a part a weight of zero or less, the split read its bounds in the wrong order or did not read them. The two halves now hold their bounds there too.

The weights move only when a lower bound above zero, or a bound that forces a short position, binds in one of these two optimisers. Under other bounds that bind, they move by a rounding error. When no weight bound binds, they do not change.
