```@meta
Description = "Migration: the hierarchical optimisers and InverseVolatility give finite weights when an asset has a risk of exactly zero, so no fallback replaces them."
```

# [An asset of zero risk gets a weight](@id migration-next-zero-risk-split)

**A risk of exactly zero gives finite weights.** `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `SchurComplementHierarchicalRiskParity` and `InverseVolatility` divide by the risk of an asset. Before, a risk of zero gave `NaN` weights and an `OptimisationFailure`, so the fallback `fb` replaced the result. `SchurComplementHierarchicalRiskParity` at a `gamma` above zero raised a `SingularException`. Now the weights take the limit of the rule. The assets of zero risk in a group share it equally, and the other assets of the group get zero. Two halves of zero risk get one half each. This share does not depend on how many assets of zero risk each half holds.

The case occurs for a constant asset in `InverseVolatility`, and for an asset that never falls below the target of a `LowOrderMoment`. The default clustering of the hierarchical optimisers drops a constant asset. A `FixedSeriationResult` or a clustering over a `GerberCovariance` keeps it, and the case then occurs there too.

**A whole portfolio can go to one constant asset.** To hold less of it, set the upper bounds `wb`, or remove the asset from the returns data. `HierarchicalRiskParity` and `SchurComplementHierarchicalRiskParity` apply the bounds at each split, so the rest stays in the smallest part of the seriation order that holds the asset, up to the bounds of that part. `InverseVolatility` and `HierarchicalEqualRiskContribution` apply the bounds after the split, when the weight of every other asset can be exactly zero. The default weight finaliser then shares the rest equally between these assets, whatever their risks. Remove the constant asset from the returns data to share the rest by the risks. A window that used the fallback before can now give the weights of the optimiser itself.
