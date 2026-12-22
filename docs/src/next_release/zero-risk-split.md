```@meta
Description = "Migration: the hierarchical optimisers and InverseVolatility give finite weights when an asset has a risk of exactly zero, so no fallback replaces them."
```

# [An asset of zero risk gets a weight](@id migration-next-zero-risk-split)

**A risk of exactly zero gives finite weights.** `HierarchicalRiskParity`, `HierarchicalEqualRiskContribution`, `SchurComplementHierarchicalRiskParity` and `InverseVolatility` divide by the risk of an asset. Before, a risk of zero gave `NaN` weights and an `OptimisationFailure`, so the fallback `fb` replaced the result. `SchurComplementHierarchicalRiskParity` at a `gamma` above zero raised a `SingularException`. Now the weights take the limit of the rule. The assets of zero risk in a group share it equally, and the other assets of the group get zero. Two halves of zero risk get one half each. The weight bounds act on the result as before.

The case occurs for a constant asset in `InverseVolatility`, and for an asset that never falls below the target of a `LowOrderMoment`. The default clustering of the hierarchical optimisers drops a constant asset. A `FixedSeriationResult` or a clustering over a `GerberCovariance` keeps it, and the case then occurs there too.

**A whole portfolio can go to one constant asset.** To hold less of it, set the upper bounds `wb`, or remove the asset from the returns data. A window that used the fallback before can now give the weights of the optimiser itself.
