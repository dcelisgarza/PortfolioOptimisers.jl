```@meta
Description = "The robust CVaR, CDaR and CVaR range take a keyword alg that selects how the compact form writes its exceedance rows."
```

# [The robust tail measures take a formulation of their exceedance rows](@id migration-next-robust-tail-formulation)

This change is an addition. No call that worked before changes its result.

Before, `DistributionallyRobustConditionalValueatRisk`, `DistributionallyRobustConditionalDrawdownatRisk` and `DistributionallyRobustConditionalValueatRiskRange` wrote one form of the exceedance rows of their compact programme. Each row read the difference of the two dual vectors.

Now each measure takes the keyword `alg`, a `RobustTailFormulation`. The default, `InlineDifferenceRobustTail()`, builds the same model as before. `AuxiliaryDifferenceRobustTail()` adds a free vector of `N` entries that equals the difference, so each row holds fewer terms. Both forms give the same optimal value. The second form solves faster on an interior-point solver such as Clarabel, and slower on a simplex solver such as HiGHS, so pick the form for the solver.

The change that a call can meet:

- The struct of each measure has a new last field `alg`, so the positional constructor takes one more argument. A call to the keyword constructor needs no change.
