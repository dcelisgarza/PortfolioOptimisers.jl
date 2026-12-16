```@meta
Description = "Migration: the positional constructor of JuMPOptimiser takes leak and kceil before cache, the big-M rows of a variable scale wait for the last row, a ratio reads its ceiling from the linear rows, a failed ceiling takes an action, and a solved model can check its gates."
```

# [The big-M rows of a variable scale wait for the last row](@id migration-next-big-m-rows-after-the-last-row)

Before, the first gate of a mixed-integer `MaximumRatio`, `RiskBudgeting` or `FactorRiskContribution` with no `ss` computed the ceiling of the scale `k`, and so the big-M constant, from the rows that the model held at that point. A row written after it, such as a `LinearConstraint` that holds the bonds above 97 %, did not reach the ceiling. When that row held every book at a small excess return, the gate rows cut every book, and the solver reported the model infeasible. A stated `ss` solved the same model.

Now the model writes each row that reads the big-M constant after its last row, and the ceiling of a ratio in its return form reads the least and the largest excess return of the linear rows. When the least is positive, the ceiling is the scale of the book of the least excess return, which holds for every book. Otherwise it is at least ten times the scale of the book of the largest excess return, and the solve checks it: when a book that the ceiling cuts can have a lower risk than the solve, the certificate of the ceiling fails.

The new field `kceil` of `JuMPOptimiser` names the action. `nothing`, the default, keeps the book and warns with the factor by which to raise `ss`. `RefuseScaleCeiling` fails the solve, and `RaiseScaleCeiling` builds and solves the model again with the ceiling times that factor, until the certificate holds or its count `maxiter` runs out.

The risk form reads its ceiling from the least risk of the rows, which holds for every book. A risk budget keeps the estimate that it read before. A stated `ss` does not change, and a model with no binary does not compute the ceiling.

`JuMPOptimiser` gains the field `leak`, an action on a gate leak: a binary of a solved model that its gate does not follow. `nothing`, the default, keeps the solve as it is. `PolishGateLeak`, `RefuseGateLeak` and `ResolveGateLeak` fix the binaries and solve again, refuse the solve, or solve it again with solvers of a tighter integrality tolerance.

The changes that a call can meet:

- **The positional constructor of `JuMPOptimiser` takes `leak` and `kceil` before `cache`.** The order is `JuMPOptimiser(pe, slv, cbe, bgt, fees, ret, sca, sc, so, strict, leak, kceil, cache)`, so a positional call takes thirteen arguments. Put `nothing, nothing` before `cache` in a positional call of eleven arguments. A keyword call does not change.
- A ratio with a binary and no `ss` can give a better book, or a book where it failed before. `model[:k_ceil]` can hold another number.
- A custom form of `AbstractConcentrationAlgorithm`, and a `CustomJuMPConstraint` that calls `declare_mip_gate!`, get `nothing` in `ss` where they got the inputs of the ceiling. `declare_mip_gate!` takes it as it is.
- `AssetMIPSpace` and `effective_k` are public, for the rows of a custom constraint under a variable `k`.
