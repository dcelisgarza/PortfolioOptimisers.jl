```@meta
Description = "A short budget range with no upper bound gives the long parts of the weights no upper row."
```

# [A short budget range with no upper bound gives the long parts no upper row](@id migration-next-short-budget-range-upper-row)

## [Results that move](@id migration-next-short-budget-range-upper-row-numbers)

- **A `BudgetRange` net budget beside a `BudgetRange` short budget with `ub = nothing` no longer bounds the long parts of the weights by the `ub` of the net budget.** The previous release wrote the row `sum(lw) <= bgt.ub`. The short parts have no upper bound in this case, so the long parts have none either, and the row cut feasible books. For example, `bgt = BudgetRange(; lb = 0.5, ub = 1.0)` and `sbgt = BudgetRange(; lb = 0.2, ub = nothing)` refused a book whose long parts sum to `1.3` and short parts to `0.4`. With `bgt.ub` below zero, the row made every model infeasible, and the solve returned an `OptimisationFailure`. The model now has no such row, as the model of a number net budget beside the same short budget already had.
- **The same pair of ranges, with `lb = nothing` in the short budget, no longer writes the row `sum(lw) >= bgt.lb`.** The net row already implies it, so the feasible set does not change, but the solver can take a different path to the same optimum.
