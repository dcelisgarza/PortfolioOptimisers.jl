```@meta
Description = "A bound vector with an infinite entry writes no row for that entry, so a model with a variable budget scale solves."
```

# [A bound vector with an infinite entry writes no row for that entry](@id migration-next-infinite-bound-entry-row)

## [Calls that now answer](@id migration-next-infinite-bound-entry-row-answers)

- **A model whose budget scale `k` is a variable, with a bound vector that holds finite entries and infinite entries, now solves.** Such a model is the model of a `MaximumRatio` objective, of a `MixedIntegerRiskBudgeting` or `LogRiskBudgeting` formulation, or of another objective that solves for the weights times `k`. The previous release wrote each entry of the vector into the row, also an infinite entry, so the row gave `k` the coefficient `Inf`. The solver then stopped with `NUMERICAL_ERROR`, and `optimise` returned an `OptimisationFailure`. Each row now reads the finite entries of its bound alone. The fix holds for these bounds:

  - the `lb` and the `ub` of a `WeightBounds`, the rows `w_lb` and `w_ub`, also in a constraint block;
  - the `val` of a `Turnover`, the row `ctn_<i>`, where `+Inf`, for example from `dval = Inf` of a `TurnoverEstimator`, gives its asset no bound;
  - the `up` and the `un` of a `BudgetCosts` and of a `BudgetMarketImpact`, the rows `wp_ub` and `wn_ub`.

  A `Turnover` whose `val` is `Inf` or holds only infinite entries, and a `BudgetCosts` or a `BudgetMarketImpact` whose `up` or `un` is `Inf` or holds only infinite entries, gave `k` the coefficient `Inf` too. These now write no row, and the model solves.

  A bound whose entries are all finite gives the same row as before, with the same build time and allocation. A `WeightBounds` side whose entries are all infinite writes no row, as before.

## [Calls that now raise](@id migration-next-infinite-bound-entry-row-raises)

- **`BudgetCosts(; xbgt = true)` with an infinite entry in `up` or in `un` raises a `DomainError`.** With `xbgt = true` a binary variable gates the buy and the sale of each asset, and the row of the gate multiplies the bound of the trade by the gate. An infinite bound gave the gate the coefficient `Inf`, and the solver failed. Give finite trade bounds, or set `xbgt = false`.

## [Results that move](@id migration-next-infinite-bound-entry-row-numbers)

- **A model with a number `k` and a bound vector or a scalar bound with an infinite entry has fewer entries in the row `w_lb`, `w_ub`, `ctn_<i>`, `wp_ub` or `wn_ub`.** The previous release wrote the infinite entries as constants of the row, and the feasible set does not change. The solver can take a different path to the same optimum. A `Turnover` whose `val` is the number `Inf` now writes no row `ctn_<i>`, and a scalar `up` or `un` of `Inf` writes no row `wp_ub` or `wn_ub`.
