```@meta
Description = "Migration: NestedClustered, Stacking and SubsetResampling take min_solved, drop the sub-portfolios that failed, and answer calls that raised before."
```

# [A meta-optimiser keeps the sub-portfolios that solved](@id migration-next-min-solved)

## [A field that is new](@id migration-next-min-solved-field)

- **`NestedClustered`, `Stacking` and `SubsetResampling` take `min_solved = FractionOf(1)`**, the number of sub-portfolios that must solve. The default asks for every one, as the previous release did. With `min_solved = FractionOf(0.5)` or `CountOf(1)`, a meta-optimiser drops the sub-portfolios that failed and gives an answer from the others. The field is after `wf`, so a positional constructor call takes one more argument. Write the call with keywords.

## [Calls that now answer](@id migration-next-min-solved-answers)

| Call | Previous release | This release |
| --- | --- | --- |
| A fold of a cross-validation whose optimiser failed, or a `NestedClustered` or a `Stacking` with a failed inner solve, when the returns data has `iv` | `DomainError` | A failed fold with a zero `iv`, or a failed result whose fallback runs. |
| A `NestedClustered` or a `Stacking` under `CombinatorialCrossValidation`, when a candidate has a failed fold in every path | `ArgumentError` that named an empty data vector | The outer problem drops the candidate. The return code reads its full-sample solve alone, so a candidate whose full-sample solve succeeds gives a success with no warning. |
| A `NestedClustered` or a `Stacking` whose every inner solve fails | `IsEmptyError` from the prior of the outer optimiser | A failed result whose fallback runs. |
| A portfolio with no position, when the returns data has a vector `ivpa` | `DomainError` | Its collapsed `ivpa` is the mean of the vector. |
