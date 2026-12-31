```@meta
Description = "A combinatorial cross-validation refuses a purge that leaves a split with no training row, and the search for the number of folds reads the purge."
```

# [The purge of a combinatorial cross-validation](@id migration-next-combinatorial-purge)

**A purge that empties a training set now raises.** A training fold between two test folds loses the purge on both sides. With more test folds than training folds, a split can hold only such folds. Before, `split` checked the purge of one side alone. With 252 rows, the call below gave 21 of 45 splits an empty training set.

```julia
cv = CombinatorialCrossValidation(; n_folds = 10, n_test_folds = 8, purged_size = 10,
                                  embargo_size = 5)
split(cv, rd)
```

Now `split` raises a `DomainError` that names the two sizes. When `n_test_folds` is more than half of `n_folds`, keep `2 * purged_size + embargo_size` below `div(T, n_folds)`. Give a smaller purge, fewer folds, or fewer test folds. A scheme with no empty training set does not change.

**`optimal_number_folds` can return another pair.** Before, it could return as many test folds as folds, or one fold more than the rows. The constructor or `split` refuses such a pair. Now each answer is a pair that `split` accepts, and every other answer stays the same. The new keywords `purged_size` and `embargo_size` state the purge of the scheme. The training size that the search compares with the target is then the size after the purge.
