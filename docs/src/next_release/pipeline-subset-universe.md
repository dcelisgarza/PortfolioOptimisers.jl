```@meta
Description = "MultipleRandomised views a Pipeline at the assets of each path, as it views an optimiser, so a value for each asset of a step reaches the right asset."
```

# [MultipleRandomised views a Pipeline at the assets of each path](@id migration-next-pipeline-subset-universe)

## [Results that move](@id migration-next-pipeline-subset-universe-numbers)

- **`cross_val_predict` of a `Pipeline` with `MultipleRandomised` views each step at the assets of the path.** A step states a value for each asset over the assets of the data that the caller passes, as an optimiser does. The previous release fitted the steps as they were stated on the subset of each path. Each value for each asset, such as a vector `WeightBounds`, then met fewer assets than values, and a vector `WeightBounds` raised a `DimensionMismatch`. The view covers returns data and price data, the batch and the online walk, and `Online(pipe)`. A data step runs unchanged. A step with no value for each asset gives the same result as before.
