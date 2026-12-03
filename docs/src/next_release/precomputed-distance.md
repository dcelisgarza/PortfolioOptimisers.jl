```@meta
Description = "Migration notes: a distance matrix from the caller through PrecomputedDistance"
```

# [A distance matrix from the caller](@id migration-next-precomputed-distance)

`PrecomputedDistance(; D, S = nothing)` is a new member of `AbstractDistanceEstimator`. It gives a distance matrix that the caller measured to every reader of a distance: `seriate`, `partial_fit!`, `clusterise` and the hierarchical optimisers. Before, a matrix from another source reached only the internal kernels.

```julia
de = PrecomputedDistance(; D = D)
seriate(SpectralSeriation(; de = de), D)
clusterise(ClustersEstimator(; de = de), D)
```

The reader passes its matrix for the number of assets alone. A `NaN` diagonal entry of `D` marks an asset that is not investable. A fit drops it, and the `partial_fit!` of a `SpectralSeriation` keeps the coordinate `NaN` for it in the memory.

Two behaviours change with it:

- The `partial_fit!` of a `SpectralSeriation` drops an asset that the distance reader refuses, and keeps `NaN` for it in the memory. Before, it raised a `DistanceReaderRefusalError`. A direct `seriate` and `clusterise` still raise it.
- The view of `HierarchicalEqualRiskContribution`, `NestedClustered` and `HierarchicalSeriation` over a subset of the assets now views the clustering estimator, and so the distance estimator in it. A clustering result stays unchanged, as before.
