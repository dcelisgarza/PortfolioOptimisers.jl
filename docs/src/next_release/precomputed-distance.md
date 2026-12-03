```@meta
Description = "Migration notes: a distance matrix from the caller through PrecomputedDistance"
```

# [A distance matrix from the caller](@id migration-next-precomputed-distance)

`PrecomputedDistance(; D, S = nothing, nx = nothing)` is a new member of `AbstractDistanceEstimator`. It gives a distance matrix that the caller measured to every reader of a distance: `seriate`, `partial_fit!`, `clusterise`, the hierarchical optimisers, a `BlendDistance`, the networks of the phylogeny and centrality constraints, the asset selection and a `LoGo` inside a prior. Before, a matrix from another source reached only the internal kernels.

```julia
de = PrecomputedDistance(; D = D, nx = rd.nx)
optimise(HierarchicalEqualRiskContribution(; cle = ClustersEstimator(; de = de)), rd)
seriate(SpectralSeriation(; de = PrecomputedDistance(; D = D)), D)
```

`nx` names the asset of each row of `D`. A reader of a fit then selects the rows and the columns of the assets of its call by name, as a `FeatureDistance` selects the assets of its panel. So a fit over a subset of the assets reads the distances of that subset at any depth. The subset can be a cluster of a `NestedClustered`, a view of an optimiser, or the assets that a fit keeps after a drop. The reader can be one that no view reaches, such as a network inside a constraint or a `LoGo` inside a prior. Without `nx`, `D` holds the assets of the call in their order, and a direct call passes a matrix for the number of assets alone.

A `NaN` diagonal entry of `D` marks an asset that is not investable, and a fit drops it.

Two behaviours change with it:

- The `partial_fit!` of a `SpectralSeriation` drops an asset that the distance reader refuses, and keeps `NaN` for it in the memory. Before, it raised a `DistanceReaderRefusalError`. A direct `seriate` and `clusterise` still raise it.
- The view of `HierarchicalEqualRiskContribution`, `NestedClustered` and `HierarchicalSeriation` over a subset of the assets now views the clustering estimator, and so the distance estimator in it. A clustering result stays unchanged, as before.
