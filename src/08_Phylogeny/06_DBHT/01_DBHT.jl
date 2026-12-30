"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all Direct Bubble Hierarchical Tree (DBHT) root selection methods.

[`CliqHierarchyTree2s`](@ref) chooses the root when it builds the clique hierarchy of the planar graph. A hierarchy needs one node with no parent, and the planar clique tree can give several candidates. A member of this family selects the rule that makes one root from them.

The candidates are the maximal 3-cliques of the graph, and there can be more than one. The hierarchy of [NHPG](@cite) is then a forest with one tree for each of them. [DBHTs](@cite) states no rule for the choice. The two members come from the MATLAB code that accompanies it.

# Related

  - [`UniqueRoot`](@ref)
  - [`EqualRoot`](@ref)
  - [`DBHT`](@ref)
  - [`CliqHierarchyTree2s`](@ref)

# References

  - $(ref_dict[:NHPG]) Theorem 2.8 and Corollary 3.6.
"""
abstract type AbstractDBHTRootMethod <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Joins every root candidate of the planar hierarchy under one root.

When the clique hierarchy has one root candidate, that 3-clique is the root. When it has several, [`CliqueRoot`](@ref) adds one synthetic clique and makes it the parent of every candidate. That clique is the imaginary 3-clique of [NHPG](@cite). Its interior is the whole graph, so the hierarchy has one maximal element.

# Related

  - [`AbstractDBHTRootMethod`](@ref)
  - [`EqualRoot`](@ref)
  - [`DBHT`](@ref)
  - [`CliqueRoot`](@ref)

# References

  - $(ref_dict[:NHPG]) Definition 4.1 and Corollary 4.2.
"""
struct UniqueRoot <: AbstractDBHTRootMethod end
"""
$(DocStringExtensions.TYPEDEF)

Joins the root candidates of the planar hierarchy to each other, and adds no root clique.

The hierarchy keeps every root candidate, and it puts no candidate above another. [`CliqueRoot`](@ref) joins two root candidates when they share two vertices.

[NHPG](@cite) leaves the hierarchy a forest of one tree for each candidate, and states no rule that joins them. The rule comes from the MATLAB code that accompanies [DBHTs](@cite), and no published work states it.

# Related

  - [`AbstractDBHTRootMethod`](@ref)
  - [`UniqueRoot`](@ref)
  - [`DBHT`](@ref)
  - [`CliqueRoot`](@ref)

# References

  - $(ref_dict[:NHPG]) Corollary 3.6. $(ref_dict[:no_original_source])
"""
struct EqualRoot <: AbstractDBHTRootMethod end
"""
$(DocStringExtensions.TYPEDEF)

Clusters assets by the bubble hierarchy of a triangulated maximally filtered graph.

`DBHT` selects the Direct Bubble Hierarchical Tree method of [DBHTs](@cite) as the algorithm of a [`ClustersEstimator`](@ref). [`clusterise`](@ref) then builds the dendrogram with [`DBHTs`](@ref).

[DBHTs](@cite) builds the planar maximally filtered graph of [tumminello2005](@cite), which inserts edges one at a time. This type builds the triangulated maximally filtered graph of [PMFG](@cite) with [`PMFG_T2s`](@ref) instead, as the MATLAB code that accompanies [DBHTs](@cite) does. Both are maximal planar graphs, so the bubble hierarchy of [DBHTs](@cite) applies to either.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DBHT(;
        sim::AbstractNonNegativeSimilarityMatrixAlgorithm = MaximumDistanceSimilarity(),
        root::AbstractDBHTRootMethod = UniqueRoot(),
        branchorder::Option{<:AbstractBranchOrder} = OptimalLeafOrder()
    ) -> DBHT

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> DBHT()
DBHT
          sim ┼ MaximumDistanceSimilarity()
         root ┼ UniqueRoot()
  branchorder ┴ OptimalLeafOrder()
```

# Related

  - [`AbstractHierarchicalClusteringAlgorithm`](@ref)
  - [`AbstractNonNegativeSimilarityMatrixAlgorithm`](@ref)
  - [`AbstractSimilarityMatrixAlgorithm`](@ref)
  - [`AbstractDBHTRootMethod`](@ref)
  - [`AbstractBranchOrder`](@ref)
  - [`MaximumDistanceSimilarity`](@ref)
  - [`ExponentialSimilarity`](@ref)
  - [`GeneralExponentialSimilarity`](@ref)
  - [`UniqueRoot`](@ref)
  - [`EqualRoot`](@ref)

# References

  - $(ref_dict[:DBHTs]) Section "Methods", Equations 1-5.
  - $(ref_dict[:tumminello2005]) For the planar maximally filtered graph of the original DBHT method.
  - $(ref_dict[:PMFG]) Section III.A, Algorithm 1, for the graph that this type builds.
"""
@concrete struct DBHT <: AbstractHierarchicalClusteringAlgorithm
    """
    $(field_dict[:sim])
    """
    sim <: AbstractNonNegativeSimilarityMatrixAlgorithm
    """
    $(field_dict[:root])
    """
    root
    """
    $(field_dict[:branchorder])
    """
    branchorder
    function DBHT(sim::AbstractNonNegativeSimilarityMatrixAlgorithm,
                  root::AbstractDBHTRootMethod, branchorder::Option{<:AbstractBranchOrder})
        return new{typeof(sim), typeof(root), typeof(branchorder)}(sim, root, branchorder)
    end
end
function DBHT(;
              sim::AbstractNonNegativeSimilarityMatrixAlgorithm = MaximumDistanceSimilarity(),
              root::AbstractDBHTRootMethod = UniqueRoot(),
              branchorder::Option{<:AbstractBranchOrder} = OptimalLeafOrder())::DBHT
    return DBHT(sim, root, branchorder)
end

export UniqueRoot, EqualRoot, DBHT, Clusters
