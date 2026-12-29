"""
$(DocStringExtensions.TYPEDEF)

Gives a distance matrix that the caller measured, in place of a distance that the reader estimates from the returns.

Every reader of a distance estimator takes this member. These are the seriations, the clusterings, the networks, the phylogeny and centrality constraints, the asset selection, a [`BlendDistance`](@ref) and [`LoGo`](@ref). A distance from another source, such as a graph or a text model, then reaches each of them with no new verb. The reader calls [`cor_and_dist`](@ref) or [`distance`](@ref) as for an estimated distance, and this member returns the stored matrices. It reads no returns, so the matrix that the reader passes only gives the number of assets.

`nx` names the assets of the rows of `D`. A reader of a fit then selects the rows and the columns of the assets of its call by name. A [`FeatureDistance`](@ref) selects the assets of its panel by the same names. The names come from the returns data of the fit. A fit over a subset of the assets then reads the distances of that subset at any depth.

The subset can be a cluster of a [`NestedClustered`](@ref), a view of an optimiser, or the assets that a fit keeps after a drop. The reader can be one that no view reaches, such as a network inside a constraint or a [`LoGo`](@ref) inside a prior. Without `nx`, `D` holds the assets of the call in their order. Then a view of the estimator that holds it keeps the rows of the view, see [`port_opt_view`](@ref).

A `NaN` diagonal entry of `D` marks an asset that is not investable. The reader refuses that asset with a [`DistanceReaderRefusalError`](@ref), and a fit drops it and solves over the other assets.

!!! warning "A reader that no view reaches needs `nx`"

    Without `nx`, only a view of the estimator that holds this member cuts `D` to a subset of the assets. Some readers get no view. Examples are a part of a [`BlendDistance`](@ref), a [`NetworkClustersEstimator`](@ref), a network in a constraint, a [`PhylogenyPanel`](@ref) and a [`LoGo`](@ref) in a prior. In a fit over a subset, the drop of a `NaN` asset included, such a reader raises a `DimensionMismatch`. Give `nx` to read the subset by name.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PrecomputedDistance(; D::MatNum,
                        S::Union{MatNum, AbstractSimilarityMatrixAlgorithm} = ComplementSimilarity(),
                        nx::Option{<:VecStr} = nothing) -> PrecomputedDistance

Keywords correspond to the struct's fields.

## Validation

  - `D` is a non-empty square matrix. Raises a `DimensionMismatch` otherwise.
  - `S` has the size of `D` when it is a matrix. Raises a `DimensionMismatch` otherwise.
  - `nx` is `nothing`, or it holds one name for each row of `D`. Raises a `DimensionMismatch` otherwise.
  - The names of `nx` are unique. Raises an `ArgumentError` otherwise.

# Examples

```jldoctest
julia> PrecomputedDistance(; D = [0.0 0.5; 0.5 0.0], nx = ["A", "B"])
PrecomputedDistance
   D ┼ 2×2 Matrix{Float64}
   S ┼ ComplementSimilarity()
  nx ┴ Vector{String}: [\"A\", \"B\"]
```

# Related

  - [`AbstractDistanceEstimator`](@ref)
  - [`cor_and_dist`](@ref)
  - [`distance`](@ref)
  - [`DistanceReaderRefusalError`](@ref)
  - [`FixedSeriationResult`](@ref)
"""
@concrete struct PrecomputedDistance <: AbstractDistanceEstimator
    """
    The distance matrix, `assets × assets`. A `NaN` diagonal entry marks an asset that is not investable.
    """
    D
    """
    The similarity matrix, `assets × assets`, that the reader pairs with `D`, or the algorithm that maps `D` to it. The default [`ComplementSimilarity`](@ref) gives `1 - D`.
    """
    S
    """
    The names of the assets of the rows of `D`, or `nothing`. With names, a reader selects the assets of its call by name. Without them, `D` holds the assets of the call in their order.
    """
    nx
    function PrecomputedDistance(D::MatNum,
                                 S::Union{MatNum, AbstractSimilarityMatrixAlgorithm},
                                 nx::Option{<:VecStr})
        @argcheck(!isempty(D) && size(D, 1) == size(D, 2),
                  DimensionMismatch("`PrecomputedDistance.D` must be a non-empty square matrix, one row and one column per asset, but it has size $(size(D))."))
        assert_precomputed_similarity(S, D)
        if !isnothing(nx)
            @argcheck(length(nx) == size(D, 1),
                      DimensionMismatch("`PrecomputedDistance.nx` names $(length(nx)) assets, but `D` has $(size(D, 1)) rows. Name the asset of each row of `D`."))
            @argcheck(allunique(nx),
                      ArgumentError("`PrecomputedDistance.nx` must hold unique names, so that a reader finds each asset once."))
        end
        return new{typeof(D), typeof(S), typeof(nx)}(D, S, nx)
    end
end
function PrecomputedDistance(; D::MatNum,
                             S::Union{MatNum, AbstractSimilarityMatrixAlgorithm} = ComplementSimilarity(),
                             nx::Option{<:VecStr} = nothing)::PrecomputedDistance
    return PrecomputedDistance(D, S, nx)
end
"""
    port_opt_view(de::PrecomputedDistance, i, args...) -> PrecomputedDistance

Keep the rows, the columns and the names of the assets `i` of a precomputed distance.

A view of an optimiser views the estimators that hold an asset axis, and a precomputed distance holds one. The [`partial_fit!`](@ref) of a [`SpectralSeriation`](@ref) also views its distance this way when it drops an asset that the reader refuses. A reader that no view reaches selects its assets by the names `nx` instead, see [`precomputed_rows`](@ref).

# Arguments

  - `de`: The precomputed distance.
  - `i`: The indices of the assets that the view keeps.
  - `args...`: Not read.

# Returns

  - `de::PrecomputedDistance`: The distance over the assets `i`.

# Related

  - [`PrecomputedDistance`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(de::PrecomputedDistance, i, args...)
    return PrecomputedDistance(; D = nothing_scalar_array_view(de.D, i),
                               S = nothing_scalar_array_view(de.S, i),
                               nx = nothing_scalar_array_view(de.nx, i))
end
function reads_returns_matrix(::PrecomputedDistance)
    return false
end
function reads_sample_values(::PrecomputedDistance)
    return false
end
"""
    precomputed_rows(de::PrecomputedDistance, X, dims::Int, nx) -> Union{Colon, Vector{Int}}

Give the rows of the stored matrices of `de` that hold the assets of the call.

A fit gives each reader the names of the assets of its call, the names of its returns data. A reader at any depth of a fit over a subset then finds the rows of that subset. No view of the estimators that hold `de` is needed. This is the rule of a [`FeatureDistance`](@ref), which selects the assets of its panel by the same names.

# Algorithm

 1. When `de.nx` or `nx` is `nothing`, return `Colon()`, the rows in their order. `D` then holds the assets of the call.
 2. When `nx` equals `de.nx`, return `Colon()`. The call reads every stored asset in its order, and the reader copies the matrix whole.
 3. Otherwise, return the row of `de.nx` of each name of `nx`, in the order of `nx`.

# Arguments

  - `de`: The precomputed distance.
  - `X`: The data matrix of the call, with one column per asset when `dims = 1`, or `nothing`, which the function does not check.
  - $(arg_dict[:dims])
  - `nx`: The names of the assets of the call, or `nothing`.

# Validation

  - With both names, `nx` holds one name for each asset of `X`, and `de.nx` holds every name of `nx`. Raises a `DimensionMismatch` otherwise.
  - Without them, `size(de.D, 1)` is the number of assets of `X`. Raises a `DimensionMismatch` otherwise.

# Returns

  - `idx::Union{Colon, Vector{Int}}`: The rows of the assets of the call.

# Related

  - [`PrecomputedDistance`](@ref)
  - [`feature_asset_names`](@ref)
"""
function precomputed_rows(de::PrecomputedDistance, X, dims::Int, nx)
    if isnothing(de.nx) || isnothing(nx)
        assert_precomputed_assets(de, X, dims)
        return Colon()
    end
    assert_precomputed_assets(length(nx), X, dims)
    if nx == de.nx
        return Colon()
    end
    idx = indexin(nx, de.nx)
    @argcheck(!any(isnothing, idx),
              DimensionMismatch("`PrecomputedDistance.nx` does not name the asset(s) $(nx[isnothing.(idx)]) of the call. State the distance of every asset that the fit reads."))
    return Vector{Int}(idx)
end
"""
    assert_precomputed_assets(de::PrecomputedDistance, X, dims::Int) -> Nothing
    assert_precomputed_assets(N::Integer, X, dims::Int) -> Nothing

Check that a precomputed distance, or a list of `N` names of the call, holds one row for each asset of the call.

# Arguments

  - `de`: The precomputed distance, whose matrix gives the count. Or `N`, the count of the names of the call.
  - `X`: The data matrix of the call, with one column per asset when `dims = 1`, or `nothing`, which the method does not check.
  - $(arg_dict[:dims])

# Validation

  - The count is the number of assets of `X`. Raises a `DimensionMismatch` otherwise.

# Returns

  - `nothing`.

# Related

  - [`PrecomputedDistance`](@ref)
  - [`precomputed_rows`](@ref)
"""
function assert_precomputed_assets(de::PrecomputedDistance, X::MatNum, dims::Int)::Nothing
    N = size(X, dims == 1 ? 2 : 1)
    @argcheck(size(de.D, 1) == N,
              DimensionMismatch("`PrecomputedDistance` holds a distance over $(size(de.D, 1)) assets, but the call reads $N assets. Name the rows of `D` with `nx`, and a fit over a subset selects them by name. Or pass a matrix with one column per asset of `D`."))
    return nothing
end
function assert_precomputed_assets(N::Integer, X::MatNum, dims::Int)::Nothing
    M = size(X, dims == 1 ? 2 : 1)
    @argcheck(N == M,
              DimensionMismatch("the call names $N assets, but it reads $M assets."))
    return nothing
end
function assert_precomputed_assets(::Union{PrecomputedDistance, Integer}, ::Any,
                                   ::Int)::Nothing
    return nothing
end
"""
    distance(de::PrecomputedDistance, ce, X; dims::Int = 1, nx = nothing, pr = nothing,
             rd = nothing, kwargs...)

Return a copy of the distance matrix of `de` over the assets of the call.

# Arguments

  - `de`: The precomputed distance.
  - `ce`: Not read. The readers pass a covariance estimator or a similarity matrix.
  - `X`: The data matrix of the call. The method reads only its number of assets.
  - $(arg_dict[:dims])
  - `nx`: The names of the assets of the call, or `nothing`. A prior gives them to its [`LoGo`](@ref).
  - `pr`: The prior result of the call, or `nothing`. When `nx` and `rd` are `nothing`, a `ReturnsResult` here gives the names.
  - `rd`: The returns data of the call, or `nothing`. When `nx` is `nothing`, its names are the names of the call, as [`feature_asset_names`](@ref) reads them.
  - `kwargs...`: Not read.

# Validation

  - The rows of `de` hold the assets of the call, through [`precomputed_rows`](@ref).

# Returns

  - $(ret_dict[:Ddist])

# Related

  - [`PrecomputedDistance`](@ref)
  - [`cor_and_dist`](@ref)
"""
function distance(de::PrecomputedDistance, ce, X; dims::Int = 1, nx = nothing, pr = nothing,
                  rd = nothing, kwargs...)
    idx = precomputed_rows(de, X, dims, isnothing(nx) ? feature_asset_names(pr, rd) : nx)
    return precomputed_block(de.D, idx)
end
"""
    precomputed_block(M::MatNum, idx) -> MatNum

Copy the rows and the columns `idx` of a stored matrix of a [`PrecomputedDistance`](@ref).

`idx` comes from [`precomputed_rows`](@ref). When it is `Colon()`, the call reads every stored asset in its order, and the method copies the whole matrix with `copy`.

# Arguments

  - `M`: The stored distance or similarity matrix.
  - `idx`: The rows of the assets of the call, or `Colon()` for every row.

# Returns

  - `M_idx::MatNum`: A new matrix with the rows and the columns `idx` of `M`.

# Related

  - [`precomputed_rows`](@ref)
  - [`distance`](@ref)
  - [`cor_and_dist`](@ref)
"""
function precomputed_block(M::MatNum, ::Colon)
    return copy(M)
end
function precomputed_block(M::MatNum, idx::AbstractVector{<:Integer})
    return M[idx, idx]
end
"""
    precomputed_similarity(S::MatNum, D::MatNum, idx) -> MatNum
    precomputed_similarity(alg::AbstractSimilarityMatrixAlgorithm, D::MatNum, idx) -> MatNum

Return the similarity matrix that a [`PrecomputedDistance`](@ref) pairs with its distance over the assets of the call.

# Algorithm

 1. On a matrix, copy the rows and the columns `idx` with [`precomputed_block`](@ref).
 2. On an algorithm, map `D` with [`distance_to_similarity`](@ref).

# Arguments

  - `S`, `alg`: The `S` field of the estimator.
  - `D`: The distance matrix over the assets of the call.
  - `idx`: The rows of the assets of the call, or `Colon()` for every row.

# Returns

  - `S::MatNum`: Similarity matrix, `assets × assets`.

# Related

  - [`cor_and_dist`](@ref)
  - [`ComplementSimilarity`](@ref)
"""
function precomputed_similarity(S::MatNum, ::MatNum, idx)
    return precomputed_block(S, idx)
end
function precomputed_similarity(alg::AbstractSimilarityMatrixAlgorithm, D::MatNum, ::Any)
    return distance_to_similarity(alg; D = D)
end
"""
    assert_precomputed_similarity(S::MatNum, D::MatNum) -> Nothing
    assert_precomputed_similarity(::AbstractSimilarityMatrixAlgorithm, ::MatNum) -> Nothing

Check that the similarity matrix of a [`PrecomputedDistance`](@ref) has the size of its distance matrix.

An algorithm maps the distance matrix itself, so its method checks nothing.

# Arguments

  - `S`: The `S` field of the estimator.
  - `D`: The distance matrix.

# Validation

  - `size(S) == size(D)`. Raises a `DimensionMismatch` otherwise.

# Returns

  - `nothing`.

# Related

  - [`PrecomputedDistance`](@ref)
"""
function assert_precomputed_similarity(S::MatNum, D::MatNum)::Nothing
    @argcheck(size(S) == size(D),
              DimensionMismatch("`PrecomputedDistance.S` has size $(size(S)), but `D` has size $(size(D)). State the similarity of the same assets, or an algorithm that maps `D` to it, such as `ComplementSimilarity()`."))
    return nothing
end
function assert_precomputed_similarity(::AbstractSimilarityMatrixAlgorithm,
                                       ::MatNum)::Nothing
    return nothing
end
"""
    cor_and_dist(de::PrecomputedDistance, ce, X; dims::Int = 1, nx = nothing, pr = nothing,
                 rd = nothing, kwargs...)

Return copies of the similarity matrix and of the distance matrix of `de` over the assets of the call.

# Algorithm

 1. Find the rows of the assets of the call with [`precomputed_rows`](@ref).
 2. Take `D` at those rows, with [`precomputed_block`](@ref).
 3. Take the similarity of those rows with [`precomputed_similarity`](@ref).

# Arguments

  - `de`: The precomputed distance.
  - `ce`: Not read.
  - `X`: The data matrix of the call. The method reads only its number of assets.
  - $(arg_dict[:dims])
  - `nx`, `pr`, `rd`: The sources of the names of the call, as in [`distance`](@ref).
  - `kwargs...`: Not read.

# Returns

  - `S::Matrix{<:Number}`: Similarity matrix, `assets × assets`.
  - $(ret_dict[:Ddist])

# Related

  - [`PrecomputedDistance`](@ref)
  - [`distance`](@ref)
"""
function cor_and_dist(de::PrecomputedDistance, ce, X; dims::Int = 1, nx = nothing,
                      pr = nothing, rd = nothing, kwargs...)
    idx = precomputed_rows(de, X, dims, isnothing(nx) ? feature_asset_names(pr, rd) : nx)
    D = precomputed_block(de.D, idx)
    return precomputed_similarity(de.S, D, idx), D
end

export PrecomputedDistance
