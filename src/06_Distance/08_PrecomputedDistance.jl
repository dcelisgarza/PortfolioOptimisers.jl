"""
$(DocStringExtensions.TYPEDEF)

Gives a distance matrix that the caller measured, in place of a distance that the reader estimates from the returns.

Every reader of a distance estimator takes this member: the seriations, the clusterings, the networks and the hierarchical optimisers. A distance from another source, such as a graph or a text model, then reaches each of them with no new verb. The reader calls [`cor_and_dist`](@ref) or [`distance`](@ref) as for an estimated distance, and this member returns the stored matrices. It reads no returns, so the matrix that the reader passes only gives the number of assets.

A `NaN` diagonal entry of `D` marks an asset that is not investable. The reader refuses that asset with a [`DistanceReaderRefusalError`](@ref), and a fit drops it and solves over the other assets. The view of a fit over a subset of the assets, [`port_opt_view`](@ref), takes the rows and the columns of that subset.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PrecomputedDistance(; D::MatNum, S::Option{<:MatNum} = nothing) -> PrecomputedDistance

Keywords correspond to the struct's fields.

## Validation

  - `D` is a non-empty square matrix. Raises a `DimensionMismatch` otherwise.
  - `S` is `nothing` or a matrix of the size of `D`. Raises a `DimensionMismatch` otherwise.

# Examples

```jldoctest
julia> PrecomputedDistance(; D = [0.0 0.5; 0.5 0.0])
PrecomputedDistance
  D ┼ 2×2 Matrix{Float64}
  S ┴ nothing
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
    The similarity matrix, `assets × assets`, that the reader pairs with `D`, or `nothing` for `1 - D`, the map of [`ComplementSimilarity`](@ref).
    """
    S
    function PrecomputedDistance(D::MatNum, S::Option{<:MatNum})
        @argcheck(!isempty(D) && size(D, 1) == size(D, 2),
                  DimensionMismatch("`PrecomputedDistance.D` must be a non-empty square matrix, one row and one column per asset, but it has size $(size(D))."))
        if !isnothing(S)
            @argcheck(size(S) == size(D),
                      DimensionMismatch("`PrecomputedDistance.S` has size $(size(S)), but `D` has size $(size(D)). State the similarity of the same assets, or `nothing` to take `1 - D`."))
        end
        return new{typeof(D), typeof(S)}(D, S)
    end
end
function PrecomputedDistance(; D::MatNum,
                             S::Option{<:MatNum} = nothing)::PrecomputedDistance
    return PrecomputedDistance(D, S)
end
"""
    port_opt_view(de::PrecomputedDistance, i, args...) -> PrecomputedDistance

Keep the rows and the columns of the assets `i` of a precomputed distance.

A fit over a subset of the assets views its estimators at that subset. A fit also drops an asset that is not investable this way. The stored matrices then keep the assets of the returns of the view.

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
    return PrecomputedDistance(; D = view(de.D, i, i),
                               S = isnothing(de.S) ? nothing : view(de.S, i, i))
end
function reads_returns_matrix(::PrecomputedDistance)
    return false
end
function reads_sample_values(::PrecomputedDistance)
    return false
end
"""
    assert_precomputed_assets(de::PrecomputedDistance, X, dims::Int) -> Nothing

Check that the stored matrix of `de` holds one row for each asset of the call.

# Arguments

  - `de`: The precomputed distance.
  - `X`: The data matrix of the call, with one column per asset when `dims = 1`, or `nothing`, which the method does not check.
  - $(arg_dict[:dims])

# Validation

  - `size(de.D, 1)` is the number of assets of `X`. Raises a `DimensionMismatch` otherwise.

# Returns

  - `nothing`.

# Related

  - [`PrecomputedDistance`](@ref)
"""
function assert_precomputed_assets(de::PrecomputedDistance, X::MatNum, dims::Int)::Nothing
    N = size(X, dims == 1 ? 2 : 1)
    @argcheck(size(de.D, 1) == N,
              DimensionMismatch("`PrecomputedDistance` holds a distance over $(size(de.D, 1)) assets, but the call reads $N assets. A fit over a subset of the assets views the matrix with `port_opt_view`, and a direct call passes a matrix with one column per asset of `D`."))
    return nothing
end
function assert_precomputed_assets(::PrecomputedDistance, ::Any, ::Int)::Nothing
    return nothing
end
"""
    distance(de::PrecomputedDistance, ce, X; dims::Int = 1, kwargs...)

Return a copy of the distance matrix of `de`.

# Arguments

  - `de`: The precomputed distance.
  - `ce`: Not read. The readers pass a covariance estimator or a similarity matrix.
  - `X`: The data matrix of the call. The method reads only its number of assets.
  - $(arg_dict[:dims])
  - `kwargs...`: Not read.

# Validation

  - `de.D` has one row for each asset of `X`, through [`assert_precomputed_assets`](@ref).

# Returns

  - $(ret_dict[:Ddist])

# Related

  - [`PrecomputedDistance`](@ref)
  - [`cor_and_dist`](@ref)
"""
function distance(de::PrecomputedDistance, ce, X; dims::Int = 1, kwargs...)
    assert_precomputed_assets(de, X, dims)
    return copy(de.D)
end
"""
    cor_and_dist(de::PrecomputedDistance, ce, X; dims::Int = 1, kwargs...)

Return copies of the similarity matrix and of the distance matrix of `de`.

# Algorithm

 1. Check the number of assets with [`assert_precomputed_assets`](@ref).
 2. Take `S` from `de.S`, or `1 - D` when `de.S` is `nothing`.

# Arguments

  - `de`: The precomputed distance.
  - `ce`: Not read.
  - `X`: The data matrix of the call. The method reads only its number of assets.
  - $(arg_dict[:dims])
  - `kwargs...`: Not read.

# Returns

  - `S::Matrix{<:Number}`: Similarity matrix, `assets × assets`.
  - $(ret_dict[:Ddist])

# Related

  - [`PrecomputedDistance`](@ref)
  - [`distance`](@ref)
"""
function cor_and_dist(de::PrecomputedDistance, ce, X; dims::Int = 1, kwargs...)
    D = distance(de, ce, X; dims = dims)
    S = isnothing(de.S) ? distance_to_similarity(ComplementSimilarity(); D = D) : copy(de.S)
    return S, D
end

export PrecomputedDistance
