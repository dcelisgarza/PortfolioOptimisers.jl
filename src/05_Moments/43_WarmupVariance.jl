"""
    warmup_variance(ve::StatsBase.CovarianceEstimator; kwargs...)
    warmup_variance(ve::ExpWeightedVariance; kwargs...)
    warmup_variance(ve::RegimeAdjustedExpWeightedVariance; kwargs...)

Read the variance of a folded estimator before its warm-up mask.

An exponentially weighted variance is `NaN` until an asset has `min_obs` observations. A model that divides the returns of the asset by that variance then has no standardised return in the warm-up. An estimate that reads the standardised returns waits for the whole warm-up before it starts one of its own. This verb gives the variance that the same state holds for such an asset, so the two warm-ups run together. The published variance keeps its mask.

A refit with `min_obs = 1` is not the same number under a regime adjustment. The field `min_obs` also selects the assets that the regime statistic reads, and the state keeps that selection.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`ExpWeightedVariance`](@ref) or [`RegimeAdjustedExpWeightedVariance`](@ref) that holds the state of its own recursion: read the state at a count of one observation, and shape the vector as one row with [`asset_axis_moment`](@ref). The published `var` reads the same state at `min_obs`.
 2. Any other estimator: return the published variance.

# Arguments

  - `ve`: The variance estimator, folded with [`partial_fit!`](@ref).
  - `kwargs...`: Keywords of the published `var`.

# Validation

  - `ve` holds a state. The published `var` throws an `ArgumentError` otherwise.

# Returns

  - `v::ArrNum`: The variances, `1 × assets`, the shape of the published `var`. An asset that is not active is `NaN`, and so is an asset with no deviation from its location.

# Examples

The second asset has three observations, and the published variance needs four.

```jldoctest
julia> X = [0.01 NaN; -0.015 0.03; 0.02 -0.01; -0.005 0.012];

julia> ve = partial_fit!(ExpWeightedVariance(; decay = 0.9, min_obs = 4), X);

julia> isnan.(var(ve))
1×2 BitMatrix:
 0  1

julia> isnan.(PortfolioOptimisers.warmup_variance(ve))
1×2 BitMatrix:
 0  0
```

# Related

  - [`warmup_variance_series`](@ref)
  - [`ExpWeightedVariance`](@ref)
  - [`RegimeAdjustedExpWeightedVariance`](@ref)
"""
function warmup_variance(ve::StatsBase.CovarianceEstimator; kwargs...)
    return Statistics.var(ve; kwargs...)
end
function warmup_variance(ve::ExpWeightedVariance{<:Any, <:Any, <:Any,
                                                 <:ExpWeightedVarianceState}; kwargs...)
    return asset_axis_moment(exp_weighted_moment(ve.cache, ve, 1), 1)
end
function warmup_variance(ve::RegimeAdjustedExpWeightedVariance; kwargs...)
    state = ve.cache
    return if isa(state, RegimeAdjustedVarianceState)
        asset_axis_moment(regime_adjusted_variance(state, ve, 1), 1)
    else
        Statistics.var(ve; kwargs...)
    end
end
"""
    warmup_variance_series(ve::StatsBase.CovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...) -> Tuple
    warmup_variance_series(ve::ExpWeightedVariance, X::MatNum; dims::Int = 1, active_mask = nothing, kwargs...) -> Tuple
    warmup_variance_series(ve::RegimeAdjustedExpWeightedVariance, X::MatNum; dims::Int = 1, estimation_mask = nothing, active_mask = nothing, kwargs...) -> Tuple

Return the published variance after each observation, and the variance before its warm-up mask, from one pass.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`ExpWeightedVariance`](@ref) or [`RegimeAdjustedExpWeightedVariance`](@ref): run one forward pass. After each observation, read the state at `min_obs` for the published row, and at a count of one for the other row, as [`warmup_variance`](@ref) does.
 2. Any other estimator: both are the published [`variance_series`](@ref), the same array.

# Arguments

  - `ve`: The variance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `estimation_mask`: Optional mask of the assets that the regime statistic reads, of the size of `X`.
  - `active_mask`: Optional active mask of the size of `X`.
  - `kwargs...`: Keywords of [`variance_series`](@ref).

# Returns

  - `val::MatNum`: The published series, equal to [`variance_series`](@ref), in the shape of `X`.
  - `pre::MatNum`: The series before the warm-up mask. It is equal to `val` at each entry of `val` that is not `NaN`.

# Related

  - [`warmup_variance`](@ref)
  - [`variance_series`](@ref)
"""
function warmup_variance_series(ve::StatsBase.CovarianceEstimator, X::MatNum; dims::Int = 1,
                                kwargs...)
    val = variance_series(ve, X; dims = dims, kwargs...)
    return val, val
end
function warmup_variance_series(ve::ExpWeightedVariance, X::MatNum; dims::Int = 1,
                                active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                                kwargs...)
    assert_dims(dims)
    val = Matrix{eltype(X)}(undef, size(dims_oriented(dims, X)))
    pre = similar(val)
    exp_weighted_pass!(ve, X, dims, active_mask) do i, cache
        val[i, :] = exp_weighted_moment(cache, ve)
        pre[i, :] = exp_weighted_moment(cache, ve, 1)
        return nothing
    end
    return isone(dims) ? (val, pre) : (permutedims(val), permutedims(pre))
end
function warmup_variance_series(ve::RegimeAdjustedExpWeightedVariance, X::MatNum;
                                dims::Int = 1,
                                estimation_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                                active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                                kwargs...)
    assert_dims(dims)
    val = Matrix{eltype(X)}(undef, size(dims_oriented(dims, X)))
    pre = similar(val)
    regime_adjusted_variance_pass!(ve, X, dims, estimation_mask, active_mask) do i, cache
        val[i, :] = regime_adjusted_variance(cache, ve)
        pre[i, :] = regime_adjusted_variance(cache, ve, 1)
        return nothing
    end
    return isone(dims) ? (val, pre) : (permutedims(val), permutedims(pre))
end

public warmup_variance, warmup_variance_series
