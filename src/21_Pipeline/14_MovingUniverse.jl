# The walk-forward of a `Pipeline` whose steps keep other assets at each fold. The methods
# carry the book of a fold to the universe of the next fold.
function place_fold_weights(pipe::AbstractPipelineEstimator, rd::Prices_RR,
                            prev::PredictionResult, w::VecNum_VecVecNum)
    nx0 = input_universe(rd)
    idx = universe_index(nx0, prev.rd)
    if isnothing(idx)
        return w
    end
    w = investable_weights_view(result_investable_mask(prev.res), w)
    return scatter_weights(w, idx, length(nx0))
end
"""
    scatter_weights(w::VecNum, idx::VecInt, n::Integer)
    scatter_weights(w::VecVecNum, idx::VecInt, n::Integer)

Put each weight of `w` at its position in a universe of `n` assets, with a zero at each other asset.

This function takes the positions in any order, because a selection step can give its assets in an order of its own. [`expand_investable_weights`](@ref) takes a mask, which keeps the order of the universe.

# Arguments

  - `w`: The weights, one portfolio or a population.
  - `idx`: The position in the universe of each asset of `w`.
  - `n`: The number of assets of the universe.

# Validation

  - `w` has one entry for each entry of `idx`, else a `DimensionMismatch`.

# Returns

  - `w′`: The weights over the universe, in the form of `w`.

# Examples

```jldoctest
julia> PortfolioOptimisers.scatter_weights([0.25, 0.75], [3, 1], 4)
4-element Vector{Float64}:
 0.75
 0.0
 0.25
 0.0
```

# Related

  - [`place_fold_weights`](@ref)
  - [`kept_weights`](@ref)
"""
function scatter_weights(w::VecNum, idx::VecInt, n::Integer)
    @argcheck(length(w) == length(idx),
              DimensionMismatch("the fold holds $(length(w)) weights, but its returns name $(length(idx)) assets"))
    wi = zeros(eltype(w), n)
    wi[idx] = w
    return wi
end
function scatter_weights(w::VecVecNum, idx::VecInt, n::Integer)
    return [scatter_weights(wi, idx, n) for wi in w]
end
"""
    kept_weights(data::Prices_RR, rd::AbstractReturnsResult, w_prev::Nothing)
    kept_weights(data::Prices_RR, rd::AbstractReturnsResult, w_prev::VecNum_VecVecNum)

View the previous weights of a fold at the assets that the fitted steps of a `Pipeline` keep.

`w_prev` is over the assets of the window `data`, as [`place_fold_weights`](@ref) gives it. The result of the fit is over the assets of `rd`, and [`held_start_weights`](@ref) compares the two. The weight of an asset that the steps left out stays in cash.

# Arguments

  - `data`: The data window before the fitted steps, prices or returns.
  - `rd`: The returns of the window after the fitted steps.
  - `w_prev`: The previous weights, one portfolio or a population, or `nothing`.

# Validation

  - Each portfolio of `w_prev` has one weight for each asset of `data` when the steps cut the universe, else a `DimensionMismatch`.

# Returns

  - `w_prev′`: The weights of the assets of `rd`, or `w_prev` itself when the steps keep the universe.

# Related

  - [`place_fold_weights`](@ref)
  - [`universe_index`](@ref)
  - [`held_start_weights`](@ref)
  - [`predict(res::PipelineResult, data::AbstractPricesResult, window)`](@ref)
"""
function kept_weights(::Prices_RR, ::AbstractReturnsResult, ::Nothing)
    return nothing
end
function kept_weights(data::Prices_RR, rd::AbstractReturnsResult, w_prev::VecNum_VecVecNum)
    nx0 = input_universe(data)
    idx = universe_index(nx0, rd)
    return isnothing(idx) ? w_prev : kept_weights(w_prev, idx, length(nx0))
end
function kept_weights(w_prev::VecNum, idx::VecInt, n::Integer)
    @argcheck(length(w_prev) == n,
              DimensionMismatch("`w_prev` holds $(length(w_prev)) weights, but the window holds $n assets. State `w_prev` over the assets of the window, before the steps of the pipeline select some of them."))
    return view(w_prev, idx)
end
function kept_weights(w_prev::VecVecNum, idx::VecInt, n::Integer)
    return [kept_weights(wi, idx, n) for wi in w_prev]
end
