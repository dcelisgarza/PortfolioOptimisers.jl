"""
$(DocStringExtensions.TYPEDEF)

Runs a covariance estimator, then applies a matrix processing step to its result.

`ce` computes the raw matrix. `mp` repairs or filters it with the positive definite repair, the denoise step and the detone step. The library uses this composite as its default covariance estimator.

The variance of the composite is the diagonal of its processed covariance, so each fit of `var` runs `mp`. [`variance_series`](@ref) fits `var` on the observations `1` to `t` for each row `t`. The fit of row `1` reads one observation, so its covariance has no finite entry. The composite does not run `mp` on such a matrix, and returns it as it is. The series then has `NaN` in row `1`, as the series of the inner estimator `ce` has. A [`CrossSectionalFactorPrior`](@ref) whose `ve` is the composite reads this series, and so does an [`ExpWeightedVolatility`](@ref) or an [`ExpWeightedResidualVolatility`](@ref) whose `ce` is the composite, or a [`WindowedCovariance`](@ref) over it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PortfolioOptimisersCovariance(;
        ce::StatsBase.CovarianceEstimator = Covariance(),
        mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> PortfolioOptimisersCovariance

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:ce_cov]) [`DenoiseCovariance`](@ref), [`DetoneCovariance`](@ref) and [`ProcessedCovariance`](@ref) build this type, so they refuse one too.

## The incremental fit

The composite folds by composition. The state in `cache` selects one of two routes.

If `cache` holds `nothing`, [`partial_fit!`](@ref) passes the observation to `ce.ce` and keeps no state of its own. This route works because `mp` needs only a moment and a count. `pdm` and `dt` read only `sigma`, and `dn` reads the effective sample ratio `T / N`. The one-argument [`Statistics.cov`](@ref) reads the folded matrix of the inner estimator. Then it applies `mp`. When `mp` denoises, it reads the count from [`effective_observation_count`](@ref), which is the same count that the batch fit reads. For an unweighted `ce` that count is `size(X, 1)`. For a weighted `ce` it is the count of its weights. An `mp.alg` that reads the values of the sample, as [`reads_sample_values`](@ref) states, is the one step that needs the sample itself. The fold refuses it with an error that names it. An `mp.alg` that reads no value of the sample, such as the default [`LoGo`](@ref), runs on the folded matrix.

If `cache` holds a [`SampleBufferState`](@ref), which [`Online`](@ref) seeds, the composite takes the buffer route. Then `cov(ce)` with no data runs the batch verb over the observations that the buffer kept. An `mp.alg` that reads the values of the sample needs this route.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ce`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ce`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> PortfolioOptimisersCovariance()
PortfolioOptimisersCovariance
  ce ┼ Covariance
     │    me ┼ SimpleExpectedReturns
     │       │   w ┴ nothing
     │    ce ┼ GeneralCovariance
     │       │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
     │       │    w ┴ nothing
     │   alg ┼ FullMoment()
     │     w ┴ nothing
  mp ┼ MatrixProcessing
     │     pdm ┼ PositiveDefinite
     │         │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
     │         │   kwargs ┴ @NamedTuple{}: NamedTuple()
     │      dn ┼ nothing
     │      dt ┼ nothing
     │     alg ┼ nothing
     │   order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :alg)
```

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`AbstractMatrixProcessingEstimator`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`partial_fit!`](@ref)
  - [`observation_count`](@ref)
  - [`Online`](@ref)
"""
@propagatable @concrete struct PortfolioOptimisersCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:ce])
    """
    @fprop @vprop ce
    """
    $(field_dict[:mp])
    """
    mp
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function PortfolioOptimisersCovariance(ce::StatsBase.CovarianceEstimator,
                                           mp::AbstractMatrixProcessingEstimator,
                                           cache::Option{<:AbstractPartialFitState})
        assert_covariance_estimator(ce, :ce)
        return new{typeof(ce), typeof(mp), typeof(cache)}(ce, mp, cache)
    end
end
function PortfolioOptimisersCovariance(; ce::StatsBase.CovarianceEstimator = Covariance(),
                                       mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
                                       cache::Option{<:AbstractPartialFitState} = nothing)::PortfolioOptimisersCovariance
    return PortfolioOptimisersCovariance(ce, mp, cache)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`PortfolioOptimisersCovariance`](@ref) except `cache`.

A `cache` holds the state of an incremental fit. That state is not part of the configuration, and it prints under the estimator at each site that renders the estimator. Set `set_show_nothing_fields!(:PortfolioOptimisersCovariance, true)` to render it.

# Arguments

  - `::PortfolioOptimisersCovariance`: The covariance estimator. The method reads only its type.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:ce, :mp)`.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
show_fields(::PortfolioOptimisersCovariance) = (:ce, :mp)
"""
    Statistics.cov(ce::PortfolioOptimisersCovariance, X::MatNum; dims = 1,
                   active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)

Compute the covariance matrix with a [`PortfolioOptimisersCovariance`](@ref) estimator, and process the matrix.

The method computes the covariance matrix of `X` with the inner estimator `ce.ce`. Then it applies the matrix processing step `ce.mp`.

The composite does not change a gap. It passes `X` and `active_mask` to `ce.ce` without change, so its [`gap_fill_value`](@ref) is the [`gap_fill_value`](@ref) of `ce.ce`. A composite that wraps a gap-aware estimator does not refuse a sample that is not finite. It repairs the finite block and not the whole frame. The [`AssetPanel`](@ref) method of this file does the same.

# Algorithm

 1. Check `dims`, and orient `X` and the keywords to `observations × assets`. Transpose them when `dims == 2`.
 2. Refuse a gapped sample with [`assert_finite_sample`](@ref) when [`gap_fill_value`](@ref) on `ce` is finite, because then `ce.ce` is a plain estimator that cannot use a gapped sample.
 3. Compute `sigma` with `Statistics.cov(library_covariance_estimator(ce.ce), X; kwargs...)`. Pass `active_mask` too if it is given.
 4. When `sigma` is immutable, copy it into a `Matrix`, because step 5 writes in place.
 5. Take the effective number of observations `T` with [`processing_observation_count`](@ref), with the keywords of step 3. A `mean` of the caller then centres the data of the count and of the fit.
 6. Apply [`sample_matrix_processing!`](@ref) with `ce.mp`, `X` and `T` to `sigma` in place. If `ce.ce` is gap-aware, or a variance of `sigma` is not finite, apply [`matrix_processing_block!`](@ref) instead. An asset with no estimate then keeps its `NaN` row and column. That function leaves a `sigma` with no finite variance, such as the covariance of one row, as it is.
 7. Return `sigma`.

`ce.ce` runs before `ce.mp`. `ce.mp.order` sets the order of the steps inside the processing. Step
1 orients `X` one time, so the estimator and the processing read the same orientation. Neither of
them takes its own `dims`.

A weighted `ce.ce` is worth fewer observations than `X` has rows. So the denoising step reads the ratio `T / N` of the count of its weights, from [`effective_observation_count`](@ref), and not of `size(X, 1)`. An unweighted `ce.ce` gives `T = size(X, 1)`, so its result does not change.

# Arguments

  - `ce`: The composite covariance estimator with a processing step.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `active_mask`: The optional boolean matrix with the same size as `X`. The method passes it to `ce.ce` if it is given.
  - `kwargs...`: More keyword arguments for the inner covariance estimator and for the matrix processing step. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])

# Returns

  - `sigma::Matrix{<:Number}`: The processed covariance matrix.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`matrix_processing!`](@ref)
  - [`effective_observation_count`](@ref)
  - [`Statistics.cov`](https://juliastats.org/StatsBase.jl/stable/cov/#Statistics.cov-Tuple%7BCovarianceEstimator,%20AbstractMatrix%7D)
"""
function Statistics.cov(ce::PortfolioOptimisersCovariance, X::MatNum; dims = 1,
                        active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    X, active_mask = dims_oriented(dims, X, active_mask)
    plain = isfinite(gap_fill_value(ce))
    if plain
        assert_finite_sample(X)
    end
    # The fit and the count read one set of keywords, so a count that reads the data reads the
    # values of the fit (#1915).
    okw = dims_oriented_keywords(dims; kwargs...)
    kw = isnothing(active_mask) ? okw : (; active_mask = active_mask, okw...)
    sigma = Statistics.cov(library_covariance_estimator(ce.ce), X; kw...)
    if !ismutable(sigma)
        sigma = Matrix(sigma)
    end
    T = processing_observation_count(ce, X; kw...)
    if plain && all(isfinite, LinearAlgebra.diag(sigma))
        sample_matrix_processing!(ce.mp, sigma, X, T; okw...)
    else
        # A plain estimator gives no variance to an asset of a window of one row (#2551), nor
        # an `ImpliedVolatility` to one with constant returns. The block form leaves it `NaN`.
        matrix_processing_block!(ce.mp, sigma, X, T; okw...)
    end
    return sigma
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the Observation Law that the matrix processing of a [`PortfolioOptimisersCovariance`](@ref) reads in a batch fit.

Only the denoising step reads it, so the function reads `ce.ce` only when [`matrix_processing_reads_count`](@ref) answers `true`, through [`denoiser_observation_law`](@ref). Otherwise it returns `size(X, 1)`, which no step reads. A windowed `ce.ce` then makes no copy of its window, and the count costs nothing when no step needs it. The fold route reads its count by the same rule.

# Arguments

  - $(arg_dict[:ce])
  - `X`: The data matrix, oriented to `observations × assets`.
  - `kwargs...`: The keywords that the fit gives to `ce.ce`, `active_mask` too when the caller gives it. The function passes them to [`effective_observation_count`](@ref).

# Returns

  - `T::Num_VecNum`: The effective number of observations of `ce.ce`, the weights of its observations for a denoiser that reads them, or `size(X, 1)`.

# Related

  - [`denoiser_observation_law`](@ref)
  - [`effective_observation_count`](@ref)
  - [`matrix_processing_reads_count`](@ref)
  - [`PortfolioOptimisersCovariance`](@ref)
"""
function processing_observation_count(ce::PortfolioOptimisersCovariance, X::MatNum;
                                      kwargs...)
    return if matrix_processing_reads_count(ce.mp)
        denoiser_observation_law(ce.mp, ce.ce, X; kwargs...)
    else
        size(X, 1)
    end
end
"""
    gap_fill_value(ce::PortfolioOptimisersCovariance) -> Number

Return the gap fill value of `ce.ce`, because the composite passes the sample and the mask to `ce.ce` without change.

The composite adds matrix processing to an inner estimator and reads no cell of the sample, so the inner estimator alone decides what a gap does to the result. A composite that wraps a gap-aware estimator is gap-aware. A composite that wraps a plain estimator is not.

# Arguments

  - `ce`: The composite covariance estimator with a processing step.

# Returns

  - `fv::Number`: [`gap_fill_value`](@ref) of `ce.ce`.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`gap_fill_value`](@ref)
"""
function gap_fill_value(ce::PortfolioOptimisersCovariance)
    return gap_fill_value(ce.ce)
end
"""
    Statistics.cov(ce::PortfolioOptimisersCovariance, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims = 1, kwargs...) -> MatNum
    Statistics.cor(ce::PortfolioOptimisersCovariance, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims = 1, kwargs...) -> MatNum

Pass the Asset Panel to the inner estimator, then repair the finite block of the frame that it returns.

This method is the override of the composite for the reduce-and-expand root. The inner estimator does the reduction, because only the inner estimator knows if it is plain or mask-aware. This method does the repair. The repair runs on the finite block through [`matrix_processing_block!`](@ref), so an asset outside the Coverage Universe keeps its `NaN` row and column, and no entry outside the finite block changes.

# Algorithm

 1. Check `dims`, and orient `X` and the keywords to `observations × assets`.
 2. Compute the matrix with the inner estimator. Pass `pnl` as its third positional argument.
 3. When the matrix is immutable, copy it into a `Matrix`, because step 4 writes in place.
 4. Repair its finite block with [`matrix_processing_block!`](@ref), with `ce.mp`, the columns of `X` that the block names, and the count `T` of [`processing_observation_count`](@ref).
 5. Return the matrix.

# Arguments

  - `ce`: The composite covariance estimator with a processing step.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the inner estimator and for the matrix processing step. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])

# Returns

  - `sigma::MatNum`: The processed covariance matrix or correlation matrix, on the full asset universe.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`matrix_processing_block!`](@ref)
  - [`coverage_reduction`](@ref)
"""
function Statistics.cov(ce::PortfolioOptimisersCovariance, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims = 1, kwargs...)
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    sigma = Statistics.cov(library_covariance_estimator(ce.ce), X, pnl; dims = 1, kw...)
    if !ismutable(sigma)
        sigma = Matrix(sigma)
    end
    matrix_processing_block!(ce.mp, sigma, X, processing_observation_count(ce, X; kw...);
                             kw...)
    return sigma
end
function Statistics.cor(ce::PortfolioOptimisersCovariance, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims = 1, kwargs...)
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    rho = Statistics.cor(library_covariance_estimator(ce.ce), X, pnl; dims = 1, kw...)
    if !ismutable(rho)
        rho = Matrix(rho)
    end
    matrix_processing_block!(ce.mp, rho, X, processing_observation_count(ce, X; kw...);
                             kw...)
    return rho
end
"""
    Statistics.var(ce::PortfolioOptimisersCovariance, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> MatNum
    Statistics.std(ce::PortfolioOptimisersCovariance, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> MatNum

Take the variance or the standard deviation of the composite over an Asset Panel from the diagonal of its processed covariance over the same panel.

The variance of the composite is the diagonal of its processed covariance, as the matrix method of `var` states. Over an Asset Panel, the covariance comes from the panel method of `cov` of the composite, which lets the inner estimator choose the plain route or the mask-aware route. So this method does the same, and `mp` runs on the fit. The reduce-and-expand root of `var` would reduce the window to its Coverage Universe whatever the inner estimator is. When the composite does not fold, by [`series_folds`](@ref), [`variance_series`](@ref) over an Asset Panel fits this method at each row.

# Algorithm

 1. Compute the processed covariance with the panel method of [`Statistics.cov`](@ref) of the composite, with `dims` and the keywords.
 2. Read its diagonal, and take its square root for `std`.
 3. Reshape it to a `1 × N` row vector when `dims == 1`, and to an `N × 1` column vector otherwise.

# Arguments

  - `ce`: The composite covariance estimator with a processing step.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the inner estimator and for the matrix processing step. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])

# Returns

  - `val::Matrix{<:Number}`: The variance or the standard deviation of each asset, `NaN` outside the assets that the inner estimator fits. Its shape is `(1, N)` if `dims == 1`, or `(N, 1)` if `dims == 2`.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
  - [`reads_active_mask`](@ref)
"""
function Statistics.var(ce::PortfolioOptimisersCovariance, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    val = LinearAlgebra.diag(Statistics.cov(ce, X, pnl; dims = dims, kwargs...))
    return isone(dims) ? reshape(val, 1, length(val)) : reshape(val, length(val), 1)
end
function Statistics.std(ce::PortfolioOptimisersCovariance, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return sqrt.(Statistics.var(ce, X, pnl; dims = dims, kwargs...))
end
function reads_active_mask(ce::PortfolioOptimisersCovariance)
    return reads_active_mask(ce.ce)
end
function covers_an_asset(ce::PortfolioOptimisersCovariance, X::MatNum,
                         pnl::Option{<:AssetPanel}; kwargs...)
    return covers_an_asset(ce.ce, X, pnl; kwargs...)
end
"""
    series_folds(ce::StatsBase.CovarianceEstimator) -> Bool
    series_folds(ce::Covariance{<:Any, <:Any, <:FullMoment, <:Any, <:CoveragePolicy}) -> Bool
    series_folds(ce::Union{ExpWeightedCovariance, RegimeAdjustedExpWeightedCovariance}) -> Bool
    series_folds(ce::PortfolioOptimisersCovariance) -> Bool

Answer whether a variance series of `ce` can fold the observations one at a time, where the read after observation `t` equals the batch fit over the observations `1` to `t`.

A variance series of a [`PortfolioOptimisersCovariance`](@ref) fits the processed covariance at each row. A refit reads the observations `1` to `t` again at each row `t`, so the series costs a time that grows as the square of the number of observations. A fold reads each observation one time, so [`fold_variance_series`](@ref) costs a time that grows with it. The fold is a route only where it gives the series of the refit.

The fallback answers `false`. A mask-aware covariance estimator whose fold over the active mask is its batch fit, and that holds no state yet, answers `true` with a method in its own file. These are a [`Covariance`](@ref) with a [`FullMoment`](@ref), a [`CoveragePolicy`](@ref) and no observation weights `w`, which [`partial_fit!`](@ref) refuses, an [`ExpWeightedCovariance`](@ref) and a [`RegimeAdjustedExpWeightedCovariance`](@ref). A windowed estimator is not one: its fold keeps every observation after its first fold, and a row of its series fits the window alone. The composite answers `true` when it holds no state, when its `mp` runs from the shape of the sample, as [`supports_shape_processing`](@ref) states, and when its inner estimator answers `true`.

# Arguments

  - $(arg_dict[:ce])

# Returns

  - `flag::Bool`: `true` when the series can fold.

# Related

  - [`fold_variance_series`](@ref)
  - [`partial_fit!`](@ref)
  - [`reads_active_mask`](@ref)
"""
function series_folds(::StatsBase.CovarianceEstimator)
    return false
end
function series_folds(ce::PortfolioOptimisersCovariance)
    return isnothing(ce.cache) && supports_shape_processing(ce.mp) && series_folds(ce.ce)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the variance series of a [`PortfolioOptimisersCovariance`](@ref) in one pass, with [`partial_fit!`](@ref) at each observation.

[`series_folds`](@ref) answers `true` for `ce`, so the read of the fold after observation `t` is the batch fit over the observations `1` to `t`. The one-argument [`Statistics.cov`](@ref) of the composite applies `mp` to the folded matrix at each row, so each row runs `mp`, as the refit does.

# Algorithm

 1. Check that each mask has the size of `X`.
 2. When the caller gives a `mean`, fit the inner estimator with it on the first observation, and discard the result. The fit runs only for its errors. An available-case estimator refuses a `mean`, and the other estimators that fold ignore it.
 3. Keep the keyword `strict` for the read of step 6. No estimator that folds reads another keyword, and its batch fit ignores it, so the series is the same with and without that keyword. Examples are `iv` and the codes `groups` of Known Groups.
 4. Allocate the series with the element type of `X`.
 5. For each observation `t`, fold row `t` of `X` into the composite, with row `t` of the masks that [`fold_mask_keywords`](@ref) gives for the inner estimator.
 6. Read the processed covariance with `Statistics.cov` of the folded composite, and write its diagonal into row `t`.
 7. Return the series.

# Arguments

  - `ce`: The composite covariance estimator with a processing step, which holds no state.
  - `X`: The data matrix, oriented to `observations × assets`.
  - `amsk`: The active mask, `observations × assets`, or `nothing`.
  - `emsk`: The estimation mask, `observations × assets`, or `nothing`.
  - `kwargs...`: The other keyword arguments of the batch fit, which steps 2 and 3 read.

# Validation

  - Each mask must have the size of `X`. A `DimensionMismatch` is thrown otherwise.
  - Each check of the inner estimator on a `mean`.

# Returns

  - `val::Matrix{<:Number}`: The variance series, `observations × assets`.

# Related

  - [`series_folds`](@ref)
  - [`fold_mask_keywords`](@ref)
  - [`partial_fit!`](@ref)
"""
function fold_variance_series(ce::PortfolioOptimisersCovariance, X::MatNum,
                              amsk::Option{<:AbstractMatrix{<:Bool}},
                              emsk::Option{<:AbstractMatrix{<:Bool}}; kwargs...)
    for msk in (amsk, emsk)
        @argcheck(isnothing(msk) || size(msk) == size(X),
                  DimensionMismatch("a variance series pairs row t of a mask with row t of the returns matrix, so the two must be the same size, got $(size(X)) for X, oriented to observations × assets, against $(isnothing(msk) ? nothing : size(msk)) for the mask"))
    end
    kw = values(kwargs)
    if !isnothing(get(kw, :mean, nothing))
        # The fit is discarded. It runs so that the series refuses a centre that `var` refuses.
        Statistics.cov(library_covariance_estimator(ce.ce), view(X, 1:1, :); mean = kw.mean)
    end
    kw = kw[filter(==(:strict), keys(kw))]
    val = Matrix{eltype(X)}(undef, size(X)...)
    est = ce
    for t in axes(X, 1)
        rows = t:t
        est = partial_fit!(est, view(X, rows, :); dims = 1,
                           fold_mask_keywords(ce.ce, windowed_rows(amsk, rows, 1),
                                              windowed_rows(emsk, rows, 1))...)
        val[t, :] = LinearAlgebra.diag(Statistics.cov(est; kw...))
    end
    return val
end
"""
    fold_mask_keywords(ce::StatsBase.CovarianceEstimator, amsk, emsk) -> NamedTuple
    fold_mask_keywords(ce::Union{RegimeAdjustedExpWeightedVariance,
                                 RegimeAdjustedExpWeightedCovariance}, amsk, emsk)
        -> NamedTuple
    fold_mask_keywords(ce::Union{WindowedVariance, WindowedCovariance}, amsk, emsk)
        -> NamedTuple
    fold_mask_keywords(ce::PortfolioOptimisersCovariance, amsk, emsk) -> NamedTuple
    fold_mask_keywords(ce::CorrelationCovariance, amsk, emsk) -> NamedTuple
    fold_mask_keywords(ce::GeodesicShrinkageCovariance, amsk, emsk) -> NamedTuple
    fold_mask_keywords(ce::BlockDiagonalCovariance, amsk, emsk) -> NamedTuple
    fold_mask_keywords(ce::ThresholdedCovariance, amsk, emsk) -> NamedTuple
    fold_mask_keywords(ce::GraphicalLassoCovariance, amsk, emsk) -> NamedTuple

Give the mask keywords of one fold of `ce`, the masks that its batch fit reads.

The fold of every estimator of the library takes the active mask, and the fold of a [`SimpleVariance`](@ref) or a [`Covariance`](@ref) takes no other keyword. The regime-adjusted family reads the estimation mask too, in the batch fit and in the fold. A windowed estimator, a [`PortfolioOptimisersCovariance`](@ref), a [`CorrelationCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`GraphicalLassoCovariance`](@ref) and a [`BlockDiagonalCovariance`](@ref) give their keywords to the fold of their inner estimator. They answer for it, and so does a [`ThresholdedCovariance`](@ref). So [`fold_variance_series`](@ref) and [`cross_sectional_fold_variance`](@ref) give each fold the masks of its batch fit.

A variance estimator of your own gets the active mask alone. If its batch fit and its [`partial_fit!`](@ref) read other masks, it adds a method that gives them.

# Arguments

  - $(arg_dict[:ce])
  - `amsk`: The active mask of the fold, or `nothing`.
  - `emsk`: The estimation mask of the fold, or `nothing`.

# Returns

  - `kw::NamedTuple`: The keywords of the fold.

# Related

  - [`fold_variance_series`](@ref)
  - [`cross_sectional_fold_variance`](@ref)
"""
function fold_mask_keywords(::StatsBase.CovarianceEstimator, amsk, ::Any)
    return (; active_mask = amsk)
end
function fold_mask_keywords(ce::PortfolioOptimisersCovariance, amsk, emsk)
    return fold_mask_keywords(ce.ce, amsk, emsk)
end
"""
    variance_series(ce::PortfolioOptimisersCovariance, X::MatNum; dims::Int = 1, kwargs...)
    variance_series(ce::PortfolioOptimisersCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, kwargs...)

Compute the point-in-time variance series of a [`PortfolioOptimisersCovariance`](@ref), the diagonal of its processed covariance over the observations `1` to `t` at each row `t`.

When [`series_folds`](@ref) answers `true`, the series folds each observation one time with [`fold_variance_series`](@ref). It reads the masks from the keywords `active_mask` and `estimation_mask`, or from the Asset Panel. Otherwise the series refits the composite at each row. The matrix method takes the expanding series of [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref). The panel method fits the panel method of `Statistics.var` of the composite at each row with [`panel_series_row`](@ref), so the inner estimator chooses its route: a mask-aware one reads the window, and a plain one reduces it to its Coverage Universe. A row whose window covers no asset of a plain inner estimator is `NaN`. When the inner estimator is a plain leaf, by [`reduces_each_window`](@ref), the panel method takes the reduce-and-expand series of [`coverage_variance_series`](@ref) in place of the refit, because the two give the same values and the refit costs more for each row.

The reduce-and-expand series of [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref) would reduce each window whatever the inner estimator is, so the composite overrides it. The estimators that are not composites keep their own methods, and they do no work of this method.

# Algorithm

 1. For a series that folds, orient `X` to `observations × assets` with [`dims_oriented`](@ref). The matrix method orients the two masks with it too. The panel method turns the keywords with [`dims_oriented_keywords`](@ref). The keywords `active_mask` and `estimation_mask` take the place of the masks of `pnl` when the caller gives them, as they do in its panel method of `var`. That method also allocates the `NaN` frame with [`coverage_series_frame`](@ref), which checks the size of the active mask.
 2. If [`series_folds`](@ref) answers `true`, compute the series with [`fold_variance_series`](@ref).
 3. Otherwise refit. The matrix method returns the expanding windowed series. The panel method returns the series of [`coverage_variance_series`](@ref) when [`reduces_each_window`](@ref) answers `true` for the inner estimator, and the series of [`expanding_panel_series`](@ref) otherwise.
 4. Return the series, transposed when `dims == 2`.

# Arguments

  - `ce`: The composite covariance estimator with a processing step.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the inner estimator, which can carry `active_mask` and `estimation_mask`, and the codes `groups` of a [`BlockDiagonalCovariance`](@ref). The series accepts each keyword that `var` accepts, and it ignores each one that `var` ignores, except for the size of a mask. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])
  - In the panel method, the active mask in use must have the size of the oriented `X`. It is the keyword `active_mask` when the caller gives it, and `pnl.amsk` otherwise.
  - In a series that folds, each mask in use must have the size of the oriented `X`, the estimation mask too.
  - In a series that refits, each condition that [`assert_keyword_rows`](@ref) refuses.
  - The inner estimator refuses a `mean` that its `var` refuses.

# Returns

  - `val::Matrix{<:Number}`: The variance series, shaped as `(T, N)` if `dims == 1` or `(N, T)` if `dims == 2`.

# Related

  - [`series_folds`](@ref)
  - [`fold_variance_series`](@ref)
  - [`expanding_panel_series`](@ref)
  - [`Statistics.var(ce::PortfolioOptimisersCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function variance_series(ce::PortfolioOptimisersCovariance, X::MatNum; dims::Int = 1,
                         kwargs...)
    if !series_folds(ce)
        return variance_series(ce, nothing, nothing, X, nothing; dims = dims, kwargs...)
    end
    kw = values(kwargs)
    X, amsk, emsk = dims_oriented(dims, X, get(kw, :active_mask, nothing),
                                  get(kw, :estimation_mask, nothing))
    val = fold_variance_series(ce, X, amsk, emsk;
                               Base.structdiff(kw,
                                               NamedTuple{(:active_mask, :estimation_mask)})...)
    return isone(dims) ? val : permutedims(val)
end
function variance_series(ce::PortfolioOptimisersCovariance, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    if !series_folds(ce)
        return if reduces_each_window(ce.ce)
            coverage_variance_series(ce, X, pnl; dims = dims, kwargs...)
        else
            expanding_panel_series(ce, X, pnl; dims = dims, kwargs...)
        end
    end
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    # The frame checks the size of the active mask and the element type.
    coverage_series_frame(X, pnl, get(kw, :active_mask, nothing))
    amsk, emsk = panel_moment_masks(pnl)
    val = fold_variance_series(ce, X, get(kw, :active_mask, amsk),
                               get(kw, :estimation_mask, emsk);
                               Base.structdiff(kw,
                                               NamedTuple{(:active_mask, :estimation_mask)})...)
    return isone(dims) ? val : permutedims(val)
end
"""
    Statistics.cor(ce::PortfolioOptimisersCovariance, X::MatNum; dims = 1,
                   active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)

Compute the correlation matrix with a [`PortfolioOptimisersCovariance`](@ref) estimator, and process the matrix.

The method computes the correlation matrix of `X` with the inner estimator `ce.ce`. Then it applies the matrix processing step `ce.mp`.

# Algorithm

 1. Check `dims`, and orient `X` and the keywords to `observations × assets`. Transpose them when `dims == 2`.
 2. Compute `rho` with `Statistics.cor(library_covariance_estimator(ce.ce), X; kwargs...)`.
 3. When `rho` is immutable, copy it into a `Matrix`, because step 4 writes in place.
 4. Apply [`matrix_processing_block!`](@ref) with `ce.mp`, `X` and the count `T` of [`processing_observation_count`](@ref) to `rho`, in place. When every diagonal entry of `rho` is finite, it applies [`sample_matrix_processing!`](@ref) to the whole matrix. A gap-aware `ce.ce` gives a `NaN` row for an asset outside the Coverage Universe, and an estimator that rescales a covariance, or that ranks, gives one for an asset with a zero variance, see [`cov2cor_nan!`](@ref). The processing then runs on the other assets, and the `NaN` row stays for the distance reader to refuse, see [`assert_distance_reader_rows`](@ref).
 5. Return `rho`.

`ce.ce` runs before `ce.mp`. `ce.mp.order` sets the order of the steps inside the processing. Step
1 orients `X` one time, so the estimator and the processing read the same orientation. Neither of
them takes its own `dims`.

# Arguments

  - `ce`: The composite covariance estimator with a processing step.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `active_mask`: The optional boolean matrix with the same size as `X`. The method passes it to `ce.ce` if it is given.
  - `kwargs...`: More keyword arguments for the inner covariance estimator and for the matrix processing step. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])

# Returns

  - `rho::Matrix{<:Number}`: The processed correlation matrix.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`matrix_processing!`](@ref)
  - [`Statistics.cor`](https://juliastats.org/StatsBase.jl/stable/cov/#Statistics.cor)
"""
function Statistics.cor(ce::PortfolioOptimisersCovariance, X::MatNum; dims = 1,
                        active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    X, active_mask = dims_oriented(dims, X, active_mask)
    plain = isfinite(gap_fill_value(ce))
    if plain
        assert_finite_sample(X)
    end
    okw = dims_oriented_keywords(dims; kwargs...)
    kw = isnothing(active_mask) ? okw : (; active_mask = active_mask, okw...)
    rho = Statistics.cor(library_covariance_estimator(ce.ce), X; kw...)
    if !ismutable(rho)
        rho = Matrix(rho)
    end
    T = processing_observation_count(ce, X; kw...)
    matrix_processing_block!(ce.mp, rho, X, T; okw...)
    return rho
end
"""
    find_uncorrelated_indices(X::MatNum;
                              ce::StatsBase.CovarianceEstimator = PortfolioOptimisersCovariance(),
                              t::Number = 0.95, absolute::Bool = false,
                              measure::Num_VecToScaM = MeanValue(),
                              scores::Option{<:VecNum} = nothing)

Find the indices of a subset of the assets of a data matrix in which no pair has a correlation of `t` or more.

The function compares each pair of columns of `X`. If `absolute` is `true`, it compares the absolute value of the correlation. When two assets are too correlated, the function removes the asset with the higher drop score. It returns the indices of the assets that remain.

By default, the drop score of an asset is the summary of the finite entries of its column of the correlation matrix, so the asset that is redundant with the largest part of the universe goes first. The `scores` keyword replaces that criterion, and a higher score removes an asset first. [`RedundancySelector`](@ref) uses `scores` to keep, from each correlated pair, the asset with the better score under a risk measure.

This function is internal. A caller uses [`RedundancySelector`](@ref) with a [`PairwiseCorrelation`](@ref) algorithm.

# Algorithm

 1. Compute the correlation matrix `rho` with `ce`, and take its absolute value when `absolute` is `true`.
 2. When `scores` is `nothing`, collapse the finite entries of each column of `rho` with `measure` into `summary_rho`, the default drop score, through [`finite_vec_to_real_measure`](@ref). The correlation with a constant column is not defined. A `ce` that returns it as `NaN`, such as `Covariance()`, puts one `NaN` in each column for each constant column, and the summary skips it. Otherwise take `summary_rho` from `scores`.
 3. Read the strict lower triangle of `rho` into `tril_idx`, so that each pair occurs one time.
 4. Keep the pairs whose correlation is at least `t`, and sort them from the most to the least correlated.
 5. When `scores` is given, remove every asset whose score is not finite. A `NaN` score marks an asset that has no score, and that asset never survives. Step 6 then skips each pair of that asset, so its partner survives that pair. Two non-finite scores in one pair remove both assets. The default drop score of step 2 does not take this step.
 6. Go through that list in order. For a pair whose two assets are both still present, remove the asset with the higher drop score. When the two scores are equal, remove both assets. This is the tie policy of the library: if the function cannot tell two assets apart, it keeps neither of them. Two identical columns leave no survivor.
 7. Return the indices that steps 5 and 6 did not remove, in ascending order.

Step 6 skips a pair in which one asset or both assets are already removed. Thus the result depends
on the order that step 4 sets. The greedy pass does not return a removed asset to the subset, so
the result is not always the largest such subset. A tie can also remove an asset that the subset
could keep.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:ce])
  - `t`: The correlation threshold. Two assets with a correlation of `t` or more are too correlated.
  - `absolute`: If `true`, the function compares the absolute value of the correlation.
  - `measure`: The summary measure that the function applies to the finite entries of each column of the correlation matrix, for example the mean. The result is the default drop score. The function ignores `measure` if `scores` is given.
  - `scores`: The drop score of each asset. From a correlated pair, the function removes the asset with the higher score. The function removes an asset with a non-finite score in every case, also when the asset is in no correlated pair.

# Validation

  - If `scores` is not `nothing`, `length(scores) == size(X, 2)`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `idx::Vector{Int}`: The indices of the assets that remain, in ascending order. No pair of these assets has a correlation of `t` or more.

# Related

  - [`RedundancySelector`](@ref)
  - [`PairwiseCorrelation`](@ref)
  - [`PortfolioOptimisersCovariance`](@ref)
  - [`Num_VecToScaM`](@ref)
  - [`MeanValue`](@ref)
  - [`finite_vec_to_real_measure`](@ref)
"""
function find_uncorrelated_indices(X::MatNum;
                                   ce::StatsBase.CovarianceEstimator = PortfolioOptimisersCovariance(),
                                   t::Number = 0.95, absolute::Bool = false,
                                   measure::Num_VecToScaM = MeanValue(),
                                   scores::Option{<:VecNum} = nothing)
    N = size(X, 2)
    rho = !absolute ? Statistics.cor(ce, X) : abs.(Statistics.cor(ce, X))
    if !isnothing(scores)
        @argcheck(length(scores) == N,
                  DimensionMismatch("find_uncorrelated_indices got $(length(scores)) scores for $N assets"))
    end
    summary_rho, unscored = if isnothing(scores)
        [finite_vec_to_real_measure(measure, x) for x in eachcol(rho)], Int[]
    else
        scores, findall(!isfinite, scores)
    end
    tril_idx = findall(LinearAlgebra.tril!(trues(size(rho)), -1))
    candidate_idx = findall(x -> x >= t, rho[tril_idx])
    candidate_idx = candidate_idx[sortperm(rho[tril_idx][candidate_idx]; rev = true)]
    to_remove = sizehint!(Set{Int}(), div(length(candidate_idx), 2))
    union!(to_remove, unscored)
    for idx in candidate_idx
        i, j = tril_idx[idx][1], tril_idx[idx][2]
        if i ∉ to_remove && j ∉ to_remove
            if summary_rho[i] > summary_rho[j]
                push!(to_remove, i)
            elseif summary_rho[i] < summary_rho[j]
                push!(to_remove, j)
            else
                push!(to_remove, i)
                push!(to_remove, j)
            end
        end
    end
    return setdiff(1:N, to_remove)
end

"""
    partial_fit!(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing}, X::MatNum;
                 dims::Int = 1, kwargs...)
    partial_fit!(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing}, x::VecNum;
                 kwargs...)

Folds observations into a [`PortfolioOptimisersCovariance`](@ref) through `ce.ce`.

The composite is exact by composition and keeps no state of its own. `ce.ce` folds the raw matrix. `ce.mp` is a step of `cov(ce)` with no data, and it runs on the matrix that it gets. The composite has no accumulator, and its `cache` stays `nothing` on this route. The `nothing` in `cache` selects this route. A composite with a [`SampleBufferState`](@ref) got that state from [`Online`](@ref), and it takes the buffer fold.

The step costs what the step of the inner estimator costs, which is `O(N²)`. The composite adds no cost.

`ce.mp` needs only a moment and a count, with one exception. An `mp.alg` gets the whole sample, and it can read the values, as [`reads_sample_values`](@ref) states. [`assert_shape_only_matrix_processing`](@ref) refuses such a step at the fold. The default [`LoGo`](@ref) reads no value of the sample, so it folds. The refusal cannot wait until `cov(ce)` with no data, because the rows are gone at that time.

# Algorithm

 1. Refuse an `mp` that does not run from the shape of the sample, with [`assert_shape_only_matrix_processing`](@ref).
 2. Rebuild `ce` with the estimator that [`partial_fit!`](@ref) returns in `ce.ce`, through [`rebuild_struct`](@ref).

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - `x`: One observation, with one entry for each asset.
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for `ce.ce`.

# Validation

  - `ce.mp` runs from the shape of the sample, as [`assert_shape_only_matrix_processing`](@ref) states. An `ArgumentError` is thrown otherwise.

# Returns

  - `ce`: The composite. Its `ce.ce` is the estimator that holds the state after the last observation.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`partial_fit!`](@ref)
  - [`assert_shape_only_matrix_processing`](@ref)
  - [`Statistics.cov`](@ref)
  - [`Online`](@ref)
"""
function partial_fit!(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing}, X::MatNum;
                      dims::Int = 1, kwargs...)
    assert_shape_only_matrix_processing(ce.mp)
    inner = partial_fit!(ce.ce, X; dims = dims, kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
function partial_fit!(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing}, x::VecNum;
                      kwargs...)
    assert_shape_only_matrix_processing(ce.mp)
    inner = partial_fit!(ce.ce, x; kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
# The composite holds no state of its own, so the inner estimator takes the Spare State.
function fold_spare(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing}, spare,
                    X::VecNum_MatNum; kwargs...)
    assert_shape_only_matrix_processing(ce.mp)
    inner = fold_spare(ce.ce, spare_field(spare_as(typeof(ce), spare), :ce), X; kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
"""
    Statistics.cov(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing}; kwargs...)
    Statistics.cor(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing}; kwargs...)

Reads the covariance or the correlation that a folded [`PortfolioOptimisersCovariance`](@ref) holds.

This method makes the estimate from the fold by composition. It is `cov(ce)` or `cor(ce)` with no data. `ce.ce` returns its own folded matrix. Then the method applies `ce.mp` to that matrix from the shape of the sample. [`effective_observation_count`](@ref) reads the effective number of folded observations from the inner state. That number is the same count that the batch fit reads from [`processing_observation_count`](@ref), so the substitution is an identity and not an approximation. This method returns the same result as a batch fit over the same observations. A windowed `ce.ce` under a [`SeedWindow`](@ref) counts the rows that its window kept on both routes.

The method reads the count only when [`matrix_processing_reads_count`](@ref) answers `true`, which is when `ce.mp` denoises. So the default `mp`, which only repairs the matrix, works over an inner state that records no count.

If the matrix of the inner estimator is immutable, the method copies it, because the processing writes in place. The matrix methods of this file do the same.

# Algorithm

 1. Read the folded matrix of the inner estimator with the one-argument `Statistics.cov` or `Statistics.cor`.
 2. Copy it into a `Matrix` when it is immutable.
 3. Take `T` from [`effective_observation_count`](@ref) when [`matrix_processing_reads_count`](@ref) answers `true`, and `nothing` otherwise.
 4. Apply `ce.mp` in place through the shape method of [`matrix_processing_block!`](@ref), with `T` and with `N` from the matrix. The method uses the block form, because a fold over a changing universe returns `NaN` for an asset outside the Coverage Universe. The [`AssetPanel`](@ref) methods of this file do the same. A complete matrix costs nothing more.
 5. Return the matrix.

# Arguments

  - $(arg_dict[:ce])
  - `kwargs...`: More keyword arguments for `ce.ce`.

# Validation

  - `ce.ce` holds a partial-fit state. An `ArgumentError` is thrown otherwise.
  - `ce.mp` runs from the shape of the sample, as [`assert_shape_only_matrix_processing`](@ref) states. An `ArgumentError` is thrown otherwise.
  - When `ce.mp` reads the count, the state of `ce.ce` records one, as [`effective_observation_count`](@ref) states. An `ArgumentError` is thrown otherwise.

# Returns

  - `sigma::MatNum`: The processed covariance matrix, or the processed correlation matrix `rho`.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`partial_fit!`](@ref)
  - [`effective_observation_count`](@ref)
  - [`observation_count`](@ref)
  - [`matrix_processing_reads_count`](@ref)
  - [`matrix_processing!`](@ref)
"""
function Statistics.cov(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing}; kwargs...)
    sigma = Statistics.cov(ce.ce; kwargs...)
    if !ismutable(sigma)
        sigma = Matrix(sigma)
    end
    # The count is read only when a step reads it, so the default `mp` works over a state
    # that records no count. It reads the keywords of the read of `ce.ce`.
    T = if matrix_processing_reads_count(ce.mp)
        denoiser_observation_law(ce.mp, ce.ce; kwargs...)
    else
        nothing
    end
    matrix_processing_block!(ce.mp, sigma, T, size(sigma, 1); kwargs...)
    return sigma
end
function Statistics.cor(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing}; kwargs...)
    rho = Statistics.cor(ce.ce; kwargs...)
    if !ismutable(rho)
        rho = Matrix(rho)
    end
    T = if matrix_processing_reads_count(ce.mp)
        denoiser_observation_law(ce.mp, ce.ce; kwargs...)
    else
        nothing
    end
    matrix_processing_block!(ce.mp, rho, T, size(rho, 1); kwargs...)
    return rho
end
"""
    Statistics.cov(ce::PortfolioOptimisersCovariance{<:Any, <:Any, <:SampleBufferState})
    Statistics.cor(ce::PortfolioOptimisersCovariance{<:Any, <:Any, <:SampleBufferState})

Reads the covariance or the correlation of a buffered [`PortfolioOptimisersCovariance`](@ref) from a new fit over its buffer.

This method makes the estimate on the buffer route. [`Online`](@ref) seeds this route, and an `mp.alg` that reads the values of the sample needs it. The method runs the batch verb over the observations that the buffer kept, so it returns the same result as a batch fit over those rows, with `mp.alg`.

# Arguments

  - $(arg_dict[:ce])

# Validation

  - `ce` holds a [`SampleBufferState`](@ref). An `ArgumentError` is thrown otherwise.

# Returns

  - `sigma::MatNum`: The processed covariance matrix, or the processed correlation matrix `rho`.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`SampleBufferState`](@ref)
  - [`sample_buffer`](@ref)
  - [`Online`](@ref)
"""
function Statistics.cov(ce::PortfolioOptimisersCovariance{<:Any, <:Any,
                                                          <:SampleBufferState}; kwargs...)
    return Statistics.cov(ce, partial_fit_cache(ce); kwargs...)
end
function Statistics.cor(ce::PortfolioOptimisersCovariance{<:Any, <:Any,
                                                          <:SampleBufferState}; kwargs...)
    return Statistics.cor(ce, partial_fit_cache(ce); kwargs...)
end

"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answers whether [`partial_fit!`](@ref) folds a [`PortfolioOptimisersCovariance`](@ref).

The composite folds by composition, so it folds exactly when the inner estimator folds and `mp` runs from the shape of the sample, as [`supports_shape_processing`](@ref) states. A [`MatrixProcessing`](@ref) passes when its `alg` reads no value of the sample, as [`reads_sample_values`](@ref) states. A matrix processing estimator of the caller never passes. A composite that a wrapper gave a buffer folds in all cases. This is the default buffer route of [`supports_partial_fit`](@ref), and it is the only route that lets an `mp.alg` that reads the values of the sample run online.

# Arguments

  - $(arg_dict[:ce])

# Returns

  - `folds::Bool`: `true` when [`partial_fit!`](@ref) folds this composite.

# Related

  - [`supports_partial_fit`](@ref)
  - [`PortfolioOptimisersCovariance`](@ref)
  - [`assert_shape_only_matrix_processing`](@ref)
"""
function supports_partial_fit(ce::PortfolioOptimisersCovariance)
    return isa(ce.cache, SampleBufferState) ||
           (supports_shape_processing(ce.mp) && supports_partial_fit(ce.ce))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

[`PortfolioOptimisersCovariance`](@ref) method of [`observation_count`](@ref), for a composite whose own `cache` is `nothing`.

The composite then folds through `ce.ce` and keeps no state of its own, so the method reads the count of `ce.ce`. A composite whose `cache` holds a [`SampleBufferState`](@ref) reads the count of its buffer through the generic method instead.

# Arguments

  - $(arg_dict[:ce])

# Validation

  - `ce.ce` holds a partial-fit state with a count, as [`observation_count`](@ref) states. An `ArgumentError` is thrown otherwise.

# Returns

  - `n::Integer`: The number of observations that `ce.ce` folded.

# Related

  - [`observation_count`](@ref)
  - [`PortfolioOptimisersCovariance`](@ref)
"""
function observation_count(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing})
    return observation_count(ce.ce)
end
# The composite passes `X` to `ce.ce` without change, and with no state of its own it folds
# through `ce.ce`, so both forms read `ce.ce`. A nested composite then reads the innermost
# weights.
function effective_observation_count(ce::PortfolioOptimisersCovariance, X::MatNum;
                                     kwargs...)
    return effective_observation_count(ce.ce, X; kwargs...)
end
function effective_observation_count(ce::PortfolioOptimisersCovariance{<:Any, <:Any,
                                                                       Nothing}; kwargs...)
    return effective_observation_count(ce.ce; kwargs...)
end
function observation_law(ce::PortfolioOptimisersCovariance, X::MatNum; kwargs...)
    return observation_law(ce.ce, X; kwargs...)
end
function observation_law(ce::PortfolioOptimisersCovariance{<:Any, <:Any, Nothing};
                         kwargs...)
    return observation_law(ce.ce; kwargs...)
end
# The repair, the denoising and the detoning of `MatrixProcessing` act on the fitted matrix and
# drop no observation, so the variance of the composite counts the observations of `ce.ce`. An
# `alg` step that reads no value of the sample, as `reads_sample_values` states, also acts on
# the fitted matrix alone. An `alg` step that reads the sample itself can give a matrix that
# does not rest on the observations that `ce.ce` counts, so a composite with one states no count.
function variance_count(ce::PortfolioOptimisersCovariance{<:Any, <:MatrixProcessing},
                        X::MatNum, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return reads_sample_values(ce.mp.alg) ? nothing : variance_count(ce.ce, X, amsk)
end

export PortfolioOptimisersCovariance
public fold_mask_keywords
