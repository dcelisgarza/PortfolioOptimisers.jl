"""
$(DocStringExtensions.TYPEDEF)

Keep the variances of a covariance estimator, and keep each correlation whose magnitude is above a threshold.

The residuals of a factor model are close to independent, so most of their sample correlations are noise about zero. A hard threshold writes a zero in place of each small correlation, and leaves each large one as it is. A thresholded matrix can lose a positive eigenvalue, so the estimator repairs it.

The threshold reads one pair at a time. A pair of a group can thus fall below it while the other pairs of the group stay. [`BlockDiagonalCovariance`](@ref) keeps whole groups instead.

# Mathematical definition

```math
\\begin{align}
\\rho_{ij} &= \\frac{\\hat{\\Sigma}_{ij}}{\\hat{\\sigma}_{i}\\, \\hat{\\sigma}_{j}}\\,, \\\\
\\Sigma_{ij} &= \\begin{cases}
    \\hat{\\sigma}^{2}_{i} & i = j\\,, \\\\
    \\hat{\\Sigma}_{ij} \\, \\mathbb{1}\\left[\\lvert \\rho_{ij} \\rvert > \\tau\\right] & i \\neq j\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\Sigma_{ij}``: Entry of the estimate before the repair of `pdm`.
  - ``\\hat{\\Sigma}_{ij}``: Entry of the covariance of the inner estimator `ce`.
  - ``\\hat{\\sigma}^{2}_{i}``: Variance of asset ``i`` under the inner estimator.
  - ``\\rho_{ij}``: Correlation of assets ``i`` and ``j``. The indicator is ``0`` when ``\\rho_{ij}`` is not finite.
  - ``\\tau``: The threshold `t`. At ``\\tau = 0`` every finite correlation stays, and at ``\\tau = 1`` none does.

An asset with no finite variance keeps the row that `ce` gives it. A pair of two assets of finite variance with no finite correlation takes zero.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    ThresholdedCovariance(;
        ce::StatsBase.CovarianceEstimator = ExpWeightedCovariance(),
        t::Number = 0.0,
        pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(;
            alg = ClippedNearestCorrelation()),
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> ThresholdedCovariance

Keywords correspond to the struct's fields. The default `t = 0.0` cuts no correlation, so `ThresholdedCovariance(; ce)` only repairs the matrix of `ce`. State a `t` to cut: no one value serves each sample, because the sampling error of a correlation falls with the number of observations.

## Validation

  - $(val_dict[:ce_cov])
  - `0 <= t <= 1`.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ce`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ce`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

Assets 1 and 2 share a factor. Asset 3 has a small correlation with each of them.

```jldoctest
julia> t = 1:60;

julia> f = sin.(t);

julia> X = 0.01 * [f .+ 0.1 * cos.(7t) f .+ 0.1 * sin.(5t) cos.(3t)];

julia> iszero.(cov(ThresholdedCovariance(; t = 0.5), X))
3×3 BitMatrix:
 0  0  1
 0  0  1
 1  1  0
```

# Related

  - [`BlockDiagonalCovariance`](@ref)
  - [`GeodesicShrinkageCovariance`](@ref)
  - [`ExpWeightedCovariance`](@ref)
  - [`PositiveDefinite`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
"""
@propagatable @concrete struct ThresholdedCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:ce]) Its variances are the variances of the result.
    """
    @fprop @vprop ce
    """
    Correlation threshold, in `[0, 1]`. The estimator keeps each correlation whose magnitude is above it, and sets each other one to zero. At zero, the default, it cuts nothing.
    """
    t
    """
    $(field_dict[:opdm]) It repairs the matrix after the threshold, over the assets with a finite variance. `nothing` skips the repair, and the result can then be indefinite.
    """
    pdm
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function ThresholdedCovariance(ce::StatsBase.CovarianceEstimator, t::Number,
                                   pdm::Option{<:AbstractPositiveDefiniteEstimator},
                                   cache::Option{<:AbstractPartialFitState})
        assert_covariance_estimator(ce, :ce)
        assert_closed_unit_interval(t, :t)
        return new{typeof(ce), typeof(t), typeof(pdm), typeof(cache)}(ce, t, pdm, cache)
    end
end
function ThresholdedCovariance(;
                               ce::StatsBase.CovarianceEstimator = ExpWeightedCovariance(),
                               t::Number = 0.0,
                               pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(;
                                                                                                   alg = ClippedNearestCorrelation()),
                               cache::Option{<:AbstractPartialFitState} = nothing)::ThresholdedCovariance
    return ThresholdedCovariance(ce, t, pdm, cache)
end
"""
    show_fields(ce::ThresholdedCovariance)

Return the fields that the printer shows: each field but the partial-fit state.

The state is a value of one sample, and not a part of the configuration.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:ce, :t, :pdm)`.

# Related

  - [`@define_pretty_show`](@ref)
  - [`ThresholdedCovariance`](@ref)
"""
show_fields(::ThresholdedCovariance) = (:ce, :t, :pdm)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Set each small correlation of a covariance matrix to zero, in place.

# Algorithm

For each pair of two assets of finite variance:

 1. Take the correlation from the lower triangle of `sigma`, clamped to the closed interval from minus one to one.
 2. Keep the entry of the lower triangle when the magnitude of the correlation is above `t`. Take zero otherwise, and for a correlation that is not finite.
 3. Write the value to the two sides of the diagonal, so that these pairs are symmetric to the last bit.

The diagonal stays, and so does each pair with an asset of no finite variance.

# Arguments

  - `sigma`: The covariance, `assets × assets`, mutated in place.
  - `t`: The correlation threshold.

# Returns

  - `sigma::MatNum`: The same matrix.

# Related

  - [`ThresholdedCovariance`](@ref)
  - [`repair_finite_block!`](@ref)
"""
function threshold_correlations!(sigma::MatNum, t::Number)::MatNum
    s = sqrt.(LinearAlgebra.diag(sigma))
    o = one(eltype(s))
    for j in axes(sigma, 2), i in (j + 1):size(sigma, 1)
        if isfinite(s[i]) && isfinite(s[j])
            c = sigma[i, j]
            kept = abs(clamp(c / (s[i] * s[j]), -o, o)) > t
            sigma[i, j] = sigma[j, i] = ifelse(kept, c, zero(c))
        end
    end
    return sigma
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Repair the block of a covariance matrix over the assets with a finite variance, in place.

An asset with no finite variance has no finite row, and no repair reads one. Such rows and columns stay as they are.

# Arguments

  - `pdm`: Positive definite matrix estimator, or `nothing` for no repair.
  - `sigma`: The covariance, `assets × assets`, mutated in place. Each pair of two assets of finite variance is finite.

# Returns

  - `sigma::MatNum`: The same matrix.

# Related

  - [`posdef!`](@ref)
  - [`ThresholdedCovariance`](@ref)
"""
function repair_finite_block!(pdm::Option{<:AbstractPositiveDefiniteEstimator},
                              sigma::MatNum)::MatNum
    idx = findall(isfinite, LinearAlgebra.diag(sigma))
    if !isempty(idx)
        block = sigma[idx, idx]
        posdef!(pdm, block)
        sigma[idx, idx] = block
    end
    return sigma
end
"""
    Statistics.cov(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...) -> MatNum
    Statistics.cov(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...) -> MatNum
    Statistics.cov(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}; kwargs...) -> MatNum

Compute the thresholded covariance of the returns.

The method with no data reads the folded matrix of `ce.ce`, so it gives the batch fit over the same observations.

# Algorithm

 1. Compute the covariance of `ce.ce` over the same returns, with the panel when the call has one, or read it from the state of `ce.ce`. The call turns the returns and the keywords to `observations × assets` first. With no panel it names no `dims`, so `ce.ce` can be an estimator whose `cov` takes the matrix alone.
 2. Set each small correlation to zero with [`threshold_correlations!`](@ref).
 3. Repair the block of the assets with a finite variance under `ce.pdm`, with [`repair_finite_block!`](@ref).

# Arguments

  - `ce`: The threshold estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords of the inner estimator, such as `active_mask`.

# Validation

  - With no data, `ce.ce` holds a partial-fit state. `cov(ce.ce)` throws an `ArgumentError` otherwise.

# Returns

  - `sigma::MatNum`: Covariance matrix, `assets × assets`. Its diagonal is the diagonal of the covariance of `ce.ce`, up to the rounding of a repair.

# Examples

The default threshold of zero keeps every correlation. This matrix is positive definite, so the repair does not move it.

```jldoctest
julia> X = 0.01 * [sin.(1:60) cos.(1:60) sin.(2:61)];

julia> cov(ThresholdedCovariance(; ce = Covariance()), X) ≈ cov(Covariance(), X)
true
```

# Related

  - [`ThresholdedCovariance`](@ref)
  - [`dims_oriented`](@ref)
  - [`dims_oriented_keywords`](@ref)
"""
function Statistics.cov(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce),
                                  dims_oriented(dims, X);
                                  dims_oriented_keywords(dims; kwargs...)...))
    return repair_finite_block!(ce.pdm, threshold_correlations!(sigma, ce.t))
end
function Statistics.cov(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    sigma = Matrix(Statistics.cov(library_covariance_estimator(ce.ce),
                                  dims_oriented(dims, X), pnl; dims = 1,
                                  dims_oriented_keywords(dims; kwargs...)...))
    return repair_finite_block!(ce.pdm, threshold_correlations!(sigma, ce.t))
end
function Statistics.cov(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}; kwargs...)
    sigma = Matrix(Statistics.cov(ce.ce; kwargs...))
    return repair_finite_block!(ce.pdm, threshold_correlations!(sigma, ce.t))
end
"""
    Statistics.cor(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...) -> MatNum
    Statistics.cor(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...) -> MatNum
    Statistics.cor(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}; kwargs...) -> MatNum

Compute the thresholded correlation of the returns.

It is the correlation of the matrix that `cov` returns. An asset of zero variance has `NaN` on its diagonal, see [`cov2cor_nan!`](@ref).

# Arguments

  - `ce`: The threshold estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords of `cov`.

# Returns

  - `rho::MatNum`: Correlation matrix, `assets × assets`.

# Related

  - [`ThresholdedCovariance`](@ref)
  - [`cov2cor_nan!`](@ref)
"""
function Statistics.cor(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return cov2cor_nan!(Statistics.cov(ce, X; dims = dims, kwargs...))
end
function Statistics.cor(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return cov2cor_nan!(Statistics.cov(ce, X, pnl; dims = dims, kwargs...))
end
function Statistics.cor(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}; kwargs...)
    return cov2cor_nan!(Statistics.cov(ce; kwargs...))
end
"""
    Statistics.var(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
    Statistics.var(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    Statistics.std(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
    Statistics.std(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    variance_series(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
    variance_series(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)

Return the variances of the inner estimator, which the threshold estimator keeps.

No threshold and no repair changes a variance, so the methods threshold no matrix.

# Arguments

  - `ce`: The threshold estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords of the inner estimator, such as `active_mask`.

# Returns

  - `val::ArrNum`: The variances, the standard deviations or the variance series of `ce.ce`, in the shape that its method gives.

# Related

  - [`ThresholdedCovariance`](@ref)
  - [`variance_series`](@ref)
"""
function Statistics.var(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return Statistics.var(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
function Statistics.var(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return Statistics.var(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                          kwargs...)
end
function Statistics.std(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return Statistics.std(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
function Statistics.std(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return Statistics.std(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                          kwargs...)
end
function variance_series(ce::ThresholdedCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return variance_series(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
function variance_series(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, kwargs...)
    return variance_series(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                           kwargs...)
end
"""
    partial_fit!(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}, X::MatNum;
                 dims::Int = 1, kwargs...) -> ThresholdedCovariance
    partial_fit!(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}, x::VecNum;
                 kwargs...) -> ThresholdedCovariance

Fold observations into a [`ThresholdedCovariance`](@ref) by a fold of `ce.ce`.

The threshold reads the matrix of `ce.ce` and no observation, so the estimator keeps no state of its own, and it folds when `ce.ce` folds. `cov(ce)` with no data applies the threshold to the folded matrix.

An estimator whose `cache` holds a [`SampleBufferState`](@ref), which [`Online`](@ref) seeds, takes the buffering fold of [`partial_fit!`](@ref) instead.

# Arguments

  - `ce`: The threshold estimator, with no state in its own `cache`.
  - $(arg_dict[:X])
  - `x`: One observation, whose entries are the assets.
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords of the fold of `ce.ce`.

# Returns

  - `ce::ThresholdedCovariance`: A new estimator, whose `ce.ce` holds the state after the last observation.

# Related

  - [`ThresholdedCovariance`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit!(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}, X::MatNum;
                      dims::Int = 1, kwargs...)
    inner = partial_fit!(ce.ce, X; dims = dims, kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
function partial_fit!(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}, x::VecNum;
                      kwargs...)
    inner = partial_fit!(ce.ce, x; kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
# The estimator keeps no state of its own, so `ce.ce` takes the Spare State.
function fold_spare(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}, spare,
                    X::VecNum_MatNum; kwargs...)
    inner = fold_spare(ce.ce, spare_field(spare_as(typeof(ce), spare), :ce), X; kwargs...)
    return inner === ce.ce ? ce : rebuild_struct(ce, (; ce = inner))
end
# The threshold estimator gives the returns and the keywords to `ce.ce` with no change, so
# each answer about the sample is the answer of `ce.ce`. Each verb documents its methods.
function supports_partial_fit(ce::ThresholdedCovariance)
    return isa(ce.cache, SampleBufferState) || supports_partial_fit(ce.ce)
end
function reduces_each_window(ce::ThresholdedCovariance)
    return reduces_each_window(ce.ce)
end
function covers_an_asset(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         kwargs...)
    return covers_an_asset(library_covariance_estimator(ce.ce), X, pnl; kwargs...)
end
function fits_a_variance(ce::ThresholdedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         kwargs...)
    return fits_a_variance(library_covariance_estimator(ce.ce), X, pnl; kwargs...)
end
function gap_fill_value(ce::ThresholdedCovariance)
    return gap_fill_value(ce.ce)
end
function reads_active_mask(ce::ThresholdedCovariance)
    return reads_active_mask(ce.ce)
end
function restarts_history(ce::ThresholdedCovariance)
    return restarts_history(ce.ce)
end
function fold_mask_keywords(ce::ThresholdedCovariance, amsk, emsk)
    return fold_mask_keywords(ce.ce, amsk, emsk)
end
function coverage_floor(ce::ThresholdedCovariance)
    return coverage_floor(ce.ce)
end
function assert_mask_aware_variance(ce::ThresholdedCovariance,
                                    beta_min_obs::Integer)::Nothing
    return assert_mask_aware_variance(ce.ce, beta_min_obs)
end
function fits_correlation(ce::ThresholdedCovariance)
    return fits_correlation(ce.ce)
end
function standardisation_mean(ce::ThresholdedCovariance, w::Option{<:ObsWeights})
    return standardisation_mean(ce.ce, w)
end
function assert_centre_rows(ce::ThresholdedCovariance, X::MatNum, dims::Int, off_hull::Bool)
    return assert_centre_rows(ce.ce, X, dims, off_hull)
end
function fixed_centre_rows_message(ce::ThresholdedCovariance, X::MatNum,
                                   pnl::Option{<:AssetPanel},
                                   active_mask::Option{<:AbstractMatrix{<:Bool}},
                                   off_hull::Bool)
    return fixed_centre_rows_message(ce.ce, X, pnl, active_mask, off_hull)
end
function variance_count(ce::ThresholdedCovariance, X::MatNum,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return variance_count(ce.ce, X, amsk)
end
function observation_count(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing})
    return observation_count(ce.ce)
end
function effective_observation_count(ce::ThresholdedCovariance, X::MatNum; kwargs...)
    return effective_observation_count(ce.ce, X; kwargs...)
end
function effective_observation_count(ce::ThresholdedCovariance{<:Any, <:Any, <:Any,
                                                               Nothing}; kwargs...)
    return effective_observation_count(ce.ce; kwargs...)
end
function observation_law(ce::ThresholdedCovariance, X::MatNum; kwargs...)
    return observation_law(ce.ce, X; kwargs...)
end
function observation_law(ce::ThresholdedCovariance{<:Any, <:Any, <:Any, Nothing}; kwargs...)
    return observation_law(ce.ce; kwargs...)
end
# `fitted_centre_estimator` documents the rule.
function fitted_centre_estimator(ce::ThresholdedCovariance, ddof::Integer)
    inner = fitted_centre_estimator(ce.ce, ddof)
    return typeof(inner) === typeof(ce.ce) ? ce : rebuild_struct(ce, (; ce = inner))
end
# `robust_fit_keywords` documents every method.
function robust_fit_keywords(ce::ThresholdedCovariance)
    return robust_fit_keywords(ce.ce)
end

export ThresholdedCovariance
