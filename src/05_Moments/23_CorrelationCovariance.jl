"""
$(DocStringExtensions.TYPEDEF)

Returns the correlation matrix of the wrapped estimator from both `cov` and `cor`.

Use it where a caller needs a covariance estimator but the computation needs the correlation matrix. A clustering distance is an example, because it reads a matrix that has no scale.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CorrelationCovariance(;
        ce::StatsBase.CovarianceEstimator = Covariance(),
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> CorrelationCovariance

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:ce_cov])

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
julia> CorrelationCovariance()
CorrelationCovariance
  ce ┼ Covariance
     │          me ┼ SimpleExpectedReturns
     │             │   w ┴ nothing
     │          ce ┼ GeneralCovariance
     │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
     │             │    w ┴ nothing
     │   deviation ┼ FullDeviation()
     │           w ┴ nothing
```

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`Covariance`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
"""
@propagatable @concrete struct CorrelationCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:ce])
    """
    @fprop @vprop ce
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function CorrelationCovariance(ce::StatsBase.CovarianceEstimator,
                                   cache::Option{<:AbstractPartialFitState})
        assert_covariance_estimator(ce, :ce)
        return new{typeof(ce), typeof(cache)}(ce, cache)
    end
end
function CorrelationCovariance(; ce::StatsBase.CovarianceEstimator = Covariance(),
                               cache::Option{<:AbstractPartialFitState} = nothing)::CorrelationCovariance
    return CorrelationCovariance(ce, cache)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`CorrelationCovariance`](@ref) except `cache`.

A `cache` holds the state of an incremental fit. That state is not part of the configuration, and it prints under the estimator at each site that renders the estimator. Set `set_show_nothing_fields!(:CorrelationCovariance, true)` to render it.

# Arguments

  - `::CorrelationCovariance`: The correlation covariance estimator. The method reads only its type.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:ce,)`.

# Related

  - [`CorrelationCovariance`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
show_fields(::CorrelationCovariance) = (:ce,)
"""
    Statistics.cov(ce::CorrelationCovariance, X::MatNum; dims::Int = 1,
                   kwargs...)

Compute the correlation matrix with the wrapped estimator, and return it as the covariance matrix.

Use this method where a context accepts a covariance estimator but needs a correlation matrix.

# Algorithm

 1. Call `Statistics.cor(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)` and return its result.

The returned matrix has a unit diagonal. A caller that reads the diagonal as variances reads ones.

# Arguments

  - `ce`: The correlation covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the wrapped estimator.

# Returns

  - $(ret_dict[:rho])

# Related

  - [`CorrelationCovariance`](@ref)
  - [`cor(ce::CorrelationCovariance, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cov(ce::CorrelationCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return Statistics.cor(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
"""
    gap_fill_value(ce::CorrelationCovariance) -> Number

Return the gap fill value of `ce.ce`, because the estimator passes the sample and its keywords to `ce.ce` without change.

The estimator reads no cell of the sample. It calls `Statistics.cor` on `ce.ce` and returns the result, so `ce.ce` alone decides what a gap does to the result.

# Arguments

  - `ce`: The correlation covariance estimator.

# Returns

  - `fv::Number`: [`gap_fill_value`](@ref) of `ce.ce`.

# Related

  - [`CorrelationCovariance`](@ref)
  - [`gap_fill_value`](@ref)
"""
function gap_fill_value(ce::CorrelationCovariance)
    return gap_fill_value(ce.ce)
end
"""
    Statistics.cor(ce::CorrelationCovariance, X::MatNum; dims::Int = 1,
                   kwargs...)

Compute the correlation matrix with the wrapped estimator.

# Algorithm

 1. Call `Statistics.cor(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)` and return its result.

`cov` and `cor` on a [`CorrelationCovariance`](@ref) return the same matrix.

# Arguments

  - `ce`: The correlation covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the wrapped estimator.

# Returns

  - $(ret_dict[:rho])

# Related

  - [`CorrelationCovariance`](@ref)
  - [`cov(ce::CorrelationCovariance, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cor(ce::CorrelationCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return Statistics.cor(library_covariance_estimator(ce.ce), X; dims = dims, kwargs...)
end
"""
    Statistics.cov(ce::CorrelationCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...) -> MatNum
    Statistics.cor(ce::CorrelationCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                   dims::Int = 1, kwargs...) -> MatNum

Compute the correlation matrix with the wrapped estimator over an Asset Panel, and return it.

The estimator gives the sample, the panel and the keywords to `ce.ce`, and `ce.ce` alone decides what a gap does. A mask-aware `ce.ce` reads the window itself, and a windowed one cuts the panel to its window. A plain one reduces the window to its Coverage Universe. The reduce-and-expand root of the verb reduces the window for every `ce.ce`, so this method overrides it.

# Algorithm

 1. Call `Statistics.cor(library_covariance_estimator(ce.ce), X, pnl; dims = dims, kwargs...)` and return its result.

# Arguments

  - `ce`: The correlation covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments for the wrapped estimator.

# Returns

  - `rho::MatNum`: The correlation matrix on the full asset universe, `NaN` outside the assets that `ce.ce` fits.

# Related

  - [`CorrelationCovariance`](@ref)
  - [`cor(ce::CorrelationCovariance, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`reads_active_mask`](@ref)
"""
function Statistics.cov(ce::CorrelationCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return Statistics.cor(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                          kwargs...)
end
function Statistics.cor(ce::CorrelationCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return Statistics.cor(library_covariance_estimator(ce.ce), X, pnl; dims = dims,
                          kwargs...)
end
# The estimator passes `X`, the panel and the keywords to `ce.ce` without change, so `ce.ce`
# answers each question about a gap, a window or a mask.
function reads_active_mask(ce::CorrelationCovariance)
    return reads_active_mask(ce.ce)
end
function reduces_each_window(ce::CorrelationCovariance)
    return reduces_each_window(ce.ce)
end
function covers_an_asset(ce::CorrelationCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         kwargs...)
    return fits_a_correlation(library_covariance_estimator(ce.ce), X, pnl; kwargs...)
end
function fold_mask_keywords(ce::CorrelationCovariance, amsk, emsk)
    return fold_mask_keywords(ce.ce, amsk, emsk)
end
# The estimator passes `X` to `ce.ce` without change, so the count is the count of `ce.ce`.
function effective_observation_count(ce::CorrelationCovariance, X::MatNum; kwargs...)
    return effective_observation_count(ce.ce, X; kwargs...)
end
function observation_law(ce::CorrelationCovariance, X::MatNum; kwargs...)
    return observation_law(ce.ce, X; kwargs...)
end

export CorrelationCovariance
