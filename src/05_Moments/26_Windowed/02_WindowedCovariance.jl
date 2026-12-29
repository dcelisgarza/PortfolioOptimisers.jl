@windowed_estimator WindowedCovariance <: AbstractCovarianceEstimator begin
    ce::StatsBase.CovarianceEstimator = PortfolioOptimisersCovariance()
    noun = "Covariance"
    forward = [Statistics.cov(::MatNum; mean) => :sigma,
               Statistics.cor(::MatNum; mean) => :rho,
               Statistics.var(::MatNum; mean) => :vararr,
               Statistics.std(::MatNum; mean) => :stdarr]
    doctest = """
    julia> WindowedCovariance()
    WindowedCovariance
          ce ┼ PortfolioOptimisersCovariance
             │   ce ┼ Covariance
             │      │          me ┼ SimpleExpectedReturns
             │      │             │   w ┴ nothing
             │      │          ce ┼ GeneralCovariance
             │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
             │      │             │    w ┴ nothing
             │      │   deviation ┼ FullDeviation()
             │      │           w ┴ nothing
             │   mp ┼ MatrixProcessing
             │      │      pdm ┼ PositiveDefinite
             │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
             │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
             │      │       dn ┼ nothing
             │      │       dt ┼ nothing
             │      │   custom ┼ nothing
             │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
           w ┼ nothing
      window ┼ nothing
        rule ┴ RollingWindow()
    """
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the point-in-time variance series of a windowed covariance estimator.

Row `t` is the fit of the estimator on the observations `1` to `t`. The estimator keeps the last observations of its window among them, so the window rolls with `t`, and the last row equals the batch fit. Before the window is full, row `t` keeps every observation from `1` to `t`. [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref) states the rule.

A prior calls this method with the `amsk` and `emsk` keywords, and each fit cuts them to its own rows.

# Arguments

  - `ce`: Windowed covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords passed to the inner estimator. The two universe masks are cut to the rows of each fit.

# Validation

  - $(val_dict[:dims])

# Returns

  - `val::Matrix{<:Number}`: Variance series, shaped as `(T, N)` if `dims == 1` or `(N, T)` if `dims == 2`.

# Related

  - [`WindowedCovariance`](@ref)
  - [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref)
  - [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function variance_series(ce::WindowedCovariance, X::MatNum; dims::Int = 1, kwargs...)
    return variance_series(ce.ce, ce.w, ce.window, X, nothing; dims = dims, kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the point-in-time variance series of a windowed covariance estimator from an Asset Panel.

Row `t` is the fit of the estimator on the observations `1` to `t` of the returns and of the panel, as in [`variance_series(ce::WindowedCovariance, X::MatNum; dims::Int = 1, kwargs...)`](@ref). Each fit gives the inner estimator the panel over its own rows, so a mask-aware inner estimator reads the active mask of the window, and a plain one reduces to the Coverage Universe of the window.

# Arguments

  - `ce`: Windowed covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords passed to the inner estimator.

# Validation

  - $(val_dict[:dims])

# Returns

  - `val::Matrix{<:Number}`: Variance series, shaped as `(T, N)` if `dims == 1` or `(N, T)` if `dims == 2`.

# Related

  - [`WindowedCovariance`](@ref)
  - [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref)
  - [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function variance_series(ce::WindowedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, kwargs...)
    return variance_series(ce.ce, ce.w, ce.window, X, pnl; dims = dims, kwargs...)
end
# With no panel, a window drops an asset at its gap, as the panel method of `var` does.
function variance_series(ce::WindowedCovariance, X::MatNum, ::Nothing; dims::Int = 1,
                         kwargs...)
    return variance_series(ce.ce, ce.w, ce.window, X, nothing; dims = dims,
                           series_row = panel_series_row, kwargs...)
end
"""
    gap_fill_value(ce::WindowedCovariance) -> Number

Return the gap fill value of `ce.ce`, because the estimator passes the rows of its window and their masks to `ce.ce` without change.

The window selects observations and reads no cell of them, so `ce.ce` alone decides what a gap inside the window does to the result. A gap outside the window reaches no fit. A windowed estimator over a gap-aware estimator is gap-aware, and one over a plain estimator is not.

# Arguments

  - `ce`: The windowed covariance estimator.

# Returns

  - `fv::Number`: [`gap_fill_value`](@ref) of `ce.ce`.

# Related

  - [`WindowedCovariance`](@ref)
  - [`gap_fill_value`](@ref)
"""
function gap_fill_value(ce::WindowedCovariance)
    return gap_fill_value(ce.ce)
end
# The inner count reads the keywords of the inner fit: `mean`, `iv`, and the two masks cut to the
# window. The fit takes `mean` by name, so the window does not read it.
function effective_observation_count(ce::WindowedCovariance, X::MatNum; mean = nothing,
                                     kwargs...)
    inner, Xw, iv, kw = windowed_preamble(ce.ce, ce.w, ce.window, X; kwargs...)
    return effective_observation_count(inner, Xw; mean = mean, iv = iv, kw...)
end
function observation_law(ce::WindowedCovariance, X::MatNum; mean = nothing, kwargs...)
    inner, Xw, iv, kw = windowed_preamble(ce.ce, ce.w, ce.window, X; kwargs...)
    return observation_law(inner, Xw; mean = mean, iv = iv, kw...)
end
# Under a seed window the inner estimator holds the state of the fold, so it states the law.
function observation_law(ce::WindowedCovariance{<:Any, <:Any, <:Any, <:SeedWindow};
                         kwargs...)
    return observation_law(ce.ce; kwargs...)
end
# The variance of the wrapper is the variance of the inner estimator on the window, as the method
# of `WindowedVariance` reads it.
function variance_count(ce::WindowedCovariance, X::MatNum,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    inner, Xw, _ = windowed_preamble(ce.ce, ce.w, ce.window, X)
    return variance_count(inner, Xw, windowed_rows(amsk, get_window(ce.window, X, 1), 1))
end
# The forecast is about the centre of the inner estimator over the rows of the window.
# The fit takes `mean` by name, so the window does not read it.
# `forecast_location` documents every method.
function forecast_location(ce::WindowedCovariance, X::MatNum; dims::Int = 1, mean = nothing,
                           kwargs...)
    inner, X, iv, kw = windowed_preamble(ce.ce, ce.w, ce.window, X; dims = dims, kwargs...)
    return forecast_location(inner, X; dims = dims, mean = mean, iv = iv, kw...)
end
function forecast_location(ce::WindowedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                           dims::Int = 1, mean = nothing, kwargs...)
    pnl = windowed_panel(pnl, get_window(ce.window, X, dims), X, dims)
    inner, X, iv, kw = windowed_preamble(ce.ce, ce.w, ce.window, X; dims = dims, kwargs...)
    return forecast_location(inner, X, pnl; dims = dims, mean = mean, iv = iv, kw...)
end
# Under a seed window the inner estimator holds the state of the fold.
function forecast_location(ce::WindowedCovariance{<:Any, <:Any, <:Any, <:SeedWindow};
                           kwargs...)
    return forecast_location(ce, ce.cache; kwargs...)
end
function forecast_location(ce::WindowedCovariance{<:Any, <:Any, <:Any, <:SeedWindow},
                           ::Nothing; kwargs...)
    return forecast_location(ce.ce; kwargs...)
end
