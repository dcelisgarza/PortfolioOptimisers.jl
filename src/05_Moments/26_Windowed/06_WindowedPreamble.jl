"""
$(DocStringExtensions.TYPEDSIGNATURES)

Cut the returns matrix, the observation weights and the per-observation arguments of a windowed moment call to its window.

A window that is an `Int` or an index vector cuts `iv`, `active_mask`, `estimation_mask`, the Exogenous Series `E` and the timestamps `ts` to the observations that it keeps in `X`. These arguments then align with the windowed returns. A `window` of `nothing` cuts nothing.

# Algorithm

 1. Check `dims` with [`assert_dims`](@ref).
 2. Resolve `window` to `win` with [`get_window`](@ref). `nothing` resolves to a `Colon`, an `Int` to the range of the last `window` observations, and an index vector to itself. When `win` is not a `Colon`, check the rows of the keywords with [`assert_keyword_rows`](@ref).
 3. Cut `X` to `win`, and resolve the observation weights `w_new` over the cut `X`, with [`moment_window_and_weights`](@ref).
 4. Make `inner`, the inner estimator of the window, with [`windowed_inner`](@ref). It holds `w_new` when the wrapper holds weights. Otherwise it holds its own weights, cut to `win`. [`library_covariance_estimator`](@ref) then wraps a covariance estimator of another package that got no weights.
 5. Cut `iv` to `win` with [`windowed_rows`](@ref).
 6. Cut the keywords with one entry for each observation in `kwargs` to `win` with [`windowed_keywords`](@ref). The result is `kw`.
 7. Return `inner`, the cut `X`, the cut `iv` and `kw`.

# Arguments

  - `est`: Inner moment estimator. The function copies it with the windowed observation weights.
  - $(arg_dict[:oow]) The function cuts it to the window before it resolves it.
  - $(arg_dict[:window]) `nothing` selects every observation.
  - $(arg_dict[:X])
  - $(arg_dict[:oiv]) The function cuts it to the window.
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords for [`moment_window_and_weights`](@ref). The function also returns them as `kw`, with the keywords of [`windowed_keywords`](@ref) cut to the window.

# Validation

  - $(val_dict[:dims])
  - Each condition that [`assert_keyword_rows`](@ref) refuses, when the window is not `nothing`.

# Returns

  - `(inner, X, iv, kw)`: The copy of `est` with the windowed weights, the windowed returns, the windowed `iv` or `nothing`, and the cut keywords.

# Related

  - [`get_window`](@ref)
  - [`moment_window_and_weights`](@ref)
  - [`factory`](@ref)
  - [`windowed_rows`](@ref)
  - [`windowed_keywords`](@ref)
  - [`@windowed_estimator`](@ref)
  - [`WindowedExpectedReturns`](@ref)
  - [`WindowedCovariance`](@ref)
  - [`WindowedVariance`](@ref)
  - [`WindowedCoskewness`](@ref)
  - [`WindowedCokurtosis`](@ref)
"""
function windowed_preamble(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt},
                           X::MatNum; iv::Option{<:MatNum} = nothing, dims::Int = 1,
                           kwargs...)
    assert_dims(dims)
    win = get_window(window, X, dims)
    # A window that keeps each row cuts nothing, so it pairs no rows.
    if !isa(win, Colon)
        assert_keyword_rows(X, dims; iv = iv, kwargs...)
    end
    X, w_new = moment_window_and_weights(X, w, win; dims = dims, kwargs...)
    inner = windowed_inner(est, w_new, win)
    if isa(inner, StatsBase.CovarianceEstimator)
        inner = library_covariance_estimator(inner)
    end
    return inner, X, windowed_rows(iv, win, dims), windowed_keywords(win, dims; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Cut the returns vector and the observation weights of a windowed moment call to its window.

This method takes no `dims`, because a vector has one axis. It takes no `iv`, because no vector method of a windowed estimator takes one.

# Algorithm

 1. Resolve `window` to `win` with [`get_window`](@ref), as the matrix method does.
 2. Cut `X` to `win`, and resolve the observation weights `w_new` over the cut `X`, with [`moment_window_and_weights`](@ref).
 3. Make `inner`, the inner estimator of the window, with [`windowed_inner`](@ref), as the matrix method does.
 4. Return `inner` and the cut `X`.

# Arguments

  - `est`: Inner moment estimator. The function copies it with the windowed observation weights.
  - $(arg_dict[:oow]) The function cuts it to the window before it resolves it.
  - $(arg_dict[:window]) `nothing` selects every observation.
  - $(arg_dict[:Xv])

# Returns

  - `(inner, X)`: The copy of `est` with the windowed weights, and the windowed returns.

# Related

  - [`get_window`](@ref)
  - [`moment_window_and_weights`](@ref)
  - [`factory`](@ref)
  - [`@windowed_estimator`](@ref)
  - [`WindowedVariance`](@ref)
"""
function windowed_preamble(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt},
                           X::VecNum)
    win = get_window(window, X)
    X, w_new = moment_window_and_weights(X, w, win)
    inner = windowed_inner(est, w_new, win)
    return inner, X
end
"""
    windowed_inner(est, w::ObsWeights, win)
    windowed_inner(est, w::Nothing, win::Colon) -> typeof(est)
    windowed_inner(est, w::Nothing, win::VecInt) -> typeof(est)

Make the inner estimator of one window of a windowed moment call, with observation weights that align with the rows of the window.

A window cuts the returns to the observations `win`. Each observation weight of the fit must then belong to one of those observations. The weights come from one of two places. The wrapper can hold them, and [`moment_window_and_weights`](@ref) cuts them to `win` as `w`. Otherwise the inner estimator can hold weights of its own, one for each observation of the full sample. A cut of the returns that does not cut those weights gives a fit whose weights do not align with its rows.

# Algorithm

The method that Julia selects is the algorithm.

 1. `w` holds weights: return `est` with `w` in each weights field, through [`factory`](@ref). The weights of the wrapper replace the weights of the inner estimator, as [`factory`](@ref) does on all other paths. A covariance estimator of another package has no weights field, so [`factory`](@ref) puts it in a [`GeneralCovariance`](@ref) that holds `w`.
 2. `w` is `nothing` and `win` is a `Colon`: return `est` unchanged, because the window keeps every observation.
 3. `w` is `nothing` and `win` is an index vector: return `est` with each of its own weights fields indexed to `win`, through [`obs_weights_view`](@ref).

Step 3 does not normalise the weights again. The fit on the window is the weighted fit on the observations `win`, with the weights that the full sample gives them. A moment estimator of the library normalises its weights over the rows that it fits, so a rescaled weight vector gives the same fit.

# Arguments

  - `est`: Inner moment estimator.
  - `w`: The observation weights of the wrapper, cut to `win`, or `nothing`.
  - `win`: The resolved window, from [`get_window`](@ref).

# Returns

  - `inner`: The inner estimator of the window.

# Related

  - [`windowed_preamble`](@ref)
  - [`obs_weights_view`](@ref)
  - [`factory`](@ref)
  - [`variance_series`](@ref)
"""
function windowed_inner(est, w::ObsWeights, ::Any)
    return factory(est, w)
end
function windowed_inner(est, ::Nothing, ::Colon)
    return est
end
function windowed_inner(est, ::Nothing, win::VecInt)
    return obs_weights_view(est, win)
end
"""
    windowed_rows(x::Nothing, win, dims::Int) -> nothing
    windowed_rows(x::AbstractArray, win::Colon, dims::Int) -> AbstractArray
    windowed_rows(x::AbstractVector, win::VecInt, dims::Int) -> SubArray
    windowed_rows(x::AbstractMatrix, win::VecInt, dims::Int) -> SubArray

Cut an array with one entry for each observation to the observations of a resolved window.

The observations of a matrix are its rows, or its columns when `dims = 2`. The implied volatility matrix `iv`, the two universe masks, the Exogenous Series and the timestamps have one entry for each observation. A window that cuts the returns must cut them too. If it does not, their rows do not align with the rows of the returns.

# Algorithm

The method that Julia selects is the algorithm.

 1. `x` is `nothing`: return `nothing`.
 2. `win` is a `Colon`: return `x` unchanged.
 3. `win` is an index vector and `x` is a vector: return a view of the entries of `x` in `win`. `dims` has no effect.
 4. `win` is an index vector and `x` is a matrix: return a view of the rows of `x` in `win`, or of its columns when `dims == 2`.

# Arguments

  - `x`: The matrix or the vector to cut, or `nothing`.
  - `win`: The resolved window, from [`get_window`](@ref).
  - $(arg_dict[:dims])

# Returns

  - `x′`: `x` over the observations of the window, or `nothing`.

# Related

  - [`windowed_preamble`](@ref)
  - [`windowed_keywords`](@ref)
  - [`get_window`](@ref)
"""
function windowed_rows(::Nothing, ::Any, ::Int)
    return nothing
end
function windowed_rows(x::AbstractArray, ::Colon, ::Int)
    return x
end
function windowed_rows(x::AbstractVector, win::VecInt, ::Int)
    return view(x, win)
end
function windowed_rows(x::AbstractMatrix, win::VecInt, dims::Int)
    return isone(dims) ? view(x, win, :) : view(x, :, win)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Cut the keywords of a windowed moment call that have one entry for each observation to the observations of a resolved window.

A mask-aware estimator, such as [`ExpWeightedCovariance`](@ref), takes an `active_mask` keyword. A regime-adjusted estimator also takes an `estimation_mask` keyword. An [`ImpliedVolatility`](@ref) takes an `iv` keyword. Each of them has the size of the returns. A [`PriorExpectedReturns`](@ref) gives the Exogenous Series `E` and the timestamps `ts` to its prior, and both have one entry for each observation. A [`BlockDiagonalCovariance`](@ref) takes a `groups` keyword, which has one entry for each observation when it holds one code for each observation and asset.

The windowed estimator cuts the returns to the window, so the function cuts these keywords with them. It passes every other keyword unchanged, and it adds no keyword that the caller did not give.

# Algorithm

 1. Read the keywords as the `NamedTuple` `kw`.
 2. Cut the entries `active_mask`, `estimation_mask`, `iv`, `E` and `ts`, and a matrix `groups`, with [`windowed_rows`](@ref). Keep every other entry.
 3. Return the entries under the names of `kw`.

# Arguments

  - `win`: The resolved window, from [`get_window`](@ref).
  - $(arg_dict[:dims])
  - `kwargs...`: The keywords of the windowed call.

# Returns

  - `kw::NamedTuple`: The keywords, with the entries of step 2 cut to the window.

# Related

  - [`windowed_preamble`](@ref)
  - [`windowed_rows`](@ref)
"""
function windowed_keywords(win, dims::Int; kwargs...)
    kw = values(kwargs)
    cut = map(keys(kw), values(kw)) do k, v
        return if k in (:active_mask, :estimation_mask, :iv, :E, :ts) ||
                  (k === :groups && isa(v, AbstractMatrix))
            windowed_rows(v, win, dims)
        else
            v
        end
    end
    return NamedTuple{keys(kw)}(cut)
end
"""
    assert_keyword_rows(X::MatNum, dims::Int; kwargs...) -> Nothing

Refuse a keyword of a moment call that does not hold one row for each observation of the returns.

A windowed fit and a variance series cut the returns and each keyword that has their rows to the same observations. These keywords are the masks, the implied volatilities `iv`, the Exogenous Series `E`, the timestamps `ts` and a matrix `groups`.

The two pair the rows by position. A keyword with more rows than the returns gives a cut of the right size, which can hold the wrong observations. No later check finds that. The function reads the observation axis alone. The estimator that reads the keyword checks the asset axis.

# Arguments

  - `X`: The returns before the cut.
  - $(arg_dict[:dims])
  - `kwargs...`: The keywords of the call, before the cut and with the orientation of `X`.

# Validation

  - Each matrix among `active_mask`, `estimation_mask`, `iv`, `E` and `groups` holds as many observations along `dims` as `X`, and so does a vector `E` or `ts`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`windowed_keywords`](@ref)
  - [`windowed_preamble`](@ref)
  - [`coverage_variance_series`](@ref)
  - [`coverage_series_frame`](@ref)
"""
function assert_keyword_rows(X::MatNum, dims::Int; kwargs...)::Nothing
    kw = values(kwargs)
    # The names are in the type of `kw`, so a call with none of these keywords checks nothing.
    names = filter(in((:active_mask, :estimation_mask, :iv, :E, :ts, :groups)), keys(kw))
    map(names, values(kw[names])) do k, v
        # A vector `groups` holds one code for each asset, and a `nothing` holds no row.
        n = if isa(v, AbstractMatrix)
            size(v, dims)
        elseif k !== :groups && isa(v, AbstractVector)
            length(v)
        else
            size(X, dims)
        end
        @argcheck(n == size(X, dims),
                  DimensionMismatch("the keyword `$k` holds one row for each observation of the returns, and the fit cuts both to the same observations, got $n observations for `$k` and $(size(X, dims)) for the returns"))
        return nothing
    end
    return nothing
end
"""
    windowed_panel(pnl::Option{<:AssetPanel}, win::Colon) -> Option{<:AssetPanel}
    windowed_panel(pnl::Option{<:AssetPanel}, win::VecInt) -> Option{<:AssetPanel}
    windowed_panel(pnl::Option{<:AssetPanel}, win, X::MatNum, dims::Int)
        -> Option{<:AssetPanel}

Cut an Asset Panel to the observations of a resolved window.

The panel method of a windowed estimator cuts the returns to the window. It gives the inner estimator the panel over the same observations. So a mask-aware inner estimator reads the active mask of the rows that it fits. A plain inner estimator reduces to the Coverage Universe of the window, not of the whole sample. The panel holds its observations on the rows for each orientation of the returns.

# Algorithm

The method that Julia selects is the algorithm.

 1. `win` is a `Colon`: return `pnl` unchanged.
 2. `win` is an index vector: return the view of `pnl` over the rows in `win` and every asset, with [`port_opt_view`](@ref). A `nothing` panel stays `nothing`.
 3. The call holds the returns: when `win` is an index vector, check the rows of the panel with [`assert_panel_rows`](@ref). Then apply step 1 or 2.

# Arguments

  - $(arg_dict[:pnl_moment])
  - `win`: The resolved window, from [`get_window`](@ref).
  - `X`: The returns before the cut.
  - $(arg_dict[:dims])

# Validation

  - Each condition that [`assert_panel_rows`](@ref) refuses, in the call with the returns and an index vector.

# Returns

  - `pnl′::Option{<:AssetPanel}`: The Asset Panel over the observations of the window, or `nothing`.

# Related

  - [`port_opt_view`](@ref)
  - [`windowed_preamble`](@ref)
  - [`AssetPanel`](@ref)
"""
function windowed_panel(pnl::Option{<:AssetPanel}, ::Colon)
    return pnl
end
function windowed_panel(pnl::Option{<:AssetPanel}, win::VecInt)
    return port_opt_view(pnl, win, :, nothing)
end
function windowed_panel(pnl::Option{<:AssetPanel}, win, X::MatNum, dims::Int)
    if !isa(win, Colon)
        assert_panel_rows(pnl, X, dims)
    end
    return windowed_panel(pnl, win)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse an Asset Panel that does not hold one row for each observation of the returns.

A window and a Scenario Cap cut the returns and the panel to the same observations, and they pair the rows by position. A panel with more rows than the returns gives a cut of the right size, which can hold the wrong observations. [`assert_keyword_rows`](@ref) is the same check for a mask in a keyword. A fit that cuts no rows does not call the function, because [`coverage_mask`](@ref) accepts a panel with another number of rows.

# Arguments

  - $(arg_dict[:pnl_moment])
  - `X`: The returns before the cut.
  - $(arg_dict[:dims])

# Validation

  - A panel with an observation axis holds as many observations as `X` along `dims`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`windowed_panel`](@ref)
  - [`scenario_rows`](@ref)
  - [`assert_keyword_rows`](@ref)
  - [`panel_axes`](@ref)
"""
function assert_panel_rows(pnl::Option{<:AssetPanel}, X::MatNum, dims::Int)::Nothing
    if !isnothing(pnl) && !panel_is_static(pnl)
        t = panel_axes(pnl)[1]
        @argcheck(t == size(X, dims),
                  DimensionMismatch("the Asset Panel holds one row for each observation of the returns, and the fit cuts both to the same observations, got $t observations for the panel and $(size(X, dims)) for the returns"))
    end
    return nothing
end
"""
    windowed_mask_panel(pnl::Union{Nothing, AssetPanel{<:Any, Nothing, Nothing}},
                        rows::VecInt) -> Nothing
    windowed_mask_panel(pnl::AssetPanel, rows::VecInt) -> AssetPanel

Cut the active mask and the estimation mask of an Asset Panel to the observations `rows`, and keep no Panel Field.

A variance fit reads the two masks of a panel and no Panel Field. A variance series cuts the panel at each of its rows, and the view of every Panel Field costs more than the fit itself. On a panel of 21 Panel Fields over 300 observations, the view of the fields takes about 0.4 ms for each row, and the fit about 0.03 ms. So [`panel_series_row`](@ref) cuts the masks alone. A panel with no mask has no observation axis, so its cut is `nothing`, which every moment verb reads as a panel with no mask.

# Arguments

  - $(arg_dict[:pnl_moment])
  - `rows`: The observations of the fit.

# Returns

  - `pt::Option{<:AssetPanel}`: A panel that holds the two masks over `rows`, or `nothing`.

# Related

  - [`windowed_panel`](@ref)
  - [`panel_series_row`](@ref)
  - [`panel_mask_view`](@ref)
"""
function windowed_mask_panel(::Union{Nothing, AssetPanel{<:Any, Nothing, Nothing}},
                             ::VecInt)
    return nothing
end
function windowed_mask_panel(pnl::AssetPanel, rows::VecInt)
    return AssetPanel(; pf = nothing, amsk = panel_mask_view(pnl.amsk, rows, :),
                      emsk = panel_mask_view(pnl.emsk, rows, :))
end
"""
    windowed_series_rows(window::Nothing, t::Integer) -> UnitRange
    windowed_series_rows(window::Integer, t::Integer) -> UnitRange
    windowed_series_rows(window::VecInt, t::Integer) -> VecInt

Return the observations that a windowed estimator keeps in a fit on the observations `1` to `t`.

Row `t` of a variance series is a fit on the first `t` observations. A windowed estimator keeps the observations of its window among them, so row `t` of its series reads no observation after `t`.

# Algorithm

The method that Julia selects is the algorithm.

 1. `window` is `nothing`: keep `1:t`.
 2. `window` is an `Int`: keep the last `window` observations of `1:t`, which are `max(1, t - window + 1):t`.
 3. `window` is an index vector: keep its entries that are at most `t`, in their order. The result is empty when `t` is less than the first entry.

# Arguments

  - $(arg_dict[:window]) `nothing` selects every observation.
  - `t`: The last observation of the fit.

# Returns

  - `rows`: The observations that the fit keeps.

# Related

  - [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref)
  - [`get_window`](@ref)
"""
function windowed_series_rows(::Nothing, t::Integer)
    return 1:t
end
function windowed_series_rows(window::Integer, t::Integer)
    return max(1, t - window + 1):t
end
function windowed_series_rows(window::VecInt, t::Integer)
    return filter(<=(t), window)
end
"""
    windowed_series_row(est, w, rows, X, pnl::Nothing; dims::Int = 1, kwargs...)
    windowed_series_row(est, w, rows, X, pnl::AssetPanel; dims::Int = 1, kwargs...)

Fit the variance of the inner estimator of a windowed estimator on the observations `rows`, as one row of its variance series.

# Algorithm

 1. `pnl` is an Asset Panel: return the row of [`panel_series_row`](@ref), which reads the panel over `rows`.
 2. `pnl` is `nothing`: cut `X`, the observation weights, `iv` and the two universe masks to `rows` with [`windowed_preamble`](@ref). The results are `inner`, `Xt`, `ivt` and `kw`.
 3. A call with `groups`, the codes of Known Groups: return the `NaN` vector when [`fits_a_variance`](@ref) answers `false`. The codes can start later than the returns, and a window in which no asset has a group can have no fit.
 4. Call `Statistics.var(inner, Xt; dims, iv = ivt, kw...)`, and return the result as a vector.

Step 2 passes `iv = ivt` also when `ivt` is `nothing`, as the generated `var` method of a windowed estimator does. So every row reads the implied volatility of its own observations.

# Arguments

  - `est`: The inner estimator of the windowed estimator.
  - $(arg_dict[:oow])
  - `rows`: The observations of the fit, from [`windowed_series_rows`](@ref).
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords for the variance estimator. The function cuts `iv` and the two universe masks to `rows`.

# Returns

  - `v::VecNum`: The variance of each asset. It is `NaN` in a window with no fit.

# Related

  - [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref)
  - [`windowed_preamble`](@ref)
  - [`panel_series_row`](@ref)
  - [`fits_a_variance`](@ref)
"""
function windowed_series_row(est, w::Option{<:ObsWeights}, rows::VecInt, X::MatNum,
                             ::Nothing; dims::Int = 1, kwargs...)
    inner, Xt, ivt, kw = windowed_preamble(est, w, rows, X; dims = dims, kwargs...)
    if !isnothing(get(kw, :groups, nothing)) &&
       !fits_a_variance(inner, Xt, nothing; dims = dims, iv = ivt, kw...)
        return coverage_nan_frame(similar(Xt, size(Xt, 3 - dims)))
    end
    return vec(Statistics.var(inner, Xt; dims = dims, iv = ivt, kw...))
end
function windowed_series_row(est, w::Option{<:ObsWeights}, rows::VecInt, X::MatNum,
                             pnl::AssetPanel; dims::Int = 1, kwargs...)
    return panel_series_row(est, w, rows, X, pnl; dims = dims, kwargs...)
end
"""
    panel_series_row(est, w::Option{<:ObsWeights}, rows::VecInt, X::MatNum,
                     pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> VecNum
    panel_series_row(est::Union{WindowedVariance, WindowedCovariance,
                                PortfolioOptimisersCovariance},
                     w::Option{<:ObsWeights}, rows::VecInt, X::MatNum,
                     pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> VecNum

Fit the panel method of the variance of an estimator on the observations `rows`, as one row of a variance series over an Asset Panel.

A plain estimator reduces the window to its Coverage Universe, and the panel method of `Statistics.var` refuses a window that covers no asset, as [`coverage_mask`](@ref) states for one fit. A variance series fits many windows, and a window can cover no asset while a later one covers some. An example is a window that holds a warm-up row, where every asset is `NaN`. So the row of such a window is `NaN`, as the row of a window that keeps no observation is, and the series goes on. A mask-aware estimator reads the window itself and never meets the refusal.

The function reads `pnl` through the panel route also when `pnl` is `nothing`. That route then reduces the window to the assets whose returns are finite, as it does for a matrix call. So the expanding series of a [`PortfolioOptimisersCovariance`](@ref) and the windowed series share this row.

The first method takes a leaf estimator, a [`CorrelationCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`ThresholdedCovariance`](@ref) or a [`GraphicalLassoCovariance`](@ref). An estimator that reads the window itself, for which [`reduces_each_window`](@ref) answers `false`, takes the panel method of `var`. A mask-aware leaf is one, and so is a composite over a windowed estimator. A plain leaf scans the window one time with [`coverage_keyword_flags`](@ref), and reduces it with those flags, as the reduce-and-expand root of `var` does. A plain leaf thus pays no scan more than one fit of the root.

The second method holds a wrapper, whose panel method of `var` cuts the window again or passes it to an inner estimator. Both methods fit such a row with [`wrapper_series_row`](@ref), which asks [`fits_a_variance`](@ref) and then fits the panel method of `var`. That question follows the wrapper to the rows that the innermost fit reads.

# Algorithm

 1. Check the rows of `pnl` with [`assert_panel_rows`](@ref). Cut `X`, the observation weights, `iv` and the two universe masks to `rows` with [`windowed_preamble`](@ref). The results are `inner`, `Xt`, `ivt` and `kw`. Cut the masks of `pnl` to `rows` with [`windowed_mask_panel`](@ref), which gives `pt`.
 2. An inner estimator that reads a Panel Field, by [`reads_panel_fields`](@ref), takes the whole panel from [`windowed_panel`](@ref) as `pt`. For it, for one that reads the window itself, and for a call with `groups`, the codes of Known Groups: return the row of [`wrapper_series_row`](@ref). It is the `NaN` vector for a window that has no fit. A window in which no asset has a group is one.
 3. A plain leaf: flag the covered assets with [`coverage_keyword_flags`](@ref). Return a `NaN` vector with one entry for each asset when no flag is `true`. Otherwise slice `Xt` and its per-asset keywords with [`coverage_keyword_columns`](@ref), fit the matrix method of `var` on the slice, and expand it with [`expand_moment`](@ref).
 4. A wrapper that cuts the window or passes it on: return the `NaN` vector when [`fits_a_variance`](@ref) answers `false`. Return the panel method of `var` as a vector otherwise.

# Arguments

  - `est`: The variance estimator, or the inner estimator of a windowed estimator.
  - $(arg_dict[:oow])
  - `rows`: The observations of the fit.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords for the variance estimator. The function cuts `iv` and the two universe masks to `rows`.

# Validation

  - $(val_dict[:nan_frame]) The check runs only on a window that covers no asset.
  - Each condition that [`assert_keyword_rows`](@ref) and [`assert_panel_rows`](@ref) refuse.

# Returns

  - `v::VecNum`: The variance of each asset, `NaN` outside the Coverage Universe of the window.

# Related

  - [`windowed_series_row`](@ref)
  - [`fits_a_variance`](@ref)
  - [`coverage_nan_frame`](@ref)
"""
function panel_series_row(est, w::Option{<:ObsWeights}, rows::VecInt, X::MatNum,
                          pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    assert_panel_rows(pnl, X, dims)
    inner, Xt, ivt, kw = windowed_preamble(est, w, rows, X; dims = dims, kwargs...)
    fields = reads_panel_fields(inner)
    pt = if fields
        windowed_panel(pnl, rows)
    else
        windowed_mask_panel(pnl, rows)
    end
    if fields || !isnothing(get(kw, :groups, nothing)) || !reduces_each_window(inner)
        return wrapper_series_row(inner, Xt, pt; dims = dims, iv = ivt, kw...)
    end
    # The root of `var` reads `active_mask` itself and does not pass it on, so the slice and
    # the fit take the other keywords alone.
    kwf = Base.structdiff(kw, NamedTuple{(:active_mask,)})
    flags = coverage_keyword_flags(inner, Xt, pt, dims, get(kw, :active_mask, nothing);
                                   iv = ivt, kwf...)
    if !any(flags)
        return coverage_nan_frame(similar(Xt, size(Xt, 3 - dims)))
    end
    cmsk, Xc, kwc = coverage_keyword_columns(coverage_sentinel(flags), Xt, dims; iv = ivt,
                                             kwf...)
    return vec(expand_moment(Statistics.var(inner, Xc; dims = dims, kwc...), cmsk, dims))
end
function panel_series_row(est::Union{WindowedVariance, WindowedCovariance,
                                     PortfolioOptimisersCovariance},
                          w::Option{<:ObsWeights}, rows::VecInt, X::MatNum,
                          pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    assert_panel_rows(pnl, X, dims)
    inner, Xt, ivt, kw = windowed_preamble(est, w, rows, X; dims = dims, kwargs...)
    pt = if reads_panel_fields(inner)
        windowed_panel(pnl, rows)
    else
        windowed_mask_panel(pnl, rows)
    end
    return wrapper_series_row(inner, Xt, pt; dims = dims, iv = ivt, kw...)
end
"""
    wrapper_series_row(est, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...) -> VecNum

Fit the panel method of the variance of a wrapper on one window, or give the `NaN` row of a window with no fit.

# Arguments

  - `est`: The wrapper, with its observation weights cut to the window.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords of the fit, cut to the window.

# Returns

  - `v::VecNum`: The variance of each asset. It is `NaN` when [`fits_a_variance`](@ref) answers `false`.

# Related

  - [`panel_series_row`](@ref)
  - [`fits_a_variance`](@ref)
"""
function wrapper_series_row(est, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                            kwargs...)
    return if fits_a_variance(est, X, pnl; dims = dims, kwargs...)
        vec(Statistics.var(est, X, pnl; dims = dims, kwargs...))
    else
        coverage_nan_frame(similar(X, size(X, 3 - dims)))
    end
end
function reads_active_mask(est::Union{WindowedVariance, WindowedCovariance,
                                      WindowedExpectedReturns, WindowedCoskewness,
                                      WindowedCokurtosis})
    return reads_active_mask(getfield(est, 1))
end
function restarts_history(est::Union{WindowedVariance, WindowedCovariance})
    return restarts_history(getfield(est, 1))
end
function fold_mask_keywords(est::Union{WindowedVariance, WindowedCovariance}, amsk, emsk)
    return fold_mask_keywords(getfield(est, 1), amsk, emsk)
end
"""
    reduces_each_window(est::StatsBase.CovarianceEstimator) -> Bool
    reduces_each_window(est::Union{WindowedVariance, WindowedCovariance}) -> Bool
    reduces_each_window(est::Union{PortfolioOptimisersCovariance, ThresholdedCovariance,
                                   GraphicalLassoCovariance}) -> Bool
    reduces_each_window(est::CorrelationCovariance) -> Bool
    reduces_each_window(est::GeodesicShrinkageCovariance) -> Bool
    reduces_each_window(est::BlockDiagonalCovariance) -> Bool

Answer whether the panel method of the variance of `est` is the fit over the Coverage Universe of the window that it is given.

The variance series over an Asset Panel of a wrapper that this method names reads the answer for the inner estimator:

  - A plain leaf answers `true`. Its fit over the rows `1` to `t` is the fit over the Coverage Universe of those rows, so the composite takes the reduce-and-expand series of [`coverage_variance_series`](@ref). That series gives the values of a refit through [`panel_series_row`](@ref) at a lower cost for each row, and it is the series of v0.33.
  - A mask-aware leaf, by [`reads_active_mask`](@ref), answers `false`, because it reads the window itself.
  - An [`ImpliedVolatility`](@ref) whose inner estimator reads a Panel Field, by [`reads_panel_fields`](@ref), answers `false`, because that series passes no Panel Field.
  - A windowed estimator answers `false`. It fits a window inside the rows `1` to `t`, so an asset whose gap is before that window is in its fit. So the composite over it refits each row through [`panel_series_row`](@ref).
  - A [`PortfolioOptimisersCovariance`](@ref), a [`CorrelationCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`ThresholdedCovariance`](@ref) and a [`GraphicalLassoCovariance`](@ref) pass the window to their inner estimator without a cut. They answer for that estimator. A composite over a composite over a plain leaf takes the reduce-and-expand series too.
  - A [`BlockDiagonalCovariance`](@ref) answers for its inner estimator, and `false` when it names a `group`, because that series passes no Panel Field.

# Arguments

  - `est`: The inner estimator of the composite, or the composite.

# Returns

  - `flag::Bool`: `true` when the reduce-and-expand series gives the values of the refit.

# Related

  - [`coverage_variance_series`](@ref)
  - [`panel_series_row`](@ref)
  - [`reads_active_mask`](@ref)
"""
function reduces_each_window(est::StatsBase.CovarianceEstimator)
    return !(reads_active_mask(est) || reads_panel_fields(est))
end
function reduces_each_window(::Union{WindowedVariance, WindowedCovariance})
    return false
end
function reduces_each_window(est::PortfolioOptimisersCovariance)
    return reduces_each_window(est.ce)
end
function covers_an_asset(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1,
                         iv::Option{<:MatNum} = nothing, kwargs...)
    return windowed_probe(covers_an_asset, est, X, pnl; dims = dims, iv = iv, kwargs...)
end
"""
    windowed_probe(probe, est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims::Int = 1, iv::Option{<:MatNum} = nothing,
                   kwargs...) -> Bool

Ask a question about the fit of the inner estimator of a windowed estimator on the rows of its window.

The panel methods of `cov` and `var` cut the window before they call the inner estimator. The probe thus reads the rows that the inner fit reads.

# Arguments

  - `probe`: The question, [`covers_an_asset`](@ref) or [`fits_a_variance`](@ref).
  - `est`: The windowed estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `iv`: Implied volatility surface of the sample, or `nothing`.
  - `kwargs...`: The other keywords of the fit.

# Returns

  - `flag::Bool`: The answer for the inner estimator.

# Related

  - [`covers_an_asset`](@ref)
  - [`fits_a_variance`](@ref)
  - [`windowed_keywords`](@ref)
"""
function windowed_probe(probe, est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1,
                        iv::Option{<:MatNum} = nothing, kwargs...)
    win = get_window(est.window, X, dims)
    return probe(getfield(est, 1), windowed_rows(X, win, dims),
                 windowed_panel(pnl, win, X, dims); dims = dims,
                 iv = windowed_rows(iv, win, dims),
                 windowed_keywords(win, dims; kwargs...)...)
end
"""
    covers_an_asset(est::StatsBase.CovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    kwargs...) -> Bool
    covers_an_asset(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                    pnl::Option{<:AssetPanel}; dims::Int = 1, iv::Option{<:MatNum} = nothing,
                    kwargs...) -> Bool
    covers_an_asset(est::Union{PortfolioOptimisersCovariance, ThresholdedCovariance,
                               GraphicalLassoCovariance},
                    X::MatNum, pnl::Option{<:AssetPanel}; kwargs...) -> Bool
    covers_an_asset(est::CorrelationCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    kwargs...) -> Bool
    covers_an_asset(est::GeodesicShrinkageCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    kwargs...) -> Bool
    covers_an_asset(est::ImpliedVolatility, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    kwargs...) -> Bool
    covers_an_asset(est::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    groups::Option{<:AbstractVecOrMat{<:Integer}} = nothing,
                    kwargs...) -> Bool

Answer whether the panel method of `Statistics.cov` of `est` can fit the window `X`, where a plain estimator refuses a window that covers no asset.

[`fits_a_variance`](@ref) reads the answer for a variance series, so the series writes a `NaN` row for such a window and does not raise. The answer follows the panel method of `cov`, so it is the rule of [`coverage_mask`](@ref) on the window that the innermost plain estimator fits:

  - A mask-aware estimator, by [`reads_active_mask`](@ref), reads the window itself, so the answer is `true`.
  - A plain estimator reads the window as [`coverage_keyword_reduction`](@ref) does. The answer is `true` when [`coverage_keyword_flags`](@ref) flags an asset. In a call with `groups`, each moment estimator that it holds and that the fit reads must also have a fit on those assets. [`parts_fit`](@ref) states the rule and its exceptions. A [`Covariance`](@ref), a [`GeneralCovariance`](@ref) and an [`ImpliedVolatility`](@ref) over a [`BlockDiagonalCovariance`](@ref) are examples.
  - A [`WindowedVariance`](@ref) or a [`WindowedCovariance`](@ref) cuts `X`, `pnl`, `iv` and the masks to its window, as its panel method of `cov` does, and asks its inner estimator.
  - A [`PortfolioOptimisersCovariance`](@ref), a [`CorrelationCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`ThresholdedCovariance`](@ref) and a [`GraphicalLassoCovariance`](@ref) give the window to their inner estimator without change, so they ask it.
  - An [`ImpliedVolatility`](@ref) is a plain estimator. When its inner estimator reads a Panel Field, by [`reads_panel_fields`](@ref), it asks that estimator on the covered assets, with their part of the panel.
  - A [`BlockDiagonalCovariance`](@ref) asks its inner estimator too. With `links = nothing`, the answer is `false` when no asset has a Known Group at the last observation, because the fit throws there.

# Arguments

  - `est`: The variance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:cvg_active_mask])
  - `iv`: Implied volatility surface of the window, or `nothing`.
  - $(arg_dict[:known_group_codes])
  - `kwargs...`: The other keywords of the fit.

# Returns

  - `flag::Bool`: `true` when the fit has an asset to fit.

# Related

  - [`fits_a_variance`](@ref)
  - [`parts_fit`](@ref)
  - [`panel_series_row`](@ref)
  - [`coverage_flags`](@ref)
  - [`reads_active_mask`](@ref)
"""
function covers_an_asset(est::StatsBase.CovarianceEstimator, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1,
                         active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    return reads_active_mask(est) ||
           parts_fit(est, coverage_keyword_flags(est, X, pnl, dims, active_mask; kwargs...),
                     X, dims; kwargs...)
end
"""
    fits_a_variance(est::StatsBase.CovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel};
                    kwargs...) -> Bool
    fits_a_variance(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                    pnl::Option{<:AssetPanel}; kwargs...) -> Bool
    fits_a_variance(est::Union{ThresholdedCovariance, OffDiagonalGraphicalLasso}, X::MatNum,
                    pnl::Option{<:AssetPanel}; kwargs...) -> Bool
    fits_a_variance(est::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    groups = nothing, kwargs...) -> Bool

Answer whether `Statistics.var` of `est` has a fit on the window `X`.

[`covers_an_asset`](@ref) asks whether the covariance has one. The two answers differ where the variance is not read off that covariance. A [`BlockDiagonalCovariance`](@ref) with `links = nothing` has no covariance in a window with no Known Group, and its variances are those of its inner estimator. A variance series asks this question, so its last row is `var` of the same rows.

# Algorithm

The method that Julia selects is the algorithm.

 1. An estimator whose variance is the diagonal of its covariance, or a leaf: return [`covers_an_asset`](@ref).
 2. A windowed estimator, whose variance is that of its inner estimator: ask the inner estimator with [`windowed_probe`](@ref).
 3. A [`ThresholdedCovariance`](@ref) or an [`OffDiagonalGraphicalLasso`](@ref), whose variance is that of its inner estimator too: ask its inner estimator.
 4. A [`BlockDiagonalCovariance`](@ref): ask its inner estimator, with no `groups`.

# Arguments

  - `est`: The variance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - `groups`: The codes of the Known Groups, which no variance reads.
  - `kwargs...`: Keywords of the fit, with `dims`.

# Returns

  - `flag::Bool`: `true` when the variance has an asset to fit.

# Related

  - [`covers_an_asset`](@ref)
  - [`wrapper_series_row`](@ref)
  - [`windowed_series_row`](@ref)
"""
function fits_a_variance(est::StatsBase.CovarianceEstimator, X::MatNum,
                         pnl::Option{<:AssetPanel}; kwargs...)
    return covers_an_asset(est, X, pnl; kwargs...)
end
function fits_a_variance(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                         pnl::Option{<:AssetPanel}; kwargs...)
    return windowed_probe(fits_a_variance, est, X, pnl; kwargs...)
end
"""
    parts_fit(est, flags::BitVector, X::MatNum, dims::Int; kwargs...) -> Bool
    parts_fit(est, X::MatNum, dims::Int; kwargs...) -> Bool
    parts_fit(ce::Covariance, X::MatNum, dims::Int; mean = nothing, kwargs...) -> Bool
    parts_fit(ce::TylerCovariance, X::MatNum, dims::Int; mean = nothing, kwargs...) -> Bool
    parts_fit(me::WindowedExpectedReturns, X::MatNum, dims::Int;
              iv::Option{<:MatNum} = nothing, kwargs...) -> Bool
    parts_fit(me::Union{StandardDeviationExpectedReturns, VarianceExpectedReturns}, X::MatNum,
              dims::Int; kwargs...) -> Bool

Answer whether a plain estimator, and each estimator that it holds, has a fit on the covered assets of a window.

A plain estimator gives the codes `groups` of the Known Groups to the estimators in its fields. One of them can be a [`BlockDiagonalCovariance`](@ref) with `links = nothing`, which has no covariance where no asset has a Known Group. The window then has no fit, although its returns are finite.

Only `groups` can give such a window. A call with no `groups` thus reads the flags alone, and it pays for no walk.

The question is on the fields that the fit reads. A field `me` is not asked when the caller gives a `mean`, unless [`reads_me_beside_mean`](@ref) answers `true`. One case is asked although the fit does not read it. The `cor` of a [`KendallCovariance`](@ref), a [`SpearmanCovariance`](@ref), a [`LowerTailDependenceCovariance`](@ref) or a [`MutualInformationCovariance`](@ref) reads the weights of its `ve` alone. An [`ImpliedVolatility`](@ref) or a [`CorrelationCovariance`](@ref) over it takes that `cor`. The answer is `false` when that `ve` has no fit.

# Algorithm

 1. With `flags`: return `false` when no asset is covered. Return `true` when the call has no `groups`. Otherwise cut `X` and the keywords to the covered assets with [`coverage_keyword_columns`](@ref), and take step 2.
 2. With no `flags`: ask each field of `est` with [`part_fits`](@ref). A field `ve` gives a variance, so its question is [`fits_a_variance`](@ref). Each other field takes [`covers_an_asset`](@ref).
 3. A [`Covariance`](@ref) gives its centre to its `ce` as a `mean`. Ask `me` when the caller gives no `mean`, and ask `ce` as in a call with a `mean`.
 4. A [`TylerCovariance`](@ref) reads the `mean` of the caller for its own centre, and does not give it to its `ve`. Ask `me` when the caller gives no `mean`, and ask `ve` as in a call with no `mean`.
 5. A [`WindowedExpectedReturns`](@ref) fits the rows of its window. Cut `X` and the keywords to them, and ask its `me`.
 6. A [`StandardDeviationExpectedReturns`](@ref) or a [`VarianceExpectedReturns`](@ref) reads the variance of its `ce`, so its question is [`fits_a_variance`](@ref).

# Arguments

  - `est`, `ce`, `me`: The estimator that holds the others.
  - `flags`: The flag of each covered asset, from [`coverage_keyword_flags`](@ref).
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `mean`: The centre that the caller gives, or `nothing`.
  - `iv`: Implied volatility surface of the window, or `nothing`.
  - `kwargs...`: The keywords of the fit.

# Returns

  - `flag::Bool`: `true` when the window has a fit.

# Related

  - [`covers_an_asset`](@ref)
  - [`part_fits`](@ref)
  - [`reads_me_beside_mean`](@ref)
"""
function parts_fit(est, flags::BitVector, X::MatNum, dims::Int; kwargs...)::Bool
    # The names of the keywords are in their type, so the compiler decides the second test.
    return if !any(flags) || !haskey(kwargs, :groups)
        any(flags)
    else
        _, Xc, kw = coverage_keyword_columns(coverage_sentinel(flags), X, dims; kwargs...)
        parts_fit(est, Xc, dims; kw...)
    end
end
function parts_fit(est::T, X::MatNum, dims::Int; kwargs...)::Bool where {T}
    ask_me = reads_me_beside_mean(est) || isnothing(get(kwargs, :mean, nothing))
    fits = ntuple(Val(fieldcount(T))) do i
        name = fieldname(T, i)
        probe = name === :ve ? fits_a_variance : covers_an_asset
        return (name === :me && !ask_me) ||
               part_fits(probe, getfield(est, i), X, dims; kwargs...)
    end
    return all(fits)
end
function parts_fit(ce::Covariance, X::MatNum, dims::Int; mean = nothing, kwargs...)::Bool
    # The fit gives its centre to `ce.ce`. The question reads no value of it, so zero stands
    # for the centre.
    return (!isnothing(mean) || part_fits(covers_an_asset, ce.me, X, dims; kwargs...)) &&
           part_fits(covers_an_asset, ce.ce, X, dims; mean = zero(eltype(X)), kwargs...)
end
function parts_fit(me::WindowedExpectedReturns, X::MatNum, dims::Int;
                   iv::Option{<:MatNum} = nothing, kwargs...)::Bool
    win = get_window(me.window, X, dims)
    return part_fits(covers_an_asset, me.me, windowed_rows(X, win, dims), dims;
                     iv = windowed_rows(iv, win, dims),
                     windowed_keywords(win, dims; kwargs...)...)
end
function parts_fit(me::Union{StandardDeviationExpectedReturns, VarianceExpectedReturns},
                   X::MatNum, dims::Int; kwargs...)::Bool
    return part_fits(fits_a_variance, me.ce, X, dims; kwargs...)
end
"""
    reads_me_beside_mean(est) -> Bool
    reads_me_beside_mean(ce::AbstractCovarianceEstimator) -> Bool
    reads_me_beside_mean(ce::SmythBrobyCovariance) -> Bool

Answer whether the fit of `est` reads its field `me` also when the caller gives a `mean`.

A covariance estimator fits at the `mean` of its caller and does not fit its `me`, so the answer is `false`. A [`SmythBrobyCovariance`](@ref) fits its `me` in each call. An expected returns estimator that holds another one fits it too, such as a [`ShrunkExpectedReturns`](@ref) or an [`ExcessExpectedReturns`](@ref).

# Arguments

  - `est`, `ce`: The estimator that holds the field `me`.

# Returns

  - `flag::Bool`: `true` when the fit always reads `me`.

# Related

  - [`parts_fit`](@ref)
"""
function reads_me_beside_mean(::Any)::Bool
    return true
end
function reads_me_beside_mean(::AbstractCovarianceEstimator)::Bool
    return false
end
function reads_me_beside_mean(::SmythBrobyCovariance)::Bool
    return true
end
"""
    part_fits(probe, ce::AbstractCovarianceEstimator, X::MatNum, dims::Int; kwargs...) -> Bool
    part_fits(probe, me::AbstractExpectedReturnsEstimator, X::MatNum, dims::Int; kwargs...)
        -> Bool
    part_fits(probe, part, X::MatNum, dims::Int; kwargs...) -> Bool

Ask one field of a plain estimator whether it has a fit on the window `X`.

A covariance estimator of the library answers `probe`. An expected returns estimator asks its own fields with [`parts_fit`](@ref). Each other value is not asked, and the answer is `true`. An estimator of another package is such a value. The prior in a [`PriorExpectedReturns`](@ref) is one too, although it can hold a [`BlockDiagonalCovariance`](@ref). A row with no Known Group then raises the error of that fit.

# Arguments

  - `probe`: The question, [`covers_an_asset`](@ref) or [`fits_a_variance`](@ref).
  - `ce`, `me`, `part`: The value of the field.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: The keywords of the fit.

# Returns

  - `flag::Bool`: `true` when the field has a fit.

# Related

  - [`parts_fit`](@ref)
"""
function part_fits(probe, ce::AbstractCovarianceEstimator, X::MatNum, dims::Int;
                   kwargs...)::Bool
    return probe(ce, X, nothing; dims = dims, kwargs...)
end
function part_fits(::Any, me::AbstractExpectedReturnsEstimator, X::MatNum, dims::Int;
                   kwargs...)::Bool
    return parts_fit(me, X, dims; kwargs...)
end
function part_fits(::Any, ::Any, ::MatNum, ::Int; kwargs...)::Bool
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the point-in-time variance series of a windowed estimator.

Row `t` of a variance series is the estimate of the estimator on the observations `1` to `t`. A windowed estimator keeps the last observations of its window, so row `t` is a fit on the window that ends at `t`. The window moves with `t`. Row `t` reads no observation after `t`, and the last row equals the batch fit of the estimator on the whole sample.

The method takes the parts of the windowed estimator as positional arguments. [`WindowedCovariance`](@ref) and [`WindowedVariance`](@ref) pass their inner estimator, their weights and their window. The expanding series of an [`AbstractCovarianceEstimator`](@ref) passes the estimator with no weights and no window, so the two series share one definition of row `t`.

# Mathematical definition

```math
\\begin{align}
\\mathbf{V}_{tj} &= \\hat{\\sigma}^2_j\\left(\\mathbf{X}_{\\mathcal{W}_{t}}\\right)\\,, \\\\
\\mathcal{W}_{t} &= \\begin{cases}
\\left\\{1,\\, \\ldots,\\, t\\right\\} & \\text{without a window}\\,, \\\\
\\left\\{\\max(1,\\, t - n + 1),\\, \\ldots,\\, t\\right\\} & \\text{for a window of } n \\text{ observations}\\,, \\\\
\\left\\{s \\in \\mathcal{S} : s \\leq t\\right\\} & \\text{for a window of the indices } \\mathcal{S}\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:V_tj_series])
  - $(math_dict[:sigma2_hat_j]) Here the inner estimator estimates it.
  - ``\\mathbf{X}_{\\mathcal{W}_{t}}``: Rows of the returns matrix in ``\\mathcal{W}_{t}``, with the active mask of the same rows.
  - ``\\mathcal{W}_{t}``: Observations that the window keeps at ``t``.
  - ``n``: Number of observations in the window.
  - ``\\mathcal{S}``: Indices of the observations that an index window selects.

``\\mathbf{V}_{tj}`` is `NaN` when ``\\mathcal{W}_{t}`` is empty. Over an Asset Panel, row ``t`` is `NaN` also when the window of a plain inner estimator covers no asset, as [`panel_series_row`](@ref) states. Before an integer window is full, ``\\mathcal{W}_{t}`` holds every observation from ``1`` to ``t``.

# Algorithm

 1. Check `dims` with [`assert_dims`](@ref).
 2. Fit row `T`, the last observation, with `series_row` on the rows from [`windowed_series_rows`](@ref). The result is `vT`.
 3. If row `1` keeps no observation, refuse an `Integer` or a `Rational` element type of `vT`. The rows that a window keeps grow with `t`, so a row holds `NaN` only in this case.
 4. Allocate the series `val` with the element type of `vT`, and write `vT` into row `T`.
 5. For each earlier observation `t`, fit row `t` the same way. A row that keeps no observation is `NaN`, and so is a row of [`panel_series_row`](@ref) whose window covers no asset. A row of a call with `groups` is `NaN` where the fit has no Known Group to read. The method gives no message, also when each row is `NaN`.
 6. Return `val`, transposed when `dims == 2`.

# Arguments

  - `est`: The inner estimator of the windowed estimator.
  - $(arg_dict[:oow])
  - $(arg_dict[:window]) `nothing` selects every observation.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `series_row`: The function that fits one row. [`windowed_series_row`](@ref), the default, refuses a gap of a call with no Asset Panel when the inner estimator does. [`panel_series_row`](@ref) drops the asset of the gap from the row.
  - `kwargs...`: Keywords for the variance estimator. The function cuts the two universe masks to the rows of each fit.

# Validation

  - $(val_dict[:dims])
  - $(val_dict[:nan_series_window])
  - Each condition that [`assert_keyword_rows`](@ref) and [`assert_panel_rows`](@ref) refuse.

# Returns

  - `val::Matrix{<:Number}`: Variance series, shaped as `(T, N)` if `dims == 1` or `(N, T)` if `dims == 2`.

# Related

  - [`windowed_series_rows`](@ref)
  - [`windowed_series_row`](@ref)
  - [`panel_series_row`](@ref)
  - [`WindowedVariance`](@ref)
  - [`WindowedCovariance`](@ref)
  - [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt},
                         X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                         series_row::F = windowed_series_row, kwargs...) where {F}
    assert_dims(dims)
    T = size(X, dims)
    vT = series_row(est, w, windowed_series_rows(window, T), X, pnl; dims = dims, kwargs...)
    # The rows that a window keeps grow with `t`, so a row with no observation exists when
    # the first row has none.
    @argcheck(!isempty(windowed_series_rows(window, 1)) ||
              !(eltype(vT) <: Union{Integer, Rational}),
              ArgumentError("the window keeps no observation of the first rows of the variance series, and those rows hold NaN. The element type $(eltype(vT)) of the variance cannot hold NaN. Convert the sample to a floating-point type, or start the index window at the first observation."))
    val = Matrix{eltype(vT)}(undef, T, length(vT))
    val[T, :] = vT
    for t in 1:(T - 1)
        rows = windowed_series_rows(window, t)
        if isempty(rows)
            val[t, :] .= NaN
        else
            val[t, :] = series_row(est, w, rows, X, pnl; dims = dims, kwargs...)
        end
    end
    return isone(dims) ? val : permutedims(val)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute a variance series over an Asset Panel by one fit of the panel method of `var` at each row.

It is the series of an estimator, or of a call, that the reduce-and-expand series of [`coverage_variance_series`](@ref) does not answer. An example is a call with the codes `groups` of Known Groups, which can change with time. [`panel_series_row`](@ref) reduces the window to its Coverage Universe for a plain estimator, with and without an Asset Panel. It cuts the codes and the implied volatilities to the rows and the assets of the fit.

# Algorithm

 1. Orient `X` to `observations × assets` with [`dims_oriented`](@ref), and the keywords with [`dims_oriented_keywords`](@ref).
 2. Allocate the `NaN` frame with [`coverage_series_frame`](@ref), which checks the size of the active mask.
 3. Write the row of [`panel_series_row`](@ref) on the rows `1` to `t` into each row `t`.
 4. Return the series, transposed when `dims == 2`.

# Arguments

  - `est`: The covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords of the fit. A mask, `iv` and a matrix `groups` have the orientation of `X`.

# Validation

  - $(val_dict[:dims])
  - The active mask that the series reads has the size of the oriented `X`.
  - Each condition that [`assert_keyword_rows`](@ref) and [`assert_panel_rows`](@ref) refuse.

# Returns

  - `val::Matrix{<:Number}`: The variance series, shaped as `(T, N)` if `dims == 1` or `(N, T)` if `dims == 2`.

# Related

  - [`panel_series_row`](@ref)
  - [`coverage_variance_series`](@ref)
  - [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref)
"""
function expanding_panel_series(est, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                                kwargs...)
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    val, _ = coverage_series_frame(X, pnl, get(kw, :active_mask, nothing))
    for t in axes(val, 1)
        val[t, :] = panel_series_row(est, nothing, 1:t, X, pnl; dims = 1, kw...)
    end
    return isone(dims) ? val : permutedims(val)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Run the reduce-and-expand variance series over an Asset Panel, the body of the root method of [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref).

The root method states the rule and the `# Algorithm`. The body is a function of its own, because a [`PortfolioOptimisersCovariance`](@ref) over a plain leaf estimator, by [`reduces_each_window`](@ref), takes this series too. Its own panel method of `variance_series` overrides the root, so it calls this function and does not refit through [`panel_series_row`](@ref), which costs more for each row and gives the same values.

[`expanding_panel_series`](@ref) answers a call with the codes `groups` of Known Groups. It also answers a call with `iv` for an estimator that reads the surface, by [`reads_implied_volatility`](@ref). A gap in `iv` narrows the Coverage Universe of such an estimator. The loop of this function finds the Coverage Universe of a row from the returns and the active mask alone. With `groups`, a window in which no asset has a group can have no fit, and its row is then `NaN`, see [`panel_series_row`](@ref).

The value `nothing` of `groups` states no codes. The other keywords turn with `X`, through [`dims_oriented_keywords`](@ref), because each row is a fit with `dims = 1`.

The keyword `active_mask` takes the place of the active mask of `pnl`, as it does in the panel method of `var`. It selects the assets of each row and stops there, because the block of a row is active at every cell. Row `t` reads the other keywords at its own observations and assets. The last row is the fit of the panel method of `var` with the same keywords.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `kwargs...`: Additional keyword arguments passed to the estimator. A matrix that has the axes of `X` has the orientation of `X`.

# Validation

  - $(val_dict[:dims])
  - The active mask that the series reads must have the size of the oriented `X`.
  - Each condition that [`assert_keyword_rows`](@ref) refuses.

# Returns

  - `val::Matrix{<:Number}`: The variance series, as the root method returns it.

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`reduces_each_window`](@ref)
  - [`expanding_panel_series`](@ref)
  - [`dims_oriented_keywords`](@ref)
  - [`windowed_keywords`](@ref)
  - [`coverage_keyword_columns`](@ref)
"""
function coverage_variance_series(ce::AbstractCovarianceEstimator, X::MatNum,
                                  pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    if !isnothing(get(kwargs, :groups, nothing)) ||
       (haskey(kwargs, :iv) && reads_implied_volatility(ce))
        return expanding_panel_series(ce, X, pnl; dims = dims, kwargs...)
    end
    X = dims_oriented(dims, X)
    kw = dims_oriented_keywords(dims; kwargs...)
    assert_keyword_rows(X, 1; kw...)
    val, amsk = coverage_series_frame(X, pnl, get(kw, :active_mask, nothing))
    # The block of each row is active at every cell, so the fit takes the other keywords alone.
    kw = Base.structdiff(kw, NamedTuple{(:active_mask,)})
    for t in axes(X, 1)
        Xt = view(X, 1:t, :)
        cmsk = coverage_flags(Xt, windowed_rows(amsk, 1:t, 1))
        if !any(cmsk)
            continue
        end
        _, Xc, kwc = coverage_keyword_columns(cmsk, Xt, 1;
                                              windowed_keywords(1:t, 1; kw...)...)
        val[t, cmsk] = vec(Statistics.var(obs_weights_view(ce, 1:t), Xc; dims = 1, kwc...))
    end
    return isone(dims) ? val : permutedims(val)
end
"""
    const SeedWindowed = Union{WindowedExpectedReturns{<:Any, <:Any, <:Any, <:SeedWindow},
                               WindowedCovariance{<:Any, <:Any, <:Any, <:SeedWindow},
                               WindowedVariance{<:Any, <:Any, <:Any, <:SeedWindow},
                               WindowedCoskewness{<:Any, <:Any, <:Any, <:SeedWindow},
                               WindowedCokurtosis{<:Any, <:Any, <:Any, <:SeedWindow}}

Groups the windowed estimators under a [`SeedWindow`](@ref), which are the windowed estimators that fold.

The fourth type parameter of a windowed estimator is the type of its `rule` field, so the alias selects the rule by dispatch. A windowed estimator under a [`RollingWindow`](@ref) is not in the group, and it does not fold.

# Related

  - [`WindowedExpectedReturns`](@ref)
  - [`WindowedCovariance`](@ref)
  - [`WindowedVariance`](@ref)
  - [`WindowedCoskewness`](@ref)
  - [`WindowedCokurtosis`](@ref)
  - [`SeedWindow`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
const SeedWindowed = Union{WindowedExpectedReturns{<:Any, <:Any, <:Any, <:SeedWindow},
                           WindowedCovariance{<:Any, <:Any, <:Any, <:SeedWindow},
                           WindowedVariance{<:Any, <:Any, <:Any, <:SeedWindow},
                           WindowedCoskewness{<:Any, <:Any, <:Any, <:SeedWindow},
                           WindowedCokurtosis{<:Any, <:Any, <:Any, <:SeedWindow}}
"""
    partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)
    partial_fit!(est::SeedWindowed, x::VecNum; kwargs...)

Fold a block of observations into a windowed estimator under a [`SeedWindow`](@ref).

The first fold cuts the block to the window, as a batch fit does, and folds the rows that remain into the inner estimator. It returns the estimator with `window = nothing`. Each later fold then passes every row to the inner estimator. The windowed estimator holds no state of its own. Its inner estimator holds the state of the fold, and the window of `nothing` records that the first fold happened.

A block with no observation does not spend the window. The step of a prior gives such a block when each of its observations has a Shared Series gap. The window then cuts the first block that holds an observation.

The vector method folds one observation as a matrix of one row. It also changes each `Bool` vector keyword, such as a mask, to a matrix of one row. A first fold of one observation keeps it when the window keeps the last row.

# Algorithm

 1. Read `inner`, the inner estimator. The declaration of each windowed type sets it as the first field.
 2. When the block holds no observation, fold it into `inner` and return the estimator with its window. Stop.
 3. Resolve the window against the block to `win` with [`get_window`](@ref). After the first fold, the window is `nothing` and `win` is a `Colon`.
 4. Cut the block with [`windowed_rows`](@ref). Cut the `active_mask` and `estimation_mask` keywords with [`windowed_keywords`](@ref).
 5. Fold the cut block into `inner` with [`partial_fit!`](@ref).
 6. Return the estimator with the folded `inner` and `window = nothing`.

# Arguments

  - `est`: Windowed estimator under a seed window.
  - $(arg_dict[:X])
  - `x::VecNum`: One observation, with one entry for each asset.
  - $(arg_dict[:dims])
  - `kwargs...`: Keywords for the fold of the inner estimator. The function cuts the two universe masks to the window.

# Validation

  - `est.w` is `nothing`, because a vector of observation weights gives a new weight to each past observation when a new observation arrives. The function throws an `ArgumentError` otherwise.
  - The inner estimator folds, by [`supports_partial_fit`](@ref). The function throws an `ArgumentError` otherwise.
  - $(val_dict[:dims])
  - Each condition that [`assert_keyword_rows`](@ref) refuses, in the first fold.

# Returns

  - `est`: The windowed estimator, with its inner estimator folded and its window spent. A block with no observation keeps the window.

# Related

  - [`SeedWindow`](@ref)
  - [`SeedWindowed`](@ref)
  - [`windowed_preamble`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
function partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)
    # The declaration of every windowed type sets the inner estimator as the first field.
    inner = getfield(est, 1)
    @argcheck(isnothing(est.w),
              ArgumentError("`$(typeof(est).name.name)` under a `SeedWindow` holds observation weights, and the fold cannot honour them: a weight vector reweights every past observation when a new one arrives. Set `w = nothing`, or fit the estimator in batch."))
    @argcheck(supports_partial_fit(inner),
              ArgumentError("`$(typeof(est).name.name)` under a `SeedWindow` folds its inner estimator, and `$(typeof(inner).name.name)` does not fold. Use an inner estimator that folds, such as `ExpWeightedCovariance`, or set the rule to `RollingWindow()`, so that a prior that carries the observations refits the estimator over its carried rows."))
    assert_dims(dims)
    # A block with no observation fits nothing, so the window waits for the first fit.
    if iszero(size(X, dims))
        inner = partial_fit!(inner, X; dims = dims, kwargs...)
        return typeof(est).name.wrapper(inner, est.w, est.window, est.rule, est.cache)
    end
    win = get_window(est.window, X, dims)
    if !isa(win, Colon)
        assert_keyword_rows(X, dims; kwargs...)
    end
    inner = partial_fit!(inner, windowed_rows(X, win, dims); dims = dims,
                         windowed_keywords(win, dims; kwargs...)...)
    return typeof(est).name.wrapper(inner, est.w, nothing, est.rule, est.cache)
end
function partial_fit!(est::SeedWindowed, x::VecNum; kwargs...)
    kw = map(v -> isa(v, AbstractVector{Bool}) ? permutedims(v) : v, values(kwargs))
    return partial_fit!(est, permutedims(x)::MatNum; dims = 1, kw...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true`, because a windowed estimator under a [`SeedWindow`](@ref) folds.

In a Carry Fold, a prior such as [`EmpiricalPrior`](@ref) folds each member that folds. It fits each other member again over the rows that it carries. A fit again over those rows cuts the window again, which is the rule of a [`RollingWindow`](@ref). So a seed window must fold, and the answer is `true` for each inner estimator and for each value of `w`. If the inner estimator does not fold, or `w` holds observation weights, [`partial_fit!`](@ref) throws an error that names the cause. The prior does not fit the estimator again.

# Arguments

  - `est`: Windowed estimator under a seed window.

# Returns

  - `true`.

# Related

  - [`supports_partial_fit`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function supports_partial_fit(::SeedWindowed)
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

[`SeedWindowed`](@ref) method of [`observation_count`](@ref).

A windowed estimator under a [`SeedWindow`](@ref) keeps no state of its own, and its inner estimator holds the state of the fold. So the method reads the count of the inner estimator. That count is the number of rows that the inner estimator folded: the rows of the first block that the window kept, and every later row.

# Arguments

  - `est`: Windowed estimator under a seed window.

# Validation

  - The inner estimator holds a partial-fit state with a count, as [`observation_count`](@ref) states. An `ArgumentError` is thrown otherwise.

# Returns

  - `n::Integer`: The number of observations that the inner estimator folded.

# Related

  - [`observation_count`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function observation_count(est::SeedWindowed)
    # The declaration of every windowed type sets the inner estimator as the first field.
    return observation_count(getfield(est, 1))
end
# The inner estimator holds the state of the fold, as for `observation_count` above.
function effective_observation_count(est::SeedWindowed; kwargs...)
    return effective_observation_count(getfield(est, 1); kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `"rule"`, the path to the seed window inside a windowed estimator under a [`SeedWindow`](@ref).

The walk of [`seed_window_path`](@ref) over an estimator tree stops at this method. The walk puts the names of the fields above the estimator before `"rule"`.

# Arguments

  - `est`: Windowed estimator under a seed window.

# Returns

  - `path::String`: `"rule"`.

# Related

  - [`seed_window_path`](@ref)
  - [`Online`](@ref)
"""
function seed_window_path(::SeedWindowed)
    return "rule"
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the expected returns from the fold of a windowed estimator under a [`SeedWindow`](@ref).

The inner estimator holds the state of the fold, so the method reads it there.

# Arguments

  - `me`: Windowed expected returns estimator under a seed window.
  - `kwargs...`: Keywords for the read of the inner estimator.

# Returns

  - $(ret_dict[:mu])

# Related

  - [`WindowedExpectedReturns`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.mean(me::WindowedExpectedReturns{<:Any, <:Any, <:Any, <:SeedWindow};
                         kwargs...)
    return Statistics.mean(me.me; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the covariance from the fold of a windowed estimator under a [`SeedWindow`](@ref).

The inner estimator holds the state of the fold, so the method reads it there.

# Arguments

  - `ce`: Windowed covariance estimator under a seed window.
  - `kwargs...`: Keywords for the read of the inner estimator.

# Returns

  - $(ret_dict[:sigma])

# Related

  - [`WindowedCovariance`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cov(ce::WindowedCovariance{<:Any, <:Any, <:Any, <:SeedWindow};
                        kwargs...)
    return Statistics.cov(ce.ce; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the correlation from the fold of a windowed estimator under a [`SeedWindow`](@ref).

The inner estimator holds the state of the fold, so the method reads it there. The generic `cor` with no data reads the `cache` of the windowed estimator, which stays `nothing`.

# Arguments

  - `ce`: Windowed covariance estimator under a seed window.
  - `kwargs...`: Keywords for the read of the inner estimator.

# Returns

  - $(ret_dict[:rho])

# Related

  - [`WindowedCovariance`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cor(ce::WindowedCovariance{<:Any, <:Any, <:Any, <:SeedWindow};
                        kwargs...)
    return Statistics.cor(ce.ce; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the variance from the fold of a windowed estimator under a [`SeedWindow`](@ref).

The inner estimator holds the state of the fold, so the method reads it there.

# Arguments

  - `ve`: Windowed variance estimator under a seed window.
  - `kwargs...`: Keywords for the read of the inner estimator.

# Returns

  - $(ret_dict[:vararr])

# Related

  - [`WindowedVariance`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.var(ve::WindowedVariance{<:Any, <:Any, <:Any, <:SeedWindow}; kwargs...)
    return Statistics.var(ve.ve; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the standard deviation from the fold of a windowed estimator under a [`SeedWindow`](@ref).

The inner estimator holds the state of the fold, so the method reads it there. The generic `std` with no data reads the `cache` of the windowed estimator, which stays `nothing`.

# Arguments

  - `ve`: Windowed variance estimator under a seed window.
  - `kwargs...`: Keywords for the read of the inner estimator.

# Returns

  - $(ret_dict[:stdarr])

# Related

  - [`WindowedVariance`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.std(ve::WindowedVariance{<:Any, <:Any, <:Any, <:SeedWindow}; kwargs...)
    return Statistics.std(ve.ve; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the coskewness from the fold of a windowed estimator under a [`SeedWindow`](@ref).

The inner estimator holds the state of the fold, so the method reads it there.

# Arguments

  - `ske`: Windowed coskewness estimator under a seed window.
  - `kwargs...`: Keywords for the read of the inner estimator.

# Returns

  - $(ret_dict[:cskew])
  - $(ret_dict[:cskewV])

# Related

  - [`WindowedCoskewness`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function coskewness(ske::WindowedCoskewness{<:Any, <:Any, <:Any, <:SeedWindow}; kwargs...)
    return coskewness(ske.ske; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the cokurtosis from the fold of a windowed estimator under a [`SeedWindow`](@ref).

The inner estimator holds the state of the fold, so the method reads it there.

# Arguments

  - `kte`: Windowed cokurtosis estimator under a seed window.
  - `kwargs...`: Keywords for the read of the inner estimator.

# Returns

  - $(ret_dict[:ckurt])

# Related

  - [`WindowedCokurtosis`](@ref)
  - [`partial_fit!(est::SeedWindowed, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function cokurtosis(kte::WindowedCokurtosis{<:Any, <:Any, <:Any, <:SeedWindow}; kwargs...)
    return cokurtosis(kte.kte; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the fields of a windowed estimator that the printout shows, which are every field except `cache`.

The `cache` field holds the Partial Fit State of an online fit. It is not configuration. Without this method, the state prints under the estimator each time a Prior or an optimiser that holds the estimator prints. To show the field for one type, call `set_show_nothing_fields!` with the name of the type and `true`, for example `set_show_nothing_fields!(:WindowedCovariance, true)`.

# Arguments

  - `est`: Windowed estimator. The function reads its type alone.

# Returns

  - `fields::Tuple`: The field names to show, which are every field name except `:cache`.

# Related

  - [`WindowedExpectedReturns`](@ref)
  - [`WindowedCovariance`](@ref)
  - [`WindowedVariance`](@ref)
  - [`WindowedCoskewness`](@ref)
  - [`WindowedCokurtosis`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(est::Union{WindowedExpectedReturns, WindowedCovariance,
                                WindowedVariance, WindowedCoskewness, WindowedCokurtosis})
    return filter(!=(:cache), fieldnames(typeof(est)))
end
# A windowed estimator fits its inner estimator over the rows of its window, so the limit of the
# inner estimator reads those rows, with the panel and the active mask cut to them (#2613).
# `windowed_preamble` makes that inner estimator, as in the fit, so the limit counts the weights
# of those rows (#2770). `fit_rows_message` documents every method.
function fit_rows_message(est::Union{WindowedExpectedReturns, WindowedCovariance,
                                     WindowedVariance, WindowedCoskewness,
                                     WindowedCokurtosis}, X::MatNum,
                          pnl::Option{<:AssetPanel} = nothing;
                          active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing)
    win = get_window(est.window, X, 1)
    inner, Xw, _, kw = windowed_preamble(getfield(est, 1), est.w, est.window, X;
                                         active_mask = active_mask)
    return fit_rows_message(inner, Xw, windowed_panel(pnl, win, X, 1); kw...)
end
