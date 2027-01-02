"""
$(DocStringExtensions.TYPEDEF)

Holds the forecaster of a forecast-reading rule, with the Partial Fit State of the rows that it folded.

A rule seeds it as the state of the rule when its forecaster has an exact fold. [`SimpleExpectedReturns`](@ref), [`ExpWeightedExpectedReturns`](@ref), a [`PriceLevelExpectedReturns`](@ref) over a folding statistic all have one. A [`PriorExpectedReturns`](@ref) has one when its prior does, and no prior of the library does: [`supports_partial_fit`](@ref) is `false` for each of them, so the rule fits the prior again. [`supports_partial_fit`](@ref) answers the question once, at the seed.

The rule folds the forecaster on every row and reads the forecast from its state, so the head holds one row for it. The fold reads that row as the head received it, with its gaps and its active mask, and not the finite price relative of the step. The rule fits a forecaster with no exact fold again on the rows that the head holds, and the state of the rule is then `nothing`.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ForecastReversion`](@ref)
  - [`ForecastTracking`](@ref)
  - [`forecast_relative`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete struct ForecasterState <: AbstractPartialFitState
    """
    The forecaster, which carries the state of the rows that it folded.
    """
    me
end
function merge_states(::ForecasterState, ::ForecasterState)
    return throw(ArgumentError("a `ForecasterState` is not merged on its own: it sits beside an allocation that is order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::ForecasterState)
    # The forecaster tree carries the states, so the copy walks the tree, as `partial_fit`
    # does. The copy shares no array with the original.
    return ForecasterState(copy_states(x.me))
end
function port_opt_view(x::ForecasterState, i, args...)
    return ForecasterState(port_opt_view(x.me, i, args...))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a wrapper or a rule that the forecaster slot of a rule cannot keep: an [`Online`](@ref), a [`FoldOnStep`](@ref) or a [`SeedWindow`](@ref).

The rows buffer of the head already holds the rows that the forecaster reads. A second buffer would hold them twice. The head folds the returns alone, and a prior can read more of the returns data. The head thus fits a prior again over its rows. A new fit has no first fit to remember, so it cannot keep the window of a seed window. A forecaster that folds keeps it, because each fit of the head folds the forecaster from its first row.

# Validation

  - `me` is not an [`Online`](@ref), and holds none at any depth, see [`refit_wrapper_path`](@ref). An `ArgumentError` is thrown otherwise, and it names the path to the wrapper.
  - `me` holds no [`FoldOnStep`](@ref) at any depth, see [`fold_rule_path`](@ref). An `ArgumentError` is thrown otherwise, and it names the path to the rule.
  - If [`supports_partial_fit`](@ref) answers `false` for `me`, it holds no [`SeedWindow`](@ref) at any depth, see [`assert_refit_windows`](@ref). An `ArgumentError` is thrown otherwise, and it names the path to the rule.

# Returns

  - `nothing`.

# Related

  - [`ForecastReversion`](@ref)
  - [`ForecastTracking`](@ref)
  - [`Online`](@ref)
  - [`assert_refit_windows`](@ref)
"""
function assert_forecaster(me::AbstractExpectedReturnsEstimator)::Nothing
    path = refit_wrapper_path(me)
    @argcheck(isnothing(path),
              ArgumentError("`$(typeof(me).name.name)` holds an `Online` at `$(path)`, and the forecaster slot of an online selection rule refuses it: the head's rows buffer is the buffer, capped by what the rule tree reads, and a second one would hold the rows twice. Hand the slot the estimator the wrapper holds; one with an exact fold is folded on the Rule State, and one without is refit from the head's rows."))
    rule = fold_rule_path(me)
    @argcheck(isnothing(rule),
              ArgumentError("the forecaster `$(nameof(typeof(me)))` holds a `FoldOnStep` at `$(rule)`, and an online selection head fits a prior again over the rows that it holds. Set the rule to `RefitOnRead()`."))
    if !supports_partial_fit(me)
        assert_refit_windows((; me), "the forecaster slot of an online selection rule")
    end
    return nothing
end
function assert_forecaster(::Online)::Nothing
    return throw(ArgumentError("`Online` does not wrap the forecaster of an online selection rule: the head's rows buffer is the buffer, capped by what the rule tree reads, and a second one would hold the rows twice. Hand the slot the estimator the wrapper holds; one with an exact fold is folded on the Rule State, and one without is refit from the head's rows."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the state that a forecast-reading rule seeds.

The state is a [`ForecasterState`](@ref) over a forecaster that folds, and `nothing` for a forecaster that the rule fits again from the rows of the head.

# Validation

  - A forecaster that folds carries no partial-fit state at the seed. An `ArgumentError` is thrown otherwise. The head starts cold, and a state folded elsewhere would make the forecast of the first row read rows that the head never saw.

# Related

  - [`ForecasterState`](@ref)
  - [`rule_state_seed`](@ref)
  - [`supports_partial_fit`](@ref)
"""
function forecaster_seed(me::AbstractExpectedReturnsEstimator)
    if !supports_partial_fit(me)
        return nothing
    end
    @argcheck(isnothing(online_entry_state(me)),
              ArgumentError("the forecaster `$(typeof(me).name.name)` enters the online selection head carrying a partial-fit state, and the head starts cold. Hand the slot the estimator with its `cache` at `nothing`."))
    return ForecasterState(me)
end
"""
    forecast_relative(me::AbstractExpectedReturnsEstimator, st::Nothing, x::AbstractVector, rows, step::Option{<:ProjectionStep})
    forecast_relative(me::AbstractExpectedReturnsEstimator, st::ForecasterState, x::AbstractVector, rows, step::Option{<:ProjectionStep})

Advances the forecaster of a rule by the row `x`, and returns its Price Relative Forecast.

The fold arm folds a forecaster on a [`ForecasterState`](@ref) on the row, and reads the forecast from its state. The refit arm fits a forecaster with no state again on the rows that the head holds, which include the row. Outside the head, with no rows, the fold arm folds the finite `x .- 1`, and the refit arm fits the row alone.

Both arms read the rows that the head holds, a [`ReturnsResult`](@ref), as the batch verb reads them, with the gaps and the active mask. The refit arm reduces to the Coverage Universe of the window. So a plain forecaster gives `NaN`, and the step leaves the asset out at a zero weight, when the asset has a gap anywhere in the window. A mask-aware forecaster gives the forecast from the rows that it has.

The fold arm folds the last of those rows, which is the current row as the head received it, under its active mask. The running statistic of a plain moment forecaster is then `NaN` from the first gap on, which is the Coverage Universe of the prefix. A mask-aware forecaster freezes, resets or admits the asset again by its own policy. A folding price-level statistic resets the asset that the mask turns off, and gives `NaN` until it has folded a level, so a relisted asset starts cold.

# Mathematical definition

```math
\\begin{align}
\\hat{x}_{t+1, i} &= \\begin{cases} 1 + \\hat{\\mu}_i & \\text{if } \\hat{\\mu}_i \\text{ is finite}\\,, \\\\ 1 & \\text{if no } \\hat{\\mu}_j \\text{ is finite}\\,, \\\\ \\text{NaN} & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:xhat_fc])
  - ``\\hat{\\mu}_i``: Expected return of asset ``i`` that the forecaster estimates after the row of period ``t``.
  - $(math_dict[:t_period])

An entry of `NaN` marks an asset that the forecaster cannot price, and [`investable_mask`](@ref) reads it. A forecast of one in every asset is flat, and the step of every rule holds on a flat forecast. The refit arm gives a flat forecast too in two cases:

  - The rows are too few for the forecaster. They can be fewer than [`forecast_min_rows`](@ref). They are also too few when [`fit_rows_message`](@ref) gives a cause from the number of assets. A robust scatter of ``p`` assets needs more than ``p`` rows, for example. Such rows are the normal start of a run, so the refit arm gives no message. No later row cures a window of a fixed length that is full and still too short. [`warn_short_window`](@ref) logs that one time.
  - No asset is in the Coverage Universe of a plain forecaster in the head's frame, through [`covered_window_fit`](@ref). A forecaster over every row of the head can meet such rows. An asset that lists late has a gap at its first rows.

A gap of the benchmark in the head's frame is a gap of an asset, as in the batch fit. A gap of a matrix benchmark at a cell is a gap of its asset. A gap of a vector benchmark, a Shared Series, drops its row from the fit of both arms.

# Algorithm

With no state, the refit arm:

 1. Take the forecaster `me` cut at the kept rows, the returns `X`, the Asset Panel `pnl` and the implied-volatility keywords `vols` with [`refit_rows`](@ref). The cut drops each row with a gap of a vector benchmark in the head's frame, as the batch [`prior`](@ref) does.
 2. The rows are too few when `X` has fewer than [`forecast_min_rows`](@ref), or when [`fit_rows_message`](@ref) gives a cause. In that case call [`warn_short_window`](@ref), and return `nothing` and a flat forecast. Stop.
 3. Estimate the expected returns with `mean(me, X, pnl; dims = 1, vols...)`, through [`covered_window_fit`](@ref). When no asset is in the Coverage Universe of `X`, `iv` and `pnl`, return `nothing` and a flat forecast. Stop. `X` is in the head's frame, so a gap of a matrix benchmark there is a gap of its asset, as a listing gap is.
 4. Return `nothing` and one plus the expected returns, through [`forecast_where_defined`](@ref).

With a [`ForecasterState`](@ref), the fold arm:

 1. Fold the forecaster `st.me` with [`partial_fit!`](@ref). When `rows` holds the rows, fold the last row of their returns in the head's frame, which [`head_frame_returns`](@ref) gives, under the mask of [`last_active_mask`](@ref). When that row has a gap of a vector benchmark in the head's frame, fold nothing, as the refit arm drops the row. When `rows` is `nothing`, fold `x .- 1`, which is in the head's frame too.
 2. Read the expected returns from the state of the folded forecaster.
 3. Return the new [`ForecasterState`](@ref) and one plus the expected returns, through [`forecast_where_defined`](@ref).

# Arguments

  - `me`: The forecaster on the slot of the rule.
  - `st`: The state of the rule, which is what the rule keeps from one update to the next. It is a [`ForecasterState`](@ref), or `nothing` for a rule that keeps nothing.
  - `x`: The price relative of the row.
  - `rows`: The rows that the head holds through the row, as a [`ReturnsResult`](@ref), or `nothing`.
  - `step`: The [`ProjectionStep`](@ref) of the row, whose source `x_src` gives the head's frame, or `nothing` outside a fold.

# Returns

  - `(st', x̂)::Tuple`: The state of the rule after the row, and the forecast as a new vector.

# Related

  - [`ForecasterState`](@ref)
  - [`ForecastReversion`](@ref)
  - [`ForecastTracking`](@ref)
  - [`refit_rows`](@ref)
  - [`warn_short_window`](@ref)
"""
function forecast_relative(me::AbstractExpectedReturnsEstimator, ::Nothing,
                           x::AbstractVector, rows::Option{<:ReturnsResult},
                           step::Option{<:ProjectionStep})
    flat = () -> fill(one(eltype(x)), length(x))
    return nothing,
           refit_rows(me, rows, x, step) do mec, X, pnl, vols
               if size(X, 1) < forecast_min_rows(mec) ||
                  !isnothing(fit_rows_message(mec, X, pnl))
                   warn_short_window(mec, X, pnl)
                   return flat()
               end
               return covered_window_fit(flat, X, get(vols, :iv, nothing), pnl) do
                   mu = Statistics.mean(mec, X, pnl; dims = 1, vols...)
                   return forecast_where_defined(one(eltype(x)) .+ vec(mu))
               end
           end
end
function forecast_relative(::AbstractExpectedReturnsEstimator, st::ForecasterState,
                           x::AbstractVector, ::Nothing, ::Option{<:ProjectionStep})
    me = partial_fit!(st.me, x .- one(eltype(x)))
    return ForecasterState(me),
           forecast_where_defined(one(eltype(x)) .+ vec(Statistics.mean(me)))
end
function forecast_relative(::AbstractExpectedReturnsEstimator, st::ForecasterState,
                           x::AbstractVector, rows::ReturnsResult,
                           step::Option{<:ProjectionStep})
    # A gap of a Shared Series at the row leaves no asset a value there. The refit arm drops
    # such a row, so the fold skips it, as the carry fold of a prior does.
    t = size(rows.X, 1)
    me = if shared_row_finite(shared_benchmark(rows.B, projection_step_source(step)), t)
        partial_fit!(st.me, view(head_frame_returns(rows, step), t, :);
                     amsk = last_active_mask(rows.pnl))
    else
        st.me
    end
    return ForecasterState(me),
           forecast_where_defined(one(eltype(x)) .+ vec(Statistics.mean(me)))
end
"""
    short_full_window(est, X::MatNum, pnl::Option{<:AssetPanel})
    short_full_window(est::Union{WindowedExpectedReturns, WindowedCovariance,
                                 WindowedVariance, WindowedCoskewness, WindowedCokurtosis},
                      X::MatNum, pnl::Option{<:AssetPanel})
    short_full_window(::Any, ::MatNum, ::Option{<:AssetPanel})

Returns the first windowed estimator in a tree whose window is full and too short for its fit, or `nothing`.

A forecaster with too few rows waits for more rows. A window of `w` rows never gives its inner estimator more than `w` of them. A full window that is too short thus stays too short. The function tells the two apart.

# Algorithm

 1. Walk the fields of [`estimator_fields`](@ref) in order, and return the first answer that is not `nothing`.
 2. Return a windowed estimator itself when its inner estimator gives no answer and [`window_stays_short`](@ref) answers `true`.
 3. Otherwise, return `nothing`.

# Arguments

  - `est`: The estimator, or any value a field holds.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])

# Returns

  - `est′`: The windowed estimator, or `nothing`.

# Related

  - [`warn_short_window`](@ref)
  - [`fit_rows_message`](@ref)
"""
function short_full_window(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator},
                           X::MatNum, pnl::Option{<:AssetPanel})
    for f in estimator_fields(est)
        short = short_full_window(getfield(est, f), X, pnl)
        if !isnothing(short)
            return short
        end
    end
    return nothing
end
function short_full_window(est::Union{WindowedExpectedReturns, WindowedCovariance,
                                      WindowedVariance, WindowedCoskewness,
                                      WindowedCokurtosis}, X::MatNum,
                           pnl::Option{<:AssetPanel})
    # The declaration of every windowed type sets the inner estimator as the first field.
    short = short_full_window(getfield(est, 1), X, pnl)
    if !isnothing(short)
        return short
    end
    return window_stays_short(est, est.window, X, pnl) ? est : nothing
end
function short_full_window(::Any, ::MatNum, ::Option{<:AssetPanel})
    return nothing
end
"""
    window_stays_short(est, window::Integer, X::MatNum, pnl::Option{<:AssetPanel}) -> Bool
    window_stays_short(est, window, X::MatNum, pnl::Option{<:AssetPanel}) -> Bool

Returns whether the window of a windowed estimator is full on the rows `X`, and its fit needs more rows.

The fit needs more rows in each of these cases:

  - [`fit_rows_message`](@ref) gives a cause.
  - The window holds one row, and [`holds_second_moment`](@ref) answers `true`.
  - The window is below [`fit_min_rows`](@ref).

Only a window that is a number of rows has a fixed length, so any other window answers `false`.

# Arguments

  - `est`: The windowed estimator.
  - `window`: Its window.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])

# Returns

  - `flag::Bool`: `true` when no later row gives the fit enough rows.

# Related

  - [`short_full_window`](@ref)
"""
function window_stays_short(est, window::Integer, X::MatNum, pnl::Option{<:AssetPanel})
    needs = max(holds_second_moment(est) ? 2 : 1, fit_min_rows(est))
    return size(X, 1) >= window &&
           (window < needs || !isnothing(fit_rows_message(est, X, pnl)))
end
function window_stays_short(::Any, ::Any, ::MatNum, ::Option{<:AssetPanel})
    return false
end
"""
    warn_short_window(me::AbstractExpectedReturnsEstimator, X::MatNum, pnl::Option{<:AssetPanel}) -> nothing

Logs one warning when a forecaster reads a full window that is too short for its fit.

The refit arm of [`forecast_relative`](@ref) calls this function on rows that are too few for the forecaster. A forecaster that waits for more rows gives no message. A window of a fixed length that [`short_full_window`](@ref) finds gives a warning that names the estimator, its window and the number of assets. Each window logs it one time.

# Arguments

  - `me`: The forecaster.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])

# Returns

  - `nothing`.

# Related

  - [`short_full_window`](@ref)
  - [`forecast_relative`](@ref)
  - [`log_limit`](@ref)
"""
function warn_short_window(me::AbstractExpectedReturnsEstimator, X::MatNum,
                           pnl::Option{<:AssetPanel})
    short = short_full_window(me, X, pnl)
    if isnothing(short)
        return nothing
    end
    name, window = nameof(typeof(short)), short.window
    @warn("the forecaster `$(nameof(typeof(me)))` of an online selection rule reads a `$(name)` of $(window) observations, and its fit needs more of them over $(size(X, 2)) assets. No later row makes the window longer, so the forecast is flat while the window is too short, and the rule trades nothing on it. Give a longer window.",
          maxlog = log_limit(:warn, 1), _id = @log_id(name, window))
    return nothing
end
"""
    last_active_mask(pnl::Nothing)
    last_active_mask(pnl::AssetPanel)

Returns the active mask of the last row of an Asset Panel, or `nothing` when there is no panel or the panel is static.

The fold arm of [`forecast_relative`](@ref) folds the current row under this mask.

# Related

  - [`forecast_relative`](@ref)
  - [`panel_is_static`](@ref)
"""
function last_active_mask(::Nothing)
    return nothing
end
function last_active_mask(pnl::AssetPanel)
    if panel_is_static(pnl)
        return nothing
    end
    return view(pnl.amsk, size(pnl.amsk, 1), :)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the number of rows that a forecaster needs before the refit arm of [`forecast_relative`](@ref) reads it.

Below this number the refit arm gives a flat forecast. The number does not depend on the number of assets. [`fit_rows_message`](@ref) states a limit that does, and the refit arm reads both.

# Mathematical definition

```math
\\begin{align}
n_{\\min} &= \\max\\left(n_2,\\, n_{\\mathrm{fit}}\\right)\\,.
\\end{align}
```

Where:

  - ``n_{\\min}``: Least number of rows of the refit arm.
  - ``n_2``: Two when the estimator tree holds a covariance, variance or prior estimator, whose second moment is undefined on one row, and one otherwise. [`holds_second_moment`](@ref) decides it.
  - ``n_{\\mathrm{fit}}``: Least number of rows that the estimator states through [`fit_min_rows`](@ref).

# Related

  - [`forecast_relative`](@ref)
  - [`fit_min_rows`](@ref)
"""
function forecast_min_rows(me::AbstractExpectedReturnsEstimator)
    return max(holds_second_moment(me) ? 2 : 1, fit_min_rows(me))
end
"""
    holds_second_moment(est)

Returns whether an estimator tree holds a covariance, variance or prior estimator at any depth.

# Algorithm

 1. When `est` is a covariance, variance or prior estimator, or a `StatsBase.CovarianceEstimator`, return `true`. Stop.
 2. When `est` is another estimator, call the function on each field that [`estimator_fields`](@ref) names, and return `true` when any call returns `true`.
 3. Return `false` for a value that is not an estimator.

# Related

  - [`forecast_min_rows`](@ref)
"""
function holds_second_moment(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    return any(f -> holds_second_moment(getfield(est, f)), estimator_fields(est))
end
function holds_second_moment(::Union{AbstractCovarianceEstimator,
                                     StatsBase.CovarianceEstimator,
                                     AbstractVarianceEstimator, AbstractPriorEstimator})
    return true
end
function holds_second_moment(::Any)
    return false
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads each non-finite entry of a Price Relative Forecast as one.

It gives the diagonal of [`scale_relative`](@ref), so the step on an asset that the `scale` statistic cannot give is not scaled.

# Related

  - [`scale_relative`](@ref)
  - [`forecast_where_defined`](@ref)
"""
function flat_where_undefined(xhat::AbstractVector)
    return [isfinite(v) ? v : one(v) for v in xhat]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads each non-finite entry of a Price Relative Forecast as `NaN`, the mark of an asset that the forecaster cannot price.

The step of the rule leaves such an asset out with [`investable_mask`](@ref), and gives it a zero weight, as a batch optimiser does with an asset that its prior cannot price. A forecaster that prices no asset states no universe. The forecast is then flat, so the step holds. This happens over the first rows of a forecaster whose estimate is undefined on them, such as a variance over one observation.

# Related

  - [`forecast_relative`](@ref)
  - [`investable_mask`](@ref)
"""
function forecast_where_defined(xhat::AbstractVector)
    if !any(isfinite, xhat)
        return fill(one(eltype(xhat)), length(xhat))
    end
    return [isfinite(v) ? v : oftype(v, NaN) for v in xhat]
end
"""
    refit_rows(f, me, rows::ReturnsResult, x::AbstractVector, step::Option{<:ProjectionStep})
    refit_rows(f, me, rows::Nothing, x::AbstractVector, step::Option{<:ProjectionStep})
    refit_rows(f, me, rows::ReturnsResult, x_src::Option{<:AbstractReturnsSource}, kept::Option{<:VecInt})

Calls `f` with the forecaster of the refit arm, its returns, their Asset Panel, and the implied volatilities of the rows as keywords of `mean`.

When `rows` is a [`ReturnsResult`](@ref), the arm reads the rows as the batch [`prior`](@ref) reads its returns data, under the Shared Series rule. [`shared_series_rows`](@ref) at the source of the head finds the rows with no gap of a Shared Series, a vector benchmark under [`ExcessSource`](@ref). [`port_opt_view`](@ref) views every field of `rows` at them, as [`shared_series_cut`](@ref) does, and the rows take the estimation mask of [`benchmark_estimation_mask`](@ref). [`shared_series_estimator`](@ref) cuts each fixed observation weight of `me` at the same rows. A gap of the benchmark at a row leaves no asset an excess return there. The cut thus removes no value that an asset still had, and the forecast is the forecast of the rows with no gap.

The returns are the returns of the kept rows in the head's frame, through [`benchmark_relative_returns`](@ref) at the source of the head, [`projection_step_source`](@ref). The frame is `X - B` when the `x_src` of the [`ProjectionStep`](@ref) `step` is [`ExcessSource`](@ref), and `X` otherwise. The panel and the keywords are those of the kept rows. They are `iv`, `ivpa` and, when [`reads_timestamps`](@ref) answers `true` for `me`, the timestamps `ts`. A gap of a matrix benchmark is a series of one asset. The cut keeps its row, and the gap is a gap of the asset in the frame.

The method on `kept` takes the rows that [`shared_series_rows`](@ref) keeps, or `nothing` for every row. A window whose every row has a gap keeps no row. A Returns Result of no row does not exist, so `f` then gets a matrix of no row, no panel and no implied volatilities. The arm reads it as a window with too few rows, and [`scale_relative`](@ref) gives the identity on it.

Without a Returns Result, they are `me`, the current row as a matrix of one row, no panel and no keywords. The current row is in the head's frame already, because the head forms `x` from it.

The keywords go to every forecaster, as [`prior`](@ref) over a [`ReturnsResult`](@ref) gives them to every member. A [`PriorExpectedReturns`](@ref) gives them to its prior, so a member of the prior that reads them, such as an [`ImpliedVolatility`](@ref) covariance, reads the surface over the same rows. A [`WindowedExpectedReturns`](@ref) cuts `iv` and `ts` to its window first. Every other forecaster ignores them.

# Returns

  - `f(me', X, pnl, vols)`: The value of `f`. Its arguments are the forecaster and the returns at the kept rows in the head's frame, their Asset Panel or `nothing`, and the keywords. Each method calls `f` on arguments of concrete types, so a cut costs the common path no `Union` of the rows.

# Related

  - [`forecast_relative`](@ref)
  - [`scale_relative`](@ref)
  - [`shared_series_view`](@ref)
"""
function refit_rows(f::F, me, rows::ReturnsResult, ::AbstractVector,
                    step::Option{<:ProjectionStep}) where {F}
    x_src = projection_step_source(step)
    # A barrier on the kept rows: each method calls `f` on arguments of concrete types, so the
    # caller reads no `Union` of the cut and the whole rows, and boxes nothing.
    return refit_rows(f, me, rows, x_src, shared_series_rows(rows, x_src, false))
end
function refit_rows(f::F, me, rows::ReturnsResult, x_src::Option{<:AbstractReturnsSource},
                    ::Nothing) where {F}
    rd = benchmark_estimation_mask(rows, x_src)
    return f(me, benchmark_relative_returns(rd, x_src)::MatNum, rd.pnl,
             (; iv = rd.iv, ivpa = rd.ivpa, ts_kwargs(me, rd)...))
end
function refit_rows(f::F, me, rows::ReturnsResult, x_src::Option{<:AbstractReturnsSource},
                    kept::VecInt) where {F}
    if isempty(kept)
        # A Returns Result of no row does not exist.
        return f(me, similar(rows.X, 0, size(rows.X, 2)), nothing,
                 (; iv = nothing, ivpa = nothing))
    end
    return refit_rows(f, shared_series_estimator(me, kept, size(rows.X, 1)),
                      port_opt_view(rows, kept, :), x_src, nothing)
end
function refit_rows(f::F, me, ::Nothing, x::AbstractVector,
                    ::Option{<:ProjectionStep}) where {F}
    return f(me, reshape(x .- one(eltype(x)), 1, :), nothing, (;))
end
"""
    scale_relative(scale::Nothing, x::AbstractVector, rows, step)
    scale_relative(scale::AbstractPriceLevelStatistic, x::AbstractVector, rows, step::Option{<:ProjectionStep})

Returns the diagonal of the preconditioner of a [`ForecastReversion`](@ref) step, or `nothing` for the identity.

The diagonal is the Price Relative Forecast of the `scale` statistic, fit on the rows that the head holds, or on the current row alone when `rows` is `nothing`, in the frame of the [`ProjectionStep`](@ref) `step`. The rows drop each row with a gap of a vector benchmark in that frame, through [`refit_rows`](@ref), as the refit arm of [`forecast_relative`](@ref) does. An entry that the statistic cannot give is one, through [`flat_where_undefined`](@ref), so the step on that asset is not scaled. When the cut keeps no row, every entry is one. Every entry is one too when no asset is in the Coverage Universe of the rows in that frame, through [`covered_window_fit`](@ref).

# Related

  - [`ForecastReversion`](@ref)
  - [`ReweightedPriceRelativeTracking`](@ref)
"""
function scale_relative(::Nothing, ::AbstractVector, ::Any, ::Any)
    return nothing
end
function scale_relative(scale::AbstractPriceLevelStatistic, x::AbstractVector,
                        rows::Option{<:ReturnsResult}, step::Option{<:ProjectionStep})
    flat = () -> fill(one(eltype(x)), length(x))
    return refit_rows(PriceLevelExpectedReturns(; stat = scale), rows, x, step
                      ) do me, X, pnl, vols
        if isempty(X)
            return flat()
        end
        return covered_window_fit(flat, X, get(vols, :iv, nothing), pnl) do
            mu = Statistics.mean(me, X, pnl; dims = 1, vols...)
            return flat_where_undefined(one(eltype(x)) .+ vec(mu))
        end
    end
end
"""
$(DocStringExtensions.TYPEDEF)

Moves the allocation by the least amount that gives a forecast return of at least `eps`, then projects.

Five rules share this passive-aggressive step: the moving average reversion of [lihoi2012](@citet), the robust median reversion of [huang2013](@citet), the reweighted price relative tracking of [lai2018rprt](@citet), the Gaussian weighting reversion of [caiye2019](@citet) and the local adaptive learning of [guanan2019](@citet). The five rules differ only in the statistic on the `me` slot. [`MovingAverageReversion`](@ref), [`ExponentialMovingAverageReversion`](@ref), [`RobustMedianReversion`](@ref), [`ReweightedPriceRelativeTracking`](@ref), [`GaussianWeightingReversion`](@ref) and [`LocalAdaptiveLearning`](@ref) fill the slot with the statistic of each rule.

Any expected-returns estimator can sit on the slot, for example a mean of past returns, a shrunk mean, or the mean of a Prior through [`PriorExpectedReturns`](@ref). [`forecast_relative`](@ref) advances it. The rule fits a forecaster that does not fold again on every row that the head holds, because [`rows_needed`](@ref) returns `nothing` for it. So each step costs one fit over the whole prefix.

The rule bets on the reversion that the forecast encodes. It gains on a market that reverts and loses on a market that trends.

# Mathematical definition

```math
\\begin{align}
\\lambda_t &= \\max\\left(0, \\frac{\\epsilon - \\langle \\boldsymbol{w}_t, \\hat{\\boldsymbol{x}}_{t+1} \\rangle}{\\lVert \\tilde{\\boldsymbol{x}}_{t+1} \\rVert^2}\\right)\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left( \\boldsymbol{w}_t + \\lambda_t \\mathbf{D}_{t+1} \\tilde{\\boldsymbol{x}}_{t+1} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:xhat_fc])
  - $(math_dict[:xtilde_fc])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:t_period])
  - ``\\epsilon``: Target of the forecast return ``\\langle \\boldsymbol{w}, \\hat{\\boldsymbol{x}}_{t+1} \\rangle``, the `eps` field.
  - ``\\lambda_t``: Step multiplier, zero when ``\\tilde{\\boldsymbol{x}}_{t+1} = \\boldsymbol{0}``.
  - ``\\mathbf{D}_{t+1}``: Diagonal preconditioner. It is the identity when `scale` is `nothing`, and otherwise the diagonal matrix of the Price Relative Forecast of the `scale` statistic.
  - $(math_dict[:Proj_W_euclid])

Without a preconditioner, the vector inside the projection solves the programme of [lihoi2012](@cite), [huang2013](@cite), [lai2018rprt](@cite), [caiye2019](@cite) and [guanan2019](@cite), ``\\underset{\\boldsymbol{w}}{\\min} \\; \\tfrac{1}{2} \\lVert \\boldsymbol{w} - \\boldsymbol{w}_t \\rVert^2`` subject to ``\\langle \\boldsymbol{w}, \\hat{\\boldsymbol{x}}_{t+1} \\rangle \\geq \\epsilon`` and ``\\boldsymbol{1}^\\intercal \\boldsymbol{w} = 1``. The projection then restores the bounds. The reweighted price relative tracking keeps the same ``\\lambda_t`` with the preconditioner. In general its vector then leaves the budget hyperplane and misses the target ``\\epsilon``, and the projection restores the budget.

The sign of the step is opposite to the sign of [`PassiveAggressiveMeanReversion`](@ref), because ``\\hat{\\boldsymbol{x}}_{t+1}`` forecasts the next price relative, where that rule reads the last one.

# Algorithm

[`online_update!`](@ref) runs these steps at the row `x` of the period, from the allocation `w`.

 1. Advance the forecaster with [`forecast_relative`](@ref), which gives the state of the forecaster and the forecast `xhat`. The state of the rule, what the rule keeps from one update to the next, is an [`AllocationIterateState`](@ref). It holds the iterate `u` of the rule, which is `w` while every asset is active, and the state of the forecaster, a [`ForecasterState`](@ref) or `nothing`.
 2. Centre the forecast, which gives `dev`, and take its squared norm `denom`.
 3. Form the multiplier `lam`: zero when `denom` is zero, and ``\\lambda_t`` otherwise.
 4. Form the diagonal `D` of the preconditioner with [`scale_relative`](@ref), or `nothing`.
 5. Form the raw step `q = w .+ lam .* dev`, or `q = w .+ lam .* D .* dev` with a preconditioner.
 6. Project `q` onto the set with [`project`](@ref), with the [`price_adjusted_allocation`](@ref) of `w` after the row. Return `st` and the new allocation.

Steps 2 to 6 run on the assets that the forecaster prices, and the new allocation holds a zero at every other one, see [`ForecastReadingRule`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastReversion(;
        me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(),
        eps::Real = 10,
        scale::Option{<:AbstractPriceLevelStatistic} = nothing,
        proj::EuclideanProjection = EuclideanProjection()
    ) -> ForecastReversion

Keywords correspond to the struct's fields. The rule needs the larger of the rows that the forecaster reads and the rows that the scale reads, so the head holds the rows of both. A forecaster that folds reads the current row alone.

## Validation

  - `eps > 0`. A `DomainError` is thrown otherwise.
  - `me` is not an [`Online`](@ref) wrapper, and holds none. An `ArgumentError` is thrown otherwise, and it names the wrapper.
  - If `me` does not fold, no field in its tree holds a [`SeedWindow`](@ref), because the head fits it again at each row. An `ArgumentError` that names the field is thrown otherwise. A forecaster that folds keeps the window of its first fit.

# Examples

```jldoctest
julia> ForecastReversion()
ForecastReversion
     me ┼ PriceLevelExpectedReturns
        │   stat ┼ MovingAverage
        │        │   window ┴ Int64: 5
    eps ┼ Int64: 10
  scale ┼ nothing
   proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`MovingAverageReversion`](@ref)
  - [`RobustMedianReversion`](@ref)
  - [`ExponentialMovingAverageReversion`](@ref)
  - [`ReweightedPriceRelativeTracking`](@ref)
  - [`GaussianWeightingReversion`](@ref)
  - [`LocalAdaptiveLearning`](@ref)
  - [`PriceLevelExpectedReturns`](@ref)
  - [`PassiveAggressiveMeanReversion`](@ref)
  - [`ForecastTracking`](@ref)
  - [`forecast_relative`](@ref)

# References

  - $(ref_dict[:lihoi2012]) Proposition 1 and Algorithm 2.
  - $(ref_dict[:huang2013]) Section 4.3, Proposition 2 and Algorithm 2.
  - $(ref_dict[:lai2018rprt])
  - $(ref_dict[:liluoxu2023]) Equations 8 to 11 and 18. $(ref_dict[:no_original_source])
  - $(ref_dict[:caiye2019]) Equations 11 and 12 and Algorithm 3.
  - $(ref_dict[:guanan2019]) Section 4.2, Equations 8, 11 and 12 and Algorithm 1.
"""
@concrete struct ForecastReversion <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    $(field_dict[:forecaster])
    """
    me
    """
    Target of the forecast return. A larger target gives a longer step.
    """
    eps
    """
    The statistic whose Price Relative Forecast preconditions the step, or `nothing` for the identity.
    """
    scale
    """
    $(field_dict[:proj])
    """
    proj
    function ForecastReversion(me::AbstractExpectedReturnsEstimator, eps::Real,
                               scale::Option{<:AbstractPriceLevelStatistic},
                               proj::EuclideanProjection)
        assert_forecaster(me)
        @argcheck(eps > zero(eps), DomainError(eps, "eps must be positive"))
        return new{typeof(me), typeof(eps), typeof(scale), typeof(proj)}(me, eps, scale,
                                                                         proj)
    end
end
function ForecastReversion(me::Online, ::Real, ::Option{<:AbstractPriceLevelStatistic},
                           ::EuclideanProjection)
    return assert_forecaster(me)
end
function ForecastReversion(;
                           me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(),
                           eps::Real = 10,
                           scale::Option{<:AbstractPriceLevelStatistic} = nothing,
                           proj::EuclideanProjection = EuclideanProjection())::ForecastReversion
    return ForecastReversion(me, eps, scale, proj)
end
function rows_needed(alg::ForecastReversion)
    return rows_needed_max(rows_needed(alg.me), window_rows(alg.scale))
end
"""
    forecast_step(alg::ForecastReversion, w::AbstractVector, what::AbstractVector, xhat::AbstractVector, imsk::Option{BitVector}, x::AbstractVector, rows, step::Option{<:ProjectionStep})
    forecast_step(alg::ForecastTracking, w::AbstractVector, what::AbstractVector, xhat::AbstractVector, imsk, x::AbstractVector, rows, step)
    forecast_step(alg::KernelTrendTracking, w::AbstractVector, what::AbstractVector, xhat::AbstractVector, imsk, x::AbstractVector, rows, step)
    forecast_step(alg::TransactionCostOptimisation, w::AbstractVector, what::AbstractVector, xhat::AbstractVector, imsk, x::AbstractVector, rows, step)
    forecast_step(alg::ShortTermSparsePortfolio, w::AbstractVector, what::AbstractVector, xhat::AbstractVector, imsk, x::AbstractVector, rows, step)

Returns the raw step of a rule that reads a Price Relative Forecast, over the assets that the forecaster prices.

The docstring of each rule states its step. [`online_update!`](@ref) reduces the three vectors to the Investable Mask of the forecast, and projects the step at that mask. A forecast that prices every asset has no mask, so the vectors are the full ones.

# Arguments

  - `alg`: The rule.
  - `w`: The allocation of the step, reduced to the mask.
  - `what`: The Price-Adjusted Allocation of the step, reduced to the mask.
  - `xhat`: The Price Relative Forecast, reduced to the mask.
  - `imsk`: The Investable Mask of the forecast, or `nothing` when the forecaster prices every asset. [`ForecastReversion`](@ref) reduces its preconditioner to it.
  - `x`: The price relative of the row over the full universe.
  - `rows`: The rows that the head holds through the row, a [`ReturnsResult`](@ref), or `nothing`.
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold. [`ForecastReversion`](@ref) reads the rows of its `scale` in the frame of the step.

# Returns

  - `q::AbstractVector`: The raw step, reduced to the mask.

# Related

  - [`ForecastReadingRule`](@ref)
  - [`forecast_relative`](@ref)
  - [`project`](@ref)
"""
function forecast_step(alg::ForecastReversion, w::AbstractVector, ::AbstractVector,
                       xhat::AbstractVector, imsk::Option{BitVector}, x::AbstractVector,
                       rows, step::Option{<:ProjectionStep})
    dev = xhat .- sample_mean(xhat)
    denom = sum(abs2, dev)
    lam = if iszero(denom)
        zero(denom)
    else
        max(zero(denom), (alg.eps - LinearAlgebra.dot(w, xhat)) / denom)
    end
    D = scale_relative(alg.scale, x, rows, step)
    return if isnothing(D)
        w .+ lam .* dev
    else
        w .+ lam .* investable_weights_view(imsk, D) .* dev
    end
end
"""
    MovingAverageReversion(; window::Integer = 5, eps::Real = 10, proj::EuclideanProjection = EuclideanProjection())

Builds the on-line moving average reversion, OLMAR.

It is the rule of [lihoi2012](@citet). It is a [`ForecastReversion`](@ref) whose forecast is the [`MovingAverage`](@ref) of the last `window` price levels over the last price. The defaults `window = 5` and `eps = 10` are the values of [lihoi2012](@cite). `window` is the horizon of the reversion, and a search over `"alg.me.alg.window"` tunes it.

The algorithm of [lihoi2012](@citet) takes `eps > 1` and `window >= 3`, and the algorithm of [li2015olmar](@citet) takes `window >= 2`. At two levels the average is the mean of the current price and the previous price. The step is defined for any positive `eps`, so the constructor admits `eps > 0` and `window >= 2`. With `eps <= 1` the step moves only when the forecast return of the held allocation is below `eps`, which is a forecast loss.

# Examples

```jldoctest
julia> MovingAverageReversion(; window = 3)
ForecastReversion
     me ┼ PriceLevelExpectedReturns
        │   stat ┼ MovingAverage
        │        │   window ┴ Int64: 3
    eps ┼ Int64: 10
  scale ┼ nothing
   proj ┴ EuclideanProjection()
```

# Related

  - [`ForecastReversion`](@ref)
  - [`MovingAverage`](@ref)
  - [`RobustMedianReversion`](@ref)
  - [`ExponentialMovingAverageReversion`](@ref)

# References

  - $(ref_dict[:lihoi2012]) Equation 1, Algorithms 1 and 2 and Section 5.
  - $(ref_dict[:li2015olmar]) Algorithm 2.
"""
function MovingAverageReversion(; window::Integer = 5, eps::Real = 10,
                                proj::EuclideanProjection = EuclideanProjection())::ForecastReversion
    return ForecastReversion(;
                             me = PriceLevelExpectedReturns(;
                                                            stat = MovingAverage(;
                                                                                 window = window)),
                             eps = eps, proj = proj)
end
"""
    ExponentialMovingAverageReversion(; alpha::Real = 0.5, eps::Real = 10, proj::EuclideanProjection = EuclideanProjection())

Builds the second form of the on-line moving average reversion, OLMAR-2.

It is the rule of [li2015olmar](@citet). It is a [`ForecastReversion`](@ref) whose forecast is the [`ExponentialMovingAverage`](@ref) of the price levels over the last price. `eps = 10` is the value of Section 5.2 of [li2015olmar](@cite). [li2015olmar](@citet) give no default `alpha`, and the sensitivity study of Section 5.6 in that work finds the wealth high for `alpha` strictly between 0 and 1. The library takes `0.5`, the value that Section IV of [lai2018ppt](@cite) sets for OLMAR.

The average starts at the first price, as the expansion of Equation 2 of [li2015olmar](@cite) does, so the forecast after one level is one. The statistic folds, so the rule carries one vector and the head holds only the current row.

# Examples

```jldoctest
julia> ExponentialMovingAverageReversion()
ForecastReversion
     me ┼ PriceLevelExpectedReturns
        │   stat ┼ ExponentialMovingAverage
        │        │   alpha ┴ Float64: 0.5
    eps ┼ Int64: 10
  scale ┼ nothing
   proj ┴ EuclideanProjection()
```

# Related

  - [`ForecastReversion`](@ref)
  - [`ExponentialMovingAverage`](@ref)
  - [`MovingAverageReversion`](@ref)

# References

  - $(ref_dict[:li2015olmar]) Equation 2, Algorithms 2 and 3, Section 5.2 and Section 5.6.
  - $(ref_dict[:lai2018ppt]) Section IV.
"""
function ExponentialMovingAverageReversion(; alpha::Real = 0.5, eps::Real = 10,
                                           proj::EuclideanProjection = EuclideanProjection())::ForecastReversion
    return ForecastReversion(;
                             me = PriceLevelExpectedReturns(;
                                                            stat = ExponentialMovingAverage(;
                                                                                            alpha = alpha)),
                             eps = eps, proj = proj)
end
"""
    RobustMedianReversion(; window::Integer = 5, eps::Real = 5, max_iters::Integer = 100, tol::Real = 1e-8, proj::EuclideanProjection = EuclideanProjection())

Builds the robust median reversion, RMR.

It is the rule of [huang2013](@citet). It is a [`ForecastReversion`](@ref) whose forecast is the [`SpatialMedian`](@ref) of the last `window` price levels over the last price. The defaults `window = 5` and `eps = 5` are the values of Section 5.1 of [huang2013](@cite). Section 4.1 of [huang2013](@cite) gives the spatial median a breakdown point of one half and the mean a breakdown point of zero, so one extreme price moves a mean without limit and moves a spatial median very little.

The library reads the median on the rebuilt price path, with the last level of each asset at one. Its iteration stops by a rule different from the rule of [huang2013](@cite). [`SpatialMedian`](@ref) states both differences. Section 5.1 of [huang2013](@cite) allows 200 iterations, and the library allows `max_iters = 100`.

# Examples

```jldoctest
julia> RobustMedianReversion(; window = 3)
ForecastReversion
     me ┼ PriceLevelExpectedReturns
        │   stat ┼ SpatialMedian
        │        │      window ┼ Int64: 3
        │        │   max_iters ┼ Int64: 100
        │        │         tol ┴ Float64: 1.0e-8
    eps ┼ Int64: 5
  scale ┼ nothing
   proj ┴ EuclideanProjection()
```

# Related

  - [`ForecastReversion`](@ref)
  - [`SpatialMedian`](@ref)
  - [`MovingAverageReversion`](@ref)

# References

  - $(ref_dict[:huang2013]) Section 4.1, Section 4.3 and Section 5.1, Equations 1 to 3, Proposition 2 and Algorithm 3.
"""
function RobustMedianReversion(; window::Integer = 5, eps::Real = 5,
                               max_iters::Integer = 100, tol::Real = 1e-8,
                               proj::EuclideanProjection = EuclideanProjection())::ForecastReversion
    return ForecastReversion(;
                             me = PriceLevelExpectedReturns(;
                                                            stat = SpatialMedian(;
                                                                                 window = window,
                                                                                 max_iters = max_iters,
                                                                                 tol = tol)),
                             eps = eps, proj = proj)
end
"""
    ReweightedPriceRelativeTracking(; window::Integer = 5, theta::Real = 0.8, eps::Real = 50, proj::EuclideanProjection = EuclideanProjection())

Builds the reweighted price relative tracking, RPRT.

It is the rule of [lai2018rprt](@citet). It is a [`ForecastReversion`](@ref) whose forecast is the [`ReweightedPriceRelative`](@ref) recursion. The [`MovingAverage`](@ref) forecast of the same `window` preconditions its step.

Equations 8 to 11 of [liluoxu2023](@cite) restate the forecast and the step of [lai2018rprt](@cite), which is not open access. They leave the multiplier of the step to Equation 18, which states it for the rule that [liluoxu2023](@citet) build on the forecast, in the same form. The MATLAB code that accompanies [lai2018rprt](@cite) runs the same recursion. The code seeds the forecast at one, and the restatement seeds it at the first price relative, which [`ReweightedPriceRelative`](@ref) follows. The defaults `theta = 0.8`, `eps = 50` and `window = 5` are the values of that code. In its first `window` periods the code preconditions with the last price relative, and the library uses the moving average of the levels that it has.

With `eps = 50` the forecast return is below the target at every step, so the step always moves. The projected answer is then almost one-hot, as the answers of the tracking rules at their defaults are.

# Examples

```jldoctest
julia> ReweightedPriceRelativeTracking()
ForecastReversion
     me ┼ PriceLevelExpectedReturns
        │   stat ┼ ReweightedPriceRelative
        │        │   theta ┴ Float64: 0.8
    eps ┼ Int64: 50
  scale ┼ MovingAverage
        │   window ┴ Int64: 5
   proj ┴ EuclideanProjection()
```

# Related

  - [`ForecastReversion`](@ref)
  - [`ReweightedPriceRelative`](@ref)
  - [`MovingAverage`](@ref)

# References

  - $(ref_dict[:lai2018rprt])
  - $(ref_dict[:liluoxu2023]) Equations 8 to 11 and 18. $(ref_dict[:no_original_source])
"""
function ReweightedPriceRelativeTracking(; window::Integer = 5, theta::Real = 0.8,
                                         eps::Real = 50,
                                         proj::EuclideanProjection = EuclideanProjection())::ForecastReversion
    return ForecastReversion(;
                             me = PriceLevelExpectedReturns(;
                                                            stat = ReweightedPriceRelative(;
                                                                                           theta = theta)),
                             eps = eps, scale = MovingAverage(; window = window),
                             proj = proj)
end
"""
    GaussianWeightingReversion(; tau::Real = 2.8, t::Real = 0.005, eps::Real = 50, proj::EuclideanProjection = EuclideanProjection())

Builds the Gaussian weighting reversion, GWR.

It is the rule of [caiye2019](@citet). It is a [`ForecastReversion`](@ref) whose forecast is the [`GaussianWeightedDoubleEstimate`](@ref) over the last price. The defaults `tau = 2.8`, `t = 0.005` and `eps = 50` are the values of Section V-D of [caiye2019](@cite). [caiye2019](@citet) name the target ``\\delta`` and the threshold ``\\epsilon``.

The adaptive variant of Algorithm 5 of [caiye2019](@cite), GWR-A, chooses `tau` online with a bandit over the reward. The library does not build it, because the family has no interface for a parameter that the reward chooses online.

# Examples

```jldoctest
julia> GaussianWeightingReversion()
ForecastReversion
     me ┼ PriceLevelExpectedReturns
        │   stat ┼ GaussianWeightedDoubleEstimate
        │        │   tau ┼ Float64: 2.8
        │        │     t ┴ Float64: 0.005
    eps ┼ Int64: 50
  scale ┼ nothing
   proj ┴ EuclideanProjection()
```

# Related

  - [`ForecastReversion`](@ref)
  - [`GaussianWeightedDoubleEstimate`](@ref)

# References

  - $(ref_dict[:caiye2019]) Equations 4 to 6, 10 to 12, Algorithms 3 to 5 and Section V-D.
"""
function GaussianWeightingReversion(; tau::Real = 2.8, t::Real = 0.005, eps::Real = 50,
                                    proj::EuclideanProjection = EuclideanProjection())::ForecastReversion
    return ForecastReversion(;
                             me = PriceLevelExpectedReturns(;
                                                            stat = GaussianWeightedDoubleEstimate(;
                                                                                                  tau = tau,
                                                                                                  t = t)),
                             eps = eps, proj = proj)
end
"""
    LocalAdaptiveLearning(; window::Integer = 5, alpha::Real = 0.5, t::Real = 0.1, lambda::Real = 0, eps::Real = 10, proj::EuclideanProjection = EuclideanProjection())

Builds the local adaptive learning, LOAD.

It is the rule of [guanan2019](@citet). It is a [`ForecastReversion`](@ref) whose forecast is a [`TrendSwitch`](@ref) on the [`RegressionSlope`](@ref). An asset whose slope exceeds `t` takes its [`WindowPeak`](@ref), and every other asset takes its [`ExponentialMovingAverage`](@ref). The defaults `window = 5`, `alpha = 0.5` and `t = 0.1` are the values of Section 5.1.4 of [guanan2019](@cite).

[guanan2019](@citet) state neither the target `eps` nor the ridge weight `lambda`. The defaults are the `eps = 10` of the moving average reversion and plain least squares. [guanan2019](@citet) fit the slope on the prices. The library fits it on the rebuilt price path, with the last level at one, so `t` compares with a slope in units of the current price. The exponential average reads the full history, as the recursion of [guanan2019](@cite) does, so the head holds every row for this rule.

# Examples

```jldoctest
julia> LocalAdaptiveLearning()
ForecastReversion
     me ┼ PriceLevelExpectedReturns
        │   stat ┼ TrendSwitch
        │        │      test ┼ RegressionSlope
        │        │           │   window ┼ Int64: 5
        │        │           │        t ┼ Float64: 0.1
        │        │           │   lambda ┴ Int64: 0
        │        │    rising ┼ WindowPeak
        │        │           │   window ┴ Int64: 5
        │        │      flat ┼ ExponentialMovingAverage
        │        │           │   alpha ┴ Float64: 0.5
        │        │   falling ┼ ExponentialMovingAverage
        │        │           │   alpha ┴ Float64: 0.5
    eps ┼ Int64: 10
  scale ┼ nothing
   proj ┴ EuclideanProjection()
```

# Related

  - [`ForecastReversion`](@ref)
  - [`TrendSwitch`](@ref)
  - [`RegressionSlope`](@ref)

# References

  - $(ref_dict[:guanan2019]) Section 4.2, Equations 3 to 6, 8, 11 and 12, Algorithm 1 and Section 5.1.4.
"""
function LocalAdaptiveLearning(; window::Integer = 5, alpha::Real = 0.5, t::Real = 0.1,
                               lambda::Real = 0, eps::Real = 10,
                               proj::EuclideanProjection = EuclideanProjection())::ForecastReversion
    ema = ExponentialMovingAverage(; alpha = alpha)
    alg = TrendSwitch(; test = RegressionSlope(; window = window, t = t, lambda = lambda),
                      rising = WindowPeak(; window = window), flat = ema, falling = ema)
    return ForecastReversion(; me = PriceLevelExpectedReturns(; stat = alg), eps = eps,
                             proj = proj)
end
"""
$(DocStringExtensions.TYPEDEF)

Moves the allocation a fixed distance `eps` along the centred Price Relative Forecast, then projects.

Three rules share this step: the peak price tracking of [lai2018ppt](@citet), the adaptive input and composite trend representation of [lai2018aictr](@citet), and the trend promote price tracing of [dai2022tppt](@citet). It is the mirror of [`ForecastReversion`](@ref). `eps` is a step length and not a rate, so the forecast sets the direction alone.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left( \\boldsymbol{w}_t + \\epsilon\\, \\frac{\\tilde{\\boldsymbol{x}}_{t+1}}{\\lVert \\tilde{\\boldsymbol{x}}_{t+1} \\rVert} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:xhat_fc])
  - $(math_dict[:xtilde_fc])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:t_period])
  - ``\\epsilon``: Euclidean length of the step, the `eps` field.
  - $(math_dict[:Proj_W_euclid])

When ``\\tilde{\\boldsymbol{x}}_{t+1} = \\boldsymbol{0}`` the step is zero, and ``\\boldsymbol{w}_{t+1} = \\mathrm{Proj}_{\\mathcal{W}}(\\boldsymbol{w}_t)``.

The vector inside the projection maximises ``\\langle \\boldsymbol{w}, \\hat{\\boldsymbol{x}}_{t+1} \\rangle`` over the ball ``\\lVert \\boldsymbol{w} - \\boldsymbol{w}_t \\rVert \\leq \\epsilon`` in the budget hyperplane ``\\boldsymbol{1}^\\intercal \\boldsymbol{w} = 1``, which is the programme of [lai2018ppt](@cite), [lai2018aictr](@cite) and [dai2022tppt](@cite). The projection then restores the bounds, as it does after the reversion step.

On the simplex, the projection is one-hot on asset ``i`` whenever ``\\epsilon (u_i - u_j) \\geq 2`` for every other asset ``j``, with ``\\boldsymbol{u} = \\tilde{\\boldsymbol{x}}_{t+1} / \\lVert \\tilde{\\boldsymbol{x}}_{t+1} \\rVert``. At ``\\epsilon = 100`` that gap is 0.02, so at the defaults of [lai2018ppt](@cite), [lai2018aictr](@cite) and [dai2022tppt](@cite) the step puts all the wealth on the asset with the largest forecast, except when the forecasts of two assets are almost equal.

# Algorithm

[`online_update!`](@ref) runs these steps at the row `x` of the period, from the allocation `w`.

 1. Advance the forecaster with [`forecast_relative`](@ref), which gives the state of the forecaster and the forecast `xhat`. The state of the rule, what the rule keeps from one update to the next, is an [`AllocationIterateState`](@ref). It holds the iterate `u` of the rule, which is `w` while every asset is active, and the state of the forecaster, a [`ForecasterState`](@ref) or `nothing`.
 2. Centre the forecast, which gives `dev`, and take its norm `nrm`.
 3. Form the raw step `q`, which is `w` when `nrm` is zero and `w .+ eps .* dev ./ nrm` otherwise.
 4. Project `q` onto the set with [`project`](@ref), with the [`price_adjusted_allocation`](@ref) of `w` after the row. Return `st` and the new allocation.

Steps 2 to 4 run on the assets that the forecaster prices, and the new allocation holds a zero at every other one, see [`ForecastReadingRule`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastTracking(;
        me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(; stat = WindowPeak()),
        eps::Real = 100,
        proj::EuclideanProjection = EuclideanProjection()
    ) -> ForecastTracking

Keywords correspond to the struct's fields. The rule needs the rows that `me` needs.

## Validation

  - `eps > 0`. A `DomainError` is thrown otherwise.
  - `me` is not an [`Online`](@ref) wrapper, and holds none. An `ArgumentError` is thrown otherwise, and it names the wrapper.
  - If `me` does not fold, no field in its tree holds a [`SeedWindow`](@ref), because the head fits it again at each row. An `ArgumentError` that names the field is thrown otherwise. A forecaster that folds keeps the window of its first fit.

# Examples

```jldoctest
julia> ForecastTracking()
ForecastTracking
    me ┼ PriceLevelExpectedReturns
       │   stat ┼ WindowPeak
       │        │   window ┴ Int64: 5
   eps ┼ Int64: 100
  proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`ForecastReversion`](@ref)
  - [`PeakPriceTracking`](@ref)
  - [`AdaptiveInputCompositeTrend`](@ref)
  - [`TrendPromotePriceTracking`](@ref)
  - [`KernelTrendTracking`](@ref)
  - [`WindowPeak`](@ref)
  - [`forecast_relative`](@ref)

# References

  - $(ref_dict[:lai2018ppt]) Equations 9 and 20 to 22 and Algorithm 1.
  - $(ref_dict[:lai2018aictr]) Equations 14 to 17, Proposition 1 and Algorithm 1.
  - $(ref_dict[:dai2022tppt]) Section 3.1.3, Equations 8 and 14 to 16 and Algorithm 1.
"""
@concrete struct ForecastTracking <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    $(field_dict[:forecaster])
    """
    me
    """
    Euclidean length of the step along the centred forecast.
    """
    eps
    """
    $(field_dict[:proj])
    """
    proj
    function ForecastTracking(me::AbstractExpectedReturnsEstimator, eps::Real,
                              proj::EuclideanProjection)
        assert_forecaster(me)
        @argcheck(eps > zero(eps), DomainError(eps, "eps must be positive"))
        return new{typeof(me), typeof(eps), typeof(proj)}(me, eps, proj)
    end
end
function ForecastTracking(me::Online, ::Real, ::EuclideanProjection)
    return assert_forecaster(me)
end
function ForecastTracking(;
                          me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(;
                                                                                                          stat = WindowPeak()),
                          eps::Real = 100,
                          proj::EuclideanProjection = EuclideanProjection())::ForecastTracking
    return ForecastTracking(me, eps, proj)
end
function forecast_step(alg::ForecastTracking, w::AbstractVector, ::AbstractVector,
                       xhat::AbstractVector, ::Any, ::AbstractVector, ::Any, ::Any)
    dev = xhat .- sample_mean(xhat)
    nrm = LinearAlgebra.norm(dev)
    return iszero(nrm) ? w : w .+ alg.eps .* dev ./ nrm
end
"""
    PeakPriceTracking(; window::Integer = 5, eps::Real = 100, proj::EuclideanProjection = EuclideanProjection())

Builds the peak price tracking, PPT.

It is the rule of [lai2018ppt](@citet). It is a [`ForecastTracking`](@ref) whose forecast is the [`WindowPeak`](@ref) of the last `window` price levels over the last price. The defaults `window = 5` and `eps = 100` are the values of Section III-D of [lai2018ppt](@cite), and the MATLAB code that accompanies [lai2018ppt](@cite) uses the same step.

At `eps = 100` the answer almost always puts all the wealth on the asset with the highest ratio of peak to last price. The sensitivity study in Figure 4 of [lai2018ppt](@cite) finds a high wealth at `eps = 50` and `eps = 100`, and the wealth at `eps = 100` is slightly higher in general.

# Examples

```jldoctest
julia> PeakPriceTracking()
ForecastTracking
    me ┼ PriceLevelExpectedReturns
       │   stat ┼ WindowPeak
       │        │   window ┴ Int64: 5
   eps ┼ Int64: 100
  proj ┴ EuclideanProjection()
```

# Related

  - [`ForecastTracking`](@ref)
  - [`WindowPeak`](@ref)

# References

  - $(ref_dict[:lai2018ppt]) Equation 8, Algorithm 1, Section III-D and Figure 4.
"""
function PeakPriceTracking(; window::Integer = 5, eps::Real = 100,
                           proj::EuclideanProjection = EuclideanProjection())::ForecastTracking
    return ForecastTracking(;
                            me = PriceLevelExpectedReturns(;
                                                           stat = WindowPeak(;
                                                                             window = window)),
                            eps = eps, proj = proj)
end
"""
    AdaptiveInputCompositeTrend(; window::Integer = 5, alpha::Real = 0.5, sigma2::Real = 0.0025, eps::Real = 1000, proj::EuclideanProjection = EuclideanProjection())

Builds the adaptive input and composite trend representation, AICTR.

It is the rule of [lai2018aictr](@citet). It is a [`ForecastTracking`](@ref) whose forecast is the [`CompositeTrend`](@ref) of the [`MovingAverage`](@ref), the [`ExponentialMovingAverage`](@ref) and the [`WindowPeak`](@ref) over `window` levels. The defaults `window = 5`, `sigma2 = 0.0025` and `eps = 1000` are the values of Section IV-A of [lai2018aictr](@cite).

[lai2018aictr](@citet) give no smoothing weight for the exponential average of the rule, so the library sets `alpha = 0.5`, the value that Section IV of [lai2018aictr](@cite) sets for OLMAR. The exponential average reads the full history, so the head holds every row for this rule.

# Examples

```jldoctest
julia> AdaptiveInputCompositeTrend()
ForecastTracking
    me ┼ PriceLevelExpectedReturns
       │   stat ┼ CompositeTrend
       │        │   trends ┼ 3-element Vector{PortfolioOptimisers.AbstractPriceLevelStatistic}
       │        │          │ MovingAverage ⋯
       │        │          │ ExponentialMovingAverage ⋯
       │        │          │ WindowPeak ⋯
       │        │   window ┼ Int64: 5
       │        │   sigma2 ┴ Float64: 0.0025
   eps ┼ Int64: 1000
  proj ┴ EuclideanProjection()
```

# Related

  - [`ForecastTracking`](@ref)
  - [`CompositeTrend`](@ref)

# References

  - $(ref_dict[:lai2018aictr]) Equations 5 to 7 and 9 to 12, Proposition 1, Algorithm 1 and Section IV-A.
"""
function AdaptiveInputCompositeTrend(; window::Integer = 5, alpha::Real = 0.5,
                                     sigma2::Real = 0.0025, eps::Real = 1000,
                                     proj::EuclideanProjection = EuclideanProjection())::ForecastTracking
    alg = CompositeTrend(;
                         trends = [MovingAverage(; window = window),
                                   ExponentialMovingAverage(; alpha = alpha),
                                   WindowPeak(; window = window)], window = window,
                         sigma2 = sigma2)
    return ForecastTracking(; me = PriceLevelExpectedReturns(; stat = alg), eps = eps,
                            proj = proj)
end
"""
    TrendPromotePriceTracking(; window::Integer = 5, alpha::Real = 0.5, eps::Real = 100, proj::EuclideanProjection = EuclideanProjection())

Builds the trend promote price tracing, TPPT.

It is the rule of [dai2022tppt](@citet). It is a [`ForecastTracking`](@ref) whose forecast is a [`TrendSwitch`](@ref) on the [`PairwiseSlopeSum`](@ref). A rising asset takes its [`TruncatedExponentialMovingAverage`](@ref), a flat asset takes its current price, and a falling asset takes its [`WindowPeak`](@ref). The defaults `window = 5`, `alpha = 0.5` and `eps = 100` are the values of Algorithm 1 and Section 4.1 of [dai2022tppt](@cite).

The rising branch of Equation 7 of [dai2022tppt](@cite) cannot be computed as printed, because it reads the price of the next period, which is the quantity that it forecasts. [`TruncatedExponentialMovingAverage`](@ref) states the reading that the library takes, so a parity test against the numbers of [dai2022tppt](@cite) is not possible.

# Examples

```jldoctest
julia> TrendPromotePriceTracking()
ForecastTracking
    me ┼ PriceLevelExpectedReturns
       │   stat ┼ TrendSwitch
       │        │      test ┼ PairwiseSlopeSum
       │        │           │   window ┴ Int64: 5
       │        │    rising ┼ TruncatedExponentialMovingAverage
       │        │           │    alpha ┼ Float64: 0.5
       │        │           │   window ┴ Int64: 5
       │        │      flat ┼ LaggedPrice
       │        │           │   lag ┴ Int64: 0
       │        │   falling ┼ WindowPeak
       │        │           │   window ┴ Int64: 5
   eps ┼ Int64: 100
  proj ┴ EuclideanProjection()
```

# Related

  - [`ForecastTracking`](@ref)
  - [`TrendSwitch`](@ref)
  - [`PairwiseSlopeSum`](@ref)

# References

  - $(ref_dict[:dai2022tppt]) Section 3.1, Equations 6 and 7, Algorithm 1 and Section 4.1.
"""
function TrendPromotePriceTracking(; window::Integer = 5, alpha::Real = 0.5,
                                   eps::Real = 100,
                                   proj::EuclideanProjection = EuclideanProjection())::ForecastTracking
    alg = TrendSwitch(; test = PairwiseSlopeSum(; window = window),
                      rising = TruncatedExponentialMovingAverage(; alpha = alpha,
                                                                 window = window),
                      flat = LaggedPrice(; lag = 0),
                      falling = WindowPeak(; window = window))
    return ForecastTracking(; me = PriceLevelExpectedReturns(; stat = alg), eps = eps,
                            proj = proj)
end
"""
$(DocStringExtensions.TYPEDEF)

Moves the allocation along the kernel-scaled centred Price Relative Forecast at a fixed rate `eta`, then projects.

This is the step of the kernel-based trend pattern tracking of [lai2018ktpt](@citet). Unlike the step of [`ForecastTracking`](@ref), it is not normalised, so `eta` is a rate on the centred forecast and not a step length. [`forecast_relative`](@ref) advances the forecaster on `me`, and [`KernelTrendPatternTracking`](@ref) fills that slot with the [`KernelTrendPattern`](@ref) of [lai2018ktpt](@cite).

# Mathematical definition

```math
\\begin{align}
\\tilde{\\boldsymbol{w}}_t &= \\boldsymbol{w}_t - \\bar{w}_t \\boldsymbol{1}\\,, \\\\
K_i &= \\exp\\left( -\\lvert \\tilde{w}_{t, i} - \\tilde{x}_{t+1, i} \\rvert^{1/q} \\right)\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left( \\boldsymbol{w}_t + \\eta\\, \\mathbf{K} \\tilde{\\boldsymbol{x}}_{t+1} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:xhat_fc])
  - $(math_dict[:xtilde_fc]) ``\\tilde{x}_{t+1, i}`` is the entry of asset ``i``.
  - $(math_dict[:w_t_iter])
  - ``\\tilde{\\boldsymbol{w}}_t``: Centred iterate, with ``\\bar{w}_t`` the mean of the entries of ``\\boldsymbol{w}_t``.
  - ``\\mathbf{K}``: Diagonal kernel matrix with the entries ``K_i`` in ``(0, 1]``.
  - ``q``: Shape of the kernel, the `q` field.
  - ``\\eta``: Rate of the step, the `eta` field.
  - $(math_dict[:t_period])
  - $(math_dict[:Proj_W_euclid])

When ``\\tilde{\\boldsymbol{x}}_{t+1} = \\boldsymbol{0}`` the step is zero, and ``\\boldsymbol{w}_{t+1} = \\mathrm{Proj}_{\\mathcal{W}}(\\boldsymbol{w}_t)``.

The kernel is the similarity of [lai2018ktpt](@cite) between the allocation and the forecast. ``K_i`` is largest where the centred weight of asset ``i`` already matches its centred forecast. The vector inside the projection maximises ``\\langle \\boldsymbol{w}, \\mathbf{K}^{-1} \\tilde{\\boldsymbol{x}}_{t+1} \\rangle`` over the ellipsoid ``(\\boldsymbol{w} - \\boldsymbol{w}_t)^\\intercal \\mathbf{K}^{-2} (\\boldsymbol{w} - \\boldsymbol{w}_t) \\leq \\eta^2 \\lVert \\tilde{\\boldsymbol{x}}_{t+1} \\rVert^2``, which is the programme of [lai2018ktpt](@cite) at the radius that it sets. The radius grows with the forecast, so the normalisation of [`ForecastTracking`](@ref) cancels.

On the simplex, the projection is one-hot on asset ``i`` whenever ``\\eta (K_i \\tilde{x}_{t+1, i} - K_j \\tilde{x}_{t+1, j}) \\geq 2`` for every other asset ``j``. At ``\\eta = 1000`` that gap is 0.002. Below that gap the answer can hold two assets. From a book on one asset, a gap of ``1.5 / \\eta`` gives the weights 0.75 and 0.25.

# Algorithm

[`online_update!`](@ref) runs these steps at the row `x` of the period, from the allocation `w`.

 1. Advance the forecaster with [`forecast_relative`](@ref), which gives the state of the forecaster and the forecast `xhat`. The state of the rule, what the rule keeps from one update to the next, is an [`AllocationIterateState`](@ref). It holds the iterate `u` of the rule, which is `w` while every asset is active, and the state of the forecaster, a [`ForecasterState`](@ref) or `nothing`.
 2. Centre the forecast, which gives `dev`.
 3. When every entry of `dev` is zero, take the raw step `q = w` and go to step 5.
 4. Form the kernel `K` from the centred `w` and `dev`, and the raw step `q = w .+ eta .* K .* dev`.
 5. Project `q` onto the set with [`project`](@ref), with the [`price_adjusted_allocation`](@ref) of `w` after the row. Return `st` and the new allocation.

Steps 2 to 5 run on the assets that the forecaster prices, and the new allocation holds a zero at every other one, see [`ForecastReadingRule`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    KernelTrendTracking(;
        me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(; stat = KernelTrendPattern()),
        eta::Real = 1000,
        q::Real = 6,
        proj::EuclideanProjection = EuclideanProjection()
    ) -> KernelTrendTracking

Keywords correspond to the struct's fields, and the defaults `eta = 1000` and `q = 6` are the values of [lai2018ktpt](@cite). The rule needs the rows that `me` needs.

## Validation

  - `eta > 0`. A `DomainError` is thrown otherwise.
  - `q > 0`. A `DomainError` is thrown otherwise.
  - `me` is not an [`Online`](@ref) wrapper, and holds none. An `ArgumentError` is thrown otherwise, and it names the wrapper.
  - If `me` does not fold, no field in its tree holds a [`SeedWindow`](@ref), because the head fits it again at each row. An `ArgumentError` that names the field is thrown otherwise. A forecaster that folds keeps the window of its first fit.

# Examples

```jldoctest
julia> KernelTrendTracking()
KernelTrendTracking
    me ┼ PriceLevelExpectedReturns
       │   stat ┼ KernelTrendPattern
       │        │   window ┼ Int64: 5
       │        │       nu ┼ Float64: 0.5
       │        │   target ┼ ElasticNet
       │        │          │           theta ┼ Float64: 0.99
       │        │          │        strength ┼ MiddleOfPath
       │        │          │                 │   ratio ┴ Float64: 0.001
       │        │          │             alg ┼ CoordinateDescent
       │        │          │                 │   max_iters ┼ Int64: 10000
       │        │          │                 │         tol ┴ Float64: 1.0e-10
       │        │          │         gap_tol ┼ Float64: 1.0e-8
       │        │          │            sdiv ┼ nothing
       │        │          │              ve ┼ nothing
       │        │          │               w ┼ nothing
       │        │          │   intercept_col ┴ nothing
   eta ┼ Int64: 1000
     q ┼ Int64: 6
  proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`ForecastTracking`](@ref)
  - [`KernelTrendPatternTracking`](@ref)
  - [`KernelTrendPattern`](@ref)

# References

  - $(ref_dict[:lai2018ktpt]) Equations 32 and 34 to 39 and 43 to 44, Algorithm 1 and Section 3.3.
"""
@concrete struct KernelTrendTracking <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    $(field_dict[:forecaster])
    """
    me
    """
    Rate of the step on the centred forecast after the kernel scales it.
    """
    eta
    """
    Shape of the kernel. The kernel raises the distance between the centred weight and the centred forecast of an asset to the power `1 / q`, so a larger `q` gives a flatter similarity.
    """
    q
    """
    $(field_dict[:proj])
    """
    proj
    function KernelTrendTracking(me::AbstractExpectedReturnsEstimator, eta::Real, q::Real,
                                 proj::EuclideanProjection)
        assert_forecaster(me)
        @argcheck(eta > zero(eta), DomainError(eta, "eta must be positive"))
        @argcheck(q > zero(q), DomainError(q, "q must be positive"))
        return new{typeof(me), typeof(eta), typeof(q), typeof(proj)}(me, eta, q, proj)
    end
end
function KernelTrendTracking(me::Online, ::Real, ::Real, ::EuclideanProjection)
    return assert_forecaster(me)
end
function KernelTrendTracking(;
                             me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(;
                                                                                                             stat = KernelTrendPattern()),
                             eta::Real = 1000, q::Real = 6,
                             proj::EuclideanProjection = EuclideanProjection())::KernelTrendTracking
    return KernelTrendTracking(me, eta, q, proj)
end
function forecast_step(alg::KernelTrendTracking, w::AbstractVector, ::AbstractVector,
                       xhat::AbstractVector, ::Any, ::AbstractVector, ::Any, ::Any)
    dev = xhat .- sample_mean(xhat)
    if all(iszero, dev)
        return w
    end
    K = exp.(.-(abs.((w .- Statistics.mean(w)) .- dev) .^ inv(alg.q)))
    return w .+ alg.eta .* K .* dev
end
"""
    KernelTrendPatternTracking(; window::Integer = 5, nu::Real = 0.5, theta::Real = 0.99, ratio::Real = 1e-3, max_iters::Integer = 10_000, tol::Real = 1e-10, q::Real = 6, eta::Real = 1000, proj::EuclideanProjection = EuclideanProjection())

Builds the kernel-based trend pattern tracking, KTPT.

It is the rule of [lai2018ktpt](@citet). It is a [`KernelTrendTracking`](@ref) whose forecast is the [`KernelTrendPattern`](@ref) over `window` levels. `nu` mixes its initial state. An [`ElasticNet`](@ref) at `theta` gives its intermediate state, at the [`MiddleOfPath`](@ref) with the floor `ratio`. [`CoordinateDescent`](@ref) solves it, with at most `max_iters` sweeps stopped at `tol`.

The defaults `window = 5`, `nu = 0.5`, `theta = 0.99`, `q = 6` and `eta = 1000` are the values of [lai2018ktpt](@cite). A [`KernelTrendPattern`](@ref) with another regression target goes into [`KernelTrendTracking`](@ref) directly.

[lai2018ktpt](@citet) report that the wealth is robust to `eta` from 800 to 1300 and stable for `q` near 6. The statistic folds with a memory, so the head holds only the current row for this rule.

# Examples

```jldoctest
julia> KernelTrendPatternTracking(; window = 3)
KernelTrendTracking
    me ┼ PriceLevelExpectedReturns
       │   stat ┼ KernelTrendPattern
       │        │   window ┼ Int64: 3
       │        │       nu ┼ Float64: 0.5
       │        │   target ┼ ElasticNet
       │        │          │           theta ┼ Float64: 0.99
       │        │          │        strength ┼ MiddleOfPath
       │        │          │                 │   ratio ┴ Float64: 0.001
       │        │          │             alg ┼ CoordinateDescent
       │        │          │                 │   max_iters ┼ Int64: 10000
       │        │          │                 │         tol ┴ Float64: 1.0e-10
       │        │          │         gap_tol ┼ Float64: 1.0e-8
       │        │          │            sdiv ┼ nothing
       │        │          │              ve ┼ nothing
       │        │          │               w ┼ nothing
       │        │          │   intercept_col ┴ nothing
   eta ┼ Int64: 1000
     q ┼ Int64: 6
  proj ┴ EuclideanProjection()
```

# Related

  - [`KernelTrendTracking`](@ref)
  - [`KernelTrendPattern`](@ref)
  - [`ElasticNet`](@ref)
  - [`MiddleOfPath`](@ref)
  - [`PeakPriceTracking`](@ref)

# References

  - $(ref_dict[:lai2018ktpt]) Section 3.1.2, Algorithm 1 and Section 3.3.
"""
function KernelTrendPatternTracking(; window::Integer = 5, nu::Real = 0.5,
                                    theta::Real = 0.99, ratio::Real = 1e-3,
                                    max_iters::Integer = 10_000, tol::Real = 1e-10,
                                    q::Real = 6, eta::Real = 1000,
                                    proj::EuclideanProjection = EuclideanProjection())::KernelTrendTracking
    alg = KernelTrendPattern(; window = window, nu = nu,
                             target = ElasticNet(; theta = theta,
                                                 strength = MiddleOfPath(; ratio = ratio),
                                                 alg = CoordinateDescent(;
                                                                         max_iters = max_iters,
                                                                         tol = tol)))
    return KernelTrendTracking(; me = PriceLevelExpectedReturns(; stat = alg), eta = eta,
                               q = q, proj = proj)
end
"""
$(DocStringExtensions.TYPEDEF)

Takes one soft-thresholded, linearised step of the log forecast return from the Price-Adjusted Allocation (TCO).

This is the transaction cost optimisation of [li2018tco](@citet). The threshold is a multiple of the cost rate, and it leaves each small trade at zero. The first form of [li2018tco](@cite) reads the reciprocal of the last price relative, [`LaggedPrice`](@ref) at `lag = 1`, which is the default. The second form reads the moving average of the price levels over the last price. [li2018tco](@citet) do not give its window, and [moon2019](@citet) use five levels, the default of [`MovingAverage`](@ref).

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{g} &= \\frac{\\hat{\\boldsymbol{x}}_{t+1}}{\\langle \\hat{\\boldsymbol{w}}_t, \\hat{\\boldsymbol{x}}_{t+1} \\rangle}\\,, \\\\
\\boldsymbol{v} &= \\eta \\left( \\boldsymbol{g} - \\bar{g} \\boldsymbol{1} \\right)\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left( \\hat{\\boldsymbol{w}}_t + \\operatorname{sign}(\\boldsymbol{v}) \\odot \\max\\left(\\lvert \\boldsymbol{v} \\rvert - \\eta \\lambda,\\, 0\\right) \\right)\\,, \\\\
\\lambda &= 10 \\gamma\\,.
\\end{align}
```

Where:

  - $(math_dict[:xhat_fc])
  - $(math_dict[:w_hat_t_padj])
  - ``\\boldsymbol{g}``: Gradient of ``\\log \\langle \\boldsymbol{w}, \\hat{\\boldsymbol{x}}_{t+1} \\rangle`` at ``\\hat{\\boldsymbol{w}}_t``.
  - ``\\bar{g}``: Mean of the entries of ``\\boldsymbol{g}``.
  - ``\\boldsymbol{v}``: Centred step before the threshold.
  - ``\\eta``: Step size of the linearised step, the `eta` field.
  - ``\\lambda``: Weight of the ``L_1`` penalty on the trade.
  - ``\\gamma``: Proportional transaction cost rate, the `gamma` field.
  - $(math_dict[:t_period])
  - $(math_dict[:Proj_W_euclid])

[li2018tco](@citet) state the programme ``\\underset{\\boldsymbol{w}}{\\min} \\; -\\log \\langle \\boldsymbol{w}, \\hat{\\boldsymbol{x}}_{t+1} \\rangle + \\lambda \\lVert \\boldsymbol{w} - \\hat{\\boldsymbol{w}}_t \\rVert_1`` on the simplex. Proposition 4.2 of [li2018tco](@cite) linearises the log at ``\\hat{\\boldsymbol{w}}_t``, adds the proximal term ``\\lVert \\boldsymbol{w} - \\hat{\\boldsymbol{w}}_t \\rVert^2 / (2 \\eta)``, and takes ``\\bar{g}`` as the multiplier of the budget. The vector inside the projection is the exact minimiser of that proximal programme without the bounds, and the projection restores them. When ``\\eta \\lambda`` exceeds every entry of ``\\lvert \\boldsymbol{v} \\rvert``, the rule holds ``\\hat{\\boldsymbol{w}}_t``.

The text before Algorithm 2 of [li2018tco](@cite) renames the threshold ``\\eta \\lambda`` as ``\\lambda``, and Section 5.2 of [li2018tco](@cite) sets that renamed threshold to ``10 \\gamma``. Section 2 of [moon2019](@cite) records that the code that accompanies [li2018tco](@cite) applies the threshold ``10 \\eta \\gamma``, and that the published results rest on it. The library takes that threshold, so ``\\lambda = 10 \\gamma`` is the weight of the ``L_1`` penalty.

# Algorithm

[`online_update!`](@ref) runs these steps at the row `x` of the period, from the allocation `w`.

 1. Advance the forecaster with [`forecast_relative`](@ref), which gives the state of the forecaster and the forecast `xhat`. The state of the rule, what the rule keeps from one update to the next, is an [`AllocationIterateState`](@ref). It holds the iterate `u` of the rule, which is `w` while every asset is active, and the state of the forecaster, a [`ForecasterState`](@ref) or `nothing`.
 2. Form the Price-Adjusted Allocation `what` of `w` after the row, with [`price_adjusted_allocation`](@ref).
 3. Form the gradient `g` at `what`.
 4. Form the centred step `v`.
 5. Form the threshold `lam = 10 * eta * gamma`, which is ``\\eta \\lambda``.
 6. Form the raw step `q` by the soft threshold of `v` at `lam`, added to `what`.
 7. Project `q` onto the set with [`project`](@ref), with `what`. Return `st` and the new allocation.

Steps 3 to 7 run on the assets that the forecaster prices, and the new allocation holds a zero at every other one, see [`ForecastReadingRule`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TransactionCostOptimisation(;
        me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(; stat = LaggedPrice()),
        eta::Real = 10,
        gamma::Real = 0.001,
        proj::EuclideanProjection = EuclideanProjection()
    ) -> TransactionCostOptimisation

Keywords correspond to the struct's fields. The rule needs the rows that `me` needs. `eta = 10` is the value of [li2018tco](@cite). `gamma` is the proportional cost rate that the trader pays, which [li2018tco](@citet) leave to the market. [li2018tco](@citet) test `gamma = 0.0025` and `gamma = 0.005`.

## Validation

  - `eta > 0`. A `DomainError` is thrown otherwise.
  - `gamma >= 0`. A `DomainError` is thrown otherwise.
  - `me` is not an [`Online`](@ref) wrapper, and holds none. An `ArgumentError` is thrown otherwise, and it names the wrapper.
  - If `me` does not fold, no field in its tree holds a [`SeedWindow`](@ref), because the head fits it again at each row. An `ArgumentError` that names the field is thrown otherwise. A forecaster that folds keeps the window of its first fit.

# Examples

```jldoctest
julia> TransactionCostOptimisation()
TransactionCostOptimisation
     me ┼ PriceLevelExpectedReturns
        │   stat ┼ LaggedPrice
        │        │   lag ┴ Int64: 1
    eta ┼ Int64: 10
  gamma ┼ Float64: 0.001
   proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`LaggedPrice`](@ref)
  - [`MovingAverage`](@ref)
  - [`price_adjusted_allocation`](@ref)
  - [`forecast_relative`](@ref)

# References

  - $(ref_dict[:li2018tco]) Section 4.2, Equation 6, Proposition 4.2, Algorithm 2 and Section 5.2.
  - $(ref_dict[:moon2019]) Section 2, Equations 7 to 10 and footnote 1.
"""
@concrete struct TransactionCostOptimisation <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    $(field_dict[:forecaster])
    """
    me
    """
    Step size of the linearised step. It also scales the soft threshold.
    """
    eta
    """
    Proportional transaction cost rate. The soft threshold is `10 * eta * gamma`.
    """
    gamma
    """
    $(field_dict[:proj])
    """
    proj
    function TransactionCostOptimisation(me::AbstractExpectedReturnsEstimator, eta::Real,
                                         gamma::Real, proj::EuclideanProjection)
        assert_forecaster(me)
        @argcheck(eta > zero(eta), DomainError(eta, "eta must be positive"))
        @argcheck(gamma >= zero(gamma), DomainError(gamma, "gamma must be non-negative"))
        return new{typeof(me), typeof(eta), typeof(gamma), typeof(proj)}(me, eta, gamma,
                                                                         proj)
    end
end
function TransactionCostOptimisation(me::Online, ::Real, ::Real, ::EuclideanProjection)
    return assert_forecaster(me)
end
function TransactionCostOptimisation(;
                                     me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(;
                                                                                                                     stat = LaggedPrice()),
                                     eta::Real = 10, gamma::Real = 0.001,
                                     proj::EuclideanProjection = EuclideanProjection())::TransactionCostOptimisation
    return TransactionCostOptimisation(me, eta, gamma, proj)
end
function forecast_step(alg::TransactionCostOptimisation, ::AbstractVector,
                       what::AbstractVector, xhat::AbstractVector, ::Any, ::AbstractVector,
                       ::Any, ::Any)
    g = xhat ./ LinearAlgebra.dot(what, xhat)
    v = alg.eta .* (g .- sample_mean(g))
    lam = 10 * alg.eta * alg.gamma
    return what .+ sign.(v) .* max.(abs.(v) .- lam, zero(lam))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the algorithms that find the iterate of a short-term sparse portfolio step.

The iterate is the vector ``\\boldsymbol{b}`` whose scaled projection is the next allocation. The members differ in the programme that they solve, and [`ShortTermSparsePortfolio`](@ref) compares them.

# Interfaces

To implement a new algorithm, subtype `AbstractSparsePortfolioAlgorithm` with its parameters as the fields of the struct, and implement this method:

  - `sparse_portfolio_iterate(alg::AbstractSparsePortfolioAlgorithm, phi::AbstractVector, w::AbstractVector) -> AbstractVector`: Returns the iterate for the objective vector `phi`. The entries of the iterate sum to one. `w` is the held allocation, which an iteration reads as its seed.

# Related

  - [`ShortTermSparsePortfolio`](@ref)
  - [`L1Optimum`](@ref)
  - [`HuberOptimum`](@ref)
  - [`AlternatingDirectionMethod`](@ref)
  - [`sparse_portfolio_iterate`](@ref)
"""
abstract type AbstractSparsePortfolioAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Solves a linear programme on the log of the forecast with an ``L_1`` penalty, then projects the scaled solution (SSPO).

This is the short-term sparse portfolio optimisation of [lai2018sspo](@citet). The forecast is the window peak over the last price by default, so every entry of the forecast is at least one. `alg` finds the iterate, and the scale of the iterate before the projection makes the allocation sparse.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{\\phi} &= -\\left(1.1 \\log \\hat{\\boldsymbol{x}}_{t+1} + \\boldsymbol{1}\\right)\\,, \\\\
&\\underset{\\boldsymbol{b}}{\\min} \\; \\langle \\boldsymbol{b}, \\boldsymbol{\\phi} \\rangle + \\lambda \\lVert \\boldsymbol{b} \\rVert_1 \\quad \\text{s.t.} \\quad \\boldsymbol{1}^\\intercal \\boldsymbol{b} = 1\\,, \\\\
&\\underset{\\boldsymbol{b}, \\boldsymbol{g}}{\\min} \\; \\langle \\boldsymbol{b}, \\boldsymbol{\\phi} \\rangle + \\lambda \\lVert \\boldsymbol{g} \\rVert_1 + \\tfrac{\\lambda}{2 \\gamma} \\lVert \\boldsymbol{b} - \\boldsymbol{g} \\rVert^2 \\quad \\text{s.t.} \\quad \\boldsymbol{1}^\\intercal \\boldsymbol{b} = 1\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left(\\zeta \\boldsymbol{b}\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:phi_sspo])
  - $(math_dict[:xhat_fc])
  - $(math_dict[:b_sspo])
  - $(math_dict[:g_aux])
  - $(math_dict[:lambda_l1])
  - $(math_dict[:gamma_st])
  - ``\\zeta``: Scale of the iterate before the projection, the `zeta` field.
  - $(math_dict[:t_period])
  - $(math_dict[:Proj_W_euclid])

The first programme is the programme that [lai2018sspo](@citet) state. [lai2018sspo](@citet) solve it by an alternating direction iteration, which couples ``\\boldsymbol{b}`` to its soft threshold ``\\boldsymbol{g}`` by a quadratic term with no multiplier. So the fixed point of that iteration solves the second programme. `alg` chooses the iterate ``\\boldsymbol{b}``:

| `alg`                                | The iterate                                       | Parameters                                   | Cost of a step                                 |
|:------------------------------------ |:------------------------------------------------- |:-------------------------------------------- |:---------------------------------------------- |
| [`L1Optimum`](@ref)                  | the optimum of the stated programme               | none                                         | ``O(N)``                                       |
| [`HuberOptimum`](@ref)               | the fixed point of that iteration, in closed form | `lambda`, `gamma`                            | ``O(N)``, or ``O(N^2)`` when ``N \\gamma > 1`` |
| [`AlternatingDirectionMethod`](@ref) | that iteration at its published stop              | `lambda`, `gamma`, `eta`, `max_iters`, `tol` | up to `max_iters` iterations of ``O(N)``       |

The first programme puts the whole budget on the largest forecast. The fixed point gives every other asset at most ``\\gamma``. So its scaled projection also puts the whole budget on the largest forecast while ``N \\gamma \\leq 1 - 1 / \\zeta``, with ``N`` the number of assets. At `gamma = 0.01` and `zeta = 500`, the values of [lai2018sspo](@cite), that is up to 99 assets. With more assets, the projection of the fixed point can hold a few assets.

The iteration of [lai2018sspo](@cite) approaches the fixed point slowly. It stops when the budget residual is below its tolerance, which it can reach at a sign change of the residual while the iterate is still tenths away from the fixed point. So its projection is usually the projection of the fixed point, but not always. [`HuberOptimum`](@ref) is the default, because the method of [lai2018sspo](@cite) converges to its answer. Take [`L1Optimum`](@ref) for the programme that [lai2018sspo](@citet) state, and [`AlternatingDirectionMethod`](@ref) for the loop of [lai2018sspo](@cite) with its stop.

Both programmes have a minimum only when ``\\max \\boldsymbol{\\phi} - \\min \\boldsymbol{\\phi} \\leq 2 \\lambda``. At ``\\lambda = 1/2`` that is ``\\max \\hat{\\boldsymbol{x}}_{t+1} / \\min \\hat{\\boldsymbol{x}}_{t+1} \\leq e^{1 / 1.1}``. Past that bound the objective decreases without limit as the budget moves to the largest forecast. [`L1Optimum`](@ref) and [`HuberOptimum`](@ref) take that limit, and the iteration of [lai2018sspo](@cite) returns its last iterate.

# Algorithm

[`online_update!`](@ref) runs these steps at the row `x` of the period, from the allocation `w`.

 1. Advance the forecaster with [`forecast_relative`](@ref), which gives the state of the forecaster and the forecast `xhat`. The state of the rule, what the rule keeps from one update to the next, is an [`AllocationIterateState`](@ref). It holds the iterate `u` of the rule, which is `w` while every asset is active, and the state of the forecaster, a [`ForecasterState`](@ref) or `nothing`.
 2. Check that every entry of `xhat` is positive.
 3. Form the objective vector `phi` from `xhat`.
 4. Find the iterate `b` with [`sparse_portfolio_iterate`](@ref), from `phi` and the seed `w`.
 5. Project `zeta .* b` onto the set with [`project`](@ref), with the [`price_adjusted_allocation`](@ref) of `w` after the row. Return `st` and the new allocation.

Steps 2 to 5 run on the assets that the forecaster prices, and the new allocation holds a zero at every other one, see [`ForecastReadingRule`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ShortTermSparsePortfolio(;
        me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(; stat = WindowPeak()),
        alg::AbstractSparsePortfolioAlgorithm = HuberOptimum(),
        zeta::Real = 500,
        proj::EuclideanProjection = EuclideanProjection()
    ) -> ShortTermSparsePortfolio

Keywords correspond to the struct's fields. The defaults of `zeta` and of the parameters of `alg` are the values of [lai2018sspo](@cite). The rule needs the rows that `me` needs.

## Validation

  - `zeta > 0`. A `DomainError` is thrown otherwise.
  - `me` is not an [`Online`](@ref) wrapper, and holds none. An `ArgumentError` is thrown otherwise, and it names the wrapper.
  - If `me` does not fold, no field in its tree holds a [`SeedWindow`](@ref), because the head fits it again at each row. An `ArgumentError` that names the field is thrown otherwise. A forecaster that folds keeps the window of its first fit.
  - At the update, `x̂ > 0` in every asset that the forecaster prices, so the log is defined. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> ShortTermSparsePortfolio()
ShortTermSparsePortfolio
    me ┼ PriceLevelExpectedReturns
       │   stat ┼ WindowPeak
       │        │   window ┴ Int64: 5
   alg ┼ HuberOptimum
       │   lambda ┼ Float64: 0.5
       │    gamma ┴ Float64: 0.01
  zeta ┼ Int64: 500
  proj ┴ EuclideanProjection()
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`L1Optimum`](@ref)
  - [`HuberOptimum`](@ref)
  - [`AlternatingDirectionMethod`](@ref)
  - [`sparse_portfolio_iterate`](@ref)
  - [`WindowPeak`](@ref)
  - [`ForecastTracking`](@ref)
  - [`forecast_relative`](@ref)

# References

  - $(ref_dict[:lai2018sspo]) Section 3.1, Equations 10 to 13, Algorithm 1 and Section 4.1.
"""
@concrete struct ShortTermSparsePortfolio <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    $(field_dict[:forecaster])
    """
    me
    """
    Algorithm that finds the iterate.
    """
    alg
    """
    Scale of the iterate before the projection.
    """
    zeta
    """
    $(field_dict[:proj])
    """
    proj
    function ShortTermSparsePortfolio(me::AbstractExpectedReturnsEstimator,
                                      alg::AbstractSparsePortfolioAlgorithm, zeta::Real,
                                      proj::EuclideanProjection)
        assert_forecaster(me)
        @argcheck(zeta > zero(zeta), DomainError(zeta, "zeta must be positive"))
        return new{typeof(me), typeof(alg), typeof(zeta), typeof(proj)}(me, alg, zeta, proj)
    end
end
function ShortTermSparsePortfolio(me::Online, ::AbstractSparsePortfolioAlgorithm, ::Real,
                                  ::EuclideanProjection)
    return assert_forecaster(me)
end
function ShortTermSparsePortfolio(;
                                  me::Union{AbstractExpectedReturnsEstimator, Online} = PriceLevelExpectedReturns(;
                                                                                                                  stat = WindowPeak()),
                                  alg::AbstractSparsePortfolioAlgorithm = HuberOptimum(),
                                  zeta::Real = 500,
                                  proj::EuclideanProjection = EuclideanProjection())::ShortTermSparsePortfolio
    return ShortTermSparsePortfolio(me, alg, zeta, proj)
end
function forecast_step(alg::ShortTermSparsePortfolio, w::AbstractVector, ::AbstractVector,
                       xhat::AbstractVector, ::Any, ::AbstractVector, ::Any, ::Any)
    @argcheck(all(v -> v > zero(v), xhat),
              DomainError(xhat,
                          "the short-term sparse portfolio takes the log of the Price Relative Forecast, which must be positive in every asset that it prices"))
    phi = .-(1.1 .* log.(xhat) .+ one(eltype(xhat)))
    return alg.zeta .* sparse_portfolio_iterate(alg.alg, phi, w)
end
"""
    const ForecastReadingRule = Union{ForecastReversion, ForecastTracking, KernelTrendTracking,
                                      TransactionCostOptimisation, ShortTermSparsePortfolio}

Union type for the Online Selection Rules that read a Price Relative Forecast on their `me` slot.

Each rule holds its forecaster on `me`. So the rule views the forecaster at an asset subset, holds the rows that the forecaster reads, seeds its state from the forecaster, and takes its update, through one method of [`port_opt_view`](@ref), of [`rows_needed`](@ref), of [`rule_state_seed`](@ref) and of [`online_update!`](@ref) on this union. [`forecast_step`](@ref) gives the raw step of each rule. A forecaster can price a part of the universe alone, with `NaN` at every other asset, as [`forecast_relative`](@ref) states. The update then reduces the allocation to the priced assets with [`investable_start`](@ref), takes the step and projects it at them, and gives a zero weight to every other asset, as a batch optimiser does with an asset that its prior cannot price. So on a panel with an asset that never lists, the book is the book of the same rule over the other assets. [`ForecastReversion`](@ref) also reads the rows of its `scale`, so it has a method of `rows_needed` of its own.

The state of the rule is an [`AllocationIterateState`](@ref). It holds the iterate of the rule beside the state of the forecaster. The step reads the iterate `u` and its Price-Adjusted Allocation in place of the book `w` and of its Price-Adjusted Allocation. While every asset is active, the iterate is `w`. At an asset outside the step, the iterate keeps the entry that the `relist` rule of the head gives it, through [`parked_iterate`](@ref), so the asset comes back at that weight.

# Related

  - [`ForecasterState`](@ref)
  - [`AllocationIterateState`](@ref)
  - [`forecast_relative`](@ref)
  - [`forecast_step`](@ref)
  - [`investable_mask`](@ref)
  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
"""
const ForecastReadingRule = Union{ForecastReversion, ForecastTracking, KernelTrendTracking,
                                  TransactionCostOptimisation, ShortTermSparsePortfolio}
function port_opt_view(alg::ForecastReadingRule, i, args...)
    return rebuild_struct(alg, (; me = port_opt_view(alg.me, i, args...)))
end
function rows_needed(alg::ForecastReadingRule)
    return rows_needed(alg.me)
end
function rule_state_seed(alg::ForecastReadingRule, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing,
                         step::Option{<:ProjectionStep} = nothing)
    return AllocationIterateState(0, w, forecaster_seed(alg.me))
end
function online_update!(alg::ForecastReadingRule, st::Option{<:AllocationIterateState},
                        w::AbstractVector, x::AbstractVector, rows,
                        set::AbstractAllocationSet,
                        step::Option{<:ProjectionStep} = nothing,
                        ::Option{<:AbstractVector} = nothing)
    fst, xhat = forecast_relative(alg.me, isnothing(st) ? nothing : st.st, x, rows, step)
    st = beside_iterate!(st, fst)
    imsk = investable_intersection(relative_mask(x), investable_mask(xhat))
    wh = price_adjusted_allocation(w, x)
    u, uh = rule_iterate(st, w), price_adjusted_iterate(st, w, wh, x, nothing, step)
    if isnothing(imsk)
        wn = project(alg.proj, set, forecast_step(alg, u, uh, xhat, nothing, x, rows, step),
                     wh, nothing, step)
        return step_iterate!(st, wn, imsk, step), wn
    end
    # The step of the rule runs on the active assets that the forecaster prices alone. It is
    # flat on the active assets when the forecaster prices none of them.
    q = forecast_step(alg, investable_start(u, imsk, step),
                      investable_start(uh, imsk, step), forecast_where_defined(xhat[imsk]),
                      imsk, x, rows, step)
    wn = project(alg.proj, set, expand_investable_weights(imsk, q), wh, imsk, step)
    return step_iterate!(st, wn, imsk, step), wn
end
export ForecastReversion, MovingAverageReversion, ExponentialMovingAverageReversion,
       RobustMedianReversion, ReweightedPriceRelativeTracking, GaussianWeightingReversion,
       LocalAdaptiveLearning, ForecastTracking, PeakPriceTracking,
       AdaptiveInputCompositeTrend, TrendPromotePriceTracking, KernelTrendTracking,
       KernelTrendPatternTracking, TransactionCostOptimisation, ShortTermSparsePortfolio
public ForecasterState, forecast_relative
