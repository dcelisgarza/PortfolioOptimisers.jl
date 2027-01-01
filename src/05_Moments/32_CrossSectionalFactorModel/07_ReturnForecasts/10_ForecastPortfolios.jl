"""
    forecast_hit_rate(x::AbstractVector{<:Real})

Return the fraction of the finite entries of a series that are positive.

The denominator counts the finite entries and not the length of the series, so the hit rate reads the same observations as the mean and the volatility beside it. [`exposure_ic_summary`](@ref) reads its hit rate the same way. A `NaN` marks an observation at which nothing was measured, so it is not a miss.

# Mathematical definition

```math
\\begin{align}
\\mathrm{hit} &= \\dfrac{\\left| \\left\\{ t \\in \\mathcal{F} : x_{t} > 0 \\right\\} \\right|}{\\left| \\mathcal{F} \\right|}\\,, \\qquad \\mathcal{F} = \\left\\{ t : x_{t} \\text{ is finite} \\right\\}\\,.
\\end{align}
```

Where:

  - ``x_{t}``: Entry ``t`` of the series.
  - ``\\mathcal{F}``: The finite entries. An empty ``\\mathcal{F}`` gives a `NaN`.

# Arguments

  - `x`: The series.

# Returns

  - `hit::Real`: The fraction of the finite entries that are positive, or `NaN` when none is finite.

# Related

  - [`forecast_portfolio`](@ref)
  - [`forecast_series_summary`](@ref)
  - [`exposure_ic_summary`](@ref)
"""
function forecast_hit_rate(x::AbstractVector{<:Real})
    Tf = eltype(x)
    n = 0
    h = 0
    for xi in x
        if isfinite(xi)
            n += 1
            if xi > zero(xi)
                h += 1
            end
        end
    end
    return iszero(n) ? Tf(NaN) : Tf(h) / Tf(n)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the four figures of one series: its annualised mean, its annualised volatility, its information ratio and its hit rate.

This type is an implementation detail and is not intended for direct use. [`forecast_series_summary`](@ref) makes it, and [`forecast_quantile_spread`](@ref) reads it. The four values travel together out of the function, so a record names them where a plain tuple would let a swap pass silently.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`forecast_series_summary`](@ref)
  - [`forecast_quantile_spread`](@ref)
"""
@concrete struct SeriesFigures
    """
    `ann_mean`: The annualised mean of the finite entries.
    """
    ann_mean
    """
    `ann_vol`: The annualised standard deviation of the finite entries.
    """
    ann_vol
    """
    `ann_ir`: The ratio of `ann_mean` to `ann_vol`.
    """
    ann_ir
    """
    `hit_rate`: The fraction of the finite entries that are positive.
    """
    hit_rate
end
"""
    forecast_series_summary(x::AbstractVector{<:Real}, ppy::Real, horizon::Integer = 1;
                            constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> SeriesFigures

Return the annualised mean, volatility and information ratio of a series, and its hit rate.

A series of weights has a path, so it gets the whole of [`performance_summary`](@ref). A spread of two cross-sectional means has no path, and a drawdown of it states nothing, so it gets these four figures.

Each figure reads the finite entries of the series, so a date that the evaluation could not score enters none of them.

An entry can be the mean of a window of `horizon` observations. The mean of such a series is a mean for each observation, so `ppy` annualises it. Its standard deviation is smaller than that of one observation by the square root of `horizon`, when the returns of different observations are not correlated. The annualised volatility therefore takes `horizon` too.

# Mathematical definition

```math
\\begin{align}
\\mathrm{ann\\_mean} &= p \\, \\overline{x}\\,, \\qquad \\mathrm{ann\\_vol} = \\sqrt{p \\, h} \\, \\sigma_{x}\\,, \\qquad \\mathrm{ann\\_ir} = \\dfrac{\\mathrm{ann\\_mean}}{\\mathrm{ann\\_vol}}\\,.
\\end{align}
```

Where:

  - ``\\overline{x}`` and ``\\sigma_{x}``: Mean and standard deviation of the finite entries of ``x``, the second with one degree of freedom removed.
  - $(math_dict[:p_opy])
  - ``h``: The observations in one entry, `horizon`.

# Algorithm

 1. Drop the non-finite entries of `x`, giving `s`.
 2. Take the mean `m` and the corrected standard deviation `v` of `s` with [`sample_mean_std`](@ref) under `constant`. An empty `s` gives two `NaN` values, and one entry gives a `NaN` in `v`. An `s` that is constant to round-off gives a `v` of exactly zero.
 3. Annualise `m` by `ppy` and `v` by the square root of `ppy * horizon`, and divide. A non-positive volatility gives a `NaN` ratio.
 4. Read the hit rate of `x` with [`forecast_hit_rate`](@ref).

# Arguments

  - `x`: The series.
  - `ppy`: Observations per year. `1` reports the figures per observation.
  - `horizon`: Number of observations that each entry of `x` is the mean of.
  - $(arg_dict[:constant_series])

# Returns

  - `summary::SeriesFigures`: The four figures, as the fields `ann_mean`, `ann_vol`, `ann_ir` and `hit_rate` of a [`SeriesFigures`](@ref).

# Related

  - [`SeriesFigures`](@ref)
  - [`forecast_quantile_spread`](@ref)
  - [`forecast_hit_rate`](@ref)
  - [`performance_summary`](@ref)
  - [`sample_mean_std`](@ref)
"""
function forecast_series_summary(x::AbstractVector{<:Real}, ppy::Real, horizon::Integer = 1;
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    Tf = eltype(x)
    s = x[isfinite.(x)]
    m, v = sample_mean_std(s, one(Tf); constant = constant)
    ann_mean = m * ppy
    ann_vol = v * sqrt(Tf(ppy * horizon))
    ann_ir = ann_vol > zero(Tf) ? ann_mean / ann_vol : Tf(NaN)
    return SeriesFigures(ann_mean, ann_vol, ann_ir, forecast_hit_rate(x))
end
"""
    forecast_path_span(fe::ForecastEvaluationResult) -> Integer

Return the number of observations that one evaluation date adds to the path of a book.

The target of a date is the mean return of a window of `fe.horizon` observations. A path adds the return of each date to the return of the date before it. When `fe.step` is less than `fe.horizon`, consecutive windows share observations, and a path that adds whole windows counts each shared return more than once. There a date adds `fe.step` observations of its mean. A date adds the whole window when the windows do not overlap.

When `fe.step` is greater than `fe.horizon`, no window holds the observations between two windows, and the path does not hold them either.

# Mathematical definition

```math
\\begin{align}
c &= \\min(h, s)\\,.
\\end{align}
```

Where:

  - ``c``: The observations that one date adds.
  - ``h``: The forward window, in observations.
  - $(math_dict[:s_eval_stride])

# Arguments

  - `fe`: The evaluation. The function reads its `horizon` and its `step`.

# Returns

  - `c::Integer`: The number of observations.

# Related

  - [`forecast_book_summary`](@ref)
  - [`plot_forecast_cumulative_returns`](@ref)
  - [`plot_forecast_quantile_returns`](@ref)
  - [`ForecastEvaluationResult`](@ref)
"""
function forecast_path_span(fe::ForecastEvaluationResult)
    return min(fe.horizon, fe.step)
end
"""
    forecast_overlap_factor(dates::VecInt, horizon::Integer) -> Rational{Int}

Return the number of overlapping evaluation dates that carry the information of one independent date.

The factor compares the variance of the mean of the windows of `dates` with that of the mean of as many disjoint windows. It holds for returns that are not correlated in time, and it is exact for each number of dates. A sample of `T` dates counts as `T / factor` independent dates.

The factor reads the pairs of dates that are present. A date with no score shares its window with no other date, so a gap lowers the factor. The factor is `1` when no two windows overlap.

# Mathematical definition

```math
\\begin{align}
\\omega &= 1 + \\dfrac{2}{T} \\sum_{i < j} \\max\\left(0, 1 - \\dfrac{d_{j} - d_{i}}{h}\\right)\\,.
\\end{align}
```

Where:

  - ``\\omega``: The factor.
  - ``d_{i}``: The observation of date ``i``. Two dates that are ``d`` observations apart share the fraction ``1 - d / h`` of their windows, which is the correlation of their means.
  - ``T``: The number of dates.
  - ``h``: The forward window, in observations.

# Algorithm

 1. For each date, read the dates before it, from the nearest one, until the distance is `horizon`. Add the observations that the two windows share.
 2. Return one plus twice the sum, divided by the number of dates and by `horizon`. No dates give `1`.

# Arguments

  - `dates`: Row indices of the scored dates, in ascending order.
  - `horizon`: Forward window, in observations.

# Validation

  - `horizon >= 1`. Raise a `DomainError`.

# Returns

  - `omega::Rational{Int}`: The factor, at least `1`.

# Examples

Five windows of five observations, one at each observation:

```jldoctest
julia> PortfolioOptimisers.forecast_overlap_factor(1:5, 5)
17//5
```

Windows of two observations share one with the next window. With each second date missing, no two windows share an observation:

```jldoctest
julia> PortfolioOptimisers.forecast_overlap_factor(1:6, 2)
11//6

julia> PortfolioOptimisers.forecast_overlap_factor(1:2:6, 2)
1//1
```

# Related

  - [`forecast_book_summary`](@ref)
  - [`forecast_ic_window`](@ref)
"""
function forecast_overlap_factor(dates::VecInt, horizon::Integer)
    @argcheck(horizon >= 1, DomainError(horizon, "horizon must be at least one"))
    if isempty(dates)
        return 1 // 1
    end
    shared = 0
    for j in eachindex(dates)
        i = j - 1
        while i >= firstindex(dates) && dates[j] - dates[i] < horizon
            shared += horizon - (dates[j] - dates[i])
            i -= 1
        end
    end
    return 1 + 2 * shared // (length(dates) * horizon)
end
"""
    forecast_book_summary(ret::VecNum, fe::ForecastEvaluationResult;
                          constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
        -> PerformanceSummaryResult

Summarise the return series of a book whose entries are the means of forward windows.

[`performance_summary`](@ref) reads each entry of a series as the return of one period. Here an entry is the mean return of a window of `fe.horizon` observations, so the period is the window. The return of a window is `fe.horizon` times the entry, and a year holds `fe.ppy / fe.horizon` windows. A summary that reads each entry as the return of one observation gives a volatility that is too small by the square root of `fe.horizon`. Its Sharpe ratio is too large by the same factor.

The square root assumes that the returns of different observations are not correlated in time, as each annualised volatility does. A horizon of one gives [`performance_summary`](@ref) of the series at `fe.ppy`.

The number of windows in a year does not depend on `fe.step`. The step states how often a window starts, and not how long it is. Two figures depend on the step. The path adds [`forecast_path_span`](@ref) observations for each scored date, so no return enters the drawdown twice, and a date with no score adds nothing. The standard error of the Sharpe ratio reads the number of independent dates and not the number of dates, because overlapping windows share returns.

# Mathematical definition

```math
\\begin{align}
\\mu &= p \\, \\overline{r}\\,, \\qquad \\sigma = \\sqrt{p \\, h} \\, \\sigma_{r}\\,, \\qquad \\mathrm{SR} = \\dfrac{\\mu}{\\sigma}\\,,\\\\
\\mathrm{se}(\\mathrm{SR}) &= \\mathrm{se}_{T}(\\mathrm{SR}) \\sqrt{\\dfrac{T - 1}{T / \\omega - 1}}\\,,\\\\
\\mathrm{MDD} &= c \\, \\mathrm{MDD}_{r}\\,, \\qquad \\mathrm{CVaR} = h \\, \\mathrm{CVaR}_{r}\\,.
\\end{align}
```

Where:

  - ``\\overline{r}``, ``\\sigma_{r}``, ``\\mathrm{MDD}_{r}``, ``\\mathrm{CVaR}_{r}``: The mean, the standard deviation, the maximum drawdown and the conditional value at risk of the series.
  - $(math_dict[:p_opy])
  - ``h``: The forward window, in observations.
  - ``\\mathrm{se}_{T}(\\mathrm{SR})``: The standard error of [`performance_summary`](@ref) over ``T`` independent windows, with ``p / h`` windows in a year.
  - ``T``: The number of finite entries of the series.
  - ``\\omega``: The overlap factor of [`forecast_overlap_factor`](@ref).
  - ``c``: The observations that one date adds to the path, from [`forecast_path_span`](@ref).

# Algorithm

 1. Keep the finite entries of `ret`, and their dates. A horizon of one returns [`performance_summary`](@ref) of the entries at `fe.ppy`.
 2. Summarise `ret` as it is with [`performance_summary`](@ref) at `fe.ppy / fe.horizon`, giving `ps`. The rule `constant` reads the round-off of a return, so the series is not scaled before the call. The Sharpe ratio and the Sortino ratio of `ps` do not change with the scale of the series.
 3. Multiply the annualised return, the annualised volatility and the conditional value at risk of `ps` by `fe.horizon`.
 4. Multiply the maximum drawdown by the span of [`forecast_path_span`](@ref), and the Calmar ratio by `fe.horizon` over that span.
 5. Read the overlap factor of the dates with [`forecast_overlap_factor`](@ref). Widen the standard error of the Sharpe ratio to the count of independent dates. One date gives `NaN`.

# Arguments

  - `ret`: The return series of the book, with one entry for each date of `fe`. A date with no score holds `NaN`.
  - `fe`: The evaluation that the series comes from.
  - $(arg_dict[:constant_series])

# Validation

  - The rules of [`performance_summary`](@ref).

# Returns

  - `ps::PerformanceSummaryResult`: The summary. Its `ppy` is `fe.ppy / fe.horizon`, the number of windows in a year, and its `n_periods` is the number of finite entries of `ret`.

# Related

  - [`forecast_portfolio`](@ref)
  - [`forecast_path_span`](@ref)
  - [`forecast_overlap_factor`](@ref)
  - [`performance_summary`](@ref)
  - [`PerformanceSummaryResult`](@ref)
"""
function forecast_book_summary(ret::VecNum, fe::ForecastEvaluationResult;
                               constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::PerformanceSummaryResult
    horizon::Integer = fe.horizon
    ppy::Real = fe.ppy
    dates::AbstractVector{<:Integer} = fe.idx
    keep = isfinite.(ret)
    ret = ret[keep]
    if isone(horizon)
        return performance_summary(ret; ppy = ppy, constant = constant)
    end
    Tf = eltype(ret)
    h = Tf(horizon)
    c = Tf(forecast_path_span(fe))
    ps = performance_summary(ret; ppy = ppy / h, constant = constant)
    T = length(ret)
    # One date gives `0 / 0`, so a book with one date has no standard error.
    omega = Tf(forecast_overlap_factor(dates[keep], horizon))
    widen = sqrt((T - 1) * omega / (T - omega))
    return rebuild_struct(ps,
                          (; ann_return = h * ps.ann_return,
                           ann_volatility = h * ps.ann_volatility,
                           sharpe_stderr = widen * ps.sharpe_stderr,
                           calmar = ps.calmar * h / c, max_drawdown = c * ps.max_drawdown,
                           cvar = h * ps.cvar))
end
"""
    forecast_cross_section!(valid::AbstractVector{Bool}, key::AbstractVector{<:Real},
                            alpha::AbstractMatrix{<:Real}, t::Integer)

Mark the assets that carry a finite forecast at one evaluation date, and build their sort key.

The function reads the forecast alone. The target is the return after the date, so nobody knows at the date which targets will be missing. The key is the forecast inside the mask and `Inf` outside it, which is the form [`cross_sectional_ranks`](@ref) takes. The masked assets then sort to the end and take no rank.

# Mathematical definition

```math
\\begin{align}
k_{i} &= \\begin{cases} \\alpha_{ti} & i \\in \\mathcal{A}_{t}\\,,\\\\ \\infty & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``k_{i}``: Sort key of asset ``i``.
  - $(math_dict[:A_t_fc])
  - $(math_dict[:alpha_ti_fc])

# Arguments

  - `valid`: Mask to write, one entry per asset.
  - `key`: Sort key to write, one entry per asset.
  - `alpha`: Return Forecast history `observations × assets`, in return units.
  - `t`: Row index of the observation.

# Returns

  - `n::Int`: Number of assets in the cross-section, ``\\left| \\mathcal{A}_{t} \\right|``.

# Related

  - [`forecast_portfolio_weights`](@ref)
  - [`forecast_quantile_spread`](@ref)
  - [`cross_sectional_ranks`](@ref)
"""
function forecast_cross_section!(valid::AbstractVector{Bool}, key::AbstractVector{<:Real},
                                 alpha::AbstractMatrix{<:Real}, t::Integer)
    Tf = eltype(key)
    n = 0
    for i in eachindex(valid)
        v = isfinite(alpha[t, i])
        valid[i] = v
        key[i] = v ? Tf(alpha[t, i]) : Tf(Inf)
        n += v
    end
    return n
end
"""
    forecast_cross_section_mean(key::AbstractVector{<:Real}, valid::AbstractVector{Bool},
                                n::Integer, ::Type{Ta}) where {Ta} -> Tuple{Real, Bool}

Return the mean of the forecasts of one cross-section, and whether they are equal to round-off.

Equal forecasts state no order, so the date has no book. A forecast that a model computes can differ from an equal one in its last digits. The rank of such a forecast orders the round-off, so the test reads the forecast and not the signal. A forecast is no price ratio, and its unit is free, so the round-off has the size of the forecasts alone. [`is_round_off_spread`](@ref) states the bound.

# Algorithm

 1. Sum the marked entries of `key`, and find the least entry `lo` and the greatest entry `hi`.
 2. Divide the sum by `n` and clamp the answer to `lo` and `hi`, giving `m`. The clamp moves nothing in exact arithmetic.
 3. Test the largest distance from `m` to `lo` and to `hi` against the largest absolute entry with [`is_round_off_spread`](@ref), at the precision of `Ta`.

# Arguments

  - `key`: The forecasts of the date, from [`forecast_cross_section!`](@ref).
  - `valid`: Mask, one entry per asset.
  - `n`: Number of marked entries, at least one.
  - `Ta`: Floating-point type of the forecast history. `key` can have a wider type, and the round-off is that of the history.

# Returns

  - `(m, flat)::Tuple{Real, Bool}`: The mean, and `true` when the forecasts are equal to round-off.

# Related

  - [`forecast_portfolio_weights`](@ref)
  - [`forecast_cross_section!`](@ref)
  - [`is_round_off_spread`](@ref)
"""
function forecast_cross_section_mean(key::AbstractVector{<:Real},
                                     valid::AbstractVector{Bool}, n::Integer,
                                     ::Type{Ta}) where {Ta}
    Tf = eltype(key)
    m = zero(Tf)
    lo = Tf(Inf)
    hi = Tf(-Inf)
    for i in eachindex(valid)
        if !(valid[i])
            continue
        end
        m += key[i]
        lo = min(lo, key[i])
        hi = max(hi, key[i])
    end
    m = clamp(m / n, lo, hi)
    return m, is_round_off_spread(Ta(max(hi - m, m - lo)), Ta(max(abs(lo), abs(hi))), n)
end
"""
    forecast_centred_weights!(w::AbstractMatrix{<:Real}, k::Integer,
                              s::AbstractVector{<:Real}, valid::AbstractVector{Bool},
                              m::Real)

Centre one cross-sectional signal and write it into a row of the weight matrix at 200 % gross.

Centring makes the book dollar neutral. The rescaling makes the book hold one unit long and one unit short whatever the spread of the signal is. That fixes the scale across dates and across members, so two forecasts are comparable on a statistic built from their books.

A signal that is identically zero once centred leaves the row as it was, which is zero. Such a signal has no long side to fund a short side.

# Mathematical definition

```math
\\begin{align}
c_{i} &= s_{i} - m\\,, \\qquad i \\in \\mathcal{V}\\,,\\\\
w_{i} &= \\dfrac{2 c_{i}}{\\sum_{j \\in \\mathcal{V}} \\left\\lvert c_{j} \\right\\rvert}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{V}``: The assets of the cross-section, the `true` entries of `valid`.
  - ``s_{i}``: The signal of asset ``i``.
  - ``m``: The mean of the signal over ``\\mathcal{V}``.
  - ``c_{i}``: The centred signal, zero outside ``\\mathcal{V}``.
  - ``w_{i}``: The weight, zero outside ``\\mathcal{V}``.

# Algorithm

 1. Subtract `m` from each marked entry, giving `c`, which is zero outside the mask, and sum the absolute values into `g`.
 2. Write `2c / g` into row `k` of `w`. A zero `g` writes nothing.

# Arguments

  - `w`: Weight matrix to write, `evaluation dates × assets`.
  - `k`: Row of `w` to write.
  - `s`: The signal, one entry per asset.
  - `valid`: Mask, one entry per asset.
  - `m`: Mean of the marked entries of `s`.

# Returns

  - `nothing`.

# Related

  - [`forecast_portfolio_weights`](@ref)
  - [`forecast_cross_section!`](@ref)
"""
function forecast_centred_weights!(w::AbstractMatrix{<:Real}, k::Integer,
                                   s::AbstractVector{<:Real}, valid::AbstractVector{Bool},
                                   m::Real)
    Tf = eltype(w)
    g = zero(Tf)
    for i in eachindex(valid)
        g += valid[i] ? abs(s[i] - m) : zero(Tf)
    end
    if g > zero(Tf)
        for i in eachindex(valid)
            w[k, i] = valid[i] ? 2 * (s[i] - m) / g : zero(Tf)
        end
    end
    return nothing
end
"""
    forecast_portfolio_weights(alpha::AbstractMatrix{<:Real},
                               dates::AbstractVector{<:Integer}, kind::Symbol,
                               ties::Symbol, ::Type{Tf} = eltype(alpha)) where {Tf}

Build the weights of the long-short portfolio that a Return Forecast states by itself.

The portfolio holds the forecast and nothing else. It reads no covariance, no constraint and no solver, so its return measures what the ordering of the forecast is worth. It reads no target either, so a return that is missing after a date moves no weight of that date. `kind` chooses what the ordering reads. `:rank` reads the rank in the cross-section, which measures the order alone, so one extreme forecast moves the book no more than one ordinary forecast does. `ties` ranks a tie. Under `:average`, equal forecasts take equal weights. Under `:ordinal`, the order of the asset axis gives them different weights. `:zscore` reads the forecast value, so a conviction twice as large takes twice the weight.

[`forecast_centred_weights!`](@ref) centres and rescales both kinds, so both are dollar neutral at 200 % gross. A date with one asset, or with forecasts that are equal to round-off, holds no book, because the forecast states no order there. This holds for both kinds and under each rule of `ties`. A date with no finite forecast carries the book of the date before it, because the forecast states nothing there at all, so the date is no rebalance. The turnover out of it then reads the trade between the two books around it, and the date is in no statistic of the book, as a date that is not scorable must be. A date with forecasts and no target is a rebalance, and it gets the book of its forecasts.

This builder reads no threshold. A date with fewer scored assets than the `min_count` of an evaluation still gets its book, and [`forecast_portfolio`](@ref) decides which dates it scores.

# Algorithm

 1. Allocate `w`, one row per evaluation date and one column per asset, and fill it with zeros.
 2. For each date, mark its cross-section with [`forecast_cross_section!`](@ref), giving `valid`, `key` and the count `n`. A date with no finite forecast copies the row of the date before it, and leaves the first row at zero.
 3. Take the mean `m` of `key` with [`forecast_cross_section_mean`](@ref). Forecasts that are equal to round-off leave row `k` at zero.
 4. Under `:rank`, rank `key` with [`cross_sectional_ranks`](@ref) under `ties`, giving the signal `s` with the mean `(n + 1) / 2`. Under `:zscore`, take `key` itself as `s`, with the mean `m`.
 5. Centre and rescale `s` into row `k` with [`forecast_centred_weights!`](@ref).

# Arguments

  - `alpha`: Return Forecast history `observations × assets`, in return units.
  - `dates`: Row indices of the observations to build a portfolio at.
  - `kind`: `:rank` or `:zscore`.
  - $(arg_dict[:cross_sectional_ties]) `:zscore` reads no rank, so it ignores `ties`.
  - `Tf`: Element type of the weights. [`forecast_portfolio`](@ref) passes the type that its forecast and its target promote to, so the book has the precision of the evaluation.

# Validation

  - `kind` is `:rank` or `:zscore`. Raises a [`ConflictingArgumentError`](@ref).
  - The rules of [`cross_sectional_ranks`](@ref), under `:rank`.

# Returns

  - `w::MatNum`: Portfolio weights, `evaluation dates × assets`.

# Examples

```jldoctest
julia> alpha = [1.0 2.0 3.0; 3.0 2.0 1.0];

julia> PortfolioOptimisers.forecast_portfolio_weights(alpha, [1, 2], :zscore, :average)
2×3 Matrix{Float64}:
 -1.0  0.0   1.0
  1.0  0.0  -1.0
```

# Related

  - [`forecast_portfolio`](@ref)
  - [`forecast_cross_section!`](@ref)
  - [`forecast_cross_section_mean`](@ref)
  - [`forecast_centred_weights!`](@ref)
  - [`cross_sectional_ranks`](@ref)
  - [`ForecastEvaluationResult`](@ref)
"""
function forecast_portfolio_weights(alpha::AbstractMatrix{<:Real},
                                    dates::AbstractVector{<:Integer}, kind::Symbol,
                                    ties::Symbol, ::Type{Tf} = eltype(alpha)) where {Tf}
    @argcheck(kind in (:rank, :zscore),
              ConflictingArgumentError("book must be :rank or :zscore, got :$(kind)"))
    N = size(alpha, 2)
    w = zeros(Tf, length(dates), N)
    Ta = float_if_integer(eltype(alpha))
    key = Vector{Tf}(undef, N)
    valid = Vector{Bool}(undef, N)
    for (k, t) in enumerate(dates)
        n = forecast_cross_section!(valid, key, alpha, t)
        if !iszero(n)
            m, flat = forecast_cross_section_mean(key, valid, n, Ta)
            if flat
                continue
            end
            if kind === :rank
                # `n` ranks have this mean under each rule of ties.
                forecast_centred_weights!(w, k, cross_sectional_ranks(key, valid, ties),
                                          valid, Tf(n + 1) / 2)
            else
                forecast_centred_weights!(w, k, key, valid, m)
            end
        elseif k > 1
            w[k, :] .= view(w, k - 1, :)
        end
    end
    return w
end
"""
$(DocStringExtensions.TYPEDEF)

The long-short book that a Return Forecast states by itself, and its score.

[`forecast_portfolio`](@ref) returns it. The weights, the return and the turnover have one entry for each evaluation date, and the summary reads the return with its gaps dropped. A caller reads the fields by name, as `p.ret` or `p.summary.sharpe`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastPortfolioResult(w::MatNum, ret::VecNum, turnover::VecNum,
                            summary::AbstractResult, hit_rate::Real, mean_turnover::Real)
    ForecastPortfolioResult(; w::MatNum, ret::VecNum, turnover::VecNum,
                            summary::AbstractResult, hit_rate::Real, mean_turnover::Real)

The positional constructor checks the values. The keyword constructor takes each field by name, with no default, and calls it. [`forecast_portfolio`](@ref) gives a [`PerformanceSummaryResult`](@ref) as `summary`.

## Validation

  - `w` has one row for each entry of `ret`, and `turnover` has one entry for each entry of `ret`. Otherwise, the constructor raises a `DimensionMismatch`.
  - `hit_rate` is `NaN` or in ``[0, 1]``. Otherwise, the constructor raises a `DomainError`.
  - No entry of `turnover` and no `mean_turnover` is negative. A `NaN` passes. Otherwise, the constructor raises a `DomainError`.

# Related

  - [`forecast_portfolio`](@ref)
  - [`forecast_portfolio_weights`](@ref)
  - [`PerformanceSummaryResult`](@ref)
  - [`ForecastEvaluationResult`](@ref)
"""
@concrete struct ForecastPortfolioResult <: AbstractResult
    """
    Portfolio weights, `evaluation dates × assets`.
    """
    w
    """
    Portfolio target return, the mean for each observation of the forward window, one entry per evaluation date, `NaN` below the `min_count` of the evaluation.
    """
    ret
    """
    Turnover, one entry per evaluation date, `NaN` at the first date and wherever `ret` is `NaN`.
    """
    turnover
    """
    The [`PerformanceSummaryResult`](@ref) of `ret` with its gaps dropped. Its period is one forward window.
    """
    summary
    """
    Fraction of the finite entries of `ret` that are positive.
    """
    hit_rate
    """
    Mean of the finite entries of `turnover`.
    """
    mean_turnover
    function ForecastPortfolioResult(w::MatNum, ret::VecNum, turnover::VecNum,
                                     summary::AbstractResult, hit_rate::Real,
                                     mean_turnover::Real)
        @argcheck(size(w, 1) == length(ret) == length(turnover),
                  DimensionMismatch("w ($(size(w, 1)) rows), ret ($(length(ret))) and turnover ($(length(turnover))) must each hold one entry per evaluation date"))
        assert_nan_or_closed_unit_interval(hit_rate, :hit_rate)
        assert_nan_or_nonneg(turnover, :turnover)
        assert_nan_or_nonneg(mean_turnover, :mean_turnover)
        return new{typeof(w), typeof(ret), typeof(turnover), typeof(summary),
                   typeof(hit_rate), typeof(mean_turnover)}(w, ret, turnover, summary,
                                                            hit_rate, mean_turnover)
    end
end
function ForecastPortfolioResult(; w::MatNum, ret::VecNum, turnover::VecNum,
                                 summary::AbstractResult, hit_rate::Real,
                                 mean_turnover::Real)::ForecastPortfolioResult
    return ForecastPortfolioResult(w, ret, turnover, summary, hit_rate, mean_turnover)
end
"""
    forecast_portfolio(fe::ForecastEvaluationResult; book::Symbol = :rank,
                       constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
        -> ForecastPortfolioResult

Score the long-short portfolio that a Return Forecast states by itself.

The information coefficient states how well the forecast orders the cross-section. This verb states what that ordering earns as a book, which is the reading a caller acts on. The book reads no covariance, no constraint and no solver, so the forecast is the only thing it measures.

The return series is the return of a portfolio, so it gets the whole of [`performance_summary`](@ref) and not only a mean and a volatility. That is a Sharpe ratio and its standard error, a Sortino ratio, a Calmar ratio, a maximum drawdown and a conditional value at risk. Each return is the mean of a window of `fe.horizon` observations, so [`forecast_book_summary`](@ref) reads the window as the period of the summary.

The book of a date holds each asset with a finite forecast. The target decides no weight, because nobody knows at the date which returns will be missing after it. A held asset with no target adds zero to the return of the date. This is the rule of [`filter_held_gaps`](@ref) for a missing return. The weight of the asset stays in the book and in the turnover.

The turnover is the trade between the books of two evaluation dates. No factor annualises it. When `fe.step` is less than `fe.horizon`, the windows of several books overlap. A caller who holds each book for its whole window holds `fe.horizon / fe.step` books at a time, each with its share of the capital. That caller trades less at each date than the turnover states.

# Mathematical definition

```math
\\begin{align}
r_{j} &= \\begin{cases} \\sum_{i \\in \\mathcal{V}_{t_{j}}} w_{ji} \\, y_{t_{j} i} & \\left| \\mathcal{V}_{t_{j}} \\right| \\geq n_{\\min}\\,,\\\\ \\mathrm{NaN} & \\text{otherwise}\\,, \\end{cases}\\\\
\\tau_{j} &= \\begin{cases} \\sum_{i} \\left\\lvert w_{ji} - w_{j-1,i} \\right\\rvert & j > 1 \\text{ and } r_{j} \\text{ is finite}\\,,\\\\ \\mathrm{NaN} & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``r_{j}``: Portfolio return at evaluation date ``t_{j}``.
  - ``\\tau_{j}``: Turnover at evaluation date ``t_{j}``.
  - ``w_{ji}``: Weight of asset ``i`` at evaluation date ``t_{j}``, from [`forecast_portfolio_weights`](@ref).
  - ``n_{\\min}``: The threshold `fe.min_count`.
  - $(math_dict[:V_t_cs])
  - $(math_dict[:y_ti_fwd])
  - $(math_dict[:t_j_eval])

# The gaps of the return series

A date at which fewer than `fe.min_count` assets carry both a finite forecast and a finite target has no portfolio return. [`performance_summary`](@ref) states the Precomputed-returns contract, which needs a finite series. A `NaN` sorts last under `partialsort`, so the tail figure would be a finite wrong number and not a `NaN`. This verb therefore drops the gaps with `ret[isfinite.(ret)]` before the call, which is the remedy that docstring gives.

The gaps do not change the mean, the volatility or the two ratios built on them, because each is a sum over the dates that carry a number. They change `max_drawdown` and `calmar`, which read a path. The compressed path joins the date before a gap to the date after it, and the return that the book earned inside the gap is not in it. A loss inside the gap makes the compressed drawdown shallower than the drawdown of the held book, and a gain inside the gap can make it deeper. This verb applies no guard and no threshold, and reports the figure as it is. A caller who needs the drawdown of the held book lowers `min_count`, or contracts `w` with the target at the gap dates.

The book of a gap date stays in `w`, because [`forecast_portfolio_weights`](@ref) reads no threshold. Its turnover is a `NaN`, as its return is. The turnover of the next date reads the trade out of that book.

# Algorithm

 1. Build the weights of every evaluation date with [`forecast_portfolio_weights`](@ref) under `fe.ties`, giving `w`.
 2. For each date, contract its weights with its target over the assets that carry both a finite forecast and a finite target, giving `ret`. A held asset with no target adds zero. A date with fewer than `fe.min_count` such assets gets a `NaN` instead.
 3. Take the turnover of `w` with [`calc_turnover`](@ref), and write a `NaN` into every date whose return is a `NaN`, so the two series read the same dates.
 4. Summarise `ret` with [`forecast_book_summary`](@ref), which drops its gaps, under `constant`.
 5. Read the hit rate of `ret` with [`forecast_hit_rate`](@ref), and the mean of the finite entries of the turnover.

# Arguments

  - `fe`: The [`ForecastEvaluationResult`](@ref) to score.
  - `book`: `:rank` or `:zscore`, the two readings [`forecast_portfolio_weights`](@ref) states.
  - $(arg_dict[:constant_series])

# Validation

  - The rules of [`forecast_portfolio_weights`](@ref).
  - [`performance_summary`](@ref) needs at least one finite return. If no date of `fe` reaches `fe.min_count`, that verb raises, and this one does not check first.

# Returns

  - `p::ForecastPortfolioResult`: The six fields below. Earlier releases returned a `NamedTuple` of the same fields.

      + `w::MatNum`: Portfolio weights, `evaluation dates × assets`. A date below `fe.min_count` keeps its book, and a date with no finite forecast carries the book of the date before it.
      + `ret::VecNum`: Portfolio target return, one entry per evaluation date, `NaN` below `fe.min_count`.
      + `turnover::VecNum`: Turnover, one entry per evaluation date, `NaN` at the first and wherever `ret` is.
      + `summary::PerformanceSummaryResult`: The summary of `ret` with its gaps dropped. Its `ppy` is the number of windows in a year, `fe.ppy / fe.horizon`.
      + `hit_rate::Real`: The fraction of the finite entries of `ret` that are positive.
      + `mean_turnover::Real`: The mean of the finite entries of `turnover`.

# Related

  - [`ForecastPortfolioResult`](@ref)
  - [`forecast_portfolio_weights`](@ref)
  - [`forecast_book_summary`](@ref)
  - [`forecast_quantile_spread`](@ref)
  - [`forecast_evaluation`](@ref)
  - [`ForecastEvaluationResult`](@ref)
  - [`performance_summary`](@ref)
  - [`calc_turnover`](@ref)
"""
function forecast_portfolio(fe::ForecastEvaluationResult; book::Symbol = :rank,
                            constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::ForecastPortfolioResult
    alpha::AbstractMatrix{<:Real} = fe.alpha
    y::AbstractMatrix{<:Real} = fe.y
    dates::AbstractVector{<:Integer} = fe.idx
    min_count::Integer = fe.min_count
    ties::Symbol = fe.ties
    Tf = promote_type(eltype(alpha), eltype(y))
    w = forecast_portfolio_weights(alpha, dates, book, ties, Tf)
    N = size(alpha, 2)
    ret = fill(Tf(NaN), length(dates))
    for (k, t) in enumerate(dates)
        n = 0
        s = zero(Tf)
        for i in 1:N
            if isfinite(alpha[t, i]) && isfinite(y[t, i])
                n += 1
                s += w[k, i] * y[t, i]
            end
        end
        ret[k] = n >= min_count ? s : Tf(NaN)
    end
    turnover = calc_turnover(w)
    turnover[.!isfinite.(ret)] .= Tf(NaN)
    ftn = turnover[isfinite.(turnover)]
    return ForecastPortfolioResult(w, ret, turnover,
                                   forecast_book_summary(ret, fe; constant = constant),
                                   forecast_hit_rate(ret),
                                   isempty(ftn) ? Tf(NaN) : sum(ftn) / length(ftn))
end
"""
    forecast_tail_spread(av::AbstractVector{<:Real}, yv::AbstractVector{<:Real}, q::Real)

Return the top-minus-bottom target of one cross-section at one quantile.

The spread is the mean target of the assets in the top tail of the forecast, less the mean target of the assets in its bottom tail. It reads only the two tails, so the middle of the cross-section cannot move it. The middle is where a forecast carries the least information and the most noise.

The forecasts alone choose the two tails, so a missing target moves no asset from one tail to another. The mean of a tail reads the finite targets in it. A tail with no finite target has no mean, and the spread is then `NaN`.

The two cuts are symmetric, `q` and `1 - q`, and inclusive. An asset exactly on a threshold enters that tail, and a cross-section too small to separate the two tails puts one asset in both.

# Mathematical definition

```math
\\begin{align}
S &= \\dfrac{1}{\\left| \\mathcal{H} \\cap \\mathcal{F} \\right|} \\sum_{i \\in \\mathcal{H} \\cap \\mathcal{F}} y_{i} - \\dfrac{1}{\\left| \\mathcal{L} \\cap \\mathcal{F} \\right|} \\sum_{i \\in \\mathcal{L} \\cap \\mathcal{F}} y_{i}\\,,\\\\
\\mathcal{L} &= \\left\\{ i : a_{i} \\leq Q_{a}(q) \\right\\}\\,, \\qquad \\mathcal{H} = \\left\\{ i : a_{i} \\geq Q_{a}(1 - q) \\right\\}\\,.
\\end{align}
```

Where:

  - ``S``: The spread.
  - ``a_{i}``, ``y_{i}``: Forecast and target of asset ``i`` of the cross-section.
  - ``Q_{a}(p)``: The ``p``-quantile of the forecasts, from `Statistics.quantile`.
  - ``\\mathcal{L}``, ``\\mathcal{H}``: The bottom and the top tail. Neither is empty, because the least forecast is in ``\\mathcal{L}`` and the greatest is in ``\\mathcal{H}``.
  - ``\\mathcal{F}``: The assets with a finite target.

# Arguments

  - `av`: Forecasts of the cross-section, one finite entry per asset in it.
  - `yv`: Targets of the same assets, in the same order. An entry that is not finite is a missing target.
  - `q`: Tail fraction, in `(0, 0.5]`.

# Returns

  - `s::Real`: The spread, or `NaN` when no asset of one tail has a finite target.

# Examples

A missing target in the top tail leaves the mean of the other asset there. A missing bottom tail leaves no spread:

```jldoctest
julia> av = [1.0, 2.0, 3.0, 4.0, 5.0];

julia> PortfolioOptimisers.forecast_tail_spread(av, [1.0, 2.0, 3.0, 5.0, NaN], 0.25)
3.5

julia> PortfolioOptimisers.forecast_tail_spread(av, [NaN, 2.0, 3.0, 5.0, 6.0], 0.1)
NaN
```

# Related

  - [`forecast_quantile_spread`](@ref)
  - [`forecast_cross_section!`](@ref)
"""
function forecast_tail_spread(av::AbstractVector{<:Real}, yv::AbstractVector{<:Real},
                              q::Real)
    Tf = promote_type(eltype(av), eltype(yv))
    lo = Statistics.quantile(av, q)
    hi = Statistics.quantile(av, one(q) - q)
    sl = zero(Tf)
    sh = zero(Tf)
    nl = 0
    nh = 0
    for i in eachindex(av)
        if !isfinite(yv[i])
            continue
        end
        sl += av[i] <= lo ? yv[i] : zero(Tf)
        nl += av[i] <= lo
        sh += av[i] >= hi ? yv[i] : zero(Tf)
        nh += av[i] >= hi
    end
    # A tail with no finite target gives `0 / 0`, so the spread is `NaN`.
    return sh / nh - sl / nl
end
"""
$(DocStringExtensions.TYPEDEF)

The top-minus-bottom spread of a Return Forecast at each evaluation date, and the four figures of each column, one column per tail fraction.

[`forecast_quantile_spread`](@ref) returns it. The four figures are those of [`forecast_series_summary`](@ref), one entry per column of `spread`. A caller reads the fields by name, as `q.spread` or `q.sharpe`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastQuantileSpreadResult(spread::MatNum, ann_return::VecNum, ann_volatility::VecNum,
                                 sharpe::VecNum, hit_rate::VecNum)
    ForecastQuantileSpreadResult(; spread::MatNum, ann_return::VecNum, ann_volatility::VecNum,
                                 sharpe::VecNum, hit_rate::VecNum)

The positional constructor checks the values. The keyword constructor takes each field by name, with no default, and calls it.

## Validation

  - The four figures hold one entry for each column of `spread`. Otherwise, the constructor raises a `DimensionMismatch`.
  - No entry of `ann_volatility` is negative. A `NaN` passes. Otherwise, the constructor raises a `DomainError`.
  - Each entry of `hit_rate` is `NaN` or in ``[0, 1]``. Otherwise, the constructor raises a `DomainError`.

# Related

  - [`forecast_quantile_spread`](@ref)
  - [`forecast_series_summary`](@ref)
  - [`ForecastSummaryResult`](@ref)
"""
@concrete struct ForecastQuantileSpreadResult <: AbstractResult
    """
    The spread, `evaluation dates × quantiles`, `NaN` below the `min_count` of the evaluation and where a tail has no finite target.
    """
    spread
    """
    Annualised mean of each column of `spread`.
    """
    ann_return
    """
    Annualised standard deviation of each column of `spread`.
    """
    ann_volatility
    """
    Ratio of the annualised mean to the annualised standard deviation of each column.
    """
    sharpe
    """
    Fraction of the finite dates of each column that are positive.
    """
    hit_rate
    function ForecastQuantileSpreadResult(spread::MatNum, ann_return::VecNum,
                                          ann_volatility::VecNum, sharpe::VecNum,
                                          hit_rate::VecNum)
        Q = size(spread, 2)
        @argcheck(all(v -> length(v) == Q, (ann_return, ann_volatility, sharpe, hit_rate)),
                  DimensionMismatch("ann_return, ann_volatility, sharpe and hit_rate must each hold one entry per column of spread ($Q)"))
        assert_nan_or_nonneg(ann_volatility, :ann_volatility)
        assert_nan_or_closed_unit_interval(hit_rate, :hit_rate)
        return new{typeof(spread), typeof(ann_return), typeof(ann_volatility),
                   typeof(sharpe), typeof(hit_rate)}(spread, ann_return, ann_volatility,
                                                     sharpe, hit_rate)
    end
end
function ForecastQuantileSpreadResult(; spread::MatNum, ann_return::VecNum,
                                      ann_volatility::VecNum, sharpe::VecNum,
                                      hit_rate::VecNum)::ForecastQuantileSpreadResult
    return ForecastQuantileSpreadResult(spread, ann_return, ann_volatility, sharpe,
                                        hit_rate)
end
"""
    forecast_quantile_spread(fe::ForecastEvaluationResult; quantiles = (0.1,),
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
        -> ForecastQuantileSpreadResult

Score the top-minus-bottom spread of a Return Forecast, one column per quantile.

[`forecast_tail_spread`](@ref) states the spread of one date. This verb runs it over the evaluation dates and summarises each column. A spread is a difference of two means and not a book. It has no weights and no turnover, and a drawdown of it states nothing, so it gets the four figures of [`forecast_series_summary`](@ref) and not the whole of [`performance_summary`](@ref).

Each asset with a finite forecast enters the cut of the tails, as it enters the book of [`forecast_portfolio`](@ref). The targets enter the two means alone.

# Algorithm

 1. For each evaluation date, mark its cross-section with [`forecast_cross_section!`](@ref) and take the forecasts and the targets of its assets as `av` and `yv`. A date at which fewer than `fe.min_count` of the assets have a finite target stays `NaN`.
 2. For each quantile, take the spread of that cross-section with [`forecast_tail_spread`](@ref), giving a column of `spread`.
 3. Summarise each column with [`forecast_series_summary`](@ref) at `fe.ppy` and `fe.horizon`, under `constant`.

# Arguments

  - `fe`: The [`ForecastEvaluationResult`](@ref) to score.
  - `quantiles`: The tail fractions to cut. The other side of each cut is `1 - q`.
  - $(arg_dict[:constant_series])

# Validation

  - `!isempty(quantiles)`. Raises an [`IsEmptyError`](@ref).
  - Every entry of `quantiles` is finite and in `(0, 0.5]`. Raises a `DomainError`.

# Returns

  - `q::ForecastQuantileSpreadResult`: The five fields below. Earlier releases returned a `NamedTuple` of the same fields.

      + `spread::MatNum`: The spread, `evaluation dates × quantiles`, `NaN` below `fe.min_count` and where a tail has no finite target.
      + `ann_return::VecNum`: Annualised mean of each column.
      + `ann_volatility::VecNum`: Annualised standard deviation of each column.
      + `sharpe::VecNum`: Their ratio.
      + `hit_rate::VecNum`: The fraction of the finite dates of each column that are positive.

# Related

  - [`ForecastQuantileSpreadResult`](@ref)
  - [`forecast_tail_spread`](@ref)
  - [`forecast_series_summary`](@ref)
  - [`forecast_portfolio`](@ref)
  - [`forecast_evaluation`](@ref)
  - [`ForecastEvaluationResult`](@ref)
"""
function forecast_quantile_spread(fe::ForecastEvaluationResult; quantiles = (0.1,),
                                  constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::ForecastQuantileSpreadResult
    @argcheck(!isempty(quantiles), IsEmptyError("quantiles cannot be empty"))
    @argcheck(all(q -> isfinite(q) && zero(q) < q <= 0.5, quantiles),
              DomainError(quantiles, "every quantile must be finite and in (0, 0.5]"))
    alpha::AbstractMatrix{<:Real} = fe.alpha
    y::AbstractMatrix{<:Real} = fe.y
    dates::AbstractVector{<:Integer} = fe.idx
    min_count::Integer = fe.min_count
    ppy::Real = fe.ppy
    horizon::Integer = fe.horizon
    Tf = promote_type(eltype(alpha), eltype(y))
    N = size(alpha, 2)
    Q = length(quantiles)
    spread = fill(Tf(NaN), length(dates), Q)
    key = Vector{Tf}(undef, N)
    valid = Vector{Bool}(undef, N)
    for (k, t) in enumerate(dates)
        forecast_cross_section!(valid, key, alpha, t)
        yv = view(y, t, valid)
        if count(isfinite, yv) >= min_count
            av = key[valid]
            for (j, q) in enumerate(quantiles)
                spread[k, j] = forecast_tail_spread(av, yv, q)
            end
        end
    end
    summaries = [forecast_series_summary(view(spread, :, j), ppy, horizon;
                                         constant = constant) for j in 1:Q]
    return ForecastQuantileSpreadResult(spread, [s.ann_mean for s in summaries],
                                        [s.ann_vol for s in summaries],
                                        [s.ann_ir for s in summaries],
                                        [s.hit_rate for s in summaries])
end

export ForecastPortfolioResult, ForecastQuantileSpreadResult, forecast_portfolio,
       forecast_quantile_spread
