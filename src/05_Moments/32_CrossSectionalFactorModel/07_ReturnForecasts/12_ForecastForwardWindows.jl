"""
    forecast_window_grid(horizon::Integer, lag::Integer, n::Integer,
                         kind::Symbol) -> Vector{Tuple{Int, Int}}

Return the forward windows that a holding-period table or a decay table reads.

Both tables score one Return Forecast against `n` forward windows, and they differ only in where the `p`-th window sits. `:cumulative` lengthens the window and keeps its start, so period `p` measures the forecast over a book held for `p` horizons. `:disjoint` keeps the length and moves the start, so period `p` measures what the forecast still predicts `p - 1` horizons after the first window it could act on. At `p = 1` both kinds give the base evaluation's own window.

# Mathematical definition

```math
\\begin{align}
\\text{cumulative:} \\quad & \\left[ t + \\ell,\\; t + \\ell + p h \\right)\\,, \\\\
\\text{disjoint:} \\quad & \\left[ t + \\ell + (p - 1) h,\\; t + \\ell + p h \\right)\\,.
\\end{align}
```

Where:

  - ``t``: The observation the forecast is scored at.
  - ``h``: The horizon of the base evaluation.
  - ``\\ell``: The lag of the base evaluation.
  - ``p``: The period, from ``1`` to ``n``.

Each pair is the `(horizon, lag)` that [`forward_mean_returns`](@ref) reads, and its window of observations is `t + lag` to `t + lag + horizon - 1`, the half-open interval above.

# Arguments

  - $(arg_dict[:rf_horizon])
  - $(arg_dict[:rf_lag])
  - `n`: Number of forward periods.
  - `kind`: `:cumulative` for the holding-period table, `:disjoint` for the decay table.

# Validation

  - `n >= 1`. Raises a `DomainError`.
  - `kind` is `:cumulative` or `:disjoint`. Raises a [`ConflictingArgumentError`](@ref).

The function does not check `horizon` and `lag`. Both tables read them from an evaluation, and [`forecast_evaluation`](@ref) checks them there.

# Returns

  - `grid::Vector{Tuple{Int, Int}}`: One `(horizon, lag)` pair per period, in period order.

# Examples

```jldoctest
julia> PortfolioOptimisers.forecast_window_grid(2, 1, 3, :cumulative)
3-element Vector{Tuple{Int64, Int64}}:
 (2, 1)
 (4, 1)
 (6, 1)

julia> PortfolioOptimisers.forecast_window_grid(2, 1, 3, :disjoint)
3-element Vector{Tuple{Int64, Int64}}:
 (2, 1)
 (2, 3)
 (2, 5)
```

# Related

  - [`forecast_holding_period`](@ref)
  - [`forecast_decay`](@ref)
  - [`forward_mean_returns`](@ref)
"""
function forecast_window_grid(horizon::Integer, lag::Integer, n::Integer, kind::Symbol)
    @argcheck(n >= one(n), DomainError(n, "n_periods must be >= 1"))
    @argcheck(kind in (:cumulative, :disjoint),
              ConflictingArgumentError("kind must be :cumulative or :disjoint, got :$(kind)"))
    h = Int(horizon)
    l = Int(lag)
    return if kind === :cumulative
        [(p * h, l) for p in 1:n]
    else
        [(h, l + (p - 1) * h) for p in 1:n]
    end
end
"""
    forecast_common_dates(alpha::MatNum, ys::AbstractVector{<:MatNum},
                          dates::AbstractVector{<:Integer},
                          min_count::Integer) -> Vector{Int}

Return the evaluation dates at which every forward window of a table can be scored.

A reader compares the rows of a table down the column, the row of period `10` with the row of period `1`. That comparison holds only when both rows use the same dates. A deeper window matures later, so it scores fewer dates at the end of the sample, and a row that dropped them would move for a reason that has nothing to do with the forecast. The two tables therefore intersect the dates across the whole grid before they take any statistic, and every row of a table reads the set this function returns.

A date stays when at least `min_count` assets carry a finite forecast and a finite target under every window. The Spearman coefficient and the two books count the same assets, so none of them is `NaN` for lack of assets on a date this function keeps. The Pearson coefficient and the coverage also drop an asset whose weight is zero or not finite, so under such a weight history the Pearson coefficient can be `NaN` on a kept date.

# Mathematical definition

```math
\\mathcal{D}_{c} = \\left\\{ t \\in \\mathcal{D} : \\left\\lvert \\left\\{ i : \\alpha_{ti} \\text{ and } y^{(p)}_{ti} \\text{ are finite} \\right\\} \\right\\rvert \\geq m \\text{ for } p = 1, \\ldots, P \\right\\}\\,.
```

Where:

  - $(math_dict[:alpha_ti_fc])
  - ``y^{(p)}_{ti}``: Forward target of asset ``i`` at observation ``t`` under the ``p``-th window, `ys[p]`.
  - ``\\mathcal{D}``: The dates of the base evaluation, `dates`.
  - ``P``: The number of windows, `length(ys)`.
  - ``m``: The least number of assets, `min_count`.
  - ``\\mathcal{D}_{c}``: The common dates.

# Arguments

  - `alpha`: Return Forecast history `observations × assets`, in return units.
  - `ys`: One forward target `observations × assets` per window, on the axis of `alpha`.
  - `dates`: Row indices of the observations the base evaluation scores.
  - `min_count`: Least number of assets a cross-section needs at a date, under every window.

# Validation

  - `min_count >= 1`. Raises a `DomainError`.

# Returns

  - `common::Vector{Int}`: The common dates, in the order of `dates`. It is empty when no date stays, which is the answer for a grid deeper than the sample.

# Examples

```jldoctest
julia> alpha = [1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0];

julia> y1 = PortfolioOptimisers.forward_mean_returns(alpha, 1, 1);

julia> y2 = PortfolioOptimisers.forward_mean_returns(alpha, 2, 1);

julia> PortfolioOptimisers.forecast_common_dates(alpha, [y1, y2], [1, 2, 3], 2)
2-element Vector{Int64}:
 1
 2
```

# Related

  - [`forecast_holding_period`](@ref)
  - [`forecast_decay`](@ref)
  - [`forecast_window_grid`](@ref)
"""
function forecast_common_dates(alpha::MatNum, ys::AbstractVector{<:MatNum},
                               dates::AbstractVector{<:Integer}, min_count::Integer)
    @argcheck(min_count >= one(min_count), DomainError(min_count, "min_count must be >= 1"))
    common = Int[]
    for t in dates
        keep = true
        for y in ys
            n = 0
            for i in axes(alpha, 2)
                n += isfinite(alpha[t, i]) && isfinite(y[t, i])
            end
            if n < min_count
                keep = false
                break
            end
        end
        if keep
            push!(common, Int(t))
        end
    end
    return common
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the seventeen figures that one forward window adds to a table.

This type is an implementation detail and is not intended for direct use. [`forecast_window_row`](@ref) makes it, and [`forecast_window_table`](@ref) reads it field by field into the columns of a [`ForecastWindowResult`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`forecast_window_row`](@ref)
  - [`forecast_window_table`](@ref)
"""
@concrete struct WindowFigures
    """
    `spearman_mean_ic`: The mean rank information coefficient.
    """
    spearman_mean_ic
    """
    `spearman_ic_ir`: The information ratio of the rank coefficients.
    """
    spearman_ic_ir
    """
    `spearman_t_stat`: The t-statistic of the rank coefficients.
    """
    spearman_t_stat
    """
    `spearman_p_value`: The p-value of the rank coefficients.
    """
    spearman_p_value
    """
    `spearman_mean_ci_lb`: The lower end of the interval of the mean rank coefficient.
    """
    spearman_mean_ci_lb
    """
    `spearman_mean_ci_ub`: The upper end of the interval of the mean rank coefficient.
    """
    spearman_mean_ci_ub
    """
    `pearson_mean_ic`: The mean linear information coefficient.
    """
    pearson_mean_ic
    """
    `pearson_ic_ir`: The information ratio of the linear coefficients.
    """
    pearson_ic_ir
    """
    `pearson_t_stat`: The t-statistic of the linear coefficients.
    """
    pearson_t_stat
    """
    `pearson_p_value`: The p-value of the linear coefficients.
    """
    pearson_p_value
    """
    `pearson_mean_ci_lb`: The lower end of the interval of the mean linear coefficient.
    """
    pearson_mean_ci_lb
    """
    `pearson_mean_ci_ub`: The upper end of the interval of the mean linear coefficient.
    """
    pearson_mean_ci_ub
    """
    `rank_ann_return`: The annualised return of the rank book.
    """
    rank_ann_return
    """
    `rank_sharpe`: The Sharpe ratio of the rank book.
    """
    rank_sharpe
    """
    `zscore_ann_return`: The annualised return of the z-score book.
    """
    zscore_ann_return
    """
    `zscore_sharpe`: The Sharpe ratio of the z-score book.
    """
    zscore_sharpe
    """
    `mean_coverage`: The mean share of the universe that the window scored.
    """
    mean_coverage
end
"""
    forecast_window_row(fp::ForecastEvaluationResult, w::Option{<:MatNum},
                        min_count::Integer, mt::AbstractMeanTestEstimator;
                        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> WindowFigures

Return the seventeen figures that one forward window adds to a table.

The row computes no statistic of its own. It reads [`forecast_ic`](@ref) and [`forecast_ic_summary`](@ref) for the two information coefficients, [`forecast_portfolio`](@ref) for each of the two books, and [`forecast_coverage`](@ref) for the share of the universe the window scored. A window whose evaluation carries no date gives `NaN` for every figure and raises nothing, because a table deeper than the sample must still print.

In [`forecast_window_table`](@ref) the portfolio series of a row has no gap. [`forecast_common_dates`](@ref) kept every date of `fp` because at least `min_count` assets carry a finite pair there under this window, so the compressed path that [`forecast_portfolio`](@ref) summarises is the whole path, and its caveat about `max_drawdown` and `calmar` does not apply.

# Algorithm

 1. If `fp.idx` is empty, give `NaN` for every figure.
 2. Score the two coefficients with [`forecast_ic`](@ref) at `min_count`, and summarise them with [`forecast_ic_summary`](@ref) at `mt`, at the [`forecast_ic_lags`](@ref) and at the [`forecast_ic_window`](@ref) of `fp`.
 3. Build the `:rank` book and the `:zscore` book with [`forecast_portfolio`](@ref) under `constant`.
 4. Take the mean of the finite entries of [`forecast_coverage`](@ref), or `NaN` when no entry is finite.
 5. Convert every figure to the element type that `fp.alpha` and `fp.y` promote to.

# Arguments

  - `fp`: The evaluation of one forward window, on the table's common dates.
  - `w`: Cross-sectional weight history `observations × assets`, on the axis of `fp.alpha`, or `nothing` for equal weights.
  - `min_count`: Least number of assets a cross-section needs before a statistic of it is reported.
  - `mt`: The Mean Test of the t-statistics, the p-values and the intervals.
  - $(arg_dict[:constant_series])

# Validation

  - The rules of [`forecast_ic`](@ref), [`forecast_portfolio`](@ref) and [`forecast_coverage`](@ref), when `fp.idx` is not empty.

# Returns

  - `row::WindowFigures`: The seventeen figures, as the fields `spearman_mean_ic`, `spearman_ic_ir`, `spearman_t_stat`, `spearman_p_value`, `spearman_mean_ci_lb`, `spearman_mean_ci_ub`, `pearson_mean_ic`, `pearson_ic_ir`, `pearson_t_stat`, `pearson_p_value`, `pearson_mean_ci_lb`, `pearson_mean_ci_ub`, `rank_ann_return`, `rank_sharpe`, `zscore_ann_return`, `zscore_sharpe` and `mean_coverage` of a [`WindowFigures`](@ref). Every figure has the element type that `fp.alpha` and `fp.y` promote to, whatever the element type of `w`.

# Related

  - [`WindowFigures`](@ref)
  - [`forecast_holding_period`](@ref)
  - [`forecast_decay`](@ref)
  - [`forecast_ic_summary`](@ref)
  - [`forecast_portfolio`](@ref)
  - [`forecast_coverage`](@ref)
"""
function forecast_window_row(fp::ForecastEvaluationResult, w::Option{<:MatNum},
                             min_count::Integer, mt::AbstractMeanTestEstimator;
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    alpha::MatNum = fp.alpha
    y::MatNum = fp.y
    Tf = promote_type(real(eltype(alpha)), real(eltype(y)))
    if isempty(fp.idx)
        nan = Tf(NaN)
        return WindowFigures(nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan,
                             nan, nan, nan, nan, nan)
    end
    ic = forecast_ic_summary(forecast_ic(fp, w; min_count = min_count);
                             lags = forecast_ic_lags(fp), window = forecast_ic_window(fp),
                             mt = mt, assets = size(alpha, 2))
    rk = forecast_portfolio(fp; book = :rank, constant = constant)
    zs = forecast_portfolio(fp; book = :zscore, constant = constant)
    c = forecast_coverage(fp, w)
    fc = c[isfinite.(c)]
    return WindowFigures(Tf(ic.spearman.mean_ic), Tf(ic.spearman.ic_ir),
                         Tf(ic.spearman.t_stat), Tf(ic.spearman.p_value),
                         Tf(ic.spearman.mean_ci_lb), Tf(ic.spearman.mean_ci_ub),
                         Tf(ic.pearson.mean_ic), Tf(ic.pearson.ic_ir),
                         Tf(ic.pearson.t_stat), Tf(ic.pearson.p_value),
                         Tf(ic.pearson.mean_ci_lb), Tf(ic.pearson.mean_ci_ub),
                         Tf(rk.summary.ann_return), Tf(rk.summary.sharpe),
                         Tf(zs.summary.ann_return), Tf(zs.summary.sharpe),
                         isempty(fc) ? Tf(NaN) : Tf(sum(fc) / length(fc)))
end
"""
$(DocStringExtensions.TYPEDEF)

The score of one Return Forecast against a grid of forward windows, one entry per period, on one common date set.

[`forecast_holding_period`](@ref) and [`forecast_decay`](@ref) return it, and they differ only in the grid of windows. Each column but `idx` holds one entry per period, so a caller reads the shape of a column down the periods. `idx` holds the common evaluation dates that every period was scored on. `DataFrames.DataFrame(t)` writes the table with one row per period.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastWindowResult(period::VecInt, horizon::VecInt, lag::VecInt, idx::VecInt,
                         spearman_mean_ic::VecNum, spearman_ic_ir::VecNum,
                         spearman_t_stat::VecNum, spearman_p_value::VecNum,
                         spearman_mean_ci_lb::VecNum, spearman_mean_ci_ub::VecNum,
                         pearson_mean_ic::VecNum, pearson_ic_ir::VecNum,
                         pearson_t_stat::VecNum, pearson_p_value::VecNum,
                         pearson_mean_ci_lb::VecNum, pearson_mean_ci_ub::VecNum,
                         rank_ann_return::VecNum, rank_sharpe::VecNum,
                         zscore_ann_return::VecNum, zscore_sharpe::VecNum,
                         mean_coverage::VecNum)
    ForecastWindowResult(; period::VecInt, horizon::VecInt, lag::VecInt, idx::VecInt,
                         spearman_mean_ic::VecNum, spearman_ic_ir::VecNum,
                         spearman_t_stat::VecNum, spearman_p_value::VecNum,
                         spearman_mean_ci_lb::VecNum, spearman_mean_ci_ub::VecNum,
                         pearson_mean_ic::VecNum, pearson_ic_ir::VecNum,
                         pearson_t_stat::VecNum, pearson_p_value::VecNum,
                         pearson_mean_ci_lb::VecNum, pearson_mean_ci_ub::VecNum,
                         rank_ann_return::VecNum, rank_sharpe::VecNum,
                         zscore_ann_return::VecNum, zscore_sharpe::VecNum,
                         mean_coverage::VecNum)

The positional constructor checks the values. The keyword constructor takes each field by name, with no default, and calls it.

## Validation

  - Each column but `idx` holds one entry per period, as many as `period`. Otherwise, the constructor raises a `DimensionMismatch`.
  - The two p-values and `mean_coverage` are `NaN` or in ``[0, 1]``. Otherwise, the constructor raises a `DomainError`.
  - No lower bound of an interval is above its upper bound. A `NaN` bound passes. Otherwise, the constructor raises a `DomainError`.

# Related

  - [`forecast_holding_period`](@ref)
  - [`forecast_decay`](@ref)
  - [`DataFrames.DataFrame(t::ForecastWindowResult)`](@ref)
  - [`ForecastInformationCoefficientSummaryResult`](@ref)
  - [`ForecastPortfolioResult`](@ref)
"""
@concrete struct ForecastWindowResult <: AbstractResult
    """
    The period, `1` to `n`.
    """
    period
    """
    The horizon of the window of each period.
    """
    horizon
    """
    The lag of the window of each period.
    """
    lag
    """
    The common evaluation dates that every period was scored on.
    """
    idx
    """
    Mean of the rank information coefficient, one entry per period.
    """
    spearman_mean_ic
    """
    Information ratio of the rank information coefficient, one entry per period.
    """
    spearman_ic_ir
    """
    T-statistic of the mean rank information coefficient, from the Mean Test, one entry per period.
    """
    spearman_t_stat
    """
    Two-sided p-value of the null hypothesis that the mean rank information coefficient is zero, one entry per period.
    """
    spearman_p_value
    """
    Lower bound of the confidence interval of the mean rank information coefficient, one entry per period.
    """
    spearman_mean_ci_lb
    """
    Upper bound of the confidence interval of the mean rank information coefficient, one entry per period.
    """
    spearman_mean_ci_ub
    """
    Mean of the weighted Pearson information coefficient, one entry per period.
    """
    pearson_mean_ic
    """
    Information ratio of the weighted Pearson information coefficient, one entry per period.
    """
    pearson_ic_ir
    """
    T-statistic of the mean weighted Pearson information coefficient, from the Mean Test, one entry per period.
    """
    pearson_t_stat
    """
    Two-sided p-value of the null hypothesis that the mean weighted Pearson information coefficient is zero, one entry per period.
    """
    pearson_p_value
    """
    Lower bound of the confidence interval of the mean weighted Pearson information coefficient, one entry per period.
    """
    pearson_mean_ci_lb
    """
    Upper bound of the confidence interval of the mean weighted Pearson information coefficient, one entry per period.
    """
    pearson_mean_ci_ub
    """
    Annualised return of the `:rank` book of [`forecast_portfolio`](@ref), one entry per period.
    """
    rank_ann_return
    """
    Sharpe ratio of the `:rank` book, one entry per period.
    """
    rank_sharpe
    """
    Annualised return of the `:zscore` book of [`forecast_portfolio`](@ref), one entry per period.
    """
    zscore_ann_return
    """
    Sharpe ratio of the `:zscore` book, one entry per period.
    """
    zscore_sharpe
    """
    Mean of the finite entries of [`forecast_coverage`](@ref), one entry per period.
    """
    mean_coverage
    function ForecastWindowResult(period::VecInt, horizon::VecInt, lag::VecInt, idx::VecInt,
                                  spearman_mean_ic::VecNum, spearman_ic_ir::VecNum,
                                  spearman_t_stat::VecNum, spearman_p_value::VecNum,
                                  spearman_mean_ci_lb::VecNum, spearman_mean_ci_ub::VecNum,
                                  pearson_mean_ic::VecNum, pearson_ic_ir::VecNum,
                                  pearson_t_stat::VecNum, pearson_p_value::VecNum,
                                  pearson_mean_ci_lb::VecNum, pearson_mean_ci_ub::VecNum,
                                  rank_ann_return::VecNum, rank_sharpe::VecNum,
                                  zscore_ann_return::VecNum, zscore_sharpe::VecNum,
                                  mean_coverage::VecNum)
        t = new{typeof(period), typeof(horizon), typeof(lag), typeof(idx),
                typeof(spearman_mean_ic), typeof(spearman_ic_ir), typeof(spearman_t_stat),
                typeof(spearman_p_value), typeof(spearman_mean_ci_lb),
                typeof(spearman_mean_ci_ub), typeof(pearson_mean_ic), typeof(pearson_ic_ir),
                typeof(pearson_t_stat), typeof(pearson_p_value), typeof(pearson_mean_ci_lb),
                typeof(pearson_mean_ci_ub), typeof(rank_ann_return), typeof(rank_sharpe),
                typeof(zscore_ann_return), typeof(zscore_sharpe), typeof(mean_coverage)}(period,
                                                                                         horizon,
                                                                                         lag,
                                                                                         idx,
                                                                                         spearman_mean_ic,
                                                                                         spearman_ic_ir,
                                                                                         spearman_t_stat,
                                                                                         spearman_p_value,
                                                                                         spearman_mean_ci_lb,
                                                                                         spearman_mean_ci_ub,
                                                                                         pearson_mean_ic,
                                                                                         pearson_ic_ir,
                                                                                         pearson_t_stat,
                                                                                         pearson_p_value,
                                                                                         pearson_mean_ci_lb,
                                                                                         pearson_mean_ci_ub,
                                                                                         rank_ann_return,
                                                                                         rank_sharpe,
                                                                                         zscore_ann_return,
                                                                                         zscore_sharpe,
                                                                                         mean_coverage)
        assert_forecast_window_columns(t)
        return t
    end
end
function ForecastWindowResult(; period::VecInt, horizon::VecInt, lag::VecInt, idx::VecInt,
                              spearman_mean_ic::VecNum, spearman_ic_ir::VecNum,
                              spearman_t_stat::VecNum, spearman_p_value::VecNum,
                              spearman_mean_ci_lb::VecNum, spearman_mean_ci_ub::VecNum,
                              pearson_mean_ic::VecNum, pearson_ic_ir::VecNum,
                              pearson_t_stat::VecNum, pearson_p_value::VecNum,
                              pearson_mean_ci_lb::VecNum, pearson_mean_ci_ub::VecNum,
                              rank_ann_return::VecNum, rank_sharpe::VecNum,
                              zscore_ann_return::VecNum, zscore_sharpe::VecNum,
                              mean_coverage::VecNum)::ForecastWindowResult
    return ForecastWindowResult(period, horizon, lag, idx, spearman_mean_ic, spearman_ic_ir,
                                spearman_t_stat, spearman_p_value, spearman_mean_ci_lb,
                                spearman_mean_ci_ub, pearson_mean_ic, pearson_ic_ir,
                                pearson_t_stat, pearson_p_value, pearson_mean_ci_lb,
                                pearson_mean_ci_ub, rank_ann_return, rank_sharpe,
                                zscore_ann_return, zscore_sharpe, mean_coverage)
end
"""
    assert_forecast_window_columns(t::ForecastWindowResult)

Check the columns of a [`ForecastWindowResult`](@ref) that its constructor built.

The constructor builds the Result first and checks it here, so the check reads each column by its name and not by its position among twenty-one arguments.

# Arguments

  - `t`: The table to check.

# Validation

  - Each column but `idx` holds as many entries as `period`. Raises a `DimensionMismatch`.
  - The rules of [`assert_nan_or_closed_unit_interval`](@ref) on the two p-values and on `mean_coverage`, and of [`assert_ordered_bounds`](@ref) on the two intervals.

# Returns

  - `nothing`.

# Related

  - [`ForecastWindowResult`](@ref)
"""
function assert_forecast_window_columns(t::ForecastWindowResult)::Nothing
    P = length(t.period)
    @argcheck(all(f -> f === :idx || length(getfield(t, f)) == P,
                  fieldnames(ForecastWindowResult)),
              DimensionMismatch("every column of the table but idx must hold one entry per period, $P entries like period"))
    assert_nan_or_closed_unit_interval(t.spearman_p_value, :spearman_p_value)
    assert_nan_or_closed_unit_interval(t.pearson_p_value, :pearson_p_value)
    assert_nan_or_closed_unit_interval(t.mean_coverage, :mean_coverage)
    assert_ordered_bounds(t.spearman_mean_ci_lb, t.spearman_mean_ci_ub,
                          :spearman_mean_ci_lb, :spearman_mean_ci_ub)
    assert_ordered_bounds(t.pearson_mean_ci_lb, t.pearson_mean_ci_ub, :pearson_mean_ci_lb,
                          :pearson_mean_ci_ub)
    return nothing
end
"""
    DataFrames.DataFrame(t::ForecastWindowResult) -> DataFrame

Write a [`ForecastWindowResult`](@ref) as a table, with one row per period.

The columns are the fields of the Result in the order of the struct, less `idx`. `idx` is the common date set of every row, one value for the whole table, so it is table-level metadata, and `DataFrames.metadata(df, "idx")` reads it.

# Arguments

  - `t`: The table of [`forecast_holding_period`](@ref) or [`forecast_decay`](@ref).

# Returns

  - `df::DataFrame`: The table, one row per period.

# Examples

```jldoctest
julia> using DataFrames

julia> alpha = [1.0 2.0 3.0; 3.0 1.0 2.0; 2.0 3.0 1.0; 1.0 3.0 2.0; 2.0 1.0 3.0];

julia> fe = forecast_evaluation(alpha, PortfolioOptimisers.forward_mean_returns(alpha, 1, 1));

julia> df = DataFrame(forecast_holding_period(fe, alpha; n_periods = 2));

julia> (size(df), names(df)[1:3], metadata(df, "idx"))
((2, 20), ["period", "horizon", "lag"], [1, 2, 3])
```

# Related

  - [`ForecastWindowResult`](@ref)
  - [`forecast_holding_period`](@ref)
  - [`forecast_decay`](@ref)
"""
function DataFrames.DataFrame(t::ForecastWindowResult)
    df = DataFrames.DataFrame()
    for f in fieldnames(ForecastWindowResult)
        if f !== :idx
            df[!, f] = collect(getfield(t, f))
        end
    end
    DataFrames.metadata!(df, "idx", t.idx; style = :note)
    return df
end
"""
    forecast_window_table(fe::ForecastEvaluationResult, X::MatNum, w::Option{<:MatNum},
                          grid::AbstractVector{<:Tuple{Integer, Integer}},
                          min_count::Integer, ppy::Number,
                          mt::AbstractMeanTestEstimator;
                          constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> ForecastWindowResult

Score one Return Forecast against a grid of forward windows, on one common date set.

[`forecast_holding_period`](@ref) and [`forecast_decay`](@ref) both call this function, and they differ only in the grid that [`forecast_window_grid`](@ref) gives it. This docstring states the date rule, the statistics and the shape of the result once, for both.

# Algorithm

 1. Check `w` against the shape of `fe.alpha`, so a wrong weight history raises at every depth, also when no date stays.
 2. Build the forward target of each window from `X` with [`forward_mean_returns`](@ref).
 3. Intersect the dates of the base evaluation across the whole grid with [`forecast_common_dates`](@ref).
 4. For each window, build a [`ForecastEvaluationResult`](@ref) that carries `fe.alpha` and `fe.umsk`, the window's target, the common dates, the window's own `horizon` and `lag`, `min_count` and `ppy`, and read its row with [`forecast_window_row`](@ref) at `mt` and `constant`.
 5. Transpose the rows into columns, one entry per period, and build a [`ForecastWindowResult`](@ref).

# Arguments

  - `fe`: The base evaluation, from [`forecast_evaluation`](@ref). Its `alpha`, `umsk`, `target`, `step` and `ties` go into every window, and its `idx` are the dates the common set is taken from.
  - `X`: The target history `observations × assets` the forward windows are taken over, on the axis of `fe.alpha`. It is what [`forecast_target_history`](@ref) gives for `fe.target`.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights.
  - `grid`: One `(horizon, lag)` pair per period, from [`forecast_window_grid`](@ref).
  - `min_count`: Least number of assets a cross-section needs, for the date rule and for the statistics alike.
  - `ppy`: Observations per year of the annualised columns, which every window carries.
  - `mt`: The Mean Test of the t-statistics, the p-values and the intervals.
  - $(arg_dict[:constant_series])

# Validation

  - `ppy > 0`. Raises a `DomainError`.
  - `size(X) == size(fe.alpha)`. Raises a `DimensionMismatch`.
  - `!isempty(grid)`. Raises an [`IsEmptyError`](@ref).
  - `size(w) == size(fe.alpha)`, when `w` is not `nothing`. Raises a `DimensionMismatch`.
  - No finite weight of `w` is negative. Raises a `DomainError`.
  - The rules of [`forecast_common_dates`](@ref) and [`forecast_window_row`](@ref).

# Returns

  - `t::ForecastWindowResult`: The columns [`forecast_holding_period`](@ref) documents.

# Related

  - [`ForecastWindowResult`](@ref)
  - [`forecast_holding_period`](@ref)
  - [`forecast_decay`](@ref)
  - [`forecast_window_grid`](@ref)
  - [`forecast_window_row`](@ref)
  - [`forecast_common_dates`](@ref)
"""
function forecast_window_table(fe::ForecastEvaluationResult, X::MatNum, w::Option{<:MatNum},
                               grid::AbstractVector{<:Tuple{Integer, Integer}},
                               min_count::Integer, ppy::Number,
                               mt::AbstractMeanTestEstimator;
                               constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::ForecastWindowResult
    @argcheck(ppy > zero(ppy), DomainError(ppy, "ppy must be positive"))
    alpha::MatNum = fe.alpha
    @argcheck(size(X, 1) == size(alpha, 1) && size(X, 2) == size(alpha, 2),
              DimensionMismatch("the target history ($(size(X, 1))×$(size(X, 2))) must match the Return Forecast history ($(size(alpha, 1))×$(size(alpha, 2)))"))
    @argcheck(!isempty(grid), IsEmptyError("grid cannot be empty"))
    forecast_ic_weights(alpha, w)
    ys = [forward_mean_returns(X, h, l) for (h, l) in grid]
    common = forecast_common_dates(alpha, ys, fe.idx, min_count)
    rows = [forecast_window_row(rebuild_struct(fe,
                                               (; y = ys[p], idx = common,
                                                horizon = grid[p][1], lag = grid[p][2],
                                                min_count = min_count, ppy = ppy)), w,
                                min_count, mt; constant = constant)
            for p in eachindex(grid)]
    return ForecastWindowResult(collect(eachindex(grid)), [g[1] for g in grid],
                                [g[2] for g in grid], common,
                                [r.spearman_mean_ic for r in rows],
                                [r.spearman_ic_ir for r in rows],
                                [r.spearman_t_stat for r in rows],
                                [r.spearman_p_value for r in rows],
                                [r.spearman_mean_ci_lb for r in rows],
                                [r.spearman_mean_ci_ub for r in rows],
                                [r.pearson_mean_ic for r in rows],
                                [r.pearson_ic_ir for r in rows],
                                [r.pearson_t_stat for r in rows],
                                [r.pearson_p_value for r in rows],
                                [r.pearson_mean_ci_lb for r in rows],
                                [r.pearson_mean_ci_ub for r in rows],
                                [r.rank_ann_return for r in rows],
                                [r.rank_sharpe for r in rows],
                                [r.zscore_ann_return for r in rows],
                                [r.zscore_sharpe for r in rows],
                                [r.mean_coverage for r in rows])
end
"""
    forecast_holding_period(fe::ForecastEvaluationResult, X::MatNum,
                            w::Option{<:MatNum} = nothing; n_periods::Integer = 10,
                            mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                            min_count::Integer = fe.min_count, ppy::Number = fe.ppy,
                            constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> ForecastWindowResult
    forecast_holding_period(fe::ForecastEvaluationResult, rd::ReturnsResult,
                            csfm::CrossSectionalFactorModel;
                            weighting::Option{<:AbstractOrthogonalityMetric} = nothing,
                            n_periods::Integer = 10, min_count::Integer = fe.min_count,
                            mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                            ppy::Number = fe.ppy,
                            constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> ForecastWindowResult

Score a Return Forecast against cumulative forward windows, one row per holding period.

The base evaluation measures the forecast over a book held for one horizon. This function measures it over `p` horizons held end to end, for `p` from `1` to `n_periods`, and a caller reads the shape of that column to choose a rebalancing frequency. A coefficient that holds as the window lengthens says the forecast is about a slow quantity. A coefficient that falls says the book must turn over to capture it.

# Every row uses one date set

A deeper window matures later, so it scores fewer dates at the end of the sample. [`forecast_common_dates`](@ref) therefore intersects the dates across the whole grid before the table takes any statistic, so a fall down the column comes from the forecast and not from a change of sample.

The set shrinks as `n_periods` grows. The rows of one table are comparable with each other, but a table at one depth is not comparable with a table at another depth. To compare two depths, read the deeper table and truncate it.

`n_periods` is a keyword and not a field of the evaluation, so a caller reads the table at a second depth without a second pairing to build `fe`, which can cost a rolling refit. `ppy` is a keyword for the same reason: annualisation is a linear rescale, the mean times `ppy` and the ratio times its square root. `ppy = 1` gives the table for one observation of an evaluation whose summary is annualised.

The ratio of a row reads the `horizon` of that row, through [`forecast_book_summary`](@ref). A book whose returns are not correlated in time has the same expected ratio at each period. A ratio that falls as the period grows shows a forecast that fades.

# The test of a deeper row reads the overlap

The stride between two dates is the base evaluation's, and it does not grow with the window. From the second row on, consecutive windows therefore share returns. At the default stride, which is `fe.horizon`, the window of row `p` overlaps the windows of its `p - 1` neighbours on each side. When the forecast keeps its ranking from one date to the next, the consecutive coefficients of a deep row are then correlated, and for a forecast with no skill a t-statistic that treated them as independent would spread by about ``\\sqrt{p}`` down the column. The Mean Test `mt` reads this dependence at each row, as [`forecast_ic_summary`](@ref) states, so a p-value that holds down the column means that the forecast holds. [`OverlapMeanTest`](@ref) reads the row's own [`forecast_ic_lags`](@ref). Each row resolves the generator of `mt`, so a seeded test draws the same multipliers at every row. The `ic_ir` columns are the per-date ratio, with no correction.

# Algorithm

 1. Build the grid with [`forecast_window_grid`](@ref) at `:cumulative`, giving the windows ``[t + \\ell,\\, t + \\ell + p h)``.
 2. Score it with [`forecast_window_table`](@ref).

# Arguments

  - `fe`: The base evaluation, from [`forecast_evaluation`](@ref). Its `horizon` and `lag` set the grid, its `alpha`, `umsk`, `target`, `step` and `ties` go into every window, and its `idx` are the dates the common set is taken from.
  - `X`: The target history `observations × assets` the forward windows are taken over, on the axis of `fe.alpha`. The block method builds it from `fe.target` with [`forecast_target_history`](@ref). The bare method takes it, so a caller can score a history that the library did not build.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights. Only the Pearson coefficient and the coverage read it.
  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.
  - `csfm`: The fitted factor-model block the evaluation was built on.
  - `weighting`: A member of [`AbstractOrthogonalityMetric`](@ref), or `nothing` for equal weights, resolved by [`cross_sectional_diagnostic_weights`](@ref).
  - `n_periods`: Number of forward periods, the depth of the table.
  - `mt`: The Mean Test of the t-statistics, the p-values and the intervals.
  - $(arg_dict[:constant_series])
  - `min_count`: Least number of assets a cross-section needs. It defaults to the threshold the evaluation carries, and it applies to the common dates and to the statistics alike.
  - $(arg_dict[:fe_table_ppy])

# Validation

  - The rules of [`forecast_window_grid`](@ref) and [`forecast_window_table`](@ref), and, for the block method, of [`forecast_target_history`](@ref) and [`cross_sectional_diagnostic_weights`](@ref).

# Returns

  - `t::ForecastWindowResult`: Twenty-one columns. `idx` holds the common dates, and each of the other twenty holds one entry per period. `DataFrames.DataFrame(t)` writes the twenty with one row per period. Earlier releases returned a `NamedTuple` of the same columns.

      + `period::Vector{Int}`: `1` to `n_periods`.
      + `horizon::Vector{Int}`: The window's horizon, `p` times `fe.horizon`.
      + `lag::Vector{Int}`: The window's lag, `fe.lag` at every period.
      + `idx::Vector{Int}`: The common evaluation dates every row was computed on.
      + `spearman_mean_ic`, `spearman_ic_ir`, `spearman_t_stat`, `spearman_p_value`, `spearman_mean_ci_lb`, `spearman_mean_ci_ub`: The Spearman coefficient's summary, from [`forecast_ic_summary`](@ref) at `mt`.
      + `pearson_mean_ic`, `pearson_ic_ir`, `pearson_t_stat`, `pearson_p_value`, `pearson_mean_ci_lb`, `pearson_mean_ci_ub`: The Pearson coefficient's summary.
      + `rank_ann_return`, `rank_sharpe`: The annualised return and the ratio of the `:rank` book, from [`forecast_portfolio`](@ref), at `ppy` observations per year.
      + `zscore_ann_return`, `zscore_sharpe`: The same two figures of the `:zscore` book.
      + `mean_coverage`: The mean of the finite entries of [`forecast_coverage`](@ref).

# Examples

```jldoctest
julia> alpha = [1.0 2.0 3.0; 3.0 1.0 2.0; 2.0 3.0 1.0; 1.0 3.0 2.0; 2.0 1.0 3.0];

julia> fe = forecast_evaluation(alpha, PortfolioOptimisers.forward_mean_returns(alpha, 1, 1));

julia> t = forecast_holding_period(fe, alpha; n_periods = 2);

julia> t.horizon
2-element Vector{Int64}:
 1
 2

julia> t.idx
3-element Vector{Int64}:
 1
 2
 3
```

# Related

  - [`ForecastWindowResult`](@ref)
  - [`forecast_decay`](@ref)
  - [`forecast_window_grid`](@ref)
  - [`forecast_window_table`](@ref)
  - [`forecast_evaluation`](@ref)
  - [`ForecastEvaluationResult`](@ref)
  - [`forecast_target_history`](@ref)
"""
function forecast_holding_period(fe::ForecastEvaluationResult, X::MatNum,
                                 w::Option{<:MatNum} = nothing; n_periods::Integer = 10,
                                 mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                                 min_count::Integer = fe.min_count, ppy::Number = fe.ppy,
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return forecast_window_table(fe, X, w,
                                 forecast_window_grid(fe.horizon, fe.lag, n_periods,
                                                      :cumulative), min_count, ppy, mt;
                                 constant = constant)
end
function forecast_holding_period(fe::ForecastEvaluationResult, rd::ReturnsResult,
                                 csfm::CrossSectionalFactorModel;
                                 weighting::Option{<:AbstractOrthogonalityMetric} = nothing,
                                 n_periods::Integer = 10, min_count::Integer = fe.min_count,
                                 ppy::Number = fe.ppy,
                                 mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                                 constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return forecast_holding_period(fe, forecast_target_history(fe.target, rd, csfm),
                                   cross_sectional_diagnostic_weights(weighting, csfm);
                                   n_periods = n_periods, min_count = min_count, ppy = ppy,
                                   mt = mt, constant = constant)
end
"""
    forecast_decay(fe::ForecastEvaluationResult, X::MatNum,
                   w::Option{<:MatNum} = nothing; n_periods::Integer = 10,
                   mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                   min_count::Integer = fe.min_count, ppy::Number = fe.ppy,
                   constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> ForecastWindowResult
    forecast_decay(fe::ForecastEvaluationResult, rd::ReturnsResult,
                   csfm::CrossSectionalFactorModel;
                   weighting::Option{<:AbstractOrthogonalityMetric} = nothing,
                   n_periods::Integer = 10, min_count::Integer = fe.min_count,
                   mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                   ppy::Number = fe.ppy,
                   constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> ForecastWindowResult

Score a Return Forecast against disjoint forward windows, one row per period out.

[`forecast_holding_period`](@ref) lengthens the window, and this function moves it. Period `p` scores the same forecast against the horizon that starts `p - 1` horizons after the first window the forecast could act on, so the column shows how fast the forecast decays. A coefficient that is large at `p = 1` and near zero at `p = 2` says that the forecast is used up within one horizon, and a delay of one horizon loses it. A coefficient that persists says that a later entry still earns a return.

The two tables agree at `p = 1`, which is the base evaluation's own window, and they differ from `p = 2` on. Both use the dates at which every window can be scored, so the rows of one table are comparable with each other, and two tables of different depth are not.

# Algorithm

 1. Build the grid with [`forecast_window_grid`](@ref) at `:disjoint`, giving the windows ``[t + \\ell + (p - 1) h,\\, t + \\ell + p h)``.
 2. Score it with [`forecast_window_table`](@ref).

# Arguments

  - `fe`: The base evaluation, from [`forecast_evaluation`](@ref). Its `horizon` and `lag` set the grid.
  - `X`: The target history `observations × assets` the forward windows are taken over, on the axis of `fe.alpha`.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights.
  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.
  - `csfm`: The fitted factor-model block the evaluation was built on.
  - `weighting`: A member of [`AbstractOrthogonalityMetric`](@ref), or `nothing` for equal weights, resolved by [`cross_sectional_diagnostic_weights`](@ref).
  - `n_periods`: Number of forward periods, the depth of the table.
  - `mt`: The Mean Test of the t-statistics, the p-values and the intervals.
  - $(arg_dict[:constant_series])
  - `min_count`: Least number of assets a cross-section needs. It applies to the common dates and to the statistics alike.
  - $(arg_dict[:fe_table_ppy])

# Validation

  - The rules of [`forecast_window_grid`](@ref) and [`forecast_window_table`](@ref), and, for the block method, of [`forecast_target_history`](@ref) and [`cross_sectional_diagnostic_weights`](@ref).

# Returns

  - `t::ForecastWindowResult`: The columns [`forecast_holding_period`](@ref) documents. `horizon` is `fe.horizon` at every period and `lag` is `fe.lag + (p - 1) * fe.horizon`.

# Examples

```jldoctest
julia> alpha = [1.0 2.0 3.0; 3.0 1.0 2.0; 2.0 3.0 1.0; 1.0 3.0 2.0; 2.0 1.0 3.0];

julia> y = PortfolioOptimisers.forward_mean_returns(alpha, 1, 1);

julia> t = forecast_decay(forecast_evaluation(y, y), alpha; n_periods = 2);

julia> t.lag
2-element Vector{Int64}:
 1
 2

julia> t.spearman_mean_ic[1]
1.0
```

The forecast is the forward target itself, so the first period scores a perfect coefficient,
and the second scores what is left of it one horizon later.

# Related

  - [`ForecastWindowResult`](@ref)
  - [`forecast_holding_period`](@ref)
  - [`forecast_window_grid`](@ref)
  - [`forecast_window_table`](@ref)
  - [`forecast_evaluation`](@ref)
  - [`ForecastEvaluationResult`](@ref)
"""
function forecast_decay(fe::ForecastEvaluationResult, X::MatNum,
                        w::Option{<:MatNum} = nothing; n_periods::Integer = 10,
                        mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                        min_count::Integer = fe.min_count, ppy::Number = fe.ppy,
                        constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return forecast_window_table(fe, X, w,
                                 forecast_window_grid(fe.horizon, fe.lag, n_periods,
                                                      :disjoint), min_count, ppy, mt;
                                 constant = constant)
end
function forecast_decay(fe::ForecastEvaluationResult, rd::ReturnsResult,
                        csfm::CrossSectionalFactorModel;
                        weighting::Option{<:AbstractOrthogonalityMetric} = nothing,
                        n_periods::Integer = 10, min_count::Integer = fe.min_count,
                        ppy::Number = fe.ppy,
                        mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                        constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return forecast_decay(fe, forecast_target_history(fe.target, rd, csfm),
                          cross_sectional_diagnostic_weights(weighting, csfm);
                          n_periods = n_periods, min_count = min_count, ppy = ppy, mt = mt,
                          constant = constant)
end

export ForecastWindowResult, forecast_holding_period, forecast_decay
