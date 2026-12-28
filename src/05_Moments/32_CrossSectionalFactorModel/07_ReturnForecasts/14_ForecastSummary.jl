"""
    forecast_summary_names(names::Nothing, n::Integer,
                           label::AbstractString = "Forecast") -> Vector{String}
    forecast_summary_names(names::AbstractVector{<:AbstractString}, n::Integer,
                           label::AbstractString = "Forecast") -> Vector{String}

Return the names axis of a summary, one name per evaluation or per candidate.

A reader reads a summary as a table, and a row without a name tells the reader little. An evaluation carries the pairing and its parameters but no name, so the caller supplies the names. The method for `nothing` numbers the rows in the order of the evaluations, as `"<label> k"`. [`performance_summary`](@ref) reads the same axis for its candidates, with the label `"Portfolio"`.

# Arguments

  - `names`: One name per evaluation, or `nothing` to number them.
  - `n`: Number of evaluations the summary carries.
  - `label`: The word of each default name. The method for a vector of names does not read it.

# Validation

  - `length(names) == n`. Raises a `DimensionMismatch`.

# Returns

  - `names::Vector{String}`: One name per evaluation, in the order of the evaluations.

# Related

  - [`forecast_evaluation_summary`](@ref)
  - [`ForecastSummaryResult`](@ref)
"""
function forecast_summary_names(::Nothing, n::Integer, label::AbstractString = "Forecast")
    return ["$(label) $(k)" for k in 1:n]
end
function forecast_summary_names(names::AbstractVector{<:AbstractString}, n::Integer,
                                ::AbstractString = "Forecast")
    @argcheck(length(names) == n,
              DimensionMismatch("names carries $(length(names)) entries and the summary carries $(n) evaluation(s)"))
    return String[String(nm) for nm in names]
end
"""
    same_configuration(a::Union{AbstractEstimator, AbstractAlgorithm,
                                StatsBase.CovarianceEstimator},
                       b::Union{AbstractEstimator, AbstractAlgorithm,
                                StatsBase.CovarianceEstimator}) -> Bool
    same_configuration(a::StatsBase.AbstractWeights, b::StatsBase.AbstractWeights) -> Bool
    same_configuration(a::Union{AbstractArray, Tuple, NamedTuple},
                       b::Union{AbstractArray, Tuple, NamedTuple}) -> Bool
    same_configuration(a, b) -> Bool

Return whether two values state the same configuration.

Two evaluations are comparable only when they answer for the same quantity, and that quantity is the [`AbstractForecastTarget`](@ref) of the pairing. [`forecast_summary_assert_same_question`](@ref) compares the two targets with this function. A [`PanelFieldTarget`](@ref) can hold a Descriptor Estimator, and two estimators with equal fields are the same target.

The library defines no equality on an estimator or an algorithm, so `isequal` on two of them falls back to `===`. That compares a field that holds a vector by identity, and two equal estimators that hold two copies of one vector then differ. This function compares by value at each level instead.

 1. Two estimators or algorithms are the same when their types have one name and each pair of their fields is the same, in declaration order. A type parameter that is a value, such as a `Symbol`, must be equal too. Two estimators with no field are the same when they have one type. A covariance estimator of another package is an estimator here.
 2. Two vectors of observation weights are the same when their types have one name and their entries are equal. `AnalyticWeights` and `FrequencyWeights` with equal entries give two corrected covariances.
 3. Two other arrays, tuples or named tuples are the same when their keys are equal and each pair of their entries is the same.
 4. Any other pair of values is the same under `isequal`.

# Arguments

  - `a`: The first value, such as the forward target of the first evaluation.
  - `b`: The second value.

# Returns

  - `same::Bool`: `true` when the two values state the same configuration.

# Related

  - [`forecast_summary_assert_same_question`](@ref)
  - [`AbstractForecastTarget`](@ref)
  - [`PanelFieldTarget`](@ref)
"""
function same_configuration(a::Union{AbstractEstimator, AbstractAlgorithm,
                                     StatsBase.CovarianceEstimator},
                            b::Union{AbstractEstimator, AbstractAlgorithm,
                                     StatsBase.CovarianceEstimator})::Bool
    A, B = typeof(a), typeof(b)
    if Base.typename(A) !== Base.typename(B) || (iszero(nfields(a)) && A !== B)
        return false
    end
    # A parameter that is a type follows the type of a field, and the fields decide there.
    if !all(isa(p, Type) || p === q for (p, q) in zip(A.parameters, B.parameters))
        return false
    end
    for i in 1:nfields(a)
        if !same_configuration(getfield(a, i), getfield(b, i))
            return false
        end
    end
    return true
end
function same_configuration(a::StatsBase.AbstractWeights,
                            b::StatsBase.AbstractWeights)::Bool
    return Base.typename(typeof(a)) === Base.typename(typeof(b)) &&
           length(a) == length(b) &&
           all(isequal(x, y) for (x, y) in zip(a, b))
end
function same_configuration(a::Union{AbstractArray, Tuple, NamedTuple},
                            b::Union{AbstractArray, Tuple, NamedTuple})::Bool
    return keys(a) == keys(b) && all(same_configuration(x, y) for (x, y) in zip(a, b))
end
function same_configuration(a, b)::Bool
    return isequal(a, b)
end
"""
    forecast_summary_assert_same_question(fes::AbstractVector{<:ForecastEvaluationResult})

Refuse a set of evaluations that do not answer one question, and name the field that differs.

A summary puts one row per forecast beside the others, so the rows must answer one question. Seven fields of a [`ForecastEvaluationResult`](@ref) define the question:

  - the forward target sets the quantity that the evaluation scores,
  - `horizon` and `lag` set the window of that quantity,
  - `step` sets the stride of the sample,
  - `min_count` sets which cross-sections enter the sample,
  - `ties` sets how the rank statistics rank a tie,
  - `ppy` sets the units of the annualised columns.

The check refuses a difference in any of them, because the summary would otherwise report that difference as a difference in skill.

The universe is part of the question too. Two forecasts over two universes answer two questions, even when their parameters agree. So the asset axis must agree, and so must `umsk`, which is the denominator of every coverage column of the summary. The check compares neither `alpha` nor `y`. The forecasts differ by design, because the summary exists to compare them.

The check does not compare the evaluation `dates` either. Two evaluations that answer one question on two grids still answer one question. [`forecast_evaluation_align`](@ref) puts them on one grid, and [`forecast_summary_assert_comparable`](@ref) asks for one grid as well.

# Arguments

  - `fes`: The evaluations to compare, at least one.

# Validation

  - `!isempty(fes)`. Raises an [`IsEmptyError`](@ref).
  - Every evaluation agrees with the first on `target`, `horizon`, `lag`, `step`, `min_count`, `ties`, `ppy`, the number of assets and `umsk`. Raises a [`ConflictingArgumentError`](@ref) that names the field.

# Returns

  - `nothing`.

# Related

  - [`forecast_summary_assert_comparable`](@ref)
  - [`forecast_evaluation_align`](@ref)
  - [`same_configuration`](@ref)
  - [`ForecastEvaluationResult`](@ref)
"""
function forecast_summary_assert_same_question(fes::AbstractVector{<:ForecastEvaluationResult})
    @argcheck(!isempty(fes), IsEmptyError("fes cannot be empty"))
    a = first(fes)
    for k in 2:length(fes)
        b = fes[k]
        @argcheck(same_configuration(a.target, b.target),
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on `target`: $(b.target) against $(a.target)"))
        @argcheck(a.horizon == b.horizon,
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on `horizon`: $(b.horizon) against $(a.horizon)"))
        @argcheck(a.lag == b.lag,
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on `lag`: $(b.lag) against $(a.lag)"))
        @argcheck(a.step == b.step,
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on `step`: $(b.step) against $(a.step)"))
        @argcheck(a.min_count == b.min_count,
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on `min_count`: $(b.min_count) against $(a.min_count)"))
        @argcheck(a.ties === b.ties,
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on `ties`: :$(b.ties) against :$(a.ties)"))
        @argcheck(a.ppy == b.ppy,
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on `ppy`: $(b.ppy) against $(a.ppy)"))
        @argcheck(size(a.alpha, 2) == size(b.alpha, 2),
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on the asset axis: $(size(b.alpha, 2)) against $(size(a.alpha, 2))"))
        @argcheck(a.umsk == b.umsk,
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on `umsk`: the two universes differ $(size(a.umsk) == size(b.umsk) ? "at $(count(a.umsk .!= b.umsk)) cell(s)" : "in shape, $(size(b.umsk)) against $(size(a.umsk))")"))
    end
    return nothing
end
"""
    forecast_summary_assert_comparable(fes::AbstractVector{<:ForecastEvaluationResult})

Refuse a set of evaluations whose rows do not mean the same thing, and name the field that differs.

Two evaluations are comparable when they answer one question, which [`forecast_summary_assert_same_question`](@ref) checks, and when they answer it on one sample. Two rows over different dates compare nothing, so the evaluation `dates` must agree as well. This check refuses a set that answers one question on two grids, and [`forecast_evaluation_align`](@ref) puts such a set on one grid.

# Arguments

  - `fes`: The evaluations to summarise, at least one.

# Validation

  - The rules of [`forecast_summary_assert_same_question`](@ref).
  - Every evaluation agrees with the first on `dates`. Raises a [`ConflictingArgumentError`](@ref) that names the field.

# Returns

  - `nothing`.

# Related

  - [`forecast_evaluation_summary`](@ref)
  - [`forecast_summary_assert_same_question`](@ref)
  - [`forecast_evaluation_align`](@ref)
  - [`ForecastEvaluationResult`](@ref)
"""
function forecast_summary_assert_comparable(fes::AbstractVector{<:ForecastEvaluationResult})
    forecast_summary_assert_same_question(fes)
    a = first(fes)
    for k in 2:length(fes)
        b = fes[k]
        @argcheck(a.dates == b.dates,
                  ConflictingArgumentError("evaluation $(k) differs from evaluation 1 on `dates`: $(length(b.dates)) date(s) against $(length(a.dates))"))
    end
    return nothing
end
"""
    forecast_evaluation_align(fes::AbstractVector{<:ForecastEvaluationResult}) -> Vector{ForecastEvaluationResult}

Put a set of Return Forecast evaluations on the evaluation grid they share.

Two members of the Return Forecast family rarely share a grid. A member that publishes its history is scorable from the first row of the block, and a member that the library refits along the grid scores only after its warm-up. The two grids start at different observations, and [`forecast_evaluation_summary`](@ref) refuses them on `dates`.

This verb changes the dates of each evaluation and nothing else. The dates of every evaluation are a run of stride `step` on the observation axis of the block, so under one `step` the shared grid starts at the latest first date and stops at or before the earliest last date. The grid starts at that latest first date, so a member whose own grid started earlier on another phase moves onto it. The verb keeps `alpha`, `y` and `umsk` as they are, so no statistic of an aligned Result reads a value that the caller did not hand in. The verb keeps a date of the common grid at which a member scores no asset, as [`forecast_evaluation_dates`](@ref) keeps one, and the statistics of that member are `NaN` there.

# Mathematical definition

```math
\\begin{align}
\\underline{t} &= \\max_{k} t^{(k)}_{1}\\,, \\\\
\\overline{t} &= \\min_{k} t^{(k)}_{J_{k}}\\,, \\\\
\\mathcal{D} &= \\left\\{ \\underline{t} + q s : q \\in \\mathbb{Z}_{\\geq 0},\\ \\underline{t} + q s \\leq \\overline{t} \\right\\}\\,.
\\end{align}
```

Where:

  - ``t^{(k)}_{j}``: The ``j``-th evaluation date of evaluation ``k``.
  - ``J_{k}``: Number of evaluation dates of evaluation ``k``.
  - ``\\underline{t}``: Latest first date over the set.
  - ``\\overline{t}``: Earliest last date over the set.
  - ``\\mathcal{D}``: Common evaluation grid, which every aligned evaluation carries.
  - $(math_dict[:s_eval_stride])

# Algorithm

 1. Refuse a set that does not answer one question, with [`forecast_summary_assert_same_question`](@ref).
 2. Take the latest first date `lo` and the earliest last date `hi` over the set, and refuse a set with `lo > hi`.
 3. Build the common grid `dates` from `lo` to `hi` at stride `step`.
 4. Rebuild each [`ForecastEvaluationResult`](@ref) on `dates`, with its own pair, universe and parameters.

# Arguments

  - `fes`: The evaluations to align, at least one, from [`forecast_evaluation`](@ref).

# Validation

  - The rules of [`forecast_summary_assert_same_question`](@ref).
  - The latest first date is no later than the earliest last date. Raises an [`IsEmptyError`](@ref).

# Returns

  - `afes::Vector{ForecastEvaluationResult}`: One evaluation per input, in the order of the inputs, and every one carries the same `dates`.

# Examples

```jldoctest
julia> alpha = [1.0 2.0 4.0 8.0; 2.0 3.0 5.0 40.0; 1.0 5.0 2.0 3.0; 3.0 1.0 2.0 6.0];

julia> y = PortfolioOptimisers.forward_mean_returns(alpha, 1, 1);

julia> late = copy(alpha);
       late[1, :] .= NaN;

julia> fes = [forecast_evaluation(alpha, y), forecast_evaluation(late, y)];

julia> [fe.dates for fe in fes]
2-element Vector{Vector{Int64}}:
 [1, 2, 3]
 [2, 3]

julia> [fe.dates for fe in forecast_evaluation_align(fes)]
2-element Vector{Vector{Int64}}:
 [2, 3]
 [2, 3]
```

# Related

  - [`forecast_evaluation_summary`](@ref)
  - [`forecast_evaluation`](@ref)
  - [`forecast_evaluation_dates`](@ref)
  - [`forecast_summary_assert_same_question`](@ref)
  - [`forecast_summary_assert_comparable`](@ref)
  - [`ForecastEvaluationResult`](@ref)
"""
function forecast_evaluation_align(fes::AbstractVector{<:ForecastEvaluationResult})
    forecast_summary_assert_same_question(fes)
    lo = maximum(first(fe.dates) for fe in fes)
    hi = minimum(last(fe.dates) for fe in fes)
    @argcheck(lo <= hi,
              IsEmptyError("the evaluations share no date: the latest first date is $(lo) and the earliest last date is $(hi)"))
    dates = collect(lo:(first(fes).step):hi)
    return [rebuild_struct(fe, (; dates = dates)) for fe in fes]
end
"""
    forecast_summary_scored(fe::ForecastEvaluationResult, u::MatNum) -> Vector{<:Real}

Return the number of assets an evaluation scored, one entry per evaluation date.

This count is the numerator of [`forecast_coverage`](@ref). A summary reports it beside the share, because the two answer different questions. A coverage of one half over forty assets gives a cross-section large enough to trust a statistic, and the same share over six assets does not. On a point-in-time panel the count moves with the listings while the share stays at `1`.

# Mathematical definition

```math
\\begin{align}
n_{j} &= \\left| \\left\\{ i \\in \\mathcal{U}_{t_{j}} : \\alpha_{t_{j} i} \\text{ and } y_{t_{j} i} \\text{ are finite} \\right\\} \\right|\\,, \\\\
\\mathcal{U}_{t} &= \\left\\{ i : m_{ti} \\text{ and } 0 < u_{ti} < \\infty \\right\\}\\,.
\\end{align}
```

Where:

  - $(math_dict[:n_j_scored])
  - $(math_dict[:U_t_univ])
  - $(math_dict[:alpha_ti_fc])
  - $(math_dict[:y_ti_fwd])
  - $(math_dict[:m_ti_univ])
  - $(math_dict[:u_ti_cs])
  - $(math_dict[:t_j_eval])

# Arguments

  - `fe`: An evaluation, from [`forecast_evaluation`](@ref).
  - `u`: Cross-sectional weight history `observations × assets`, from [`forecast_ic_weights`](@ref).

# Returns

  - `n::Vector{<:Real}`: One entry per evaluation date.

# Related

  - [`forecast_summary_coverage`](@ref)
  - [`forecast_coverage`](@ref)
  - [`forecast_ic_weights`](@ref)
"""
function forecast_summary_scored(fe::ForecastEvaluationResult, u::MatNum)
    alpha::MatNum = fe.alpha
    y::MatNum = fe.y
    umsk::AbstractMatrix{Bool} = fe.umsk
    dates::AbstractVector{<:Integer} = fe.dates
    Tf = promote_type(real(eltype(alpha)), real(eltype(y)), real(eltype(u)))
    n = Vector{Tf}(undef, length(dates))
    for (j, t) in enumerate(dates)
        s = 0
        for i in axes(alpha, 2)
            s += umsk[t, i] &&
                 0 < u[t, i] < Inf &&
                 isfinite(alpha[t, i]) &&
                 isfinite(y[t, i])
        end
        n[j] = Tf(s)
    end
    return n
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the seven coverage figures of one evaluation in a summary.

This type is an implementation detail and is not intended for direct use. [`forecast_summary_coverage`](@ref) makes it, and [`forecast_evaluation_summary`](@ref) reads it through [`forecast_summary_row`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`forecast_summary_coverage`](@ref)
  - [`forecast_summary_row`](@ref)
"""
@concrete struct CoverageFigures
    """
    `mean_coverage`: The mean share of the universe that the evaluation scored, over the dates with a finite coverage.
    """
    mean_coverage
    """
    `min_coverage`: The least share over the same dates.
    """
    min_coverage
    """
    `mean_n_scored`: The mean count of scored assets over the evaluation dates.
    """
    mean_n_scored
    """
    `min_n_scored`: The least count of scored assets over the evaluation dates.
    """
    min_n_scored
    """
    `n_silenced`: The number of silenced dates.
    """
    n_silenced
    """
    `mean_coverage_scored`: The mean share over the scored dates.
    """
    mean_coverage_scored
    """
    `min_coverage_scored`: The least share over the scored dates.
    """
    min_coverage_scored
end
"""
    forecast_summary_coverage(fe::ForecastEvaluationResult,
                              w::Option{<:MatNum}) -> CoverageFigures

Return the seven coverage figures of one evaluation in a summary.

The summary reports the share and the count, each at its mean and at its minimum. The mean states the sample that the evaluation ran on. The minimum states the smallest cross-section that any statistic of the evaluation read, and that figure tells whether a coefficient is a measurement or an accident. A date whose universe is empty has no coverage, so it enters neither share figure, but it enters both count figures with a count of zero.

# A silenced date

The stride defines a fixed schedule of dates, and coverage is the share of the universe scored at each scheduled date. A **silenced** date is a scheduled date whose universe is not empty and at which the evaluation scored no asset, so its coverage is zero, and the mean coverage counts it. A mean over the scored dates alone conditions on success, so it overstates how often the forecast covered the universe. The summary reports that mean beside the count of silenced dates, because a caller who wants it can then see what it leaves out. With ``J_{c}`` dates of finite coverage and ``J_{0}`` silenced dates, the two means satisfy the identity below.

# Mathematical definition

```math
\\begin{align}
\\bar{c} &= \\frac{1}{\\left| \\mathcal{J}_{c} \\right|} \\sum_{j \\in \\mathcal{J}_{c}} c_{j}\\,, \\\\
c_{\\min} &= \\min_{j \\in \\mathcal{J}_{c}} c_{j}\\,, \\\\
\\bar{n} &= \\frac{1}{J} \\sum_{j=1}^{J} n_{j}\\,, \\\\
n_{\\min} &= \\min_{1 \\leq j \\leq J} n_{j}\\,, \\\\
J_{0} &= \\left| \\left\\{ j \\in \\mathcal{J}_{c} : c_{j} = 0 \\right\\} \\right|\\,, \\\\
\\bar{c}_{s} &= \\frac{1}{J_{c} - J_{0}} \\sum_{j \\in \\mathcal{J}_{c},\\, c_{j} > 0} c_{j} = \\bar{c} \\, \\frac{J_{c}}{J_{c} - J_{0}}\\,, \\\\
c_{s, \\min} &= \\min_{j \\in \\mathcal{J}_{c},\\, c_{j} > 0} c_{j}\\,.
\\end{align}
```

Where:

  - ``\\bar{c}``: Mean coverage over the dates that carry a finite coverage.
  - ``c_{\\min}``: Least coverage over the same dates.
  - ``\\bar{n}``: Mean scored count over the evaluation dates.
  - ``n_{\\min}``: Least scored count over the evaluation dates.
  - ``\\mathcal{J}_{c}``: Evaluation dates at which ``c_{j}`` is finite, which are the dates whose universe is not empty.
  - ``J_{c}``: Number of dates in ``\\mathcal{J}_{c}``.
  - ``J_{0}``: Number of silenced dates.
  - ``\\bar{c}_{s}``, ``c_{s, \\min}``: Mean and least coverage over the scored dates, those of ``\\mathcal{J}_{c}`` with a positive coverage.
  - ``J``: Number of evaluation dates.
  - $(math_dict[:c_j_cov])
  - $(math_dict[:n_j_scored])

# Arguments

  - `fe`: An evaluation, from [`forecast_evaluation`](@ref).
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights.

# Returns

  - `cov::CoverageFigures`: The fields `mean_coverage`, `min_coverage`, `mean_n_scored`, `min_n_scored`, `n_silenced`, `mean_coverage_scored` and `min_coverage_scored` of a [`CoverageFigures`](@ref), which are ``\\bar{c}``, ``c_{\\min}``, ``\\bar{n}``, ``n_{\\min}``, ``J_{0}``, ``\\bar{c}_{s}`` and ``c_{s, \\min}``. The four shares are `NaN` when no date has a finite coverage, the two shares over the scored dates are `NaN` when no date scored an asset, and the two counts of scored assets are `NaN` when the evaluation carries no date, while `n_silenced` is then `0`.

# Related

  - [`CoverageFigures`](@ref)
  - [`forecast_evaluation_summary`](@ref)
  - [`forecast_summary_scored`](@ref)
  - [`forecast_coverage`](@ref)
"""
function forecast_summary_coverage(fe::ForecastEvaluationResult, w::Option{<:MatNum})
    u = forecast_ic_weights(fe.alpha, w)
    c = forecast_coverage(fe, w)
    n = forecast_summary_scored(fe, u)
    Tf = eltype(n)
    fc = c[isfinite.(c)]
    sc = fc[fc .> zero(Tf)]
    return CoverageFigures(isempty(fc) ? Tf(NaN) : Tf(sum(fc) / length(fc)),
                           isempty(fc) ? Tf(NaN) : Tf(minimum(fc)),
                           isempty(n) ? Tf(NaN) : sum(n) / length(n),
                           isempty(n) ? Tf(NaN) : minimum(n), length(fc) - length(sc),
                           isempty(sc) ? Tf(NaN) : Tf(sum(sc) / length(sc)),
                           isempty(sc) ? Tf(NaN) : Tf(minimum(sc)))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the five parts that one evaluation contributes to a summary.

This type is an implementation detail and is not intended for direct use. [`forecast_summary_row`](@ref) makes it, and [`forecast_evaluation_summary`](@ref) reads the thirty-nine columns of a [`ForecastSummaryResult`](@ref) from it. The two books have one type, so a record names them where a plain tuple would let a swap pass silently.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`forecast_summary_row`](@ref)
  - [`forecast_evaluation_summary`](@ref)
  - [`CoverageFigures`](@ref)
"""
@concrete struct SummaryRowParts
    """
    `ic`: The [`ForecastInformationCoefficientSummaryResult`](@ref) of the evaluation.
    """
    ic
    """
    `rank`: The [`ForecastPortfolioResult`](@ref) of the rank book.
    """
    rank
    """
    `zscore`: The [`ForecastPortfolioResult`](@ref) of the z-score book.
    """
    zscore
    """
    `calibration`: The [`ForecastCalibrationResult`](@ref) of the evaluation.
    """
    calibration
    """
    `coverage`: The [`CoverageFigures`](@ref) of the evaluation.
    """
    coverage
end
"""
    forecast_summary_row(fe::ForecastEvaluationResult, w::Option{<:MatNum},
                         bins::Integer, mt::AbstractMeanTestEstimator;
                         constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> SummaryRowParts

Return the five parts of one evaluation in a summary.

The row computes no statistic of its own. It holds the [`ForecastInformationCoefficientSummaryResult`](@ref) of [`forecast_ic_summary`](@ref), the two [`ForecastPortfolioResult`](@ref)s of [`forecast_portfolio`](@ref), the [`ForecastCalibrationResult`](@ref) of [`forecast_calibration`](@ref), and the [`CoverageFigures`](@ref) of [`forecast_summary_coverage`](@ref). [`forecast_evaluation_summary`](@ref) reads the thirty-nine columns of the summary from these parts: sixteen information-coefficient figures, five figures of each of the two books, six calibration figures and seven figures of the sample.

Each book reports `ann_return`, `ann_volatility` and `sharpe` from the [`PerformanceSummaryResult`](@ref) it carries, with its hit rate and its mean turnover beside them. None of the three reads the order of the returns. The row leaves out the other figures of that summary, and a caller reads them from `forecast_portfolio(fe; kind = …).summary`. Two of them, `max_drawdown` and `calmar`, read the path, and [`forecast_portfolio`](@ref) summarises the compressed path, which joins the date before a gap to the date after it. When the gaps of two forecasts fall on different dates, their drawdowns are of two different paths.

The threshold is the one that the evaluation carries, and the row takes no keyword for it. [`forecast_portfolio`](@ref) and [`forecast_quantile_spread`](@ref) read `fe.min_count` from the Result, so a keyword that reached only the coefficients gives a row under two thresholds.

# Algorithm

 1. Summarise the coefficients of [`forecast_ic`](@ref) with [`forecast_ic_summary`](@ref), at `mt`, at the lag that [`forecast_ic_lags`](@ref) derives and at the window that [`forecast_ic_window`](@ref) derives, giving `ic`.
 2. Score the rank book and the z-score book with [`forecast_portfolio`](@ref) under `constant`, giving `rk` and `zs`.
 3. Read the calibration at `bins` bins with [`forecast_calibration`](@ref), giving `cb`.
 4. Read the seven coverage figures with [`forecast_summary_coverage`](@ref), giving `cv`.
 5. Collect `ic`, `rk`, `zs`, `cb` and `cv` into a [`SummaryRowParts`](@ref).

# Arguments

  - `fe`: An evaluation, from [`forecast_evaluation`](@ref).
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights.
  - `bins`: Number of quantile bins the calibration curve cuts.
  - `mt`: The Mean Test of the two t-statistics, the two p-values and the two intervals.
  - $(arg_dict[:constant_series])

# Validation

  - The rules of [`forecast_ic`](@ref), [`forecast_portfolio`](@ref), [`forecast_calibration`](@ref) and [`forecast_coverage`](@ref). [`forecast_portfolio`](@ref) refuses a sample in which no date reaches `fe.min_count`, and the row adds no check of its own.

# Returns

  - `row::SummaryRowParts`: The fields `ic`, `rank`, `zscore`, `calibration` and `coverage` of a [`SummaryRowParts`](@ref). Together they hold the thirty-nine columns that [`ForecastSummaryResult`](@ref) documents.

# Related

  - [`SummaryRowParts`](@ref)
  - [`forecast_evaluation_summary`](@ref)
  - [`ForecastSummaryResult`](@ref)
  - [`forecast_ic_summary`](@ref)
  - [`forecast_portfolio`](@ref)
  - [`forecast_calibration`](@ref)
  - [`forecast_summary_coverage`](@ref)
"""
function forecast_summary_row(fe::ForecastEvaluationResult, w::Option{<:MatNum},
                              bins::Integer, mt::AbstractMeanTestEstimator;
                              constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    ic = forecast_ic_summary(forecast_ic(fe, w); lags = forecast_ic_lags(fe),
                             window = forecast_ic_window(fe), mt = mt)
    rk = forecast_portfolio(fe; kind = :rank, constant = constant)
    zs = forecast_portfolio(fe; kind = :zscore, constant = constant)
    cb = forecast_calibration(fe, w; bins = bins)
    cv = forecast_summary_coverage(fe, w)
    return SummaryRowParts(ic, rk, zs, cb, cv)
end
"""
    forecast_summary_spreads(fes::AbstractVector{<:ForecastEvaluationResult},
                             quantiles::Nothing;
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> Tuple
    forecast_summary_spreads(fes::AbstractVector{<:ForecastEvaluationResult},
                             quantiles;
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> Tuple

Return the quantile-spread block of a summary, or five `nothing`s when the caller asks for no quantile.

Every other column of a summary holds one number per forecast. This block holds one number per forecast and per quantile, so it has a second axis. A caller who asks for no quantile computes none, and the method for `nothing` returns the five entries as `nothing`. [`FactorSummaryResult`](@ref) marks its absent columns in the same way.

# Algorithm

 1. Collect the tail fractions into the vector `q`. A single fraction becomes a vector of one.
 2. For each evaluation, cut the spread at every fraction of `q` with [`forecast_quantile_spread`](@ref) under `constant`, giving `s`.
 3. Write the annualised mean, the annualised volatility, their ratio and the hit rate of `s` into the row of the evaluation in `sm`, `sv`, `si` and `sh`.

# Arguments

  - `fes`: The evaluations to summarise.
  - `quantiles`: Tail fractions, each in `(0, 0.5]`, as a collection or as one number, or `nothing`.
  - $(arg_dict[:constant_series])

# Validation

  - The rules of [`forecast_quantile_spread`](@ref).

# Returns

  - `block::Tuple`: `(quantiles, spread_ann_return, spread_ann_volatility, spread_sharpe, spread_hit_rate)`. `quantiles` is a vector, and the four matrices are `forecasts × quantiles`. All five entries are `nothing` when `quantiles` is `nothing`.

# Related

  - [`forecast_evaluation_summary`](@ref)
  - [`ForecastSummaryResult`](@ref)
  - [`forecast_quantile_spread`](@ref)
"""
function forecast_summary_spreads(::AbstractVector{<:ForecastEvaluationResult}, ::Nothing;
                                  constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return nothing, nothing, nothing, nothing, nothing
end
function forecast_summary_spreads(fes::AbstractVector{<:ForecastEvaluationResult},
                                  quantiles;
                                  constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    q = vec(collect(quantiles))
    n = length(fes)
    m = length(q)
    # The type is read off every evaluation, because a listing can stack evaluations of
    # different number types, and the first alone would narrow the others.
    Tf = mapreduce(fe -> promote_type(real(eltype(fe.alpha)), real(eltype(fe.y))),
                   promote_type, fes)
    sm = Matrix{Tf}(undef, n, m)
    sv = Matrix{Tf}(undef, n, m)
    si = Matrix{Tf}(undef, n, m)
    sh = Matrix{Tf}(undef, n, m)
    # The four matrices are filled in a loop rather than built by a two-dimensional
    # comprehension. A comprehension over two ranges is a `Base.Generator` whose iterator
    # type JET cannot pin when the tail fractions arrive untyped, and reading a field of
    # that generator is what its analysis reports.
    for (i, k) in enumerate(eachindex(fes))
        fe::ForecastEvaluationResult = fes[k]
        s = forecast_quantile_spread(fe; quantiles = q, constant = constant)
        am::VecNum = s.ann_mean
        av::VecNum = s.ann_vol
        ai::VecNum = s.ann_ir
        ah::VecNum = s.hit_rate
        for j in 1:m
            sm[i, j] = am[j]
            sv[i, j] = av[j]
            si[i, j] = ai[j]
            sh[i, j] = ah[j]
        end
    end
    return q, sm, sv, si, sh
end
"""
$(DocStringExtensions.TYPEDEF)

The headline statistics of one or more Return Forecast evaluations, one entry per forecast.

`ForecastSummaryResult` is what [`forecast_evaluation_summary`](@ref) returns. It is the top of the evaluation hierarchy. It carries thirty-nine columns that it reads from the verbs below it, on an axis whose entries are the forecasts, so a caller can tabulate it, plot it, test it, or read it without a plotting package.

# One class, and no comparison class beside it

A comparison of two evaluations is the length-2 case of this Result. A comparison only sets the columns of several evaluations side by side, and a columnar Result already does that, so the library has no second class.

The shape follows the type of the input, as for [`PerformanceSummaryResult`](@ref). The method for one evaluation gives scalar fields, and the vector method gives one entry for each evaluation, also for a vector of one. The scalar fields equal entry 1 of the vector method on `[fe]`. Under scalar fields, each spread is a vector over the tail fractions, and `quantiles` does not change.

Breaking: a summary of one evaluation held length-1 vectors before, and it holds scalars now. A caller that read `fs.spearman_mean_ic[1]` reads `fs.spearman_mean_ic`.

# One hit-rate denominator

The five hit rates of this Result count the dates that **scored**, and none counts every evaluation date. `spearman_hit_rate` and `pearson_hit_rate` come from [`exposure_ic_factor_summary`](@ref), and `rank_hit_rate`, `zscore_hit_rate` and the optional `spread_hit_rate` come from [`forecast_hit_rate`](@ref). Both read a date without a figure as a date at which the evaluation measured nothing, so each hit rate uses the same sample as the mean beside it. A date whose cross-section fell under `min_count` has no coefficient. The coverage columns `mean_coverage`, `min_coverage`, `mean_n_scored`, `min_n_scored` and `n_silenced` report how often that happened, and a hit rate that counted such a date as a miss would count the same gap twice.

# The five columns that can be absent

`quantiles`, `spread_ann_return`, `spread_ann_volatility`, `spread_sharpe` and `spread_hit_rate` have a second axis, the tail fraction, that no other column has. The summary computes them only when a caller asks for a quantile, and they are `nothing` otherwise. A consumer reads their absence by dispatch.

# What a caller reads one call down

Three parts of an evaluation are not columns here.

  - The other figures of the performance summary of each book. `forecast_portfolio(fe; kind = …).summary` carries them, and two of them, `max_drawdown` and `calmar`, read the compressed path of the book.
  - The holding-period and decay tables, whose axis is the forward window. [`forecast_holding_period`](@ref) and [`forecast_decay`](@ref) return them.
  - The factor correlations, whose axis is the factor. [`forecast_factor_correlation`](@ref) returns them, and [`exposure_ic_summary`](@ref) summarises them per factor.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastSummaryResult(names::Union{AbstractString, VecStr},
                          spearman_mean_ic::Num_VecNum, spearman_std_ic::Num_VecNum,
                          spearman_ic_ir::Num_VecNum, spearman_t_stat::Num_VecNum,
                          spearman_p_value::Num_VecNum, spearman_mean_ci_lower::Num_VecNum,
                          spearman_mean_ci_upper::Num_VecNum,
                          spearman_hit_rate::Num_VecNum, pearson_mean_ic::Num_VecNum,
                          pearson_std_ic::Num_VecNum, pearson_ic_ir::Num_VecNum,
                          pearson_t_stat::Num_VecNum, pearson_p_value::Num_VecNum,
                          pearson_mean_ci_lower::Num_VecNum,
                          pearson_mean_ci_upper::Num_VecNum, pearson_hit_rate::Num_VecNum,
                          rank_ann_return::Num_VecNum, rank_ann_volatility::Num_VecNum,
                          rank_sharpe::Num_VecNum, rank_hit_rate::Num_VecNum,
                          rank_mean_turnover::Num_VecNum, zscore_ann_return::Num_VecNum,
                          zscore_ann_volatility::Num_VecNum, zscore_sharpe::Num_VecNum,
                          zscore_hit_rate::Num_VecNum, zscore_mean_turnover::Num_VecNum,
                          calibration_slope::Num_VecNum, mean_alpha::Num_VecNum,
                          std_alpha::Num_VecNum, mean_y::Num_VecNum, std_y::Num_VecNum,
                          n_bins::Num_VecNum, mean_coverage::Num_VecNum,
                          min_coverage::Num_VecNum, mean_n_scored::Num_VecNum,
                          min_n_scored::Num_VecNum, n_silenced::Num_VecNum,
                          mean_coverage_scored::Num_VecNum,
                          min_coverage_scored::Num_VecNum, quantiles::Option{<:VecNum},
                          spread_ann_return::Option{<:ArrNum},
                          spread_ann_volatility::Option{<:ArrNum},
                          spread_sharpe::Option{<:ArrNum},
                          spread_hit_rate::Option{<:ArrNum}, ppy::Num_VecNum)
    ForecastSummaryResult(; names::Union{AbstractString, VecStr},
                            spearman_mean_ic::Num_VecNum, spearman_std_ic::Num_VecNum,
                            spearman_ic_ir::Num_VecNum, spearman_t_stat::Num_VecNum,
                            spearman_p_value::Num_VecNum,
                            spearman_mean_ci_lower::Num_VecNum,
                            spearman_mean_ci_upper::Num_VecNum,
                            spearman_hit_rate::Num_VecNum, pearson_mean_ic::Num_VecNum,
                            pearson_std_ic::Num_VecNum, pearson_ic_ir::Num_VecNum,
                            pearson_t_stat::Num_VecNum, pearson_p_value::Num_VecNum,
                            pearson_mean_ci_lower::Num_VecNum,
                            pearson_mean_ci_upper::Num_VecNum,
                            pearson_hit_rate::Num_VecNum, rank_ann_return::Num_VecNum,
                            rank_ann_volatility::Num_VecNum, rank_sharpe::Num_VecNum,
                            rank_hit_rate::Num_VecNum, rank_mean_turnover::Num_VecNum,
                            zscore_ann_return::Num_VecNum,
                            zscore_ann_volatility::Num_VecNum, zscore_sharpe::Num_VecNum,
                            zscore_hit_rate::Num_VecNum, zscore_mean_turnover::Num_VecNum,
                            calibration_slope::Num_VecNum, mean_alpha::Num_VecNum,
                            std_alpha::Num_VecNum, mean_y::Num_VecNum, std_y::Num_VecNum,
                            n_bins::Num_VecNum, mean_coverage::Num_VecNum,
                            min_coverage::Num_VecNum, mean_n_scored::Num_VecNum,
                            min_n_scored::Num_VecNum, n_silenced::Num_VecNum,
                            mean_coverage_scored::Num_VecNum,
                            min_coverage_scored::Num_VecNum,
                            quantiles::Option{<:VecNum} = nothing,
                            spread_ann_return::Option{<:ArrNum} = nothing,
                            spread_ann_volatility::Option{<:ArrNum} = nothing,
                            spread_sharpe::Option{<:ArrNum} = nothing,
                            spread_hit_rate::Option{<:ArrNum} = nothing, ppy::Num_VecNum)

Arguments correspond to the struct's fields, in the order they are declared. Each column of the forecast axis is a `Num_VecNum`. The type is a Result, so [`forecast_evaluation_summary`](@ref) builds it and a caller reads it. The positional constructor checks the values with [`assert_forecast_summary_columns`](@ref). The keyword constructor takes each field by name, with no default but `nothing` for the five spread fields, and calls it.

## Validation

  - The rules of [`assert_forecast_summary_columns`](@ref): one entry per forecast in each column, the five spread fields all present or all absent, the shares and the p-values `NaN` or in ``[0, 1]``, no negative deviation or count, and ordered intervals. A breach raises a `DimensionMismatch`, an `ArgumentError` or a `DomainError`.

# Related

  - [`forecast_evaluation_summary`](@ref)
  - [`ForecastEvaluationResult`](@ref)
  - [`forecast_evaluation`](@ref)
  - [`FactorSummaryResult`](@ref)
"""
@concrete struct ForecastSummaryResult <: AbstractResult
    """
    Name of each forecast, one entry per forecast.
    """
    names
    """
    Mean Spearman information coefficient over the evaluation dates, one entry per forecast.
    """
    spearman_mean_ic
    """
    Standard deviation of the Spearman information coefficient, one entry per forecast.
    """
    spearman_std_ic
    """
    Ratio of the mean Spearman information coefficient to its standard deviation, one entry per forecast.
    """
    spearman_ic_ir
    """
    Date-level t-statistic of the mean Spearman information coefficient, one entry per forecast. The Mean Test of the summary defines it. Under the default [`WildBootstrapMeanTest`](@ref) it is not on the scale of the normal law, so read `spearman_p_value`.
    """
    spearman_t_stat
    """
    Two-sided p-value of the null hypothesis that the mean Spearman information coefficient is zero, one entry per forecast.
    """
    spearman_p_value
    """
    Lower bound of the confidence interval of the mean Spearman information coefficient at the level of the Mean Test, one entry per forecast.
    """
    spearman_mean_ci_lower
    """
    Upper bound of the confidence interval of the mean Spearman information coefficient at the level of the Mean Test, one entry per forecast.
    """
    spearman_mean_ci_upper
    """
    Share of the **scored** dates at which the Spearman information coefficient is positive, one entry per forecast.
    """
    spearman_hit_rate
    """
    Mean weighted Pearson information coefficient over the evaluation dates, one entry per forecast.
    """
    pearson_mean_ic
    """
    Standard deviation of the weighted Pearson information coefficient, one entry per forecast.
    """
    pearson_std_ic
    """
    Ratio of the mean weighted Pearson information coefficient to its standard deviation, one entry per forecast.
    """
    pearson_ic_ir
    """
    Date-level t-statistic of the mean weighted Pearson information coefficient, one entry per forecast. The Mean Test of the summary defines it. Under the default [`WildBootstrapMeanTest`](@ref) it is not on the scale of the normal law, so read `pearson_p_value`.
    """
    pearson_t_stat
    """
    Two-sided p-value of the null hypothesis that the mean weighted Pearson information coefficient is zero, one entry per forecast.
    """
    pearson_p_value
    """
    Lower bound of the confidence interval of the mean weighted Pearson information coefficient at the level of the Mean Test, one entry per forecast.
    """
    pearson_mean_ci_lower
    """
    Upper bound of the confidence interval of the mean weighted Pearson information coefficient at the level of the Mean Test, one entry per forecast.
    """
    pearson_mean_ci_upper
    """
    Share of the **scored** dates at which the weighted Pearson information coefficient is positive, one entry per forecast.
    """
    pearson_hit_rate
    """
    Annualised mean return of the rank-weighted book, one entry per forecast.
    """
    rank_ann_return
    """
    Annualised volatility of the rank-weighted book, one entry per forecast.
    """
    rank_ann_volatility
    """
    Ratio of the annualised mean return of the rank-weighted book to its annualised volatility, one entry per forecast.
    """
    rank_sharpe
    """
    Share of the **scored** dates at which the rank-weighted book returned a profit, one entry per forecast.
    """
    rank_hit_rate
    """
    Mean turnover of the rank-weighted book over the dates it traded, one entry per forecast.
    """
    rank_mean_turnover
    """
    Annualised mean return of the z-score-weighted book, one entry per forecast.
    """
    zscore_ann_return
    """
    Annualised volatility of the z-score-weighted book, one entry per forecast.
    """
    zscore_ann_volatility
    """
    Ratio of the annualised mean return of the z-score-weighted book to its annualised volatility, one entry per forecast.
    """
    zscore_sharpe
    """
    Share of the **scored** dates at which the z-score-weighted book returned a profit, one entry per forecast.
    """
    zscore_hit_rate
    """
    Mean turnover of the z-score-weighted book over the dates it traded, one entry per forecast.
    """
    zscore_mean_turnover
    """
    Scale multiplier that maps the forecast onto the realised target, pooled over every scorable pair, one entry per forecast.
    """
    calibration_slope
    """
    Mean of the pooled forecasts the calibration reads, one entry per forecast.
    """
    mean_alpha
    """
    Standard deviation of the pooled forecasts the calibration reads, one entry per forecast.
    """
    std_alpha
    """
    Mean of the pooled targets the calibration reads, one entry per forecast.
    """
    mean_y
    """
    Standard deviation of the pooled targets the calibration reads, one entry per forecast.
    """
    std_y
    """
    Number of non-empty bins the calibration curve was cut into, one entry per forecast.
    """
    n_bins
    """
    Mean share of the universe the evaluation scored, over the dates whose universe is not empty, one entry per forecast. The universe is the estimation mask the evaluation carries in `umsk`, so a late lister lowers the count and not the share.
    """
    mean_coverage
    """
    Least share of the universe the evaluation scored at any date whose universe is not empty, one entry per forecast.
    """
    min_coverage
    """
    Mean number of assets the evaluation scored per evaluation date, one entry per forecast.
    """
    mean_n_scored
    """
    Least number of assets the evaluation scored at any of its dates, one entry per forecast.
    """
    min_n_scored
    """
    Number of silenced dates, the evaluation dates whose universe is not empty and at which the evaluation scored no asset, one entry per forecast. `mean_coverage` counts each of them with a coverage of zero.
    """
    n_silenced
    """
    Mean share of the universe the evaluation scored, over the dates at which it scored at least one asset, one entry per forecast. It conditions on success, so it is at least `mean_coverage`, and it is `mean_coverage` times the count of dates with a finite coverage, divided by that count less `n_silenced`.
    """
    mean_coverage_scored
    """
    Least share of the universe the evaluation scored at any date at which it scored at least one asset, one entry per forecast.
    """
    min_coverage_scored
    """
    Tail fractions the quantile spreads were cut at, or `nothing` when the caller asked for none.
    """
    quantiles
    """
    Annualised mean of the top-minus-bottom spread, `forecasts × quantiles`, or `nothing` when the caller asked for no quantile.
    """
    spread_ann_return
    """
    Annualised volatility of the top-minus-bottom spread, `forecasts × quantiles`, or `nothing` when the caller asked for no quantile.
    """
    spread_ann_volatility
    """
    Ratio of the annualised mean of the top-minus-bottom spread to its annualised volatility, `forecasts × quantiles`, or `nothing` when the caller asked for no quantile.
    """
    spread_sharpe
    """
    Share of the **scored** dates at which the top-minus-bottom spread is positive, `forecasts × quantiles`, or `nothing` when the caller asked for no quantile.
    """
    spread_hit_rate
    """
    $(field_dict[:ps_ppy]) In a comparison it is the `ppy` that every evaluation of the summary carries. In a listing under `paired = false` it holds one entry per forecast.
    """
    ppy
    function ForecastSummaryResult(names::Union{AbstractString, VecStr},
                                   spearman_mean_ic::Num_VecNum,
                                   spearman_std_ic::Num_VecNum, spearman_ic_ir::Num_VecNum,
                                   spearman_t_stat::Num_VecNum,
                                   spearman_p_value::Num_VecNum,
                                   spearman_mean_ci_lower::Num_VecNum,
                                   spearman_mean_ci_upper::Num_VecNum,
                                   spearman_hit_rate::Num_VecNum,
                                   pearson_mean_ic::Num_VecNum, pearson_std_ic::Num_VecNum,
                                   pearson_ic_ir::Num_VecNum, pearson_t_stat::Num_VecNum,
                                   pearson_p_value::Num_VecNum,
                                   pearson_mean_ci_lower::Num_VecNum,
                                   pearson_mean_ci_upper::Num_VecNum,
                                   pearson_hit_rate::Num_VecNum,
                                   rank_ann_return::Num_VecNum,
                                   rank_ann_volatility::Num_VecNum, rank_sharpe::Num_VecNum,
                                   rank_hit_rate::Num_VecNum,
                                   rank_mean_turnover::Num_VecNum,
                                   zscore_ann_return::Num_VecNum,
                                   zscore_ann_volatility::Num_VecNum,
                                   zscore_sharpe::Num_VecNum, zscore_hit_rate::Num_VecNum,
                                   zscore_mean_turnover::Num_VecNum,
                                   calibration_slope::Num_VecNum, mean_alpha::Num_VecNum,
                                   std_alpha::Num_VecNum, mean_y::Num_VecNum,
                                   std_y::Num_VecNum, n_bins::Num_VecNum,
                                   mean_coverage::Num_VecNum, min_coverage::Num_VecNum,
                                   mean_n_scored::Num_VecNum, min_n_scored::Num_VecNum,
                                   n_silenced::Num_VecNum, mean_coverage_scored::Num_VecNum,
                                   min_coverage_scored::Num_VecNum,
                                   quantiles::Option{<:VecNum},
                                   spread_ann_return::Option{<:ArrNum},
                                   spread_ann_volatility::Option{<:ArrNum},
                                   spread_sharpe::Option{<:ArrNum},
                                   spread_hit_rate::Option{<:ArrNum}, ppy::Num_VecNum)
        fs = new{typeof(names), typeof(spearman_mean_ic), typeof(spearman_std_ic),
                 typeof(spearman_ic_ir), typeof(spearman_t_stat), typeof(spearman_p_value),
                 typeof(spearman_mean_ci_lower), typeof(spearman_mean_ci_upper),
                 typeof(spearman_hit_rate), typeof(pearson_mean_ic), typeof(pearson_std_ic),
                 typeof(pearson_ic_ir), typeof(pearson_t_stat), typeof(pearson_p_value),
                 typeof(pearson_mean_ci_lower), typeof(pearson_mean_ci_upper),
                 typeof(pearson_hit_rate), typeof(rank_ann_return),
                 typeof(rank_ann_volatility), typeof(rank_sharpe), typeof(rank_hit_rate),
                 typeof(rank_mean_turnover), typeof(zscore_ann_return),
                 typeof(zscore_ann_volatility), typeof(zscore_sharpe),
                 typeof(zscore_hit_rate), typeof(zscore_mean_turnover),
                 typeof(calibration_slope), typeof(mean_alpha), typeof(std_alpha),
                 typeof(mean_y), typeof(std_y), typeof(n_bins), typeof(mean_coverage),
                 typeof(min_coverage), typeof(mean_n_scored), typeof(min_n_scored),
                 typeof(n_silenced), typeof(mean_coverage_scored),
                 typeof(min_coverage_scored), typeof(quantiles), typeof(spread_ann_return),
                 typeof(spread_ann_volatility), typeof(spread_sharpe),
                 typeof(spread_hit_rate), typeof(ppy)}(names, spearman_mean_ic,
                                                       spearman_std_ic, spearman_ic_ir,
                                                       spearman_t_stat, spearman_p_value,
                                                       spearman_mean_ci_lower,
                                                       spearman_mean_ci_upper,
                                                       spearman_hit_rate, pearson_mean_ic,
                                                       pearson_std_ic, pearson_ic_ir,
                                                       pearson_t_stat, pearson_p_value,
                                                       pearson_mean_ci_lower,
                                                       pearson_mean_ci_upper,
                                                       pearson_hit_rate, rank_ann_return,
                                                       rank_ann_volatility, rank_sharpe,
                                                       rank_hit_rate, rank_mean_turnover,
                                                       zscore_ann_return,
                                                       zscore_ann_volatility, zscore_sharpe,
                                                       zscore_hit_rate,
                                                       zscore_mean_turnover,
                                                       calibration_slope, mean_alpha,
                                                       std_alpha, mean_y, std_y, n_bins,
                                                       mean_coverage, min_coverage,
                                                       mean_n_scored, min_n_scored,
                                                       n_silenced, mean_coverage_scored,
                                                       min_coverage_scored, quantiles,
                                                       spread_ann_return,
                                                       spread_ann_volatility, spread_sharpe,
                                                       spread_hit_rate, ppy)
        assert_forecast_summary_columns(fs)
        return fs
    end
end
function ForecastSummaryResult(; names::Union{AbstractString, VecStr},
                               spearman_mean_ic::Num_VecNum, spearman_std_ic::Num_VecNum,
                               spearman_ic_ir::Num_VecNum, spearman_t_stat::Num_VecNum,
                               spearman_p_value::Num_VecNum,
                               spearman_mean_ci_lower::Num_VecNum,
                               spearman_mean_ci_upper::Num_VecNum,
                               spearman_hit_rate::Num_VecNum, pearson_mean_ic::Num_VecNum,
                               pearson_std_ic::Num_VecNum, pearson_ic_ir::Num_VecNum,
                               pearson_t_stat::Num_VecNum, pearson_p_value::Num_VecNum,
                               pearson_mean_ci_lower::Num_VecNum,
                               pearson_mean_ci_upper::Num_VecNum,
                               pearson_hit_rate::Num_VecNum, rank_ann_return::Num_VecNum,
                               rank_ann_volatility::Num_VecNum, rank_sharpe::Num_VecNum,
                               rank_hit_rate::Num_VecNum, rank_mean_turnover::Num_VecNum,
                               zscore_ann_return::Num_VecNum,
                               zscore_ann_volatility::Num_VecNum, zscore_sharpe::Num_VecNum,
                               zscore_hit_rate::Num_VecNum,
                               zscore_mean_turnover::Num_VecNum,
                               calibration_slope::Num_VecNum, mean_alpha::Num_VecNum,
                               std_alpha::Num_VecNum, mean_y::Num_VecNum, std_y::Num_VecNum,
                               n_bins::Num_VecNum, mean_coverage::Num_VecNum,
                               min_coverage::Num_VecNum, mean_n_scored::Num_VecNum,
                               min_n_scored::Num_VecNum, n_silenced::Num_VecNum,
                               mean_coverage_scored::Num_VecNum,
                               min_coverage_scored::Num_VecNum,
                               quantiles::Option{<:VecNum} = nothing,
                               spread_ann_return::Option{<:ArrNum} = nothing,
                               spread_ann_volatility::Option{<:ArrNum} = nothing,
                               spread_sharpe::Option{<:ArrNum} = nothing,
                               spread_hit_rate::Option{<:ArrNum} = nothing,
                               ppy::Num_VecNum)::ForecastSummaryResult
    return ForecastSummaryResult(names, spearman_mean_ic, spearman_std_ic, spearman_ic_ir,
                                 spearman_t_stat, spearman_p_value, spearman_mean_ci_lower,
                                 spearman_mean_ci_upper, spearman_hit_rate, pearson_mean_ic,
                                 pearson_std_ic, pearson_ic_ir, pearson_t_stat,
                                 pearson_p_value, pearson_mean_ci_lower,
                                 pearson_mean_ci_upper, pearson_hit_rate, rank_ann_return,
                                 rank_ann_volatility, rank_sharpe, rank_hit_rate,
                                 rank_mean_turnover, zscore_ann_return,
                                 zscore_ann_volatility, zscore_sharpe, zscore_hit_rate,
                                 zscore_mean_turnover, calibration_slope, mean_alpha,
                                 std_alpha, mean_y, std_y, n_bins, mean_coverage,
                                 min_coverage, mean_n_scored, min_n_scored, n_silenced,
                                 mean_coverage_scored, min_coverage_scored, quantiles,
                                 spread_ann_return, spread_ann_volatility, spread_sharpe,
                                 spread_hit_rate, ppy)
end
"""
    assert_forecast_summary_columns(fs::ForecastSummaryResult)

Check the columns of a [`ForecastSummaryResult`](@ref) that its constructor built.

The constructor builds the Result first and checks it here, so the check reads each column by its name and not by its position among forty-six arguments. A summary of one forecast holds a string in `names` and a number in each column, and a summary of many holds one entry per forecast in each.

# Arguments

  - `fs`: The summary to check.

# Validation

  - Each column of the forecast axis holds one entry per forecast, as many as `names`. `ppy` holds one value, or one entry per forecast. Raises a `DimensionMismatch`.
  - `quantiles` and the four spreads are all `nothing`, or none is. A spread is `forecasts × quantiles`, or a vector over the quantiles in a summary of one forecast. Raises an `ArgumentError` or a `DimensionMismatch`.
  - The two p-values, the five hit rates and the four coverage shares are `NaN` or in ``[0, 1]``. Raises a `DomainError`.
  - No deviation, volatility, turnover or count is negative, and no lower bound of an interval is above its upper bound. A `NaN` passes. Every `ppy` is positive. Raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`ForecastSummaryResult`](@ref)
  - [`forecast_summary_spreads`](@ref)
"""
function assert_forecast_summary_columns(fs::ForecastSummaryResult)::Nothing
    one_entry = isa(fs.names, AbstractString)
    n = one_entry ? 1 : length(fs.names)
    free = (:names, :quantiles, :spread_ann_return, :spread_ann_volatility, :spread_sharpe,
            :spread_hit_rate, :ppy)
    @argcheck(all(f -> f in free || length(getfield(fs, f)) == n,
                  fieldnames(ForecastSummaryResult)) &&
              (isa(fs.ppy, Number) || length(fs.ppy) == n),
              DimensionMismatch("every column of the forecast axis must hold one entry per forecast, $n entries like names"))
    @argcheck(all(>(0), fs.ppy), DomainError(fs.ppy, "ppy must be positive"))
    spreads = (fs.spread_ann_return, fs.spread_ann_volatility, fs.spread_sharpe,
               fs.spread_hit_rate)
    @argcheck(all(s -> isnothing(s) == isnothing(fs.quantiles), spreads),
              ArgumentError("quantiles and the four spreads must all be nothing, or none of them"))
    if !isnothing(fs.quantiles)
        shape = one_entry ? (length(fs.quantiles),) : (n, length(fs.quantiles))
        @argcheck(all(s -> size(s) == shape, spreads),
                  DimensionMismatch("each spread must have the size $shape, forecasts × quantiles"))
    end
    for (k, v) in
        ((:spearman_p_value, fs.spearman_p_value), (:pearson_p_value, fs.pearson_p_value),
         (:spearman_hit_rate, fs.spearman_hit_rate),
         (:pearson_hit_rate, fs.pearson_hit_rate), (:rank_hit_rate, fs.rank_hit_rate),
         (:zscore_hit_rate, fs.zscore_hit_rate), (:spread_hit_rate, fs.spread_hit_rate),
         (:mean_coverage, fs.mean_coverage), (:min_coverage, fs.min_coverage),
         (:mean_coverage_scored, fs.mean_coverage_scored),
         (:min_coverage_scored, fs.min_coverage_scored))
        assert_nan_or_closed_unit_interval(v, k)
    end
    for (k, v) in
        ((:spearman_std_ic, fs.spearman_std_ic), (:pearson_std_ic, fs.pearson_std_ic),
         (:rank_ann_volatility, fs.rank_ann_volatility),
         (:zscore_ann_volatility, fs.zscore_ann_volatility),
         (:spread_ann_volatility, fs.spread_ann_volatility),
         (:rank_mean_turnover, fs.rank_mean_turnover),
         (:zscore_mean_turnover, fs.zscore_mean_turnover), (:std_alpha, fs.std_alpha),
         (:std_y, fs.std_y), (:n_bins, fs.n_bins), (:mean_n_scored, fs.mean_n_scored),
         (:min_n_scored, fs.min_n_scored), (:n_silenced, fs.n_silenced))
        assert_nan_or_nonneg(v, k)
    end
    assert_ordered_bounds(fs.spearman_mean_ci_lower, fs.spearman_mean_ci_upper,
                          :spearman_mean_ci_lower, :spearman_mean_ci_upper)
    assert_ordered_bounds(fs.pearson_mean_ci_lower, fs.pearson_mean_ci_upper,
                          :pearson_mean_ci_lower, :pearson_mean_ci_upper)
    return nothing
end
"""
    forecast_evaluation_summary(fes::AbstractVector{<:ForecastEvaluationResult},
                                w::Option{<:MatNum} = nothing; align::Bool = false,
                                paired::Bool = true, names = nothing, bins::Integer = 10,
                                quantiles = nothing,
                                mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                                constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> ForecastSummaryResult
    forecast_evaluation_summary(fes::AbstractVector{<:ForecastEvaluationResult},
                                csfm::CrossSectionalFactorModel;
                                weighting::Option{<:AbstractOrthogonalityMetric} = nothing,
                                kwargs...) -> ForecastSummaryResult
    forecast_evaluation_summary(fe::ForecastEvaluationResult,
                                w::Option{<:MatNum} = nothing;
                                kwargs...) -> ForecastSummaryResult
    forecast_evaluation_summary(fe::ForecastEvaluationResult,
                                csfm::CrossSectionalFactorModel;
                                kwargs...) -> ForecastSummaryResult

Summarise one or more Return Forecast evaluations as a [`ForecastSummaryResult`](@ref).

This verb is the top of the evaluation hierarchy, and it is also the comparison. It calls one verb per block, computes no statistic of its own, and collects each block onto the forecast axis, as [`factor_model_summary`](@ref) does. The method for one evaluation gives the same type and the same columns as a comparison of four, with a scalar in each column, as entry 1 of the vector method on `[fe]`. The method for a vector gives one entry for each evaluation, also for a vector of one. Breaking: the method for one evaluation gave length-1 vectors before.

The vector method **refuses evaluations that are not comparable**, and names the field that differs, because a table invites a comparison that its rows must support. Two members that answer one question on two grids are the ordinary case, because a refit member warms up and a member that publishes its history does not. The verb refuses them on `dates` unless `align = true`, which first puts them on their shared grid through [`forecast_evaluation_align`](@ref).

# A listing is not a comparison

A comparison of skill is paired. It needs one estimand (the target, the horizon and the lag), one sample (the dates and the universe) and one unit (`ppy`), as the tests of forecast comparison define it on a common sample. So the refusal is the correct guard for a comparison. `paired = false` gives a different product: a listing, which stacks the summary of each evaluation on its own, as the method for one evaluation gives it, and runs no check. Its rows are independent summaries, and a difference between two rows of a listing is not a difference in skill. `align = true` re-dates the evaluations onto one grid, so it does not give the listing, and the two keywords conflict.

A weighting reaches the summary in one of two forms, as it reaches every other block-aware statistic of the evaluation. The caller passes a bare weight history in the second position, or the cross-sectional factor model, whose [`AbstractOrthogonalityMetric`](@ref) resolves one. The Result carries no block, so the verb cannot read the metric from it.

# Algorithm

 1. Under `align = true`, put the evaluations on the grid they share with [`forecast_evaluation_align`](@ref).
 2. Under `paired = true`, refuse a set of evaluations that are not comparable, with [`forecast_summary_assert_comparable`](@ref).
 3. Resolve the names axis with [`forecast_summary_names`](@ref).
 4. Read the parts of each evaluation with [`forecast_summary_row`](@ref).
 5. Read the quantile-spread block with [`forecast_summary_spreads`](@ref), which returns `nothing` when the caller asks for no quantile.
 6. Read the thirty-nine core columns from the parts of the rows, and build a [`ForecastSummaryResult`](@ref), with the `ppy` that the evaluations agree on, or the `ppy` of each evaluation under `paired = false`.

# Arguments

  - `fes`: The evaluations to summarise, at least one, from [`forecast_evaluation`](@ref).
  - `fe`: One evaluation. The verb summarises it with scalar fields, through [`forecast_summary_entry`](@ref).
  - `w`: Cross-sectional weight history `observations × assets`, on the axis of the forecasts, or `nothing` for equal weights.
  - `csfm`: A cross-sectional factor model block, whose weight history `weighting` names.
  - `align`: Whether to put the evaluations on the grid they share before the summary reads them. Under `false` the verb refuses a set whose `dates` differ.
  - `paired`: Whether the summary is a comparison, which refuses evaluations that are not comparable. Under `false` it is a listing of the summary of each evaluation, with no check. A listing reads `w` for every evaluation, so `w` must fit the asset axis of each.
  - `names`: One name per evaluation, or `nothing` to number them.
  - `bins`: Number of quantile bins the calibration curve cuts.
  - `quantiles`: Tail fractions the quantile spreads are cut at, each in `(0, 0.5]`, as a collection or as one number, or `nothing` for none.
  - `mt`: The Mean Test of the t-statistics, the p-values and the intervals. Each evaluation resolves its generator, so a seeded test draws the same multipliers for every evaluation.
  - $(arg_dict[:constant_series])
  - `weighting`: The [`AbstractOrthogonalityMetric`](@ref) whose weight history the weighted statistics read.

# Validation

  - `!isempty(fes)`. Raises an [`IsEmptyError`](@ref).
  - `paired = false` and `align = true` are not given together. Raises a [`ConflictingArgumentError`](@ref).
  - The rules of [`forecast_evaluation_align`](@ref) under `align = true`.
  - The rules of [`forecast_summary_assert_comparable`](@ref) under `paired = true`.
  - The rules of [`forecast_summary_names`](@ref), [`forecast_summary_row`](@ref) and [`forecast_summary_spreads`](@ref).

# Returns

  - `fs::ForecastSummaryResult`: The computed summary, with scalar fields for one evaluation, and one entry per forecast for a vector.

# Related

  - [`ForecastSummaryResult`](@ref)
  - [`forecast_evaluation`](@ref)
  - [`forecast_evaluation_align`](@ref)
  - [`forecast_summary_row`](@ref)
  - [`forecast_summary_spreads`](@ref)
  - [`forecast_summary_assert_comparable`](@ref)
  - [`factor_model_summary`](@ref)
"""
function forecast_evaluation_summary(fes::AbstractVector{<:ForecastEvaluationResult},
                                     w::Option{<:MatNum} = nothing; align::Bool = false,
                                     paired::Bool = true, names = nothing,
                                     bins::Integer = 10, quantiles = nothing,
                                     mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                                     constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::ForecastSummaryResult
    @argcheck(!isempty(fes), IsEmptyError("fes cannot be empty"))
    @argcheck(paired || !align,
              ConflictingArgumentError("`paired = false` lists the summary of each evaluation on its own grid, and `align = true` puts the evaluations on one grid, so the two cannot be given together"))
    afes = align ? forecast_evaluation_align(fes) : fes
    if paired
        forecast_summary_assert_comparable(afes)
    end
    nm = forecast_summary_names(names, length(afes))
    # The element is asserted rather than taken from the iterator: `afes` is an
    # `AbstractVector` of an abstract element type, so without the assertion every read
    # inside the row is analysed against an unknown type.
    rows = [forecast_summary_row(afes[i]::ForecastEvaluationResult, w, bins, mt;
                                 constant = constant) for i in eachindex(afes)]
    q, sm, sv, si, sh = forecast_summary_spreads(afes, quantiles; constant = constant)
    return ForecastSummaryResult(nm, [r.ic.spearman.mean_ic for r in rows],
                                 [r.ic.spearman.std_ic for r in rows],
                                 [r.ic.spearman.ic_ir for r in rows],
                                 [r.ic.spearman.t_stat for r in rows],
                                 [r.ic.spearman.p_value for r in rows],
                                 [r.ic.spearman.mean_ci_lower for r in rows],
                                 [r.ic.spearman.mean_ci_upper for r in rows],
                                 [r.ic.spearman.hit_rate for r in rows],
                                 [r.ic.pearson.mean_ic for r in rows],
                                 [r.ic.pearson.std_ic for r in rows],
                                 [r.ic.pearson.ic_ir for r in rows],
                                 [r.ic.pearson.t_stat for r in rows],
                                 [r.ic.pearson.p_value for r in rows],
                                 [r.ic.pearson.mean_ci_lower for r in rows],
                                 [r.ic.pearson.mean_ci_upper for r in rows],
                                 [r.ic.pearson.hit_rate for r in rows],
                                 [r.rank.summary.ann_return for r in rows],
                                 [r.rank.summary.ann_volatility for r in rows],
                                 [r.rank.summary.sharpe for r in rows],
                                 [r.rank.hit_rate for r in rows],
                                 [r.rank.mean_turnover for r in rows],
                                 [r.zscore.summary.ann_return for r in rows],
                                 [r.zscore.summary.ann_volatility for r in rows],
                                 [r.zscore.summary.sharpe for r in rows],
                                 [r.zscore.hit_rate for r in rows],
                                 [r.zscore.mean_turnover for r in rows],
                                 [r.calibration.slope for r in rows],
                                 [r.calibration.mean_alpha for r in rows],
                                 [r.calibration.std_alpha for r in rows],
                                 [r.calibration.mean_y for r in rows],
                                 [r.calibration.std_y for r in rows],
                                 [r.calibration.n_bins for r in rows],
                                 [r.coverage.mean_coverage for r in rows],
                                 [r.coverage.min_coverage for r in rows],
                                 [r.coverage.mean_n_scored for r in rows],
                                 [r.coverage.min_n_scored for r in rows],
                                 [r.coverage.n_silenced for r in rows],
                                 [r.coverage.mean_coverage_scored for r in rows],
                                 [r.coverage.min_coverage_scored for r in rows], q, sm, sv,
                                 si, sh, paired ? first(afes).ppy : [fe.ppy for fe in afes])
end
function forecast_evaluation_summary(fes::AbstractVector{<:ForecastEvaluationResult},
                                     csfm::CrossSectionalFactorModel;
                                     weighting::Option{<:AbstractOrthogonalityMetric} = nothing,
                                     kwargs...)::ForecastSummaryResult
    return forecast_evaluation_summary(fes, cs_diagnostic_weights(weighting, csfm);
                                       kwargs...)
end
function forecast_evaluation_summary(fe::ForecastEvaluationResult,
                                     w::Option{<:MatNum} = nothing;
                                     kwargs...)::ForecastSummaryResult
    return forecast_summary_entry(forecast_evaluation_summary([fe], w; kwargs...))
end
function forecast_evaluation_summary(fe::ForecastEvaluationResult,
                                     csfm::CrossSectionalFactorModel;
                                     kwargs...)::ForecastSummaryResult
    return forecast_summary_entry(forecast_evaluation_summary([fe], csfm; kwargs...))
end
"""
    first_summary_entry(x::AbstractVector)
    first_summary_entry(x::AbstractMatrix)
    first_summary_entry(x)

The value of entry 1 of a column of a columnar summary: the first element of a column, the first row of a matrix whose rows are the entries, and every other value as it is.

A summary of one item gives scalar fields, and a summary of many items gives one vector entry for each. The method for one item computes the summary of the vector of one item, and this function reads entry 1 of each column. So the two methods compute each figure at one site.

# Arguments

  - `x`: The value of a field of the summary.

# Returns

  - `x1`: The value of entry 1.

# Related

  - [`forecast_summary_entry`](@ref)
  - [`covariance_summary_entry`](@ref)
"""
function first_summary_entry(x::AbstractVector)
    return x[1]
end
function first_summary_entry(x::AbstractMatrix)
    return x[1, :]
end
function first_summary_entry(x)
    return x
end
"""
    forecast_summary_entry(fs::ForecastSummaryResult) -> ForecastSummaryResult

The summary of one forecast, with scalar fields, from a summary of one forecast with length-1 columns.

Each field becomes its entry 1 through [`first_summary_entry`](@ref). `quantiles` is the axis of the tail fractions and not of the forecasts, so it stays as it is, and each spread becomes a vector over the tail fractions.

# Arguments

  - `fs`: The summary of the vector of one evaluation.

# Returns

  - `fs1::ForecastSummaryResult`: The summary with scalar fields.

# Related

  - [`forecast_evaluation_summary`](@ref)
  - [`first_summary_entry`](@ref)
"""
function forecast_summary_entry(fs::ForecastSummaryResult)
    return ForecastSummaryResult((if f === :quantiles
                                      getfield(fs, f)
                                  else
                                      first_summary_entry(getfield(fs, f))
                                  end
                                  for f in fieldnames(ForecastSummaryResult))...)
end

export ForecastSummaryResult, forecast_evaluation_align, forecast_evaluation_summary
