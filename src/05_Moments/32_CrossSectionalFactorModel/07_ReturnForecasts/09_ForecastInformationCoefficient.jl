"""
    forecast_ic_weights(alpha::MatNum, w::Nothing)
    forecast_ic_weights(alpha::MatNum, w::MatNum)

Return the cross-sectional weight history the Pearson information coefficient reads, after a check against the forecast.

It is the counterpart of [`cross_sectional_exposure_weights`](@ref) on the observation-by-asset axis. An absent weight history means equal weights. The function resolves the absent case once, into a history of ones, so the kernel reads one matrix and carries no branch.

A weight of zero excludes the asset from the observation, and so does a weight that is not finite, because [`cross_sectional_weighted_correlation`](@ref) reads only a finite positive weight. [`forecast_coverage`](@ref) reads the same rule. The function does not refuse such a weight. [`InverseIdiosyncraticVarianceMetric`](@ref) gives `NaN` to a Leverage-One Pair, and `Inf` to any other asset whose idiosyncratic variance is zero.

# Arguments

  - `alpha`: Return Forecast history `observations × assets`.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights.

# Validation

  - `size(w) == size(alpha)`, when `w` is present. Raises a `DimensionMismatch`.
  - No finite entry of `w` is negative. Raises a `DomainError`.

# Returns

  - `u::MatNum`: Weight history `observations × assets`. It is a history of ones when `w` is `nothing`, and `w` itself otherwise.

# Related

  - [`forecast_ic`](@ref)
  - [`forecast_coverage`](@ref)
  - [`cross_sectional_exposure_weights`](@ref)
"""
function forecast_ic_weights(alpha::MatNum, ::Nothing)
    return ones(real(eltype(alpha)), size(alpha, 1), size(alpha, 2))
end
function forecast_ic_weights(alpha::MatNum, w::MatNum)
    @argcheck(size(w, 1) == size(alpha, 1) && size(w, 2) == size(alpha, 2),
              DimensionMismatch("w ($(size(w, 1))×$(size(w, 2))) must match alpha ($(size(alpha, 1))×$(size(alpha, 2)))"))
    @argcheck(all(x -> !isfinite(x) || x >= zero(x), w),
              DomainError(w, "w cannot carry a negative weight"))
    return w
end
"""
    forecast_ic(fe::ForecastEvaluationResult, w::Option{<:MatNum} = nothing;
                min_count::Integer = fe.min_count) -> Matrix{<:Real}
    forecast_ic(fe::ForecastEvaluationResult, csfm::CrossSectionalFactorModel;
                weighting::Option{<:AbstractOrthogonalityMetric} = nothing,
                min_count::Integer = fe.min_count) -> Matrix{<:Real}

Return the information coefficients of a Return Forecast, one row per evaluation date.

The information coefficient is the cross-sectional correlation between the forecast known at an observation and the forward target it is answerable for. A correlation does not change when the forecast is shifted or scaled by a positive number, so neither coefficient scores the size of the forecast.

The function answers two coefficients, one per column, because each scores a different claim and a caller compares them. The Spearman coefficient correlates the ranks. It reads no weights, and one asset with an extreme forecast moves it no more than one ordinary asset does. The Pearson coefficient correlates the levels under the cross-sectional weights. It falls below the Spearman one when the forecast orders the assets well and spaces them badly.

The Spearman column ranks a tie by the rule in `fe.ties`, as [`cross_sectional_ranks`](@ref) states. Under the default `:average`, equal values share the mean of their ranks, so the order of the assets does not move the coefficient. At a date where the forecast gives every asset the same value, both columns are then `NaN`. Under `:ordinal`, equal values take consecutive ranks in the order of the asset axis. That order then sets part of the Spearman coefficient, and a constant forecast can score `1` or `-1`.

# Mathematical definition

```math
\\mathrm{IC}^{\\mathrm{S}}_{j} = \\rho^{\\mathrm{S}} \\left( \\boldsymbol{\\alpha}_{t_{j}}, \\boldsymbol{y}_{t_{j}} \\right)
\\qquad
\\mathrm{IC}^{\\mathrm{P}}_{j} = \\rho \\left( \\boldsymbol{\\alpha}_{t_{j}}, \\boldsymbol{y}_{t_{j}}, \\boldsymbol{u}_{t_{j}} \\right)
```

Where:

  - $(math_dict[:alpha_t_fc])
  - ``\\boldsymbol{y}_{t}``: Cross-section of the forward target at observation ``t``.
  - $(math_dict[:u_t_cs])
  - $(math_dict[:rho_rank_cs])
  - $(math_dict[:rho_w_cs])
  - $(math_dict[:t_j_eval])

# Algorithm

 1. Resolve the weight history with [`forecast_ic_weights`](@ref).
 2. At each evaluation date, correlate the forecast against the target with [`cross_sectional_spearman_correlation`](@ref) under `fe.ties` for the first column, and with [`cross_sectional_weighted_correlation`](@ref) for the second.

# Arguments

  - `fe`: The evaluation, from [`forecast_evaluation`](@ref).
  - `w`: Cross-sectional weight history `observations × assets`, on the axis of `fe.alpha`, or `nothing` for equal weights. The rank column reads no weights.
  - `csfm`: The fitted factor-model block the evaluation was built on. It supplies the weight history the metric names.
  - `weighting`: A member of [`AbstractOrthogonalityMetric`](@ref), or `nothing` for equal weights. It names the weight history of the Pearson column, and [`cross_sectional_diagnostic_weights`](@ref) resolves it over the whole observation axis. The default reads equal weights.
  - `min_count`: Least number of assets a cross-section needs before the function reports a coefficient of it. It defaults to the threshold the evaluation carries. A caller overrides it to read the same pairing at a second threshold.

# Validation

  - `min_count >= 1`. Raises a `DomainError`.
  - The rules of [`forecast_ic_weights`](@ref) and, for the block method, of [`cross_sectional_diagnostic_weights`](@ref).

# Returns

  - `ic::Matrix{<:Real}`: `dates × 2`, in the promotion of the element types of `fe.alpha`, `fe.y` and the weight history. Row `j` scores the evaluation date `fe.idx[j]`. The first column carries the Spearman coefficient and the second the Pearson one. The Spearman column is `NaN` at a date where fewer than `min_count` assets, or fewer than two, carry both a finite forecast and a finite target. The Pearson column is `NaN` where fewer than `min_count` of those assets also carry a finite positive weight. It is also `NaN` where the forecast or the target is constant over them, which [`cross_sectional_weighted_correlation`](@ref) reads as a denominator of at most `1e-12`.

# Examples

```jldoctest
julia> alpha = [1.0 2.0 4.0 8.0; 2.0 3.0 5.0 40.0; 1.0 5.0 2.0 3.0; 3.0 1.0 2.0 6.0];

julia> y = PortfolioOptimisers.forward_mean_returns(alpha, 1, 1);

julia> forecast_ic(forecast_evaluation(alpha, y))
3×2 Matrix{Float64}:
  1.0   0.940484
  0.4   0.100906
 -0.4  -0.271052
```

# Related

  - [`forecast_ic_summary`](@ref)
  - [`forecast_coverage`](@ref)
  - [`forecast_evaluation`](@ref)
  - [`ForecastEvaluationResult`](@ref)
  - [`cross_sectional_spearman_correlation`](@ref)
  - [`cross_sectional_weighted_correlation`](@ref)
  - [`cross_sectional_ranks`](@ref)
  - [`exposure_ic`](@ref)
"""
function forecast_ic(fe::ForecastEvaluationResult, w::Option{<:MatNum} = nothing;
                     min_count::Integer = fe.min_count)
    @argcheck(min_count >= one(min_count), DomainError(min_count, "min_count must be >= 1"))
    alpha::MatNum = fe.alpha
    y::MatNum = fe.y
    dates::AbstractVector{<:Integer} = fe.idx
    ties::Symbol = fe.ties
    u = forecast_ic_weights(alpha, w)
    Tf = promote_type(real(eltype(alpha)), real(eltype(y)), real(eltype(u)))
    ic = Matrix{Tf}(undef, length(dates), 2)
    for (j, t) in enumerate(dates)
        a = view(alpha, t, :)
        b = view(y, t, :)
        ic[j, 1] = Tf(cross_sectional_spearman_correlation(a, b; min_count = min_count,
                                                           ties = ties))
        ic[j, 2] = Tf(cross_sectional_weighted_correlation(a, b, view(u, t, :);
                                                           min_count = min_count))
    end
    return ic
end
function forecast_ic(fe::ForecastEvaluationResult, csfm::CrossSectionalFactorModel;
                     weighting::Option{<:AbstractOrthogonalityMetric} = nothing,
                     min_count::Integer = fe.min_count)
    return forecast_ic(fe, cross_sectional_diagnostic_weights(weighting, csfm);
                       min_count = min_count)
end
"""
    forecast_ic_lags(horizon::Integer, step::Integer) -> Int
    forecast_ic_lags(fe::ForecastEvaluationResult) -> Int

Return the number of consecutive evaluation dates whose forward windows overlap a given one.

A window of `horizon` observations, scored every `step` observations, spans `cld(horizon, step)` dates. The dates on each side of a given one that read some of the same returns are one fewer than that. It is the order of the long-run variance of [`OverlapMeanTest`](@ref) in [`exposure_ic_factor_summary`](@ref). The function derives it from the window and the stride and does not ask the caller for it, because the overlap is a fact of the grid. Under the default stride of [`forecast_evaluation`](@ref), `step = horizon`, it is `0`.

# Mathematical definition

```math
L = \\left\\lceil \\frac{h}{s} \\right\\rceil - 1
```

Where:

  - ``h``: The forward window, in observations.
  - $(math_dict[:s_eval_stride])

# Arguments

  - `horizon`: Forward window, in observations.
  - `step`: Number of observations between two evaluation dates.
  - `fe`: An evaluation. The function reads its `horizon` and its `step`.

# Validation

  - `horizon >= 1` and `step >= 1`. Raise a `DomainError`.

# Returns

  - `L::Int`: The number of overlapping dates on each side.

# Examples

```jldoctest
julia> PortfolioOptimisers.forecast_ic_lags(5, 5)
0

julia> PortfolioOptimisers.forecast_ic_lags(5, 1)
4

julia> PortfolioOptimisers.forecast_ic_lags(5, 2)
2
```

# Related

  - [`forecast_ic_summary`](@ref)
  - [`exposure_ic_factor_summary`](@ref)
  - [`forecast_evaluation_dates`](@ref)
"""
function forecast_ic_lags(horizon::Integer, step::Integer)
    @argcheck(horizon >= one(horizon), DomainError(horizon, "horizon must be >= 1"))
    @argcheck(step >= one(step), DomainError(step, "step must be >= 1"))
    return cld(Int(horizon), Int(step)) - 1
end
function forecast_ic_lags(fe::ForecastEvaluationResult)
    return forecast_ic_lags(fe.horizon, fe.step)
end
"""
    forecast_ic_window(horizon::Integer, step::Integer) -> Rational{Int}
    forecast_ic_window(fe::ForecastEvaluationResult) -> Rational{Int}

Return the number of evaluation dates that one forward window spans, as an exact ratio.

A window of `horizon` observations, scored every `step` observations, spans `horizon / step` dates. The ratio is exact, so a history of `T` dates covers `T / window` holding periods, the count that the `min_periods` rule of a Mean Test reads. The overlap order of [`forecast_ic_lags`](@ref) is `ceil(Int, window) - 1`.

# Mathematical definition

```math
w = \\frac{h}{s}
```

Where:

  - ``h``: The forward window, in observations.
  - $(math_dict[:s_eval_stride])

# Arguments

  - `horizon`: Forward window, in observations.
  - `step`: Number of observations between two evaluation dates.
  - `fe`: An evaluation. The function reads its `horizon` and its `step`.

# Validation

  - `horizon >= 1` and `step >= 1`. Raise a `DomainError`.

# Returns

  - `w::Rational{Int}`: The window, in dates.

# Examples

```jldoctest
julia> PortfolioOptimisers.forecast_ic_window(5, 2)
5//2

julia> PortfolioOptimisers.forecast_ic_window(5, 5)
1//1
```

# Related

  - [`forecast_ic_lags`](@ref)
  - [`forecast_ic_summary`](@ref)
  - [`WildBootstrapMeanTest`](@ref)
"""
function forecast_ic_window(horizon::Integer, step::Integer)
    @argcheck(horizon >= one(horizon), DomainError(horizon, "horizon must be >= 1"))
    @argcheck(step >= one(step), DomainError(step, "step must be >= 1"))
    return Int(horizon) // Int(step)
end
function forecast_ic_window(fe::ForecastEvaluationResult)
    return forecast_ic_window(fe.horizon, fe.step)
end
"""
$(DocStringExtensions.TYPEDEF)

The summary of one information coefficient series, in eight numbers.

[`exposure_ic_factor_summary`](@ref) returns it for one column of a series. [`forecast_ic_summary`](@ref) holds one for each of the two coefficients of an evaluation, in a [`ForecastInformationCoefficientSummaryResult`](@ref). [`exposure_ic_summary`](@ref) holds the same eight figures as vectors, one entry per factor, in an [`ExposureInformationCoefficientSummaryResult`](@ref).

A field that the series cannot give holds `NaN`. A series with no finite entry has no mean and no hit rate, a series with fewer than two finite entries has no standard deviation, and the Mean Test gives `NaN` in each field that it cannot compute. A caller reads the fields by name, as `s.mean_ic` or `(; mean_ic, p_value) = s`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    InformationCoefficientSummaryResult(mean_ic::Real, std_ic::Real, ic_ir::Real, t_stat::Real, p_value::Real,
                    mean_ci_lb::Real, mean_ci_ub::Real, hit_rate::Real)
    InformationCoefficientSummaryResult(; mean_ic::Real, std_ic::Real, ic_ir::Real, t_stat::Real,
                    p_value::Real, mean_ci_lb::Real, mean_ci_ub::Real,
                    hit_rate::Real)

The positional constructor checks the values. The keyword constructor takes each field by name, with no default, and calls it.

## Validation

  - `std_ic` is `NaN` or not negative. Otherwise, the constructor raises a `DomainError`.
  - `p_value` and `hit_rate` are each `NaN` or in ``[0, 1]``. Otherwise, the constructor raises a `DomainError`.
  - `mean_ci_lb <= mean_ci_ub` when both bounds are numbers. Otherwise, the constructor raises a `DomainError`. A `NaN` bound passes.

# Examples

```jldoctest
julia> s = PortfolioOptimisers.InformationCoefficientSummaryResult(; mean_ic = 0.05, std_ic = 0.1,
                                                                   ic_ir = 0.5, t_stat = 2.5,
                                                                   p_value = 0.02,
                                                                   mean_ci_lb = 0.01,
                                                                   mean_ci_ub = 0.09,
                                                                   hit_rate = 0.6);

julia> (s.mean_ic, s.hit_rate)
(0.05, 0.6)

julia> PortfolioOptimisers.InformationCoefficientSummaryResult(0.05, 0.1, 0.5, 2.5, 0.02, 0.01,
                                                               0.09, 1.5)
ERROR: DomainError with 1.5:
every entry of hit_rate must be NaN or in [0, 1]. Got
count(x -> !(isnan(x) || 0 <= x <= 1), hit_rate) => 1
[...]
```

# Related

  - [`ForecastInformationCoefficientSummaryResult`](@ref)
  - [`ExposureInformationCoefficientSummaryResult`](@ref)
  - [`exposure_ic_factor_summary`](@ref)
  - [`forecast_ic_summary`](@ref)
  - [`MeanTestResult`](@ref)
"""
@concrete struct InformationCoefficientSummaryResult <: AbstractResult
    """
    Mean of the information coefficient over the observations at which it is finite.
    """
    mean_ic
    """
    Standard deviation of the information coefficient over the same observations.
    """
    std_ic
    """
    Information ratio, the mean over the standard deviation.
    """
    ic_ir
    """
    T-statistic of the mean, from the Mean Test of the summary.
    """
    t_stat
    """
    Two-sided p-value of the null hypothesis that the mean is zero.
    """
    p_value
    """
    Lower bound of the confidence interval of the mean at the level of the Mean Test.
    """
    mean_ci_lb
    """
    Upper bound of the confidence interval of the mean at the level of the Mean Test.
    """
    mean_ci_ub
    """
    Fraction of the same observations at which the information coefficient is positive.
    """
    hit_rate
    function InformationCoefficientSummaryResult(mean_ic::Real, std_ic::Real, ic_ir::Real,
                                                 t_stat::Real, p_value::Real,
                                                 mean_ci_lb::Real, mean_ci_ub::Real,
                                                 hit_rate::Real)
        assert_ic_summary_values(std_ic, p_value, mean_ci_lb, mean_ci_ub, hit_rate)
        return new{typeof(mean_ic), typeof(std_ic), typeof(ic_ir), typeof(t_stat),
                   typeof(p_value), typeof(mean_ci_lb), typeof(mean_ci_ub),
                   typeof(hit_rate)}(mean_ic, std_ic, ic_ir, t_stat, p_value, mean_ci_lb,
                                     mean_ci_ub, hit_rate)
    end
end
function InformationCoefficientSummaryResult(; mean_ic::Real, std_ic::Real, ic_ir::Real,
                                             t_stat::Real, p_value::Real, mean_ci_lb::Real,
                                             mean_ci_ub::Real,
                                             hit_rate::Real)::InformationCoefficientSummaryResult
    return InformationCoefficientSummaryResult(mean_ic, std_ic, ic_ir, t_stat, p_value,
                                               mean_ci_lb, mean_ci_ub, hit_rate)
end
"""
    assert_ic_summary_values(std_ic::Num_ArrNum, p_value::Num_ArrNum,
                             mean_ci_lb::Num_ArrNum, mean_ci_ub::Num_ArrNum,
                             hit_rate::Num_ArrNum)

Check the values of the summary of an information coefficient series, as numbers or as vectors with one entry per factor.

[`InformationCoefficientSummaryResult`](@ref) and [`ExposureInformationCoefficientSummaryResult`](@ref) hold the same figures, the first as numbers and the second as vectors. So the two constructors check them with this one function, and each entry passes or fails by the same rule.

# Arguments

  - `std_ic`: The standard deviation of each series.
  - `p_value`: The p-value of the mean of each series.
  - `mean_ci_lb`: The lower bound of the interval of each mean.
  - `mean_ci_ub`: The upper bound of the interval of each mean.
  - `hit_rate`: The hit rate of each series.

# Validation

  - The rules of [`assert_nan_or_nonneg`](@ref) on `std_ic`, of [`assert_nan_or_closed_unit_interval`](@ref) on `p_value` and `hit_rate`, and of [`assert_ordered_bounds`](@ref) on the two bounds.

# Returns

  - `nothing`.

# Related

  - [`InformationCoefficientSummaryResult`](@ref)
  - [`ExposureInformationCoefficientSummaryResult`](@ref)
"""
function assert_ic_summary_values(std_ic::Num_ArrNum, p_value::Num_ArrNum,
                                  mean_ci_lb::Num_ArrNum, mean_ci_ub::Num_ArrNum,
                                  hit_rate::Num_ArrNum)::Nothing
    assert_nan_or_nonneg(std_ic, :std_ic)
    assert_nan_or_closed_unit_interval(p_value, :p_value)
    assert_nan_or_closed_unit_interval(hit_rate, :hit_rate)
    assert_ordered_bounds(mean_ci_lb, mean_ci_ub, :mean_ci_lb, :mean_ci_ub)
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

The summaries of the two information coefficient series of a Return Forecast evaluation, by name.

[`forecast_ic_summary`](@ref) returns it. The two series carry names and not positions, because a column of [`forecast_ic`](@ref) carries no name, and a read of the wrong column raises no error. A caller reads a figure as `s.spearman.mean_ic` or `s.pearson.p_value`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastInformationCoefficientSummaryResult(spearman::InformationCoefficientSummaryResult, pearson::InformationCoefficientSummaryResult)
    ForecastInformationCoefficientSummaryResult(; spearman::InformationCoefficientSummaryResult, pearson::InformationCoefficientSummaryResult)

The keyword constructor checks the types of the two arguments, and each [`InformationCoefficientSummaryResult`](@ref) checks its own values. The keyword constructor takes each field by name, with no default, and calls the positional one.

# Related

  - [`forecast_ic_summary`](@ref)
  - [`InformationCoefficientSummaryResult`](@ref)
  - [`forecast_ic`](@ref)
"""
@concrete struct ForecastInformationCoefficientSummaryResult <: AbstractResult
    """
    The [`InformationCoefficientSummaryResult`](@ref) of the rank coefficient, the first column of [`forecast_ic`](@ref).
    """
    spearman
    """
    The [`InformationCoefficientSummaryResult`](@ref) of the weighted Pearson coefficient, the second column of [`forecast_ic`](@ref).
    """
    pearson
    function ForecastInformationCoefficientSummaryResult(spearman::InformationCoefficientSummaryResult,
                                                         pearson::InformationCoefficientSummaryResult)
        return new{typeof(spearman), typeof(pearson)}(spearman, pearson)
    end
end
function ForecastInformationCoefficientSummaryResult(;
                                                     spearman::InformationCoefficientSummaryResult,
                                                     pearson::InformationCoefficientSummaryResult)::ForecastInformationCoefficientSummaryResult
    return ForecastInformationCoefficientSummaryResult(spearman, pearson)
end
"""
    forecast_ic_summary(ic::MatNum; lags::Integer = 0, window::Real = lags + 1,
                        mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())
        -> ForecastInformationCoefficientSummaryResult

Return the summary of the two information coefficient series of an evaluation, by name.

The summary gives eight numbers for each series. The mean is the average score, and the standard deviation is how much the score moves. Their ratio is the score per unit of movement. The t-statistic, the p-value and the confidence interval of the mean say whether the mean is far enough from zero to believe, over the dates that carried a score. The hit rate is the share of those dates at which the score was positive.

The two series carry names and not positions, because a column of [`forecast_ic`](@ref) carries no name, and a read of the wrong column raises no error. [`exposure_ic_factor_summary`](@ref) summarises each series. The exposure diagnostics call the same function, so a coefficient of a forecast and a coefficient of a factor exposure have the same summary.

# The test reads the dependence of the dates

Two evaluation dates closer together than the forward window score some of the same returns. When the forecast keeps its ordering from one date to the next, the coefficients of the two dates are correlated. A persistent coefficient correlates the dates past the overlap too. A t-statistic that treats them as independent then overstates the evidence, by up to the root of the number of dates a window spans for a forecast that barely changes. The Mean Test `mt` reads this dependence, as [`exposure_ic_factor_summary`](@ref) states. The default [`WildBootstrapMeanTest`](@ref) reads it at every lag up to its bandwidth, and its p-value comes from a wild bootstrap.

`lags` is the number of dates on each side of a given one whose windows overlap it, and `window` is the number of dates that one window spans. [`forecast_ic_lags`](@ref) and [`forecast_ic_window`](@ref) derive them from the `horizon` and the `step` of the evaluation. [`OverlapMeanTest`](@ref) reads the order, and the history rule of a Mean Test reads the window. It is `0` under the default stride, where the windows are disjoint. It is `horizon - 1` at a stride of one. [`forecast_evaluation_summary`](@ref), [`forecast_holding_period`](@ref) and [`forecast_decay`](@ref) derive it. A caller who summarises a series by hand passes it.

# Mathematical definition

```math
t_{k} = \\frac{\\overline{\\mathrm{IC}}_{k}}{\\sigma_{k}} \\sqrt{\\left| \\mathcal{T}_{k} \\right|}
```

Where:

  - ``\\overline{\\mathrm{IC}}_{k}``: Mean of series ``k`` over its finite dates.
  - ``\\sigma_{k}``: Its long-run standard deviation, which the Mean Test `mt` defines.
  - ``\\mathcal{T}_{k}``: The dates at which series ``k`` is finite.

# Algorithm

 1. Check that `ic` is not empty and carries two columns.
 2. Resolve the generator of `mt` once, with [`mean_test_rng`](@ref).
 3. Summarise the first column with [`exposure_ic_factor_summary`](@ref) at `lags` and `mt`, into `spearman`.
 4. Summarise the second column the same way, into `pearson`, and build a [`ForecastInformationCoefficientSummaryResult`](@ref) of the two.

# Arguments

  - `ic`: Information coefficient series `dates × 2`, from [`forecast_ic`](@ref).
  - `lags`: Number of dates on each side of a given date whose windows overlap it, from [`forecast_ic_lags`](@ref).
  - `window`: Number of dates that one forward window spans, from [`forecast_ic_window`](@ref). The rules of [`resolve_mean_test_window`](@ref) relate it to `lags`.
  - `mt`: The Mean Test of the t-statistic, the p-value and the interval.

# Validation

  - `!isempty(ic)`. Raises an [`IsEmptyError`](@ref).
  - `size(ic, 2) == 2`. Raises a `DimensionMismatch`.
  - The rules of [`resolve_mean_test_window`](@ref).

# Returns

  - `s::ForecastInformationCoefficientSummaryResult`: `spearman` and `pearson`, each an [`InformationCoefficientSummaryResult`](@ref) of the eight figures. Earlier releases returned a `NamedTuple` of two `NamedTuple`s, and a field of the Result has the name of the field of the `NamedTuple`.

# Examples

```jldoctest
julia> alpha = [1.0 2.0 4.0 8.0; 2.0 3.0 5.0 40.0; 1.0 5.0 2.0 3.0; 3.0 1.0 2.0 6.0];

julia> y = PortfolioOptimisers.forward_mean_returns(alpha, 1, 1);

julia> fe = forecast_evaluation(alpha, y);

julia> s = forecast_ic_summary(forecast_ic(fe);
                               window = PortfolioOptimisers.forecast_ic_window(fe),
                               mt = OverlapMeanTest()).spearman;

julia> (s.mean_ic, s.std_ic, s.t_stat, s.p_value, s.hit_rate)
(0.3333333333333333, 0.7023769168568493, 0.8219949365267862, 0.49748109237039406, 0.6666666666666666)
```

# Related

  - [`ForecastInformationCoefficientSummaryResult`](@ref)
  - [`forecast_ic`](@ref)
  - [`forecast_ic_lags`](@ref)
  - [`forecast_ic_window`](@ref)
  - [`forecast_coverage`](@ref)
  - [`exposure_ic_factor_summary`](@ref)
  - [`exposure_ic_summary`](@ref)
  - [`WildBootstrapMeanTest`](@ref)
"""
function forecast_ic_summary(ic::MatNum; lags::Integer = 0, window::Real = lags + 1,
                             mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())::ForecastInformationCoefficientSummaryResult
    @argcheck(!isempty(ic), IsEmptyError("ic cannot be empty"))
    @argcheck(size(ic, 2) == 2,
              DimensionMismatch("ic must carry the two columns forecast_ic answers, the Spearman coefficient and the Pearson one, and it carries $(size(ic, 2))"))
    rng = mean_test_rng(mt)
    return ForecastInformationCoefficientSummaryResult(exposure_ic_factor_summary(ic, 1;
                                                                                  lags = lags,
                                                                                  window = window,
                                                                                  mt = mt,
                                                                                  rng = rng),
                                                       exposure_ic_factor_summary(ic, 2;
                                                                                  lags = lags,
                                                                                  window = window,
                                                                                  mt = mt,
                                                                                  rng = rng))
end
"""
    forecast_coverage(fe::ForecastEvaluationResult,
                      w::Option{<:MatNum} = nothing) -> Vector{<:Real}
    forecast_coverage(fe::ForecastEvaluationResult, csfm::CrossSectionalFactorModel;
                      weighting::Option{<:AbstractOrthogonalityMetric} = nothing) -> Vector{<:Real}

Return the share of the universe an evaluation scored, one entry per evaluation date.

The evaluation scores an asset at a date when the asset carries both a finite forecast and a finite target there. The coverage is the share of the universe that the evaluation scored. Read every other statistic of the evaluation beside it. At a date where the coverage collapses, the information coefficient reads a small number of assets. A run of such dates shows that the forecast lost its Descriptors, not its skill.

The universe of a date is the estimation universe that the evaluation carries in `umsk`, narrowed to the assets of finite positive weight. These are the assets the Pearson coefficient of [`forecast_ic`](@ref) can read. On a point-in-time panel the estimation mask moves with the listings. An asset that has not listed yet, or that has delisted, is outside the universe and is not a missed asset, so a late lister is not a lost Descriptor. The share is therefore `1` at a date where the evaluation scored every asset the panel admits, however few. [`forecast_summary_scored`](@ref) gives the count.

The coverage does not apply the threshold of [`forecast_ic`](@ref). A date under the threshold carries no coefficient, and the coverage says why. A coverage silenced at the same threshold would give no answer at the dates that need one most.

# Mathematical definition

```math
c_{j} = \\frac{\\left| \\left\\{ i \\in \\mathcal{U}_{t_{j}} : \\alpha_{t_{j} i} \\text{ and } y_{t_{j} i} \\text{ are finite} \\right\\} \\right|}{\\left| \\mathcal{U}_{t_{j}} \\right|}
\\qquad
\\mathcal{U}_{t} = \\left\\{ i : m_{ti} \\text{ and } 0 < u_{ti} < \\infty \\right\\}
```

Where:

  - $(math_dict[:alpha_ti_fc])
  - $(math_dict[:y_ti_fwd])
  - $(math_dict[:m_ti_univ])
  - $(math_dict[:u_ti_cs])
  - $(math_dict[:U_t_univ])
  - $(math_dict[:t_j_eval])

# Algorithm

 1. Resolve the weight history with [`forecast_ic_weights`](@ref).
 2. At each evaluation date, count the assets in `fe.umsk` of finite positive weight, into `ne`.
 3. Count the assets of those that carry a finite pair, into `nc`.
 4. Divide `nc` by `ne`, or answer `NaN` when `ne` is zero.

# Arguments

  - `fe`: The evaluation, from [`forecast_evaluation`](@ref). Its `umsk` is the universe of the share.
  - `w`: Cross-sectional weight history `observations × assets`, on the axis of `fe.alpha`, or `nothing` for every asset of the universe.
  - `csfm`: The fitted factor-model block the evaluation was built on. It supplies the weight history the metric names.
  - `weighting`: A member of [`AbstractOrthogonalityMetric`](@ref), or `nothing` for equal weights. It names the weight history that narrows the universe, and [`cross_sectional_diagnostic_weights`](@ref) resolves it over the whole observation axis.

# Validation

  - The rules of [`forecast_ic_weights`](@ref) and, for the block method, of [`cross_sectional_diagnostic_weights`](@ref).

# Returns

  - `c::Vector{<:Real}`: One entry per evaluation date, between `0` and `1`, in the promotion of the element types of `fe.alpha`, `fe.y` and the weight history. A date whose universe is empty carries `NaN`, because it holds nothing to cover.

# Examples

```jldoctest
julia> alpha = [1.0 2.0 4.0 8.0; 2.0 3.0 5.0 NaN; 1.0 NaN 2.0 3.0; 3.0 1.0 2.0 6.0];

julia> y = PortfolioOptimisers.forward_mean_returns(alpha, 1, 1);

julia> forecast_coverage(forecast_evaluation(alpha, y; min_count = 2))
3-element Vector{Float64}:
 0.75
 0.5
 0.75
```

A universe that excludes the cells the panel does not admit, as the estimation mask of a point-in-time panel does, leaves the share at `1` where the evaluation scored every admitted asset:

```jldoctest
julia> alpha = [1.0 2.0 4.0 8.0; 2.0 3.0 5.0 NaN; 1.0 NaN 2.0 3.0; 3.0 1.0 2.0 6.0];

julia> y = PortfolioOptimisers.forward_mean_returns(alpha, 1, 1);

julia> umsk = trues(4, 4);
       umsk[2, 2] = umsk[2, 4] = umsk[3, 2] = false;

julia> forecast_coverage(forecast_evaluation(alpha, y; umsk = umsk, min_count = 2))
3-element Vector{Float64}:
 0.75
 1.0
 1.0
```

# Related

  - [`forecast_ic`](@ref)
  - [`forecast_ic_summary`](@ref)
  - [`forecast_summary_scored`](@ref)
  - [`forecast_evaluation`](@ref)
  - [`ForecastEvaluationResult`](@ref)
  - [`exposure_coverage`](@ref)
"""
function forecast_coverage(fe::ForecastEvaluationResult, w::Option{<:MatNum} = nothing)
    alpha::MatNum = fe.alpha
    y::MatNum = fe.y
    umsk::AbstractMatrix{Bool} = fe.umsk
    dates::AbstractVector{<:Integer} = fe.idx
    u = forecast_ic_weights(alpha, w)
    Tf = promote_type(real(eltype(alpha)), real(eltype(y)), real(eltype(u)))
    c = Vector{Tf}(undef, length(dates))
    for (j, t) in enumerate(dates)
        ne = 0
        nc = 0
        for i in axes(alpha, 2)
            if umsk[t, i] && 0 < u[t, i] < Inf
                ne += 1
                nc += isfinite(alpha[t, i]) && isfinite(y[t, i])
            end
        end
        c[j] = ne > 0 ? Tf(nc) / Tf(ne) : Tf(NaN)
    end
    return c
end
function forecast_coverage(fe::ForecastEvaluationResult, csfm::CrossSectionalFactorModel;
                           weighting::Option{<:AbstractOrthogonalityMetric} = nothing)
    return forecast_coverage(fe, cross_sectional_diagnostic_weights(weighting, csfm))
end

export InformationCoefficientSummaryResult, ForecastInformationCoefficientSummaryResult,
       forecast_ic, forecast_ic_summary, forecast_coverage
