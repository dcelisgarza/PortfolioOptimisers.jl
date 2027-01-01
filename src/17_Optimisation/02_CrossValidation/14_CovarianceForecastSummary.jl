"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the step weighting of a covariance forecast evaluation, the rule that weights each scored step in the mean of a calibration ratio over the steps.

[`covariance_forecast_summary`](@ref) and [`plot_covariance_calibration`](@ref) read the rule for the Mahalanobis ratio and for the diagonal ratio. Under a calibrated Gaussian forecast every rule gives a mean whose expected value is one, so the rules differ in the variance of the mean, not in its target. [`DegreesOfFreedomStepWeighting`](@ref) gives the least variance, and it is the default. [`EqualStepWeighting`](@ref) gives the plain mean over the steps. The two rules agree when every step has the same degrees of freedom.

# Interfaces

A step weighting is a marker for dispatch, and it holds no data. A new step weighting needs a method of [`covariance_step_weights`](@ref), which returns one non-negative weight per step. The mean and the half-width of its Gaussian band follow from the weights, as [`covariance_step_weights`](@ref) states.

# Related

  - [`DegreesOfFreedomStepWeighting`](@ref)
  - [`EqualStepWeighting`](@ref)
  - [`covariance_step_weights`](@ref)
  - [`covariance_forecast_summary`](@ref)
  - [`plot_covariance_calibration`](@ref)
"""
abstract type AbstractStepWeighting <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Weights each scored step by the degrees of freedom of its ratio under a Gaussian null. This is the default step weighting.

The ratio of step ``t`` is ``\\chi^2_{\\nu_t} / \\nu_t`` under a calibrated Gaussian forecast, so its variance is ``2 / \\nu_t``. The weights ``\\nu_t`` are the inverse variances, so the weighted mean is the unbiased mean of least variance. It is itself ``\\chi^2_{\\sum_t \\nu_t} / \\sum_t \\nu_t``, the ratio of the pooled statistic. A date walk-forward whose folds differ in length, a listing and a delisting all move the degrees of freedom of a step, and each step then counts by the data it scored.

# Constructors

    DegreesOfFreedomStepWeighting() -> DegreesOfFreedomStepWeighting

# Examples

```jldoctest
julia> PortfolioOptimisers.covariance_step_weights(DegreesOfFreedomStepWeighting(), [8, 8, 7])
3-element Vector{Int64}:
 8
 8
 7
```

# Related

  - [`AbstractStepWeighting`](@ref)
  - [`EqualStepWeighting`](@ref)
  - [`covariance_forecast_summary`](@ref)
"""
struct DegreesOfFreedomStepWeighting <: AbstractStepWeighting end
"""
$(DocStringExtensions.TYPEDEF)

Gives each scored step the same weight, so the mean of a ratio is its plain mean over the steps.

The plain mean is unbiased under a calibrated Gaussian forecast, as every mean with fixed weights is. Its variance is ``2 \\sum_t \\nu_t^{-1} / M^2``, which is at least that of [`DegreesOfFreedomStepWeighting`](@ref), and it has no chi-squared law. The two rules agree when every step has the same horizon and the same count of scored assets. The rule reads each step as one observation of the calibration, whatever data the step scored.

# Constructors

    EqualStepWeighting() -> EqualStepWeighting

# Examples

```jldoctest
julia> PortfolioOptimisers.covariance_step_weights(EqualStepWeighting(), [8, 8, 7])
3-element Vector{Int64}:
 1
 1
 1
```

# Related

  - [`AbstractStepWeighting`](@ref)
  - [`DegreesOfFreedomStepWeighting`](@ref)
  - [`covariance_forecast_summary`](@ref)
"""
struct EqualStepWeighting <: AbstractStepWeighting end
"""
    covariance_step_weights(sw::DegreesOfFreedomStepWeighting, nu::AbstractVector{<:Integer})
    covariance_step_weights(sw::EqualStepWeighting, nu::AbstractVector{<:Integer})

Return the weight of each step in the mean of a calibration ratio of a covariance forecast evaluation.

[`covariance_forecast_summary`](@ref) and [`plot_covariance_calibration`](@ref) read the weights. The mean of a ratio and the half-width of its Gaussian band follow from them.

# Mathematical definition

```math
\\begin{align}
\\bar{r} &= \\frac{\\sum_{t=1}^{M} \\omega_t\\, r_t}{\\sum_{t=1}^{M} \\omega_t}\\,, \\\\
\\bar{r} &\\in 1 \\pm \\frac{z_{\\alpha/2}}{\\sum_{t=1}^{M} \\omega_t} \\sqrt{2 \\sum_{t=1}^{M} \\frac{\\omega_t^2}{\\nu_t}}\\,.
\\end{align}
```

Where:

  - ``\\bar{r}``: Mean of the ratio over the steps.
  - ``\\omega_t``: Weight of step ``t``, from this function.
  - ``r_t``: Ratio of step ``t``.
  - ``\\nu_t``: Degrees of freedom of the ratio of step ``t`` under a Gaussian null.
  - $(math_dict[:M_steps])
  - $(math_dict[:z_band])

The ratio of step ``t`` has variance ``2 / \\nu_t`` under a calibrated Gaussian forecast, and the steps are independent, so the band is the Gaussian band of the mean with its own variance. Under [`DegreesOfFreedomStepWeighting`](@ref) the half-width is ``z_{\\alpha/2} \\sqrt{2 / \\sum_t \\nu_t}``.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`DegreesOfFreedomStepWeighting`](@ref): the weight of each step is its degrees of freedom, `nu` itself.
 2. [`EqualStepWeighting`](@ref): the weight of each step is one, in the element type of `nu`.

# Arguments

  - `sw`: The step weighting.
  - `nu`: The degrees of freedom of each step, from [`target_dof`](@ref) for the Mahalanobis ratio and from [`target_step_dof`](@ref) for the diagonal ratio.

# Returns

  - `omega::AbstractVector`: One weight per step.

# Related

  - [`AbstractStepWeighting`](@ref)
  - [`covariance_forecast_summary`](@ref)
  - [`plot_covariance_calibration`](@ref)
"""
function covariance_step_weights(::DegreesOfFreedomStepWeighting,
                                 nu::AbstractVector{<:Integer})
    return nu
end
function covariance_step_weights(::EqualStepWeighting, nu::AbstractVector{<:Integer})
    return one.(nu)
end
"""
    covariance_ratio_band(z::Number, omega::AbstractVector, nu::AbstractVector{<:Integer})

Return the half-width of the Gaussian band on the weighted mean of a calibration ratio.

The mean weights step ``t`` by ``\\omega_t``, and the ratio of the step has variance ``2 / \\nu_t`` under a calibrated Gaussian forecast. [`covariance_step_weights`](@ref) states the formula. Under [`DegreesOfFreedomStepWeighting`](@ref) each term ``\\omega_t^2 / \\nu_t`` is the integer ``\\nu_t``, so the variance is ``2 / \\sum_t \\nu_t`` to the last bit.

# Arguments

  - `z`: The quantile of the standard normal distribution at the level of the band.
  - `omega`: The weight of each step.
  - `nu`: The degrees of freedom of each step.

# Returns

  - `hw::Number`: The half-width of the band.

# Related

  - [`covariance_step_weights`](@ref)
  - [`covariance_forecast_summary`](@ref)
"""
function covariance_ratio_band(z::Number, omega::AbstractVector,
                               nu::AbstractVector{<:Integer})
    return z * sqrt(2 * mapreduce((o, n) -> abs2(o) / n, +, omega, nu) / abs2(sum(omega)))
end
"""
$(DocStringExtensions.TYPEDEF)

The headline statistics of one or more covariance forecast evaluations, one entry per evaluation.

`CovarianceForecastSummaryResult` is what [`covariance_forecast_summary`](@ref) returns. The shape follows the type of the input, as for [`PerformanceSummaryResult`](@ref). The method for one evaluation gives scalar fields, equal to entry 1 of the vector method on `[cfer]`, and `exceedance` is then a vector over the levels. The vector method gives one entry per evaluation, so two forecasts side by side are the length-2 case. So, like [`ForecastSummaryResult`](@ref) for the return forecasts, it needs no separate comparison type. Breaking: a summary of one evaluation held length-1 vectors before. The summary reads every column from the per-step diagnostics of a [`CovarianceForecastEvaluationResult`](@ref). The bands are Gaussian references, and the summary does not correct them for heavy tails.

# Mathematical definition

```math
\\begin{align}
\\bar{m} &= \\frac{\\sum_{t=1}^{M} \\omega_t\\, m_t}{\\sum_{t=1}^{M} \\omega_t}\\,, \\quad \\nu_t = \\operatorname{dof}(N_t, h_t)\\,, \\\\
\\bar{d} &= \\frac{\\sum_{t=1}^{M} \\omega'_t\\, \\bar{d}_t}{\\sum_{t=1}^{M} \\omega'_t}\\,, \\quad \\nu'_t = \\operatorname{dof}'(h_t)\\,, \\\\
\\bar{m} &\\in 1 \\pm \\frac{z_{\\alpha/2}}{\\sum_{t} \\omega_t} \\sqrt{2 \\sum_{t=1}^{M} \\frac{\\omega_t^2}{\\nu_t}}\\,, \\quad \\bar{d} \\in 1 \\pm \\frac{z_{\\alpha/2}}{\\sum_{t} \\omega'_t} \\sqrt{2 \\sum_{t=1}^{M} \\frac{\\omega_t'^2}{\\nu'_t}}\\,, \\\\
B &= \\sqrt{\\frac{1}{M - 1} \\sum_{t=1}^{M} \\left(b_t - \\bar{b}\\right)^2}\\,, \\\\
e_q &= \\frac{1}{M} \\sum_{t=1}^{M} \\mathbb{1}\\left[\\nu_t\\, m_t > \\chi^2_{\\nu_t}(q)\\right]\\,.
\\end{align}
```

Where:

  - ``\\bar{m}``: Mahalanobis ratio over the walk-forward.
  - ``m_t``: Mahalanobis ratio of step ``t``.
  - ``\\omega_t``, ``\\omega'_t``: Weight of step ``t`` in the Mahalanobis mean and in the diagonal mean, from [`covariance_step_weights`](@ref) on ``\\nu_t`` and on ``\\nu'_t``.
  - ``\\nu_t``: Degrees of freedom of the Mahalanobis statistic of step ``t`` under a Gaussian null, ``N_t h_t`` for the realised covariance and ``N_t`` for the horizon return.
  - ``N_t``: Number of scored assets at step ``t``.
  - $(math_dict[:h_step])
  - $(math_dict[:M_steps])
  - ``\\bar{d}``: Diagonal ratio over the walk-forward.
  - ``\\bar{d}_t``: Mean of the diagonal ratio over the assets of step ``t`` that have one.
  - ``\\nu'_t``: Degrees of freedom of the ratio of one asset at step ``t`` under a Gaussian null, ``h_t`` for the realised covariance and ``1`` for the horizon return.
  - $(math_dict[:z_band])
  - ``B``: Bias statistic of a test portfolio, the sample standard deviation of its standardised returns.
  - ``b_t``: Standardised return of the test portfolio at step ``t``. ``B`` reads the steps at which the portfolio has a reading, and ``M`` counts those steps there.
  - ``\\bar{b}``: Mean of the standardised returns of the test portfolio.
  - ``e_q``: Exceedance rate at level ``q``, the share of steps whose Mahalanobis statistic exceeds the chi-squared quantile of that level.
  - ``\\chi^2_{\\nu}(q)``: Quantile at level ``q`` of the chi-squared distribution with ``\\nu`` degrees of freedom.

Under a Gaussian null, with the forecast correct and the whitened returns independent, ``\\mathbb{E}[\\bar{m}] = 1`` under every step weighting, and the band is the Gaussian band of the mean at level ``1 - \\alpha``. Under [`DegreesOfFreedomStepWeighting`](@ref), the default, ``\\omega_t = \\nu_t``, so ``\\bar{m} \\sum_t \\nu_t \\sim \\chi^2_{\\sum_t \\nu_t}`` and the half-width is ``z_{\\alpha/2} \\sqrt{2 / \\sum_t \\nu_t}``. That ratio of sums is the plain mean when every step has the same ``N_t`` and ``h_t``. Under [`EqualStepWeighting`](@ref), ``\\omega_t = 1``, which gives the plain mean and its own wider band. The band on ``\\bar{d}`` is the band of the ratio of one asset. A mean over assets has at most the variance of the ratio of one asset, so the band is conservative, and it is exact only when the ratios of the assets are perfectly correlated.

Let ``\\kappa`` be the fourth moment of one whitened coordinate of the realised quantity, with the Gaussian value three. Under the realised covariance the coordinate is that of one return, and under the horizon return it is that of the horizon return divided by ``\\sqrt{h_t}``. With independent coordinates, the variance of ``\\bar{m}`` is ``(\\kappa - 1) / 2`` times its Gaussian value, so the band widens by ``\\sqrt{(\\kappa - 1) / 2}``. A horizon return sums ``h_t`` returns, so for independent and identically distributed returns its excess of ``\\kappa`` over three is that of one return divided by ``h_t``.

The median of ``\\chi^2_{\\nu} / \\nu`` lies below one, near ``(1 - 2 / (9 \\nu))^3 \\approx 1 - 2 / (3 \\nu)``, so compare a median with that value and not with one. ``B = 1`` under a calibrated forecast, and ``B > 1`` when the forecast under-predicts the risk of the portfolio. ``B`` needs two steps. ``e_q`` is ``1 - q`` under the Gaussian null, and it rises with heavy tails as well as with a misspecified forecast.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CovarianceForecastSummaryResult(
        names, mahalanobis_mean, mahalanobis_median, mahalanobis_p5, mahalanobis_p95,
        mahalanobis_band_lb, mahalanobis_band_ub, diagonal_mean, diagonal_median,
        diagonal_p5, diagonal_p95, diagonal_band_lb, diagonal_band_ub, bias_statistic,
        bias_p5, bias_p25, bias_p75, bias_p95, qlike_mean, frobenius_mean,
        portfolio_qlike_mean, levels, exceedance, n_steps, n_portfolios, alpha,
        step_weighting
    ) -> CovarianceForecastSummaryResult

    CovarianceForecastSummaryResult(; names, mahalanobis_mean, mahalanobis_median,
                                    mahalanobis_p5, mahalanobis_p95, mahalanobis_band_lb,
                                    mahalanobis_band_ub, diagonal_mean, diagonal_median,
                                    diagonal_p5, diagonal_p95, diagonal_band_lb,
                                    diagonal_band_ub, bias_statistic, bias_p5, bias_p25,
                                    bias_p75, bias_p95, qlike_mean, frobenius_mean,
                                    portfolio_qlike_mean,
                                    levels::Union{Tuple{Vararg{Real}}, AbstractVector{<:Real}},
                                    exceedance, n_steps::Union{Integer, VecInt},
                                    n_portfolios::Union{Integer, VecInt}, alpha::Number,
                                    step_weighting::AbstractStepWeighting) -> CovarianceForecastSummaryResult

Arguments correspond to the struct's fields, in the order they are declared. [`covariance_forecast_summary`](@ref) builds the type, and a caller reads it. The positional constructor checks the values with [`assert_covariance_summary_fields`](@ref). The keyword constructor takes each field by name, with no default, and calls it.

## Validation

  - The rules of [`assert_covariance_summary_fields`](@ref): the levels are valid, every field of an entry has the shape of `n_steps`, each evaluation scored a step, each exceedance rate is a rate, and each band is ordered. A breach raises a `DomainError` or a `DimensionMismatch`.
  - The keyword constructor refuses a value of another type than its signature states with a `TypeError`. The positional constructor checks only the types of its signature: the generic positional method that `@concrete` adds takes values of any other type, such as a `Float64` `n_steps`, with no check.

# Related

  - [`covariance_forecast_summary`](@ref)
  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
  - [`ForecastSummaryResult`](@ref)
"""
@concrete struct CovarianceForecastSummaryResult <: AbstractResult
    """
    Name of each evaluation, one entry per evaluation.
    """
    names
    """
    Mahalanobis ratio over the walk-forward, the mean of the per-step ratios weighted by `step_weighting`. One entry per evaluation. The target is one.
    """
    mahalanobis_mean
    """
    Median of the per-step Mahalanobis ratio. One entry per evaluation. Under a Gaussian null its target lies below one.
    """
    mahalanobis_median
    """
    Fifth percentile of the per-step Mahalanobis ratio. One entry per evaluation.
    """
    mahalanobis_p5
    """
    Ninety-fifth percentile of the per-step Mahalanobis ratio. One entry per evaluation.
    """
    mahalanobis_p95
    """
    Lower end of the Gaussian band on the Mahalanobis ratio at level `alpha`. One entry per evaluation.
    """
    mahalanobis_band_lb
    """
    Upper end of the Gaussian band on the Mahalanobis ratio at level `alpha`. One entry per evaluation.
    """
    mahalanobis_band_ub
    """
    Diagonal ratio over the walk-forward, the mean over the steps of the per-step mean over the assets that have a ratio, weighted by `step_weighting`. One entry per evaluation. The target is one.
    """
    diagonal_mean
    """
    Median of the per-step diagonal ratio, which is the mean over the assets of the step that have a ratio. One entry per evaluation.
    """
    diagonal_median
    """
    Fifth percentile of the per-step diagonal ratio. One entry per evaluation.
    """
    diagonal_p5
    """
    Ninety-fifth percentile of the per-step diagonal ratio. One entry per evaluation.
    """
    diagonal_p95
    """
    Lower end of the Gaussian band on the diagonal ratio of one asset at level `alpha`. One entry per evaluation.
    """
    diagonal_band_lb
    """
    Upper end of the Gaussian band on the diagonal ratio of one asset at level `alpha`. One entry per evaluation.
    """
    diagonal_band_ub
    """
    Bias statistic, the median over the test portfolios of the sample standard deviation of the standardised returns of each portfolio. One entry per evaluation. The target is one. Each portfolio reads the steps at which it has a reading, and the median reads the portfolios with at least two such steps. It is `NaN` when no portfolio has two, such as in an evaluation with one step.
    """
    bias_statistic
    """
    Fifth percentile of the bias statistic over the test portfolios. One entry per evaluation, `NaN` where `bias_statistic` is.
    """
    bias_p5
    """
    Twenty-fifth percentile of the bias statistic over the test portfolios. One entry per evaluation, `NaN` where `bias_statistic` is.
    """
    bias_p25
    """
    Seventy-fifth percentile of the bias statistic over the test portfolios. One entry per evaluation, `NaN` where `bias_statistic` is.
    """
    bias_p75
    """
    Ninety-fifth percentile of the bias statistic over the test portfolios. One entry per evaluation, `NaN` where `bias_statistic` is.
    """
    bias_p95
    """
    Mean QLIKE loss over the steps. One entry per evaluation. Only a difference between two evaluations says which forecast is better.
    """
    qlike_mean
    """
    Mean Frobenius loss over the steps. One entry per evaluation. Only a difference between two evaluations says which forecast is better.
    """
    frobenius_mean
    """
    Median over the test portfolios of the mean portfolio QLIKE loss of each portfolio. One entry per evaluation. Each portfolio reads the steps at which it has a reading, and the median reads the portfolios with at least one such step. It is `NaN` when no portfolio has one.
    """
    portfolio_qlike_mean
    """
    Confidence levels of the exceedance rates, as the caller gave them.
    """
    levels
    """
    Exceedance rate of the per-step Mahalanobis statistic against the chi-squared quantile of each level, `evaluations × levels`. The target is one less the level.
    """
    exceedance
    """
    Number of scored steps of each evaluation, the steps with at least one scored asset. One entry per evaluation.
    """
    n_steps
    """
    Number of test portfolios of each evaluation. One entry per evaluation. It counts each stated portfolio, also one with too few steps for the median of `bias_statistic` or of `portfolio_qlike_mean`.
    """
    n_portfolios
    """
    Level of the Gaussian bands.
    """
    alpha
    """
    $(field_dict[:cfe_step_weighting])
    """
    step_weighting
    function CovarianceForecastSummaryResult(names, mahalanobis_mean, mahalanobis_median,
                                             mahalanobis_p5, mahalanobis_p95,
                                             mahalanobis_band_lb, mahalanobis_band_ub,
                                             diagonal_mean, diagonal_median, diagonal_p5,
                                             diagonal_p95, diagonal_band_lb,
                                             diagonal_band_ub, bias_statistic, bias_p5,
                                             bias_p25, bias_p75, bias_p95, qlike_mean,
                                             frobenius_mean, portfolio_qlike_mean,
                                             levels::Union{Tuple{Vararg{Real}},
                                                           AbstractVector{<:Real}},
                                             exceedance, n_steps::Union{Integer, VecInt},
                                             n_portfolios::Union{Integer, VecInt},
                                             alpha::Number,
                                             step_weighting::AbstractStepWeighting)
        args = (names, mahalanobis_mean, mahalanobis_median, mahalanobis_p5,
                mahalanobis_p95, mahalanobis_band_lb, mahalanobis_band_ub, diagonal_mean,
                diagonal_median, diagonal_p5, diagonal_p95, diagonal_band_lb,
                diagonal_band_ub, bias_statistic, bias_p5, bias_p25, bias_p75, bias_p95,
                qlike_mean, frobenius_mean, portfolio_qlike_mean, levels, exceedance,
                n_steps, n_portfolios, alpha, step_weighting)
        s = new{map(typeof, args)...}(names, mahalanobis_mean, mahalanobis_median,
                                      mahalanobis_p5, mahalanobis_p95, mahalanobis_band_lb,
                                      mahalanobis_band_ub, diagonal_mean, diagonal_median,
                                      diagonal_p5, diagonal_p95, diagonal_band_lb,
                                      diagonal_band_ub, bias_statistic, bias_p5, bias_p25,
                                      bias_p75, bias_p95, qlike_mean, frobenius_mean,
                                      portfolio_qlike_mean, levels, exceedance, n_steps,
                                      n_portfolios, alpha, step_weighting)
        assert_covariance_summary_fields(s)
        return s
    end
end
function CovarianceForecastSummaryResult(; names, mahalanobis_mean, mahalanobis_median,
                                         mahalanobis_p5, mahalanobis_p95,
                                         mahalanobis_band_lb, mahalanobis_band_ub,
                                         diagonal_mean, diagonal_median, diagonal_p5,
                                         diagonal_p95, diagonal_band_lb, diagonal_band_ub,
                                         bias_statistic, bias_p5, bias_p25, bias_p75,
                                         bias_p95, qlike_mean, frobenius_mean,
                                         portfolio_qlike_mean,
                                         levels::Union{Tuple{Vararg{Real}},
                                                       AbstractVector{<:Real}}, exceedance,
                                         n_steps::Union{Integer, VecInt},
                                         n_portfolios::Union{Integer, VecInt},
                                         alpha::Number,
                                         step_weighting::AbstractStepWeighting)::CovarianceForecastSummaryResult
    return CovarianceForecastSummaryResult(names, mahalanobis_mean, mahalanobis_median,
                                           mahalanobis_p5, mahalanobis_p95,
                                           mahalanobis_band_lb, mahalanobis_band_ub,
                                           diagonal_mean, diagonal_median, diagonal_p5,
                                           diagonal_p95, diagonal_band_lb, diagonal_band_ub,
                                           bias_statistic, bias_p5, bias_p25, bias_p75,
                                           bias_p95, qlike_mean, frobenius_mean,
                                           portfolio_qlike_mean, levels, exceedance,
                                           n_steps, n_portfolios, alpha, step_weighting)
end
"""
    assert_covariance_summary_fields(s::CovarianceForecastSummaryResult)

Check the fields of a [`CovarianceForecastSummaryResult`](@ref) that its constructor built.

The constructor builds the Result first and checks it here, so the check reads each field by its name and not by its position among twenty-seven arguments. A summary of one evaluation holds a number or a name in each field of an entry, and a summary of many evaluations holds one vector entry for each. `n_steps` gives the shape: an integer for one evaluation, and a vector otherwise. `levels` is the axis of the confidence levels, so `exceedance` is a vector over the levels for one evaluation, and `evaluations × levels` otherwise. The checks are the rules that [`covariance_forecast_summary`](@ref) states, so a summary that it builds always passes them.

# Arguments

  - `s`: The summary to check.

# Validation

  - `0 < alpha < 1`, and `0 < l < 1` for each level `l`. Raises a `DomainError`.
  - Each field of an entry is not a vector when `n_steps` is an integer, and is a vector of `length(n_steps)` otherwise. `exceedance` has one entry per level for one evaluation, and the size `evaluations × levels` otherwise. Raises a `DimensionMismatch`.
  - Each evaluation scored at least one step, `n_steps >= 1`, and `n_portfolios` is not negative. Raises a `DomainError`.
  - Each exceedance rate is `NaN` or in ``[0, 1]``, and no lower end of a band lies above its upper end, a `NaN` end passes. Raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`CovarianceForecastSummaryResult`](@ref)
  - [`covariance_forecast_summary`](@ref)
  - [`assert_ordered_bounds`](@ref)
"""
function assert_covariance_summary_fields(s::CovarianceForecastSummaryResult)::Nothing
    assert_unit_interval(s.alpha, :alpha)
    foreach(l -> assert_unit_interval(l, :levels), s.levels)
    n = isa(s.n_steps, Integer) ? nothing : length(s.n_steps)
    shaped = v -> isa(v, AbstractVector) ? length(v) === n : isnothing(n)
    # Each field is read by its name, in a tuple, so the compiler unrolls the checks.
    entry = (s.names, s.mahalanobis_mean, s.mahalanobis_median, s.mahalanobis_p5,
             s.mahalanobis_p95, s.mahalanobis_band_lb, s.mahalanobis_band_ub,
             s.diagonal_mean, s.diagonal_median, s.diagonal_p5, s.diagonal_p95,
             s.diagonal_band_lb, s.diagonal_band_ub, s.bias_statistic, s.bias_p5,
             s.bias_p25, s.bias_p75, s.bias_p95, s.qlike_mean, s.frobenius_mean,
             s.portfolio_qlike_mean, s.n_steps, s.n_portfolios)
    ex = isnothing(n) ? (length(s.levels),) : (n, length(s.levels))
    @argcheck(all(shaped, entry) && size(s.exceedance) == ex,
              DimensionMismatch("each field of an entry must have the shape of n_steps: one value for one evaluation, or a vector of $(n) entries, and exceedance must have the size $(ex)"))
    @argcheck(all(>=(1), s.n_steps),
              DomainError(s.n_steps,
                          "each evaluation of a summary scored at least one step"))
    assert_nan_or_nonneg(s.n_portfolios, :n_portfolios)
    assert_nan_or_closed_unit_interval(s.exceedance, :exceedance)
    assert_ordered_bounds(s.mahalanobis_band_lb, s.mahalanobis_band_ub,
                          :mahalanobis_band_lb, :mahalanobis_band_ub)
    assert_ordered_bounds(s.diagonal_band_lb, s.diagonal_band_ub, :diagonal_band_lb,
                          :diagonal_band_ub)
    return nothing
end
"""
    covariance_forecast_summary(cfers::AbstractVector{<:CovarianceForecastEvaluationResult};
                                names::Option{<:AbstractVector} = nothing,
                                alpha::Real = 0.05,
                                levels::Union{Tuple{Vararg{Real}}, AbstractVector{<:Real}} = (0.95, 0.99),
                                step_weighting::AbstractStepWeighting = DegreesOfFreedomStepWeighting())
        -> CovarianceForecastSummaryResult
    covariance_forecast_summary(cfer::CovarianceForecastEvaluationResult; kwargs...)

Summarise one or more covariance forecast evaluations, one entry per evaluation.

For each evaluation, the summary gives the mean, the median and the tail percentiles of the two calibration ratios, the Gaussian band on each mean, the bias statistic of the test portfolios with its percentiles over the portfolios, the mean of each loss, and the exceedance rate of the Mahalanobis statistic at each level. The method for one Result gives scalar fields, through [`covariance_summary_entry`](@ref), and the vector method gives one entry per evaluation, also for a vector of one. Breaking: the method for one Result gave length-1 vectors before.

The mean of a ratio weights each step by `step_weighting`. The default, [`DegreesOfFreedomStepWeighting`](@ref), gives a ratio of sums, which weights each step by its degrees of freedom under the target of the evaluation ([`target_dof`](@ref), [`target_step_dof`](@ref)). A date walk-forward whose folds differ in length then weights each step by its length. A listing or a delisting also changes the weight of a step of the Mahalanobis ratio, because its degrees of freedom count the scored assets. So the Mahalanobis mean is the plain mean only when every step has the same horizon and the same count of scored assets, and the diagonal mean is the plain mean when every step has the same horizon. [`EqualStepWeighting`](@ref) gives the plain mean in every case, with the band of the plain mean.

# Algorithm

 1. For each evaluation, keep the scored steps, the steps with `n_valid > 0`. An unscored step has no diagnostic, so no statistic reads it. Find the degrees of freedom of each step for the Mahalanobis ratio through [`target_dof`](@ref), and for the ratio of one asset through [`target_step_dof`](@ref). Find the weight of each step from them through [`covariance_step_weights`](@ref).
 2. Reduce the diagonal ratio of each step to its mean over the assets that have one.
 3. For each ratio, take the weighted mean, the median, and the fifth and ninety-fifth percentiles through [`summary_quantile`](@ref).
 4. Find the half-width of the Gaussian band of each mean at `alpha`, from the weights and the degrees of freedom, through [`covariance_ratio_band`](@ref).
 5. Take the sample standard deviation of the standardised returns of each test portfolio, through [`portfolio_step_statistic`](@ref). It reads the steps at which the portfolio has a reading. Take the median and the percentiles of these over the portfolios with at least two such steps, through [`summary_quantile`](@ref).
 6. Take the mean of each loss over the steps. Take the mean portfolio QLIKE of each test portfolio over its own steps, as in step 5. Take the median of these over the portfolios with at least one such step.
 7. For each level, find the share of the steps whose Mahalanobis statistic exceeds the chi-squared quantile of that level.

# Arguments

  - `cfers`: The evaluations to summarise.
  - `names`: A name per evaluation, or `nothing` for `"forecast_1"`, `"forecast_2"`, ….
  - `alpha`: Level of the Gaussian bands, `1 - alpha` coverage.
  - `levels`: Confidence levels of the exceedance rates, a tuple or a vector of real numbers.
  - $(arg_dict[:cfe_step_weighting])

# Validation

  - `cfers` is not empty. An `IsEmptyError` is thrown otherwise.
  - Every evaluation scored at least one step. An `IsEmptyError` is thrown otherwise.
  - `names` has one entry per evaluation when given. A `DimensionMismatch` is thrown otherwise.
  - `0 < alpha < 1`, and every level lies in `(0, 1)`. A `DomainError` is thrown otherwise.

# Returns

  - `summary::CovarianceForecastSummaryResult`: The columnar summary. The bias columns of an evaluation with one step are `NaN`, because a sample standard deviation needs two steps. A test portfolio that has no reading at some steps loses those steps alone, and it changes no reading of another portfolio.

# Related

  - [`CovarianceForecastSummaryResult`](@ref)
  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
  - [`covariance_forecast_comparison`](@ref)
  - [`target_dof`](@ref)
  - [`target_step_dof`](@ref)
  - [`AbstractStepWeighting`](@ref)
"""
function covariance_forecast_summary(cfers::AbstractVector{<:CovarianceForecastEvaluationResult};
                                     names::Option{<:AbstractVector} = nothing,
                                     alpha::Real = 0.05,
                                     levels::Union{Tuple{Vararg{Real}},
                                                   AbstractVector{<:Real}} = (0.95, 0.99),
                                     step_weighting::AbstractStepWeighting = DegreesOfFreedomStepWeighting())
    @argcheck(!isempty(cfers), IsEmptyError("`cfers` cannot be empty"))
    @argcheck(zero(alpha) < alpha < one(alpha),
              DomainError(alpha, "`alpha` must lie in (0, 1)"))
    @argcheck(all(q -> zero(q) < q < one(q), levels),
              DomainError(levels, "every level must lie in (0, 1)"))
    n = length(cfers)
    nms = covariance_forecast_names(names, n)
    z = Distributions.cquantile(Distributions.Normal(), alpha / 2)
    Tf = promote_type(eltype(cfers[1].mahalanobis_ratio), typeof(z))
    mm = Vector{Tf}(undef, n)
    mmed = similar(mm)
    m5 = similar(mm)
    m95 = similar(mm)
    m_lo = similar(mm)
    m_hi = similar(mm)
    dm = similar(mm)
    dmed = similar(mm)
    d5 = similar(mm)
    d95 = similar(mm)
    d_lo = similar(mm)
    d_hi = similar(mm)
    bs = similar(mm)
    b5 = similar(mm)
    b25 = similar(mm)
    b75 = similar(mm)
    b95 = similar(mm)
    ql = similar(mm)
    fr = similar(mm)
    pql = similar(mm)
    ex = Matrix{Tf}(undef, n, length(levels))
    ns = Vector{Int}(undef, n)
    np = Vector{Int}(undef, n)
    for (i, cfer) in enumerate(cfers)
        k = findall(>(0), cfer.n_valid)
        @argcheck(!isempty(k),
                  IsEmptyError("evaluation $(i) scored no step: no step had an asset to score, so there is nothing to summarise."))
        m = cfer.mahalanobis_ratio[k]
        dof = target_dof.(Ref(cfer.target), cfer.n_valid[k], cfer.horizon[k])
        sdof = target_step_dof.(Ref(cfer.target), cfer.horizon[k])
        dbar = covariance_diagonal_mean(cfer)[k]
        om = covariance_step_weights(step_weighting, dof)
        som = covariance_step_weights(step_weighting, sdof)
        mm[i] = LinearAlgebra.dot(om, m) / sum(om)
        mmed[i] = Statistics.median(m)
        m5[i] = summary_quantile(m, 0.05)
        m95[i] = summary_quantile(m, 0.95)
        hw = covariance_ratio_band(z, om, dof)
        m_lo[i] = 1 - hw
        m_hi[i] = 1 + hw
        dm[i] = LinearAlgebra.dot(som, dbar) / sum(som)
        dmed[i] = Statistics.median(dbar)
        d5[i] = summary_quantile(dbar, 0.05)
        d95[i] = summary_quantile(dbar, 0.95)
        hwd = covariance_ratio_band(z, som, sdof)
        d_lo[i] = 1 - hwd
        d_hi[i] = 1 + hwd
        b = portfolio_step_statistic(Statistics.std, cfer.n_valid, cfer.standardised_return,
                                     2)
        bs[i] = Statistics.median(b)
        b5[i] = summary_quantile(b, 0.05)
        b25[i] = summary_quantile(b, 0.25)
        b75[i] = summary_quantile(b, 0.75)
        b95[i] = summary_quantile(b, 0.95)
        ql[i] = Statistics.mean(view(cfer.qlike, k))
        fr[i] = Statistics.mean(view(cfer.frobenius, k))
        pql[i] = Statistics.median(portfolio_step_statistic(Statistics.mean, cfer.n_valid,
                                                            cfer.portfolio_qlike, 1))
        for (j, q) in enumerate(levels)
            ex[i, j] = Statistics.mean(view(covariance_exceedance(cfer, q), k))
        end
        ns[i] = length(m)
        np[i] = size(cfer.standardised_return, 2)
    end
    return CovarianceForecastSummaryResult(nms, mm, mmed, m5, m95, m_lo, m_hi, dm, dmed, d5,
                                           d95, d_lo, d_hi, bs, b5, b25, b75, b95, ql, fr,
                                           pql, levels, ex, ns, np, alpha, step_weighting)
end
function covariance_forecast_summary(cfer::CovarianceForecastEvaluationResult; kwargs...)
    return covariance_summary_entry(covariance_forecast_summary([cfer]; kwargs...))
end
"""
    covariance_summary_entry(s::CovarianceForecastSummaryResult) -> CovarianceForecastSummaryResult

The summary of one covariance forecast evaluation, with scalar fields, from a summary of one evaluation with length-1 columns.

Each field becomes its entry 1 through [`first_summary_entry`](@ref). `levels` is the axis of the confidence levels and not of the evaluations, so it stays as it is, and `exceedance` becomes a vector over the levels.

# Arguments

  - `s`: The summary of the vector of one evaluation.

# Returns

  - `s1::CovarianceForecastSummaryResult`: The summary with scalar fields.

# Related

  - [`covariance_forecast_summary`](@ref)
  - [`first_summary_entry`](@ref)
"""
function covariance_summary_entry(s::CovarianceForecastSummaryResult)
    return CovarianceForecastSummaryResult((if f === :levels
                                                getfield(s, f)
                                            else
                                                first_summary_entry(getfield(s, f))
                                            end
                                            for f in
                                                fieldnames(CovarianceForecastSummaryResult))...)
end
"""
    summary_quantile(x::VecNum, p::Number)

Return the `p` quantile of a column of the summary, or `NaN` when the column holds a `NaN`.

`Statistics.quantile` throws on a `NaN`, and `Statistics.median` returns `NaN`. The summary reads a `NaN` as an undefined entry, so a percentile of a column that holds one is `NaN`, as the median of that column is. The bias statistic of a one-step evaluation is such a column, because the sample standard deviation of one step is `NaN`. A test portfolio with too few steps gives no entry of its own, because [`portfolio_readings`](@ref) removes it first.

# Arguments

  - `x`: The column.
  - `p`: The probability of the quantile.

# Returns

  - `q::Number`: The quantile of `x` at `p`, or `NaN`.

# Related

  - [`covariance_forecast_summary`](@ref)
"""
function summary_quantile(x::VecNum, p::Number)
    # The `NaN` answered is an element of `x`, so it carries the element type of the data
    # and no type is chosen here.
    i = findfirst(isnan, x)
    return isnothing(i) ? Statistics.quantile(x, p) : x[i]
end
"""
    portfolio_scored_steps(n_valid::VecInt, v::VecNum) -> BitVector

Whether each step of a covariance forecast evaluation has a reading of one test portfolio.

A test portfolio has no reading at an unscored step, nor at a scored step where it holds no active asset, or holds only constant assets that agree with their locations. Its diagnostic is `NaN` there. `NaN` has no other meaning, because [`resolve_forecast_weights`](@ref) refuses a portfolio with an entry that is not finite. Each portfolio has its own mask, so a gap of one portfolio removes no step of another. The mask keeps an infinite diagnostic, which is a defect of the forecast and not a missing reading. A portfolio of constant assets that move has an infinite QLIKE loss. Its standardised return is infinite too, unless its summed return is zero to round-off and thus `NaN`, so its two series can count different steps. [`covariance_forecast_summary`](@ref), [`covariance_forecast_comparison`](@ref), [`plot_covariance_calibration`](@ref) and [`plot_covariance_qlike`](@ref) read the mask.

# Arguments

  - `n_valid`: The number of scored assets at each step.
  - `v`: The standardised return or the QLIKE loss of the portfolio, one entry per step.

# Returns

  - `k::BitVector`: One entry per step, `true` where the portfolio has a reading.

# Related

  - [`portfolio_readings`](@ref)
  - [`portfolio_step_statistic`](@ref)
  - [`covariance_forecast_step`](@ref)
"""
function portfolio_scored_steps(n_valid::VecInt, v::VecNum)
    return (n_valid .> 0) .& .!isnan.(v)
end
"""
    portfolio_readings(x::VecNum, n::VecInt, least::Integer)

Select the entries of the test portfolios that have enough steps for a statistic.

A median or a percentile over the portfolios reads the selected entries. The selection reads the number of steps and not the value, so a `NaN` that comes from an infinite diagnostic stays in the result. When no portfolio has enough steps, the function returns all the entries, which are then `NaN`. The median is then `NaN` only where no portfolio has enough steps, or where a diagnostic is a defect.

# Arguments

  - `x`: The statistic of each test portfolio.
  - `n`: The number of steps with a reading of each test portfolio.
  - `least`: The number of steps that the statistic needs, `2` for a sample standard deviation and `1` for a mean.

# Returns

  - `y::VecNum`: The selected entries.

# Related

  - [`portfolio_scored_steps`](@ref)
  - [`portfolio_step_statistic`](@ref)
  - [`summary_quantile`](@ref)
"""
function portfolio_readings(x::VecNum, n::VecInt, least::Integer)
    enough = n .>= least
    return x[any(enough) ? enough : .!enough]
end
"""
    portfolio_step_statistic(f, n_valid::VecInt, V::MatNum, least::Integer)

Take a statistic over the steps of each test portfolio, and select the portfolios that have a reading.

# Algorithm

 1. For each column of `V`, find the steps `ks` that have a reading of the portfolio, through [`portfolio_scored_steps`](@ref).
 2. Take `f` of the column over those steps, giving `x`.
 3. Select the portfolios with at least `least` steps, through [`portfolio_readings`](@ref).

# Arguments

  - `f`: The statistic, called as `f(A; dims = 1)`, such as `Statistics.std` or `Statistics.mean`.
  - `n_valid`: The number of scored assets at each step.
  - `V`: The diagnostic of each test portfolio, `steps × portfolios`.
  - `least`: The number of steps that `f` needs.

# Returns

  - `y::VecNum`: The statistic of each selected portfolio.

# Related

  - [`covariance_forecast_summary`](@ref)
  - [`portfolio_scored_steps`](@ref)
  - [`portfolio_readings`](@ref)
"""
function portfolio_step_statistic(f, n_valid::VecInt, V::MatNum, least::Integer)
    ks = [findall(portfolio_scored_steps(n_valid, view(V, :, j))) for j in axes(V, 2)]
    # The reduction over `dims = 1` of one column adds the entries in the order in which the
    # reduction of the whole matrix adds them, so a portfolio with no gap keeps its bits.
    x = [only(f(view(V, ks[j], j:j); dims = 1)) for j in axes(V, 2)]
    return portfolio_readings(x, length.(ks), least)
end
"""
    covariance_forecast_names(names::Nothing, n::Integer)
    covariance_forecast_names(names::AbstractVector, n::Integer)

Name each covariance forecast evaluation of a summary or of a figure.

[`covariance_forecast_summary`](@ref) and the comparison figures of [`plot_covariance_calibration`](@ref), [`plot_covariance_qlike`](@ref) and [`plot_covariance_exceedance`](@ref) read the names from this function. So a figure labels each evaluation with the name that the summary gives it. `nothing` gives `"forecast_1"`, `"forecast_2"`, and so on.

# Arguments

  - `names`: A name per evaluation, or `nothing`.
  - `n`: The number of evaluations.

# Validation

  - `names` has `n` entries when given. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `nms::AbstractVector`: One name per evaluation.

# Related

  - [`covariance_forecast_summary`](@ref)
  - [`plot_covariance_calibration`](@ref)
"""
function covariance_forecast_names(::Nothing, n::Integer)
    return ["forecast_$(i)" for i in 1:n]
end
function covariance_forecast_names(names::AbstractVector, n::Integer)
    @argcheck(length(names) == n,
              DimensionMismatch("`names` has $(length(names)) entries and `cfers` $(n) evaluations."))
    return names
end
"""
    covariance_diagonal_mean(cfer::CovarianceForecastEvaluationResult)

Mean of the diagonal ratio over the assets of each step that have one, of a covariance forecast evaluation.

The diagonal ratio of an asset that a step does not score is `NaN`, so the mean reads the other entries of the row. A step with no scored asset has no such entry, and its mean is `NaN`. An asset with a forecast variance of zero that moves has a ratio of `Inf`, and so has the mean. [`covariance_forecast_summary`](@ref) reads the mean of the scored steps, and [`plot_covariance_calibration`](@ref) reads its rolling form.

# Arguments

  - `cfer`: The evaluation, from [`covariance_forecast_evaluation`](@ref).

# Returns

  - `dbar::VecNum`: The mean of the diagonal ratio, one entry per step.

# Related

  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`covariance_forecast_summary`](@ref)
  - [`plot_covariance_calibration`](@ref)
"""
function covariance_diagonal_mean(cfer::CovarianceForecastEvaluationResult)
    d = cfer.diagonal_ratio
    return [Statistics.mean(filter(!isnan, view(d, t, :))) for t in axes(d, 1)]
end
"""
    covariance_exceedance(cfer::CovarianceForecastEvaluationResult, q::Real)

Whether the Mahalanobis statistic of each step of a covariance forecast evaluation exceeds the chi-squared quantile of level `q`.

The Mahalanobis statistic of a step is its ratio times its degrees of freedom, which [`target_dof`](@ref) finds from the target, the count of scored assets and the horizon. Under a Gaussian null with no gap in the test window it is chi-squared on those degrees of freedom, so it exceeds the quantile at a rate of ``1 - q``. [`covariance_forecast_summary`](@ref) reads the mean over the scored steps, and [`plot_covariance_exceedance`](@ref) reads its rolling form.

# Mathematical definition

```math
\\begin{align}
e_t &= \\mathbb{1}\\left[\\nu_t\\, m_t > \\chi^2_{\\nu_t}(q)\\right]\\,, \\quad \\nu_t = \\operatorname{dof}(N_t, h_t)\\,.
\\end{align}
```

Where:

  - ``e_t``: Exceedance indicator of step ``t``.
  - ``\\nu_t``: Degrees of freedom of the Mahalanobis statistic of step ``t`` under a Gaussian null.
  - ``m_t``: Mahalanobis ratio of step ``t``.
  - ``\\chi^2_{\\nu}(q)``: Quantile at level ``q`` of the chi-squared distribution with ``\\nu`` degrees of freedom.
  - ``N_t``: Number of scored assets at step ``t``.
  - $(math_dict[:h_step])

# Arguments

  - `cfer`: The evaluation, from [`covariance_forecast_evaluation`](@ref).
  - `q`: The confidence level of the quantile.

# Returns

  - `e::VecNum`: One entry per step, `1` where the statistic exceeds the quantile, `0` where it does not, and `NaN` at a step with no scored asset.

# Related

  - [`target_dof`](@ref)
  - [`covariance_forecast_summary`](@ref)
  - [`plot_covariance_exceedance`](@ref)
"""
function covariance_exceedance(cfer::CovarianceForecastEvaluationResult, q::Real)
    # An unscored step carries a `NaN` ratio, and that `NaN` is its indicator, so the copy
    # keeps it and the scored steps are written over.
    e = copy(cfer.mahalanobis_ratio)
    k = findall(>(0), cfer.n_valid)
    @views begin
        nu = target_dof.(Ref(cfer.target), cfer.n_valid[k], cfer.horizon[k])
        thr = Distributions.quantile.(Distributions.Chisq.(nu), q)
        e[k] .= ifelse.(nu .* e[k] .> thr, one(eltype(e)), zero(eltype(e)))
    end
    return e
end
"""
$(DocStringExtensions.TYPEDEF)

The Diebold–Mariano–West comparison of two covariance forecasts, one row per loss.

`CovarianceForecastComparisonResult` is what [`covariance_forecast_comparison`](@ref) returns. Each column has one entry per loss compared. The losses are the whole-matrix QLIKE, the Frobenius loss, and the portfolio QLIKE of each test portfolio. A positive mean difference says that the first forecast lost more. The t-statistic, the p-value and the interval come from the Mean Test of the comparison, so read the p-value or the interval to judge the evidence: the t-statistic of [`WildBootstrapMeanTest`](@ref) is not on the scale of the normal law.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CovarianceForecastComparisonResult(
        names, mean_difference, t_stat, p_value, mean_ci_lb, mean_ci_ub, n_steps
    ) -> CovarianceForecastComparisonResult

Arguments correspond to the struct's fields, in the order they are declared. [`covariance_forecast_comparison`](@ref) builds the type, and a caller reads it. The type has no keyword constructor, and it validates nothing.

# Related

  - [`covariance_forecast_comparison`](@ref)
  - [`CovarianceForecastEvaluationResult`](@ref)
"""
@concrete struct CovarianceForecastComparisonResult <: AbstractResult
    """
    Name of each loss compared: `"qlike"`, `"frobenius"`, then `"portfolio_qlike_k"` for each test portfolio `k`.
    """
    names
    """
    Mean over the steps of the loss of the first forecast less that of the second. One entry per loss.
    """
    mean_difference
    """
    t-statistic of the mean difference, the mean over its long-run standard error. One entry per loss.
    """
    t_stat
    """
    Two-sided p-value of the t-statistic under equal expected loss, against the law that the Mean Test reads. One entry per loss.
    """
    p_value
    """
    Lower bound of the confidence interval of the mean difference, at the level that the Mean Test sets. One entry per loss.
    """
    mean_ci_lb
    """
    Upper bound of the confidence interval of the mean difference, at the level that the Mean Test sets. One entry per loss.
    """
    mean_ci_ub
    """
    Number of steps compared, the steps that both evaluations scored. The loss of a test portfolio reads fewer steps when the portfolio has no reading at some of them.
    """
    n_steps
end
"""
    covariance_forecast_comparison(a::CovarianceForecastEvaluationResult, b::CovarianceForecastEvaluationResult;
                                mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())
        -> CovarianceForecastComparisonResult

Test whether two covariance forecasts differ in expected loss, one test per loss.

The level of a loss on a proxy is not a calibration reading, so two mean losses side by side do not say which forecast is better. The comparison tests the difference of the losses instead. For each loss the per-step difference is a series, and the Mean Test `mt` compares its mean with zero through a long-run standard error. A step that either evaluation did not score has no loss. It is missing from the series, and the lag between two steps is their distance in the walk-forward, as [`loss_difference_test`](@ref) states. A step at which a test portfolio has no reading on either side is missing from the series of that portfolio alone.

# Mathematical definition

```math
\\begin{align}
\\delta_t &= L^{A}_t - L^{B}_t\\,, \\quad t \\in \\mathcal{T}\\,, \\\\
\\bar{\\delta} &= \\frac{1}{M} \\sum_{t \\in \\mathcal{T}} \\delta_t\\,, \\\\
t_{\\delta} &= \\frac{\\bar{\\delta}}{s_{\\delta}}\\,.
\\end{align}
```

Where:

  - ``\\delta_t``: Difference of the losses of forecasts ``A`` and ``B`` at step ``t``.
  - ``L^{A}_t``, ``L^{B}_t``: Loss of forecast ``A`` and of forecast ``B`` at step ``t``.
  - ``\\mathcal{T}``: The steps that both evaluations scored. For the loss of a test portfolio, the steps at which the portfolio also has a reading in both.
  - $(math_dict[:M_steps]) Here it counts the steps in ``\\mathcal{T}``.
  - ``\\bar{\\delta}``: Mean loss difference over the walk-forward.
  - ``s_{\\delta}``: Long-run standard error of ``\\bar{\\delta}``, which the Mean Test `mt` defines.
  - ``t_{\\delta}``: t-statistic of the difference. The p-value and the interval of `mt` read it.

Section 1.1 of [dieboldmariano1995](@cite) states the test of equal expected loss as a test of the mean of the loss difference against zero. Its rule takes ``k - 1`` lags under the uniform window for a forecast ``k`` entries of the loss series ahead. One step of a walk-forward is one entry, and the test windows do not overlap, so the rule takes zero lags. [`OverlapMeanTest`](@ref) gives that statistic, with the divisor and the Student law that its `law` sets.

The rule of zero lags holds only when the differences of two steps are uncorrelated. Two steps can share training rows, and the losses of a covariance forecast cluster with the volatility, so the differences can be correlated over many steps. A fixed number of Bartlett lags does not repair that: the Bartlett weight of a lag is below one, so at a fixed number of lags the estimate does not converge to the long-run variance. The default [`WildBootstrapMeanTest`](@ref) reads the dependence at every lag up to a bandwidth that is a fixed fraction of the span of the steps. It reads the p-value off a wild bootstrap of the statistic, so a change of the volatility over time does not move the level of the test.

Under equal expected loss, the law that `mt` reads is the null law of ``t_{\\delta}`` when the estimates that the forecasts read do not move its variance. Theorem 4.1(a) of [west1996](@cite) states two such cases: the steps are few next to the rows of the first training window, or the expected gradient of the loss difference in the estimates is zero. Otherwise Theorem 4.1(b) of [west1996](@cite) adds terms to the variance, and ``s_{\\delta}`` omits them. [west1996](@cite) states the theorem for a training window that grows, and Footnote 3 sends the rolling window to an earlier version of that work. A positive value says that forecast ``A`` lost more than forecast ``B``.

Two degenerate differences have a stated answer:

  - Two identical forecasts have ``\\bar{\\delta} = 0`` and no long-run variance, so their t-statistic, p-value and interval are `NaN`.
  - A step that both evaluations scored and whose loss is not finite makes the mean difference of that loss not finite, and its test `NaN`. A `NaN` loss of a test portfolio is a missing reading and not such a step. A portfolio with no step in ``\\mathcal{T}`` has a `NaN` mean difference.

# Arguments

  - `a`: The first evaluation.
  - `b`: The second evaluation.
  - `mt`: The Mean Test of the loss difference. Each step is one entry of the series, so the test reads a window of one.

# Validation

  - `a.dates == b.dates` and `a.horizon == b.horizon`. An `ArgumentError` is thrown otherwise, because a per-step difference needs the same steps on both sides.
  - `a.x_src == b.x_src`. An `ArgumentError` is thrown otherwise, because a forecast of `X - B` and a forecast of `X` are scored on different returns, so their losses do not compare.
  - `a` and `b` carry the same number of test portfolios. A `DimensionMismatch` is thrown otherwise.
  - At least one step is scored by both evaluations. An `IsEmptyError` is thrown otherwise.

# Returns

  - `cmp::CovarianceForecastComparisonResult`: One row per loss.

# Related

  - [`CovarianceForecastComparisonResult`](@ref)
  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
  - [`covariance_forecast_summary`](@ref)
  - [`WildBootstrapMeanTest`](@ref)
  - [`OverlapMeanTest`](@ref)
  - [`loss_difference_test`](@ref)
  - [`log_wealth_regret`](@ref)

# References

  - $(ref_dict[:dieboldmariano1995]) Section 1.1.
  - $(ref_dict[:west1996]) Section 2, Theorem 4.1.
  - $(ref_dict[:demetrescu2026robust]) Section 3.1 and Section 4.
"""
function covariance_forecast_comparison(a::CovarianceForecastEvaluationResult,
                                        b::CovarianceForecastEvaluationResult;
                                        mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())
    @argcheck(isequal(a.dates, b.dates) && a.horizon == b.horizon,
              ArgumentError("the two evaluations do not share their steps: a comparison reads a per-step loss difference, so both must be run over one walk-forward, with the same dates and the same horizon at every step. Run both forecasts through `covariance_forecast_evaluation` with the same `rd` and `cv`."))
    @argcheck(a.x_src == b.x_src,
              ArgumentError("the two evaluations read different returns: one has `x_src = $(source_label(a.x_src))` and the other `x_src = $(source_label(b.x_src))`, so one scored its forecast on `X - B` and the other on `X`, and their losses do not compare. Run both forecasts through `covariance_forecast_evaluation` with the same `x_src`."))
    P = size(a.portfolio_qlike, 2)
    @argcheck(size(b.portfolio_qlike, 2) == P,
              DimensionMismatch("the first evaluation carries $(P) test portfolio(s) and the second $(size(b.portfolio_qlike, 2)); hand both the same `w`."))
    k = (a.n_valid .> 0) .& (b.n_valid .> 0)
    M = count(k)
    @argcheck(M > 0,
              IsEmptyError("the two evaluations share no scored step: at every step one of them had no asset to score, so there is no loss difference to test."))
    names = vcat(["qlike", "frobenius"], ["portfolio_qlike_$(j)" for j in 1:P])
    series = vcat([a.qlike .- b.qlike, a.frobenius .- b.frobenius],
                  [view(a.portfolio_qlike, :, j) .- view(b.portfolio_qlike, :, j)
                   for j in 1:P])
    # A portfolio with no reading at a step has no loss there, so each portfolio series
    # has a mask of its own (#3138).
    ks = vcat([k, k],
              [portfolio_scored_steps(a.n_valid, view(a.portfolio_qlike, :, j)) .&
               portfolio_scored_steps(b.n_valid, view(b.portfolio_qlike, :, j))
               for j in 1:P])
    md = [Statistics.mean(view(series[i], ks[i])) for i in eachindex(series, ks)]
    rng = mean_test_rng(mt)
    res = [loss_difference_test(mt, series[i], ks[i], rng) for i in eachindex(series, ks)]
    return CovarianceForecastComparisonResult(names, md, [r.t_stat for r in res],
                                              [r.p_value for r in res],
                                              [r.mean_ci_lb for r in res],
                                              [r.mean_ci_ub for r in res], M)
end
"""
    loss_difference_test(mt::AbstractMeanTestEstimator, d::VecNum, k::AbstractVector{Bool}, rng)
        -> MeanTestResult

Return the Mean Test of a loss difference against zero, over the entries that both sides scored.

[`covariance_forecast_comparison`](@ref) and [`log_wealth_regret`](@ref) call it, so the two comparisons read one test. An entry outside `k` is one that a side did not score. It is missing, so it is in no pair, and the lag between two entries is their distance in the series, not in the subsequence of the scored entries. An entry inside `k` has a loss on both sides. A scored entry that is not finite is a defect of the data and not a missing entry, so the test answers `NaN`, as the mean of the difference does.

One entry is one step of a walk-forward, or one row of a return series, and two steps do not share a test row. So the data of one entry spans one entry, and the test reads a `window` of one.

# Arguments

  - `mt`: The Mean Test.
  - `d`: The loss difference, one entry per step.
  - `k`: Whether both sides scored each step, one entry per entry of `d`.
  - `rng`: The generator of [`mean_test_rng`](@ref).

# Returns

  - `res::MeanTestResult`: The answer of the Mean Test, as [`mean_test`](@ref) returns it, see [`MeanTestResult`](@ref).

# Related

  - [`mean_test`](@ref)
  - [`covariance_forecast_comparison`](@ref)
  - [`log_wealth_regret`](@ref)
"""
function loss_difference_test(mt::AbstractMeanTestEstimator, d::VecNum,
                              k::AbstractVector{Bool}, rng)
    Tm = real(eltype(d))
    if any(t -> k[t] && !isfinite(d[t]), eachindex(d, k))
        nan = typeof(sqrt(one(Tm)))(NaN)
        return MeanTestResult(nan, nan, nan, nan)
    end
    return mean_test(mt, ifelse.(k, d, Tm(NaN)), 1, rng)
end
"""
$(DocStringExtensions.TYPEDEF)

The portfolio diagnostics of the stored forecasts of an evaluation, scored again on a new test portfolio by [`covariance_forecast_portfolio`](@ref).

Each matrix holds one row for each step of the evaluation and one column for each test portfolio, as the two portfolio fields of a [`CovarianceForecastEvaluationResult`](@ref) do.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CovarianceForecastPortfolioResult(standardised_return::MatNum, portfolio_qlike::MatNum)
    CovarianceForecastPortfolioResult(; standardised_return::MatNum, portfolio_qlike::MatNum)

The positional constructor checks the values. The keyword constructor takes each field by name, with no default, and calls it.

## Validation

  - `standardised_return` and `portfolio_qlike` have the same size, `steps × portfolios`. Otherwise, the constructor raises a `DimensionMismatch`.
  - The keyword constructor refuses a value that is not a matrix of numbers with a `TypeError`. The positional constructor checks only two matrices: the generic positional method that `@concrete` adds takes values of any other type, such as two vectors, with no check.

# Related

  - [`covariance_forecast_portfolio`](@ref)
  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`CovarianceForecastStepResult`](@ref)
"""
@concrete struct CovarianceForecastPortfolioResult <: AbstractResult
    """
    Standardised return of each test portfolio at each step, `steps × portfolios`.
    """
    standardised_return
    """
    QLIKE loss of the variance of each test portfolio at each step, `steps × portfolios`.
    """
    portfolio_qlike
    function CovarianceForecastPortfolioResult(standardised_return::MatNum,
                                               portfolio_qlike::MatNum)
        @argcheck(size(standardised_return) == size(portfolio_qlike),
                  DimensionMismatch("standardised_return and portfolio_qlike hold one row for each step and one column for each test portfolio, so `size(standardised_return) == size(portfolio_qlike)` must hold.\nsize(standardised_return) => $(size(standardised_return))\nsize(portfolio_qlike) => $(size(portfolio_qlike))"))
        return new{typeof(standardised_return), typeof(portfolio_qlike)}(standardised_return,
                                                                         portfolio_qlike)
    end
end
function CovarianceForecastPortfolioResult(; standardised_return::MatNum,
                                           portfolio_qlike::MatNum)::CovarianceForecastPortfolioResult
    return CovarianceForecastPortfolioResult(standardised_return, portfolio_qlike)
end
"""
    covariance_forecast_portfolio(cfer::CovarianceForecastEvaluationResult, rd::ReturnsResult,
                                  w::Option{<:VecNum_VecVecNum}) -> CovarianceForecastPortfolioResult

Score the stored forecasts of an evaluation again, on a new test portfolio.

With `store_forecasts = true` the Result holds the forecast of every step and the location that the forecast was centred on, so this verb scores a new portfolio without a new run of the loop. The own `w` of the evaluation reproduces its columns.

The test rows are read in the frame of the evaluation, `cfer.x_src`, because a forecast of `X - B` is scored on the rows of `X - B`. The verb takes no `x_src` of its own, so it cannot score the forecasts of one frame on the rows of another.

# Algorithm

 1. Drop the observations with a gap in a Shared Series with [`shared_series_view`](@ref) under `cfer.x_src`, as the evaluation dropped them before it split the folds.
 2. Read the returns in the frame of the evaluation with [`benchmark_relative_returns`](@ref) under `cfer.x_src`, giving `X`.
 3. For each step, read the stored forecast and location, and the test rows `X[cfer.test_idx[i], :]`.
 4. Score them on `w` with the target and the Constant Series Rule of the evaluation, through [`covariance_forecast_step`](@ref).
 5. Put the standardised returns and the portfolio QLIKE losses of the step in its row of each matrix.

# Arguments

  - `cfer`: The evaluation, run with `store_forecasts = true`.
  - $(arg_dict[:rd]) It must be the returns data that the evaluation ran on, because each step reads its rows through `cfer.test_idx`, which counts the observations that the evaluation kept.
  - `w`: The test portfolios on the full universe, as [`covariance_forecast_evaluation`](@ref) takes them.

# Validation

  - `cfer.sigma` is not `nothing`. An `ArgumentError` is thrown otherwise, which names `store_forecasts`.
  - `rd.X` is not `nothing`. An `IsNothingError` is thrown otherwise.
  - The rules of [`shared_series_view`](@ref) and of [`benchmark_relative_returns`](@ref) under `cfer.x_src`.

# Returns

  - `proj::CovarianceForecastPortfolioResult`: `standardised_return` and `portfolio_qlike`, each `steps × portfolios`.

# Related

  - [`covariance_forecast_evaluation`](@ref)
  - [`CovarianceForecastEvaluationResult`](@ref)
  - [`covariance_forecast_step`](@ref)
  - [`shared_series_view`](@ref)
  - [`benchmark_relative_returns`](@ref)
"""
function covariance_forecast_portfolio(cfer::CovarianceForecastEvaluationResult,
                                       rd::ReturnsResult, w::Option{<:VecNum_VecVecNum})
    @argcheck(!isnothing(cfer.sigma),
              ArgumentError("the evaluation holds no forecasts to re-project: run `covariance_forecast_evaluation` with `store_forecasts = true`, which keeps every step's forecast and the location it was centred on."))
    @argcheck(!isnothing(rd.X), IsNothingError("rd.X cannot be nothing"))
    # `cfer.test_idx` counts the observations that the evaluation kept, so the verb drops the
    # same gaps of a Shared Series before it indexes.
    X = benchmark_relative_returns(shared_series_view(rd, cfer.x_src, false), cfer.x_src)
    steps = [covariance_forecast_step(cfer.sigma[i], view(X, cfer.test_idx[i], :),
                                      cfer.location[i], w, cfer.target;
                                      constant = cfer.constant)
             for i in eachindex(cfer.sigma)]
    P = length(steps[1].standardised_return)
    b = Matrix{eltype(steps[1].standardised_return)}(undef, length(steps), P)
    pq = Matrix{eltype(steps[1].portfolio_qlike)}(undef, length(steps), P)
    for (i, s) in enumerate(steps)
        b[i, :] .= s.standardised_return
        pq[i, :] .= s.portfolio_qlike
    end
    return CovarianceForecastPortfolioResult(b, pq)
end

export DegreesOfFreedomStepWeighting, EqualStepWeighting, covariance_forecast_summary,
       CovarianceForecastSummaryResult, covariance_forecast_comparison,
       CovarianceForecastComparisonResult, covariance_forecast_portfolio,
       CovarianceForecastPortfolioResult
public AbstractStepWeighting, covariance_step_weights
