"""
    exposure_forward_mean_return(R::MatNum, horizon::Integer)

Return the forward mean asset return of every observation but the last `horizon` of them.

The information coefficient scores an exposure against what the asset earned after the exposure was known, and this verb builds that target. An observation whose forward window carries no finite return gets `NaN`, and the verb averages a window that is part finite over the finite part alone.

# Mathematical definition

```math
\\begin{align}
y_{ti} &= \\frac{1}{|\\mathcal{H}_{ti}|} \\sum_{h \\in \\mathcal{H}_{ti}} r_{t+h,i}\\,.
\\end{align}
```

Where:

  - ``y_{ti}``: Forward mean return of asset ``i`` at observation ``t``, `NaN` when ``\\mathcal{H}_{ti}`` is empty.
  - ``r_{ti}``: Return of asset ``i`` at observation ``t``.
  - ``\\mathcal{H}_{ti}``: The offsets ``1 \\le h \\le H`` at which ``r_{t+h,i}`` is finite.
  - ``H``: Forward window, in observations.

# Arguments

  - `R`: Asset return history `observations × assets`.
  - `horizon`: Forward window, in observations.

# Validation

  - `size(R, 1) > horizon`.

# Returns

  - `y::MatNum`: Forward mean return `(observations - horizon) × assets`. Row `t` averages the returns of observations `t + 1` to `t + horizon`.

# Related

  - [`exposure_ic`](@ref)
"""
function exposure_forward_mean_return(R::MatNum, horizon::Integer)
    T, N = size(R)
    @argcheck(T > horizon,
              DimensionMismatch("R ($T observations) must carry more observations than horizon ($horizon)"))
    Tf = real(eltype(R))
    P = T - horizon
    y = Matrix{Tf}(undef, P, N)
    for i in 1:N, t in 1:P
        s = zero(Tf)
        c = 0
        for h in 1:horizon
            v = R[t + h, i]
            if isfinite(v)
                s += Tf(v)
                c += 1
            end
        end
        y[t, i] = c > 0 ? s / c : Tf(NaN)
    end
    return y
end
"""
    exposure_ic(B::Arr3Num, R::MatNum, w::Option{<:MatNum} = nothing;
                horizon::Integer = 1, rank::Bool = true,
                ties::Symbol = :average) -> Matrix{<:Real}
    exposure_ic(csfm::CrossSectionalFactorModel, rd::Option{<:ReturnsResult} = nothing;
                horizon::Integer = 1, rank::Bool = true, reduced::Bool = false,
                ties::Symbol = :average) -> FactorDiagnosticResult

Return the information coefficient of every factor exposure, one row per pair of observations.

The information coefficient is the cross-sectional correlation between the exposure known at an observation and the mean asset return over the observations that follow it. It scores the exposure as a forecast of the return.

A risk factor with an information coefficient near zero is not a bad risk factor. The purpose of a risk factor is to explain the covariance and not to predict the mean, so read [`exposure_stability`](@ref) and the variance the factor contributes before you judge one, and never the information coefficient alone.

The block method reads `rw` for the weights of the Pearson form, and answers on the raw factor axis. `reduced` maps the exposures through the family re-basis of the block first, and then the answer is on the reduced axis. Without `rd`, it reconstructs the asset returns as ``\\mathbf{B}_{t-\\ell} \\boldsymbol{f}_{t} + \\boldsymbol{\\varepsilon}_{t}``. The reconstruction reads every factor of an asset, so an exposure that is not finite on one factor makes the return of that asset `NaN`, and the asset leaves the score of every factor. One sparse factor can thus blank the coefficient of every other factor. With `rd`, the method scores each factor against the asset returns `rd.X` on the rows of the block, so each factor reads every asset whose own exposure and forward return are finite. The form with `rd` reads no fit, and it scores the first ``\\ell - 1`` rows of the block too, which the reconstruction trims. On every cell that the fit regressed, the reconstruction gives back `rd.X`, the part the observed factors carry included, unless the [`CrossSectionalFactorPrior`](@ref) read named net returns under its `lx`. So the two forms read the same return wherever the reconstruction is finite, and they differ only by the assets that the reconstruction loses.

# Mathematical definition

```math
\\begin{align}
\\mathrm{IC}_{tk} &= \\rho \\left( \\mathbf{B}_{t \\cdot k}, \\boldsymbol{y}_{t}, \\boldsymbol{u}_{t} \\right)\\,.
\\end{align}
```

Where:

  - ``\\mathrm{IC}_{tk}``: Information coefficient of factor ``k`` at observation ``t``.
  - $(math_dict[:B_tk_cs])
  - ``\\boldsymbol{y}_{t}``: Forward mean asset return of observation ``t``, over the finite returns of the ``H`` observations that follow it. [`exposure_forward_mean_return`](@ref) defines it.
  - $(math_dict[:u_t_cs])
  - ``\\rho``: The rank correlation of [`cross_sectional_spearman_correlation`](@ref) when `rank`, which reads no weight, and the weighted correlation of [`cross_sectional_weighted_correlation`](@ref) otherwise.
  - ``H``: Forward window, in observations.

A one-hot exposure, such as an industry, is a block of `0` and a block of `1`, so every asset of it is in a tie. Under the default `ties = :average`, its rank coefficient compares the forward returns of the two blocks. Under `ties = :ordinal`, the order of the assets inside each block sets most of it.

# Algorithm

 1. Resolve the weight history with [`cross_sectional_exposure_weights`](@ref).
 2. Build the forward mean return with [`exposure_forward_mean_return`](@ref).
 3. Correlate each exposure against it, one observation at a time, with [`cross_sectional_spearman_correlation`](@ref) when `rank` and [`cross_sectional_weighted_correlation`](@ref) otherwise.

# Arguments

  - `B`: Exposure history `assets × factors × observations`, unlagged.
  - `R`: Asset return history `observations × assets`, on the observation axis of `B`.
  - `w`: Cross-sectional weight history `observations × assets`, or `nothing` for equal weights. The rank form reads no weights.
  - `horizon`: Forward window, in observations.
  - `rank`: Take the rank correlation when `true`, and the weighted correlation otherwise.
  - `csfm`: A cross-sectional factor model block.
  - $(arg_dict[:cs_ic_rd]) [`exposure_ic_returns`](@ref) takes the rows of the block from it.
  - `reduced`: Map the exposures through the family re-basis of the block before the correlation.
  - $(arg_dict[:cross_sectional_ties]) The weighted correlation reads no rank, so it ignores `ties`.

# Validation

  - `!isempty(B)`.
  - `size(R) == (size(B, 3), size(B, 1))`.
  - `horizon >= 1` and `size(B, 3) > horizon`.
  - `csfm.Ms` is not `nothing`, and without `rd` neither is `csfm.csr`. Otherwise the verb raises an `IsNothingError` that names the field.
  - With `rd`, the rules of [`exposure_ic_returns`](@ref).
  - The rules of [`cross_sectional_ranks`](@ref), when `rank`.

# Returns

  - `ic::Matrix{<:Real}`: `(observations - horizon) × factors`, on the method over histories. Row `t` scores the exposures of observation `t` against the returns that follow it.
  - `r::FactorDiagnosticResult`: On the block method, the same matrix in `X`, with the names and the family labels of its factor axis: the raw axis, or under `reduced` the whole reduced axis that [`cross_sectional_diagnostic_factor_names`](@ref) maps with two arguments. With `rd`, its rows are the rows of the block. Without it, they start at row ``\\max(1, \\ell)`` of the block, as [`exposure_ic_data`](@ref) states. The block method returned the bare matrix in earlier releases, so a caller that indexed it now reads `r.X`.

# Related

  - [`exposure_ic_summary`](@ref)
  - [`exposure_forward_mean_return`](@ref)
  - [`cross_sectional_spearman_correlation`](@ref)
  - [`cross_sectional_weighted_correlation`](@ref)
  - [`exposure_stability`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function exposure_ic(B::Arr3Num, R::MatNum, w::Option{<:MatNum} = nothing;
                     horizon::Integer = 1, rank::Bool = true, ties::Symbol = :average)
    u = cross_sectional_exposure_weights(B, w)
    N, K, T = size(B)
    @argcheck(size(R, 1) == T && size(R, 2) == N,
              DimensionMismatch("R ($(size(R, 1))×$(size(R, 2))) must match B ($N assets, $T observations)"))
    @argcheck(horizon >= 1, DomainError(horizon, "horizon must be >= 1"))
    y = exposure_forward_mean_return(R, horizon)
    Tf = typeof(sqrt(one(promote_type(real(eltype(B)), real(eltype(y)), real(eltype(u))))))
    P = T - horizon
    ic = Matrix{Tf}(undef, P, K)
    for k in 1:K, t in 1:P
        a = view(B, :, k, t)
        b = view(y, t, :)
        ic[t, k] = if rank
            Tf(cross_sectional_spearman_correlation(a, b; ties = ties))
        else
            Tf(cross_sectional_weighted_correlation(a, b, view(u, t, :)))
        end
    end
    return ic
end
function exposure_ic(csfm::CrossSectionalFactorModel, rd::Option{<:ReturnsResult} = nothing;
                     horizon::Integer = 1, rank::Bool = true, reduced::Bool = false,
                     ties::Symbol = :average)
    B, R, w = exposure_ic_data(csfm, rd, reduced)
    ic = exposure_ic(B, R, w; horizon = horizon, rank = rank, ties = ties)
    if reduced
        return FactorDiagnosticResult(ic,
                                      cross_sectional_diagnostic_factor_names(csfm.fcb,
                                                                              csfm.nf),
                                      cross_sectional_diagnostic_factor_names(csfm.fcb,
                                                                              csfm.fam),
                                      (2,))
    end
    return FactorDiagnosticResult(ic, csfm.nf, csfm.fam, (2,))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the summary of an information coefficient series per factor, with the names and the families of the factors.

[`exposure_ic_summary`](@ref) returns it. The method over a [`FactorDiagnosticResult`](@ref) or a block keeps the names and the families of the factor axis. The method over a bare matrix has no labels, so `nf` and `fam` are `nothing`, and a factor is selected by its position. [`port_opt_view`](@ref) selects the factors of the summary by position, by name, or by family with a [`LabelGroup`](@ref). The eight figures of one factor are those of an [`InformationCoefficientSummaryResult`](@ref), as vectors.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExposureInformationCoefficientSummaryResult(mean_ic::VecNum, std_ic::VecNum, ic_ir::VecNum,
                            t_stat::VecNum, p_value::VecNum, mean_ci_lb::VecNum,
                            mean_ci_ub::VecNum, hit_rate::VecNum,
                            nf::Option{<:VecStr}, fam::Option{<:VecStr})
    ExposureInformationCoefficientSummaryResult(; mean_ic::VecNum, std_ic::VecNum, ic_ir::VecNum,
                            t_stat::VecNum, p_value::VecNum, mean_ci_lb::VecNum,
                            mean_ci_ub::VecNum, hit_rate::VecNum,
                            nf::Option{<:VecStr} = nothing,
                            fam::Option{<:VecStr} = nothing)

The positional constructor checks the values. The keyword constructor takes each field by name, with no default but for the two labels, and calls it.

## Validation

  - The eight figures have one length, the number of factors. Otherwise, the constructor raises a `DimensionMismatch`.
  - `nf` and `fam` are each `nothing` or of that length. Otherwise, the constructor raises a `DimensionMismatch`.
  - The rules of [`InformationCoefficientSummaryResult`](@ref), entry by entry: `std_ic` is `NaN` or not negative, `p_value` and `hit_rate` are `NaN` or in ``[0, 1]``, and no lower bound of the interval is above its upper bound. A breach raises a `DomainError`.

# Examples

```jldoctest
julia> s = exposure_ic_summary([0.1 -0.2; 0.3 0.1; 0.2 0.0]; mt = OverlapMeanTest());

julia> (s.mean_ic, s.hit_rate, s.nf)
([0.20000000000000004, -0.03333333333333333], [1.0, 0.3333333333333333], nothing)
```

# Related

  - [`InformationCoefficientSummaryResult`](@ref)

  - [`exposure_ic_summary`](@ref)

  - [`exposure_ic`](@ref)

  - [`FactorDiagnosticResult`](@ref)

  - [`port_opt_view`](@ref)
"""
@concrete struct ExposureInformationCoefficientSummaryResult <: AbstractResult
    """
    Mean of the information coefficient over the observations at which it is finite, one entry per factor.
    """
    mean_ic
    """
    Standard deviation of the information coefficient over the same observations, one entry per factor.
    """
    std_ic
    """
    Information ratio, the mean over the standard deviation, one entry per factor.
    """
    ic_ir
    """
    T-statistic of the mean, with a long-run standard error, one entry per factor.
    """
    t_stat
    """
    Two-sided p-value of the null hypothesis that the mean is zero, one entry per factor.
    """
    p_value
    """
    Lower bound of the confidence interval of the mean at the level of the Mean Test, one entry per factor.
    """
    mean_ci_lb
    """
    Upper bound of the confidence interval of the mean at the level of the Mean Test, one entry per factor.
    """
    mean_ci_ub
    """
    Fraction of the same observations at which the information coefficient is positive, one entry per factor.
    """
    hit_rate
    """
    $(field_dict[:fd_nf])
    """
    nf
    """
    $(field_dict[:fd_fam])
    """
    fam
    function ExposureInformationCoefficientSummaryResult(mean_ic::VecNum, std_ic::VecNum,
                                                         ic_ir::VecNum, t_stat::VecNum,
                                                         p_value::VecNum,
                                                         mean_ci_lb::VecNum,
                                                         mean_ci_ub::VecNum,
                                                         hit_rate::VecNum,
                                                         nf::Option{<:VecStr},
                                                         fam::Option{<:VecStr})
        K = length(mean_ic)
        @argcheck(all(v -> length(v) == K,
                      (std_ic, ic_ir, t_stat, p_value, mean_ci_lb, mean_ci_ub, hit_rate)),
                  DimensionMismatch("the eight figures must each hold one entry per factor, $K entries like mean_ic"))
        @argcheck(all(v -> isnothing(v) || length(v) == K, (nf, fam)),
                  DimensionMismatch("nf and fam must each be nothing or hold one entry per factor, $K entries like mean_ic"))
        assert_ic_summary_values(std_ic, p_value, mean_ci_lb, mean_ci_ub, hit_rate)
        return new{typeof(mean_ic), typeof(std_ic), typeof(ic_ir), typeof(t_stat),
                   typeof(p_value), typeof(mean_ci_lb), typeof(mean_ci_ub),
                   typeof(hit_rate), typeof(nf), typeof(fam)}(mean_ic, std_ic, ic_ir,
                                                              t_stat, p_value, mean_ci_lb,
                                                              mean_ci_ub, hit_rate, nf, fam)
    end
end
function ExposureInformationCoefficientSummaryResult(; mean_ic::VecNum, std_ic::VecNum,
                                                     ic_ir::VecNum, t_stat::VecNum,
                                                     p_value::VecNum, mean_ci_lb::VecNum,
                                                     mean_ci_ub::VecNum, hit_rate::VecNum,
                                                     nf::Option{<:VecStr} = nothing,
                                                     fam::Option{<:VecStr} = nothing)::ExposureInformationCoefficientSummaryResult
    return ExposureInformationCoefficientSummaryResult(mean_ic, std_ic, ic_ir, t_stat,
                                                       p_value, mean_ci_lb, mean_ci_ub,
                                                       hit_rate, nf, fam)
end
"""
    port_opt_view(s::ExposureInformationCoefficientSummaryResult, i, args...)

Return a view of an [`ExposureInformationCoefficientSummaryResult`](@ref) that keeps only the factors that `i` selects.

# Algorithm

 1. Cut every field to the selected factors with [`factor_table_fields`](@ref).
 2. Build a new [`ExposureInformationCoefficientSummaryResult`](@ref) from the views.

# Arguments

  - `s`: A summary of an information coefficient series.
  - `i`: The factor index: positions, a range, a `Colon`, a vector of names, or a [`LabelGroup`](@ref).
  - `args...`: Additional positional arguments (ignored).

# Validation

  - The rules of [`factor_axis_positions`](@ref).

# Returns

  - `s::ExposureInformationCoefficientSummaryResult`: The summary of the selected factors.

# Related

  - [`ExposureInformationCoefficientSummaryResult`](@ref)
  - [`factor_table_fields`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(s::ExposureInformationCoefficientSummaryResult, i,
                       args...)::ExposureInformationCoefficientSummaryResult
    return ExposureInformationCoefficientSummaryResult(factor_table_fields(s, i)...)
end
"""
    exposure_ic_summary(ic::MatNum; lags::Integer = 0, window::Real = lags + 1,
                        mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                        assets::Integer = 0) -> ExposureInformationCoefficientSummaryResult
    exposure_ic_summary(ic::FactorDiagnosticResult; lags::Integer = 0,
                        window::Real = lags + 1,
                        mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                        assets::Integer = 0) -> ExposureInformationCoefficientSummaryResult
    exposure_ic_summary(csfm::CrossSectionalFactorModel,
                        rd::Option{<:ReturnsResult} = nothing; horizon::Integer = 1,
                        rank::Bool = true, reduced::Bool = false,
                        ties::Symbol = :average,
                        mt::AbstractMeanTestEstimator = WildBootstrapMeanTest()) -> ExposureInformationCoefficientSummaryResult

Return the summary of an information coefficient series, one entry per factor.

The mean states the average score, the standard deviation states how much the score moves, and their ratio states the score per unit of movement. The t-statistic, the p-value and the confidence interval of the mean state whether the mean is far enough from zero to believe over the observations that carried a score, and the hit rate states how often the score was positive. All eight read the observations that carried a score. An observation whose score is `NaN` is one at which nothing was measured, not a miss, so it is in no denominator here, as it is in none of the library's other summaries. The coverage of the series answers the separate question of how often the series had no score.

The Mean Test `mt` gives the t-statistic, the p-value and the interval, as [`exposure_ic_factor_summary`](@ref) states. The function resolves the generator of the test once, so a seeded test is reproducible and the factors take different draws. [`exposure_ic`](@ref) scores every observation against a window of `horizon` observations, so each row shares returns with the `horizon - 1` rows on each side of it, and the block method derives `lags` as `horizon - 1`. The bare method takes `lags` from the caller. Its default of `0` is the independent case, which is the case of a series scored at a stride of its window. Only [`OverlapMeanTest`](@ref) reads `lags`.

# Mathematical definition

```math
\\begin{align}
\\overline{\\mathrm{IC}}_{k} &= \\frac{1}{|\\mathcal{T}_{k}|} \\sum_{t \\in \\mathcal{T}_{k}} \\mathrm{IC}_{tk}\\,, \\\\
s_{k}^{2} &= \\frac{1}{|\\mathcal{T}_{k}| - 1} \\sum_{t \\in \\mathcal{T}_{k}} \\left( \\mathrm{IC}_{tk} - \\overline{\\mathrm{IC}}_{k} \\right)^{2}\\,, \\\\
\\mathrm{IR}_{k} &= \\frac{\\overline{\\mathrm{IC}}_{k}}{s_{k}}\\,, \\\\
t_{k} &= \\frac{\\overline{\\mathrm{IC}}_{k}}{\\sigma_{k}} \\sqrt{\\left| \\mathcal{T}_{k} \\right|}\\,, \\\\
\\mathrm{hit}_{k} &= \\frac{1}{|\\mathcal{T}_{k}|} \\sum_{t \\in \\mathcal{T}_{k}} \\mathbb{1}\\left[\\mathrm{IC}_{tk} > 0\\right]\\,.
\\end{align}
```

Where:

  - ``\\mathrm{IC}_{tk}``: Information coefficient of factor ``k`` at observation ``t``.
  - ``\\mathcal{T}_{k}``: The observations at which it is finite.
  - ``\\overline{\\mathrm{IC}}_{k}``: Its mean over ``\\mathcal{T}_{k}``.
  - ``s_{k}``: Its standard deviation over ``\\mathcal{T}_{k}``.
  - ``\\mathrm{IR}_{k}``: Its information ratio.
  - ``\\sigma_{k}``: Its long-run standard deviation over ``\\mathcal{T}_{k}``, which the Mean Test `mt` defines.
  - ``t_{k}``: Its t-statistic. The p-value of `mt` reads it.
  - ``\\mathrm{hit}_{k}``: Its hit rate.

# Arguments

  - `ic`: Information coefficient series `pairs × factors`, or the [`FactorDiagnosticResult`](@ref) of [`exposure_ic`](@ref), whose labels the answer keeps.
  - `lags`: Number of rows on each side of a given row whose windows overlap it. It is one less than the number of rows a forward window spans, `horizon - 1` for a series scored at every observation.
  - `window`: Number of rows that one forward window spans, `lags + 1` by default.
  - `mt`: The Mean Test of the t-statistic, the p-value and the interval.
  - $(arg_dict[:ic_assets]) The block method states it from the exposure history.
  - `csfm`: A cross-sectional factor model block.
  - $(arg_dict[:cs_ic_rd]) [`exposure_ic`](@ref) states how each form reads the returns.
  - `horizon`: Forward window, in observations.
  - `rank`: Take the rank correlation when `true`, and the weighted correlation otherwise.
  - `reduced`: Map the exposures through the family re-basis of the block before the correlation.
  - $(arg_dict[:cross_sectional_ties]) The weighted correlation reads no rank, so it ignores `ties`.

# Validation

  - `!isempty(ic)`.
  - The rules of [`resolve_mean_test_window`](@ref).
  - A [`FactorDiagnosticResult`](@ref) is a series `pairs × factors`: `X` is a matrix and `dims == (2,)`. Raises an `ArgumentError`.

# Returns

  - `s::ExposureInformationCoefficientSummaryResult`: The eight figures, each one entry per factor. The method over a matrix gives `nothing` for `nf` and `fam`, and the other two methods give the names and the family labels of the factor axis of the series. The method over a matrix returned a `NamedTuple` of the eight vectors in earlier releases, and a field of the Result has the name of the field of the `NamedTuple`.

# Related

  - [`ExposureInformationCoefficientSummaryResult`](@ref)
  - [`exposure_ic`](@ref)
  - [`exposure_ic_factor_summary`](@ref)
  - [`forecast_factor_correlation`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
  - [`WildBootstrapMeanTest`](@ref)
"""
function exposure_ic_summary(ic::MatNum; lags::Integer = 0, window::Real = lags + 1,
                             mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                             assets::Integer = 0)::ExposureInformationCoefficientSummaryResult
    @argcheck(!isempty(ic), IsEmptyError("ic cannot be empty"))
    resolve_mean_test_window(lags, window)
    P, K = size(ic)
    Tm = real(eltype(ic))
    Ts = typeof(sqrt(one(Tm)))
    mean_ic = Vector{Tm}(undef, K)
    std_ic = Vector{Ts}(undef, K)
    ic_ir = Vector{Ts}(undef, K)
    t_stat = Vector{Ts}(undef, K)
    p_value = Vector{Ts}(undef, K)
    mean_ci_lb = Vector{Ts}(undef, K)
    mean_ci_ub = Vector{Ts}(undef, K)
    hit_rate = Vector{Tm}(undef, K)
    rng = mean_test_rng(mt)
    for k in 1:K
        m = exposure_ic_factor_summary(ic, k; lags = lags, window = window, mt = mt,
                                       rng = rng, assets = assets)
        mean_ic[k] = m.mean_ic
        std_ic[k] = m.std_ic
        ic_ir[k] = m.ic_ir
        t_stat[k] = m.t_stat
        p_value[k] = m.p_value
        mean_ci_lb[k] = m.mean_ci_lb
        mean_ci_ub[k] = m.mean_ci_ub
        hit_rate[k] = m.hit_rate
    end
    return ExposureInformationCoefficientSummaryResult(mean_ic, std_ic, ic_ir, t_stat,
                                                       p_value, mean_ci_lb, mean_ci_ub,
                                                       hit_rate, nothing, nothing)
end
"""
    exposure_ic_factor_summary(ic::MatNum, k::Integer; lags::Integer = 0,
                               window::Real = lags + 1,
                               mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                               rng = mean_test_rng(mt),
                               assets::Integer = 0) -> InformationCoefficientSummaryResult

Return the eight summary numbers of one factor's information coefficient series.

The mean, the standard deviation and the hit rate read the observations at which the coefficient is finite, so an observation with no coefficient is in no denominator and the three agree on their sample. A series with no finite coefficient has no hit rate. The ratio has no answer where either of its two terms has none, and none where the standard deviation is zero. A series that is constant to round-off has a standard deviation of zero, and its t-statistic is `NaN`. A coefficient is a quotient of sums over the assets, and each of its terms has a size of up to one. The round-off of a series of coefficients thus has a size of one, and its count is the number of rows plus `assets`, by [`is_round_off_spread`](@ref). The t-statistic, the p-value and the confidence interval of the mean come from the Mean Test `mt`, and they state whether the mean is far enough from zero to believe over the evidence there was.

[`forecast_ic_summary`](@ref) calls this function too, so a coefficient of a factor exposure and a coefficient of a Return Forecast have the same summary.

# The test reads the dependence of the rows

A coefficient scored against a forward window that is longer than the stride between two scores reads the same returns at consecutive rows. The rows that overlap a given row are the ``L`` on each side of it, where ``L`` is one less than the number of strides a window spans. A persistent ranking of the assets correlates the rows across the overlap. A persistent coefficient correlates them past it too, and a change of the volatility over time changes the law of the statistic. A test that treats the rows as independent then overstates the evidence.

The default [`WildBootstrapMeanTest`](@ref) reads the dependence at every lag up to a bandwidth that is a fixed fraction of the series, and reads the p-value off a wild bootstrap of the statistic. It does not read `lags`. [`OverlapMeanTest`](@ref) reads the overlap alone, at the order `lags`, and compares the statistic with the Student law. At `lags = 0` its statistic is ``\\mathrm{IR} \\sqrt{n}``. The history rule of a Mean Test reads `window`.

The test reads the rows at their positions in `ic`. A row whose coefficient is `NaN` is in no pair, and the lag between two rows is their distance in the series, not in its finite subsequence. A long-run variance that is not positive gives a `NaN` t-statistic and a `NaN` p-value. The function does not clamp it, because a clamped value would report a certainty that the series does not carry.

# Arguments

  - `ic`: Information coefficient series `pairs × factors`.
  - `k`: Position of the factor.
  - `lags`: Number of rows on each side of a given row whose windows overlap it, `0` for independent rows. [`forecast_ic_lags`](@ref) derives it from a window and a stride.
  - `window`: Number of rows that one forward window spans, `lags + 1` by default. [`forecast_ic_window`](@ref) derives it exactly from a window and a stride.
  - `mt`: The Mean Test of the t-statistic, the p-value and the interval.
  - `rng`: The generator of the test. A caller that summarises many series resolves it once with [`mean_test_rng`](@ref), so a seeded test is reproducible and the series take different draws.
  - $(arg_dict[:ic_assets])

# Validation

  - The rules of [`resolve_mean_test_window`](@ref).

# Returns

  - `m::InformationCoefficientSummaryResult`: The eight numbers.

# Related

  - [`InformationCoefficientSummaryResult`](@ref)
  - [`exposure_ic_summary`](@ref)
  - [`forecast_ic_summary`](@ref)
  - [`forecast_ic_lags`](@ref)
  - [`mean_test`](@ref)
  - [`sample_mean_std`](@ref)
  - [`is_round_off_spread`](@ref)
"""
function exposure_ic_factor_summary(ic::MatNum, k::Integer; lags::Integer = 0,
                                    window::Real = lags + 1,
                                    mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                                    rng = mean_test_rng(mt),
                                    assets::Integer = 0)::InformationCoefficientSummaryResult
    w = resolve_mean_test_window(lags, window)
    Tm = real(eltype(ic))
    Ts = typeof(sqrt(one(Tm)))
    # A lazy filter: the sums run over the finite rows in place, with no copy of the column.
    y = view(ic, :, k)
    x = Iterators.filter(isfinite, y)
    n = count(Returns(true), x)
    m, sd = sample_mean_std(x, zero(Tm), n)
    if sd > zero(Ts)
        lo, hi = extrema(x)
        if is_round_off_spread(max(hi - m, m - lo), one(Tm), n + assets)
            # The Mean Test knows the size of the series alone, so it reads the mean in place
            # of each coefficient, and answers as for a constant series.
            sd = zero(Ts)
            y = ifelse.(isfinite.(y), m, y)
        end
    end
    ir = isfinite(m) && isfinite(sd) && sd > zero(Ts) ? m / sd : Ts(NaN)
    res = mean_test(mt, y, w, rng)
    return InformationCoefficientSummaryResult(m, sd, ir, res.t_stat, res.p_value,
                                               res.mean_ci_lb, res.mean_ci_ub,
                                               n > 0 ? Tm(count(>(0), x)) / Tm(n) : Tm(NaN))
end
function exposure_ic_summary(ic::FactorDiagnosticResult; lags::Integer = 0,
                             window::Real = lags + 1,
                             mt::AbstractMeanTestEstimator = WildBootstrapMeanTest(),
                             assets::Integer = 0)::ExposureInformationCoefficientSummaryResult
    @argcheck(ndims(ic.X) == 2 && ic.dims == (2,),
              ArgumentError("exposure_ic_summary reads a series `pairs × factors`, whose factor axis is its second dimension. Got size(ic.X) => $(size(ic.X)) and ic.dims => $(ic.dims)"))
    return rebuild_struct(exposure_ic_summary(ic.X; lags = lags, window = window, mt = mt,
                                              assets = assets),
                          (; nf = ic.nf, fam = ic.fam))
end
function exposure_ic_summary(csfm::CrossSectionalFactorModel,
                             rd::Option{<:ReturnsResult} = nothing; horizon::Integer = 1,
                             rank::Bool = true, reduced::Bool = false,
                             ties::Symbol = :average,
                             mt::AbstractMeanTestEstimator = WildBootstrapMeanTest())::ExposureInformationCoefficientSummaryResult
    return exposure_ic_summary(exposure_ic(csfm, rd; horizon = horizon, rank = rank,
                                           reduced = reduced, ties = ties);
                               lags = horizon - 1, mt = mt, assets = size(csfm.Ms, 1))
end
"""
    exposure_ic_data(csfm::CrossSectionalFactorModel, rd::Nothing, reduced::Bool)
    exposure_ic_data(csfm::CrossSectionalFactorModel, rd::ReturnsResult, reduced::Bool)

Return the exposure history, the asset returns and the regression weights the information coefficient reads off a factor model block.

Without `rd`, the function reconstructs the asset returns from the systematic return of the fit and the residual, because the block carries no asset returns. The reconstruction exists from observation ``\\ell + 1``, so the answer starts at observation ``\\max(1, \\ell)``. The return row of that first observation is `NaN`, and no score reads it, because the information coefficient scores an exposure against the returns that follow it. With `rd`, the function reads the asset returns of the rows of the block off `rd` with [`exposure_ic_returns`](@ref). It reads no fit, so the answer covers every row of the block.

# Algorithm

 1. Refuse a block that carries no exposure history, or without `rd` no cross-sectional fit.
 2. With `rd`, read the returns of the rows of the block, and skip step 3.
 3. Reconstruct the return of each observation as ``\\mathbf{B}_{t-\\ell} \\boldsymbol{f}_{t} + \\boldsymbol{\\varepsilon}_{t}``, and write `NaN` where the lag leaves it undefined. The reconstruction runs on the axis the fit ran on: the exposures on the reduced axis when the block carries a family re-basis, and the factor returns of [`cross_sectional_factor_returns`](@ref), which put the observed factors after the estimated ones. So it gives back the returns of every asset, the part the observed factors carry included. Trim all three histories to the observations from ``\\max(1, \\ell)``.
 4. Map the exposures through the family re-basis when `reduced`.

# Arguments

  - `csfm`: A cross-sectional factor model block.
  - $(arg_dict[:cs_ic_rd])
  - `reduced`: Map the exposures through the family re-basis of the block.

# Validation

  - `csfm.Ms` is not `nothing`. Otherwise the verb raises an `IsNothingError` that names `Ms`.
  - Without `rd`, `csfm.csr` is not `nothing`. Otherwise the verb raises an `IsNothingError` that names `csr`.
  - Without `rd`, `size(csfm.Ms, 3) > csfm.lag`, and the factor returns carry the observation axis of `csfm.Ms` and the factor axis of its reduced exposures.
  - With `rd`, the rules of [`exposure_ic_returns`](@ref).

# Returns

  - `B::Arr3Num`: Exposure history of the observation axis of the answer.
  - `R::MatNum`: Asset returns of the same axis, reconstructed without `rd`.
  - `w::Option{<:MatNum}`: Regression weights of the same axis, or `nothing`.

# Related

  - [`exposure_ic`](@ref)
  - [`exposure_ic_returns`](@ref)
  - [`cross_sectional_regression_lag`](@ref)
  - [`cross_sectional_lagged_rows`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function exposure_ic_data(csfm::CrossSectionalFactorModel, ::Nothing, reduced::Bool)
    return exposure_ic_data(csfm, csfm.Ms, csfm.csr, reduced)
end
function exposure_ic_data(csfm::CrossSectionalFactorModel, rd::ReturnsResult, reduced::Bool)
    Ms = cross_sectional_diagnostic_exposures(csfm)
    R = exposure_ic_returns(csfm.idx, rd.X, size(Ms, 3))
    return exposure_ic_exposures(csfm.fcb, Ms, reduced), R, csfm.rw
end
function exposure_ic_data(::CrossSectionalFactorModel, ::Nothing,
                          ::Option{<:CrossSectionalRegression}, ::Bool)
    return throw(IsNothingError("Ms cannot be nothing: the exposure information coefficient reads the exposure history of the block"))
end
function exposure_ic_data(::CrossSectionalFactorModel, ::Arr3Num, ::Nothing, ::Bool)
    return throw(IsNothingError("csr cannot be nothing: the exposure information coefficient reads the factor returns and the residuals of the block"))
end
function exposure_ic_data(csfm::CrossSectionalFactorModel, Ms::Arr3Num,
                          csr::CrossSectionalRegression, reduced::Bool)
    lag = cross_sectional_regression_lag(csfm.lag)
    T, N = size(Ms, 3), size(Ms, 1)
    @argcheck(T > lag,
              DimensionMismatch("Ms ($T observations) must carry more observations than lag ($lag)"))
    Bd = exposure_ic_exposures(csfm.fcb, Ms, true)
    F = cross_sectional_factor_returns(csfm)
    K = size(Bd, 2)
    @argcheck(size(F, 1) == T && size(F, 2) == K,
              DimensionMismatch("the factor returns ($(size(F, 1))×$(size(F, 2))) must match Ms ($T observations) and the reduced exposures ($K factors)"))
    Tf = promote_type(real(eltype(Ms)), real(eltype(F)), real(eltype(csr.eps)))
    start = max(1, lag)
    P = T - start + 1
    R = fill(Tf(NaN), P, N)
    for r in 1:P
        tau = start + r - 1
        j = tau - lag
        if j >= 1
            for i in 1:N
                s = zero(Tf)
                for k in 1:K
                    s += Tf(Bd[i, k, j]) * Tf(F[tau, k])
                end
                R[r, i] = s + Tf(csr.eps[tau, i])
            end
        end
    end
    Bf = exposure_ic_exposures(csfm.fcb, Ms, reduced)
    return Bf[:, :, start:T], R, cross_sectional_lagged_rows(csfm.rw, start:T)
end
"""
    exposure_ic_returns(idx, X::Nothing, T::Integer)
    exposure_ic_returns(idx::Nothing, X::MatNum, T::Integer)
    exposure_ic_returns(idx::VecInt, X::MatNum, T::Integer)

Return the asset returns of the rows of a factor model block, read off the returns data that the prior read.

The prior records the position of each row of the block in its returns data in `idx`, so the function reads those rows. A block that records no position, for example one built by hand, states no map from its rows to the returns. Its returns must then be the returns of its own rows, and the function reads `X` whole. It does not align the two at their tail, because a wrong alignment scores each exposure against the returns of another observation, and no check could find it. [`exposure_ic`](@ref) checks the shape of the answer against the exposure history.

# Arguments

  - `idx`: The `idx` field of a [`CrossSectionalFactorModel`](@ref), or `nothing`.
  - `X`: The asset returns of the returns data `observations × assets`, or `nothing`.
  - `T`: Number of rows of the block.

# Validation

  - `X` is not `nothing`. Otherwise the verb raises an `IsNothingError` that names `rd.X`.
  - Without `idx`, `size(X, 1) == T`. Raises a `DimensionMismatch`.
  - With `idx`, `length(idx) == T`, and every entry of `idx` is a row of `X`. Raises a `DimensionMismatch` or a `BoundsError`.

# Returns

  - `R::MatNum`: Asset returns `T × assets`, a view of `X` when `idx` is given.

# Related

  - [`exposure_ic`](@ref)
  - [`exposure_ic_data`](@ref)
  - [`ReturnsResult`](@ref)
"""
function exposure_ic_returns(::Any, ::Nothing, ::Integer)
    return throw(IsNothingError("rd.X cannot be nothing: the exposure information coefficient scores the exposures against the asset returns"))
end
function exposure_ic_returns(::Nothing, X::MatNum, T::Integer)
    @argcheck(size(X, 1) == T,
              DimensionMismatch("rd.X ($(size(X, 1)) observations) must carry the $T rows of the block, because the block records no position idx to read its rows by"))
    return X
end
function exposure_ic_returns(idx::VecInt, X::MatNum, T::Integer)
    @argcheck(length(idx) == T,
              DimensionMismatch("idx ($(length(idx)) entries) must name the $T rows of the block"))
    return view(X, idx, :)
end
"""
    exposure_ic_exposures(fcb::Option{<:FactorFamilyBasis}, Ms::Arr3Num, reduced::Bool)

Return the exposure history the information coefficient scores, on the raw axis or on the reduced one.

A block that carries no family re-basis has one axis, so that case returns the history unchanged whatever `reduced` states, as [`reduce_exposures`](@ref) does on `nothing`.

# Arguments

  - `fcb`: The `fcb` field of a [`CrossSectionalFactorModel`](@ref), or `nothing`.
  - `Ms`: Unlagged exposure history `assets × factors × observations`.
  - `reduced`: Map the history through the re-basis.

# Returns

  - `B::Arr3Num`: The history, on the reduced axis when a re-basis is set and `reduced` is `true`.

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`reduce_exposures`](@ref)
  - [`exposure_ic_data`](@ref)
"""
function exposure_ic_exposures(fcb::Option{<:FactorFamilyBasis}, Ms::Arr3Num, reduced::Bool)
    return reduced ? reduce_exposures(fcb, Ms) : Ms
end

export ExposureInformationCoefficientSummaryResult, exposure_ic, exposure_ic_summary
