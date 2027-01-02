"""
$(DocStringExtensions.TYPEDEF)

Chooses the spanned coefficients whose distance from the factor mean measures the error of a Return Forecast.

[`PrecisionBlend`](@ref) holds a member of this family in its field `err`. The blend divides the sampling error of the factor mean by the sum of that error and the error of the spanned part `g` of the forecast. It measures the second error by the distance of `g` from the factor mean, and this family chooses the rows of `g` that it reads. One member reads the latest row alone, and the other reads the rows of the Return Forecast history.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractForecastErrorAlgorithm` and implement the following method:

## `spanned_forecast_sample`

  - `spanned_forecast_sample(err::MyForecastError, cs::NamedTuple) -> AbstractMatrix`: Returns the spanned coefficients that the blend reads, one column per row of the forecast and one row per estimated factor.

### Arguments

  - `err`: The member of the family.
  - $(arg_dict[:cal_ctx_cs])

### Returns

  - `G::AbstractMatrix`: The spanned coefficients, `estimated factors × rows`. Each column is finite.

A member whose method reads `cs.hist` also adds a method of [`reads_forecast_history`](@ref) that answers `true`, so the prior makes the history.

# Related

  - [`PrecisionBlend`](@ref)
  - [`CurrentForecastError`](@ref)
  - [`ForecastHistoryError`](@ref)
  - [`spanned_forecast_sample`](@ref)
"""
abstract type AbstractForecastErrorAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Measures the error of the spanned part of a Return Forecast from its latest row alone.

[`PrecisionBlend`](@ref) with this member reads the spanned coefficients `g` that the prior blends, and nothing more, so it needs no Return Forecast history. With no Return Forecast Estimator, `g` is zero.

# Examples

```jldoctest
julia> PortfolioOptimisers.reads_forecast_history(CurrentForecastError())
false
```

# Related

  - [`AbstractForecastErrorAlgorithm`](@ref)
  - [`ForecastHistoryError`](@ref)
  - [`PrecisionBlend`](@ref)
"""
struct CurrentForecastError <: AbstractForecastErrorAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Measures the error of the spanned part of a Return Forecast from the rows of its history.

[`PrecisionBlend`](@ref) with this member splits each row of the Return Forecast history against the Factor Exposures of that row, and averages the distance of each spanned part from the factor mean. The history ends at the latest observation, and the member reads the rows before it. A forecast that has no row before the latest gives the latest row alone, which is the reading of [`CurrentForecastError`](@ref).

The member reads the history, so the prior makes it, and a prior whose `rfe` has no history refuses the member at construction.

# Examples

```jldoctest
julia> PortfolioOptimisers.reads_forecast_history(ForecastHistoryError())
true
```

# Related

  - [`AbstractForecastErrorAlgorithm`](@ref)
  - [`CurrentForecastError`](@ref)
  - [`PrecisionBlend`](@ref)
  - [`forecast_history`](@ref)
"""
struct ForecastHistoryError <: AbstractForecastErrorAlgorithm end
function reads_forecast_history(::ForecastHistoryError)
    return true
end
"""
    spanned_forecast_sample(err::CurrentForecastError, cs::NamedTuple) -> MatNum
    spanned_forecast_sample(err::ForecastHistoryError, cs::NamedTuple) -> MatNum

Return the spanned coefficients of a Return Forecast that [`PrecisionBlend`](@ref) reads, one column per row.

# Algorithm

 1. [`CurrentForecastError`](@ref): take `cs.g` as the one column, or a zero column when the prior states no Return Forecast Estimator.
 2. [`ForecastHistoryError`](@ref): split the Return Forecast history with [`cross_sectional_split_history`](@ref), and keep the columns before the latest row whose coefficients are all finite. When no column is left, take the column of [`CurrentForecastError`](@ref).

# Arguments

  - `err`: The member of [`AbstractForecastErrorAlgorithm`](@ref).
  - $(arg_dict[:cal_ctx_cs])

# Validation

  - The rules of [`cross_sectional_split_history`](@ref), for [`ForecastHistoryError`](@ref).

# Returns

  - `G::MatNum`: The spanned coefficients, `estimated factors × rows`.

# Related

  - [`AbstractForecastErrorAlgorithm`](@ref)
  - [`PrecisionBlend`](@ref)
  - [`cross_sectional_split_history`](@ref)
"""
function spanned_forecast_sample(::CurrentForecastError, cs::NamedTuple)
    csr = cs.csfm.csr
    g = cs.g
    G = isnothing(g) ? zeros(eltype(csr.f), size(csr.f, 2)) : g
    return reshape(G, :, 1)
end
function spanned_forecast_sample(::ForecastHistoryError, cs::NamedTuple)
    G = cross_sectional_split_history(cs).g
    cols = [t for t in 1:(size(G, 2) - 1) if all(isfinite, view(G, :, t))]
    if isempty(cols)
        return spanned_forecast_sample(CurrentForecastError(), cs)
    end
    return G[:, cols]
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the split of each row of the Return Forecast history of a [`CrossSectionalFactorPrior`](@ref): the spanned coefficients and the orthogonal part of each row.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_split_history`](@ref) makes it. [`spanned_forecast_sample`](@ref) reads `g` for the Spanned Shrinkage, and [`orthogonal_forecast_pairs`](@ref) reads `ap` for the Orthogonal Forecast Scale. A [`ForecastSplitResult`](@ref) holds the split of one row, and this type holds a matrix of each part, so a record names them where a plain tuple would let a swap of two matrices pass silently.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_split_history`](@ref)
  - [`ForecastSplitResult`](@ref)
"""
@concrete struct ForecastSplitHistory
    """
    `g`: The spanned coefficients of each row, `estimated factors × rows`.
    """
    g
    """
    `ap`: The orthogonal part of each row, `rows × assets`.
    """
    ap
end
"""
    cross_sectional_split_history(cs::NamedTuple) -> ForecastSplitHistory

Split each row of the Return Forecast history of a [`CrossSectionalFactorPrior`](@ref) against the Factor Exposures of that row.

The prior splits the latest forecast against the latest exposures, under the regression weights of the latest fit. This function makes the same split at each row of the history, with the exposures and the weights of that row. So the last row gives the `g` and the `ap` that the prior holds, and each earlier row gives the parts that the forecast stated at that row.

# Algorithm

 1. Read the reduced exposure history with [`reduce_exposures`](@ref), and keep the columns of the estimated factors, the columns of `cs.csfm.csr.f`.
 2. Fill `g`, `estimated factors × rows`, and `ap`, `rows × assets`, with `NaN`.
 3. At each row of `cs.hist` that holds a finite forecast, split the row with [`cross_sectional_alpha_split`](@ref) under `cs.cre`, against the exposures of that row and the regression weights `cs.csfm.rw` of that row, and write the two parts. The split follows the Unseen Member rule `cs.csfm.unseen`, with the basis of that row from [`cross_sectional_split_basis`](@ref).

# Arguments

  - $(arg_dict[:cal_ctx_cs])

# Validation

  - `cs.hist` is given. Raises an [`IsNothingError`](@ref).
  - `cs.hist`, the exposure history and the weight history of the block have one row per observation of the block. Raises a `DimensionMismatch`.
  - The rules of [`cross_sectional_alpha_split`](@ref).

# Returns

  - `split::ForecastSplitHistory`: `g`, the spanned coefficients of each row, `estimated factors × rows`, and `ap`, the orthogonal part of each row, `rows × assets`. A row with no finite forecast carries `NaN` in both.

# Related

  - [`ForecastSplitHistory`](@ref)
  - [`cross_sectional_alpha_split`](@ref)
  - [`cross_sectional_split_basis`](@ref)
  - [`spanned_forecast_sample`](@ref)
  - [`orthogonal_forecast_pairs`](@ref)
  - [`forecast_history`](@ref)
"""
function cross_sectional_split_history(cs::NamedTuple)
    hist = cs.hist
    @argcheck(!isnothing(hist),
              IsNothingError("a rule that reads the Return Forecast history reads it from `cs.hist`, and `cs.hist` is nothing. The prior makes the history when a slot answers true to `reads_forecast_history`, so add a method of `reads_forecast_history` for the rule that answers true."))
    H::MatNum = hist
    csfm = cs.csfm
    Ke = size(csfm.csr.f, 2)
    Lh::Arr3Num = reduce_exposures(csfm.fcb, csfm.Ms)
    rw::MatNum = csfm.rw
    Tb, N = size(H)
    @argcheck(size(Lh, 3) == Tb == size(rw, 1),
              DimensionMismatch("the Return Forecast history has $Tb rows, the exposure history $(size(Lh, 3)) and the regression weight history $(size(rw, 1)). The three must have one row per observation of the block."))
    Tf = promote_type(real(eltype(H)), real(eltype(Lh)), real(eltype(rw)))
    est = estimated_factor_columns(csfm)
    g = fill(Tf(NaN), Ke, Tb)
    ap = fill(Tf(NaN), Tb, N)
    for t in 1:Tb
        if !any(isfinite, view(H, t, :))
            continue
        end
        sp = cross_sectional_alpha_split(cs.cre, view(H, t, :), view(Lh, :, 1:Ke, t),
                                         view(rw, t, :), csfm.unseen,
                                         cross_sectional_split_basis(csfm.fcb, t,
                                                                     length(est)),
                                         view(csfm.Ms, :, est, t))
        g[:, t] = sp.g
        ap[t, :] = sp.ap
    end
    return ForecastSplitHistory(g, ap)
end
"""
    cross_sectional_context(ctx) -> NamedTuple

Return the fit of a Cross-Sectional Factor Prior that a rule of its Calibration Slots reads.

A rule of [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref) or of [`AbstractOrthogonalForecastScaleCalibrationAlgorithm`](@ref) reads `ctx.cs`, which only the prior states. A caller who runs such a rule outside the prior builds that context, and this function refuses a context that has none.

# Arguments

  - `ctx`: The site's [`CalibrationContext`](@ref).

# Validation

  - `ctx.cs` is given. Raises an [`IsNothingError`](@ref).

# Returns

  - `cs::NamedTuple`: The fit of the prior, as [`CalibrationContext`](@ref) states it.

# Related

  - [`CalibrationContext`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_context(ctx)
    cs = ctx.cs
    @argcheck(!isnothing(cs),
              IsNothingError("a rule of the Spanned Shrinkage or of the Orthogonal Forecast Scale reads the fit of a Cross-Sectional Factor Prior from `ctx.cs`, and `ctx.cs` is nothing. Put the rule in the `lambda` or the `c` slot of a CrossSectionalFactorPrior, or build the context that the prior builds."))
    return cs::NamedTuple
end
"""
$(DocStringExtensions.TYPEDEF)

The moments of the estimated factors that a Spanned Shrinkage rule reads, with the factor covariance in its whitened form.

This type is an implementation detail and is not intended for direct use. [`spanned_shrinkage_moments`](@ref) makes it. [`PrecisionBlend`](@ref) and [`SteinShrinkage`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`spanned_shrinkage_moments`](@ref)
  - [`PrecisionBlend`](@ref)
  - [`SteinShrinkage`](@ref)
"""
@concrete struct SpannedFactorMoments
    """
    `mu`: The factor mean of the kept estimated factors.
    """
    mu
    """
    `G`: The rows of the spanned coefficients at the kept estimated factors.
    """
    G
    """
    `W`: The whitening matrix, `kept estimated factors × K`.
    """
    W
    """
    `ev`: The kept eigenvalues.
    """
    ev
    """
    `K`: Number of kept eigenvalues.
    """
    K
end
"""
    spanned_shrinkage_moments(pr::AbstractPriorResult, cs::NamedTuple, G::AbstractMatrix)
        -> SpannedFactorMoments

Return the factor mean, the spanned coefficients and the factor covariance in the form that a Spanned Shrinkage rule reads.

The blend acts on the estimated factors alone, so the function keeps the leading entries of the factor moments, one per column of `cs.csfm.csr.f`. The factor covariance of those factors can be singular. A market factor beside a full one-hot industry block is the common case. The market exposure is the sum of the industry exposures, so the fitted factor returns, their mean and the spanned coefficients all lie in a subspace, and the covariance is zero across it. An Empty Factor carries a zero variance and no return, which is the same case in one direction. So the function reads the covariance through its pseudo-inverse over the eigenvalues it keeps, and `K` is the number of those eigenvalues, the dimension in which the factor mean has a sampling error. A factor whose mean or variance the factor prior does not state has no sampling error to measure, so the function keeps the estimated factors with a finite mean and a finite variance alone.

# Mathematical definition

```math
\\begin{align}
\\hat{\\mathbf{\\Sigma}}_{f} &= \\sum_{i} \\ell_{i} \\boldsymbol{u}_{i} \\boldsymbol{u}_{i}^{\\intercal}\\,, \\\\
\\mathbf{W} &= \\left[ \\boldsymbol{u}_{i} / \\sqrt{\\ell_{i}} \\right]_{\\ell_{i} > \\tau}\\,, \\\\
\\tau &= \\sqrt{\\epsilon} \\max_{i} \\ell_{i}\\,.
\\end{align}
```

Where:

  - ``\\hat{\\mathbf{\\Sigma}}_{f}``: Factor covariance of the nested factor prior, over the estimated factors with a finite mean and a finite variance.
  - ``\\ell_{i}``, ``\\boldsymbol{u}_{i}``: Eigenvalue ``i`` of the factor covariance and its eigenvector.
  - ``\\mathbf{W}``: The kept eigenvectors, each divided by the square root of its eigenvalue, so ``\\mathbf{W} \\mathbf{W}^{\\intercal}`` is the pseudo-inverse of the factor covariance.
  - ``\\tau``: Threshold below which an eigenvalue is taken as zero. The zero eigenvalue of a singular factor covariance is round-off, and its size depends on the machine, so the threshold is far above round-off. An eigenvalue below it carries no variance that a sample can measure.
  - ``\\epsilon``: Machine epsilon of the element type of the eigenvalues.

# Arguments

  - `pr`: The factor moments of the nested factor prior, on the reduced factor axis.
  - $(arg_dict[:cal_ctx_cs])
  - `G`: The spanned coefficients, `estimated factors × rows`.

# Returns

  - `m::SpannedFactorMoments`: The factor mean of the kept estimated factors, the rows of the spanned coefficients at them, the whitening matrix, the kept eigenvalues, and their number `K`.

# Related

  - [`SpannedFactorMoments`](@ref)
  - [`PrecisionBlend`](@ref)
  - [`SteinShrinkage`](@ref)
  - [`spanned_forecast_sample`](@ref)
"""
function spanned_shrinkage_moments(pr::AbstractPriorResult, cs::NamedTuple,
                                   G::AbstractMatrix)
    Ke = size(cs.csfm.csr.f, 2)
    # A factor the factor prior states no mean or no variance for has no sampling error to
    # measure, so the rule reads the other estimated factors alone (#1510).
    rk = findall(@views ready_factor_mask(pr.mu[1:Ke], pr.sigma[1:Ke, 1:Ke]))
    E = LinearAlgebra.eigen(LinearAlgebra.Symmetric(pr.sigma[rk, rk]))
    lmax = maximum(E.values)
    keep = E.values .> sqrt(eps(eltype(E.values))) * lmax
    ev = E.values[keep]
    return SpannedFactorMoments(pr.mu[rk], G[rk, :],
                                E.vectors[:, keep] ./ transpose(sqrt.(ev)), ev, count(keep))
end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the factor mean towards the spanned part of a Return Forecast by the precision of each.

The fitted factor mean ``\\hat{\\boldsymbol{\\mu}}_{f}`` and the spanned part ``\\boldsymbol{g}`` are two estimates of the expected factor returns. The rule gives the factor mean a weight equal to the error of ``\\boldsymbol{g}`` over the sum of the two errors, so the estimate with the smaller error gets the larger weight. The sampling error of the factor mean, in the metric of the pseudo-inverse of the factor covariance, is ``K / T_{e}``. The rule measures the error of ``\\boldsymbol{g}`` by its distance from the factor mean less that sampling error. That distance holds both errors, so the difference estimates the error of ``\\boldsymbol{g}`` alone, and the rule clips it at zero.

It is the default of the `lambda` slot of [`CrossSectionalFactorPrior`](@ref). A prior that states no Return Forecast Estimator has ``\\boldsymbol{g} = \\boldsymbol{0}``, and the rule then shrinks the factor mean towards zero, with a weight that falls as the mean becomes less distinct from zero. The rule takes no warm-up. On a short history the factor mean has its largest error, so a pull towards a weight of one is the wrong direction.

The weight of the target is ``\\min(1, K / (T_{e} B))``, the sampling error of the factor mean over the squared distance of the forecast from it. Equation 11 of [jorion1986](@cite) gives the positive-part James-Stein weight of a target in the same form, with ``N - 2`` in place of ``K``. The rule takes ``K``, because ``K / T_{e}`` is the expected part of ``B`` that the sampling error of the factor mean adds. That work names an earlier work as the source of Equation 11. No copy of that work was found.

# Mathematical definition

```math
\\begin{align}
B &= \\frac{1}{n} \\sum_{j=1}^{n} \\left( \\boldsymbol{g}_{j} - \\hat{\\boldsymbol{\\mu}}_{f} \\right)^{\\intercal} \\hat{\\mathbf{\\Sigma}}_{f}^{+} \\left( \\boldsymbol{g}_{j} - \\hat{\\boldsymbol{\\mu}}_{f} \\right)\\,, \\\\
\\lambda &= \\frac{\\max\\left(B - K / T_{e},\\, 0\\right)}{K / T_{e} + \\max\\left(B - K / T_{e},\\, 0\\right)} = \\max\\left(0,\\, 1 - \\frac{K}{T_{e} B}\\right)\\,.
\\end{align}
```

Where:

  - ``B``: Mean squared distance of the spanned coefficients from the factor mean, in the metric of the pseudo-inverse of the factor covariance.
  - ``\\boldsymbol{g}_{j}``: Spanned coefficients of row ``j`` of the Return Forecast, which `err` chooses. Under [`CurrentForecastError`](@ref) there is one row, the latest.
  - ``n``: Number of rows that `err` chooses.
  - ``\\hat{\\boldsymbol{\\mu}}_{f}``: Factor mean of the nested factor prior, over the estimated factors.
  - ``\\hat{\\mathbf{\\Sigma}}_{f}^{+}``: Pseudo-inverse of the factor covariance of the nested factor prior, over the estimated factors, as [`spanned_shrinkage_moments`](@ref) states it.
  - ``\\lambda``: Spanned Shrinkage, the weight of the factor mean.
  - ``K``: Rank of the factor covariance over the estimated factors.
  - $(math_dict[:cal_T_e])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PrecisionBlend(;
        err::AbstractForecastErrorAlgorithm = CurrentForecastError()
    ) -> PrecisionBlend

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> PrecisionBlend().err isa CurrentForecastError
true
```

# Related

  - [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref)
  - [`SteinShrinkage`](@ref): the shrinkage intensity of an expected-returns estimator, towards `g`.
  - [`AbstractForecastErrorAlgorithm`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_forecast_mu`](@ref)

# References

  - $(ref_dict[:jorion1986]) Section III, Equation 11. $(ref_dict[:no_original_source])
"""
@concrete struct PrecisionBlend <: AbstractSpannedShrinkageCalibrationAlgorithm
    """
    The rows of the spanned part of the Return Forecast whose distance from the factor mean measures the error of the forecast, a member of [`AbstractForecastErrorAlgorithm`](@ref). [`CurrentForecastError`](@ref) reads the latest row, and [`ForecastHistoryError`](@ref) reads the Return Forecast history.
    """
    err
    function PrecisionBlend(err::AbstractForecastErrorAlgorithm)
        return new{typeof(err)}(err)
    end
end
function PrecisionBlend(; err::AbstractForecastErrorAlgorithm = CurrentForecastError())
    return PrecisionBlend(err)
end
function reads_forecast_history(alg::PrecisionBlend)
    return reads_forecast_history(alg.err)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the Spanned Shrinkage of a Cross-Sectional Factor Prior by the precision blend of [`PrecisionBlend`](@ref).

# Algorithm

 1. Read the fit of the prior off `ctx` with [`cross_sectional_context`](@ref), and the spanned coefficients that `alg.err` chooses with [`spanned_forecast_sample`](@ref).
 2. Take the factor mean of the estimated factors and the pseudo-inverse and the rank `K` of their factor covariance with [`spanned_shrinkage_moments`](@ref).
 3. Average the squared distance of each column of the coefficients from the factor mean, in the metric of the pseudo-inverse of the factor covariance, giving `B`.
 4. Read the effective sample size with [`effective_sample_size`](@ref), and return `1 - K / (T_e B)` when `B > K / T_e`, and zero otherwise.

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that is being resolved. The rule does not read it.
  - `pr`: The factor moments of the nested factor prior, on the reduced factor axis.
  - `w`: Effective observation weights, or `nothing`.
  - `slv`: Effective solver. This rule needs none.
  - `ctx`: The site's [`CalibrationContext`](@ref). The rule reads `ctx.cs`.

# Validation

  - The rules of [`cross_sectional_context`](@ref) and of [`spanned_forecast_sample`](@ref).

# Returns

  - `lambda::Number`: The Spanned Shrinkage, in `[0, 1]`.

# Related

  - [`PrecisionBlend`](@ref)
  - [`effective_sample_size`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
function (alg::PrecisionBlend)(::Symbol, pr::AbstractPriorResult, w, ::Any, ctx)
    cs = cross_sectional_context(ctx)
    (; mu, G, W, K) = spanned_shrinkage_moments(pr, cs,
                                                spanned_forecast_sample(alg.err, cs))
    B = zero(promote_type(real(eltype(G)), real(eltype(W))))
    for j in axes(G, 2)
        B += sum(abs2, transpose(W) * (view(G, :, j) - mu))
    end
    B /= size(G, 2)
    # The counts take the type of the data, so a `Float32` fit keeps its type (#2397).
    Te = effective_sample_size(pr, w)
    Tf = promote_type(typeof(B), typeof(Te))
    m1 = Tf(K) / Tf(Te)
    # The weight is read before the branch, so both arms have its type (#2866).
    lambda = one(B) - m1 / B
    return B > m1 ? lambda : zero(lambda)
end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the factor mean towards the spanned part of a Return Forecast by the intensity of a shrunk expected-returns estimator.

The rule computes the shrinkage intensity of the algorithm in `shr`, with the spanned coefficients ``\\boldsymbol{g}`` as the target, and returns the weight of the factor mean. [`ShrunkExpectedReturns`](@ref) shrinks a sample mean towards a target that its own field `target` computes. This rule reads the same intensity with ``\\boldsymbol{g}`` in place of that target, so it ignores the `target` of the algorithm. It also ignores the `intensity` of [`JamesStein`](@ref) and of [`BayesStein`](@ref). The Spanned Shrinkage is a weight in `[0, 1]`, so the rule clips the intensity into that interval under every member of [`AbstractShrunkExpectedReturnsIntensity`](@ref). With no Return Forecast Estimator, ``\\boldsymbol{g}`` is zero.

Each intensity is read off the factor mean and the factor covariance of the nested factor prior, over the estimated factors, and off the effective sample size. The factor covariance enters through its pseudo-inverse and its rank, as [`spanned_shrinkage_moments`](@ref) states. [`BayesStein`](@ref) gives a weight in `[0, 1)` with no clip. Equation 17 of [jorion1986](@cite) is its weight of the target, with ``N`` in place of ``K``. [`JamesStein`](@ref) can give an intensity outside `[0, 1]`, and the rule clips it. Equation 4.139 of [meucci2005](@cite) is that intensity, and the text after it constrains the weight to `(0, 1)`. At two factors or fewer the trace is at most twice the largest eigenvalue, so the intensity is not positive and the rule keeps the factor mean. Theorem 1 of [bock1975](@cite) shows that, under this condition, the only minimax estimator of its class is the sample mean. [`BodnarOkhrinParolya`](@ref) gives the weight of the sample mean and a separate scale of the target, Equations 6 and 7 of [bodnar2019](@cite), with ``K`` in place of the number of assets. The blend of the prior gives the target the weight that the sample mean leaves, so the rule returns the clipped weight of the sample mean and reads no scale of the target. When ``\\boldsymbol{g}`` is zero, the scale of the target has no effect. The weight then minimises the same loss over the weight of the sample mean alone. No source states that case. The methods of `mean` for [`ShrunkExpectedReturns`](@ref) state each intensity against its source.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{d} &= \\hat{\\boldsymbol{\\mu}}_{f} - \\boldsymbol{g}\\,, \\\\
\\lambda_{\\mathrm{BS}} &= 1 - \\frac{K + 2}{K + 2 + T_{e} \\, \\boldsymbol{d}^{\\intercal} \\hat{\\mathbf{\\Sigma}}_{f}^{+} \\boldsymbol{d}}\\,, \\\\
\\lambda_{\\mathrm{JS}} &= 1 - \\min\\left(\\max\\left(\\frac{\\sum_{i} \\ell_{i} - 2 \\, \\ell_{\\max}}{T_{e} \\, \\boldsymbol{d}^{\\intercal} \\boldsymbol{d}},\\, 0\\right),\\, 1\\right)\\,, \\\\
\\lambda_{\\mathrm{BOP}} &= \\begin{cases}
\\min\\left(\\max\\left(\\dfrac{\\left(u - K / (T_{e} - K)\\right) v - s^{2}}{u v - s^{2}},\\, 0\\right),\\, 1\\right) & \\textrm{if } v > 0\\\\
\\min\\left(\\max\\left(1 - \\dfrac{K}{(T_{e} - K) \\, u},\\, 0\\right),\\, 1\\right) & \\textrm{if } v = 0
\\end{cases}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{d}``: Difference of the factor mean and the spanned coefficients.
  - ``\\hat{\\boldsymbol{\\mu}}_{f}``: Factor mean of the nested factor prior, over the estimated factors.
  - ``\\hat{\\mathbf{\\Sigma}}_{f}^{+}``: Pseudo-inverse of the factor covariance of the nested factor prior, over the estimated factors, as [`spanned_shrinkage_moments`](@ref) states it.
  - $(math_dict[:g_span])
  - ``\\lambda_{\\mathrm{BS}}``, ``\\lambda_{\\mathrm{JS}}``, ``\\lambda_{\\mathrm{BOP}}``: Spanned Shrinkage under [`BayesStein`](@ref), [`JamesStein`](@ref) and [`BodnarOkhrinParolya`](@ref).
  - ``\\ell_{i}``, ``\\ell_{\\max}``: Kept eigenvalues of the factor covariance over the estimated factors, and the largest of them.
  - ``u``, ``v``, ``s``: The quadratic forms ``\\hat{\\boldsymbol{\\mu}}_{f}^{\\intercal} \\hat{\\mathbf{\\Sigma}}_{f}^{+} \\hat{\\boldsymbol{\\mu}}_{f}``, ``\\boldsymbol{g}^{\\intercal} \\hat{\\mathbf{\\Sigma}}_{f}^{+} \\boldsymbol{g}`` and ``\\hat{\\boldsymbol{\\mu}}_{f}^{\\intercal} \\hat{\\mathbf{\\Sigma}}_{f}^{+} \\boldsymbol{g}``.
  - ``K``: Rank of the factor covariance over the estimated factors.
  - $(math_dict[:cal_T_e])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SteinShrinkage(;
        shr::AbstractShrunkExpectedReturnsAlgorithm = BayesStein()
    ) -> SteinShrinkage

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> SteinShrinkage().shr isa BayesStein
true
```

# Related

  - [`AbstractSpannedShrinkageCalibrationAlgorithm`](@ref)
  - [`PrecisionBlend`](@ref): the default rule of the slot.
  - [`ShrunkExpectedReturns`](@ref)
  - [`stein_spanned_shrinkage`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)

# References

  - $(ref_dict[:jorion1986]) Section IV, Equation 17.
  - $(ref_dict[:meucci2005]) Section 4.4, Equation 4.139.
  - $(ref_dict[:bock1975]) Theorem 1.
  - $(ref_dict[:bodnar2019]) Section 3, Theorem 3, Equations 6 and 7.
"""
@concrete struct SteinShrinkage <: AbstractSpannedShrinkageCalibrationAlgorithm
    """
    The algorithm whose shrinkage intensity the rule reads, a member of [`AbstractShrunkExpectedReturnsAlgorithm`](@ref). The rule reads neither its target `target` nor its `intensity`. The target is the spanned part of the Return Forecast, and the rule clips the intensity into `[0, 1]`.
    """
    shr
    function SteinShrinkage(shr::AbstractShrunkExpectedReturnsAlgorithm)
        return new{typeof(shr)}(shr)
    end
end
function SteinShrinkage(; shr::AbstractShrunkExpectedReturnsAlgorithm = BayesStein())
    return SteinShrinkage(shr)
end
"""
    stein_spanned_shrinkage(alg::BayesStein, mu::VecNum, g::VecNum, W::MatNum, ev::VecNum,
                            T::Number)
    stein_spanned_shrinkage(alg::JamesStein, mu::VecNum, g::VecNum, W::MatNum, ev::VecNum,
                            T::Number)
    stein_spanned_shrinkage(alg::BodnarOkhrinParolya, mu::VecNum, g::VecNum, W::MatNum,
                            ev::VecNum, T::Number)

Return the weight of the factor mean that the shrinkage intensity of `alg` gives, with `g` as the target.

[`SteinShrinkage`](@ref) states the three formulas. This function takes one method per algorithm.

The [`BodnarOkhrinParolya`](@ref) method projects `W' mu` onto the line of `W' g`, and `q` is the square of the norm of the residual. The weight is `1 - K / ((T - K) q)`, clipped into `[0, 1]`. It is the formula of [`SteinShrinkage`](@ref), because `q` is `(u v - s^2) / v`. Near a multiple, it keeps the digits that the difference of `u v` and `s^2` loses. When `W' g` is zero, `q` is `u`, and the same expression gives the weight of that case.

# Arguments

  - `alg`: The shrunk expected-returns algorithm.
  - `mu`: The factor mean of the estimated factors.
  - `g`: The spanned coefficients.
  - `W`: The whitening matrix of [`spanned_shrinkage_moments`](@ref), so `W W'` is the pseudo-inverse of the factor covariance and `K` is its number of columns.
  - `ev`: The kept eigenvalues of the factor covariance.
  - `T`: The effective sample size.

# Validation

  - [`JamesStein`](@ref): when `mu == g`, every weight gives the same blend, and the function returns one.
  - [`BodnarOkhrinParolya`](@ref): `T > K`, with `K` the rank of the factor covariance. Raises a `DomainError`.
  - [`BodnarOkhrinParolya`](@ref): when `mu == g`, every weight gives the same blend, and the function returns one. This holds at every `K`.
  - [`BodnarOkhrinParolya`](@ref): `K >= 2`. At `K = 1`, `W' mu` and `W' g` are numbers. At `K = 0`, they are empty. One of the two is a multiple of the other. The Cauchy-Schwarz gap `u v - s^2` is then zero for every forecast, and no fit near it has a weight. Raises a `DomainError`.
  - [`BodnarOkhrinParolya`](@ref): when `g` is another multiple of `mu`, the residual is zero, and the function returns zero. The same holds when the factor mean is zero in the metric of the factor covariance, `W' mu == 0`, and `mu` is not `g`. Near either case, `q` is small and positive, so the clipped weight tends to zero from every direction.

# Returns

  - `lambda::Number`: The Spanned Shrinkage, in `[0, 1]`.

# Related

  - [`SteinShrinkage`](@ref)
  - [`ShrunkExpectedReturns`](@ref)
"""
function stein_spanned_shrinkage(::BayesStein, mu::VecNum, g::VecNum, W::MatNum, ::VecNum,
                                 T::Number)
    K = size(W, 2)
    alpha = (K + 2) / ((K + 2) + T * sum(abs2, transpose(W) * (mu - g)))
    return one(alpha) - alpha
end
function stein_spanned_shrinkage(::JamesStein, mu::VecNum, g::VecNum, ::MatNum, ev::VecNum,
                                 T::Number)
    d = mu - g
    dd = LinearAlgebra.dot(d, d)
    # The intensity is read before the exit, so the exit returns its type (#2866). A float
    # division by a zero distance does not throw. At rank zero `ev` is empty, and the rule
    # keeps the factor mean, as at every rank of two or less.
    alpha = (sum(ev) - 2 * maximum(ev; init = zero(eltype(ev)))) / (T * dd)
    if iszero(dd)
        return one(alpha)
    end
    return one(alpha) - clamp(alpha, zero(alpha), one(alpha))
end
function stein_spanned_shrinkage(::BodnarOkhrinParolya, mu::VecNum, g::VecNum, W::MatNum,
                                 ::VecNum, T::Number)
    msg = stein_rows_message(T, mu, g, W)
    if !isnothing(msg)
        throw(DomainError((T, size(W, 2)), msg))
    end
    K = size(W, 2)
    zm = transpose(W) * mu
    zg = transpose(W) * g
    ng = LinearAlgebra.norm(zg)
    # A zero target spans no line, so nothing is projected out, and the weight minimises the
    # loss in the weight of the mean alone (#2865).
    if !iszero(ng)
        zg ./= ng
    end
    zm .-= LinearAlgebra.dot(zm, zg) .* zg
    q = LinearAlgebra.dot(zm, zm)
    # The counts take the type of the data, so a `Float32` fit keeps its type (#2397).
    Tf = promote_type(typeof(q), typeof(T))
    alpha = one(q) - Tf(K) / Tf(T - K) / q
    # Where `g` is the mean, every weight gives the same blend, as under James-Stein (#2853).
    # The weight is read before the exit, so the exit returns its type (#2866). A float
    # division by a zero residual does not throw.
    if mu == g
        return one(alpha)
    end
    # Where `g` is another multiple of the mean, or the factor mean is zero in the metric of
    # the factor covariance, the residual is zero or the rounding of zero. The weight is then
    # `-Inf` or far below zero, and the clip gives the limit zero, as ruled on #2866.
    return clamp(alpha, zero(alpha), one(alpha))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the Spanned Shrinkage of a Cross-Sectional Factor Prior by the shrinkage intensity of [`SteinShrinkage`](@ref).

# Algorithm

 1. Read the fit of the prior off `ctx` with [`cross_sectional_context`](@ref), and the latest spanned coefficients with [`spanned_forecast_sample`](@ref) under [`CurrentForecastError`](@ref).
 2. Take the factor mean of the estimated factors and the pseudo-inverse, the eigenvalues and the rank of their factor covariance with [`spanned_shrinkage_moments`](@ref).
 3. Read the effective sample size with [`effective_sample_size`](@ref), and return the weight of [`stein_spanned_shrinkage`](@ref).

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that is being resolved. The rule does not read it.
  - `pr`: The factor moments of the nested factor prior, on the reduced factor axis.
  - `w`: Effective observation weights, or `nothing`.
  - `slv`: Effective solver. This rule needs none.
  - `ctx`: The site's [`CalibrationContext`](@ref). The rule reads `ctx.cs`.

# Validation

  - The rules of [`cross_sectional_context`](@ref) and of [`stein_spanned_shrinkage`](@ref).

# Returns

  - `lambda::Number`: The Spanned Shrinkage, in `[0, 1]`.

# Related

  - [`SteinShrinkage`](@ref)
  - [`effective_sample_size`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
function (alg::SteinShrinkage)(::Symbol, pr::AbstractPriorResult, w, ::Any, ctx)
    cs = cross_sectional_context(ctx)
    m = spanned_shrinkage_moments(pr, cs,
                                  spanned_forecast_sample(CurrentForecastError(), cs))
    return stein_spanned_shrinkage(alg.shr, m.mu, view(m.G, :, 1), m.W, m.ev,
                                   effective_sample_size(pr, w))
end
"""
    stein_rows_message(T::Number, mu::VecNum, g::VecNum, W::MatNum) -> Option{String}

Return the cause when the fit is too small for the [`BodnarOkhrinParolya`](@ref) weight of a [`SteinShrinkage`](@ref), and `nothing` otherwise.

The weight contains ``K/(T-K)``, where ``K`` is the rank of the factor covariance of the estimated factors. The term is undefined at ``T = K`` and negative below it, so the weight needs ``T > K``.

The weight also needs ``K \\geq 2``. At ``K = 1``, `W' mu` and `W' g` are numbers. At ``K = 0``, they are empty. One of the two is a multiple of the other. In both cases, the Cauchy-Schwarz gap of the weight is zero for every forecast.

The function gives no rank cause when `mu == g`, where every weight gives the same blend. At ``K = 1``, it gives none when `W' g` is zero, where the weight reads the factor mean alone, see [`stein_spanned_shrinkage`](@ref). At ``K = 0``, the rank is the only cause. [`stein_spanned_shrinkage`](@ref) raises the cause, and [`calibration_rows_message`](@ref) gives it to the prior, which returns the `NaN` estimate in place of the raise.

# Arguments

  - `T`: The effective sample size.
  - `mu`: The factor mean of the estimated factors.
  - `g`: The spanned coefficients.
  - `W`: The whitening matrix of [`spanned_shrinkage_moments`](@ref). Its number of columns is the rank `K` of the factor covariance.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`stein_spanned_shrinkage`](@ref)
  - [`calibration_rows_message`](@ref)
"""
function stein_rows_message(T::Number, mu::VecNum, g::VecNum, W::MatNum)
    K = size(W, 2)
    if !(T > K)
        return "the Bodnar-Okhrin-Parolya weight contains `K / (T - K)`, so it needs an effective sample size above the rank of the factor covariance. The term is undefined at T == K and negative below it, got T = $T, K = $K. Give more observations or flatter observation weights, or take BayesStein or JamesStein in `shr`"
    end
    # Below rank two `W' mu` and `W' g` have at most one entry, so they lie on one line
    # through the origin in the metric of the factor covariance, and the gap is zero for
    # every forecast (ruled on #2866). The mean itself gives the weight one. At rank one a
    # zero `W' g` has a weight of its own (#2865). At rank zero every `W' g` is zero, so the
    # rank is the only cause there, and `iszero(K)` also guards the column read.
    if K < 2 && mu != g && (iszero(K) || !iszero(LinearAlgebra.dot(view(W, :, 1), g)))
        return "`BodnarOkhrinParolya` needs a factor covariance of rank two or more. Below rank two, the spanned part of the Return Forecast and the factor mean lie on one line through the origin in the metric of the factor covariance, so the Cauchy-Schwarz gap of the weight is zero for every forecast, got K = $K. Take BayesStein or JamesStein in `shr`"
    end
    return nothing
end
"""
    calibration_rows_message(lambda, pe::CrossSectionalFactorPrior, f_pr::FactorPriorMoments,
                             csfm::CrossSectionalFactorModel, sp::SplitReturnForecast)
        -> Option{String}

Return the cause when the Spanned Shrinkage `lambda` of a [`CrossSectionalFactorPrior`](@ref) cannot be resolved over the fit, and `nothing` otherwise. The fit can hold too few observations, or a factor covariance of rank below two.

The method of a number or of a rule with no such limit returns `nothing`, and reads nothing. The method of a [`SteinShrinkage`](@ref) of the [`BodnarOkhrinParolya`](@ref) form reads the inputs of [`cross_sectional_calibration_inputs`](@ref). It reads the factor mean, the spanned coefficients and the rank of the factor covariance through [`spanned_shrinkage_moments`](@ref), as the rule does. It returns the cause of [`stein_rows_message`](@ref). [`cross_sectional_moment_prior`](@ref) reads it before the calibration, and returns the `NaN` estimate with the cause in place of the raise of the rule.

# Arguments

  - `lambda`: The Spanned Shrinkage of `pe`, `pe.lambda`.
  - `pe`, `f_pr`, `csfm`, `sp`: As in [`cross_sectional_calibration`](@ref).

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`stein_rows_message`](@ref)
  - [`cross_sectional_calibration`](@ref)
  - [`fit_rows_message`](@ref)
"""
function calibration_rows_message(::Any, ::CrossSectionalFactorPrior, ::FactorPriorMoments,
                                  ::CrossSectionalFactorModel, ::SplitReturnForecast)
    return nothing
end
function calibration_rows_message(alg::SteinShrinkage{<:BodnarOkhrinParolya},
                                  pe::CrossSectionalFactorPrior, f_pr::FactorPriorMoments,
                                  csfm::CrossSectionalFactorModel, sp::SplitReturnForecast)
    pr, ctx = cross_sectional_calibration_inputs(pe, f_pr, csfm, sp)
    cs = cross_sectional_context(ctx)
    m = spanned_shrinkage_moments(pr, cs,
                                  spanned_forecast_sample(CurrentForecastError(), cs))
    return stein_rows_message(effective_sample_size(pr, pr.w), m.mu, view(m.G, :, 1), m.W)
end
"""
    cross_sectional_calibration_inputs(pe::CrossSectionalFactorPrior, f_pr::FactorPriorMoments,
                                       csfm::CrossSectionalFactorModel,
                                       sp::SplitReturnForecast)
        -> Tuple{LowOrderPrior, CalibrationContext}

Return the factor moments and the context that a Calibration Slot of a [`CrossSectionalFactorPrior`](@ref) reads.

[`cross_sectional_calibration`](@ref) resolves the slots over them, and [`calibration_rows_message`](@ref) reads the same inputs, so the two agree.

# Arguments

  - `pe`, `f_pr`, `csfm`, `sp`: As in [`cross_sectional_calibration`](@ref).

# Returns

  - `pr::LowOrderPrior`: The factor moments of `f_pr`, with its scenario weights and diagnostics.
  - `ctx::CalibrationContext`: The context, whose field `cs` holds the Return Forecast, the fit and `pe.cre`.

# Related

  - [`cross_sectional_calibration`](@ref)
  - [`calibration_rows_message`](@ref)
"""
function cross_sectional_calibration_inputs(pe::CrossSectionalFactorPrior,
                                            f_pr::FactorPriorMoments,
                                            csfm::CrossSectionalFactorModel,
                                            sp::SplitReturnForecast)
    pr = LowOrderPrior(; X = f_pr.X, mu = f_pr.mu, sigma = f_pr.sigma, w = f_pr.w,
                       ens = f_pr.ens, eoc = f_pr.eoc, kld = f_pr.kld, ow = f_pr.ow,
                       horizon = f_pr.horizon, one_period_sigma = f_pr.one_period_sigma)
    ctx = CalibrationContext(;
                             cs = (; g = sp.g, ap = sp.ap, csfm = csfm, hist = sp.hist,
                                   cre = pe.cre))
    return pr, ctx
end
"""
$(DocStringExtensions.TYPEDEF)

Chooses how the calibration slope of an orthogonal forecast reaches its target on a short history.

[`ForecastCalibrationSlope`](@ref) holds a member of this family in its field `warmup`. The slope is noisy on a short history, so the member decides how much of it the rule takes, and how much of the number `target` that the rule falls back to. [`ThresholdWarmup`](@ref) takes the target below a count of rows and the slope above it. [`PlugInWarmup`](@ref) and [`PositivePartWarmup`](@ref) shrink the slope towards the target by its standard error.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractForecastScaleWarmupAlgorithm` and implement the following method:

## `forecast_scale_warmup`

  - `forecast_scale_warmup(wu::MyForecastScaleWarmUp, c::Number, se::Number, n::Integer, target::Number) -> Number`: Returns the Orthogonal Forecast Scale.

### Arguments

  - `wu`: The member of the family.
  - `c`: The calibration slope. It is `NaN` when no pair has a positive weighted square.
  - `se`: The standard error of the slope.
  - `n`: Number of rows of the history that give at least one pair.
  - `target`: The number that the rule falls back to.

### Returns

  - `c::Number`: The Orthogonal Forecast Scale, finite and `>= 0`.

# Related

  - [`ForecastCalibrationSlope`](@ref)
  - [`ThresholdWarmup`](@ref)
  - [`PlugInWarmup`](@ref)
  - [`PositivePartWarmup`](@ref)
  - [`forecast_scale_warmup`](@ref)
"""
abstract type AbstractForecastScaleWarmupAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Takes the target below a count of history rows, and the calibration slope at or above it.

The rule clips the slope at zero, and a slope that is not finite gives the target.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ThresholdWarmup(;
        min_obs::Integer = 252
    ) -> ThresholdWarmup

Keywords correspond to the struct's fields. The default is one year of daily rows.

## Validation

  - $(val_dict[:min_obs])

# Examples

```jldoctest
julia> ThresholdWarmup().min_obs
252
```

# Related

  - [`AbstractForecastScaleWarmupAlgorithm`](@ref)
  - [`PlugInWarmup`](@ref)
  - [`PositivePartWarmup`](@ref)
  - [`ForecastCalibrationSlope`](@ref)
"""
@concrete struct ThresholdWarmup <: AbstractForecastScaleWarmupAlgorithm
    """
    Number of history rows, each with at least one pair, below which the rule takes the target.
    """
    min_obs
    function ThresholdWarmup(min_obs::Integer)
        @argcheck(min_obs > zero(min_obs), DomainError(min_obs, "min_obs must be > 0"))
        return new{typeof(min_obs)}(min_obs)
    end
end
function ThresholdWarmup(; min_obs::Integer = 252)
    return ThresholdWarmup(min_obs)
end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the calibration slope towards the target by the plug-in weight of its standard error.

The weight of the slope is the squared distance of the slope from the target over the sum of that distance and the squared standard error. So a slope far from the target, measured in standard errors, keeps most of its value.

# Mathematical definition

```math
\\begin{align}
\\delta &= \\max\\left(\\hat{c},\\, 0\\right) - c_{0}\\,, \\\\
c &= c_{0} + \\frac{\\delta^{2}}{\\delta^{2} + \\mathrm{se}^{2}} \\, \\delta\\,.
\\end{align}
```

Where:

  - ``\\hat{c}``: The calibration slope.
  - ``c_{0}``: The target of the rule.
  - ``\\mathrm{se}``: The standard error of the slope.
  - ``c``: The Orthogonal Forecast Scale.

# Examples

```jldoctest
julia> PortfolioOptimisers.forecast_scale_warmup(PlugInWarmup(), 2.0, 1.0, 10, 1)
1.5
```

# Related

  - [`AbstractForecastScaleWarmupAlgorithm`](@ref)
  - [`PositivePartWarmup`](@ref)
  - [`ThresholdWarmup`](@ref)
  - [`ForecastCalibrationSlope`](@ref)
"""
struct PlugInWarmup <: AbstractForecastScaleWarmupAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the calibration slope towards the target by the positive-part weight of its standard error.

The weight of the slope is one less the squared standard error over the squared distance of the slope from the target, clipped at zero. So a slope within one standard error of the target gives the target.

# Mathematical definition

```math
\\begin{align}
\\delta &= \\max\\left(\\hat{c},\\, 0\\right) - c_{0}\\,, \\\\
c &= c_{0} + \\max\\left(0,\\, 1 - \\frac{\\mathrm{se}^{2}}{\\delta^{2}}\\right) \\delta\\,.
\\end{align}
```

Where:

  - ``\\hat{c}``: The calibration slope.
  - ``c_{0}``: The target of the rule.
  - ``\\mathrm{se}``: The standard error of the slope.
  - ``c``: The Orthogonal Forecast Scale.

# Examples

```jldoctest
julia> PortfolioOptimisers.forecast_scale_warmup(PositivePartWarmup(), 3.0, 1.0, 10, 1)
2.5
```

# Related

  - [`AbstractForecastScaleWarmupAlgorithm`](@ref)
  - [`PlugInWarmup`](@ref)
  - [`ThresholdWarmup`](@ref)
  - [`ForecastCalibrationSlope`](@ref)
"""
struct PositivePartWarmup <: AbstractForecastScaleWarmupAlgorithm end
"""
    forecast_scale_warmup(wu::ThresholdWarmup, c::Number, se::Number, n::Integer,
                           target::Number) -> Number
    forecast_scale_warmup(wu::PlugInWarmup, c::Number, se::Number, n::Integer,
                           target::Number) -> Number
    forecast_scale_warmup(wu::PositivePartWarmup, c::Number, se::Number, n::Integer,
                           target::Number) -> Number

Return the Orthogonal Forecast Scale that a warm-up form takes from a calibration slope and its target.

Each form clips the slope at zero first. A slope that is not finite gives the target in each form, and so does a standard error that is not finite in the two shrinkage forms. [`PlugInWarmup`](@ref) and [`PositivePartWarmup`](@ref) state their formulas.

# Arguments

  - `wu`: The member of [`AbstractForecastScaleWarmupAlgorithm`](@ref).
  - `c`: The calibration slope.
  - `se`: The standard error of the slope.
  - `n`: Number of rows of the history that give at least one pair. Only [`ThresholdWarmup`](@ref) reads it.
  - `target`: The number that the rule falls back to.

# Returns

  - `c::Number`: The Orthogonal Forecast Scale.

# Related

  - [`AbstractForecastScaleWarmupAlgorithm`](@ref)
  - [`ForecastCalibrationSlope`](@ref)
"""
function forecast_scale_warmup(wu::ThresholdWarmup, c::Number, ::Number, n::Integer,
                               target::Number)
    # Both arms take one type, so the default target `1` does not give an `Int` (#2866).
    cc, t = promote(max(c, zero(c)), target)
    if n < wu.min_obs || !isfinite(c)
        return t
    end
    return cc
end
function forecast_scale_warmup(::PlugInWarmup, c::Number, se::Number, ::Integer,
                               target::Number)
    d = forecast_scale_distance(c, se, target)
    if isnothing(d)
        # The target in the type of the formula, which divides the distance by the error.
        return oftype(target + zero(c - target) / oneunit(se), target)
    end
    return target + d^2 / (d^2 + se^2) * d
end
function forecast_scale_warmup(::PositivePartWarmup, c::Number, se::Number, ::Integer,
                               target::Number)
    d = forecast_scale_distance(c, se, target)
    if isnothing(d)
        # The target in the type of the formula, which divides the error by the distance.
        return oftype(target + zero(c - target) / oneunit(se), target)
    end
    return target + max(zero(d), one(d) - se^2 / d^2) * d
end
"""
    forecast_scale_distance(c::Number, se::Number, target::Number) -> Option{<:Number}

Return the distance of the clipped calibration slope from the target, or `nothing` when a shrinkage form takes the target.

The two shrinkage forms of [`AbstractForecastScaleWarmupAlgorithm`](@ref) divide by the squared distance, and they read the standard error. So a slope that is not finite, a standard error that is not finite, and a distance of zero each give `nothing`, and the form returns the target.

# Arguments

  - `c`: The calibration slope.
  - `se`: The standard error of the slope.
  - `target`: The number that the rule falls back to.

# Returns

  - `d::Option{<:Number}`: `max(c, 0) - target`, or `nothing`.

# Related

  - [`forecast_scale_warmup`](@ref)
  - [`PlugInWarmup`](@ref)
  - [`PositivePartWarmup`](@ref)
"""
function forecast_scale_distance(c::Number, se::Number, target::Number)
    if !isfinite(c) || !isfinite(se)
        return nothing
    end
    d = max(c, zero(c)) - target
    return iszero(d) ? nothing : d
end
"""
$(DocStringExtensions.TYPEDEF)

Computes the Orthogonal Forecast Scale as the calibration slope of the orthogonal forecast on the forward idiosyncratic return.

The rule splits each row of the Return Forecast history against the Factor Exposures of that row, and pairs the orthogonal part of each asset with the idiosyncratic return of the asset at the next row. The slope of a weighted regression of the returns on the forecasts, through the origin, is the scale that maps the forecast onto the return it predicts. It is the ``c`` that minimises ``\\sum_{k} q_{k} (b_{k} - c a_{k})^{2}``. Chapter 10 of [grinoldkahn1999](@cite) refines a raw forecast by the coefficient of such a regression. No copy of that work was found. The rule clips the slope at zero and puts no upper bound on it, so it scales up a forecast whose magnitude is too small.

The rule reads the history, so the prior makes it, and a prior whose `rfe` has no history refuses the rule at construction. The default `c` of [`CrossSectionalFactorPrior`](@ref) is one, because the history of a fitted forecast is expensive. A caller who wants the slope states this rule.

# Mathematical definition

```math
\\begin{align}
\\hat{c} &= \\frac{\\sum_{k} q_{k} a_{k} b_{k}}{\\sum_{k} q_{k} a_{k}^{2}}\\,, \\\\
\\mathrm{se} &= \\frac{\\sqrt{\\sum_{k} \\left( q_{k} a_{k} \\left( b_{k} - \\hat{c} a_{k} \\right) \\right)^{2}}}{\\sum_{k} q_{k} a_{k}^{2}}\\,.
\\end{align}
```

Where:

  - ``\\hat{c}``: The calibration slope, before the warm-up form `warmup` takes it.
  - ``\\mathrm{se}``: The heteroskedasticity-consistent standard error of the slope, the HC0 sandwich.
  - ``a_{k}``: Orthogonal part of the forecast of the ``k``-th pair, an asset at a row of the history before the latest.
  - ``b_{k}``: Idiosyncratic return of the same asset at the next row. The rule pools no pair whose target is a Leverage-One Pair, as [`orthogonal_forecast_pairs`](@ref) states.
  - ``q_{k}``: Regression weight of the same asset at the row of the forecast, zero where that weight is not finite.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ForecastCalibrationSlope(;
        warmup::AbstractForecastScaleWarmupAlgorithm = ThresholdWarmup(),
        target::Number = 1
    ) -> ForecastCalibrationSlope

Keywords correspond to the struct's fields.

## Validation

  - `target` is finite and `>= 0`.

# Examples

```jldoctest
julia> ForecastCalibrationSlope().target
1
```

# Related

  - [`AbstractOrthogonalForecastScaleCalibrationAlgorithm`](@ref)
  - [`AbstractForecastScaleWarmupAlgorithm`](@ref)
  - [`forecast_calibration_slope`](@ref)
  - [`orthogonal_forecast_pairs`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)

# References

  - $(ref_dict[:grinoldkahn1999]) Chapter 10. $(ref_dict[:no_original_source])
"""
@concrete struct ForecastCalibrationSlope <:
                 AbstractOrthogonalForecastScaleCalibrationAlgorithm
    """
    The warm-up form, a member of [`AbstractForecastScaleWarmupAlgorithm`](@ref). It decides how much of the slope the rule takes on a short history.
    """
    warmup
    """
    The number that the rule falls back to under [`ThresholdWarmup`](@ref), and that it shrinks the slope towards under the two standard-error forms. It is finite and `>= 0`.
    """
    target
    function ForecastCalibrationSlope(warmup::AbstractForecastScaleWarmupAlgorithm,
                                      target::Number)
        assert_orthogonal_forecast_scale(target)
        return new{typeof(warmup), typeof(target)}(warmup, target)
    end
end
function ForecastCalibrationSlope(;
                                  warmup::AbstractForecastScaleWarmupAlgorithm = ThresholdWarmup(),
                                  target::Number = 1)
    return ForecastCalibrationSlope(warmup, target)
end
function reads_forecast_history(::ForecastCalibrationSlope)
    return true
end
"""
$(DocStringExtensions.TYPEDEF)

The pairs of the orthogonal part of each forecast row and the idiosyncratic return of the next row, pooled over the rows.

This type is an implementation detail and is not intended for direct use. [`orthogonal_forecast_pairs`](@ref) makes it. [`ForecastCalibrationSlope`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`orthogonal_forecast_pairs`](@ref)
  - [`ForecastCalibrationSlope`](@ref)
"""
@concrete struct OrthogonalForecastPairs
    """
    `a`: The orthogonal forecast of each pair.
    """
    a
    """
    `b`: The idiosyncratic return of each pair, at the next row.
    """
    b
    """
    `q`: The weight of each pair.
    """
    q
    """
    `n`: Number of rows that give at least one pair.
    """
    n
end
"""
    orthogonal_forecast_pairs(cs::NamedTuple) -> OrthogonalForecastPairs

Pool the pairs of the orthogonal part of each forecast row and the idiosyncratic return of the next row.

# Algorithm

 1. Split the Return Forecast history with [`cross_sectional_split_history`](@ref), giving the orthogonal part `ap` of each row.
 2. Take the idiosyncratic return of the next row as the target of each row, with [`forward_mean_returns`](@ref) at a horizon and a lag of one, over the residuals that [`forecast_idiosyncratic_returns`](@ref) reads. A target at a Leverage-One Pair is `NaN`, because its residual is zero by construction and is no observation of the return, so the pair drops out.
 3. Pool the pairs of the rows before the latest with [`forecast_calibration_pairs`](@ref), under the regression weights `cs.csfm.rw`.
 4. Count the rows that give at least one pair, giving `n`.

# Arguments

  - $(arg_dict[:cal_ctx_cs])

# Validation

  - The rules of [`cross_sectional_split_history`](@ref).

# Returns

  - `p::OrthogonalForecastPairs`: The orthogonal forecast `a` of each pair, the idiosyncratic return `b` of each pair at the next row, the weight `q` of each pair, and the number `n` of rows that give at least one pair.

# Related

  - [`OrthogonalForecastPairs`](@ref)
  - [`ForecastCalibrationSlope`](@ref)
  - [`cross_sectional_split_history`](@ref)
  - [`forecast_calibration_pairs`](@ref)
"""
function orthogonal_forecast_pairs(cs::NamedTuple)
    ap = cross_sectional_split_history(cs).ap
    csfm = cs.csfm
    # A target at a Leverage-One Pair is zero by construction, so it reads `NaN` (#1572).
    Y = forward_mean_returns(forecast_idiosyncratic_returns(csfm), 1, 1)
    rw::MatNum = csfm.rw
    dates = 1:(size(ap, 1) - 1)
    a, b, q = forecast_calibration_pairs(ap, Y, rw, dates)
    n = count(t -> any(i -> isfinite(ap[t, i]) && isfinite(Y[t, i]), axes(ap, 2)), dates)
    return OrthogonalForecastPairs(a, b, q, n)
end
"""
    forecast_calibration_slope_se(a::AbstractVector{<:Real}, b::AbstractVector{<:Real},
                                  q::AbstractVector{<:Real}, c::Real) -> Real

Return the heteroskedasticity-consistent standard error of a calibration slope through the origin.

[`ForecastCalibrationSlope`](@ref) states the formula, the HC0 sandwich of the weighted regression of `b` on `a`.

# Arguments

  - `a`: The forecast of each pair.
  - `b`: The target of each pair.
  - `q`: The weight of each pair.
  - `c`: The slope, from [`forecast_calibration_slope`](@ref).

# Returns

  - `se::Real`: The standard error. It is `NaN` when no pair has a positive weighted square.

# Related

  - [`forecast_calibration_slope`](@ref)
  - [`ForecastCalibrationSlope`](@ref)
"""
function forecast_calibration_slope_se(a::AbstractVector{<:Real}, b::AbstractVector{<:Real},
                                       q::AbstractVector{<:Real}, c::Real)
    Tf = promote_type(real(eltype(a)), real(eltype(b)), real(eltype(q)), typeof(c))
    meat = zero(Tf)
    den = zero(Tf)
    for k in eachindex(a)
        den += q[k] * a[k]^2
        meat += (q[k] * a[k] * (b[k] - c * a[k]))^2
    end
    return den > zero(Tf) ? sqrt(meat) / den : Tf(NaN)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the Orthogonal Forecast Scale of a Cross-Sectional Factor Prior by the calibration slope of [`ForecastCalibrationSlope`](@ref).

# Algorithm

 1. Read the fit of the prior off `ctx` with [`cross_sectional_context`](@ref).
 2. Pool the pairs with [`orthogonal_forecast_pairs`](@ref).
 3. Take the slope with [`forecast_calibration_slope`](@ref), and its standard error with [`forecast_calibration_slope_se`](@ref).
 4. Return the scale of [`forecast_scale_warmup`](@ref) under `alg.warmup` and `alg.target`.

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that is being resolved. The rule does not read it.
  - `pr`: The factor moments of the nested factor prior. The rule does not read them.
  - `w`: Effective observation weights. The rule does not read them.
  - `slv`: Effective solver. This rule needs none.
  - `ctx`: The site's [`CalibrationContext`](@ref). The rule reads `ctx.cs`.

# Validation

  - The rules of [`cross_sectional_context`](@ref) and of [`orthogonal_forecast_pairs`](@ref).

# Returns

  - `c::Number`: The Orthogonal Forecast Scale, finite and `>= 0`.

# Related

  - [`ForecastCalibrationSlope`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
function (alg::ForecastCalibrationSlope)(::Symbol, ::AbstractPriorResult, ::Any, ::Any, ctx)
    (; a, b, q, n) = orthogonal_forecast_pairs(cross_sectional_context(ctx))
    c = forecast_calibration_slope(a, b, q)
    se = forecast_calibration_slope_se(a, b, q, c)
    return forecast_scale_warmup(alg.warmup, c, se, n, alg.target)
end

"""
$(DocStringExtensions.TYPEDEF)

Repairs the systematic block before the lift of a [`CrossSectionalFactorPrior`](@ref) adds the idiosyncratic block.

The lift runs every step of `mp` on the systematic block in the order of `mp.order`, the `:pdm` step included, as [`factor_lift`](@ref) does. Then it adds the idiosyncratic block and repairs the sum under the estimator that [`matrix_processing_posdef`](@ref) gives for `mp`. The systematic block has rank at most ``K``, so the `:pdm` step runs its full repair at each fit, and it moves the block by round-off alone.

# Mathematical definition

```math
\\begin{align}
\\mathbf{\\Sigma}_{\\mathcal{I}\\mathcal{I}} &= \\operatorname{pdm}\\left(\\operatorname{mp}\\left(\\mathbf{B}_{T,\\,\\mathcal{I}} \\odot \\mathbf{F} \\odot \\mathbf{B}_{T,\\,\\mathcal{I}}^{\\intercal}\\right) + \\mathbf{D}_{\\mathcal{I}\\mathcal{I}}\\right)\\,.
\\end{align}
```

Where:

  - ``\\mathbf{\\Sigma}``: Asset covariance.
  - ``\\operatorname{mp}``: Every step of `mp`, in the order of `mp.order`.
  - ``\\operatorname{pdm}``: The repair under the estimator that [`matrix_processing_posdef`](@ref) gives for `mp`, from [`posdef!`](@ref).
  - ``\\odot``: The product over the support of each row of loadings, from [`support_product`](@ref).
  - ``\\mathbf{B}_{T,\\,\\mathcal{I}}``: The rows of ``\\mathbf{B}_{T}`` at the assets of ``\\mathcal{I}``.
  - $(math_dict[:B_T_cs])
  - $(math_dict[:F_patt])
  - $(math_dict[:D_orth])
  - $(math_dict[:I_inv])

# Constructors

    SystematicRepair() -> SystematicRepair

# Examples

```jldoctest
julia> SystematicRepair()
SystematicRepair()
```

# Related

  - [`AbstractSystematicRepair`](@ref)
  - [`systematic_processing!`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
struct SystematicRepair <: AbstractSystematicRepair end
"""
    systematic_processing!(srep::SystematicRepair, mp::AbstractMatrixProcessingEstimator,
                           sigma::MatNum, X::MatNum, T::Real = size(X, 1);
                           kwargs...) -> MatNum
    systematic_processing!(::Nothing, mp::MatrixProcessing, sigma::MatNum,
                           X::MatNum, T::Real = size(X, 1); kwargs...) -> MatNum

Processes the systematic block of the lift of a [`CrossSectionalFactorPrior`](@ref) in place, under the Systematic Repair rule `srep`.

`nothing` is the default. It does not repair the systematic block before the lift adds the idiosyncratic block. The lift then repairs the sum under `mp.pdm`, and that repair is the one repair of the asset covariance. A sum that is positive definite passes it unchanged, so the lift does no repair of a block that is positive semidefinite to round-off.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`SystematicRepair`](@ref): run [`sample_matrix_processing!`](@ref) of `mp` on `sigma` with `T`, every step included.
 2. `nothing`: run [`matrix_processing_step!`](@ref) with `T` for each step of `mp.order` except `:pdm`, in that order. Then replace `sigma` by its symmetric part ``(\\boldsymbol{\\Sigma} + \\boldsymbol{\\Sigma}^{\\intercal}) / 2``. The product of the loadings and the factor covariance is symmetric only to rounding, and [`posdef!`](@ref) accepts the sum without a repair only when it is exactly symmetric.

# Arguments

  - $(arg_dict[:srep])
  - `mp`: Matrix processing estimator. `nothing` reads its steps one by one, so it takes a [`MatrixProcessing`](@ref) alone.
  - `sigma`: The systematic block, `investable assets × investable assets`.
  - `X`: The asset return scenarios of the investable assets, `scenarios × investable assets`.
  - `T`: The effective number of observations of the factor covariance that the block projects, which the denoising step reads. [`cross_sectional_lift`](@ref) passes the count that the factor prior states. It is `size(X, 1)` by default.
  - `kwargs...`: Additional keyword arguments passed to the steps of `mp`.

# Returns

  - `sigma::MatNum`: The systematic block, modified in place.

# Related

  - [`AbstractSystematicRepair`](@ref)
  - [`cross_sectional_lift`](@ref)
  - [`matrix_processing!`](@ref)
"""
function systematic_processing!(::SystematicRepair, mp::AbstractMatrixProcessingEstimator,
                                sigma::MatNum, X::MatNum, T::Real = size(X, 1); kwargs...)
    return sample_matrix_processing!(mp, sigma, X, T; kwargs...)
end
function systematic_processing!(::Nothing, mp::MatrixProcessing, sigma::MatNum, X::MatNum,
                                T::Real = size(X, 1); kwargs...)
    for step in mp.order
        if step !== :pdm
            matrix_processing_step!(Val(step), mp, sigma, X, T; kwargs...)
        end
    end
    # The product of the loadings and the factor covariance is symmetric only to rounding, and
    # the repair of the sum takes a matrix with no Newton step only when it is exactly symmetric.
    LinearAlgebra.hermitianpart!(sigma)
    return sigma
end
"""
    assert_systematic_repair(srep::AbstractSystematicRepair,
                             mp::AbstractMatrixProcessingEstimator) -> nothing
    assert_systematic_repair(::Nothing, mp::AbstractMatrixProcessingEstimator) -> nothing

Checks that the Systematic Repair rule of a [`CrossSectionalFactorPrior`](@ref) can process the systematic block under its matrix processing estimator.

# Algorithm

The method that Julia selects is the algorithm.

 1. Every rule accepts every `mp`. A rule of a caller states its own needs in its method of [`systematic_processing!`](@ref).
 2. `nothing` reads the steps of `mp` one by one, so it accepts a [`MatrixProcessing`](@ref) alone. Without this check, another estimator fails at the fit with a `MethodError` of [`systematic_processing!`](@ref).

# Arguments

  - $(arg_dict[:srep])
  - `mp`: Matrix processing estimator of the prior.

# Validation

  - Under `nothing`, `mp` is a [`MatrixProcessing`](@ref).

# Returns

  - `nothing`.

# Related

  - [`AbstractSystematicRepair`](@ref)
  - [`systematic_processing!`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function assert_systematic_repair(::AbstractSystematicRepair,
                                  ::AbstractMatrixProcessingEstimator)
    return nothing
end
function assert_systematic_repair(::Nothing, mp::AbstractMatrixProcessingEstimator)
    @argcheck(isa(mp, MatrixProcessing),
              ArgumentError("srep = nothing runs the steps of mp one by one, so it takes a MatrixProcessing alone, and mp is a $(nameof(typeof(mp))). Use srep = SystematicRepair(), which runs matrix_processing! of mp on the systematic block, or pass a MatrixProcessing."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Folds each part of a [`CrossSectionalFactorPrior`](@ref) that has a fold, and fits every other part again at each step of the carry fold. This is the default Carry Rule.

The rule accepts every configuration. The carry fold fits a part that does not fold again over every row that the part reads, and [`carry_growing_parts`](@ref) lists such parts. So the call with no data equals the batch fit over the folded observations. The cost of that refit grows with the stream:

  - A factor or a Return Forecast with no finite look-back makes the carry keep every panel row, so each step computes its Factor Exposures over every row.
  - A Return Forecast with no fold of its rows fits again over every row at each call with no data.
  - A `ve` that does not fold fits every idiosyncratic return again at each step.
  - A factor prior `pe` that does not fold fits every factor return again at each call with no data.
  - A [`BatchChoice`](@ref) with an automatic dropped member writes every carried factor return on the new factor axis at each step that moves the member.
  - A constrained Factor Family makes each call with no data fold the factor prior again over every carried factor return. Each answer puts the returns on the zero-sum condition of its latest observation, as [`latest_condition_returns`](@ref) states. The steps fold no factor prior.
  - A `ce` that does not fold, such as a [`BlockDiagonalCovariance`](@ref), estimates the idiosyncratic correlation again at each call with no data. It reads every standardised idiosyncratic return. A `ce` that folds, such as a [`ThresholdedCovariance`](@ref) of an [`ExpWeightedCovariance`](@ref), folds the rows of each step. The default `nothing` reads no residual.

[`FoldOnly`](@ref) refuses such a prior in its constructor instead.

# Constructors

    FoldOrRefit() -> FoldOrRefit

# Examples

```jldoctest
julia> FoldOrRefit()
FoldOrRefit()
```

# Related

  - [`AbstractCarryRule`](@ref)
  - [`FoldOnly`](@ref)
  - [`carry_growing_parts`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
struct FoldOrRefit <: AbstractCarryRule end
"""
$(DocStringExtensions.TYPEDEF)

Accepts only a [`CrossSectionalFactorPrior`](@ref) whose every step of the carry fold has a cost that does not grow with the stream.

The constructor of the prior refuses a configuration that holds a part from [`carry_growing_parts`](@ref), and names each such part and the method that it lacks. A bounded window passes. A factor whose Descriptors state a finite [`lookback`](@ref) makes the carry keep that many rows alone. On the configurations that the rule accepts, the carry fold runs the same step as under [`FoldOrRefit`](@ref), so the call with no data equals the batch fit. A step where an Empty Factor comes alive folds the factor prior again over every carried factor return, at most once for each factor, as [`cross_sectional_step_factors`](@ref) states. The data decide that step and the configuration does not, so the rule does not refuse it.

With a constrained Factor Family the steps fold no factor prior, and each call with no data folds it over every carried factor return. That call is not a step, so the rule accepts the family.

# Constructors

    FoldOnly() -> FoldOnly

# Examples

```jldoctest
julia> FoldOnly()
FoldOnly()
```

# Related

  - [`AbstractCarryRule`](@ref)
  - [`FoldOrRefit`](@ref)
  - [`assert_carry_rule`](@ref)
  - [`carry_growing_parts`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
struct FoldOnly <: AbstractCarryRule end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Lists the parts of a [`CrossSectionalFactorPrior`](@ref) whose step cost on the carry fold grows with the number of folded observations.

Each entry names the part and the method that it lacks. The test reads the configuration alone, so the constructor of the prior can run it.

# Algorithm

 1. For each factor `name => xe`, list the factor when [`carry_lookback`](@ref) of `xe` is `nothing`. The carry then keeps every panel row.
 2. List `rfe` when [`cross_sectional_forecast_reads_panel`](@ref) answers `true`, because the forecast fits again over every row. Otherwise list it when its [`carry_lookback`](@ref) is `nothing`, because the carry keeps every row under it.
 3. List `ve` when [`supports_partial_fit`](@ref) answers `false`.
 4. List `pe` when [`carry_folds`](@ref) answers `false`.
 5. List `ce` when [`cross_sectional_correlation_folds`](@ref) answers `false`, because the idiosyncratic correlation then has no fold.
 6. List `choice` with [`carry_choice_parts`](@ref) when it is a [`BatchChoice`](@ref) with an automatic dropped member, because a step that moves the member writes every carried factor return on the new factor axis.

# Arguments

  - `cfg`: The prior, or a `NamedTuple` of its fields `factors`, `pe`, `ve`, `rfe`, `ce`, `choice` and `families`.

# Returns

  - `parts::Vector{String}`: One description for each part that grows, empty when no part grows.

# Related

  - [`assert_carry_rule`](@ref)
  - [`FoldOrRefit`](@ref)
  - [`FoldOnly`](@ref)
  - [`cross_sectional_carry_rows`](@ref)
"""
function carry_growing_parts(cfg::Union{CrossSectionalFactorPrior, NamedTuple})::Vector{String}
    return vcat(String[],
                (carry_growing_part(isnothing(carry_lookback(xe)),
                                    "the factor \"$name\" ($(nameof(typeof(xe)))) has no finite look-back, so the carry keeps every panel row. Each of its Descriptors needs a method of `lookback`")
                 for (name, xe) in cfg.factors)..., carry_forecast_parts(cfg.rfe),
                carry_growing_part(!supports_partial_fit(cfg.ve),
                                   "`ve` ($(nameof(typeof(cfg.ve)))) does not fold, so each step fits every idiosyncratic return again. It needs a method of `partial_fit!` and of `supports_partial_fit`"),
                carry_growing_part(!carry_folds(cfg.pe),
                                   "the factor prior `pe` ($(nameof(typeof(cfg.pe)))) does not fold, so it fits every factor return again. It needs a method of `carry_folds`, beside `partial_fit!` and `prior` with no data. An `EmpiricalPrior` folds when its `me` and `ce` answer `supports_partial_fit`"),
                carry_growing_part(!cross_sectional_correlation_folds(cfg.ce),
                                   "`ce` ($(nameof(typeof(cfg.ce)))) does not fold, so it estimates the idiosyncratic correlation again over every row. Set `ce = nothing` for a diagonal, or give an estimator that answers `supports_partial_fit`, such as a `ThresholdedCovariance` of one"),
                carry_choice_parts(cfg.choice, cfg.families))
end
"""
    carry_choice_parts(choice::AbstractChoiceRule, families) -> Vector{String}
    carry_choice_parts(choice::BatchChoice, families::AbstractVector{<:Pair})
        -> Vector{String}

Describes the Choice Rule of a [`CrossSectionalFactorPrior`](@ref) when its step cost on the carry fold grows with the stream.

A [`BatchChoice`](@ref) chooses each automatic dropped member again at each step. A step that moves it writes every carried factor return on the new factor axis, as [`cross_sectional_fold_move`](@ref) states, so the cost of that step grows with the stream. A named member, or a [`PinnedChoice`](@ref), never moves.

# Algorithm

The method that Julia selects is the algorithm.

 1. A rule other than [`BatchChoice`](@ref), or a prior with no constrained Factor Family, does not grow.
 2. A [`BatchChoice`](@ref) grows when a family names no dropped member.

# Arguments

  - `choice`: The Choice Rule of the prior.
  - `families`: The constrained Factor Families of the prior, or `nothing`.

# Returns

  - `parts::Vector{String}`: One description when the choice grows, and an empty vector otherwise.

# Related

  - [`carry_growing_parts`](@ref)
  - [`cross_sectional_fold_choice`](@ref)
"""
function carry_choice_parts(::AbstractChoiceRule, ::Any)::Vector{String}
    return String[]
end
function carry_choice_parts(::BatchChoice, families::AbstractVector{<:Pair})::Vector{String}
    auto = [String(first(p)) for p in families if isnothing(last(p))]
    if isempty(auto)
        return String[]
    end
    return ["`choice = BatchChoice()` chooses the dropped member of the Factor Families $(auto) again at each step, and a step that moves it writes every carried factor return on the new factor axis. Set `choice = PinnedChoice()`, or name the member to drop, as in \"$(first(auto))\" => \"$(first(auto))=<member>\""]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the description of one part of a [`CrossSectionalFactorPrior`](@ref) in a vector when the part grows, and an empty vector otherwise.

# Arguments

  - `grows`: Whether the step cost of the part grows with the stream.
  - `msg`: The description of the part.

# Returns

  - `parts::Vector{String}`: `[msg]` when `grows` is `true`, and an empty vector otherwise.

# Related

  - [`carry_growing_parts`](@ref)
"""
function carry_growing_part(grows::Bool, msg::String)::Vector{String}
    return grows ? [msg] : String[]
end
"""
    carry_forecast_parts(rfe::Nothing) -> Vector{String}
    carry_forecast_parts(rfe::AbstractReturnForecastEstimator) -> Vector{String}

Describes the Return Forecast of a [`CrossSectionalFactorPrior`](@ref) when its step cost on the carry fold grows with the stream.

# Algorithm

The method that Julia selects is the algorithm.

 1. An absent forecast does not grow.
 2. A forecast for which [`cross_sectional_forecast_reads_panel`](@ref) answers `true` fits again over every row at each call with no data.
 3. Any other forecast whose [`carry_lookback`](@ref) is `nothing` makes the carry keep every panel row. A Descriptor of its scores that carries a state counts one row there.

# Arguments

  - `rfe`: The Return Forecast Estimator, or `nothing`.

# Returns

  - `parts::Vector{String}`: One description when the forecast grows, and an empty vector otherwise.

# Related

  - [`carry_growing_parts`](@ref)
  - [`cross_sectional_carry_rows`](@ref)
"""
function carry_forecast_parts(::Nothing)::Vector{String}
    return String[]
end
function carry_forecast_parts(rfe::AbstractReturnForecastEstimator)::Vector{String}
    reads = cross_sectional_forecast_reads_panel(rfe)
    return vcat(carry_growing_part(reads,
                                   "the Return Forecast `rfe` ($(nameof(typeof(rfe)))) has no fold of its rows in this configuration, so it fits again over every row"),
                carry_growing_part(!reads && isnothing(carry_lookback(rfe)),
                                   "the Return Forecast `rfe` ($(nameof(typeof(rfe)))) has no finite look-back, so the carry keeps every panel row. Each Descriptor of its scores needs a method of `lookback`"))
end
"""
    assert_carry_rule(carry::FoldOrRefit, cfg) -> nothing
    assert_carry_rule(carry::FoldOnly, cfg) -> nothing

Applies the Carry Rule of a [`CrossSectionalFactorPrior`](@ref) to its configuration.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`FoldOrRefit`](@ref) accepts every configuration.
 2. [`FoldOnly`](@ref) refuses a configuration for which [`carry_growing_parts`](@ref) lists a part.

# Arguments

  - `carry`: The Carry Rule of the prior.
  - `cfg`: The prior, or a `NamedTuple` of its fields `factors`, `pe`, `ve`, `rfe`, `ce`, `choice` and `families`.

# Validation

  - Under [`FoldOnly`](@ref), no part grows. Raises one `ArgumentError` that names every part that grows and the method that each part lacks.

# Returns

  - `nothing`.

# Related

  - [`AbstractCarryRule`](@ref)
  - [`carry_growing_parts`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function assert_carry_rule(::FoldOrRefit, ::Any)
    return nothing
end
function assert_carry_rule(::FoldOnly, cfg::Union{CrossSectionalFactorPrior, NamedTuple})
    parts = carry_growing_parts(cfg)
    @argcheck(isempty(parts),
              ArgumentError("carry = FoldOnly() refuses this CrossSectionalFactorPrior, because the cost of a step of its carry fold grows with the stream for each part below.\n" *
                            join(map(p -> "  - " * p * ".", parts), "\n") *
                            "\nUse carry = FoldOrRefit(), which fits these parts again at each step and stays exact. A batch fit and the refit under Online ignore the Carry Rule, so they take FoldOrRefit() too."))
    return nothing
end

export PrecisionBlend, CurrentForecastError, ForecastHistoryError, SteinShrinkage,
       ForecastCalibrationSlope, ThresholdWarmup, PlugInWarmup, PositivePartWarmup
public AbstractForecastErrorAlgorithm, AbstractForecastScaleWarmupAlgorithm,
       spanned_forecast_sample, forecast_scale_warmup
export SystematicRepair, FoldOrRefit, FoldOnly
public AbstractSystematicRepair, systematic_processing!, AbstractCarryRule,
       assert_carry_rule
