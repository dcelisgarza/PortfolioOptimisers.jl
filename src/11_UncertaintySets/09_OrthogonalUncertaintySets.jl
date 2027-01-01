"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the scalings that size each direction inside the Orthogonal Subspace.

A member states the ``r \\times r`` matrix ``\\mathbf{\\Lambda}`` of the mean set, and the square root of that matrix maps the coordinates of the ball onto the basis of the subspace. Every member confines the set to the same subspace, so a scaling changes the shape of the set alone, and the radius reads the same ``r`` degrees of freedom under each member. `nothing` in the place of a member scales no direction, so ``\\mathbf{\\Lambda} = \\mathbf{I}_{r}``.

# Interfaces

## `orthogonal_scaling`

  - `orthogonal_scaling(scaling::AbstractOrthogonalScaling, G::MatNum, rr::AbstractLoadingsRegressionResult) -> MatNum`: Returns ``\\mathbf{\\Lambda}``, ``r \\times r``, symmetric and positive semi-definite.

# Related

  - [`IdiosyncraticVarianceScaling`](@ref)
  - [`orthogonal_scaling`](@ref)
  - [`OrthogonalUncertaintySet`](@ref)
"""
abstract type AbstractOrthogonalScaling <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Sizes each direction of the Orthogonal Subspace by the idiosyncratic covariance projected onto it.

A direction that the factors leave noisy gets more uncertainty than a quiet one, where the default `scaling = nothing` gives both the same. The loadings block must carry an idiosyncratic covariance, and a block whose `esigma` is unset refuses.

# Mathematical definition

```math
\\begin{align}
\\mathbf{\\Lambda} &= \\mathbf{G}^{\\intercal}\\mathbf{D}\\mathbf{G}\\,.
\\end{align}
```

Where:

  - $(math_dict[:Lambda_orth])
  - $(math_dict[:G_orth])
  - $(math_dict[:D_orth])

# Algorithm

The branch of [`orthogonal_scaling`](@ref) that this tag selects runs these steps.

 1. Read `D`, the idiosyncratic covariance of `rr`. A stored matrix is read whole, with its off-diagonal entries. A stored variance vector is read as a `LinearAlgebra.Diagonal`, so the ``N \\times N`` matrix is never materialised. An unset `esigma` refuses through [`idiosyncratic_variances`](@ref).
 2. Form `lambda` by the definition above.
 3. Return the symmetric part of `lambda`. The product carries a round-off asymmetry, and the caller's square root reads a symmetric matrix.

# Examples

```jldoctest
julia> IdiosyncraticVarianceScaling()
IdiosyncraticVarianceScaling()
```

# Related

  - [`AbstractOrthogonalScaling`](@ref)
  - [`orthogonal_scaling`](@ref)
  - [`idiosyncratic_variances`](@ref)
"""
struct IdiosyncraticVarianceScaling <: AbstractOrthogonalScaling end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the rules for the idiosyncratic variance of a Leverage-One Pair.

An asset that is alone in a level of a one-hot factor is a Leverage-One Pair. Its residual is zero by construction, so its idiosyncratic variance states nothing. The variance is zero for an asset that was always alone, and it decays for an asset that lost its last sibling. A rule of this family states the variance that the metric, the scaling and the radius of the set read in its place.

[`orthogonality_weights`](@ref) shows when the variance matters. Every rule gives the same two sets when the latest loadings give the asset a direction of the factor span of its own. The rules differ when those loadings hold another asset of the same level. An example is an investable asset of the same industry outside the estimation universe. Another example is an asset that enters the industry at the latest observation, because the last fit reads earlier exposures.

# Interfaces

A rule is a marker for dispatch, and it holds no data. The estimator holds it in its `leverage_one_variance` field. To implement a new rule, subtype `AbstractLeverageOneVariance` and implement the following method:

## `leverage_one_variance_value`

  - `leverage_one_variance_value(rule::MyLeverageOneVariance, d::VecNum) -> Number`: The variance that each Leverage-One Pair takes.

### Arguments

  - `rule`: The concrete subtype instance.
  - `d`: The idiosyncratic variances of the other assets. It is empty when every asset is a Leverage-One Pair.

### Returns

  - `v::Number`: The variance, finite and `>= 0`. A zero gives the asset an infinite weight under [`InverseIdiosyncraticVarianceMetric`](@ref).

# Related

  - [`MeanLeverageOneVariance`](@ref)
  - [`ZeroLeverageOneVariance`](@ref)
  - [`leverage_one_variance_value`](@ref)
  - [`leverage_one_variance_block`](@ref)
  - [`OrthogonalUncertaintySet`](@ref)
  - [`AbstractLeverageOneMask`](@ref)
"""
abstract type AbstractLeverageOneVariance <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

State the idiosyncratic variance of a Leverage-One Pair as the mean variance of the other assets.

This is the default rule of an [`OrthogonalUncertaintySet`](@ref). The asset then has the specific risk of an average asset. When the latest loadings hold another asset of the same level, the two share the penalty of the pair. The value is on the scale of the other variances, so the decomposition of the weighted loadings keeps its precision.

# Examples

```jldoctest
julia> MeanLeverageOneVariance()
MeanLeverageOneVariance()
```

# Related

  - [`AbstractLeverageOneVariance`](@ref)
  - [`ZeroLeverageOneVariance`](@ref)
"""
struct MeanLeverageOneVariance <: AbstractLeverageOneVariance end
"""
$(DocStringExtensions.TYPEDEF)

State the idiosyncratic variance of a Leverage-One Pair as zero.

The rule takes the exact fit as it stands, so the return of the asset is the return of its level. Under [`InverseIdiosyncraticVarianceMetric`](@ref) the asset has an infinite weight, and the set is the limit of the sets of a weight that grows. The covariance set gives the asset no penalty. When the latest loadings hold another asset of the same level, that asset pays the penalty of the pair alone.

# Examples

```jldoctest
julia> ZeroLeverageOneVariance()
ZeroLeverageOneVariance()
```

# Related

  - [`AbstractLeverageOneVariance`](@ref)
  - [`MeanLeverageOneVariance`](@ref)
  - [`weighted_factor_basis`](@ref)
"""
struct ZeroLeverageOneVariance <: AbstractLeverageOneVariance end
"""
    leverage_one_variance_value(rule::MeanLeverageOneVariance, d::VecNum) -> Number
    leverage_one_variance_value(rule::ZeroLeverageOneVariance, d::VecNum) -> Number

Return the idiosyncratic variance that a rule states for each Leverage-One Pair.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`MeanLeverageOneVariance`](@ref): return the mean of `d`, or one when `d` is empty. The metric then weighs every asset equally.
 2. [`ZeroLeverageOneVariance`](@ref): return zero.

# Arguments

  - `rule`: The rule of the estimator.
  - `d`: The idiosyncratic variances of the other assets.

# Returns

  - `v::Number`: The variance of each Leverage-One Pair.

# Related

  - [`AbstractLeverageOneVariance`](@ref)
  - [`leverage_one_variance_block`](@ref)
"""
function leverage_one_variance_value(::MeanLeverageOneVariance, d::VecNum)::Number
    return isempty(d) ? one(eltype(d)) : Statistics.mean(d)
end
function leverage_one_variance_value(::ZeroLeverageOneVariance, d::VecNum)::Number
    return zero(eltype(d))
end
"""
    leverage_one_assets(rr::AbstractLoadingsRegressionResult) -> Nothing
    leverage_one_assets(rr::CrossSectionalFactorModel) -> Option{<:AbstractVector{Bool}}

Return the assets of a loadings block whose latest idiosyncratic variance states nothing.

# Algorithm

 1. Return `nothing` for a block that carries no cross-sectional fit, or when [`leverage_one_variance_marks`](@ref) gives no mask for the rule `variance_leverage_one_mask` of the block. Under [`MaskedLeverageOne`](@ref) each finite variance rests on true residuals, so no asset has a mark.
 2. Mark each asset that [`variance_states_nothing`](@ref) answers `true` for at the latest observation, under the active mask of the block.
 3. Return the marks, or `nothing` when no asset has one.

# Arguments

  - `rr`: Fitted loadings block.

# Returns

  - `marks::Option{<:AbstractVector{Bool}}`: One entry per asset, or `nothing`.

# Related

  - [`variance_states_nothing`](@ref)
  - [`leverage_one_variance_marks`](@ref)
  - [`leverage_one_variance_block`](@ref)
  - [`orthogonality_weights`](@ref)
"""
function leverage_one_assets(::AbstractLoadingsRegressionResult)::Nothing
    return nothing
end
function leverage_one_assets(rr::CrossSectionalFactorModel)::Option{<:AbstractVector{Bool}}
    csr = rr.csr
    h1 = if isnothing(csr)
        nothing
    else
        leverage_one_variance_marks(rr.variance_leverage_one_mask, csr.h1)
    end
    if isnothing(h1)
        return nothing
    end
    t = size(h1, 1)
    marks = [variance_states_nothing(h1, csr.eps, rr.vs, rr.amr, t, i) for i in axes(h1, 2)]
    return any(marks) ? marks : nothing
end
"""
    leverage_one_variance_block(rule::AbstractLeverageOneVariance,
                                rr::AbstractLoadingsRegressionResult)
        -> AbstractLoadingsRegressionResult

Return a loadings block with the variance that a rule states for each Leverage-One Pair.

An [`OrthogonalUncertaintySet`](@ref) reads the block once here. Its metric, its scaling and its radius then read one variance for each asset.

# Algorithm

 1. Take the marked assets with [`leverage_one_assets`](@ref). Return `rr` itself when there is none, or when `rr` carries no `esigma`.
 2. Read `d` with [`idiosyncratic_variances`](@ref), and take `v` with [`leverage_one_variance_value`](@ref) over its entries at the other assets.
 3. Write `v` in `d` at each marked asset.
 4. Return `rr` with the covariance that [`replaced_idiosyncratic_covariance`](@ref) gives at `d`.

# Arguments

  - `rule`: The rule of the estimator.
  - `rr`: Fitted loadings block.

# Returns

  - `rr::AbstractLoadingsRegressionResult`: The block, with a new `esigma` when an asset is marked.

# Related

  - [`AbstractLeverageOneVariance`](@ref)
  - [`leverage_one_assets`](@ref)
  - [`replaced_idiosyncratic_covariance`](@ref)
  - [`orthogonal_factor_span`](@ref)
"""
function leverage_one_variance_block(rule::AbstractLeverageOneVariance,
                                     rr::AbstractLoadingsRegressionResult)::AbstractLoadingsRegressionResult
    marks = leverage_one_assets(rr)
    if isnothing(marks) || isnothing(rr.esigma)
        return rr
    end
    d = idiosyncratic_variances(rr)
    v = leverage_one_variance_value(rule, d[.!marks])
    esigma = replaced_idiosyncratic_covariance(rr.esigma, ifelse.(marks, v, d))
    return rebuild_struct(rr, (; esigma = esigma))
end
"""
    mean_error_block(horizon::Nothing, pr::AbstractPriorResult,
                     rr::AbstractLoadingsRegressionResult)
    mean_error_block(horizon::Number, pr::AbstractPriorResult,
                     rr::AbstractLoadingsRegressionResult)

Gives the loadings block whose idiosyncratic covariance scales the error of the mean of `pr`.

The block of `pr` describes one period. An error of the mean over a horizon is the one-period error times the slope of [`horizon_mean_slope`](@ref). Each entry of the covariance takes the slopes of its two assets.

# Arguments

  - `horizon`: The horizon of `pr`, or `nothing`.
  - `pr`: Prior result.
  - `rr`: Fitted loadings block, over one period.

# Returns

  - `rr::AbstractLoadingsRegressionResult`: The block, which is `rr` itself with no `horizon`. A block with no `esigma` keeps none.

# Related

  - [`horizon_mean_slope`](@ref)
  - [`horizon_residual_block`](@ref)
  - [`orthogonal_mu_set`](@ref)
"""
function mean_error_block(::Nothing, ::AbstractPriorResult,
                          rr::AbstractLoadingsRegressionResult)
    return rr
end
function mean_error_block(horizon::Number, pr::AbstractPriorResult,
                          rr::AbstractLoadingsRegressionResult)
    j = horizon_mean_slope(horizon, pr.mu)
    return rebuild_struct(rr, (; esigma = slope_scaled_covariance(rr.esigma, j)))
end
"""
    slope_scaled_covariance(esigma::VecNum, j::VecNum) -> VecNum
    slope_scaled_covariance(esigma::MatNum, j::VecNum) -> MatNum
    slope_scaled_covariance(esigma::Nothing, j::VecNum) -> Nothing

Gives an idiosyncratic covariance over returns that are each multiplied by a slope.

# Arguments

  - `esigma`: The idiosyncratic variances, the idiosyncratic covariance, or `nothing`.
  - `j`: The slope of each asset.

# Returns

  - `esigma::Option{<:VecNum_MatNum}`: The covariance of the scaled returns, in the form of the input.

# Related

  - [`mean_error_block`](@ref)
"""
function slope_scaled_covariance(::Nothing, ::VecNum)
    return nothing
end
function slope_scaled_covariance(esigma::VecNum, j::VecNum)
    return j .^ 2 .* esigma
end
function slope_scaled_covariance(esigma::MatNum, j::VecNum)
    return j .* esigma .* transpose(j)
end
"""
    horizon_residual_block(horizon::Nothing, pr::AbstractPriorResult,
                           rr::AbstractLoadingsRegressionResult)
    horizon_residual_block(horizon::Number, pr::AbstractPriorResult,
                           rr::AbstractLoadingsRegressionResult)

Gives the loadings block with the idiosyncratic covariance over the horizon of `pr`.

Compounding is not additive, so the residual part over a horizon is the part of the covariance that vanishes without the one-period residual covariance. For a prior that states a `one_period_sigma`, ``\\mathcal{C}_{h}`` is the map of [`compounded_posterior`](@ref), and [`posterior_residual`](@ref) takes the block out of the new returns alone.

# Mathematical definition

```math
\\begin{align}
\\mathbf{D}_{h} &= \\mathcal{C}_{h}\\left(\\mathbf{\\Sigma}_{1}\\right) - \\mathcal{C}_{h}\\left(\\mathbf{\\Sigma}_{1} - \\mathbf{D}\\right)\\,.
\\end{align}
```

Where:

  - ``\\mathbf{D}_{h}``: Idiosyncratic covariance over the horizon ``h``.
  - ``\\mathcal{C}_{h}``: The map of [`compounded_covariance`](@ref) to ``h`` periods, at the one-period mean of `pr`.
  - ``\\mathbf{\\Sigma}_{1}``: The one-period image of the covariance of `pr`.
  - ``\\mathbf{D}``: Idiosyncratic covariance over one period.

# Arguments

  - `horizon`: The horizon of `pr`, or `nothing`.
  - `pr`: Prior result.
  - `rr`: Fitted loadings block, over one period.

# Returns

  - `rr::AbstractLoadingsRegressionResult`: The block, which is `rr` itself with no `horizon`. A block with no `esigma` keeps none.

# Related

  - [`compounded_covariance`](@ref)
  - [`mean_error_block`](@ref)
  - [`orthogonal_factor_span`](@ref)
  - [`orthogonal_sigma_set`](@ref)
"""
function horizon_residual_block(::Nothing, ::AbstractPriorResult,
                                rr::AbstractLoadingsRegressionResult)
    return rr
end
function horizon_residual_block(horizon::Number, pr::AbstractPriorResult,
                                rr::AbstractLoadingsRegressionResult)
    mu, sigma = one_period_moments(pr)
    process = process_covariance(horizon, pr, sigma)
    # A posterior holds the error of its mean beside the new returns, and the block is a part
    # of the new returns alone.
    esigma = if process === sigma
        compounded_residual(rr.esigma, mu, sigma, horizon)
    else
        posterior_residual(rr.esigma, mu, process, sigma, horizon)
    end
    return rebuild_struct(rr, (; esigma = esigma))
end
"""
    compounded_residual(esigma::VecNum, mu::VecNum, sigma::MatNum, horizon::Number) -> VecNum
    compounded_residual(esigma::MatNum, mu::VecNum, sigma::MatNum, horizon::Number) -> MatNum
    compounded_residual(esigma::Nothing, mu::VecNum, sigma::MatNum,
                        horizon::Number) -> Nothing

Gives the part of a compounded covariance that a one-period residual covariance adds.

The entry of an asset pair with no residual covariance is zero. The method for a vector thus computes the diagonal alone, with the scalar form of [`compounded_covariance`](@ref).

# Arguments

  - `esigma`: The one-period idiosyncratic variances, the one-period idiosyncratic covariance, or `nothing`.
  - `mu`: The one-period mean of the assets.
  - `sigma`: The one-period covariance of the assets, with the residual part.
  - `horizon`: The number of periods.

# Returns

  - `esigma::Option{<:VecNum_MatNum}`: The residual part over the horizon, in the form of the input.

# Related

  - [`horizon_residual_block`](@ref)
  - [`compounded_covariance`](@ref)
"""
function compounded_residual(::Nothing, ::VecNum, ::MatNum, ::Number)
    return nothing
end
function compounded_residual(esigma::VecNum, mu::VecNum, sigma::MatNum, horizon::Number)
    e = convert(promote_type(eltype(esigma), eltype(mu), eltype(sigma)), horizon)
    return map(mu, LinearAlgebra.diag(sigma), esigma) do m, s, d
        g = (one(m) + m)^2
        return exp(2 * e * log1p(m)) *
               (expm1(e * log1p(s / g)) - expm1(e * log1p((s - d) / g)))
    end
end
function compounded_residual(esigma::MatNum, mu::VecNum, sigma::MatNum, horizon::Number)
    return compounded_covariance(mu, mu, sigma, horizon) -
           compounded_covariance(mu, mu, sigma - esigma, horizon)
end
"""
    posterior_residual(esigma::Nothing, mu::VecNum, process_sigma::MatNum, sigma::MatNum,
                       horizon::Number) -> Nothing
    posterior_residual(esigma::VecNum, mu::VecNum, process_sigma::MatNum, sigma::MatNum,
                       horizon::Number) -> VecNum
    posterior_residual(esigma::MatNum, mu::VecNum, process_sigma::MatNum, sigma::MatNum,
                       horizon::Number) -> MatNum

Gives the part of the covariance of a posterior over the horizon that a one-period residual covariance adds.

The residual is a part of the returns that are new in each period. The error of the posterior mean stays as it is when the residual goes.

# Arguments

  - `esigma`: The one-period idiosyncratic variances, the one-period idiosyncratic covariance, or `nothing`.
  - `mu`: The one-period mean of the assets.
  - `process_sigma`: The one-period covariance of the new returns, from [`process_covariance`](@ref).
  - `sigma`: The one-period covariance of the posterior.
  - `horizon`: The number of periods.

# Returns

  - `esigma::Option{<:VecNum_MatNum}`: The residual part over the horizon, in the form of the input.

# Related

  - [`horizon_residual_block`](@ref)
  - [`compounded_posterior`](@ref)
  - [`compounded_residual`](@ref)
"""
function posterior_residual(::Nothing, ::VecNum, ::MatNum, ::MatNum, ::Number)
    return nothing
end
function posterior_residual(esigma::VecNum, mu::VecNum, process_sigma::MatNum,
                            sigma::MatNum, horizon::Number)
    return LinearAlgebra.diag(posterior_residual(LinearAlgebra.diagm(esigma), mu,
                                                 process_sigma, sigma, horizon))
end
function posterior_residual(esigma::MatNum, mu::VecNum, process_sigma::MatNum,
                            sigma::MatNum, horizon::Number)
    _, whole = compounded_posterior(horizon, mu, process_sigma, sigma)
    _, rest = compounded_posterior(horizon, mu, process_sigma - esigma, sigma - esigma)
    return whole - rest
end
"""
    sloped_loadings(j::Nothing, B::MatNum) -> MatNum
    sloped_loadings(j::VecNum, B::MatNum) -> MatNum

Gives the loadings of the mean over the horizon on the factors.

An error of a factor mean moves the one-period mean along the loadings. It moves the mean over the horizon along the loadings times the slope of each asset. The two sets of a prior with a horizon spare the span of the answer.

# Arguments

  - `j`: The slopes of [`horizon_mean_slope`](@ref), or `nothing`.
  - `B`: The effective loadings over one period.

# Returns

  - `B::MatNum`: The loadings, which are `B` itself for `nothing`.

# Related

  - [`horizon_mean_slope`](@ref)
  - [`orthogonal_factor_span`](@ref)
"""
function sloped_loadings(::Nothing, B::MatNum)
    return B
end
function sloped_loadings(j::VecNum, B::MatNum)
    return j .* B
end
"""
    replaced_idiosyncratic_covariance(esigma::VecNum, d::VecNum) -> VecNum
    replaced_idiosyncratic_covariance(esigma::MatNum, d::VecNum) -> MatNum

Return an idiosyncratic covariance with the diagonal `d` and the correlation of `esigma`.

The function keeps the correlation, so the answer stays positive semi-definite. An asset with a variance of zero in `esigma` has no covariance there, and it has none in the answer.

# Algorithm

 1. On a vector of variances, return `d`.
 2. On a matrix, take for each asset the square root of the ratio of `d` to the diagonal of `esigma`. Multiply each entry by the values of its row and its column. A ratio is zero where the diagonal is zero.
 3. Write `d` on the diagonal.

# Arguments

  - `esigma`: Idiosyncratic variances, or the idiosyncratic covariance.
  - `d`: The variances of the answer, one per asset.

# Returns

  - `esigma::VecNum_MatNum`: The covariance, in the shape of the argument.

# Related

  - [`leverage_one_variance_block`](@ref)
  - [`idiosyncratic_variances`](@ref)
"""
function replaced_idiosyncratic_covariance(::VecNum, d::VecNum)::VecNum
    return d
end
function replaced_idiosyncratic_covariance(esigma::MatNum, d::VecNum)::MatNum
    s = [iszero(b) ? zero(sqrt(a)) : sqrt(a / b)
         for (a, b) in zip(d, LinearAlgebra.diag(esigma))]
    D = esigma .* (s .* transpose(s))
    D[LinearAlgebra.diagind(D)] = d
    return D
end
"""
    orthogonality_weights(::Nothing, ::AbstractLoadingsRegressionResult)
    orthogonality_weights(::InverseIdiosyncraticVarianceMetric, rr::AbstractLoadingsRegressionResult)
    orthogonality_weights(::BenchmarkWeightMetric, rr::AbstractLoadingsRegressionResult)
    orthogonality_weights(::RegressionWeightMetric, rr::AbstractLoadingsRegressionResult)
    orthogonality_weights(::BenchmarkWeightMetric, rr::CrossSectionalFactorModel)
    orthogonality_weights(::RegressionWeightMetric, rr::CrossSectionalFactorModel)

Cross-sectional weight vector the [`AbstractOrthogonalityMetric`](@ref) names, read off a fitted loadings block. `nothing` in the place of a metric weighs every asset equally.

An asset that is alone in a level of a one-hot factor is a Leverage-One Pair, and its idiosyncratic variance states nothing. An [`OrthogonalUncertaintySet`](@ref) writes the variance of its [`AbstractLeverageOneVariance`](@ref) rule in the block before it calls this function. A variance of zero at such an asset gives an infinite weight.

# Mathematical definition

```math
\\begin{align}
w_{i} &= d_{i}^{-1}\\,, \\\\
\\operatorname{col}(\\mathbf{W}^{1/2}\\mathbf{B}) &= \\operatorname{span}(\\boldsymbol{e}_{i}) \\oplus \\left\\{\\mathbf{W}^{1/2}\\boldsymbol{v} \\,\\vert\\, \\boldsymbol{v} \\in \\operatorname{col}(\\mathbf{B}),\\, v_{i} = 0\\right\\}\\,.
\\end{align}
```

Where:

  - ``d_{i}``: Idiosyncratic variance of asset ``i``.
  - ``w_{i}``: Cross-sectional weight of asset ``i``.
  - ``\\mathbf{B}``: Effective loadings, ``N \\times K``.
  - ``\\mathbf{W}``: Diagonal matrix of the weights ``w_{i}``.
  - ``\\boldsymbol{e}_{i}``: Unit vector of asset ``i``.
  - $(math_dict[:N])

The last line holds for an asset ``i`` with ``\\boldsymbol{e}_{i} \\in \\operatorname{col}(\\mathbf{B})``, as an asset that is alone in its level has. Its right side does not hold ``w_{i}``, so the weighted factor span is the same for each positive ``w_{i}``. The orthogonal projector onto the complement of the span has a row and a column of zeros at asset ``i``. The two sets read ``w_{i}`` and ``d_{i}`` only through that row and that column, so neither value changes a penalty or a radius.

The weight can matter when the loadings of the latest observation hold another asset of the same level. An example is an asset of that level outside the estimation universe. The [`AbstractLeverageOneVariance`](@ref) rule then states the variance that the fit does not state.

# Algorithm

 1. On `nothing`, return `nothing`. The caller reads a `nothing` as a vector of ones, and skips the scaling of the loadings and the division of the projector.
 2. On [`InverseIdiosyncraticVarianceMetric`](@ref), read `d`, the idiosyncratic variances, with [`idiosyncratic_variances`](@ref). Refuse an entry that is not finite or not `> 0`, except a zero at an asset that [`leverage_one_assets`](@ref) marks. Return the element-wise inverse of `d`.
 3. On [`BenchmarkWeightMetric`](@ref) and [`RegressionWeightMetric`](@ref) over a [`CrossSectionalFactorModel`](@ref), read the history `w`, the field `bw` or `rw`. Refuse a `nothing` history, because the block declares the field and this fit left it unset. Refuse an empty history.
 4. Take `wl`, the last row of `w`, as a view. These are the weights of the latest observation. The uncertainty set serves the next decision, so it reads the newest cross-section and not an average of the sample. Refuse `wl` when an entry is not finite or not `> 0`, and return it otherwise. The two methods hold one copy each of steps 3 and 4, and the copies differ only in the name of the field.
 5. On the same two metrics over any other loadings block, throw. A block fitted per asset over the observations carries no cross-sectional weight history, so the metric has nothing to read.

# Arguments

  - `metric`: Orthogonality metric, or `nothing` for equal weights.
  - `rr`: Fitted loadings block.

# Validation

  - On [`InverseIdiosyncraticVarianceMetric`](@ref): every idiosyncratic variance is finite and `> 0`, else a `DomainError`. A zero at a Leverage-One Pair is accepted. `idiosyncratic_variances` itself throws when the block carries none.
  - On a weight history: the history is not `nothing`, else an `IsNothingError` that names the field. The history is non-empty, else an `IsEmptyError`.
  - Every weight of the last row of the history is finite and `> 0`, else a `DomainError`. A weight of zero excluded its asset from the fit, and an excluded asset gives the metric a singular direction. The Investable Mask does not remove this case. An asset can be investable, with a finite return and a stated moment, and still sit outside the estimation universe of the latest cross-section, so its weight is zero while its loadings and variance are finite. [`InverseIdiosyncraticVarianceMetric`](@ref) and the `nothing` metric read no weight history, so they accept such an asset.
  - On a weight metric over a block that carries no history: an `IsNothingError` naming the field.

# Returns

  - `w::Option{<:VecNum}`: Weight vector of length ``N``, or `nothing` on a `nothing` metric. An infinite entry gives the limit that [`weighted_factor_basis`](@ref) states.

# Related

  - [`AbstractOrthogonalityMetric`](@ref)
  - [`OrthogonalUncertaintySet`](@ref)
  - [`idiosyncratic_variances`](@ref)
  - [`AbstractLeverageOneVariance`](@ref)
  - [`leverage_one_assets`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function orthogonality_weights(::Nothing, ::AbstractLoadingsRegressionResult)
    return nothing
end
function orthogonality_weights(::InverseIdiosyncraticVarianceMetric,
                               rr::AbstractLoadingsRegressionResult)
    d = idiosyncratic_variances(rr)
    marks = leverage_one_assets(rr)
    @argcheck(all(((i, x),) -> isfinite(x) &&
                               (x > zero(x) || iszero(x) && !isnothing(marks) && marks[i]),
                  enumerate(d)),
              DomainError(d,
                          "every idiosyncratic variance must be finite and > 0 to be inverted into a cross-sectional weight. A cross-sectional fit gives an asset a variance of zero when the asset is alone in a level of a one-hot factor. The regression marks such an asset under `leverage = true`, its default, and the metric then accepts the zero"))
    return inv.(d)
end
function orthogonality_weights(::BenchmarkWeightMetric,
                               rr::AbstractLoadingsRegressionResult)
    return throw(IsNothingError("`BenchmarkWeightMetric` reads the benchmark weight history `bw` off the loadings block, and a `$(nameof(typeof(rr)))` carries none. A block fitted per asset over the observations states no cross-sectional weight.\nUse `InverseIdiosyncraticVarianceMetric` or `weighting = nothing`, or fit the prior with a cross-sectional factor model, which fills `bw`.\nGot\nrr => $(nameof(typeof(rr)))\nbw => absent"))
end
function orthogonality_weights(::RegressionWeightMetric,
                               rr::AbstractLoadingsRegressionResult)
    return throw(IsNothingError("`RegressionWeightMetric` reads the regression weight history `rw` off the loadings block, and a `$(nameof(typeof(rr)))` carries none. A block fitted per asset over the observations states no cross-sectional weight.\nUse `InverseIdiosyncraticVarianceMetric` or `weighting = nothing`, or fit the prior with a cross-sectional factor model, which fills `rw`.\nGot\nrr => $(nameof(typeof(rr)))\nrw => absent"))
end
function orthogonality_weights(::BenchmarkWeightMetric, rr::CrossSectionalFactorModel)
    w = rr.bw
    @argcheck(!isnothing(w),
              IsNothingError("`bw` is unset on this loadings block, so it carries no cross-sectional weight history to read.\nBuild the block with `bw` set, or select `InverseIdiosyncraticVarianceMetric` or `weighting = nothing`, which read no weight history.\nGot\nrr => $(nameof(typeof(rr)))\nbw => nothing"))
    @argcheck(!isempty(w), IsEmptyError("bw cannot be empty"))
    wl = view(w, size(w, 1), :)
    @argcheck(all(x -> isfinite(x) && x > zero(x), wl),
              DomainError(wl,
                          "every weight of the latest observation of bw must be finite and > 0; a weight of 0 excluded its asset from the latest cross-sectional fit and leaves the metric singular. An investable asset can sit outside the estimation universe of that fit; use `InverseIdiosyncraticVarianceMetric` or `weighting = nothing`, which read no weight history"))
    return wl
end
function orthogonality_weights(::RegressionWeightMetric, rr::CrossSectionalFactorModel)
    w = rr.rw
    @argcheck(!isnothing(w),
              IsNothingError("`rw` is unset on this loadings block, so it carries no cross-sectional weight history to read.\nBuild the block with `rw` set, or select `InverseIdiosyncraticVarianceMetric` or `weighting = nothing`, which read no weight history.\nGot\nrr => $(nameof(typeof(rr)))\nrw => nothing"))
    @argcheck(!isempty(w), IsEmptyError("rw cannot be empty"))
    wl = view(w, size(w, 1), :)
    @argcheck(all(x -> isfinite(x) && x > zero(x), wl),
              DomainError(wl,
                          "every weight of the latest observation of rw must be finite and > 0; a weight of 0 excluded its asset from the latest cross-sectional fit and leaves the metric singular. An investable asset can sit outside the estimation universe of that fit; use `InverseIdiosyncraticVarianceMetric` or `weighting = nothing`, which read no weight history"))
    return wl
end
"""
    orthogonal_scaling(::Nothing, G::MatNum, ::AbstractLoadingsRegressionResult)
    orthogonal_scaling(::IdiosyncraticVarianceScaling, G::MatNum, rr::AbstractLoadingsRegressionResult)

Scaling ``\\mathbf{\\Lambda}`` of the mean set inside the Orthogonal Subspace.

`nothing` gives every direction of the subspace the same uncertainty, the default. The geometry map of the mean set is then the basis of the subspace, and the set is a Euclidean ball inside the subspace.

```math
\\begin{align}
\\mathbf{\\Lambda} &= \\mathbf{I}_{r}\\,.
\\end{align}
```

Where:

  - $(math_dict[:Lambda_orth])
  - $(math_dict[:r_orth])

# Algorithm

 1. On `nothing`, return the identity of side `size(G, 2)`, the dimension of the subspace, as a dense matrix of the element type of `G`. The caller then takes one kind of square root on both branches.
 2. On [`IdiosyncraticVarianceScaling`](@ref), run the steps that its docstring lists.

# Arguments

  - `scaling`: Orthogonal scaling, or `nothing`.
  - `G`: Orthonormal basis of the Orthogonal Subspace, ``N \\times r``.
  - `rr`: Fitted loadings block.

# Validation

  - On [`IdiosyncraticVarianceScaling`](@ref): [`idiosyncratic_variances`](@ref) throws when the block carries no `esigma`.

# Returns

  - `lambda::MatNum`: ``r \\times r`` scaling, symmetric, and positive semi-definite when the idiosyncratic covariance is.

# Related

  - [`AbstractOrthogonalScaling`](@ref)
  - [`IdiosyncraticVarianceScaling`](@ref)
  - [`OrthogonalUncertaintySet`](@ref)
  - [`idiosyncratic_variances`](@ref)
"""
function orthogonal_scaling(::Nothing, G::MatNum, ::AbstractLoadingsRegressionResult)
    return Matrix{eltype(G)}(LinearAlgebra.I, size(G, 2), size(G, 2))
end
function orthogonal_scaling(::IdiosyncraticVarianceScaling, G::MatNum,
                            rr::AbstractLoadingsRegressionResult)
    # A stored covariance is read whole, off-diagonal entries included. A variance vector
    # is read as a diagonal, and an unset field refuses through `idiosyncratic_variances`.
    D = if isa(rr.esigma, MatNum)
        rr.esigma
    else
        LinearAlgebra.Diagonal(idiosyncratic_variances(rr))
    end
    lambda = transpose(G) * D * G
    return (lambda + transpose(lambda)) / 2
end
"""
    k_norm_ball(::NormalKUncertaintyAlgorithm, ::Number, ::Nothing, ::MatNum, ::Integer)

Refuses the sampled radius on the Orthogonal Subspace, which simulates no estimation errors for that radius to read.

[`NormalKUncertaintyAlgorithm`](@ref) takes a quantile of a sample of Mahalanobis distances, and [`OrthogonalUncertaintySet`](@ref) draws no sample, because it derives its geometry from the fitted loadings alone. Without this method the absent sample raises a `MethodError`, which names no remedy.

# Arguments

  - The radius algorithm, the significance level, the absent sample, the scaling and the degrees of freedom, all ignored.

# Validation

  - The method always throws an `ArgumentError`. The message names the two algorithms that read no sample, [`ChiSquaredKUncertaintyAlgorithm`](@ref) and [`GeneralKUncertaintyAlgorithm`](@ref), and a number, which states the radius itself.

# Returns

  - Never returns.

# Related

  - [`k_norm_ball`](@ref)
  - [`OrthogonalUncertaintySet`](@ref)
  - [`NormalKUncertaintyAlgorithm`](@ref)
"""
function k_norm_ball(::NormalKUncertaintyAlgorithm, ::Number, ::Nothing, ::MatNum,
                     ::Integer)
    return throw(ArgumentError("`NormalKUncertaintyAlgorithm` sizes the radius from a sample of estimation errors, and `OrthogonalUncertaintySet` simulates none: its geometry comes from the fitted loadings alone, so there is no sample of Mahalanobis distances to take a quantile of.\nUse `ChiSquaredKUncertaintyAlgorithm`, which reads the dimension of the subspace, `GeneralKUncertaintyAlgorithm`, which reads neither, or state the radius as a number."))
end
"""
$(DocStringExtensions.TYPEDEF)

Fits both uncertainty sets from the factor model of the optimisation's own prior, confined to the directions the factors do not span.

The estimator reads the loadings block `rr` of the Prior Result it receives, and never fits a prior of its own. It is the one member of [`AbstractPriorUncertaintySetEstimator`](@ref). The two JuMP builders pass the reduced prior beside the returns, so the sets and the moments they correct come from one object.

One fit serves both axes. [`ucs`](@ref) takes the weighted factor span once and returns a [`NormBallUncertaintySet`](@ref) on the mean axis, whose geometry map spans the Orthogonal Subspace, and a [`CompactCovarianceUncertaintySet`](@ref) on the covariance axis, whose basis is the weighted factor span. The two sets spare the same portfolios, and `# Mathematical definition` states which.

The point estimates stay as the prior states them. The mean set is centred on `pr.mu` and the covariance set carries `pr.sigma`, so the prior is not shrunk. The correction is a worst case that grows with the exposure of the portfolio to the Orthogonal Subspace, and it counters an optimiser that over-allocates to the directions the factors do not span.

The pair of sets is this library's construction. Section 3 of [saxena2010](@cite) shows that an optimiser over-weights the component of the characteristic that the factors do not span. Section 5 of that work adds one factor along that component to the risk model, the Alpha Alignment Factor of [saxena2013](@cite). The covariance set extends that penalty to every direction the factors do not span. The mean set is a flat ellipsoid in the sense of Equation 14 of [bentalnemirovski1998](@cite), confined to the same subspace.

Inside a cluster of a hierarchical optimiser, the two routes give different sets on purpose. The estimator refits on the viewed prior, so it takes the factor span of the cluster's own loadings and sizes its radius on that span. A pair of sets fitted before is viewed instead, and each view is the projection of its set: the worst case of a cluster portfolio as a portfolio of the full universe, with the radius of the full set. The two views still spare the same portfolios.

# Mathematical definition

```math
\\begin{align}
\\mathbf{Q}\\mathbf{Q}^{\\intercal} &= \\mathbf{W}^{1/2}\\mathbf{B}\\left(\\mathbf{W}^{1/2}\\mathbf{B}\\right)^{+}\\,, \\\\
\\operatorname{col}(\\mathbf{G}) &= \\left\\{ \\boldsymbol{v} \\in \\mathbb{R}^{N} \\,\\vert\\, \\mathbf{B}^{\\intercal}\\mathbf{W}\\boldsymbol{v} = \\mathbf{0} \\right\\}\\,, \\\\
r &= N - r_{\\mathbf{B}}\\,, \\\\
\\mathbf{L}\\mathbf{L}^{\\intercal} &= \\mathbf{G}\\mathbf{\\Lambda}\\mathbf{G}^{\\intercal}\\,, \\\\
\\kappa_{\\boldsymbol{\\mu}} &= \\sqrt{F^{-1}_{\\chi^{2}_{r}}(1 - q)}\\,, \\\\
\\mathbf{C} &= \\mathbf{W}^{-1/2}\\,, \\\\
\\underset{\\boldsymbol{\\mu} \\in U_{\\boldsymbol{\\mu}}}{\\min} \\boldsymbol{w}^{\\intercal}\\boldsymbol{\\mu} &= \\boldsymbol{w}^{\\intercal}\\hat{\\boldsymbol{\\mu}} - \\kappa_{\\boldsymbol{\\mu}} \\lVert \\mathbf{L}^{\\intercal}\\boldsymbol{w} \\rVert_{2}\\,, \\\\
\\underset{\\mathbf{\\Sigma} \\in U_{\\mathbf{\\Sigma}}}{\\max} \\boldsymbol{w}^{\\intercal}\\mathbf{\\Sigma}\\boldsymbol{w} &= \\boldsymbol{w}^{\\intercal}\\hat{\\mathbf{\\Sigma}}\\boldsymbol{w} + \\kappa \\lVert (\\mathbf{I} - \\mathbf{Q}\\mathbf{Q}^{\\intercal})\\mathbf{C}\\boldsymbol{w} \\rVert_{2}^{2}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{B}``: Effective loadings, ``N \\times K``, reduced to a full-rank basis when a Factor Family was re-based.
  - ``\\mathbf{W}``: Diagonal cross-sectional metric that the [`AbstractOrthogonalityMetric`](@ref) names, the identity under `weighting = nothing`.
  - ``(\\cdot)^{+}``: Moore-Penrose pseudo-inverse.
  - $(math_dict[:Q_cpt])
  - ``r_{\\mathbf{B}}``: Numerical rank of ``\\mathbf{W}^{1/2}\\mathbf{B}``, the column count of ``\\mathbf{Q}``.
  - $(math_dict[:G_orth])
  - $(math_dict[:r_orth])
  - $(math_dict[:N])
  - $(math_dict[:Lambda_orth])
  - ``\\mathbf{L}``: Geometry map of the mean set, ``N \\times r``, the product of ``\\mathbf{G}`` and the square root of ``\\mathbf{\\Lambda}`` under `mtx_sqrt`.
  - ``\\kappa_{\\boldsymbol{\\mu}}``: Radius of the mean set. The line above is the radius of [`ChiSquaredKUncertaintyAlgorithm`](@ref), the default. [`GeneralKUncertaintyAlgorithm`](@ref) gives ``\\sqrt{(1 - q)/q}``, and a number is the radius itself.
  - ``F^{-1}_{\\chi^{2}_{r}}``: Quantile function of the chi-squared distribution with ``r`` degrees of freedom.
  - ``q``: Significance level of the mean set.
  - $(math_dict[:C_cpt])
  - ``U_{\\boldsymbol{\\mu}}``, ``U_{\\mathbf{\\Sigma}}``: Mean set and covariance set.
  - $(math_dict[:w_port])
  - ``\\hat{\\boldsymbol{\\mu}}``: Mean vector of the prior result, the centre of the mean set.
  - $(math_dict[:Sigma_hat])
  - $(math_dict[:kappa_cpt])

A Leverage-One Pair has no variance that the fit states. The rule in `leverage_one_variance` states ``d_{i}`` for such an asset, and the metric, the scaling and the radius read that value.

Both penalties are zero on a portfolio in the column space of ``\\mathbf{W}\\mathbf{B}``, because ``\\mathbf{G}^{\\intercal}\\mathbf{W}\\mathbf{B} = \\mathbf{0}`` and ``\\mathbf{C}\\mathbf{W}\\mathbf{B} = \\mathbf{W}^{1/2}\\mathbf{B}``. Every other portfolio pays on both axes when both radii are positive and ``\\mathbf{\\Lambda}`` is positive definite. Under `weighting = nothing` that column space is the span of the loadings. Under any other metric it is a different space, and a portfolio along a column of ``\\mathbf{B}`` pays on both axes.

The rank of the mean set is ``r``, not ``N``, because a flat set is a confidence region of its own subspace. Loadings that span the whole cross-section leave ``r = 0``, a mean set of radius zero and a covariance basis of ``N`` columns, so neither axis carries a penalty.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OrthogonalUncertaintySet(;
        alpha::Number = 0.05,
        mu_radius::Num_UcSK = ChiSquaredKUncertaintyAlgorithm(),
        scaling::Option{<:AbstractOrthogonalScaling} = nothing,
        kappa::Num_CptRad = 1.0,
        weighting::Option{<:AbstractOrthogonalityMetric} = InverseIdiosyncraticVarianceMetric(),
        mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
        leverage_one_variance::AbstractLeverageOneVariance = MeanLeverageOneVariance()
    ) -> OrthogonalUncertaintySet

Keywords correspond to the struct's fields.

## Validation

  - `0 < alpha < 1`.
  - If `kappa` is a number: `!(kappa isa Bool)`, else an `ArgumentError`, and `isfinite(kappa)` and `kappa >= 0`. A `Bool` is an `Integer` in Julia, so `true` would pass as the radius `1`, and a `Bool` in the radius slot is a flag in the wrong place. A rule is checked where its number lands, by the constructor of [`CompactCovarianceUncertaintySet`](@ref).

# Examples

```jldoctest
julia> OrthogonalUncertaintySet()
OrthogonalUncertaintySet
                  alpha ┼ Float64: 0.05
              mu_radius ┼ ChiSquaredKUncertaintyAlgorithm()
                scaling ┼ nothing
                  kappa ┼ Float64: 1.0
              weighting ┼ InverseIdiosyncraticVarianceMetric()
               mtx_sqrt ┼ EigenFallbackSquareRoot()
  leverage_one_variance ┴ MeanLeverageOneVariance()
```

# Related

  - [`AbstractPriorUncertaintySetEstimator`](@ref)
  - [`AbstractOrthogonalityMetric`](@ref)
  - [`AbstractOrthogonalScaling`](@ref)
  - [`AbstractLeverageOneVariance`](@ref)
  - [`NormBallUncertaintySet`](@ref)
  - [`CompactCovarianceUncertaintySet`](@ref)
  - [`ucs`](@ref)
  - [`mu_ucs`](@ref)
  - [`sigma_ucs`](@ref)
  - [`k_norm_ball`](@ref)

# References

  - $(ref_dict[:saxena2010]) Sections 3 and 5. $(ref_dict[:no_original_source])
  - $(ref_dict[:saxena2013])
  - $(ref_dict[:bentalnemirovski1998]) Section 3, Equation 14.
  - $(ref_dict[:goldfarbiyengar2003]) Section 5, Equation 50.
"""
@concrete struct OrthogonalUncertaintySet <: AbstractPriorUncertaintySetEstimator
    """
    $(field_dict[:q_bs])
    """
    alpha
    """
    Radius algorithm of the mean set, or the radius as a `Number`.
    """
    mu_radius
    """
    Scaling of the mean set inside the Orthogonal Subspace, or `nothing` for a Euclidean ball. It changes the shape of the set and not the subspace the set lives in.
    """
    scaling
    """
    Radius ``\\kappa \\geq 0`` of the covariance set, the multiplier of its quadratic penalty. A radius of `0` leaves the nominal variance. The field holds a number that the caller states, or a rule of [`AbstractCompactRadiusAlgorithm`](@ref) that computes one from the sample and the span. It is a plain field, so `"ucs.kappa"` is a lens path that a [`GridSearchCrossValidation`](@ref) or a [`RandomisedSearchCrossValidation`](@ref) grid ranges over, and a grid may hold rules beside numbers.
    """
    kappa
    """
    Cross-sectional weighting under which the factor span is taken, or `nothing` for equal weights. It fixes the geometry of both sets, because both read one span.
    """
    weighting
    """
    Square-root algorithm of the scaling ``\\mathbf{\\Lambda}`` of the mean set, whose square root gives the geometry map ``\\mathbf{L}``, or `nothing` for the plain Cholesky factor, which raises a [`SingularFitError`](@ref) on a matrix that is not positive definite. The default takes the square root of the eigendecomposition of a singular positive semidefinite matrix, and every algorithm refuses an indefinite one. The set of order `2` reads only ``\\mathbf{L} \\mathbf{L}^\\intercal``, so the algorithm does not change the set where two of them succeed. [`matrix_square_root`](@ref) states each algorithm.
    """
    mtx_sqrt
    """
    Rule that states the idiosyncratic variance of a Leverage-One Pair, such as the only member of an industry. It changes a set only when the loadings of the latest observation hold another asset of the same level.
    """
    leverage_one_variance
    function OrthogonalUncertaintySet(alpha::Number, mu_radius::Num_UcSK,
                                      scaling::Option{<:AbstractOrthogonalScaling},
                                      kappa::Num_CptRad,
                                      weighting::Option{<:AbstractOrthogonalityMetric},
                                      mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm},
                                      leverage_one_variance::AbstractLeverageOneVariance)
        @argcheck(zero(alpha) < alpha < one(alpha),
                  DomainError(alpha, "alpha must be in (0, 1)"))
        # A rule states no number yet, so its range is checked where the number lands, in
        # `CompactCovarianceUncertaintySet`'s own constructor.
        assert_radius_not_bool(kappa, :kappa)
        assert_nonempty_nonneg_finite_val(kappa, :kappa)
        return new{typeof(alpha), typeof(mu_radius), typeof(scaling), typeof(kappa),
                   typeof(weighting), typeof(mtx_sqrt), typeof(leverage_one_variance)}(alpha,
                                                                                       mu_radius,
                                                                                       scaling,
                                                                                       kappa,
                                                                                       weighting,
                                                                                       mtx_sqrt,
                                                                                       leverage_one_variance)
    end
end
function OrthogonalUncertaintySet(; alpha::Number = 0.05,
                                  mu_radius::Num_UcSK = ChiSquaredKUncertaintyAlgorithm(),
                                  scaling::Option{<:AbstractOrthogonalScaling} = nothing,
                                  kappa::Num_CptRad = 1.0,
                                  weighting::Option{<:AbstractOrthogonalityMetric} = InverseIdiosyncraticVarianceMetric(),
                                  mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
                                  leverage_one_variance::AbstractLeverageOneVariance = MeanLeverageOneVariance())::OrthogonalUncertaintySet
    return OrthogonalUncertaintySet(alpha, mu_radius, scaling, kappa, weighting, mtx_sqrt,
                                    leverage_one_variance)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Weighted factor span of the prior's loadings block, the geometry both sets are built from.

# Algorithm

 1. Refuse when `pr.rr` is `nothing`. The set reads the loadings off the prior result, and a prior that fitted no factor model carries none.
 2. Read `B`, the effective loadings `rr.L`. The field reads back as `rr.M` when no Factor Family was re-based, and a re-based model is already reduced to a full-rank basis.
 3. Count `nnf`, the rows of `B` that hold an entry that is not finite, and refuse when it is not zero. A singular value decomposition of such a row gives a LAPACK error, not a span. The `NaN` rows that a point-in-time Asset Panel writes outside the Investable Mask never reach this step, because the optimiser's builders pass the prior reduced to that mask, and the standalone verbs reduce to it first through [`investable_ucs_reduction`](@ref). A non-finite row here therefore belongs to an asset that the prior calls investable, whose `mu` and variance are finite and whose loadings are not, and the message says so.
 4. Write the variance of each Leverage-One Pair in `rr` with [`leverage_one_variance_block`](@ref) under `ue.leverage_one_variance`. The scaling and the radius of the two sets read this block.
 5. Read `w`, the cross-sectional weights, through [`orthogonality_weights`](@ref), over the block of [`horizon_residual_block`](@ref). Take `w_sqrt`, their element-wise square root, or keep `nothing`.
 6. Take `Q`, the basis of the weighted span, with [`weighted_factor_basis`](@ref), over the loadings of [`sloped_loadings`](@ref).
 7. Return `rr`, `w_sqrt` and `Q`.

Step 6 counts the rank after the re-basis that step 2 reads, because the selected universe can still leave the exposures numerically dependent, and a dependent direction that survives widens the span that the penalty spares.

# Arguments

  - `ue`: Orthogonal uncertainty set estimator.
  - `pr`: Prior result the optimisation is solving on.

# Validation

  - `!isnothing(pr.rr)`, else an `IsNothingError` naming the field and the estimator that returned no block.
  - `all(isfinite, rr.L)`, else an [`IsNonFiniteError`](@ref) counting the assets whose loadings are not finite. Every such asset is inside the Investable Mask of `pr`, because the verbs that call this fit reduce to the mask first.

# Returns

  - `rr::AbstractLoadingsRegressionResult`: The loadings block the span came from, with the variances of step 4.
  - `w_sqrt::Option{<:VecNum}`: Element-wise square root of the metric, or `nothing` on a `nothing` metric. An infinite weight gives an infinite entry.
  - `Q::MatNum`: Orthonormal basis of the weighted factor span, ``N \\times r_{\\mathbf{B}}``.

# Related

  - [`OrthogonalUncertaintySet`](@ref)
  - [`orthogonality_weights`](@ref)
  - [`leverage_one_variance_block`](@ref)
  - [`weighted_factor_basis`](@ref)
  - [`ucs`](@ref)
"""
function orthogonal_factor_span(ue::OrthogonalUncertaintySet, pr::AbstractPriorResult)
    rr = pr.rr
    @argcheck(!isnothing(rr),
              IsNothingError("`$(nameof(typeof(ue)))` reads the factor loadings off `pr.rr`, and the prior it was handed carries none, so there is no factor span to take the orthogonal complement of.\nFit the optimisation on a prior that returns a loadings block, such as `FactorPrior` or `CrossSectionalFactorPrior`.\nGot\npr => $(nameof(typeof(pr)))\nrr => nothing"))
    B = rr.L
    nnf = count(i -> !all(isfinite, view(B, i, :)), axes(B, 1))
    @argcheck(iszero(nnf),
              IsNonFiniteError("`$(nameof(typeof(ue)))` takes the span of the factor loadings, and $(nnf) of the $(size(B, 1)) assets of `pr.rr` carry a loading that is not finite, so the span is not defined over them. The fit reduces the prior to its Investable Mask first, so every such asset has a finite `mu` and variance and a loadings row that is not: the prior estimator wrote a moment for an asset it fitted no loadings on.\nCheck the loadings block of the prior, `pr.rr.L`, on those assets.\nGot\npr => $(nameof(typeof(pr)))\nrr => $(nameof(typeof(rr)))\nassets with a non-finite loading => $(nnf)"))
    rr = leverage_one_variance_block(ue.leverage_one_variance, rr)
    w = orthogonality_weights(ue.weighting, horizon_residual_block(pr.horizon, pr, rr))
    w_sqrt = isnothing(w) ? nothing : sqrt.(w)
    S = sloped_loadings(horizon_mean_slope(pr.horizon, pr.mu), B)
    return rr, w_sqrt, weighted_factor_basis(S, w_sqrt)
end
"""
    weighted_factor_basis(B::MatNum, w_sqrt::Nothing) -> MatNum
    weighted_factor_basis(B::MatNum, w_sqrt::VecNum) -> MatNum

Return an orthonormal basis of the column space of the weighted loadings.

An infinite entry of `w_sqrt` gives the limit of the column space when the weights of those assets grow together. The function computes the limit from a reduced problem, and it uses no large number.

# Mathematical definition

```math
\\begin{align}
\\lim_{t \\to \\infty} \\operatorname{col}\\begin{pmatrix} t \\mathbf{B}_{\\mathcal{M}} \\\\ \\mathbf{W}_{\\mathcal{R}}^{1/2}\\mathbf{B}_{\\mathcal{R}} \\end{pmatrix}
&= \\operatorname{col}\\begin{pmatrix} \\mathbf{B}_{\\mathcal{M}} \\\\ \\mathbf{0} \\end{pmatrix} \\oplus \\operatorname{col}\\begin{pmatrix} \\mathbf{0} \\\\ \\mathbf{W}_{\\mathcal{R}}^{1/2}\\mathbf{B}_{\\mathcal{R}}\\mathbf{Z} \\end{pmatrix}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{M}``: Assets with an infinite weight.
  - ``\\mathcal{R}``: Every other asset.
  - ``\\mathbf{B}_{\\mathcal{M}}``, ``\\mathbf{B}_{\\mathcal{R}}``: Rows of the effective loadings at these assets.
  - ``\\mathbf{W}_{\\mathcal{R}}``: Diagonal matrix of the finite weights.
  - ``\\mathbf{Z}``: Orthonormal basis of the null space of ``\\mathbf{B}_{\\mathcal{M}}``.
  - ``t``: Square root of the weight of the assets of ``\\mathcal{M}``.

A vector ``\\mathbf{B}\\boldsymbol{x}`` with ``\\mathbf{B}_{\\mathcal{M}}\\boldsymbol{x} \\neq \\mathbf{0}`` turns to the first part as ``t`` grows. The vectors with ``\\boldsymbol{x} \\in \\operatorname{col}(\\mathbf{Z})`` do not hold ``t`` and give the second part. The two parts keep the rank of the loadings, because no positive weight changes that rank. The rank of ``\\mathbf{B}`` less the rank of ``\\mathbf{B}_{\\mathcal{M}}`` is therefore the number of columns of the second part. A rank test of the product cannot give that number, because the product can hold round-off alone. That round-off grows with the condition number of ``\\mathbf{B}_{\\mathcal{M}}``.

# Algorithm

 1. On `nothing`, return the answer of [`leading_left_basis`](@ref) on `B`.
 2. When every entry of `w_sqrt` is finite, return the answer of [`leading_left_basis`](@ref) on `B` with its rows scaled by `w_sqrt`.
 3. Take the full singular value decomposition of the rows of `B` with an infinite weight. Count `r`, its rank, with [`factor_span_rank`](@ref) at the larger dimension of `B`. The leading left vectors give the first part, and the trailing right vectors give `Z`.
 4. Scale the other rows of `B` by their entries of `w_sqrt`, and take the singular value decomposition of the product with `Z`. The leading left vectors give the second part, and their number is the rank of `B` less `r`. The two ranks read one tolerance factor.
 5. Write the two parts in the rows of their assets.

# Arguments

  - `B`: Effective loadings, ``N \\times K``, all finite.
  - `w_sqrt`: Element-wise square root of the metric, or `nothing`. An entry is positive, and it can be infinite.

# Returns

  - `Q::MatNum`: Orthonormal basis, ``N \\times r_{\\mathbf{B}}``.

# Related

  - [`orthogonal_factor_span`](@ref)
  - [`leading_left_basis`](@ref)
  - [`ZeroLeverageOneVariance`](@ref)
"""
function weighted_factor_basis(B::MatNum, ::Nothing)::MatNum
    return leading_left_basis(B)
end
function weighted_factor_basis(B::MatNum, w_sqrt::VecNum)::MatNum
    if !any(isinf, w_sqrt)
        return leading_left_basis(w_sqrt .* B)
    end
    m = findall(isinf, w_sqrt)
    o = findall(isfinite, w_sqrt)
    n = maximum(size(B))
    F = LinearAlgebra.svd(B[m, :]; full = true)
    r = factor_span_rank(F.S, n)
    rB = factor_span_rank(LinearAlgebra.svdvals(B), n)
    Z = view(F.V, :, (r + 1):size(B, 2))
    Ur = LinearAlgebra.svd((view(w_sqrt, o) .* view(B, o, :)) * Z).U
    # The two ranks come from two decompositions, so a singular value at the tolerance can count
    # in one alone. The `min` then keeps the count inside the columns that exist.
    Qr = Ur[:, 1:min(rB - r, end)]
    Q = zeros(promote_type(eltype(F.U), eltype(Qr)), size(B, 1), r + size(Qr, 2))
    Q[m, 1:r] = view(F.U, :, 1:r)
    Q[o, (r + 1):end] = Qr
    return Q
end
"""
    leading_left_basis(A::MatNum) -> MatNum

Return an orthonormal basis of the numerical column space of a matrix.

# Algorithm

 1. Take `F`, the thin `LinearAlgebra.svd` of `A`.
 2. Count its rank with [`factor_span_rank`](@ref), and return the leading left singular vectors.

# Arguments

  - `A`: Matrix whose column space the function takes.

# Returns

  - `Q::MatNum`: Orthonormal basis. It has no column when the rank is zero.

# Related

  - [`factor_span_rank`](@ref)
  - [`weighted_factor_basis`](@ref)
"""
function leading_left_basis(A::MatNum)::MatNum
    F = LinearAlgebra.svd(A)
    return F.U[:, 1:factor_span_rank(F.S, maximum(size(A)))]
end
"""
    factor_span_rank(s::VecNum, n::Integer) -> Integer

Return the numerical rank of a matrix from its singular values.

# Algorithm

 1. Count the singular values above `n * eps * s[1]`. The tolerance reads the larger dimension, so it is wider than the default of `LinearAlgebra.rank`, which reads the smaller one.

# Arguments

  - `s`: Singular values, from large to small.
  - `n`: The larger dimension of the matrix, or of the matrix whose rows it holds.

# Returns

  - `r::Integer`: The rank. It is zero when `s` is empty.

# Related

  - [`leading_left_basis`](@ref)
  - [`weighted_factor_basis`](@ref)
"""
function factor_span_rank(s::VecNum, n::Integer)::Integer
    # The tolerance reads `s[1]` inside the predicate rather than above the count, so a
    # block with no factor column needs no branch of its own: `count` over an empty vector
    # never calls the predicate, and answers a rank of zero. The machine epsilon is read off
    # the singular values, which are floating point even when the loadings are integers.
    return count(x -> x > n * eps(eltype(s)) * s[1], s)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Builds the mean [`NormBallUncertaintySet`](@ref) on the Orthogonal Subspace, from a span already taken.

# Algorithm

 1. Form `P`, the orthogonal projector `I - Q * Q'`.
 2. Form `A`, the rows of `P` divided by `w_sqrt`, or `P` itself when `w_sqrt` is `nothing`. `A` is the projector read back in the asset coordinates. An infinite entry of `w_sqrt` divides its row by one. The basis of [`weighted_factor_basis`](@ref) has no column that joins such an asset to another one, so any finite positive number gives the same column space.
 3. Take `E`, the symmetric eigendecomposition of `A' * A`.
 4. Select `keep`, the indices of the trailing `N - size(Q, 2)` eigenvectors of `E`. The count is exact: `Q` is orthonormal, so `P` has rank `N - size(Q, 2)`, the metric scaling is an invertible diagonal, and `LinearAlgebra.eigen` on a `Symmetric` orders the eigenvalues from small to large. An eigenvalue tolerance can sit so close to the eigenvalue it must cut that the cut changes with the reduction order of the machine and states a subspace one dimension too wide. [`factor_span_rank`](@ref) still reads a tolerance, because the rank of the loadings is a property of the data and not of a projector.
 5. Orthonormalise `A` times the selected eigenvectors with a reduced `LinearAlgebra.qr`, giving `G`, and read `r`, the dimension of the Orthogonal Subspace, as its column count. An empty `keep` gives a `G` with no column.
 6. When `r` is `0`, return the set with a radius of zero, a map of one zero column, and `pr.mu` as its centre. The zero radius leaves the nominal mean.
 7. Take `lambda`, the scaling, through [`orthogonal_scaling`](@ref), over the block of [`mean_error_block`](@ref).
 8. Form `L`, the product of `G` and the square root of `lambda` that [`matrix_square_root`](@ref) takes under `ue.mtx_sqrt`. The set of order `2` reads only `L * L'`, which is `G * lambda * G'` for every algorithm. An indefinite `lambda` raises a [`SingularFitError`](@ref), because a loadings block that a caller builds by hand can give one.
 9. Size the radius with [`k_norm_ball`](@ref) at `r` degrees of freedom, and return the set of order `2` with `pr.mu` as its centre. A set fitted on one prior and passed to another optimisation therefore carries the centre that its geometry was calibrated on.

# Arguments

  - `ue`: Orthogonal uncertainty set estimator.
  - `pr`: Prior result the span came from.
  - `rr`: Loadings block the span came from.
  - `w_sqrt`: Element-wise square root of the metric, or `nothing`.
  - `Q`: Orthonormal basis of the weighted factor span.

# Returns

  - `ucs::NormBallUncertaintySet`: Mean set on the Orthogonal Subspace, of order `2`.

# Related

  - [`OrthogonalUncertaintySet`](@ref)
  - [`NormBallUncertaintySet`](@ref)
  - [`orthogonal_factor_span`](@ref)
  - [`orthogonal_scaling`](@ref)
  - [`k_norm_ball`](@ref)
"""
function orthogonal_mu_set(ue::OrthogonalUncertaintySet, pr::AbstractPriorResult,
                           rr::AbstractLoadingsRegressionResult, w_sqrt::Option{<:VecNum},
                           Q::MatNum)
    N = size(Q, 1)
    P = LinearAlgebra.I - Q * transpose(Q)
    A = if isnothing(w_sqrt)
        Matrix(P)
    else
        Matrix(P) ./ ifelse.(isinf.(w_sqrt), one(eltype(w_sqrt)), w_sqrt)
    end
    E = LinearAlgebra.eigen(LinearAlgebra.Symmetric(transpose(A) * A))
    # The rank is counted, not cut at a tolerance. `I - Q * Q'` has rank `N - size(Q, 2)`
    # because `Q` is orthonormal, and the metric scaling is an invertible diagonal, so
    # `A' * A` has exactly that many non-zero eigenvalues. `eigen` on a `Symmetric` returns
    # them in ascending order, so the non-zero block is the trailing one.
    keep = (size(Q, 2) + 1):N
    G = if isempty(keep)
        Matrix{eltype(A)}(undef, N, 0)
    else
        Matrix(LinearAlgebra.qr(A * view(E.vectors, :, keep)).Q)
    end
    r = size(G, 2)
    if iszero(r)
        return NormBallUncertaintySet(; kappa = zero(eltype(A)), L = zeros(eltype(A), N, 1),
                                      p = 2, class = MuUncertaintySetClass(),
                                      centre = pr.mu)
    end
    lambda = orthogonal_scaling(ue.scaling, G, mean_error_block(pr.horizon, pr, rr))
    L = G * matrix_square_root(ue.mtx_sqrt, lambda)
    return NormBallUncertaintySet(;
                                  kappa = k_norm_ball(ue.mu_radius, ue.alpha, nothing,
                                                      lambda, r), L = L, p = 2,
                                  class = MuUncertaintySetClass(), centre = pr.mu)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Builds the covariance [`CompactCovarianceUncertaintySet`](@ref) on the Orthogonal Subspace, from a span already taken.

# Algorithm

 1. Form `C`, the diagonal metric square root, as the element-wise inverse of `w_sqrt`, or as a vector of ones when `w_sqrt` is `nothing`. An infinite entry of `w_sqrt` gives a zero.
 2. Settle `kappa`, the radius, with [`k_compact`](@ref). A stated number passes through unchanged. A rule of [`AbstractCompactRadiusAlgorithm`](@ref) receives the confidence level, the metric, the prior result, the block of [`horizon_residual_block`](@ref), `C`, `Q` and `rd`.
 3. Return the set with `Q` as the basis it spares and `pr.sigma` as the nominal covariance. A span of rank zero gives a basis with no column, which the type admits, and the penalty then reaches every direction.

The set penalises the complement of the span, the same subspace that the mean set lives in, so one decomposition serves both axes and the estimator computes it once.

# Arguments

  - `ue`: Orthogonal uncertainty set estimator.
  - `pr`: Prior result the span came from.
  - `rr`: Loadings block the span came from.
  - `w_sqrt`: Element-wise square root of the metric, or `nothing`.
  - `Q`: Orthonormal basis of the weighted factor span.
  - `rd`: Returns data the set was fitted beside, or `nothing`. Only a [`VarianceFraction`](@ref) holding an optimiser reads it.

# Returns

  - `ucs::CompactCovarianceUncertaintySet`: Covariance set that spares the weighted factor span.

# Related

  - [`OrthogonalUncertaintySet`](@ref)
  - [`CompactCovarianceUncertaintySet`](@ref)
  - [`orthogonal_factor_span`](@ref)
  - [`k_compact`](@ref)
"""
function orthogonal_sigma_set(ue::OrthogonalUncertaintySet, pr::AbstractPriorResult,
                              rr::AbstractLoadingsRegressionResult,
                              w_sqrt::Option{<:VecNum}, Q::MatNum, rd = nothing)
    C = isnothing(w_sqrt) ? ones(eltype(Q), size(Q, 1)) : inv.(w_sqrt)
    rrh = horizon_residual_block(pr.horizon, pr, rr)
    kappa = k_compact(ue.kappa, ue.alpha, ue.weighting, pr, rrh, C, Q, rd)
    return CompactCovarianceUncertaintySet(; kappa = kappa, C = C, Q = Q, centre = pr.sigma)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fits both uncertainty sets of an [`OrthogonalUncertaintySet`](@ref) from the prior result in one pass.

# Algorithm

 1. Reduce the prior result, and the returns data beside it, to the Investable Mask with [`investable_ucs_reduction`](@ref). Inside an optimiser the result arrives reduced and the step passes it through. Standalone, on a prior fitted on a point-in-time Asset Panel, the step takes the view that the optimiser takes.
 2. Take the weighted factor span once with [`orthogonal_factor_span`](@ref).
 3. Build the mean set from that span with [`orthogonal_mu_set`](@ref).
 4. Build the covariance set from the same span with [`orthogonal_sigma_set`](@ref).
 5. Write each set back onto the full universe with [`expand_investable_ucs`](@ref). A set fitted standalone then covers the assets of the prior, with a zero row on every asset outside the mask, and a view of it at the mask recovers the reduced fit.

A caller that needs one axis alone calls [`mu_ucs`](@ref) or [`sigma_ucs`](@ref), which take the same span and build one set.

# Arguments

  - `ue`: Orthogonal uncertainty set estimator.
  - `pr`: Prior result the optimisation is solving on.
  - `rd`: Returns data the set is being fitted beside, or `nothing`. Only a [`VarianceFraction`](@ref) holding an optimiser reads it, and the three-argument forms of [`ucs`](@ref) fill it in.
  - `kwargs...`: Additional keyword arguments (ignored).

# Returns

  - `mu_ucs::NormBallUncertaintySet`: Mean set on the Orthogonal Subspace.
  - `sigma_ucs::CompactCovarianceUncertaintySet`: Covariance set that spares the factor span.

# Related

  - [`OrthogonalUncertaintySet`](@ref)
  - [`mu_ucs`](@ref)
  - [`sigma_ucs`](@ref)
  - [`orthogonal_factor_span`](@ref)
"""
function ucs(ue::OrthogonalUncertaintySet, pr::AbstractPriorResult; rd = nothing, kwargs...)
    imsk, prr, rdr = investable_ucs_reduction(pr, rd)
    rr, w_sqrt, Q = orthogonal_factor_span(ue, prr)
    return expand_investable_ucs(orthogonal_mu_set(ue, prr, rr, w_sqrt, Q), imsk, pr),
           expand_investable_ucs(orthogonal_sigma_set(ue, prr, rr, w_sqrt, Q, rdr), imsk,
                                 pr)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fits the mean uncertainty set of an [`OrthogonalUncertaintySet`](@ref) from the prior result.

# Algorithm

 1. Reduce the prior result to the Investable Mask with [`investable_ucs_reduction`](@ref), a passthrough on a result that arrived reduced.
 2. Take the weighted factor span with [`orthogonal_factor_span`](@ref).
 3. Build the mean set with [`orthogonal_mu_set`](@ref).
 4. Write it back onto the full universe with [`expand_investable_ucs`](@ref).

# Arguments

  - `ue`: Orthogonal uncertainty set estimator.
  - `pr`: Prior result the optimisation is solving on.
  - `kwargs...`: Additional keyword arguments (ignored).

# Returns

  - `ucs::NormBallUncertaintySet`: Mean set on the Orthogonal Subspace.

# Related

  - [`OrthogonalUncertaintySet`](@ref)
  - [`ucs`](@ref)
  - [`orthogonal_mu_set`](@ref)
"""
function mu_ucs(ue::OrthogonalUncertaintySet, pr::AbstractPriorResult; kwargs...)
    imsk, prr, _ = investable_ucs_reduction(pr, nothing)
    rr, w_sqrt, Q = orthogonal_factor_span(ue, prr)
    return expand_investable_ucs(orthogonal_mu_set(ue, prr, rr, w_sqrt, Q), imsk, pr)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fits the covariance uncertainty set of an [`OrthogonalUncertaintySet`](@ref) from the prior result.

# Algorithm

 1. Reduce the prior result, and the returns data beside it, to the Investable Mask with [`investable_ucs_reduction`](@ref), a passthrough on a result that arrived reduced.
 2. Take the weighted factor span with [`orthogonal_factor_span`](@ref).
 3. Build the covariance set with [`orthogonal_sigma_set`](@ref).
 4. Write it back onto the full universe with [`expand_investable_ucs`](@ref).

# Arguments

  - `ue`: Orthogonal uncertainty set estimator.
  - `pr`: Prior result the optimisation is solving on.
  - `rd`: Returns data the set is being fitted beside, or `nothing`. Only a [`VarianceFraction`](@ref) holding an optimiser reads it, and the three-argument forms of [`sigma_ucs`](@ref) fill it in.
  - `kwargs...`: Additional keyword arguments (ignored).

# Returns

  - `ucs::CompactCovarianceUncertaintySet`: Covariance set that spares the factor span.

# Related

  - [`OrthogonalUncertaintySet`](@ref)
  - [`ucs`](@ref)
  - [`orthogonal_sigma_set`](@ref)
"""
function sigma_ucs(ue::OrthogonalUncertaintySet, pr::AbstractPriorResult; rd = nothing,
                   kwargs...)
    imsk, prr, rdr = investable_ucs_reduction(pr, rd)
    rr, w_sqrt, Q = orthogonal_factor_span(ue, prr)
    return expand_investable_ucs(orthogonal_sigma_set(ue, prr, rr, w_sqrt, Q, rdr), imsk,
                                 pr)
end

"""
    cross_sectional_diagnostic_weights(weighting::Nothing, csfm::CrossSectionalFactorModel)
    cross_sectional_diagnostic_weights(weighting::BenchmarkWeightMetric, csfm::CrossSectionalFactorModel)
    cross_sectional_diagnostic_weights(weighting::RegressionWeightMetric, csfm::CrossSectionalFactorModel)
    cross_sectional_diagnostic_weights(weighting::InverseIdiosyncraticVarianceMetric, csfm::CrossSectionalFactorModel)

Return the cross-sectional weight history an [`AbstractOrthogonalityMetric`](@ref) names, over the whole observation axis of a factor model block.

[`orthogonality_weights`](@ref) reads the same metrics off the same block and returns the weights of the latest observation, which an uncertainty set needs. A diagnostic scores every observation, so it reads the whole history through this function instead.

# Algorithm

 1. On `nothing`, return `nothing`.
 2. On [`BenchmarkWeightMetric`](@ref), refuse a `nothing` history `csfm.bw`, and return it otherwise.
 3. On [`RegressionWeightMetric`](@ref), refuse a `nothing` history `csfm.rw`, and return it otherwise.
 4. On [`InverseIdiosyncraticVarianceMetric`](@ref), read `vs`, the idiosyncratic variance history `csfm.vs`. Refuse a `nothing` history. Otherwise write `NaN` at every variance that last read a Leverage-One Pair with [`leverage_one_variances`](@ref), and return the element-wise inverse.

The variance of a Leverage-One Pair states nothing about the asset, so its weight is `NaN`, and each diagnostic leaves the asset out of that observation. A block whose `variance_leverage_one_mask` is [`MaskedLeverageOne`](@ref) holds no such variance, and each finite variance gives a weight.

Each of the three methods holds its own copy of the refusal, and the copies differ only in the name of the field and in what it holds.

# Arguments

  - `weighting`: The metric that names the history, or `nothing` for equal weights.
  - `csfm`: A cross-sectional factor model block.

# Validation

  - The field that the metric names is not `nothing`, else an `IsNothingError` that names the field.
  - On [`InverseIdiosyncraticVarianceMetric`](@ref): the rules of [`leverage_one_variances`](@ref).

# Returns

  - `u::Option{<:MatNum}`: `observations × assets`, and `nothing` under a `nothing` metric, which the diagnostics read as equal weights. A weight that is not finite leaves its asset out of the observation.

# Related

  - [`AbstractOrthogonalityMetric`](@ref)
  - [`orthogonality_weights`](@ref)
  - [`exposure_weights`](@ref)
  - [`leverage_one_variances`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function cross_sectional_diagnostic_weights(::Nothing, ::CrossSectionalFactorModel)
    return nothing
end
function cross_sectional_diagnostic_weights(::BenchmarkWeightMetric,
                                            csfm::CrossSectionalFactorModel)
    @argcheck(!isnothing(csfm.bw),
              IsNothingError("bw cannot be nothing: an exposure diagnostic reads the benchmark weight history of the block"))
    return csfm.bw
end
function cross_sectional_diagnostic_weights(::RegressionWeightMetric,
                                            csfm::CrossSectionalFactorModel)
    @argcheck(!isnothing(csfm.rw),
              IsNothingError("rw cannot be nothing: an exposure diagnostic reads the regression weight history of the block"))
    return csfm.rw
end
function cross_sectional_diagnostic_weights(::InverseIdiosyncraticVarianceMetric,
                                            csfm::CrossSectionalFactorModel)
    vs = csfm.vs
    @argcheck(!isnothing(vs),
              IsNothingError("vs cannot be nothing: an exposure diagnostic reads the idiosyncratic variance history of the block"))
    return one(real(eltype(vs))) ./
           leverage_one_variances(csfm.variance_leverage_one_mask, csfm.csr, vs, csfm.amr)
end

export IdiosyncraticVarianceScaling, OrthogonalUncertaintySet, MeanLeverageOneVariance,
       ZeroLeverageOneVariance
public AbstractOrthogonalScaling, orthogonal_scaling, AbstractLeverageOneVariance,
       leverage_one_variance_value
