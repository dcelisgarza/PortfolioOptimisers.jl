"""
$(DocStringExtensions.TYPEDEF)

Divides the regime statistic by the exact bias that its method reads in the inverse of an estimated variance. This is the default debias rule.

The inverse of an estimated variance is too large on average (Jensen's inequality), so a raw statistic has a mean above the one the method assumes. Each method reads its own moment of the ratio ``Q = \\hat{v} / \\sigma^2``: the root mean square reads ``\\mathbb{E}[1 / Q]``, the first moment reads ``\\mathbb{E}[Q^{-1/2}]^2`` and the log reads ``\\exp(-\\mathbb{E}[\\ln Q])``. [`regime_bias_table`](@ref) computes each one exactly from the law of the estimate. The statistic skips an estimate too young for its variance to be finite.

Under [`EstimatedCentring`](@ref) the deviation that the statistic reads shares its location with the terms of the estimate, so the two are not independent, and each method reads the moment of the deviation and the estimate together: ``\\mathbb{E}[u^{2} / Q]`` for the root mean square, and so on. This rule reads that dependence for every method, for the scalar estimator and the diagonal target on every path, and for the portfolio and the Mahalanobis targets on one decay. On the separate correlation path the portfolio and the Mahalanobis targets read the pre-centred law at `cor_decay`. [`LawDebias`](@ref) reads the law of the estimate alone.

# Constructors

    ExactDebias() -> ExactDebias

# Examples

```jldoctest
julia> RegimeAdjustedExpWeightedVariance().debias
ExactDebias()
```

# Related

  - [`AbstractRegimeDebias`](@ref)
  - [`LawDebias`](@ref)
  - [`regime_bias_table`](@ref)
"""
struct ExactDebias <: AbstractRegimeDebias end
"""
$(DocStringExtensions.TYPEDEF)

Divides the regime statistic by the bias of the law of the estimate alone, without the dependence of the deviation on the estimate.

The factor of each method is the one of [`ExactDebias`](@ref) with the deviation taken as independent of the estimate. Under [`PreCentred`](@ref) the two rules agree. Under [`EstimatedCentring`](@ref) the deviation shares its location with the terms of the estimate, and this rule omits that part: on the scalar estimator the root mean square reads 0.2 % low at a half-life of 10 and two lags, and on the Mahalanobis target at 5 to 12 assets the three methods read 0.2 % to 0.7 % high without HAC and 0.4 % to 1.4 % high with it. The Mahalanobis nodes cost about half of those of [`ExactDebias`](@ref) for the first moment and the log, and a third for the root mean square.

# Constructors

    LawDebias() -> LawDebias

# Examples

```jldoctest
julia> RegimeAdjustedExpWeightedCovariance(; debias = LawDebias()).debias
LawDebias()
```

# Related

  - [`AbstractRegimeDebias`](@ref)
  - [`ExactDebias`](@ref)
  - [`reads_dependence`](@ref)
"""
struct LawDebias <: AbstractRegimeDebias end
"""
    debiases(::AbstractRegimeDebias) -> Bool
    debiases(::Nothing) -> Bool

Whether the regime statistic corrects the bias of the estimate it reads.

With `debias = nothing`, the statistic is raw. Every observation above `min_obs` is scored. The mean of the statistic is above the one the method assumes, by 7 % at a half-life of 10 and 1.7 % at a half-life of 40 for the root mean square, so the regime multiplier is too large on average.

# Returns

  - `flag::Bool`: `true` for every [`AbstractRegimeDebias`](@ref), such as [`ExactDebias`](@ref) and [`LawDebias`](@ref), and `false` for `nothing`.

# Related

  - [`AbstractRegimeDebias`](@ref)
  - [`reads_dependence`](@ref)
  - [`regime_bias_open`](@ref)
"""
function debiases(::AbstractRegimeDebias)
    return true
end
function debiases(::Nothing)
    return false
end
"""
    reads_dependence(::ExactDebias) -> Bool
    reads_dependence(::Option{<:LawDebias}) -> Bool

Whether the bias of the regime statistic reads the dependence of the deviation on the estimate,
which an estimated location puts in.

# Returns

  - `flag::Bool`: `true` for [`ExactDebias`](@ref), `false` for [`LawDebias`](@ref) and
    `nothing`.

# Related

  - [`AbstractRegimeDebias`](@ref)
  - [`debiases`](@ref)
  - [`regime_bias_table`](@ref)
"""
function reads_dependence(::ExactDebias)
    return true
end
function reads_dependence(::Option{<:LawDebias})
    return false
end
"""
$(DocStringExtensions.TYPEDEF)

Divides each deviation of the HAC correlation by its own plain volatility. This is the default rule.

The volatility is the plain variance state after it takes the deviation, under the rule of `cor_vol`. It is the volatility that the plain correlation state reads. Each deviation keeps one standardised value in its square and in each lagged product. The correlation state is thus positive semidefinite where every asset has the same observations. The plain variance holds no lagged product, and it is never negative.

# Constructors

    OwnVolatility() -> OwnVolatility

# Examples

```jldoctest
julia> RegimeAdjustedExpWeightedCovariance().hac_vol
OwnVolatility()
```

# Related

  - [`AbstractHacVolatility`](@ref)
  - [`VolatilityBeforeUpdate`](@ref)
  - [`hac_standardised_row`](@ref)
"""
struct OwnVolatility <: AbstractHacVolatility end
"""
$(DocStringExtensions.TYPEDEF)

Divides a row of the HAC correlation and its lagged rows by the HAC volatility before the row.

The rule is an approximation. A deviation divides by one volatility on its own row and by another as a lag. The state thus need not be positive semidefinite, also where every asset has the same observations. The report repairs such a state. On normal returns of 12 assets, 7 % to 64 % of the states of rows 20 to 40 were indefinite.

The mean square error of the correlation, against that of [`OwnVolatility`](@ref), depends on the correlation and on the count of the rows. On the same returns, at two and five lags and after 10 to 20 half-lives of the correlation, it is 4 % to 15 % smaller at a correlation of 0.3 and 0 % to 8 % smaller at 0.6, and 1.3 to 3.2 times larger at 0.9. In rows two to six half-lives old it is 4 to 11 times larger at 0.9. A few samples carry that error: the ratio of the medians at 0.9 is 1.0 to 1.1 after 10 half-lives. Prefer the default where the assets are strongly correlated or where the history is short.

# Constructors

    VolatilityBeforeUpdate() -> VolatilityBeforeUpdate

# Examples

```jldoctest
julia> RegimeAdjustedExpWeightedCovariance(; hac_vol = VolatilityBeforeUpdate()).hac_vol
VolatilityBeforeUpdate()
```

# Related

  - [`AbstractHacVolatility`](@ref)
  - [`OwnVolatility`](@ref)
  - [`hac_standardised_row`](@ref)
"""
struct VolatilityBeforeUpdate <: AbstractHacVolatility end
"""
    hac_standardised_row(::OwnVolatility, ce::RegimeAdjustedExpWeightedCovariance, cache::RegimeAdjustedCovarianceState, inv_sigma::VecNum)
    hac_standardised_row(::VolatilityBeforeUpdate, ce::RegimeAdjustedExpWeightedCovariance, cache::RegimeAdjustedCovarianceState, inv_sigma::VecNum)

The row that the HAC correlation of the separate path stores, and the factor of the row and of its lags.

Under [`OwnVolatility`](@ref) the row holds each deviation times `inv_sigma`, the inverse of its own plain volatility, and the factor is one. Each deviation thus keeps one standardised value in each of its products. Under [`VolatilityBeforeUpdate`](@ref) the row holds the deviations as they are. The factor is the inverse of the HAC volatility before the row. A deviation thus divides by one volatility on its own row and by another as a lag.

# Arguments

  - `rule`: The rule of the `hac_vol` field.
  - `ce`: Covariance estimator configuration.
  - `cache`: State of the fit, before the HAC variance and the counts take the row.
  - `inv_sigma`: Inverse plain volatility of each asset after the row, from [`update_var_cor!`](@ref).

# Returns

  - `y::VecNum`: The row that the buffer stores.
  - `scale::Union{Number, VecNum}`: The factor of the row and of each lagged row.

# Related

  - [`AbstractHacVolatility`](@ref)
  - [`hac_covariance_step!`](@ref)
  - [`hac_step!`](@ref)
"""
function hac_standardised_row(::OwnVolatility, ::RegimeAdjustedExpWeightedCovariance,
                              cache::RegimeAdjustedCovarianceState, inv_sigma::VecNum)
    return cache.Xi .* inv_sigma, one(eltype(inv_sigma))
end
function hac_standardised_row(::VolatilityBeforeUpdate,
                              ce::RegimeAdjustedExpWeightedCovariance,
                              cache::RegimeAdjustedCovarianceState, ::VecNum)
    K = centring_terms.(Ref(ce.centring), cache.obs_count)
    # The rule of `cor_vol` reads a state that is seeded at zero, so the estimate takes its weight.
    v = hac_moment(cache.hac_variance) .* (one(ce.decay) .- ce.decay .^ K)
    return cache.Xi,
           inverse_volatility(correlation_variance(ce.cor_vol, v, ce.decay, K), ce.min_val)
end
"""
$(DocStringExtensions.TYPEDEF)

Standardises each product of the separate correlation path by the bias-corrected variance. This is the default rule.

The variance state is seeded at zero, so after ``K`` steps it holds ``1 - \\lambda^{K}`` times the variance. A product divided by the raw state thus carries the weight ``1 / (1 - \\lambda^{K})``, which falls with ``K``. The correlation cancels a scale that is the same for every product, but not this one, so in the warm-up the first products weigh more than the weights that the bias tables of [`PortfolioTarget`](@ref) assume. This rule divides the state by ``1 - \\lambda^{K}`` first. At 4 uncorrelated assets and 20 observations it moved the factor of `PortfolioTarget` from 3.5 % high to 0.05 %, and at 12 assets with a correlation of 0.5 from 8.0 % to 1.7 %. The steady state does not change. `cor_vol = nothing` reads the raw state, the rule of the oracle.

# Constructors

    BiasCorrectedVolatility() -> BiasCorrectedVolatility

# Examples

```jldoctest
julia> RegimeAdjustedExpWeightedCovariance().cor_vol
BiasCorrectedVolatility()
```

# Related

  - [`AbstractCorrelationVolatility`](@ref)
  - [`correlation_variance`](@ref)
"""
struct BiasCorrectedVolatility <: AbstractCorrelationVolatility end
"""
    correlation_variance(::BiasCorrectedVolatility, v::VecNum, decay::Number, K::AbstractVector{<:Integer})
    correlation_variance(::Nothing, v::VecNum, decay::Number, K::AbstractVector{<:Integer})

The variance that standardises each product of the separate correlation path.

With `cor_vol = nothing`, each product divides by the raw variance state, seeded at zero. This is the rule of the oracle. In the warm-up it weighs the first products of the correlation more than the bias tables of [`PortfolioTarget`](@ref) assume. The steady state is the same as under [`BiasCorrectedVolatility`](@ref).

# Arguments

  - `v`: The variance state that the product divides by.
  - `decay`: The decay of the variance.
  - `K`: The count of the steps that each entry of `v` holds.

# Returns

  - `v::VecNum`: `v` divided by its weight ``1 - \\lambda^{K}`` under [`BiasCorrectedVolatility`](@ref), and `v` unchanged under `nothing`.

# Related

  - [`AbstractCorrelationVolatility`](@ref)
"""
function correlation_variance(::BiasCorrectedVolatility, v::VecNum, decay::Number,
                              K::AbstractVector{<:Integer})
    return v ./ max.(one(decay) .- decay .^ K, eps(decay))
end
function correlation_variance(::Nothing, v::VecNum, ::Number, ::AbstractVector{<:Integer})
    return v
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

States whether the estimator runs the variance and the correlation at separate decays.

A `cor_decay` of `nothing` states one decay for the whole matrix, and a `cor_decay` equal to
`decay` states the same recursion in two places. Both take the single covariance recursion, so
the cache allocates no correlation state.

# Arguments

  - `ce`: Regime-adjusted exponentially weighted covariance estimator.

# Returns

  - `flag::Bool`: `true` where `cor_decay` is not `nothing` and differs from `decay`.

# Related

  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`RegimeAdjustedCovarianceState`](@ref)
"""
function has_separate_cor_decay(ce::RegimeAdjustedExpWeightedCovariance)
    return !isnothing(ce.cor_decay) && !isapprox(ce.cor_decay, ce.decay)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the effective number of observations of the correlation of a regime-adjusted covariance over `n` rows.

The denoising step processes the correlation, so the count is the count of the correlation. Under a separate correlation decay, the correlation reads the pre-centred law at `cor_decay`, as the regime bias does. Otherwise it reads `decay` and the centring of the estimator. The count ignores the regime multiplier and the lags of a HAC adjustment, as [`variance_count`](@ref) does.

# Arguments

  - `ce`: Regime-adjusted exponentially weighted covariance estimator.
  - `n`: Number of rows.

# Returns

  - `T_e::Number`: The effective number of observations, from [`exp_weighted_covariance_count`](@ref).

# Related

  - [`effective_observation_count`](@ref)
  - [`has_separate_cor_decay`](@ref)
  - [`exp_weighted_covariance_count`](@ref)
"""
function regime_correlation_count(ce::RegimeAdjustedExpWeightedCovariance, n::Integer)
    return if has_separate_cor_decay(ce)
        exp_weighted_covariance_count(ce.cor_decay, n, PreCentred())
    else
        exp_weighted_covariance_count(ce.decay, n, ce.centring)
    end
end
# The diagonal of the covariance weights the squares at `decay`, and not at the correlation decay
# `cor_decay`, as `RegimeAdjustedExpWeightedVariance` weights them. The two regime multipliers can
# differ, and the count ignores the multiplier, so the two estimators read one count.
function variance_count(ce::RegimeAdjustedExpWeightedCovariance, X::MatNum,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return variance_count(ce.decay, X, ce.centring, amsk)
end
function effective_observation_count(ce::RegimeAdjustedExpWeightedCovariance, X::MatNum;
                                     kwargs...)
    return regime_correlation_count(ce, size(X, 1))
end
function effective_observation_count(ce::RegimeAdjustedExpWeightedCovariance,
                                     state::RegimeAdjustedCovarianceState; kwargs...)
    return regime_correlation_count(ce, observation_count(state))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the weights of the observations of the correlation of a regime-adjusted covariance over `n` rows.

The denoising step processes the correlation, so the weights decay at `cor_decay` under a separate correlation decay, and at `decay` otherwise.

# Arguments

  - `ce`: Regime-adjusted exponentially weighted covariance estimator.
  - `n`: Number of rows.

# Returns

  - `w::VecNum`: The weights, from [`exp_weighted_observation_law`](@ref).

# Related

  - [`observation_law`](@ref)
  - [`regime_correlation_count`](@ref)
"""
function regime_correlation_law(ce::RegimeAdjustedExpWeightedCovariance, n::Integer)
    decay = has_separate_cor_decay(ce) ? ce.cor_decay : ce.decay
    return exp_weighted_observation_law(decay, n)
end
function observation_law(ce::RegimeAdjustedExpWeightedCovariance, X::MatNum; kwargs...)
    return regime_correlation_law(ce, size(X, 1))
end
function observation_law(ce::RegimeAdjustedExpWeightedCovariance,
                         state::RegimeAdjustedCovarianceState; kwargs...)
    return regime_correlation_law(ce, observation_count(state))
end
"""
$(DocStringExtensions.TYPEDEF)

Refuses a covariance block with a negative eigenvalue while the block is young, and scores it once the block is old. This is the default rule of [`PortfolioTarget`](@ref).

The block is young while the gate that [`MahalanobisTarget`](@ref) reads under [`ExactDebias`](@ref) is closed for the same assets: [`regime_bias_open`](@ref) under `ExactDebias()` at the count of the youngest asset, under every `debias` of the estimator. The gate opens at ``n + 4`` terms for ``n`` assets. The block holds no lagged product, so it is positive semidefinite at every count where every asset has the same observations. A block of assets with different histories need not be positive definite at any count, and once the gate is open this rule scores it, so the steady state of a panel with a holiday or a late listing does not move.

On a case of iid Normal returns at 8 assets, an equicorrelation of 0.9, a half-life of 10, `debias = nothing` and 30 seeds of 40 rows, with a holiday in a quarter of the cells, the largest root-mean-square regime state of the inverse-volatility direction was 9.3 where the block was scored as it is, and 7.2 under this rule. This rule scored 763 of 1043 rows. With no holiday the rules gave one result. The case took the variances of [`OwnRowVariance`](@ref).

# Constructors

    RefuseIndefiniteWarmup() -> RefuseIndefiniteWarmup

# Examples

```jldoctest
julia> PortfolioTarget().indefinite
RefuseIndefiniteWarmup()
```

# Related

  - [`AbstractIndefiniteBlockRule`](@ref)
  - [`ClipIndefiniteBlock`](@ref)
  - [`ScoreIndefiniteBlock`](@ref)
  - [`indefinite_block`](@ref)
"""
struct RefuseIndefiniteWarmup <: AbstractIndefiniteBlockRule end
"""
$(DocStringExtensions.TYPEDEF)

Clips the eigenvalues of the correlation of a covariance block at zero, keeps the variances, and scores the direction on the clipped block, at every count.

The clip is the one that [`regime_adjusted_covariance`](@ref) applies to the report, [`restore_psd!`](@ref). A block that has a Cholesky factor is kept as it is, so the rule costs one Cholesky factor per row, and one eigendecomposition only where the block is not positive definite. It moves the statistic of a panel with a holiday or a late listing in the steady state too, where the block need not be positive semidefinite. On the case of iid Normal returns of [`RefuseIndefiniteWarmup`](@ref), the largest regime state was 9.7, against 9.3 where the block was scored as it is.

# Constructors

    ClipIndefiniteBlock() -> ClipIndefiniteBlock

# Examples

```jldoctest
julia> PortfolioTarget(; indefinite = ClipIndefiniteBlock()).indefinite
ClipIndefiniteBlock()
```

# Related

  - [`AbstractIndefiniteBlockRule`](@ref)
  - [`RefuseIndefiniteWarmup`](@ref)
  - [`ScoreIndefiniteBlock`](@ref)
  - [`indefinite_block`](@ref)
"""
struct ClipIndefiniteBlock <: AbstractIndefiniteBlockRule end
"""
$(DocStringExtensions.TYPEDEF)

Scores a covariance block as it is, positive definite or not.

A direction whose variance is at or below `min_val` is still refused, as [`regime_statistic`](@ref) states. A direction with a small positive variance on an indefinite block scores a large statistic, which the clip `regime_mult_bounds` of the estimator bounds where it is set.

# Constructors

    ScoreIndefiniteBlock() -> ScoreIndefiniteBlock

# Examples

```jldoctest
julia> PortfolioTarget(; indefinite = ScoreIndefiniteBlock()).indefinite
ScoreIndefiniteBlock()
```

# Related

  - [`AbstractIndefiniteBlockRule`](@ref)
  - [`RefuseIndefiniteWarmup`](@ref)
  - [`ClipIndefiniteBlock`](@ref)
  - [`indefinite_block`](@ref)
"""
struct ScoreIndefiniteBlock <: AbstractIndefiniteBlockRule end
"""
    indefinite_block(::RefuseIndefiniteWarmup, C::MatNum, young::Bool)
    indefinite_block(::ClipIndefiniteBlock, C::MatNum, young::Bool)
    indefinite_block(::ScoreIndefiniteBlock, C::MatNum, young::Bool)

The covariance block that the portfolio regime statistic reads.

# Arguments

  - `C`: The bias-corrected covariance block of the assets that contribute to the statistic.
  - `young`: Whether the block is young, that is whether the gate that [`MahalanobisTarget`](@ref) reads under `ExactDebias()` is closed for the same assets.

# Returns

  - `block::Option{<:MatNum}`: `nothing` under [`RefuseIndefiniteWarmup`](@ref) where the block is young and has an eigenvalue below ``-n \\epsilon`` times the largest in size, and `C` else. A singular block, such as a block of fewer observations than assets, is kept: each direction reads a true variance on it. A copy of `C` with the clip of [`restore_psd!`](@ref) under [`ClipIndefiniteBlock`](@ref). `C` under [`ScoreIndefiniteBlock`](@ref).

# Related

  - [`AbstractIndefiniteBlockRule`](@ref)
  - [`PortfolioTarget`](@ref)
"""
function indefinite_block(::RefuseIndefiniteWarmup, C::MatNum, young::Bool)
    if !young || LinearAlgebra.issuccess(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(C);
                                                                check = false))
        return C
    end
    # A singular block of fewer rows than assets is positive semidefinite, and each direction
    # reads a true variance on it: only a negative eigenvalue refuses the block.
    vals = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(C))
    return vals[1] < -length(vals) * eps(eltype(vals)) * maximum(abs, vals) ? nothing : C
end
function indefinite_block(::ClipIndefiniteBlock, C::MatNum, ::Bool)
    return restore_psd!(copy(C))
end
function indefinite_block(::ScoreIndefiniteBlock, C::MatNum, ::Bool)
    return C
end
export ExactDebias, LawDebias, OwnVolatility, VolatilityBeforeUpdate,
       BiasCorrectedVolatility, RefuseIndefiniteWarmup, ClipIndefiniteBlock,
       ScoreIndefiniteBlock
public debiases, reads_dependence, hac_standardised_row, correlation_variance,
       indefinite_block
