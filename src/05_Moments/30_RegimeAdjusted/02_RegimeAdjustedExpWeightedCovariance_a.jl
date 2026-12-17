"""
$(DocStringExtensions.TYPEDEF)

Names the regime statistic that [`RegimeAdjustedExpWeightedCovariance`](@ref) reads from one observation.

The statistic compares the realised risk of the observation with the risk that the covariance
before it predicts, so the target names which part of the covariance the regime multiplier
calibrates. The cross-sectional bias statistic of [menchero2011](@cite) reads the volatilities
alone, and it is [`DiagonalTarget`](@ref). The Short-Term Volatility Updating of
[paleologo2025](@cite) reads the whole standardised vector, and it is [`MahalanobisTarget`](@ref).

# Interfaces

To implement a new regime-adjustment target, subtype `RegimeAdjustedTarget` and implement
`regime_statistic`. Implement `min_active_assets` where the statistic needs more than one
scored asset. Implement `regime_denom` to use the target with
[`FirstMomentRegimeAdjusted`](@ref), and `regime_kappa` to use it with
[`LogRegimeAdjusted`](@ref). A new target takes no bias correction, under every `debias` rule.

## `regime_statistic`

  - `regime_statistic(target::MyTarget, X::VecNum, C::MatNum, idx::AbstractVector{<:Integer}, min_val::Number) -> Option{<:VecNum}`:
    One statistic for each direction that the target reads, from the deviations `X` of the scored
    assets, their bias-corrected covariance block `C` before the observation, and their index
    `idx` in the universe. Under correct calibration the statistic has the mean `length(X)`.
    `nothing` skips the observation.

## `min_active_assets`

  - `min_active_assets(target::MyTarget) -> Int`: The smallest count of scored assets at which
    the target gives a statistic. It is one by default.

## `regime_denom`

  - `regime_denom(method::FirstMomentRegimeAdjusted, target::MyTarget, n::Integer) -> Number`:
    The expectation of the root of the statistic of `n` scored assets under correct calibration.

## `regime_kappa`

  - `regime_kappa(method::LogRegimeAdjusted, target::MyTarget, n::Integer) -> Number`: The
    expectation of the log of the statistic of `n` scored assets under correct calibration.

### Examples

```jldoctest
julia> struct MyTarget <: PortfolioOptimisers.RegimeAdjustedTarget end

julia> function PortfolioOptimisers.regime_statistic(::MyTarget, X::AbstractVector,
                                                     C::AbstractMatrix,
                                                     ::AbstractVector{<:Integer}, min_val::Number)
           return [sum(abs2, X ./ sqrt.(max.(LinearAlgebra.diag(C), min_val)))]
       end;

julia> PortfolioOptimisers.min_active_assets(MyTarget())
1

julia> X = [0.01 -0.02; -0.015 0.03; 0.02 -0.01; -0.005 0.012; 0.008 -0.02; -0.02 0.03];

julia> kw = (; decay = 0.9, min_obs = 2, regime_min_obs = 1, debias = nothing,
             regime_method = RootMeanSquaredAdjusted());

julia> cov(RegimeAdjustedExpWeightedCovariance(; regime_target = MyTarget(), kw...), X) ≈
       cov(RegimeAdjustedExpWeightedCovariance(; regime_target = DiagonalTarget(), kw...), X)
true
```

# Related

  - [`MahalanobisTarget`](@ref)
  - [`DiagonalTarget`](@ref)
  - [`PortfolioTarget`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`RegimeAdjustedMethod`](@ref)

# References

  - $(ref_dict[:menchero2011]) Section 4.3, Equation 4.3.
  - $(ref_dict[:paleologo2025]) Section 6.3.3, Model 6.8.
"""
abstract type RegimeAdjustedTarget <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the smallest count of scored assets at which a regime-adjustment target gives a statistic.

# Arguments

  - `::RegimeAdjustedTarget`: Regime-adjustment target (unused by this default method).

# Returns

  - `1::Int`: The default is one scored asset.

# Related

  - [`RegimeAdjustedTarget`](@ref)
  - [`MahalanobisTarget`](@ref)
"""
function min_active_assets(::RegimeAdjustedTarget)
    return 1
end
"""
$(DocStringExtensions.TYPEDEF)

Scores an observation by its squared Mahalanobis distance against the covariance that stands before it.

The distance reads every eigen-direction of the block of the scored assets, so the target
calibrates the whole covariance structure. A direction with a small estimated variance takes as
much weight as the market direction. The target needs two scored assets.

The squared distance is the ``\\lVert \\boldsymbol{u}_{t} \\rVert^{2}`` of the Short-Term
Volatility Updating of [paleologo2025](@cite), with
``\\boldsymbol{u}_{t} = \\mathbf{C}_{t}^{-1/2} \\mathbf{V}_{t}^{-1} \\boldsymbol{f}_{t}``. There,
``\\mathbf{C}_{t}`` is the correlation, ``\\mathbf{V}_{t}`` the diagonal of the volatilities and
``\\boldsymbol{f}_{t}`` the returns of the model. Under Model 6.8 it is ``e^{x_{t}}`` times a
``\\chi^{2}_{n}`` variate. The book defines ``\\kappa`` as the expectation of the log of that
variate and prints no closed form. At the default law, [`regime_kappa`](@ref) is that
expectation, ``\\psi(n/2) + \\ln 2``. The book reads the covariance of the model, and this target reads
the estimate before the observation.

The statistic reads the inverse of an estimated block, and the inverse of an estimate is too
large on average (Jensen's inequality). At 12 assets and a half-life of 10, the squared distance
of a correctly calibrated return is 1.6 times its dimension. Before the block has more than
`n + 1` observations the mean is not finite, and before it has more than `n + 3` the variance is
not finite, so one observation can hold the smoothed regime state. Where the `debias` field of
[`RegimeAdjustedExpWeightedCovariance`](@ref) is [`ExactDebias`](@ref) or [`LawDebias`](@ref),
the target skips those observations. It divides the other statistics by the bias that its
regime method reads, so the statistic has the calibration that the method assumes.

# Mathematical definition

```math
\\begin{align}
d^{2} &= \\frac{u^{\\top} \\hat{C}^{-1} u}{\\beta}\\,, &
u^{\\top} \\hat{C}^{-1} u &= \\chi^{2}_{n}\\, R\\,, &
R &= \\frac{1}{S}\\,, &
w_{j} &= \\frac{(1 - \\lambda)\\, \\lambda^{j}}{1 - \\lambda^{K}}\\,.
\\end{align}
```

Where:

  - ``u``: Returns of the ``n`` contributing assets at the observation.
  - ``\\hat{C}``: Bias-corrected covariance block of those assets, from the observations before it.
  - ``K``: Smallest count of observations among the contributing assets. The target skips the
    update while ``K \\le n + 3``. With a HAC adjustment, it skips the update while the effective
    count of the banded weight matrix is ``n + 1`` or less.
  - ``\\lambda``: `cor_decay` where the separate correlation path runs, else `decay`.
  - ``S``: Schur complement of one direction in ``W = \\sum_{j} w_{j} z_{j} z_{j}^{\\top}``,
    ``z_{j} \\sim N(0, I_{n})``. ``R`` is independent of the ``\\chi^{2}_{n}`` factor.
  - ``\\beta``: Bias factor of the regime method without a HAC adjustment, from
    [`mahalanobis_regime_bias!`](@ref), times the variance factor of
    [`variance_noise_bias!`](@ref) on the separate correlation path:
    ``\\mathbb{E}[R]`` for `RootMeanSquaredAdjusted`, ``\\mathbb{E}[\\sqrt{R}]^{2}`` for
    `FirstMomentRegimeAdjusted`, and ``\\exp(\\mathbb{E}[\\ln R])`` for `LogRegimeAdjusted`. With
    equal weights ``R = K / \\chi^{2}_{K - n + 1}`` exactly. On exponential weights the factor comes
    from a recursion over the ``n - 1`` other directions. The recursion is exact at one asset and
    at equal weights, and it is within 0.15 % of a Monte Carlo at half-lives of 10 and more.

With `debias = nothing`, ``\\beta = 1``, and the target scores every observation above
`min_obs`. A block that is not positive definite then takes the ridge of
[`safe_regime_cholesky`](@ref). Its statistic can be about ``10^{12}``, and that one value holds
the regime state for many half-lives.

The factor assumes one shared history of returns, and the weights of the recursion. On iid
Normal returns at 12 assets and a half-life of 10, the squared multiplier of each of the three
methods is then 1.000 within 0.002.

A HAC estimate reads the same recursion on the spectrum of its banded weight matrix, and it
skips a block with too few effective observations. At two lags, 12 assets and a half-life of 10,
the three methods read 1.0035, 1.0031 and 1.0023 within 0.004 over 8 seeds. With the fixed point
of the mean they read 0.984, 0.952 and 0.920.

On the separate correlation path the factor reads `cor_decay`. [`variance_noise_bias!`](@ref)
adds the noise of the variance at `decay`, to the mean and to the spread of each method. At a
correlation half-life of 20, the three methods read 0.998, 0.997 and 0.996 over 8 seeds, and
1.032, 1.030 and 1.027 at `cor_decay` alone. At two HAC lags, each correlation row divides by the
volatility before its update, and the tables at `cor_decay` read the kernel of
[`hac_row_kernel`](@ref). The three methods then read 1.001, 1.001 and 1.000 over 8 seeds.
`RootMeanSquaredAdjusted` reads 1.090 at `cor_decay` alone, and 1.026 with the rule after the
update.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MahalanobisTarget(;
        recursion::AbstractLevelRecursion = MeanLevelRecursion()
    ) -> MahalanobisTarget

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> MahalanobisTarget()
MahalanobisTarget
  recursion ┴ MeanLevelRecursion()
```

# Related

  - [`RegimeAdjustedTarget`](@ref)
  - [`DiagonalTarget`](@ref)
  - [`PortfolioTarget`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`mahalanobis_regime_bias!`](@ref)
  - [`variance_noise_bias!`](@ref)
  - [`AbstractLevelRecursion`](@ref)

# References

  - $(ref_dict[:paleologo2025]) Section 6.3.3, pages 122 and 123, Model 6.8 and the estimate of the state.
"""
@concrete struct MahalanobisTarget <: RegimeAdjustedTarget
    """
    $(field_dict[:ra_recursion])
    """
    recursion
    function MahalanobisTarget(recursion::AbstractLevelRecursion)
        return new{typeof(recursion)}(recursion)
    end
end
function MahalanobisTarget(;
                           recursion::AbstractLevelRecursion = MeanLevelRecursion())::MahalanobisTarget
    return MahalanobisTarget(recursion)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the smallest count of scored assets at which the Mahalanobis target gives a statistic.

# Arguments

  - `::MahalanobisTarget`: Mahalanobis regime-adjustment target (unused).

# Returns

  - `2::Int`: The target needs two scored assets.

# Related

  - [`MahalanobisTarget`](@ref)
  - [`RegimeAdjustedTarget`](@ref)
"""
function min_active_assets(::MahalanobisTarget)
    return 2
end
"""
$(DocStringExtensions.TYPEDEF)

Targets the diagonal of a covariance matrix, in a regime adjustment and in a geodesic shrinkage.

In a regime adjustment, the statistic divides each return by its own volatility and sums the squares, so it calibrates the volatilities and reads no correlation. This is the cross-sectional bias statistic of Equation 4.3 of [menchero2011](@cite), times the count of the assets. In a [`GeodesicShrinkageCovariance`](@ref), the target matrix is the diagonal of the matrix that the estimator shrinks. It keeps the variances and removes every correlation.

Each term of the regime statistic reads one estimated variance, and the inverse of an estimate is too large on average. Where the estimator has `debias = ExactDebias()`, [`regime_target_statistic`](@ref) divides each term by the mean of that inverse at the count of its asset, so the statistic has the mean ``n`` at every correlation. The root and the log of the statistic read its law, which the correlation of the assets and the noise of each estimate set, so for the first-moment and the log methods it then divides the sum by [`diagonal_law_factor`](@ref).

# Mathematical definition

```math
\\begin{align}
d_{t}^{2} &= \\frac{1}{\\gamma} \\sum_{i \\in \\mathcal{A}_{t}} \\frac{u_{i,t}^{2}}{f_{i}\\, \\hat{C}_{ii}}\\,.
\\end{align}
```

Where:

  - ``d_{t}^{2}``: Regime statistic of observation ``t``.
  - $(math_dict[:A_t_regime])
  - ``u_{i,t}``: Deviation of the return of asset ``i`` at observation ``t``.
  - ``\\hat{C}_{ii}``: Bias-corrected variance of asset ``i`` before observation ``t``.
  - ``f_{i}``: Mean of the inverse of that estimated variance, from [`regime_bias_table`](@ref), or
    one under `debias = nothing`.
  - ``\\gamma``: Factor of [`diagonal_law_factor`](@ref) for the first-moment and the log methods,
    and one for every other method and under `debias = nothing`.

With ``f_{i} = \\gamma = 1``, the root-mean-squared method reads ``d_{t}^{2} / n_{t}``, the
square of the bias statistic of [menchero2011](@cite).

# Related

  - [`RegimeAdjustedTarget`](@ref)
  - [`MahalanobisTarget`](@ref)
  - [`PortfolioTarget`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`GeodesicShrinkageCovariance`](@ref)
  - [`AbstractCovarianceShrinkageTarget`](@ref): the other target rules of a geodesic shrinkage.

# References

  - $(ref_dict[:menchero2011]) Section 4.3, Equation 4.3.
"""
struct DiagonalTarget <: RegimeAdjustedTarget end
"""
$(DocStringExtensions.TYPEDEF)

Scores an observation by its squared return along each portfolio direction over the variance of that direction.

The target calibrates the covariance along the directions that a portfolio holds, and reads no
other direction. Each direction gives one statistic, and the regime method averages the
transformed statistics.

The Short-Term Volatility Updating of [paleologo2025](@cite) reads the whole standardised vector.
Under its Model 6.8, the return along a fixed direction ``\\boldsymbol{p}`` is
``e^{x_{t}/2} \\sqrt{\\boldsymbol{p}^{\\intercal} \\boldsymbol{\\Omega} \\boldsymbol{p}}\\, z_{t}``,
with the covariance ``\\boldsymbol{\\Omega}`` of the model and a standard normal ``z_{t}``. So
each direction reads the same latent ``x_{t}``, as ``e^{x_{t}}`` times a ``\\chi^{2}_{1}``
variate. This target is that case of one dimension, times ``n_{t}`` so that its mean is
``n_{t}``. The inverse-volatility direction of `w = nothing` is a construction of this library.

Each direction reads one estimated variance, and the inverse of an estimate is too large on
average. Where the estimator has `debias = ExactDebias()`, [`regime_target_statistic`](@ref) divides each
direction by the bias that the regime method reads. The factor is exact for fixed weights. The
inverse-volatility direction of `w = nothing` is built from the same estimate, so a smaller bias
remains, which that function states.

A direction reads the block as a covariance. A HAC block in the warm-up, and a block of assets
with different histories, need not be positive definite. A direction with a small positive
variance on such a block scores a large statistic. At 8 assets, a half-life of 10 and two lags,
one row of a block with the smallest eigenvalue ``-0.31`` had ``r^{2} = 0.51`` against a
direction variance of 0.0057, and it scored 51. The `indefinite` field names
what the statistic does with such a block.

# Mathematical definition

```math
\\begin{align}
d_{k,t}^{2} &= \\frac{n_{t}\\, (\\boldsymbol{p}_{k}^{\\intercal} \\boldsymbol{u}_{t})^{2}}
{f_{k}\\, \\boldsymbol{p}_{k}^{\\intercal} \\hat{\\mathbf{C}} \\boldsymbol{p}_{k}}\\,.
\\end{align}
```

Where:

  - ``d_{k,t}^{2}``: Regime statistic of direction ``k`` at observation ``t``.
  - $(math_dict[:A_t_regime])
  - ``\\boldsymbol{u}_{t}``: Deviations of the returns of the assets of ``\\mathcal{A}_{t}``.
  - ``\\boldsymbol{p}_{k}``: Direction ``k``. Each row of `w` with a positive sum over
    ``\\mathcal{A}_{t}`` gives one direction, its entries on ``\\mathcal{A}_{t}`` divided by
    that sum. Where `w` is `nothing`, the one direction is ``p_{i} \\propto 1 / \\sqrt{\\hat{C}_{ii}}``,
    with a unit sum.
  - ``\\hat{\\mathbf{C}}``: Bias-corrected covariance block of ``\\mathcal{A}_{t}`` before
    observation ``t``.
  - ``f_{k}``: Bias factor of direction ``k``, which [`regime_target_statistic`](@ref) states, or
    one under `debias = nothing`.

The target does not score an observation whose direction has a variance at or below `min_val`.
It does not score an observation whose block the rule of `indefinite` refuses either, under
every `debias`. The default rule refuses a young block with a negative eigenvalue.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PortfolioTarget(;
        w::Option{<:Union{VecNum, MatNum}} = nothing,
        indefinite::AbstractIndefiniteBlockRule = RefuseIndefiniteWarmUp()
    ) -> PortfolioTarget

Keywords correspond to the struct's fields. The bound is the pair of shapes the fit can honour,
because [`Statistics.cov(ce::RegimeAdjustedExpWeightedCovariance, X::MatNum; dims::Int = 1, estimation_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)`](@ref) reads a bare matrix and carries no asset names. The count of assets, the sign of each weight and the sum of each row are checked at the fit, where the universe is known.

## Validation

  - If `w` is not `nothing`, `!isempty(w)`.

# Examples

```jldoctest
julia> PortfolioTarget()
PortfolioTarget
           w ┼ nothing
  indefinite ┴ RefuseIndefiniteWarmUp()
```

# Related

  - [`RegimeAdjustedTarget`](@ref)
  - [`MahalanobisTarget`](@ref)
  - [`DiagonalTarget`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)

# References

  - $(ref_dict[:paleologo2025]) Section 6.3.3, page 123, Model 6.8.
"""
@concrete struct PortfolioTarget <: RegimeAdjustedTarget
    """
    $(field_dict[:ra_w])
    """
    w
    """
    $(field_dict[:ra_indefinite])
    """
    indefinite
    function PortfolioTarget(w::Option{<:Union{VecNum, MatNum}},
                             indefinite::AbstractIndefiniteBlockRule)
        if !isnothing(w)
            @argcheck(!isempty(w), IsEmptyError("w cannot be empty"))
        end
        return new{typeof(w), typeof(indefinite)}(w, indefinite)
    end
end
function PortfolioTarget(; w::Option{<:Union{VecNum, MatNum}} = nothing,
                         indefinite::AbstractIndefiniteBlockRule = RefuseIndefiniteWarmUp())::PortfolioTarget
    return PortfolioTarget(w, indefinite)
end
"""
$(DocStringExtensions.TYPEDEF)

Online exponentially weighted covariance estimator with regime-state adjustment.

At each observation it updates a running exponentially weighted covariance. It also makes a
one-step-ahead statistic, which compares the realised risk of that observation with the risk
that the state predicted before it. `regime_decay` smooths the statistic into a scalar regime
state, and the estimator multiplies the covariance by the square of the multiplier of that state.

The estimator is the covariance twin of [`RegimeAdjustedExpWeightedVariance`](@ref). It shares
the [`RegimeAdjustedMethod`](@ref) family of that type, and it adds a
[`RegimeAdjustedTarget`](@ref). The target states what the statistic measures: one portfolio
direction, the volatilities alone, or the whole covariance structure.

The regime adjustment is the Volatility Regime Adjustment of factor risk of
[menchero2011](@cite). It multiplies the whole matrix by the square of one multiplier, so it does
not change a correlation. The log and the first-moment methods, and the Mahalanobis and the
portfolio targets, are the Short-Term Volatility Updating of [paleologo2025](@cite). The separate
correlation path is the exponential smoother of
[engle2002](@cite). The HAC adjustment is the estimator of [neweywest1987](@cite), applied to each
term of the recursion.

The estimator reads the masks of the data. A prior fitted with it keeps a young asset
investable, and [`scenario_fill`](@ref) puts a zero return in the rows where the asset had none.
Every consumer of a Prior Result reads its returns matrix, so a measure of the scenarios then
reads a zero return over those rows, and it gives the asset less risk than it has. The
covariance stays the estimate that this recursion made from the rows that it saw. The fill is
silent at or below the `fill_limit` field of the prior, a share of the observations of the
asset. Above it the fill warns, and under `strict` the prior refuses every fill. `fill_limit`
is `nothing` by default, and this family has no `CoveragePolicy` to give a limit, so the prior
names every fill.

A `regime_method` of `nothing` turns the adjustment off. Then no regime state advances, the
multiplier stays at one, and the estimator is the plain exponentially weighted recursion.

The statistic divides a realised square by an estimated variance, and the inverse of an estimate
is too large on average (Jensen's inequality). With `debias = ExactDebias()`, the default, the
statistic skips an estimate too young for a finite variance. It divides the other statistics by
the known size of the bias, as each target states. `debias = nothing` scores the raw
statistic.

With `centring = EstimatedCentring()`, the default, each deviation is taken from the normalised
location of the returns of its asset before it. Each product is divided by its exact factor,
[`centring_pair_factor`](@ref), plus [`centring_lag_factor`](@ref) under HAC. The covariance is
then unbiased from the second valid return of each asset, whatever the mean. The regime statistic
reads each deviation divided by the root of its own factor. This is exact on the diagonal, and
where the assets share one history. `centring = PreCentred()` takes the returns as deviations
from zero.

# Mathematical definition

Write ``\\lambda`` for `decay` and ``\\lambda_c`` for `cor_decay`. Where `cor_decay` is `nothing`,
or equal to `decay` (see [`has_separate_cor_decay`](@ref)), one recursion carries the whole
matrix:

```math
\\begin{align}
S_{ij,t} &= \\lambda S_{ij,t-1} + (1-\\lambda) u_{i,t} u_{j,t}\\,, \\\\
W_{ij,t} &= \\lambda W_{ij,t-1} + (1-\\lambda)\\,,
\\end{align}
```

on the pairs of which both assets are valid at ``t``. Every other entry holds.

Where:

  - ``S_{ij,t}``: Raw exponentially weighted covariance state at time ``t``, seeded at zero.
  - ``W_{ij,t}``: Weight that the pair holds in ``S``, seeded at zero. It is
    ``1 - \\lambda^{n_{ij}}``, with ``n_{ij}`` the count of the common valid observations of the
    pair.
  - ``u_{i,t} u_{j,t}``: The product of the deviations of observation ``t``, HAC-adjusted where
    `hac_lags` is not `nothing`, and divided by its exact factor. Under
    [`EstimatedCentring`](@ref) a pair steps only where both assets have a valid return before
    ``t``.

Where `cor_decay` is not `nothing` and differs from `decay`, the variance and the correlation run
at their own decays, and the report combines them again:

```math
\\begin{align}
v_{i,t} &= \\lambda v_{i,t-1} + (1-\\lambda) u_{i,t}^{2}\\,, \\\\
Q_{ij,t} &= \\lambda_c Q_{ij,t-1} + (1-\\lambda_c) \\frac{u_{i,t} u_{j,t}}{\\sqrt{v_{i,t} v_{j,t}}}\\,, \\\\
W_{ij,t} &= \\lambda_c W_{ij,t-1} + (1-\\lambda_c)\\,, \\\\
\\rho_{ij,t} &= \\frac{Q_{ij,t} / W_{ij,t}}{\\sqrt{(Q_{ii,t} / W_{ii,t})(Q_{jj,t} / W_{jj,t})}}\\,.
\\end{align}
```

Where:

  - ``v_{i,t}``: Raw exponentially weighted variance of asset ``i``.
  - ``Q_{ij,t}``: Raw exponentially weighted correlation state. Like ``S``, it steps only on
    the pairs of which both assets are valid, so a holiday of asset ``i`` holds every entry of
    ``i``. Where `hac_lags` is not `nothing` and `hac_vol_before` is `VolatilityBeforeUpdate()`, the product
    divides by ``\\sqrt{v_{i,t-1} v_{j,t-1}}``, the variances before the step, because the
    diagonal of a HAC product can be negative and a variance that holds it amplifies it. Under
    `cor_vol = BiasCorrectedVolatility()`, the default, each variance is first divided by its
    weight ``1 - \\lambda^{K_i}``, so the first products weigh no more than the later ones.
  - ``W_{ij,t}``: Weight that the pair holds in ``Q``, with the step of ``Q`` on a unit
    product: ``1 - \\lambda_c^{n_{ij}}``.
  - ``\\rho_{ij,t}``: Correlation, the weighted mean of the standardised product over the
    common observations of the pair, over the root of the two weighted means of the squares.

Each observation scores the assets of ``\\mathcal{A}_{t}`` against the covariance that stands
before it. The target gives one statistic ``d_{k,t}^{2}`` for each of its ``D_{t}`` directions,
the method transforms each one, and the regime state smooths their mean:

```math
\\begin{align}
g_{t} &= \\frac{1}{D_{t}} \\sum_{k=1}^{D_{t}} \\phi(d_{k,t}^{2})\\,, \\\\
s_{t} &= \\lambda_{r} s_{t-1} + (1 - \\lambda_{r})\\, g_{t}\\,, \\quad s_{t_{0}} = g_{t_{0}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:A_t_regime]) An asset is scored where its return is valid, where it is in the
    estimation mask, and where its count of observations is at least `min_obs`. Under
    [`ExactDebias`](@ref) and [`LawDebias`](@ref) an estimate too young for a finite variance of
    its statistic is not scored, as each target states.
  - ``d_{k,t}^{2}``, ``D_{t}``: The statistic of direction ``k``, and the count of the
    directions, which the [`RegimeAdjustedTarget`](@ref) states.
  - ``\\phi``: Transform of the [`RegimeAdjustedMethod`](@ref): ``d^{2} / n_{t}`` for
    [`RootMeanSquaredAdjusted`](@ref), ``\\sqrt{d^{2}} / c_{n}`` for
    [`FirstMomentRegimeAdjusted`](@ref), and ``\\ln \\max(d^{2}, \\varepsilon) - \\kappa_{n}``
    for [`LogRegimeAdjusted`](@ref). ``c_{n}`` and ``\\kappa_{n}`` are the expectations of the root
    and of the log of the statistic of the target under correct calibration, from
    [`regime_denom`](@ref) and [`regime_kappa`](@ref), and ``\\varepsilon`` is `min_val`.
  - $(math_dict[:g_t_regime]) An observation that the target does not score leaves the state as
    it is.
  - $(math_dict[:s_t_regime]) ``t_{0}`` is the first observation that the target scores.
  - $(math_dict[:lambda_r_regime])

A zero seed damps the state, so [`bias_corrected_covariance`](@ref) divides each pair by its
weight before it reports:

```math
\\begin{align}
\\hat{\\Sigma}_{ij} &= \\mathrm{mult}(s_T)^{2}\\, \\frac{S_{ij,T}}{W_{ij,T}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:Sigma_hat])
  - ``\\mathrm{mult}(s_T)^{2}\\, S_{ij,T} / W_{ij,T}``: The entry where `cor_decay` is
    `nothing`. On the separate path it is ``\\mathrm{mult}(s_T)^{2}\\, \\rho_{ij,T} \\sqrt{\\hat{v}_{i} \\hat{v}_{j}}``, with ``\\hat{v}_{i} = v_{i,T} / (1 - \\lambda^{K_i})`` and ``K_i`` the count of the terms of asset ``i``.
  - ``\\mathrm{mult}(s_T)``: Regime multiplier of the smoothed regime state ``s_T``, clamped to
    `regime_lohi_mult` where that field is not `nothing`. It is one while fewer than
    `regime_min_obs` observations have been scored, and where `regime_method` is `nothing`.
  - $(math_dict[:mult_regime])

Each entry reads its own common observations, so where the assets do not share one history, a
holiday or a late listing, the matrix need not be positive semidefinite. Where the smallest
eigenvalue of its correlation is below ``-n\\,\\varepsilon`` times its largest, the report clips
the negative eigenvalues to zero, restores the unit diagonal and keeps the variances. Where every
pair shares one history, the division is a congruence of a sum of outer products, so the matrix
is positive semidefinite and the repair changes nothing. On different histories a congruence
shrinks each correlation of the pair towards zero, so the report divides each pair by its own
weight instead.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RegimeAdjustedExpWeightedCovariance(;
        decay::Number                                         = exp2(-inv(40.0)),
        cor_decay::Option{<:Number}                           = nothing,
        min_obs::Option{<:Integer}                            = nothing,
        hac_lags::Option{<:Integer}                           = nothing,
        hac_floor::Option{<:AbstractHacFloor}                 = nothing,
        hac_vol_before::AbstractHacVolatilityTiming           = VolatilityBeforeUpdate(),
        cor_vol::Option{<:AbstractCorrelationVolatility}      = BiasCorrectedVolatility(),
        regime_method::Option{<:RegimeAdjustedMethod}         = FirstMomentRegimeAdjusted(),
        regime_decay::Number                                  = exp2(-2 / decay_half_life(decay)),
        regime_min_obs::Option{<:Integer}                     = nothing,
        regime_target::RegimeAdjustedTarget                   = PortfolioTarget(),
        regime_lohi_mult::Option{<:Tuple{Number, Number}}     = (0.7, 1.6),
        min_val::Number                                       = 1e-12,
        centring::AbstractCentring                            = EstimatedCentring(),
        debias::Option{<:AbstractRegimeDebias}                = ExactDebias(),
        cache::Option{<:AbstractPartialFitState}              = nothing,
        rounding::RoundingMode                                = RoundNearestTiesUp
    ) -> RegimeAdjustedExpWeightedCovariance

    RegimeAdjustedExpWeightedCovariance(decay, cor_decay, min_obs, hac_lags, hac_floor,
                                        hac_vol_before, cor_vol, regime_method, regime_decay,
                                        regime_min_obs, regime_target, regime_lohi_mult,
                                        min_val, centring, debias, cache,
                                        rounding::RoundingMode = RoundNearestTiesUp)

Keywords correspond to the struct's fields, except `rounding`, which is an argument and not a field. The positional constructor takes it last. `min_obs = nothing` and `regime_min_obs = nothing` take the default warm-ups, which the constructor rounds by `rounding`.

The default `min_obs` is the half-life of `decay`. Where `cor_decay` is not `nothing`, the default
`min_obs` is the half-life of the slower of the two decays. The default `regime_min_obs` is half of the half-life of `decay`. Each rounds to an integer by `rounding`, and is at least one. The default `RoundNearestTiesUp` rounds to the nearest integer, and an exact half rounds up. A stated `min_obs` or `regime_min_obs` does not read `rounding`.

## Validation

  - $(val_dict[:decay])
  - If `cor_decay` is not `nothing`, `0 < cor_decay < 1`.
  - $(val_dict[:min_obs])
  - $(val_dict[:hac_lags])
  - $(val_dict[:regime_decay])
  - $(val_dict[:regime_min_obs])
  - $(val_dict[:regime_lohi_mult])

# Examples

```jldoctest
julia> ce = RegimeAdjustedExpWeightedCovariance();

julia> ce.decay ≈ exp2(-inv(40.0))
true

julia> isnothing(ce.cor_decay)
true
```

# Related

  - [`RegimeAdjustedTarget`](@ref)
  - [`RegimeAdjustedMethod`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
  - [`RegimeAdjustedExpWeightedVariance`](@ref)
  - [`RegimeAdjustedCovarianceState`](@ref)
  - [`partial_fit!`](@ref)
  - [`scenario_fill`](@ref)
  - [`EmpiricalPrior`](@ref)

# References

  - $(ref_dict[:menchero2011]) Section 4.3, Equations 4.3 to 4.5.
  - $(ref_dict[:paleologo2025]) Section 6.3.3, Model 6.8 and Equations 6.9 to 6.11.
  - $(ref_dict[:neweywest1987]) Equation 5.
  - $(ref_dict[:engle2002]) Equation 17.
"""
@concrete struct RegimeAdjustedExpWeightedCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:decay])
    """
    decay
    """
    $(field_dict[:cor_decay])
    """
    cor_decay
    """
    $(field_dict[:min_obs])
    """
    min_obs
    """
    $(field_dict[:hac_lags])
    """
    hac_lags
    """
    $(field_dict[:hac_floor])
    """
    hac_floor
    """
    $(field_dict[:hac_vol_before])
    """
    hac_vol_before
    """
    $(field_dict[:cor_vol])
    """
    cor_vol
    """
    $(field_dict[:regime_method])
    """
    regime_method
    """
    $(field_dict[:regime_decay])
    """
    regime_decay
    """
    $(field_dict[:regime_min_obs])
    """
    regime_min_obs
    """
    $(field_dict[:regime_target])
    """
    regime_target
    """
    $(field_dict[:regime_lohi_mult])
    """
    regime_lohi_mult
    """
    $(field_dict[:min_val])
    """
    min_val
    """
    $(field_dict[:centring])
    """
    centring
    """
    $(field_dict[:ra_debias])
    """
    debias
    """
    Running state of an incremental fit, or `nothing` before the first call to [`partial_fit!`](@ref). It is the one Result this estimator holds, and its type bound is the enforcement of that exception. [`Statistics.cov(ce::RegimeAdjustedExpWeightedCovariance)`](@ref) reads it, and a fit over a matrix ignores it.
    """
    cache
    function RegimeAdjustedExpWeightedCovariance(decay::Number, cor_decay::Option{<:Number},
                                                 min_obs::Option{<:Integer},
                                                 hac_lags::Option{<:Integer},
                                                 hac_floor::Option{<:AbstractHacFloor},
                                                 hac_vol_before::AbstractHacVolatilityTiming,
                                                 cor_vol::Option{<:AbstractCorrelationVolatility},
                                                 regime_method::Option{<:RegimeAdjustedMethod},
                                                 regime_decay::Number,
                                                 regime_min_obs::Option{<:Integer},
                                                 regime_target::RegimeAdjustedTarget,
                                                 regime_lohi_mult::Option{<:Tuple{Number,
                                                                                  Number}},
                                                 min_val::Number,
                                                 centring::AbstractCentring,
                                                 debias::Option{<:AbstractRegimeDebias},
                                                 cache::Option{<:AbstractPartialFitState},
                                                 rounding::RoundingMode = RoundNearestTiesUp)
        assert_unit_interval(decay, :decay)
        if !isnothing(cor_decay)
            assert_unit_interval(cor_decay, :cor_decay)
        end
        assert_unit_interval(regime_decay, :regime_decay)
        assert_regime_debias(regime_method, debias, :RegimeAdjustedExpWeightedCovariance)
        if isnothing(min_obs)
            # The slower of the two decays sets the warm-up.
            min_obs = round(Int,
                            max(1, decay_half_life(decay),
                                if isnothing(cor_decay)
                                    1
                                else
                                    decay_half_life(cor_decay, :cor_decay)
                                end), rounding)
        end
        if isnothing(regime_min_obs)
            regime_min_obs = round(Int, max(1, decay_half_life(decay) / 2), rounding)
        end
        assert_nonempty_gt0_finite_val(min_obs, :min_obs)
        assert_nonempty_gt0_finite_val(regime_min_obs, :regime_min_obs)
        if !isnothing(regime_lohi_mult)
            @argcheck(zero(regime_lohi_mult[1]) < regime_lohi_mult[1] < regime_lohi_mult[2],
                      DomainError(regime_lohi_mult,
                                  "`RegimeAdjustedExpWeightedCovariance.regime_lohi_mult` is $regime_lohi_mult, and it clamps the regime multiplier to `(lo, hi)`, so the pair must satisfy `0 < lo < hi`. State such a pair, or `nothing` for no clamp."))
        end
        if !isnothing(hac_lags)
            assert_nonempty_gt0_finite_val(hac_lags, :hac_lags)
        end
        return new{typeof(decay), typeof(cor_decay), typeof(min_obs), typeof(hac_lags),
                   typeof(hac_floor), typeof(hac_vol_before), typeof(cor_vol),
                   typeof(regime_method), typeof(regime_decay), typeof(regime_min_obs),
                   typeof(regime_target), typeof(regime_lohi_mult), typeof(min_val),
                   typeof(centring), typeof(debias), typeof(cache)}(decay, cor_decay,
                                                                    min_obs, hac_lags,
                                                                    hac_floor,
                                                                    hac_vol_before, cor_vol,
                                                                    regime_method,
                                                                    regime_decay,
                                                                    regime_min_obs,
                                                                    regime_target,
                                                                    regime_lohi_mult,
                                                                    min_val, centring,
                                                                    debias, cache)
    end
end
# The pair bound reads `Tuple{Number, Number}` for the reason that the keyword constructor of
# `RegimeAdjustedExpWeightedVariance` states.
function RegimeAdjustedExpWeightedCovariance(; decay::Number = exp2(-inv(40.0)),
                                             cor_decay::Option{<:Number} = nothing,
                                             min_obs::Option{<:Integer} = nothing,
                                             hac_lags::Option{<:Integer} = nothing,
                                             hac_floor::Option{<:AbstractHacFloor} = nothing,
                                             hac_vol_before::AbstractHacVolatilityTiming = VolatilityBeforeUpdate(),
                                             cor_vol::Option{<:AbstractCorrelationVolatility} = BiasCorrectedVolatility(),
                                             regime_method::Option{<:RegimeAdjustedMethod} = FirstMomentRegimeAdjusted(),
                                             regime_decay::Number = exp2(-2 /
                                                                         decay_half_life(decay)),
                                             regime_min_obs::Option{<:Integer} = nothing,
                                             regime_target::RegimeAdjustedTarget = PortfolioTarget(),
                                             regime_lohi_mult::Option{<:Tuple{Number,
                                                                              Number}} = (0.7,
                                                                                          1.6),
                                             min_val::Number = 1e-12,
                                             centring::AbstractCentring = EstimatedCentring(),
                                             debias::Option{<:AbstractRegimeDebias} = ExactDebias(),
                                             cache::Option{<:AbstractPartialFitState} = nothing,
                                             rounding::RoundingMode = RoundNearestTiesUp)::RegimeAdjustedExpWeightedCovariance
    return RegimeAdjustedExpWeightedCovariance(decay, cor_decay, min_obs, hac_lags,
                                               hac_floor, hac_vol_before, cor_vol,
                                               regime_method, regime_decay, regime_min_obs,
                                               regime_target, regime_lohi_mult, min_val,
                                               centring, debias, cache, rounding)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the running state of an incremental fit of a [`RegimeAdjustedExpWeightedCovariance`](@ref).

[`partial_fit!`](@ref) builds it and keeps it in the `cache` field of the estimator, and
`cov(ce, state)` reads it. A caller can hold a state outside the estimator, but only the forward
pass of the estimator writes it. The pass changes the arrays in place. It builds a new state with
the two new scalar fields, `regime_state` and `n_regime_obs`, through the positional constructor.

The three fields of the separate correlation recursion, `variance`, `cor_state` and
`cor_weight`, are `nothing` where one decay carries the whole matrix. The field `weight` is
`nothing` on the separate path. On that path, `covariance` is not a running state:
[`update_var_cor!`](@ref) writes into it, at each observation, the correlation times the raw
volatilities of the built assets, and only the regime statistic reads it. The report makes the
covariance again from the variance and the correlation.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`RegimeAdjustedVarianceState`](@ref)
"""
@concrete struct RegimeAdjustedCovarianceState <: AbstractPartialFitState
    """
    $(field_dict[:ret_buffer])
    """
    ret_buffer
    """
    $(field_dict[:ra_covariance])
    """
    covariance
    """
    $(field_dict[:ra_weight])
    """
    weight
    """
    $(field_dict[:ra_variance])
    """
    variance
    """
    $(field_dict[:ra_cor_state])
    """
    cor_state
    """
    $(field_dict[:ra_cor_weight])
    """
    cor_weight
    """
    $(field_dict[:ra_XXt])
    """
    XXt
    """
    $(field_dict[:ra_Xi])
    """
    Xi
    """
    $(field_dict[:ra_X_old_i])
    """
    X_old_i
    """
    $(field_dict[:ra_location])
    """
    location
    """
    $(field_dict[:obs_count])
    """
    obs_count
    """
    $(field_dict[:ra_active])
    """
    active
    """
    $(field_dict[:regime_state])
    """
    regime_state
    """
    $(field_dict[:n_regime_obs])
    """
    n_regime_obs
    """
    $(field_dict[:ra_cov_bias])
    """
    bias
    """
    $(field_dict[:ew_overlap])
    """
    overlap
    """
    $(field_dict[:ra_lag_records])
    """
    lag_records
    """
    $(field_dict[:ew_rows])
    """
    rows
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the stationary expectation of the log regime statistic for a target that reads the
whole active block.

[`MahalanobisTarget`](@ref) and [`DiagonalTarget`](@ref) both sum `n` standardised squares, so
the statistic is a ``\\chi^2(n)`` variate under correct calibration and its log has expectation
``\\psi(x n) + \\ln y``. The scalar case of [`RegimeAdjustedExpWeightedVariance`](@ref) is this
expression at `n = 1`. The squares of the diagonal target are correlated, so its sum is not a
``\\chi^2(n)`` variate. So the target first divides the debiased statistic by
[`diagonal_law_factor`](@ref). Then this constant holds at the correlation of the assets and at
the noise of each estimate, to the second order in that noise.

# Arguments

  - `method::LogRegimeAdjusted`: Log regime adjustment method.
  - `::Union{MahalanobisTarget, DiagonalTarget}`: Regime-adjustment target.
  - `n::Integer`: Count of assets that contribute to the statistic.

# Returns

  - `kappa::Number`: `digamma(method.x * n) + log(method.y)`.

# Related

  - [`LogRegimeAdjusted`](@ref)
  - [`get_regime_state`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function regime_kappa(method::LogRegimeAdjusted, ::Union{MahalanobisTarget, DiagonalTarget},
                      n::Integer)
    return SpecialFunctions.digamma(method.x * n) + log(method.y)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the stationary expectation of the log regime statistic for the portfolio target.

[`PortfolioTarget`](@ref) reads one direction and multiplies by `n`, so its statistic is `n`
times a ``\\chi^2(1)`` variate and the log has expectation ``\\ln n + \\psi(x) + \\ln y``.

# Arguments

  - `method::LogRegimeAdjusted`: Log regime adjustment method.
  - `::PortfolioTarget`: Portfolio regime-adjustment target.
  - `n::Integer`: Count of assets that contribute to the statistic.

# Returns

  - `kappa::Number`: `log(n) + digamma(method.x) + log(method.y)`.

# Related

  - [`LogRegimeAdjusted`](@ref)
  - [`get_regime_state`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function regime_kappa(method::LogRegimeAdjusted, ::PortfolioTarget, n::Integer)
    return log(n) + SpecialFunctions.digamma(method.x) + log(method.y)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the first-moment normalisation of the regime statistic for the portfolio target.

The statistic is `n` times a squared standard normal, so the root has expectation
``\\sqrt{n}\\,x`` with ``x = \\sqrt{2/\\pi}``.

# Arguments

  - `method::FirstMomentRegimeAdjusted`: First-moment regime adjustment method.
  - `::PortfolioTarget`: Portfolio regime-adjustment target.
  - `n::Integer`: Count of assets that contribute to the statistic.

# Returns

  - `denom::Number`: `sqrt(n) * method.x`.

# Related

  - [`FirstMomentRegimeAdjusted`](@ref)
  - [`get_regime_state`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function regime_denom(method::FirstMomentRegimeAdjusted, ::PortfolioTarget, n::Integer)
    return sqrt(n) * method.x
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the first-moment normalisation of the regime statistic for a target that reads the
whole active block.

[`MahalanobisTarget`](@ref) and [`DiagonalTarget`](@ref) both sum `n` standardised squares. The
Mahalanobis statistic is a ``\\chi^2(n)`` variate, so the root has expectation
``\\sqrt{2}\\,\\Gamma((n+1)/2)/\\Gamma(n/2)``. The expression is evaluated through the log
gamma function, which stays finite for a wide universe. At `n = 1` it is ``\\sqrt{2/\\pi}``,
which is the constant the scalar case of [`RegimeAdjustedExpWeightedVariance`](@ref) carries.

The squares of the diagonal target are correlated, so its sum is a ``\\chi^2(n)`` variate only
at independent returns. There the constant is exact. The root of `n`, which is the root of the
mean of the statistic, is too large at every correlation. The raw statistic of
`debias = nothing` divides by this constant. The target first divides the debiased
statistic by [`diagonal_law_factor`](@ref). Then this constant holds at the correlation of the
assets and at the noise of each estimate, to the second order in that noise. That factor reads
the constant, so the debiased statistic does not depend on it.

# Arguments

  - `method::FirstMomentRegimeAdjusted`: First-moment regime adjustment method. The type of its
    field `x` is the type of the constant.
  - `::Union{MahalanobisTarget, DiagonalTarget}`: Regime-adjustment target.
  - `n::Integer`: Count of assets that contribute to the statistic.

# Returns

  - `denom::Number`: `sqrt(2) * exp(loggamma((n + 1) / 2) - loggamma(n / 2))`.

# Related

  - [`FirstMomentRegimeAdjusted`](@ref)
  - [`get_regime_state`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function regime_denom(method::FirstMomentRegimeAdjusted,
                      ::Union{MahalanobisTarget, DiagonalTarget}, n::Integer)
    o = one(method.x)
    return sqrt(2 * o) * exp(SpecialFunctions.loggamma((n + 1) * o / 2) -
                             SpecialFunctions.loggamma(n * o / 2))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Transforms the root-mean-squared regime statistics into the values the regime state smooths.

# Arguments

  - `::RootMeanSquaredAdjusted`: Root-mean-squared regime adjustment method (unused).
  - `::RegimeAdjustedTarget`: Regime-adjustment target (unused).
  - `stats::VecNum`: One statistic per calibration direction.
  - `n::Integer`: Count of assets that contribute to the statistic.
  - `::Any`: Ignored minimum value argument.

# Returns

  - `val::VecNum`: `stats ./ n`.

# Related

  - [`RootMeanSquaredAdjusted`](@ref)
  - [`regime_statistic`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function get_regime_state(::RootMeanSquaredAdjusted, ::RegimeAdjustedTarget, stats::VecNum,
                          n::Integer, ::Any)
    return stats ./ n
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Transforms the first-moment regime statistics into the values the regime state smooths.

# Arguments

  - `method::FirstMomentRegimeAdjusted`: First-moment regime adjustment method.
  - `target::RegimeAdjustedTarget`: Regime-adjustment target, which names the normalisation.
  - `stats::VecNum`: One statistic per calibration direction.
  - `n::Integer`: Count of assets that contribute to the statistic.
  - `::Any`: Ignored minimum value argument.

# Returns

  - `val::VecNum`: `sqrt.(max.(stats, 0)) ./ regime_denom(method, target, n)`.

# Related

  - [`FirstMomentRegimeAdjusted`](@ref)
  - [`regime_denom`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function get_regime_state(method::FirstMomentRegimeAdjusted, target::RegimeAdjustedTarget,
                          stats::VecNum, n::Integer, ::Any)
    return sqrt.(max.(stats, zero(eltype(stats)))) ./ regime_denom(method, target, n)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Transforms the log regime statistics into the values the regime state smooths.

# Arguments

  - `method::LogRegimeAdjusted`: Log regime adjustment method.
  - `target::RegimeAdjustedTarget`: Regime-adjustment target, which names the expectation.
  - `stats::VecNum`: One statistic per calibration direction.
  - `n::Integer`: Count of assets that contribute to the statistic.
  - `min_val::Number`: Floor applied before the logarithm.

# Returns

  - `val::VecNum`: `log.(max.(stats, min_val)) .- regime_kappa(method, target, n)`.

# Related

  - [`LogRegimeAdjusted`](@ref)
  - [`regime_kappa`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function get_regime_state(method::LogRegimeAdjusted, target::RegimeAdjustedTarget,
                          stats::VecNum, n::Integer, min_val::Number)
    return log.(max.(stats, min_val)) .- regime_kappa(method, target, n)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the squared Mahalanobis distance of one observation against the covariance block.

The target reads every eigen-direction of the block, so it calibrates the whole covariance
structure. It needs two active assets, which [`min_active_assets`](@ref) states.

# Arguments

  - `::MahalanobisTarget`: Mahalanobis regime-adjustment target.
  - `X::VecNum`: Centred returns of the assets that contribute to the statistic.
  - `C::MatNum`: Bias-corrected covariance block of those assets.
  - `::AbstractVector{<:Integer}`: Ignored index of those assets.
  - `min_val::Number`: Scale of the ridge that [`safe_regime_cholesky`](@ref) applies.

# Returns

  - `stats::Option{<:VecNum}`: One statistic, or `nothing` where the block does not factorise.

# Related

  - [`MahalanobisTarget`](@ref)
  - [`safe_regime_cholesky`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function regime_statistic(::MahalanobisTarget, X::VecNum, C::MatNum,
                          ::AbstractVector{<:Integer}, min_val::Number)
    chol = safe_regime_cholesky(C, min_val)
    if isnothing(chol)
        return nothing
    end
    y = chol.L \ X

    return [max(sum(abs2, y), zero(eltype(y)))]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the squared standardised Euclidean distance of one observation against the marginal
volatilities of the covariance block.

The target divides each return by its own volatility and sums the squares, so it calibrates the
diagonal risk scale and reads no correlation.

# Arguments

  - `::DiagonalTarget`: Diagonal regime-adjustment target.
  - `X::VecNum`: Centred returns of the assets that contribute to the statistic.
  - `C::MatNum`: Bias-corrected covariance block of those assets.
  - `::AbstractVector{<:Integer}`: Ignored index of those assets.
  - `min_val::Number`: Floor applied to each variance before its root is taken.

# Returns

  - `stats::VecNum`: One statistic.

# Related

  - [`DiagonalTarget`](@ref)
  - [`get_regime_state`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function regime_statistic(::DiagonalTarget, X::VecNum, C::MatNum,
                          ::AbstractVector{<:Integer}, min_val::Number)
    sigma = sqrt.(max.(LinearAlgebra.diag(C), min_val))

    return [sum(abs2, X ./ sigma)]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the squared standardised return of one observation along each portfolio direction.

Each direction of [`portfolio_directions`](@ref) gives its own statistic, and the caller averages
the transformed values.

# Algorithm

 1. Build the directions over the contributing assets with [`portfolio_directions`](@ref).
    Return `nothing` where no row keeps a positive weight.
 2. Return `nothing` where the variance of a direction is not above `min_val`. A HAC block in
    the warm-up need not be positive definite, and a floor at `min_val` scores the row at about
    ``r^{2} / 10^{-12}``.
 3. Return the count of contributing assets times the squared portfolio return, divided by the
    portfolio variance, for each row.

# Arguments

  - `target::PortfolioTarget`: Portfolio regime-adjustment target.
  - `X::VecNum`: Centred returns of the assets that contribute to the statistic.
  - `C::MatNum`: Bias-corrected covariance block of those assets.
  - `idx::AbstractVector{<:Integer}`: Index of those assets in the universe.
  - `min_val::Number`: Floor applied to each variance, and the smallest portfolio variance that
    the statistic reads.

# Returns

  - `stats::Option{<:VecNum}`: One statistic per direction, or `nothing` where no row keeps a
    positive weight or where the variance of a direction is not above `min_val`.

# Related

  - [`PortfolioTarget`](@ref)
  - [`portfolio_directions`](@ref)
  - [`get_regime_state`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function regime_statistic(target::PortfolioTarget, X::VecNum, C::MatNum,
                          idx::AbstractVector{<:Integer}, min_val::Number)
    W = portfolio_directions(target, C, idx, min_val)
    if isnothing(W)
        return nothing
    end
    r = W * X
    v = vec(sum((W * C) .* W; dims = 2))
    # A HAC block in the warm-up need not be positive definite, and a floor at `min_val` turns a
    # variance at or below zero into a statistic of 1e12. The row is refused, as the Mahalanobis
    # target refuses a block that does not factorise (#1730).
    if any(<=(min_val), v)
        return nothing
    end

    return length(X) * r .^ 2 ./ v
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the correlation of the separate path on a block of assets, each pair normalised by the
weight it holds.

The correlation state ``Q`` and the weight state ``W`` step only on the pairs of which both
assets are valid, ``W`` on a unit product, so ``Q_{ij} / W_{ij}`` is the weighted mean of the
standardised product over the common observations of the pair. The correlation divides it by the
root of the two weighted means of the squares, each over the observations of its own asset. An
asset that lists late, or that has a holiday, holds fewer observations than an asset that did
not, so its pairs hold less weight than the product of the two diagonal weights. A normalisation of
``Q`` alone divides by that product, and it shrinks the correlation towards zero. Where every
pair shares one history, ``W`` is one scalar on every entry, and the two normalisations agree.

The update keeps ``Q`` and ``W`` exactly symmetric, see [`update_var_cor!`](@ref). Each entry
multiplies ``Q_{ij} / W_{ij}`` by the product of the two inverse roots, so the block is exactly
symmetric, and the function does not symmetrise it.

A matrix of pairs, each normalised by its own weight, need not be positive semidefinite. The
function makes no repair: [`regime_adjusted_covariance`](@ref) restores the report with
[`restore_psd!`](@ref), and the regime statistic reads the block as it is.

An asset whose diagonal mean is not above `min_val` has no scale to normalise by, so its
correlation with every other asset is zero. A floor at `min_val` in place of the zero divides an
off-diagonal mean by a root near zero. Under HAC, or on pairs with uneven histories, that mean
need not be near zero, and the clamp then reports a correlation of one.

# Arguments

  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache.
  - `idx::AbstractVector{<:Integer}`: Index of the assets of the block.
  - `min_val::Number`: The diagonal mean at or below which an asset has a zero correlation.

# Returns

  - `rho::MatNum`: The correlation block, with a unit diagonal.

# Related

  - [`RegimeAdjustedCovarianceState`](@ref)
  - [`pair_weighted_block`](@ref)
  - [`restore_psd!`](@ref)
  - [`update_var_cor!`](@ref)
  - [`bias_corrected_covariance`](@ref)
"""
function pair_weighted_correlation(cache::RegimeAdjustedCovarianceState,
                                   idx::AbstractVector{<:Integer}, min_val::Number)
    C = pair_weighted_block(cache.cor_state, cache.cor_weight, idx)
    T = eltype(C)
    d = LinearAlgebra.diag(C)
    inv_d = ifelse.(d .> min_val, inv.(sqrt.(abs.(d))), zero(T))
    rho = clamp.(C .* (inv_d .* transpose(inv_d)), -one(T), one(T))
    rho[LinearAlgebra.diagind(rho)] .= one(T)
    return rho
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Advances the separate variance and correlation recursions, and writes from them the block that
the regime statistic reads.

This is the path that `cor_decay` opens. The variance runs at `decay` and the correlation state
at `cor_decay`. So a volatility that reverts quickly to its mean can sit beside a correlation
that needs more data. The function combines the two into `cache.covariance`, which only the
regime statistic reads.

# Algorithm

 1. Advance the variance with the diagonal of the outer product. Each term is floored at zero
    only under `hac_floor = PerTermHacFloor()`.
 2. Standardise the outer product by the running volatilities, after the step of 1. Where
    `hac_lags` is not `nothing` and `hac_vol_before` is `VolatilityBeforeUpdate()`, use the
    volatilities before the step. The diagonal of a HAC row can be negative, and a volatility
    that holds the row makes a negative row larger, which moves the diagonal of the correlation
    state down. Under `cor_vol = BiasCorrectedVolatility()`, first divide the variance by its
    weight ``1 - \\lambda^{K}`` with [`correlation_variance`](@ref). An asset whose variance is
    not above `min_val` contributes zero. So under the rule before the step, an asset
    contributes nothing on its first row.
 3. On the pairs of which both assets are valid, advance the correlation state by the step
    ``Q_{ij} \\leftarrow \\lambda_c Q_{ij} + (1 - \\lambda_c) \\Delta_{ij}``, where ``\\Delta`` is
    the standardised outer product, and the weight state by the same step with ``\\Delta_{ij}``
    one. Every other entry holds, so a holiday holds every entry of its asset.
 4. Find the built assets: the active assets with a positive variance whose diagonal of the
    correlation state is above `min_val`. Set to zero the row and the column of `cache.covariance`
    of every other active asset with a positive variance, so that
    [`regime_block_built`](@ref) marks it as not built.
 5. Normalise each pair of the built block by its weight with [`pair_weighted_correlation`](@ref),
    and multiply the correlation by the running volatilities into `cache.covariance`. The
    product of the two volatilities of a pair comes first, and the correlation scales it.
    Then the entries ``(i, j)`` and ``(j, i)`` are one number, and the state stays exactly
    symmetric.

# Arguments

  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache (mutated).
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `valid::AbstractVector{<:Bool}`: Assets with a finite return that are active.
  - `pair_valid::AbstractMatrix{<:Bool}`: Pairs whose two assets are both valid.

# Returns

  - `nothing`: The cache is mutated in place.

# Related

  - [`RegimeAdjustedCovarianceState`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`has_separate_cor_decay`](@ref)
"""
function update_var_cor!(cache::RegimeAdjustedCovarianceState,
                         ce::RegimeAdjustedExpWeightedCovariance,
                         valid::AbstractVector{<:Bool}, pair_valid::AbstractMatrix{<:Bool})
    T = eltype(cache.variance)
    hac_var = hac_floor!(ce.hac_floor, LinearAlgebra.diag(cache.XXt), valid)
    # Under HAC a row divides by the variance before the step, a copy; else `v` aliases the state
    # and reads it after the step (ADR 0190).
    before = volatility_before_update(ce.hac_vol_before) && !isnothing(ce.hac_lags)
    v = before ? copy(cache.variance) : cache.variance
    cache.variance[valid] .= ce.decay * view(cache.variance, valid) +
                             (one(ce.decay) - ce.decay) * view(hac_var, valid)
    # The count of the steps that `v` holds: the count is advanced after this row (#1729).
    K = centring_terms.(Ref(ce.centring), cache.obs_count) .+ (before ? 0 : 1)
    v = correlation_variance(ce.cor_vol, v, ce.decay, K)
    positive = valid .& (v .> ce.min_val)
    inv_sigma = ifelse.(positive, inv.(sqrt.(ifelse.(positive, v, one(T)))), zero(T))
    outer_std = cache.XXt .* (inv_sigma .* transpose(inv_sigma))
    # Each pair ages on its common observations, and a holiday holds it (ADR 0181).
    step = one(ce.cor_decay) - ce.cor_decay
    cache.cor_state .= ifelse.(pair_valid,
                               ce.cor_decay .* cache.cor_state .+ step .* outer_std,
                               cache.cor_state)
    cache.cor_weight .= ifelse.(pair_valid, ce.cor_decay .* cache.cor_weight .+ step,
                                cache.cor_weight)

    # An asset whose correlation state has no diagonal above `min_val` is not built. Its row is
    # zeroed, so `regime_block_built` reads it so, and the other assets take this row (#631).
    active = cache.active .& (cache.variance .> zero(T))
    unbuilt = active .& (LinearAlgebra.diag(cache.cor_state) .<= ce.min_val)
    cache.covariance[unbuilt, :] .= zero(T)
    cache.covariance[:, unbuilt] .= zero(T)
    idx = findall(active .& .!unbuilt)
    if isempty(idx)
        return nothing
    end
    # The regime statistic reads this block at every observation, and its Cholesky factor
    # refuses a block that is not positive definite, so the block takes no repair.
    rho = pair_weighted_correlation(cache, idx, ce.min_val)
    sigma = sqrt.(view(cache.variance, idx))
    cache.covariance[idx, idx] = rho .* (sigma .* transpose(sigma))

    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Removes the damping a zero seed leaves in the running state, and returns the covariance that
[`regime_adjusted_covariance`](@ref) reports.

The recursion starts at zero, so it damps each pair by the weight ``W_{ij}`` that the pair holds.
A holiday or a late listing leaves a pair less weight than a congruence assumes. The division by
the weight of each pair is then exact, where a congruence shrinks the correlation. The division
can break positive semidefiniteness. [`regime_adjusted_covariance`](@ref) restores it on the
block of the ready assets, so an asset in its warm-up moves nothing.

# Algorithm

 1. Where one decay runs, divide each entry of the covariance state of the active assets by its
    weight with [`pair_weighted_block`](@ref), and return it with `NaN` on every other entry.
 2. Else, on the active assets with at least one term, divide each variance by
    ``1 - \\lambda^{K_{i}}``, with ``K_{i}`` the count of its terms. Divide each pair of the
    correlation state by its weight, and normalise it to a unit diagonal, with
    [`pair_weighted_correlation`](@ref).
 3. Return ``\\rho_{ij} \\sqrt{\\hat{v}_{i} \\hat{v}_{j}}`` on those assets, with `NaN` on every
    other entry. An asset whose ``\\hat{v}_{i}`` is not above `min_val` takes a zero on each
    off-diagonal entry of its row and column, and ``\\hat{v}_{i}`` on its diagonal.

# Arguments

  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.

# Returns

  - `sigma::MatNum`: The bias-corrected covariance matrix. An inactive asset is `NaN` in its own
    row and column.

# Related

  - [`RegimeAdjustedCovarianceState`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`regime_adjusted_covariance`](@ref)
"""
function bias_corrected_covariance(cache::RegimeAdjustedCovarianceState,
                                   ce::RegimeAdjustedExpWeightedCovariance)
    T = eltype(cache.covariance)
    N = length(cache.obs_count)
    K = centring_terms.(Ref(ce.centring), cache.obs_count)
    counted = K .> zero(eltype(K))
    if !has_separate_cor_decay(ce)
        sigma = fill(T(NaN), N, N)
        act = findall(cache.active)
        if !isempty(act)
            sigma[act, act] = pair_weighted_block(cache.covariance, cache.weight, act)
        end
        return sigma
    end

    sigma = fill(T(NaN), N, N)
    active = cache.active .& counted
    if !any(active)
        return sigma
    end
    idx = findall(active)
    # The report divides by no volatility, so a variance of zero stays zero; only round-off
    # below zero is removed. An asset whose variance is not above `min_val` has no correlation
    # to report, so its off-diagonals are zero and its diagonal is its variance.
    var_bc = max.(view(cache.variance, idx) .*
                  inv.(max.(one(ce.decay) .- ce.decay .^ view(K, idx), eps(ce.decay))),
                  zero(T))
    vol = sqrt.(var_bc) .* (var_bc .> ce.min_val)
    rho = pair_weighted_correlation(cache, idx, ce.min_val)
    sigma[idx, idx] = rho .* (vol .* transpose(vol))
    sigma[CartesianIndex.(idx, idx)] .= var_bc

    return sigma
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Advances the smoothed regime state with one observation, one step ahead of the covariance
update.

The statistic scores the observation against the state that stands before it, so it compares
the realised risk with the predicted risk, and not with itself. An estimate that is too young
gives a statistic of large noise, so only an asset that is ready contributes. On the separate
path an asset contributes only when [`regime_block_built`](@ref) holds, so no row is scored
against a block at its zero seed. An asset whose raw variance before the row is below `min_val`
does not contribute either, as in [`RegimeAdjustedExpWeightedVariance`](@ref). Its scale is near
zero. `DiagonalTarget` floors that variance at `min_val` and counts the asset in ``n``, which
moves the statistic. `PortfolioTarget` puts almost all of the weight of its inverse-volatility
direction on the asset, so the variance of the direction falls to about ``n`` times `min_val`,
and the target refuses the row where it is not above `min_val`. `MahalanobisTarget` reads a
singular block. A `regime_method` of `nothing` advances nothing.

# Algorithm

 1. Find the scored assets: the assets with a deviation that are active, that are ready under
    `min_obs`, that [`regime_bias_open`](@ref) accepts at their count of terms, that are built,
    whose raw variance is not below `min_val`, and that are in `estimation_mask` where it is not
    `nothing`. The raw variance is the variance state on the separate path, and the diagonal of
    the covariance state on the path with one decay.
 2. Return the cache unchanged where the count ``n`` of the scored assets is below
    [`min_active_assets`](@ref) of the target.
 3. Compute the statistics ``d_{k}^{2}`` of the target with [`regime_target_statistic`](@ref).
    Return the cache unchanged where the result is `nothing`.
 4. Transform each statistic with [`get_regime_state`](@ref), and take the mean ``g_{t}``.
 5. Blend the state, ``s_{t} = \\lambda_{r} s_{t-1} + (1 - \\lambda_{r}) g_{t}``, or
    ``s_{t} = g_{t}`` at the first scored observation, and return a new state with the count of
    the scored observations plus one.

# Arguments

  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `X::VecNum`: Current centred returns vector, zeroed where the asset is not valid.
  - `valid::AbstractVector{<:Bool}`: Assets with a finite return that are active.
  - `estimation_mask::Option{<:AbstractVector{<:Bool}}`: Optional mask restricting which assets
    contribute to the statistic.

# Returns

  - `cache::RegimeAdjustedCovarianceState`: The cache to read on and to pass to the next
    observation. `regime_state` and `n_regime_obs` are immutable fields that a new state holds,
    so the caller must rebind the cache to this return value.

# Related

  - [`RegimeAdjustedCovarianceState`](@ref)
  - [`regime_target_statistic`](@ref)
  - [`regime_statistic`](@ref)
  - [`get_regime_state`](@ref)
"""
function update_regime!(cache::RegimeAdjustedCovarianceState,
                        ce::RegimeAdjustedExpWeightedCovariance, X::VecNum,
                        valid::AbstractVector{<:Bool},
                        estimation_mask::Option{<:AbstractVector{<:Bool}})
    # The raw state before this row, as in `RegimeAdjustedExpWeightedVariance`: an asset with
    # no variance has no scale to score against.
    dg = LinearAlgebra.diagind(cache.covariance)
    raw_var = has_separate_cor_decay(ce) ? cache.variance : view(cache.covariance, dg)
    regime_mask = valid .& cache.active .&
                  centring_ready.(Ref(ce.centring), cache.obs_count, ce.min_obs) .&
                  regime_bias_open.(Ref(ce.debias), 1, ce.decay,
                                    centring_terms.(Ref(ce.centring), cache.obs_count),
                                    ce.hac_lags) .& regime_block_built(cache, ce) .&
                  (raw_var .>= ce.min_val)
    if !isnothing(estimation_mask)
        regime_mask .&= estimation_mask
    end
    n = count(regime_mask)
    if n < min_active_assets(ce.regime_target)
        return cache
    end
    idx = findall(regime_mask)
    stats = regime_target_statistic(ce.regime_target, cache, ce, X, idx)
    if isnothing(stats)
        return cache
    end
    transformed = Statistics.mean(get_regime_state(ce.regime_method, ce.regime_target,
                                                   stats, n, ce.min_val))
    c = cache
    rs = blend_regime_state(c.regime_state, transformed, ce.regime_decay)
    return RegimeAdjustedCovarianceState(c.ret_buffer, c.covariance, c.weight, c.variance,
                                         c.cor_state, c.cor_weight, c.XXt, c.Xi, c.X_old_i,
                                         c.location, c.obs_count, c.active, rs,
                                         c.n_regime_obs + 1, c.bias, c.overlap,
                                         c.lag_records, c.rows)
end
function update_regime!(cache::RegimeAdjustedCovarianceState,
                        ::RegimeAdjustedExpWeightedCovariance{<:Any, <:Any, <:Any, <:Any,
                                                              <:Any, <:Any, <:Any, Nothing},
                        ::VecNum, ::AbstractVector{<:Bool},
                        ::Option{<:AbstractVector{<:Bool}})
    return cache
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Processes one observation, a row or a column, and advances the online covariance state.

The regime state takes its step before the covariance, so the statistic of the observation reads
the covariance that stands before it. A holiday holds every entry of its asset, as in
[`ExpWeightedCovariance`](@ref). An asset that leaves the universe at this observation loses its
state, so a later listing starts from zero.

# Algorithm

 1. Add one to `cache.rows`, because every row counts. Find the valid assets: a finite return, and active where `active_mask` is not `nothing`.
    Find the assets with a deviation: under [`EstimatedCentring`](@ref), a valid asset with a
    valid return before; under [`PreCentred`](@ref), every valid asset.
 2. Advance the location, and store the deviations ``u_{t}`` in `cache.Xi`, with zero for an asset
    with no deviation.
 3. Divide each deviation by the root of its centring factor, and advance the regime state with
    [`update_regime!`](@ref).
 4. Make the outer product ``\\Delta`` of the deviations with [`hac_outer_product!`](@ref), with
    the HAC terms where `hac_lags` is not `nothing`, each product divided by its exact factor.
 5. On the separate path, advance the variance and the correlation with [`update_var_cor!`](@ref).
    Else, on the pairs of which both assets have a deviation, take the step
    ``S_{ij} \\leftarrow \\lambda S_{ij} + (1 - \\lambda) \\Delta_{ij}`` on the covariance state
    and the same step with ``\\Delta_{ij} = 1`` on the weight state. Every other entry holds.
 6. Where `hac_lags` is not `nothing`, push the deviations into the return buffer, with `NaN`
    for an asset with no deviation, and push the record of the lag.
 7. Advance the overlap of the locations, add one to the count of each valid asset, and apply
    the active mask with [`apply_active_mask!`](@ref).

# Arguments

  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache (mutated).
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `X::VecNum`: Returns vector for the current observation.
  - `estimation_mask::Option{<:AbstractVector{<:Bool}}`: Optional mask restricting which assets
    contribute to the regime state update.
  - `active_mask::Option{<:AbstractVector{<:Bool}}`: Optional mask of currently active assets.

# Returns

  - `cache::RegimeAdjustedCovarianceState`: The cache to read and to pass to the next
    observation. The function changes the arrays in place. The caller must bind the cache to
    this return value, because `regime_state` and `n_regime_obs` are immutable fields.

# Related

  - [`RegimeAdjustedCovarianceState`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`update_regime!`](@ref)
"""
function process_observation!(cache::RegimeAdjustedCovarianceState,
                              ce::RegimeAdjustedExpWeightedCovariance, X::VecNum,
                              estimation_mask::Option{<:AbstractVector{<:Bool}},
                              active_mask::Option{<:AbstractVector{<:Bool}})
    # Every row counts, the rows with no valid asset too, as `size(X, 1)` counts them.
    cache.rows[] += 1
    T = eltype(cache.covariance)
    finite_mask = isfinite.(X)
    valid = isnothing(active_mask) ? finite_mask : (finite_mask .& active_mask)
    dvalid = centring_deviation_mask(ce.centring, valid, cache.obs_count)
    f = ifelse.(dvalid, centring_factor.(Ref(ce.centring), ce.decay, cache.obs_count),
                one(ce.decay))
    dev, _ = centring_location!(ce.centring, cache.location, cache.obs_count,
                                ifelse.(valid, X, zero(T)), valid, ce.decay)
    cache.Xi .= ifelse.(dvalid, dev, zero(T))

    # The statistic reads each deviation over the root of its own factor.
    Xs = similar(cache.Xi)
    Xs .= cache.Xi ./ sqrt.(f)
    cache = update_regime!(cache, ce, Xs, dvalid, estimation_mask)

    hac_outer_product!(cache, ce, cache.Xi, dvalid)
    pair_valid = dvalid .& transpose(dvalid)
    if has_separate_cor_decay(ce)
        update_var_cor!(cache, ce, dvalid, pair_valid)
    else
        # Each pair ages on its common observations, and a holiday holds it (ADR 0181).
        step = one(ce.decay) - ce.decay
        cache.covariance .= ifelse.(pair_valid,
                                    ce.decay .* cache.covariance .+ step .* cache.XXt,
                                    cache.covariance)
        cache.weight .= ifelse.(pair_valid, ce.decay .* cache.weight .+ step, cache.weight)
    end

    if !isnothing(cache.ret_buffer)
        X_new = copy(cache.Xi)
        X_new[.!dvalid] .= T(NaN)
        push!(cache.ret_buffer, X_new)
        centring_lag_push!(cache.lag_records, cache.obs_count, valid, cache.overlap)
    end
    centring_overlap!(cache.overlap, valid, ce.decay)
    cache.obs_count[valid] .+= 1

    return apply_active_mask!(cache, ce, active_mask)
end
"""
    apply_active_mask!(cache, ce, active_mask::Nothing)
    apply_active_mask!(cache, ce, active_mask::AbstractVector{<:Bool})

Applies the active mask of one observation to the online state of a [`RegimeAdjustedExpWeightedCovariance`](@ref), as the last step of [`process_observation!`](@ref).

The type of `active_mask` selects the method. Without a mask every asset is active. With a mask, an asset that leaves the universe at this observation loses its state, so it starts again from zero when it comes back.

# Algorithm

 1. `active_mask` is `nothing`: mark every asset active, and return `cache`.
 2. Otherwise find the assets that were active and are now inactive. For each one, set its rows and columns of the covariance to zero, and of the weights and the correlation state when the state holds them. Set its count to zero and its location to `NaN`, and reset its overlap, its return buffer and its lag records.
 3. Store `active_mask` as the active assets, and return `cache`.

# Arguments

  - `cache`: The online covariance state.
  - `ce`: The covariance estimator.
  - `active_mask`: The assets in the universe at this observation, or `nothing`.

# Returns

  - `cache::RegimeAdjustedCovarianceState`: The updated state.

# Related

  - [`process_observation!`](@ref)
  - [`RegimeAdjustedCovarianceState`](@ref)
"""
apply_active_mask!(cache, ::Any, ::Nothing) = (cache.active .= true; cache)
function apply_active_mask!(cache, ce, active_mask::AbstractVector{<:Bool})
    T = eltype(cache.covariance)
    newly_inactive = cache.active .& .!active_mask
    if any(newly_inactive)
        cache.covariance[newly_inactive, :] .= zero(T)
        cache.covariance[:, newly_inactive] .= zero(T)
        cache.obs_count[newly_inactive] .= 0
        if !isnothing(cache.weight)
            cache.weight[newly_inactive, :] .= zero(T)
            cache.weight[:, newly_inactive] .= zero(T)
        end
        if has_separate_cor_decay(ce)
            cache.variance[newly_inactive] .= zero(T)
            cache.cor_state[newly_inactive, :] .= zero(T)
            cache.cor_state[:, newly_inactive] .= zero(T)
            cache.cor_weight[newly_inactive, :] .= zero(T)
            cache.cor_weight[:, newly_inactive] .= zero(T)
        end
        cache.location[newly_inactive] .= T(NaN)
        centring_reset!(cache.overlap, newly_inactive)
        hac_buffer_reset!(cache.ret_buffer, newly_inactive)
        centring_lag_reset!(cache.lag_records, newly_inactive)
    end
    cache.active .= active_mask

    return cache
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Accepts every regime-adjustment target that names no weights.

# Arguments

  - `::RegimeAdjustedTarget`: Regime-adjustment target (unused).
  - `::Integer`: Ignored count of assets.

# Returns

  - `nothing`.

# Related

  - [`RegimeAdjustedTarget`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function assert_regime_target(::RegimeAdjustedTarget, ::Integer)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks the portfolio weights of the regime-adjustment target against the universe of the fit.

The target holds the weights, and the fit holds the universe, so the two meet here and nowhere
earlier. Weights of `nothing` name the inverse-volatility direction, which needs no check.

# Arguments

  - `target::PortfolioTarget`: Portfolio regime-adjustment target.
  - `N::Integer`: Count of assets in the fit.

# Validation

  - `target.w` names `N` assets.
  - Every weight is non-negative, and every row sums to a positive number.

# Returns

  - `nothing`.

# Related

  - [`PortfolioTarget`](@ref)
  - [`regime_statistic`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function assert_regime_target(target::PortfolioTarget, N::Integer)
    w = target.w
    if isnothing(w)
        return nothing
    end
    W = isa(w, AbstractMatrix) ? w : permutedims(w)
    @argcheck(size(W, 2) == N,
              DimensionMismatch("`regime_target.w` names $(size(W, 2)) assets, and `X` holds $N"))
    assert_nonneg(W, "regime_target.w")
    assert_gt0(vec(sum(W; dims = 2)), "sum(regime_target.w; dims = 2)")

    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Runs one forward pass of the online covariance update over the observations of `X`, and calls
`f` after each observation.

The pass owns the argument validation, the orientation and the cache, so every verb that reads
it states the recursion once.

# Algorithm

 1. Check `dims`, the sizes of the two masks, and the weights of `ce.regime_target` against the
    count ``N`` of the assets.
 2. Where `state` is `nothing`, make a cold state in the floating point type of `X`: every
    state at zero, the location at `NaN`, every asset active, and no regime state. The separate
    path takes a variance and a correlation state, and the path with one decay a weight state.
    Else check that `state` holds ``N`` assets, and continue it.
 3. For each observation, advance the state with [`process_observation!`](@ref), with the rows of
    the two masks, and call `f(i, state)`.
 4. Return the last state.

# Arguments

  - `f`: Called as `f(i, cache)` after observation `i`. A caller that wants the final cache
    alone passes `Returns(nothing)`, as `cov` and `partial_fit!` do.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `X::MatNum`: Observation matrix.
  - `dims::Int`: Dimension along which the observations lie.
  - `estimation_mask::Option{<:AbstractMatrix{<:Bool}}`: Optional mask restricting which assets
    contribute to the regime state update.
  - `active_mask::Option{<:AbstractMatrix{<:Bool}}`: Optional mask of active assets.
  - `state::Option{<:RegimeAdjustedCovarianceState}`: Optional state to continue. A `nothing`
    starts a cold cache, which is what a fit over a whole sample needs. [`partial_fit!`](@ref)
    passes the estimator's own state.

# Validation

  - $(val_dict[:dims])
  - If `estimation_mask` is not `nothing`, `size(X) == size(estimation_mask)`.
  - If `active_mask` is not `nothing`, `size(X) == size(active_mask)`.
  - The portfolio weights of `ce.regime_target`, where it names any.
  - If `state` is not `nothing`, it holds as many assets as `X`.

# Returns

  - `cache::RegimeAdjustedCovarianceState`: The cache after the last observation.

# Related

  - [`RegimeAdjustedCovarianceState`](@ref)
  - [`process_observation!`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function regime_adjusted_covariance_pass!(f, ce::RegimeAdjustedExpWeightedCovariance,
                                          X::MatNum, dims::Int,
                                          estimation_mask::Option{<:AbstractMatrix{<:Bool}},
                                          active_mask::Option{<:AbstractMatrix{<:Bool}},
                                          state::Option{<:RegimeAdjustedCovarianceState} = nothing)
    assert_dims(dims)
    est_flag = !isnothing(estimation_mask)
    act_flag = !isnothing(active_mask)
    itr, v = ifelse(isone(dims), (eachrow, (x, y) -> view(x, y, :)),
                    (eachcol, (x, y) -> view(x, :, y)))
    if est_flag
        @argcheck(size(X) == size(estimation_mask),
                  DimensionMismatch("size(X) ($(size(X))) must match size(estimation_mask) ($(size(estimation_mask)))"))
    end
    if act_flag
        @argcheck(size(X) == size(active_mask),
                  DimensionMismatch("size(X) ($(size(X))) must match size(active_mask) ($(size(active_mask)))"))
    end
    N = size(X, setdiff((1, 2), (dims,))[1])
    assert_regime_target(ce.regime_target, N)

    # The state takes the type of the panel: a `Float32` panel keeps a `Float32` state.
    Tf = eltype(X)
    # The location starts as `NaN`, which marks an asset with no valid observation.
    location = fill(convert(Tf, NaN), N)
    cache = if isnothing(state)
        separate = has_separate_cor_decay(ce)
        overlap = centring_overlap(ce.centring, Tf, N)
        RegimeAdjustedCovarianceState(if isnothing(ce.hac_lags)
                                          nothing
                                      else
                                          DataStructures.CircularBuffer{Vector{Tf}}(ce.hac_lags)
                                      end, zeros(Tf, N, N),
                                      separate ? nothing : zeros(Tf, N, N),
                                      separate ? zeros(Tf, N) : nothing,
                                      separate ? zeros(Tf, N, N) : nothing,
                                      separate ? zeros(Tf, N, N) : nothing, zeros(Tf, N, N),
                                      zeros(Tf, N), zeros(Tf, N), location, zeros(Int, N),
                                      trues(N), nothing, 0, regime_bias_state(ce, Tf),
                                      overlap,
                                      centring_lag_records(ce.centring, ce.hac_lags,
                                                           overlap), Ref(0))
    else
        @argcheck(size(state.covariance, 1) == N,
                  DimensionMismatch("the state holds $(size(state.covariance, 1)) assets, and `X` holds $N"))
        state
    end
    for (i, Xi) in enumerate(itr(X))
        emi = est_flag ? v(estimation_mask, i) : nothing
        ami = act_flag ? v(active_mask, i) : nothing
        cache = process_observation!(cache, ce, Xi, emi, ami)
        f(i, cache)
    end

    return cache
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the regime-adjusted covariance out of a cache, as it stands.

The function reads the cache and never writes it, so the same cache answers this call after
every observation of a forward pass.

Where `ce.regime_method` is `nothing`, [`process_observation!`](@ref) advances no regime state.
Then `cache.n_regime_obs` stays at zero, which is below every valid `regime_min_obs`, so the
multiplier is one and the covariance is the plain recursion.

The clamp bounds an estimate. The multiplier of one before `regime_min_obs` is no estimate, so it
holds even where `lo > 1` or `hi < 1`.

# Algorithm

 1. Remove the damping of the zero seed with [`bias_corrected_covariance`](@ref).
 2. Set to `NaN` the row and the column of every asset that is not ready under `min_obs`.
 3. Where `repair` is `true`, restore a positive semidefinite block of the assets with a
    finite variance with [`restore_psd!`](@ref), which keeps the diagonal. The update keeps the
    state exactly symmetric, so the block is exactly symmetric and the read does not symmetrise
    it.
 4. Find the multiplier: one while `cache.n_regime_obs < ce.regime_min_obs`, else
    [`regime_multiplier`](@ref) of the regime state, clamped to `ce.regime_lohi_mult` where it is
    not `nothing`.
 5. Return the matrix times the square of the multiplier.

# Arguments

  - `cache::RegimeAdjustedCovarianceState`: Online covariance computation cache.
  - `ce::RegimeAdjustedExpWeightedCovariance`: Covariance estimator configuration.
  - `repair::Bool`: Whether to restore a positive semidefinite matrix. A caller that reads the
    diagonal alone passes `false`.

# Returns

  - `sigma::MatNum`: Regime-adjusted covariance matrix. An asset with fewer than `ce.min_obs`
    observations, or one that is not active, is `NaN` in its own row and column.

# Related

  - [`RegimeAdjustedCovarianceState`](@ref)
  - [`bias_corrected_covariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function regime_adjusted_covariance(cache::RegimeAdjustedCovarianceState,
                                    ce::RegimeAdjustedExpWeightedCovariance;
                                    repair::Bool = true)
    T = eltype(cache.covariance)
    sigma = bias_corrected_covariance(cache, ce)
    not_ready = .!centring_ready.(Ref(ce.centring), cache.obs_count, ce.min_obs)
    if any(not_ready)
        sigma[not_ready, :] .= T(NaN)
        sigma[:, not_ready] .= T(NaN)
    end
    # The repair reads the ready block alone, so an asset in its warm-up moves nothing.
    ready = isfinite.(LinearAlgebra.diag(sigma))
    if repair && any(ready)
        idx = findall(ready)
        block = sigma[idx, idx]
        restore_psd!(block)
        sigma[idx, idx] = block
    end

    # The clamp bounds an estimate; the warm-up factor of one is no estimate, so it holds.
    factor = if cache.n_regime_obs < ce.regime_min_obs
        one(T)
    elseif isnothing(ce.regime_lohi_mult)
        regime_multiplier(ce.regime_method, cache.regime_state)
    else
        clamp(regime_multiplier(ce.regime_method, cache.regime_state),
              ce.regime_lohi_mult[1], ce.regime_lohi_mult[2])
    end

    return sigma * factor^2
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rescales a regime-adjusted covariance matrix to a unit diagonal.

An asset that the covariance blanks has a `NaN` variance, so its row, its column and its
diagonal entry stay `NaN`. An asset with a zero variance, a constant return, gets the same `NaN`
row: its correlation with every asset, itself included, is `0 / 0`. `Statistics.cor` writes one
on that diagonal entry, and the library writes `NaN`, see [`cov2cor_nan!`](@ref). A finite entry
outside `[-1, 1]` is round-off, and the function clamps it.

# Arguments

  - `sigma::MatNum`: Regime-adjusted covariance matrix.

# Returns

  - `rho::MatNum`: The correlation matrix of `sigma`.

# Related

  - [`regime_adjusted_covariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`cov2cor_nan!`](@ref)
"""
function regime_adjusted_correlation(sigma::MatNum)
    T = eltype(sigma)
    d = LinearAlgebra.diag(sigma)
    inv_vol = inv.(sqrt.(d))
    rho = clamp.(sigma .* (inv_vol .* transpose(inv_vol)), -one(T), one(T))
    rho[LinearAlgebra.diagind(rho)] .= ifelse.(isfinite.(d) .& .!iszero.(d), one(T), d ./ d)

    return rho
end

export RegimeAdjustedTarget, MahalanobisTarget, DiagonalTarget, PortfolioTarget,
       RegimeAdjustedExpWeightedCovariance
public min_active_assets, regime_statistic, regime_denom, regime_kappa
