"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all cross-sectional regression weight policy types.

A member says what weight an asset carries in the cross-sectional fit of an observation, and whether that weight is decided once or twice. A one-pass member reads the cross-section alone. A two-pass member reads the residuals of a first fit, so the caller runs the regression again with the weights the member returns.

All concrete and/or abstract types representing cross-sectional weight policies should be subtypes of `AbstractCrossSectionalWeightsAlgorithm`.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractCrossSectionalWeightsAlgorithm` and implement the following methods:

## `cross_sectional_weights_initial`

  - [`cross_sectional_weights_initial(alg::AbstractCrossSectionalWeightsAlgorithm, mcap::Option{<:MatNum}, mask::AbstractMatrix{Bool})`](@ref): Returns the weights of the first pass.

### Arguments

  - `alg`: The concrete subtype instance.
  - `mcap`: Market capitalisation matrix `observations × assets`, or `nothing`.
  - `mask`: Eligibility mask `observations × assets`.

### Returns

  - `W0::Matrix{<:Number}`: First-pass weights `observations × assets`, zero outside `mask`.

## `cross_sectional_weights_refine`

  - [`cross_sectional_weights_refine(alg::AbstractCrossSectionalWeightsAlgorithm, W0::MatNum, eps::MatNum, ve::StatsBase.CovarianceEstimator, mask::AbstractMatrix{Bool}; kwargs...)`](@ref): Returns the weights of the second pass. A member whose [`needs_second_pass`](@ref) is `false` needs no method, because the caller never calls it.

### Arguments

  - `alg`: The concrete subtype instance.
  - `W0`: First-pass weights `observations × assets`.
  - `eps`: First-pass residual matrix `observations × assets`.
  - `ve`: Variance estimator.
  - `mask`: Eligibility mask `observations × assets`.
  - `h1`: Keyword argument. The leverage-one mask of the first pass, `observations × assets`, or `nothing`. [`CrossSectionalFactorPrior`](@ref) always gives it, so a method names it.
  - `kwargs...`: Additional keyword arguments of the variance estimator, such as the `amsk` that the prior gives.

### Returns

  - `W1::Matrix{<:Number}`: Second-pass weights `observations × assets`, zero outside `mask`.

## `needs_second_pass`

  - [`needs_second_pass(alg::AbstractCrossSectionalWeightsAlgorithm)`](@ref): Returns `true` when the caller must fit twice. The root answers `false`, so a one-pass member needs no method.

### Arguments

  - `alg`: The concrete subtype instance.

### Returns

  - `val::Bool`: `true` when [`cross_sectional_weights_refine`](@ref) is called, `false` otherwise.

### Examples

A one-pass member that gives every eligible asset the same weight needs one method:

```jldoctest
julia> struct MyWeights <: PortfolioOptimisers.AbstractCrossSectionalWeightsAlgorithm end

julia> function PortfolioOptimisers.cross_sectional_weights_initial(::MyWeights, mcap,
                                                                    mask::AbstractMatrix{Bool})
           return Matrix{Float64}(mask)
       end

julia> PortfolioOptimisers.cross_sectional_weights_initial(MyWeights(), nothing, [true false true])
1×3 Matrix{Float64}:
 1.0  0.0  1.0

julia> PortfolioOptimisers.needs_second_pass(MyWeights())
false
```

# Related

  - [`AbstractAlgorithm`](@ref)
  - [`MarketCapWeights`](@ref)
  - [`BlendedInverseVarianceWeights`](@ref)
  - [`cross_sectional_regression`](@ref)
"""
abstract type AbstractCrossSectionalWeightsAlgorithm <: AbstractAlgorithm end
"""
    needs_second_pass(alg::AbstractCrossSectionalWeightsAlgorithm) -> Bool

Return whether a weight policy asks the caller to fit the cross-sectional regression twice.

The trait keeps the fit loop in the caller, which reads top to bottom, so the weight family and the regression family never name each other's types. It follows [`needs_previous_weights`](@ref), which the tracking family uses the same way.

# Arguments

  - `alg`: Cross-sectional weight policy.

# Returns

  - `val::Bool`: `true` when the caller must run [`cross_sectional_weights_refine`](@ref) and fit again, `false` when the first-pass weights are the answer.

# Examples

```jldoctest
julia> PortfolioOptimisers.needs_second_pass(MarketCapWeights())
false

julia> PortfolioOptimisers.needs_second_pass(BlendedInverseVarianceWeights(; lambda = 0.5))
true
```

# Related

  - [`AbstractCrossSectionalWeightsAlgorithm`](@ref)
  - [`MarketCapWeights`](@ref)
  - [`BlendedInverseVarianceWeights`](@ref)
  - [`cross_sectional_weights_refine`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function needs_second_pass(::AbstractCrossSectionalWeightsAlgorithm)::Bool
    return false
end
"""
$(DocStringExtensions.TYPEDEF)

Weights an asset by a power of its market capitalisation, in one pass.

The power sets how concentrated the cross-section is. `0` gives every eligible asset the same weight, `1` gives the capitalisation itself, and a value between the two shrinks the share of the largest assets.

The default `p = 1/2` is the weight of the weighted least squares of [menchero2011](@cite). That work assumes that the variance of the specific return of an asset is inversely proportional to the square root of its capitalisation, so the weight is the square root.

# Mathematical definition

```math
\\begin{align}
w_{t,i} &= \\begin{cases} m_{t,i}^{p} & \\text{if } (t, i) \\in \\mathcal{M} \\\\ 0 & \\text{otherwise} \\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_ti_cs])
  - $(math_dict[:m_ti_mcap])
  - $(math_dict[:p_mcap])
  - $(math_dict[:M_cs_mask])

The weights do not sum to one. A weighted least squares gives the same fit for every positive multiple of its weights.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MarketCapWeights(; p::Real = 0.5) -> MarketCapWeights

Keywords correspond to the struct's fields.

## Validation

  - `isfinite(p)`.
  - `p >= 0`.

# Examples

```jldoctest
julia> MarketCapWeights()
MarketCapWeights
  p ┴ Float64: 0.5
```

# Related

  - [`AbstractCrossSectionalWeightsAlgorithm`](@ref)
  - [`BlendedInverseVarianceWeights`](@ref)
  - [`cross_sectional_weights_initial`](@ref)
  - [`cross_sectional_cap_weights`](@ref)

# References

  - $(ref_dict[:menchero2011]) Section 3.1, Page 13. $(ref_dict[:no_original_source])
"""
@concrete struct MarketCapWeights <: AbstractCrossSectionalWeightsAlgorithm
    """
    $(field_dict[:mcap_p])
    """
    p
    function MarketCapWeights(p::Real)
        assert_finite(p, :p)
        assert_nonneg(p, :p)
        return new{typeof(p)}(p)
    end
end
function MarketCapWeights(; p::Real = 0.5)::MarketCapWeights
    return MarketCapWeights(p)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that state the inverse variance component of an asset with no variance estimate.

A [`BlendedInverseVarianceWeights`](@ref) weighs an asset by its capitalisation and by the inverse of its variance. A new listing has no variance until the variance estimator has read enough of its residuals. The rule in the field `inverse_variance_fill` states the second component of such an asset at each observation.

The rule reads the observation alone. It does not read why the asset has no variance. A new listing, an asset that lists again and an asset that was alone in its level get the same answer. Two variance estimators that give the asset no variance get the same answer too.

# Interfaces

In order to implement a new concrete type that works seamlessly with the library, subtype `AbstractInverseVarianceFillRule` and implement the following method:

## `capitalisation_weight_mask`

  - `capitalisation_weight_mask(rule::MyInverseVarianceFill, IV::MatNum, mask::AbstractMatrix{Bool}, h1::Option{<:AbstractMatrix{Bool}}) -> Option{<:AbstractMatrix{Bool}}`: Returns the pairs whose inverse variance component is their capitalisation weight.

### Arguments

  - `rule`: The member of the family.
  - `IV`: Lagged inverse variances, `observations × assets`. A pair with no variance estimate is `NaN`.
  - `mask`: Eligibility mask, `observations × assets`.
  - `h1`: The Leverage-One Pairs of the first pass, `observations × assets`, or `nothing`. A member keeps each of these pairs in its answer.

### Returns

  - `keep::Option{<:AbstractMatrix{Bool}}`: The pairs, `observations × assets`, or `nothing` for no pair. An eligible pair outside `keep` with no variance estimate has a component of zero.

# Related

  - [`CapitalisationInverseVarianceFill`](@ref)
  - [`ZeroInverseVarianceFill`](@ref)
  - [`capitalisation_weight_mask`](@ref)
  - [`BlendedInverseVarianceWeights`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractInverseVarianceFillRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

State the inverse variance component of an asset with no variance estimate as its capitalisation weight.

This is the default rule of a [`BlendedInverseVarianceWeights`](@ref). Both components of the asset are then its capitalisation weight, so the blend gives it that weight at each `lambda`. The other assets share the rest of the total. The ratios of their weights are those of a universe without the asset.

A level whose assets all have no variance keeps a return at each `lambda`, which is the mean of their returns by the capitalisation weights.

When the variance arrives, the weight of the asset moves from its capitalisation weight to the blend. [`BlendedInverseVarianceWeights`](@ref) states the size of the step.

# Constructors

    CapitalisationInverseVarianceFill() -> CapitalisationInverseVarianceFill

# Examples

```jldoctest
julia> BlendedInverseVarianceWeights(; lambda = 0.5).inverse_variance_fill
CapitalisationInverseVarianceFill()
```

# Related

  - [`AbstractInverseVarianceFillRule`](@ref)
  - [`ZeroInverseVarianceFill`](@ref)
  - [`BlendedInverseVarianceWeights`](@ref)
"""
struct CapitalisationInverseVarianceFill <: AbstractInverseVarianceFillRule end
"""
$(DocStringExtensions.TYPEDEF)

State the inverse variance component of an asset with no variance estimate as zero.

An inverse variance of zero is that of an asset whose variance has no bound. The blend then gives the asset the share `1 - lambda` of its capitalisation weight. At `lambda = 1` the asset has a weight of zero, so it takes no part in the fit of the observation.

A level can have only assets with no variance at an observation. At `lambda = 1` no asset of positive weight loads on that level, and the fit has no data for its return. A Leverage-One Pair keeps its capitalisation weight under this rule too.

# Constructors

    ZeroInverseVarianceFill() -> ZeroInverseVarianceFill

# Examples

```jldoctest
julia> BlendedInverseVarianceWeights(; lambda = 0.5,
                                     inverse_variance_fill = ZeroInverseVarianceFill()).inverse_variance_fill
ZeroInverseVarianceFill()
```

# Related

  - [`AbstractInverseVarianceFillRule`](@ref)
  - [`CapitalisationInverseVarianceFill`](@ref)
  - [`BlendedInverseVarianceWeights`](@ref)
"""
struct ZeroInverseVarianceFill <: AbstractInverseVarianceFillRule end
"""
    capitalisation_weight_mask(rule::CapitalisationInverseVarianceFill, IV::MatNum,
                               mask::AbstractMatrix{Bool},
                               h1::Option{<:AbstractMatrix{Bool}}) -> AbstractMatrix{Bool}
    capitalisation_weight_mask(rule::ZeroInverseVarianceFill, IV::MatNum,
                               mask::AbstractMatrix{Bool},
                               h1::Option{<:AbstractMatrix{Bool}})
        -> Option{<:AbstractMatrix{Bool}}

Return the pairs whose inverse variance component is their capitalisation weight.

A Leverage-One Pair is always one of them. The fit reproduces its return at each positive weight. With its capitalisation weight in both components, the weights of the other assets do not depend on its variance.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`CapitalisationInverseVarianceFill`](@ref): the pairs of `h1`, and each eligible pair whose entry of `IV` is `NaN`.
 2. [`ZeroInverseVarianceFill`](@ref): the pairs of `h1` alone.

# Arguments

  - `rule`: The rule for an asset with no variance estimate.
  - `IV`: Lagged inverse variances `observations × assets`, `NaN` where the asset has no variance estimate.
  - `mask`: Eligibility mask `observations × assets`.
  - `h1`: The Leverage-One Pairs of the first pass, `observations × assets`, or `nothing`.

# Returns

  - `keep::Option{<:AbstractMatrix{Bool}}`: The pairs, `observations × assets`, or `nothing` for no pair.

# Examples

```jldoctest
julia> IV = [4.0 NaN NaN];

julia> mask = [true true false];

julia> PortfolioOptimisers.capitalisation_weight_mask(CapitalisationInverseVarianceFill(), IV,
                                                      mask, nothing)
1×3 BitMatrix:
 0  1  0

julia> PortfolioOptimisers.capitalisation_weight_mask(ZeroInverseVarianceFill(), IV, mask,
                                                      nothing) === nothing
true
```

# Related

  - [`AbstractInverseVarianceFillRule`](@ref)
  - [`cross_sectional_weights_blend`](@ref)
"""
function capitalisation_weight_mask(::CapitalisationInverseVarianceFill, IV::MatNum,
                                    mask::AbstractMatrix{Bool},
                                    h1::Option{<:AbstractMatrix{Bool}})::AbstractMatrix{Bool}
    return (mask .& isnan.(IV)) .| something(h1, false)
end
function capitalisation_weight_mask(::ZeroInverseVarianceFill, ::MatNum,
                                    ::AbstractMatrix{Bool},
                                    h1::Option{<:AbstractMatrix{Bool}})::Option{<:AbstractMatrix{Bool}}
    return h1
end
"""
$(DocStringExtensions.TYPEDEF)

Blends market capitalisation weights with inverse idiosyncratic variance weights, in two passes.

A first fit under the capitalisation weights gives the residuals. A variance estimated from those residuals gives the second component, and the caller fits again. The variance paired with observation `t` reads the residuals up to `t - 1` only, so a weight never reads the return it multiplies.

The inverse variance is the weight of the generalised least squares of [aitken1935](@cite) when the specific returns are uncorrelated. So at ``\\lambda = 1``, with neither bound reached, the second pass is a two-step feasible generalised least squares. The two bounds are not part of that estimator. They keep the share of an asset with a very small estimated variance finite.

# Mathematical definition

```math
\\begin{align}
c_{t,i} &= \\mathrm{clip}\\left(\\frac{1}{v_{t-1,i}},\\, q_{t}^{\\mathrm{lo}},\\, q_{t}^{\\mathrm{hi}}\\right) \\\\
u_{t,i} &= \\begin{cases} \\min\\left(c_{t,i},\\, \\rho \\, \\underset{j \\in \\mathcal{V}_{t}}{\\mathrm{med}}\\, c_{t,j}\\right) & \\text{if } i \\in \\mathcal{V}_{t} \\\\ 0 & \\text{otherwise} \\end{cases} \\\\
g_{t,i} &= \\begin{cases} \\dfrac{m_{t,i}^{p}}{\\sum_{j \\in \\mathcal{M}_{t}} m_{t,j}^{p}} & \\text{if } i \\in \\mathcal{M}_{t} \\\\ 0 & \\text{otherwise} \\end{cases} \\\\
w_{t,i} &= \\begin{cases} g_{t,i} & \\text{if } i \\in \\mathcal{L}_{t} \\\\ \\lambda \\left(\\sum_{j \\notin \\mathcal{L}_{t}} g_{t,j}\\right) \\dfrac{u_{t,i}}{\\sum_{j \\in \\mathcal{V}_{t}} u_{t,j}} + \\left(1 - \\lambda\\right) g_{t,i} & \\text{otherwise} \\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_ti_cs])
  - $(math_dict[:v_ti_idio])
  - $(math_dict[:M_cs_mask])
  - ``\\mathcal{M}_{t}``: Eligible assets of observation ``t``, those with ``(t, i) \\in \\mathcal{M}``.
  - ``g_{t,i}``: Capitalisation weight, as a share of ``\\mathcal{M}_{t}``.
  - ``\\mathcal{L}_{t}``: Assets of ``\\mathcal{M}_{t}`` that take their capitalisation weight in both components. Each Leverage-One Pair of observation ``t`` is one. Under [`CapitalisationInverseVarianceFill`](@ref), each asset with no variance estimate ``v_{t-1,i}`` is one too.
  - ``\\mathcal{V}_{t}``: Assets of ``\\mathcal{M}_{t} \\setminus \\mathcal{L}_{t}`` that carry a variance estimate ``v_{t-1,i}``.
  - ``\\mathcal{E}_{t}``: Estimation universe of observation ``t``, the assets of ``\\mathcal{V}_{t}`` with ``m_{t,i}^{p} > 0``.
  - ``q_{t}^{\\mathrm{lo}}``, ``q_{t}^{\\mathrm{hi}}``: Quantiles at the levels `wins` of the inverse variances of the assets of ``\\mathcal{E}_{t}``.
  - ``\\rho``: Median ratio cap.
  - ``\\lambda``: Blend coefficient.
  - $(math_dict[:m_ti_mcap])
  - $(math_dict[:p_mcap])

Over ``\\mathcal{M}_{t} \\setminus \\mathcal{L}_{t}`` each component sums to the share of those assets in the capitalisation. The share of the inverse variance component in their weights is then ``\\lambda``, and the weights of an observation sum to one. An observation with an empty ``\\mathcal{E}_{t}`` has no quantiles. Its weights are the capitalisation weights ``g_{t,i}`` alone.

The fit reproduces the return of a Leverage-One Pair, so its residual is zero by construction. The variance ``v_{t,i}`` reads such a residual as a gap, so each variance rests on true residuals alone. A variance estimator that reads no gap raises an [`IsNonFiniteError`](@ref) when a pair has a mark.

The rule in `inverse_variance_fill` states the component ``u`` of an asset with no variance estimate, such as a new listing:

  - [`CapitalisationInverseVarianceFill`](@ref), the default, puts the asset in ``\\mathcal{L}_{t}``. Its weight is ``g_{t,i}`` at each ``\\lambda``.
  - [`ZeroInverseVarianceFill`](@ref) leaves the component at zero. Its weight is ``\\left(1 - \\lambda\\right) g_{t,i}``.

The two rules give the same weights at an observation where each eligible asset has a variance estimate. An asset with a capitalisation of zero has a weight of zero under both rules while it has no variance.

The other assets have the weights of a universe without the assets of ``\\mathcal{L}_{t}``, scaled by one factor. The fit of an observation reads the ratios of its weights alone, so the factor returns do not depend on the variance of a Leverage-One Pair.

The weight of an asset has a step at the first observation with a variance estimate. Let ``S`` be the sum of ``g`` over the assets of ``\\mathcal{M}_{t} \\setminus \\mathcal{L}_{t}`` other than asset ``i``. Let ``U`` be the sum of ``u`` over those of ``\\mathcal{V}_{t}``. With the same capitalisations and variances before and after, the step is

```math
\\begin{align}
\\Delta_{\\mathrm{cap}} &= \\lambda \\left(\\left(S + g_{t,i}\\right) \\frac{u_{t,i}}{U + u_{t,i}} - g_{t,i}\\right) \\\\
\\Delta_{\\mathrm{zero}} &= \\lambda \\left(S + g_{t,i}\\right) \\frac{u_{t,i}}{U + u_{t,i}}\\,.
\\end{align}
```

Where:

  - ``\\Delta_{\\mathrm{cap}}``: Step under [`CapitalisationInverseVarianceFill`](@ref). It is zero when the asset has the same share of the inverse variances as of the capitalisation.
  - ``\\Delta_{\\mathrm{zero}}``: Step under [`ZeroInverseVarianceFill`](@ref). It is never negative, and it is the whole inverse variance component of the asset.

The mask of the first pass gives the Leverage-One Pairs. A regression estimator with `leverage = false` states no mask, and no asset of ``\\mathcal{L}_{t}`` is then such a pair.

An inverse variance is infinite where its variance is zero. The bounds then take the limit as those variances go to zero together, as [`cross_sectional_winsorise!`](@ref) and [`cross_sectional_median_cap!`](@ref) state.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BlendedInverseVarianceWeights(;
        p::Real = 0.5,
        lambda::Real,
        ratio::Real = 20.0,
        wins::Tuple{Real, Real} = (0.025, 0.975),
        inverse_variance_fill::AbstractInverseVarianceFillRule = CapitalisationInverseVarianceFill()
    ) -> BlendedInverseVarianceWeights

Keywords correspond to the struct's fields. `lambda` takes no default, because naming this member is the request for the second pass. A caller that wants one pass writes [`MarketCapWeights`](@ref) instead.

## Validation

  - `isfinite(p)` and `p >= 0`.
  - `0 <= lambda <= 1`.
  - `isfinite(ratio)` and `ratio > 0`.
  - `0 <= wins[1] < wins[2] <= 1`.

# Examples

```jldoctest
julia> BlendedInverseVarianceWeights(; lambda = 0.5)
BlendedInverseVarianceWeights
                      p ┼ Float64: 0.5
                 lambda ┼ Float64: 0.5
                  ratio ┼ Float64: 20.0
                   wins ┼ Tuple{Float64, Float64}: (0.025, 0.975)
  inverse_variance_fill ┴ CapitalisationInverseVarianceFill()
```

# Related

  - [`AbstractCrossSectionalWeightsAlgorithm`](@ref)
  - [`MarketCapWeights`](@ref)
  - [`cross_sectional_weights_initial`](@ref)
  - [`cross_sectional_weights_refine`](@ref)
  - [`variance_series`](@ref)
  - [`AbstractInverseVarianceFillRule`](@ref)

# References

  - $(ref_dict[:aitken1935]) Section 3, Page 45.
"""
@concrete struct BlendedInverseVarianceWeights <: AbstractCrossSectionalWeightsAlgorithm
    """
    $(field_dict[:mcap_p]) It sets the capitalisation component of the blend and the first-pass weights.
    """
    p
    """
    Blend coefficient. It is the share of the inverse variance component in the second-pass weights, so `0` gives the capitalisation weights. `1` drops them for every asset that has a variance estimate, and an observation with no estimate keeps them.
    """
    lambda
    """
    Largest multiple of the cross-sectional median an inverse variance weight may take. It caps the influence of an asset whose estimated variance is very small.
    """
    ratio
    """
    Lower and upper quantile levels of the cross-sectional winsorisation of the inverse variances, applied before the median cap.
    """
    wins
    """
    Rule for the inverse variance component of an asset with no variance estimate, a member of [`AbstractInverseVarianceFillRule`](@ref). The default gives the asset its capitalisation weight, and [`ZeroInverseVarianceFill`](@ref) gives it the share `1 - lambda` of that weight.
    """
    inverse_variance_fill
    function BlendedInverseVarianceWeights(p::Real, lambda::Real, ratio::Real,
                                           wins::Tuple{Real, Real},
                                           inverse_variance_fill::AbstractInverseVarianceFillRule)
        assert_finite(p, :p)
        assert_nonneg(p, :p)
        assert_closed_unit_interval(lambda, :lambda)
        assert_finite(ratio, :ratio)
        assert_gt0(ratio, :ratio)
        @argcheck(zero(wins[1]) <= wins[1] < wins[2] <= one(wins[2]),
                  DomainError(wins,
                              "wins must satisfy 0 <= wins[1] < wins[2] <= 1, got $(wins)"))
        return new{typeof(p), typeof(lambda), typeof(ratio), typeof(wins),
                   typeof(inverse_variance_fill)}(p, lambda, ratio, wins,
                                                  inverse_variance_fill)
    end
end
function BlendedInverseVarianceWeights(; p::Real = 0.5, lambda::Real, ratio::Real = 20.0,
                                       wins::Tuple{Real, Real} = (0.025, 0.975),
                                       inverse_variance_fill::AbstractInverseVarianceFillRule = CapitalisationInverseVarianceFill())::BlendedInverseVarianceWeights
    return BlendedInverseVarianceWeights(p, lambda, ratio, wins, inverse_variance_fill)
end
function needs_second_pass(::BlendedInverseVarianceWeights)::Bool
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the market capitalisation weights of an eligibility mask, raised to a power.

The two members of the family share this body, so the formula is written once. A power of zero returns before it reads the capitalisation matrix, so a caller with no capitalisation data can pass `nothing`.

# Algorithm

 1. When `p` is zero, return the mask as a matrix with the type of `p`. Every eligible pair takes the weight one.
 2. Otherwise check `mcap` against the mask. Write `mcap[t, i]^p` into every eligible pair, and zero elsewhere. The element type promotes the type of `mcap` with the type of `p`.

# Arguments

  - `p::Real`: Exponent applied to the market capitalisation.
  - `mcap::Option{<:MatNum}`: Market capitalisation matrix `observations × assets`, or `nothing` when `p` is zero.
  - `mask::AbstractMatrix{Bool}`: Eligibility mask `observations × assets`.

# Validation

  - `!isempty(mask)`.
  - `!isnothing(mcap)` when `p` is not zero.
  - `size(mcap) == size(mask)`.
  - Every eligible pair carries a finite, non-negative capitalisation. The `DomainError` names the observation and the asset.

# Returns

  - `W0::Matrix{<:Number}`: Weights `observations × assets`, zero outside `mask`.

# Examples

```jldoctest
julia> mask = [true true false];

julia> PortfolioOptimisers.cross_sectional_cap_weights(0.5, [4.0 9.0 1.0], mask)
1×3 Matrix{Float64}:
 2.0  3.0  0.0

julia> PortfolioOptimisers.cross_sectional_cap_weights(0.0, nothing, mask)
1×3 Matrix{Float64}:
 1.0  1.0  0.0
```

# Related

  - [`MarketCapWeights`](@ref)
  - [`BlendedInverseVarianceWeights`](@ref)
  - [`cross_sectional_weights_initial`](@ref)
"""
function cross_sectional_cap_weights(p::Real, mcap::Option{<:MatNum},
                                     mask::AbstractMatrix{Bool})::MatNum
    @argcheck(!isempty(mask), IsEmptyError("mask cannot be empty"))
    if iszero(p)
        return Matrix{typeof(p)}(mask)
    end
    @argcheck(!isnothing(mcap),
              IsNothingError("mcap cannot be nothing when p is not zero, got p = $(p)"))
    @argcheck(size(mcap) == size(mask),
              DimensionMismatch("mcap ($(size(mcap, 1))×$(size(mcap, 2))) must match mask ($(size(mask, 1))×$(size(mask, 2)))"))
    Tf = promote_type(real(eltype(mcap)), typeof(p))
    W0 = zeros(Tf, size(mask))
    for t in axes(mask, 1), i in axes(mask, 2)
        if mask[t, i]
            @argcheck(isfinite(mcap[t, i]) && mcap[t, i] >= zero(eltype(mcap)),
                      DomainError(mcap[t, i],
                                  "observation $t and asset $i are eligible, so their market capitalisation must be finite and >= 0"))
            W0[t, i] = mcap[t, i]^p
        end
    end
    return W0
end
"""
    cross_sectional_weights_initial(alg::Union{MarketCapWeights, BlendedInverseVarianceWeights},
                       mcap::Option{<:MatNum}, mask::AbstractMatrix{Bool}) -> Matrix{<:Number}

Return the first-pass cross-sectional regression weights of a weight policy.

Both members read the capitalisation the same way, so both call [`cross_sectional_cap_weights`](@ref). They differ in what the caller does next. [`needs_second_pass`](@ref) is `false` for [`MarketCapWeights`](@ref) and `true` for [`BlendedInverseVarianceWeights`](@ref).

# Arguments

  - `alg`: Cross-sectional weight policy.
  - `mcap::Option{<:MatNum}`: Market capitalisation matrix `observations × assets`, or `nothing` when the policy's `p` is zero.
  - `mask::AbstractMatrix{Bool}`: Eligibility mask `observations × assets`.

# Validation

  - The rules of [`cross_sectional_cap_weights`](@ref).

# Returns

  - `W0::Matrix{<:Number}`: First-pass weights `observations × assets`, zero outside `mask`.

# Examples

```jldoctest
julia> PortfolioOptimisers.cross_sectional_weights_initial(MarketCapWeights(; p = 1.0),
                                                           [2.0 3.0 5.0], [true true false])
1×3 Matrix{Float64}:
 2.0  3.0  0.0
```

# Related

  - [`AbstractCrossSectionalWeightsAlgorithm`](@ref)
  - [`MarketCapWeights`](@ref)
  - [`BlendedInverseVarianceWeights`](@ref)
  - [`cross_sectional_cap_weights`](@ref)
  - [`cross_sectional_weights_refine`](@ref)
"""
function cross_sectional_weights_initial(alg::Union{MarketCapWeights,
                                                    BlendedInverseVarianceWeights},
                                         mcap::Option{<:MatNum},
                                         mask::AbstractMatrix{Bool})::MatNum
    return cross_sectional_cap_weights(alg.p, mcap, mask)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the lagged inverse of a variance series.

Row `t` reads row `t - 1` of the series. Row `1` reads `v0`, and it is `NaN` when no variance precedes the series. An entry never carries the squared residual of its own observation. [`cross_sectional_weights_refine`](@ref) reads the series of a residual matrix through it. The carry fold of a [`CrossSectionalFactorPrior`](@ref) reads the series of its folded variance through it, with the variance after the previous step as `v0`.

# Algorithm

 1. Fill the result with `NaN`, which is what every pair outside `mask` keeps. Both blend components then normalise over the same universe.
 2. When `v0` is given, write its reciprocal into every eligible pair of row `1`.
 3. Write the reciprocal of row `t - 1` of the series into every eligible pair of row `t`, for every later observation.

# Arguments

  - `V::MatNum`: Variance series `observations × assets`.
  - `mask::AbstractMatrix{Bool}`: Eligibility mask `observations × assets`.
  - `v0::Option{<:VecNum}`: The variance of each asset before the first observation, or `nothing`.

# Validation

  - `size(V) == size(mask)`.

# Returns

  - `IV::Matrix{<:Number}`: Inverse variances `observations × assets`, `NaN` outside `mask`, and in row `1` when `v0` is `nothing`.

# Examples

```jldoctest
julia> PortfolioOptimisers.cross_sectional_lagged_inverse([NaN NaN; 2.0 8.0; 1.0 4.0], trues(3, 2),
                                                          nothing)
3×2 Matrix{Float64}:
 NaN    NaN
 NaN    NaN
   0.5    0.125
```

# Related

  - [`cross_sectional_weights_refine`](@ref)
  - [`cross_sectional_weights_blend`](@ref)
"""
function cross_sectional_lagged_inverse(V::MatNum, mask::AbstractMatrix{Bool},
                                        v0::Option{<:VecNum})::MatNum
    @argcheck(size(V) == size(mask),
              DimensionMismatch("V ($(size(V, 1))×$(size(V, 2))) must match mask ($(size(mask, 1))×$(size(mask, 2)))"))
    Tf = real(eltype(V))
    IV = fill(Tf(NaN), size(V))
    if !isnothing(v0)
        IV[1, :] = ifelse.(view(mask, 1, :), inv.(v0), Tf(NaN))
    end
    for t in 2:size(V, 1), i in axes(V, 2)
        if mask[t, i]
            IV[t, i] = inv(V[t - 1, i])
        end
    end
    return IV
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Clamp the inverse variance weights of each observation to two cross-sectional quantiles, in place.

The clamp protects the blend from an asset whose estimated variance is very small, which would otherwise carry almost the whole cross-section. The quantiles come from the estimation universe, which is the set of pairs with a positive first-pass weight. The clamp applies to the whole row, so it holds a pair outside that universe inside the same bounds.

An entry is infinite where its variance is exactly zero. When every entry of the set is infinite, both quantiles are infinite, and the clamp lifts every entry of the row that is not `NaN` to infinity. That is the limit of the clamp as the variances of the set go to zero together, so [`cross_sectional_median_cap!`](@ref) then gives those entries equal shares.

# Algorithm

 1. For each observation, gather the entries in the estimation universe that are not `NaN`.
 2. Where the set carries a finite entry, take the quantiles `wins` of that set, and clamp the whole row between them. A level that lands on an order statistic beside an infinite entry takes that order statistic, which is the limit as those variances go to zero. `Statistics.quantile` gives `NaN` there, and a `NaN` bound clamps nothing.
 3. Where every entry of the set is infinite, write an infinity into every entry of the row that is not `NaN`.
 4. Write an all-`NaN` row where the set is empty, because no bound exists there.

# Arguments

  - `IV::Matrix{<:Number}`: Inverse variances `observations × assets`, changed in place.
  - `W0::MatNum`: First-pass weights `observations × assets`. Only the sign of an entry is read, which names the estimation universe.
  - `wins::Tuple{Real, Real}`: Lower and upper quantile levels of the clamp.

# Validation

  - `size(IV) == size(W0)`.

# Returns

  - `nothing`. `IV` carries the clamped weights.

# Examples

```jldoctest
julia> IV = [1.0 3.0 100.0];

julia> PortfolioOptimisers.cross_sectional_winsorise!(IV, [1.0 1.0 0.0], (0.0, 1.0))

julia> IV
1×3 Matrix{Float64}:
 1.0  3.0  3.0
```

# Related

  - [`BlendedInverseVarianceWeights`](@ref)
  - [`cross_sectional_weights_refine`](@ref)
  - [`cross_sectional_median_cap!`](@ref)
"""
function cross_sectional_winsorise!(IV::Matrix{<:Number}, W0::MatNum,
                                    wins::Tuple{Real, Real})::Nothing
    @argcheck(size(IV) == size(W0),
              DimensionMismatch("IV ($(size(IV, 1))×$(size(IV, 2))) must match W0 ($(size(W0, 1))×$(size(W0, 2)))"))
    Tf = eltype(IV)
    u = Tf[]
    # `Statistics.quantile` takes `(1 - γ) a + γ b` beside an infinite entry, so a level that
    # lands on an order statistic, `γ = 0` or `γ = 1`, reads `0 * Inf` as `NaN`. The limit as
    # those variances go to zero is that order statistic, at the position `(n - 1) p + 1`.
    function bound(p)
        q = Statistics.quantile(u, p)
        return ifelse(isnan(q),
                      partialsort(u,
                                  clamp(trunc(Int, fma(length(u), p, one(p) - p)), 1,
                                        length(u))), q)
    end
    for t in axes(IV, 1)
        row = view(IV, t, :)
        w0 = view(W0, t, :)
        append!(empty!(u),
                (x for (x, w) in zip(row, w0) if w > zero(eltype(W0)) && !isnan(x)))
        if any(isfinite, u)
            row .= clamp.(row, bound(wins[1]), bound(wins[2]))
        elseif isempty(u)
            row .= Tf(NaN)
        else
            # Every variance of the set is zero, so both bounds are infinite.
            row .= ifelse.(isnan.(row), row, Tf(Inf))
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Cap the inverse variance weights of each observation at a multiple of their median, then normalise them, in place.

The cap is the second of the two bounds. An asset whose estimated variance is exactly zero has an infinite entry, and the cap lowers it to `ratio` times the median, so the observation still returns a weight. The normalisation puts the row on the same scale as the capitalisation component, so the blend of the two realises the shrinkage the caller wrote.

When half or more of the entries are infinite, the median is infinite and the cap does not bind. Each infinite entry then gets an equal share, and each finite entry gets zero. This is the limit of the normalised row as those variances go to zero at one rate. The data do not state the rates, so no entry gets more than another. A row whose entries are all infinite gets equal shares the same way.

# Algorithm

 1. For each observation, record whether the row carries an entry that is not `NaN`.
 2. Take the median of the entries that are not `NaN`, and cap the row at `ratio` times it.
 3. Where no entry is infinite after the cap, divide the row by the sum of its entries that are not `NaN`.
 4. Where ``n`` entries are still infinite, write ``1 / n`` into each of them and zero into every finite entry.

# Arguments

  - `IV::Matrix{<:Number}`: Inverse variances `observations × assets`, changed in place.
  - `ratio::Real`: Largest multiple of the cross-sectional median an entry may take.

# Returns

  - `ready::BitVector`: One entry per observation, `true` where the row carries an inverse variance estimate that is not `NaN`. A row that answers `false` is untouched.

# Examples

```jldoctest
julia> IV = [1.0 3.0 100.0];

julia> PortfolioOptimisers.cross_sectional_median_cap!(IV, 2.0)
1-element BitVector:
 1

julia> IV
1×3 Matrix{Float64}:
 0.1  0.3  0.6
```

# Related

  - [`BlendedInverseVarianceWeights`](@ref)
  - [`cross_sectional_weights_refine`](@ref)
  - [`cross_sectional_winsorise!`](@ref)
"""
function cross_sectional_median_cap!(IV::Matrix{<:Number}, ratio::Real)::BitVector
    ready = falses(size(IV, 1))
    Tf = eltype(IV)
    u = Tf[]
    for t in axes(IV, 1)
        row = view(IV, t, :)
        ready[t] = any(!isnan, row)
        if !ready[t]
            continue
        end
        append!(empty!(u), Iterators.filter(!isnan, row))
        row .= min.(row, Statistics.median!(u) * ratio)
        n = count(isinf, row)
        if iszero(n)
            row ./= sum(append!(empty!(u), Iterators.filter(!isnan, row)))
        else
            # The limit as the zero variances go to zero at one rate: equal shares for them.
            row .= ifelse.(isnan.(row), row, ifelse.(isinf.(row), one(Tf) / n, zero(Tf)))
        end
    end
    return ready
end
"""
    cross_sectional_weights_refine(alg::BlendedInverseVarianceWeights, W0::MatNum, eps::MatNum,
                      ve::StatsBase.CovarianceEstimator, mask::AbstractMatrix{Bool};
                      h1::Option{<:AbstractMatrix{Bool}} = nothing,
                      kwargs...) -> Matrix{<:Number}

Return the second-pass cross-sectional regression weights of a weight policy.

The verb takes the first-pass weights and residuals as arguments rather than reading them off the policy, because a weight policy is configuration and holds no fitted data. A caller runs it only when [`needs_second_pass`](@ref) answers `true`. An observation whose eligible first-pass weights sum to zero returns `NaN` for every eligible pair, because both components are normalised. When `alg.p` is not zero, [`cross_sectional_weights_initial`](@ref) builds such a row from a row whose eligible capitalisations are all zero. A single zero capitalisation leaves the row finite. Its pair takes no part in the quantiles, and its capitalisation component is zero.

# Algorithm

 1. Write a gap over the residual of each pair that `h1` marks through [`leverage_one_variance_residuals`](@ref).
 2. Take the variance series of those residuals through [`variance_series`](@ref), and lag and invert it through [`cross_sectional_lagged_inverse`](@ref).
 3. Blend the inverse variances with the first-pass weights through [`cross_sectional_weights_blend`](@ref).

# Arguments

  - `alg`: Cross-sectional weight policy.
  - `W0::MatNum`: First-pass weights `observations × assets`.
  - `eps::MatNum`: First-pass residual matrix `observations × assets`.
  - `ve`: Variance estimator.
  - `mask::AbstractMatrix{Bool}`: Eligibility mask `observations × assets`.
  - `h1`: The leverage-one mask of the first pass, `observations × assets`, or `nothing` when no pair is marked.
  - `kwargs...`: Additional keyword arguments passed to [`variance_series`](@ref).

# Validation

  - `!isempty(eps)`.
  - `size(W0) == size(eps)`.
  - `all(isfinite, W0)` and `all(x -> x >= 0, W0)`.
  - The rules of [`leverage_one_variance_residuals`](@ref): a variance estimator that reads no gap takes no marked pair.
  - The rules of [`cross_sectional_lagged_inverse`](@ref), which hold the variance series against `mask`.

# Returns

  - `W1::Matrix{<:Number}`: Second-pass weights `observations × assets`, zero outside `mask`.

# Examples

```jldoctest
julia> eps = [1.0 2.0; 3.0 6.0; 2.0 4.0];

julia> alg = BlendedInverseVarianceWeights(; p = 0.0, lambda = 1.0);

julia> W0 = PortfolioOptimisers.cross_sectional_weights_initial(alg, nothing, trues(3, 2));

julia> PortfolioOptimisers.cross_sectional_weights_refine(alg, W0, eps, SimpleVariance(),
                                                          trues(3, 2))
3×2 Matrix{Float64}:
 0.5    0.5
 0.5    0.5
 0.785  0.215
```

# Related

  - [`AbstractCrossSectionalWeightsAlgorithm`](@ref)
  - [`BlendedInverseVarianceWeights`](@ref)
  - [`cross_sectional_weights_initial`](@ref)
  - [`needs_second_pass`](@ref)
  - [`cross_sectional_lagged_inverse`](@ref)
  - [`cross_sectional_winsorise!`](@ref)
  - [`cross_sectional_median_cap!`](@ref)
"""
function cross_sectional_weights_refine(alg::BlendedInverseVarianceWeights, W0::MatNum,
                                        eps::MatNum, ve::StatsBase.CovarianceEstimator,
                                        mask::AbstractMatrix{Bool};
                                        h1::Option{<:AbstractMatrix{Bool}} = nothing,
                                        kwargs...)::MatNum
    @argcheck(!isempty(eps), IsEmptyError("eps cannot be empty"))
    @argcheck(size(W0) == size(eps),
              DimensionMismatch("W0 ($(size(W0, 1))×$(size(W0, 2))) must match eps ($(size(eps, 1))×$(size(eps, 2)))"))
    @argcheck(all(isfinite, W0), IsNonFiniteError("all entries of W0 must be finite"))
    @argcheck(all(x -> x >= zero(x), W0), DomainError(W0, "all entries of W0 must be >= 0"))
    E = leverage_one_variance_residuals(MaskedLeverageOne(), ve, h1, eps, 0)
    V = variance_series(ve, E; dims = 1, kwargs...)
    IV = cross_sectional_lagged_inverse(V, mask, nothing)
    return cross_sectional_weights_blend(alg, W0, IV, mask, h1)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Blend the first-pass weights with lagged inverse variances into the second-pass weights.

[`cross_sectional_weights_refine`](@ref) runs it on the inverse variances of its residuals. The carry fold of a [`CrossSectionalFactorPrior`](@ref) runs it on the inverse variances of the new observations, which it reads from its folded variance. Each observation is blended on its own row, so the two calls give the same row.

# Algorithm

 1. Take the pairs that keep their capitalisation weight with [`capitalisation_weight_mask`](@ref) under the rule `alg.inverse_variance_fill`, and write `NaN` over their entries of `IV`. The blend weighs no such pair by a variance.
 2. Clamp `IV` to the cross-sectional quantiles through [`cross_sectional_winsorise!`](@ref).
 3. Cap and normalise it through [`cross_sectional_median_cap!`](@ref), which also names the observations that carry an estimate.
 4. Normalise the first-pass weights over the eligible assets.
 5. Write zero over every entry that is still `NaN`. This is the component of an ineligible pair, and of an asset with no variance under [`ZeroInverseVarianceFill`](@ref).
 6. Write the normalised first-pass weights into every observation that carries no estimate.
 7. Give each pair of step 1 its first-pass weight in both components with [`cross_sectional_leave_out!`](@ref). The other assets keep the rest of the inverse variance component.
 8. Blend the two components by `alg.lambda`, and write zero outside `mask`.

# Arguments

  - `alg`: Cross-sectional weight policy.
  - `W0::MatNum`: First-pass weights `observations × assets`.
  - `IV::Matrix{<:Number}`: Lagged inverse variances `observations × assets`, changed in place.
  - `mask::AbstractMatrix{Bool}`: Eligibility mask `observations × assets`.
  - `h1`: The Leverage-One Pairs of the first pass, `observations × assets`, or `nothing`.

# Validation

  - `size(W0) == size(IV)`.

# Returns

  - `W1::Matrix{<:Number}`: Second-pass weights `observations × assets`, zero outside `mask`.

# Related

  - [`cross_sectional_weights_refine`](@ref)
  - [`cross_sectional_lagged_inverse`](@ref)
  - [`capitalisation_weight_mask`](@ref)
  - [`cross_sectional_leave_out!`](@ref)
"""
function cross_sectional_weights_blend(alg::BlendedInverseVarianceWeights, W0::MatNum,
                                       IV::Matrix{<:Number}, mask::AbstractMatrix{Bool},
                                       h1::Option{<:AbstractMatrix{Bool}})::MatNum
    @argcheck(size(W0) == size(IV),
              DimensionMismatch("W0 ($(size(W0, 1))×$(size(W0, 2))) must match IV ($(size(IV, 1))×$(size(IV, 2)))"))
    keep = capitalisation_weight_mask(alg.inverse_variance_fill, IV, mask, h1)
    if !isnothing(keep)
        IV[keep] .= eltype(IV)(NaN)
    end
    cross_sectional_winsorise!(IV, W0, alg.wins)
    ready = cross_sectional_median_cap!(IV, alg.ratio)
    Tf = promote_type(eltype(IV), real(eltype(W0)), typeof(alg.lambda))
    Wm = Tf.(W0)
    Wm ./= sum(Wm; dims = 2)
    U = Tf.(IV)
    U[isnan.(U)] .= zero(Tf)
    U[.!ready, :] = Wm[.!ready, :]
    cross_sectional_leave_out!(U, Wm, ready, keep)
    W1 = alg.lambda .* U .+ (one(Tf) - alg.lambda) .* Wm
    W1[.!mask] .= zero(Tf)
    return W1
end
"""
    cross_sectional_leave_out!(U::MatNum, Wm::MatNum, ready::AbstractVector{Bool},
                               keep::Nothing) -> Nothing
    cross_sectional_leave_out!(U::MatNum, Wm::MatNum, ready::AbstractVector{Bool},
                               keep::AbstractMatrix{Bool}) -> Nothing

Give each asset of `keep` its capitalisation weight in the inverse variance component of the blend, and scale the other assets to the rest, in place.

[`cross_sectional_weights_blend`](@ref) normalised the inverse variance component over the assets outside `keep`. This step scales it to the share that those assets have in the capitalisation component. The two components then have the same sum over those assets, and their ratios are those of a universe without the assets of `keep`. An asset of `keep` has its capitalisation weight in both components, so the blend gives it that weight at each `lambda`. Each component sums to one, so such an asset also has the correct weight against a sibling in its level.

# Algorithm

 1. On `nothing`, change nothing.
 2. Take each observation that `ready` marks and that holds an asset of `keep`. An observation with no variance estimate keeps its capitalisation weights.
 3. Copy the entries of `Wm` at the assets of `keep` into `U`.
 4. Multiply the entries of `U` at the other assets by the sum of the entries of `Wm` at those assets.

# Arguments

  - `U`: Inverse variance component `observations × assets`, changed in place.
  - `Wm`: Capitalisation component `observations × assets`, normalised over the eligible assets.
  - `ready`: One entry per observation, `true` where the observation has a variance estimate.
  - `keep`: The answer of [`capitalisation_weight_mask`](@ref), `observations × assets`, or `nothing`.

# Returns

  - `nothing`.

# Related

  - [`cross_sectional_weights_blend`](@ref)
  - [`capitalisation_weight_mask`](@ref)
  - [`cross_sectional_median_cap!`](@ref)
"""
function cross_sectional_leave_out!(::MatNum, ::MatNum, ::AbstractVector{Bool},
                                    ::Nothing)::Nothing
    return nothing
end
function cross_sectional_leave_out!(U::MatNum, Wm::MatNum, ready::AbstractVector{Bool},
                                    keep::AbstractMatrix{Bool})::Nothing
    for t in findall(ready)
        m = keep[t, :]
        if any(m)
            w = view(Wm, t, :)
            U[t, m] = w[m]
            U[t, .!m] .*= sum(w[.!m])
        end
    end
    return nothing
end

export MarketCapWeights, BlendedInverseVarianceWeights, CapitalisationInverseVarianceFill,
       ZeroInverseVarianceFill
public AbstractCrossSectionalWeightsAlgorithm, AbstractInverseVarianceFillRule,
       capitalisation_weight_mask, cross_sectional_weights_initial,
       cross_sectional_weights_refine, needs_second_pass
