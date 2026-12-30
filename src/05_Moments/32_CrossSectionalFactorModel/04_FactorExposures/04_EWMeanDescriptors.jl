"""
    half_life_decay(half_life::Real, sym::Sym_Str = :half_life) -> Real

Convert a half-life in observations into an exponential decay factor.

A half-life is the number of observations after which a weight halves, and a decay factor is the number the recursion multiplies its state by. Each fixes the other. A named Descriptor takes the half-life, because a reader of a factor model knows that number.

# Arguments

  - `half_life`: The half-life, in observations.
  - `sym::Sym_Str`: Name that the `DomainError` gives the half-life. A constructor with two half-lives passes the keyword it reads.

# Validation

  - `0 < half_life < Inf`, for the half-life that `sym` names. Raises a `DomainError`.

# Returns

  - `decay::Real`: The decay factor `2^(-1 / half_life)`.

# Examples

```jldoctest
julia> PortfolioOptimisers.half_life_decay(1.0)
0.5

julia> PortfolioOptimisers.half_life_decay(2.0)
0.7071067811865476
```

# Related

  - [`half_life_min_obs`](@ref)
  - [`decay_half_life`](@ref)
  - [`ExpWeightedMean`](@ref)
  - [`ExpWeightedVolatility`](@ref)
"""
function half_life_decay(half_life::Real, sym::Sym_Str = :half_life)::Real
    assert_nonempty_gt0_finite_val(half_life, sym)
    return exp2(-inv(half_life))
end
"""
    half_life_min_obs(half_life::Real, sym::Sym_Str = :half_life) -> Int

Convert a half-life in observations into the warm-up of an exponentially weighted Descriptor.

By default the recursion divides by the total weight of the observations it read, so its first value is not biased toward zero, but it reads few observations. Every exponentially weighted Descriptor returns `NaN` for an asset until that asset has this many valid observations.

# Arguments

  - `half_life`: The half-life, in observations.
  - `sym::Sym_Str`: Name that the `DomainError` gives the half-life. A caller that takes the warm-up from its own argument passes that argument's name.

# Validation

  - `0 < half_life < Inf`, for the half-life that `sym` names. Raises a `DomainError`.

# Returns

  - `min_obs::Int`: The warm-up, `ceil(Int, half_life)`, and at least one.

# Examples

```jldoctest
julia> PortfolioOptimisers.half_life_min_obs(40.0)
40

julia> PortfolioOptimisers.half_life_min_obs(0.5)
1
```

# Related

  - [`half_life_decay`](@ref)
  - [`HalfLifeWarmup`](@ref)
  - [`ExpWeightedMean`](@ref)
  - [`ExpWeightedVolatility`](@ref)
"""
function half_life_min_obs(half_life::Real, sym::Sym_Str = :half_life)::Int
    assert_nonempty_gt0_finite_val(half_life, sym)
    return half_life_count(HalfLifeWarmup(; rounding = RoundUp), half_life)
end
"""
    assert_ew_decay(decay::Real) -> nothing

Check that an exponential decay factor lies strictly between zero and one.

A decay of one keeps the full weight of every past observation, and a decay at or below zero is not a weight. Each constructor of an exponentially weighted Descriptor runs the check once.

# Arguments

  - `decay`: The decay factor.

# Validation

  - `0 < decay < 1`. Raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`half_life_decay`](@ref)
  - [`ExpWeightedMean`](@ref)
  - [`ExpWeightedVolumeRatio`](@ref)
  - [`DaysToCover`](@ref)
"""
function assert_ew_decay(decay::Real)::Nothing
    @argcheck(zero(decay) < decay < one(decay),
              DomainError(decay,
                          "decay is the factor an exponentially weighted recursion multiplies its state by, so it must lie strictly between zero and one, got $decay"))
    return nothing
end
"""
    ew_mean_series(R::AbstractMatrix{<:Real}, amsk::AbstractMatrix{Bool}, decay::Real,
                   min_obs::Integer, debias::Option{<:AbstractZeroStartDebias}) -> Matrix{<:Real}

Run the exponentially weighted mean recursion down each column of a matrix.

This is the one recursion every exponentially weighted mean Descriptor shares, so the three archetypes of this file differ only in the matrix they build before they call it. Each asset carries its own state and its own count of valid observations. An active cell that is not finite advances neither. The state holds there, and the recursion neither restarts nor reads the cell as a zero. An inactive cell restarts the asset: its state and its count go back to zero, and the cell is not read. An asset that is delisted and listed again therefore starts a fresh recursion, as the variance of [`ExpWeightedVolatility`](@ref) and the regression of [`ExpWeightedBeta`](@ref) do.

# Mathematical definition

```math
\\begin{align}
S_{t,i} &= \\begin{cases} 0 & \\text{if asset } i \\text{ is inactive at } t \\\\ \\lambda S_{t-1,i} + (1 - \\lambda) y_{t,i} & \\text{if } y_{t,i} \\text{ is finite} \\\\ S_{t-1,i} & \\text{otherwise} \\end{cases}\\,, \\quad S_{0,i} = 0\\,, \\\\
n_{t,i} &= \\begin{cases} 0 & \\text{if asset } i \\text{ is inactive at } t \\\\ n_{t-1,i} + 1 & \\text{if } y_{t,i} \\text{ is finite} \\\\ n_{t-1,i} & \\text{otherwise} \\end{cases}\\,, \\quad n_{0,i} = 0\\,, \\\\
m_{t,i} &= \\begin{cases} S_{t,i} / \\left(1 - \\lambda^{n_{t,i}}\\right) & \\text{if } n_{t,i} \\geq \\texttt{min\\_obs} \\text{ under } \\texttt{ZeroStartDebias()} \\\\ S_{t,i} & \\text{if } n_{t,i} \\geq \\texttt{min\\_obs} \\text{ under } \\texttt{nothing} \\\\ \\mathrm{NaN} & \\text{otherwise} \\end{cases}\\,.
\\end{align}
```

The state starts at zero, so after ``n_{t,i}`` finite inputs it is ``1 - \\lambda^{n_{t,i}}`` times a weighted mean of those inputs whose weights sum to one. Under [`ZeroStartDebias`](@ref) the division removes that factor, so the first value of an asset is ``y_{t,i}``. Under `nothing` every value of an asset with a short history is shrunk toward zero, by one half after one half-life. [`ZeroStartDebias`](@ref) gives the reason for each form, and [`zero_start_mean`](@ref) reads the value out of the state.

Where:

  - ``y_{t,i}``: Input of the recursion for asset ``i`` at observation ``t``, the entry `R[t, i]`.
  - $(math_dict[:lambda_ew])
  - ``S_{t,i}``: State of the recursion of asset ``i`` after observation ``t``.
  - ``n_{t,i}``: Count of the finite inputs of asset ``i`` since observation ``1`` or since its last inactive observation, up to observation ``t``.
  - ``m_{t,i}``: Value of the series for asset ``i`` at observation ``t``.

# Arguments

  - `R`: The input, `observations × assets`.
  - `amsk`: The active mask, `observations × assets`.
  - `decay`: The decay factor.
  - `min_obs`: The warm-up, in valid observations per asset.
  - `debias`: The rule that reads the value out of the state, or `nothing` for the undivided state.

# Validation

  - The rule of [`ew_mean_series!`](@ref).

# Returns

  - `S::Matrix{<:Real}`: The series, `observations × assets`, `NaN` before the warm-up of an asset ends and where the asset is inactive.

# Examples

```jldoctest
julia> PortfolioOptimisers.ew_mean_series([1.0; 3.0; NaN; 5.0;;], trues(4, 1), 0.5, 1,
                                          ZeroStartDebias())
4×1 Matrix{Float64}:
 1.0
 2.3333333333333335
 2.3333333333333335
 3.857142857142857

julia> PortfolioOptimisers.ew_mean_series([1.0; 3.0; 4.0; 5.0;;], [true; false; true; true;;], 0.5,
                                          1, ZeroStartDebias())
4×1 Matrix{Float64}:
   1.0
 NaN
   4.0
   4.666666666666667
```

# Related

  - [`ExpWeightedMean`](@ref)
  - [`ExpWeightedVolumeRatio`](@ref)
  - [`DaysToCover`](@ref)
  - [`ew_mean_series!`](@ref)
"""
function ew_mean_series(R::AbstractMatrix{<:Real}, amsk::AbstractMatrix{Bool}, decay::Real,
                        min_obs::Integer,
                        debias::Option{<:AbstractZeroStartDebias})::Matrix{<:Real}
    st = ew_mean_state(nothing, R, decay, nothing)
    return ew_mean_series!(st.s, st.n, R, amsk, decay, min_obs, debias)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Runs the recursion of [`ew_mean_series`](@ref) down each column of a matrix from a given state, and leaves the state after the last row in `s` and `n`.

The batch call starts it from zeros, and a step of the carry fold from the state that [`ExpWeightedMeanState`](@ref) carries. Both run the same arithmetic in the same order, so a folded row equals the batch call to the last bit.

# Arguments

  - `s`: The state of the recursion of each asset, changed in place.
  - `n`: The count of the finite inputs of each asset, changed in place.
  - `R`: The input, `observations × assets`.
  - `amsk`: The active mask, `observations × assets`. An inactive cell sets the state and the count of its asset to zero.
  - `decay`: The decay factor.
  - `min_obs`: The warm-up, in valid observations per asset.
  - `debias`: The rule that reads the value out of the state through [`zero_start_mean`](@ref), or `nothing` for the undivided state.

# Validation

  - `size(R) == size(amsk)`. Raises a `DimensionMismatch`.

# Returns

  - `S::Matrix{<:Real}`: The series, `observations × assets`, `NaN` before the warm-up of an asset ends and where the asset is inactive.

# Related

  - [`ew_mean_series`](@ref)
  - [`ExpWeightedMeanState`](@ref)
"""
function ew_mean_series!(s::AbstractVector{<:Real}, n::AbstractVector{<:Integer},
                         R::AbstractMatrix{<:Real}, amsk::AbstractMatrix{Bool}, decay::Real,
                         min_obs::Integer,
                         debias::Option{<:AbstractZeroStartDebias})::Matrix{<:Real}
    @argcheck(size(R) == size(amsk),
              DimensionMismatch("the input of the recursion is observations × assets, so it must match the active mask, got size(R) = $(size(R)) and size(amsk) = $(size(amsk))"))
    Tf = eltype(R)
    S = fill(Tf(NaN), size(R))
    for i in axes(R, 2)
        si = s[i]
        ni = n[i]
        for t in axes(R, 1)
            r = R[t, i]
            if !amsk[t, i]
                si = zero(si)
                ni = 0
            elseif isfinite(r)
                si = decay * si + (one(Tf) - decay) * r
                ni += 1
            end
            if ni >= min_obs
                S[t, i] = zero_start_mean(debias, si, decay, ni)
            end
        end
        s[i] = si
        n[i] = ni
    end
    return S
end
"""
$(DocStringExtensions.TYPEDEF)

Exponentially weighted mean of the log returns, at every observation, with an optional skip.

This is the archetype of every momentum Descriptor. The skip separates a medium-term trend from the short-term reversal that follows it. At observation `t` the recursion reads the log return of observation `t - skip`, so the most recent `skip` observations never enter. The output is in log units, or in return units when `exponentiate` is set.

# Mathematical definition

```math
\\begin{align}
y_{t,i} &= \\begin{cases} \\log(1 + x_{t-s,\\,i}) & \\text{if } t > s \\text{ and asset } i \\text{ is active at every observation from } t - s \\text{ to } t \\\\ \\mathrm{NaN} & \\text{otherwise} \\end{cases}\\,, \\\\
S_{t,i} &= \\lambda S_{t-1,i} + (1 - \\lambda) y_{t,i}\\,, \\quad S_{0,i} = 0\\,, \\\\
\\bar{S}_{t,i} &= \\begin{cases} S_{t,i} / \\left(1 - \\lambda^{n_{t,i}}\\right) & \\text{under } \\texttt{debias = ZeroStartDebias()} \\\\ S_{t,i} & \\text{under } \\texttt{debias = nothing} \\end{cases}\\,, \\\\
d_{t,i} &= \\begin{cases} \\exp(\\bar{S}_{t,i}) - 1 & \\text{if } \\texttt{exponentiate} \\\\ \\bar{S}_{t,i} & \\text{otherwise} \\end{cases}\\,.
\\end{align}
```

The state moves only where ``y_{t,i}`` is finite, and holds everywhere else. The delay counts rows of the panel, not valid observations of the asset, so a gap in the returns of asset ``i`` reaches the recursion ``s`` rows later as a hold. An inactive observation restarts the recursion of asset ``i`` from zero, and the recursion after it reads no return of an observation at or before the inactive one. ``d_{t,i}`` is `NaN` until ``n_{t,i} \\geq \\texttt{min\\_obs}``, and where asset ``i`` is inactive. [`ew_mean_series`](@ref) states the hold, the restart, the count and the division in full.

Where:

  - ``d_{t,i}``: Descriptor of asset ``i`` at observation ``t``.
  - $(math_dict[:x_ti_ret])
  - ``y_{t,i}``: Input of the recursion for asset ``i`` at observation ``t``.
  - ``s``: `skip`, the delay in observations.
  - $(math_dict[:lambda_ew])
  - ``S_{t,i}``: State of the recursion of asset ``i`` after observation ``t``.
  - ``\\bar{S}_{t,i}``: Exponentially weighted mean of asset ``i`` after observation ``t``.
  - ``n_{t,i}``: Count of the finite inputs ``y`` of asset ``i`` up to observation ``t``.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExpWeightedMean(; decay::Real, min_obs::Integer, skip::Integer = 0,
           exponentiate::Bool = false,
           debias::Option{<:AbstractZeroStartDebias} = ZeroStartDebias(),
           cache::Option{<:AbstractPartialFitState} = nothing) -> ExpWeightedMean

Keywords correspond to the struct's fields. `decay` and `min_obs` take no default, because they depend on the data frequency. [`ExpWeightedMomentum`](@ref) states a half-life instead and converts it through [`half_life_decay`](@ref) and [`half_life_min_obs`](@ref).

## Validation

  - $(val_dict[:decay])
  - $(val_dict[:min_obs])
  - `skip >= 0`.

# Examples

```jldoctest
julia> ExpWeightedMean(; decay = 0.5, min_obs = 2)
ExpWeightedMean
         decay ┼ Float64: 0.5
       min_obs ┼ Int64: 2
          skip ┼ Int64: 0
  exponentiate ┼ Bool: false
        debias ┴ ZeroStartDebias()
```

# Related

  - [`AbstractDescriptorEstimator`](@ref)
  - [`descriptor`](@ref)
  - [`ExpWeightedMomentum`](@ref)
  - [`ew_mean_series`](@ref)
  - [`ExpWeightedVolatility`](@ref)
"""
@concrete struct ExpWeightedMean <: AbstractDescriptorEstimator
    """
    $(field_dict[:decay])
    """
    decay
    """
    $(field_dict[:min_obs])
    """
    min_obs
    """
    Number of the most recent observations the recursion does not read. A skip of zero reads the current return.
    """
    skip
    """
    Whether the Descriptor is in return units, `exp(S) - 1`, rather than in log units. The map from log units is increasing, so a cross-sectional ranking is the same either way.
    """
    exponentiate
    """
    $(field_dict[:zs_debias])
    """
    debias
    """
    $(field_dict[:ew_desc_cache])
    """
    cache
    function ExpWeightedMean(decay::Real, min_obs::Integer, skip::Integer,
                             exponentiate::Bool, debias::Option{<:AbstractZeroStartDebias},
                             cache::Option{<:AbstractPartialFitState})
        assert_ew_decay(decay)
        assert_nonempty_gt0_finite_val(min_obs, :min_obs)
        @argcheck(skip >= zero(skip),
                  DomainError(skip,
                              "skip is the number of the most recent observations the recursion does not read, so it cannot be negative, got $skip"))
        return new{typeof(decay), typeof(min_obs), typeof(skip), typeof(exponentiate),
                   typeof(debias), typeof(cache)}(decay, min_obs, skip, exponentiate,
                                                  debias, cache)
    end
end
function ExpWeightedMean(; decay::Real, min_obs::Integer, skip::Integer = 0,
                         exponentiate::Bool = false,
                         debias::Option{<:AbstractZeroStartDebias} = ZeroStartDebias(),
                         cache::Option{<:AbstractPartialFitState} = nothing)::ExpWeightedMean
    return ExpWeightedMean(decay, min_obs, skip, exponentiate, debias, cache)
end
"""
$(DocStringExtensions.TYPEDEF)

Exponentially weighted mean of a ratio of Panel Fields, at every observation.

This is the archetype of every liquidity Descriptor built from a daily ratio. A raw ratio of a volume to a share count, or of a return to a traded amount, spikes around an earnings date or an index rebalance, so the Descriptor smooths it rather than reading one observation. Each side of the ratio is a Panel Field, a weighted sum of Panel Fields, a product of Panel Fields, or the absolute returns.

# Mathematical definition

```math
\\begin{align}
q_{t,i} &= \\begin{cases} \\dfrac{a_{t,i}}{b_{t,i}} & \\text{if } b_{t,i} > 0 \\\\ \\mathrm{NaN} & \\text{otherwise} \\end{cases}\\,, \\\\
S_{t,i} &= \\lambda S_{t-1,i} + (1 - \\lambda) q_{t,i}\\,, \\quad S_{0,i} = 0\\,, \\\\
d_{t,i} &= S_{t,i} / \\left(1 - \\lambda^{n_{t,i}}\\right)\\,.
\\end{align}
```

The state moves only where ``q_{t,i}`` is finite, and holds everywhere else. A missing Panel Field on either side, and a denominator that is not strictly positive, both hold the state. A negative value of a Panel Field that `nonneg` names is a data error, so [`descriptor`](@ref) refuses it before the recursion starts. An inactive observation restarts the recursion of asset ``i`` from zero. ``d_{t,i}`` is `NaN` until ``n_{t,i} \\geq \\texttt{min\\_obs}``, and where asset ``i`` is inactive. [`ew_mean_series`](@ref) states the hold, the restart, the count and the division in full.

Where:

  - ``d_{t,i}``: Descriptor of asset ``i`` at observation ``t``.
  - ``a_{t,i}``: The numerator of asset ``i`` at observation ``t``.
  - ``b_{t,i}``: The denominator of asset ``i`` at observation ``t``.
  - ``q_{t,i}``: The ratio of asset ``i`` at observation ``t``.
  - $(math_dict[:lambda_ew])
  - ``S_{t,i}``: State of the recursion of asset ``i`` after observation ``t``.
  - ``n_{t,i}``: Count of the finite ratios ``q`` of asset ``i`` up to observation ``t``.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExpWeightedVolumeRatio(;
        num::Option{<:PanelTermType},
        den::Option{<:PanelTermType},
        nonneg::Option{<:VecStr} = nothing,
        gt0::Option{<:VecStr} = nothing,
        decay::Real,
        min_obs::Integer,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> ExpWeightedVolumeRatio

Keywords correspond to the struct's fields. `decay` and `min_obs` take no default, because they depend on the data frequency. [`ExpWeightedShareTurnover`](@ref) and [`ExpWeightedAmihudIlliquidity`](@ref) state a half-life instead. `nonneg` is `nothing` by default, because a side that combines Panel Fields, such as `["adj_volume" => 1, "short_interest" => -1]`, can be negative by design, and `gt0` is `nothing` for the same reason. The two presets name every Panel Field they read, and put a share count or a price in `gt0`.

## Validation

  - The rules of [`assert_panel_terms`](@ref) for `num` and for `den`.
  - Every name in `nonneg` and in `gt0` is a Panel Field that `num` or `den` reads, see [`assert_panel_guard_names`](@ref).
  - $(val_dict[:decay])
  - $(val_dict[:min_obs])

# Examples

```jldoctest
julia> ExpWeightedVolumeRatio(; num = "adj_volume", den = "adj_shares_outstanding", decay = 0.5,
                              min_obs = 2)
ExpWeightedVolumeRatio
      num ┼ String: "adj_volume"
      den ┼ String: "adj_shares_outstanding"
   nonneg ┼ nothing
      gt0 ┼ nothing
    decay ┼ Float64: 0.5
  min_obs ┴ Int64: 2
```

# Related

  - [`AbstractDescriptorEstimator`](@ref)
  - [`descriptor`](@ref)
  - [`ExpWeightedShareTurnover`](@ref)
  - [`ExpWeightedAmihudIlliquidity`](@ref)
  - [`descriptor_field_values`](@ref)
  - [`DaysToCover`](@ref)
"""
@concrete struct ExpWeightedVolumeRatio <: AbstractDescriptorEstimator
    """
    The numerator, in one of four forms: `nothing` for the absolute returns, the name of one Panel Field, a vector of `name => coefficient` pairs read as their sum, or a vector of names read as their product.
    """
    num
    """
    The denominator, in the same forms. The ratio is `NaN` wherever it is not strictly positive.
    """
    den
    """
    $(field_dict[:nonneg_pnl])
    """
    nonneg
    """
    $(field_dict[:gt0_pnl])
    """
    gt0
    """
    $(field_dict[:decay])
    """
    decay
    """
    $(field_dict[:min_obs])
    """
    min_obs
    """
    $(field_dict[:ew_desc_cache])
    """
    cache
    function ExpWeightedVolumeRatio(num::Option{<:PanelTermType},
                                    den::Option{<:PanelTermType}, nonneg::Option{<:VecStr},
                                    gt0::Option{<:VecStr}, decay::Real, min_obs::Integer,
                                    cache::Option{<:AbstractPartialFitState})
        assert_panel_terms(num, :num)
        assert_panel_terms(den, :den)
        known = vcat(panel_term_names(num), panel_term_names(den))
        assert_panel_guard_names(nonneg, known, :nonneg)
        assert_panel_guard_names(gt0, known, :gt0)
        assert_ew_decay(decay)
        assert_nonempty_gt0_finite_val(min_obs, :min_obs)
        return new{typeof(num), typeof(den), typeof(nonneg), typeof(gt0), typeof(decay),
                   typeof(min_obs), typeof(cache)}(num, den, nonneg, gt0, decay, min_obs,
                                                   cache)
    end
end
function ExpWeightedVolumeRatio(; num::Option{<:PanelTermType},
                                den::Option{<:PanelTermType},
                                nonneg::Option{<:VecStr} = nothing,
                                gt0::Option{<:VecStr} = nothing, decay::Real,
                                min_obs::Integer,
                                cache::Option{<:AbstractPartialFitState} = nothing)::ExpWeightedVolumeRatio
    return ExpWeightedVolumeRatio(num, den, nonneg, gt0, decay, min_obs, cache)
end
"""
$(DocStringExtensions.TYPEDEF)

Ratio of a Panel Field to the exponentially weighted mean of a second one, at every observation.

The days to cover of a short position is the shares held short divided by a smoothed daily volume, so it measures how many days of ordinary trading it would take to buy the position back. [`ExpWeightedVolumeRatio`](@ref) smooths the ratio. This archetype smooths the denominator alone and forms the ratio at the current observation, so the Descriptor shows the full change in the short interest at the observation where it happens. Only a strictly positive value of the denominator advances the recursion.

# Mathematical definition

```math
\\begin{align}
V_{t,i} &= \\begin{cases} \\lambda V_{t-1,i} + (1 - \\lambda) b_{t,i} & \\text{if } b_{t,i} > 0 \\\\ V_{t-1,i} & \\text{otherwise} \\end{cases}\\,, \\quad V_{0,i} = 0\\,, \\\\
\\bar{V}_{t,i} &= V_{t,i} / \\left(1 - \\lambda^{n_{t,i}}\\right)\\,, \\\\
d_{t,i} &= \\begin{cases} \\dfrac{a_{t,i}}{\\bar{V}_{t,i}} & \\text{if } \\bar{V}_{t,i} > 0 \\\\ \\mathrm{NaN} & \\text{otherwise} \\end{cases}\\,.
\\end{align}
```

The volume is in the denominator, so without the division by ``1 - \\lambda^{n_{t,i}}`` the days to cover of an asset with a short history would be too large, by about two after one half-life.

A zero or a missing volume holds the state and does not count toward the warm-up. A missing short interest gives a `NaN` Descriptor at that observation, and the state of the volume moves all the same. A negative short interest or a negative volume is a data error, so [`descriptor`](@ref) refuses it before the recursion starts, for every Panel Field that `nonneg` names. With `nonneg = nothing`, a negative volume holds the state, and a negative short interest gives a negative Descriptor. An inactive observation restarts the recursion of the volume of asset ``i`` from zero. ``d_{t,i}`` is `NaN` until ``n_{t,i} \\geq \\texttt{min\\_obs}``, and where asset ``i`` is inactive.

Where:

  - ``d_{t,i}``: Descriptor of asset ``i`` at observation ``t``.
  - ``a_{t,i}``: Value of the Panel Field `num` for asset ``i`` at observation ``t``.
  - ``b_{t,i}``: Value of the Panel Field `den` for asset ``i`` at observation ``t``.
  - $(math_dict[:lambda_ew])
  - ``V_{t,i}``: State of the recursion of the denominator of asset ``i`` after observation ``t``.
  - ``\\bar{V}_{t,i}``: Smoothed denominator of asset ``i`` after observation ``t``.
  - ``n_{t,i}``: Count of the strictly positive values ``b`` of asset ``i`` up to observation ``t``.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DaysToCover(; num::AbstractString = "short_interest",
                den::AbstractString = "adj_volume",
                nonneg::Option{<:VecStr} = [num, den], half_life::Real = 21.0,
                decay::Real = half_life_decay(half_life),
                min_obs::Integer = half_life_min_obs(half_life),
                cache::Option{<:AbstractPartialFitState} = nothing) -> DaysToCover

`num`, `den`, `nonneg`, `decay`, `min_obs` and `cache` correspond to the struct's fields. `half_life` is not a field. It fixes the defaults of `decay` and `min_obs`, and the constructor keeps a `decay` or a `min_obs` that the caller passes as it is. The default half-life of `21` is about one month of daily observations. `nonneg` names both Panel Fields by default, because neither a short interest nor a volume can be negative.

## Validation

  - `!isempty(num)` and `!isempty(den)`.
  - Every name in `nonneg` is `num` or `den`, see [`assert_panel_guard_names`](@ref).
  - $(val_dict[:decay])
  - $(val_dict[:min_obs])
  - `0 < half_life < Inf`, where it fixes a default. Raises a `DomainError`.

# Examples

```jldoctest
julia> DaysToCover(; half_life = 2)
DaysToCover
      num ┼ String: "short_interest"
      den ┼ String: "adj_volume"
   nonneg ┼ Vector{String}: ["short_interest", "adj_volume"]
    decay ┼ Float64: 0.7071067811865476
  min_obs ┴ Int64: 2
```

# Related

  - [`AbstractDescriptorEstimator`](@ref)
  - [`descriptor`](@ref)
  - [`ExpWeightedVolumeRatio`](@ref)
  - [`ew_mean_series`](@ref)
"""
@concrete struct DaysToCover <: AbstractDescriptorEstimator
    """
    Name of the Panel Field the ratio divides, the number of shares held short.
    """
    num
    """
    Name of the Panel Field the recursion smooths, the traded volume. Only a strictly positive value advances it.
    """
    den
    """
    $(field_dict[:nonneg_pnl]) $(val_dict[:computed_default])
    """
    nonneg
    """
    $(field_dict[:decay])
    """
    decay
    """
    $(field_dict[:min_obs]) $(val_dict[:computed_default])
    """
    min_obs
    """
    $(field_dict[:ew_desc_cache])
    """
    cache
    function DaysToCover(num::AbstractString, den::AbstractString, nonneg::Option{<:VecStr},
                         decay::Real, min_obs::Integer,
                         cache::Option{<:AbstractPartialFitState})
        assert_panel_terms(num, :num)
        assert_panel_terms(den, :den)
        assert_panel_guard_names(nonneg, [String(num), String(den)], :nonneg)
        assert_ew_decay(decay)
        assert_nonempty_gt0_finite_val(min_obs, :min_obs)
        return new{typeof(num), typeof(den), typeof(nonneg), typeof(decay), typeof(min_obs),
                   typeof(cache)}(num, den, nonneg, decay, min_obs, cache)
    end
end
function DaysToCover(; num::AbstractString = "short_interest",
                     den::AbstractString = "adj_volume",
                     nonneg::Option{<:VecStr} = [num, den], half_life::Real = 21.0,
                     decay::Real = half_life_decay(half_life),
                     min_obs::Integer = half_life_min_obs(half_life),
                     cache::Option{<:AbstractPartialFitState} = nothing)::DaysToCover
    return DaysToCover(num, den, nonneg, decay, min_obs, cache)
end
"""
    descriptor(de::ExpWeightedMean, rd::ReturnsResult) -> Matrix{<:Real}
    descriptor(de::ExpWeightedVolumeRatio, rd::ReturnsResult) -> Matrix{<:Real}
    descriptor(de::DaysToCover, rd::ReturnsResult) -> Matrix{<:Real}

Compute an exponentially weighted mean Descriptor from a [`ReturnsResult`](@ref).

Each of the three archetypes builds one `observations × assets` matrix and runs it through [`ew_mean_series`](@ref). [`descriptor_active_fill!`](@ref) then writes `NaN` into the inactive cells. An asset that is listed but has no value at an observation holds its state there, so a gap in the data neither restarts the recursion nor enters it as a zero. An inactive observation restarts the recursion of its asset, because the active mask of the Asset Panel passes into [`ew_mean_series`](@ref).

# Algorithm

The method that Julia selects is the algorithm.

 1. [`ExpWeightedMean`](@ref): check the returns through [`assert_log_returns`](@ref), then run the recursion over `log1p(rd.X)` delayed by `skip` observations. The first `skip` rows have no input, and neither has a row whose delay window, from `t - skip` to `t`, holds an inactive observation of the asset. Take `expm1` of the series when `exponentiate` is set.
 2. [`ExpWeightedVolumeRatio`](@ref): check the `nonneg` and `gt0` guards through [`assert_panel_field_sign`](@ref), read both sides through [`descriptor_field_values`](@ref), divide them through [`positive_divide`](@ref), and run the recursion over the ratio.
 3. [`DaysToCover`](@ref): check the `nonneg` guard through [`assert_panel_field_sign`](@ref), run the recursion over the denominator's Panel Field, with every value that is not strictly positive read as a `NaN`, then divide the numerator's Panel Field by the series through [`positive_divide`](@ref).

Every method then writes `NaN` into the inactive cells.

# Arguments

  - `de`: Descriptor Estimator.
  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.

# Validation

  - `rd.pnl` is an [`AssetPanel`](@ref). Raises an [`IsNothingError`](@ref).
  - The rules of [`descriptor_field_values`](@ref) for every Panel Field the estimator names.
  - The rule of [`assert_log_returns`](@ref) for an [`ExpWeightedMean`](@ref).
  - The rule of [`assert_panel_field_sign`](@ref) for the `nonneg` guard of an [`ExpWeightedVolumeRatio`](@ref) or a [`DaysToCover`](@ref), and for the `gt0` guard of an [`ExpWeightedVolumeRatio`](@ref).

# Returns

  - `D::Matrix{<:Real}`: The Descriptor, `observations × assets`.

# Examples

```jldoctest
julia> pnl = asset_panel([NumericPanelInput(; name = "adj_volume",
                                            vals = [10.0 20.0; 30.0 40.0; 50.0 60.0]),
                          NumericPanelInput(; name = "adj_shares_outstanding",
                                            vals = [100.0 100.0; 100.0 200.0;
                                                    100.0 200.0])]; amsk = trues(3, 2),
                         emsk = trues(3, 2));

julia> rd = ReturnsResult(; nx = ["A", "B"], X = [0.1 0.2; -0.1 0.0; 0.05 0.05], pnl = pnl);

julia> descriptor(ExpWeightedMean(; decay = 0.5, min_obs = 1), rd)
3×2 Matrix{Float64}:
  0.0953102  0.182322
 -0.0384703  0.0607739
  0.0113928  0.053926

julia> descriptor(ExpWeightedVolumeRatio(; num = "adj_volume", den = "adj_shares_outstanding",
                                         decay = 0.5, min_obs = 1), rd)
3×2 Matrix{Float64}:
 0.1       0.2
 0.233333  0.2
 0.385714  0.257143
```

# Related

  - [`AbstractDescriptorEstimator`](@ref)
  - [`ExpWeightedMean`](@ref)
  - [`ExpWeightedVolumeRatio`](@ref)
  - [`DaysToCover`](@ref)
  - [`ew_mean_series`](@ref)
  - [`descriptor_active_fill!`](@ref)
"""
function descriptor(de::ExpWeightedMean, rd::ReturnsResult)::Matrix{<:Real}
    pnl = descriptor_asset_panel(rd)
    X = rd.X
    assert_log_returns(X)
    Tf = eltype(X)
    R = fill(Tf(NaN), size(X))
    skip = de.skip
    amsk = pnl.amsk
    for i in axes(X, 2)
        # The last inactive observation of the asset, so the delay reads no return before
        # its restart.
        off = 0
        for t in axes(X, 1)
            if !amsk[t, i]
                off = t
            end
            if t - skip > off
                R[t, i] = log1p(X[t - skip, i])
            end
        end
    end
    S = ew_mean_series(R, amsk, de.decay, de.min_obs, de.debias)
    D = de.exponentiate ? expm1.(S) : S
    descriptor_active_fill!(D, pnl)
    return D
end
function descriptor(de::ExpWeightedVolumeRatio, rd::ReturnsResult)::Matrix{<:Real}
    return ew_mean_fold(de, rd, nothing).D
end
function descriptor(de::DaysToCover, rd::ReturnsResult)::Matrix{<:Real}
    return ew_mean_fold(de, rd, nothing).D
end
"""
$(DocStringExtensions.TYPEDEF)

The carried state of the exponentially weighted mean recursion of an [`ExpWeightedMean`](@ref), an [`ExpWeightedVolumeRatio`](@ref) or a [`DaysToCover`](@ref), after the observations that it folded.

The state holds the value and the count of [`ew_mean_series`](@ref) for each asset. The recursion of an [`ExpWeightedMean`](@ref) reads the log return of the observation `skip` rows back, so its state also holds the log returns of the last `skip + 1` observations in a ring buffer.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExpWeightedMeanState(; s::AbstractVector{<:Real}, n::AbstractVector{<:Integer},
                buf::Option{<:DataStructures.CircularBuffer{<:AbstractVector{<:Real}}} = nothing) -> ExpWeightedMeanState

Keywords correspond to the struct's fields.

## Validation

  - `s` and `n` hold the same number of assets. A `DimensionMismatch` is thrown otherwise.

# Related

  - [`ew_mean_series!`](@ref)
  - [`ew_mean_fold`](@ref)
  - [`descriptor_step`](@ref)
"""
@concrete struct ExpWeightedMeanState <: AbstractPartialFitState
    """
    The state of the recursion of each asset.
    """
    s
    """
    The count of the finite inputs of each asset.
    """
    n
    """
    The log returns of the last `skip + 1` observations, one row vector per observation, oldest first, for an [`ExpWeightedMean`](@ref), or `nothing`.
    """
    buf
    function ExpWeightedMeanState(s::AbstractVector{<:Real}, n::AbstractVector{<:Integer},
                                  buf::Option{<:DataStructures.CircularBuffer{<:AbstractVector{<:Real}}})
        @argcheck(length(s) == length(n),
                  DimensionMismatch("the state and the count of an ExpWeightedMeanState hold one entry per asset, got $(length(s)) and $(length(n))"))
        return new{typeof(s), typeof(n), typeof(buf)}(s, n, buf)
    end
end
function ExpWeightedMeanState(; s::AbstractVector{<:Real}, n::AbstractVector{<:Integer},
                              buf::Option{<:DataStructures.CircularBuffer{<:AbstractVector{<:Real}}} = nothing)::ExpWeightedMeanState
    return ExpWeightedMeanState(s, n, buf)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses to merge two [`ExpWeightedMeanState`](@ref): the recursion of the second block starts from the state after the first one, so two states fitted on disjoint blocks do not give the state of their union to the last bit.

# Validation

  - Always throws an `ArgumentError`.

# Related

  - [`ExpWeightedMeanState`](@ref)
  - [`partial_fit!`](@ref)
"""
function merge_states(::ExpWeightedMeanState, ::ExpWeightedMeanState)
    return throw(ArgumentError("an ExpWeightedMeanState cannot merge two states fitted on disjoint blocks: the recursion of the second block starts from the state after the first one. Fold the second block into the state of the first with partial_fit!."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Copies an [`ExpWeightedMeanState`](@ref), so that the copy shares no vector and no row with the original.

# Arguments

  - `x`: The state to copy.

# Returns

  - `state::ExpWeightedMeanState`: A new state, equal to `x`.

# Related

  - [`ExpWeightedMeanState`](@ref)
"""
function Base.copy(x::ExpWeightedMeanState)
    return ExpWeightedMeanState(copy(x.s), copy(x.n), ew_state_buffer(copy, x.buf))
end
"""
    ew_state_buffer(::Any, ::Nothing)
    ew_state_buffer(f, cb::DataStructures.CircularBuffer)
    ew_state_buffer(::Type{T}, cap::Integer) where {T}

Returns the ring buffer of an [`ExpWeightedMeanState`](@ref): `nothing` for a state with no ring, a new ring of the rows of `cb` with `f` applied to each row, or an empty ring of `cap` row vectors of element type `T`.

`copy` copies the rows, and a step of the carry fold takes them as they are with `identity`, because a step pushes new rows and changes no carried one.

# Arguments

  - `f`: The function applied to each row, or the element type `T` of a new ring.
  - `cb`: The ring to copy, or `nothing`.
  - `cap`: The capacity of a new ring, or `nothing` for no ring.

# Returns

  - `cb::Option{<:DataStructures.CircularBuffer}`: The ring, or `nothing`.

# Related

  - [`ExpWeightedMeanState`](@ref)
  - [`rolling_state_buffer`](@ref)
"""
function ew_state_buffer(::Any, ::Nothing)::Nothing
    return nothing
end
function ew_state_buffer(f, cb::DataStructures.CircularBuffer)
    return rolling_state_buffer(f, cb)
end
function ew_state_buffer(::Type{T}, cap::Integer) where {T}
    return DataStructures.CircularBuffer{Vector{T}}(cap)
end
"""
    ew_mean_state(::Nothing, X::AbstractMatrix{<:Real}, decay::Real, cap::Option{<:Integer})
    ew_mean_state(st::ExpWeightedMeanState, X::AbstractMatrix{<:Real}, ::Real, ::Option{<:Integer})

Returns the state that a fold of the exponentially weighted mean recursion starts from: a new state at zero for no carried state, or a copy of the carried state.

The value of a new state takes the type of the input and the decay, as the batch recursion of [`ew_mean_series`](@ref) does, and a new state holds a ring of `cap` rows when `cap` is an integer. A copy copies the value and the count, and takes the rows of the ring as they are, so a step leaves the carried state as it was.

# Arguments

  - `st`: The carried state, or `nothing`.
  - `X`: The input of the step, `observations × assets`. Its element type sets the type of a new state.
  - `decay`: The decay factor.
  - `cap`: The capacity of the ring of a new state, or `nothing` for no ring.

# Validation

  - A carried state holds the assets of `X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `st::ExpWeightedMeanState`: The state to fold into.

# Related

  - [`ExpWeightedMeanState`](@ref)
  - [`ew_mean_fold`](@ref)
"""
function ew_mean_state(::Nothing, X::AbstractMatrix{<:Real}, decay::Real,
                       cap::Option{<:Integer})::ExpWeightedMeanState
    Tf = eltype(X)
    N = size(X, 2)
    return ExpWeightedMeanState(zeros(promote_type(Tf, typeof(decay)), N), zeros(Int, N),
                                ew_state_buffer(Tf, cap))
end
function ew_mean_state(st::ExpWeightedMeanState, X::AbstractMatrix{<:Real}, ::Real,
                       ::Option{<:Integer})::ExpWeightedMeanState
    @argcheck(length(st.s) == size(X, 2),
              DimensionMismatch("the state of this exponentially weighted Descriptor carries $(length(st.s)) assets, and the step brings $(size(X, 2))"))
    return ExpWeightedMeanState(copy(st.s), copy(st.n), ew_state_buffer(identity, st.buf))
end
"""
    ew_mean_delayed!(buf::DataStructures.CircularBuffer{<:AbstractVector{<:Real}},
                     X::AbstractMatrix{<:Real}, amsk::AbstractMatrix{Bool})
    ew_mean_delayed!(::Nothing, ::AbstractMatrix{<:Real}, ::AbstractMatrix{Bool})

Pushes the log return of each observation of a matrix into the ring of an [`ExpWeightedMeanState`](@ref), and returns the input of the recursion of an [`ExpWeightedMean`](@ref) at each observation: the log return of the observation `skip` rows back, the oldest row of a full ring, or `NaN` while the ring is not full.

An observation where an asset is inactive writes `NaN` into the column of that asset in every row of the ring, so the recursion that restarts there reads no return of an observation at or before it. A row of the ring can be a row of the carried state, so the function replaces such a row with a cleared copy and changes no carried row. It copies only a row that holds a value of an inactive asset, so an asset that stays inactive costs no copy of the ring after its first inactive observation. The batch call [`descriptor`](@ref) reads the same `log1p` of the same return under the same rule, so the input equals the one of the batch call.

# Arguments

  - `buf`: The ring of `skip + 1` rows, changed in place, or `nothing`.
  - `X`: The returns of the new observations, `observations × assets`.
  - `amsk`: The active mask of the new observations, `observations × assets`.

# Validation

  - `buf` is a ring. A state with no ring is the state of an [`ExpWeightedVolumeRatio`](@ref) or of a [`DaysToCover`](@ref), and an `ArgumentError` is thrown.

# Returns

  - `R::Matrix{<:Real}`: The input of the recursion, `observations × assets`.

# Related

  - [`ExpWeightedMeanState`](@ref)
  - [`ew_mean_fold`](@ref)
"""
function ew_mean_delayed!(buf::DataStructures.CircularBuffer{<:AbstractVector{<:Real}},
                          X::AbstractMatrix{<:Real},
                          amsk::AbstractMatrix{Bool})::Matrix{<:Real}
    nan = eltype(eltype(buf))(NaN)
    R = fill(nan, size(X))
    for t in axes(X, 1)
        push!(buf, log1p.(view(X, t, :)))
        act = view(amsk, t, :)
        if !all(act)
            off = findall(!, act)
            # The newest row is a new vector, so it is cleared in place.
            buf[end][off] .= nan
            # A new row, because a ring row can be a row of the carried state. A row that an
            # earlier observation cleared is kept.
            for k in findall(r -> any(!isnan, view(r, off)), buf)
                buf[k] = ifelse.(act, buf[k], nan)
            end
        end
        if DataStructures.isfull(buf)
            R[t, :] = buf[1]
        end
    end
    return R
end
function ew_mean_delayed!(::Nothing, ::AbstractMatrix{<:Real}, ::AbstractMatrix{Bool})
    return throw(ArgumentError("the state of this ExpWeightedMean holds no ring of log returns, so it is the state of an ExpWeightedVolumeRatio or of a DaysToCover. An ExpWeightedMean folds from its own state, or from no state."))
end
"""
    ew_mean_fold(de::ExpWeightedMean, rd::ReturnsResult, cache::Option{<:ExpWeightedMeanState})
    ew_mean_fold(de::ExpWeightedVolumeRatio, rd::ReturnsResult, cache::Option{<:ExpWeightedMeanState})
    ew_mean_fold(de::DaysToCover, rd::ReturnsResult, cache::Option{<:ExpWeightedMeanState})

Folds the observations of a [`ReturnsResult`](@ref) into the exponentially weighted mean recursion of a Descriptor from a state, and returns the state after them and the Descriptor of each observation.

The batch call [`descriptor`](@ref) of an [`ExpWeightedVolumeRatio`](@ref) and of a [`DaysToCover`](@ref) is this function from no state, so a step equals the batch call by construction. The batch call of an [`ExpWeightedMean`](@ref) delays the log returns as a matrix, and this function delays them through the ring of the state with [`ew_mean_delayed!`](@ref). Both read the same values.

# Algorithm

 1. Check the data and build the input of the recursion as [`descriptor`](@ref) does.
 2. Take the state with [`ew_mean_state`](@ref), and run the recursion from it with [`ew_mean_series!`](@ref).
 3. Write `NaN` where an observation is inactive, with [`descriptor_active_fill!`](@ref).

# Arguments

  - `de`: Descriptor Estimator.
  - $(arg_dict[:rd]) It must carry an Asset Panel in `rd.pnl`.
  - `cache`: The carried state, or `nothing` for the first observation.

# Validation

  - The rules of [`descriptor`](@ref) and of [`ew_mean_state`](@ref).

# Returns

  - `fold::DescriptorFold`: `st`, the state after the observations, and `D`, the Descriptor of each observation, `observations × assets`.

# Related

  - [`descriptor_step`](@ref)
  - [`ExpWeightedMeanState`](@ref)
"""
function ew_mean_fold(de::ExpWeightedMean, rd::ReturnsResult,
                      cache::Option{<:ExpWeightedMeanState})
    pnl = descriptor_asset_panel(rd)
    X = rd.X
    assert_log_returns(X)
    amsk = pnl.amsk
    st = ew_mean_state(cache, X, de.decay, de.skip + 1)
    S = ew_mean_series!(st.s, st.n, ew_mean_delayed!(st.buf, X, amsk), amsk, de.decay,
                        de.min_obs, de.debias)
    D = de.exponentiate ? expm1.(S) : S
    descriptor_active_fill!(D, pnl)
    return DescriptorFold(st, D)
end
function ew_mean_fold(de::ExpWeightedVolumeRatio, rd::ReturnsResult,
                      cache::Option{<:ExpWeightedMeanState})
    pnl = descriptor_asset_panel(rd)
    assert_panel_field_sign(rd, de.nonneg, false)
    assert_panel_field_sign(rd, de.gt0, true)
    Q = positive_divide.(descriptor_field_values(rd, de.num),
                         descriptor_field_values(rd, de.den))
    st = ew_mean_state(cache, Q, de.decay, nothing)
    D = ew_mean_series!(st.s, st.n, Q, pnl.amsk, de.decay, de.min_obs, ZeroStartDebias())
    descriptor_active_fill!(D, pnl)
    return DescriptorFold(st, D)
end
function ew_mean_fold(de::DaysToCover, rd::ReturnsResult,
                      cache::Option{<:ExpWeightedMeanState})
    pnl = descriptor_asset_panel(rd)
    assert_panel_field_sign(rd, de.nonneg, false)
    A = descriptor_field_values(rd, de.num)
    B = descriptor_field_values(rd, de.den)
    Tf = eltype(B)
    V = [b > zero(b) ? b : Tf(NaN) for b in B]
    st = ew_mean_state(cache, V, de.decay, nothing)
    D = positive_divide.(A,
                         ew_mean_series!(st.s, st.n, V, pnl.amsk, de.decay, de.min_obs,
                                         ZeroStartDebias()))
    descriptor_active_fill!(D, pnl)
    return DescriptorFold(st, D)
end
"""
    descriptor_step(de::Union{ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover}, rd::ReturnsResult)

Folds the observations of a [`ReturnsResult`](@ref) into the carried state of an exponentially weighted mean Descriptor, and returns the Descriptor of each one.

The Descriptor of an observation equals the one of the batch call [`descriptor`](@ref) over every observation that the state folded and the observations before it, to the last bit, because the state runs the recursion with the same arithmetic from the same first observation, as [`ew_mean_fold`](@ref) states. The step copies the state, so the estimator it gets keeps its state.

# Arguments

  - `de`: The estimator, with or without a state.
  - $(arg_dict[:rd]) It holds the new observations alone.

# Validation

  - The rules of [`ew_mean_fold`](@ref).

# Returns

  - `step::DescriptorStepResult`: `de`, the estimator with the state after the observations in `cache`, and `D`, the Descriptor of each observation, `observations × assets`.

# Related

  - [`ExpWeightedMeanState`](@ref)
  - [`partial_fit!`](@ref)
  - [`descriptor_carry`](@ref)
"""
function descriptor_step(de::Union{ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover},
                         rd::ReturnsResult)
    (; st, D) = ew_mean_fold(de, rd, de.cache)
    return DescriptorStepResult(rebuild_struct(de, (; cache = st)), D)
end
"""
    partial_fit!(de::Union{ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover}, rd::ReturnsResult)

Folds the observations of a [`ReturnsResult`](@ref) into the carried state of an exponentially weighted mean Descriptor, and returns the estimator with the state after them in `cache`. [`descriptor_step`](@ref) states the fold, and also returns the Descriptor of each observation.

# Arguments

  - `de`: The estimator, with no state or with its state.
  - $(arg_dict[:rd]) It holds the new observations alone.

# Validation

  - The rules of [`descriptor_step`](@ref).

# Returns

  - `de::Union{ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover}`: The estimator, with its `cache` field set to the state after the observations.

# Related

  - [`descriptor_step`](@ref)
  - [`ExpWeightedMeanState`](@ref)
"""
function partial_fit!(de::Union{ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover},
                      rd::ReturnsResult)
    return descriptor_step(de, rd).de
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of an [`ExpWeightedMean`](@ref), an [`ExpWeightedVolumeRatio`](@ref) or a [`DaysToCover`](@ref) except `cache`.

The state a `cache` holds is the running detail of an incremental fit, not the configuration a reader looks the type up for, and it prints under the estimator at every site that renders one, such as a [`CompositeExposure`](@ref). Set `set_show_nothing_fields!(:ExpWeightedMean, true)` to render it.

# Arguments

  - `de`: The estimator.

# Returns

  - `fields::Tuple`: The field names to render, every field name but `:cache`.

# Related

  - [`ExpWeightedMean`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(de::Union{ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover})
    return filter(!=(:cache), fieldnames(typeof(de)))
end
"""
    ExpWeightedMomentum(; half_life::Real = 87.0, skip::Integer = 21,
               exponentiate::Bool = false,
               decay::Real = half_life_decay(half_life),
               min_obs::Integer = half_life_min_obs(half_life),
               debias::Option{<:AbstractZeroStartDebias} = ZeroStartDebias()) -> ExpWeightedMean

Exponentially weighted mean of the log returns of the past year, less the past month.

The value is the recursion of [`ExpWeightedMean`](@ref) over `log1p(r)` delayed by `skip` observations. A stock that has risen over the medium term tends to keep rising, and the skip drops the most recent month, where the opposite holds. The default half-life of `87` weights about as far back as a window of `252` daily observations.

# Arguments

  - `half_life`: Half-life of the recursion, in observations. It fixes the defaults of `decay` and `min_obs`.
  - `skip`: Number of the most recent observations the recursion does not read. `21` is about one month of daily observations.
  - `exponentiate`: Whether the Descriptor is in return units.
  - `decay`: Decay factor of the recursion.
  - `min_obs`: Warm-up, in valid observations per asset.
  - `debias`: How the momentum is read out of the state of the recursion. [`ZeroStartDebias`](@ref), the default, divides the state by the sum of its weights. `nothing` keeps the undivided state, which shrinks the momentum of an asset with a short history toward zero, the neutral value of a momentum.

# Validation

  - The rules of [`ExpWeightedMean`](@ref).
  - `0 < half_life < Inf`, where it fixes a default. Raises a `DomainError`.

# Returns

  - `de::ExpWeightedMean`: The estimator, with the half-life and the skip fixed.

# Examples

```jldoctest
julia> ExpWeightedMomentum(; half_life = 5)
ExpWeightedMean
         decay ┼ Float64: 0.8705505632961241
       min_obs ┼ Int64: 5
          skip ┼ Int64: 21
  exponentiate ┼ Bool: false
        debias ┴ ZeroStartDebias()
```

# Related

  - [`ExpWeightedMean`](@ref)
  - [`descriptor`](@ref)
  - [`half_life_decay`](@ref)
  - [`ExpWeightedVolatility`](@ref)
"""
function ExpWeightedMomentum(; half_life::Real = 87.0, skip::Integer = 21,
                             exponentiate::Bool = false,
                             decay::Real = half_life_decay(half_life),
                             min_obs::Integer = half_life_min_obs(half_life),
                             debias::Option{<:AbstractZeroStartDebias} = ZeroStartDebias())::ExpWeightedMean
    return ExpWeightedMean(; decay = decay, min_obs = min_obs, skip = skip,
                           exponentiate = exponentiate, debias = debias)
end
"""
    ExpWeightedShareTurnover(; num::AbstractString = "adj_volume",
                    den::AbstractString = "adj_shares_outstanding",
                    nonneg::Option{<:VecStr} = [num, den],
                    gt0::Option{<:VecStr} = [den], half_life::Real = 21.0,
                    decay::Real = half_life_decay(half_life),
                    min_obs::Integer = half_life_min_obs(half_life)) -> ExpWeightedVolumeRatio

Exponentially weighted share turnover, the fraction of the shares outstanding that changes hands.

The value is the recursion of [`ExpWeightedVolumeRatio`](@ref) over `adj_volume / adj_shares_outstanding`. A stock whose shares turn over slowly is harder to trade, and its expected return includes a premium for that illiquidity. The default half-life of `21` is about one month of daily observations.

# Arguments

  - `num`: Name of the traded volume Panel Field.
  - `den`: Name of the shares outstanding Panel Field. Both must use the same split adjustment.
  - `nonneg`: Names of the Panel Fields that must not be negative, both by default, because neither a volume nor a share count can be negative. `nothing` turns the check off.
  - `gt0`: Names of the Panel Fields that must be strictly positive, the share count by default, because a listed asset has shares outstanding. A volume can be zero on a day with no trade, so it is not in `gt0`. `nothing` turns the check off, and a share count at or below zero then gives no ratio.
  - `half_life`: Half-life of the recursion, in observations. It fixes the defaults of `decay` and `min_obs`.
  - `decay`: Decay factor of the recursion.
  - `min_obs`: Warm-up, in valid observations per asset.

# Validation

  - The rules of [`ExpWeightedVolumeRatio`](@ref).
  - `0 < half_life < Inf`, where it fixes a default. Raises a `DomainError`.

# Returns

  - `de::ExpWeightedVolumeRatio`: The estimator, with the two Panel Fields and the half-life fixed.

# Examples

```jldoctest
julia> ExpWeightedShareTurnover(; half_life = 2)
ExpWeightedVolumeRatio
      num ┼ String: \"adj_volume\"
      den ┼ String: \"adj_shares_outstanding\"
   nonneg ┼ Vector{String}: [\"adj_volume\", \"adj_shares_outstanding\"]
      gt0 ┼ Vector{String}: [\"adj_shares_outstanding\"]
    decay ┼ Float64: 0.7071067811865476
  min_obs ┴ Int64: 2
```

# Related

  - [`ExpWeightedVolumeRatio`](@ref)
  - [`descriptor`](@ref)
  - [`ExpWeightedAmihudIlliquidity`](@ref)
  - [`DaysToCover`](@ref)
"""
function ExpWeightedShareTurnover(; num::AbstractString = "adj_volume",
                                  den::AbstractString = "adj_shares_outstanding",
                                  nonneg::Option{<:VecStr} = [num, den],
                                  gt0::Option{<:VecStr} = [den], half_life::Real = 21.0,
                                  decay::Real = half_life_decay(half_life),
                                  min_obs::Integer = half_life_min_obs(half_life))::ExpWeightedVolumeRatio
    return ExpWeightedVolumeRatio(; num = num, den = den, nonneg = nonneg, gt0 = gt0,
                                  decay = decay, min_obs = min_obs)
end
"""
    ExpWeightedAmihudIlliquidity(; den::AbstractVector{<:AbstractString} = ["adj_close",
                                                                   "adj_volume"],
                        nonneg::Option{<:VecStr} = copy(den),
                        gt0::Option{<:VecStr} = den[1:1], half_life::Real = 63.0,
                        decay::Real = half_life_decay(half_life),
                        min_obs::Integer = half_life_min_obs(half_life)) -> ExpWeightedVolumeRatio

Exponentially weighted price impact, the absolute return earned per unit of traded amount.

The value is the recursion of [`ExpWeightedVolumeRatio`](@ref) over `abs(r) / (adj_close * adj_volume)`. A stock whose price moves far on a small amount traded is expensive to trade, and the illiquidity premium is the return that pays for that cost. The numerator is the absolute returns. Returns are not a Panel Field, so the numerator is `nothing`. A day with zero volume has no ratio, so it holds the state. The default half-life of `63` is about three months of daily observations.

# Arguments

  - `den`: Names of the two Panel Fields whose product is the traded amount, a price and a volume on the same split adjustment.
  - `nonneg`: Names of the Panel Fields that must not be negative, both names of `den` by default, because neither a price nor a volume can be negative. `nothing` turns the check off.
  - `gt0`: Names of the Panel Fields that must be strictly positive, the first name of `den`, the price, by default, because a price is positive by construction. A volume can be zero on a day with no trade, so it is not in `gt0`. `nothing` turns the check off.
  - `half_life`: Half-life of the recursion, in observations. It fixes the defaults of `decay` and `min_obs`.
  - `decay`: Decay factor of the recursion.
  - `min_obs`: Warm-up, in valid observations per asset.

# Validation

  - The rules of [`ExpWeightedVolumeRatio`](@ref).
  - `0 < half_life < Inf`, where it fixes a default. Raises a `DomainError`.

# Returns

  - `de::ExpWeightedVolumeRatio`: The estimator, with the denominator and the half-life fixed.

# Examples

```jldoctest
julia> ExpWeightedAmihudIlliquidity(; half_life = 2)
ExpWeightedVolumeRatio
      num ┼ nothing
      den ┼ Vector{String}: [\"adj_close\", \"adj_volume\"]
   nonneg ┼ Vector{String}: [\"adj_close\", \"adj_volume\"]
      gt0 ┼ Vector{String}: [\"adj_close\"]
    decay ┼ Float64: 0.7071067811865476
  min_obs ┴ Int64: 2
```

# Related

  - [`ExpWeightedVolumeRatio`](@ref)
  - [`descriptor`](@ref)
  - [`ExpWeightedShareTurnover`](@ref)
  - [`descriptor_field_values`](@ref)
"""
function ExpWeightedAmihudIlliquidity(;
                                      den::AbstractVector{<:AbstractString} = ["adj_close",
                                                                               "adj_volume"],
                                      nonneg::Option{<:VecStr} = copy(den),
                                      gt0::Option{<:VecStr} = den[1:1],
                                      half_life::Real = 63.0,
                                      decay::Real = half_life_decay(half_life),
                                      min_obs::Integer = half_life_min_obs(half_life))::ExpWeightedVolumeRatio
    return ExpWeightedVolumeRatio(; num = nothing, den = den, nonneg = nonneg, gt0 = gt0,
                                  decay = decay, min_obs = min_obs)
end

export ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover, ExpWeightedMomentum,
       ExpWeightedShareTurnover, ExpWeightedAmihudIlliquidity
