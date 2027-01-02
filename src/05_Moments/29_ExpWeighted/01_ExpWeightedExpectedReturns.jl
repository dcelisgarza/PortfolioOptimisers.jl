"""
$(DocStringExtensions.TYPEDEF)

Divides the state of an exponentially weighted mean that starts at zero by the sum of its weights, so the mean is a weighted mean of the valid inputs whose weights sum to one.

After ``n`` valid inputs, the weights of the state sum to ``1 - \\lambda^{n}``. The division removes that factor, so the first value of an asset is its first input, and the mean of an asset with a short history is comparable with the mean of an asset observed since the start. This rule is the default of every estimator that holds a `debias` field of this family. It is not the default of the three momentum Gradient Transforms, [`GradientMomentum`](@ref), [`RootMeanSquareGradient`](@ref) and [`AdaptiveMomentGradient`](@ref), because Equations 7, 8 and 9 of [li2022egm](@cite), which they implement, apply no correction. On a transform it is the correction of Algorithm 1 of [kingma2015](@cite), and [`AbstractGradientTransform`](@ref) compares the two forms of a step and cites both sources.

`debias = nothing` keeps the undivided state. That state is the mean multiplied by ``1 - \\lambda^{n}``, so it is shrunk toward zero: by one half after one half-life, and by one quarter after two half-lives. For a signed mean whose neutral value is zero, such as an expected return or a momentum, this shrinkage pulls a noisy estimate from a short history toward no signal. The shrinkage applies at the start of the sample, after a late listing and after a relisting. The division removes it, so each value is the mean of the inputs that the asset has.

# Constructors

    ZeroStartDebias() -> ZeroStartDebias

# Examples

```jldoctest
julia> ExpWeightedExpectedReturns(; debias = ZeroStartDebias()).debias
ZeroStartDebias()
```

# Related

  - [`AbstractZeroStartDebias`](@ref)
  - [`zero_start_mean`](@ref)
  - [`ExpWeightedExpectedReturns`](@ref)
  - [`ExpWeightedMean`](@ref)
  - [`AbstractGradientTransform`](@ref)
  - [`ZeroStartCentring`](@ref)

# References

  - $(ref_dict[:li2022egm]) Section 4.2.
  - $(ref_dict[:kingma2015]) Algorithm 1.
"""
struct ZeroStartDebias <: AbstractZeroStartDebias end
"""
    zero_start_mean(::ZeroStartDebias, s::Number, decay::Number, n::Integer) -> Number
    zero_start_mean(::Nothing, s::Number, ::Number, ::Integer) -> Number

Read the mean of one asset out of the state of an exponentially weighted recursion that starts at zero.

The rule is the dispatch slot, so a new rule of [`AbstractZeroStartDebias`](@ref) adds one method. [`ZeroStartDebias`](@ref) gives the reason for each form.

# Mathematical definition

```math
\\begin{align}
m &= \\begin{cases} \\dfrac{S}{1 - \\lambda^{n}} & \\text{under } \\texttt{ZeroStartDebias()} \\\\ S & \\text{under } \\texttt{nothing} \\end{cases}\\,.
\\end{align}
```

Where:

  - ``m``: The mean of the asset.
  - ``S``: The state of the recursion of the asset, from zero.
  - $(math_dict[:lambda_ew])
  - ``n``: The count of the valid inputs of the asset since its last restart.

# Arguments

  - `debias`: The rule, or `nothing` for the undivided state.
  - `s`: The state of the recursion.
  - `decay`: The decay factor.
  - `n`: The count of the valid inputs.

# Returns

  - `m::Number`: The mean. Under [`ZeroStartDebias`](@ref) a count of zero divides by zero. Every holder keeps the state at zero there, so the mean is `NaN`, and every caller reads the mean only where the count reaches its warm-up, which is at least one.

# Examples

```jldoctest
julia> PortfolioOptimisers.zero_start_mean(ZeroStartDebias(), 0.5, 0.5, 1)
1.0

julia> PortfolioOptimisers.zero_start_mean(nothing, 0.5, 0.5, 1)
0.5
```

# Related

  - [`AbstractZeroStartDebias`](@ref)
  - [`ZeroStartDebias`](@ref)
  - [`exp_weighted_moment`](@ref)
  - [`ew_mean_series!`](@ref)
"""
function zero_start_mean(::ZeroStartDebias, s::Number, decay::Number, n::Integer)
    return s / (one(decay) - decay^n)
end
function zero_start_mean(::Nothing, s::Number, ::Number, ::Integer)
    return s
end
"""
$(DocStringExtensions.TYPEDEF)

Gives the warm-up of an exponentially weighted estimator from the half-life of its decay.

An instance is the default `min_obs` and the default `regime_min_obs` of the exponentially weighted estimators. The estimator keeps the rule in the field and calls it with its decay where it reads the count. An estimator that a tuner rebuilds with another decay then takes the warm-up of that decay.

# Mathematical definition

```math
\\begin{align}
n_{\\min} &= \\mathrm{round}\\left(\\max\\left(1,\\, f \\max_{k} h_k\\right)\\right)\\,, \\quad h_k = -\\frac{1}{\\log_2 \\lambda_k}\\,.
\\end{align}
```

Where:

  - ``n_{\\min}``: The warm-up, a count of observations.
  - ``f``: The factor of the half-life, `factor`.
  - ``\\lambda_k``: The ``k``-th decay factor of the call. One decay is the usual case. An estimator with two decays passes both, and the slower one sets the warm-up.
  - ``h_k``: The half-life of ``\\lambda_k``, the count of observations over which a weight falls to one half.

``\\mathrm{round}`` rounds by the field `rounding`. The default `RoundNearestTiesUp` rounds to the nearest integer, and an exact half rounds up. The computed ``-1 / \\log_2 \\lambda`` of ``\\lambda = 2^{-1/h}`` is often a small amount below the integer ``h``. A mode that truncates then loses one observation.

After ``h`` valid observations the weight ``\\lambda^{h}`` that a cold start removes is one half.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HalfLifeWarmup(; factor::Number = 1, rounding::RoundingMode = RoundNearestTiesUp) -> HalfLifeWarmup
    HalfLifeWarmup(factor::Number, rounding::RoundingMode) -> HalfLifeWarmup

Keywords correspond to the struct's fields.

## Validation

  - `factor > 0`, and `factor` is finite.

# Examples

```jldoctest
julia> HalfLifeWarmup()
HalfLifeWarmup
    factor ┼ Int64: 1
  rounding ┴ RoundingMode{:NearestTiesUp}: RoundingMode{:NearestTiesUp}()

julia> HalfLifeWarmup()(exp2(-inv(40.0)))
40

julia> HalfLifeWarmup(; factor = 1 / 2)(exp2(-inv(40.0)))
20

julia> HalfLifeWarmup()(exp2(-inv(40.0)), exp2(-inv(90.0)))
90
```

# Related

  - [`decay_half_life`](@ref)
  - [`half_life_count`](@ref)
  - [`ExpWeightedExpectedReturns`](@ref)
  - [`ExpWeightedVariance`](@ref)
  - [`ExpWeightedCovariance`](@ref)
  - [`RegimeAdjustedExpWeightedVariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
@concrete struct HalfLifeWarmup <: AbstractAlgorithm
    """
    The factor of the half-life. A regime state takes one half, and an estimator of a moment takes one.
    """
    factor
    """
    $(field_dict[:rounding]) It rounds the scaled half-life to a count of observations.
    """
    rounding
    function HalfLifeWarmup(factor::Number, rounding::RoundingMode)
        assert_nonempty_gt0_finite_val(factor, :factor)
        return new{typeof(factor), typeof(rounding)}(factor, rounding)
    end
end
function HalfLifeWarmup(; factor::Number = 1,
                        rounding::RoundingMode = RoundNearestTiesUp)::HalfLifeWarmup
    return HalfLifeWarmup(factor, rounding)
end
function (w::HalfLifeWarmup)(decays::Number...)::Int
    return half_life_count(w, maximum(decay_half_life, decays))
end
"""
    half_life_count(w::HalfLifeWarmup, half_life::Number) -> Int

Count of the observations of a half-life under a [`HalfLifeWarmup`](@ref): `factor * half_life` rounded by `rounding`, and at least one.

A caller that holds the half-life passes it here. The decay of a stated half-life does not always give that half-life back, so a call through the decay can round to another count.

# Related

  - [`HalfLifeWarmup`](@ref)
  - [`half_life_min_obs`](@ref)
  - [`round_count`](@ref)
"""
function half_life_count(w::HalfLifeWarmup, half_life::Number)::Int
    return round_count(max(1, w.factor * half_life), w.rounding)
end
"""
    const Int_Warmup = Union{Integer, Function, HalfLifeWarmup}

Alias for the warm-up slot of an exponentially weighted estimator: a count of observations, or a rule that gives the count.

[`resolve_value`](@ref) calls a rule with the decay of the estimator, `rule(decay)`. The `min_obs` of a [`RegimeAdjustedExpWeightedCovariance`](@ref) with a `cor_decay` calls it with both decays, `rule(decay, cor_decay)`. A rule returns an `Integer` that is at least one.

# Related

  - [`HalfLifeWarmup`](@ref)
  - [`assert_warmup`](@ref)
"""
const Int_Warmup = Union{Integer, Function, HalfLifeWarmup}
"""
    assert_warmup(n::Integer, sym::Symbol, decays::Number...) -> Nothing
    assert_warmup(rule::Union{Function, HalfLifeWarmup}, sym::Symbol, decays::Number...) -> Nothing

Refuse a warm-up that is not a positive count.

The constructor of the estimator holds the decays, so it checks the count of a rule. No reader of the count checks it again.

# Validation

  - The count is an `Integer`, else a `TypeError` for the count of a rule, and it is positive, else a `DomainError`.

# Related

  - [`Int_Warmup`](@ref)
  - [`HalfLifeWarmup`](@ref)
"""
function assert_warmup(n::Integer, sym::Symbol, ::Number...)::Nothing
    assert_nonempty_gt0_finite_val(n, sym)
    return nothing
end
function assert_warmup(rule::Union{Function, HalfLifeWarmup}, sym::Symbol,
                       decays::Number...)::Nothing
    return assert_warmup(rule(decays...)::Integer, sym)
end
"""
$(DocStringExtensions.TYPEDEF)

Gives the decay of a regime state from the half-life of the decay of its estimator.

An instance is the default `regime_decay` of the regime-adjusted estimators. The estimator keeps the rule in the field and calls it with its decay where it reads the decay of the regime state. An estimator that a tuner rebuilds with another decay then takes the regime decay of that decay.

# Mathematical definition

```math
\\begin{align}
\\lambda_{r} &= 2^{-1 / (f h)}\\,, \\quad h = -\\frac{1}{\\log_2 \\lambda}\\,.
\\end{align}
```

Where:

  - $(math_dict[:lambda_r_regime])
  - ``f``: The factor of the half-life, `factor`.
  - ``\\lambda``: The decay factor of the call.
  - ``h``: The half-life of ``\\lambda``, the count of observations over which a weight falls to one half.

The default factor of one half gives ``\\lambda_{r} = \\lambda^{2}``. It is a `Rational`, so the result keeps the number type of the decay.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ScaledHalfLifeDecay(; factor::Number = 1 // 2) -> ScaledHalfLifeDecay
    ScaledHalfLifeDecay(factor::Number) -> ScaledHalfLifeDecay

Keywords correspond to the struct's fields.

## Validation

  - `factor > 0`, and `factor` is finite.

# Examples

```jldoctest
julia> ScaledHalfLifeDecay()
ScaledHalfLifeDecay
  factor ┴ Rational{Int64}: 1//2

julia> ScaledHalfLifeDecay()(0.5)
0.25

julia> ScaledHalfLifeDecay(; factor = 1)(0.5)
0.5
```

# Related

  - [`decay_half_life`](@ref)
  - [`half_life_decay`](@ref)
  - [`HalfLifeWarmup`](@ref)
  - [`RegimeAdjustedExpWeightedVariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
@concrete struct ScaledHalfLifeDecay <: AbstractAlgorithm
    """
    The factor of the half-life. The regime state takes one half, so it follows a change of the variance faster than the variance does.
    """
    factor
    function ScaledHalfLifeDecay(factor::Number)
        assert_nonempty_gt0_finite_val(factor, :factor)
        return new{typeof(factor)}(factor)
    end
end
function ScaledHalfLifeDecay(; factor::Number = 1 // 2)::ScaledHalfLifeDecay
    return ScaledHalfLifeDecay(factor)
end
function (r::ScaledHalfLifeDecay)(decay::Number)::Number
    return half_life_decay(r.factor * decay_half_life(decay))
end
"""
    const Num_RegimeDecay = Union{Number, Function, ScaledHalfLifeDecay}

Alias for the slot of the decay of a regime state: a decay factor, or a rule that gives the decay factor.

[`resolve_value`](@ref) calls a rule with the decay of the estimator, `rule(decay)`. A rule returns a `Number` between zero and one, and the constructor of the estimator checks it.

# Related

  - [`ScaledHalfLifeDecay`](@ref)
  - [`Int_Warmup`](@ref)
"""
const Num_RegimeDecay = Union{Number, Function, ScaledHalfLifeDecay}
"""
$(DocStringExtensions.TYPEDEF)

Estimates expected returns by an exponentially weighted recursion that freezes on a holiday and resets on an inactive period.

The state of each asset starts at zero, so a newly listed asset starts cold, and by default the answer divides out the weight that the zero start removes. `debias = nothing` keeps the undivided state, which shrinks the expected return of an asset with a short history toward zero, as [`ZeroStartDebias`](@ref) states. An asset with fewer than `min_obs` valid observations is `NaN`, and so is an asset that is inactive at the last observation.

A young asset stays investable, and the prior pays a cost for it. Every consumer of a Prior Result reads its returns matrix, so a prior fitted with this estimator fills the rows that the asset misses with zero through [`scenario_fill`](@ref). A scenario-based risk measure then reads a zero return where the asset had none, and it understates the risk of that asset over those rows. `mu` and `sigma` stay the estimates that the recursion made from the rows it saw. The fill is silent when the filled share of the asset's observations is at or below the `fill_limit` field of the prior, warns above it, and raises for any fill under `strict`. `fill_limit` defaults to `nothing`, and this family has no `CoveragePolicy` to derive a limit from, so every fill warns.

The estimator has no window of its own. [`WindowedExpectedReturns`](@ref) is its window: the wrapper keeps the last `window` observations of the returns and of the active mask, and the recursion starts cold at the first of them. The example below fits the mean of an [`EmpiricalPrior`](@ref) on the last 500 observations.

# Mathematical definition

A valid observation of asset ``i`` has a finite return, and the active mask marks the asset active there. At each valid observation the state of asset ``i`` takes the step

```math
\\begin{align}
S_i &\\leftarrow \\lambda S_i + (1 - \\lambda) r_{i, t}\\,, \\\\
n_i &\\leftarrow n_i + 1\\,.
\\end{align}
```

The state starts at ``S_i = 0`` and ``n_i = 0``. After ``n_i`` valid observations it is

```math
\\begin{align}
S_i &= (1 - \\lambda) \\sum_{k=0}^{n_i - 1} \\lambda^{k} r_{i, t_{n_i - k}}\\,, \\\\
\\hat{\\mu}_i &= \\begin{cases} \\dfrac{S_i}{1 - \\lambda^{n_i}} & \\text{under } \\texttt{debias = ZeroStartDebias()} \\\\ S_i & \\text{under } \\texttt{debias = nothing} \\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:lambda_ew])
  - ``S_i``: State of asset ``i``, the exponentially weighted sum of its valid returns.
  - $(math_dict[:n_i_ew])
  - ``r_{i, t}``: Return of asset ``i`` at observation ``t``.
  - ``t_k``: Observation of the ``k``-th valid return of asset ``i``.
  - ``\\hat{\\mu}_i``: Expected return of asset ``i``.

The weights of ``S_i`` sum to ``1 - \\lambda^{n_i}`` and not to one, because the state starts at zero. The division by ``1 - \\lambda^{n_i}`` makes them sum to one, so ``\\hat{\\mu}_i`` is a weighted mean of the valid returns with weights proportional to ``\\lambda^{k}``. When every asset has the same ``n``, this is the ordinary adjusted exponentially weighted mean. The correction is the first power of ``1 - \\lambda^{n_i}``. A second-moment estimator corrects by a different power, so the two forms are not interchangeable.

An observation that is not valid changes the state in one of two ways:

  - An active asset with a return that is not finite is on a holiday. Its ``S_i`` and ``n_i`` do not change.
  - An asset that the active mask marks inactive, after it was active at the observation before, is reset to ``S_i = 0`` and ``n_i = 0``. If it becomes active again, the correction starts again.

``\\hat{\\mu}_i`` is `NaN` when ``n_i`` is less than `min_obs`, or when asset ``i`` is inactive at the last observation.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExpWeightedExpectedReturns(;
        decay::Number = exp2(-inv(40.0)),
        min_obs::Int_Warmup = HalfLifeWarmup(),
        debias::Option{<:AbstractZeroStartDebias} = ZeroStartDebias(),
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> ExpWeightedExpectedReturns

    ExpWeightedExpectedReturns(decay::Number, min_obs::Int_Warmup,
                               debias::Option{<:AbstractZeroStartDebias},
                               cache::Option{<:AbstractPartialFitState})

Keywords correspond to the struct's fields. The default `min_obs` is the half-life of `decay`, and [`HalfLifeWarmup`](@ref) states the rule and its rounding.

## Validation

  - $(val_dict[:decay])
  - $(val_dict[:min_obs])

## Propagated parameters

[`factory`](@ref) passes its arguments on to this `@fprop` field:

  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of this `@vprop` field at the selected indices:

  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> me = ExpWeightedExpectedReturns();

julia> me.decay ≈ exp2(-inv(40.0))
true

julia> me.min_obs(me.decay)
40

julia> pe = EmpiricalPrior(; me = WindowedExpectedReturns(; me = me, window = 500));

julia> pe.me.window
500
```

# Related

  - [`AbstractExpectedReturnsEstimator`](@ref)
  - [`ExpWeightedExpectedReturnsState`](@ref)
  - [`HalfLifeWarmup`](@ref)
  - [`ZeroStartDebias`](@ref)
  - [`WindowedExpectedReturns`](@ref)
  - [`ExpWeightedVariance`](@ref)
  - [`ExpWeightedCovariance`](@ref)
  - [`partial_fit!`](@ref)
  - [`scenario_fill`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
@propagatable @concrete struct ExpWeightedExpectedReturns <:
                               AbstractExpectedReturnsEstimator
    """
    $(field_dict[:decay])
    """
    decay
    """
    $(field_dict[:ew_min_obs])
    """
    min_obs
    """
    $(field_dict[:zs_debias])
    """
    debias
    """
    $(field_dict[:ew_cache])
    """
    @fprop @vprop cache
    function ExpWeightedExpectedReturns(decay::Number, min_obs::Int_Warmup,
                                        debias::Option{<:AbstractZeroStartDebias},
                                        cache::Option{<:AbstractPartialFitState})
        assert_unit_interval(decay, :decay)
        assert_warmup(min_obs, :min_obs, decay)
        return new{typeof(decay), typeof(min_obs), typeof(debias), typeof(cache)}(decay,
                                                                                  min_obs,
                                                                                  debias,
                                                                                  cache)
    end
end
function ExpWeightedExpectedReturns(; decay::Number = exp2(-inv(40.0)),
                                    min_obs::Int_Warmup = HalfLifeWarmup(),
                                    debias::Option{<:AbstractZeroStartDebias} = ZeroStartDebias(),
                                    cache::Option{<:AbstractPartialFitState} = nothing)::ExpWeightedExpectedReturns
    return ExpWeightedExpectedReturns(decay, min_obs, debias, cache)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Convert an exponential decay factor into its half-life, the count of observations over which a weight falls to one half.

The function checks `decay` before it takes the logarithm. Every keyword default of an exponentially weighted estimator that reads `decay` reads it through this function. A `decay` outside the open unit interval therefore raises a `DomainError` that names it. No default reaches the logarithm or the conversion to an integer first. [`ExpWeightedBeta`](@ref) reads its effective sample size, twice the half-life, through the same function. The function is the inverse of [`half_life_decay`](@ref).

# Mathematical definition

```math
\\begin{align}
h &= -\\frac{1}{\\log_2 \\lambda}\\,.
\\end{align}
```

Where:

  - $(math_dict[:lambda_ew])
  - ``h``: Half-life, the count of observations for which ``\\lambda^{h} = 1/2``.

# Arguments

  - `decay::Number`: Decay factor.
  - `sym::Sym_Str`: Name that the `DomainError` gives the decay factor.

# Validation

  - `0 < decay < 1`, for the decay factor that `sym` names.

# Returns

  - `h::Number`: Half-life, in observations.

# Examples

```jldoctest
julia> PortfolioOptimisers.decay_half_life(0.5)
1.0

julia> PortfolioOptimisers.decay_half_life(PortfolioOptimisers.half_life_decay(60.0))
60.00000000000008
```

# Related

  - [`half_life_decay`](@ref)
  - [`ExpWeightedExpectedReturns`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`ExpWeightedBeta`](@ref)
  - [`ew_beta_shrink`](@ref)
"""
function decay_half_life(decay::Number, sym::Sym_Str = :decay)::Number
    assert_unit_interval(decay, sym)
    return -inv(log2(decay))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the running state of an [`ExpWeightedExpectedReturns`](@ref) fit, the ``S_i``, ``n_i`` and active flag of each asset.

The struct is immutable, and each field is an array that a fold changes in place. [`partial_fit!`](@ref) keeps the state in the `cache` field of the estimator, and `mean(me, state)` reads the expected returns out of it. [`ExpWeightedExpectedReturns`](@ref) states the mathematics.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ExpWeightedExpectedReturns`](@ref)
  - [`exp_weighted_pass!`](@ref)
  - [`exp_weighted_moment`](@ref)
"""
@concrete struct ExpWeightedExpectedReturnsState <: AbstractPartialFitState
    """
    $(field_dict[:ew_mu])
    """
    mu
    """
    $(field_dict[:obs_count])
    """
    obs_count
    """
    $(field_dict[:ra_active])
    """
    active
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation into the state of an exponentially weighted mean.

[`ExpWeightedExpectedReturns`](@ref) states the step and the rules for an observation that is not valid.

# Algorithm

 1. Mark each asset valid when its return is finite and `amsk` marks it active. With `amsk = nothing`, every asset is active.
 2. If `amsk` is not `nothing`, find each asset that `cache.active` marks active and `amsk` marks inactive. Set its `mu` and its `obs_count` to zero. Then copy `amsk` into `cache.active`. With `amsk = nothing`, set every entry of `cache.active` to `true`.
 3. If no asset is valid, return `cache`.
 4. For each valid asset, set `mu = decay * mu + (1 - decay) * x`, and add one to its `obs_count`. Every other asset keeps its `mu` and its `obs_count`.

# Arguments

  - `cache::ExpWeightedExpectedReturnsState`: State to fold the observation into. The method changes its arrays in place.
  - `me::ExpWeightedExpectedReturns`: Exponentially weighted expected returns estimator.
  - `X::VecNum`: Returns of the assets at one observation.
  - `amsk::Option{<:AbstractVector{<:Bool}}`: Optional mask of the assets that are active at this observation. With `nothing` every asset is active, so a return that is not finite is a holiday.

# Returns

  - `cache::ExpWeightedExpectedReturnsState`: The same state, after the observation.

# Related

  - [`ExpWeightedExpectedReturnsState`](@ref)
  - [`ExpWeightedExpectedReturns`](@ref)
"""
function process_observation!(cache::ExpWeightedExpectedReturnsState,
                              me::ExpWeightedExpectedReturns, X::VecNum,
                              amsk::Option{<:AbstractVector{<:Bool}})
    finite_mask = isfinite.(X)
    valid = isnothing(amsk) ? finite_mask : (finite_mask .& amsk)

    if !isnothing(amsk)
        newly_inactive = .!amsk .& cache.active
        if any(newly_inactive)
            cache.mu[newly_inactive] .= zero(eltype(cache.mu))
            cache.obs_count[newly_inactive] .= 0
        end
        cache.active .= amsk
    else
        cache.active .= true
    end

    if !any(valid)
        return cache
    end

    cache.mu[valid] .= me.decay .* view(cache.mu, valid) .+
                       (one(me.decay) - me.decay) .* view(X, valid)
    cache.obs_count[valid] .+= 1

    return cache
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Run one forward pass of an exponentially weighted update over the observations of `X`, and call `f` after each observation.

Each verb of [`ExpWeightedExpectedReturns`](@ref) runs the recursion through this method. `f` receives the index of the observation and the cache after that observation, so a caller can read the mean at every observation in one pass. A verb that needs only the last cache passes `Returns(nothing)` as `f`.

# Algorithm

 1. Check `dims`, and check that `amsk` has the size of `X`.
 2. Count the assets `N` along the dimension that is not `dims`.
 3. If `state` is `nothing`, make a cold state: `mu` is `N` zeros, `obs_count` is `N` zeros, and `active` is `N` values `true`. The element type of `mu` is `eltype(X)`, so a `Float32` `X` gives a `Float32` state, and a `Rational` `X` gives an exact state. Otherwise, check that `state` holds `N` assets, and continue from it.
 4. For each observation `i` along `dims`, in order, fold the observation and its row of `amsk` into the cache with [`process_observation!`](@ref). Then call `f(i, cache)`.
 5. Return the cache.

# Arguments

  - `f`: Callback of the observation index and the cache, called after each observation.
  - `est`: Estimator of the exponentially weighted family.
  - $(arg_dict[:X])
  - `dims::Int`: Dimension along which the observations run.
  - `amsk::Option{<:AbstractMatrix{<:Bool}}`: Optional boolean matrix with the same size as `X`.
  - `state`: Optional state to continue from. A `nothing` starts from the cold state.

# Validation

  - $(val_dict[:dims])
  - If `amsk` is not `nothing`, `size(X) == size(amsk)`.
  - If `state` is not `nothing`, it holds as many assets as `X`.

# Returns

  - `cache`: The cache after the last observation.

# Related

  - [`ExpWeightedExpectedReturns`](@ref)
  - [`exp_weighted_moment`](@ref)
"""
function exp_weighted_pass!(f, est::ExpWeightedExpectedReturns, X::MatNum, dims::Int,
                            amsk::Option{<:AbstractMatrix{<:Bool}},
                            state::Option{<:ExpWeightedExpectedReturnsState} = nothing)
    assert_dims(dims)
    itr, v = ifelse(isone(dims), (eachrow, (x, y) -> view(x, y, :)),
                    (eachcol, (x, y) -> view(x, :, y)))
    if !isnothing(amsk)
        @argcheck(size(X) == size(amsk),
                  DimensionMismatch("size(X) ($(size(X))) must match size(amsk) ($(size(amsk)))"))
    end
    amsk = excluding_mask(amsk)
    N = size(X, setdiff((1, 2), (dims,))[1])

    cache = if isnothing(state)
        # The state keeps the type of the sample: a `Float32` sample stays `Float32`.
        ExpWeightedExpectedReturnsState(zeros(eltype(X), N), zeros(Int, N), trues(N))
    else
        @argcheck(length(state.mu) == N,
                  DimensionMismatch("the state holds $(length(state.mu)) assets, and `X` holds $N"))
        state
    end
    for (i, Xi) in enumerate(itr(X))
        ami = isnothing(amsk) ? nothing : v(amsk, i)
        cache = process_observation!(cache, est, Xi, ami)
        f(i, cache)
    end

    return cache
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the exponentially weighted mean out of a cache, as it stands.

The method reads the cache and does not write it, so the same cache answers this call after every observation of a forward pass. [`ExpWeightedExpectedReturns`](@ref) states the mathematics.

# Algorithm

 1. Copy `cache.mu`.
 2. For each asset with `obs_count > 0`, read its entry through [`zero_start_mean`](@ref) under `est.debias`. The default divides it by `1 - decay^obs_count`, and `nothing` keeps it. An asset with `obs_count = 0` keeps its zero.
 3. Set to `NaN` each asset that `cache.active` marks inactive, or whose `obs_count` is below the warm-up of `est.min_obs`.
 4. Return the vector.

# Arguments

  - `cache::ExpWeightedExpectedReturnsState`: State to read.
  - `est::ExpWeightedExpectedReturns`: Exponentially weighted expected returns estimator. The method reads its `decay`, its `min_obs` and its `debias`.

# Returns

  - `mu::Vector{<:Number}`: Per-asset expected returns vector. An asset that is inactive, or that has fewer valid observations than the warm-up of `est.min_obs`, is `NaN`.

# Related

  - [`ExpWeightedExpectedReturnsState`](@ref)
  - [`ExpWeightedExpectedReturns`](@ref)
  - [`exp_weighted_pass!`](@ref)
"""
function exp_weighted_moment(cache::ExpWeightedExpectedReturnsState,
                             est::ExpWeightedExpectedReturns)
    mu = copy(cache.mu)
    # `0 < decay < 1`, so `1 - decay^n >= 1 - decay > 0` in floating point as well.
    for (i, n) in pairs(cache.obs_count)
        if n > zero(n)
            mu[i] = zero_start_mean(est.debias, mu[i], est.decay, n)
        end
    end
    min_obs = resolve_value(est.min_obs, est.decay)
    not_ready = .!cache.active .| (cache.obs_count .< min_obs)
    if any(not_ready)
        mu[not_ready] .= NaN
    end

    return mu
end
"""
    Statistics.mean(
        me::ExpWeightedExpectedReturns,
        X::MatNum;
        dims::Int = 1,
        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
        kwargs...
    ) -> Matrix{<:Number}

Compute the exponentially weighted expected returns of each asset.

[`ExpWeightedExpectedReturns`](@ref) states the mathematics.

# Algorithm

 1. Fold every observation of `X` into a cold state with [`exp_weighted_pass!`](@ref).
 2. Read the vector of the means out of the last state with [`exp_weighted_moment`](@ref).
 3. Shape the vector along the axis of the assets with [`asset_axis_moment`](@ref).

# Arguments

  - `me`: Exponentially weighted expected returns estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `amsk`: Optional boolean matrix with the same size as `X`. An asset whose entry is `false` is inactive at that observation. Its state is reset, and its answer is `NaN` while it stays inactive. With `nothing` every asset is active, so a return that is not finite is a holiday and the mean does not change.
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `amsk` is not `nothing`, `size(X) == size(amsk)`.

# Returns

  - `mu::Matrix{<:Number}`: The expected returns, a `(1, N)` matrix if `dims == 1` or an `(N, 1)` matrix if `dims == 2`. An asset with fewer than `me.min_obs` valid observations is `NaN`, and so is an asset that is inactive at the last observation.

# Examples

```jldoctest
julia> X = [0.01 -0.02; -0.015 0.03; 0.02 -0.01; -0.005 0.012];

julia> me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2);

julia> size(mean(me, X))
(1, 2)

julia> size(mean(me, X'; dims = 2))
(2, 1)
```

# Related

  - [`ExpWeightedExpectedReturns`](@ref)
  - [`ExpWeightedExpectedReturnsState`](@ref)
  - [`exp_weighted_moment`](@ref)
"""
function Statistics.mean(me::ExpWeightedExpectedReturns, X::MatNum; dims::Int = 1,
                         amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    cache = exp_weighted_pass!(Returns(nothing), me, X, dims, amsk)
    return asset_axis_moment(exp_weighted_moment(cache, me), dims)
end
# The weights of the mean are proportional to `decay^k` over the rows, so the count is their
# Kish count, the closed form of `exp_weighted_kish_count`.
function effective_observation_count(me::ExpWeightedExpectedReturns, X::MatNum; kwargs...)
    return exp_weighted_kish_count(me.decay, size(X, 1))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fit a mask-aware moment estimator that reads the active mask alone over the whole window of an Asset Panel.

A mask-aware estimator writes its own frame, so its panel method calls its matrix method `f` with the active mask of the panel as a keyword. The caller of the panel method can state that keyword too. [`stated_mask`](@ref) then chooses, as [`coverage_mask_source`](@ref) does for a plain estimator. The two kinds of estimator thus give one meaning to `amsk = nothing`. The estimation mask of the panel does not travel, because the estimator does not read it.

# Arguments

  - `f`: The matrix method of the verb.
  - `est`: The mask-aware estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:cvg_active_mask])
  - `kwargs...`: The other keywords of the call, passed to `f`.

# Returns

  - `val`: The moment on the full asset universe, as `f` gives it.

# Related

  - [`universe_mask_moment`](@ref)
  - [`stated_mask`](@ref)
  - [`panel_moment_masks`](@ref)
  - [`coverage_panel_moment`](@ref)
"""
function active_mask_moment(f::F, est, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1,
                            amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                            kwargs...) where {F}
    amsk = stated_mask(amsk, first(panel_moment_masks(pnl)), dims)
    return f(est, X; dims = dims, amsk = amsk, kwargs...)
end
"""
    Statistics.mean(
        me::ExpWeightedExpectedReturns,
        X::MatNum,
        pnl::Option{<:AssetPanel};
        dims::Int = 1,
        kwargs...
    ) -> Matrix{<:Number}

Compute the exponentially weighted expected returns from a window of an Asset Panel.

The estimator reads the active mask of the panel itself. So this method replaces the generic method, which reduces the sample to the Coverage Universe and expands the answer back. The answer covers every asset of the panel. A young asset that lists inside the window gets an answer from the observations it has, and it is `NaN` only while it has fewer than `me.min_obs` valid observations.

# Arguments

  - `me`: Exponentially weighted expected returns estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:ignkwargs])

# Returns

  - `mu::Matrix{<:Number}`: The expected returns, a `(1, N)` matrix if `dims == 1` or an `(N, 1)` matrix if `dims == 2`. An asset with fewer than `me.min_obs` valid observations is `NaN`, and so is an asset that is inactive at the last observation.

# Related

  - [`ExpWeightedExpectedReturns`](@ref)
  - [`active_mask_moment`](@ref)
  - [`Statistics.mean(me::AbstractExpectedReturnsEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.mean(me::ExpWeightedExpectedReturns, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)
    return active_mask_moment(Statistics.mean, me, X, pnl; dims = dims, kwargs...)
end
"""
    partial_fit!(
        me::ExpWeightedExpectedReturns,
        X::MatNum;
        dims::Int = 1,
        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
        kwargs...
    ) -> ExpWeightedExpectedReturns

Fold a block of observations into the estimator's own online mean state.

The estimator keeps the state in its `cache` field, so a second call continues the recursion and does not start it again. A partial-fit state is the one Result that an estimator can hold.

# Arguments

  - `me`: Exponentially weighted expected returns estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `amsk`: Optional boolean matrix with the same size as `X`.
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `amsk` is not `nothing`, `size(X) == size(amsk)`.
  - If `me.cache` is not `nothing`, it holds as many assets as `X`.

# Returns

  - `me::ExpWeightedExpectedReturns`: The estimator, with `cache` holding the state after the block.

# Related

  - [`ExpWeightedExpectedReturns`](@ref)
  - [`ExpWeightedExpectedReturnsState`](@ref)
  - [`exp_weighted_pass!`](@ref)
  - [`Statistics.mean(me::ExpWeightedExpectedReturns; kwargs...)`](@ref)
"""
function partial_fit!(me::ExpWeightedExpectedReturns{<:Any, <:Any, <:Any,
                                                     <:Option{<:ExpWeightedExpectedReturnsState}},
                      X::MatNum; dims::Int = 1,
                      amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    cache = exp_weighted_pass!(Returns(nothing), me, X, dims, amsk, me.cache)
    return cache === me.cache ? me : rebuild_struct(me, (; cache = cache))
end
"""
    partial_fit!(
        me::ExpWeightedExpectedReturns,
        x::VecNum;
        amsk::Option{<:AbstractVector{<:Bool}} = nothing,
        kwargs...
    ) -> ExpWeightedExpectedReturns

Fold one observation into the estimator's own online mean state.

The entries of `x` are the returns of the assets at one observation. The method folds `x` as one row of the matrix method, for a caller that gets the observations one at a time.

# Arguments

  - `me`: Exponentially weighted expected returns estimator.
  - `x::VecNum`: One observation, with one entry per asset.
  - `amsk`: Optional boolean vector with the same length as `x`.
  - $(arg_dict[:ignkwargs])

# Validation

  - If `amsk` is not `nothing`, `length(x) == length(amsk)`.
  - If `me.cache` is not `nothing`, it holds as many assets as `x`.

# Returns

  - `me::ExpWeightedExpectedReturns`: The estimator, with `cache` holding the state after the observation.

# Examples

```jldoctest
julia> X = [0.01 -0.02; -0.015 0.03; 0.02 -0.01; -0.005 0.012];

julia> me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2);

julia> one_at_a_time = foldl((c, i) -> partial_fit!(c, view(X, i, :)), axes(X, 1); init = me);

julia> isequal(mean(one_at_a_time), mean(me, X))
true
```

# Related

  - [`partial_fit!(me::ExpWeightedExpectedReturns, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)`](@ref)
  - [`ExpWeightedExpectedReturns`](@ref)
"""
function partial_fit!(me::ExpWeightedExpectedReturns{<:Any, <:Any, <:Any,
                                                     <:Option{<:ExpWeightedExpectedReturnsState}},
                      x::VecNum; amsk::Option{<:AbstractVector{<:Bool}} = nothing,
                      kwargs...)
    return partial_fit!(me, permutedims(x); dims = 1, amsk = if isnothing(amsk)
                            nothing
                        else
                            permutedims(amsk)
                        end)
end
"""
    Statistics.mean(
        me::ExpWeightedExpectedReturns,
        state::ExpWeightedExpectedReturnsState;
        kwargs...
    ) -> Matrix{<:Number}

Read the exponentially weighted expected returns out of a state the caller holds.

The method calls [`exp_weighted_moment`](@ref), and shapes its vector as one row with [`asset_axis_moment`](@ref). [`ExpWeightedExpectedReturns`](@ref) states the mathematics.

# Arguments

  - `me`: Exponentially weighted expected returns estimator.
  - `state::ExpWeightedExpectedReturnsState`: The state to read.
  - $(arg_dict[:ignkwargs])

# Returns

  - `mu::Matrix{<:Number}`: The expected returns, a `(1, N)` matrix, the shape of `mean(me, X)`. An asset that is inactive, or that has fewer than `me.min_obs` valid observations, is `NaN`.

# Related

  - [`ExpWeightedExpectedReturnsState`](@ref)
  - [`exp_weighted_moment`](@ref)
  - [`Statistics.mean(me::ExpWeightedExpectedReturns; kwargs...)`](@ref)
"""
function Statistics.mean(me::ExpWeightedExpectedReturns,
                         state::ExpWeightedExpectedReturnsState; kwargs...)
    return asset_axis_moment(exp_weighted_moment(state, me), 1)
end
"""
    Statistics.mean(me::ExpWeightedExpectedReturns; kwargs...) -> Matrix{<:Number}

Read the exponentially weighted expected returns out of the estimator's own state.

[`partial_fit!`](@ref) leaves the state in the `cache` field, and this method reads the expected returns out of it. An estimator that has had no observation holds no state, so the method refuses the call and does not answer with a zero.

# Arguments

  - `me`: Exponentially weighted expected returns estimator carrying a state.
  - $(arg_dict[:ignkwargs])

# Validation

  - `me.cache` is not `nothing`. An `ArgumentError` is thrown otherwise.

# Returns

  - `mu::Matrix{<:Number}`: The expected returns, a `(1, N)` matrix, the shape of `mean(me, X)`. An asset that is inactive, or that has fewer than `me.min_obs` valid observations, is `NaN`.

# Examples

```jldoctest
julia> X = [0.01 -0.02; -0.015 0.03; 0.02 -0.01; -0.005 0.012];

julia> me = partial_fit!(ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2), X);

julia> size(mean(me))
(1, 2)

julia> mean(ExpWeightedExpectedReturns())
ERROR: ArgumentError: `me` holds no partial-fit state, so there is nothing to read. Call `partial_fit!(me, X)` first, or `mean(me, X)` for a fit over a whole sample.
[...]
```

# Related

  - [`partial_fit!(me::ExpWeightedExpectedReturns, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)`](@ref)
  - [`Statistics.mean(me::ExpWeightedExpectedReturns, state::ExpWeightedExpectedReturnsState; kwargs...)`](@ref)
  - [`ExpWeightedExpectedReturnsState`](@ref)
"""
function Statistics.mean(me::ExpWeightedExpectedReturns; kwargs...)
    state = me.cache
    @argcheck(!isnothing(state),
              ArgumentError("`me` holds no partial-fit state, so there is nothing to read. Call `partial_fit!(me, X)` first, or `mean(me, X)` for a fit over a whole sample."))
    return mean(me, state)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses to merge two [`ExpWeightedExpectedReturnsState`](@ref).

The state of two consecutive blocks is ``S = \\lambda^{n_b} S_a + S_b``, where ``S_a`` is the state of the first block, ``S_b`` the state of the second block from a cold start, and ``n_b`` the count of valid observations of the asset in the second block. That holds only when no asset resets inside the second block. The state records the count after a reset and not the reset itself, so the two cases cannot be told apart, and a merge would keep a history that the reset removed. Fold the second block into the first with [`partial_fit!`](@ref) instead.

# Arguments

  - `a`: State of the first block.
  - `b`: State of the second block.

# Validation

  - The pair is refused with an `ArgumentError`.

# Related

  - [`ExpWeightedExpectedReturnsState`](@ref)
  - [`merge_states`](@ref)
  - [`assert_mergeable_states`](@ref)
"""
function merge_states(a::ExpWeightedExpectedReturnsState,
                      b::ExpWeightedExpectedReturnsState)
    assert_mergeable_states(a, b)
    return throw(ArgumentError("an `ExpWeightedExpectedReturnsState` pair does not merge, because the state does not record whether an asset reset inside the second block. A reset zeroes the count that the fold would read, so the two histories are indistinguishable. Fold the second block into the first with `partial_fit!` instead."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Copies an [`ExpWeightedExpectedReturnsState`](@ref), so the copy shares no array with the original.

This is the `copy` method of the [`AbstractPartialFitState`](@ref) interface. [`partial_fit`](@ref) calls it before it folds, so the state of the caller does not change. The method copies each of the three arrays.

# Arguments

  - `x`: The state to copy.

# Returns

  - `state::ExpWeightedExpectedReturnsState`: A new state, equal to `x`, with new arrays.

# Related

  - [`ExpWeightedExpectedReturnsState`](@ref)
  - [`partial_fit`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
function Base.copy(x::ExpWeightedExpectedReturnsState)
    return ExpWeightedExpectedReturnsState(copy(x.mu), copy(x.obs_count), copy(x.active))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Slices an [`ExpWeightedExpectedReturnsState`](@ref) to the selected assets.

The recursion of one asset reads the returns of that asset alone. The slice of the state is the state of the sliced universe, entry for entry. The slice copies by index and does not use a `view`. With a `view`, a later [`partial_fit!`](@ref) on the viewed estimator writes into the arrays of the original estimator.

# Arguments

  - `x`: The state to slice.
  - `i`: The index or the indices of the assets to keep.
  - `args...`: More positional arguments, which the method ignores.

# Returns

  - `state::ExpWeightedExpectedReturnsState`: The state of the same sample over the selected assets.

# Related

  - [`ExpWeightedExpectedReturnsState`](@ref)
  - [`port_opt_view`](@ref)
  - [`partial_fit!`](@ref)
"""
function port_opt_view(x::ExpWeightedExpectedReturnsState, i, args...)
    i = label_positions(nothing, i, "asset")
    return ExpWeightedExpectedReturnsState(x.mu[i], x.obs_count[i], x.active[i])
end

# An exponentially weighted recursion folds in every configuration (see
# [`supports_partial_fit`](@ref)).
function supports_partial_fit(::ExpWeightedExpectedReturns)
    return true
end
function reads_active_mask(::ExpWeightedExpectedReturns)
    return true
end
public zero_start_mean
export ExpWeightedExpectedReturns, HalfLifeWarmup, ScaledHalfLifeDecay, ZeroStartDebias
