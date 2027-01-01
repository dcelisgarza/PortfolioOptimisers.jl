"""
$(DocStringExtensions.TYPEDEF)

Measures the mean of the portfolio returns, or the mean of their logarithmic returns.

The measure is an [`AbstractNonOptimisationRiskMeasure`](@ref). It is a return and not a risk, so the type bound of every optimiser refuses it. An optimiser reads the expected return through its objective function, such as [`MaximumReturn`](@ref). A larger mean is better, so [`bigger_is_better`](@ref) returns `true`, and an asset selection or a parameter search keeps the largest mean. The measure is the numerator of [`MeanReturnRiskRatio`](@ref).

# Mathematical definition

For `log_returns = false`, the arithmetic mean:

```math
\\begin{align}
\\bar{x} &= \\frac{1}{T} \\sum_{t=1}^{T} x_t\\,.
\\end{align}
```

Where:

  - ``\\bar{x}``: Arithmetic mean portfolio return.
  - $(math_dict[:xret])
  - $(math_dict[:T])

For `log_returns = true`, the mean of the logarithmic returns:

```math
\\begin{align}
\\bar{x}_{\\log} &= \\frac{1}{T} \\sum_{t=1}^{T} \\log(1 + x_t)\\,.
\\end{align}
```

Where:

  - ``\\bar{x}_{\\log}``: Mean of the logarithmic portfolio returns.
  - $(math_dict[:xret])
  - $(math_dict[:T])

When `w` holds observation weights ``\\omega_t``, each form takes the weighted mean. The first form is then ``\\sum_{t} \\omega_t x_t / \\sum_{t} \\omega_t``, and the second form puts ``\\log(1 + x_t)`` in place of ``x_t``.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MeanReturn(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        w::Option{<:ObsWeights} = nothing,
        log_returns::Bool = false
    ) -> MeanReturn

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:oow_rm])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::MeanReturn)(x::VecNum)

Computes the mean return of the net portfolio returns `x`. [`expected_risk`](@ref) charges the fees before the call.

## Arguments

  - `x::VecNum`: Net portfolio returns.

# Examples

```jldoctest
julia> MeanReturn()
MeanReturn
     settings ┼ HierarchicalRiskMeasureSettings
              │   scale ┴ Float64: 1.0
            w ┼ nothing
  log_returns ┴ Bool: false
```

# Related

  - [`AbstractNonOptimisationRiskMeasure`](@ref)
  - [`MeanReturnRiskRatio`](@ref)
  - [`ExpectedReturn`](@ref): the expected return of a prior, which a `JuMP` optimiser reads.
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct MeanReturn <: AbstractNonOptimisationRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    If `true`, the measure takes the mean of `log1p.(x)`, the logarithmic returns. If `false`, it takes the mean of `x`.
    """
    log_returns
    function MeanReturn(settings::HierarchicalRiskMeasureSettings, w::Option{<:ObsWeights},
                        log_returns::Bool)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(w), typeof(log_returns)}(settings, w,
                                                                     log_returns)
    end
end
function MeanReturn(;
                    settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                    w::Option{<:ObsWeights} = nothing,
                    log_returns::Bool = false)::MeanReturn
    return MeanReturn(settings, w, log_returns)
end
function (r::MeanReturn)(x::VecNum)
    if r.log_returns
        x = log1p.(x)
    end
    return sample_mean(x, checked_observation_weights(r.w, x))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the mean portfolio return in excess of a risk-free rate, per unit of risk.

The numerator is the mean of [`MeanReturn`](@ref) `ret` less the risk-free rate `rf`, and the denominator is the risk of `r`. With a [`StandardDeviation`](@ref) in `r` and the arithmetic mean in `ret`, the ratio is the reward-to-variability ratio of [sharpe1966](@cite), the Sharpe ratio. Another risk measure in `r` gives a generalisation of that ratio.

A larger ratio is better, so [`bigger_is_better`](@ref) returns `true`. The ratio is an [`AbstractNonOptimisationRiskMeasure`](@ref), because it is not a risk, and the type bound of every optimiser refuses it. The objective [`MaximumRatio`](@ref) of a `JuMP` optimiser maximises a ratio of this kind. A risk that is only the round-off of the returns is zero, as `constant` decides through [`return_risk_ratio`](@ref). The quotient follows IEEE division. A zero risk gives `Inf` for a positive numerator, `NaN` for a zero numerator and `-Inf` for a negative numerator. [`needs_previous_weights`](@ref) answers as `r` does.

# Mathematical definition

```math
\\begin{align}
\\mathrm{MRRR}(\\boldsymbol{x}) &= \\frac{\\bar{x} - r_f}{\\rho(\\boldsymbol{x})}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{MRRR}(\\boldsymbol{x})``: Mean return to risk ratio.
  - $(math_dict[:xret])
  - ``\\bar{x}``: Mean portfolio return of `ret`.
  - ``r_f``: Risk-free rate `rf`.
  - ``\\rho(\\boldsymbol{x})``: Risk of `r`. A vector `r` gives one number through `sca`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MeanReturnRiskRatio(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        ret::MeanReturn = MeanReturn(),
        r::BaseRM_VecBaseRM = ConditionalValueatRisk(),
        sca::Option{<:AbstractScalariser} = nothing,
        rf::Number = 0.0,
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> MeanReturnRiskRatio

Keywords correspond to the struct's fields.

## Multiplicity

`r` takes one risk measure or a vector of them. `sca` scalarises a vector into **one** number, and weights each element by its own `settings.scale`. The field beats the `sca` keyword of a caller, so a value that this type reports always uses the scalariser that the type names.

!!! warning

    A vector `r` of one measure type whose elements differ in a type parameter has a `UnionAll` element type. When the elements differ in the type of a part that the bind of a data benchmark reads, the bind cannot find from the type whether the vector holds a data benchmark. Such a part is a slot that takes a Deferred Quantity, such as `sigma` in `[Variance(), Variance(; sigma = S)]`, the `tr` of a [`TrackingRiskMeasure`](@ref), or a side of a nested ratio. Then each bind of a data benchmark allocates, also when the vector holds none, and Julia cannot infer the type of the bound ratio. A vector whose elements differ in another part only, such as two [`ConditionalValueatRisk`](@ref) with different `w`, costs nothing. To get the compiled path, narrow the vector yourself with [`concrete_typed_array`](@ref), such as `r = concrete_typed_array([Variance(), Variance(; sigma = S)])`. The ratio keeps the vector that you give, and does not narrow it, because each [`factory`](@ref) and each [`port_opt_view`](@ref) of the ratio rebuilds `r` and would pay the copy again. A [`port_opt_view`](@ref) can give a narrowed `r` back with the `UnionAll` element type. A head takes that view before the bind when an asset is not investable, so there the narrowing gives no gain.

## Validation

  - If `r` is a vector: `!isempty(r)`.
  - $(val_dict[:rf])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ret`: Recursively updated through [`factory`](@ref).
  - `r`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `r`: Recursively viewed through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> MeanReturnRiskRatio()
MeanReturnRiskRatio
  settings ┼ HierarchicalRiskMeasureSettings
           │   scale ┴ Float64: 1.0
       ret ┼ MeanReturn
           │      settings ┼ HierarchicalRiskMeasureSettings
           │               │   scale ┴ Float64: 1.0
           │             w ┼ nothing
           │   log_returns ┴ Bool: false
         r ┼ ConditionalValueatRisk
           │   settings ┼ RiskMeasureSettings
           │            │   scale ┼ Float64: 1.0
           │            │      ub ┼ nothing
           │            │     rke ┴ Bool: true
           │      alpha ┼ Float64: 0.05
           │          w ┴ nothing
       sca ┼ nothing
        rf ┼ Float64: 0.0
  constant ┴ PriceRatioRoundOff()
```

# Related

  - [`AbstractNonOptimisationRiskMeasure`](@ref)
  - [`MeanReturn`](@ref)
  - [`AbstractBaseRiskMeasure`](@ref)
  - [`NonOptimisationRiskRatio`](@ref): a ratio of any two measures.
  - [`MaximumRatio`](@ref)

# References

  - $(ref_dict[:sharpe1966]) Pages 122–123.
"""
@propagatable @concrete struct MeanReturnRiskRatio <: AbstractNonOptimisationRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:rt_mean])
    """
    @fprop ret
    """
    $(field_dict[:rk])
    """
    @fprop @vprop r
    """
    $(field_dict[:sca_rk])
    """
    sca
    """
    $(field_dict[:rf])
    """
    rf
    """
    $(field_dict[:constant_series])
    """
    constant
    function MeanReturnRiskRatio(settings::HierarchicalRiskMeasureSettings, ret::MeanReturn,
                                 r::BaseRM_VecBaseRM, sca::Option{<:AbstractScalariser},
                                 rf::Number, constant::AbstractConstantSeriesRule)
        if isa(r, VecBaseRM)
            @argcheck(!isempty(r), IsEmptyError("r cannot be empty"))
        end
        @argcheck(isfinite(rf), IsNonFiniteError("rf must be finite, got $rf"))
        return new{typeof(settings), typeof(ret), typeof(r), typeof(sca), typeof(rf),
                   typeof(constant)}(settings, ret, r, sca, rf, constant)
    end
end
function MeanReturnRiskRatio(;
                             settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                             ret::MeanReturn = MeanReturn(),
                             r::BaseRM_VecBaseRM = ConditionalValueatRisk(),
                             sca::Option{<:AbstractScalariser} = nothing, rf::Number = 0.0,
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff())::MeanReturnRiskRatio
    return MeanReturnRiskRatio(settings, ret, r, sca, rf, constant)
end
# Deferrable slots — see `deferred_slots`. `ret` is bounded to `MeanReturn`, which defers
# nothing, so only the risk side is declared.
deferred_slots(r::MeanReturnRiskRatio) = (; r = r.r)
"""
    reader_frames(r::MeanReturnRiskRatio, path::AbstractString,
                  refit::Bool) -> ReturnsFrames

Return the frames of the readers inside the risk side of a [`MeanReturnRiskRatio`](@ref), for the frame walk of a head.

The risk side `r` can hold a risk measure with a reader, such as an [`UncertaintySetVariance`](@ref). Each of those readers belongs to the group of the head that holds the measure, so the method walks every field of `r` with [`composite_frames`](@ref). A field that holds no reader adds nothing, and a measure with no reader builds no path.

# Arguments

  - `r`: The risk measure.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of the fields of `r`.

# Related

  - [`reader_frames`](@ref)
  - [`composite_frames`](@ref)
  - [`MeanReturnRiskRatio`](@ref)
"""
function reader_frames(r::MeanReturnRiskRatio, path::AbstractString, refit::Bool)
    return composite_frames(r, path, refit)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether [`MeanReturnRiskRatio`](@ref) `r` reads the previous portfolio weights.

The method returns `needs_previous_weights(r.r)`. The return side `ret` is a [`MeanReturn`](@ref), which never reads them. A vector `r` reads them when one of its measures does, such as a [`TurnoverRiskMeasure`](@ref) whose `fixed` is `false`.

# Related

  - [`MeanReturnRiskRatio`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function needs_previous_weights(r::MeanReturnRiskRatio)
    return needs_previous_weights(r.r)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether [`MeanReturnRiskRatio`](@ref) `r` supports evaluation on a precomputed return series.

Returns `true` only when both the return measure `ret` and the risk measure `r` support precomputed returns.

# Related

  - [`MeanReturnRiskRatio`](@ref)
  - [`supports_precomputed_returns`](@ref)
  - [`expected_risk_from_returns`](@ref)
"""
function supports_precomputed_returns(r::MeanReturnRiskRatio)
    return supports_precomputed_returns(r.ret) && supports_precomputed_returns(r.r)
end
# Precomputed-returns contract: decompose onto the series, as the `(w, X, fees)` method of
# `expected_risk` does. `r` routes through `expected_risk_from_returns`, because the field may
# hold a vector of measures, which is not callable.
function (r::MeanReturnRiskRatio)(x::VecNum)
    return return_risk_ratio(r.constant, r.sca, r.r, expected_risk_from_returns(r.ret, x),
                             r.rf, expected_risk_from_returns(r.sca, r.r, x),
                             one(eltype(x)), length(x))
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the third central moment of the portfolio returns, or the standardised skewness when `ve` is a variance estimator.

The moment has the divisor ``T``. When `ve` is `nothing`, the measure reports the moment as it is. When `ve` is a variance estimator, the measure divides the moment by the cube of the standard deviation of the same deviations, so it reports the skewness coefficient, which has no units. The field `ve` of [`HighOrderMoment`](@ref) makes the same choice for the moments of order three and four. Both values measure the asymmetry of the returns, and a larger value is better, so [`bigger_is_better`](@ref) returns `true`.

The measure is an [`AbstractNonOptimisationRiskMeasure`](@ref). The library has no `JuMP` model of it, so the type bound of every optimiser refuses it. Each value can be negative, so neither value is a risk that a hierarchical optimiser can allocate by. It serves reports, and the scores of an asset selection or a parameter search. [`Skewness`](@ref) reads the third moment from a coskewness matrix instead, which is the term that [`VarianceSkewKurtosis`](@ref) bounds.

# Mathematical definition

```math
\\begin{align}
\\delta_t &= x_t - \\mu\\,, \\\\
m_3(\\boldsymbol{x}) &= \\frac{1}{T} \\sum_{t=1}^{T} \\delta_t^3\\,, \\\\
\\mathrm{Skew}(\\boldsymbol{x}) &= \\frac{m_3(\\boldsymbol{x})}{\\hat{\\sigma}^3}\\,, \\\\
\\hat{\\sigma}^2 &= f \\sum_{t=1}^{T} \\delta_t^2\\,.
\\end{align}
```

Where:

  - ``m_3(\\boldsymbol{x})``: Third central moment of the portfolio returns, the value when `ve` is `nothing`.
  - ``\\mathrm{Skew}(\\boldsymbol{x})``: Standardised skewness of the portfolio returns, the value when `ve` is a variance estimator.
  - $(math_dict[:xret])
  - $(math_dict[:T])
  - ``\\mu``: Centre of the moment. [`calc_moment_target`](@ref) states it for each type of `mu`.
  - ``\\delta_t``: Centred portfolio return at observation ``t``.
  - ``\\hat{\\sigma}``: Standard deviation of the deviations about zero, from `ve`.
  - $(math_dict[:f_ve_div])

When `w` holds observation weights ``\\omega_t``, the weighted mean ``\\sum_{t} \\omega_t \\delta_t^3 / \\sum_{t} \\omega_t`` replaces the mean, the centre takes the same weights, and so does `ve`. The default `SimpleVariance` sets `corrected = true`, so the standard deviation divides by ``T - 1`` and the moment by ``T``. The value is then ``((T - 1)/T)^{3/2}`` times the moment coefficient of skewness. Set `ve = SimpleVariance(; me = nothing, corrected = false)` for the moment coefficient.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ThirdCentralMoment(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        w::Option{<:ObsWeights} = nothing,
        mu::Option{<:MuSlot} = nothing,
        ve::Option{<:AbstractVarianceEstimator} = nothing
    ) -> ThirdCentralMoment

Keywords correspond to the struct's fields. A `w` that is not `nothing` is passed to `ve` with [`factory`](@ref), so the variance estimator reads the same weights as the measure.

## Validation

  - If `mu` is a `VecNum`: `!isempty(mu)` and `all(isfinite, mu)`.
  - If `mu` is a `Number`: `isfinite(mu)`.
  - $(val_dict[:oow_rm])

!!! warning

    A stated `mu` is pinned. It crosses a Cross-Validation fold or a subset view as the value of the whole universe, so it does not follow the refit that the optimisation runs on. A caller who wants it to follow the fit names a **Deferred Quantity** in `mu`, or leaves the slot `nothing` and lets the prior supply it.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::ThirdCentralMoment)(w::VecNum, X::MatNum, fees = nothing)
    (r::ThirdCentralMoment)(x::VecNum)

Computes the third central moment, or the standardised skewness, of the portfolio returns `X * w` net of `fees`, or of the net portfolio returns `x`. The second form needs a centre that does not read the weights, which [`supports_precomputed_returns`](@ref) reports.

## Arguments

  - `w::VecNum`: Portfolio weights vector.
  - `X::MatNum`: Asset returns matrix (``T \\times N``).
  - `fees`: Optional fee structure.
  - `x::VecNum`: Net portfolio returns.

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `mu`: A stated value is sliced to the selected indices through [`port_opt_view`](@ref). A **Deferred Quantity** passes through unsliced, and then fits on the subset.

# Examples

```jldoctest
julia> ThirdCentralMoment()
ThirdCentralMoment
  settings ┼ HierarchicalRiskMeasureSettings
           │   scale ┴ Float64: 1.0
         w ┼ nothing
        mu ┼ nothing
        ve ┴ nothing

julia> x = [0.02, -0.01, 0.03, -0.04, 0.01];

julia> ThirdCentralMoment()(x)
-9.504000000000004e-6

julia> ThirdCentralMoment(; ve = SimpleVariance())(x)
-0.44480569586797897
```

The second value is the first divided by the cube of the standard deviation of `x`, with the divisor ``T - 1``.

# Related

  - [`AbstractNonOptimisationRiskMeasure`](@ref)
  - [`AbstractVarianceEstimator`](@ref)
  - [`HighOrderMoment`](@ref): the same choice for the moments of order three and four, through its `ve`.
  - [`Skewness`](@ref): the third moment read from a coskewness matrix.
  - [`calc_moment_target`](@ref)
  - [`bigger_is_better`](@ref)
  - [`factory`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct ThirdCentralMoment <: AbstractNonOptimisationRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:oow])
    """
    @wprop w
    """
    $(field_dict[:mu_slot])
    """
    @vprop mu
    """
    Variance estimator of the standard deviation that divides the moment, or `nothing` for the moment as it is. The estimator reads the deviations about zero, so its own `me` does not enter. A covariance estimator has no variance of one vector of returns, so the slot takes an [`AbstractVarianceEstimator`](@ref) alone.
    """
    ve
    function ThirdCentralMoment(settings::HierarchicalRiskMeasureSettings,
                                w::Option{<:ObsWeights}, mu::Option{<:MuSlot},
                                ve::Option{<:AbstractVarianceEstimator})
        assert_nonempty_nonneg_finite_val(w, :w)
        if isa(mu, VecNum)
            @argcheck(!isempty(mu), IsEmptyError("mu cannot be empty"))
            @argcheck(all(isfinite, mu),
                      IsNonFiniteError("all elements of mu must be finite"))
        elseif isa(mu, Number)
            @argcheck(isfinite(mu), IsNonFiniteError("mu must be finite, got $mu"))
        end
        return new{typeof(settings), typeof(w), typeof(mu), typeof(ve)}(settings, w, mu, ve)
    end
end
function ThirdCentralMoment(;
                            settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                            w::Option{<:ObsWeights} = nothing,
                            mu::Option{<:MuSlot} = nothing,
                            ve::Option{<:AbstractVarianceEstimator} = nothing)::ThirdCentralMoment
    return ThirdCentralMoment(settings, w, mu, factory(ve, w))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Create a [`ThirdCentralMoment`](@ref) whose observation weights and `mu` come from the measure, or from the prior result `pr` where the measure states none.

A measure whose `mu` is `nothing` takes `pr.mu`, or its one-period image when `pr` states a `horizon`. The returns that the target centres describe one period. A [`@pprop`](@ref) tag on `mu` reads `pr.mu` as it is, so the field has none, and this method is written by hand, as for [`HighOrderMoment`](@ref).

# Algorithm

 1. Resolve a **Deferred Quantity** in `mu` with [`resolve_deferred_quantities`](@ref), giving `r`.
 2. Select `w`, the weights of `r` or else `pr.w`, with [`nothing_scalar_array_selector`](@ref).
 3. Select `mu`, the target of `r` or else the mean of `pr` over one period, from [`one_period_mean`](@ref).
 4. Rebuild `r` with `w` and `mu`, with [`rebuild_struct`](@ref). It calls the keyword constructor, which passes `w` to `ve` with [`factory`](@ref). `r.settings` does not change.

# Validation

  - When the measure states no `mu` and `pr` states a `horizon`, the rules of [`one_period_mean`](@ref). A mean at or below -1 over the horizon has no one-period image, and raises a [`SingularFitError`](@ref).

# Related

  - [`ThirdCentralMoment`](@ref)
  - [`AbstractPriorResult`](@ref)
  - [`factory`](@ref)
  - [`nothing_scalar_array_selector`](@ref)
  - [`one_period_mean`](@ref)
  - [`rebuild_struct`](@ref)
"""
function factory(r::ThirdCentralMoment, pr::AbstractPriorResult, args...; kwargs...)
    r = resolve_deferred_quantities(r, pr)
    w = nothing_scalar_array_selector(r.w, pr.w)
    mu = isnothing(r.mu) ? one_period_mean(pr) : r.mu
    return rebuild_struct(r, (; w = w, mu = mu))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve a **Deferred Quantity** in [`ThirdCentralMoment`](@ref)'s `mu` slot against prior result `pr`. The measure carries one prior-derived slot, so the slot itself admits the estimator and there is no fan-out to make.

# Related

  - [`ThirdCentralMoment`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`resolve_target_slot`](@ref)
"""
function resolve_deferred_quantities(r::ThirdCentralMoment, pr::AbstractPriorResult,
                                     ::Any = nothing)
    return r
end
function resolve_deferred_quantities(r::ThirdCentralMoment{<:Any, <:Any,
                                                           <:DeferredQuantity},
                                     pr::AbstractPriorResult, ::Any = nothing)
    return rebuild_with_slots(r, (; mu = resolve_target_slot(r.mu, pr)))
end
# Deferrable slots — see `deferred_slots`.
deferred_slots(r::ThirdCentralMoment) = (; mu = r.mu)
"""
    calc_moment_target(::ThirdCentralMoment{<:Any, Nothing, Nothing}, ::Any, x::VecNum)
    calc_moment_target(r::ThirdCentralMoment{<:Any, <:StatsBase.AbstractWeights, Nothing}, ::Any, x::VecNum)
    calc_moment_target(r::ThirdCentralMoment{<:Any, <:Any, <:VecNum}, w::VecNum, ::Any)
    calc_moment_target(r::ThirdCentralMoment{<:Any, <:Any, <:VectorScalar}, w::VecNum, ::Any)
    calc_moment_target(r::ThirdCentralMoment{<:Any, <:Any, <:Number}, ::Any, ::Any)

Compute the centre ``\\mu`` about which [`ThirdCentralMoment`](@ref) takes its moment.

The method dispatches on the types of `r.w` and `r.mu`. Observation weights in `r.w` change the mean of `x`, and do not change a stated `mu`. A per-asset `mu` is gross, so [`calc_deviations_vec`](@ref) subtracts the mean fee per period from it.

# Mathematical definition

```math
\\begin{align}
\\mu &= \\begin{cases}
  \\frac{1}{T} \\sum_{t=1}^{T} x_t & \\texttt{mu} \\text{ and } \\texttt{w} \\text{ are } \\texttt{nothing}\\,, \\\\
  \\sum_{t=1}^{T} \\omega_t x_t \\Big/ \\sum_{t=1}^{T} \\omega_t & \\texttt{mu} \\text{ is } \\texttt{nothing} \\text{ and } \\texttt{w} \\text{ holds weights}\\,, \\\\
  \\boldsymbol{w}^\\intercal \\boldsymbol{\\mu} & \\texttt{mu} \\text{ is a vector}\\,, \\\\
  \\boldsymbol{w}^\\intercal \\boldsymbol{v} + s & \\texttt{mu} \\text{ is a } \\texttt{VectorScalar}\\,, \\\\
  \\mu_0 & \\texttt{mu} \\text{ is a number}\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:xret])
  - $(math_dict[:T])
  - ``\\omega_t``: Observation weight of observation ``t``, from `r.w`.
  - $(math_dict[:w_port])
  - ``\\boldsymbol{\\mu}``: Vector `mu`, one centre for each asset.
  - ``\\boldsymbol{v}``, ``s``: The fields `v` and `s` of a [`VectorScalar`](@ref) `mu`.
  - ``\\mu_0``: Number `mu`.

# Related

  - [`ThirdCentralMoment`](@ref)
  - [`calc_moment_target`](@ref)
  - [`calc_deviations_vec`](@ref)
"""
function calc_moment_target(::ThirdCentralMoment{<:Any, Nothing, Nothing}, ::Any, x::VecNum)
    return sample_mean(x)
end
function calc_moment_target(r::ThirdCentralMoment{<:Any, <:StatsBase.AbstractWeights,
                                                  Nothing}, ::Any, x::VecNum)
    return sample_mean(x, r.w)
end
function calc_moment_target(r::ThirdCentralMoment{<:Any, <:Any, <:VecNum}, w::VecNum, ::Any)
    return LinearAlgebra.dot(w, r.mu)
end
function calc_moment_target(r::ThirdCentralMoment{<:Any, <:Any, <:VectorScalar}, w::VecNum,
                            ::Any)
    return LinearAlgebra.dot(w, r.mu.v) + r.mu.s
end
function calc_moment_target(r::ThirdCentralMoment{<:Any, <:Any, <:Number}, ::Any, ::Any)
    return r.mu
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the deviations ``\\delta_t`` of the net portfolio returns from the centre of a [`ThirdCentralMoment`](@ref) `r`.

# Algorithm

 1. Compute `x`, the portfolio returns net of `fees`, with [`calc_net_returns`](@ref).
 2. Compute `tgt`, the centre of [`calc_moment_target`](@ref) less the mean fee per observation of [`moment_target_fees`](@ref). The fee is not zero only for a per-asset `mu`, which states a gross expected return.
 3. Return `x .- tgt`.

# Related

  - [`ThirdCentralMoment`](@ref)
  - [`calc_deviations_vec`](@ref)
  - [`calc_moment_target`](@ref)
"""
function calc_deviations_vec(r::ThirdCentralMoment, w::VecNum, X::MatNum,
                             fees::Option{<:Fees} = nothing)
    x = calc_net_returns(w, X, fees)
    tgt = calc_moment_target(r, w, x) - moment_target_fees(r.mu, w, fees, length(x))
    return x .- tgt
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the deviations ``\\delta_t`` of a precomputed series of portfolio returns `x` from the centre of a [`ThirdCentralMoment`](@ref) `r`.

The precomputed-returns functor `r(x::VecNum)` calls this method. The series carries no weights, so the centre is one that [`supports_precomputed_returns`](@ref) accepts: the mean of `x`, its weighted mean, or a number. A per-asset `mu` raises a `MethodError`.

# Related

  - [`ThirdCentralMoment`](@ref)
  - [`calc_deviations_vec`](@ref)
  - [`calc_moment_target`](@ref)
"""
function calc_deviations_vec(r::ThirdCentralMoment, x::VecNum)
    return x .- calc_moment_target(r, nothing, x)
end
function moment_risk(r::ThirdCentralMoment{<:Any, <:Option{<:StatsBase.AbstractWeights},
                                           <:Any, Nothing}, val::VecNum)
    val .= val .^ 3
    return isnothing(r.w) ? Statistics.mean(val) : Statistics.mean(val, r.w)
end
function moment_risk(r::ThirdCentralMoment{<:Any, <:Option{<:StatsBase.AbstractWeights},
                                           <:Any, <:AbstractVarianceEstimator}, val::VecNum)
    sigma = Statistics.std(r.ve, val; mean = zero(eltype(val)))
    val .= val .^ 3
    res = isnothing(r.w) ? Statistics.mean(val) : Statistics.mean(val, r.w)
    return res / sigma^3
end
# Evaluation entry points — see `MomentRiskMeasures` in `25_RiskMeasureTools.jl`.

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::MeanReturn) = NetReturnsInput()
risk_input_kind(::ThirdCentralMoment) = WeightsReturnsFeesInput()
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether [`ThirdCentralMoment`](@ref) `r` supports precomputed-return evaluation.

The method returns [`weight_independent_target`](@ref) of `r.mu`. That is `true` when `mu` is `nothing` or a number, and `false` for a per-asset `mu`, which reads the asset weights.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`weight_independent_target`](@ref)
  - [`ThirdCentralMoment`](@ref)
"""
supports_precomputed_returns(r::ThirdCentralMoment) = weight_independent_target(r.mu)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true`, because a larger third central moment is better, standardised or not.

The moment has the sign of the skewness, and [`bigger_is_better`](@ref) of [`Skewness`](@ref) also returns `true`. The standard deviation is positive, so the standardised value has the sign of the moment. The generic method for an [`AbstractBaseRiskMeasure`](@ref) returns `false`. The asset selection, the parameter search and the ranking of cross-validation results read this trait to choose the direction of the score.

# Related

  - [`ThirdCentralMoment`](@ref)
  - [`bigger_is_better`](@ref)
"""
function bigger_is_better(::ThirdCentralMoment)::Bool
    return true
end

export MeanReturn, ThirdCentralMoment, MeanReturnRiskRatio
