"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that state when the online step of an empirical prior records the estimation mask.

The estimation mask of an [`AssetPanel`](@ref) says which assets enter an estimate at each observation. Few estimators read it, and a record of it costs the bytes of a second mask at each step. The field `mask_record` of an [`EmpiricalPrior`](@ref) holds the rule, and `nothing` is its default. The online step then records the mask only when a member that the call with no data fits again reads it, as [`reads_estimation_mask`](@ref) answers.

# Interfaces

A rule is a marker for dispatch, and it holds no data. A new rule needs a method of [`records_estimation_mask`](@ref).

# Related

  - [`RecordEstimationMask`](@ref)
  - [`records_estimation_mask`](@ref)
  - [`reads_estimation_mask`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
abstract type AbstractMaskRecord <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Records the estimation mask at each online step of an empirical prior, also when no member of the prior reads it.

The field `mask_record` of an [`EmpiricalPrior`](@ref) takes it. Use it when a later change can give the prior a member that reads the mask. That member then has the mask of the earlier steps. The online step of an optimiser sets it when an optimiser that the head holds, such as a fallback, reads the mask.

# Constructors

    RecordEstimationMask() -> RecordEstimationMask

# Examples

```jldoctest
julia> RecordEstimationMask()
RecordEstimationMask()
```

# Related

  - [`AbstractMaskRecord`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
struct RecordEstimationMask <: AbstractMaskRecord end
"""
$(DocStringExtensions.TYPEDEF)

Empirical prior estimator for asset returns.

`EmpiricalPrior` is a low order prior estimator. It fits the mean of the asset returns with `me` and their covariance with `ce`. With a `horizon`, it fits both moments on the log-returns, scales them to the horizon, and converts them back to arithmetic returns.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    EmpiricalPrior(;
        ce::StatsBase.CovarianceEstimator = PortfolioOptimisersCovariance(),
        me::AbstractExpectedReturnsEstimator = SimpleExpectedReturns(),
        horizon::Option{<:Number} = nothing,
        fill_limit::Option{<:Real} = nothing,
        max_scenarios::Option{<:Integer} = nothing,
        cache::Option{<:AbstractPartialFitState} = nothing,
        x_src::Option{<:AbstractReturnsSource} = nothing,
        mask_record::Option{<:AbstractMaskRecord} = nothing
    ) -> EmpiricalPrior

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:ce_cov])
  - If `horizon` is not `nothing`, `horizon > 0`.
  - If `fill_limit` is not `nothing`, `0 < fill_limit <= 1`. The constructor refuses zero. Where no arm states a coverage floor, `nothing` already names every fill. The fit refuses a value above `1 - min_coverage` of the binding floor of the arms, because such a value can never fire.
  - If `max_scenarios` is not `nothing`, `max_scenarios > 0`.
  - `x_src` is `nothing`, `DataSource()` or `ExcessSource()`, see [`assert_returns_source`](@ref).
  - `ce` holds no [`FoldOnStep`](@ref), and `me` holds none below another estimator, see [`assert_fold_rule_place`](@ref). An `ArgumentError` is thrown otherwise.

## The incremental fit

The empirical prior folds its moments and carries its rows. [`partial_fit!`](@ref) folds each observation into each member of `me` and `ce` that folds, and appends the row to a [`PriorCarryState`](@ref) of its own. The one-argument [`prior`](@ref) reads `mu` and `sigma` off the state of a folded member, and `X` off the carried rows. A member that does not fold runs its batch verb over the carried rows, see [`read_member`](@ref). When both members fold, the cost of a step grows with the square of the number of assets, and not with the number of observations folded. The prior carries the rows because [`LowOrderPrior`](@ref) holds `X` for the scenario risk measures.

A step takes an Asset Panel whose estimation mask differs from its active mask. The carry folds the estimation mask into a covariance that reads it. It records the mask when a member that does not fold reads it. `mask_record = RecordEstimationMask()` records the mask at each step.

## Two caps, two names

`max_scenarios` and the `max_history` of [`Online`](@ref) are two different caps.

  - `EmpiricalPrior(; max_scenarios = w)` fits `mu` and `sigma` over every observation, and carries the last `w` rows as `X`. The cap is a property of the result, so it cuts the same rows in batch and online. No batch fit gives the same result, because the moments and the scenarios come from different windows.
  - `Online(EmpiricalPrior(); max_history = w)` cuts the whole fit to the last `w` observations. The estimator refits from the buffer, so the result equals `prior(pe, X[end - w + 1:end, :])`.

When both caps are set, the moments come from the last `max_history` observations, and `X` comes from the last `max_scenarios` of those. A `max_scenarios` at or above the number of carried observations changes nothing.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ce`: Recursively updated through [`factory`](@ref).
  - `me`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ce`: Recursively viewed through [`port_opt_view`](@ref).
  - `me`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> EmpiricalPrior()
EmpiricalPrior
          ce ┼ PortfolioOptimisersCovariance
             │   ce ┼ Covariance
             │      │          me ┼ SimpleExpectedReturns
             │      │             │   w ┴ nothing
             │      │          ce ┼ GeneralCovariance
             │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
             │      │             │    w ┴ nothing
             │      │   deviation ┼ FullDeviation()
             │      │           w ┴ nothing
             │   mp ┼ MatrixProcessing
             │      │      pdm ┼ PositiveDefinite
             │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
             │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
             │      │       dn ┼ nothing
             │      │       dt ┼ nothing
             │      │   custom ┼ nothing
             │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
          me ┼ SimpleExpectedReturns
             │   w ┴ nothing
     horizon ┼ nothing
  fill_limit ┼ nothing
       x_src ┴ nothing
```

# Related

  - [`AbstractLowOrderPriorEstimator_Asset`](@ref)
  - [`StatsBase.CovarianceEstimator`](https://juliastats.org/StatsBase.jl/stable/cov/)
  - [`AbstractExpectedReturnsEstimator`](@ref)
  - [`SimpleExpectedReturns`](@ref)
  - [`PortfolioOptimisersCovariance`](@ref)
  - [`prior`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`partial_fit!`](@ref)
  - [`PriorCarryState`](@ref)
  - [`Online`](@ref)
  - [`AbstractMaskRecord`](@ref)

# References

  - $(ref_dict[:meucci2005]) Section 2.6.5, Equations 2.219 and 2.220, Section 3.2, Equation 3.64, and Section 3.3.1, Equation 3.80.
"""
@propagatable @concrete struct EmpiricalPrior <: AbstractLowOrderPriorEstimator_Asset
    """
    $(field_dict[:ce])
    """
    @fprop @vprop ce
    """
    $(field_dict[:me])
    """
    @fprop @vprop me
    """
    $(field_dict[:horizon])
    """
    horizon
    """
    $(field_dict[:fill_limit])
    """
    fill_limit
    """
    $(field_dict[:max_scenarios])
    """
    max_scenarios
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    """
    $(field_dict[:x_src_pe])
    """
    x_src
    """
    The rule that states when the online step records the estimation mask. `nothing` records it only when a member that the prior fits again reads it.
    """
    mask_record
    function EmpiricalPrior(ce::StatsBase.CovarianceEstimator,
                            me::AbstractExpectedReturnsEstimator, horizon::Option{<:Number},
                            fill_limit::Option{<:Real}, max_scenarios::Option{<:Integer},
                            cache::Option{<:AbstractPartialFitState},
                            x_src::Option{<:AbstractReturnsSource},
                            mask_record::Option{<:AbstractMaskRecord})
        assert_covariance_estimator(ce, :ce)
        assert_returns_source(x_src, DATA_RETURNS_SOURCES, :EmpiricalPrior)
        assert_fold_rule_place(ce, :ce, "EmpiricalPrior")
        assert_fold_rule_place(me, :me, "EmpiricalPrior")
        if !isnothing(horizon)
            @argcheck(horizon > 0, DomainError(horizon, "horizon must be > 0"))
        end
        if !isnothing(fill_limit)
            @argcheck(0 < fill_limit <= 1,
                      DomainError(fill_limit,
                                  "fill_limit is a share of an investable column's own observations, so it must lie in (0, 1]. Pass `nothing`, the default, to derive it from the arms' coverage floor, or to be told about every fill where no arm states one; `1` to be told about none."))
        end
        if !isnothing(max_scenarios)
            @argcheck(max_scenarios > zero(max_scenarios),
                      DomainError(max_scenarios,
                                  "max_scenarios is the number of observations the result carries as scenarios, so it must be positive. Pass `nothing`, the default, to carry every observation the fit read."))
        end
        return new{typeof(ce), typeof(me), typeof(horizon), typeof(fill_limit),
                   typeof(max_scenarios), typeof(cache), typeof(x_src),
                   typeof(mask_record)}(ce, me, horizon, fill_limit, max_scenarios, cache,
                                        x_src, mask_record)
    end
end
function EmpiricalPrior(;
                        ce::StatsBase.CovarianceEstimator = PortfolioOptimisersCovariance(),
                        me::AbstractExpectedReturnsEstimator = SimpleExpectedReturns(),
                        horizon::Option{<:Number} = nothing,
                        fill_limit::Option{<:Real} = nothing,
                        max_scenarios::Option{<:Integer} = nothing,
                        cache::Option{<:AbstractPartialFitState} = nothing,
                        x_src::Option{<:AbstractReturnsSource} = nothing,
                        mask_record::Option{<:AbstractMaskRecord} = nothing)::EmpiricalPrior
    return EmpiricalPrior(ce, me, horizon, fill_limit, max_scenarios, cache, x_src,
                          mask_record)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of an [`EmpiricalPrior`](@ref) except `cache`, and `max_scenarios` and `mask_record` only where they are set.

The state in `cache` belongs to an incremental fit and is not part of the configuration, and it would print under the estimator at every site that renders one. Most callers leave `max_scenarios` and `mask_record` at `nothing`, and a `nothing` row would change the rendering of every estimator that holds a prior. Each row appears only when a caller sets its field. Set `set_show_nothing_fields!(:EmpiricalPrior, true)` to render all of them.

# Arguments

  - `pe`: Empirical prior estimator.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:ce, :me, :horizon, :fill_limit, :x_src)` with no scenario cap and `(:ce, :me, :horizon, :fill_limit, :max_scenarios, :x_src)` with one. A `mask_record` that is set adds `:mask_record` at the end.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(pe::EmpiricalPrior)
    cap = isnothing(pe.max_scenarios) ? () : (:max_scenarios,)
    record = isnothing(pe.mask_record) ? () : (:mask_record,)
    return (:ce, :me, :horizon, :fill_limit, cap..., :x_src, record...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

[`EmpiricalPrior`](@ref) method of [`coverage_floor`](@ref), the binding floor of its two arms.

`pe.me` and `pe.ce` can each carry a [`CoveragePolicy`](@ref). The Investable Mask is the conjunction of the two admissions, and both admissions read the same count of observations per asset. So each floor bounds every investable column, and the binding floor is the maximum of the floors that the arms state. A configuration where only one arm states a floor needs no rule of its own.

# Arguments

  - `pe`: The empirical prior estimator.

# Returns

  - `floor::Option{<:Real}`: The binding coverage floor, or `nothing` when neither arm states one.

# Related

  - [`coverage_floor`](@ref)
  - [`resolve_fill_limit`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
function coverage_floor(pe::EmpiricalPrior)
    return coverage_floor(coverage_floor(pe.me), coverage_floor(pe.ce))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Scales a pair of log-return moments to an investment horizon and converts them to arithmetic returns, in new arrays.

This is the one copy of the horizon conversion of [`EmpiricalPrior`](@ref). The batch method calls it after it fits `pe.me` and `pe.ce` on `log1p.(X)`. `prior(pe)` with no data calls it after it reads the same two moments off their states. The two routes then run the same arithmetic.

The function writes into copies of `mu` and `sigma`, never into the arrays it receives. A member estimator can return memory that it holds: [`CustomValueExpectedReturns`](@ref) with a callable `val`, a raw `StatsBase` estimator, or an estimator of the caller. A conversion in place then changes that memory, so each later fit scales the scaled moments again, and an earlier Result changes with no message. The copies keep the element types of `mu` and `sigma`.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\boldsymbol{\\mu}} &= h \\cdot \\hat{\\boldsymbol{\\mu}}_{\\log}\\,, &
\\tilde{\\mathbf{\\Sigma}} &= h \\cdot \\hat{\\mathbf{\\Sigma}}_{\\log}\\,, \\\\
\\hat{\\mu}_i &= \\exp\\!\\left(\\tilde{\\mu}_i + \\tfrac{1}{2}\\tilde{\\sigma}_{ii}\\right) - 1\\,, &
\\hat{\\sigma}_{ij} &= (\\hat{\\mu}_i + 1)(\\hat{\\mu}_j + 1)\\left(\\exp(\\tilde{\\sigma}_{ij}) - 1\\right)\\,.
\\end{align}
```

Where:

  - ``h``: Investment horizon.
  - ``\\hat{\\boldsymbol{\\mu}}_{\\log}``, ``\\hat{\\mathbf{\\Sigma}}_{\\log}``: Mean and covariance of the log-returns.
  - ``\\hat{\\mu}_i``, ``\\hat{\\sigma}_{ij}``: Arithmetic mean return and covariance.

# Algorithm

Steps 2 to 4 must run in this order. Step 3 reads the `mu` that step 2 left, which is ``\\hat{\\mu}_i + 1``, because step 4 has not yet subtracted the one. The second closed form needs that factor. If step 4 runs before step 3, each ``\\hat{\\mu}_i + 1`` becomes ``\\hat{\\mu}_i``. Entry ``(i,\\, j)`` of the covariance then falls by the factor ``\\hat{\\mu}_i \\hat{\\mu}_j / ((\\hat{\\mu}_i + 1)(\\hat{\\mu}_j + 1))``, which is about six orders of magnitude on a daily return series.

 1. Copy `mu` and `sigma`, and scale each copy by `horizon`.
 2. Overwrite the copy of `mu` with the exponential term of the first closed form. This is the arithmetic mean plus one.
 3. Overwrite the copy of `sigma` with the second closed form, whose ``\\hat{\\mu}_i + 1`` factors are the `mu` of step 2.
 4. Subtract one from the copy of `mu`.
 5. Check that each moment is finite with [`assert_finite_horizon`](@ref).

# Arguments

  - `mu`: The log-return mean. The function does not change it.
  - `sigma`: The log-return covariance. The function does not change it.
  - `horizon`: The investment horizon.

# Validation

  - The rules of [`assert_finite_horizon`](@ref). Both priors catch the error, and give the `NaN` estimate with a warning.

# Returns

  - `(mu_h, sigma_h)::Tuple{VecNum, MatNum}`: The arithmetic mean and the arithmetic covariance at the horizon, in new arrays.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`assert_finite_horizon`](@ref)
  - [`prior`](@ref)
"""
function horizon_moments(mu::VecNum, sigma::MatNum, horizon::Number)
    mu_h = copy(mu)
    sigma_h = copy(sigma)
    mu_h .*= horizon
    sigma_h .*= horizon
    mu_h .= exp.(mu_h + 0.5 * LinearAlgebra.diag(sigma_h))
    g = mu_h ⊗ mu_h
    sigma_h .= g ⊙ expm1.(sigma_h)
    mu_h .-= one(eltype(mu_h))
    assert_finite_horizon(horizon, mu_h, g, sigma_h)
    return mu_h, sigma_h
end
"""
    assert_finite_horizon(k::Number, x::ArrNum...) -> Nothing

Check that the moments over a number of periods are inside the range of their element type.

A gross return to the power of a long horizon can be larger than the largest number of the element type. A moment is then `Inf`, or `NaN` where the formula multiplies `Inf` by a covariance of zero. A prior result with such an entry describes no returns.

# Arguments

  - `k`: The number of periods.
  - `x`: The means, the covariances, and the products of gross returns that scale the covariances.

# Validation

  - No entry of `x` is infinite. Raises a [`SingularFitError`](@ref) otherwise. A `NaN` entry is an asset with no moment, so the function does not refuse it. The product of the gross returns is `Inf` where a covariance of zero turns it into `NaN`, so a caller gives that product too.

# Returns

  - `nothing`.

# Related

  - [`horizon_moments`](@ref)
  - [`compounded_mean`](@ref)
  - [`compounded_covariance`](@ref)
"""
function assert_finite_horizon(k::Number, x::ArrNum...)::Nothing
    @argcheck(!any(y -> any(isinf, y), x),
              SingularFitError("a moment of the returns over $k periods is outside the range of `$(eltype(first(x)))`, so the prior has no moments over that horizon. Give the prior a shorter horizon, or check its mean estimator"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that lift factor moments at a horizon onto the assets.

An [`EmpiricalPrior`](@ref) with a `horizon` states moments of the compounded returns over that horizon. The regression of a factor prior states its intercepts and its residual variances over one period. A rule brings the two to one horizon. The field `horizon_lift` of each factor prior holds the rule. A factor prior whose moments state no horizon does not read it.

# Interfaces

A new rule needs a method of each of these functions, with a `Number` as the horizon:

  - [`one_period_exponent`](@ref): The exponent that takes the factor moments to the period of the lift, or `nothing` when the lift reads them as they are.
  - [`horizon_exponent`](@ref): The exponent that takes the lifted asset moments to the horizon, or `nothing` when they are at the horizon already.
  - [`lift_residual`](@ref): The intercepts and the residual variances that the lift reads.

# Related

  - [`CompoundedHorizonLift`](@ref)
  - [`ScaledHorizonLift`](@ref)
  - [`FactorPrior`](@ref)
"""
abstract type AbstractHorizonLift <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Lifts the factor moments over one period, and compounds the asset moments to the horizon.

This rule is exact for returns that are independent over time and have the same moments in each period. It is the default of each factor prior. The lift reads the one-period image of the factor moments, so the intercepts, the residual variances and the factor moments all describe one period. The asset moments then compound to the horizon, with the products of the systematic part and the residual part.

# Mathematical definition

Let ``\\boldsymbol{x}`` be the returns over one period, with the mean ``\\boldsymbol{\\mu}`` and the covariance ``\\mathbf{\\Sigma}``. The mean and the covariance of the compounded returns over ``h`` periods are:

```math
\\begin{align}
\\mu_{h, i} &= (1 + \\mu_i)^h - 1\\,, \\\\
\\Sigma_{h, ij} &= \\left(\\Sigma_{ij} + (1 + \\mu_i)(1 + \\mu_j)\\right)^h - \\left((1 + \\mu_i)(1 + \\mu_j)\\right)^h\\,.
\\end{align}
```

Where:

  - ``h``: Investment horizon.
  - ``\\mu_i``, ``\\Sigma_{ij}``: Mean and covariance of the returns over one period.
  - ``\\mu_{h, i}``, ``\\Sigma_{h, ij}``: Mean and covariance of the compounded returns over the horizon.

The one-period image of horizon moments is the same map with the exponent ``1 / h``.

# Constructors

    CompoundedHorizonLift() -> CompoundedHorizonLift

# Examples

```jldoctest
julia> CompoundedHorizonLift()
CompoundedHorizonLift()
```

# Related

  - [`AbstractHorizonLift`](@ref)
  - [`ScaledHorizonLift`](@ref)
  - [`compounded_mean`](@ref)
  - [`compounded_covariance`](@ref)
"""
struct CompoundedHorizonLift <: AbstractHorizonLift end
"""
$(DocStringExtensions.TYPEDEF)

Lifts the factor moments at the horizon, and multiplies the intercepts and the residual variances by the horizon.

This rule is an approximation of [`CompoundedHorizonLift`](@ref). It leaves out the products of returns of different periods, and the products of the systematic part and the residual part. Its error grows with the horizon. Use it when the asset moments must stay linear in the factor moments, `mu = M * f_mu + h * b`.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{\\mu}_h &= \\mathbf{B} \\boldsymbol{f}_h + h \\boldsymbol{\\alpha}\\,, \\\\
\\mathbf{\\Sigma}_h &= \\mathbf{B} \\mathbf{\\Sigma}_{f, h} \\mathbf{B}^\\intercal + h \\mathbf{\\Sigma}_\\varepsilon\\,.
\\end{align}
```

Where:

  - ``h``: Investment horizon.
  - ``\\boldsymbol{\\mu}_h``, ``\\mathbf{\\Sigma}_h``: Asset mean and asset covariance at the horizon.
  - ``\\mathbf{B}``: Factor loadings.
  - ``\\boldsymbol{f}_h``, ``\\mathbf{\\Sigma}_{f, h}``: Factor mean and factor covariance at the horizon.
  - ``\\boldsymbol{\\alpha}``, ``\\mathbf{\\Sigma}_\\varepsilon``: Intercepts and residual covariance over one period.

# Constructors

    ScaledHorizonLift() -> ScaledHorizonLift

# Examples

```jldoctest
julia> ScaledHorizonLift()
ScaledHorizonLift()
```

# Related

  - [`AbstractHorizonLift`](@ref)
  - [`CompoundedHorizonLift`](@ref)
"""
struct ScaledHorizonLift <: AbstractHorizonLift end
"""
    one_period_exponent(hl::AbstractHorizonLift, horizon::Nothing) -> Nothing
    one_period_exponent(hl::ScaledHorizonLift, horizon::Number) -> Nothing
    one_period_exponent(hl::CompoundedHorizonLift, horizon::Number) -> Number

Gives the exponent that takes factor moments at the horizon to the period over which a factor prior lifts them.

[`compounded_mean`](@ref) and [`compounded_covariance`](@ref) read the exponent. `nothing` leaves the moments as they are.

# Arguments

  - `hl`: The rule of the lift.
  - `horizon`: The horizon that the factor prior result states, or `nothing`.

# Returns

  - `k::Option{<:Number}`: `1 / horizon` under [`CompoundedHorizonLift`](@ref), which is a `Rational` for an integer horizon. `nothing` under [`ScaledHorizonLift`](@ref), and for no horizon.

# Related

  - [`AbstractHorizonLift`](@ref)
  - [`horizon_exponent`](@ref)
  - [`lift_residual`](@ref)
"""
function one_period_exponent(::AbstractHorizonLift, ::Nothing)
    return nothing
end
function one_period_exponent(::ScaledHorizonLift, ::Number)
    return nothing
end
function one_period_exponent(::CompoundedHorizonLift, horizon::Number)
    return inv(horizon)
end
function one_period_exponent(::CompoundedHorizonLift, horizon::Integer)
    return 1 // horizon
end
"""
    horizon_exponent(hl::AbstractHorizonLift, horizon::Nothing) -> Nothing
    horizon_exponent(hl::ScaledHorizonLift, horizon::Number) -> Nothing
    horizon_exponent(hl::CompoundedHorizonLift, horizon::Number) -> Number

Gives the exponent that takes the lifted asset moments of a factor prior to the horizon.

It is the inverse of [`one_period_exponent`](@ref). `nothing` leaves the moments as they are.

# Arguments

  - `hl`: The rule of the lift.
  - `horizon`: The horizon that the factor prior result states, or `nothing`.

# Returns

  - `k::Option{<:Number}`: `horizon` under [`CompoundedHorizonLift`](@ref). `nothing` under [`ScaledHorizonLift`](@ref), and for no horizon.

# Related

  - [`AbstractHorizonLift`](@ref)
  - [`one_period_exponent`](@ref)
  - [`lift_residual`](@ref)
"""
function horizon_exponent(::AbstractHorizonLift, ::Nothing)
    return nothing
end
function horizon_exponent(::ScaledHorizonLift, ::Number)
    return nothing
end
function horizon_exponent(::CompoundedHorizonLift, horizon::Number)
    return horizon
end
"""
    lift_residual(hl::AbstractHorizonLift, horizon::Nothing, x) -> x
    lift_residual(hl::CompoundedHorizonLift, horizon::Number, x) -> x
    lift_residual(hl::ScaledHorizonLift, horizon::Number, x::Nothing) -> Nothing
    lift_residual(hl::ScaledHorizonLift, horizon::Number, x::VecNum_MatNum) -> VecNum_MatNum

Gives the intercepts or the residual covariance that the lift of a factor prior reads.

# Arguments

  - `hl`: The rule of the lift.
  - `horizon`: The horizon that the factor prior result states, or `nothing`.
  - `x`: Intercepts, residual variances or a residual covariance matrix over one period. `nothing` states that there is none.

# Returns

  - `x`: The argument itself, or `horizon * x` in a new array under [`ScaledHorizonLift`](@ref).

# Related

  - [`AbstractHorizonLift`](@ref)
  - [`one_period_exponent`](@ref)
  - [`horizon_exponent`](@ref)
"""
function lift_residual(::AbstractHorizonLift, ::Nothing, x)
    return x
end
function lift_residual(::CompoundedHorizonLift, ::Number, x)
    return x
end
function lift_residual(::ScaledHorizonLift, ::Number, ::Nothing)
    return nothing
end
function lift_residual(::ScaledHorizonLift, horizon::Number, x::VecNum_MatNum)
    return convert(eltype(x), horizon) * x
end
"""
    compounded_mean(mu::VecNum, k::Nothing) -> VecNum
    compounded_mean(mu::VecNum, k::Number) -> VecNum

Compounds the mean of returns to `k` periods, `(1 + mu)^k - 1` for each entry.

The returns of different periods are independent and have the same mean. A `k` below one gives the inverse of the map, so `1 / h` takes a mean at the horizon `h` back to one period. A `NaN` entry stays `NaN`. The result keeps the element type of `mu`.

# Arguments

  - `mu`: The mean of the returns.
  - `k`: The exponent, or `nothing` to return `mu` itself.

# Validation

  - The rules of [`assert_compoundable_mean`](@ref) on `mu`, and those of [`assert_finite_horizon`](@ref) on the answer.

# Returns

  - `mu_k::VecNum`: The compounded mean.

# Related

  - [`compounded_covariance`](@ref)
  - [`CompoundedHorizonLift`](@ref)
"""
function compounded_mean(mu::VecNum, ::Nothing)
    return mu
end
function compounded_mean(mu::VecNum, k::Number)
    assert_compoundable_mean(mu)
    e = convert(eltype(mu), k)
    mu_k = expm1.(e .* log1p.(mu))
    assert_finite_horizon(k, mu_k)
    return mu_k
end
"""
    assert_compoundable_mean(mu::VecNum) -> Nothing

Check that each mean of `mu` compounds, which needs a mean gross return above zero.

The views of a prior over a horizon can move a mean to a loss of the whole investment. The cause is then a value of the window. A solve of [`optimise`](@ref) catches this error and runs its fallback chain. [`FactorPrior`](@ref), [`FactorBlackLittermanPrior`](@ref) and [`CrossSectionalFactorPrior`](@ref) catch it too, and give the `NaN` estimate. It reaches the caller from each other reader, such as [`BayesianBlackLittermanPrior`](@ref), [`AugmentedBlackLittermanPrior`](@ref) or [`expected_risk`](@ref) of a moment measure.

# Arguments

  - `mu`: The mean of the returns.

# Validation

  - Every entry of `mu` that is not `NaN` is above `-1`. Raises a [`SingularFitError`](@ref) otherwise.

# Returns

  - `nothing`.

# Related

  - [`compounded_mean`](@ref)
  - [`compounded_covariance`](@ref)
"""
function assert_compoundable_mean(mu::VecNum)::Nothing
    i = findfirst(<=(-one(eltype(mu))), mu)
    @argcheck(isnothing(i),
              SingularFitError("entry $i of the mean of the returns is $(mu[i]), and a mean at or below -1 is a loss of the whole investment, so it does not compound to another horizon. Check the views and the mean estimator of the prior, or remove the horizon"))
    return nothing
end
"""
    compounded_covariance(mu_a::VecNum, mu_b::VecNum, sigma::MatNum, k::Nothing) -> MatNum
    compounded_covariance(mu_a::VecNum, mu_b::VecNum, sigma::MatNum, k::Number) -> MatNum

Compounds the covariance of two sets of returns to `k` periods.

The rows of `sigma` belong to `mu_a` and its columns to `mu_b`. A covariance matrix takes the same mean two times, and the cross-covariance of the assets and the factors takes the two means. The function reads each entry on its own with the means of its row and its column. A `NaN` entry of `sigma` thus stays alone, and a `NaN` mean gives a `NaN` row or column. A `k` below one gives the inverse of the map, as in [`compounded_mean`](@ref).

# Mathematical definition

```math
\\begin{align}
g_{ij} &= (1 + \\mu_{a, i})(1 + \\mu_{b, j})\\,, \\\\
\\Sigma_{k, ij} &= (\\Sigma_{ij} + g_{ij})^k - g_{ij}^k = g_{ij}^k \\left(\\left(1 + \\Sigma_{ij} / g_{ij}\\right)^k - 1\\right)\\,.
\\end{align}
```

Where:

  - ``\\mu_{a, i}``, ``\\mu_{b, j}``: Means over the period of `sigma`.
  - ``\\Sigma_{ij}``: Covariance over the period of `sigma`.
  - ``k``: Exponent.

The second form does not subtract two numbers of near size, so a small covariance keeps its digits. For an integer ``k`` the map keeps a positive semidefinite matrix positive semidefinite, because it is a sum of elementwise products of such matrices. For another ``k`` the answer can be indefinite, and [`repaired_compounded_moments`](@ref) repairs it.

The function writes ``g_{ij}^{k}`` as the product of the power of each asset, ``(1 + \\mu_{a, i})^{k} (1 + \\mu_{b, j})^{k}``. A power multiplies the rounding error of its base by ``k``. In this form that error scales a whole row and the matching column, so it moves no eigenvalue below zero. The power of the rounded product ``g_{ij}`` has an error of its own at each entry. It made a covariance of low rank indefinite at a long horizon. The rounding of the other operations stays, so the smallest eigenvalue of a covariance of low rank can be negative by a rounding error.

[`compounded_covariance_entries`](@ref) does the arithmetic. This function adds the checks.

# Arguments

  - `mu_a`: The means of the rows of `sigma`.
  - `mu_b`: The means of the columns of `sigma`.
  - `sigma`: The covariance.
  - `k`: The exponent, or `nothing` to return `sigma` itself.

# Validation

  - The rules of [`assert_compoundable_mean`](@ref) on `mu_a` and `mu_b`.
  - Every second moment of the gross returns, `sigma + g`, that is not `NaN` is above zero. Raises a [`SingularFitError`](@ref) otherwise.
  - The rules of [`assert_finite_horizon`](@ref) on the answer.

# Returns

  - `sigma_k::MatNum`: The compounded covariance.

# Related

  - [`compounded_covariance_entries`](@ref)
  - [`compounded_mean`](@ref)
  - [`CompoundedHorizonLift`](@ref)
"""
function compounded_covariance(::VecNum, ::VecNum, sigma::MatNum, ::Nothing)
    return sigma
end
function compounded_covariance(mu_a::VecNum, mu_b::VecNum, sigma::MatNum, k::Number)
    assert_compoundable_mean(mu_a)
    assert_compoundable_mean(mu_b)
    r = gross_return_covariance(mu_a, mu_b, sigma)
    g, sigma_k = compounded_covariance_entries(mu_a, mu_b, r, k)
    assert_finite_horizon(k, g, sigma_k)
    return sigma_k
end
"""
    gross_return_covariance(mu_a::VecNum, mu_b::VecNum, sigma::MatNum) -> MatNum

Gives a covariance over the product of the mean gross returns of its row and its column.

# Arguments

  - `mu_a`: The means of the rows of `sigma`, each above `-1` or `NaN`.
  - `mu_b`: The means of the columns of `sigma`, each above `-1` or `NaN`.
  - `sigma`: The covariance.

# Validation

  - Every entry of the answer that is not `NaN` is above `-1`, so each second moment of the gross returns is above zero. Raises a [`SingularFitError`](@ref) otherwise.

# Returns

  - `r::MatNum`: The ratios, ``\\Sigma_{ij} / \\left((1 + \\mu_{a, i})(1 + \\mu_{b, j})\\right)``.

# Related

  - [`compounded_covariance`](@ref)
  - [`compounded_posterior`](@ref)
"""
function gross_return_covariance(mu_a::VecNum, mu_b::VecNum, sigma::MatNum)
    r = sigma ./ ((one(eltype(mu_a)) .+ mu_a) .* transpose(one(eltype(mu_b)) .+ mu_b))
    i = findfirst(<=(-one(eltype(r))), r)
    @argcheck(isnothing(i),
              SingularFitError("entry $(Tuple(i)) of the covariance of the returns is $(sigma[i]), which gives a second moment of the gross returns that is not above zero, so it does not compound to another horizon. Check the views and the covariance estimator of the prior, or remove the horizon"))
    return r
end
"""
    compounded_covariance_entries(mu_a::VecNum, mu_b::VecNum, r::MatNum, k::Number)
        -> Tuple{MatNum, MatNum}

Does the arithmetic of [`compounded_covariance`](@ref), with no check.

# Arguments

  - `mu_a`: The means of the rows of `r`, each above `-1` or `NaN`.
  - `mu_b`: The means of the columns of `r`, each above `-1` or `NaN`.
  - `r`: The covariance over the product of the mean gross returns, ``\\Sigma_{ij} / g_{ij}``, each entry above `-1` or `NaN`.
  - `k`: The exponent.

# Returns

  - `(g, sigma_k)::Tuple{MatNum, MatNum}`: The product of the compounded mean gross returns, and the compounded covariance. An entry outside the range of its element type is infinite, or `NaN`.

# Related

  - [`compounded_covariance`](@ref)
  - [`stated_compounded_moments`](@ref)
"""
function compounded_covariance_entries(mu_a::VecNum, mu_b::VecNum, r::MatNum, k::Number)
    e = convert(promote_type(eltype(mu_a), eltype(mu_b), eltype(r)), k)
    # One factor for each asset, and not a power of the product: see the definition of
    # `compounded_covariance`.
    a, b = exp.(e .* log1p.(mu_a)), exp.(e .* log1p.(mu_b))
    g = a .* transpose(b)
    return g, g .* expm1.(e .* log1p.(r))
end
"""
    compounded_moments(mu::VecNum, sigma::MatNum, k::Option{<:Number})
        -> Tuple{VecNum, MatNum}

Compounds a mean and its covariance to `k` periods.

# Arguments

  - `mu`: The mean of the returns.
  - `sigma`: The covariance of the same returns.
  - `k`: The exponent, or `nothing` to return `mu` and `sigma` themselves.

# Validation

  - The rules of [`compounded_covariance`](@ref).

# Returns

  - `(mu_k, sigma_k)::Tuple{VecNum, MatNum}`: The compounded mean and the compounded covariance.

# Related

  - [`compounded_mean`](@ref)
  - [`compounded_covariance`](@ref)
"""
function compounded_moments(mu::VecNum, sigma::MatNum, k::Option{<:Number})
    return compounded_mean(mu, k), compounded_covariance(mu, mu, sigma, k)
end
"""
    one_period_moments(pr::AbstractPriorResult) -> Tuple{VecNum, MatNum}

Gives the one-period image of the asset moments of a prior result.

The scenarios `X` and the loadings block of a prior result describe one period under each `horizon`. A reader that puts them beside `mu` or `sigma` takes the moments from this function.

# Arguments

  - $(arg_dict[:pr])

# Validation

  - With a `horizon`, the rules of [`compounded_covariance`](@ref).

# Returns

  - `(mu, sigma)::Tuple{VecNum, MatNum}`: The fields of `pr` themselves with no `horizon`. Otherwise the answer of [`compounded_mean`](@ref) at the exponent `1 / horizon`, and the one of [`one_period_covariance`](@ref).

# Related

  - [`one_period_prior`](@ref)
  - [`one_period_exponent`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function one_period_moments(pr::AbstractPriorResult)
    k = one_period_exponent(CompoundedHorizonLift(), pr.horizon)
    return compounded_mean(pr.mu, k), one_period_covariance(pr, pr.mu, pr.sigma, k)
end
"""
    one_period_covariance(pr::AbstractPriorResult, mu::VecNum, sigma::MatNum, k::Option{<:Number}) -> MatNum
    one_period_covariance(one_period_sigma::MatNum, mu, sigma, k) -> MatNum
    one_period_covariance(one_period_sigma::Nothing, mu, sigma, k) -> MatNum

Gives the covariance over one period of a prior result.

A result whose covariance does not compound as the one of independent periods states it in `one_period_sigma`, and the function returns that matrix. Each other covariance goes to one period with [`compounded_covariance`](@ref).

# Arguments

  - $(arg_dict[:pr])
  - `one_period_sigma`: The stated covariance over one period, or `nothing`.
  - `mu`: The mean over the horizon.
  - `sigma`: The covariance over the horizon.
  - `k`: The exponent of [`one_period_exponent`](@ref), or `nothing`.

# Returns

  - `sigma::MatNum`: The covariance over one period.

# Related

  - [`one_period_moments`](@ref)
  - [`stated_one_period_covariance`](@ref)
"""
function one_period_covariance(pr::AbstractPriorResult, mu::VecNum, sigma::MatNum,
                               k::Option{<:Number})
    return one_period_covariance(stated_one_period_covariance(pr), mu, sigma, k)
end
function one_period_covariance(one_period_sigma::MatNum, ::VecNum, ::MatNum,
                               ::Option{<:Number})
    return one_period_sigma
end
function one_period_covariance(::Nothing, mu::VecNum, sigma::MatNum, k::Option{<:Number})
    return compounded_covariance(mu, mu, sigma, k)
end
"""
    stated_one_period_covariance(pr::AbstractPriorResult) -> Option{<:MatNum}

Gives the covariance over one period that a prior result states, or `nothing`.

A [`LowOrderPrior`](@ref) holds it in `one_period_sigma`, and a [`HighOrderPrior`](@ref) in its low order result. Each other result states none, so its covariance compounds as the one of independent periods.

# Arguments

  - $(arg_dict[:pr])

# Returns

  - `one_period_sigma::Option{<:MatNum}`: The stated matrix, or `nothing`.

# Related

  - [`one_period_covariance`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function stated_one_period_covariance(::AbstractPriorResult)
    return nothing
end
function stated_one_period_covariance(pr::LowOrderPrior)
    return pr.one_period_sigma
end
function stated_one_period_covariance(pr::HighOrderPrior)
    return stated_one_period_covariance(pr.pr)
end
"""
    assert_one_period_covariance(one_period_sigma::Nothing, sigma::MatNum, horizon::Option{<:Number}) -> Nothing
    assert_one_period_covariance(one_period_sigma::MatNum, sigma::MatNum, horizon::Option{<:Number}) -> Nothing

Check the covariance over one period that a [`LowOrderPrior`](@ref) states.

# Arguments

  - `one_period_sigma`: The covariance over one period, or `nothing`.
  - `sigma`: The covariance of the result.
  - `horizon`: The horizon of the result, or `nothing`.

# Validation

  - `horizon` is not `nothing`. Raises an `IsNothingError` otherwise, because `sigma` is then the covariance over one period.
  - `one_period_sigma` has the size of `sigma`. Raises a `DimensionMismatch` otherwise.

# Returns

  - `nothing`.

# Related

  - [`LowOrderPrior`](@ref)
  - [`one_period_covariance`](@ref)
"""
function assert_one_period_covariance(::Nothing, ::MatNum, ::Option{<:Number})::Nothing
    return nothing
end
function assert_one_period_covariance(one_period_sigma::MatNum, sigma::MatNum,
                                      horizon::Option{<:Number})::Nothing
    @argcheck(!isnothing(horizon),
              IsNothingError("one_period_sigma is the covariance over one period of a prior with a horizon, and horizon is nothing. With no horizon, sigma is that covariance"))
    @argcheck(size(one_period_sigma) == size(sigma),
              DimensionMismatch("size(one_period_sigma) ($(size(one_period_sigma))) must match size(sigma) ($(size(sigma)))"))
    return nothing
end
"""
    one_period_mean(pr::AbstractPriorResult) -> VecNum

Gives the one-period image of the asset mean of a prior result.

It is the first answer of [`one_period_moments`](@ref). A reader that puts the mean alone beside the scenarios takes it, such as the Moment Target of a [`LowOrderMoment`](@ref), a [`HighOrderMoment`](@ref) or a [`ThirdCentralMoment`](@ref).

# Arguments

  - $(arg_dict[:pr])

# Validation

  - With a `horizon`, the rules of [`compounded_mean`](@ref).

# Returns

  - `mu::VecNum`: `pr.mu` itself with no `horizon`, and the answer of [`compounded_mean`](@ref) at the exponent `1 / horizon` otherwise.

# Related

  - [`one_period_moments`](@ref)
  - [`one_period_exponent`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function one_period_mean(pr::AbstractPriorResult)
    return compounded_mean(pr.mu, one_period_exponent(CompoundedHorizonLift(), pr.horizon))
end
"""
    one_period_prior(pr::Nothing) -> Nothing
    one_period_prior(pr::AbstractPriorResult) -> AbstractPriorResult
    one_period_prior(horizon::Nothing, pr::AbstractPriorResult) -> AbstractPriorResult
    one_period_prior(horizon::Number, pr::AbstractPriorResult) -> AbstractPriorResult

Gives a prior result whose moments describe one period, as its scenarios do.

The method for one argument reads the `horizon` of `pr` and calls the method for that horizon.

# Algorithm

 1. Return `pr` itself when it states no `horizon`, and `nothing` for no prior result.
 2. Otherwise, take the asset moments from [`one_period_moments`](@ref), and apply this function to the factor block `f_pr`.
 3. Rebuild the result with [`forward_prior`](@ref), with a `horizon`, a `chol` and an `one_period_sigma` of `nothing`, because `chol` factorises the covariance over the horizon.
 4. For a [`HighOrderPrior`](@ref), apply steps 1 to 3 to the low order result. Then take the co-moments of the assets and of the factor block to one period with [`one_period_comoments`](@ref).

# Arguments

  - $(arg_dict[:pr])
  - `horizon`: The horizon of `pr`, or `nothing`.

# Returns

  - `pr::Option{<:AbstractPriorResult}`: The prior result over one period.

# Related

  - [`one_period_moments`](@ref)
  - [`ep_view_prior`](@ref)
  - [`forward_prior`](@ref)
"""
function one_period_prior(::Nothing)
    return nothing
end
function one_period_prior(pr::AbstractPriorResult)
    return one_period_prior(pr.horizon, pr)
end
function one_period_prior(::Nothing, pr::AbstractPriorResult)
    return pr
end
function one_period_prior(::Number, pr::AbstractPriorResult)
    mu, sigma = one_period_moments(pr)
    return forward_prior(pr; mu = mu, sigma = sigma, chol = nothing,
                         f_pr = one_period_prior(pr.f_pr), horizon = nothing,
                         one_period_sigma = nothing)
end
"""
    shifted_mean(k::Nothing, horizon::Option{<:Number}, mu::VecNum, d::VecNum) -> VecNum
    shifted_mean(k::Number, horizon::Number, mu::VecNum, d::VecNum) -> VecNum

Adds a change over the period of a lift to an asset mean at the horizon.

The change is linear in the factor returns of one period, such as an intercept or the loadings times a change of the factor means. With a `k`, the function takes `mu` to one period, adds `d`, and compounds the sum to the horizon.

# Arguments

  - `k`: The exponent of [`one_period_exponent`](@ref), or `nothing` to add `d` to `mu`.
  - `horizon`: The horizon of `mu`, or `nothing`.
  - `mu`: The asset mean.
  - `d`: The change, over the period of the lift.

# Validation

  - With a `k`, the rules of [`compounded_mean`](@ref) on `mu` and on the shifted mean.

# Returns

  - `mu::VecNum`: The shifted mean at the horizon.

# Related

  - [`one_period_exponent`](@ref)
  - [`compounded_mean`](@ref)
  - [`joint_constant_view_update`](@ref)
"""
function shifted_mean(::Nothing, ::Option{<:Number}, mu::VecNum, d::VecNum)
    return mu + d
end
function shifted_mean(k::Number, horizon::Number, mu::VecNum, d::VecNum)
    return compounded_mean(compounded_mean(mu, k) + d, horizon)
end
"""
    factor_shifted_mean(hl::AbstractHorizonLift, horizon::Nothing, mu::VecNum, M::MatNum,
                        f_mu::VecNum, new_f_mu::VecNum) -> VecNum
    factor_shifted_mean(hl::AbstractHorizonLift, horizon::Number, mu::VecNum, M::MatNum,
                        f_mu::VecNum, new_f_mu::VecNum) -> VecNum

Moves an asset mean at the horizon by the change of the factor mean, through the loadings.

With a `horizon`, the change of the factor mean is over the period that `hl` states, see [`one_period_exponent`](@ref).

# Arguments

  - `hl`: The rule of the lift.
  - `horizon`: The horizon of the means, or `nothing`.
  - `mu`: The asset mean.
  - `M`: Loadings of the assets on the factors.
  - `f_mu`: The factor mean that `mu` holds.
  - `new_f_mu`: The factor mean that the answer holds.

# Validation

  - With a `horizon`, the rules of [`compounded_mean`](@ref) on each mean, under a rule that compounds.

# Returns

  - `mu::VecNum`: The asset mean about the new factor mean, from [`shifted_mean`](@ref).

# Related

  - [`shifted_mean`](@ref)
  - [`joint_constant_view_update`](@ref)
  - [`prior_forecast_location`](@ref)
"""
function factor_shifted_mean(::AbstractHorizonLift, ::Nothing, mu::VecNum, M::MatNum,
                             f_mu::VecNum, new_f_mu::VecNum)
    return mu + M * (new_f_mu - f_mu)
end
function factor_shifted_mean(hl::AbstractHorizonLift, horizon::Number, mu::VecNum,
                             M::MatNum, f_mu::VecNum, new_f_mu::VecNum)
    k = one_period_exponent(hl, horizon)
    d = M * (compounded_mean(new_f_mu, k) - compounded_mean(f_mu, k))
    return shifted_mean(k, horizon, mu, d)
end
"""
    factor_asset_covariance(k::Nothing, horizon::Option{<:Number}, f_mu::VecNum,
                            f_sigma::MatNum, M::MatNum, a_mu::VecNum) -> MatNum
    factor_asset_covariance(k::Number, horizon::Number, f_mu::VecNum, f_sigma::MatNum,
                            M::MatNum, a_mu::VecNum) -> MatNum

Gives the covariance of the factors and the assets that a factor model states, at the horizon of the factor moments.

Over one period the covariance is the factor covariance times the transposed loadings. With a `k`, the function takes that product from the one-period image of the factor moments, and compounds it to the horizon.

# Arguments

  - `k`: The exponent of [`one_period_exponent`](@ref), or `nothing` to return `f_sigma * transpose(M)`.
  - `horizon`: The horizon of `f_mu` and `f_sigma`, or `nothing`.
  - `f_mu`: Factor mean.
  - `f_sigma`: Factor covariance.
  - `M`: Loadings of the assets on the factors.
  - `a_mu`: Asset mean over the period of the lift. The method for `k = nothing` does not read it.

# Validation

  - With a `k`, the rules of [`compounded_covariance`](@ref).

# Returns

  - `C::MatNum`: The covariance, `factors × assets`.

# Related

  - [`FactorBlackLittermanPrior`](@ref)
  - [`AugmentedBlackLittermanPrior`](@ref)
  - [`compounded_covariance`](@ref)
"""
function factor_asset_covariance(::Nothing, ::Option{<:Number}, ::VecNum, f_sigma::MatNum,
                                 M::MatNum, ::VecNum)
    return f_sigma * transpose(M)
end
function factor_asset_covariance(k::Number, horizon::Number, f_mu::VecNum, f_sigma::MatNum,
                                 M::MatNum, a_mu::VecNum)
    mu, sigma = compounded_moments(f_mu, f_sigma, k)
    return compounded_covariance(mu, a_mu, sigma * transpose(M), horizon)
end
"""
    repaired_compounded_moments(k::Nothing, mp, mu::VecNum, sigma::MatNum)
        -> Tuple{VecNum, MatNum}
    repaired_compounded_moments(k::Number, mp::Option{<:AbstractMatrixProcessingEstimator},
                                mu::VecNum, sigma::MatNum) -> Tuple{VecNum, MatNum}

Takes the asset moments of a factor prior to the horizon, with a covariance that is symmetric and repaired.

# Algorithm

For `k = nothing`, return `mu` and `sigma`. Otherwise:

 1. Compound `mu` and `sigma` to `k` periods with [`compounded_moments`](@ref).
 2. Take the symmetric part of the covariance. A lifted covariance ``\\mathbf{M} \\mathbf{\\Sigma}_f \\mathbf{M}^\\intercal`` is symmetric to rounding alone, and [`matrix_square_root`](@ref) refuses an asymmetric matrix.
 3. Repair the covariance with [`posdef!`](@ref) under the estimator that [`matrix_processing_posdef`](@ref) gives for `mp`. The repair acts only on a covariance that is not positive semidefinite, which an exponent that is not an integer can give.

# Arguments

  - `k`: The exponent of [`horizon_exponent`](@ref), or `nothing`.
  - $(arg_dict[:mp])
  - `mu`: The asset mean over the period of the lift.
  - `sigma`: The asset covariance over the same period.

# Validation

  - The rules of [`compounded_covariance`](@ref).

# Returns

  - `(mu, sigma)::Tuple{VecNum, MatNum}`: The asset moments at the horizon.

# Related

  - [`compounded_lift`](@ref)
  - [`BayesianBlackLittermanPrior`](@ref)
  - [`compounded_moments`](@ref)
"""
function repaired_compounded_moments(::Nothing, ::Any, mu::VecNum, sigma::MatNum)
    return mu, sigma
end
function repaired_compounded_moments(k::Number,
                                     mp::Option{<:AbstractMatrixProcessingEstimator},
                                     mu::VecNum, sigma::MatNum)
    mu_k, sigma_k = compounded_moments(mu, sigma, k)
    # The lifted covariance is symmetric to rounding alone, and a square root refuses any
    # difference. A repair under `mp` can be absent. The half of a number that is not
    # subnormal is exact, so the sum of the halves has the bits of half the sum, and it
    # cannot overflow.
    sigma_k = sigma_k / 2 + transpose(sigma_k) / 2
    posdef!(matrix_processing_posdef(mp), sigma_k)
    return mu_k, sigma_k
end
"""
    compounded_lift(k::Nothing, mp, mtx_sqrt, mu::VecNum, sigma::MatNum, csigma::MatNum)
    compounded_lift(k::Number, mp::Option{<:AbstractMatrixProcessingEstimator},
                    mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm}, mu::VecNum,
                    sigma::MatNum, csigma::MatNum)

Takes the lifted asset moments of a factor prior to the horizon, with the square root of the covariance.

# Algorithm

For `k = nothing`, return `mu`, `sigma` and `csigma`. Otherwise:

 1. Take `mu` and `sigma` to `k` periods with [`repaired_compounded_moments`](@ref).
 2. Take the square root of the repaired covariance under `mtx_sqrt` with [`matrix_square_root`](@ref). Compounding is not linear, so `csigma` gives no square root of the compounded covariance.

# Arguments

  - `k`: The exponent of [`horizon_exponent`](@ref), or `nothing`.
  - $(arg_dict[:mp])
  - `mtx_sqrt`: Square-root algorithm of the compounded covariance.
  - `mu`: The lifted asset mean.
  - `sigma`: The lifted asset covariance.
  - `csigma`: The square root of `sigma` that the lift makes, with one row for each asset.

# Validation

  - The rules of [`compounded_covariance`](@ref).
  - The compounded covariance has a square root under `mtx_sqrt`. The plain Cholesky factor of `mtx_sqrt = nothing` needs a positive definite one. Raises a [`SingularFitError`](@ref) otherwise, which the caller catches.

# Returns

  - `(mu, sigma, csigma)::Tuple{VecNum, MatNum, MatNum}`: The asset moments at the horizon, and the square root of `sigma` with one row for each asset.

# Related

  - [`factor_lift`](@ref)
  - [`cross_sectional_moment_prior`](@ref)
  - [`horizon_exponent`](@ref)
  - [`repaired_compounded_moments`](@ref)
"""
function compounded_lift(::Nothing, ::Any, ::Any, mu::VecNum, sigma::MatNum, csigma::MatNum)
    return mu, sigma, csigma
end
function compounded_lift(k::Number, mp::Option{<:AbstractMatrixProcessingEstimator},
                         mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm}, mu::VecNum,
                         sigma::MatNum, ::MatNum)
    mu_k, sigma_k = repaired_compounded_moments(k, mp, mu, sigma)
    return mu_k, sigma_k, matrix_square_root(mtx_sqrt, sigma_k)
end
"""
    prior(pe::EmpiricalPrior{<:Any, <:Any, Nothing, <:Any}, X::MatNum,
          F::Option{<:MatNum} = nothing, pnl::Option{<:AssetPanel} = nothing;
          dims::Int = 1, strict::Bool = false,
          fill_labels::Option{<:FactorFillLabels} = nothing, kwargs...)

Compute the empirical prior moments of asset returns with no horizon conversion.

`pe.me` fits the mean and `pe.ce` fits the covariance on `X` itself, with no log transform and no horizon scale. The method returns them in a [`LowOrderPrior`](@ref).

# Mathematical definition

The two moments are what `pe.me` and `pe.ce` return. The default pair, [`SimpleExpectedReturns`](@ref) and [`PortfolioOptimisersCovariance`](@ref) with no observation weights, gives the sample moments:

```math
\\begin{align}
\\hat{\\boldsymbol{\\mu}} &= \\frac{1}{T} \\sum_{t=1}^{T} \\boldsymbol{x}_t\\,, \\\\
\\hat{\\mathbf{\\Sigma}} &= \\frac{1}{T-1} \\sum_{t=1}^{T} (\\boldsymbol{x}_t - \\hat{\\boldsymbol{\\mu}})(\\boldsymbol{x}_t - \\hat{\\boldsymbol{\\mu}})^\\intercal\\,.
\\end{align}
```

Where:

  - ``\\hat{\\boldsymbol{\\mu}}``: ``N \\times 1`` mean vector.
  - ``\\hat{\\mathbf{\\Sigma}}``: ``N \\times N`` covariance matrix.
  - ``\\boldsymbol{x}_t``: ``N \\times 1`` vector of asset returns at time ``t``.
  - $(math_dict[:T])

Any other configuration of `pe.me` or `pe.ce` changes the result. For example, a shrunk mean or a denoised covariance differs from the display above.

This method takes the arithmetic moments of `X`. It applies no log transform, so it is not the ``h = 1`` case of the horizon method. The horizon method converts the returns to ``\\log(1 + x_t)`` and back, and that round trip leaves the moments unchanged only in the limit of small returns.

# The scenario cap

`pe.max_scenarios` cuts the returns matrix of the result to its last `max_scenarios` rows, through [`scenario_window`](@ref). `mu` and `sigma` stay fitted over every observation. The cut runs before the fill, so the fill measures its share over the rows that a consumer reads. The default, `nothing`, carries every row. A cap at or above the number of observations returns `X` itself, and a smaller cap returns a `view`, so the cut copies nothing.

# The counts of the moments

The result states in `eoc` the effective number of observations of `mu` and of `sigma`, through [`scenario_moment_counts`](@ref). `pe.me` and `pe.ce` each state the count of their own moment with [`effective_observation_count`](@ref). A [`PriorExpectedReturns`](@ref) in `pe.me` states the count that its prior states for the mean, and [`mean_with_count`](@ref) reads it from the one fit of that prior. An unweighted estimator is worth `size(X, 1)` observations, and a weighted one, such as an exponentially weighted covariance, is worth the count of its weights. When the cap cuts, the count of an unweighted moment is the number of observations that the moments read. A consumer that prices a sample size reads these counts and not the number of carried rows. An entry equal to the number of carried rows stays `nothing`.

# The scenario fill

A mask-aware `pe.me` and `pe.ce` fit an asset that lists inside the window from the observations it has. The exponentially weighted family is mask-aware, and so is the plain family wherever a [`CoveragePolicy`](@ref) is set. Such an asset is investable, and its column of `X` still carries a `NaN` at every earlier row. [`scenario_fill`](@ref) writes `0` at those entries once, so that every consumer of the result reads a finite investable column. A non-investable asset keeps its whole `NaN` column, and the fill does not change `mu` or `sigma`.

The fill costs accuracy at four consumers, and the message names all four:

  - A scenario-based risk measure understates the risk of the asset over the filled rows.
  - A hierarchical optimiser can put the asset in a branch of its own and overweight it.
  - An entropy pooling view on the asset is calibrated on the filled column.
  - A meta-optimiser carries the fill into the outer problem.

The fill is silent while the filled share of the worst investable column stays at or below the limit that [`resolve_fill_limit`](@ref) derives. Above the limit it warns, and under `strict` it refuses any fill. `pe.fill_limit` defaults to `nothing`. Where an arm states a coverage floor, `nothing` derives `1 - min_coverage`, which never fires. Where no arm states a floor, `nothing` names every fill. Under a plain estimator with no policy the fill never fires, because an asset that the estimator cannot cover leaves the Coverage Universe and is not investable.

# Arguments

  - `pe`: Empirical prior estimator.
  - `X`: Asset returns matrix (observations × assets).
  - `F`: Factor returns matrix (ignored).
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `strict`: Whether a zero-filled scenario raises an error instead of a warning. Under `strict`, any fill raises. Otherwise a column filled above the limit that [`resolve_fill_limit`](@ref) derives warns, and every fill warns while that limit is `nothing`. `strict` also reaches the covariance, where a peel of a [`CoveragePolicy`](@ref) raises under `strict` and warns otherwise.
  - `fill_labels`: The names of the factors of a [`CrossSectionalFactorPrior`](@ref) whose factor prior `pe` is, see [`FactorFillLabels`](@ref), or `nothing`. A notice of the fill names them in place of the assets. Only the fill reads it.
  - `kwargs...`: Additional keyword arguments, passed to the mean estimator and the covariance estimator. A mask, `iv` and a matrix `groups` have the orientation of `X`, and [`dims_oriented_keywords`](@ref) turns them with it.

# Validation

  - `dims in (1, 2)`.
  - At least one asset must be in the Coverage Universe.
  - `pe.fill_limit` is at most `1 - min_coverage` of the binding floor of the arms, see [`coverage_floor`](@ref). Otherwise the fit raises a `DomainError`, because a looser limit can never fire.
  - The zero-filled share of the worst investable column of `X` is at or below the limit that [`resolve_fill_limit`](@ref) derives. Otherwise the fit warns and names the assets. Under `strict`, any fill raises an `ArgumentError` that names them. The limit is `nothing` when no arm states a floor and `pe.fill_limit` is `nothing`, and no share passes a limit of `nothing`, so the fit names every fill.

# Returns

  - `pr::LowOrderPrior`: The prior result, which holds the asset returns, the mean vector and the covariance matrix.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`LowOrderPrior`](@ref)
  - [`prior`](@ref)
  - [`coverage_mask`](@ref)
  - [`scenario_fill`](@ref)
"""
function prior(pe::EmpiricalPrior{<:Any, <:Any, Nothing, <:Any}, X::MatNum,
               ::Option{<:MatNum} = nothing, pnl::Option{<:AssetPanel} = nothing;
               dims::Int = 1, strict::Bool = false,
               fill_labels::Option{<:FactorFillLabels} = nothing, kwargs...)
    X = dims_oriented(dims, X)
    kwargs = dims_oriented_keywords(dims; kwargs...)
    # The limit resolves against the arms' coverage floor at the fit, not at construction,
    # because a floor is a field of the arm and the estimator cannot see it from its own
    # constructor. A limit looser than admission refuses here (see
    # [`resolve_fill_limit`](@ref)).
    fill_limit = resolve_fill_limit(pe.fill_limit, coverage_floor(pe))
    # A member that needs more observations than the window holds gives the `NaN` estimate
    # with its cause, so a solve over this prior falls back (#2587, #2604).
    msg = fit_rows_message(pe, X, pnl; kwargs...)
    if !isnothing(msg)
        return warned_no_asset_prior("EmpiricalPrior", msg, @log_id(),
                                     scenario_window(pe.max_scenarios, X))
    end
    # A robust member that cannot fit the values of the window gives the `NaN` estimate too.
    # No row limit states that cause, so the fit raises it (#2647).
    (mu, T_mu), sigma = try
        mean_with_count(pe.me, X, pnl; dims = 1, kwargs...),
        Statistics.cov(library_covariance_estimator(pe.ce), X, pnl; dims = 1,
                       strict = strict, kwargs...)
    catch err
        if !(isa(err, SingularFitError))
            rethrow()
        end
        return warned_no_asset_prior("EmpiricalPrior", err.msg, @log_id(),
                                     scenario_window(pe.max_scenarios, X))
    end
    # The Scenario Cap cuts the rows the result carries and leaves the moments above it
    # alone, so the fill runs over the matrix a consumer actually reads and its share is
    # measured against that window (see [`scenario_window`](@ref)).
    Xs = scenario_window(pe.max_scenarios, X)
    # A mask-aware estimator answers a young asset from the rows it has, so the asset is
    # investable and its column still carries the gap. The fill is paid once, here, because
    # every consumer of the result reads that column (see [`scenario_fill`](@ref)).
    return LowOrderPrior(;
                         X = scenario_fill(Xs, mu, sigma, strict, fill_limit;
                                           fill_labels = fill_labels), mu = mu,
                         sigma = sigma,
                         eoc = scenario_moment_counts(pe, X, size(Xs, 1), T_mu; kwargs...))
end
"""
    prior(pe::EmpiricalPrior{<:Any, <:Any, <:Number, <:Any}, X::MatNum,
          F::Option{<:MatNum} = nothing, pnl::Option{<:AssetPanel} = nothing;
          dims::Int = 1, strict::Bool = false,
          fill_labels::Option{<:FactorFillLabels} = nothing, kwargs...)

Compute the empirical prior moments of asset returns at an investment horizon.

`pe.me` and `pe.ce` fit the mean and the covariance of the log-returns. [`horizon_moments`](@ref) scales both moments to the horizon and converts them back to arithmetic returns. The method returns them in a [`LowOrderPrior`](@ref).

# Mathematical definition

`pe.me` and `pe.ce` fit the log-returns ``\\log(1 + x_t)``, not `X`. The method scales the two log-moments by the investment horizon ``h``, and then converts them back to arithmetic returns:

```math
\\begin{align}
\\tilde{\\boldsymbol{\\mu}} &= h \\cdot \\hat{\\boldsymbol{\\mu}}_{\\log}\\,, \\\\
\\tilde{\\mathbf{\\Sigma}} &= h \\cdot \\hat{\\mathbf{\\Sigma}}_{\\log}\\,.
\\end{align}
```

```math
\\begin{align}
\\hat{\\mu}_i &= \\exp\\!\\left(\\tilde{\\mu}_i + \\tfrac{1}{2}\\tilde{\\sigma}_{ii}\\right) - 1\\,, \\\\
\\hat{\\sigma}_{ij} &= (\\hat{\\mu}_i + 1)(\\hat{\\mu}_j + 1)\\left(\\exp(\\tilde{\\sigma}_{ij}) - 1\\right)\\,.
\\end{align}
```

Where:

  - ``\\tilde{\\boldsymbol{\\mu}}``, ``\\tilde{\\mathbf{\\Sigma}}``: Horizon-scaled log-return mean and covariance.
  - ``h``: Investment horizon.
  - ``\\hat{\\boldsymbol{\\mu}}_{\\log}``, ``\\hat{\\mathbf{\\Sigma}}_{\\log}``: Mean and covariance of the log-returns ``\\log(1 + x_t)``, computed by `pe.me` and `pe.ce`.
  - ``\\hat{\\mu}_i``: Arithmetic mean return for asset ``i``.
  - ``\\hat{\\sigma}_{ij}``: Arithmetic covariance between assets ``i`` and ``j``.

The `X` of the returned [`LowOrderPrior`](@ref) is the arithmetic returns matrix that the caller gave. Only the moments come from the log-returns.

# Algorithm

Steps 5 to 7 must run in this order. Step 6 reads the `mu` that step 5 left, which is ``\\hat{\\mu}_i + 1``, because step 7 has not yet subtracted the one. The second closed form needs that factor, so the order supplies it with no second computation. If step 7 runs before step 6, each ``\\hat{\\mu}_i + 1`` becomes ``\\hat{\\mu}_i``. Entry ``(i,\\, j)`` of the covariance then falls by the factor ``\\hat{\\mu}_i \\hat{\\mu}_j / ((\\hat{\\mu}_i + 1)(\\hat{\\mu}_j + 1))``, which is about six orders of magnitude on a daily return series. Steps 4 to 7 are [`horizon_moments`](@ref).

 1. Orient `X` to `observations × assets` with [`dims_oriented`](@ref), and the keywords with [`dims_oriented_keywords`](@ref).
 2. Take the log-returns `X_log`, as `log1p.(X)`.
 3. Fit the log-return mean `mu` on `X_log` with `pe.me`, and the log-return covariance `sigma` on `X_log` with `pe.ce`.
 4. Scale both by `pe.horizon` to get ``\\tilde{\\boldsymbol{\\mu}}`` and ``\\tilde{\\mathbf{\\Sigma}}``.
 5. Overwrite `mu` with the exponential term of the first closed form. This is the arithmetic mean plus one, because step 7 has not run yet.
 6. Overwrite `sigma` with the second closed form, whose ``\\hat{\\mu}_i + 1`` factors are the `mu` of step 5.
 7. Subtract one from `mu` to get ``\\hat{\\boldsymbol{\\mu}}``.
 8. Cut the arithmetic `X` of step 1 with [`scenario_window`](@ref), and fill it with [`scenario_fill`](@ref). Return a [`LowOrderPrior`](@ref) that holds this `X`, `mu`, `sigma` and the `eoc` of [`scenario_moment_counts`](@ref) over `X_log`.

# The scenario cap

`pe.max_scenarios` cuts the returns matrix of the result to its last `max_scenarios` rows, through [`scenario_window`](@ref). `mu` and `sigma` stay fitted over every observation. The cut runs before the fill, so the fill measures its share over the rows that a consumer reads. The default, `nothing`, carries every row. A cap at or above the number of observations returns `X` itself, and a smaller cap returns a `view`, so the cut copies nothing.

# The counts of the moments

The result states in `eoc` the effective number of observations of `mu` and of `sigma`, through [`scenario_moment_counts`](@ref). `pe.me` and `pe.ce` each state the count of their own moment with [`effective_observation_count`](@ref). A [`PriorExpectedReturns`](@ref) in `pe.me` states the count that its prior states for the mean, and [`mean_with_count`](@ref) reads it from the one fit of that prior. An unweighted estimator is worth `size(X, 1)` observations, and a weighted one, such as an exponentially weighted covariance, is worth the count of its weights. When the cap cuts, the count of an unweighted moment is the number of observations that the moments read. A consumer that prices a sample size reads these counts and not the number of carried rows. An entry equal to the number of carried rows stays `nothing`.

# The scenario fill

Step 8 applies the fill of the method with no horizon. It fills the arithmetic `X` that the caller gave, and it reads the Investable Mask off the arithmetic moments that the result carries. Under a mask-aware `pe.me` and `pe.ce`, an asset that lists inside the window is investable, and its column still carries a `NaN` at every earlier row. [`scenario_fill`](@ref) writes `0` at those entries once. The fill is silent while the filled share of the worst investable column stays at or below the limit that [`resolve_fill_limit`](@ref) derives. Above the limit it warns, and under `strict` it refuses any fill.

`pe.fill_limit` defaults to `nothing`. Where an arm states a coverage floor, `nothing` derives `1 - min_coverage`. Where no arm states a floor, `nothing` names every fill. A scenario-based risk measure understates the risk of a filled asset over the filled rows. The fill does not change `mu` or `sigma`.

# Arguments

  - `pe`: Empirical prior estimator.
  - `X`: Asset returns matrix (observations × assets).
  - `F`: Factor returns matrix (ignored).
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `strict`: Whether a zero-filled scenario raises an error instead of a warning. Under `strict`, any fill raises. Otherwise a column filled above the limit that [`resolve_fill_limit`](@ref) derives warns, and every fill warns while that limit is `nothing`. `strict` also reaches the covariance, where a peel of a [`CoveragePolicy`](@ref) raises under `strict` and warns otherwise.
  - `fill_labels`: The names of the factors of a [`CrossSectionalFactorPrior`](@ref) whose factor prior `pe` is, see [`FactorFillLabels`](@ref), or `nothing`. A notice of the fill names them in place of the assets. Only the fill reads it.
  - `kwargs...`: Additional keyword arguments, passed to the mean estimator and the covariance estimator. A mask, `iv` and a matrix `groups` have the orientation of `X`, and [`dims_oriented_keywords`](@ref) turns them with it.

# Validation

  - `dims in (1, 2)`.
  - At least one asset must be in the Coverage Universe.
  - `pe.fill_limit` is at most `1 - min_coverage` of the binding floor of the arms, see [`coverage_floor`](@ref). Otherwise the fit raises a `DomainError`, because a looser limit can never fire.
  - The zero-filled share of the worst investable column of `X` is at or below the limit that [`resolve_fill_limit`](@ref) derives. Otherwise the fit warns and names the assets. Under `strict`, any fill raises an `ArgumentError` that names them. The limit is `nothing` when no arm states a floor and `pe.fill_limit` is `nothing`, and no share passes a limit of `nothing`, so the fit names every fill.
  - The moments over the horizon are inside the range of their element type, see [`assert_finite_horizon`](@ref). Otherwise the method warns, and returns the `NaN` estimate of [`no_asset_prior`](@ref).

# Returns

  - `pr::LowOrderPrior`: The prior result, which holds the asset returns, the mean vector and the covariance matrix.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`LowOrderPrior`](@ref)
  - [`prior`](@ref)
  - [`coverage_mask`](@ref)
  - [`scenario_fill`](@ref)
"""
function prior(pe::EmpiricalPrior{<:Any, <:Any, <:Number, <:Any}, X::MatNum,
               ::Option{<:MatNum} = nothing, pnl::Option{<:AssetPanel} = nothing;
               dims::Int = 1, strict::Bool = false,
               fill_labels::Option{<:FactorFillLabels} = nothing, kwargs...)
    X = dims_oriented(dims, X)
    kwargs = dims_oriented_keywords(dims; kwargs...)
    fill_limit = resolve_fill_limit(pe.fill_limit, coverage_floor(pe))
    X_log = log1p.(X)
    msg = fit_rows_message(pe, X_log, pnl; kwargs...)
    if !isnothing(msg)
        return warned_no_asset_prior("EmpiricalPrior", msg, @log_id(),
                                     scenario_window(pe.max_scenarios, X);
                                     horizon = pe.horizon)
    end
    # Moments over the horizon that are outside the range of the element type give it too.
    (mu, sigma), T_mu = try
        mu_log, T_log = mean_with_count(pe.me, X_log, pnl; dims = 1, kwargs...)
        sigma_log = Statistics.cov(library_covariance_estimator(pe.ce), X_log, pnl;
                                   dims = 1, strict = strict, kwargs...)
        horizon_moments(mu_log, sigma_log, pe.horizon), T_log
    catch err
        if !(isa(err, SingularFitError))
            rethrow()
        end
        return warned_no_asset_prior("EmpiricalPrior", err.msg, @log_id(),
                                     scenario_window(pe.max_scenarios, X);
                                     horizon = pe.horizon)
    end
    Xs = scenario_window(pe.max_scenarios, X)
    # The fill is on the arithmetic `X` the caller handed in, and it is taken after step 7,
    # because the Investable Mask is read off the arithmetic moments the result carries.
    return LowOrderPrior(;
                         X = scenario_fill(Xs, mu, sigma, strict, fill_limit;
                                           fill_labels = fill_labels), mu = mu,
                         sigma = sigma,
                         eoc = scenario_moment_counts(pe, X_log, size(Xs, 1), T_mu;
                                                      kwargs...), horizon = pe.horizon)
end

"""
    no_asset_prior(X::MatNum; kwargs...) -> LowOrderPrior

Return the `NaN` estimate over the asset returns `X`, a [`LowOrderPrior`](@ref) that prices no asset.

A prior that finds no asset to price returns this result in place of a raise. A consumer that needs an asset refuses it through [`investable_mask`](@ref).

# Arguments

  - `X`: Asset returns matrix (observations × assets).
  - `kwargs...`: More fields of the result, passed to the keyword constructor of [`LowOrderPrior`](@ref), such as `o_X` and `w`.

# Returns

  - `pr::LowOrderPrior`: The result over `X`, with `NaN` at every entry of `mu` and `sigma`, in the element type of `X`, and the fields of `kwargs`.

# Related

  - [`prices_no_asset`](@ref)
  - [`investable_mask`](@ref)
"""
function no_asset_prior(X::MatNum; kwargs...)
    nan = convert(eltype(X), NaN)
    N = size(X, 2)
    return LowOrderPrior(; X = X, mu = fill(nan, N), sigma = fill(nan, N, N), kwargs...)
end
"""
    warned_no_asset_prior(name::AbstractString, msg::AbstractString, id, X::MatNum;
                          kwargs...) -> LowOrderPrior

Warn that a prior prices no asset of the window and why, and return the `NaN` estimate of [`no_asset_prior`](@ref).

A prior that covers a window but cannot fit it returns this result in place of a raise. The cause is a limit on the rows that the prior reads before its fit, see [`fit_rows_message`](@ref). It can also be the [`SingularFitError`](@ref) of a robust member that cannot fit the values of the window. A solve over it then fails, and its fallback chain runs. The warning is the one of [`warn_no_asset_prior`](@ref).

# Arguments

  - `name`: The name of the prior, which starts the warning.
  - `msg`: The cause, a sentence that names the limit and how to meet it.
  - `id`: The identifier of the caller, from `@log_id()`.
  - `X`, `kwargs...`: As in [`no_asset_prior`](@ref).

# Returns

  - `pr::LowOrderPrior`: The result of [`no_asset_prior`](@ref).

# Related

  - [`warn_no_asset_prior`](@ref)
  - [`no_asset_prior`](@ref)
  - [`fit_rows_message`](@ref)
  - [`cross_sectional_no_asset_prior`](@ref)
  - [`SingularFitError`](@ref)
"""
function warned_no_asset_prior(name::AbstractString, msg::AbstractString, id, X::MatNum;
                               kwargs...)
    warn_no_asset_prior(name, msg, id)
    return no_asset_prior(X; kwargs...)
end
"""
    warn_no_asset_prior(name::AbstractString, msg::AbstractString, id) -> Nothing

Warn that a prior prices no asset of the window, and state the cause.

A prior that gives the `NaN` estimate in place of a raise calls it before it returns that estimate. [`warned_no_asset_prior`](@ref) calls it before the result of [`no_asset_prior`](@ref). [`factor_determined_fit`](@ref) calls it when the regression of a factor prior raises a [`SingularFitError`](@ref). [`factor_lift`](@ref) calls it when the residual variances of [`FactorPrior`](@ref) or [`FactorBlackLittermanPrior`](@ref) raise one. Each factor prior then returns its own `NaN` estimate, see [`factor_no_asset_prior`](@ref).

The warning names the prior, the cause, and that a solve over the prior fails and its fallback chain runs. It logs at most `log_limit(:warn)` times for each caller, which `id` names.

# Arguments

  - `name`: The name of the prior, which starts the warning.
  - `msg`: The cause, a sentence that names the limit and how to meet it.
  - `id`: The identifier of the caller, from `@log_id()`.

# Related

  - [`warned_no_asset_prior`](@ref)
  - [`factor_determined_fit`](@ref)
  - [`factor_lift`](@ref)
  - [`factor_no_asset_prior`](@ref)
  - [`SingularFitError`](@ref)
"""
function warn_no_asset_prior(name::AbstractString, msg::AbstractString, id)::Nothing
    @warn("$(name) prices no asset of the window, and returns the `NaN` estimate: $(rstrip(msg, '.')). A solve over this prior fails, and its fallback chain runs.",
          maxlog = log_limit(:warn), _id = id)
    return nothing
end
"""
    warned_singular_fit(f, name::AbstractString, id, args...)

Call `f(args...)`, and give `nothing` with a warning when the values of the window give no answer.

A factor prior then returns its `NaN` estimate. Each other error surfaces.

# Arguments

  - `f`: The function.
  - `name`: The name of the prior, which starts the warning.
  - `id`: The identifier of the caller, from `@log_id()`.
  - `args...`: The arguments of `f`.

# Returns

  - The answer of `f`, or `nothing` when `f` raises a [`SingularFitError`](@ref). The warning is the one of [`warn_no_asset_prior`](@ref).

# Related

  - [`warn_no_asset_prior`](@ref)
  - [`FactorBlackLittermanPrior`](@ref)
  - [`SingularFitError`](@ref)
"""
function warned_singular_fit(f, name::AbstractString, id, args...)
    return try
        f(args...)
    catch err
        if !(isa(err, SingularFitError))
            rethrow()
        end
        warn_no_asset_prior(name, err.msg, id)
        nothing
    end
end
"""
    @return_no_asset_estimate(inner, estimate = forward_prior(inner; chol = nothing))

Return `estimate` from the enclosing function when the inner result `inner` of a composite prior prices no asset.

A composite prior fits an inner prior, and computes its own result from the inner result. A view, a lift through a regression and a factorisation all read the moments of the inner result. An inner result that prices no asset, see [`prices_no_asset`](@ref), has no finite moment for these steps. A step that repairs or factorises the covariance matrix then raises an error that does not name the inner prior. The composite prior gives the `NaN` estimate instead, as an [`EmpiricalPrior`](@ref) in its warm-up does. Only a consumer that needs an asset raises, through [`investable_mask`](@ref).

Every composite prior writes this check with this macro, before the first step that reads the inner result. The check is written once, and each call expands to the same `if` and `return` in the body of the caller. A function call in its place costs each fit a few hundred bytes. The inner result and the asset returns are often a union of types, and such a call dispatches at run time.

These priors call it:

  - [`BlackLittermanPrior`](@ref) in [`bl_posterior`](@ref), and [`BayesianBlackLittermanPrior`](@ref) in [`bbl_posterior`](@ref), with the default `estimate`.
  - [`FactorPrior`](@ref) and [`FactorBlackLittermanPrior`](@ref), over the factor prior, with [`factor_no_asset_prior`](@ref).
  - [`AugmentedBlackLittermanPrior`](@ref) twice: over the asset prior with the default `estimate`, and over the factor prior with the asset prior at `NaN`.
  - [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) in each method of [`ep_prior`](@ref), with [`ep_posterior_result`](@ref) under the prior probabilities.
  - [`HighOrderFactorPriorEstimator`](@ref), with a [`HighOrderPrior`](@ref) over `inner` and no co-moment.

A [`CrossSectionalFactorPrior`](@ref) does not call it. It fits its factor prior inside its pipeline, on the factor returns of its own regression. A factor prior that prices some factors can still determine no asset through the loadings. Its one check is in [`cross_sectional_moment_prior`](@ref), which its batch fit, its carry fold and its refit share, and it warns with the cause.

# Algorithm

 1. At run time, when [`prices_no_asset`](@ref) of `inner` is `true`, evaluate `estimate`, and return it from the enclosing function.
 2. Otherwise, do nothing. The enclosing function goes on.

# Arguments

  - `inner`: The result of the inner prior, a local of the caller. The macro reads it in the check and in the default `estimate`.
  - `estimate`: The `NaN` estimate of the composite prior. The macro evaluates it in the scope of the call, and only when `inner` prices no asset. The default returns `inner` through [`forward_prior`](@ref) with `chol = nothing`.

# Validation

  - `inner` is a `Symbol`, the name of a local. The check and the default `estimate` each read `inner`, and the expansion evaluates an expression in its place twice. The macro raises an `ArgumentError` at expansion.

# Returns

  - `nothing`: The call is a statement. When `inner` prices no asset, the enclosing function returns `estimate`.

# Related

  - [`prices_no_asset`](@ref)
  - [`no_asset_prior`](@ref)
  - [`forward_prior`](@ref)
  - [`investable_mask`](@ref)
"""
macro return_no_asset_estimate(inner, estimate = nothing)
    @argcheck(inner isa Symbol,
              ArgumentError("`inner` must be a local of the caller, because the check and the default `estimate` each read it, and an expression would run twice. Got `$inner`."))
    x = esc(inner)
    est = if isnothing(estimate)
        :($(GlobalRef(@__MODULE__, :forward_prior))($x; chol = nothing))
    else
        esc(estimate)
    end
    return :(if $(GlobalRef(@__MODULE__, :prices_no_asset))($x)
                 return $est
             end)
end
# An empirical prior fits its mean and its covariance over the window, so it answers for both
# (#2604). `fit_rows_message` documents every method.
function fit_rows_message(pe::EmpiricalPrior, X::MatNum,
                          pnl::Option{<:AssetPanel} = nothing;
                          amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    return fields_rows_message(pe, X, pnl, amsk)
end
function factor_residual_config(::EmpiricalPrior)
    # An empirical prior estimates the asset covariance directly. There is no factor lift,
    # so there is no residual block to remove (see [`factor_residual_config`](@ref)).
    return nothing
end
"""
    buffer_refit_member(est, state::SampleBufferState) -> typeof(est)

Return a member of a carrying prior as the prior reads it after a Shared Series gap.

A member that folds reads its own state, which never folded a marked observation, so it comes back with no change. A member that refits on the buffer reads the buffer with the marked observations dropped, so its fixed observation weights must drop them too. It comes back cut with [`shared_series_buffer_estimator`](@ref). The prior then reads both kinds through [`read_member`](@ref), and states their counts from the same members.

# Arguments

  - `est`: The member of the prior.
  - `state`: The buffer of the prior.

# Returns

  - `est`: The member that the prior reads.

# Related

  - [`read_member`](@ref)
  - [`shared_series_buffer_estimator`](@ref)
  - [`supports_partial_fit`](@ref)
"""
function buffer_refit_member(est, state::SampleBufferState)
    return supports_partial_fit(est) ? est : shared_series_buffer_estimator(est, state)
end
"""
    buffer_refit_members(pe::EmpiricalPrior, state::SampleBufferState)
        -> Tuple{EmpiricalPrior, SampleBufferState}

Return the carrying [`EmpiricalPrior`](@ref) with each member as [`buffer_refit_member`](@ref) reads it after a Shared Series gap, and the buffer that [`prior`](@ref) reads.

The method of [`prior`](@ref) on a carrying prior reads `pe.me` and `pe.ce`, and it states their counts with [`scenario_moment_counts`](@ref), so one rebuilt prior serves both. The state of the prior stays in `cache`.

# Algorithm

 1. Drop the marked observations from the buffer with [`shared_series_buffer`](@ref).
 2. Return `pe` with the buffer when the buffer marks no observation of its valid region, see [`buffer_gap_marks`](@ref).
 3. Otherwise rebuild `pe` with `me` and `ce` from [`buffer_refit_member`](@ref), through `rebuild_struct`.

# Arguments

  - `pe`: The carrying prior.
  - `state`: The buffer of its carry state.

# Returns

  - `pe::EmpiricalPrior`: The prior whose members [`prior`](@ref) reads.
  - `buf::SampleBufferState`: The buffer at the kept observations.

# Related

  - [`buffer_refit_member`](@ref)
  - [`shared_series_buffer`](@ref)
"""
function buffer_refit_members(pe::EmpiricalPrior, state::SampleBufferState)
    buf = shared_series_buffer(state)
    if !any(buffer_gap_marks(state))
        return pe, buf
    end
    return rebuild_struct(pe,
                          (; me = buffer_refit_member(pe.me, state),
                           ce = buffer_refit_member(pe.ce, state))), buf
end

export EmpiricalPrior, RecordEstimationMask, CompoundedHorizonLift, ScaledHorizonLift
public AbstractMaskRecord, AbstractHorizonLift, one_period_exponent, horizon_exponent,
       lift_residual
