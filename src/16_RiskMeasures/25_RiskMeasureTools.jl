function no_bounds_risk_measure(r::AbstractRiskMeasure)
    settings = r.settings
    s = rebuild_struct(settings, (; ub = nothing))
    return s === settings ? r : rebuild_struct(r, (; settings = s))
end
function no_bounds_no_risk_expr_risk_measure(r::AbstractRiskMeasure)
    settings = r.settings
    s = RiskMeasureSettings(; rke = false, scale = one(settings.scale))
    return s === settings ? r : rebuild_struct(r, (; settings = s))
end
function no_risk_expr_risk_measure(r::AbstractRiskMeasure)
    settings = r.settings
    s = rebuild_struct(settings, (; rke = false))
    return s === settings ? r : rebuild_struct(r, (; settings = s))
end
function unit_scale_risk_measure(r::AbstractRiskMeasure)
    settings = r.settings
    scale = settings.scale
    if isone(scale)
        return r
    end
    s = rebuild_struct(settings, (; scale = one(scale)))
    return rebuild_struct(r, (; settings = s))
end
function bounds_risk_measure(r::AbstractRiskMeasure, ub::Number)
    settings = r.settings
    s = rebuild_struct(settings, (; ub = ub))
    return s === settings ? r : rebuild_struct(r, (; settings = s))
end
function no_bounds_risk_measure(r::Union{AbstractHierarchicalRiskMeasure,
                                         AbstractNonOptimisationRiskMeasure})
    return r
end
function no_bounds_no_risk_expr_risk_measure(r::Union{AbstractHierarchicalRiskMeasure,
                                                      AbstractNonOptimisationRiskMeasure})
    return r
end
function no_risk_expr_risk_measure(r::Union{AbstractHierarchicalRiskMeasure,
                                            AbstractNonOptimisationRiskMeasure})
    return r
end
function unit_scale_risk_measure(r::Union{AbstractHierarchicalRiskMeasure,
                                          AbstractNonOptimisationRiskMeasure})
    return r
end
function bounds_risk_measure(r::Union{AbstractHierarchicalRiskMeasure,
                                      AbstractNonOptimisationRiskMeasure}, ::Any = nothing)
    return r
end
"""
    no_bounds_risk_measure(r::AbstractRiskMeasure)
    no_bounds_risk_measure(r::VecBaseRM)

Return a copy of the risk measure `r` with no bound, or a vector of such copies when `r` is a vector.

[`NearOptimalCentring`](@ref) solves its corner portfolios with this copy, so a bound of the measure does not constrain a corner. The copy keeps the risk-expression flag `rke` and the `scale`. A vector applies the method of each element to that element. A field that the table does not name keeps its value.

| Measure                                                                                 | Changed                                              | Kept                                                                          |
|:--------------------------------------------------------------------------------------- |:---------------------------------------------------- |:----------------------------------------------------------------------------- |
| [`AbstractRiskMeasure`](@ref)                                                           | `settings.ub = nothing`                              | `settings.rke`, `settings.scale`                                              |
| [`Skewness`](@ref)                                                                      | `settings.lb = nothing`                              | `settings.rke`, `settings.scale`                                              |
| [`VarianceSkewKurtosis`](@ref), [`GenericValueatRiskRange`](@ref)                       | `settings.ub = nothing`, and the bound of each child | `settings.rke`, `settings.scale`, and the `rke` and the `scale` of each child |
| [`AbstractHierarchicalRiskMeasure`](@ref), [`AbstractNonOptimisationRiskMeasure`](@ref) | nothing                                              | every field                                                                   |

An [`UncertaintySetVariance`](@ref) is an [`AbstractRiskMeasure`](@ref), so its copy keeps its uncertainty set. The anchors of [`NearOptimalCentring`](@ref) read the worst case of the set through [`expected_risk`](@ref), as the model does.

The method for an [`AbstractRiskMeasure`](@ref) returns `r` itself when `r` has no bound.

# Arguments

  - $(arg_dict[:r])

# Returns

  - `r_new`: The measure without its bound, or a vector of such measures in the order of `r`.

# Examples

```jldoctest
julia> rs = [ConditionalValueatRisk(; settings = RiskMeasureSettings(; ub = 0.1, scale = 2.0)),
             MaximumDrawdown(; settings = RiskMeasureSettings(; ub = 0.2))];

julia> [r.settings.ub for r in no_bounds_risk_measure(rs)]
2-element Vector{Nothing}:
 nothing
 nothing

julia> [r.settings.scale for r in no_bounds_risk_measure(rs)]
2-element Vector{Float64}:
 2.0
 1.0
```

# Related

  - [`bounds_risk_measure`](@ref)
  - [`no_bounds_no_risk_expr_risk_measure`](@ref)
  - [`NearOptimalCentring`](@ref)
"""
function no_bounds_risk_measure(rs::VecBaseRM)
    return no_bounds_risk_measure.(rs)
end
"""
    no_bounds_no_risk_expr_risk_measure(r::AbstractRiskMeasure)
    no_bounds_no_risk_expr_risk_measure(r::VecBaseRM)

Return a copy of the risk measure `r` with no bound, with `rke = false` and with a unit `scale`, or a vector of such copies when `r` is a vector.

The constructors of [`RiskTrackingRiskMeasure`](@ref) and [`TrackingRiskMeasure`](@ref) take this copy of the tracked measure, because that measure only measures a distance. The copy bounds nothing and adds nothing to the risk of the objective. The unit `scale` has the type of the old `scale`. A vector applies the method of each element to that element. A field that the table does not name keeps its value.

| Measure                                                                                 | Changed                                                                                            | Kept                                    |
|:--------------------------------------------------------------------------------------- |:-------------------------------------------------------------------------------------------------- |:--------------------------------------- |
| [`AbstractRiskMeasure`](@ref)                                                           | `settings.ub = nothing`, `settings.rke = false`, `settings.scale = 1`                              | nothing in `settings`                   |
| [`Skewness`](@ref)                                                                      | `settings.lb = nothing`, `settings.rke = false`, `settings.scale = 1`                              | nothing in `settings`                   |
| [`VarianceSkewKurtosis`](@ref), [`GenericValueatRiskRange`](@ref)                       | `settings.ub = nothing`, `settings.rke = false`, `settings.scale = 1`, and the bound of each child | the `rke` and the `scale` of each child |
| [`AbstractHierarchicalRiskMeasure`](@ref), [`AbstractNonOptimisationRiskMeasure`](@ref) | nothing                                                                                            | every field                             |

The method for an [`AbstractRiskMeasure`](@ref) returns `r` itself when `r` already has no bound, `rke = false` and a unit `scale`.

# Arguments

  - $(arg_dict[:r])

# Returns

  - `r_new`: The measure without its bound and outside the risk of the objective, or a vector of such measures in the order of `r`.

# Examples

```jldoctest
julia> rs = [ConditionalValueatRisk(; settings = RiskMeasureSettings(; ub = 0.1, scale = 2.0)),
             MaximumDrawdown(; settings = RiskMeasureSettings(; ub = 0.2))];

julia> [r.settings.rke for r in no_bounds_no_risk_expr_risk_measure(rs)]
2-element Vector{Bool}:
 0
 0

julia> [r.settings.scale for r in no_bounds_no_risk_expr_risk_measure(rs)]
2-element Vector{Float64}:
 1.0
 1.0
```

# Related

  - [`no_bounds_risk_measure`](@ref)
  - [`no_risk_expr_risk_measure`](@ref)
  - [`RiskTrackingRiskMeasure`](@ref)
  - [`TrackingRiskMeasure`](@ref)
"""
function no_bounds_no_risk_expr_risk_measure(r::VecBaseRM)
    return no_bounds_no_risk_expr_risk_measure.(r)
end
"""
    no_risk_expr_risk_measure(r::AbstractRiskMeasure)
    no_risk_expr_risk_measure(r::VecBaseRM)

Return a copy of the risk measure `r` with `rke = false`, or a vector of such copies when `r` is a vector.

The copy adds nothing to the risk of the objective, and it keeps its bound. [`VarianceSkewKurtosis`](@ref) and [`GenericValueatRiskRange`](@ref) take this copy of each child, so the term of a child enters the model once, inside the risk expression of its parent. [`set_allocation_risk_ceiling!`](@ref) takes this copy too, because the ceiling of a [`ProgrammeAllocationSet`](@ref) bounds the measure and does not minimise it. A vector applies the method of each element to that element. A field that the table does not name keeps its value.

| Measure                                                                                                                                          | Changed                | Kept                                                           |
|:------------------------------------------------------------------------------------------------------------------------------------------------ |:---------------------- |:-------------------------------------------------------------- |
| [`AbstractRiskMeasure`](@ref), [`VarianceSkewKurtosis`](@ref), [`GenericValueatRiskRange`](@ref) and [`UncertaintySetVariance`](@ref) among them | `settings.rke = false` | `settings.ub`, `settings.scale`, and every field of each child |
| [`Skewness`](@ref)                                                                                                                               | `settings.rke = false` | `settings.lb`, `settings.scale`                                |
| [`AbstractHierarchicalRiskMeasure`](@ref), [`AbstractNonOptimisationRiskMeasure`](@ref)                                                          | nothing                | every field                                                    |

The method for an [`AbstractRiskMeasure`](@ref) returns `r` itself when `r` already has `rke = false`.

# Arguments

  - $(arg_dict[:r])

# Returns

  - `r_new`: The measure outside the risk of the objective, or a vector of such measures in the order of `r`.

# Examples

```jldoctest
julia> rs = [ConditionalValueatRisk(; settings = RiskMeasureSettings(; ub = 0.1, scale = 2.0)),
             MaximumDrawdown(; settings = RiskMeasureSettings(; ub = 0.2))];

julia> [r.settings.rke for r in no_risk_expr_risk_measure(rs)]
2-element Vector{Bool}:
 0
 0

julia> [r.settings.ub for r in no_risk_expr_risk_measure(rs)]
2-element Vector{Float64}:
 0.1
 0.2
```

# Related

  - [`no_bounds_no_risk_expr_risk_measure`](@ref)
  - [`no_bounds_risk_measure`](@ref)
  - [`GenericValueatRiskRange`](@ref)
  - [`VarianceSkewKurtosis`](@ref)
"""
function no_risk_expr_risk_measure(r::VecBaseRM)
    return no_risk_expr_risk_measure.(r)
end
"""
    bounds_risk_measure(r::AbstractRiskMeasure, ub::Number)
    bounds_risk_measure(r::VecBaseRM, ubs::VecNum)

Return a copy of the risk measure `r` with its bound set to `ub`, or a vector of such copies when `r` is a vector.

The vector form gives the element `i` of `r` the bound `ubs[i]`. The copy keeps `rke` and `scale`. A field that the table does not name keeps its value.

| Measure                                                                                                                                          | Changed                     | Kept                                                            |
|:------------------------------------------------------------------------------------------------------------------------------------------------ |:--------------------------- |:--------------------------------------------------------------- |
| [`AbstractRiskMeasure`](@ref), [`VarianceSkewKurtosis`](@ref), [`GenericValueatRiskRange`](@ref) and [`UncertaintySetVariance`](@ref) among them | `settings.ub = ub`          | `settings.rke`, `settings.scale`, and every field of each child |
| [`Skewness`](@ref)                                                                                                                               | `settings.lb = ub`, a floor | `settings.rke`, `settings.scale`                                |
| [`AbstractHierarchicalRiskMeasure`](@ref), [`AbstractNonOptimisationRiskMeasure`](@ref)                                                          | nothing                     | every field                                                     |

The method for an [`AbstractRiskMeasure`](@ref) returns `r` itself when its bound already is `ub`.

# Arguments

  - $(arg_dict[:r])
  - `ub`, `ubs`: The bound of one measure, or a vector of bounds with one bound for each measure of `r`.

# Validation

  - [`RiskMeasureSettings`](@ref) raises a `DomainError` when a bound is negative or not finite.
  - `length(ubs) == length(r)`, else a `DimensionMismatch`.

# Returns

  - `r_new`: The measure with its new bound, or a vector of such measures in the order of `r`.

# Examples

```jldoctest
julia> rs = [ConditionalValueatRisk(; settings = RiskMeasureSettings(; ub = 0.1, scale = 2.0)),
             MaximumDrawdown(; settings = RiskMeasureSettings(; ub = 0.2))];

julia> [r.settings.ub for r in bounds_risk_measure(rs, [0.05, 0.3])]
2-element Vector{Float64}:
 0.05
 0.3
```

# Related

  - [`no_bounds_risk_measure`](@ref)
  - [`RiskMeasureSettings`](@ref)
"""
function bounds_risk_measure(r::VecBaseRM, ubs::VecNum)
    @argcheck(length(r) == length(ubs),
              DimensionMismatch("length(r) == length(ubs) must hold: each measure takes one bound. Got\nlength(r) => $(length(r))\nlength(ubs) => $(length(ubs))"))
    return bounds_risk_measure.(r, ubs)
end
"""
    unit_scale_risk_measure(r::AbstractBaseRiskMeasure)

Return a copy of the risk measure `r` with `scale = one(scale)`, and keep its bound and `rke`.

`scale` weighs one measure against the other measures of a vector. One measure has no other measure to weigh against, so [`set_risk_constraints!`](@ref) takes this copy before it builds the risk of one measure. A field that the table does not name keeps its value.

| Measure                                                                                                                                          | Changed                                | Kept                                                         |
|:------------------------------------------------------------------------------------------------------------------------------------------------ |:-------------------------------------- |:------------------------------------------------------------ |
| [`AbstractRiskMeasure`](@ref), [`VarianceSkewKurtosis`](@ref), [`GenericValueatRiskRange`](@ref) and [`UncertaintySetVariance`](@ref) among them | `settings.scale = one(settings.scale)` | `settings.ub`, `settings.rke`, and every field of each child |
| [`Skewness`](@ref)                                                                                                                               | `settings.scale = one(settings.scale)` | `settings.lb`, `settings.rke`                                |
| [`AbstractHierarchicalRiskMeasure`](@ref), [`AbstractNonOptimisationRiskMeasure`](@ref)                                                          | nothing                                | every field                                                  |

[`VarianceSkewKurtosis`](@ref) and [`GenericValueatRiskRange`](@ref) keep the `scale` of each child, because that `scale` weighs the term of the child inside its parent. A measure that already has a unit `scale` returns as `r` itself, with no copy.

# Arguments

  - `r`: The risk measure.

# Returns

  - `r_new`: The measure with a unit `scale`.

# Examples

```jldoctest
julia> r = ConditionalValueatRisk(; settings = RiskMeasureSettings(; ub = 0.1, scale = 2.0));

julia> unit_scale_risk_measure(r).settings
RiskMeasureSettings
  scale ┼ Float64: 1.0
     ub ┼ Float64: 0.1
    rke ┴ Bool: true
```

# Related

  - [`no_bounds_risk_measure`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function unit_scale_risk_measure end

"""
    measure_label(r::AbstractBaseRiskMeasure) -> String
    measure_label(rs::VecBaseRM) -> String

Return the name of a risk measure for an axis label, a title or a legend entry.

One measure gives the name of its type. A vector gives the names of its elements, joined by `" + "`. The vector method is the reason for the function. `string(nameof(typeof(rs)))` of a vector gives `"Vector"`, which is a wrong label and raises no error. The measure plots and the frontier plots call this function to name a measure.

# Arguments

  - $(arg_dict[:r])

# Returns

  - `label::String`: The name of the measure, or the joined names of the measures of the vector.

# Examples

```jldoctest
julia> PortfolioOptimisers.measure_label(ConditionalValueatRisk())
"ConditionalValueatRisk"

julia> PortfolioOptimisers.measure_label([Variance(), ConditionalValueatRisk()])
"Variance + ConditionalValueatRisk"
```

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`VecBaseRM`](@ref)
"""
function measure_label(r::AbstractBaseRiskMeasure)
    return string(nameof(typeof(r)))
end
function measure_label(rs::VecBaseRM)
    return join(measure_label.(rs), " + ")
end

"""
    const MomentRiskMeasures{T} = Union{LowOrderMoment{<:Any, T}, HighOrderMoment{<:Any, T}, ThirdCentralMoment{<:Any, T}}

Parameterised union of the three central-moment risk measures that read the returns and whose observation weights have the type `T`.

The members are [`LowOrderMoment`](@ref), [`HighOrderMoment`](@ref) and [`ThirdCentralMoment`](@ref). [`Kurtosis`](@ref) and [`Skewness`](@ref) read a comoment matrix and not the returns, so they are not members. Each member computes its risk in the same three operations. [`resolve_observation_weights`](@ref) resolves the weights against the data, [`calc_deviations_vec`](@ref) gives the deviations from the Moment Target, and [`moment_risk`](@ref) reduces the deviations. So the union holds the two functor methods, one for the asset returns and one for a return series, and each member uses them.

The kernels read only resolved weights. A measure that holds an [`AbstractDynamicWeights`](@ref) rebuilds one time for each call, with the resolved weights, and passes the new measure to each kernel. A measure with stored weights or with no weights does not rebuild, so it has no extra cost.

# Related

  - [`resolve_observation_weights`](@ref)
  - [`moment_risk`](@ref)
  - [`calc_deviations_vec`](@ref)
  - [`AbstractDynamicWeights`](@ref)
"""
const MomentRiskMeasures{T} = Union{LowOrderMoment{<:Any, T}, HighOrderMoment{<:Any, T},
                                    ThirdCentralMoment{<:Any, T}}
"""
    resolve_observation_weights(r::AbstractBaseRiskMeasure, X::VecNum_MatNum)

Return the risk measure `r` with its observation weights resolved against the data `X`.

A [`MomentRiskMeasures`](@ref) member that holds an [`AbstractDynamicWeights`](@ref) rebuilds with its keyword constructor. The constructor passes the weights to the variance estimator of the measure. That estimator is `alg.ve` of a [`SecondMoment`](@ref), and `ve` of a [`HighOrderMoment`](@ref) or of a [`ThirdCentralMoment`](@ref). So the measure and its variance estimator read the same resolved weights, as they do after [`factory`](@ref) against a prior.

A member that holds a `StatsBase.AbstractWeights` returns unchanged, after [`checked_observation_weights`](@ref) checks its weights against `X`. Every other measure returns unchanged. A measure with `w = nothing` needs no weights, and a measure outside the union resolves its own weights inside its kernel.

# Algorithm

 1. Resolve `r.w` against `X` with [`checked_observation_weights`](@ref), giving `w`. This also checks that `w` has one entry for each observation.
 2. Rebuild `r` with `w` in place of `r.w`, with [`rebuild_struct`](@ref), which calls the keyword constructor. Every other field keeps its value. Stored weights need no rebuild, so this step applies to an [`AbstractDynamicWeights`](@ref) only.

# Validation

  - [`checked_observation_weights`](@ref) raises a `DimensionMismatch` when the weights do not have one entry for each observation of `X`. It also refuses resolved weights that are empty, negative or not finite, and raises a [`SingularFitError`](@ref) when the weights sum to zero.

# Arguments

  - $(arg_dict[:r])
  - `X`: The data that the weights resolve against: the asset returns matrix `observations × assets`, or a return series `observations × 1`.

# Returns

  - `r::AbstractBaseRiskMeasure`: The measure with its weights resolved.

# Related

  - [`MomentRiskMeasures`](@ref)
  - [`checked_observation_weights`](@ref)
  - [`AbstractDynamicWeights`](@ref)
  - [`difference_risk`](@ref)
"""
function resolve_observation_weights(r::AbstractBaseRiskMeasure, ::VecNum_MatNum)
    return r
end
function resolve_observation_weights(r::MomentRiskMeasures{<:StatsBase.AbstractWeights},
                                     X::VecNum_MatNum)
    checked_observation_weights(r.w, X)
    return r
end
function resolve_observation_weights(r::LowOrderMoment{<:Any, <:AbstractDynamicWeights},
                                     X::VecNum_MatNum)
    return rebuild_struct(r, (; w = checked_observation_weights(r.w, X)))
end
function resolve_observation_weights(r::HighOrderMoment{<:Any, <:AbstractDynamicWeights},
                                     X::VecNum_MatNum)
    return rebuild_struct(r, (; w = checked_observation_weights(r.w, X)))
end
function resolve_observation_weights(r::ThirdCentralMoment{<:Any, <:AbstractDynamicWeights},
                                     X::VecNum_MatNum)
    return rebuild_struct(r, (; w = checked_observation_weights(r.w, X)))
end
function (r::MomentRiskMeasures)(w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing)
    resolved = resolve_observation_weights(r, X)
    return moment_risk(resolved, calc_deviations_vec(resolved, w, X, fees))
end
function (r::MomentRiskMeasures)(x::VecNum)
    resolved = resolve_observation_weights(r, x)
    return moment_risk(resolved, calc_deviations_vec(resolved, x))
end
"""
    prior_reads(r::AbstractBaseRiskMeasure) -> Tuple{Bool, Bool}
    prior_reads(ret::AbstractJuMPReturnsEstimator) -> Tuple{Bool, Bool}
    prior_reads(xs::AbstractVector) -> Tuple{Bool, Bool}

State which parts of a prior result a quantity reads: its moments, and its scenarios.

The moments of a prior with a `horizon` describe the horizon, and its scenarios describe one period. A quantity that reads both parts needs one period for the two of them, and [`joint_period_prior`](@ref) gives it a prior that has one.

The method for a measure reads [`risk_input_kind`](@ref). A measure of the weights reads the moments, and each other measure reads the scenarios. A measure of the scenarios that centres them on a mean reads the scenarios alone, because its [`factory`](@ref) takes that mean over one period. A composite measure reads what its parts read.

# Interfaces

A return estimator of your own, and a composite measure of your own with no [`risk_input_kind`](@ref), need a method when the prior has a `horizon`. With no method, the call raises an error. A prior with no horizon never calls the function:

  - `prior_reads(r::MyMeasure) -> Tuple{Bool, Bool}`: The parts that the measure reads, such as `(true, false)` for the moments alone. A composite joins the answers of its parts with `.|`.

# Arguments

  - $(arg_dict[:r])
  - `ret`: Return estimator.
  - `xs`: Vector of measures or of return estimators. A return estimator outside the return expression, with `settings.rte = false`, reads nothing here.

# Returns

  - `(moments, scenarios)::Tuple{Bool, Bool}`: The parts that the quantity reads.

# Related

  - [`joint_period_prior`](@ref)
  - [`joint_period_head`](@ref)
  - [`risk_input_kind`](@ref)
"""
function prior_reads(r::AbstractBaseRiskMeasure)
    moments = isa(risk_input_kind(r), WeightsInput)
    return moments, !moments
end
function prior_reads(::Union{NoRisk, TurnoverRiskMeasure, EqualRisk})
    return false, false
end
function prior_reads(::Union{ValueatRisk{<:Any, <:Any, <:Any, <:DistributionValueatRisk},
                             ValueatRiskRange{<:Any, <:Any, <:Any, <:Any,
                                              <:DistributionValueatRisk},
                             VarianceSkewKurtosis})
    return true, false
end
function prior_reads(r::Union{RiskRatio, NonOptimisationRiskRatio})
    return prior_reads(r.num) .| prior_reads(r.den)
end
function prior_reads(r::GenericValueatRiskRange)
    return prior_reads(r.loss) .| prior_reads(r.gain)
end
function prior_reads(r::Union{GainTail, RiskTrackingRiskMeasure})
    return prior_reads(r.r)
end
function prior_reads(r::MeanReturnRiskRatio)
    return prior_reads(r.ret) .| prior_reads(r.r)
end
function prior_reads(rs::AbstractVector)
    return mapreduce(prior_reads, (a, b) -> a .| b, rs; init = (false, false))
end
"""
    joint_period_prior(pr::AbstractPriorResult, xs...) -> AbstractPriorResult
    joint_period_prior(horizon::Nothing, pr::AbstractPriorResult, xs...) -> AbstractPriorResult
    joint_period_prior(horizon::Number, pr::AbstractPriorResult, xs...) -> AbstractPriorResult

Give the prior result whose parts have one period for a quantity that joins `xs`.

A quantity that reads the moments alone keeps the moments over the horizon. A quantity that reads the scenarios alone keeps `pr` too, because its scenarios describe one period already. A quantity that reads both takes [`one_period_prior`](@ref). A prior with no horizon is the answer itself, and the function then reads no entry of `xs`.

# Arguments

  - `horizon`: The horizon of `pr`, or `nothing`.
  - $(arg_dict[:pr])
  - `xs...`: The measures and the return estimators that the quantity joins. Each one has a method of [`prior_reads`](@ref).

# Returns

  - `pr'::AbstractPriorResult`: `pr`, or its image over one period.

# Related

  - [`prior_reads`](@ref)
  - [`one_period_prior`](@ref)
  - [`resolve_risk_inputs`](@ref)
"""
function joint_period_prior(pr::AbstractPriorResult, xs...)
    return joint_period_prior(pr.horizon, pr, xs...)
end
function joint_period_prior(::Nothing, pr::AbstractPriorResult, xs...)
    return pr
end
function joint_period_prior(::Number, pr::AbstractPriorResult, xs...)
    return all(reduce((a, b) -> a .| b, map(prior_reads, xs))) ? one_period_prior(pr) : pr
end
"""
    const PRIOR_MOMENT_SLOTS

The names of the slots that [`factory`](@ref) fills with a moment of the prior result.

A measure, a return estimator and a parametric quantile hold them. A slot has the name of the moment.

# Related

  - [`release_moments`](@ref)
  - [`holds_moments`](@ref)
"""
const PRIOR_MOMENT_SLOTS = (:mu, :sigma, :chol, :kt, :sk, :V)
"""
    release_moments(x, pr::AbstractPriorResult)

Empty each slot of a measure or of a return estimator that holds a moment of `pr`.

An optimisation fills the slots of its measures and of its return estimators from its prior, and its result holds them filled. A quantity over another period then takes the moments of that period from [`factory`](@ref), which fills an empty slot alone. A slot whose value differs from the moment of `pr` belongs to the caller, and it stays. A fitted uncertainty set stays too, because its size belongs to the period of its fit.

# Algorithm

 1. Compare each slot of [`PRIOR_MOMENT_SLOTS`](@ref) with the moment of `pr` of the same name, by value.
 2. Do the same for each measure, each return estimator and each parametric quantile that `x` holds.
 3. Rebuild `x` with [`rebuild_struct`](@ref) when a slot changes. When no slot changes, return `x` itself.

# Arguments

  - `x`: A measure, a return estimator, a parametric quantile, or a vector of them.
  - $(arg_dict[:pr])

# Returns

  - `x'`: The same object with its moments of `pr` empty, or `x`.

# Related

  - [`holds_moments`](@ref)
  - [`joint_period_terms`](@ref)
  - [`joint_period_return`](@ref)
"""
function release_moments(x::Union{AbstractBaseRiskMeasure, DistributionValueatRisk},
                         pr::AbstractPriorResult)
    return release_moment_slots(x, pr)
end
function release_moments(xs::AbstractVector, pr::AbstractPriorResult)
    released = [release_moments(x, pr) for x in xs]
    return all(splat(===), zip(released, xs)) ? xs : released
end
function release_moments(x, ::AbstractPriorResult)
    return x
end
"""
    release_moment_slots(x, pr::AbstractPriorResult)

Empty the slots of one object that hold a moment of `pr`, for [`release_moments`](@ref).

# Arguments

  - `x`: A measure, a return estimator or a parametric quantile.
  - $(arg_dict[:pr])

# Returns

  - `x'`: The same object with its moments of `pr` empty, or `x`.

# Related

  - [`release_moments`](@ref)
  - [`rebuild_struct`](@ref)
"""
function release_moment_slots(x, pr::AbstractPriorResult)
    names = fieldnames(typeof(x))
    vals = map(name -> getfield(x, name), names)
    released = map(names, vals) do name, val
        return if name in PRIOR_MOMENT_SLOTS &&
                  hasproperty(pr, name) &&
                  val == getproperty(pr, name)
            nothing
        else
            release_moments(val, pr)
        end
    end
    return if all(splat(===), zip(released, vals))
        x
    else
        rebuild_struct(x, NamedTuple{names}(released))
    end
end
"""
    joint_period_inputs(pr::AbstractPriorResult, r::BaseRM_VecBaseRM) -> Tuple
    joint_period_inputs(horizon::Nothing, pr::AbstractPriorResult, r::BaseRM_VecBaseRM) -> Tuple
    joint_period_inputs(horizon::Number, pr::AbstractPriorResult, r::BaseRM_VecBaseRM) -> Tuple

Give a measure, or a vector of measures, and the prior result that fills its slots.

A caller can fill the slots of a measure with [`factory`](@ref) before the call. Such a slot holds a moment over the horizon. When the measure reads the moments and the scenarios, the function empties that slot, and the moment over one period takes its place.

# Algorithm

 1. Take the prior `prj` of the measure with [`joint_period_prior`](@ref).
 2. When `prj` is `pr`, return the measure itself. Otherwise, empty the slots that hold a moment of `pr` with [`release_moments`](@ref).

# Arguments

  - `horizon`: The horizon of `pr`, or `nothing`.
  - $(arg_dict[:pr])
  - $(arg_dict[:r])

# Returns

  - `(r', prj)::Tuple`: The measure, and `pr` or its image over one period. Both are the inputs when `pr` has no horizon.

# Related

  - [`joint_period_prior`](@ref)
  - [`release_moments`](@ref)
  - [`resolve_risk_inputs`](@ref)
  - [`resolve_ucs_measure`](@ref)
"""
function joint_period_inputs(pr::AbstractPriorResult, r::BaseRM_VecBaseRM)
    return joint_period_inputs(pr.horizon, pr, r)
end
function joint_period_inputs(::Nothing, pr::AbstractPriorResult, r::BaseRM_VecBaseRM)
    return r, pr
end
function joint_period_inputs(::Number, pr::AbstractPriorResult, r::BaseRM_VecBaseRM)
    prj = joint_period_prior(pr, r)
    return prj === pr ? r : release_moments(r, pr), prj
end
"""
    holds_moments(x) -> Bool

Decide if a measure or a return estimator holds a moment in a slot of [`PRIOR_MOMENT_SLOTS`](@ref).

# Arguments

  - `x`: A measure, a return estimator, a parametric quantile, or a vector of them. Any other value holds no moment.

# Returns

  - `flag::Bool`: `true` when `x`, or an object that it holds, has an array in such a slot.

# Related

  - [`release_moments`](@ref)
  - [`joint_period_terms`](@ref)
"""
function holds_moments(x::Union{AbstractBaseRiskMeasure, DistributionValueatRisk})
    return holds_moment_slot(x)
end
function holds_moments(xs::AbstractVector)
    return any(holds_moments, xs)
end
function holds_moments(::Any)
    return false
end
"""
    holds_moment_slot(x) -> Bool

Decide if one object has an array in a slot of [`PRIOR_MOMENT_SLOTS`](@ref), for [`holds_moments`](@ref).

# Arguments

  - `x`: A measure, a return estimator or a parametric quantile.

# Returns

  - `flag::Bool`: `true` when a slot of `x`, or of an object that it holds, has an array.

# Related

  - [`holds_moments`](@ref)
"""
function holds_moment_slot(x)
    return any(fieldnames(typeof(x))) do name
        val = getfield(x, name)
        return (name in PRIOR_MOMENT_SLOTS && isa(val, AbstractArray)) || holds_moments(val)
    end
end
"""
    joint_period_terms(pr::AbstractPriorResult, prj::AbstractPriorResult, r, ret) -> Tuple
    joint_period_terms(horizon::Nothing, pr, prj, r, ret) -> Tuple
    joint_period_terms(horizon::Number, pr, prj, r, ret) -> Tuple

Empty the slots of the two parts of a ratio that hold a moment over the other period.

An optimisation states its measures and its returns over the period that its own terms need. The parts `res.r` and `res.ret` of one result can each hold moments over one period, or over the horizon. A ratio of them reads one period for both parts, and [`factory`](@ref) fills the slots that this function empties.

# Algorithm

 1. When `prj` describes one period, empty the slots that hold a moment of `pr`.
 2. When `prj` is `pr`, empty the slots that hold a moment of [`one_period_prior`](@ref). The function computes that prior only when a part holds a moment that `pr` does not.

# Arguments

  - `horizon`: The horizon of `pr`. With `nothing`, both parts are the answer themselves.
  - $(arg_dict[:pr])
  - `prj`: The answer of [`joint_period_prior`](@ref) for `r` and `ret`.
  - `r`: Risk measure, or a vector of them.
  - `ret`: Return estimator, or a vector of them.

# Returns

  - `(r', ret')::Tuple`: The two parts.

# Related

  - [`release_moments`](@ref)
  - [`joint_period_prior`](@ref)
  - [`reduced_risk_ret_ratio`](@ref)
"""
function joint_period_terms(pr::AbstractPriorResult, prj::AbstractPriorResult, r, ret)
    return joint_period_terms(pr.horizon, pr, prj, r, ret)
end
function joint_period_terms(::Nothing, ::AbstractPriorResult, ::AbstractPriorResult, r, ret)
    return r, ret
end
function joint_period_terms(::Number, pr::AbstractPriorResult, prj::AbstractPriorResult, r,
                            ret)
    own = (release_moments(r, pr), release_moments(ret, pr))
    if prj !== pr
        return own
    elseif !any(holds_moments, own)
        return r, ret
    end
    pr1 = one_period_prior(pr)
    return release_moments(r, pr1), release_moments(ret, pr1)
end
"""
    ratio_period(pr::AbstractPriorResult, r, ret) -> Number
    ratio_period(horizon::Nothing, r, ret) -> Number
    ratio_period(horizon::Number, r, ret) -> Number

Give the number of periods that one observation of a ratio spans.

A ratio of the moments of a prior with a `horizon` describes the horizon. A ratio that reads the scenarios describes one period, as [`joint_period_prior`](@ref) states.

# Arguments

  - `horizon`: The horizon of `pr`, or `nothing`.
  - $(arg_dict[:pr])
  - `r`: Risk measure, or a vector of them.
  - `ret`: Return estimator, or a vector of them.

# Returns

  - `h::Number`: The horizon of `pr` for a ratio of the moments alone, and one in each other case.

# Related

  - [`prior_reads`](@ref)
  - [`sric_penalty`](@ref)
"""
function ratio_period(pr::AbstractPriorResult, r, ret)
    return ratio_period(pr.horizon, r, ret)
end
function ratio_period(::Nothing, r, ret)
    return 1
end
function ratio_period(horizon::Number, r, ret)
    moments, scenarios = prior_reads(r) .| prior_reads(ret)
    return moments && !scenarios ? horizon : one(horizon)
end

public prior_reads
export no_bounds_risk_measure, no_bounds_no_risk_expr_risk_measure,
       no_risk_expr_risk_measure, bounds_risk_measure, unit_scale_risk_measure
