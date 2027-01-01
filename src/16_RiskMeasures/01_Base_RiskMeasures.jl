"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all risk measure estimators.

A risk measure gives one number for the risk of a portfolio. Every concrete risk measure subtypes `AbstractBaseRiskMeasure`, and the four traits of this file, [`risk_input_kind`](@ref), [`supports_precomputed_returns`](@ref), [`bigger_is_better`](@ref) and [`needs_previous_weights`](@ref), dispatch on it.

Every concrete risk measure is a functor, a callable struct that computes its risk.

# Related

  - [`AbstractNonOptimisationRiskMeasure`](@ref)
  - [`AbstractOptimisationRiskMeasure`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`AbstractHierarchicalRiskMeasure`](@ref)
"""
abstract type AbstractBaseRiskMeasure <: AbstractEstimator end
"""
    needs_previous_weights(r::AbstractBaseRiskMeasure) -> Bool
    needs_previous_weights(r::VecBaseRM) -> Bool

Return whether risk measure `r` requires previous portfolio weights as input.

The default returns `false`. Override to `true` for risk measures such as turnover or tracking constraints that depend on prior weights. The `VecBaseRM` overload returns `true` if any element returns `true`.

# Returns

  - `Bool`: `true` if prior weights are required; `false` otherwise.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`VecBaseRM`](@ref)
"""
function needs_previous_weights(::AbstractBaseRiskMeasure)::Bool
    return false
end
"""
    bigger_is_better(r::AbstractBaseRiskMeasure) -> Bool

Return whether a larger value of risk measure `r` is preferred over a smaller one.

The default returns `false`, so a lower value is better, for every [`AbstractBaseRiskMeasure`](@ref) subtype. A ratio or a return-like measure that a caller maximises declares a method that returns `true`. An [`AbstractAssetScorer`](@ref) has no default, and each concrete scorer declares its own method.

# Returns

  - `Bool`: `true` if a higher value of `r` is preferred; `false` otherwise.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
"""
function bigger_is_better(::AbstractBaseRiskMeasure)::Bool
    return false
end
"""
    const VecBaseRM = AbstractVector{<:AbstractBaseRiskMeasure}

Alias for an abstract vector of [`AbstractBaseRiskMeasure`](@ref) elements.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`VecOptRM`](@ref)
  - [`VecRM`](@ref)
"""
const VecBaseRM = AbstractVector{<:AbstractBaseRiskMeasure}
function needs_previous_weights(r::VecBaseRM)::Bool
    return any(needs_previous_weights, r)
end
"""
    const BaseRM_VecBaseRM = Union{AbstractBaseRiskMeasure, VecBaseRM}

Argument bound for every value-level reader of a risk measure: one measure or several.

Mirrors [`JRE_VecJRE`](@ref) on the return side. A method bounded here serves a measure and a vector of them with one body, so the value-level surface needs one method per arity rather than two.

A vector is scalarised into **one** number by the `sca` keyword, which defaults to `nothing`, gives the sum of [`SumScalariser`](@ref), and is silently inert on a single measure.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`VecBaseRM`](@ref)
  - [`JRE_VecJRE`](@ref)
  - [`expected_risk`](@ref)
  - [`AbstractScalariser`](@ref)
"""
const BaseRM_VecBaseRM = Union{AbstractBaseRiskMeasure, VecBaseRM}
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether every element of `rs` shares the same polarity, and throw when they do not.

The scalarised value of a mixed vector such as `[Variance(), ExpectedReturn()]` has **no** defined orientation, so neither `all` nor `any` is correct. Both are wrong in silence, and the consumers are load-bearing: [`RankRule`](@ref) takes a count or a fraction from each tail, and the flag decides which tail is best.

# Validation

  - Throws an `ArgumentError` when the elements disagree.

# Related

  - [`bigger_is_better`](@ref)
  - [`VecBaseRM`](@ref)
"""
function bigger_is_better(rs::VecBaseRM)::Bool
    b = bigger_is_better(first(rs))
    if !all(r -> bigger_is_better(r) == b, rs)
        got = join(["  $(nameof(typeof(r))) => $(bigger_is_better(r))" for r in rs], "\n")
        throw(ArgumentError("a vector of risk measures must agree on its polarity, and this one does not. `bigger_is_better` decides which tail of a ranking is best, so a mixed vector has no defined orientation and either answer would be wrong in silence.\nSplit the vector into one group per polarity, or rank on a single measure.\nGot\n$(got)"))
    end
    return b
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether every element of `rs` supports evaluation on a precomputed return series.

It answers by `all`, as the `&&` of the two ratio composites does. [`needs_previous_weights`](@ref) on the same alias answers by `any`. Both are correct, because the question "does the vector need it" is not the question "can the vector do it".

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`VecBaseRM`](@ref)
  - [`expected_risk_from_returns`](@ref)
"""
function supports_precomputed_returns(rs::VecBaseRM)::Bool
    return all(supports_precomputed_returns, rs)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the input-shape classification of a risk measure, used by [`expected_risk`](@ref) to decide what to feed a measure's functor.

Each concrete [`AbstractBaseRiskMeasure`](@ref) declares its kind via [`risk_input_kind`](@ref). The three kinds correspond to the three functor call shapes:

  - [`NetReturnsInput`](@ref): `r(calc_net_returns(w, X, fees))`.
  - [`WeightsReturnsFeesInput`](@ref): `r(w, X, fees)`.
  - [`WeightsInput`](@ref): `r(w)`.

# Related

  - [`risk_input_kind`](@ref)
  - [`expected_risk`](@ref)
"""
abstract type AbstractRiskInputKind end
"""
$(DocStringExtensions.TYPEDEF)

Input kind for risk measures whose expected risk is computed on net returns (returns after fees). The measure's functor is called as `r(calc_net_returns(w, X, fees))`.

# Related

  - [`AbstractRiskInputKind`](@ref)
  - [`risk_input_kind`](@ref)
  - [`calc_net_returns`](@ref)
"""
struct NetReturnsInput <: AbstractRiskInputKind end
"""
$(DocStringExtensions.TYPEDEF)

Input kind for risk measures whose expected risk depends on weights, the returns matrix, and fees. The measure's functor is called as `r(w, X, fees)`.

# Related

  - [`AbstractRiskInputKind`](@ref)
  - [`risk_input_kind`](@ref)
"""
struct WeightsReturnsFeesInput <: AbstractRiskInputKind end
"""
$(DocStringExtensions.TYPEDEF)

Input kind for risk measures whose expected risk depends only on portfolio weights. The measure's functor is called as `r(w)`.

# Related

  - [`AbstractRiskInputKind`](@ref)
  - [`risk_input_kind`](@ref)
"""
struct WeightsInput <: AbstractRiskInputKind end
"""
    risk_input_kind(r::AbstractBaseRiskMeasure) -> AbstractRiskInputKind

Return the [`AbstractRiskInputKind`](@ref) of risk measure `r`, declaring what its functor consumes when [`expected_risk`](@ref) evaluates it.

There is no default. Every concrete [`AbstractBaseRiskMeasure`](@ref) declares its kind beside its type definition, as one of [`NetReturnsInput`](@ref), [`WeightsReturnsFeesInput`](@ref) or [`WeightsInput`](@ref). The composite measures that their own `expected_risk` methods route are the exception. An undeclared measure throws, so it never reaches the wrong input shape.

# Validation

  - Throws an `ArgumentError` when `r` declares no method of its own. An undeclared measure would otherwise route to the wrong input shape in silence.

# Returns

  - `AbstractRiskInputKind`: the declared input kind.

# Related

  - [`AbstractRiskInputKind`](@ref)
  - [`expected_risk`](@ref)
"""
function risk_input_kind(r::AbstractBaseRiskMeasure)
    return throw(ArgumentError("`risk_input_kind` is not defined for `$(typeof(r))`. Every concrete `AbstractBaseRiskMeasure` must declare its input kind beside its definition by adding a method returning one of `NetReturnsInput()`, `WeightsReturnsFeesInput()`, or `WeightsInput()`."))
end
"""
    (r::AbstractBaseRiskMeasure)(::VecNum)

Backstop for the single-argument *precomputed-returns* functor contract `r(x::VecNum)`.

A call reaches this method only for a measure that defines **no** `VecNum` functor of its
own, such as `VarianceSkewKurtosis`, which carries a variance term that reads the weights.
Such a measure has no precomputed-returns form, so this method throws.

This method is not the first guard. The functor `r(w)` of a [`WeightsInput`](@ref) measure
has the same `r(::VecNum)` signature, and it would read a return series as weights with no
error. Dispatch cannot tell the two apart. So [`supports_precomputed_returns`](@ref) decides
the eligibility first, and the contract entry [`expected_risk_from_returns`](@ref) reads it
before it calls the functor.

# Validation

  - Throws an `ArgumentError` on every call. The method names no precondition a caller can meet: reaching it means the measure has no precomputed-returns form at all.

# Returns

  - Nothing is returned. The method always raises.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`supports_precomputed_returns`](@ref)
  - [`expected_risk_from_returns`](@ref)
"""
function (r::AbstractBaseRiskMeasure)(::VecNum)
    return throw(ArgumentError("`$(typeof(r))` has no precomputed-return-series form `r(x::VecNum)`: its risk depends on portfolio weights and/or per-asset data (e.g. a variance-carrying composite such as `VarianceSkewKurtosis`). Evaluate it through `expected_risk(r, w, X, fees)` with explicit weights instead."))
end
"""
    checked_observation_weights(w::Option{<:ObsWeights}, X::VecNum_MatNum) -> Option{<:VecNum}

Resolve the observation weights of a risk measure against its data, and check that they fit the data.

The rows of `X`, or the entries of a return series `X`, are the observations. A risk measure reads one weight for each of them, and a weighted quantile reads the weights through the sort permutation of the returns. A weight vector with the wrong length therefore gives a wrong value in silence, or an error that does not name the weights. This function names them.

A risk measure divides by the sum of its observation weights, so it has no value over a window where no weight is above zero. Such weights are a value of the window. A view that cuts fixed weights to the observations that it keeps can give them, see [`obs_weights_view`](@ref). An [`AbstractDynamicWeights`](@ref) that resolves to zeros gives them too. The constructor of the measure therefore accepts them, and this function raises a [`SingularFitError`](@ref). A solve of [`optimise`](@ref) catches it and runs its fallback chain, see [`covered_solve`](@ref).

# Algorithm

 1. Resolve `w` with [`get_observation_weights`](@ref). `nothing` stays `nothing`.
 2. Validate the values of the resolved weights with [`assert_nonempty_nonneg_finite_val`](@ref). A `StatsBase.AbstractWeights` was validated by the constructor of its measure, but an [`AbstractDynamicWeights`](@ref) and the weights of a prior result were not.
 3. Check that the length of the weights equals `size(X, 1)`.
 4. Return the weights through [`fit_observation_weights`](@ref), which checks that an entry is above zero. A weighted fit of a moment reads the same rule.

# Arguments

  - $(arg_dict[:oow])
  - `X`: Returns matrix `observations × assets`, or a return series of length `observations`.

# Validation

  - The resolved weights are not empty, finite and nonnegative, through [`assert_nonempty_nonneg_finite_val`](@ref).
  - `length(w) == size(X, 1)`. Otherwise a `DimensionMismatch` is raised.
  - An entry of `w` is above zero, so at least one observation carries weight, see [`has_positive_weight`](@ref). Otherwise [`fit_observation_weights`](@ref) raises a [`SingularFitError`](@ref).

# Returns

  - `w::Option{<:VecNum}`: The resolved observation weights, or `nothing` when `w` is `nothing`. The vector is borrowed, as [`get_observation_weights`](@ref) states.

# Related

  - [`get_observation_weights`](@ref)
  - [`assert_nonempty_nonneg_finite_val`](@ref)
  - [`fit_observation_weights`](@ref)
  - [`SingularFitError`](@ref)
  - [`ObsWeights`](@ref)
"""
function checked_observation_weights(w::Option{<:Union{ObsWeights, VecNum}},
                                     X::VecNum_MatNum)
    w = get_observation_weights(w, X)
    if !isnothing(w)
        assert_nonempty_nonneg_finite_val(w, :w)
        T = size(X, 1)
        @argcheck(length(w) == T,
                  DimensionMismatch("length(w) == size(X, 1) must hold: a risk measure reads one observation weight for each observation. Got\nlength(w) => $(length(w))\nsize(X, 1) => $T"))
    end
    # The rule of a sample with no positive weight is the rule of every weighted fit (#2707).
    return fit_observation_weights(w, X)
end
"""
    assert_half_open_unit_interval(val::Number, sym::Sym_Str = :val)
    assert_half_open_unit_interval(::Option{<:UnresolvedValue}, ::Sym_Str = :val)

Validate that `0 < val <= 1`.

The level of a tail view of Entropy Pooling takes this interval, and [`ConditionalValueatRiskView`](@ref) is one. At `val = 1` the tail holds the whole sample, so the measure is the mean loss under the observation weights. A tail measure has a form at level zero, and takes [`assert_closed_unit_interval`](@ref) instead.

A Calibration Rule is an [`UnresolvedValue`](@ref): it has no value until it resolves, so it selects the second method, and the rebuild after the resolution checks the number. Each other type is a `MethodError`, so a form that a slot admits with no rule fails at construction.

# Arguments

  - `val`: Input value to validate.
  - `sym`: Symbolic name used in the error messages.

# Validation

  - `0 < val <= 1`. Otherwise a `DomainError` is raised.
  - `::Option{<:UnresolvedValue}`: No rule, so the call always passes.

# Returns

  - `nothing`.

# Related

  - [`assert_unit_interval`](@ref)
  - [`assert_closed_unit_interval`](@ref)
  - [`set_mean_loss_constraints!`](@ref)
"""
function assert_half_open_unit_interval(val::Number, sym::Sym_Str = :val)::Nothing
    @argcheck(zero(val) < val <= one(val),
              DomainError(val, "0 < $sym <= 1 must hold. Got\n$sym => $val"))
    return nothing
end
function assert_half_open_unit_interval(::Option{<:UnresolvedValue},
                                        ::Sym_Str = :val)::Nothing
    return nothing
end
"""
    zero_safe_neg(v::Number) -> Number

Return the negation of `v`, as `zero(v) - v`, so that a zero gives `+0.0`.

A Risk Series is signed as returns. A measure negates a value of its series to report a loss, and a report negates a loss to give a return. The unary minus turns an exact `+0.0` into `-0.0`. A series that never goes under water has an exact zero drawdown at each peak. A ratio of a positive return to a risk of `-0.0` is `-Inf`, and `isless` puts that risk below a zero risk.

The subtraction from zero gives `+0.0` for both signed zeros. It gives the negation of `v` for every other value, the infinities included, and a `NaN` stays `NaN`. Each negation of a risk value calls this function, in both directions.

# Arguments

  - `v::Number`: A value of a return or drawdown series, or a reduction of one, such as its minimum or its mean. Or a loss that a measure returned.

# Returns

  - `Number`: `zero(v) - v`, of the type of `v`.

# Related

  - [`worst_positive_weight_loss`](@ref)
  - [`positive_weight_losses`](@ref)
  - [`WorstRealisation`](@ref)
  - [`MaximumDrawdown`](@ref)
"""
function zero_safe_neg(v::Number)
    return zero(v) - v
end
"""
    worst_positive_weight_loss(x::VecNum, ::Nothing) -> Number
    worst_positive_weight_loss(x::VecNum, w::VecNum) -> Number

Return the largest loss of `x` among the observations with positive weight.

This is the value of a tail measure at significance level zero. [`ValueatRisk`](@ref) and [`ConditionalValueatRisk`](@ref) read it on the returns. [`DrawdownatRisk`](@ref) and [`ConditionalDrawdownatRisk`](@ref) read it on the drawdowns. [`worst_loss_distribution`](@ref) reads it when the largest loss is the value of an entropic, a relativistic or a power norm measure. An observation with zero weight has no probability, so it cannot be the worst outcome. [`WorstRealisation`](@ref) and [`MaximumDrawdown`](@ref) read every observation instead.

# Arguments

  - `x`: Return or drawdown series. A loss is a negative entry. Not modified.
  - `w`: Resolved observation weights from [`checked_observation_weights`](@ref), or `nothing`. The weights have at least one positive entry.

# Returns

  - `Number`: The largest loss, `-minimum(x[t] for t with w[t] > 0)`.

# Related

  - [`best_positive_weight_loss`](@ref)
  - [`assert_closed_unit_interval`](@ref)
  - [`checked_observation_weights`](@ref)
"""
function worst_positive_weight_loss(x::VecNum, ::Nothing)
    return zero_safe_neg(minimum(x))
end
function worst_positive_weight_loss(x::VecNum, w::VecNum)
    return zero_safe_neg(minimum(x[t] for t in axes(x, 1) if zero(w[t]) < w[t]))
end
"""
    positive_weight_rows(::Nothing, T::Integer) -> Base.OneTo
    positive_weight_rows(w::VecNum, T::Integer) -> Vector{Int}

Return the indices of the observations with positive weight.

A programme with one row for each observation builds its rows on these indices. An observation with zero weight has no probability, so its row does not change the optimum. But the row of a large loss makes a cone programme harder to solve, and an exponential cone row can stop the solver far from the optimum. The JuMP constraint layer of the entropic, the relativistic and the power norm measures reads it, and [`ERM_worst_case`](@ref), [`RRM_worst_case`](@ref) and [`PRM_worst_case`](@ref) expand their distribution from these rows.

# Arguments

  - `w`: Resolved observation weights from [`checked_observation_weights`](@ref), or `nothing`.
  - `T`: Number of observations.

# Returns

  - The indices `1:T` when `w` is `nothing`. Otherwise, the indices `t` with `w[t] > 0`.

# Related

  - [`worst_positive_weight_loss`](@ref)
  - [`checked_observation_weights`](@ref)
"""
function positive_weight_rows(::Nothing, T::Integer)
    return Base.OneTo(T)
end
function positive_weight_rows(w::VecNum, ::Integer)
    return findall(v -> zero(v) < v, w)::Vector{Int}
end
"""
    supports_precomputed_returns(r::AbstractBaseRiskMeasure,
                                 rk::AbstractRiskInputKind = risk_input_kind(r)) -> Bool

Return whether risk measure `r` has a *precomputed-returns* form, that is, whether the
functor `r(x::VecNum)` can evaluate its expected risk on a net-return series `x` alone.

The form exists exactly when the value of the measure is a function of the series alone:

  - A [`NetReturnsInput`](@ref) measure, of the quantile and the drawdown families, always
    answers `true`. Its functor is the net-returns functor.
  - A measure of the moment family, [`LowOrderMoment`](@ref), [`HighOrderMoment`](@ref),
    [`MedianAbsoluteDeviation`](@ref) and [`ThirdCentralMoment`](@ref), answers `true` when
    its target does not read the weights.
    That is the case when `mu` is `nothing`, a scalar or a centring function. A per-asset
    `mu`, a `VecNum` or a `VectorScalar`, reduces as `dot(w, mu)` and needs the weights that the
    series no longer carries, so the answer is `false`.
  - A [`WeightsInput`](@ref) measure, such as [`Variance`](@ref), [`Skewness`](@ref) and
    [`Kurtosis`](@ref), a tracking measure and a composite that carries a variance, such as
    `VarianceSkewKurtosis`, answer `false`. The risk of a bare return
    series has no definition for them.

This predicate keeps the precomputed-returns contract safe. The functor `r(w)` of a
`WeightsInput` measure has the same `r(::VecNum)` signature as the contract, so dispatch
cannot tell weights from returns. [`expected_risk_from_returns`](@ref) reads this predicate,
and it throws an error that explains the refusal for an ineligible measure. It never reads
the series as weights.

The kind of the measure is the second slot, and its default is [`risk_input_kind`](@ref) of
the measure. A measure that declares its own one-argument method answers for itself. Every
other call dispatches on the kind: `(::Any, ::NetReturnsInput)` answers `true` and
`(::Any, ::WeightsInput)` answers `false`. This method takes a [`WeightsReturnsFeesInput`](@ref)
measure that declares no method of its own. Every such measure declares it beside its
definition. A moment measure declares
`supports_precomputed_returns(r::T) = weight_independent_target(r.mu)`, and a measure that
reads the weights, such as a tracking measure or a composite that carries a variance, declares
`supports_precomputed_returns(::T) = false`. The completeness test in `test_09_risk_measures.jl`
makes the omission fail in CI.

# Validation

  - A [`WeightsReturnsFeesInput`](@ref) measure that reaches this method declared no method of its own. It throws an `ArgumentError` that states the declaration to write.

# Related

  - [`expected_risk_from_returns`](@ref)
  - [`risk_input_kind`](@ref)
  - [`AbstractRiskInputKind`](@ref)
  - [`WeightsReturnsFeesInput`](@ref)
  - [`weight_independent_target`](@ref)
"""
function supports_precomputed_returns(r::AbstractBaseRiskMeasure,
                                      ::WeightsReturnsFeesInput = risk_input_kind(r))
    return throw(ArgumentError("`$(typeof(r))` is a `WeightsReturnsFeesInput` risk measure that does not declare `supports_precomputed_returns`. Declare it at the measure's definition site: a moment measure as `supports_precomputed_returns(r::$(typeof(r))) = weight_independent_target(r.mu)`; a weights-dependent measure (tracking, variance-carrying composite) as `supports_precomputed_returns(::$(typeof(r))) = false`."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true`. A [`NetReturnsInput`](@ref) measure always supports precomputed returns,
because its functor is the net-returns functor.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`NetReturnsInput`](@ref)
"""
supports_precomputed_returns(::Any, ::NetReturnsInput)::Bool = true
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `false`. A [`WeightsInput`](@ref) measure never supports precomputed returns,
because its functor reads portfolio weights, not a return series.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`WeightsInput`](@ref)
"""
supports_precomputed_returns(::Any, ::WeightsInput)::Bool = false
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true`. A `nothing` target reads no weights, so a bare return series is enough to
evaluate it.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`weight_independent_target`](@ref)
"""
weight_independent_target(::Nothing)::Bool = true
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true`. A scalar target reads no portfolio weights, so a bare return series is
enough to evaluate it.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`weight_independent_target`](@ref)
"""
weight_independent_target(::Number)::Bool = true
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `false`. The target reads the portfolio weights, as a per-asset `mu` does through
`dot(w, mu)`, so a bare return series is not enough to evaluate it.

# Related

  - [`supports_precomputed_returns`](@ref)
  - [`weight_independent_target`](@ref)
"""
weight_independent_target(::Any)::Bool = false
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the fee that a moment target `mu` subtracts, so that a per-asset target centres a net series on its net mean.

A per-asset target states a gross expected return, ``\\boldsymbol{w}^\\intercal \\boldsymbol{\\mu}``. The series a moment measure centres is net of the fee, so the target is the net mean ``\\boldsymbol{w}^\\intercal \\boldsymbol{\\mu} - \\bar{F}(\\boldsymbol{w})``, where ``\\bar{F}`` is the mean fee per period that [`term_fees`](@ref) charges. A per period fee then cancels from every deviation, and the value of the measure agrees with its `JuMP` model. A target that [`weight_independent_target`](@ref) calls weight-independent (the mean or the median of the net series, or a scalar threshold) is already stated on the net series, so it subtracts nothing.

# Arguments

  - `mu`: The target slot of the measure.
  - `w`: The weights of the target, ``\\boldsymbol{w}`` in ``\\boldsymbol{w}^\\intercal \\boldsymbol{\\mu}``.
  - `fees`: Fee of the portfolio whose series is centred, or `nothing`.
  - `T`: Observation count of the series, over which the one-off terms are spread.

# Returns

  - `f::Number`: ``\\bar{F}(\\boldsymbol{w})`` for a per-asset target, and a zero of the element type of `w` otherwise.

# Related

  - [`weight_independent_target`](@ref)
  - [`term_fees`](@ref)
  - [`calc_moment_target`](@ref)
  - [`calc_deviations_vec`](@ref)
"""
function moment_target_fees(mu, w::VecNum, fees::Option{<:Fees}, T::Integer)
    return weight_independent_target(mu) ? zero(eltype(w)) : term_fees(w, fees, T, true)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for risk measures that are not intended for use in portfolio optimisation routines.

These risk measures serve analysis, reports and diagnostics. No optimiser takes one as an objective or as a constraint. Subtype this for a risk measure that an optimiser must not accept.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`AbstractOptimisationRiskMeasure`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`AbstractHierarchicalRiskMeasure`](@ref)
"""
abstract type AbstractNonOptimisationRiskMeasure <: AbstractBaseRiskMeasure end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for risk measures that are intended for use in portfolio optimisation routines.

Every concrete risk measure that an optimiser takes as an objective or as a constraint subtypes `AbstractOptimisationRiskMeasure`, through [`AbstractRiskMeasure`](@ref) or [`AbstractHierarchicalRiskMeasure`](@ref).

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`AbstractHierarchicalRiskMeasure`](@ref)
  - [`AbstractNonOptimisationRiskMeasure`](@ref)
  - [`AbstractBaseRiskMeasure`](@ref)
"""
abstract type AbstractOptimisationRiskMeasure <: AbstractBaseRiskMeasure end
"""
    const VecOptRM = AbstractVector{<:AbstractOptimisationRiskMeasure}

Alias for an abstract vector of [`AbstractOptimisationRiskMeasure`](@ref) elements.

# Related

  - [`AbstractOptimisationRiskMeasure`](@ref)
  - [`OptRM_VecOptRM`](@ref)
  - [`VecRM`](@ref)
"""
const VecOptRM = AbstractVector{<:AbstractOptimisationRiskMeasure}
"""
    const OptRM_VecOptRM = Union{AbstractOptimisationRiskMeasure, VecOptRM}

Union type accepting a single [`AbstractOptimisationRiskMeasure`](@ref) or a vector of them.

# Related

  - [`AbstractOptimisationRiskMeasure`](@ref)
  - [`VecOptRM`](@ref)
"""
const OptRM_VecOptRM = Union{AbstractOptimisationRiskMeasure, VecOptRM}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for standard risk measures used in portfolio optimisation.

Subtype `AbstractRiskMeasure` for a concrete risk measure that a `JuMP` optimiser builds into its model, as an objective or as a constraint. A clustering optimiser accepts it too.

# Interfaces

To implement a new risk measure, subtype `AbstractRiskMeasure` with a `settings::RiskMeasureSettings` field, and implement the methods below. `set_risk_expression!` reads the `scale` and the `rke` of the field, `set_risk_upper_bound!` reads its `ub`, and [`expected_risk`](@ref) reads its `scale` when several measures combine.

## `risk_input_kind`

  - `risk_input_kind(r::MyRiskMeasure) -> AbstractRiskInputKind`: Declare which of the three functor shapes the measure exposes. There is no default: an undeclared measure throws rather than routing to the wrong input shape.

### Arguments

  - `r`: The concrete subtype instance.

### Returns

  - `kind::AbstractRiskInputKind`: One of `NetReturnsInput()`, `WeightsReturnsFeesInput()` or `WeightsInput()`.

## The functor

[`expected_risk`](@ref) evaluates the measure as a functor, in the shape its kind declares:

  - `(r::MyRiskMeasure)(x::VecNum) -> Number` under [`NetReturnsInput`](@ref), where `x` is the net portfolio return series [`calc_net_returns`](@ref) builds.
  - `(r::MyRiskMeasure)(w::VecNum, X::MatNum, fees::Option{<:Fees}) -> Number` under [`WeightsReturnsFeesInput`](@ref).
  - `(r::MyRiskMeasure)(w::VecNum) -> Number` under [`WeightsInput`](@ref).

## `supports_precomputed_returns`

  - `supports_precomputed_returns(r::MyRiskMeasure) -> Bool`: Whether the risk of the measure is a function of the net return series alone. A [`WeightsReturnsFeesInput`](@ref) measure declares it, and the fallback for that kind throws rather than guessing. The other two kinds answer through the kind itself.

## `prior_reads`

  - `prior_reads(r::MyRiskMeasure) -> Tuple{Bool, Bool}`: Whether the measure reads the moments of a prior, and whether it reads its scenarios. The default answers through the kind. Under a prior with a `horizon`, a composite measure with no kind needs a method.

## `set_risk_constraints!`

  - `set_risk_constraints!(model::JuMP.Model, i, r::MyRiskMeasure, opt::RiskConstraintOwner, pr::AbstractPriorResult, args...; kwargs...)`: Builds the measure into the model of a `JuMP` optimiser, or of a programme Allocation Set, and returns its risk expression. There is no fallback.

The method builds the risk expression from the model's weights, then registers it with [`set_risk_bounds_and_expression!`](@ref), which reads the bound and the contribution to the aggregate risk expression off `r.settings`. A tracking measure, and a range that has a bound, read the bounded expression from that call, so the call is mandatory. Each rebuilds the measure with its request in the `ub` of the `settings`, so the type needs a keyword constructor. A range gives each of its tails the keyword `term`, the [`RiskMeasureSettings`](@ref) of the term that an objective reads. A builder whose objective and whose bound read two expressions takes `term::RiskMeasureSettings = r.settings`, and reads `rke` and `scale` from it. Scale every constraint by [`get_constraint_scale`](@ref), and multiply any constant bound by [`get_k`](@ref), so the bound is compared against unrescaled weights under a ratio objective.

A measure can subtract the risk of an inner measure. It then gives the inner build a `term` with `rke = true` and a negative `scale`. The inner build then shares no rows with the other measures of the model.

## Optional methods

Each has a fallback on [`AbstractBaseRiskMeasure`](@ref):

  - `needs_previous_weights(r::MyRiskMeasure) -> Bool`: `true` for a measure that reads the previous weights; the fallback answers `false`.
  - `bigger_is_better(r::MyRiskMeasure) -> Bool`: `true` for a measure a caller maximises; the fallback answers `false`.
  - `supports_gain_tail(r::MyRiskMeasure) -> Bool`: `true` for a measure that can be the gain tail of a range. Its method of `set_risk_constraints!` then takes a keyword `loss::Bool = true`, and reads the negated portfolio when it is `false`. The fallback on `AbstractRiskMeasure` answers `false`.
  - [`factory`](@ref): rebuild the measure against a prior result before it is evaluated, for a measure whose slots are filled from the prior.

A Range variant subtypes [`AbstractRangeRiskMeasure`](@ref), whose `# Interfaces` section states two more methods.

# Related

  - [`AbstractOptimisationRiskMeasure`](@ref)
  - [`AbstractHierarchicalRiskMeasure`](@ref)
  - [`AbstractRangeRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`risk_input_kind`](@ref)
  - [`expected_risk`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
abstract type AbstractRiskMeasure <: AbstractOptimisationRiskMeasure end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the **Range** variants: the risk measures that are the sum of a measure of the losses and a measure of the gains.

A range penalises the spread between the two tails of the net portfolio returns. Its value is ``\\mathcal{R}_{\\mathrm{loss}}(\\hat{\\boldsymbol{r}}) + \\mathcal{R}_{\\mathrm{gain}}(-\\hat{\\boldsymbol{r}})``, so the gain tail reads the negated returns and the two tails add. A formulation of a range either *decomposes* into two point measures, which the single-tail builders build, or *fuses* the two tails into one programme.

# Interfaces

A range is an [`AbstractRiskMeasure`](@ref), so it implements the methods of that `# Interfaces` section. Its `set_risk_constraints!` comes from one of two forms.

## A formulation that decomposes

Implement the two methods below. The method of [`set_risk_constraints!`](@ref) for an `AbstractRangeRiskMeasure` then builds the range: it builds `loss` with `loss = true` and `gain` with `loss = false`, and it registers their sum once. When the range is itself the gain tail of a range, the two sides exchange: it builds `loss` with `loss = false` and `gain` with `loss = true`.

  - `range_tails(r::MyRange) -> RangeTails`: The two measures of the range, the **Range Tails**. Each tail carries `rke = false`, and [`supports_gain_tail`](@ref) is `true` for the gain tail.
  - `range_risk_key(r::MyRange) -> Symbol`: The Model State key of the sum, by the convention `<base>_range_risk_`.

## A formulation that fuses

Implement a method of [`set_risk_constraints!`](@ref) for the formulation, and declare no `range_tails`. Its method is more specific than the method for an `AbstractRangeRiskMeasure`. `range_tails` then throws an `ArgumentError` that names the type. A formulation that can be the gain tail of a range declares [`supports_gain_tail`](@ref) too. When its [`risk_input_kind`](@ref) is [`WeightsReturnsFeesInput`](@ref), it also declares a method of [`gain_tail_risk`](@ref), which gives its value on the negated portfolio. A fee keeps its sign when the weights change sign, so the library has no generic value of such a range as a gain tail. A [`Frontier`](@ref) on the gain tail reads that value at its corners.

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`range_tails`](@ref)
  - [`RangeTails`](@ref)
  - [`supports_gain_tail`](@ref)
  - [`gain_tail_risk`](@ref)
  - [`range_risk_key`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
abstract type AbstractRangeRiskMeasure <: AbstractRiskMeasure end
"""
    range_tails(r::AbstractRangeRiskMeasure) -> RangeTails

Decompose a range risk measure into the two point measures it is the sum of.

A range measure is its base measure applied twice: once to the losses at level `alpha`, and once to the gains at the second level the range carries (`beta`, `owa_hi`, …). The two point measures are the whole content of that statement, so a range declares them here once and both of its consumers read them from this one place:

  - The method of [`set_risk_constraints!`](@ref) for an [`AbstractRangeRiskMeasure`](@ref) builds `loss` with `loss = true` and `gain` with `loss = false`, then sums the two expressions. When the range is itself a gain tail, it exchanges the two sides.
  - The measure's own `r(x::VecNum)` functor is the value-level twin of the same sum, `loss(x) + gain(-x)`.

The tails carry `RiskMeasureSettings(; rke = false)`: an upper bound and a risk-expression contribution belong to the range as a whole, which registers them once from the composite expression. The objective still reads the expression of each tail, so the builder gives the tails its own settings in the keyword `term`. A range that *fuses* its two tails into a shared formulation rather than duplicating one ([`Range`](@ref), [`ValueatRiskRange`](@ref) under [`DistributionValueatRisk`](@ref), and [`OrderedWeightsArrayRange`](@ref) under [`ExactOrderedWeightsArray`](@ref) or [`SortingNetworkOrderedWeightsArray`](@ref)) declares no tails, because there are no two sub-models to build.

There is no default. A range that fuses throws rather than returning a decomposition that does not describe it. A measure that is not a range has no method.

# Arguments

  - `r`: Range risk measure.

# Validation

  - Throws an `ArgumentError` when the range `r` declares no method of its own, which a range that fuses its two tails into a single formulation does.

# Returns

  - `tails::RangeTails`: The loss-tail and gain-tail point measures. A method of a range of your own builds it, and its constructor refuses a tail that adds to the risk expression.

# Related

  - [`AbstractRangeRiskMeasure`](@ref)
  - [`RangeTails`](@ref)
  - [`range_risk_key`](@ref)
  - [`GenericValueatRiskRange`](@ref)
  - [`RiskMeasureSettings`](@ref)
"""
function range_tails(r::AbstractRangeRiskMeasure)
    return throw(ArgumentError("`range_tails` is not defined for `$(typeof(r))`. Only a range risk measure that is the sum of two point measures decomposes; a measure that fuses its two tails into one formulation declares none. To use such a range as the gain tail of a range, declare `PortfolioOptimisers.supports_gain_tail(::$(nameof(typeof(r)))) = true`. A range that reads the weights, the returns and the fees also declares a method `PortfolioOptimisers.gain_tail_risk(r::$(nameof(typeof(r))), w, X, fees, ::PortfolioOptimisers.WeightsReturnsFeesInput)` that gives its value on the negated portfolio."))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the **Range Tails** of a range risk measure: the two point measures whose sum is the range.

[`range_tails`](@ref) returns it, and a range of your own builds it in its method of that verb. The `loss` tail reads the net portfolio returns, and the `gain` tail reads their negation at the second level of the range. An upper bound and a risk-expression contribution belong to the range as a whole, which registers them once from the composite expression. So each tail carries `rke = false`, and the constructor refuses a tail that does not. [`supports_gain_tail`](@ref) must be `true` for the gain tail, and the constructor refuses any other measure there.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RangeTails(loss::AbstractRiskMeasure, gain::AbstractRiskMeasure) -> RangeTails
    RangeTails(; loss::AbstractRiskMeasure, gain::AbstractRiskMeasure) -> RangeTails

# Validation

  - `loss.settings.rke` and `gain.settings.rke` are `false`. Otherwise an `ArgumentError` is raised.
  - `supports_gain_tail(gain)`. Otherwise an `ArgumentError` is raised.
  - The keyword constructor refuses a tail that is not an [`AbstractRiskMeasure`](@ref) with a `TypeError`. The positional constructor checks only a pair of `AbstractRiskMeasure`s: the generic positional method that `@concrete` adds takes any other pair with no check.

# Examples

```jldoctest
julia> off = RiskMeasureSettings(; rke = false);

julia> tails = PortfolioOptimisers.RangeTails(;
                                              loss = ConditionalValueatRisk(; settings = off,
                                                                            alpha = 0.05),
                                              gain = ConditionalValueatRisk(; settings = off,
                                                                            alpha = 0.1));

julia> (tails.loss.alpha, tails.gain.alpha)
(0.05, 0.1)

julia> PortfolioOptimisers.RangeTails(; loss = ConditionalValueatRisk(),
                                      gain = ConditionalValueatRisk())
ERROR: ArgumentError: Each tail of a range carries `rke = false`, because the range registers its risk expression once. Got
loss.settings.rke => true
gain.settings.rke => true
Stacktrace:
[...]
```

# Related

  - [`range_tails`](@ref)
  - [`supports_gain_tail`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`GenericValueatRiskRange`](@ref)
"""
@concrete struct RangeTails <: AbstractEstimator
    """
    The point measure of the losses, at the first level of the range.
    """
    loss
    """
    The point measure of the gains, read on the negated returns at the second level of the range.
    """
    gain
    function RangeTails(loss::AbstractRiskMeasure, gain::AbstractRiskMeasure)
        @argcheck(!loss.settings.rke && !gain.settings.rke,
                  ArgumentError("Each tail of a range carries `rke = false`, because the range registers its risk expression once. Got\nloss.settings.rke => $(loss.settings.rke)\ngain.settings.rke => $(gain.settings.rke)"))
        @argcheck(supports_gain_tail(gain),
                  ArgumentError("The gain tail of a range measures the negated portfolio, and `$(nameof(typeof(gain)))` cannot be built on that side. A range that decomposes answers for its loss tail. Use a measure that `supports_gain_tail` answers `true` for. For a measure of your own, build it under `loss = false` on the negated portfolio and declare `PortfolioOptimisers.supports_gain_tail(::$(nameof(typeof(gain)))) = true`."))
        return new{typeof(loss), typeof(gain)}(loss, gain)
    end
end
function RangeTails(; loss::AbstractRiskMeasure, gain::AbstractRiskMeasure)::RangeTails
    return RangeTails(loss, gain)
end
"""
    const VecRM = AbstractVector{<:AbstractRiskMeasure}

Alias for an abstract vector of [`AbstractRiskMeasure`](@ref) elements.

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RM_VecRM`](@ref)
  - [`VecOptRM`](@ref)
"""
const VecRM = AbstractVector{<:AbstractRiskMeasure}
"""
    const RM_VecRM = Union{AbstractRiskMeasure, VecRM}

Union type accepting a single [`AbstractRiskMeasure`](@ref) or a vector of them.

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`VecRM`](@ref)
"""
const RM_VecRM = Union{AbstractRiskMeasure, VecRM}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for hierarchical risk measures used in portfolio optimisation.

Subtype `AbstractHierarchicalRiskMeasure` to implement risk measures that operate on hierarchical or clustered portfolio structures. These measures are designed for use as objectives or constraints in optimisation problems that leverage asset clustering, hierarchical risk parity, or similar techniques.

# Interfaces

A hierarchical measure is only ever evaluated at the value level, through [`expected_risk`](@ref), so it builds no `JuMP` model and needs no model builder. To implement a new one, subtype `AbstractHierarchicalRiskMeasure` with a `settings::HierarchicalRiskMeasureSettings` field, and implement the methods below. [`expected_risk`](@ref) reads the `scale` of the field when several measures combine.

## `risk_input_kind`

  - `risk_input_kind(r::MyRiskMeasure) -> AbstractRiskInputKind`: Declare which of the three functor shapes the measure exposes. There is no default: an undeclared measure throws rather than routing to the wrong input shape.

### Arguments

  - `r`: The concrete subtype instance.

### Returns

  - `kind::AbstractRiskInputKind`: One of `NetReturnsInput()`, `WeightsReturnsFeesInput()` or `WeightsInput()`.

## The functor

[`expected_risk`](@ref) evaluates the measure as a functor, in the shape its kind declares:

  - `(r::MyRiskMeasure)(x::VecNum) -> Number` under [`NetReturnsInput`](@ref), where `x` is the net portfolio return series [`calc_net_returns`](@ref) builds.
  - `(r::MyRiskMeasure)(w::VecNum, X::MatNum, fees::Option{<:Fees}) -> Number` under [`WeightsReturnsFeesInput`](@ref).
  - `(r::MyRiskMeasure)(w::VecNum) -> Number` under [`WeightsInput`](@ref).

## `supports_precomputed_returns`

  - `supports_precomputed_returns(r::MyRiskMeasure) -> Bool`: Whether the risk of the measure is a function of the net return series alone. A [`WeightsReturnsFeesInput`](@ref) measure declares it, and the fallback for that kind throws rather than guessing. The other two kinds answer through the kind itself.

## Optional methods

Each has a fallback on [`AbstractBaseRiskMeasure`](@ref):

  - `needs_previous_weights(r::MyRiskMeasure) -> Bool`: `true` for a measure that reads the previous weights; the fallback answers `false`.
  - `bigger_is_better(r::MyRiskMeasure) -> Bool`: `true` for a measure a caller maximises; the fallback answers `false`.
  - [`factory`](@ref): rebuild the measure against a prior result before it is evaluated, for a measure whose slots are filled from the prior.

# Related

  - [`AbstractOptimisationRiskMeasure`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`risk_input_kind`](@ref)
  - [`expected_risk`](@ref)
"""
abstract type AbstractHierarchicalRiskMeasure <: AbstractOptimisationRiskMeasure end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all risk measure settings.

A settings object carries the three things a risk measure needs that are not part of the risk itself: the combination weight `scale`, whether the measure contributes to the model's risk expression (`rke`), and the bound the optimiser enforces on the measure's own expression. All concrete risk measure settings types should subtype `AbstractRiskMeasureSettings`.

# Interfaces

To implement a new concrete settings type, subtype `AbstractRiskMeasureSettings` and give it these fields:

## Required fields

  - `scale::Number`: Combination weight, read by `set_risk_expression!` and by the value-level readers.
  - `rke::Bool`: Whether the measure contributes to the model's aggregate risk expression.

## Optional field

  - A bound field. [`RiskMeasureSettings`](@ref) names it `ub` and bounds the expression from above; [`MaximisationRiskMeasureSettings`](@ref) names it `lb` and bounds it from below. [`HierarchicalRiskMeasureSettings`](@ref) has none, because a clustering optimiser builds no model to bound.

# Related

  - [`AbstractJuMPRiskMeasureSettings`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
"""
abstract type AbstractRiskMeasureSettings <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for risk measure settings used in JuMP-based optimisation routines.

Every concrete settings type that a `JuMP` optimisation reads subtypes `AbstractJuMPRiskMeasureSettings`. [`RiskMeasureSettings`](@ref) and [`MaximisationRiskMeasureSettings`](@ref) are the two that the library defines.

# Related

  - [`AbstractRiskMeasureSettings`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`MaximisationRiskMeasureSettings`](@ref)
"""
abstract type AbstractJuMPRiskMeasureSettings <: AbstractRiskMeasureSettings end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for bound-transformation strategies applied to efficient frontier bounds.

A bound and the risk expression it bounds are not always in the same units. A concrete subtype names the conversion between them, and it is used twice: once on a stated bound value, and once on each end of a [`Frontier`](@ref) sweep span. Because the span is transformed before it is divided, the sweep points are evenly spaced in the units of the **expression**, not in the units of the measure.

# Interfaces

To implement a new bound transformation, subtype `AbstractFrontierBoundEstimator` and implement:

## Required method name

  - `variance_risk_bounds_val(bound::MyBound, ub::Num_VecNum)`: Convert a stated bound into the units of the risk expression.

### Arguments

  - `bound`: The bound-transformation instance.
  - `ub`: The bound value the caller stated.

### Returns

  - The converted bound, in the units of the risk expression.

The [`Frontier`](@ref) arm of `variance_risk_bounds_val` is generic and needs no method. The sweep applies the same transformation to both ends of its span in `rebuild_risk_frontier`, which reads `bound` off the `Frontier` and branches on it there.

# Related

  - [`LinearBound`](@ref)
  - [`SquareRootBound`](@ref)
  - [`SquaredBound`](@ref)
  - [`variance_risk_bounds_val`](@ref)
  - [`Frontier`](@ref)
"""
abstract type AbstractFrontierBoundEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Applies a square-root transformation to bound values before enforcing them.

The conversion is `sqrt(ub)`. The caller writes the bound against the **measure**, and the model enforces it against the square root of that quantity, so a bound on a variance becomes a bound on a standard deviation. A formulation uses it when the risk expression is in standard-deviation units and the bound of the caller is in variance units, as the second-order cone forms of [`Kurtosis`](@ref) and [`NegativeSkewness`](@ref) are. This is also the transformation the default [`Variance`](@ref) formulation takes, so a `Variance` frontier is evenly spaced in **standard-deviation** units, and its variances are **not** evenly spaced.

# Related

  - [`AbstractFrontierBoundEstimator`](@ref)
  - [`LinearBound`](@ref)
  - [`SquaredBound`](@ref)
  - [`variance_risk_bounds_val`](@ref)
"""
struct SquareRootBound <: AbstractFrontierBoundEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Passes bound values through unchanged (identity transformation).

The conversion is `ub` itself. The caller writes the bound against the **measure**, and the model enforces it against that same quantity. A formulation uses it when the risk expression and the bound of the caller are in the same units, as the semidefinite form of [`Variance`](@ref) is, with both in variance units. This is the default of [`Frontier`](@ref), so a sweep that names no `bound` is evenly spaced in the units of the measure.

# Related

  - [`AbstractFrontierBoundEstimator`](@ref)
  - [`SquareRootBound`](@ref)
  - [`SquaredBound`](@ref)
  - [`variance_risk_bounds_val`](@ref)
"""
struct LinearBound <: AbstractFrontierBoundEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Applies a squaring transformation to bound values before enforcing them.

The conversion is `ub^2`. The caller writes the bound against the **measure**, and the model enforces it against the square of that quantity, so a bound on a standard deviation becomes a bound on a variance. A formulation uses it when the risk expression is in squared units and the bound of the caller is in linear units, as the kurtosis term of [`VarianceSkewKurtosis`](@ref) is under a second-moment formulation that is not quadratic.

# Related

  - [`AbstractFrontierBoundEstimator`](@ref)
  - [`LinearBound`](@ref)
  - [`SquareRootBound`](@ref)
  - [`variance_risk_bounds_val`](@ref)
"""
struct SquaredBound <: AbstractFrontierBoundEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Sweeps the efficient frontier by solving the model once at each of `N` evenly spaced bound values.

Stand this in a risk measure's bound slot instead of a number. The optimisation then reads the span off two corner portfolios, divides it into `N` levels, and returns one portfolio per level. The corners are a minimum-risk solve and a maximum-return solve of the whole model. When the bound is on the measure that the minimum-risk solve minimises, the span covers the whole attainable range of the bound. When the bound is on one term of a composite measure, or on one measure of several, the span runs between the values of the bound at the two corners, and the term can reach a lower value than its value at the minimum-risk corner.

The levels are evenly spaced in the units of the **risk expression** the bound is applied to, which `bound` names, and not in the units of the measure. See [`SquareRootBound`](@ref) for the case where the two differ.

!!! warning "A sweep under `MaximumRatio`"

    Under [`MaximumRatio`](@ref), a sweep needs a solver wrapper. This holds for a `Frontier` and for a vector of bounds, on a risk ceiling and on a return floor of [`JuMPReturnsSettings`](@ref). The objective homogenises the model with one more variable, the ratio factor. A sweep builds the model once and writes each level into a `JuMP.Parameter`. The bound row multiplies that parameter by the ratio factor. A solver that receives the parameter as a variable sees a product of two variables, and a conic solver such as Clarabel refuses it with `MOI.UnsupportedConstraint{MOI.ScalarQuadraticFunction{Float64}, MOI.LessThan{Float64}}`. Each point then returns an [`OptimisationFailure`](@ref).

    Wrap the solver in the `Optimizer` of [ParametricOptInterface](https://jump.dev/ParametricOptInterface.jl/stable/). The wrapper puts the value of each parameter into the row before the solve, so the solver receives a linear row. Version 0.15 or later takes the type of the inner solver, and passes the `settings` of the [`Solver`](@ref) to it.

    ```julia
    import ParametricOptInterface as POI
    using Clarabel
    slv = Solver(; name = :clarabel, solver = () -> POI.Optimizer(Clarabel.Optimizer),
                 settings = Dict("verbose" => false))
    ```

    The span of a `Frontier` does not read the homogenised model. A minimum-risk solve on that model gives the maximum-ratio portfolio, and a maximum-return solve is unbounded. So the span comes from a second model that is not homogenised, with [`resolve_ratio_frontier!`](@ref), and it is the span of the same `Frontier` under [`MinimumRisk`](@ref). The second model costs one more model build. A risk ceiling above the risk of the maximum-ratio portfolio does not bind, so every level above that risk returns the maximum-ratio portfolio.

    Under every other objective the ratio factor is the number `1`, and the sweep needs no wrapper. The [efficient frontier](@ref example-efficient-frontier) example sweeps a `MaximumRatio` frontier in this way.

Page 82 of [markowitz1952](@cite) states the efficient set for the variance, as the minimum variance for a given expected return and the maximum expected return for a given variance. Equations 8.7 and 8.10 of [cajas2025](@cite) state the two programmes for a general convex risk measure, and the text of that section builds a frontier by a sweep of the bound.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Frontier(;
        N::Integer = 20,
        bound::AbstractFrontierBoundEstimator = LinearBound()
    ) -> Frontier

Creates a `Frontier` with `N` points, a scaling factor of `1`, and the specified `bound` strategy. Used to set appropriate frontier bounds in [`variance_risk_bounds_val`](@ref) and [`second_moment_bound_val`](@ref).

    Frontier(N::Integer, factor::Number = 1, bound::AbstractFrontierBoundEstimator = LinearBound()) -> Frontier

Creates a `Frontier` whose `factor` and `bound` a formulation chose. The keyword form pins `factor` to `1`, because a caller states a bound in the units of the measure and knows nothing of the internal scaling of the model. A formulation does know: it reads the `Frontier` of the caller, keeps its `N`, and rebuilds it with the conversion that its own risk expression needs, as [`variance_risk_bounds_val`](@ref) and [`second_moment_bound_val`](@ref) do. The sweep values come later, in [`rebuild_risk_frontier`](@ref), once the two corner portfolios are known: `bound` transforms each end of the span, `factor` multiplies both, and `range` divides the result into `N` levels.

## Validation

  - `N > 1` and `N <= RESOURCE_LIMITS[].max_frontier`. The sweep runs from the minimum-risk end to the maximum-return end, so it needs two points. Each sweep point runs a full solve, see [`RESOURCE_LIMITS`](@ref). This is the cheap early check on **one** bound. The sweep across several swept bounds is their product, capped separately at Model Assembly by [`assert_frontier_sweep_cap`](@ref).
  - `isfinite(factor)` and `factor > 0`.

# Examples

```jldoctest
julia> Frontier(; N = 15)
Frontier
       N ┼ Int64: 15
  factor ┼ Int64: 1
   bound ┴ LinearBound()
```

# Related

  - [`AbstractFrontierBoundEstimator`](@ref)
  - [`LinearBound`](@ref)
  - [`SquareRootBound`](@ref)
  - [`SquaredBound`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`rebuild_risk_frontier`](@ref)

# References

  - $(ref_dict[:markowitz1952]) Page 82.
  - $(ref_dict[:cajas2025]) Sections 8.2.1 and 8.2.2, Equations 8.7 and 8.10.
"""
@concrete struct Frontier <: AbstractAlgorithm
    """
    $(field_dict[:N_fr])
    """
    N
    """
    $(field_dict[:factor_fr])
    """
    factor
    """
    $(field_dict[:bound_fr])
    """
    bound
    function Frontier(N::Integer, factor::Number = 1,
                      bound::AbstractFrontierBoundEstimator = LinearBound())::Frontier
        @argcheck(N > one(N),
                  DomainError(N,
                              "N must be > 1: the sweep runs from the minimum-risk end to the maximum-return end, and one point cannot hold both. To solve at one bound, give the bound as a number."))
        assert_resource_cap(N, RESOURCE_LIMITS[].max_frontier, :N, :max_frontier)
        @argcheck(isfinite(factor), IsNonFiniteError("factor must be finite, got $factor"))
        @argcheck(factor > zero(factor), DomainError(factor, "factor must be positive"))
        return new{typeof(N), typeof(factor), typeof(bound)}(N, factor, bound)
    end
end
function Frontier(; N::Integer = 20,
                  bound::AbstractFrontierBoundEstimator = LinearBound())::Frontier
    return Frontier(N, 1, bound)
end
"""
$(DocStringExtensions.TYPEDEF)

Asks the builder of a tracked measure, or of a tail of a range, for the expression that its bound acts on.

[`RiskTrackingRiskMeasure`](@ref) and [`RiskTrackingError`](@ref) build the measure that they track, and they state the bound themselves. The bound row multiplies the bound by ``k``, so it needs an expression of degree one in the weights and ``k``, and only the builder of the measure knows that expression. The tracking builder puts this request into the bound slot of the tracked measure. The builder of the measure converts the request with the conversion that it uses for a bound, and [`set_risk_upper_bound!`](@ref) registers the expression and the converted request in place of a row.

A range measure with a bound has the same need for each of its tails, and [`set_range_tail_constraints!`](@ref) puts the request into the bound slot of the tail. A tail can have a bound of its own, so that request carries it in the `ub` field.

# Mathematical definition

The converted request states the bounded expression as a function of the risk.

```math
\\begin{align}
e &= k \\, f \\, \\beta\\left(R(\\boldsymbol{w})\\right)\\,.
\\end{align}
```

Where:

  - ``e``: The expression of degree one.
  - $(math_dict[:k_budget])
  - ``f``: The `factor` field.
  - ``\\beta``: The conversion that the `bound` field names, ``x`` for [`LinearBound`](@ref) and ``\\sqrt{x}`` for [`SquareRootBound`](@ref).
  - ``R``: The risk measure.
  - $(math_dict[:w_port])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    TrackedRiskBound(prefix::Symbol, rke::Bool, level::Number, exact::Bool, factor::Number = 1,
                     bound::AbstractFrontierBoundEstimator = LinearBound(),
                     ub::Option{<:Union{Num_VecNum, Frontier}} = nothing) -> TrackedRiskBound

Creates the request of a tracking builder or of a range builder.

    TrackedRiskBound(ub::TrackedRiskBound, factor::Number,
                     bound::AbstractFrontierBoundEstimator) -> TrackedRiskBound

Creates the request that a builder converted.

# Related

  - [`Frontier`](@ref)
  - [`RkRtBounds`](@ref)
  - [`set_tracked_risk_constraints!`](@ref)
  - [`set_range_tail_constraints!`](@ref)
  - [`variance_risk_bounds_val`](@ref)
"""
@concrete struct TrackedRiskBound <: AbstractAlgorithm
    """
    `prefix`: The Model State namespace of the request, which the expression is registered under. A tracking builder gives the namespace of the tracked build.
    """
    prefix
    """
    `rke`: Whether the objective reads the risk expression that the builder returns.
    """
    rke
    """
    `level`: The size of the risk that the builder of the request states its rows at, or zero when it states none. It is the bound of the independent mode, the risk of the benchmark in the dependent mode, and the bound of the tail or of the range for a tail. The model of the bound of an even moment takes its units from it.
    """
    level
    """
    `exact`: Whether the conversion has to hold at every level. Otherwise it has to hold at `level` alone.
    """
    exact
    """
    $(field_dict[:factor_fr])
    """
    factor
    """
    `bound`: The conversion from the units of the risk to the units of the expression, an [`AbstractFrontierBoundEstimator`](@ref).
    """
    bound
    """
    `ub`: The own bound of the measure, in the units of the risk, or `nothing`. A tail of a range can hold one, and the request takes its slot. [`set_risk_upper_bound!`](@ref) states it beside the request.
    """
    ub
    function TrackedRiskBound(prefix::Symbol, rke::Bool, level::Number, exact::Bool,
                              factor::Number = 1,
                              bound::AbstractFrontierBoundEstimator = LinearBound(),
                              ub::Option{<:Union{Num_VecNum, Frontier}} = nothing)
        return new{typeof(prefix), typeof(rke), typeof(level), typeof(exact),
                   typeof(factor), typeof(bound), typeof(ub)}(prefix, rke, level, exact,
                                                              factor, bound, ub)
    end
end
function TrackedRiskBound(ub::TrackedRiskBound, factor::Number,
                          bound::AbstractFrontierBoundEstimator)
    return TrackedRiskBound(ub.prefix, ub.rke, ub.level, ub.exact, factor, bound, ub.ub)
end
"""
    const RkRtBounds = Union{Num_VecNum, Frontier, TrackedRiskBound}

Union type for risk-measure upper bound specifications.

A caller gives a number, a vector of numbers, or a [`Frontier`](@ref) sweep. A tracking builder gives a [`TrackedRiskBound`](@ref) to the measure that it tracks, and a range builder gives one to each tail. [`RiskMeasureSettings`](@ref) holds the bound in its `ub` field.

# Related

  - [`Frontier`](@ref)
  - [`TrackedRiskBound`](@ref)
  - [`Num_VecNum`](@ref)
  - [`RiskMeasureSettings`](@ref)
"""
const RkRtBounds = Union{Num_VecNum, Frontier, TrackedRiskBound}
"""
    const Front_NumVec = Union{VecNum, Frontier}

Union type for frontier or numeric-vector specifications used internally for risk bounds.

# Related

  - [`Frontier`](@ref)
  - [`VecNum`](@ref)
  - [`RkRtBounds`](@ref)
"""
const Front_NumVec = Union{VecNum, Frontier}
"""
$(DocStringExtensions.TYPEDEF)

Weights a risk measure inside an aggregate, and bounds its risk expression from above.

This is the settings type of every measure the optimiser minimises. `ub` is the maximum level of risk the solution may reach. Page 82 of [markowitz1952](@cite) states this bound for the variance, as the maximum expected return for a given variance or less. Equation 8.10 of [cajas2025](@cite) states it for a general convex risk measure as ``\\bar{\\phi}``, and a sweep of it builds an efficient frontier, which is what a [`Frontier`](@ref) in that slot does. `scale` weights the measure against its siblings when several are given, and `rke` decides whether it reaches the aggregate at all.

# JuMP formulation

## Repeated measures

A vector of risk measures can hold two or more instances of one measure. Each instance applies its own `ub`, `scale` and `rke`.

  - Each `ub` adds a bound of its own. When two instances bound the same quantity, the smaller bound holds.
  - Each instance with `rke = true`, which is the default, adds one entry to the risk vector, times its `scale`. The scalariser of the optimiser reads all the entries.
  - Under the [`SumScalariser`](@ref), the risk of `[MaximumDrawdown(), MaximumDrawdown()]` is thus two times the drawdown.
  - Under the [`MaximumScalariser`](@ref), the risk of that vector is one time the drawdown, because the two entries are equal.
  - Under the [`LogSumExpScalariser`](@ref), the risk of that vector is the drawdown plus ``\\ln(2) / \\gamma``.

One instance holds both the bound and the risk term, so a second one is seldom necessary.

```julia
MaximumDrawdown(; settings = RiskMeasureSettings(; ub = 0.1))
```

The key of a bound in the model holds the position of the measure in the vector, which counts from 1. A single measure has the position 1. For example, `model[:mdd_risk_1_ub]` is the bound of a [`MaximumDrawdown`](@ref) at the position 1.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RiskMeasureSettings(;
        scale::Number = 1.0,
        ub::Option{<:RkRtBounds} = nothing,
        rke::Bool = true,
    ) -> RiskMeasureSettings

Creates a `RiskMeasureSettings` instance with the specified scale, upper bound, and risk evaluation flag.

## Validation

  - `isfinite(scale)`.
  - `ub` is validated with [`assert_nonempty_nonneg_finite_val`](@ref).

# Examples

```jldoctest
julia> RiskMeasureSettings()
RiskMeasureSettings
  scale ┼ Float64: 1.0
     ub ┼ nothing
    rke ┴ Bool: true
```

# Related

  - [`AbstractJuMPRiskMeasureSettings`](@ref)
  - [`AbstractRiskMeasure`](@ref)
  - [`Frontier`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`MaximisationRiskMeasureSettings`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)

# References

  - $(ref_dict[:markowitz1952]) Page 82.
  - $(ref_dict[:cajas2025]) Section 8.2.2, Equation 8.10.
"""
@concrete struct RiskMeasureSettings <: AbstractJuMPRiskMeasureSettings
    """
    $(field_dict[:scale_rm])
    """
    scale
    """
    $(field_dict[:ub_rms])
    """
    ub
    """
    $(field_dict[:rke])
    """
    rke
    function RiskMeasureSettings(scale::Number, ub::Option{<:RkRtBounds},
                                 rke::Bool)::RiskMeasureSettings
        assert_nonempty_nonneg_finite_val(ub, :ub)
        @argcheck(isfinite(scale), IsNonFiniteError("scale must be finite, got $scale"))
        return new{typeof(scale), typeof(ub), typeof(rke)}(scale, ub, rke)
    end
end
function RiskMeasureSettings(; scale::Number = 1.0, ub::Option{<:RkRtBounds} = nothing,
                             rke::Bool = true)::RiskMeasureSettings
    return RiskMeasureSettings(scale, ub, rke)
end
"""
$(DocStringExtensions.TYPEDEF)

Weights a hierarchical risk measure inside an aggregate, and carries no bound.

A clustering optimiser computes each cluster's risk as a number rather than building one model over the whole universe, so there is no risk expression for a bound to constrain and no `ub` field to hold one. `scale` is the only setting an [`AbstractHierarchicalRiskMeasure`](@ref) has, and it means what it means everywhere else: the measure's weight against its siblings when several are given.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HierarchicalRiskMeasureSettings(;
        scale::Number = 1.0
    ) -> HierarchicalRiskMeasureSettings

Creates a `HierarchicalRiskMeasureSettings` instance with the specified scaling factor.

## Validation

  - `scale` must be finite.

# Examples

```jldoctest
julia> HierarchicalRiskMeasureSettings()
HierarchicalRiskMeasureSettings
  scale ┴ Float64: 1.0
```

# Related

  - [`AbstractRiskMeasureSettings`](@ref)
  - [`AbstractHierarchicalRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
"""
@concrete struct HierarchicalRiskMeasureSettings <: AbstractRiskMeasureSettings
    """
    $(field_dict[:scale_rm])
    """
    scale
    function HierarchicalRiskMeasureSettings(scale::Number)::HierarchicalRiskMeasureSettings
        @argcheck(isfinite(scale), IsNonFiniteError("scale must be finite, got $scale"))
        return new{typeof(scale)}(scale)
    end
end
function HierarchicalRiskMeasureSettings(;
                                         scale::Number = 1.0)::HierarchicalRiskMeasureSettings
    return HierarchicalRiskMeasureSettings(scale)
end
"""
    port_opt_view(rs, i, X)

Get a view or subset of a risk measure for asset cluster index `i`.

Returns the risk measure sliced for the given cluster or asset index. Used internally in hierarchical optimisation to apply risk measures to each cluster.

A vector of risk measures ([`VecBaseRM`](@ref)) is handled by the generic vector methods of [`factory`](@ref) and [`port_opt_view`](@ref), which rebuild and view each measure in turn.

# Arguments

  - `rs`: Risk measure.
  - `i`: Cluster or asset index.
  - `X`: Data matrix (used for dimension-aware slicing).

# Returns

  - Sliced risk measure or the original if no slicing is needed.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`VecBaseRM`](@ref)
"""
function port_opt_view(rs::AbstractBaseRiskMeasure, ::Any, ::Any,
                       args...)::AbstractBaseRiskMeasure
    return rs
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for scalarisation strategies used to combine multiple risk measures into a single scalar value for optimisation.

Subtype `AbstractScalariser` to implement different methods for aggregating risk measures. These strategies are used in portfolio optimisation routines that require a single risk value from multiple risk measures.

Section 4.7.4 of [boydvandenberghe2004](@cite) states the weighted sum as a scalarisation of a vector objective. No copy of the work that first states it was found. The family ports the `cvxpy.transforms.scalarize` module of [diamondboyd2016](@cite), which adds the maximum and the log-sum-exp.

## Two consumers, and only one of them is restricted

A scalariser is read at two levels, and they are not equally permissive.

  - **The model level.** A `JuMP` optimiser builds the aggregation into the model as an expression, so the strategy must have a convex form. [`AbstractNonHierarchicalScalariser`](@ref) and [`AbstractHierarchicalScalariser`](@ref) separate the strategies on this property. The two subtypes name the **consumers** that can build a strategy, not a property of the number it gives. `JuMPOptimiser.sca` is bounded to `AbstractNonHierarchicalScalariser`, so it refuses the hierarchical half. The clustering optimisers compute the risk of each cluster separately and accept either half.
  - **The value level.** [`expected_risk`](@ref) and the readers around it evaluate the measures first and combine the **numbers** they give. Nothing convex is built, so no strategy is refused for its form. Every `sca` keyword and every `sca` result field at this level is bounded to [`AbstractScalariser`](@ref), and **all four scalarisers are admitted**, [`MinimumScalariser`](@ref) included.

So an `AbstractHierarchicalScalariser` on a value-level call is correct. The word "hierarchical" in the name of the subtype says which estimators accept the strategy, not where its number has a meaning.

## The weights are the measures' own `scale`

Every strategy below is a **weighted** aggregation, and it reads its weights from one place, the `scale` field of the settings of each measure. Both levels apply the weight before the strategy runs. The model applies it in [`set_risk_expression!`](@ref), which pushes `scale * r_expr`. The value level applies it in [`expected_risk`](@ref), which multiplies each element by `r.settings.scale`. So no strategy below carries a weight vector of its own.

## The model reports an upper bound unless the objective pulls it down

[`SumScalariser`](@ref) builds an expression, so it adds no gap of its own. `model[:risk]` is the sum of the entries of `risk_vec` whatever the objective is. The other two build a **variable** that the aggregation bounds from below, and a minimising objective pulls the variable down onto the aggregation. Under [`MaximumReturn`](@ref) nothing pulls, so `model[:risk]` reports an upper bound of the aggregation. Read the exact figure back with [`expected_risk`](@ref).

An entry of `risk_vec` is exact only when the model of its own measure is exact. Most measures enter through an epigraph variable, and [`Variance`](@ref) under its default [`SquaredSOCRiskExpression`](@ref) is one of them. Under [`MaximumReturn`](@ref) that variable also stands above the value of its measure. So [`SumScalariser`](@ref) reports an upper bound there too, unless every measure has an exact expression, as [`Variance`](@ref) under [`QuadraticRiskExpression`](@ref) has.

The bound that the model **enforces** does not change. An `ub` on the aggregate constrains the variable, and the variable stands above the aggregation, so the aggregation satisfies the bound too. Only the reported figure stands above the aggregation, and [`expected_risk`](@ref) gives the exact figure.

# Interfaces

To implement a new scalarisation strategy, subtype [`AbstractNonHierarchicalScalariser`](@ref) when the aggregation has a convex `JuMP` form and [`AbstractHierarchicalScalariser`](@ref) when it does not, then implement:

## Required method name

  - `scalarise(f, sca::MyScalariser, itr; by = nothing)`: Combine the per-measure values `f` returns into one.

### Arguments

  - `f`: Per-element evaluation closure.
  - `sca`: The strategy instance.
  - `itr`: Iterable of risk measures.
  - `by`: Optional selection key, for a strategy that picks one element rather than combining all of them.

### Returns

  - The combined value, with the same shape as the values `f` returns.

## Required for an `AbstractNonHierarchicalScalariser`

  - `scalarise_risk_expression!(model::JuMP.Model, sca::MyScalariser)`: Collapse the model's `risk_vec` array into the single `risk` expression. An [`AbstractHierarchicalScalariser`](@ref) declares no such method, which is what the split means.

# Related

  - [`AbstractNonHierarchicalScalariser`](@ref)
  - [`AbstractHierarchicalScalariser`](@ref)
  - [`scalarise`](@ref)
  - [`scalarise_risk_expression!`](@ref)

# References

  - $(ref_dict[:boydvandenberghe2004]) Section 4.7.4, page 178. $(ref_dict[:no_original_source])
  - $(ref_dict[:diamondboyd2016]) Module `cvxpy.transforms.scalarize`.
"""
abstract type AbstractScalariser <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for scalarisation strategies that combine multiple risk measures into a single scalar value, and that **every** optimisation estimator can build.

Subtype `AbstractNonHierarchicalScalariser` when the aggregation has a convex `JuMP` form, so a `JuMP` optimiser can build it into the model as well as a clustering optimiser can compute it per cluster. `JuMPOptimiser.sca` is bounded here.

The split names a **consumer**, not a property of the number. It does not restrict the value-level readers, which admit all four scalarisers, as [`AbstractScalariser`](@ref) states.

# Related

  - [`SumScalariser`](@ref)
  - [`MaximumScalariser`](@ref)
  - [`LogSumExpScalariser`](@ref)
  - [`AbstractScalariser`](@ref)
  - [`AbstractHierarchicalScalariser`](@ref)
"""
abstract type AbstractNonHierarchicalScalariser <: AbstractScalariser end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for scalarisation strategies that combine multiple risk measures into a single scalar value, and that **only the clustering optimisation estimators** can build.

Subtype `AbstractHierarchicalScalariser` when the aggregation has no convex `JuMP` form. `JuMPOptimiser.sca` is bounded [`AbstractNonHierarchicalScalariser`](@ref) and refuses this half; the clustering optimisers compute each cluster's risk separately and accept it.

The split names a **consumer**, not a property of the number. The value level evaluates the measures first and the strategy combines plain numbers, so nothing is built and all four scalarisers are admitted, as [`AbstractScalariser`](@ref) states.

# Related

  - [`MinimumScalariser`](@ref)
  - [`AbstractScalariser`](@ref)
  - [`AbstractNonHierarchicalScalariser`](@ref)
"""
abstract type AbstractHierarchicalScalariser <: AbstractScalariser end
"""
$(DocStringExtensions.TYPEDEF)

Adds the scaled risk measures together.

Every `sca` field and keyword defaults to `nothing`, and `nothing` gives this sum. It is the only strategy whose model form is an expression rather than a variable with constraints: [`scalarise_risk_expression!`](@ref) sums `risk_vec` into one affine or quadratic expression, so it is also the only one that takes a quadratic risk expression without a reformulation.

# Mathematical definition

```math
\\begin{align}
\\phi &= \\sum_{i=1}^{N} w_i \\cdot r_i \\,.
\\end{align}
```

Where:

  - ``N``: Number of risk measures.
  - ``i``: Subscript denoting the `i`-th risk measure.
  - ``r_i``: `i`-th risk measure value.
  - ``w_i``: Weight of the `i`-th risk measure.

# Related

  - [`AbstractScalariser`](@ref)
  - [`MaximumScalariser`](@ref)
  - [`MinimumScalariser`](@ref)
  - [`LogSumExpScalariser`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`scalarise_risk_expression!`](@ref)

# References

  - $(ref_dict[:boydvandenberghe2004]) Section 4.7.4, page 178, Equation 4.60. $(ref_dict[:no_original_source])
  - $(ref_dict[:diamondboyd2016]) `cvxpy.transforms.scalarize.weighted_sum`.
"""
struct SumScalariser <: AbstractNonHierarchicalScalariser end
"""
$(DocStringExtensions.TYPEDEF)

Reports the largest of the scaled risk measures, so the aggregate is the worst of them.

The model form is a free variable held above every entry of `risk_vec`, and the objective pushes it down onto the largest entry. Under a minimum-risk objective the model agrees with [`expected_risk`](@ref). Under a maximum-return objective it reports an upper bound, as [`AbstractScalariser`](@ref) states for every strategy. A clustering optimisation computes the risk of each cluster separately, so a different measure can be the largest in each cluster.

# Mathematical definition

```math
\\begin{align}
\\phi &= \\underset{i \\in (1,\\,N)}{\\max} \\left(w_i \\cdot r_i \\right)\\,.
\\end{align}
```

Where:

  - ``N``: Number of risk measures.
  - ``i``: Subscript denoting the `i`-th risk measure.
  - ``r_i``: `i`-th risk measure value.
  - ``w_i``: Weight of the `i`-th risk measure.

# JuMP formulation

## Relaxation

$(val_dict[:relax])

  - The bounded quantity is `risk`, the free variable [`scalarise_risk_expression!`](@ref) creates for this strategy. The row `risk_ms` holds it at or **above** every entry of `risk_vec`, so `model[:risk]` stands above the maximum rather than on it.
  - The bound is tight while the objective pulls `risk` down, which a minimum-risk objective does. Under [`MaximumReturn`](@ref) nothing pulls, and `model[:risk]` is then an upper bound.
  - An `ub` on the aggregate is unaffected. It constrains `risk`, and the aggregation stands below `risk`, so the aggregation meets the bound too. Read the exact figure back with [`expected_risk`](@ref).

# Related

  - [`AbstractScalariser`](@ref)
  - [`SumScalariser`](@ref)
  - [`MinimumScalariser`](@ref)
  - [`LogSumExpScalariser`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`scalarise_risk_expression!`](@ref)

# References

  - $(ref_dict[:diamondboyd2016]) `cvxpy.transforms.scalarize.max`. $(ref_dict[:no_original_source])
"""
struct MaximumScalariser <: AbstractNonHierarchicalScalariser end
"""
$(DocStringExtensions.TYPEDEF)

Reports the smallest of the scaled risk measures, so the aggregate is the mildest of them.

This library adds it. The source family has a weighted sum, a maximum and a log-sum-exp, and no minimum. A clustering optimisation computes the risk of each cluster separately, so a different measure can be the smallest in each cluster.

It is the one [`AbstractHierarchicalScalariser`](@ref), because the minimisation of a minimum is not convex and a `JuMP` optimiser cannot build it. That restriction applies to the **model** only. At the value level the measures are already numbers, so every `sca` keyword and every `sca` result field there admits `MinimumScalariser`, as it admits the other three.

# Mathematical definition

```math
\\begin{align}
\\phi &= \\underset{i \\in (1,\\,N)}{\\min} \\left( w_i \\cdot r_i \\right)\\,.
\\end{align}
```

Where:

  - ``N``: Number of risk measures.
  - ``i``: Subscript denoting the `i`-th risk measure.
  - ``r_i``: `i`-th risk measure value.
  - ``w_i``: Weight of the `i`-th risk measure.

# Related

  - [`AbstractScalariser`](@ref)
  - [`SumScalariser`](@ref)
  - [`MaximumScalariser`](@ref)
  - [`LogSumExpScalariser`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
"""
struct MinimumScalariser <: AbstractHierarchicalScalariser end
"""
$(DocStringExtensions.TYPEDEF)

Smooths the maximum of the scaled risk measures, so every measure keeps a share of the aggregate.

# Mathematical definition

```math
\\begin{align}
\\phi &= \\frac{1}{\\gamma} \\log \\left( \\sum_{i=1}^{N} \\exp \\left[ \\gamma \\cdot w_i \\cdot r_i \\right] \\right)\\,.
\\end{align}
```

Where:

  - ``N``: Number of risk measures.
  - ``i``: Subscript denoting the `i`-th risk measure.
  - ``r_i``: `i`-th risk measure value.
  - ``w_i``: Weight of the `i`-th risk measure.
  - ``\\gamma``: Positive parameter setting how close the aggregate runs to the maximum.

## What `gamma` does

The aggregate is never below the maximum and never more than ``\\log N / \\gamma`` above it:

```math
\\begin{align}
\\underset{i \\in (1,\\,N)}{\\max} \\left(w_i \\cdot r_i\\right) \\leq \\phi &\\leq \\underset{i \\in (1,\\,N)}{\\max} \\left(w_i \\cdot r_i\\right) + \\frac{\\log N}{\\gamma}\\,.
\\end{align}
```

Section 3.1.5 of [boydvandenberghe2004](@cite) states the bound for ``\\gamma = 1``. No earlier source of it was found. So a large ``\\gamma`` gives the maximum. Under a minimum-risk objective the model agrees with [`expected_risk`](@ref), which states the smoothed maximum. Under a maximum-return objective it reports an upper bound, as [`AbstractScalariser`](@ref) states for every strategy.

!!! warning

    A small ``\\gamma`` does **not** give the weighted sum. The bound above shows why. The aggregate never falls below the maximum, and ``\\log N / \\gamma`` diverges. When that divergent term is subtracted, what is left tends to the weighted **mean**. An additive constant does not move a minimiser, so the *portfolio* that a small ``\\gamma`` selects tends to the portfolio of the weighted sum, but the *number* that it reports does not. The model fails first: a ``\\gamma`` small enough to make the divergent term negligible can already fail to solve.

!!! warning

    The model form is an exponential cone, which cannot hold a quadratic risk expression. Both [`Variance`](@ref) formulations produce one, so a `Variance` under this scalariser fails to solve. The optimisation warns and returns an [`OptimisationFailure`](@ref) with `NaN` weights, and its `res` holds `MOI.UnsupportedConstraint{MOI.ScalarQuadraticFunction{Float64}, MOI.GreaterThan{Float64}}` for each solver. Use [`StandardDeviation`](@ref) instead, or [`SumScalariser`](@ref), which sums a quadratic expression directly. Nothing refuses the combination up front.

A clustering optimisation computes the risk of each cluster separately, and the value level builds no cone. It evaluates the measures first and reduces the numbers. A large ``\\gamma`` is safe there, because `LogExpFunctions.logsumexp` subtracts the maximum before it exponentiates.

# JuMP formulation

## Relaxation

$(val_dict[:relax])

  - The bounded quantity is `risk`, the free variable [`scalarise_risk_expression!`](@ref) creates for this strategy. The rows `u_risk_lse` and `risk_lse` state the exponential-cone form of the log-sum-exp, which holds `model[:risk]` at or **above** the smoothed maximum.
  - The bound is tight while the objective pulls `risk` down, which a minimum-risk objective does. Under [`MaximumReturn`](@ref) nothing pulls, and `model[:risk]` is then an upper bound.
  - A tight bound holds the smoothed maximum, not the maximum. The gap to the maximum is at most ``\\log N / \\gamma``, and it is equal to that value when all ``N`` scaled measures are equal. The gap closes as ``\\gamma`` grows, and as one measure exceeds the others by more than a few multiples of ``1 / \\gamma``.
  - An `ub` on the aggregate is unaffected, on the terms [`MaximumScalariser`](@ref) states. Read the exact figure back with [`expected_risk`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LogSumExpScalariser(;
        gamma::Number = 1.0,
    ) -> LogSumExpScalariser

Keywords correspond to the struct's fields.

## Validation

  - `gamma > 0`.

# Examples

```jldoctest
julia> LogSumExpScalariser()
LogSumExpScalariser
  gamma ┴ Float64: 1.0
```

# Related

  - [`AbstractScalariser`](@ref)
  - [`SumScalariser`](@ref)
  - [`MaximumScalariser`](@ref)
  - [`MinimumScalariser`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`scalarise_risk_expression!`](@ref)

# References

  - $(ref_dict[:boydvandenberghe2004]) Section 3.1.5, page 72. $(ref_dict[:no_original_source])
  - $(ref_dict[:diamondboyd2016]) `cvxpy.transforms.scalarize.log_sum_exp`. $(ref_dict[:no_original_source])
"""
@concrete struct LogSumExpScalariser <: AbstractNonHierarchicalScalariser
    """
    $(field_dict[:gamma])
    """
    gamma
    function LogSumExpScalariser(gamma::Number)
        @argcheck(gamma > zero(gamma), DomainError(gamma, "gamma must be positive"))
        return new{typeof(gamma)}(gamma)
    end
end
function LogSumExpScalariser(; gamma::Number = 1.0)
    return LogSumExpScalariser(gamma)
end
"""
    scalarise_combine(op, a, b)

Combine two scalarised risk values slot-wise.

Numbers combine directly via `op`, arrays elementwise, and tuples recursively per slot. Used by [`scalarise`](@ref) to accumulate values that may be scalars, vectors, or tuples mixing both.

# Related

  - [`scalarise`](@ref)
  - [`scalarise_map`](@ref)
"""
scalarise_combine(op, a::Number, b::Number) = op(a, b)
scalarise_combine(op, a::AbstractArray, b::AbstractArray) = op.(a, b)
function scalarise_combine(op, a::Tuple, b::Tuple)
    return map((x, y) -> scalarise_combine(op, x, y), a, b)
end
"""
    scalarise_map(op, x)

Apply `op` slot-wise to a scalarised risk value.

Numbers are transformed directly, arrays elementwise, and tuples recursively per slot.

# Related

  - [`scalarise`](@ref)
  - [`scalarise_combine`](@ref)
"""
scalarise_map(op, x::Number) = op(x)
scalarise_map(op, x::AbstractArray) = op.(x)
scalarise_map(op, x::Tuple) = map(y -> scalarise_map(op, y), x)
"""
    scalarise_logsumexp(vs)

Slot-wise log-sum-exp across a vector of scalarised risk values.

For a vector of numbers this is `LogExpFunctions.logsumexp`; for a vector of same-shaped arrays it is applied elementwise across the vector; for a vector of same-shaped tuples it recurses per slot.

# Related

  - [`scalarise`](@ref)
  - [`LogSumExpScalariser`](@ref)
"""
scalarise_logsumexp(vs::AbstractVector{<:Number}) = LogExpFunctions.logsumexp(vs)
function scalarise_logsumexp(vs::AbstractVector{<:AbstractArray})
    return map(i -> LogExpFunctions.logsumexp([v[i] for v in vs]), eachindex(first(vs)))
end
function scalarise_logsumexp(vs::AbstractVector{<:Tuple})
    return ntuple(k -> scalarise_logsumexp([v[k] for v in vs]), Val(length(first(vs))))
end
"""
    scalarise(f, sca::Option{<:AbstractScalariser}, itr; by = nothing)

Reduce per-risk-measure values into a single scalarised value.

Applies `f` to every element of `itr`, a vector of risk measures or the `pairs` of one, and combines the results by the rule of the scalariser. `f` must return a `Number`, an `AbstractArray`, or a `Tuple` of these, and must return freshly allocated values (no views into buffers reused across iterations), since results may be retained across iterations.

The combining rules are:

  - [`SumScalariser`](@ref) and `nothing`: slot-wise sum of all values. `f` is expected to include the measure's `settings.scale` weight in its result. `nothing` is the default of every `sca` field and keyword, and it gives the sum.

  - [`MaximumScalariser`](@ref)/[`MinimumScalariser`](@ref):

      + `by === nothing`: slot-wise (elementwise) maximum/minimum across values.
      + `by` given: returns the one `f` result whose `by(result)` is the largest or the smallest. A tie keeps the earliest result.

  - [`LogSumExpScalariser`](@ref): slot-wise `logsumexp` of `gamma`-scaled values, divided by `gamma`.

# Algorithm

 1. Start the accumulator `acc` at `nothing`, and the winning key `k` at `nothing` beside it. [`LogSumExpScalariser`](@ref) starts neither, and takes steps 5 and 6 instead.
 2. Apply `f` to each element of `itr` in turn, giving `v`.
 3. Fold `v` into `acc` through the branch that `sca` selects. [`SumScalariser`](@ref) takes `scalarise_combine(+, acc, v)`. [`MaximumScalariser`](@ref) and [`MinimumScalariser`](@ref) take `scalarise_combine(max, acc, v)` and `scalarise_combine(min, acc, v)` while `by` is `nothing`.
 4. Given a `by`, read the key `ki = by(v)` in place of step 3, and take `v` and `ki` as the new `acc` and `k` when `ki` beats the `k` already held. A tie keeps the earlier element.
 5. Under [`LogSumExpScalariser`](@ref), apply `f` to every element of `itr`, scale each result by `sca.gamma` with [`scalarise_map`](@ref), and collect them into `vs`.
 6. Reduce `vs` slot-wise with [`scalarise_logsumexp`](@ref), and divide the reduction by `sca.gamma` with [`scalarise_map`](@ref).
 7. Return `acc`, or the value step 6 built.

# Arguments

  - `f`: Per-element evaluation closure, applied to each element of `itr`.
  - `sca`: Scalarisation strategy. `nothing` gives the rule of [`SumScalariser`](@ref).
  - `itr`: Iterable of risk measures (or `pairs` of them, when `f` needs the index).
  - `by`: Optional selection key for `MaximumScalariser`/`MinimumScalariser`; ignored by the other scalarisers.

# Returns

  - The scalarised value, with the same shape as the values returned by `f`.

# Related

  - [`AbstractScalariser`](@ref)
  - [`scalarise_combine`](@ref)
  - [`scalarise_map`](@ref)
  - [`scalarise_logsumexp`](@ref)
"""
function scalarise(f, ::Option{<:SumScalariser}, itr; by = nothing)
    acc = nothing
    for el in itr
        v = f(el)
        acc = acc === nothing ? v : scalarise_combine(+, acc, v)
    end
    return acc
end
function scalarise(f, ::MaximumScalariser, itr; by = nothing)
    acc, k = nothing, nothing
    for el in itr
        v = f(el)
        if by === nothing
            acc = acc === nothing ? v : scalarise_combine(max, acc, v)
        else
            ki = by(v)
            if k === nothing || ki > k
                acc, k = v, ki
            end
        end
    end
    return acc
end
function scalarise(f, ::MinimumScalariser, itr; by = nothing)
    acc, k = nothing, nothing
    for el in itr
        v = f(el)
        if by === nothing
            acc = acc === nothing ? v : scalarise_combine(min, acc, v)
        else
            ki = by(v)
            if k === nothing || ki < k
                acc, k = v, ki
            end
        end
    end
    return acc
end
function scalarise(f, sca::LogSumExpScalariser, itr; by = nothing)
    vs = [scalarise_map(x -> sca.gamma * x, f(el)) for el in itr]
    return scalarise_map(x -> x / sca.gamma, scalarise_logsumexp(vs))
end
"""
    const Sca_VecToScaM = Union{AbstractScalariser, AbstractVectorToScalarMeasure, Function}

Union of the reductions that a score of a vector of risk measures accepts: an [`AbstractScalariser`](@ref), an [`AbstractVectorToScalarMeasure`](@ref) or a plain function from a vector to a number.

A score reduces numbers that are already computed, so it needs no convex form and no derivative. So it admits the two families and a function, as [`Num_VecToScaM`](@ref) admits a reduction or a function. The readers of a risk, such as [`expected_risk`](@ref), keep the bound [`AbstractScalariser`](@ref). Each slot takes `Option` of its bound, and `nothing` gives the rule of [`SumScalariser`](@ref).

# Related

  - [`AbstractScalariser`](@ref)
  - [`AbstractVectorToScalarMeasure`](@ref)
  - [`Num_VecToScaM`](@ref)
  - [`oriented_score`](@ref)
"""
const Sca_VecToScaM = Union{AbstractScalariser, AbstractVectorToScalarMeasure, Function}
"""
    nothing_scalar_array_selector(risk_variable::Nothing, prior_variable::Nothing)
    nothing_scalar_array_selector(risk_variable::Num_ArrNum_VectorScalar_DynWeights, ::Any)
    nothing_scalar_array_selector(risk_variable::Nothing, prior_variable::Num_ArrNum_VectorScalar_DynWeights)

Select the value that a risk measure states, or fall back to the value of a prior result when the measure states none.

# Arguments

  - `risk_variable`: The risk-side input.
  - `prior_variable`: The prior-side input.

# Returns

  - If both inputs are `nothing` returns `nothing`.
  - If `risk_variable` is not `nothing`, returns `risk_variable`.
  - If `risk_variable` is `nothing` and `prior_variable` is not `nothing`, returns `prior_variable`.

# Related

  - [`sel`](@ref)
  - [`risk_measure_nothing_scalar_array_view`](@ref)
"""
function nothing_scalar_array_selector(::Nothing, ::Nothing)
    return nothing
end
function nothing_scalar_array_selector(risk_variable::Num_ArrNum_VectorScalar_DynWeights,
                                       ::Any)
    return risk_variable
end
function nothing_scalar_array_selector(::Nothing,
                                       prior_variable::Num_ArrNum_VectorScalar_DynWeights)
    return prior_variable
end
"""
    risk_measure_nothing_scalar_array_view(risk_variable, prior_variable, i)

Get a view of a risk measure's risk or prior variable for index `i`.

Internal helper for slicing scalar, array, or `nothing` risk/prior variables by index. Dispatches on the types of `risk_variable` and `prior_variable`.

# Arguments

  - `risk_variable`: Risk variable (scalar, array, or `nothing`).
  - `prior_variable`: Prior variable (array or `nothing`).
  - `i`: Index or range to slice.

# Validation

  - Throws an `ArgumentError` when `risk_variable` and `prior_variable` are both `nothing`. There is then nothing to slice, and the caller named no source.

# Returns

  - Sliced or unchanged value.

# Related

  - [`port_opt_view`](@ref)
"""
function risk_measure_nothing_scalar_array_view(::Nothing, ::Nothing, i)
    return throw(ArgumentError("Both risk_variable and prior_variable are `nothing`."))
end
function risk_measure_nothing_scalar_array_view(risk_variable::Num_ArrNum, ::Any, i)
    return nothing_scalar_array_view(risk_variable, i)
end
function risk_measure_nothing_scalar_array_view(::Nothing, prior_variable::ArrNum, i)
    return nothing_scalar_array_view(prior_variable, i)
end
"""
    const DeferredQuantity = Union{...}

The dynamic half of a **Deferred Quantity**: an Estimator standing in a risk-measure slot where a prior-derived value goes. `isa(x, DeferredQuantity)` answers the question "is this slot deferred?". The union holds the four moment-estimator families, each of which computes one of the four deferrable quantities, and [`AbstractPriorEstimator`](@ref), which computes all four at once.

The union exists because no supertype already answers the question: [`AbstractCovarianceEstimator`](@ref) is a `StatsBase.CovarianceEstimator` and not an [`AbstractEstimator`](@ref).

# Related

  - [`MuSlot`](@ref)
  - [`SigmaSlot`](@ref)
  - [`KtSlot`](@ref)
  - [`SkSlot`](@ref)
  - [`resolve_slot`](@ref)
"""
const DeferredQuantity = Union{AbstractExpectedReturnsEstimator,
                               StatsBase.CovarianceEstimator, AbstractCoskewnessEstimator,
                               AbstractCokurtosisEstimator, AbstractPriorEstimator}
"""
    const MuSlot = Union{Num_VecNum_VectorScalar, AbstractExpectedReturnsEstimator, AbstractPriorEstimator}

Field bound for an expected-returns slot: the value itself, or the Estimator that computes it. See [`DeferredQuantity`](@ref).

# Related

  - [`DeferredQuantity`](@ref)
  - [`resolve_slot`](@ref)
"""
const MuSlot = Union{Num_VecNum_VectorScalar, AbstractExpectedReturnsEstimator,
                     AbstractPriorEstimator}
"""
    const SigmaSlot = Union{MatNum, StatsBase.CovarianceEstimator, AbstractPriorEstimator}

Field bound for a covariance slot: the matrix itself, or the Estimator that computes it. See [`DeferredQuantity`](@ref).

# Related

  - [`DeferredQuantity`](@ref)
  - [`resolve_slot`](@ref)
"""
const SigmaSlot = Union{MatNum, StatsBase.CovarianceEstimator, AbstractPriorEstimator}
"""
    const KtSlot = Union{MatNum, AbstractCokurtosisEstimator, AbstractPriorEstimator}

Field bound for a cokurtosis slot: the matrix itself, or the Estimator that computes it. See [`DeferredQuantity`](@ref).

# Related

  - [`DeferredQuantity`](@ref)
  - [`resolve_slot`](@ref)
"""
const KtSlot = Union{MatNum, AbstractCokurtosisEstimator, AbstractPriorEstimator}
"""
    const SkSlot = Union{MatNum, AbstractCoskewnessEstimator, AbstractPriorEstimator}

Field bound for a coskewness slot: the matrix itself, or the Estimator that computes it. See [`DeferredQuantity`](@ref).

# Related

  - [`DeferredQuantity`](@ref)
  - [`resolve_slot`](@ref)
"""
const SkSlot = Union{MatNum, AbstractCoskewnessEstimator, AbstractPriorEstimator}
"""
    deferred_factors(pr::AbstractPriorResult)

Return the factor returns matrix carried by prior result `pr`, or `nothing` when `pr` has no factor block. This is the only channel through which factors reach a risk-measure slot: no moment estimator takes an `F`, so a slot that must see factors has to hold an [`AbstractPriorEstimator`](@ref).

# Related

  - [`fit_deferred_quantity`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function deferred_factors(pr::AbstractPriorResult)
    return isnothing(pr.f_pr) ? nothing : pr.f_pr.X
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the fit of an [`AbstractCoskewnessEstimator`](@ref) in a **Deferred Quantity**: the coskewness matrix, its negative spectral part and the processor that built that part.

`sk` and `V` come out of one call of [`coskewness`](@ref), and `V` never travels without `sk`. [`fit_deferred_quantity`](@ref) returns it, and [`deferred_quantity`](@ref) and [`deferred_derived_quantity`](@ref) read its fields by the name of the slot.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`fit_deferred_quantity`](@ref)
  - [`deferred_quantity`](@ref)
  - [`deferred_derived_quantity`](@ref)
  - [`coskewness_processor`](@ref)
  - [`NegativeSkewness`](@ref)
"""
@concrete struct CoskewnessFit <: AbstractResult
    """
    The coskewness matrix of the fit.
    """
    sk
    """
    The negative spectral coskewness that the same call gave.
    """
    V
    """
    The matrix-processing estimator that built `V`, from [`coskewness_processor`](@ref), or `nothing`.
    """
    skmp
end
"""
    fit_deferred_quantity(dq::DeferredQuantity, pr::AbstractPriorResult)

Run a **Deferred Quantity** against the optimisation's own prior result and return what it produces: a moment estimator gives its quantity, an [`AbstractPriorEstimator`](@ref) gives a whole [`AbstractPriorResult`](@ref).

The estimator sees `pr.original_X`, the returns that the **caller** supplied, sliced by any [`port_opt_view`](@ref) that the measure crossed. `pr.w` is threaded through [`factory`](@ref), so a weighted prior **replaces** the estimator's own observation weights and an unweighted prior leaves them alone.

`pr.original_X` rather than `pr.X`, because the two differ on a factor route. [`FactorPrior`](@ref), [`FactorBlackLittermanPrior`](@ref) and [`AugmentedBlackLittermanPrior`](@ref) all overwrite `X` with the reconstruction `F * transpose(M) .+ transpose(b)`, which spans only the factors: it has rank `size(F, 2)`, and it carries no residual. Fitting a covariance estimator on it returns a **singular** matrix whenever there are more assets than factors, and a prior estimator in a slot could not regress it against those same factors. Off a factor route `original_X === X`, so nothing moves.

An [`AbstractCokurtosisEstimator`](@ref) gives its tensor. An [`AbstractCoskewnessEstimator`](@ref) gives the **pair** `(sk, V)` and the matrix-processing estimator that built `V`, as a [`CoskewnessFit`](@ref). `V` is derived from `sk` and never travels on its own. See [`coskewness_processor`](@ref). A co-moment estimator takes its tensor about the centre of its own `me`.

A Deferred Quantity is a reader outside the prior of the solve. It can need more observations than the window holds, as a robust scatter does, see [`fit_rows_message`](@ref). A moment estimator reads that limit before its fit, through [`checked_deferred_estimator`](@ref). A prior estimator reads its own limit, and gives the `NaN` estimate with a warning that names the cause.

The measure then has no value over the window, and the function raises a [`NoInvestableAssetError`](@ref) in both cases. A solve of [`optimise`](@ref) catches it, and its fallback chain runs, see [`covered_solve`](@ref). A direct call of a moment verb on the estimator keeps the named error of the estimator.

# Algorithm

 1. Rebuild `dq` against the prior's observation weights with `factory(dq, pr.w)`. A moment estimator reads its row limit over `pr.original_X` with [`checked_deferred_estimator`](@ref). The two co-moment arms bind the rebuilt estimator as `kte` and `ske`.
 2. Run the rebuilt estimator on `pr.original_X`, through the verb of its own family: `Statistics.mean` for an expected-returns estimator, `Statistics.cov` for a covariance estimator, [`cokurtosis`](@ref) for a cokurtosis estimator, [`coskewness`](@ref) for a coskewness estimator, and [`prior`](@ref) for a prior estimator, which also takes `deferred_factors(pr)`.
 3. Return the quantity the verb gave. The coskewness arm returns a [`CoskewnessFit`](@ref) instead, because `V` comes out of the same call and [`coskewness_processor`](@ref) names the estimator that built it. The prior arm refuses a prior result that prices no asset, see [`prices_no_asset`](@ref).

# Validation

  - A moment estimator can fit the rows of `pr.original_X`. Raises a [`NoInvestableAssetError`](@ref) that names the cause otherwise.
  - A prior estimator prices at least one asset of the window. Raises a [`NoInvestableAssetError`](@ref) otherwise.

# Returns

  - The deferred quantity: a vector for an expected-returns estimator, a matrix for a covariance or a cokurtosis estimator, an [`AbstractPriorResult`](@ref) for a prior estimator, and a [`CoskewnessFit`](@ref) for a coskewness estimator.

# Related

  - [`DeferredQuantity`](@ref)
  - [`resolve_slot`](@ref)
  - [`deferred_factors`](@ref)
  - [`checked_deferred_estimator`](@ref)
  - [`LowOrderPrior`](@ref)
  - [`_wprop`](@ref)
  - [`CoskewnessFit`](@ref)
"""
function fit_deferred_quantity(dq::AbstractExpectedReturnsEstimator,
                               pr::AbstractPriorResult)
    return vec(Statistics.mean(checked_deferred_estimator(dq, pr), pr.original_X))
end
function fit_deferred_quantity(dq::StatsBase.CovarianceEstimator, pr::AbstractPriorResult)
    return Statistics.cov(checked_deferred_estimator(dq, pr), pr.original_X)
end
function fit_deferred_quantity(dq::AbstractPriorEstimator, pr::AbstractPriorResult)
    fitted = prior(factory(dq, pr.w), pr.original_X, deferred_factors(pr))
    # The prior gives the `NaN` estimate over a window that it cannot fit, and its warning
    # names the cause. A measure over that estimate has no value, so the solve fails and its
    # fallback chain runs (#2724).
    @argcheck(!prices_no_asset(fitted),
              NoInvestableAssetError("the prior estimator of a Deferred Quantity of a risk measure prices no asset of the window, so the measure has no value over it. The warning of the prior names the cause."))
    return fitted
end
function fit_deferred_quantity(dq::AbstractCokurtosisEstimator, pr::AbstractPriorResult)
    kte = checked_deferred_estimator(dq, pr)
    return cokurtosis(kte, pr.original_X)
end
function fit_deferred_quantity(dq::AbstractCoskewnessEstimator, pr::AbstractPriorResult)
    ske = checked_deferred_estimator(dq, pr)
    sk, V = coskewness(ske, pr.original_X)
    return CoskewnessFit(sk, V, coskewness_processor(ske))
end
"""
    checked_deferred_estimator(dq, pr::AbstractPriorResult)

Rebuild the moment estimator of a **Deferred Quantity** against the observation weights of `pr`, and check its row limit.

A Deferred Quantity is a reader outside the prior of the solve, as a graph reader is, see [`graph_reader_rows_message`](@ref). Its estimator can need more observations than the window holds, see [`fit_rows_message`](@ref). A prior reads that limit before its fit and gives the `NaN` estimate. A measure over the window then has no value, so the function raises the cause as a [`NoInvestableAssetError`](@ref). A solve of [`optimise`](@ref) catches it, and its fallback chain runs, see [`covered_solve`](@ref).

The limit reads the rebuilt estimator, so it counts the observations of positive weight that the fit reads.

# Arguments

  - `dq`: The moment estimator that the slot holds.
  - $(arg_dict[:pr])

# Validation

  - The rebuilt estimator can fit the rows of `pr.original_X`. Raises a [`NoInvestableAssetError`](@ref) that names the cause otherwise.

# Returns

  - The estimator `factory(dq, pr.w)`.

# Related

  - [`fit_deferred_quantity`](@ref)
  - [`fit_rows_message`](@ref)
  - [`NoInvestableAssetError`](@ref)
  - [`covered_solve`](@ref)
"""
function checked_deferred_estimator(dq, pr::AbstractPriorResult)
    est = factory(dq, pr.w)
    # A reader outside the prior with a row limit fails the solve, so its fallback runs
    # (#2724), as a graph reader does (#2648).
    msg = fit_rows_message(est, pr.original_X)
    @argcheck(isnothing(msg),
              NoInvestableAssetError("a Deferred Quantity of a risk measure cannot fit the rows of the window, so the measure has no value over it: $(msg)"))
    return est
end
"""
    coskewness_processor(ske::AbstractCoskewnessEstimator)
    coskewness_processor(ske::Coskewness)
    coskewness_processor(ske::WindowedCoskewness)

Return the matrix-processing estimator that an [`AbstractCoskewnessEstimator`](@ref) uses to build `V`, or `nothing` when the estimator names none.

`V = negative_spectral_coskewness(sk, X, mp)`, so building `V` always names a processor. When a coskewness estimator stands in a [`NegativeSkewness`](@ref) `sk` slot, **that** estimator's processor is the one that built the `V` it hands back, and the measure records it in place of its own `mp` so that a later rebuild uses the same one. This mirrors [`HighOrderPrior`](@ref)'s `skmp`.

The [`AbstractCoskewnessEstimator`](@ref) interface does not require an `mp` field, so the default answers `nothing` and the measure keeps the processor it already holds. Declare a method for an estimator that names one. A [`WindowedCoskewness`](@ref) answers the processor of its inner estimator, which builds its `V`.

# Related

  - [`AbstractCoskewnessEstimator`](@ref)
  - [`Coskewness`](@ref)
  - [`WindowedCoskewness`](@ref)
  - [`NegativeSkewness`](@ref)
  - [`fit_deferred_quantity`](@ref)
  - [`negative_spectral_coskewness`](@ref)
  - [`HighOrderPrior`](@ref)
"""
function coskewness_processor(::AbstractCoskewnessEstimator)
    return nothing
end
function coskewness_processor(ske::Coskewness)
    return ske.mp
end
function coskewness_processor(ske::WindowedCoskewness)
    return coskewness_processor(ske.ske)
end
"""
    deferred_quantity(fitted, key::Symbol)

Read the quantity named by `key` off what [`fit_deferred_quantity`](@ref) produced.

A moment estimator produced the quantity itself, so it is returned and `key` is inert. An [`AbstractCoskewnessEstimator`](@ref) produced a [`CoskewnessFit`](@ref), because `sk` and `V` come out of one call. An [`AbstractPriorEstimator`](@ref) produced a prior result, so `key` picks the one wanted from the several it computed.

# Validation

  - Throws an `ArgumentError` when `fitted` is a [`CoskewnessFit`](@ref) carrying no field `key`, and when `fitted` is an [`AbstractPriorResult`](@ref) carrying no property `key`. The slot named an estimator that computes something else, and a silent `nothing` would reach the model builders as though the caller had stated none. This is the difference from [`deferred_derived_quantity`](@ref), which answers `nothing` for a key its fit does not carry.

# Returns

  - The quantity named by `key`, or the whole fit when a moment estimator produced it.

# Related

  - [`fit_deferred_quantity`](@ref)
  - [`deferred_derived_quantity`](@ref)
  - [`resolve_slot`](@ref)
"""
function deferred_quantity(fitted, ::Symbol)
    return fitted
end
function deferred_quantity(fitted::CoskewnessFit, key::Symbol)
    @argcheck(hasfield(CoskewnessFit, key),
              ArgumentError("The fit in this slot produced no `$key`, so it cannot supply it. Name an estimator that computes `$key`."))
    return getfield(fitted, key)
end
function deferred_quantity(fitted::AbstractPriorResult, key::Symbol)
    @argcheck(hasproperty(fitted, key),
              ArgumentError("A `$(typeof(fitted))` carries no `$key`, so the prior estimator in this slot cannot supply it. Name a prior estimator that computes `$key`."))
    return getproperty(fitted, key)
end
"""
    fan_out_slot(fitted, slot, key::Symbol)

Fill one slot from a fan-out fit, unless the caller stated it.

A measure that carries **two or more independently deferrable slots** takes a `pe` instead of widening each slot. [`fit_deferred_quantity`](@ref) runs that estimator **once**, and this reads one quantity per slot off the single result it produced.

The precedence is the map's: a stated slot wins, `pe` fills the rest, and a slot that neither names is left `nothing` so the consumer's own prior fallback still applies.

A measure with exactly one deferrable slot takes no `pe`. It widens that slot instead. A derived companion, such as `chol` with `sigma` or `V` with `sk`, comes out of the same fit with it, and is not fanned out separately.

# Algorithm

 1. Return `slot` unchanged when it is not `nothing`. A slot the caller stated wins over the fan-out.
 2. Read the quantity named by `key` off `fitted` with [`deferred_quantity`](@ref), and return it.

# Returns

  - The stated slot, or the quantity named by `key`.

# Related

  - [`fit_deferred_quantity`](@ref)
  - [`deferred_quantity`](@ref)
  - [`resolve_deferred_quantities`](@ref)
"""
function fan_out_slot(fitted, slot, key::Symbol)
    return isnothing(slot) ? deferred_quantity(fitted, key) : slot
end
"""
    fan_out_pe(x, pe::Nothing, pr::AbstractPriorResult, slots::NamedTuple)
    fan_out_pe(x, pe::AbstractPriorEstimator, pr::AbstractPriorResult, slots::NamedTuple)

Rebuild a measure with its resolved slots, and fill the slots that are still `nothing` from its fan-out estimator `pe`.

A measure with two or more deferrable slots resolves each deferred slot first, and then gives the resolved slots to this function. The type of `pe` selects the method. Without a `pe` the measure takes the resolved slots as they are. With a `pe` the function runs [`fit_deferred_quantity`](@ref) one time and fills each slot with [`fan_out_slot`](@ref), so a resolved slot wins over the fan-out. The rebuilt measure holds `pe = nothing`, because the fit is done.

A measure whose slots carry a derived quantity, such as `chol` beside `sigma`, declares its own method for a `pe`, because the derived quantity comes from the fan-out only when the fan-out also gives its source.

# Algorithm

 1. `pe` is `nothing`: rebuild `x` with `slots`.
 2. Otherwise fit `pe` against `pr` one time. Fill each slot of `slots` with [`fan_out_slot`](@ref) under its own name, and rebuild `x` with the filled slots and `pe = nothing`.

# Arguments

  - `x`: The measure, or the algorithm of a measure, that holds the slots.
  - `pe`: The fan-out estimator of `x`, or `nothing`.
  - `pr`: The prior result that `pe` is fitted against.
  - `slots`: The resolved slots, keyed by field name.

# Returns

  - The rebuilt `x`.

# Related

  - [`fan_out_slot`](@ref)
  - [`fit_deferred_quantity`](@ref)
  - [`resolve_deferred_quantities`](@ref)
"""
function fan_out_pe(x, ::Nothing, ::AbstractPriorResult, slots::NamedTuple)
    return rebuild_with_slots(x, slots)
end
function fan_out_pe(x, pe::AbstractPriorEstimator, pr::AbstractPriorResult,
                    slots::NamedTuple)
    fitted = fit_deferred_quantity(pe, pr)
    ks = keys(slots)
    # Map over the keys, not over `values(slots)`: the keys are a constant, and `values` of a
    # `NamedTuple` whose field types are abstract infers to a `Tuple` of any length.
    filled = NamedTuple{ks}(map(k -> fan_out_slot(fitted, slots[k], k), ks))
    return rebuild_with_slots(x, merge(filled, (; pe = nothing)))
end
"""
    deferred_derived_quantity(fitted, key::Symbol)

Read a **derived** quantity named by `key` off what [`fit_deferred_quantity`](@ref) produced. The three derived quantities are `chol`, the factorisation that comes with `sigma`, `V`, the negative spectral part that comes with `sk`, and `skmp`, the processor that built `V`.

A prior result carries all three. A coskewness estimator produced a [`CoskewnessFit`](@ref) carrying `V` and `skmp`. Anything else produced only its own quantity, so the answer is `nothing` and the consumer keeps whatever fallback it already had. This is the difference from [`deferred_quantity`](@ref), which refuses a `key` the fit does not carry.

# Related

  - [`fit_deferred_quantity`](@ref)
  - [`deferred_quantity`](@ref)
  - [`sigma_chol_selector`](@ref)
"""
function deferred_derived_quantity(::Any, ::Symbol)
    return nothing
end
function deferred_derived_quantity(fitted::CoskewnessFit, key::Symbol)
    return hasfield(CoskewnessFit, key) ? getfield(fitted, key) : nothing
end
function deferred_derived_quantity(fitted::AbstractPriorResult, key::Symbol)
    return hasproperty(fitted, key) ? getproperty(fitted, key) : nothing
end
"""
    resolve_slot(slot, key::Symbol, pr::AbstractPriorResult)

Resolve one risk-measure slot against prior result `pr` and return a plain value.

A slot that holds a **Deferred Quantity** is run against `pr`, and the quantity named by `key` is read back. Any other occupant, such as a stated value, `nothing` or a centring strategy, comes back unchanged, so the caller can apply the ordinary prior fallback of [`sel`](@ref) after it.

This is the whole of the third state. The other two are unchanged: `nothing` still falls back to the prior's own field, and a stated value still wins.

# Algorithm

 1. Return `slot` unchanged when it is not a [`DeferredQuantity`](@ref). A stated value, `nothing` and a centring strategy all take that arm.
 2. Run the Deferred Quantity against `pr` with [`fit_deferred_quantity`](@ref), giving `fitted`.
 3. Read the quantity named by `key` off `fitted` with [`deferred_quantity`](@ref), and return it.

# Returns

  - A plain value: the slot's own occupant, or the quantity the fit produced.

# Related

  - [`DeferredQuantity`](@ref)
  - [`fit_deferred_quantity`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`sel`](@ref)
"""
function resolve_slot(slot, ::Symbol, ::AbstractPriorResult)
    return slot
end
function resolve_slot(dq::DeferredQuantity, key::Symbol, pr::AbstractPriorResult)
    return deferred_quantity(fit_deferred_quantity(dq, pr), key)
end
"""
    resolve_sigma_chol(sigma, chol, pr::AbstractPriorResult)

Resolve the `sigma` slot of a measure against prior result `pr`, and return it with the `chol` slot as one pair.

`chol` is a factorisation of `sigma`, so both come from the same fit. A covariance estimator gives no factorisation, so `chol` becomes `nothing` and the model derives it from the resolved `sigma`. A prior estimator gives both. The type of `sigma` selects the method, so an analysis of a measure whose `sigma` is a matrix never reaches the fit.

# Algorithm

 1. Return `sigma` and `chol` unchanged when `sigma` is not a [`DeferredQuantity`](@ref).
 2. Run the Deferred Quantity against `pr` with [`fit_deferred_quantity`](@ref), giving `fitted`.
 3. Read `sigma` off `fitted` with [`deferred_quantity`](@ref), and `chol` with [`deferred_derived_quantity`](@ref).

# Returns

  - `(; sigma, chol)`: the pair, to give to [`rebuild_with_slots`](@ref).

# Related

  - [`resolve_slot`](@ref)
  - [`sigma_chol_selector`](@ref)
  - [`resolve_deferred_quantities`](@ref)
"""
function resolve_sigma_chol(sigma, chol, ::AbstractPriorResult)
    return (; sigma = sigma, chol = chol)
end
function resolve_sigma_chol(sigma::DeferredQuantity, ::Any, pr::AbstractPriorResult)
    fitted = fit_deferred_quantity(sigma, pr)
    return (; sigma = deferred_quantity(fitted, :sigma),
            chol = deferred_derived_quantity(fitted, :chol))
end
"""
    deferred_slots(x)

Declare the slots of `x` that may hold a **Deferred Quantity**, as a `NamedTuple` mapping each slot's name to its current value. The default is empty: a type with no deferrable slot needs no method.

This is the declaration both consumers read. [`assert_resolved_slots`](@ref) refuses a slot that a value-level entry point cannot resolve, and [`resolve_deferred_quantities`](@ref) derives its container recursion from it. A type that names its slots here needs no forwarding method of its own.

A slot that holds a child measure is declared here too. Both consumers recurse into whatever a slot holds, so a container names its children and each child names its own slots; nothing walks fields blindly. This matters because a risk measure holds Estimators that are **not** deferred slots, such as a variance estimator in `ve` or an uncertainty-set estimator in `ucs`, and a walk over every field would refuse them.

A type that resolves a quantity of its own declares a [`resolve_deferred_quantities`](@ref) method beside this one. A matrix out of a covariance estimator is such a quantity, and so are a tensor and its centre out of a co-moment estimator. The method is per type, because slots that come out of one fit must be resolved together, and no derivation can know which slots those are. A type that declares the slots and no method is refused at the first call.

# Related

  - [`DeferredQuantity`](@ref)
  - [`assert_resolved_slots`](@ref)
  - [`resolve_deferred_quantities`](@ref)
"""
deferred_slots(::Any) = (;)
"""
    functor_slots(x)

Declare the slots of `x` that its functor reads **as they stand**, as a `NamedTuple` mapping each slot's name to its current value. The default is empty: a type whose functor computes every moment from the returns it is handed needs no method.

[`assert_resolved_slots`](@ref) reads this beside [`deferred_slots`](@ref). A slot named here that holds `nothing` is refused at a value-level entry point with an error that names it, because nothing on that route fills it and the functor would otherwise meet the `nothing` several frames down, as `dot(w, nothing, w)` inside `LinearAlgebra`.

A slot is named here only when `nothing` there has **no** value-level reading. The covariance a [`Variance`](@ref) contracts the weights with is one: the functor is `dot(w, r.sigma, w)`, and a bare matrix cannot stand in. The solver `slv` of a measure whose functor solves a programme, such as [`EntropicValueatRisk`](@ref), is one too: an optimiser fills it through [`factory`](@ref), and no data can. [`assert_scoreable`](@ref) reads the declaration through [`assert_resolved_slots`](@ref) too, so a selector refuses such a measure, or a container that holds one, in its constructor. A moment measure's `mu` is not: `nothing` there means *centre on the sample mean*, which the functor computes from the returns, so [`LowOrderMoment`](@ref) declares no method. A slot that holds a child measure is not named here either. The child names its own slots, and [`assert_resolved_slots`](@ref) reaches it through [`deferred_slots`](@ref). So the functor of [`VarianceSkewKurtosis`](@ref) reads the matrices of its children, and a refusal names the child, such as `Skewness.sk`.

# Related

  - [`deferred_slots`](@ref)
  - [`assert_resolved_slots`](@ref)
  - [`expected_risk`](@ref)
"""
functor_slots(::Any) = (;)
"""
    rebuild_with_slots(x, slots::NamedTuple)

Return `x` itself when every field named by `slots` already holds the value `slots` gives it, and a copy of `x` carrying those values when one of them moved.

This is the one rebuild of the resolution channel. The field list is derived from the type and the constructor is recovered from it, so nothing is written per type: a field added to the type joins the rebuild on its own, and no site can drop one. Every [`resolve_deferred_quantities`](@ref) method ends here, the derived recursion and the per-type overrides alike.

The call is positional, so the inner constructor runs and every guard the type states is re-applied to the rebuilt value. A **Calibration Rule** that returns a value the slot does not admit is therefore refused at fold time, by the guard a caller's own number meets.

# Algorithm

 1. Read the type of `x` into `T`.
 2. Read every field of `x` into the named tuple `props`, in declaration order.
 3. Return `x` itself when every entry of `slots` is the value the field of that name already held, so the common case allocates nothing.
 4. Merge `slots` over `props`, so a named slot carries its new value and every other field survives.
 5. Call `T.name.wrapper` positionally on the merged values, so the inner constructor runs and re-applies every guard the type states.

# Validation

  - Throws whatever the inner constructor of `T` throws for the merged values, so a slot that moved out of its admitted range is refused here.

# Returns

  - `x` itself when no slot moved, and a value of the same type as `x` holding the values in `slots` when one did.

# Related

  - [`resolve_deferred_quantities`](@ref)
  - [`deferred_slots`](@ref)
  - [`calibration_slots`](@ref)
"""
function rebuild_with_slots(x, slots::NamedTuple)
    T = typeof(x)
    props = NamedTuple{fieldnames(T)}(ntuple(i -> getfield(x, i), Val(fieldcount(T))))
    # A rebuild whose every slot holds the value its field already held returns `x` itself,
    # so the common case allocates nothing and the constructor runs only where a slot moved.
    if all(map(===, values(slots), values(props[keys(slots)])))
        return x
    end
    return T.name.wrapper(values(merge(props, slots))...)
end
"""
    assert_declared_slot_resolver(x, slots::NamedTuple)

Refuse a type that declares a deferrable slot and no way to resolve it.

`slots` is what the derived recursion produced. A **Deferred Quantity** that survives it names a type that declared the slot in [`deferred_slots`](@ref) and then wrote no [`resolve_deferred_quantities`](@ref) method, so the estimator would reach the model builders and be multiplied as though it were a matrix. The two declarations are paired; this is where the pair is enforced.

# Algorithm

 1. Walk the pairs of `slots`, giving each slot's name `key` and its occupant `slot`.
 2. Refuse an occupant that is still a [`DeferredQuantity`](@ref).
 3. Return `nothing` once the walk is spent.

# Validation

  - Throws an `ArgumentError` when an entry of `slots` still holds a [`DeferredQuantity`](@ref). The message names the type, the slot and the method to declare.

# Returns

  - `nothing`.

# Related

  - [`resolve_deferred_quantities`](@ref)
  - [`deferred_slots`](@ref)
  - [`DeferredQuantity`](@ref)
  - [`assert_declared_calibration_resolver`](@ref)
"""
function assert_declared_slot_resolver(x, slots::NamedTuple)
    for (key, slot) in pairs(slots)
        @argcheck(!isa(slot, DeferredQuantity),
                  ArgumentError("`$(nameof(typeof(x))).$key` holds a Deferred Quantity, a `$(nameof(typeof(slot)))`, and `$(nameof(typeof(x)))` declares no `resolve_deferred_quantities` method to fit it. The derived recursion carries a child measure's own resolution, not a quantity of the enclosing type. Declare `resolve_deferred_quantities(x::$(nameof(typeof(x))), pr::AbstractPriorResult, slv = nothing)` beside `deferred_slots`."))
    end
    return nothing
end
"""
    resolve_calibration_slots(x, pr::AbstractPriorResult, slv = nothing)

Resolve the slots that [`calibration_slots`](@ref) declared, and return them as a `NamedTuple` for [`resolve_deferred_quantities`](@ref) to rebuild from. The answer is empty when no slot held a **Calibration Rule**.

This is the derived half of the calibration channel, and it is the parallel of the container recursion in [`resolve_deferred_quantities`](@ref). A type whose slots carry no order between them declares them once and writes no resolution: the declaration is the whole statement, and this method reads it.

A type whose slots **do** carry an order writes its own [`resolve_deferred_quantities`](@ref) method instead, and that method is more specific, so it wins. A [`CalibrationContext`](@ref) built from a sibling's resolved number is what an order looks like: the slot reads that number off the context, and no derivation can know which sibling or in which direction. That rule reaches the slots that read a sibling and no others.

A type whose slot key is **not** the field's name declares a method of this verb returning an empty `NamedTuple`, which takes it out of the derivation. The three regularisation keys are the one case that ships: `val` is one field under three quantities, and a derivation that read the field name would hand the rule the wrong key.

The effective observation weights and the effective solver are the two quantities a rule reads beyond the prior, and both are read off `x` by the names the library gives them everywhere: `w` holds the measure's own observation weights and `slv` its own solver. A type that carries the field settles it against the caller's with [`sel`](@ref); a type that carries none reads `nothing` and `sel` then hands over what the caller gave. The read is skipped where no slot holds a role, so a container whose `w` names a child rather than a weight vector never reaches it.

The empty answer is what keeps a container's key out of the merge. A container names one child in both declarations, the child holds no role, and the answer is therefore empty rather than a restatement of the unresolved child.

# Algorithm

 1. Read the slots `x` declares with [`calibration_slots`](@ref), giving `slots`.
 2. Return an empty `NamedTuple` when [`is_calibration_rule`](@ref) answers `false` for every entry of `slots`. A stated number resolves to itself, so the walk would move nothing.
 3. Read every field of `x` into `props`, by index, which is the shape [`rebuild_with_slots`](@ref) builds. A field read by name would name a field some type reaching this method does not carry.
 4. Settle the effective observation weights `w`, as `sel(props.w, pr.w)` where `x` carries the field and `sel(nothing, pr.w)` where it does not.
 5. Settle the effective solver `sv`, as `sel(props.slv, slv)` where `x` carries the field and `sel(nothing, slv)` where it does not.
 6. Resolve every entry of `slots` with [`resolve_calibration_slot`](@ref), giving each its own name as the key and threading `pr`, `w` and `sv`.

# Returns

  - `slots::NamedTuple`: The resolved calibration slots, and an empty `NamedTuple` where none held a role.

# Related

  - [`calibration_slots`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`rebuild_with_slots`](@ref)
  - [`AbstractCalibrationAlgorithm`](@ref)
"""
function resolve_calibration_slots(x, pr::AbstractPriorResult, slv = nothing)
    slots = calibration_slots(x)::NamedTuple
    if !any(map(is_calibration_rule, values(slots)))
        return (;)
    end
    # The two context fields are read out of the whole field tuple, which is the shape
    # `rebuild_with_slots` already builds. A type that carries neither reads `nothing` for
    # both, and `sel` then hands the rule what the caller gave. Reading `x.w` behind a
    # `hasfield` branch would put the read of a field the type does not carry in the body
    # of every type that reaches this method.
    T = typeof(x)
    props = NamedTuple{fieldnames(T)}(ntuple(i -> getfield(x, i), Val(fieldcount(T))))
    w = sel(get(props, :w, nothing), pr.w)
    sv = sel(get(props, :slv, nothing), slv)
    # The walk pairs each slot with its own name, so a rule reads the quantity it stands in.
    # Both arguments are `NamedTuple`s of the same names, which is the arm of `map` that
    # rebuilds the names rather than the arm that collects a generator.
    return map((key, slot) -> resolve_calibration_slot(slot, key, pr, w, sv),
               NamedTuple{keys(slots)}(keys(slots)), slots)
end
"""
    resolve_deferred_quantities(x, pr::AbstractPriorResult, slv = nothing)

Resolve the children that [`deferred_slots`](@ref) declared and the slots that [`calibration_slots`](@ref) declared, and return `x` itself when none of them changed.

This is the derived half of the resolution rule. A container declares its children once and both entry points follow: [`factory`](@ref) reaches them through [`@fprop`](@ref), and the `JuMP` builders reach them through this method. Neither needs a forwarding method per container.

A type that resolves a quantity of its own overrides this with its own method, which is more specific. So the derivation carries container recursion alone, and never guesses how a matrix, a tensor or the centre a moment was taken about comes out of a fit.

Both channels end in **one** rebuild: a measure that carries both kinds of slot must not be rebuilt twice. [`resolve_calibration_slots`](@ref) states the calibration half and returns its resolved slots rather than a rebuilt object, and the two answers merge here. The deferred half merges last, so it wins a key both channels declare. A container names one child in both, and the child the recursion resolved is the one to keep.

`slv` is the effective solver, and the recursion threads it to every child. A container states no solver of its own, so it changes none: each child settles the one it was handed against the one it carries.

# Algorithm

 1. Read the slots `x` declares with [`deferred_slots`](@ref), giving `slots`.
 2. Read the resolved calibration slots with [`resolve_calibration_slots`](@ref), giving `calibrated`.
 3. Return `x` unchanged when both are empty. A type with neither kind of slot needs no method of its own.
 4. Resolve every entry of `slots` with `resolve_deferred_quantities`, threading `pr` and `slv` to each, giving `resolved`. A child measure resolves through its own method, a vector of children through the vector method, and any other occupant comes back unchanged through this method, because it declares no slot: a stated value, `nothing` or a **Deferred Quantity** that the enclosing type resolves itself.
 5. Refuse a slot the recursion left unresolved with [`assert_declared_slot_resolver`](@ref).
 6. Hand `merge(calibrated, resolved)` to [`rebuild_with_slots`](@ref), which returns `x` itself when no entry moved and a rebuilt copy when one did.

# Returns

  - `x` itself when no slot moved, and a rebuilt copy of `x` when one did.

# Related

  - [`deferred_slots`](@ref)
  - [`resolve_calibration_slots`](@ref)
  - [`assert_declared_slot_resolver`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function resolve_deferred_quantities(x, pr::AbstractPriorResult, slv = nothing)
    slots = deferred_slots(x)
    calibrated = resolve_calibration_slots(x, pr, slv)
    if isempty(slots) && isempty(calibrated)
        return x
    end
    resolved = map(slot -> resolve_deferred_quantities(slot, pr, slv), slots)
    assert_declared_slot_resolver(x, resolved)
    # The deferred half is merged last, so it wins a key both channels declare. A container
    # names its children in both, and the child the recursion resolved is the one to keep.
    return rebuild_with_slots(x, merge(calibrated, resolved))
end
"""
    resolve_deferred_quantities(xs::AbstractArray{<:Union{AbstractEstimator, AbstractAlgorithm}},
                                pr::AbstractPriorResult, slv = nothing)

Resolve a slot that holds a vector of children, element by element, which is the rule [`factory`](@ref) applies on the other path.

The method is bounded by the element type rather than by `AbstractArray`, so a matrix slot is a value and never a container of children. `slv` is the effective solver, and it travels down to each child untouched, so a container hands each child the solver that the enclosing measure was resolved against.

# Related

  - [`resolve_deferred_quantities`](@ref)
  - [`deferred_slots`](@ref)
  - [`assert_resolved_slots`](@ref)
"""
function resolve_deferred_quantities(xs::AbstractArray{<:Union{AbstractEstimator,
                                                               AbstractAlgorithm}},
                                     pr::AbstractPriorResult, slv = nothing)
    return [resolve_deferred_quantities(x, pr, slv) for x in xs]
end
"""
    assert_resolved_slots(x)

Refuse a **Deferred Quantity**, or an empty slot the functor reads, that reached a value-level entry point, which has no prior result to resolve or fill it with.

[`expected_risk`](@ref) takes either a prior result or a plain returns matrix. Given the prior it resolves the measure through [`factory`](@ref) first. Given the matrix it cannot: that call has no `pr.w` to thread and no factor returns to reach, so resolving there would use a different rule than the settled one. So it refuses, and the error names the slot and the Estimator in it. Without the refusal, the failure happens several frames down, inside a kernel that expected a matrix.

The same check refuses a slot that holds `nothing` when the functor reads it as it stands. `Variance()` is built with `sigma` at `nothing`, and the prior route fills it through [`factory`](@ref); the matrix route has nothing to fill it from, and `dot(w, nothing, w)` raised a bare `MethodError` inside `LinearAlgebra` that named neither the measure nor the slot. [`functor_slots`](@ref) declares which slots those are, so a slot whose `nothing` **has** a value-level reading is never refused. The `mu` of a moment measure is such a slot, and `nothing` there means the sample mean. Resolving the slot from the matrix instead would pick an estimator the caller never named, and would make the matrix route and the prior route disagree whenever the prior is not empirical, so the check refuses the slot with an error that names it and states the two ways out.

This is the shape [`HopCount`](@ref) and [`PathLength`](@ref) already use: the consumer resolves, the kernel refuses.

The slots come from [`deferred_slots`](@ref) and the check recurses into whatever they hold, so a container is covered by its children's declarations. A slot that holds a vector of children is recursed element by element, which is the rule that the vector method of [`resolve_deferred_quantities`](@ref) applies on the resolution path. Every slot of a concretely-typed measure has a concrete field type, so the test is a type-level one and a leaf measure compiles the whole check away. A container pays one small allocation per call for the recursion into its children.

The message names both types with `nameof`, not by printing the type. A printed type carries a module prefix whenever the name is not visible from `Main`, which is the case inside an isolated test worker and inside any module that imports the package qualified. `Variance.sigma` is the path the caller wrote, and the message must read the same in every process.

# Algorithm

 1. Walk the pairs that [`deferred_slots`](@ref) declares for `x`, giving each slot's name `key` and its occupant `slot`, and refuse an occupant that holds a [`DeferredQuantity`](@ref).
 2. Recurse into every occupant, so a child measure's own slots are checked as well. A slot that holds a vector of children is walked element by element.
 3. Walk the pairs that [`functor_slots`](@ref) declares for `x`, and refuse an occupant that is `nothing`, with [`assert_filled_functor_slots`](@ref).
 4. Return `nothing` once the three walks are spent.

The order is the precedence. A Deferred Quantity on `x` is named before anything below it, because its fit is what would fill the empty slots of the children. A `VarianceSkewKurtosis` whose `pe` is deferred has an empty `sigma` on its `vr` for that reason alone. A child is walked before the slots `x` reads off it, for the same reason one level down: a `Skewness` whose `pe` is deferred has an empty `sk`, and that is the slot the container reads.

# Validation

  - Throws an `ArgumentError` when a slot of `x`, or of any child the walk reaches, holds a [`DeferredQuantity`](@ref). The message names the slot, the Estimator standing in it and the two ways out.
  - Throws an [`IsNothingError`](@ref) when a slot that [`functor_slots`](@ref) declares for `x`, or for any child the walk reaches, holds `nothing`. The message names the slot and the ways out: a prior result that carries the quantity, or the quantity stated on the measure.

# Returns

  - `nothing`.

# Related

  - [`deferred_slots`](@ref)
  - [`functor_slots`](@ref)
  - [`DeferredQuantity`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`expected_risk`](@ref)
"""
function assert_resolved_slots(x)
    slots = deferred_slots(x)
    for (key, slot) in pairs(slots)
        @argcheck(!isa(slot, DeferredQuantity),
                  ArgumentError("`$(nameof(typeof(x))).$key` holds a Deferred Quantity, a `$(nameof(typeof(slot)))`, and this entry point has no prior result to resolve it against. Resolving a slot needs `pr.w` and the factor returns, which a bare returns matrix does not carry. Pass the prior result itself — `expected_risk(r, w, pr, fees)` — or resolve the measure first with `factory(r, pr)`."))
    end
    for slot in slots
        assert_resolved_slots(slot)
    end
    assert_filled_functor_slots(x)
    return nothing
end
"""
    assert_filled_functor_slots(x) -> Nothing

Refuse a slot that [`functor_slots`](@ref) declares for `x` and that holds `nothing`.

[`assert_resolved_slots`](@ref) calls it at each level of its walk, and [`assert_scoreable`](@ref) calls that walk on the measure that a selector scores with, so a child of a container is checked too. Neither route has an optimiser to fill a slot, so the functor would meet the `nothing` several frames down, with an error that names neither the measure nor the slot.

Each declared slot is a moment slot, such as the `sigma` of a [`Variance`](@ref), that can come from a prior result, so the message names a prior result and the quantity stated on the measure.

# Algorithm

 1. Walk the pairs that [`functor_slots`](@ref) declares for `x`, and throw on the first occupant that is `nothing`.
 2. Return `nothing`.

# Arguments

  - `x`: The measure, or the child of a measure, to check.

# Validation

  - Throws an [`IsNothingError`](@ref) that names the slot and the way out, when a declared slot holds `nothing`.

# Returns

  - `nothing`.

# Related

  - [`functor_slots`](@ref)
  - [`assert_resolved_slots`](@ref)
  - [`assert_scoreable`](@ref)
"""
function assert_filled_functor_slots(x)::Nothing
    for (key, slot) in pairs(functor_slots(x))
        if isnothing(slot)
            name = nameof(typeof(x))
            msg = "`$name.$key` is `nothing`, and the functor reads the slot as it stands, so the call would meet the `nothing` several frames down. Nothing on this route fills it: a bare returns matrix carries no moments, and a prior result fills a slot only from a field it carries. Pass a prior result that carries the quantity — `expected_risk(r, w, prior(EmpiricalPrior(), X))` fills a covariance, and `prior(HighOrderPriorEstimator(), X)` a co-moment tensor — or state the quantity on the measure, as `Variance(; sigma = cov(PortfolioOptimisersCovariance(), X))` does."
            throw(IsNothingError(msg))
        end
    end
    return nothing
end
function assert_resolved_slots(xs::AbstractArray{<:Union{AbstractEstimator,
                                                         AbstractAlgorithm}})
    for x in xs
        assert_resolved_slots(x)
    end
    return nothing
end
"""
    sigma_chol_selector(sigma, chol, pr::AbstractPriorResult)

Apply the prior fallback to a covariance slot and its factorisation **as a pair**, so that the two never come from two different sources.

`chol` is a factorisation of `sigma`. Pairing a factor with a covariance matrix it does not factorise would let the model optimise one quantity while the functor evaluates another. So the pair falls back to the prior only when the measure names neither; a stated `sigma` with no factor keeps no factor, and the consumer derives the right one.

The Deferred-Quantity state never reaches here: [`resolve_deferred_quantities`](@ref) has already turned it into the pair the fit produced. Nor does a stated `chol` without a matrix `sigma` beside it. [`assert_derived_slot_has_source`](@ref) refuses that state at construction, and it refuses a `chol` stated beside a deferred `sigma` too, so the two methods below see only value states.

A stated `chol` is never rebuilt from `sigma`. Under a factor prior the factorisation is sparse and special, and a rebuild would throw that structure away.

# Related

  - [`Variance`](@ref)
  - [`StandardDeviation`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`chol_sigma_selector`](@ref)
"""
function sigma_chol_selector(sigma, chol, ::AbstractPriorResult)
    return sigma, chol
end
function sigma_chol_selector(::Nothing, ::Nothing, pr::AbstractPriorResult)
    return pr.sigma, pr.chol
end
"""
    assert_derived_slot_has_source(derived, source, dname::Symbol, sname::Symbol)

Refuse a derived slot that was stated without a source the caller can see.

A derived slot is a function of its source, so the two are one pair out of one fit. Two states break that, and both are refused at construction:

  - **The source is unstated.** The prior supplies it, so the caller's derived value would pair with a source the caller never saw.
  - **The source holds a Deferred Quantity.** That fit supplies the pair, so the caller's derived value would be discarded, or worse, kept beside a source it does not describe.

`chol` is a factorisation of `sigma`, and `V` is the negative spectral part of `sk`. Both follow this rule, so a stated derived slot always means a stated source value.

# Arguments

  - `derived`: The derived slot's occupant.
  - `source`: The source slot's occupant.
  - `dname`: Name of the derived slot, as the message prints it.
  - `sname`: Name of the source slot, as the message prints it.

# Validation

  - Throws an `ArgumentError` when `source` holds a [`DeferredQuantity`](@ref) and `derived` is not `nothing`. That fit supplies the pair.
  - Throws an `ArgumentError` when `derived` is not `nothing` and `source` is `nothing`. The prior would supply the source, and the caller's derived value would pair with a source the caller never saw.

# Returns

  - `nothing`.

# Related

  - [`Variance`](@ref)
  - [`StandardDeviation`](@ref)
  - [`DistributionValueatRisk`](@ref)
  - [`NegativeSkewness`](@ref)
  - [`DeferredQuantity`](@ref)
"""
function assert_derived_slot_has_source(derived, source, dname::Symbol, sname::Symbol)
    if isa(source, DeferredQuantity)
        @argcheck(isnothing(derived),
                  ArgumentError("`$dname` is derived from `$sname`, so it cannot be given when `$sname` holds a Deferred Quantity. That fit supplies the pair, and a stated `$dname` would describe a `$sname` the caller never saw. Give `$sname` alone, or state both as values."))
    else
        @argcheck(isnothing(derived) || !isnothing(source),
                  ArgumentError("`$dname` is derived from `$sname`, so it cannot be given on its own. Give `$sname` as well, or give neither and let the prior supply the pair."))
    end
    return nothing
end
"""
    sel(risk_variable, source_variable)

Select the value of a risk-measure slot, for the [`@pprop`](@ref) and [`@cprop`](@ref) tags
that emit this call. The value of the measure, `risk_variable`, wins when it is present.
Otherwise the call falls back to `source_variable`, which is a moment of the prior for
`@pprop` and a value that the optimiser threads for `@cprop`. The types of the operands
select the selector:

  - A solver, [`Slv_VecSlv`](@ref), is selected here. The solver of the measure wins, and a measure with no solver takes the solver of the optimiser.
  - An uncertainty set, `UcSE_UcS`, goes to [`ucs_selector`](@ref).
  - A **Deferred Quantity** or a **Calibration Rule** is kept, because a slot that the caller filled with the method that computes the value is a stated slot.
  - Every other value, such as a moment, goes to [`nothing_scalar_array_selector`](@ref).

The Deferred-Quantity method exists because [`@propagatable`](@ref) runs the selection **before** [`resolve_deferred_quantities`](@ref), so a `@pprop` slot that admits a Deferred Quantity still holds one here. The prior must not fill such a slot. The caller stated the method, and the resolution that follows replaces it with the value that the method gives. The same holds for a Calibration Rule.

A call with two `nothing` operands goes to [`nothing_scalar_array_selector`](@ref) and returns
`nothing`. A `JuMPOptimiser` always carries a solver, so the pipeline never meets a slot of a
solver with two `nothing` operands.

# Related

  - [`@pprop`](@ref)
  - [`@cprop`](@ref)
  - [`nothing_scalar_array_selector`](@ref)
  - [`ucs_selector`](@ref)
"""
function sel(risk_variable, source_variable)
    return nothing_scalar_array_selector(risk_variable, source_variable)
end
sel(risk_variable::Slv_VecSlv, ::Any) = risk_variable
sel(::Nothing, source_variable::Slv_VecSlv) = source_variable
sel(risk_variable::UcSE_UcS, source_variable) = ucs_selector(risk_variable, source_variable)
sel(::Nothing, source_variable::UcSE_UcS) = ucs_selector(nothing, source_variable)
sel(risk_variable::DeferredQuantity, ::Any) = risk_variable
sel(risk_variable::Union{AbstractCalibrationAlgorithm, Function}, ::Any) = risk_variable
"""
    _ctx(args...)

Find the one optimiser value that a prior `factory` call threads, a solver of type
`Slv_VecSlv`, in the variadic tail of the call, and return `nothing` when the tail holds
none. The [`@cprop`](@ref) tag emits this call as the source argument of [`sel`](@ref). The
compiler unrolls the scan of the tuple, so the call is type-stable and does not allocate.

# Related

  - [`@cprop`](@ref)
  - [`sel`](@ref)
"""
_ctx() = nothing
_ctx(a::Slv_VecSlv, args...) = a
_ctx(::Any, args...) = _ctx(args...)
"""
    expected_risk(r, args...; kwargs...)
    expected_risk(sca::Option{<:AbstractScalariser}, r, args...; kwargs...)

Compute the expected value of a risk measure.

Generic function extended by concrete risk measure types. Each method computes the risk value associated with its risk measure type, given a portfolio (or its return distribution).

A vector of measures takes an [`AbstractScalariser`](@ref) `sca`. The keyword form takes it as a keyword and calls the positional form, which takes it first. A single measure ignores it.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`AbstractScalariser`](@ref)
"""
function expected_risk end
"""
    expected_risk_from_returns(r, X; kwargs...)
    expected_risk_from_returns(sca::Option{<:AbstractScalariser}, r, X; kwargs...)

Compute the expected risk of a measure from a precomputed net-return series.

Generic function extended by concrete risk measure types that support the precomputed-returns contract. Only a measure with `supports_precomputed_returns(r) == true` implements a method. A vector of measures takes an [`AbstractScalariser`](@ref) `sca`, as [`expected_risk`](@ref) does.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`supports_precomputed_returns`](@ref)
  - [`AbstractScalariser`](@ref)
"""
function expected_risk_from_returns end
"""
    no_bounds_risk_measure(r)

Return a copy of risk measure `r` with no bound, and with its `scale` and its risk-expression flag kept.

Generic function extended by concrete risk measure types. It builds no model. An [`AbstractHierarchicalRiskMeasure`](@ref) and an [`AbstractNonOptimisationRiskMeasure`](@ref) return unchanged.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
"""
function no_bounds_risk_measure end
"""
    no_bounds_no_risk_expr_risk_measure(r)

Return a copy of risk measure `r` with no bound, with its risk-expression flag disabled and with a unit `scale`.

Generic function extended by concrete risk measure types. It builds no model. An [`AbstractHierarchicalRiskMeasure`](@ref) and an [`AbstractNonOptimisationRiskMeasure`](@ref) return unchanged.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
"""
function no_bounds_no_risk_expr_risk_measure end
"""
    no_risk_expr_risk_measure(r, args...; kwargs...)

Return a copy of risk measure `r` with its risk-expression flag disabled, and with its bound and its `scale` kept.

Generic function extended by concrete risk measure types. An [`AbstractHierarchicalRiskMeasure`](@ref) and an [`AbstractNonOptimisationRiskMeasure`](@ref) return unchanged.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`no_bounds_risk_measure`](@ref)
  - [`bounds_risk_measure`](@ref)
"""
function no_risk_expr_risk_measure end
"""
    bounds_risk_measure(r, ub, args...; kwargs...)

Return a copy of risk measure `r` with its bound set to `ub`.

Generic function extended by concrete risk measure types. The bound is the `ub` of a [`RiskMeasureSettings`](@ref), and the `lb` of a [`MaximisationRiskMeasureSettings`](@ref). An [`AbstractHierarchicalRiskMeasure`](@ref) and an [`AbstractNonOptimisationRiskMeasure`](@ref) return unchanged.

# Related

  - [`AbstractBaseRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`no_bounds_risk_measure`](@ref)
  - [`no_bounds_no_risk_expr_risk_measure`](@ref)
"""
function bounds_risk_measure end

export Frontier, RiskMeasureSettings, HierarchicalRiskMeasureSettings, SumScalariser,
       MaximumScalariser, MinimumScalariser, LogSumExpScalariser, expected_risk,
       expected_risk_from_returns, AbstractRiskMeasure, AbstractHierarchicalRiskMeasure,
       SquareRootBound, LinearBound, SquaredBound
# The verbs the `# Interfaces` sections of `AbstractRiskMeasure` and `AbstractHierarchicalRiskMeasure` name
# (ADR 0154, #1775). Public, not exported: they are only ever extended, and an extension must
# qualify them as `PortfolioOptimisers.risk_input_kind` and so on anyway.
public risk_input_kind, supports_precomputed_returns, bigger_is_better, range_tails,
       RangeTails, AbstractRangeRiskMeasure
# The `# Interfaces`-marked types and verbs of #1137 (ADR 0154): AbstractRiskMeasureSettings
# names required fields only; AbstractFrontierBoundEstimator and AbstractScalariser each name the verb(s) an
# extension must implement.
public AbstractRiskMeasureSettings, AbstractFrontierBoundEstimator,
       variance_risk_bounds_val, AbstractScalariser, scalarise, scalarise_risk_expression!
# The `# Interfaces` section of `AbstractCoskewnessEstimator` names this verb (#1776).
public coskewness_processor
