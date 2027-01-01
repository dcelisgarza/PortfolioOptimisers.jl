"""
$(DocStringExtensions.TYPEDEF)

Computes a significance level, the tail probability that an `alpha` or a `beta` slot holds.

A rule of this family is a callable subtype of `AbstractSignificanceCalibrationAlgorithm`. [`resolve_calibration_slot`](@ref) runs a rule when it calls it, so a plain `Function` of the same five arguments is also a rule. [`Num_SigCal`](@ref) is the bound of every significance slot, and it names this family. So a constructor refuses a deformation rule in a significance slot. The slot names the end of the distribution, so one rule serves the lower tail and the upper tail.

# Interfaces

To add a significance rule, subtype `AbstractSignificanceCalibrationAlgorithm`, keep the parameters of the rule in the fields of the struct, and add the method below.

## The functor

  - `(alg::AbstractSignificanceCalibrationAlgorithm)(key::Symbol, pr::AbstractPriorResult, w, slv, ctx::CalibrationContext) -> Number`: Returns the significance level.

### Arguments

  - `key`: Name of the slot that the call resolves.
  - `pr`: Prior result from which the rule reads its sample size and its moments.
  - `w`: Effective observation weights, or `nothing` when neither the measure nor the prior gives any.
  - `slv`: Effective solver, or `nothing` when the measure has none.
  - `ctx`: The facts that the site knows and `key` does not give, as a [`CalibrationContext`](@ref). A rule reads the fields that it needs. A rule that reads no field writes `::CalibrationContext`.

### Returns

  - `alpha::Number`: The significance level.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`Num_SigCal`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`resolve_calibration_slot`](@ref): a [`CountOf`](@ref) in a significance slot keeps a stated count of tail scenarios.
  - [`RateSignificance`](@ref): the rule of the family that decreases the level at a square-root rate.
"""
abstract type AbstractSignificanceCalibrationAlgorithm <: AbstractCalibrationAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Computes a deformation parameter, the Kaniadakis ``\\kappa`` that a `kappa` slot holds.

A rule of this family is a callable subtype of `AbstractDeformationCalibrationAlgorithm`, as a rule of the significance family is. [`Num_DefCal`](@ref) is the bound of every deformation slot, and it names this family.

# Interfaces

To add a deformation rule, subtype `AbstractDeformationCalibrationAlgorithm`, keep the parameters of the rule in the fields of the struct, and add the method below.

## The functor

  - `(alg::AbstractDeformationCalibrationAlgorithm)(key::Symbol, pr::AbstractPriorResult, w, slv, ctx::CalibrationContext) -> Number`: Returns the deformation parameter.

### Arguments

  - `key`: Name of the slot that the call resolves.
  - `pr`: Prior result from which the rule reads its sample size and its moments.
  - `w`: Effective observation weights, or `nothing` when neither the measure nor the prior gives any.
  - `slv`: Effective solver, or `nothing` when the measure has none.
  - `ctx`: The facts that the site knows and `key` does not give, as a [`CalibrationContext`](@ref). A rule reads the fields that it needs. A rule that reads no field writes `::CalibrationContext`.

### Returns

  - `kappa::Number`: The deformation parameter.

## The series

A measure of the return distribution and a drawdown measure both have a deformation slot, and both resolve it under the key `:kappa`. So `key` does not tell which quantity the owner prices. A rule whose answer depends on that quantity reads `ctx.series`, which each slot owner sets in the [`CalibrationContext`](@ref) that it builds. A rule whose answer does not depend on it reads no field of the context. [`EntropyBudget`](@ref) is such a rule.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`AbstractCalibrationSeries`](@ref)
  - [`CalibrationContext`](@ref)
  - [`Num_DefCal`](@ref)
  - [`kappa_log`](@ref)
  - [`EntropyBudget`](@ref): the rule of the family that spends a stated entropy budget.
  - [`HillTailDecay`](@ref): the rule of the family that reads the tail index of the series.
  - [`RadialTailDecay`](@ref): the rule of the family that reads the tail index of the radial series.
"""
abstract type AbstractDeformationCalibrationAlgorithm <: AbstractCalibrationAlgorithm end
"""
    const Num_SigCal = Union{AbstractSignificanceCalibrationAlgorithm,
                             AbstractCountOrFraction, Function, Number}

Field bound for a significance slot: the tail probability, a part of the scenarios as a [`CountOf`](@ref) or a [`FractionOf`](@ref), a rule of the family, or a plain function of the same five arguments.

A plain number is the tail probability itself, so the slot takes no plain shorthand of [`count_or_fraction`](@ref). `alpha = CountOf(15)` keeps fifteen scenarios in the tail at every sample length, and [`resolve_calibration_slot`](@ref) resolves it to `15 / T`. `alpha = FractionOf(0.05)` is the level `0.05`.

The slot names the end of the distribution, so the occupant does not have to. `alpha` names the lower tail and `beta` names the upper tail, and one rule serves both ends. So one bound serves every significance slot, and a Range measure sets its head slot to the occupant of its tail slot by default.

[`resolve_calibration_slot`](@ref) calls a rule, so a function and a callable struct are the same to it. A struct holds parameters and has a name that a docstring can describe. A function is the shortest way to state a rule for one use, and a closure over the data of a caller has no type. A function has no family, so this bound cannot refuse a deformation rule that is a closure. Only the name of the slot states the quantity there.

# Related

  - [`AbstractSignificanceCalibrationAlgorithm`](@ref)
  - [`Num_DefCal`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
const Num_SigCal = Union{AbstractSignificanceCalibrationAlgorithm, AbstractCountOrFraction,
                         Function, Number}
"""
    const Num_DefCal = Union{AbstractDeformationCalibrationAlgorithm, Function,
                             Number}

Field bound for a deformation slot: the deformation parameter, a rule of the family, or a plain function of the same five arguments. It is the counterpart of [`Num_SigCal`](@ref) for the deformation family, and the description of that bound applies to it.

# Related

  - [`AbstractDeformationCalibrationAlgorithm`](@ref)
  - [`Num_SigCal`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
const Num_DefCal = Union{AbstractDeformationCalibrationAlgorithm, Function, Number}
"""
    is_calibration_rule(x) -> Bool

Returns `true` when the occupant `x` of a calibration slot is a **Calibration Rule**.

A slot can hold and call two kinds of rule: an [`AbstractCalibrationAlgorithm`](@ref), and a plain function of the same five arguments. Both return `true`. A [`CountOf`](@ref) or a [`FractionOf`](@ref) in a slot whose bound admits it also returns `true`, because [`resolve_calibration_slot`](@ref) computes the quantity from it. All other occupants return `false`: a stated number, `nothing`, and a child measure that a container declares.

A callable is not always a rule. [`calibration_slots`](@ref) also declares the children of a container. One such child is an ordered-weights builder in a reversal, which is a `Function` and computes no quantity. So this trait marks a rule, and the `Function` type does not. A type that is callable for a different purpose adds one method here that returns `false`. [`OWA_CalOccupant`](@ref) names the type that does this.

Three functions read the trait:

  - [`resolve_calibration_slot`](@ref) calls a rule and returns every other occupant unchanged.
  - [`assert_calibrated_slots`](@ref) refuses a rule that reached a value-level entry point.
  - [`assert_declared_calibration_resolver`](@ref) refuses a rule that the library did not resolve.

# Arguments

  - `x`: The occupant of the slot.

# Returns

  - `y::Bool`: Whether `x` is a rule.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`calibration_slots`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`assert_calibrated_slots`](@ref)
"""
is_calibration_rule(::Any)::Bool = false
is_calibration_rule(::AbstractCalibrationAlgorithm)::Bool = true
is_calibration_rule(::Function)::Bool = true
is_calibration_rule(::AbstractCountOrFraction)::Bool = true
"""
    calibration_slots(x)

Declares the slots of `x` that can hold a **Calibration Rule**, as a `NamedTuple` from the name of each slot to its current value. The default is empty, so a type with no calibration slot needs no method.

It is the counterpart of [`deferred_slots`](@ref). Three functions read it:

  - [`assert_calibrated_slots`](@ref) refuses a rule that reached a value-level entry point.
  - [`assert_declared_calibration_resolver`](@ref) refuses a rule that the library did not resolve.
  - [`resolve_calibration_slots`](@ref) resolves the slots.

For most types, the library derives the resolution from this declaration. A type whose slots must resolve in an **order** writes its own [`resolve_deferred_quantities`](@ref) method instead. In such an order, one slot reads the resolved number of a sibling slot from a [`CalibrationContext`](@ref). A derivation cannot know which sibling to read. A slot that names its quantity under a key of its own also writes its own resolution. The three regularisation keys do this.

A slot that holds a child measure is declared here too. So a container names its children, and each child names its own slots. Such a slot is also declared in [`deferred_slots`](@ref), and the deferred recursion resolves the child. So only the two `assert_` walks read the declaration of a container. It names a child **only when that child can hold a slot**. A plain function in a calibration slot is a rule, so an occupant that has no slot is not named here. [`OWA_CalOccupant`](@ref) is the one bound in the library that states which occupants of a weight slot are children.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`assert_calibrated_slots`](@ref)
  - [`assert_declared_calibration_resolver`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`resolve_calibration_slots`](@ref)
  - [`deferred_slots`](@ref)
"""
calibration_slots(::Any) = (;)
"""
    assert_calibrated_slots(x)

Refuses a **Calibration Rule** that reached a value-level entry point, which has no prior result to resolve it against.

[`expected_risk`](@ref) takes a prior result or a plain returns matrix. With a prior result, it first resolves the measure through [`factory`](@ref). With a matrix, it cannot. A rule reads the sample size, the moments and the effective observation weights of the prior, and a returns matrix gives none of them. So the function refuses the rule, and the message names the slot, the rule in it and the remedy.

[`assert_resolved_slots`](@ref) does the same check for a Deferred Quantity. Both messages name a type with `nameof`, because a printed type has a module prefix when its name is not visible from `Main`, and the message must be the same in every process. A rule that is a plain function has no name of its own, so the message then names the slot alone.

The slots come from [`calibration_slots`](@ref), and the check recurses into each occupant. So the declarations of its children cover a container.

# Algorithm

 1. Walk the pairs that [`calibration_slots`](@ref) declares for `x`. Each pair gives the name `key` of a slot and its occupant `slot`.
 2. Refuse an occupant for which [`is_calibration_rule`](@ref) returns `true`.
 3. Recurse into the occupant, so the check also reads the slots of a child measure. Walk a slot that holds a vector of children element by element.
 4. Return `nothing` at the end of the walk.

# Validation

  - Throws an `ArgumentError` when a slot of `x`, or of a child that the walk reaches, holds a **Calibration Rule**. The message names the slot, the rule in it and the two remedies.

# Returns

  - `nothing`.

# Related

  - [`calibration_slots`](@ref)
  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`assert_declared_calibration_resolver`](@ref)
  - [`assert_resolved_slots`](@ref)
  - [`expected_risk`](@ref)
"""
function assert_calibrated_slots(x)
    for (key, slot) in pairs(calibration_slots(x))
        @argcheck(!is_calibration_rule(slot),
                  ArgumentError("`$(nameof(typeof(x))).$key` holds a Calibration Rule, a `$(nameof(typeof(slot)))`, and this entry point has no prior result to resolve it against. A rule reads the sample size, the moments and the effective observation weights, which a bare returns matrix does not carry. Pass the prior result itself — `expected_risk(r, w, pr, fees)` — or resolve the measure first with `factory(r, pr)`."))
        assert_calibrated_slots(slot)
    end
    return nothing
end
function assert_calibrated_slots(xs::AbstractArray{<:Union{AbstractEstimator,
                                                           AbstractAlgorithm}})
    for x in xs
        assert_calibrated_slots(x)
    end
    return nothing
end
"""
    assert_declared_calibration_resolver(x, slots::NamedTuple)
    assert_declared_calibration_resolver(x)

Refuses a type that declares a calibration slot and does not resolve it.

`slots` is the output of the resolution. If a **Calibration Rule** remains in it, the type declared the slot in [`calibration_slots`](@ref) and wrote no resolution for it. With no check, the rule goes to the model builders, and they multiply it as a number. This function checks that each declaration has a resolution.

[`assert_declared_slot_resolver`](@ref) does the same check for a Deferred Quantity, and the two-argument method here has its form: the resolver gives the slots that it made. The one-argument method reads the slots from `x`. A caller that holds a resolved value, and not the slots that made it, calls this method.

The walk is the walk of [`assert_calibrated_slots`](@ref), and the two messages are different. That message names a caller who reached a value-level entry point. This message names a slot that the library did not resolve. So each message serves one failure.

The library derives no recursion for the calibration slots, so the pairing is a check and not a derivation. A rule that reads a sibling slot must resolve after that sibling, and a derivation cannot know the order. So each type writes its resolution next to its declaration, and this function refuses a declaration that has no resolution.

# Algorithm

 1. Walk the pairs of `slots`. Each pair gives the name `key` of a slot and its occupant `slot`.
 2. Refuse an occupant for which [`is_calibration_rule`](@ref) returns `true`.
 3. Return `nothing` at the end of the walk.

The one-argument method reads `slots` from [`calibration_slots`](@ref), and then recurses into each occupant, so it also checks the declarations of a child measure. It walks a slot that holds a vector of children element by element.

# Arguments

  - `x`: The slot owner, whose type the message names.
  - `slots`: The slots that the resolution made, or the declaration for the one-argument method.

# Validation

  - Throws an `ArgumentError` when an entry of `slots`, or of a child that the walk reaches, still holds a **Calibration Rule**. The message names the type, the slot and the resolution to write next to the declaration.

# Returns

  - `nothing`.

# Related

  - [`calibration_slots`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`assert_calibrated_slots`](@ref)
  - [`assert_declared_slot_resolver`](@ref)
"""
function assert_declared_calibration_resolver(x, slots::NamedTuple)
    for (key, slot) in pairs(slots)
        @argcheck(!is_calibration_rule(slot),
                  ArgumentError("`$(nameof(typeof(x))).$key` holds a Calibration Rule, a `$(nameof(typeof(slot)))`, after the resolution ran, so `$(nameof(typeof(x)))` declares the slot in `calibration_slots` and resolves it nowhere. The declaration and the resolution travel together, because a rule that reads a sibling slot must be resolved after that sibling. Resolve the slot beside the declaration with `resolve_calibration_slot(x.$key, :$key, pr, pr.w, slv)`, or drop it from `calibration_slots`."))
    end
    return nothing
end
function assert_declared_calibration_resolver(x)
    slots = calibration_slots(x)
    assert_declared_calibration_resolver(x, slots)
    for slot in slots
        assert_declared_calibration_resolver(slot)
    end
    return nothing
end
function assert_declared_calibration_resolver(xs::AbstractArray{<:Union{AbstractEstimator,
                                                                        AbstractAlgorithm}})
    for x in xs
        assert_declared_calibration_resolver(x)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Names the series that a calibration rule reads, so that the rule reads the quantity that its slot owner prices.

A rule gets no portfolio, as [`resolve_calibration_slot`](@ref) states. So it cannot make the loss series of a portfolio, which exists only after the solver returns. A rule can make the series of each **column** of `pr.X`. This family names that series: the column, or the drawdown series of the column. A slot owner gives the series through the trait [`calibration_series`](@ref), and the [`CalibrationContext`](@ref) takes it to the rule.

The marker names a **quantity** and not an estimator, so each rule reads it in its own way:

  - [`HillTailDecay`](@ref) makes the series of each column and estimates its tail index.
  - [`RadialTailDecay`](@ref) cannot make a radial series of a path, because a Mahalanobis distance has no path. It whitens the rows of the drawdown sample instead.
  - The three radius rules read the per-asset dispersion of the series, which [`calibration_series_dispersion`](@ref) gives.
  - [`TailTermParity`](@ref) reads both terms of its ratio over the series.

# Related

  - [`ReturnsSeries`](@ref)
  - [`AbstractDrawdownSeries`](@ref)
  - [`calibration_series`](@ref)
  - [`calibration_series_vec`](@ref)
  - [`CalibrationContext`](@ref)
"""
abstract type AbstractCalibrationSeries <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Names a drawdown series, the quantity that a drawdown measure prices.

A drawdown is a function of the path of one series, so a rule makes it per column and never per row. The two members use different compounding of the path. They are the series that [`absolute_drawdown_vec`](@ref) and [`relative_drawdown_vec`](@ref) make.

A drawdown series is not positive, so it has **one end**. So a rule that answers per end refuses a head key under this family. The refusal is a fact about the quantity and not about the sample.

**The tail of a drawdown series depends on the record.** A drawdown is a running function of the path, so its law over a finite record is not the law of one step. So a rule that reads the shape of a series reads a different shape here. A sample with a strong drift lets the drawdown process become stationary, and its drawdown series has a **heavier** tail than its returns. A sample with a weak drift gives the range of the path over the record, and that range has a **thinner** tail than the law of one step. Both are properties of the series that the measure prices over its record. So a rule describes the sample, and not drawdowns in general.

# Related

  - [`AbstractCalibrationSeries`](@ref)
  - [`AbsoluteDrawdownSeries`](@ref)
  - [`RelativeDrawdownSeries`](@ref)
  - [`series_end_sign`](@ref)
"""
abstract type AbstractDrawdownSeries <: AbstractCalibrationSeries end
"""
$(DocStringExtensions.TYPEDEF)

Names the returns, the columns of `pr.X` with no change.

Every measure of the return distribution prices this series, and [`calibration_series`](@ref) returns it for every owner that names no other series.

# Related

  - [`AbstractCalibrationSeries`](@ref)
  - [`calibration_series`](@ref)
  - [`calibration_series_vec`](@ref)
"""
struct ReturnsSeries <: AbstractCalibrationSeries end
"""
$(DocStringExtensions.TYPEDEF)

Names the absolute drawdown series of a column, which [`absolute_drawdown_vec`](@ref) builds.

The path is the cumulative sum of the column, and the series is the distance of that path below its running peak. [`RelativisticDrawdownatRisk`](@ref) prices it. [`DrawdownatRisk`](@ref) uses the same series.

# Related

  - [`AbstractDrawdownSeries`](@ref)
  - [`RelativeDrawdownSeries`](@ref)
  - [`absolute_drawdown_vec`](@ref)
  - [`calibration_series_vec`](@ref)
"""
struct AbsoluteDrawdownSeries <: AbstractDrawdownSeries end
"""
$(DocStringExtensions.TYPEDEF)

Names the relative drawdown series of a column, which [`relative_drawdown_vec`](@ref) builds.

The path is the compounded value of the column, and the series is the fractional distance of that path below its running peak. [`RelativeRelativisticDrawdownatRisk`](@ref) prices it. [`RelativeDrawdownatRisk`](@ref) uses the same series.

# Related

  - [`AbstractDrawdownSeries`](@ref)
  - [`AbsoluteDrawdownSeries`](@ref)
  - [`relative_drawdown_vec`](@ref)
  - [`calibration_series_vec`](@ref)
"""
struct RelativeDrawdownSeries <: AbstractDrawdownSeries end
"""
    calibration_series(x)

Declares the series that `x` prices, so that a rule in one of its calibration slots reads that quantity.

The default is [`ReturnsSeries`](@ref), so a type that prices the return distribution needs no method. The two relativistic drawdown measures add a method, because they price a series that is not the sample that they hold.

This is a trait of the **slot owner** and not a field of the rule. The quantity belongs to the measure, and a rule cannot know which measure it reached. The [`CalibrationContext`](@ref) holds the norm order for the same reason. No rule holds a marker, so the answer of the owner overwrites nothing. A caller who runs a rule directly states the marker in the context.

# Arguments

  - `x`: The slot owner, usually a risk measure.

# Returns

  - `series::AbstractCalibrationSeries`: The series that the owner prices.

# Related

  - [`AbstractCalibrationSeries`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_slots`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
calibration_series(::Any) = ReturnsSeries()
"""
    calibration_series_vec(series::AbstractCalibrationSeries, x::VecNum)

Returns the univariate series that `series` names, made from one column of the sample.

A drawdown marker makes a new vector. [`ReturnsSeries`](@ref) returns the column, so the returns series allocates nothing.

The function takes one column and not the whole matrix, because a drawdown is a function of a path. It accumulates down a column and does not read across a row. A caller that needs the pool walks the columns and calls this function once for each column.

# Arguments

  - `series`: The series marker.
  - `x`: One column of the sample.

# Returns

  - `s::VecNum`: The series that the marker names.

# Related

  - [`AbstractCalibrationSeries`](@ref)
  - [`absolute_drawdown_vec`](@ref)
  - [`relative_drawdown_vec`](@ref)
  - [`hill_tail_index`](@ref)
"""
function calibration_series_vec(::ReturnsSeries, x::VecNum)
    return x
end
function calibration_series_vec(::AbsoluteDrawdownSeries, x::VecNum)
    return absolute_drawdown_vec(x)
end
function calibration_series_vec(::RelativeDrawdownSeries, x::VecNum)
    return relative_drawdown_vec(x)
end
"""
    calibration_series_matrix(series::AbstractCalibrationSeries, X::AbstractMatrix)

Returns the sample that `series` names, one series for each column of `X`.

A drawdown marker calls the array function of its convention along `dims = 1`, the dimension of the observations. [`AbsoluteDrawdownSeries`](@ref) calls [`absolute_drawdown_arr`](@ref), and [`RelativeDrawdownSeries`](@ref) calls [`relative_drawdown_arr`](@ref). Those functions hold the convention of the running peak, so the matrix form and the vector form use one definition of a drawdown. The result has the shape of `X`. A drawdown series has one entry for each observation, so no observation is lost, and the count of a tail that the caller made on `X` stays correct.

[`ReturnsSeries`](@ref) returns `X`, so the returns sample allocates nothing. A rule that walks the columns one at a time calls [`calibration_series_vec`](@ref) instead, and allocates one column and not a matrix.

# Arguments

  - `series`: The series marker.
  - `X`: Returns matrix, `T × N`.

# Returns

  - `Y::AbstractMatrix`: The sample that the marker names, `T × N`.

# Related

  - [`AbstractCalibrationSeries`](@ref)
  - [`calibration_series_vec`](@ref)
  - [`absolute_drawdown_arr`](@ref)
  - [`relative_drawdown_arr`](@ref)
  - [`radial_series_inputs`](@ref)
"""
function calibration_series_matrix(::ReturnsSeries, X::AbstractMatrix)
    return X
end
function calibration_series_matrix(::AbsoluteDrawdownSeries, X::AbstractMatrix{<:Number})
    return absolute_drawdown_arr(X; dims = 1)
end
function calibration_series_matrix(::RelativeDrawdownSeries, X::AbstractMatrix{<:Number})
    return relative_drawdown_arr(X; dims = 1)
end
"""
    calibration_series_dispersion(series::AbstractCalibrationSeries, pr::AbstractPriorResult;
                                  constant::AbstractConstantSeriesRule = PriceRatioRoundOff())

Returns the per-asset dispersion of the series that `series` names, one entry for each column of the sample.

A [`ReturnsSeries`](@ref) reads it from `pr.sigma`, as the square root of the diagonal of that matrix. When `pr` states a `horizon`, it reads the one-period image of [`one_period_moments`](@ref), because the scenarios describe one period. So the dispersion of a prior that states a shrunk or a robust covariance matrix comes from that matrix.

A drawdown series reads it from the **drawdown sample**, because a prior result states no moment of a drawdown. [`calibration_series_matrix`](@ref) makes the sample, and the dispersion is the sample standard deviation of each of its columns. [`radial_series_inputs`](@ref) reads its centre and its whitening factor from the drawdown sample for the same reason. `pr.sigma` is a moment of the returns, and no scaling of it gives a moment of a drawdown.

A constant asset has a dispersion of exactly zero in each series. The rule `constant` decides which asset is constant to round-off, with [`moving_return_mask`](@ref). So cash whose returns come from its prices is constant, and so is cash to which a shrunk covariance matrix gives a variance. The drawdown of a constant gain is zero. The drawdown of a constant loss, such as cash at a negative rate, falls on a fixed path. That path has a sample standard deviation, but the asset has no sampling error, so the method gives zero.

A radius is a distance in the space of the scenarios that the model prices, so this vector gives the radius its units. [`ConcentrationRadius`](@ref) and [`DimensionalRateRadius`](@ref) average its entries that are not zero into one scale. [`DualNormRadius`](@ref) divides it by the square root of the count that the site prices and takes a norm of the result.

# Mathematical definition

```math
\\begin{align}
\\hat{s}_{i} &= \\begin{cases}
0 & \\textrm{for a constant return}\\\\
\\sqrt{\\hat{\\mathbf{\\Sigma}}_{ii}} & \\textrm{for the returns series of any other return}\\\\
\\sqrt{\\dfrac{1}{T - 1} \\sum\\limits_{t=1}^{T} \\left(y_{ti} - \\bar{y}_{i}\\right)^{2}} & \\textrm{for any other drawdown series}
\\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:cal_s_i_series])
  - $(math_dict[:Sigma_hat_ii])
  - ``y_{ti}``: Entry ``t`` of the drawdown series of column ``i``.
  - ``\\bar{y}_{i}``: Sample mean of the drawdown series of column ``i``.
  - $(math_dict[:T])

# Arguments

  - `series`: The series that the slot owner prices.
  - `pr`: Prior result. A returns series reads its covariance matrix, and a drawdown series reads its sample.
  - $(arg_dict[:constant_series])

# Returns

  - `s::AbstractVector`: The per-asset dispersion of that series, `N × 1`.

# Related

  - [`AbstractCalibrationSeries`](@ref)
  - [`calibration_series_matrix`](@ref)
  - [`radial_series_inputs`](@ref)
  - [`ConcentrationRadius`](@ref)
  - [`DimensionalRateRadius`](@ref)
  - [`DualNormRadius`](@ref)
  - [`moving_radius_scale`](@ref)
  - [`moving_return_mask`](@ref)
"""
function calibration_series_dispersion(::ReturnsSeries, pr::AbstractPriorResult;
                                       constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    # The dispersion is that of the scenarios, which describe one period.
    s = sqrt.(LinearAlgebra.diag(one_period_moments(pr)[2]))
    return zero_constant_returns!(s, moving_return_mask(pr.X; constant = constant))
end
function calibration_series_dispersion(series::AbstractDrawdownSeries,
                                       pr::AbstractPriorResult;
                                       constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    s = vec(Statistics.std(calibration_series_matrix(series, pr.X); dims = 1))
    return zero_constant_returns!(s, moving_return_mask(pr.X; constant = constant))
end
"""
    zero_constant_returns!(s::AbstractVector, p::Option{<:AbstractVector{Bool}}) -> AbstractVector

Set each entry of `s` whose asset does not move to zero, and return `s`.

# Arguments

  - `s`: One number for each asset.
  - `p`: The mask of [`moving_return_mask`](@ref), or `nothing` when every asset moves.

# Returns

  - `s`: The argument.

# Related

  - [`calibration_series_dispersion`](@ref)
  - [`moving_return_mask`](@ref)
"""
function zero_constant_returns!(s::AbstractVector, ::Nothing)
    return s
end
function zero_constant_returns!(s::AbstractVector, p::AbstractVector{Bool})
    s[.!p] .= zero(eltype(s))
    return s
end
"""
    moving_return_mask(X::MatNum;
                       constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> Option{BitVector}

Return the mask of the columns of the returns matrix `X` that move, or `nothing` when every column moves.

The returns of cash that come from its prices differ in their last digits. [`constant_to_round_off`](@ref) decides under `constant` which column is constant to round-off.

A drawdown rule reads this mask of the returns, because the drawdown of a constant return can move. The drawdown of a constant loss, such as cash at a negative rate, falls on a fixed path. That path has a variance over the sample, but it has no sampling error and no tail. The asset is thus constant in each series.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:constant_series])

# Returns

  - `p::Option{BitVector}`: `true` for each column whose returns are not constant. `nothing` when every entry is `true`. A column that holds a `NaN` counts as one that moves.

# Related

  - [`calibration_series_dispersion`](@ref)
  - [`hill_tail_pool`](@ref)
  - [`radial_series_inputs`](@ref)
  - [`positive_variance_mask`](@ref)
"""
function moving_return_mask(X::MatNum;
                            constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    flat(x) = constant_to_round_off(x, one(eltype(X)); constant = constant)
    return any(flat, eachcol(X)) ? .!flat.(eachcol(X)) : nothing
end
"""
    moving_radius_scale(scale::Option{<:Number}, series::AbstractCalibrationSeries,
                        pr::AbstractPriorResult;
                        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> Tuple{Integer, Number}

Returns the dimension and the scale of an ambiguity radius over the columns of the series that move.

A constant asset, such as cash, has a dispersion of exactly zero. Each scenario holds the same value of it, so it is not a dimension of the ball. A count that holds it changes the quantile or the rate of the radius, and an average that holds it makes the scale too small. The radius of a universe with cash is thus the radius of the universe without it.

The series decides which columns move. The drawdown series of an asset that never falls is constant, although its returns move. An asset with a constant return does not move in any series.

# Algorithm

 1. Take the dispersion `s` of each column with [`calibration_series_dispersion`](@ref).
 2. Count the entries of `s` that are not zero, giving `N`.
 3. When `N` is zero, return `(1, 0)`. The sample supports one measure alone, so the radius is zero, also for a stated `scale`. The dimension of one only keeps the quantile and the rate defined.
 4. Otherwise return `N` with `scale`, or with the sum of `s` divided by `N` when `scale` is `nothing`.

# Arguments

  - `scale`: The scale that the rule states, or `nothing` to average the dispersion.
  - `series`: The series that the rule reads.
  - `pr`: Prior result. A returns series reads its covariance matrix, and a drawdown series reads its sample.
  - $(arg_dict[:constant_series])

# Returns

  - `(N, scale)::Tuple`: The number of columns that move, and the scale of the radius.

# Related

  - [`ConcentrationRadius`](@ref)
  - [`DimensionalRateRadius`](@ref)
  - [`calibration_series_dispersion`](@ref)
  - [`ucs_dimension`](@ref)
"""
function moving_radius_scale(scale::Option{<:Number}, series::AbstractCalibrationSeries,
                             pr::AbstractPriorResult;
                             constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    s = calibration_series_dispersion(series, pr; constant = constant)
    N = count(!iszero, s)
    scale = isnothing(scale) ? sum(s) / max(N, 1) : scale
    return iszero(N) ? (1, zero(scale)) : (N, scale)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the facts that a calibration site knows and the key of the slot does not give, from [`resolve_calibration_slot`](@ref) into the rule that it runs.

The site runs a rule as `alg(key, pr, w, slv, ctx)`. `key` names the **slot** and not the quantity. For example, [`RelativisticValueatRisk`](@ref) and [`RelativisticDrawdownatRisk`](@ref) both use `:kappa`, and they price different series. So the quantities below are properties of the site and not of the key, and the site states them in this type.

| Field    | The site that states it                                                       | The rules that read it                                                                                                                                                 |
|:-------- |:----------------------------------------------------------------------------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `alpha`  | the slot owner, off a **sibling slot** it resolved first                      | [`EntropyBudget`](@ref), [`HillTailDecay`](@ref), [`RadialTailDecay`](@ref), [`TailTermParity`](@ref)                                                                  |
| `series` | the slot owner, through [`calibration_series`](@ref)                          | [`HillTailDecay`](@ref), [`RadialTailDecay`](@ref), [`ConcentrationRadius`](@ref), [`DimensionalRateRadius`](@ref), [`DualNormRadius`](@ref), [`TailTermParity`](@ref) |
| `p`      | the constraint or the penalty the quantity stands in                          | a [`CountOf`](@ref) or a [`FractionOf`](@ref) through [`resolve_calibration_slot`](@ref), [`DualNormRadius`](@ref)                                                     |
| `cs`     | a [`CrossSectionalFactorPrior`](@ref), after the split of its Return Forecast | [`PrecisionBlend`](@ref), [`SteinShrinkage`](@ref), [`ForecastCalibrationSlope`](@ref)                                                                                 |
| `n`      | a site that prices the empirical measure of its own rows                      | [`ConcentrationRadius`](@ref), [`RateRadius`](@ref), [`DimensionalRateRadius`](@ref), [`DualNormRadius`](@ref)                                                         |

**`p` also names the family of a [`CountOf`](@ref) or a [`FractionOf`](@ref).** The pair is one occupant of two families. In a significance slot it states a part of the scenarios in the tail, and in a norm-ceiling slot it states the effective assets that the ceiling keeps. Every norm-ceiling site states the order `p` of its ceiling, and no significance site states one. So [`resolve_calibration_slot`](@ref) reads the family off `p`, the order that a ceiling reads anyway.

**No rule has a field for these quantities.** Each one belongs to the site, and a rule cannot know which site it reached. So a site overwrites no value of the rule, and no precedence between the two is necessary. A caller who runs a rule outside a measure builds the context that the site builds. That context is the only place where these quantities are written.

**Only the Cross-Sectional Factor Prior states `cs`.** Its Spanned Shrinkage `lambda` and its Orthogonal Forecast Scale `c` resolve inside [`prior`](@ref), after the prior splits the Return Forecast and before it makes the mean. The prior states `cs = (; g, ap, csfm, hist, cre)`. These are the spanned coefficients `g`, the unscaled orthogonal part `ap`, the factor-model block `csfm`, the Return Forecast history `hist` and the Cross-Sectional Regression Estimator `cre` of the prior. The block holds the idiosyncratic variance history `vs` and the regression weights `rw`, so a rule reads them from `csfm`. The block holds a zero `b` and no Return Forecast, because the scale is not resolved yet.

**The site states `n` because two sites price two different counts.** A distributionally robust measure centres its Wasserstein ball on the empirical measure of the rows of `pr.X` that its programme holds, weighted by its observation weights. The concentration bound of a radius is a statement about that measure, so its count is the count of those rows, which [`scenario_sample_size`](@ref) gives. A regularisation penalty prices the error of `pr.mu`, and that error decreases with the observations behind the moments, which [`effective_sample_size`](@ref) gives. The two counts differ under a Scenario Cap, which fits the moments over every observation and holds fewer rows. `key` cannot tell the rule which count it prices, so the site states it. A site that states no `n` prices the moments, and a rule then reads [`effective_sample_size`](@ref).

The default is the context of a site that states nothing. It has no sibling significance level, no norm order, no `cs` and no count. Its series is the [`ReturnsSeries`](@ref) that [`calibration_series`](@ref) returns for every owner that names no other series. A rule that needs a field that the default leaves at `nothing` refuses, and its message names that field.

**`alpha` is available only because the slots of one owner resolve in an order.** A deformation rule reads the significance level of a sibling slot. So the [`resolve_deferred_quantities`](@ref) method of the owner resolves `alpha` first, and puts the number in the context of the slot that reads it. No derivation can find that order, so each type writes its own resolution.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CalibrationContext(;
        alpha::Option{<:Number} = nothing,
        series::AbstractCalibrationSeries = ReturnsSeries(),
        p::Option{<:Number} = nothing,
        cs::Option{<:NamedTuple} = nothing,
        n::Option{<:Number} = nothing
    ) -> CalibrationContext

Keywords correspond to the fields of the struct. The default of each field is the value that a site that states nothing gives.

# Related

  - [`resolve_calibration_slot`](@ref)
  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`AbstractCalibrationSeries`](@ref)
  - [`calibration_series`](@ref)
  - [`calibration_slots`](@ref)
  - [`ReturnsSeries`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
@concrete struct CalibrationContext <: AbstractResult
    """
    $(field_dict[:cal_ctx_alpha])
    """
    alpha
    """
    $(field_dict[:cal_ctx_series])
    """
    series
    """
    $(field_dict[:cal_ctx_p])
    """
    p
    """
    $(field_dict[:cal_ctx_cs])
    """
    cs
    """
    $(field_dict[:cal_ctx_n])
    """
    n
    function CalibrationContext(alpha::Option{<:Number}, series::AbstractCalibrationSeries,
                                p::Option{<:Number}, cs::Option{<:NamedTuple},
                                n::Option{<:Number})
        return new{typeof(alpha), typeof(series), typeof(p), typeof(cs), typeof(n)}(alpha,
                                                                                    series,
                                                                                    p, cs,
                                                                                    n)
    end
end
function CalibrationContext(; alpha::Option{<:Number} = nothing,
                            series::AbstractCalibrationSeries = ReturnsSeries(),
                            p::Option{<:Number} = nothing,
                            cs::Option{<:NamedTuple} = nothing,
                            n::Option{<:Number} = nothing)
    return CalibrationContext(alpha, series, p, cs, n)
end
"""
    resolve_calibration_slot(slot, key::Symbol, pr::AbstractPriorResult, w, slv = nothing,
                             ctx::CalibrationContext = CalibrationContext())

Resolves one calibration slot against the prior result `pr`, the effective observation weights `w`, the effective solver `slv` and the context `ctx` of the site, and returns a plain number.

The function calls a rule in a slot as `alg(key, pr, w, slv, ctx)`. So a callable rule and a plain function are the same here. It returns every other occupant, such as a stated number, unchanged.

A rule gets no portfolio. A prior result holds no portfolio weight vector, so no rule can measure the loss series of a portfolio. A rule can measure the series of each **column** of the sample, and `ctx.series` tells it which series the slot owner prices. A rule gets the solver on both routes that resolve a measure, so it can solve a model of its own:

  - On the [`factory`](@ref) route, [`@propagatable`](@ref) runs the `@cprop` selection before the resolution, so the struct holds the solver.
  - On the `JuMP` route, no selection runs. [`set_risk_constraints!`](@ref) passes the solver to [`resolve_deferred_quantities`](@ref), and the owner selects it as `sel(x.slv, slv)`.

**The context holds all the facts of the site, and this function rebuilds nothing.** `key` names the slot and not the quantity. So a rule reads from `ctx` the shape of a series, the significance level of a sibling slot, the norm order of its constraint, or the count of the scenarios that the site prices. No rule has a field for these facts, so the function rebuilds no occupant and overwrites nothing that a caller stated. [`CalibrationContext`](@ref) states which rule reads which field.

**This function checks the value of a ceiling rule and of a radius rule, and of no other family.** [`AbstractNormCeilingCalibrationAlgorithm`](@ref) and [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref) share one method. It checks the number that the rule returned under the `key` of the slot. A ceiling must be positive, and [`assert_nonempty_gt0_finite_val`](@ref) checks it. A radius can also be zero, and [`assert_nonempty_nonneg_finite_val`](@ref) checks it. Both quantities reach a JuMP model from a field of [`JuMPOptimiser`](@ref): the ceiling from `l2c` and `linfc`, and the radius from `l1` and `linf`. No term is rebuilt on that route, so the check here is the first one, and it names the slot. The three other families are only in slots that their owner rebuilds. The rebuild runs the constructor of the owner on the calibrated number, and that constructor checks the range. Only the calibrated path pays for the check, because a stated number takes the first method.

**The site checks a rule that is a plain function.** A function has no family, so no method here can know the quantity that it computes. The stage 2 of the constraint block, [`resolve_constraint_block`](@ref), is the one site that reads a calibrated number and rebuilds no term. After the resolution, it checks the range of each of its four norm slots, whatever occupant gave the number.

This function is the counterpart of [`resolve_slot`](@ref). It is a second function, and not a wider method of the first, for two reasons. The body of `resolve_slot` is `deferred_quantity(fit_deferred_quantity(dq, pr), key)`, a fit and then an extraction, and a rule fits nothing. Also, `resolve_slot` takes neither `w` nor `slv`, and a rule needs both. So the rule families are **not** members of the [`DeferredQuantity`](@ref) union.

The caller computes `w` as `sel(r.w, pr.w)`, and passes it with the `slv` of the measure. A parent that has no observation weights passes `pr.w`. A parent that has no solver leaves `slv` at its default.

**A [`TimeDependent`](@ref) reaches the estimator that holds the slot, and does not go further.** A schedule changes a *field of an estimator*, and [`update_time_dependent_fields`](@ref) applies it before the fit of a prior. A rule is always in a slot of an estimator, so a schedule replaces that estimator. If the estimator is a [`JuMPOptimiser`](@ref), its four norm fields can each have a schedule, and the schedule selects a rule for each fold. If the estimator is a risk measure, the bound of the slot admits no schedule. The caller then changes the whole measure through the risk-measure field of the optimiser, which can have a schedule. On both routes the selection runs first, and the rule then resolves against the prior of the selected period. So a rule needs no schedule of its own. A schedule in a rule names a fold that the rule cannot see, and it repeats the schedule of the estimator.

# Algorithm

 1. Return `slot` unchanged when [`is_calibration_rule`](@ref) returns `false` for it. A stated number takes this branch.
 2. Call the rule as `slot(key, pr, w, slv, ctx)`, and return the number that it gives.
 3. A norm-ceiling rule or an ambiguity-radius rule takes a more specific method. That method checks the number before it returns it.

# Arguments

  - `slot`: The occupant of the slot: a number or a rule.
  - `key`: Name of the slot that the call resolves.
  - `pr`: Prior result that the rule reads.
  - `w`: Effective observation weights, or `nothing`.
  - `slv`: Effective solver, or `nothing` when the measure has none.
  - `ctx`: The facts that the site knows and `key` does not give, as a [`CalibrationContext`](@ref). The default has no sibling significance level, no norm order, and the returns series.

# Validation

  - A norm-ceiling rule must return a number that is `> 0` and finite, and an ambiguity-radius rule a number that is `>= 0` and finite. [`assert_nonempty_gt0_finite_val`](@ref) and [`assert_nonempty_nonneg_finite_val`](@ref) check it under `key`. The function returns every other occupant with no check, and the owner of its slot checks the range when it rebuilds.

# Returns

  - `val::Number`: The calibrated quantity, or the stated value unchanged.

# Related

  - [`AbstractCalibrationAlgorithm`](@ref)
  - [`CalibrationContext`](@ref)
  - [`calibration_slots`](@ref)
  - [`is_calibration_rule`](@ref)
  - [`Num_SigCal`](@ref)
  - [`resolve_slot`](@ref)
  - [`assert_nonempty_gt0_finite_val`](@ref)
  - [`assert_nonempty_nonneg_finite_val`](@ref)
"""
function resolve_calibration_slot(slot, key::Symbol, pr::AbstractPriorResult, w,
                                  slv = nothing,
                                  ctx::CalibrationContext = CalibrationContext())
    return is_calibration_rule(slot) ? slot(key, pr, w, slv, ctx) : slot
end
"""
    effective_sample_size(pr::AbstractPriorResult, w::Option{<:ObsWeights})

Returns the number of observations behind the moments of `pr`, weighted by `w`.

A calibration rule that prices the sample size of the moments divides by this count, so those rules use one definition of it. The function reads three sources in order, and the first that gives a count wins:

 1. With weights, it is the effective sample size of [kish1965](@cite). That is the number of equally weighted observations that gives the precision of the weighted sample. `StatsBase.FrequencyWeights` count replicated observations, so their count is their sum.
 2. With no weights, it is the count that the result **states** in `eoc`, when the result has no weights of its own. It is the smaller of the counts of the mean and of the covariance, because a rule does not know which moment it prices, and the sample is worth no more than its less informed moment. A Scenario Cap states there the number of observations over which it fitted the moments, and a weighted estimator of an [`EmpiricalPrior`](@ref) states the count of its weights. An entry of `nothing` is the row count of `pr.X`.
 3. Otherwise, it is the row count of `pr.X`, which is then the sample.

With no weights, the count has the type of [`prior_row_count`](@ref), so its type does not depend on which source gives it. With weights, it has the type of the sum of the weights.

This function does not read an `eoc` that is next to a `w`. The weights `w` bind that `eoc`, because a pooling prior refits its moments under them. So a rule that reads no weights reads no count of them either. The function never reads `ens`, which is a diagnostic of `w`.

A rule that prices a property of the scenarios of the measure does not read this count. A [`CountOf`](@ref) in a significance slot, [`RateSignificance`](@ref) and [`EntropyBudget`](@ref) read the rows that the measure holds when no weights are stated. With weights, [`EntropyBudget`](@ref) reads the count of [`replicated_observation_count`](@ref).

A distributionally robust measure states the count of its rows, from [`scenario_sample_size`](@ref), in the `n` of its [`CalibrationContext`](@ref), and a radius rule reads that count in place of this one.

The function reads the weights through [`get_observation_weights`](@ref), so it accepts all of the [`ObsWeights`](@ref) union that the `w` field of a rule admits. An [`AbstractDynamicWeights`](@ref) that has no method for a column of the sample raises [`ObservationWeightsError`](@ref), which names the two signatures to write.

# Mathematical definition

```math
T_{e} = \\begin{cases}
\\sum\\limits_{t=1}^{T} w_{t} & \\textrm{if } w \\textrm{ counts observations}\\\\
\\dfrac{\\left(\\sum\\limits_{t=1}^{T} w_{t}\\right)^{2}}{\\sum\\limits_{t=1}^{T} w_{t}^{2}} & \\textrm{if } w \\textrm{ is any other weight vector}\\\\
\\min\\left(T_{\\mu},\\, T_{\\Sigma}\\right) & \\textrm{if } w \\textrm{ is } \\texttt{nothing} \\textrm{ and the result states no weighting}\\\\
T & \\textrm{otherwise}
\\end{cases}\\,.
```

Where:

  - $(math_dict[:T])
  - $(math_dict[:cal_T_e])
  - $(math_dict[:w_t_obs])
  - ``T_{\\mu}``, ``T_{\\Sigma}``: The effective numbers of observations of the mean and of the covariance that the result states in `eoc`. An entry of `nothing` is ``T``.

# Algorithm

 1. Resolve `w` against the first column of `pr.X` through [`fit_observation_weights`](@ref), which gives `ws`.
 2. When `ws` is not `nothing`, return its count, through [`observation_weight_count`](@ref): the sum of frequency weights, and the count of Kish for every other type.
 3. Otherwise, return [`stated_sample_size`](@ref) of the `w` and the `eoc` of the result, and of its [`prior_row_count`](@ref). That is the smaller of the counts of the mean and of the covariance when the result has no `pr.w`, and the row count of `pr.X` otherwise.

# Arguments

  - `pr`: Prior result from which the function reads the sample length.
  - `w`: Effective observation weights, or `nothing`.

# Validation

  - `w` resolves through [`get_observation_weights`](@ref). That function raises [`ObservationWeightsError`](@ref) for an [`AbstractDynamicWeights`](@ref) that has no method for a column of `pr.X`.
  - The resolved weights have an entry above zero. Weights with none count no observation, so [`fit_observation_weights`](@ref) raises a [`SingularFitError`](@ref), and a solve over the rule falls back.

# Returns

  - `T_e::Number`: The effective sample size.

# Related

  - [`get_observation_weights`](@ref)
  - [`stated_sample_size`](@ref)
  - [`observation_weight_count`](@ref)
  - [`ObsWeights`](@ref)
  - [`scenario_sample_size`](@ref): the count of the rows that a measure prices.
  - [`resolve_calibration_slot`](@ref): a [`CountOf`](@ref) in a significance slot reads this count only when observation weights are stated.
  - [`ConcentrationRadius`](@ref): reads this count when the site states no `n`.
  - [`RateRadius`](@ref)
  - [`DimensionalRateRadius`](@ref)
  - [`DualNormRadius`](@ref)

# References

  - $(ref_dict[:kish1965]) Whole book. $(ref_dict[:no_original_source])
"""
function effective_sample_size(pr::AbstractPriorResult, w::Option{<:ObsWeights})
    ws = fit_observation_weights(w, view(pr.X, :, 1))
    return if isnothing(ws)
        stated_sample_size(pr.w, pr.eoc, prior_row_count(pr))
    else
        observation_weight_count(ws, size(pr.X, 1))
    end
end
"""
    stated_sample_size(::Nothing, eoc::Tuple, T::Real)
    stated_sample_size(w, eoc, T::Real)

Returns the count that a Prior Result states in `eoc` next to no weights, and its row count `T` otherwise.

It is the branch of [`effective_sample_size`](@ref) for no weights, and it dispatches on the `w` of the result. With no `w`, the count is the smaller of the counts of the mean and of the covariance, `eoc[1]` and `eoc[2]`. An entry of `nothing` is `T`. Each method returns the type of `T`.

A Scenario Cap writes in `eoc` the number of observations behind its moments, and a weighted estimator the count of its weights. The weights `w` bind an `eoc` next to them, and a read with no weights does not take it. A result that states no count holds its sample in its rows.

# Arguments

  - `w`: The observation weights of the result, or `nothing`.
  - `eoc`: The counts that the result states. A [`HighOrderPrior`](@ref) states four, and the function reads the first two.
  - `T`: The number of rows of the result, from [`prior_row_count`](@ref).

# Returns

  - `T::Number`: The smaller count of the mean and the covariance when the result has no `w`, and `T` otherwise.

# Related

  - [`effective_sample_size`](@ref)
  - [`moment_observation_count`](@ref)
  - [`prior_row_count`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function stated_sample_size(::Nothing, eoc::Tuple, T::Real)
    return oftype(T, min(something(eoc[1], T), something(eoc[2], T)))
end
function stated_sample_size(::Any, ::Any, T::Real)
    return T
end
"""
    scenario_sample_size(pr::AbstractPriorResult, w::Option{<:ObsWeights})

Returns the count of the empirical measure of the rows that `pr` holds, weighted by `w`.

A risk measure prices the rows of `pr.X`, and not the observations behind the moments. With weights, the measure is the weighted empirical measure of those rows, and the count is the one of [`effective_sample_size`](@ref). It is the sum of frequency weights, and the effective sample size of [kish1965](@cite) for every other type. With no weights, the measure gives each row the same mass, so the count is the row count of `pr.X`.

The two counts differ under a Scenario Cap, and under a weighted estimator of the moments. A cap fits the moments over every observation, states that number in `eoc`, and holds fewer rows. [`effective_sample_size`](@ref) reads `eoc` there, and this function reads the rows. The `eoc` of an entropy-pooling prior is next to a `w`, so neither count reads it.

The function resolves `w` through [`get_observation_weights`](@ref), as the programme of a measure does. So an [`AbstractDynamicWeights`](@ref) that resolves to `nothing` gives the row count, which is the count of the measure that the programme then prices.

# Mathematical definition

```math
T_{n} = \\begin{cases}
\\sum\\limits_{t=1}^{T} w_{t} & \\textrm{if } w \\textrm{ counts observations}\\\\
\\dfrac{\\left(\\sum\\limits_{t=1}^{T} w_{t}\\right)^{2}}{\\sum\\limits_{t=1}^{T} w_{t}^{2}} & \\textrm{if } w \\textrm{ is any other weight vector}\\\\
T & \\textrm{otherwise}
\\end{cases}\\,.
```

Where:

  - $(math_dict[:T]) It is the row count of the sample that the result holds.
  - $(math_dict[:w_t_obs])
  - $(math_dict[:cal_T_n])

# Algorithm

 1. Resolve `w` against the first column of `pr.X` through [`get_observation_weights`](@ref), which gives `ws`.
 2. When `ws` is `nothing`, return `size(pr.X, 1)`.
 3. Otherwise, return the count of `ws`, through [`effective_sample_size`](@ref). That function raises a [`SingularFitError`](@ref) for weights with no entry above zero.

# Arguments

  - `pr`: Prior result whose rows the measure prices.
  - `w`: Effective observation weights, or `nothing`.

# Returns

  - `T_n::Number`: The count of the scenarios.

# Related

  - [`effective_sample_size`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`CalibrationContext`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)

# References

  - $(ref_dict[:kish1965]) Whole book. $(ref_dict[:no_original_source])
"""
function scenario_sample_size(pr::AbstractPriorResult, w::Option{<:ObsWeights})
    ws = get_observation_weights(w, view(pr.X, :, 1))
    return isnothing(ws) ? size(pr.X, 1) : effective_sample_size(pr, ws)
end
"""
$(DocStringExtensions.TYPEDEF)

Computes a significance level that decreases with the square root of the sample length.

The tail probability is `c / sqrt(T)`, so the expected count of the tail is `c * sqrt(T)`. The count increases with the sample, but more slowly than the sample. The error of a sample mean decreases at the same rate. So a longer sample moves the tail further out and also puts more scenarios in it. `alpha = CountOf(n)` keeps the count fixed, through [`resolve_calibration_slot`](@ref).

**`T` is the count of the scenarios that the measure prices, as for a [`CountOf`](@ref) in the slot.** The tail is a set of the rows of `pr.X`, so the expected count of the tail is `c * sqrt(T)` only when `T` counts those rows. That is [`scenario_sample_size`](@ref): the row count of `pr.X` when no observation weights are stated, and the effective sample size of the weights otherwise. Under a Scenario Cap, the rows are fewer than the observations behind the moments, and the rule reads the rows. A read of the count in `eoc` there gave a tail of `sqrt(5)` times fewer scenarios than `c * sqrt(T)`, for `max_scenarios = 250` over 1250 observations.

The rule does not check the range of its value, for the reason that [`resolve_calibration_slot`](@ref) states.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RateSignificance(;
        c::Number = 1
    ) -> RateSignificance

Keywords correspond to the fields of the struct. The default `c = 1` gives the rate ``1/\\sqrt{T}``.

## Validation

  - `c > 0` and finite.

# Related

  - [`AbstractSignificanceCalibrationAlgorithm`](@ref)
  - [`Num_SigCal`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
@concrete struct RateSignificance <: AbstractSignificanceCalibrationAlgorithm
    """
    $(field_dict[:cal_c])
    """
    c
    function RateSignificance(c::Number)
        assert_nonempty_gt0_finite_val(c, :c)
        return new{typeof(c)}(c)
    end
end
function RateSignificance(; c::Number = 1)
    return RateSignificance(c)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the significance level at the square-root rate of the sample of `pr`.

# Mathematical definition

```math
\\begin{align}
\\alpha &= \\frac{c}{\\sqrt{T_{n}}}\\,,\\\\
T_{n} &= \\begin{cases}
\\sum\\limits_{t=1}^{T} w_{t} & \\textrm{if } w \\textrm{ counts observations}\\\\
\\dfrac{\\left(\\sum\\limits_{t=1}^{T} w_{t}\\right)^{2}}{\\sum\\limits_{t=1}^{T} w_{t}^{2}} & \\textrm{if } w \\textrm{ is any other weight vector}\\\\
T & \\textrm{otherwise}
\\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:alpha_rm])
  - ``c``: Rate coefficient.
  - $(math_dict[:cal_T_n])
  - $(math_dict[:T]) It is the row count of the sample that the result holds.
  - $(math_dict[:w_t_obs])

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that the call resolves. The rate is the same for every key.
  - `pr`: Prior result from which the rule reads the sample length.
  - `w`: Effective observation weights, or `nothing`.
  - `slv`: Effective solver. This rule needs none.
  - `ctx`: The [`CalibrationContext`](@ref) of the site. This rule reads no field of it.

# Validation

  - ``\\alpha < 1``, so the window holds more than ``c^{2}`` scenarios. A [`NoInvestableAssetError`](@ref) is thrown otherwise, so a solve over a short window falls back.

# Returns

  - `alpha::Number`: The significance level.

# Related

  - [`RateSignificance`](@ref)
  - [`scenario_sample_size`](@ref)
  - [`resolve_calibration_slot`](@ref)
"""
function (alg::RateSignificance)(key::Symbol, pr::AbstractPriorResult, w, ::Any,
                                 ::CalibrationContext)
    n = scenario_sample_size(pr, w)
    alpha = alg.c / sqrt(n)
    # A window of `c^2` scenarios or fewer gives no tail, and a longer one gives one, so the
    # solve falls back (#2741).
    @argcheck(alpha < one(alpha),
              NoInvestableAssetError("`RateSignificance` gives `$key` the level $alpha = $(alg.c) / sqrt($n), which is not below one, because the window holds $n scenarios. The rule needs more than $(alg.c^2) of them. Lengthen the window, or lower `c`."))
    return alpha
end
"""
$(DocStringExtensions.TYPEDEF)

Computes the Kaniadakis deformation parameter that makes a relativistic measure spend a stated entropy budget.

[`set_relativistic_risk_constraints!`](@ref) multiplies its dual variable by `kappa_log(inv(alpha * T), kappa)`, where `T` is the number of observations of the sample of the measure, from [`replicated_observation_count`](@ref). That number is the row count of the sample, or the sum of the weights for `StatsBase.FrequencyWeights`. So that coefficient is the price that the model pays for the deformation, and `target` states it. The rule returns the ``\\kappa`` that gives it.

A stated `kappa` fixes the shape of the deformation and lets the price change with the sample. This rule fixes the price and lets the shape change. The Kaniadakis logarithm is Equation 63 of [kaniadakis2001](@cite).

The rule reads its sibling `alpha` from `ctx.alpha`. So the resolution method of the owner resolves `alpha` first and puts the number in the context of the slot that reads it. A caller who runs the rule outside a measure states `alpha` in the context.

The coefficient is monotone in ``\\kappa``, and the rule inverts it by bisection over ``(0, 1)``. Let ``l = \\ln(u)``. The coefficient is ``l \\sinh(\\kappa l) / (\\kappa l)``, and ``\\sinh(x)/x`` increases with ``|x|``. So the coefficient moves once from ``l`` at ``\\kappa \\to 0`` to ``\\sinh(l)`` at ``\\kappa = 1``. The function ``\\sinh(x)/x`` has no elementary inverse, so the rule runs a fixed sequence of 64 halvings.

The band that the coefficient reaches changes with the sample, and the rule refuses a target outside the band when the fold runs. This check does not limit the range of the value that the rule returns. The constructor of the slot owner does that, as it does for the two significance rules. The check states that the equation has a root. With no check, a target outside the band stops the bisection at an end of the interval. That ``\\kappa`` is inside the range that the slot owner accepts, but it does not give the target.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    EntropyBudget(;
        target::Option{<:Number} = nothing
    ) -> EntropyBudget

Keywords correspond to the fields of the struct. No default of `target` is useful, because the band of the target changes with the sample. So the default is `nothing`, which is not a budget, and the constructor refuses `EntropyBudget()`. The message names the budget and tells why the rule needs it. The keyword admits `nothing` only for this refusal, and the field never holds it.

## Validation

  - `target` is stated, else an `ArgumentError`.
  - `target` is finite. The band of the target changes with the sample, so the rule checks the band when it runs, and not here.

# Related

  - [`AbstractDeformationCalibrationAlgorithm`](@ref)
  - [`CalibrationContext`](@ref)
  - [`Num_DefCal`](@ref)
  - [`HillTailDecay`](@ref)
  - [`kappa_log`](@ref)
  - [`RadialTailDecay`](@ref)
  - [`RRM`](@ref)

# References

  - $(ref_dict[:kaniadakis2001]) Equation 63.
"""
@concrete struct EntropyBudget <: AbstractDeformationCalibrationAlgorithm
    """
    $(field_dict[:cal_target])
    """
    target
    function EntropyBudget(target::Number)
        assert_nonempty_finite_val(target, :target)
        return new{typeof(target)}(target)
    end
    #! The refusal of `nothing` is an inner method, so `EntropyBudget(nothing)` and a lens
    #! write of `nothing` reach it and not the generic positional constructor of `@concrete`.
    function EntropyBudget(::Nothing)
        return throw(ArgumentError("`EntropyBudget` states no default for `target`, the value of the Kaniadakis logarithm the measure is to spend. The band that value must lie in moves with the sample, so no default states anything and the rule asks for one: `EntropyBudget(; target = -1.3)`. `HillTailDecay` and `RadialTailDecay` are the rules of this family that read the tail of the sample instead, and both construct bare."))
    end
end
function EntropyBudget(; target::Option{<:Number} = nothing)
    return EntropyBudget(target)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the deformation parameter whose Kaniadakis logarithm gives `alg.target` on the sample of `pr`.

# Mathematical definition

```math
\\begin{align}
u &= \\frac{1}{\\alpha T}\\,,\\\\
\\ln_{\\kappa}(u) &= \\frac{u^{\\kappa} - u^{-\\kappa}}{2 \\kappa}\\,,\\\\
\\kappa &: \\ln_{\\kappa}(u) = \\tau\\,, \\quad \\kappa \\in (0,\\, 1)\\,.
\\end{align}
```

Where:

  - $(math_dict[:kappa_rm])
  - ``\\tau``: Target value of the Kaniadakis logarithm.
  - ``u``: Argument of the Kaniadakis logarithm, the reciprocal of the expected count of the tail.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T]) It is the row count of the sample of the measure, and under a Scenario Cap it is the count of the rows that the result holds. With `StatsBase.FrequencyWeights` it is the sum of the weights.

# Algorithm

 1. Resolve `w` against the first column of `pr.X` with [`get_observation_weights`](@ref), and read the sample length `T` with [`replicated_observation_count`](@ref). It is the count with which the model of the measure forms its coefficient.
 2. Make the argument `u = inv(ctx.alpha * T)` and its natural logarithm `l = log(u)`.
 3. Make the band `(lo_b, hi_b)` as the ordered pair of `l` and `(u - inv(u)) / 2`. These are the values of the Kaniadakis logarithm at the two ends of ``\\kappa \\in (0,\\, 1)``. `# Validation` states the refusal of this band.
 4. Normalise the target as `target = alg.target / l`. The normalised coefficient increases once from `1`, so one comparison serves both signs of `l`, and the bisection needs no branch for the sign.
 5. Set the bracket of the answer to `lo = 0` and `hi = 1`.
 6. Halve the bracket 64 times. Each time, take the midpoint `kappa`. Set `lo` to it when `kappa_log(u, kappa) / l` is below `target`, and set `hi` to it otherwise. After 64 halvings, the bracket is smaller than the resolution of a `Float64`.
 7. Return the midpoint of the last bracket.

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that the call resolves. The budget is the same for every key.
  - `pr`: Prior result from which the rule reads the sample length.
  - `w`: Effective observation weights, or `nothing`. The coefficient of the model counts observations, so the rule reads the sum of frequency weights. It reads no other type of weights.
  - `slv`: Effective solver. This rule needs none, because the inversion is scalar.
  - `ctx`: The [`CalibrationContext`](@ref) of the site. `ctx.alpha` is the sibling significance level, and it must hold a number.

# Validation

  - `ctx.alpha` must not be `nothing`.
  - `w` resolves through [`get_observation_weights`](@ref). That function raises [`ObservationWeightsError`](@ref) for an [`AbstractDynamicWeights`](@ref) that has no method for a column of `pr.X`.
  - `alg.target` must be strictly between ``\\ln(u)`` and ``\\sinh(\\ln(u))``, which is the band of the coefficient over ``\\kappa \\in (0,\\, 1)``. The band moves with `T`, so a target outside it raises a [`SingularFitError`](@ref), and a solve over the rule falls back.

# Returns

  - `kappa::Number`: The deformation parameter.

# Related

  - [`EntropyBudget`](@ref)
  - [`CalibrationContext`](@ref)
  - [`kappa_log`](@ref)
  - [`replicated_observation_count`](@ref)
  - [`resolve_calibration_slot`](@ref)

# References

  - $(ref_dict[:kaniadakis2001]) Equation 63.
"""
function (alg::EntropyBudget)(::Symbol, pr::AbstractPriorResult, w, ::Any,
                              ctx::CalibrationContext)
    @argcheck(!isnothing(ctx.alpha),
              IsNothingError("`CalibrationContext.alpha` is `nothing`, so `EntropyBudget` cannot form `inv(alpha * T)`. The sibling `alpha` reaches the rule in the context the slot owner builds, after it resolves `alpha`. State `alpha` in the context to run the rule outside a measure."))
    T = replicated_observation_count(get_observation_weights(w, view(pr.X, :, 1)),
                                     size(pr.X, 1))
    u = inv(ctx.alpha * T)
    l = log(u)
    lo_b, hi_b = minmax(l, (u - inv(u)) / 2)
    @argcheck(lo_b < alg.target < hi_b,
              SingularFitError("`EntropyBudget.target` is $(alg.target), and it must lie in ($lo_b, $hi_b), the band that `kappa_log(inv(alpha * T), kappa)` reaches over `kappa` in (0, 1) at `alpha = $(ctx.alpha)` and `T = $T`. No deformation parameter meets a target outside it, so the rule has nothing to return. The band moves with the sample, so a target that suits one fold need not suit another."))
    target = alg.target / l
    lo = zero(target)
    hi = one(target)
    # The normalised coefficient rises once from `1` to `sinh(l) / l` over `(0, 1)`, so one
    # comparison carries both signs of `l` and the sweep needs no sign branch. Sixty-four
    # halvings take the bracket below the resolution of a `Float64`.
    for _ in 1:64
        kappa = (lo + hi) / 2
        if kappa_log(u, kappa) / l < target
            lo = kappa
        else
            hi = kappa
        end
    end
    return (lo + hi) / 2
end
"""
    hill_tail_pool(series::AbstractCalibrationSeries, X::MatNum, s::Integer;
                   constant::AbstractConstantSeriesRule = PriceRatioRoundOff()) -> Vector

Returns the pool of standardised values of the columns of `X` that move, signed so that the end `s` is its lower tail.

`series` names the series of each column, and [`calibration_series_vec`](@ref) makes it. The function centres each series and divides it by its sample standard deviation. A drawdown series has one entry for each observation, so each column adds `T` values under every marker.

A constant series has no dispersion, so it has no standardised value and no tail. The pool leaves it out. The drawdown of a constant loss moves, but on a fixed path that has no tail. The pool therefore leaves out each column whose return is constant to round-off, also under a drawdown marker. A constant asset, such as cash, changes neither the pool nor the count that a rule takes from its length. The pool of a sample with only constant assets is empty.

The pool has the element type of `X`. A rule reads `pr.X` from an [`AbstractPriorResult`](@ref), whose field types no signature states, and this function is the boundary where the type becomes concrete.

# Algorithm

 1. Make the series of each column of `X` whose return moves with [`calibration_series_vec`](@ref), and collect them into `cols`. [`moving_return_mask`](@ref) gives these columns.
 2. Remove from `cols` each series that [`constant_row`](@ref) finds constant.
 3. Make `pool` with `T` rows and one column for each series of `cols`.
 4. Take the sample mean `mu` and the sample standard deviation of each series `col`. Write `-s * (v - mu)`, divided by that deviation, into the column of `pool` for each value `v` of `col`.
 5. Return the columns of `pool` as one vector.

# Arguments

  - `series`: The series of each column.
  - `X`: Returns matrix, `T × N`.
  - `s`: Sign of the end that the estimate reads. `1` reads the gain tail, and `-1` reads the loss tail.
  - $(arg_dict[:constant_series])

# Returns

  - `pool::Vector`: The signed standardised values, `T` for each series that moves.

# Related

  - [`HillTailDecay`](@ref)
  - [`hill_tail_index`](@ref)
  - [`AbstractCalibrationSeries`](@ref)
  - [`calibration_series_vec`](@ref)
  - [`constant_row`](@ref)
  - [`moving_return_mask`](@ref)
"""
function hill_tail_pool(series::AbstractCalibrationSeries, X::MatNum, s::Integer;
                        constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    p = moving_return_mask(X; constant = constant)
    cols = [calibration_series_vec(series, view(X, :, j))
            for j in axes(X, 2) if isnothing(p) || p[j]]
    filter!(col -> isnothing(constant_row(col)), cols)
    pool = Matrix{eltype(X)}(undef, size(X, 1), length(cols))
    for (p, col) in zip(eachcol(pool), cols)
        mu = sample_mean(col)
        p .= -s .* (col .- mu) ./ Statistics.std(col; mean = mu)
    end
    return vec(pool)
end
"""
    hill_tail_index(pool::AbstractVector{<:Number}, k::Integer) -> Number

Estimates the tail index of the lower tail of `pool`, over its `k` most extreme order statistics.

The estimator of [hill1975](@cite) reads the `k` smallest values of the pool that [`hill_tail_pool`](@ref) makes. [`HillTailDecay`](@ref) states the assumptions of the pool. This function makes the estimate alone, and it partially sorts `pool` in place.

# Algorithm

 1. Partially sort `pool`, so that its `k + 1` smallest values are in order at the start, and read the last of them into `vkp1`. `partialsort!` with one index puts only that index in place, so the range is necessary to put the `k` entries of the estimate before `vkp1`. The sign of [`hill_tail_pool`](@ref) puts the end that the caller prices in the **lower** tail of the pool.
 2. Return `k` divided by the sum of `log(pool[i] / vkp1)` over those `k` entries. Both terms of each ratio are negative, so the ratio is a ratio of magnitudes, and the sum needs no change of sign.

# Arguments

  - `pool`: The signed standardised values. The function changes their order.
  - `k`: Number of order statistics that the estimate reads. The caller states it and checks its floor.

# Validation

  - The magnitude of the `k + 1`-th smallest value must be positive on the lower side. A failed check of the window raises a [`SingularFitError`](@ref), so a solve over the rule falls back.

# Returns

  - `a::Number`: The Hill estimate of the tail index of the pool.

# Related

  - [`HillTailDecay`](@ref)
  - [`hill_tail_pool`](@ref)

# References

  - $(ref_dict[:hill1975]) Pages 1163–1174. $(ref_dict[:no_original_source])
"""
function hill_tail_index(pool::AbstractVector{<:Number}, k::Integer)
    # The pool is signed so that the end being priced is the LOWER tail, and the estimate
    # reads the `k + 1` smallest. The ratio of two negatives is the ratio of their
    # magnitudes, so the sum below is Hill's with no further sign, and the message reads the
    # magnitude the caller thinks in.
    partialsort!(pool, 1:(k + 1))
    vkp1 = pool[k + 1]
    ukp1 = -vkp1
    @argcheck(ukp1 > 0,
              SingularFitError("The $(k + 1)-th largest of the pooled standardised values is $ukp1, which is not positive, so there is no Hill estimate: the estimator reads `log(u_i / u_(k+1))`, which needs a positive ratio. The pool holds fewer than $(k + 1) values on the side of the mean this end prices. Lower the count `k`."))
    return k / sum(i -> log(pool[i] / vkp1), 1:k)
end
"""
    series_end_sign(series::AbstractCalibrationSeries, key::Symbol)

Returns the sign of the end that `key` prices on `series`, and refuses an end that the series does not have.

`:kappa_b` is the only head key, so on a returns series every other key prices the loss end. A drawdown series is not positive and has only one end. So the head key names no end on it, and the function refuses it. The library has no drawdown Range measure, so only a caller who runs a rule directly gets this refusal.

# Arguments

  - `series`: The series of the estimate.
  - `key`: Name of the slot that the call resolves.

# Validation

  - `key` must not be `:kappa_b` when `series` is an [`AbstractDrawdownSeries`](@ref).

# Returns

  - `s::Int`: `1` for the gain end and `-1` for the loss end.

# Related

  - [`AbstractCalibrationSeries`](@ref)
  - [`AbstractDrawdownSeries`](@ref)
  - [`HillTailDecay`](@ref)
  - [`hill_tail_index`](@ref)
"""
function series_end_sign(::ReturnsSeries, key::Symbol)
    # `:kappa_b` is the only head key, so every other key prices the loss end. One estimator
    # then serves both ends.
    return key === :kappa_b ? 1 : -1
end
function series_end_sign(series::AbstractDrawdownSeries, key::Symbol)
    @argcheck(key !== :kappa_b,
              ArgumentError("The `:kappa_b` slot prices the gain end, and a $(nameof(typeof(series))) has no gain end: a drawdown series is non-positive, so its one end is the loss end that `:kappa` and `:kappa_a` price. No drawdown Range measure ships, so a rule reached this key outside a measure. Resolve the rule under `:kappa`, or state a `ReturnsSeries`."))
    return -1
end
"""
$(DocStringExtensions.TYPEDEF)

Computes the Kaniadakis deformation parameter whose tail decays at the rate of the tail of the sample.

The inverse of [`kappa_log`](@ref) is the ``\\kappa``-exponential ``\\exp_{\\kappa}(x) = \\left(\\kappa x + \\sqrt{1 + \\kappa^{2} x^{2}}\\right)^{1/\\kappa}`` of Equation 53 of [kaniadakis2001](@cite). It approaches ``(2 \\kappa x)^{1/\\kappa}`` for large ``x``, as page 20 of [kaniadakis2001](@cite) states. So a ``\\kappa``-deformed exponential tail is a power law of index ``1/\\kappa``, and ``\\kappa`` is the reciprocal of a tail index. The rule estimates the tail index ``\\hat{a}`` of the sample and returns ``1/\\hat{a}``, so the deformation decays at the rate of the sample. The band of the slot, ``(0,\\, 1)``, is ``\\hat{a} > 1``, which is the condition for a finite mean. So the rule refuses an estimate outside the band, as [`EntropyBudget`](@ref) refuses a target outside its band.

The estimator is that of [hill1975](@cite), over the `k` most extreme order statistics of a **pool**. The rule centres each column of `pr.X` and divides it by its sample standard deviation. It gives the standardised values the sign of the end that the slot prices, and it pools them. A column with a constant return or a constant series has no tail, so the pool leaves it out. `N` below counts the other columns. **The rule reads only `pr.X`, and never `pr.sigma`.** The dispersion of a column comes from that column. This is the difference from [`RadialTailDecay`](@ref). This rule measures how far one end of one column moves, and its sibling measures how far the whole cross-section moves. So this rule keeps the sign of the end and gives one answer for each end. Its sibling reads a distance and gives one answer for both ends.

The pool has two assumptions:

  - The columns have one tail index after standardisation, so one estimate serves the whole sample.
  - The columns are cross-correlated. So the pool holds far fewer than `T * N` independent points, and the spread of the estimator is wider than the spread for `k` independent points.

The median of `N` estimates, one for each asset, needs neither assumption, but it is less accurate. At `alpha = 0.05` and `T = 250`, a column has 13 tail points, and a Hill estimate on 13 points changes from fold to fold with no cause in the data.

`alpha` fixes the depth of the estimate as well as the count. A Hill estimate reads the tail at the depth that `alpha` names. If the tail of a sample approaches its power law slowly, the estimate has a bias that decreases as the depth increases. For example, a Student-t sample at a depth of five per cent gives a ``\\kappa`` above the reciprocal of its degrees of freedom. The same sample at a depth of one per cent gives a ``\\kappa`` that is nearer to it. The spread of the estimate increases as the count decreases, and `min_k` is the floor of that count.

`key` names the end that the slot prices, so **the answer can be different for each key**. `:kappa` and `:kappa_a` read the loss tail, and `:kappa_b` reads the gain tail. [`EntropyBudget`](@ref) is different, because its budget is a price that the model pays, so it gives one number for both ends. A tail index is a property of one tail, and a skewed sample has two different tail indices. On a Range measure, the rule gives the two ends two different numbers.

**`ctx.series` names the quantity in the pool, and the slot owner states it.** A measure of the return distribution pools the columns of `pr.X`. A drawdown measure pools the drawdown series of each column of `pr.X`, because it prices that quantity. The resolution site names the marker in `ctx.series`. The standardisation, the count and the estimator do not change. The pool then gives the tail index of the drawdown series and not of the returns, and the two numbers are different. [`AbstractDrawdownSeries`](@ref) states how the length of the record decides the difference.

**The drawdown series of the columns stand for the drawdown of the portfolio**, under the assumption of the pool. The rule makes no portfolio, so it pools the drawdown series of the columns, as it pools the columns on a returns series. The columns have one tail index after standardisation, and one map takes a column to its drawdown series. So the pool gives the same estimate as the drawdown series of the portfolio. A portfolio drawdown is smaller than the average asset drawdown, but that is a difference of **scale**, and a tail index does not read the scale.

A drawdown series has one entry for each observation. So each series that moves adds `T` entries under every marker, and the change of series drops no observation.

A drawdown measure resolves the significance level of its own drawdown series. So under a drawdown marker, the rule reads its tail at the level of that series.

The pool of a drawdown series has **more dependence** than the pool of a returns series. A drawdown series is a running function of the path, so consecutive entries move together, and one deep drawdown fills many of the `k` order statistics of the estimate. So the `T N` entries hold far fewer independent tail points than the same count of returns, and the spread of the estimate is wider than the count suggests. `min_k` counts entries and not independent points, so the same floor gives less accuracy here. Use a larger `min_k` for a drawdown owner.

The rule does not check the range of the parameter that it returns. The constructor of the slot owner does that, as for every calibration rule. The checks of the rule state that the estimate exists.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HillTailDecay(;
        min_k::Integer = 30,
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> HillTailDecay

Keywords correspond to the fields of the struct. The default `min_k = 30` is the floor of the count of order statistics that the estimate reads. The significance level and the series of the estimate are not fields of the rule. Both reach the rule in the [`CalibrationContext`](@ref) of the site.

## Validation

  - `min_k > 0`.

# Related

  - [`AbstractDeformationCalibrationAlgorithm`](@ref)
  - [`AbstractCalibrationSeries`](@ref)
  - [`CalibrationContext`](@ref)
  - [`Num_DefCal`](@ref)
  - [`EntropyBudget`](@ref)
  - [`hill_tail_index`](@ref)
  - [`hill_tail_pool`](@ref)
  - [`kappa_log`](@ref)
  - [`RadialTailDecay`](@ref)
  - [`series_end_sign`](@ref)

# References

  - $(ref_dict[:kaniadakis2001]) Equation 53 and page 20.
  - $(ref_dict[:hill1975]) Pages 1163–1174. $(ref_dict[:no_original_source])
"""
@concrete struct HillTailDecay <: AbstractDeformationCalibrationAlgorithm
    """
    $(field_dict[:cal_kmin])
    """
    min_k
    """
    $(field_dict[:constant_series])
    """
    constant
    function HillTailDecay(min_k::Integer, constant::AbstractConstantSeriesRule)
        assert_gt0(min_k, :min_k)
        return new{typeof(min_k), typeof(constant)}(min_k, constant)
    end
end
function HillTailDecay(; min_k::Integer = 30,
                       constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return HillTailDecay(min_k, constant)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the deformation parameter whose reciprocal is the Hill tail index of the series that `ctx.series` names, over the sample of `pr`.

# Mathematical definition

```math
\\begin{align}
s &= \\begin{cases}
+1 & \\textrm{if the slot prices the gain end}\\\\
-1 & \\textrm{if the slot prices the loss end}
\\end{cases}\\,,\\\\
y_{tj} &= \\left(\\mathcal{S}\\left(\\boldsymbol{r}_{j}\\right)\\right)_{t}\\,,\\\\
u_{tj} &= s \\dfrac{y_{tj} - \\hat{\\mu}_{j}}{\\hat{\\sigma}_{j}}\\,,\\\\
k &= \\left\\lceil \\alpha T N \\right\\rceil\\,,\\\\
\\hat{a} &= \\dfrac{k}{\\sum\\limits_{i=1}^{k} \\ln\\left(\\dfrac{u_{(i)}}{u_{(k+1)}}\\right)}\\,,\\\\
\\kappa &= \\dfrac{1}{\\hat{a}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:kappa_rm])
  - $(math_dict[:alpha_rm]) It is the probability of the end that this slot prices, so a head slot reads its own ``\\beta``.
  - $(math_dict[:T])
  - ``N``: Number of columns whose return and series are not constant. The sum, the count and ``j`` run over these columns alone.
  - $(math_dict[:r_tj])
  - ``\\boldsymbol{r}_{j}``: Column ``j`` of the sample.
  - ``\\mathcal{S}``: The series that `ctx.series` names, made from one column. It is the identity for a [`ReturnsSeries`](@ref), and a drawdown series for the two markers of [`AbstractDrawdownSeries`](@ref).
  - ``y_{tj}``: Entry ``t`` of the series of column ``j``.
  - ``\\hat{\\mu}_{j}``: Sample mean of the series of column ``j``. Under a drawdown marker, it is not the mean of the column.
  - ``\\hat{\\sigma}_{j}``: Sample standard deviation of the series of column ``j``. The rule reads it from that series, and never from ``\\hat{\\mathbf{\\Sigma}}``.
  - ``s``: Sign of the end that the slot prices.
  - ``u_{tj}``: Standardised value of asset ``j`` at time ``t``. Its sign makes the end that the slot prices the upper tail of the pool.
  - ``u_{(i)}``: ``i``-th largest of the ``T N`` pooled values, so that ``u_{(1)} \\geq \\ldots \\geq u_{(k+1)}``.
  - ``k``: Number of order statistics that the estimate reads.
  - ``\\hat{a}``: Hill estimate of the tail index of the pool.

# Algorithm

 1. Take the sign `s` from `key` and `ctx.series` with [`series_end_sign`](@ref). A drawdown series has one end, so it refuses the head key.
 2. Make the pool of `pr.X` with [`hill_tail_pool`](@ref), and read its length into `np`. Under every marker, the pool holds the series that `ctx.series` names, with one entry for each observation of each column whose series moves.
 3. Make the count `k = `[`fraction_ceil`](@ref)`(ctx.alpha, np)`, the number of order statistics that the estimate reads.
 4. Estimate the tail index `a` of the pool with [`hill_tail_index`](@ref).
 5. Return `inv(a)`, the deformation parameter.

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that the call resolves. It names the end. `:kappa` and `:kappa_a` read the loss tail, and `:kappa_b` reads the gain tail. So a skewed sample gives the two ends of a Range measure two different numbers.
  - `pr`: Prior result from which the rule reads the returns matrix.
  - `w`: Effective observation weights. A tail index is a property of the shape of a series and not of the count of observations behind it, so this rule does not read them.
  - `slv`: Effective solver. This rule needs none, because the estimate is a closed form.
  - `ctx`: The [`CalibrationContext`](@ref) of the site. `ctx.alpha` is the significance level of the end, and it must hold a number. `ctx.series` names the quantity in the pool.

# Validation

  - `ctx.alpha` must not be `nothing`.
  - `key` must name an end of the series. [`series_end_sign`](@ref) checks it.
  - The series of at least one column must move. A sample with only constant series has no tail, and it raises a [`SingularFitError`](@ref).
  - `k` must be at least `alg.min_k`.
  - The pool must hold at least `k + 1` values.
  - ``u_{(k+1)}`` must be positive. [`hill_tail_index`](@ref) checks it.
  - ``\\hat{a}`` must be greater than one. That is the band ``\\kappa \\in (0,\\, 1)`` as a tail index.
  - A window with too few rows for `k` raises a [`NoInvestableAssetError`](@ref), and a failed check of its values raises a [`SingularFitError`](@ref). A solve over the rule falls back in both cases.

# Returns

  - `kappa::Number`: The deformation parameter.

# Related

  - [`HillTailDecay`](@ref)
  - [`CalibrationContext`](@ref)
  - [`EntropyBudget`](@ref)
  - [`hill_tail_index`](@ref)
  - [`hill_tail_pool`](@ref)
  - [`kappa_log`](@ref)
  - [`RadialTailDecay`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`series_end_sign`](@ref)

# References

  - $(ref_dict[:hill1975]) Pages 1163–1174. $(ref_dict[:no_original_source])
"""
function (alg::HillTailDecay)(key::Symbol, pr::AbstractPriorResult, ::Any, ::Any,
                              ctx::CalibrationContext)
    @argcheck(!isnothing(ctx.alpha),
              IsNothingError("`CalibrationContext.alpha` is `nothing`, so `HillTailDecay` cannot form the count `k = ceil(alpha * T * N)`. The probability of the end reaches the rule in the context the slot owner builds, after it resolves that end's own probability. State `alpha` in the context to run the rule outside a measure."))
    # The sign puts the end the slot prices in the LOWER tail of the pool, and one estimator
    # then serves both ends. The series decides which ends there are to price.
    s = series_end_sign(ctx.series, key)
    pool = hill_tail_pool(ctx.series, pr.X, s; constant = alg.constant)
    np = length(pool)
    @argcheck(np > 0,
              SingularFitError("Every $(nameof(typeof(ctx.series))) of the sample is constant or comes from a constant return, so `HillTailDecay` has no dispersion to standardise with and no tail to read. State a number in the slot, or give a sample in which one series moves."))
    k = fraction_ceil(ctx.alpha, np)
    @argcheck(k >= alg.min_k,
              NoInvestableAssetError("`HillTailDecay` reads the worst `k = ceil(alpha * T * N) = $k` of the $np pooled standardised values, and `HillTailDecay.min_k` puts the floor at $(alg.min_k). A Hill estimate over fewer order statistics moves from fold to fold for no reason in the data, and the deformation parameter moves with it. Lengthen the sample, widen `alpha`, or lower `min_k` and take the noise."))
    @argcheck(k + 1 <= np,
              NoInvestableAssetError("`HillTailDecay` needs $(k + 1) pooled values to form the estimate, and the pool of `T * N` holds $np. The count is `k = ceil(alpha * T * N)` at `alpha = $(ctx.alpha)`, so only a probability that takes the whole sample reaches this. Lower `alpha`."))
    a = hill_tail_index(pool, k)
    @argcheck(a > 1,
              SingularFitError("`HillTailDecay` estimated a tail index of $a on the pool of the $(nameof(typeof(ctx.series))), so `kappa = 1 / a` is $(inv(a)) and lies outside the (0, 1) the slot admits. An index of one or less is a tail with no finite mean, so no admissible deformation parameter reads it. The series is heavier-tailed than the measure can price."))
    return inv(a)
end
"""
    whitening_factor(pr::AbstractPriorResult) -> AbstractMatrix
    whitening_factor(sigma::MatNum, ::Nothing) -> AbstractMatrix
    whitening_factor(sigma::MatNum, F::MatNum) -> AbstractMatrix

Returns an upper triangular square factor of the covariance matrix of `pr`, so that the transpose of the factor whitens a centred observation.

The other two methods take the two fields that the first method reads from `pr`. One is for a prior with no factor, and one is for a prior with a factor. [`radial_series_inputs`](@ref) passes it the two over the columns that move.

The factor ``\\mathbf{U}`` satisfies ``\\mathbf{U}^{\\top} \\mathbf{U} = \\hat{\\mathbf{\\Sigma}}``. That is the convention of the `chol` field of a prior result, and the variance constraint layer uses it too. **`chol` has precedence over `sigma`**, as the `chol` field states. So the function whitens a prior that has a factor with that factor, and never with a factorisation of `sigma`. `chol` is optional, so usually the function factorises `sigma`.

The library checks `chol` only against the length of `mu`, so it can be ``K \\times N`` and not square, and a square `chol` need not be triangular. The function needs a triangular factor, because only the diagonal of a triangular factor gives its rank:

  - A `chol` of type `LinearAlgebra.UpperTriangular` is the factor.
  - Every other `chol` with ``K \\geq N`` gives the ``\\mathbf{R}`` factor of its QR factorisation. ``\\mathbf{R}^{\\top} \\mathbf{R} = \\mathbf{F}^{\\top} \\mathbf{F}``, so ``\\mathbf{R}`` is a triangular factor of the same covariance matrix. This includes a tall factor, and a square factor that is not triangular, such as a symmetric square root.
  - A wide `chol`, with ``K < N``, gives a singular covariance matrix, and no whitening exists for it.

[`RadialTailDecay`](@ref) calls this function. The function is separate because the precedence rule and its refusals are facts about a prior result and not about a tail index.

# Algorithm

The method of `pr` reads `pr.sigma` and `pr.chol`, and the type of `pr.chol` selects the method that computes the factor.

With no factor:

 1. Factorise `sigma` with a Cholesky factorisation that reports a failure and does not raise it.
 2. Refuse a failure, and return the upper factor.

With a factor `F`:

 1. Refuse a wide `F`.
 2. Take `F` when it is an `UpperTriangular`, and the `R` factor of its QR factorisation otherwise.
 3. Refuse a zero on the diagonal of that triangular factor, because it gives a singular covariance matrix, and return the factor.

# Arguments

  - `pr`: Prior result from which the function reads the covariance matrix.
  - $(arg_dict[:sigma])
  - `F`: Factor of the covariance matrix, or `nothing`.

# Validation

  - `pr.sigma` must be positive definite, when `pr.chol` is `nothing`.
  - `pr.chol` must have at least as many rows as columns.
  - The diagonal of the triangular factor must have no zero.
  - A failed check of `pr.sigma` or of the diagonal raises a [`SingularFitError`](@ref), so a solve over the rule falls back. A wide `pr.chol` raises a `DimensionMismatch`.

# Returns

  - `U::AbstractMatrix`: Upper triangular square factor of the covariance matrix.

# Related

  - [`RadialTailDecay`](@ref)
  - [`radial_tail_index`](@ref)
"""
function whitening_factor(pr::AbstractPriorResult)
    return whitening_factor(pr.sigma, pr.chol)
end
function whitening_factor(sigma::MatNum, ::Nothing)
    f = LinearAlgebra.cholesky(sigma; check = false)
    @argcheck(LinearAlgebra.issuccess(f),
              SingularFitError("The Cholesky factorisation of `pr.sigma` failed at pivot $(f.info), so the covariance matrix the prior states is not positive definite and no whitening of the sample exists. A shrunk or a factor-model covariance matrix reaches this. Fit a prior whose covariance matrix is positive definite, or state the factor in `pr.chol`."))
    return f.U
end
function whitening_factor(sigma::MatNum, F::MatNum)
    @argcheck(size(F, 1) >= size(F, 2),
              DimensionMismatch("`pr.chol` is $(size(F, 1)) × $(size(F, 2)), so the covariance matrix `pr.chol' * pr.chol` it states has rank at most $(size(F, 1)) over $(size(F, 2)) assets and is singular. No whitening of the sample exists. `pr.chol` takes precedence over `pr.sigma` at every consumer, so dropping to `pr.sigma` here would state something the prior does not."))
    UT = LinearAlgebra.UpperTriangular
    U = F isa UT ? F : UT(LinearAlgebra.qr(F).R)
    j = findfirst(iszero, LinearAlgebra.diag(U))
    @argcheck(isnothing(j),
              SingularFitError("Entry $j of the diagonal of the triangular factor of `pr.chol` is zero, so the covariance matrix it states is singular and no whitening of the sample exists. The diagonal of a triangular factor gives its rank, so the check reads `pr.chol` itself when it is an `UpperTriangular`, and the R factor of its QR factorisation otherwise."))
    return U
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Estimates the tail index of the radial series of `X`, over the `k` largest order statistics of that series.

The function centres each row on `mu` and whitens it with `U`. The norm of the whitened row is one entry of the radial series. The estimator of [hill1975](@cite) then reads the `k` entries that are furthest out. [`RadialTailDecay`](@ref) states what the series measures. This function makes the estimate alone.

The signature binds the element type, so the series and its sum have concrete types. A rule reads `pr.X` from an [`AbstractPriorResult`](@ref), whose field types no signature states, and this function is the boundary where the type becomes concrete.

# Algorithm

 1. Solve `transpose(U) \\ transpose(X .- transpose(mu))`. The columns of the result `Z` are the whitened observations.
 2. Walk the columns of `Z`, and write the negative Euclidean norm of each column into the series `d`.
 3. Partially sort `d`, so that its `k + 1` smallest values are in order at the start, and read the last of them into `vkp1`. `partialsort!` with one index puts only that index in place, so the range is necessary to put the `k` entries of the estimate before `vkp1`. The negative sign of step 2 puts the largest distances at the start.
 4. Return `k` divided by the sum of `log(d[i] / vkp1)` over those `k` entries. Both terms of each ratio are negative, so the ratio is a ratio of magnitudes, and the sum needs no change of sign.

# Arguments

  - `X`: Returns matrix, `T × N`.
  - `mu`: Expected returns vector, `N × 1`. The function centres the rows on it.
  - `U`: Upper triangular square factor of the covariance matrix, which [`whitening_factor`](@ref) returns.
  - `k`: Number of order statistics that the estimate reads. The caller states it and checks its floor.

# Validation

  - The `k + 1`-th largest radial distance must be positive. A failed check of the window raises a [`SingularFitError`](@ref), so a solve over the rule falls back.

# Returns

  - `a::Number`: The Hill estimate of the tail index of the radial series.

# Related

  - [`RadialTailDecay`](@ref)
  - [`whitening_factor`](@ref)

# References

  - $(ref_dict[:hill1975]) Pages 1163–1174. $(ref_dict[:no_original_source])
"""
function radial_tail_index(X::AbstractMatrix{E}, mu::AbstractVector, U::AbstractMatrix,
                           k::Integer) where {E <: Number}
    Z = transpose(U) \ transpose(X .- transpose(mu))
    d = Vector{E}(undef, size(X, 1))
    for t in axes(X, 1)
        # The series is negated so that the end of it the estimate reads is the LOWER tail,
        # which lets the selection below run without `rev = true`. `hill_tail_index` signs
        # its pool for the same reason, so the two verbs read their series the same way.
        d[t] = -LinearAlgebra.norm(view(Z, :, t))
    end
    partialsort!(d, 1:(k + 1))
    vkp1 = d[k + 1]
    dkp1 = -vkp1
    @argcheck(dkp1 > 0,
              SingularFitError("The $(k + 1)-th largest radial distance is $dkp1, which is not positive, so there is no Hill estimate: the estimator reads `log(d_i / d_(k+1))`, which needs a positive ratio. The sample holds fewer than $(k + 1) observations away from `pr.mu`. Lower the count `k`."))
    return k / sum(i -> log(d[i] / vkp1), 1:k)
end
"""
$(DocStringExtensions.TYPEDEF)

Computes the Kaniadakis deformation parameter whose tail decays at the rate of the radial series of the sample.

The inverse of [`kappa_log`](@ref) is the ``\\kappa``-exponential ``\\exp_{\\kappa}(x) = \\left(\\kappa x + \\sqrt{1 + \\kappa^{2} x^{2}}\\right)^{1/\\kappa}`` of Equation 53 of [kaniadakis2001](@cite). It approaches ``(2 \\kappa x)^{1/\\kappa}`` for large ``x``, as page 20 of [kaniadakis2001](@cite) states. So a ``\\kappa``-deformed exponential tail is a power law of index ``1/\\kappa``, and ``\\kappa`` is the reciprocal of a tail index. The rule estimates a tail index ``\\hat{a}`` and returns ``1/\\hat{a}``, so the deformation decays at the rate of the sample. The band of the slot, ``(0,\\, 1)``, is ``\\hat{a} > 1``, which is the condition for a finite mean. So the rule refuses an estimate outside the band, as [`EntropyBudget`](@ref) refuses a target outside its band.

**The rule reads a radial series.** A covariance matrix is a scale and ``\\kappa`` is a shape. So a rule that gets a shape from a scale needs a second quantity to fix the units, and the sample is the only such quantity in a prior result. The covariance matrix turns the ``T \\times N`` sample into **one** univariate series. [`whitening_factor`](@ref) gives the factor of ``\\hat{\\mathbf{\\Sigma}}``, the rule centres and whitens each row, and the Euclidean norm of the whitened row is the Mahalanobis distance of that observation. Under an elliptical scale mixture, that series has the tail index of the mixture, and each entry reads the whole cross-section. A standardisation per column removes every off-diagonal term. So [`HillTailDecay`](@ref) cannot give this estimate, and this rule cannot give the estimate per column.

**The rule reads no direction.** A distance has no sign, so one ``\\kappa`` serves both ends of a Range measure, and the rule does not read `key`. [`HillTailDecay`](@ref) gives one answer for each end. A radial series measures how far the cross-section moves, and a series per column measures how far one end of one column moves. A head slot that defaults to its tail slot holds the same rule and gets the same number, and that is correct for a distance.

The series holds `T` entries, and the pool of [`HillTailDecay`](@ref) holds `T N`. So this rule reads **fewer** tail points from the same sample. At `alpha = 0.05` and `T = 250`, the series has 13 of them. `min_k` is the floor of that count, in the same units as the floor of the sibling, so this floor refuses more samples. The rule refuses a count below the floor. The series has one point for each observation and not `N`, so its points have none of the cross-correlation of the pool.

**`series` names the sample of the rows, and the slot owner states it.** A measure of the return distribution whitens the rows of `pr.X`. A drawdown measure whitens the rows of the **drawdown sample**. [`calibration_series_matrix`](@ref) turns each column into its drawdown series, and the rule whitens the rows of that sample and takes their norms in the same way. So the radial series is the same function, and only its sample changes. On a drawdown sample, the distance is the depth of the whole cross-section in drawdown at one date. On a returns series, it is the distance that the whole cross-section moved.

**A drawdown sample has its own moments, and the prior states none of them.** `pr.mu` and `pr.sigma` are the moments of the returns, and no scaling of them gives the moments of a drawdown. So under a drawdown marker, the centre is the vector of column means of the drawdown sample. The factor is the Cholesky factor of the covariance matrix of that sample. [`radial_series_inputs`](@ref) makes this choice, so the precedence of `pr.chol` over `pr.sigma` applies to the returns series alone.

The rule does not use a third estimate of ``\\kappa``. The excess kurtosis ``g`` of a Student-t distribution gives ``\\nu = 4 + 6/g``, and then ``\\kappa = 1/\\nu``. That estimate reads the whole sample and not the tail. So it changes less than a Hill estimate, but it assumes the shape of the whole distribution and not only of its tail.

The rule does not check the range of the parameter that it returns. The constructor of the slot owner does that, as for every calibration rule. The checks of the rule state that the estimate exists. They do not refuse a covariance matrix that is almost singular. The whitening then reads the direction of the smallest eigenvalue of the sample, the radial series follows it, and that is a property of the covariance matrix.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RadialTailDecay(;
        min_k::Integer = 30,
        constant::AbstractConstantSeriesRule = PriceRatioRoundOff()
    ) -> RadialTailDecay

Keywords correspond to the fields of the struct. The default `min_k = 30` is the floor of the count of order statistics that the estimate reads. The significance level and the series of the estimate are not fields of the rule. Both reach the rule in the [`CalibrationContext`](@ref) of the site.

## Validation

  - `min_k > 0`.

# Related

  - [`AbstractDeformationCalibrationAlgorithm`](@ref)
  - [`AbstractCalibrationSeries`](@ref)
  - [`CalibrationContext`](@ref)
  - [`Num_DefCal`](@ref)
  - [`EntropyBudget`](@ref)
  - [`HillTailDecay`](@ref)
  - [`kappa_log`](@ref)
  - [`radial_series_inputs`](@ref)
  - [`radial_tail_index`](@ref)
  - [`whitening_factor`](@ref)

# References

  - $(ref_dict[:kaniadakis2001]) Equation 53 and page 20.
  - $(ref_dict[:hill1975]) Pages 1163–1174. $(ref_dict[:no_original_source])
"""
@concrete struct RadialTailDecay <: AbstractDeformationCalibrationAlgorithm
    """
    $(field_dict[:cal_kmin_rad])
    """
    min_k
    """
    $(field_dict[:constant_series])
    """
    constant
    function RadialTailDecay(min_k::Integer, constant::AbstractConstantSeriesRule)
        assert_gt0(min_k, :min_k)
        return new{typeof(min_k), typeof(constant)}(min_k, constant)
    end
end
function RadialTailDecay(; min_k::Integer = 30,
                         constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    return RadialTailDecay(min_k, constant)
end
"""
    radial_moving_mask(series::AbstractCalibrationSeries, X::MatNum,
                       constant::AbstractConstantSeriesRule) -> Option{BitVector}

Return the mask of [`moving_return_mask`](@ref), and refuse a sample in which no asset moves.

# Arguments

  - `series`: The series that the slot owner prices. Only the message reads it.
  - $(arg_dict[:X])
  - $(arg_dict[:constant_series])

# Validation

  - The return of at least one asset must move. A failed check raises a [`SingularFitError`](@ref), so a solve over the rule falls back.

# Returns

  - `p::Option{BitVector}`: `true` for each column that moves, or `nothing` when every column moves.

# Related

  - [`radial_series_inputs`](@ref)
  - [`moving_return_mask`](@ref)
"""
function radial_moving_mask(series::AbstractCalibrationSeries, X::MatNum,
                            constant::AbstractConstantSeriesRule)
    p = moving_return_mask(X; constant = constant)
    @argcheck(isnothing(p) || any(p),
              SingularFitError("Every asset of the sample has a constant return, so no $(nameof(typeof(series))) has a tail to read. State a number in the slot, or give a sample in which one asset moves."))
    return p
end
"""
    radial_series_inputs(series::AbstractCalibrationSeries, pr::AbstractPriorResult;
                         constant::AbstractConstantSeriesRule = PriceRatioRoundOff())

Returns the sample, the centre and the whitening factor from which [`RadialTailDecay`](@ref) makes the radial series of `series`.

A [`ReturnsSeries`](@ref) reads the three from the prior result: `pr.X`, `pr.mu` and the factor that [`whitening_factor`](@ref) takes from `pr.chol` or `pr.sigma`. When `pr` states a `horizon`, the centre and the covariance are the one-period image of [`one_period_moments`](@ref), because `pr.X` describes one period.

A drawdown series reads the three from the **drawdown sample**, because a prior result states no moment of a drawdown. [`calibration_series_matrix`](@ref) makes the sample. The centre is the vector of column means of that sample, and the factor is the Cholesky factor of its covariance matrix. So all three come from the quantity that the measure prices. `pr.mu` and `pr.sigma` are not read, because they are the moments of the returns, and no scaling of them gives the moments of a drawdown.

A column that does not move, such as cash at a constant return, has no shape and adds nothing to a distance. Its variance is zero or only round-off, and a division by it makes a distance of round-off as large as a real one. Each series therefore leaves out each column whose return is constant to round-off, with [`moving_return_mask`](@ref). [`moving_columns`](@ref) then leaves out each column with a variance of zero, such as the drawdown of an asset that never falls.

# Arguments

  - `series`: The series that the slot owner prices.
  - `pr`: Prior result. A returns series reads its sample and its moments, and a drawdown series reads its sample.
  - $(arg_dict[:constant_series])

# Validation

  - The return of at least one asset must move. A failed check raises a [`SingularFitError`](@ref).
  - The covariance matrix of the columns of the drawdown sample that move must be positive definite. Two columns with the same path fail this check. A failed check of the window raises a [`SingularFitError`](@ref), so a solve over the rule falls back.

# Returns

  - `Y::AbstractMatrix`: The sample that the marker names, one column for each asset that moves.
  - `mu::AbstractVector`: The centre of that sample.
  - `U::AbstractMatrix`: Upper triangular square factor of its covariance matrix.

# Related

  - [`RadialTailDecay`](@ref)
  - [`AbstractCalibrationSeries`](@ref)
  - [`calibration_series_matrix`](@ref)
  - [`moving_columns`](@ref)
  - [`moving_return_mask`](@ref)
  - [`radial_tail_index`](@ref)
  - [`whitening_factor`](@ref)
"""
function radial_series_inputs(series::ReturnsSeries, pr::AbstractPriorResult;
                              constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    p = radial_moving_mask(series, pr.X, constant)
    # The scenarios describe one period, and `chol` factorises the covariance over the horizon.
    mu, sigma = one_period_moments(pr)
    chol = isnothing(pr.horizon) ? pr.chol : nothing
    Y, mu, sigma, F = moving_columns(pr.X, mu, sigma, chol, p)
    return Y, mu, whitening_factor(sigma, F)
end
function radial_series_inputs(series::AbstractDrawdownSeries, pr::AbstractPriorResult;
                              constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
    # The drawdown of a constant loss moves on a fixed path, so its column leaves the sample
    # before the drawdown is made (#3136).
    p = radial_moving_mask(series, pr.X, constant)
    Y = calibration_series_matrix(series, isnothing(p) ? pr.X : pr.X[:, p])
    mu = vec(Statistics.mean(Y; dims = 1))
    # A prior result states the moments of the RETURNS, so the moments of the drawdown
    # sample come off that sample. `whitening_factor` is not the verb here: its precedence
    # rule and its refusals are statements about `pr.chol` and `pr.sigma`.
    Y, mu, sigma, _ = moving_columns(Y, mu, Statistics.cov(Y), nothing)
    f = LinearAlgebra.cholesky(sigma; check = false)
    @argcheck(LinearAlgebra.issuccess(f),
              SingularFitError("The Cholesky factorisation of the covariance matrix of the $(nameof(typeof(series))) sample failed at pivot $(f.info), so that matrix is not positive definite and no whitening of the drawdown sample exists. Two columns with one path between them state one drawdown series twice. Drop one of them, or state `kappa` on the slot."))
    return Y, mu, f.U
end
"""
    moving_columns(X::MatNum, mu::VecNum, sigma::MatNum, F::Option{<:MatNum},
                   q::Option{<:AbstractVector{Bool}} = nothing)

Return the four arguments over the columns that `q` keeps and whose variance in `sigma` is not zero.

# Arguments

  - $(arg_dict[:X])
  - `mu`: The centre of the columns.
  - $(arg_dict[:sigma])
  - `F`: Factor of `sigma` with one column for each asset, or `nothing`.
  - `q`: The columns to keep, or `nothing` for every column.

# Returns

  - `(X, mu, sigma, F)`: The arguments themselves when every column stays, and copies of their columns otherwise.

# Related

  - [`radial_series_inputs`](@ref)
  - [`positive_variance_mask`](@ref)
"""
function moving_columns(X::MatNum, mu::VecNum, sigma::MatNum, F::Option{<:MatNum},
                        q::Option{<:AbstractVector{Bool}} = nothing)
    v = positive_variance_mask(sigma)
    p = isnothing(v) || isnothing(q) ? something(v, q, Some(nothing)) : v .& q
    if isnothing(p)
        return X, mu, sigma, F
    end
    return X[:, p], mu[p], sigma[p, p], isnothing(F) ? nothing : F[:, p]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the deformation parameter whose reciprocal is the Hill tail index of the radial series of the sample that `ctx.series` names.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{y}_{t} &= \\mathcal{S}\\left(\\boldsymbol{x}_{t}\\right)\\,,\\\\
\\hat{\\mathbf{\\Sigma}}_{y} &= \\mathbf{U}^{\\top} \\mathbf{U}\\,,\\\\
\\boldsymbol{z}_{t} &= \\mathbf{U}^{-\\top} \\left(\\boldsymbol{y}_{t} - \\hat{\\boldsymbol{\\mu}}_{y}\\right)\\,,\\\\
d_{t} &= \\left\\lVert \\boldsymbol{z}_{t} \\right\\rVert_{2}\\,,\\\\
k &= \\left\\lceil \\alpha T \\right\\rceil\\,,\\\\
\\hat{a} &= \\dfrac{k}{\\sum\\limits_{i=1}^{k} \\ln\\left(\\dfrac{d_{(i)}}{d_{(k+1)}}\\right)}\\,,\\\\
\\kappa &= \\dfrac{1}{\\hat{a}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:kappa_rm])
  - $(math_dict[:alpha_rm]) It is the probability of the end that the slot prices. The series has no sign, so the count that it fixes is the same for both ends.
  - $(math_dict[:T])
  - $(math_dict[:x_t_obs])
  - ``\\mathcal{S}``: The sample that `ctx.series` names, made one column at a time. It is the identity for a [`ReturnsSeries`](@ref), and a drawdown series for the two markers of [`AbstractDrawdownSeries`](@ref).
  - ``\\boldsymbol{y}_{t}``: Row ``t`` of that sample.
  - ``\\hat{\\boldsymbol{\\mu}}_{y}``: Centre of that sample. It is `pr.mu` for a returns series, and the vector of column means of the drawdown sample for a drawdown series.
  - ``\\hat{\\mathbf{\\Sigma}}_{y}``: Covariance matrix of that sample. It is `pr.sigma` for a returns series, and the covariance matrix of the drawdown sample for a drawdown series.
  - ``\\mathbf{U}``: Upper triangular square factor of ``\\hat{\\mathbf{\\Sigma}}_{y}``. It comes from `pr.chol` when the prior has one and the slot prices the returns.
  - ``\\boldsymbol{z}_{t}``: Whitened observation ``t``.
  - ``d_{t}``: Mahalanobis distance of observation ``t``, the ``t``-th entry of the radial series, over the columns that move.
  - ``d_{(i)}``: ``i``-th largest entry of the radial series, so that ``d_{(1)} \\geq \\ldots \\geq d_{(k+1)}``.
  - ``k``: Number of order statistics that the estimate reads.
  - ``\\hat{a}``: Hill estimate of the tail index of the radial series.

# Algorithm

 1. Read the returns matrix of `pr` into `X`, and its row count into `T`.
 2. Make the count `k = `[`fraction_ceil`](@ref)`(ctx.alpha, T)`, the number of order statistics that the estimate reads. A drawdown series has one entry for each observation, so the count is the same under every marker.
 3. Take the sample, its centre and its whitening factor with [`radial_series_inputs`](@ref).
 4. Estimate the tail index `a` of the radial series with [`radial_tail_index`](@ref).
 5. Return `inv(a)`, the deformation parameter.

# Arguments

  - `alg`: The rule.
  - `key`: Name of the slot that the call resolves. The radial series has no sign, so this rule reads no end from the key and returns one number for every key.
  - `pr`: Prior result from which the rule reads the returns matrix, the expected returns vector and the covariance matrix.
  - `w`: Effective observation weights. A tail index is a property of the shape of a series and not of the count of observations behind it, so this rule does not read them.
  - `slv`: Effective solver. This rule needs none, because the estimate is a closed form.
  - `ctx`: The [`CalibrationContext`](@ref) of the site. `ctx.alpha` is the significance level of the end, and it must hold a number. `ctx.series` names the sample of the radial series.

# Validation

  - `ctx.alpha` must not be `nothing`.
  - `k` must be at least `alg.min_k`.
  - The series must hold at least `k + 1` entries.
  - The sample must have a whitening. [`radial_series_inputs`](@ref) checks it for both series.
  - ``d_{(k+1)}`` must be positive. [`radial_tail_index`](@ref) checks it.
  - ``\\hat{a}`` must be greater than one. That is the band ``\\kappa \\in (0,\\, 1)`` as a tail index.
  - A window with too few rows for `k` raises a [`NoInvestableAssetError`](@ref), and a failed check of its values raises a [`SingularFitError`](@ref). A solve over the rule falls back in both cases.

# Returns

  - `kappa::Number`: The deformation parameter.

# Related

  - [`RadialTailDecay`](@ref)
  - [`CalibrationContext`](@ref)
  - [`EntropyBudget`](@ref)
  - [`HillTailDecay`](@ref)
  - [`kappa_log`](@ref)
  - [`radial_series_inputs`](@ref)
  - [`radial_tail_index`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`whitening_factor`](@ref)

# References

  - $(ref_dict[:hill1975]) Pages 1163–1174. $(ref_dict[:no_original_source])
"""
function (alg::RadialTailDecay)(::Symbol, pr::AbstractPriorResult, ::Any, ::Any,
                                ctx::CalibrationContext)
    @argcheck(!isnothing(ctx.alpha),
              IsNothingError("`CalibrationContext.alpha` is `nothing`, so `RadialTailDecay` cannot form the count `k = ceil(alpha * T)`. The probability of the end reaches the rule in the context the slot owner builds, after it resolves that end's own probability. State `alpha` in the context to run the rule outside a measure."))
    X = pr.X
    T = size(X, 1)
    k = fraction_ceil(ctx.alpha, T)
    @argcheck(k >= alg.min_k,
              NoInvestableAssetError("`RadialTailDecay` reads the largest `k = ceil(alpha * T) = $k` of the $T radial distances, and `RadialTailDecay.min_k` puts the floor at $(alg.min_k). A Hill estimate over fewer order statistics moves from fold to fold for no reason in the data, and the deformation parameter moves with it. The radial series holds one entry per observation where the pool of `HillTailDecay` holds `N`, so the same floor binds harder here. Lengthen the sample, widen `alpha`, or lower `min_k` and take the noise."))
    @argcheck(k + 1 <= T,
              NoInvestableAssetError("`RadialTailDecay` needs $(k + 1) radial distances to form the estimate, and the series holds one per observation, which is $T. The count is `k = ceil(alpha * T)` at `alpha = $(ctx.alpha)`, so only a probability that takes the whole sample reaches this. Lower `alpha`."))
    Y, mu, U = radial_series_inputs(ctx.series, pr; constant = alg.constant)
    a = radial_tail_index(Y, mu, U, k)
    @argcheck(a > 1,
              SingularFitError("`RadialTailDecay` estimated a tail index of $a on the radial series of the $(nameof(typeof(ctx.series))), so `kappa = 1 / a` is $(inv(a)) and lies outside the (0, 1) the slot admits. An index of one or less is a tail with no finite mean, so no admissible deformation parameter reads it. The series is heavier-tailed than the measure can price."))
    return inv(a)
end

export CalibrationContext, ReturnsSeries, AbsoluteDrawdownSeries, RelativeDrawdownSeries,
       RateSignificance, EntropyBudget, HillTailDecay, RadialTailDecay
public AbstractSignificanceCalibrationAlgorithm, AbstractDeformationCalibrationAlgorithm
