"""
    ValueatRiskRMs = Union{ValueatRisk, ConditionalValueatRisk,
                             DistributionallyRobustConditionalValueatRisk,
                             EntropicValueatRisk, WorstRealisation,
                             RelativisticValueatRisk, PowerNormValueatRisk}

Union of the tail measures of the returns that [`GenericValueatRiskRange`](@ref) accepts as its loss tail and as its gain tail.

Each member measures one tail of a return series, so the range can apply it to the returns for the losses and to the negated returns for the gains. A range measure, a drawdown measure and a dispersion measure are not members, because none of them measures one tail of the returns.

# Related

  - [`ValueatRisk`](@ref)
  - [`ConditionalValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`EntropicValueatRisk`](@ref)
  - [`WorstRealisation`](@ref)
  - [`RelativisticValueatRisk`](@ref)
  - [`PowerNormValueatRisk`](@ref)
  - [`GenericValueatRiskRange`](@ref)
"""
const ValueatRiskRMs = Union{ValueatRisk, ConditionalValueatRisk,
                             DistributionallyRobustConditionalValueatRisk,
                             EntropicValueatRisk, WorstRealisation, RelativisticValueatRisk,
                             PowerNormValueatRisk}
"""
$(DocStringExtensions.TYPEDEF)

Measures the spread of the returns as the sum of a tail measure of the losses and a tail measure of the gains, two measures that the caller states.

The two tails can be of different kinds and can have different parameters. Each tail is a member of [`ValueatRiskRMs`](@ref). A range measure, a drawdown measure and a dispersion measure are not members, so the constructor does not accept them as a tail. With the two tails that a specific range measure builds, such as two [`ConditionalValueatRisk`](@ref) tails at the levels of a [`ConditionalValueatRiskRange`](@ref), the range has the value of that specific measure. The construction is the library's own.

A [`WorstRealisation`](@ref) in a tail and a separate [`WorstRealisation`](@ref) in the vector each keep their bound, and the separate one keeps its risk term.

# Mathematical definition

```math
\\begin{align}
\\mathrm{GenVaRRange}(\\boldsymbol{x}) &= \\rho_{\\mathrm{loss}}(\\boldsymbol{x}) + \\rho_{\\mathrm{gain}}(-\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{GenVaRRange}(\\boldsymbol{x})``: Generic Value-at-Risk range.
  - ``\\rho_{\\mathrm{loss}}``: Tail measure of the losses, the field `loss`.
  - ``\\rho_{\\mathrm{gain}}``: Tail measure of the gains, the field `gain`.
  - $(math_dict[:xret])

$(math_dict[:negated_upper_tail])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    GenericValueatRiskRange(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        loss::ValueatRiskRMs = ConditionalValueatRisk(),
        gain::ValueatRiskRMs = ConditionalValueatRisk()
    ) -> GenericValueatRiskRange

Keywords correspond to the struct's fields.

The constructor strips the `rke` flag from both `loss` and `gain` via
[`no_risk_expr_risk_measure`](@ref), since their risk expressions are combined into the
outer `settings`-controlled expression. Each tail keeps its `ub`, which bounds that tail
alone. A [`Frontier`](@ref) in the `ub` of a tail takes its span from the value of that tail
at the two corner portfolios.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `loss`: Recursively updated through [`factory`](@ref).
  - `gain`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `loss`: Recursively viewed through [`port_opt_view`](@ref).
  - `gain`: Recursively viewed through [`port_opt_view`](@ref).

# Functor

    (r::GenericValueatRiskRange)(x::VecNum)
    (r::GenericValueatRiskRange)(w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing)

The first method computes the range of a portfolio returns vector `x` as `loss(x) + gain(-x)`. It adds the two terms of each tail from [`tail_loss_parts`](@ref). The level of the returns then cancels with no rounding when each tail has a closed form.

When the two tails are infinite, the method returns the limit of the range as the infinite returns grow, from [`infinite_range_limit`](@ref). The second method reads the net returns of `w` and calls the first one when the two tails read a returns vector. Otherwise it returns the limit from [`infinite_robust_range_limit`](@ref).

A [`ValueatRisk`](@ref) tail with [`DistributionValueatRisk`](@ref) reads the portfolio weights and the moments of the prior, not a returns vector. A [`DistributionallyRobustConditionalValueatRisk`](@ref) tail reads the weights and the scenario matrix. The second method gives the loss tail the input of its [`risk_input_kind`](@ref) through [`expected_risk`](@ref). It values the gain tail with [`gain_tail_risk`](@ref). A tail of the returns reads the net returns `x` of `w` in the loss tail and `-x` in the gain tail. A robust tail also reads `X .+ 1` in the loss tail and `1 .- X` in the gain tail, as the model builds them.

The gain tail of a [`ValueatRisk`](@ref) with [`DistributionValueatRisk`](@ref) reads the law of the standardised loss of `-w`, which [`gain_tail_distribution`](@ref) gives, through [`gain_tail_measure`](@ref). It is then `dot(mu, w) - zc * sqrt(dot(w, sigma, w))`, with `zc = compute_value_at_risk_cz(dist, alpha)`, which is the gain tail that the optimisation model builds and the gain tail of a [`ValueatRiskRange`](@ref). For a `dist` that is symmetric about zero, `-zc` equals the `z` of the loss tail. [`risk_input_kind`](@ref) of the range is [`WeightsReturnsFeesInput`](@ref) when a tail reads the weights, so [`expected_risk`](@ref) calls the second method. Otherwise it is [`NetReturnsInput`](@ref), and [`expected_risk`](@ref) calls the first method.

## Validation

  - First method: neither `loss` nor `gain` is a [`ValueatRisk`](@ref) with [`DistributionValueatRisk`](@ref) or a [`DistributionallyRobustConditionalValueatRisk`](@ref), else `ArgumentError`.

## Arguments

  - `x::VecNum`: Portfolio returns vector.
  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `fees::Option{<:Fees}`: Optional [`Fees`](@ref) structure.

# Examples

```jldoctest
julia> GenericValueatRiskRange()
GenericValueatRiskRange
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
      loss ┼ ConditionalValueatRisk
           │   settings ┼ RiskMeasureSettings
           │            │   scale ┼ Float64: 1.0
           │            │      ub ┼ nothing
           │            │     rke ┴ Bool: false
           │      alpha ┼ Float64: 0.05
           │          w ┴ nothing
      gain ┼ ConditionalValueatRisk
           │   settings ┼ RiskMeasureSettings
           │            │   scale ┼ Float64: 1.0
           │            │      ub ┼ nothing
           │            │     rke ┴ Bool: false
           │      alpha ┼ Float64: 0.05
           │          w ┴ nothing
```

# Related

  - [`AbstractRiskMeasure`](@ref)
  - [`RiskMeasureSettings`](@ref)
  - [`ValueatRisk`](@ref)
  - [`ConditionalValueatRisk`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`EntropicValueatRisk`](@ref)
  - [`RelativisticValueatRisk`](@ref)
  - [`PowerNormValueatRisk`](@ref)
  - [`ValueatRiskRMs`](@ref)
  - [`ConditionalValueatRiskRange`](@ref): the same value, with two [`ConditionalValueatRisk`](@ref) tails.
  - [`PowerNormValueatRiskRange`](@ref): the same value, with two [`PowerNormValueatRisk`](@ref) tails.
  - [`range_tails`](@ref)
  - [`range_tail_risk`](@ref)
  - [`gain_tail_measure`](@ref)
  - [`GainTail`](@ref)
  - [`gain_tail_distribution`](@ref)
  - [`no_risk_expr_risk_measure`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
"""
@propagatable @concrete struct GenericValueatRiskRange <: AbstractRangeRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:loss_rm])
    """
    @fprop @vprop loss
    """
    $(field_dict[:gain_rm])
    """
    @fprop @vprop gain
    function GenericValueatRiskRange(settings::RiskMeasureSettings, loss::ValueatRiskRMs,
                                     gain::ValueatRiskRMs)
        loss = no_risk_expr_risk_measure(loss)
        gain = no_risk_expr_risk_measure(gain)
        return new{typeof(settings), typeof(loss), typeof(gain)}(settings, loss, gain)
    end
end
function GenericValueatRiskRange(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                 loss::ValueatRiskRMs = ConditionalValueatRisk(),
                                 gain::ValueatRiskRMs = ConditionalValueatRisk())::GenericValueatRiskRange
    return GenericValueatRiskRange(settings, loss, gain)
end
# Deferrable slots — see `deferred_slots`. Both sides carry their own, so both the check and
# the derived recursion in `resolve_deferred_quantities` reach them through the two children.
deferred_slots(r::GenericValueatRiskRange) = (; loss = r.loss, gain = r.gain)
# Calibration slots — see `calibration_slots`. The container states no quantity of its own;
# it names the two children, and each child names its own slots. The functor calls each
# child directly rather than through `expected_risk`, so this declaration is the only route
# by which `assert_calibrated_slots` reaches a rule standing in a child.
calibration_slots(r::GenericValueatRiskRange) = (; loss = r.loss, gain = r.gain)
# Tail decomposition — see `range_tails`. This is the one range whose tails are given rather
# than derived: the caller states both measures, and the constructor has already stripped
# their risk-expression contribution. Their `ub` is *kept*, so a caller can bound one tail.
range_tails(r::GenericValueatRiskRange) = RangeTails(r.loss, r.gain)
# A tail keeps its `ub`, so a copy without bounds must clear the bound of each tail as well as
# the bound of the container. The method for an `AbstractRiskMeasure` rebuilds `settings` alone, so the
# corner solves of `NearOptimalCentring` would keep a tail bound. The tails keep `rke` and
# `scale`, as `no_bounds_risk_measure` states.
function no_bounds_risk_measure(r::GenericValueatRiskRange)
    return GenericValueatRiskRange(;
                                   settings = rebuild_struct(r.settings, (; ub = nothing)),
                                   loss = no_bounds_risk_measure(r.loss),
                                   gain = no_bounds_risk_measure(r.gain))
end
function no_bounds_no_risk_expr_risk_measure(r::GenericValueatRiskRange)
    return GenericValueatRiskRange(;
                                   settings = RiskMeasureSettings(; rke = false,
                                                                  scale = one(r.settings.scale)),
                                   loss = no_bounds_risk_measure(r.loss),
                                   gain = no_bounds_risk_measure(r.gain))
end
function (r::GenericValueatRiskRange)(x::VecNum)
    @argcheck(supports_precomputed_returns(r),
              ArgumentError("a ValueatRisk tail with DistributionValueatRisk and a distributionally robust tail read the portfolio weights, not a returns vector, so GenericValueatRiskRange cannot evaluate them on a returns vector. Call the range on the weights, `r(w, X, fees)`, or use `expected_risk`.\nGot\nloss => $(nameof(typeof(r.loss)))\ngain => $(nameof(typeof(r.gain)))"))
    b_lo, e_lo = tail_loss_parts(r.loss, x)
    b_hi, e_hi = tail_loss_parts(r.gain, -x)
    # The level of the returns is in the first terms alone, so it cancels with no rounding.
    v = (b_lo + b_hi) + (e_lo + e_hi)
    return isinf(b_lo + e_lo) && isinf(b_hi + e_hi) ? infinite_range_limit(r, x, v) : v
end
"""
    tail_loss_parts(r::AbstractRiskMeasure, x::VecNum) -> Tuple
    tail_loss_parts(r::ConditionalValueatRisk, x::VecNum) -> Tuple

Return the value of a tail measure of a range as two terms. The first one holds the level of the returns, and the second one does not.

The level of the returns is in the two tails of a range with opposite signs, so it cancels from their sum. When the two tails are only numbers, each of them carries the rounding of the level. A [`GenericValueatRiskRange`](@ref) adds the first terms and the second terms apart. Each term is then a sum of differences of returns.

  - A [`ConditionalValueatRisk`](@ref) gives the two terms of [`conditional_tail_parts!`](@ref).
  - The value of a [`ValueatRisk`](@ref) or a [`WorstRealisation`](@ref) is one loss. Its second term is zero.
  - Another tail comes from a search or a solver, and gives one number. The precision of that method is the precision of the range.

# Arguments

  - `r`: Tail measure of a range.
  - `x`: Series that the tail reads. The function does not change it.

# Returns

  - `(b, e)`: The two terms. Their sum is the value of the tail.

# Related

  - [`conditional_tail_parts!`](@ref)
  - [`GenericValueatRiskRange`](@ref)
"""
function tail_loss_parts(r::AbstractRiskMeasure, x::VecNum)
    v = r(x)
    return v, zero(v)
end
function tail_loss_parts(r::ConditionalValueatRisk, x::VecNum)
    w = checked_observation_weights(r.w, x)
    return conditional_tail_parts!(isnothing(w) ? copy(x) : x, r.alpha, w)
end
"""
    infinite_range_limit(r::AbstractRangeRiskMeasure, x::VecNum, v::Number) -> Number

Return the limit of a range whose two tails are infinite.

The functor of a range adds the value of its loss tail and the value of its gain tail. An infinite return that enters the two tails makes one of them ``+\\infty`` and the other ``-\\infty``, and their sum `v` is `NaN`. Two tails of ``+\\infty`` can also cancel, because at the level one each tail is the mean of the sample. The value is the limit of the range as the infinite returns grow together without bound.

# Mathematical definition

Each tail is positively homogeneous, so the infinite returns alone give the growth of the range:

```math
\\begin{align}
x_t(M) &= \\begin{cases} M s_t & \\lvert x_t \\rvert = \\infty\\,, \\\\ x_t & \\text{otherwise}\\,, \\end{cases} \\\\
\\underset{M \\to \\infty}{\\lim} \\frac{\\mathcal{R}(\\boldsymbol{x}(M))}{M} &= \\mathcal{R}(\\boldsymbol{s})\\,.
\\end{align}
```

Where:

  - $(math_dict[:xret])
  - ``\\boldsymbol{s}``: Signs of the infinite returns, with zero at each finite return.
  - ``M``: Size of the infinite returns.
  - ``\\mathcal{R}``: The range, ``\\mathcal{R}_{\\mathrm{loss}}(\\boldsymbol{x}) + \\mathcal{R}_{\\mathrm{gain}}(-\\boldsymbol{x})``.

The limit is ``+\\infty`` where ``\\mathcal{R}(\\boldsymbol{s})`` is above zero, and ``-\\infty`` where it is below zero. At zero, the infinite parts of the two tails cancel. The range then does not change with ``M``, so a finite ``M`` gives the limit. This occurs in three cases:

  - The two tails read the same return.
  - Each tail is the expected value of the sample, at the level one.
  - Every return is infinite with one sign.

The two tails of a [`GenericValueatRiskRange`](@ref) can also have different observation weights. Then the infinite parts can cancel by coincidence at levels below one, and the function gives the range of the series of step 4.

# Algorithm

 1. Take the two tails with [`range_tails`](@ref), and resolve the observation weights of each one with [`tail_with_weights`](@ref).
 2. When a return of positive weight in a tail is `NaN`, return `NaN`.
 3. Evaluate the two tails on the signs ``\\boldsymbol{s}``. When the size of their sum is above its rounding, return the infinity of the sign of the sum. The rounding is [`budget_rounding`](@ref) of the number of returns, times the sum of the two tails on losses of the sizes ``\\lvert s_t \\rvert``. The terms inside a tail can cancel too, so the value of the tail does not give its rounding. A tail that comes from a root search has a rounding of this order at a sum of zero.
 4. Otherwise, move each infinite return to the nearest finite return, which keeps the order of the returns. Return the sum of the two tails on that series. When no return is finite, each return moves to zero.

# Arguments

  - `r`: The range. Its two tails read a returns vector.
  - `x`: Return series. The function does not change it.
  - `v`: The sum of the two tails, `NaN` or infinite. It gives the type of the result.

# Returns

  - `v::Number`: The limit of the range. It is `NaN` when a return of positive weight is `NaN`.

# Related

  - [`tail_with_weights`](@ref)
  - [`infinite_tail_range`](@ref): the same limit for a [`ConditionalValueatRiskRange`](@ref), from the coefficients of the returns.
  - [`range_tails`](@ref)
  - [`budget_rounding`](@ref)
  - [`ValueatRiskRange`](@ref)
  - [`EntropicValueatRiskRange`](@ref)
  - [`RelativisticValueatRiskRange`](@ref)
  - [`PowerNormValueatRiskRange`](@ref)
  - [`GenericValueatRiskRange`](@ref)
"""
function infinite_range_limit(r::AbstractRangeRiskMeasure, x::VecNum, v::Number)
    tails = range_tails(r)
    loss, w_loss = tail_with_weights(tails.loss, x)
    gain, w_gain = tail_with_weights(tails.gain, -x)
    if any(w -> any(isnan, first(positive_weight_losses(x, w))), (w_loss, w_gain))
        return oftype(v, NaN)
    end
    s = map(y -> isinf(y) ? sign(y) : zero(y), x)
    a = loss(s)
    b = gain(-s)
    #! The signs inside one tail can cancel, as `-Inf` and `Inf` do at the level one. The tail is
    #! then only rounding, so the scale comes from the tails of the sizes. See issue #3258.
    m = .-abs.(s)
    lim = budget_rounding(length(x), v, x, sel(w_loss, x), sel(w_gain, x))
    if abs(a + b) > lim * (abs(loss(m)) + abs(gain(m)))
        return oftype(v, copysign(Inf, a + b))
    end
    F = filter(isfinite, x)
    lo, hi = isempty(F) ? (zero(eltype(x)), zero(eltype(x))) : extrema(F)
    y = clamp.(x, lo, hi)
    return oftype(v, loss(y) + gain(-y))
end
"""
    tail_with_weights(r::AbstractRiskMeasure, x::VecNum) -> Tuple
    tail_with_weights(r::WorstRealisation, x::VecNum) -> Tuple

Return a tail measure with its observation weights resolved on the series `x`, and those weights.

[`infinite_range_limit`](@ref) evaluates a tail on series that differ from the returns. An [`AbstractDynamicWeights`](@ref) computes its weights from the data, so the function takes them from the returns one time. A [`WorstRealisation`](@ref) has no weights.

# Arguments

  - `r`: Tail measure of a range.
  - `x`: Series that the tail reads.

# Returns

  - `(r, w)`: The tail with the resolved weights, and the weights, or `nothing` for equal weights.

# Related

  - [`infinite_range_limit`](@ref)
  - [`checked_observation_weights`](@ref)
"""
function tail_with_weights(r::AbstractRiskMeasure, x::VecNum)
    w = checked_observation_weights(r.w, x)
    return rebuild_struct(r, (; w = w)), w
end
function tail_with_weights(r::WorstRealisation, ::VecNum)
    return r, nothing
end
"""
    infinite_robust_range_limit(r::GenericValueatRiskRange, w::VecNum, x::VecNum, v::Number)
        -> Number

Return the limit of a range that has a distributionally robust tail, when its two tails are infinite.

The rule is the rule of [`infinite_range_limit`](@ref). The infinite returns of the series grow together, and the sign of the growth of the range is the sign of the infinity. [`tail_growth`](@ref) gives the growth of each tail.

When the growth is zero, the infinite parts of the two tails cancel. A robust tail does not keep its value when an infinite return moves to a finite size. Its ball can also move that return. The function thus has no finite value to give, and it returns `NaN`.

# Algorithm

 1. When no return is infinite, return `v`. The infinity then comes from a tail that is infinite on each sample, such as a robust tail with a short at the level zero.
 2. Add the growth of the loss tail on the signs of the infinite returns and the growth of the gain tail on the negated signs.
 3. When the size of the sum is above its rounding, return the infinity of its sign. The rounding is [`budget_rounding`](@ref) of the number of returns, times the sum of the two growths on losses of the sizes of the signs.
 4. Otherwise, return `NaN`.

# Arguments

  - `r`: The range.
  - `w`: Portfolio weights, ``N \\times 1``.
  - `x`: Net returns of `w`, ``T \\times 1``.
  - `v`: The sum of the two tails. It gives the type of the result.

# Returns

  - `v::Number`: The limit of the range, or `NaN` when the infinite parts cancel.

# Related

  - [`infinite_range_limit`](@ref)
  - [`tail_growth`](@ref)
  - [`GenericValueatRiskRange`](@ref)
  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
"""
function infinite_robust_range_limit(r::GenericValueatRiskRange, w::VecNum, x::VecNum,
                                     v::Number)
    if !any(isinf, x)
        return v
    end
    s = map(y -> isinf(y) ? sign(y) : zero(y), x)
    g = tail_growth(r.loss, w, x, s) + tail_growth(r.gain, w, -x, -s)
    if isinf(g)
        return oftype(v, g)
    end
    # The signs inside one tail can cancel, so the scale comes from the tails of the sizes.
    m = .-abs.(s)
    lim = budget_rounding(length(x), v, x)
    a = tail_growth(r.loss, w, x, m) + tail_growth(r.gain, w, -x, m)
    #! The infinite parts cancel at a zero growth, and the exact limit has no form yet. See
    #! issue #3284.
    return oftype(v, abs(g) > lim * a ? copysign(Inf, g) : NaN)
end
"""
    tail_growth(r::AbstractRiskMeasure, w::VecNum, x::VecNum, s::VecNum) -> Number
    tail_growth(r::ValueatRisk{<:Any, <:Any, <:Any, <:DistributionValueatRisk}, w::VecNum,
                x::VecNum, s::VecNum) -> Number
    tail_growth(r::DistributionallyRobustConditionalValueatRisk, w::VecNum, x::VecNum,
                s::VecNum) -> Number

Return the growth of a tail of a range for each unit of the size of the infinite returns.

  - A tail that reads a returns vector is positively homogeneous, so its growth is its value on the signs.
  - A [`ValueatRisk`](@ref) with [`DistributionValueatRisk`](@ref) reads the moments of the prior and not the returns, so its growth is zero.
  - The ball of a [`DistributionallyRobustConditionalValueatRisk`](@ref) adds at most a constant to the value of the sample, as [`infinite_robust_tail_risk`](@ref) states. Its growth is thus the mean loss of the signs plus `l` times their Conditional Value-at-Risk. At the level zero, a ball with a positive radius moves the tail to the corner of its support, which does not grow. The growth is then the mean loss alone, and a short position makes the value infinite on each sample.

# Arguments

  - `r`: Tail measure of a range.
  - `w`: Portfolio weights, ``N \\times 1``.
  - `x`: Series that the tail reads, which gives the observation weights.
  - `s`: Signs of the infinite entries of the series, with zero at each finite entry.

# Returns

  - `g::Number`: The growth.

# Related

  - [`infinite_robust_range_limit`](@ref)
  - [`tail_with_weights`](@ref)
  - [`infinite_robust_tail_risk`](@ref)
"""
function tail_growth(r::AbstractRiskMeasure, ::VecNum, x::VecNum, s::VecNum)
    return first(tail_with_weights(r, x))(s)
end
function tail_growth(::ValueatRisk{<:Any, <:Any, <:Any, <:DistributionValueatRisk},
                     ::VecNum, ::VecNum, s::VecNum)
    return zero(eltype(s))
end
function tail_growth(r::DistributionallyRobustConditionalValueatRisk, w::VecNum, x::VecNum,
                     s::VecNum)
    ow = checked_observation_weights(r.w, x)
    g = ConditionalValueatRisk(; alpha = one(r.alpha), w = ow)(s)
    if iszero(r.alpha) && r.r > zero(r.r)
        return holds_short(w) ? oftype(g, Inf) : g
    end
    return g + r.l * ConditionalValueatRisk(; alpha = r.alpha, w = ow)(s)
end
"""
    range_tail_risk(r::AbstractRiskMeasure, w::VecNum, x::VecNum,
                    kind::AbstractRiskInputKind = risk_input_kind(r))
    range_tail_risk(r::Union{ValueatRisk{<:Any, <:Any, <:Any, <:DistributionValueatRisk},
                             ValueatRiskRange{<:Any, <:Any, <:Any, <:Any,
                                              <:DistributionValueatRisk}},
                    w::VecNum, x::VecNum)

Evaluate one tail of a range on the input that the tail reads.

[`gain_tail_risk`](@ref) calls this function for the gain tail of a range. It passes [`gain_tail_measure`](@ref) of the gain tail, `-w` and `-x`. The functor of a [`GenericValueatRiskRange`](@ref) on the weights and a [`GainTail`](@ref) reach it through [`gain_tail_risk`](@ref).

  - A tail that reads a return series, [`NetReturnsInput`](@ref), returns `r(x)`.
  - A tail that reads the weights alone, [`WeightsInput`](@ref), returns `r(w)`.
  - A [`ValueatRisk`](@ref) tail with [`DistributionValueatRisk`](@ref), [`WeightsReturnsFeesInput`](@ref), returns `r(w)`. It reads the moments of the prior against the weights. A [`ValueatRiskRange`](@ref) tail with that formulation does the same.
  - Any other [`WeightsReturnsFeesInput`](@ref) tail throws an `ArgumentError`. Its functor reads the asset returns and the fees, which this function does not take, so the value of a gain tail on the negated portfolio is not defined. The tails of a [`GenericValueatRiskRange`](@ref) never meet this method. [`gain_tail_risk`](@ref) values a [`SymmetricLowOrderMoment`](@ref), a [`DistributionallyRobustConditionalValueatRisk`](@ref) and a range that reads the weights before this method. A [`GainTail`](@ref) meets it only for a measure of a user that declares [`supports_gain_tail`](@ref) and no method of [`gain_tail_risk`](@ref).

The gain tail of a returns measure reads `-x`, not the net returns of `-w`. A fee does not change sign with the weights, so the two series are different when the portfolio pays a fee.

# Arguments

  - `r`: Tail measure.
  - `w::VecNum`: Portfolio weights vector `assets × 1`, negated for the gain tail.
  - `x::VecNum`: Net portfolio returns vector `observations × 1`, negated for the gain tail.
  - `kind::AbstractRiskInputKind`: Input kind of the tail, which selects the method.

# Validation

  - A [`WeightsReturnsFeesInput`](@ref) tail that is not a [`ValueatRisk`](@ref) or a [`ValueatRiskRange`](@ref) with [`DistributionValueatRisk`](@ref) throws an `ArgumentError`.

# Returns

  - `rk::Number`: The value of the tail.

# Related

  - [`GenericValueatRiskRange`](@ref)
  - [`GainTail`](@ref)
  - [`gain_tail_measure`](@ref)
  - [`risk_input_kind`](@ref)
  - [`DistributionValueatRisk`](@ref)
"""
function range_tail_risk(r::AbstractRiskMeasure, ::VecNum, ::VecNum,
                         ::WeightsReturnsFeesInput = risk_input_kind(r))
    return throw(ArgumentError("`$(typeof(r))` is a `WeightsReturnsFeesInput` risk measure, so a range cannot value it as a tail. Its functor reads the asset returns and the fees, and the gain tail of a range reads the negated weights and the negated net returns. Use a tail that reads the net returns or the weights alone, a `ValueatRisk` or a `ValueatRiskRange` with `DistributionValueatRisk`, a `LowOrderMoment` that is symmetric, or a range that reads the weights. For a measure of your own, declare a method of `PortfolioOptimisers.gain_tail_risk` that gives its value on the negated portfolio."))
end
function range_tail_risk(r::AbstractRiskMeasure, ::VecNum, x::VecNum, ::NetReturnsInput)
    return r(x)
end
function range_tail_risk(r::AbstractRiskMeasure, w::VecNum, ::VecNum, ::WeightsInput)
    return r(w)
end
function range_tail_risk(r::Union{ValueatRisk{<:Any, <:Any, <:Any,
                                              <:DistributionValueatRisk},
                                  ValueatRiskRange{<:Any, <:Any, <:Any, <:Any,
                                                   <:DistributionValueatRisk}}, w::VecNum,
                         ::VecNum)
    return r(w)
end
"""
    gain_tail_measure(r::AbstractRiskMeasure)
    gain_tail_measure(r::Union{ValueatRisk{<:Any, <:Any, <:Any, <:DistributionValueatRisk},
                               ValueatRiskRange{<:Any, <:Any, <:Any, <:Any,
                                                <:DistributionValueatRisk}})

Return the measure that the gain tail of a range evaluates on the negated portfolio.

  - The method for an [`AbstractRiskMeasure`](@ref) returns `r` unchanged. A tail that reads a return series reads the negated returns, and a tail that reads the weights alone reads the negated weights.
  - A [`ValueatRisk`](@ref) tail with [`DistributionValueatRisk`](@ref) is rebuilt with the law that [`gain_tail_distribution`](@ref) gives, the law of the standardised loss of `-w`. On `-w`, the rebuilt tail then equals the gain tail of a [`ValueatRiskRange`](@ref) with the same `dist`, also for a `Normal` with a nonzero mean. A law that is symmetric about zero is its own reflection, so the method returns `r` itself. A [`ValueatRiskRange`](@ref) tail with that formulation is rebuilt in the same way.

# Arguments

  - `r`: Gain tail of the range.

# Returns

  - `r`: The measure to evaluate on the negated portfolio.

# Related

  - [`GenericValueatRiskRange`](@ref)
  - [`GainTail`](@ref)
  - [`range_tail_risk`](@ref)
  - [`gain_tail_distribution`](@ref)
  - [`DistributionValueatRisk`](@ref)
"""
gain_tail_measure(r::AbstractRiskMeasure) = r
function gain_tail_measure(r::Union{ValueatRisk{<:Any, <:Any, <:Any,
                                                <:DistributionValueatRisk},
                                    ValueatRiskRange{<:Any, <:Any, <:Any, <:Any,
                                                     <:DistributionValueatRisk}})
    alg = rebuild_with_slots(r.formulation,
                             (; dist = gain_tail_distribution(r.formulation.dist)))
    return rebuild_with_slots(r, (; formulation = alg))
end
"""
    const SymmetricLowOrderMoment = LowOrderMoment{<:Any, <:Any, <:Option{<:VecNum},
                                                   <:Union{MeanAbsoluteDeviation,
                                                           SecondMoment{<:Any, <:FullDeviation},
                                                           EvenMoment{<:Any, <:Any, <:FullDeviation}}}

Alias for a [`LowOrderMoment`](@ref) that has one value on a portfolio and on the negated portfolio.

A moment of this kind reads the deviations of both signs alike, and its target, the mean of the portfolio, changes sign with the portfolio. A moment of the deviations below the target, and a moment about a target that holds a scalar, have two values.

# Related

  - [`LowOrderMoment`](@ref)
  - [`MeanAbsoluteDeviation`](@ref)
  - [`SecondMoment`](@ref)
  - [`EvenMoment`](@ref)
  - [`FullDeviation`](@ref)
  - [`supports_gain_tail`](@ref)
  - [`gain_tail_risk`](@ref)
"""
const SymmetricLowOrderMoment = LowOrderMoment{<:Any, <:Any, <:Option{<:VecNum},
                                               <:Union{MeanAbsoluteDeviation,
                                                       SecondMoment{<:Any, <:FullDeviation},
                                                       EvenMoment{<:Any, <:Any,
                                                                  <:FullDeviation}}}
"""
    gain_tail_risk(r::AbstractRiskMeasure, w, X, fees, kind::AbstractRiskInputKind = risk_input_kind(r))
    gain_tail_risk(r::SymmetricLowOrderMoment, w::VecNum, X::MatNum, fees::Option{<:Fees},
                   kind::WeightsReturnsFeesInput)
    gain_tail_risk(r::AbstractRangeRiskMeasure, w, X, fees, kind::WeightsReturnsFeesInput)
    gain_tail_risk(r::ValueatRiskRange{<:Any, <:Any, <:Any, <:Any, <:DistributionValueatRisk},
                   w::VecNum, X::MatNum, fees::Option{<:Fees},
                   kind::WeightsReturnsFeesInput)
    gain_tail_risk(r::DistributionallyRobustConditionalValueatRisk, w::VecNum, X::MatNum,
                   fees::Option{<:Fees}, kind::WeightsReturnsFeesInput)

Evaluate the measure `r` as the gain tail of a range, on the portfolio `w`.

  - The method for an [`AbstractRiskMeasure`](@ref) evaluates [`gain_tail_measure`](@ref) of `r` on `-w` and on the negated net returns, with [`range_tail_risk`](@ref).
  - A [`SymmetricLowOrderMoment`](@ref) has one value on both sides, so the method evaluates `r` on `w`.
  - A range that reads the weights exchanges the sides of its tails, as the builder of an [`AbstractRangeRiskMeasure`](@ref) does. The method returns the sum of the value of its loss tail as a gain tail and of the value of its gain tail on the portfolio.
  - A [`ValueatRiskRange`](@ref) with [`DistributionValueatRisk`](@ref) declares no tails, so the method evaluates [`gain_tail_measure`](@ref) of `r` on `-w`.
  - A [`DistributionallyRobustConditionalValueatRisk`](@ref) reads the negated net returns in its rows and `1 .- X` in its transport term, with the weights `w`. Its builder reads the same data under `loss = false`. The method gives that value with [`robust_tail_risk`](@ref).

A measure of your own that reads the weights, the returns and the fees, and that declares [`supports_gain_tail`](@ref), also declares a method of this function, `gain_tail_risk(r::MyRisk, w, X, fees, ::WeightsReturnsFeesInput)`. The methods for an [`AbstractRiskMeasure`](@ref) and for an [`AbstractRangeRiskMeasure`](@ref) with five arguments type only `r` and `kind`, so such a method needs no other type to be more specific. A fee keeps its sign when the weights change sign, so no generic value of such a measure on the negated portfolio exists. A range of your own with a formulation that fuses and declares no [`range_tails`](@ref) is such a measure, as the `# Interfaces` section of [`AbstractRangeRiskMeasure`](@ref) states.

# Arguments

  - $(arg_dict[:r])
  - `w::VecNum`: Portfolio weights vector `assets × 1`, not negated.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `fees::Option{<:Fees}`: The fees that the net returns pay, or `nothing`.
  - `kind::AbstractRiskInputKind`: Input kind of `r`, which selects the method (default: [`risk_input_kind`](@ref) of `r`).

# Returns

  - `rk::Number`: The value of the gain tail.

# Related

  - [`GainTail`](@ref)
  - [`RangeTails`](@ref)
  - [`range_tails`](@ref)
  - [`gain_tail_measure`](@ref)
  - [`range_tail_risk`](@ref)
  - [`risk_input_kind`](@ref)
"""
function gain_tail_risk(r::AbstractRiskMeasure, w, X, fees,
                        ::AbstractRiskInputKind = risk_input_kind(r))
    # The two methods that a method of a user meets type `r` and the kind alone, so that a
    # method of a user with untyped `w`, `X` and `fees` is more specific and not ambiguous.
    return range_tail_risk(gain_tail_measure(r), -w, -calc_net_returns(w, X, fees))
end
function gain_tail_risk(r::SymmetricLowOrderMoment, w::VecNum, X::MatNum,
                        fees::Option{<:Fees}, ::WeightsReturnsFeesInput)
    return r(w, X, fees)
end
function gain_tail_risk(r::DistributionallyRobustConditionalValueatRisk, w::VecNum,
                        X::MatNum, fees::Option{<:Fees}, ::WeightsReturnsFeesInput)
    return robust_tail_risk(r, -calc_net_returns(w, X, fees), w, X, -one(eltype(X)))
end
function gain_tail_risk(r::AbstractRangeRiskMeasure, w, X, fees, ::WeightsReturnsFeesInput)
    (; loss, gain) = range_tails(r)
    return gain_tail_risk(loss, w, X, fees) + expected_risk(gain, w, X, fees)
end
function gain_tail_risk(r::ValueatRiskRange{<:Any, <:Any, <:Any, <:Any,
                                            <:DistributionValueatRisk}, w::VecNum, ::MatNum,
                        ::Option{<:Fees}, ::WeightsReturnsFeesInput)
    return gain_tail_measure(r)(-w)
end
"""
$(DocStringExtensions.TYPEDEF)

Measures the gain tail of a range alone: the tail measure `r` on the negated portfolio.

The builders of an [`AbstractRangeRiskMeasure`](@ref) record a `GainTail` as the owner of the [`Frontier`](@ref) that the gain tail holds, as [`set_risk_frontier_owner!`](@ref) states. The tail measure itself is no owner, because on the portfolio it gives the value of a loss tail. The loss tail reads the portfolio, so it is its own owner.

# Mathematical definition

```math
\\begin{align}
\\mathrm{GainTail}(\\boldsymbol{x}) &= \\rho_{\\mathrm{gain}}(-\\boldsymbol{x})\\,.
\\end{align}
```

Where:

  - ``\\mathrm{GainTail}(\\boldsymbol{x})``: Value of the gain tail.
  - ``\\rho_{\\mathrm{gain}}``: Tail measure of the gains, the field `r`.
  - $(math_dict[:xret])

$(math_dict[:negated_upper_tail])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    GainTail(r::AbstractRiskMeasure) -> GainTail
    GainTail(; r::AbstractRiskMeasure) -> GainTail

Keywords correspond to the struct's fields.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `r`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `r`: Recursively viewed through [`port_opt_view`](@ref).

# Functor

    (r::GainTail)(w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing)

Evaluates the tail on the negated portfolio with [`gain_tail_risk`](@ref). The value of the range is the sum of the value of the loss tail and of this value. A [`WeightsReturnsFeesInput`](@ref) tail that no method of [`gain_tail_risk`](@ref) values throws an `ArgumentError`, as [`range_tail_risk`](@ref) states.

## Arguments

  - `w::VecNum`: Portfolio weights vector `assets × 1`.
  - `X::MatNum`: Returns matrix `observations × assets`.
  - `fees::Option{<:Fees}`: Optional [`Fees`](@ref) structure.

# Examples

```jldoctest
julia> r = PortfolioOptimisers.GainTail(WorstRealisation());

julia> r([1.0], [-0.1; 0.25; 0.5;;])
0.5
```

# Related

  - [`AbstractNonOptimisationRiskMeasure`](@ref)
  - [`AbstractRangeRiskMeasure`](@ref)
  - [`RangeTails`](@ref)
  - [`GenericValueatRiskRange`](@ref)
  - [`set_risk_frontier_owner!`](@ref)
  - [`gain_tail_risk`](@ref)
  - [`gain_tail_measure`](@ref)
  - [`range_tail_risk`](@ref)
"""
@propagatable @concrete struct GainTail <: AbstractNonOptimisationRiskMeasure
    """
    The point measure of the gains, the `gain` of a [`RangeTails`](@ref).
    """
    @fprop @vprop r
    function GainTail(r::AbstractRiskMeasure)
        return new{typeof(r)}(r)
    end
end
function GainTail(; r::AbstractRiskMeasure)::GainTail
    return GainTail(r)
end
# Deferrable and calibration slots — see `deferred_slots` and `calibration_slots`. The functor
# calls the tail directly, so these declarations are the only route to the slots of the tail.
deferred_slots(r::GainTail) = (; r = r.r)
calibration_slots(r::GainTail) = (; r = r.r)
# Evaluation entry points. The value reads the weights and the returns, and never a series alone.
risk_input_kind(::GainTail) = WeightsReturnsFeesInput()
supports_precomputed_returns(::GainTail)::Bool = false
function (r::GainTail)(w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing)
    return gain_tail_risk(r.r, w, X, fees)
end
"""
    supports_gain_tail(r::AbstractRiskMeasure) -> Bool
    supports_gain_tail(r::AbstractRangeRiskMeasure) -> Bool
    supports_gain_tail(r::Union{ValueatRiskRMs, OrderedWeightsArray, NoRisk}) -> Bool
    supports_gain_tail(r::Union{Variance, StandardDeviation, UncertaintySetVariance, Kurtosis,
                                BrownianDistanceVariance, SymmetricLowOrderMoment}) -> Bool
    supports_gain_tail(r::Union{Range, OrderedWeightsArrayRange, ValueatRiskRange}) -> Bool

Return whether the risk measure `r` can be the gain tail of an [`AbstractRangeRiskMeasure`](@ref).

A gain tail measures the negated portfolio. Its value reads the negated net returns, or the negated weights, as its [`risk_input_kind`](@ref) states, and its builder must build that value under `loss = false`. A builder that ignores the keyword builds the loss tail a second time, and the model then optimises a value that is not the value of the range. So [`RangeTails`](@ref) refuses a gain tail whose answer is `false`.

  - A measure answers `true` when its builder reads the side of its `loss` keyword. The tail measures of the returns, such as [`ConditionalValueatRisk`](@ref), [`WorstRealisation`](@ref) and [`OrderedWeightsArray`](@ref), do so.
  - A measure answers `true` when its value is the same on the negated portfolio, so that its builder needs no side. [`Variance`](@ref), [`StandardDeviation`](@ref), [`UncertaintySetVariance`](@ref), [`Kurtosis`](@ref), [`BrownianDistanceVariance`](@ref), [`Range`](@ref) and a [`SymmetricLowOrderMoment`](@ref) do so. A measure that reads a matrix reads the same matrix on both sides, so a lower semi-moment in the matrix keeps its side.
  - [`OrderedWeightsArrayRange`](@ref) and [`ValueatRiskRange`](@ref) answer `true`. A formulation of them that fuses its two tails builds the side that the keyword states, and a formulation that decomposes has tails with a side.
  - Any other range that decomposes answers for its loss tail, which it builds on the negated portfolio when the range is a gain tail. Its gain tail is then built on the portfolio, which each measure supports.
  - Every other measure answers `false`, such as a drawdown measure, a [`LowOrderMoment`](@ref) of any other kind, [`NegativeSkewness`](@ref), a tracking measure and [`TurnoverRiskMeasure`](@ref).

# Arguments

  - $(arg_dict[:r])

# Returns

  - `flag::Bool`: Whether `r` can be a gain tail.

# Related

  - [`AbstractRangeRiskMeasure`](@ref)
  - [`RangeTails`](@ref)
  - [`GainTail`](@ref)
  - [`gain_tail_measure`](@ref)
  - [`range_tails`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
supports_gain_tail(::AbstractRiskMeasure)::Bool = false
function supports_gain_tail(r::AbstractRangeRiskMeasure)::Bool
    return supports_gain_tail(range_tails(r).loss)
end
# The builder of each of these measures reads the side of its `loss` keyword.
function supports_gain_tail(::Union{ValueatRiskRMs, OrderedWeightsArray, NoRisk})::Bool
    return true
end
# The value of each of these measures is the same on the negated portfolio.
function supports_gain_tail(::Union{Variance, StandardDeviation, UncertaintySetVariance,
                                    Kurtosis, BrownianDistanceVariance,
                                    SymmetricLowOrderMoment})::Bool
    return true
end
# A formulation that fuses declares no `range_tails`, so these ranges answer for their type.
function supports_gain_tail(::Union{Range, OrderedWeightsArrayRange, ValueatRiskRange})::Bool
    return true
end
# A range with a tail that reads the weights reads the weights, the returns and the fees. The
# loss tail takes the input of its kind, and the gain tail takes the value of `gain_tail_risk`,
# as the model builds them. The gain tail of a `DistributionValueatRisk` reads the law of the
# negated standardised loss, and a distributionally robust gain tail reads `1 .- X`.
function (r::GenericValueatRiskRange)(w::VecNum, X::MatNum, fees::Option{<:Fees} = nothing)
    if supports_precomputed_returns(r)
        return r(calc_net_returns(w, X, fees))
    end
    loss = expected_risk(risk_input_kind(r.loss), r.loss, w, X, fees)
    gain = gain_tail_risk(r.gain, w, X, fees)
    v = loss + gain
    return if isinf(loss) && isinf(gain)
        infinite_robust_range_limit(r, w, calc_net_returns(w, X, fees), v)
    else
        v
    end
end
# Expected-risk input kind — see `risk_input_kind`. The kind follows the tails: a range whose
# tails both read a return series reads the net returns, and a range with a tail that reads
# the weights, a `ValueatRisk` with `DistributionValueatRisk` or a distributionally robust
# tail, reads the weights, the returns and the fees.
function risk_input_kind(r::GenericValueatRiskRange)
    return range_input_kind(risk_input_kind(r.loss), risk_input_kind(r.gain))
end
"""
    range_input_kind(loss::AbstractRiskInputKind, gain::AbstractRiskInputKind) -> AbstractRiskInputKind

Return the input kind of a [`GenericValueatRiskRange`](@ref) from the input kinds of its two tails.

A range whose two tails read a return series reads the net returns, [`NetReturnsInput`](@ref). A range with a tail that reads anything else reads the weights, the returns and the fees, [`WeightsReturnsFeesInput`](@ref). Its functor on the weights gives each tail the input that the tail reads.

# Arguments

  - `loss::AbstractRiskInputKind`: Input kind of the loss tail.
  - `gain::AbstractRiskInputKind`: Input kind of the gain tail.

# Returns

  - `kind::AbstractRiskInputKind`: Input kind of the range.

# Related

  - [`risk_input_kind`](@ref)
  - [`GenericValueatRiskRange`](@ref)
  - [`AbstractRiskInputKind`](@ref)
"""
range_input_kind(::NetReturnsInput, ::NetReturnsInput) = NetReturnsInput()
function range_input_kind(::AbstractRiskInputKind, ::AbstractRiskInputKind)
    return WeightsReturnsFeesInput()
end
# The range reads a precomputed return series only when both tails do.
function supports_precomputed_returns(r::GenericValueatRiskRange)
    return all(supports_precomputed_returns, (r.loss, r.gain))
end

export GenericValueatRiskRange
# The verbs the `# Interfaces` sections of `AbstractRiskMeasure` and `AbstractRangeRiskMeasure` name (ADR 0154).
public supports_gain_tail, gain_tail_risk
