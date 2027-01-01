"""
$(DocStringExtensions.TYPEDEF)

Objective function that minimises portfolio risk.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\min}\\; R(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:R_w])

The objective reads no return expression, so it admits a [`NoReturn`](@ref) term and a zero
`:ret`. It sets no floor on the return, so without a `settings.lb` on a term the solution can
have a negative expected return.

Page 82 of [markowitz1952](@cite) states the objective for the variance, as the minimum
variance for a given expected return. Equation 8.7 of [cajas2025](@cite) states it for a
general risk measure.

# Related

  - [`MaximumUtility`](@ref)
  - [`MaximumRatio`](@ref)
  - [`MaximumReturn`](@ref)
  - [`AbstractObjectiveFunction`](@ref)
  - [`JuMPReturnsSettings`](@ref)

# References

  - $(ref_dict[:markowitz1952]) Page 82.
  - $(ref_dict[:cajas2025]) Section 8.2.1, Equation 8.7.
"""
struct MinimumRisk <: AbstractObjectiveFunction end
"""
$(DocStringExtensions.TYPEDEF)

Objective function that maximises risk-adjusted utility.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\max}\\; \\mathrm{ret} - l\\, R(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - $(math_dict[:ret_model]) With one [`ArithmeticReturn`](@ref) term it is ``\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w}``.
  - $(math_dict[:w_port])
  - $(math_dict[:l_utility])
  - $(math_dict[:R_w])

The coefficient multiplies the whole risk, with no factor of one half. A caller who ports a
``\\tfrac{\\lambda}{2}`` convention halves their own ``\\lambda``.

Under a prior with a `horizon`, the return and the risk have one period. It is the horizon for a
risk of the moments, and one period of the data for a risk of the scenarios.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MaximumUtility(; l::Number = 2) -> MaximumUtility

Keywords correspond to the struct's fields.

## Validation

  - `l >= 0`.

# Related

  - [`MinimumRisk`](@ref)
  - [`MaximumRatio`](@ref)
  - [`MaximumReturn`](@ref)
  - [`AbstractObjectiveFunction`](@ref)

# References

  - $(ref_dict[:cajas2025]) Section 8.2.3, Equation 8.12. $(ref_dict[:no_original_source])
"""
@concrete struct MaximumUtility <: AbstractObjectiveFunction
    """
    $(field_dict[:l])
    """
    l
    function MaximumUtility(l::Number)
        @argcheck(l >= zero(l), DomainError(l, "l must be >= 0"))
        return new{typeof(l)}(l)
    end
end
function MaximumUtility(; l::Number = 2)
    return MaximumUtility(l)
end
"""
$(DocStringExtensions.TYPEDEF)

The factors that set the ceiling of the scale ``k`` of a maximum ratio from its estimate.

They act where the rows of the model do not bound ``k``. [`maximum_ratio_scale_ceiling`](@ref) estimates the ``k`` of the book that a ratio problem leans to, and the ceiling is `margin` times that estimate. The data do not give these factors. They size a big-M constant. A ceiling that is too small cuts the best book. A ceiling that is too large loosens the relaxation of the mixed-integer rows.

In the return form the solve checks the ceiling with its certificate, and the field `kceil` of [`JuMPOptimiser`](@ref) names the action when it fails. In the risk form no certificate checks it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ScaleCeilingEstimate(; margin::Number = 10, reach::Number = 100, reach_lcs::Number = 1000,
                         risk_cap::Number = 1000, span::Number = 1000, lead::Number = 2)
        -> ScaleCeilingEstimate

Keywords correspond to the struct's fields. The defaults are the factors of the estimate before they were fields, so a default gives the same ceiling.

## Validation

  - Each factor is finite and `> 0`.
  - `margin > lead`, so the clause of the smallest excess return does not lower the ceiling below the largest ``k`` of the book of that asset.

# Examples

```jldoctest
julia> MaximumRatio(; kest = ScaleCeilingEstimate(; margin = 20)).kest.margin
20
```

# Related

  - [`MaximumRatio`](@ref)
  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`tangency_excess_estimate`](@ref)
  - [`scale_ceiling`](@ref)
"""
@concrete struct ScaleCeilingEstimate <: AbstractAlgorithm
    """
    Factor of the ceiling over the estimate of ``k``. It multiplies the estimate of the tangency book, and the corner of a lifted variance where no asset earns above the rate. It also multiplies the least ``k`` of a book where the least excess return of the relaxation counts as zero.
    """
    margin
    """
    The largest divisor of the mean excess return in the clause of the smallest excess return of [`tangency_excess_estimate`](@ref), with no linear constraint.
    """
    reach
    """
    The count of `reach` where the model holds a linear constraint, which can hold the book in the asset of the smallest return.
    """
    reach_lcs
    """
    The largest factor of the estimate of ``k`` in the risk form over the normalisation divided by the mean excess return.
    """
    risk_cap
    """
    The largest divisor of the mean excess return that gives the estimate of the excess return of the tangency book.
    """
    span
    """
    Factor of the ceiling over the largest ``k`` of a long-only book that holds the asset of the smallest excess return. The clause of the smallest excess return caps the estimate of the excess return at `margin / lead` times that return.
    """
    lead
    function ScaleCeilingEstimate(margin::Number, reach::Number, reach_lcs::Number,
                                  risk_cap::Number, span::Number, lead::Number)
        for (v, n) in ((margin, :margin), (reach, :reach), (reach_lcs, :reach_lcs),
                       (risk_cap, :risk_cap), (span, :span), (lead, :lead))
            assert_finite(v, n)
            assert_gt0(v, n)
        end
        @argcheck(margin > lead,
                  DomainError((margin, lead),
                              "margin must be > lead, so the ceiling is above the largest `k` of the book of the asset of the smallest excess return"))
        return new{typeof(margin), typeof(reach), typeof(reach_lcs), typeof(risk_cap),
                   typeof(span), typeof(lead)}(margin, reach, reach_lcs, risk_cap, span,
                                               lead)
    end
end
function ScaleCeilingEstimate(; margin::Number = 10, reach::Number = 100,
                              reach_lcs::Number = 1000, risk_cap::Number = 1000,
                              span::Number = 1000, lead::Number = 2)::ScaleCeilingEstimate
    return ScaleCeilingEstimate(margin, reach, reach_lcs, risk_cap, span, lead)
end
"""
$(DocStringExtensions.TYPEDEF)

Gives the floor of the scale ``k`` of a ratio problem or of a risk budgeting problem.

An instance is the default `min_k` of [`MaximumRatio`](@ref) and of [`RiskBudgeting`](@ref). The floor keeps the solver off ``k = 0``, where the weights ``\\boldsymbol{w} = \\boldsymbol{y} / k`` have no finite value. It is `margin` times a scale that the problem fixes. [`set_maximum_ratio_scale_floor!`](@ref) and [`risk_budgeting_scale_floor`](@ref) state the two formulas and the limits of the margin.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ScaleFloorEstimate(; margin::Number = 1e-4) -> ScaleFloorEstimate

Keywords correspond to the struct's fields.

## Validation

  - `margin >= 0`, and `margin` is finite.

# Examples

```jldoctest
julia> ScaleFloorEstimate()
ScaleFloorEstimate
  margin ┴ Float64: 0.0001

julia> ScaleFloorEstimate()(1.0, [0.01, 0.02], 0.0)
0.0001

julia> ScaleFloorEstimate()(0.5)
0.0002
```

# Related

  - [`MaximumRatio`](@ref)
  - [`RiskBudgeting`](@ref)
  - [`ScaleCeilingEstimate`](@ref)
  - [`set_maximum_ratio_scale_floor!`](@ref)
  - [`risk_budgeting_scale_floor`](@ref)
"""
@concrete struct ScaleFloorEstimate <: AbstractAlgorithm
    """
    The share of the scale of the problem that the floor takes. A margin of zero turns the floor off.
    """
    margin
    function ScaleFloorEstimate(margin::Number)
        assert_nonempty_nonneg_finite_val(margin, :margin)
        return new{typeof(margin)}(margin)
    end
end
function ScaleFloorEstimate(; margin::Number = 1e-4)::ScaleFloorEstimate
    return ScaleFloorEstimate(margin)
end
function (f::ScaleFloorEstimate)(ohf::Number, mu::Num_VecNum, rf::Number)::Number
    return f.margin * ohf / max(ohf, maximum(mu) - rf)
end
function (f::ScaleFloorEstimate)(bgt::Number)::Number
    k = f.margin / bgt
    return ifelse(iszero(bgt), zero(k), k)
end
"""
$(DocStringExtensions.TYPEDEF)

Objective function that maximises the risk-adjusted Sharpe-type ratio.

Pages 122 and 123 of [sharpe1966](@cite) state the ratio for the standard deviation, and name
it the reward-to-variability ratio. The ratio reads the aggregate return. Its numerator is the model's one return expression,
whatever number of terms built it, so `rf` is one rate on that expression. A term that is not
in return units leaves the numerator through `settings.rte = false`, not through a rate of its
own.

Under a prior with a `horizon`, the numerator has the period of the risk. A risk of the moments,
such as a variance, gives a return over the horizon, and `rf` is a rate over the horizon. A risk
of the scenarios gives a return over one period, and `rf` is a rate over one period. A bound on a
return term stands alone, so it keeps the mean over the horizon.

The model solves the ratio in homogenised weights, and [`set_max_ratio_return_constraints!`](@ref)
picks one of two normalisations for it. In the risk form, every row of the model holds at
``\\boldsymbol{y} = \\boldsymbol{0}``, ``k = 0``, so [`set_maximum_ratio_scale_floor!`](@ref)
bounds ``k`` below by ``k_{\\min}``. The floor binds only when no feasible portfolio's return
expression is more than ``r_f``. A mean uncertainty set of a large radius can cause this, and
so can a fee or a market impact cost that is more than every expected return. A term that
deducts a worst-case penalty or a charge forces the risk form, because the return form has no
solution in these cases. Thus a ``k`` equal to its floor shows that the objective never went
above zero. The weights then maximise the return expression at that scale, not the ratio. The
field `min_k` lets a caller read and set the floor. Its default, a [`ScaleFloorEstimate`](@ref),
applies to the risk form alone. A number or a function applies to both forms. A function takes
`ohf`, the characteristic and `rf`, and returns the floor. `min_k = 0` turns the floor off and
keeps only ``k \\geq 0``.

The field `rtol` is the relative tolerance of the ceiling of ``k`` that sizes the big-M
constant of a mixed-integer row ([`scale_ceiling`](@ref)). A larger `rtol` treats more least
excess returns as zero, and the solve then checks the certificate of an estimate.
Where the rows of the model do not bound ``k``, the ceiling is an estimate, and the field
`kest`, a [`ScaleCeilingEstimate`](@ref), holds its factors.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\max}\\; \\frac{\\mathrm{ret} - r_f}{R(\\boldsymbol{w})}\\,.
\\end{align}
```

The quotient is not concave, so the model solves an equivalent programme in
``\\boldsymbol{y} = k \\boldsymbol{w}``, with ``k \\geq 0``, and recovers
``\\boldsymbol{w} = \\boldsymbol{y} / k``. Every constraint of the model is homogeneous in
``(\\boldsymbol{y}, k)``, and one of two normalisations fixes the scale:

```math
\\begin{align}
\\text{return form:} &\\quad \\underset{\\boldsymbol{y},\\, k}{\\min}\\; R(\\boldsymbol{y}) \\quad \\text{s.t.} \\quad \\mathrm{ret}(\\boldsymbol{y}) - r_f k = \\mathrm{ohf}\\,, \\\\
\\text{risk form:} &\\quad \\underset{\\boldsymbol{y},\\, k}{\\max}\\; \\mathrm{ret}(\\boldsymbol{y}) - r_f k \\quad \\text{s.t.} \\quad R(\\boldsymbol{y}) \\leq \\mathrm{ohf}\\,.
\\end{align}
```

The model builds the risk on ``\\boldsymbol{y}``, so a risk expression of degree ``d`` in
``(\\boldsymbol{y}, k)`` equals ``k^{d} R(\\boldsymbol{w})``. The return form then fixes
``k = \\mathrm{ohf} / (\\mathrm{ret} - r_f)`` and minimises
``\\mathrm{ohf}^{d} R(\\boldsymbol{w}) / (\\mathrm{ret} - r_f)^{d}``. The risk form meets its
bound at ``k = (\\mathrm{ohf} / R(\\boldsymbol{w}))^{1/d}`` and maximises
``k (\\mathrm{ret} - r_f)``. Both forms reach the maximiser of

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\max}\\; \\frac{\\mathrm{ret} - r_f}{R(\\boldsymbol{w})^{1/d}}\\,,
\\end{align}
```

and neither maximiser depends on ``\\mathrm{ohf}``.

Where:

  - $(math_dict[:ret_model]) With one [`ArithmeticReturn`](@ref) term it is ``\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w}``.
  - $(math_dict[:w_port])
  - $(math_dict[:y_homog])
  - $(math_dict[:k_budget])
  - $(math_dict[:r_f_ratio])
  - $(math_dict[:R_w])
  - $(math_dict[:ohf_ratio])
  - $(math_dict[:d_homog]) Here it is the degree of the expression that the model builds.
  - $(math_dict[:k_min])
  - ``\\mathbf{\\Sigma}``: The covariance matrix of the variance.
  - ``\\sigma(\\boldsymbol{w})``: The portfolio's standard deviation, ``\\sqrt{\\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}}``.
  - $(math_dict[:W_lift])

The degree belongs to the expression that the model builds, and a variance can build one of
either degree:

  - A measure of degree one, such as [`StandardDeviation`](@ref) or [`ConditionalValueatRisk`](@ref), gives the first quotient.
  - [`Variance`](@ref) in the [`SquaredSOCRiskExpression`](@ref) or [`QuadraticRiskExpression`](@ref) formulation builds ``\\boldsymbol{y}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{y} = k^{2} \\sigma^{2}(\\boldsymbol{w})``, of degree two. The model maximises ``(\\mathrm{ret} - r_f) / \\sigma(\\boldsymbol{w})``, the Sharpe ratio.
  - A variance on a lifted weight matrix reads the corner of the lift, and its `ratio_formulation` field selects the corner of its objective term. The semidefinite [`Variance`](@ref) is one: it holds risk-contribution rows `rc`, the constraints hold a [`SemiDefinitePhylogeny`](@ref), or the optimiser is [`FactorRiskContribution`](@ref). The box, the ellipsoid and the norm ball of [`UncertaintySetVariance`](@ref) are the others.
      + [`SquareRootRatio`](@ref), the default, builds ``\\mathrm{tr}(\\mathbf{\\Sigma} \\mathbf{W}_c)`` with ``c\\,\\mathbf{W}_c \\succeq \\boldsymbol{y}\\boldsymbol{y}^\\intercal`` and a constant ``c``. The term is at least ``k^{2} \\sigma^{2}(\\boldsymbol{w}) / c``, with equality at rank one, so it has degree two, and the model maximises the Sharpe ratio.
      + [`LinearRatio`](@ref) builds ``\\mathrm{tr}(\\mathbf{\\Sigma} \\mathbf{W})`` with ``k\\,\\mathbf{W} \\succeq \\boldsymbol{y}\\boldsymbol{y}^\\intercal``. The trace is at least ``k \\sigma^{2}(\\boldsymbol{w})``, with equality at rank one, so it has degree one, and the model maximises ``(\\mathrm{ret} - r_f) / \\sigma^{2}(\\boldsymbol{w})``, the excess return per unit of variance.

A bound on a lifted variance reads the lift with the corner ``k`` under both, because the
row ``R \\leq u\\,k`` needs degree one. [`set_sdp_objective_lift!`](@ref) states the lift of the
objective.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MaximumRatio(; rf::Number = 0.0, ohf::Option{<:Number} = nothing,
                 min_k::Union{Number, Function, ScaleFloorEstimate} = ScaleFloorEstimate(),
                 rtol::Option{<:Number} = nothing,
                 kest::ScaleCeilingEstimate = ScaleCeilingEstimate()) -> MaximumRatio

Keywords correspond to the struct's fields.

## Validation

  - If `ohf` is provided: `ohf > 0`.
  - If `min_k` is a number: `min_k >= 0`, and `min_k` is finite. The number of a rule is checked where the model takes it.
  - If `rtol` is provided: it is finite, and `0 <= rtol < 1`.

# Related

  - [`MinimumRisk`](@ref)
  - [`MaximumUtility`](@ref)
  - [`MaximumReturn`](@ref)
  - [`AbstractObjectiveFunction`](@ref)
  - [`set_max_ratio_return_constraints!`](@ref)
  - [`set_maximum_ratio_normalisation!`](@ref)
  - [`set_maximum_ratio_scale_floor!`](@ref)
  - [`ScaleFloorEstimate`](@ref)

# References

  - $(ref_dict[:sharpe1966]) Pages 122-123.
  - $(ref_dict[:charnescooper1962])
  - $(ref_dict[:schaibleibaraki1983])
  - $(ref_dict[:cajas2025]) Section 8.2.4, Equations 8.13 to 8.16. $(ref_dict[:no_original_source])
"""
@concrete struct MaximumRatio <: AbstractObjectiveFunction
    """
    $(field_dict[:rf])
    """
    rf
    """
    $(field_dict[:ohf])
    """
    ohf
    """
    $(field_dict[:min_k])
    """
    min_k
    """
    $(field_dict[:rtol_kceil])
    """
    rtol
    """
    The factors of the estimate of the ceiling of `k` where the rows of the model do not bound it, a [`ScaleCeilingEstimate`](@ref).
    """
    kest
    function MaximumRatio(rf::Number, ohf::Option{<:Number},
                          min_k::Union{Number, Function, ScaleFloorEstimate},
                          rtol::Option{<:Number}, kest::ScaleCeilingEstimate)
        if !isnothing(ohf)
            @argcheck(ohf > zero(ohf), DomainError(ohf, "ohf must be > 0"))
        end
        assert_nonempty_nonneg_finite_val(min_k, :min_k)
        if !isnothing(rtol)
            assert_nonempty_nonneg_finite_val(rtol, :rtol)
            @argcheck(rtol < one(rtol), DomainError(rtol, "rtol must be < 1"))
        end
        return new{typeof(rf), typeof(ohf), typeof(min_k), typeof(rtol), typeof(kest)}(rf,
                                                                                       ohf,
                                                                                       min_k,
                                                                                       rtol,
                                                                                       kest)
    end
end
function MaximumRatio(; rf::Number = 0.0, ohf::Option{<:Number} = nothing,
                      min_k::Union{Number, Function, ScaleFloorEstimate} = ScaleFloorEstimate(),
                      rtol::Option{<:Number} = nothing,
                      kest::ScaleCeilingEstimate = ScaleCeilingEstimate())
    return MaximumRatio(rf, ohf, min_k, rtol, kest)
end
"""
$(DocStringExtensions.TYPEDEF)

Objective function that maximises the model's return expression.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\max}\\; \\mathrm{ret}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:ret_model])

The objective reads the aggregate expression, not ``\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w}``.
A [`LogarithmicReturn`](@ref) term contributes a mean logarithmic return, and several terms
contribute their weighted sum. The objective sets no ceiling on the risk. Without a
`settings.ub` on a risk measure, the solution puts the most weight that the other
constraints let it put on the assets of the highest return. Pages 77 to 79 of
[markowitz1952](@cite) state this rule, and reject it because it never gives a diversified
portfolio.

# Related

  - [`MinimumRisk`](@ref)
  - [`MaximumUtility`](@ref)
  - [`MaximumRatio`](@ref)
  - [`AbstractObjectiveFunction`](@ref)
  - [`MaximumElementReturn`](@ref)

# References

  - $(ref_dict[:markowitz1952]) Pages 77-79.
"""
struct MaximumReturn <: AbstractObjectiveFunction end
"""
$(DocStringExtensions.TYPEDEF)

Internal objective that maximises the expression of one return term.

Only the corner solves of the return frontier use it, and it is not part of the public API.
With several terms, the span of term ``i`` comes from a portfolio that maximised term ``i``
alone. The corner that maximises the aggregate return gives a span that changes with the
`scale` of the other terms. That span can have `min_risk_rt > max_return_rt`, which makes the sweep range
descend.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\max}\\; \\mathrm{ret}_i\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:ret_i_term])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MaximumElementReturn(i::Integer) -> MaximumElementReturn

The argument corresponds to the struct's field. The type takes a positional argument alone,
because it has one field and no caller outside the frontier builds it.

## Validation

  - `i > 0`. [`assert_no_return_objective_compatibility`](@ref) checks the other half of the
    domain, `i <= length(ret)`, when the model is built, because it is the first function
    that sees the return terms.

# Related

  - [`MaximumReturn`](@ref)
  - [`compute_ret_lbs`](@ref)
  - [`assert_no_return_objective_compatibility`](@ref)
"""
@concrete struct MaximumElementReturn <: AbstractObjectiveFunction
    """
    $(field_dict[:i_ret_term])
    """
    i
    function MaximumElementReturn(i::Integer)
        @argcheck(i > zero(i), DomainError(i, "i must be > 0"))
        return new{typeof(i)}(i)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when the model's `:ret` expression is identically zero.

The guard tests the state of the expression, not the type of the term. A term is out of
`:ret` when it is a [`NoReturn`](@ref), or when its `settings.rte` is `false`. The predicate
tests the two conditions in one quantifier.

`:ret` is the weighted sum of the terms, so it is zero exactly when every term is out of it.
Each term can be out for either of the two conditions. Two separate tests joined with `||`
miss a vector that mixes the conditions:

```julia
r = [NoReturn(), ArithmeticReturn(; settings = JuMPReturnsSettings(; rte = false))]
```

Every term here is out of `:ret`, yet `all(isa NoReturn) || all(!rte)` returns `false`. Only
`all(isa NoReturn || !rte)` returns `true`. The risk side composes two tests instead, because
its two halves carry different quantifiers, see [`zero_risk_expression_flag`](@ref).

One real term beside a `NoReturn` leaves `:ret` non-zero, so `[ArithmeticReturn(), NoReturn()]`
solves under every objective, and no guard refuses it. [`set_return_constraints!`](@ref)
refuses an empty vector on its own.

# Mathematical definition

```math
\\begin{align}
\\mathrm{flag} &= \\bigwedge_{i=1}^{n} \\left(\\mathrm{none}_i \\lor \\lnot\\, \\mathrm{rte}_i\\right)\\,.
\\end{align}
```

Where:

  - ``n``: Number of return terms, one for a single term. An empty vector gives `false`.
  - ``\\mathrm{none}_i``: Whether term ``i`` is a [`NoReturn`](@ref).
  - ``\\mathrm{rte}_i``: The `settings.rte` flag of term ``i``.

# Related

  - [`NoReturn`](@ref)
  - [`assert_no_return_objective_compatibility`](@ref)
  - [`assert_return_term_required`](@ref)
  - [`zero_risk_expression_flag`](@ref)
"""
function zero_return_expression_flag(r)::Bool
    return if isa(r, AbstractVector)
        !isempty(r) && all(x -> isa(x, NoReturn) || !x.settings.rte, r)
    else
        isa(r, NoReturn) || !r.settings.rte
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assert that an objective which reads the return expression is given a non-zero one.

The function dispatches on the objective. Three objectives read `:ret`, and the function
refuses them when `:ret` is zero. Every other objective takes the fallback, which does
nothing, because [`MinimumRisk`](@ref) and [`MaximumUtility`](@ref) accept a zero `:ret`.

| Objective                      | Refused when                     |
|:------------------------------ |:-------------------------------- |
| [`MaximumReturn`](@ref)        | every term is out of `:ret`      |
| [`MaximumRatio`](@ref)         | every term is out of `:ret`      |
| [`MaximumElementReturn`](@ref) | term `i` is a [`NoReturn`](@ref) |

The first two read [`zero_return_expression_flag`](@ref), so they see both ways in which a
term leaves the expression. [`MaximumElementReturn`](@ref) reads one index and ignores
`settings.rte`. It maximises `ret_i`, which the builder registers for each value of the flag.
Thus a `false` flag takes the term out of the sum and does not change the objective. Only a
`NoReturn` makes `ret_i` itself zero.

[`set_return_constraints!`](@ref) calls this function when the model is built, not a
constructor. Each optimiser with an objective calls that function. These optimisers are
[`MeanRisk`](@ref), [`FactorRiskContribution`](@ref) and [`NearOptimalCentring`](@ref). The
cost is that a refusal comes when `optimise` runs, not at construction. A
[`TimeDependent`](@ref) schedule is resolved by then, so the function checks each fold on its
own. A callable schedule has no value until its fold exists. A check at construction can thus
reach only the vector schedules.

# Algorithm

 1. Under [`MaximumReturn`](@ref) or [`MaximumRatio`](@ref), refuse when [`zero_return_expression_flag`](@ref) is `true`.
 2. Under [`MaximumElementReturn`](@ref), check that `i` is at most the number of terms, before the next step indexes the terms.
 3. Under [`MaximumElementReturn`](@ref), refuse when term `i` is a [`NoReturn`](@ref).
 4. Under any other objective, do nothing.

# Validation

  - Under [`MaximumReturn`](@ref) or [`MaximumRatio`](@ref): `!zero_return_expression_flag(ret)`. Otherwise the function raises an `ArgumentError`.
  - Under [`MaximumElementReturn`](@ref): `i <= length(ret)`. Otherwise the function raises a `DomainError`, as the constructor does for `i > 0`, because the two checks bound one domain.
  - Under [`MaximumElementReturn`](@ref): `!isa(ret[i], NoReturn)`. Otherwise the function raises an `ArgumentError`.

# Related

  - [`NoReturn`](@ref)
  - [`zero_return_expression_flag`](@ref)
  - [`assert_return_term_required`](@ref)
  - [`set_return_constraints!`](@ref)
"""
function assert_no_return_objective_compatibility(ret, ::AbstractObjectiveFunction)::Nothing
    return nothing
end
function assert_no_return_objective_compatibility(ret, ::MaximumReturn)::Nothing
    @argcheck(!zero_return_expression_flag(ret),
              ArgumentError("MaximumReturn needs a non-zero return expression, and every return term is out of it: each term is either a `NoReturn` or carries `settings.rte = false`. The objective would be identically zero, so every feasible portfolio is optimal and the solver would return an arbitrary one while reporting success. Use obj = MinimumRisk() or obj = MaximumUtility(), or give a return term that is in the expression."))
    return nothing
end
function assert_no_return_objective_compatibility(ret, ::MaximumRatio)::Nothing
    @argcheck(!zero_return_expression_flag(ret),
              ArgumentError("MaximumRatio needs a non-zero return expression, and every return term is out of it: each term is either a `NoReturn` or carries `settings.rte = false`. The ratio's homogenisation variable `k` collapses to zero when `rf > 0`, and the problem returns an arbitrary feasible point when `rf = 0`. Use obj = MinimumRisk() or obj = MaximumUtility(), or give a return term that is in the expression."))
    return nothing
end
function assert_no_return_objective_compatibility(ret, obj::MaximumElementReturn)::Nothing
    i = obj.i
    rets = isa(ret, AbstractVector) ? ret : (ret,)
    @argcheck(i <= length(rets),
              DomainError(i,
                          "i must be <= the number of return terms; ret has $(length(rets)) $(length(rets) == 1 ? "term" : "terms")"))
    @argcheck(!isa(rets[i], NoReturn),
              ArgumentError("MaximumElementReturn($i) needs a non-zero return term at index $i, and that term is a `NoReturn`, whose expression is identically zero. The objective would be identically zero, so every feasible portfolio is optimal and the solver would return an arbitrary one while reporting success. Name a different term, or give a real return term at index $i. `settings.rte` is not consulted here: it removes a term from the summed `:ret` expression, while this objective reads `ret_$i` directly."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assert that `ret` gives a non-zero return expression, for optimisers built around one.

A zero `:ret` is coherent in the three optimisers that never read it, and in
[`MeanRisk`](@ref) under an objective that never reads it. [`NearOptimalCentring`](@ref) is
neither. Its logarithmic barrier constrains `exp(log_ret) <= ret - rt`, so with a zero return
expression the model is infeasible rather than degenerate. Without this check, the failure
arrives as a solver `OptimisationFailure` that names no cause.

The test is [`zero_return_expression_flag`](@ref), so it sees both ways in which a term
leaves the expression. This guard runs in the constructor, and
[`assert_no_return_objective_compatibility`](@ref) runs when the model is built. This guard
asks whether the formulation needs a return term, which the estimator alone answers. The other
asks whether the objective needs one, and the objective and the terms first meet when the
model is built.

`T` names the optimiser that calls the function, for the error message. The function skips a
[`TimeDependent`](@ref) schedule, and [`assert_time_dependent_substitution`](@ref) reaches it
instead, because it runs the optimiser's own constructor again on each resolved entry.

# Validation

  - `isa(ret, TimeDependent) || !zero_return_expression_flag(ret)`. Otherwise the function raises an `ArgumentError`.

# Related

  - [`NoReturn`](@ref)
  - [`zero_return_expression_flag`](@ref)
  - [`assert_no_return_objective_compatibility`](@ref)
  - [`NearOptimalCentring`](@ref)
"""
function assert_return_term_required(ret, T::Symbol)::Nothing
    if isa(ret, TimeDependent) || !zero_return_expression_flag(ret)
        return nothing
    end
    return throw(ArgumentError("$T needs a non-zero return expression, and every return term is out of it: each term is either a `NoReturn` or carries `settings.rte = false`. $T's logarithmic barrier constrains exp(log_ret) <= ret - rt, and with a zero return expression the reference return rt and the model's return expression are both zero, so the constraint reads exp(log_ret) <= 0, which no real log_ret satisfies. The model is infeasible, not merely degenerate. Give a return term that is in the expression. A zero return expression is for the optimisers whose formulation never reads it — RiskBudgeting, RelaxedRiskBudgeting and FactorRiskContribution — and for MeanRisk under MinimumRisk or MaximumUtility."))
end
"""
    set_maximum_ratio_factor_variables!(model, obj)

Register the homogenisation variable `k` for the maximum ratio objective.

Each optimiser head that shapes `w` from an objective calls this function one time. Thus the
two forms of `k` are here, and not at each head. A head whose formulation is fixed
passes its own objective, [`MinimumRisk`](@ref), and takes the second method.
[`RiskBudgeting`](@ref) is the one head that does not call it, see [`get_k`](@ref).

The function runs before the rest of the model, because [`set_weight_constraints!`](@ref)
reads `k` next. The normalisation factor `ohf` depends on the resolved return characteristic,
which exists only after the return builders run, so [`set_maximum_ratio_normalisation!`](@ref)
registers it later.

The second method takes exactly one objective, not `args...`, so a call with the wrong number
of arguments fails. A variadic method accepts such a call and registers `k = 1` under a
[`MaximumRatio`](@ref) objective, which is wrong.

# JuMP formulation

## Variables

  - `k`: ``k \\geq 0``, created under [`MaximumRatio`](@ref).

## Expressions

  - `k`: the constant ``1``, registered under every other objective.

Where:

  - $(math_dict[:k_budget])

# Arguments

  - `model`: JuMP optimisation model.
  - `obj`: Objective function (e.g., [`MaximumRatio`](@ref)).

# Returns

  - `nothing`.

# Related

  - [`MaximumRatio`](@ref)
  - [`get_k`](@ref)
  - [`set_maximum_ratio_normalisation!`](@ref)
  - [`AbstractObjectiveFunction`](@ref)
"""
function set_maximum_ratio_factor_variables!(model::JuMP.Model, obj::MaximumRatio)
    JuMP.@variable(model, k >= 0)
    return nothing
end
function set_maximum_ratio_factor_variables!(model::JuMP.Model, obj)
    JuMP.@expression(model, k, 1)
    return nothing
end
"""
    maximum_ratio_normalisation(ohf::Number, args...)
    maximum_ratio_normalisation(ohf::Nothing, mu::Num_VecNum)

Return the normalisation factor of the ratio problem: `ohf` when the caller states it, and a size derived from `mu` when it is `nothing`.

The size is a matter of numerics alone, because every ``\\mathrm{ohf} > 0`` gives the same
weights.

# Mathematical definition

```math
\\begin{align}
\\mathrm{ohf} &= \\min\\left(10^{3},\\, \\max\\left(10^{-3},\\, \\frac{1}{N} \\sum_{j=1}^{N} \\lvert \\mu_j \\rvert\\right)\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:ohf_ratio]) A stated `ohf` replaces the formula.
  - ``\\mu_j``: Entry ``j`` of `mu`.
  - $(math_dict[:N])

# Arguments

  - `ohf`: The field `ohf` of the [`MaximumRatio`](@ref).
  - `mu`: The characteristic of the assets, such as their expected returns.

# Returns

  - `ohf::Number`: The normalisation factor.

# Related

  - [`set_maximum_ratio_normalisation!`](@ref)
  - [`maximum_ratio_scale_ceiling`](@ref)
"""
function maximum_ratio_normalisation(ohf::Number, args...)
    return ohf
end
function maximum_ratio_normalisation(::Nothing, mu::Num_VecNum)
    m = Statistics.mean(abs, mu)
    return clamp(m, inv(oftype(m, 1000)), oftype(m, 1000))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Register the ratio problem's normalisation factor `ohf`.

[`maximum_ratio_normalisation`](@ref) sizes the factor from the resolved aggregate
characteristic when it exists. When no term carries a per-asset quantity, it reads the prior's
own vector. Thus the factor follows a term's own `mu` and the centre that a set carries.

# Mathematical definition

```math
\\begin{align}
\\mathrm{ohf} &= \\min\\left(10^{3},\\, \\max\\left(10^{-3},\\, \\frac{1}{N} \\sum_{j=1}^{N} \\lvert \\bar{\\mu}_j \\rvert\\right)\\right)\\,, \\\\
\\bar{\\boldsymbol{\\mu}} &= \\sum_{i \\,:\\, \\mathrm{rte}_i} s_i\\, \\boldsymbol{\\mu}_i\\,.
\\end{align}
```

Where:

  - $(math_dict[:ohf_ratio]) A stated `obj.ohf` replaces the formula.
  - ``\\bar{\\boldsymbol{\\mu}}``: Aggregate characteristic, the expected returns of the prior when no term in the expression carries one.
  - ``\\boldsymbol{\\mu}_i``: Resolved characteristic of return term ``i``.
  - $(math_dict[:s_i_ret])
  - ``\\mathrm{rte}_i``: The `rte` flag of term ``i``.
  - $(math_dict[:N])

# JuMP formulation

## Expressions

  - `ohf`: ``\\mathrm{ohf}``.

Where:

  - $(math_dict[:ohf_ratio])

# Arguments

  - $(arg_dict[:model])
  - `obj::MaximumRatio`: The ratio objective.
  - `mu`: The resolved aggregate characteristic, or `nothing`.
  - `pr`: Prior result, the fallback when `mu` is `nothing`.

# Returns

  - `nothing`.

# Related

  - [`maximum_ratio_normalisation`](@ref)
  - [`set_maximum_ratio_factor_variables!`](@ref)
  - [`set_max_ratio_return_constraints!`](@ref)
  - [`set_maximum_ratio_scale_floor!`](@ref)
"""
function set_maximum_ratio_normalisation!(model::JuMP.Model, obj::MaximumRatio,
                                          mu::Option{<:Num_VecNum}, pr::AbstractPriorResult)
    ohf = maximum_ratio_normalisation(obj.ohf, isnothing(mu) ? pr.mu : mu)
    JuMP.@expression(model, ohf, ohf)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Raise `k`'s own lower bound to ``k_{\\min}``, which closes the degenerate ray of the ratio problem.

Every row of the homogenised model other than the normalisation is homogeneous in
``(\\boldsymbol{y}, k)``, so it holds at the origin. The risk form's normalisation holds there
too, and [`MaximumRatio`](@ref) states the cost of that. The floor closes the ray to the
origin.

The floor is a variable bound, not a row. [`set_maximum_ratio_factor_variables!`](@ref)
declares `k >= 0`, and this function raises that bound. A row carries a dual, and it moves the
interior point where the solver stops, also where the row cannot bind. Allocators and stacked
optimisers read a `MaximumRatio` answer to a tolerance that is much smaller than that move.

The derived floor applies to the risk form alone, for the same reason. The return form's
normalisation is an equality with a non-zero right-hand side. Under finite weight bounds, it
excludes the ray already. A floor there cannot bind, but it still moves the answer. A `min_k`
that the caller names applies to both forms, because the caller asks for this bound.

``\\mathrm{ohf} / (\\max_i \\bar{\\mu}_i - r_f)`` is the return form's own floor. No long-only
fully invested portfolio earns more than its best asset, so no such model can fix ``k`` below
it. The risk form's scale is ``\\mathrm{ohf}^{1/d} / R(\\boldsymbol{w})`` for a risk measure of
degree ``d``, and that expression does not bound it.

The `margin` of [`ScaleFloorEstimate`](@ref), ``10^{-4}`` by default, has three limits. It must be below the smallest scale that
a well-posed model fixes, which is the scale of `MaximumDrawdown`. It must be above the
feasibility tolerance at which the solver stops on the ray. If not, the recovered weights
``\\boldsymbol{w} = \\boldsymbol{y} / k`` keep a residual of that size. It must be below the
point where a slack bound makes the condition number of the widest model too large. That
model is `ExactOrderedWeightsArray` under a [`LogarithmicReturn`](@ref). With the floor, the
recovered weights meet a bound to about ``10^{-5}``. Without it, the ray can return weights
that break the bound and still report success.

# Mathematical definition

```math
\\begin{align}
k_{\\min} &= \\frac{m\\,\\mathrm{ohf}}{\\max\\left(\\mathrm{ohf},\\, \\max_i \\bar{\\mu}_i - r_f\\right)}\\,.
\\end{align}
```

Where:

  - $(math_dict[:k_min]) A number or a function in `obj.min_k` replaces the formula.
  - ``m``: The `margin` of the [`ScaleFloorEstimate`](@ref).
  - $(math_dict[:ohf_ratio])
  - ``\\bar{\\mu}_i``: Entry ``i`` of the aggregate characteristic, the expected returns of the prior when no term in the expression carries one.
  - $(math_dict[:r_f_ratio])
  - $(math_dict[:R_w])
  - $(math_dict[:d_homog])

The outer ``\\max`` in the denominator is at least ``\\mathrm{ohf}``, so
``k_{\\min} \\leq m``. A universe whose characteristic is smaller than ``\\mathrm{ohf}``
thus cannot raise the floor above ``m``.

# JuMP formulation

## Variables

  - `k`: read from the model. Its lower bound becomes ``k_{\\min}``.

Where:

  - $(math_dict[:k_budget])
  - $(math_dict[:k_min])

# Arguments

  - $(arg_dict[:model])
  - `obj::MaximumRatio`: The ratio objective, whose `min_k` gives the floor.
  - `mu`: The resolved aggregate characteristic, or `nothing`.
  - `pr`: Prior result, the fallback when `mu` is `nothing`.
  - `risk_form::Bool`: Whether the caller registered `sr_risk`. `false` is the return form,
    which takes a floor only when the caller states a number or a function.

# Returns

  - `nothing`.

# Related

  - [`MaximumRatio`](@ref)
  - [`set_maximum_ratio_normalisation!`](@ref)
  - [`set_max_ratio_return_constraints!`](@ref)
  - [`risk_budgeting_scale_floor`](@ref)
"""
function set_maximum_ratio_scale_floor!(model::JuMP.Model, obj::MaximumRatio,
                                        mu::Option{<:Num_VecNum}, pr::AbstractPriorResult,
                                        risk_form::Bool)
    if !sets_scale_floor(obj.min_k, risk_form)
        return nothing
    end
    mu = isnothing(mu) ? pr.mu : mu
    min_k = resolve_value(obj.min_k, shared_get(model, :ohf), mu, obj.rf)
    assert_nonempty_nonneg_finite_val(min_k, :min_k)
    JuMP.set_lower_bound(get_k(model), min_k)
    return nothing
end
"""
    sets_scale_floor(min_k::ScaleFloorEstimate, risk_form::Bool) -> Bool
    sets_scale_floor(min_k::Union{Number, Function}, risk_form::Bool) -> Bool

Answer whether the model of a [`MaximumRatio`](@ref) takes the floor of `min_k`.

The return form fixes ``k`` with a row of its own, so the default rule sets a floor in the risk form alone. A number or a function is a choice of the caller, and it applies to both forms.

# Related

  - [`set_maximum_ratio_scale_floor!`](@ref)
  - [`ScaleFloorEstimate`](@ref)
"""
function sets_scale_floor(::ScaleFloorEstimate, risk_form::Bool)::Bool
    return risk_form
end
function sets_scale_floor(::Union{Number, Function}, ::Bool)::Bool
    return true
end
"""
    book_size_estimate(wb::WeightBounds, bgt, sbgt, gbgt, N::Integer) -> Number

Return an estimate of the gross exposure of the smallest book that the weight bounds and the budgets fix.

The ceiling on a variable ``k`` reads it, because the ``k`` of a solution grows when the book is small. The net budget sets the size, because the gross exposure is at or above the net exposure. A small weight bound or a small gross budget keeps the book below it. A large one does not say that the book is large, so it changes nothing.

# Mathematical definition

```math
\\begin{align}
\\hat{g} &= \\min\\left(b,\\, \\overline{g}\\right)\\,, \\\\
b &= \\begin{cases}
\\lvert b_{g}^{+} \\rvert & \\text{if } 0 < \\lvert b_{g}^{+} \\rvert < \\infty\\,, \\\\
1 & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\hat{g}``: The estimate. It is ``b`` when ``\\overline{g}`` is not positive, because no book then meets the bounds.
  - ``b_{g}^{+}``: The upper bound of the budget `bgt`, from [`budget_upper_bound`](@ref).
  - ``\\overline{g}``: The bound on the gross exposure, from [`gross_exposure_bound`](@ref).

# Arguments

  - $(arg_dict[:wb_arg])
  - `bgt`: The budget.
  - `sbgt`: The short budget.
  - `gbgt`: The gross budget.
  - `N::Integer`: The number of assets.

# Returns

  - `g::Number`: The estimate, positive and finite.

# Related

  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`scale_ceiling`](@ref)
  - [`budget_upper_bound`](@ref)
  - [`gross_exposure_bound`](@ref)
"""
function book_size_estimate(wb::WeightBounds, bgt, sbgt, gbgt, N::Integer)
    b = abs(budget_upper_bound(bgt))
    b = ifelse(iszero(b) || isinf(b), one(b), b)
    g = min(b, gross_exposure_bound(wb, bgt, sbgt, gbgt, N))
    return g > zero(g) ? g : b
end
"""
    return_characteristic(ret::AbstractJuMPReturnsEstimator)
    return_characteristic(ret::ArithmeticReturn)
    return_characteristic(ret::VecJRE)

Return the aggregate characteristic of the return terms `ret` before the model holds them, or `nothing` when no term carries one.

The model resolves the characteristic with the rows of the return, which come after the mixed-integer rows. So [`maximum_ratio_scale_ceiling`](@ref) reads this value. An [`ArithmeticReturn`](@ref) gives its `mu`, which the resolution of the head filled from the prior. A vector of terms gives the sum of [`aggregate_return_characteristic`](@ref). A single term has no weight in a sum, so its scale is not read. The centre of an uncertainty set is not read either.

# Arguments

  - `ret`: The return term or the vector of terms, resolved against the prior.

# Returns

  - `mu::Option{<:Num_VecNum}`: The characteristic, or `nothing`.

# Related

  - [`aggregate_return_characteristic`](@ref)
  - [`maximum_ratio_scale_ceiling`](@ref)
"""
function return_characteristic(::AbstractJuMPReturnsEstimator)
    return nothing
end
function return_characteristic(ret::ArithmeticReturn)
    return ret.mu
end
function return_characteristic(ret::VecJRE)
    return aggregate_return_characteristic(ret, map(return_characteristic, ret))
end
"""
    tangency_sums(mu::Num_VecNum, sigma::MatNum, s::Number, rf::Number, ex::Number,
                  est::ScaleCeilingEstimate) -> Tuple

Return the sums over the assets that give the excess return and the volatility of the tangency book without correlations.

The weights of that book are in proportion to the excess return over the variance. An asset with no variance has no such weight, and a ratio leans to it more than to each other asset. The function returns its excess return apart.

An asset that earns at most `ex` over `margin * span` of `est` adds nothing. The ceiling of [`maximum_ratio_scale_ceiling`](@ref) cuts the book of that asset alone. The estimate of the excess return is at least `ex / span`, and the ceiling is `margin` times the `k` of that estimate. At the defaults the cut is ``10^{-4}`` of `ex`. A cash asset that earns `rf` then does not set the estimate through a rounding error.

# Mathematical definition

```math
\\begin{align}
n &= \\sum_{i \\in \\mathcal{A}} \\frac{e_{i}^{2}}{\\sigma_{i}^{2}}\\,, \\quad d = \\sum_{i \\in \\mathcal{A}} \\frac{e_{i}}{\\sigma_{i}^{2}}\\,, \\quad e_{0} = \\min\\left(e,\\, \\min_{i \\in \\mathcal{C}} e_{i}\\right)\\,, \\quad e_{i} = s\\, \\mu_{i} - r_f\\,.
\\end{align}
```

Where:

  - ``n``, ``d``: The sums. The tangency book earns ``n / d`` above ``r_f``, and its volatility is ``\\sqrt{n} / d``.
  - ``e_{0}``: The smallest excess return of an asset with no variance. It is ``e`` when there is no such asset.
  - ``\\mathcal{A}``, ``\\mathcal{C}``: The assets with ``m a e_{i} > e`` that have a positive variance, and those that have none.
  - ``m``, ``a``: The fields `margin` and `span` of `est`.
  - ``e``: The mean of the positive excess returns, `ex`.
  - ``\\mu_{i}``: Entry ``i`` of `mu`.
  - ``\\sigma_{i}^{2}``: The variance of asset ``i``, entry ``i`` of the diagonal of `sigma`.
  - ``s``: The scale of the returns, `s`.
  - $(math_dict[:r_f_ratio])

# Arguments

  - `mu`: The characteristic of the assets, such as their expected returns.
  - `sigma`: The covariance matrix of the assets.
  - `s`: The scale of the returns.
  - `rf`: The risk-free rate.
  - `ex`: The mean of the positive excess returns, a positive number.
  - `est`: The factors of the estimate, the field `kest` of the [`MaximumRatio`](@ref).

# Returns

  - `(num, den, e0)::Tuple`: ``n``, ``d`` and ``e_{0}``.

# Related

  - [`tangency_excess_estimate`](@ref)
  - [`tangency_risk_scale`](@ref)
"""
function tangency_sums(mu::Num_VecNum, sigma::MatNum, s::Number, rf::Number, ex::Number,
                       est::ScaleCeilingEstimate)
    cut = est.margin * est.span
    v = view(sigma, LinearAlgebra.diagind(sigma))
    den = zero(ex) / one(eltype(v))
    num = den * zero(ex)
    e0 = ex
    for (mi, vi) in zip(mu, v)
        e = s * mi - rf
        if cut * e > ex
            if vi > zero(vi)
                den += e / vi
                num += e * e / vi
            else
                e0 = min(e0, e)
            end
        end
    end
    return num, den, e0
end
"""
    tangency_excess_estimate(mu::Num_VecNum, sigma::MatNum, s::Number, rf::Number, ex::Number, reach::Number,
                             est::ScaleCeilingEstimate) -> Number

Return an estimate of the excess return of the book that a ratio problem leans to.

A ratio prefers an asset of low volatility, also when the asset earns much less than the others. The estimate is the excess return of the tangency book of the assets of `mu` that earn more than `rf`, without their correlations. An asset with no variance takes the whole of that book. The estimate stays between `ex` over the field `span` of `est`, ``10^{-3}`` of it at the default, and `ex`. Assets with a common volatility and different returns give a tangency book above the mean, so the estimate is then `ex`.

When every asset earns more than `rf`, a long-only book that invests all of the budget earns at least the smallest excess return. The estimate is then at most `margin / lead` times that return, five at the defaults. The ceiling of [`maximum_ratio_scale_ceiling`](@ref) is then `lead` times the largest ``k`` of such a book, twice at the default. With that ceiling, a constraint can hold the book in the asset of the smallest return.

Without such a constraint, the best book is far from that asset. This clause then does not take the estimate below `ex` over `reach`. With a linear constraint, `reach` is the field `reach_lcs` of `est`, ``1000`` at the default. With none, it is the field `reach`, ``100`` at the default. The clause does not apply to a smallest excess return below `ex` over `margin` times `reach`, because the ceiling does not reach it.

The lower end holds the big-M constant of [`get_mip_ss`](@ref) near the scale of the problem. A row of a binary is open by the integrality tolerance of the solver times the constant. A weight that the binary closes can be at that product over ``k``. The default tolerance of HiGHS is ``10^{-6}``. With a constant of ``10^{4}`` and a ``k`` of one half, the bound on that weight is ``2\\,\\%`` of the book.

# Mathematical definition

```math
\\begin{align}
\\hat{e} &= \\min\\left(e,\\, \\max\\left(\\frac{e}{p},\\, \\min\\left(\\frac{n}{d},\\, e_{0},\\, \\underline{e}\\right)\\right)\\right)\\,, \\\\
\\underline{e} &= \\begin{cases}
\\max\\left(\\frac{m}{l} \\min_{i} e_{i},\\, e / a\\right) & \\text{if } \\min_{i} e_{i} \\geq e / (m a)\\,, \\\\
\\infty & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\hat{e}``: The estimate.
  - ``a``: The reach of the smallest excess return, `reach`.
  - ``m``, ``l``, ``p``: The fields `margin`, `lead` and `span` of `est`.
  - ``e``: The mean of the positive excess returns, `ex`.
  - ``n``, ``d``, ``e_{0}``: The sums of [`tangency_sums`](@ref). The quotient ``n / d`` is ``e`` when ``d`` is zero.
  - ``e_{i}``: The excess return ``s\\, \\mu_{i} - r_f`` of asset ``i``.
  - ``\\mu_{i}``: Entry ``i`` of `mu`.
  - ``s``: The scale of the returns, `s`.
  - $(math_dict[:r_f_ratio])

# Arguments

  - `mu`: The characteristic of the assets, such as their expected returns.
  - `sigma`: The covariance matrix of the assets.
  - `s`: The scale of the returns.
  - `rf`: The risk-free rate.
  - `ex`: The mean of the positive excess returns, a positive number.
  - `reach`: The number that the clause of the smallest excess return divides `ex` by at most.
  - `est`: The factors of the estimate, the field `kest` of the [`MaximumRatio`](@ref).

# Returns

  - `e::Number`: The estimate, positive.

# Related

  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`tangency_sums`](@ref)
  - [`get_mip_ss`](@ref)
"""
function tangency_excess_estimate(mu::Num_VecNum, sigma::MatNum, s::Number, rf::Number,
                                  ex::Number, reach::Number, est::ScaleCeilingEstimate)
    num, den, e0 = tangency_sums(mu, sigma, s, rf, ex, est)
    t = den > zero(den) ? min(num / den, e0) : e0
    lo = s * minimum(mu) - rf
    if est.margin * reach * lo >= ex
        # `margin * lo / lead` is `5 lo` at the defaults, in the type of `lo`.
        t = min(t, max(est.margin * lo / est.lead, ex / reach))
    end
    return clamp(t, ex / est.span, ex)
end
"""
    tangency_risk_scale(mu::Num_VecNum, sigma::MatNum, s::Number, rf::Number, ex::Number, ohf::Number,
                        est::ScaleCeilingEstimate) -> Number

Return an estimate of the variable ``k`` of the book that a ratio problem leans to, in the risk form of [`MaximumRatio`](@ref).

The risk form fixes ``k`` with the risk of the book and not with its return. A risk of degree one in the weights gives ``k = \\mathrm{ohf} / R``, and the variance gives ``k = \\sqrt{\\mathrm{ohf}} / \\sigma``. The function does not read the measure, so it takes the larger numerator. The volatility is the one of the tangency book of the assets of `mu` that earn more than `rf`, without their correlations.

# Mathematical definition

```math
\\begin{align}
\\hat{k} &= \\frac{\\max\\left(\\mathrm{ohf},\\, \\sqrt{\\mathrm{ohf}}\\right)}{s\\, \\sigma_{t}}\\,, \\quad \\sigma_{t} = \\frac{\\sqrt{n}}{d}\\,.
\\end{align}
```

Where:

  - ``\\hat{k}``: The estimate. It is ``0`` when ``d`` is zero.
  - $(math_dict[:ohf_ratio])
  - ``s``: The scale of the returns, `s`.
  - ``\\sigma_{t}``: The volatility of the tangency book.
  - ``n``, ``d``: The sums of [`tangency_sums`](@ref).

# Arguments

  - `mu`: The characteristic of the assets, such as their expected returns.
  - `sigma`: The covariance matrix of the assets.
  - `s`: The scale of the returns.
  - `rf`: The risk-free rate.
  - `ex`: The mean of the positive excess returns, a positive number.
  - `ohf`: The normalisation factor of the ratio.
  - `est`: The factors of the estimate, which [`tangency_sums`](@ref) reads.

# Returns

  - `k::Number`: The estimate.

# Related

  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`tangency_excess_estimate`](@ref)
  - [`may_take_risk_form`](@ref)
"""
function tangency_risk_scale(mu::Num_VecNum, sigma::MatNum, s::Number, rf::Number,
                             ex::Number, ohf::Number, est::ScaleCeilingEstimate)
    num, den, _ = tangency_sums(mu, sigma, s, rf, ex, est)
    k = max(ohf, sqrt(ohf)) * den / (s * sqrt(num))
    return ifelse(den > zero(den), k, zero(k))
end
"""
    may_take_risk_form(ret::AbstractJuMPReturnsEstimator, fees, bgt) -> Bool
    may_take_risk_form(ret::ArithmeticReturn, fees, bgt) -> Bool
    may_take_risk_form(ret::VecJRE, fees, bgt) -> Bool

Return `true` when the return terms `ret` can give a [`MaximumRatio`](@ref) its risk form.

[`set_max_ratio_return_constraints!`](@ref) picks the form with the rows of the return, which come after the mixed-integer rows. [`maximum_ratio_scale_ceiling`](@ref) reads this answer in its place. It is `true` for each term that takes the risk form. It can be `true` for a term that takes the return form, such as a term with `settings.fee = false` beside fees.

An [`ArithmeticReturn`](@ref) gives `true` with an uncertainty set, with fees, or with a [`BudgetMarketImpact`](@ref). Each one lowers the return of the book below its characteristic. Every other term carries no characteristic, so it gives `true`. A vector gives `true` when one of its terms does.

# Arguments

  - `ret`: The return term or the vector of terms.
  - `fees`: The resolved fees of the optimiser, or `nothing`.
  - `bgt`: The budget of the optimiser.

# Returns

  - `flag::Bool`: The answer.

# Related

  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`set_max_ratio_return_constraints!`](@ref)
  - [`tangency_risk_scale`](@ref)
"""
function may_take_risk_form(::AbstractJuMPReturnsEstimator, fees, bgt)::Bool
    return true
end
function may_take_risk_form(ret::ArithmeticReturn, fees, bgt)::Bool
    return !isnothing(ret.ucs) || !isnothing(fees) || isa(bgt, BudgetMarketImpact)
end
function may_take_risk_form(ret::VecJRE, fees, bgt)::Bool
    return any(x -> may_take_risk_form(x, fees, bgt), ret)
end
"""
    maximum_ratio_scale_ceiling(model::JuMP.Model, obj::MaximumRatio, ret, pr::AbstractPriorResult, g::Number, risk_form::Bool, lcsr, eb::Option{<:Number}) -> Number

Return `k_ceil`, the ceiling on ``k`` that sizes the big-M constant of the mixed-integer rows under [`MaximumRatio`](@ref).

[`scale_ceiling`](@ref) calls it for the [`ScaleCeiling`](@ref) of a ratio. A model with a gate and no stated big-M constant computes the ceiling after its last row, [`set_big_m_rows!`](@ref). The head has registered the corner of [`set_sdp_lift_corner!`](@ref) by then. Every other objective has the constant ``k = 1``, so no gate reads a ceiling.

The ceiling is an estimate with a margin, not a bound that the model holds. The solution sets ``k``: the return form fixes ``k = \\mathrm{ohf} / (\\mathrm{ret} - r_f)``. The gate rows cut each book with a ``k`` above the constant, and the solve does not report the cut.

The function starts from the mean of the positive excess returns of the assets, the size that a broad book earns. A book of a gross exposure below one earns less in proportion, so the function scales the returns by it. A book that leans on assets of low volatility earns much less than that mean, and [`tangency_excess_estimate`](@ref) gives its excess return. The risk form fixes ``k`` with the risk of the book, and [`tangency_risk_scale`](@ref) gives that ``k``. The factor ``m``, the field `margin` of the [`ScaleCeilingEstimate`](@ref) in the field `kest` of `obj`, ``10`` at the default, leaves room for a portfolio that earns less.

A turnover constraint, the trades of a budget that pays costs, or small weight bounds can hold every book far below that estimate. No book then earns more than the bound `eb` of [`ratio_excess_bound`](@ref). In the return form each book then needs a ``k`` at or above ``\\mathrm{ohf}`` over `eb`.

When `eb` is below the estimate and above zero, the function takes `eb` in its place, with the same factor ``m``. That lifts the ceiling to ``m`` times the smallest ``k`` of a book of these bounds at most. In the risk form the risk of the book sets ``k``. There the bound lifts the ceiling at most to ``q`` times the ceiling of a broad book, the cap of the estimate of the risk form.

When no asset of that book earns more than ``r_f``, the risk form sets ``k``, so the function reads the corner ``c`` of [`set_sdp_lift_corner!`](@ref), the size of ``k`` that the library takes for a lifted variance.

# Mathematical definition

```math
\\begin{align}
\\bar{k} &= \\begin{cases}
\\dfrac{m\\, \\mathrm{ohf}}{\\tilde{e}} & \\text{if } e > 0 \\text{ and the model takes the return form}\\,, \\\\
m \\max\\left(\\dfrac{\\mathrm{ohf}}{\\hat{e}},\\, \\min\\left(\\max\\left(\\dfrac{\\mathrm{ohf}}{\\tilde{e}},\\, \\hat{k}\\right),\\, \\dfrac{q\\, \\mathrm{ohf}}{e}\\right)\\right) & \\text{if } e > 0 \\text{ and the model can take the risk form}\\,, \\\\
m\\, c & \\text{otherwise}\\,,
\\end{cases} \\\\
\\tilde{e} &= \\begin{cases}
\\min\\left(\\hat{e},\\, \\bar{e}\\right) & \\text{if } \\bar{e} > 0\\,, \\\\
\\hat{e} & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:k_ceil])
  - $(math_dict[:ohf_ratio]) Here it is the [`maximum_ratio_normalisation`](@ref) of ``\\boldsymbol{\\mu}``.
  - ``m``, ``q``: The fields `margin` and `risk_cap` of the field `kest` of `obj`.
  - ``e``: The mean of the positive excess returns, ``\\frac{1}{N} \\sum_{i=1}^{N} \\max\\left(\\min\\left(\\hat{g},\\, 1\\right) \\mu_i - r_f,\\, 0\\right)``.
  - ``\\hat{e}``: The [`tangency_excess_estimate`](@ref), ``e / p \\leq \\hat{e} \\leq e``, with ``p`` the field `span` of `kest`.
  - ``\\tilde{e}``: The estimate that the bounds of the weights cap.
  - ``\\bar{e}``: The bound `eb`. A bound of `nothing` is not above zero.
  - ``\\hat{k}``: The [`tangency_risk_scale`](@ref).
  - ``\\hat{g}``: The size of the book, `g`.
  - ``c``: The corner, the `sdp_corner` of the model.
  - ``\\mu_i``: Entry ``i`` of the [`return_characteristic`](@ref) of `ret`, or of the expected returns of the prior when no term carries one.
  - $(math_dict[:r_f_ratio])

# Arguments

  - $(arg_dict[:model])
  - `obj`: The objective.
  - `ret`: The return terms, resolved against the prior.
  - $(arg_dict[:pr])
  - `g::Number`: The size of the book, from [`book_size_estimate`](@ref).
  - `risk_form::Bool`: Whether the model can take the risk form, from [`may_take_risk_form`](@ref).
  - `lcsr`: The resolved linear constraints, or `nothing`. The function reads whether there are any.
  - `eb`: The largest excess return of a book of the bounds of each weight, from [`ratio_excess_bound`](@ref), or `nothing`.

# Returns

  - `k::Number`: The ceiling ``\\bar{k}``.

# Related

  - [`MaximumRatio`](@ref)
  - [`get_mip_ss`](@ref)
  - [`ScaleCeiling`](@ref)
  - [`book_size_estimate`](@ref)
  - [`ratio_excess_bound`](@ref)
  - [`return_characteristic`](@ref)
  - [`tangency_excess_estimate`](@ref)
  - [`tangency_risk_scale`](@ref)
  - [`may_take_risk_form`](@ref)
  - [`set_maximum_ratio_scale_floor!`](@ref)
  - [`scale_ceiling`](@ref)
  - [`set_sdp_lift_corner!`](@ref)
"""
function maximum_ratio_scale_ceiling(model::JuMP.Model, obj::MaximumRatio, ret,
                                     pr::AbstractPriorResult, g::Number, risk_form::Bool,
                                     lcsr, eb::Option{<:Number})
    mu = return_characteristic(ret)
    mu = isnothing(mu) ? pr.mu : mu
    ohf = maximum_ratio_normalisation(obj.ohf, mu)
    s = min(g, one(g))
    ex = Statistics.mean(m -> max(s * m - obj.rf, zero(s * m - obj.rf)), mu)
    est = obj.kest
    if !(ex > zero(ex))
        return est.margin * shared_get(model, :sdp_corner)
    end
    reach = isnothing(lcsr) ? est.reach : est.reach_lcs
    k = ohf / tangency_excess_estimate(mu, pr.sigma, s, obj.rf, ex, reach, est)
    kb = isnothing(eb) || !(eb > zero(eb)) ? k : max(k, ohf / eb)
    if risk_form
        kr = tangency_risk_scale(mu, pr.sigma, s, obj.rf, ex, ohf, est)
        kb = max(k, min(max(kb, kr), est.risk_cap * ohf / ex))
    end
    return est.margin * kb
end
"""
    ratio_excess_bound(obj::MaximumRatio, ret, pr::AbstractPriorResult, wb::WeightBounds, bgt, tn) -> Option{<:Number}

Return the largest excess return over the rate of [`MaximumRatio`](@ref) that a book of the bounds of each weight earns, or `nothing`.

[`maximum_ratio_scale_ceiling`](@ref) reads it. The return form fixes ``k = \\mathrm{ohf} / (\\mathrm{ret} - r_f)``, so a book that earns at most this bound needs a ``k`` at or above ``\\mathrm{ohf}`` over it. A turnover constraint, the trades of a budget that pays costs, or small weight bounds can hold each book far below the estimate. The gate rows then cut each book.

The bound is the [`box_return_bound`](@ref) of the characteristic of the return terms, less the rate. The expected returns of the prior take the place of the characteristic when no term carries one. It reads only the bounds that these rows state on each weight, and the budget, so it solves nothing.

# Mathematical definition

```math
\\begin{align}
\\bar{e} &= \\bar{r} - r_f\\,.
\\end{align}
```

Where:

  - ``\\bar{e}``: The bound. It is `nothing` when ``\\bar{r}`` is.
  - ``\\bar{r}``: The [`box_return_bound`](@ref) of the characteristic.
  - $(math_dict[:r_f_ratio])

# Arguments

  - `obj`: The objective.
  - `ret`: The return terms, resolved against the prior.
  - $(arg_dict[:pr])
  - `wb`: The resolved weight bounds.
  - `bgt`: The budget of the optimiser.
  - `tn`: The resolved turnover constraint, a vector of them, or `nothing`.

# Returns

  - `e::Option{<:Number}`: The bound, or `nothing`.

# Related

  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`box_return_bound`](@ref)
  - [`return_characteristic`](@ref)
"""
function ratio_excess_bound(obj::MaximumRatio, ret, pr::AbstractPriorResult,
                            wb::WeightBounds, bgt, tn)
    mu = return_characteristic(ret)
    r = box_return_bound(isnothing(mu) ? pr.mu : mu, wb, bgt, tn, size(pr.X, 2))
    return isnothing(r) ? nothing : r - obj.rf
end
"""
    relaxation_row(model::JuMP.Model, c::JuMP.ConstraintRef) -> Bool

Return `true` when the row `c` of `model` belongs to the linear relaxation that [`relaxation_excess_range`](@ref) solves.

The relaxation keeps each affine row, scalar or vector, and each bound of a variable, with the sense `<=`, `>=`, `==` or an interval. It drops every cone, every quadratic row and the integrality of each binary. It also drops the normalisation `sr_ret` of [`MaximumRatio`](@ref), the one row that is not homogeneous in ``(\\boldsymbol{y}, k)``. A dropped row only makes the set larger, so a bound over the relaxation holds over the model.

# Arguments

  - $(arg_dict[:model])
  - `c`: A row of `model`.

# Returns

  - `flag::Bool`: Whether the relaxation keeps the row.

# Related

  - [`relaxation_excess_range`](@ref)
"""
function relaxation_row(model::JuMP.Model, c::JuMP.ConstraintRef)::Bool
    (; func, set) = JuMP.constraint_object(c)
    keep = isa(func,
               Union{JuMP.AffExpr, JuMP.VariableRef, AbstractVector{<:JuMP.AffExpr},
                     AbstractVector{<:JuMP.VariableRef}}) && isa(set,
                                                                 Union{JuMP.MOI.LessThan, JuMP.MOI.GreaterThan, JuMP.MOI.EqualTo,
                                                                       JuMP.MOI.Interval, JuMP.MOI.Nonnegatives, JuMP.MOI.Nonpositives,
                                                                       JuMP.MOI.Zeros})
    return keep && !(shared_has(model, :sr_ret) && c == shared_get(model, :sr_ret))
end
"""
    relaxation_excess_range(model::JuMP.Model, slv::Slv_VecSlv, rf::Number) -> Tuple

Return the least and the largest excess return over `rf` of a book of the linear relaxation of the rows of `model`, at ``k = 1``.

[`scale_ceiling`](@ref) of a [`MaximumRatio`](@ref) in the return form reads it after the last row of the model. The rows of the gates come after it, [`set_big_m_rows!`](@ref). The return form fixes ``k = \\mathrm{ohf} / e(\\boldsymbol{w})``, where ``e`` is the excess return of the reported weights. Every row other than the normalisation is homogeneous in ``(\\boldsymbol{y}, k)``, so at ``k = 1`` the rows hold the reported weights ``\\boldsymbol{w}``. The least excess return ``e^{-}`` of the relaxation is then a floor on the excess return of every book of the model. The largest one, ``e^{+}``, is a ceiling.

The function copies the rows that [`relaxation_row`](@ref) keeps, and fixes ``k`` at one. It minimises and maximises the excess return with each solver of `slv` in turn, until one solves both. The programme is linear when the return `ret` of the model is affine. A return of another form gives `(nothing, nothing)`. A programme that no solver solves gives the same, such as one that is unbounded because a dropped cone bounded a variable of the return.

# Mathematical definition

```math
\\begin{align}
e^{-} &= \\min_{\\boldsymbol{w} \\in \\mathcal{W}} \\mathrm{ret}(\\boldsymbol{w}) - r_f\\,, & e^{+} &= \\max_{\\boldsymbol{w} \\in \\mathcal{W}} \\mathrm{ret}(\\boldsymbol{w}) - r_f\\,.
\\end{align}
```

Where:

  - ``\\mathcal{W}``: The books of the linear relaxation at ``k = 1``: every affine row and bound of `model` but the normalisation. Each binary is free.
  - ``\\mathrm{ret}``: The return `ret` of the model.
  - $(math_dict[:r_f_ratio])

# JuMP formulation

## Objective

  - The objective of the copy, not of `model`: ``\\mathrm{ret} - r_f`` at ``k = 1``, minimised and then maximised.

# Arguments

  - $(arg_dict[:model])
  - `slv`: The solvers of the head, tried in order.
  - `rf`: The rate of the [`MaximumRatio`](@ref).

# Returns

  - `(emin, emax)::Tuple`: The least and the largest excess return, or `(nothing, nothing)`.

# Related

  - [`relaxation_row`](@ref)
  - [`scale_ceiling`](@ref)
  - [`set_big_m_rows!`](@ref)
"""
function relaxation_excess_range(model::JuMP.Model, slv::Slv_VecSlv, rf::Number)::Tuple
    ret = shared_get(model, :ret)
    if !isa(ret, JuMP.AffExpr)
        return nothing, nothing
    end
    rlx, rmap = quiet_copy_model(model; filter_constraints = c -> relaxation_row(model, c))
    JuMP.fix(rmap[get_k(model)], 1; force = true)
    JuMP.@objective(rlx, Min, JuMP.value(v -> rmap[v], ret) - rf)
    for solver in slv
        e = relaxation_extremes(rlx, solver)
        if !isnothing(e[1])
            return e
        end
    end
    return nothing, nothing
end
"""
    relaxation_extremes(rlx::JuMP.Model, solver::Solver) -> Tuple

Solve the relaxation `rlx` of [`relaxation_excess_range`](@ref) with one solver, to the least and then to the largest value of its objective.

A solver that raises, or that does not solve either programme to optimality, gives `(nothing, nothing)`, and the caller tries the next solver. The failure is not reported: the head then keeps the estimate of [`maximum_ratio_scale_ceiling`](@ref).

# Arguments

  - `rlx`: The relaxation, with the objective to minimise.
  - `solver`: The solver to try.

# Returns

  - `(emin, emax)::Tuple`: The two values, or `(nothing, nothing)`.

# Related

  - [`relaxation_excess_range`](@ref)
"""
function relaxation_extremes(rlx::JuMP.Model, solver::Solver)::Tuple
    try
        JuMP.set_optimizer(rlx, solver.solver; add_bridges = solver.add_bridges)
        set_solver_attributes(rlx, solver.settings)
        JuMP.optimize!(rlx)
        if !JuMP.is_solved_and_feasible(rlx)
            return nothing, nothing
        end
        emin = JuMP.objective_value(rlx)
        JuMP.set_objective_sense(rlx, JuMP.MOI.MAX_SENSE)
        JuMP.optimize!(rlx)
        if !JuMP.is_solved_and_feasible(rlx)
            return nothing, nothing
        end
        return emin, JuMP.objective_value(rlx)
    catch
        return nothing, nothing
    end
end
"""
    risk_floor_row(model::JuMP.Model, c::JuMP.ConstraintRef) -> Bool

Return `true` when the row `c` of `model` belongs to the relaxation that [`relaxation_risk_floor`](@ref) solves.

The relaxation keeps every row and every cone of the model. It drops the integrality of each binary and the normalisation of [`MaximumRatio`](@ref), `sr_ret` or `sr_risk`. A dropped row only makes the set larger, so a floor over the relaxation holds over the model.

# Arguments

  - $(arg_dict[:model])
  - `c`: A row of `model`.

# Returns

  - `flag::Bool`: Whether the relaxation keeps the row.

# Related

  - [`relaxation_risk_floor`](@ref)
"""
function risk_floor_row(model::JuMP.Model, c::JuMP.ConstraintRef)::Bool
    set = JuMP.constraint_object(c).set
    if isa(set, Union{JuMP.MOI.ZeroOne, JuMP.MOI.Integer})
        return false
    end
    return !any(k -> shared_has(model, k) && c == shared_get(model, k), (:sr_ret, :sr_risk))
end
"""
    relaxation_risk_floor(model::JuMP.Model, slv::Slv_VecSlv) -> Option{<:Number}

Return the least risk ``R_{\\min}`` of a book of the relaxation of the rows of `model`, at ``k = 1``.

[`scale_ceiling`](@ref) of a [`MaximumRatio`](@ref) reads it after the last row of the model, when the excess return does not bound ``k``. Every row other than the normalisation is homogeneous in ``(\\boldsymbol{y}, k)``. At ``k = 1`` the rows then hold the reported weights, and the risk of the model there is the risk of the book. The least risk is a floor on the risk of every book of the model.

The function copies the rows that [`risk_floor_row`](@ref) keeps, and fixes ``k`` at one. It minimises the scalarised risk of the model, [`get_risk`](@ref), with each solver of `slv` in turn, until one solves it. A model with no risk expression, or a programme that no solver solves, gives `nothing`.

# Mathematical definition

```math
\\begin{align}
R_{\\min} &= \\min_{\\boldsymbol{w} \\in \\mathcal{W}} R(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - ``\\mathcal{W}``: The books of the relaxation at ``k = 1``: every row and cone of `model` but the normalisation. Each binary is continuous.
  - ``R``: The scalarised risk of the model.

# JuMP formulation

## Objective

  - The objective of the copy, not of `model`: the scalarised risk `risk` at ``k = 1``, minimised.

# Arguments

  - $(arg_dict[:model])
  - `slv`: The solvers of the head, tried in order.

# Returns

  - `min_r::Option{<:Number}`: The least risk, or `nothing`.

# Related

  - [`risk_floor_row`](@ref)
  - [`relaxation_excess_range`](@ref)
  - [`scale_ceiling`](@ref)
"""
function relaxation_risk_floor(model::JuMP.Model, slv::Slv_VecSlv)
    if !shared_has(model, :risk)
        return nothing
    end
    rlx, rmap = quiet_copy_model(model; filter_constraints = c -> risk_floor_row(model, c))
    JuMP.fix(rmap[get_k(model)], 1; force = true)
    return relaxation_least_value(rlx, slv, JuMP.value(v -> rmap[v], get_risk(model)))
end
"""
    relaxation_objective_floor(model::JuMP.Model, slv::Slv_VecSlv) -> Tuple{Option{<:Number}, Bool}

Return the least value ``F_{\\min}`` of the risk plus the Objective Penalty of a book of the relaxation of the rows of `model`, at ``k = 1``. Also return whether the value holds the penalty.

[`scale_ceiling`](@ref) of a [`MaximumRatio`](@ref) in the return form reads it when the ceiling is an estimate. [`set_scale_ceiling_certificate!`](@ref) then registers ``\\bar{k} F_{\\min}``, the floor of the objective of a book that the ceiling cuts. The return form minimises `obj_expr`, the risk plus the penalty `op`. A custom term can be a reward, a negative term, so the least risk alone is no floor of the objective.

The function solves the relaxation of [`relaxation_risk_floor`](@ref) twice on one copy. It first minimises the risk. A least risk that is not positive, or that no solver gave, is returned as it is with `penalty = false`, and then no certificate registers. A model with no penalty returns the least risk with `penalty = false` too. Otherwise the function minimises the risk plus the penalty, and returns that value.

# Mathematical definition

```math
\\begin{align}
F_{\\min} &= \\min_{\\boldsymbol{w} \\in \\mathcal{W}} R(\\boldsymbol{w}) + P(\\boldsymbol{w}) \\quad \\text{if } \\min_{\\boldsymbol{w} \\in \\mathcal{W}} R(\\boldsymbol{w}) > 0\\,.
\\end{align}
```

Where:

  - ``\\mathcal{W}``: The books of the relaxation of [`relaxation_risk_floor`](@ref).
  - ``R``: The scalarised risk of the model.
  - ``P``: The Objective Penalty `op`, and zero when the model holds none.

A book that the ceiling cuts has ``k > \\bar{k} \\geq 1``, and its objective in the model is ``k^{d} R(\\boldsymbol{w}) + k P(\\boldsymbol{w})`` for a risk of degree ``d \\geq 1`` and a penalty that scales with ``k``. A positive least risk gives ``R \\geq 0`` on every book, so ``k^{d} R \\geq k R``, and the objective is at least ``k (R + P) \\geq \\bar{k} F_{\\min}`` when ``F_{\\min} > 0``. A term of the penalty that grows faster than ``k``, such as a squared norm, is not negative, so it keeps the bound.

# JuMP formulation

## Objective

  - The objective of the copy, not of `model`: the scalarised risk `risk` at ``k = 1``, minimised, and then `risk + op`, minimised.

# Arguments

  - $(arg_dict[:model])
  - `slv`: The solvers of the head, tried in order.

# Returns

  - `(fmin, penalty)::Tuple{Option{<:Number}, Bool}`: `(nothing, false)` when no solver gave a least value. Otherwise `fmin` is the least value and `penalty` says which quantity it is. `penalty = false` means ``\\min R``, the least risk, which the function returns when it is not positive or the model holds no penalty. `penalty = true` means ``F_{\\min}``, the least risk plus the Objective Penalty.

# Related

  - [`relaxation_risk_floor`](@ref)
  - [`set_scale_ceiling_certificate!`](@ref)
  - [`add_to_objective_penalty!`](@ref)
"""
function relaxation_objective_floor(model::JuMP.Model,
                                    slv::Slv_VecSlv)::Tuple{Option{<:Number}, Bool}
    if !shared_has(model, :risk)
        return nothing, false
    end
    rlx, rmap = quiet_copy_model(model; filter_constraints = c -> risk_floor_row(model, c))
    JuMP.fix(rmap[get_k(model)], 1; force = true)
    risk = JuMP.value(v -> rmap[v], get_risk(model))
    min_r = relaxation_least_value(rlx, slv, risk)
    if isnothing(min_r)
        return nothing, false
    end
    if min_r <= zero(min_r) || !shared_has(model, :op)
        return min_r, false
    end
    op = JuMP.value(v -> rmap[v], shared_get(model, :op))
    fmin = relaxation_least_value(rlx, slv, risk + op)
    return isnothing(fmin) ? (nothing, false) : (fmin, true)
end
"""
    relaxation_least_value(rlx::JuMP.Model, slv::Slv_VecSlv, expr) -> Option{<:Number}

Minimise `expr` over the relaxation `rlx` with each solver of `slv` in turn, and return the first least value, or `nothing`.

# JuMP formulation

## Objective

  - The objective of the relaxation `rlx`, not of the model: `expr`, minimised.

# Arguments

  - `rlx`: The relaxation.
  - `slv`: The solvers, tried in order.
  - `expr`: The expression of `rlx` to minimise.

# Returns

  - `val::Option{<:Number}`: The least value, or `nothing`.

# Related

  - [`relaxation_minimum`](@ref)
  - [`relaxation_risk_floor`](@ref)
  - [`relaxation_objective_floor`](@ref)
"""
function relaxation_least_value(rlx::JuMP.Model, slv::Slv_VecSlv, expr)
    JuMP.@objective(rlx, Min, expr)
    for solver in slv
        val = relaxation_minimum(rlx, solver)
        if !isnothing(val)
            return val
        end
    end
    return nothing
end
"""
    relaxation_minimum(rlx::JuMP.Model, solver::Solver) -> Option{<:Number}

Solve the relaxation `rlx` with `solver`, and return its optimal value, or `nothing` when the solver does not solve it.

# Arguments

  - `rlx`: The relaxation, with its objective.
  - `solver`: The solver.

# Returns

  - `val::Option{<:Number}`: The optimal value, or `nothing`.

# Related

  - [`relaxation_risk_floor`](@ref)
"""
function relaxation_minimum(rlx::JuMP.Model, solver::Solver)
    try
        JuMP.set_optimizer(rlx, solver.solver; add_bridges = solver.add_bridges)
        set_solver_attributes(rlx, solver.settings)
        JuMP.optimize!(rlx)
        # The relaxation has one scalar objective, so its value is a `Float64`.
        return if JuMP.is_solved_and_feasible(rlx)
            JuMP.objective_value(rlx)::Float64
        else
            nothing
        end
    catch
        return nothing
    end
end
"""
    scale_ceiling(model::JuMP.Model, kc::ScaleCeiling{<:AbstractRiskJuMPOptimisationEstimator})
        -> Number

Return the ceiling ``\\bar{k}`` of the variable ``k`` of a head under [`MaximumRatio`](@ref), a [`MeanRisk`](@ref) or a [`FactorRiskContribution`](@ref).

[`model_scale_ceiling!`](@ref) calls it with the [`ScaleCeiling`](@ref) of the head. The type of the head picks the method. The call comes after the last row of the model and before the rows of the gates ([`set_big_m_rows!`](@ref)), so the ceiling reads every row.

In the return form, the normalisation fixes ``k = \\mathrm{ohf} / e(\\boldsymbol{w})``. [`relaxation_excess_range`](@ref) gives the least excess return ``e^{-}`` and the largest one ``e^{+}`` of a book of the linear relaxation of the rows. The relaxation holds the weight bounds, the budgets, the linear, centrality and turnover rows, and every other affine row, those of a custom constraint too. When ``e^{-} > \\tau e^{+}``, every book has ``k \\leq \\mathrm{ohf} / e^{-}``, so that is the ceiling. It is exact, with a margin of ``\\tau`` of it for the tolerance of the solver. A row that is not linear only makes the set of books smaller, so the ceiling holds over the model.

Otherwise the relaxation holds a book whose excess return is zero or less, and no linear programme bounds ``k`` of the best book. The ceiling is then the estimate of [`maximum_ratio_scale_ceiling`](@ref), and at least ``m\\, \\mathrm{ohf} / e^{+}``, with ``m`` the field `margin` of the field `kest` of the [`MaximumRatio`](@ref). Every book has ``k \\geq \\mathrm{ohf} / e^{+}``, so a smaller ceiling cuts every book.

This ceiling is not a bound. [`relaxation_objective_floor`](@ref) gives the least value ``F_{\\min}`` of the risk plus the Objective Penalty of a book of the relaxation of every row. [`set_scale_ceiling_certificate!`](@ref) registers the floor ``\\bar{k} F_{\\min}`` of the objective of a cut book. After the solve, [`scale_ceiling_certificate!`](@ref) takes the action of the field `kceil` of [`JuMPOptimiser`](@ref) when the objective of the solve is above that floor. The default warns. [`RaiseScaleCeiling`](@ref) builds the model again with the factor `kc.fac` of the ceiling, which multiplies this estimate, and the floor grows with it.

The risk form holds ``k^{d} R(\\boldsymbol{w}) \\leq \\mathrm{ohf}``, so its ceiling is ``\\max(1, \\mathrm{ohf} / R_{\\min})`` for every degree ``d \\geq 1``, [`risk_form_scale_ceiling`](@ref). A floor that is not positive, or that no solver gave, keeps the estimate. The estimate reads the size of the book from [`book_size_estimate`](@ref), and the form of the return terms from [`may_take_risk_form`](@ref). It reads the bound of the box of each weight from [`ratio_excess_bound`](@ref).

# Mathematical definition

```math
\\begin{align}
\\bar{k} &= \\begin{cases}
\\left(1 + \\tau\\right) \\dfrac{\\mathrm{ohf}}{e^{-}} & \\text{if the model takes the return form and } e^{-} > \\tau e^{+}\\,, \\\\
f \\max\\left(\\hat{k},\\, \\dfrac{m\\, \\mathrm{ohf}}{e^{+}}\\right) & \\text{if the model takes the return form and } e^{-} \\leq \\tau e^{+}, 0 < e^{+}\\,, \\\\
\\left(1 + \\tau\\right) \\max\\left(1,\\, \\dfrac{\\mathrm{ohf}}{R_{\\min}}\\right) & \\text{if the model takes the risk form and } R_{\\min} > 0\\,, \\\\
\\hat{k} & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:k_ceil])
  - ``\\hat{k}``: The estimate of [`maximum_ratio_scale_ceiling`](@ref).
  - $(math_dict[:ohf_ratio])
  - ``e^{-}``, ``e^{+}``: The least and the largest excess return of [`relaxation_excess_range`](@ref). A programme that no solver solves gives the estimate.
  - ``R_{\\min}``: The least risk of [`relaxation_risk_floor`](@ref).
  - ``f``: The factor `kc.fac` of the ceiling.
  - ``\\tau``: The relative tolerance `rtol` of the [`MaximumRatio`](@ref), where `nothing` reads ``10^{-6}``.

# Arguments

  - $(arg_dict[:model])

  - `kc::ScaleCeiling{<:AbstractRiskJuMPOptimisationEstimator}`: The inputs of the ceiling. The function reads three fields of it:

      + `head`: The head. Only a head under [`MaximumRatio`](@ref) has a variable ``k``, so only such a head reaches this method.
      + `attrs`: The [`ResolvedJuMPOptimiser`](@ref) of the head. The function reads its prior, its return terms, its fees, and the weight bounds, the linear constraints and the turnover constraints of its block.
      + `fac`: The factor of the ceiling. It multiplies the ceiling of an estimate whose certificate the solve checks, and no exact ceiling.

# Returns

  - `k::Number`: The ceiling.

# Related

  - [`ScaleCeiling`](@ref)
  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`model_scale_ceiling!`](@ref)
"""
function scale_ceiling(model::JuMP.Model,
                       kc::ScaleCeiling{<:AbstractRiskJuMPOptimisationEstimator})
    (; head, attrs, fac) = kc
    (; obj, opt) = head
    g = book_size_estimate(attrs.wb, opt.bgt, opt.sbgt, opt.gbgt, size(attrs.pr.X, 2))
    risk_form = may_take_risk_form(attrs.ret, attrs.fees, opt.bgt)
    eb = ratio_excess_bound(obj, attrs.ret, attrs.pr, attrs.wb, opt.bgt, attrs.tn)
    kb = maximum_ratio_scale_ceiling(model, obj, attrs.ret, attrs.pr, g, risk_form,
                                     attrs.lcsr, eb)
    ohf = shared_get(model, :ohf)
    rtol = scale_ceiling_rtol(obj, attrs.pr.X)
    if shared_has(model, :sr_risk)
        return risk_form_scale_ceiling(ohf, kb, relaxation_risk_floor(model, opt.slv), rtol)
    end
    emin, emax = relaxation_excess_range(model, opt.slv, obj.rf)
    k, exact = return_form_scale_ceiling(ohf, kb, emin, emax, rtol, obj.kest.margin)
    if !exact
        k *= fac
        fmin, penalty = relaxation_objective_floor(model, opt.slv)
        set_scale_ceiling_certificate!(model, k, fmin, penalty, rtol)
    end
    return k
end
"""
    scale_ceiling_rtol(obj::MaximumRatio, X::AbstractMatrix) -> Number

Return the relative tolerance of the ceiling of ``k``, the field `rtol` of `obj`.

A field `nothing` reads ``10^{-6}`` in the element type of the returns `X`. The default thus takes the type of the data, as the factor `fac` of the ceiling does. The comparisons of [`return_form_scale_ceiling`](@ref) and [`risk_form_scale_ceiling`](@ref) then promote it as Julia does.

# Arguments

  - `obj`: The ratio objective.
  - `X`: The returns of the prior.

# Returns

  - `rtol::Number`: The tolerance.

# Related

  - [`scale_ceiling`](@ref)
  - [`MaximumRatio`](@ref)
"""
function scale_ceiling_rtol(obj::MaximumRatio, X::AbstractMatrix)
    return something(obj.rtol, convert(eltype(X), 1e-6))
end
"""
    risk_form_scale_ceiling(ohf::Number, kb::Number, min_r, rtol::Number) -> Number

Return the ceiling of ``k`` of a [`MaximumRatio`](@ref) in the risk form, from the least risk of the relaxation.

The risk form holds ``R(\\boldsymbol{y}) = k^{d} R(\\boldsymbol{w}) \\leq \\mathrm{ohf}`` for a risk of degree ``d \\geq 1``. Every book has ``R(\\boldsymbol{w}) \\geq R_{\\min}``, so ``k \\leq (\\mathrm{ohf} / R_{\\min})^{1/d}``, which is at most ``\\max(1, \\mathrm{ohf} / R_{\\min})``. That bound holds for every degree, so it is the ceiling, with a margin of `rtol` of it for the tolerance of the solver. A floor that is not positive, or that no solver gave, keeps the estimate `kb`.

# Arguments

  - `ohf`: The normalisation of the ratio.
  - `kb`: The estimate of [`maximum_ratio_scale_ceiling`](@ref).
  - `min_r`: The least risk of [`relaxation_risk_floor`](@ref), or `nothing`.
  - `rtol`: The relative tolerance of [`scale_ceiling_rtol`](@ref).

# Returns

  - `k::Number`: The ceiling.

# Related

  - [`scale_ceiling`](@ref)
  - [`relaxation_risk_floor`](@ref)
"""
function risk_form_scale_ceiling(ohf::Number, kb::Number, ::Nothing, ::Number)
    return kb
end
function risk_form_scale_ceiling(ohf::Number, kb::Number, min_r::Number, rtol::Number)
    return min_r > zero(min_r) ? (1 + rtol) * max(one(ohf), ohf / min_r) : kb
end
"""
    return_form_scale_ceiling(ohf::Number, kb::Number, emin, emax, rtol::Number, margin::Number) -> Tuple

Return the ceiling of ``k`` of a [`MaximumRatio`](@ref) in the return form, and whether it holds every book.

The function reads the range of the excess return of the relaxation. [`scale_ceiling`](@ref) states the rule. A range that no solver gave, `nothing`, keeps the estimate `kb`.

A least excess return ``e^{-}`` at or below `rtol` times ``e^{+}`` counts as zero. The relaxation gives each value to the tolerance of its solver, and `rtol` is the margin that the ceiling already takes for that tolerance. A ceiling ``\\mathrm{ohf} / e^{-}`` from such a value is at least ``1 / \\mathrm{rtol}`` times the least ``k`` of a book, a big-M constant that a solver cannot hold. The function then keeps the estimate, which the solve checks with its certificate, and warns once when ``e^{-}`` is positive.

# Arguments

  - `ohf`: The normalisation of the ratio.
  - `kb`: The estimate of [`maximum_ratio_scale_ceiling`](@ref).
  - `emin`, `emax`: The range of [`relaxation_excess_range`](@ref), or `nothing`.
  - `rtol`: The relative tolerance of [`scale_ceiling_rtol`](@ref).
  - `margin`: The factor of the least `k` of a book where the least excess return counts as zero. It is the field `margin` of the field `kest` of the [`MaximumRatio`](@ref).

# Returns

  - `(k, exact)::Tuple`: The ceiling, and `true` when it holds every book, so the solve checks no certificate.

# Related

  - [`scale_ceiling`](@ref)
  - [`relaxation_excess_range`](@ref)
"""
function return_form_scale_ceiling(ohf::Number, kb::Number, ::Nothing, ::Nothing, ::Number,
                                   ::Number)::Tuple
    return kb, false
end
function return_form_scale_ceiling(ohf::Number, kb::Number, emin::Number, emax::Number,
                                   rtol::Number, margin::Number)::Tuple
    if emin > rtol * emax
        return (1 + rtol) * ohf / emin, true
    end
    if emin > zero(emin)
        @warn("The least excess return of the relaxation of the rows, $(emin), is positive but at or below $(rtol) times the largest, $(emax). That factor is the `rtol` of the `MaximumRatio`, and `nothing` reads 1e-6. The least counts as zero, so the ceiling of the scale `k` is an estimate, and the solve checks its certificate. A smaller `rtol` makes the ceiling exact.",
              maxlog = log_limit(:warn, 1), _id = @log_id(:return_form_scale_ceiling))
    end
    return (emax > zero(emax) ? max(kb, margin * ohf / emax) : kb), false
end
"""
    add_to_objective_penalty!(model::JuMP.Model, expr)

Accumulate an expression into the objective penalty term `op` in the JuMP model.

The regularisation, soft-constraint and custom-term builders call it, and
[`add_penalty_to_objective!`](@ref) adds the sum to the objective.

# Algorithm

 1. When the model holds no `op`, register `op` as a zero. Its type is the type of `expr`, a `JuMP.AffExpr` or a `JuMP.QuadExpr`.
 2. When `expr` is quadratic and `op` is affine, register `op` again as a `JuMP.QuadExpr` with the same value.
 3. Add `expr` to `op` in place.

# JuMP formulation

## Expressions

  - `op`: ``\\mathrm{op} + e``.

Where:

  - $(math_dict[:op_penalty])
  - ``e``: The expression `expr`.

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `expr`: JuMP expression to add to the penalty.

# Validation

  - When the model holds no `op`: `expr` is a `JuMP.AffExpr` or a `JuMP.QuadExpr`. Otherwise the function raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`add_penalty_to_objective!`](@ref)
  - [`set_portfolio_objective_function!`](@ref)
"""
function add_to_objective_penalty!(model::JuMP.Model, expr)
    op = if !shared_has(model, :op) && isa(expr, JuMP.AffExpr)
        JuMP.@expression(model, op, zero(JuMP.AffExpr))
    elseif !shared_has(model, :op) && isa(expr, JuMP.QuadExpr)
        JuMP.@expression(model, op, zero(JuMP.QuadExpr))
    elseif shared_has(model, :op)
        shared_get(model, :op)
    else
        throw(ArgumentError("expr must be a JuMP.AffExpr or JuMP.QuadExpr"))
    end
    if isa(expr, JuMP.QuadExpr) && !isa(op, JuMP.QuadExpr)
        JuMP.unregister(model, :op)
        op = JuMP.@expression(model, op, JuMP.QuadExpr(op))
    end
    JuMP.add_to_expression!(op, expr)
    return nothing
end
"""
    add_penalty_to_objective!(model::JuMP.Model, factor::Integer, expr)

Add the accumulated objective penalty to the main objective expression.

An affine expression cannot hold a quadratic penalty in place, so an affine `expr` becomes a `JuMP.QuadExpr` when `op` is quadratic. That makes a new expression, so the caller must use the returned value and not the one it passed in.

# Algorithm

 1. When the model holds no `op`, return `expr` unchanged.
 2. When `op` is quadratic and `expr` is not, register `obj_expr` again as a `JuMP.QuadExpr` that holds `expr`.
 3. Add `factor * op` to `expr` in place, and return it.

# JuMP formulation

## Expressions

  - `obj_expr`: ``e + f\\, \\mathrm{op}``, registered again only in step 2.

Where:

  - ``e``: The objective expression `expr`.
  - ``f``: The sign `factor`.
  - $(math_dict[:op_penalty])

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `factor::Integer`: Sign factor (`1` for minimisation, `-1` for maximisation).
  - `expr`: JuMP objective expression.

# Returns

  - `expr`: The objective expression with the penalty added, promoted to a `JuMP.QuadExpr` if that was needed to hold a quadratic penalty.

# Related

  - [`add_to_objective_penalty!`](@ref)
  - [`set_portfolio_objective_function!`](@ref)
"""
function add_penalty_to_objective!(model::JuMP.Model, factor::Integer, expr)
    if !shared_has(model, :op)
        return expr
    end
    op = shared_get(model, :op)
    if !isa(expr, JuMP.QuadExpr) && isa(op, JuMP.QuadExpr)
        JuMP.unregister(model, :obj_expr)
        expr = JuMP.@expression(model, obj_expr, JuMP.QuadExpr(expr))
    end
    JuMP.add_to_expression!(expr, factor, op)
    return expr
end
"""
    set_portfolio_objective_function!(model, obj)

Set the portfolio objective function in the JuMP model.

The function dispatches on the objective, builds its expression, and adds the [Objective Penalty](@ref add_to_objective_penalty!) that the regularisation, soft-constraint and custom-term builders accumulated.

The function adds nothing to the Objective Penalty, so a model can take one objective after another, as the corners of a [`Frontier`](@ref) sweep do, and each objective holds each contribution once. [`assemble_jump_model!`](@ref) adds the custom objective terms. [`add_penalty_to_objective!`](@ref) applies the sign that matches the sense of the objective, so a contribution always worsens the objective, whichever objective the method builds.

The return term is not an argument. Under [`MaximumRatio`](@ref) the method reads the form from the model instead. A registered `:sr_risk` means the risk form, and no `:sr_risk` means the return form.

# Algorithm

 1. Read the objective scale `so`, and the entries that the objective reads.
 2. Register `obj_expr`, the expression of the objective.
 3. Add the penalty to `obj_expr` with [`add_penalty_to_objective!`](@ref). Use the sign `1` for a minimised objective and `-1` for a maximised one.
 4. Set the objective to `so * obj_expr` in the sense of the objective.

# JuMP formulation

## Expressions

  - `obj_expr`: the expression of the objective, before step 3 adds the penalty to it.

      + ``R(\\boldsymbol{w})`` under [`MinimumRisk`](@ref), and under the return form of [`MaximumRatio`](@ref).
      + ``\\mathrm{ret} - l\\, R(\\boldsymbol{w})`` under [`MaximumUtility`](@ref).
      + ``\\mathrm{ret} - r_f k`` under the risk form of [`MaximumRatio`](@ref).
      + ``\\mathrm{ret}`` under [`MaximumReturn`](@ref).
      + ``\\mathrm{ret}_i`` under [`MaximumElementReturn`](@ref).

## Objective

  - `Min`: ``s_o \\left(R(\\boldsymbol{w}) + \\mathrm{op}\\right)`` under [`MinimumRisk`](@ref) and under the return form of [`MaximumRatio`](@ref).
  - `Max`: ``s_o \\left(\\mathrm{obj\\_expr} - \\mathrm{op}\\right)`` under every other objective.

Where:

  - $(math_dict[:R_w]) It is the model's `:risk`.
  - $(math_dict[:ret_model])
  - $(math_dict[:ret_i_term])
  - $(math_dict[:l_utility])
  - $(math_dict[:r_f_ratio])
  - $(math_dict[:k_budget])
  - $(math_dict[:so_scale])
  - $(math_dict[:op_penalty])
  - ``\\mathrm{obj\\_expr}``: The expression `obj_expr` before step 3.

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `obj::AbstractObjectiveFunction`: Portfolio objective, such as [`MinimumRisk`](@ref) or [`MaximumUtility`](@ref). It is the objective that the method builds, which in a [`Frontier`](@ref) sweep is not the one the user declared.

# Validation

  - An objective that reads ``\\mathrm{ret}`` or ``\\mathrm{ret}_i`` reads an expression that holds no `NaN`. Otherwise [`assert_return_value`](@ref) raises a [`SingularFitError`](@ref), through [`get_ret`](@ref) for ``\\mathrm{ret}``.

# Returns

  - `nothing`.

# Related

  - [`MinimumRisk`](@ref)
  - [`MaximumUtility`](@ref)
  - [`MaximumRatio`](@ref)
  - [`MaximumReturn`](@ref)
  - [`add_penalty_to_objective!`](@ref)
  - [`assemble_jump_model!`](@ref)
"""
function set_portfolio_objective_function!(model::JuMP.Model, ::MinimumRisk)
    so = get_objective_scale(model)
    risk = get_risk(model)
    JuMP.@expression(model, obj_expr, risk)
    obj_expr = add_penalty_to_objective!(model, 1, obj_expr)
    JuMP.@objective(model, Min, so * obj_expr)
    return nothing
end
function set_portfolio_objective_function!(model::JuMP.Model, obj::MaximumUtility)
    so = get_objective_scale(model)
    ret = get_ret(model)
    risk = get_risk(model)
    l = obj.l
    JuMP.@expression(model, obj_expr, ret - l * risk)
    obj_expr = add_penalty_to_objective!(model, -1, obj_expr)
    JuMP.@objective(model, Max, so * obj_expr)
    return nothing
end
function set_portfolio_objective_function!(model::JuMP.Model, obj::MaximumRatio)
    so = get_objective_scale(model)
    if shared_has(model, :sr_risk)
        ret = get_ret(model)
        k = get_k(model)
        rf = obj.rf
        JuMP.@expression(model, obj_expr, ret - rf * k)
        obj_expr = add_penalty_to_objective!(model, -1, obj_expr)
        JuMP.@objective(model, Max, so * obj_expr)
    else
        risk = get_risk(model)
        JuMP.@expression(model, obj_expr, risk)
        obj_expr = add_penalty_to_objective!(model, 1, obj_expr)
        JuMP.@objective(model, Min, so * obj_expr)
    end
    return nothing
end
function set_portfolio_objective_function!(model::JuMP.Model, ::MaximumReturn)
    so = get_objective_scale(model)
    ret = get_ret(model)
    JuMP.@expression(model, obj_expr, ret)
    obj_expr = add_penalty_to_objective!(model, -1, obj_expr)
    JuMP.@objective(model, Max, so * obj_expr)
    return nothing
end
function set_portfolio_objective_function!(model::JuMP.Model, obj::MaximumElementReturn)
    so = get_objective_scale(model)
    ret = assert_return_value(state_get(model, Symbol(""), :ret_, obj.i))
    JuMP.@expression(model, obj_expr, ret)
    obj_expr = add_penalty_to_objective!(model, -1, obj_expr)
    JuMP.@objective(model, Max, so * obj_expr)
    return nothing
end

export MinimumRisk, MaximumUtility, MaximumRatio, MaximumReturn, ScaleCeilingEstimate,
       ScaleFloorEstimate
