"""
$(DocStringExtensions.TYPEDEF)

Carries one return term's own weight in the return sum, its own lower bound, and the two charges netted out of it.

A [`JuMPOptimiser`](@ref) takes one return term or a vector of them. The settings hold the
data of one term, not of the optimiser. They hold these items:

  - The weight of the term in the return expression.
  - The lower bound of the term.
  - Whether the term enters the return expression.
  - Which of the two portfolio charges the term nets.

Every return estimator holds the settings in its first field, `settings`. A risk measure holds
its [`RiskMeasureSettings`](@ref) in the same way.

The library does not normalise the scales. Two terms at `scale = 1` charge their flagged fees
two times, and two terms at `scale = 0.5` charge them one time. `fee` and `mic` are separate
flags, because the market impact cost already constrains the budget. Thus a term can net the
fees and not the impact cost. A term with `rte = false` stays out of the return expression,
and its own `lb` still binds. Use it to state a term that only constrains the portfolio.

# Mathematical definition

```math
\\begin{align}
\\mathrm{ret} &= \\sum_{i \\,:\\, \\mathrm{rte}_i} s_i\\, \\mathrm{ret}_i\\,, \\\\
\\mathrm{ret}_i &\\geq \\mathrm{lb}_i \\quad \\forall i\\,.
\\end{align}
```

Where:

  - $(math_dict[:ret_model])
  - $(math_dict[:ret_i_term])
  - $(math_dict[:s_i_ret])
  - ``\\mathrm{rte}_i``: The `rte` flag of term ``i``.
  - ``\\mathrm{lb}_i``: The lower bound `lb` of term ``i``. A term with no bound takes no row.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    JuMPReturnsSettings(;
        scale::Number = 1.0,
        lb::Option{<:RkRtBounds} = nothing,
        rte::Bool = true,
        fee::Bool = true,
        mic::Bool = true
    ) -> JuMPReturnsSettings

Keywords correspond to the struct's fields.

## Validation

  - `isfinite(scale)`.
  - If `lb` is a number: `isfinite(lb)`.
  - If `lb` is a vector: `!isempty(lb)` and `all(isfinite, lb)`.

# Related

  - [`ArithmeticReturn`](@ref)
  - [`LogarithmicReturn`](@ref)
  - [`AbstractJuMPReturnsEstimator`](@ref)
  - [`RiskMeasureSettings`](@ref)
"""
@concrete struct JuMPReturnsSettings <: AbstractEstimator
    """
    $(field_dict[:scale_rt])
    """
    scale
    """
    $(field_dict[:lb_rts])
    """
    lb
    """
    $(field_dict[:rte])
    """
    rte
    """
    $(field_dict[:fee_rts])
    """
    fee
    """
    $(field_dict[:mic_rts])
    """
    mic
    function JuMPReturnsSettings(scale::Number, lb::Option{<:RkRtBounds}, rte::Bool,
                                 fee::Bool, mic::Bool)
        @argcheck(isfinite(scale), IsNonFiniteError("scale must be finite, got $scale"))
        if isa(lb, Number)
            @argcheck(isfinite(lb), IsNonFiniteError("lb must be finite, got $lb"))
        elseif isa(lb, VecNum)
            @argcheck(!isempty(lb), IsEmptyError("lb cannot be empty"))
            @argcheck(all(isfinite, lb),
                      IsNonFiniteError("all elements of lb must be finite"))
        end
        return new{typeof(scale), typeof(lb), typeof(rte), typeof(fee), typeof(mic)}(scale,
                                                                                     lb,
                                                                                     rte,
                                                                                     fee,
                                                                                     mic)
    end
end
function JuMPReturnsSettings(; scale::Number = 1.0, lb::Option{<:RkRtBounds} = nothing,
                             rte::Bool = true, fee::Bool = true, mic::Bool = true)
    return JuMPReturnsSettings(scale, lb, rte, fee, mic)
end
"""
    const VecJRE = AbstractVector{<:AbstractJuMPReturnsEstimator}

Alias for a vector of return terms.

It is the return-side twin of [`VecRM`](@ref). An optimiser holds several return terms as
this vector, so a function that reaches one term reaches all of them.
[`factory`](@ref) and [`port_opt_view`](@ref) need no method of their own for it, because their
generic vector methods rebuild and view each term in turn. Each term keeps its own settings,
its own uncertainty set and its own characteristic. An outer `ucs` argument is the same for all
of the terms, because [`pipe_route`](@ref) routes a bare mean uncertainty set to a single term
alone.

# Related

  - [`AbstractJuMPReturnsEstimator`](@ref)
  - [`JRE_VecJRE`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
"""
const VecJRE = AbstractVector{<:AbstractJuMPReturnsEstimator}
"""
    const JRE_VecJRE = Union{AbstractJuMPReturnsEstimator, VecJRE}

Field bound for [`JuMPOptimiser`](@ref)'s `ret` slot, which takes one return term or several.

It is the return-side twin of [`RM_VecRM`](@ref).

# Related

  - [`AbstractJuMPReturnsEstimator`](@ref)
  - [`VecJRE`](@ref)
"""
const JRE_VecJRE = Union{AbstractJuMPReturnsEstimator, VecJRE}
"""
    const ArithRetMu = Union{Num_VecNum, AbstractExpectedReturnsEstimator, AbstractPriorEstimator}

Field bound for [`ArithmeticReturn`](@ref)'s `mu` slot, which holds the expected returns or the Estimator that computes them, a [`DeferredQuantity`](@ref).

The bound is [`MuSlot`](@ref) less a [`VectorScalar`](@ref), for two reasons. A `VectorScalar` is the centre target of a moment risk measure. The return expression is `dot_scalar(mu, w)`, which takes a number or a vector. A `VectorScalar` is also an [`AbstractResult`](@ref), and an Estimator must not hold one.

# Related

  - [`ArithmeticReturn`](@ref)
  - [`MuSlot`](@ref)
  - [`DeferredQuantity`](@ref)
  - [`resolve_deferred_quantities`](@ref)
"""
const ArithRetMu = Union{Num_VecNum, AbstractExpectedReturnsEstimator,
                         AbstractPriorEstimator}
"""
$(DocStringExtensions.TYPEDEF)

Computes the portfolio return as the arithmetic mean return, the dot product of the expected returns and the weights.

The term takes an optional uncertainty set on the mean vector, a box, ellipsoidal,
``\\ell_1``, signed ``\\ell_1`` or norm-ball set. With a set, the term is the worst-case
expected return over the set instead of the point estimate, which gives a robust return.

The `ucs` field takes a mean uncertainty set that [`mu_ucs`](@ref) built, or an estimator of
one. A built set is the simpler route, as a built [`sigma_ucs`](@ref) result is for
[`UncertaintySetVariance`](@ref). An estimator builds the set when the model is built, so the
optimiser must pass it the returns data `rd`. The term takes its centre from the first of
these three items that exists:

 1. The centre that the set carries.
 2. The field `mu`.
 3. The expected returns of the prior.

A Deferred Quantity in `mu` resolves when a set with its own centre outranks it. The term then
does not use it, as for a stated vector. The lower bound of the term is `settings.lb`.

# Mathematical definition

```math
\\begin{align}
r(\\boldsymbol{w}) &= \\boldsymbol{\\mu}^\\intercal \\boldsymbol{w}\\,, \\\\
\\hat{r}(\\boldsymbol{w}) &= \\underset{\\boldsymbol{\\mu} \\in \\mathcal{U}}{\\min}\\; \\boldsymbol{\\mu}^\\intercal \\boldsymbol{w}\\,.
\\end{align}
```

Where:

  - ``r(\\boldsymbol{w})``: Expected portfolio return, the term without a set.
  - $(math_dict[:rhat_worst]) It is the term with a set.
  - $(math_dict[:mu_er])
  - $(math_dict[:w_port])
  - ``\\mathcal{U}``: The mean uncertainty set `ucs`.

The five [`set_ucs_return_constraints!`](@ref) methods state the closed form of
``\\hat{r}(\\boldsymbol{w})`` for each shape.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ArithmeticReturn(;
        settings::JuMPReturnsSettings = JuMPReturnsSettings(),
        ucs::Option{<:UcSE_UcS} = nothing,
        mu::Option{<:ArithRetMu} = nothing,
        mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot()
    ) -> ArithmeticReturn

Keywords correspond to the struct's fields.

## Validation

  - If `ucs` is an `EllipsoidalUncertaintySet` or a `NormBallUncertaintySet`: must be parameterised by `MuUncertaintySetClass`.
  - If `mu` is a number: `isfinite(mu)`.
  - If `mu` is a vector: `!isempty(mu)` and `all(isfinite, mu)`.

!!! warning

    A stated `mu` stays fixed. A Cross-Validation fold or a subset view receives the vector of the whole universe, so the vector does not follow the refit that the optimisation runs on. To make it follow the fit, put a Deferred Quantity in `mu`, or leave the slot `nothing` so that the prior supplies it.

# Related

  - [`JuMPReturnsSettings`](@ref)
  - [`bounds_returns_estimator`](@ref)
  - [`LogarithmicReturn`](@ref)
  - [`AbstractJuMPReturnsEstimator`](@ref)

# References

  - $(ref_dict[:markowitz1952]) Page 81.
"""
@concrete struct ArithmeticReturn <: AbstractJuMPReturnsEstimator
    """
    $(field_dict[:settings_rt])
    """
    settings
    """
    $(field_dict[:ucs])
    """
    ucs
    """
    $(field_dict[:mu_ret_slot])
    """
    mu
    """
    Square-root algorithm of the matrix of an [`EllipsoidalUncertaintySet`](@ref) in `ucs`, or `nothing` for the plain Cholesky factor, which raises a [`SingularFitError`](@ref) on a matrix that is not positive definite. The default takes the square root of the eigendecomposition of a singular positive semidefinite matrix. [`matrix_square_root`](@ref) states each algorithm. The other sets read no square root.
    """
    mtx_sqrt
    function ArithmeticReturn(settings::JuMPReturnsSettings, ucs::Option{<:UcSE_UcS},
                              mu::Option{<:ArithRetMu},
                              mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm})
        if isa(ucs, EllipsoidalUncertaintySet)
            @argcheck(isa(ucs,
                          EllipsoidalUncertaintySet{<:Any, <:Any, <:MuUncertaintySetClass}),
                      ArgumentError("ucs must be parameterised by MuUncertaintySetClass, got $(typeof(ucs))"))
        elseif isa(ucs, NormBallUncertaintySet)
            @argcheck(isa(ucs,
                          NormBallUncertaintySet{<:Any, <:Any, <:Any,
                                                 <:MuUncertaintySetClass}),
                      ArgumentError("ucs must be parameterised by MuUncertaintySetClass, got $(typeof(ucs))"))
        end
        if isa(mu, VecNum)
            @argcheck(!isempty(mu), IsEmptyError("mu cannot be empty"))
            @argcheck(all(isfinite, mu),
                      IsNonFiniteError("all elements of mu must be finite"))
        elseif isa(mu, Number)
            @argcheck(isfinite(mu), IsNonFiniteError("mu must be finite, got $mu"))
        end
        return new{typeof(settings), typeof(ucs), typeof(mu), typeof(mtx_sqrt)}(settings,
                                                                                ucs, mu,
                                                                                mtx_sqrt)
    end
end
function ArithmeticReturn(; settings::JuMPReturnsSettings = JuMPReturnsSettings(),
                          ucs::Option{<:UcSE_UcS} = nothing,
                          mu::Option{<:ArithRetMu} = nothing,
                          mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())
    return ArithmeticReturn(settings, ucs, mu, mtx_sqrt)
end
"""
    obs_weights_view(rt::ArithmeticReturn, i) -> ArithmeticReturn

Return the estimator with the observation weights of its uncertainty set estimator cut to the observations `i`, through [`obs_weights_fields`](@ref).

The estimator is not [`@propagatable`](@ref), so it needs this method of [`obs_weights_view`](@ref). An uncertainty set estimator in `ucs` fits its prior on the returns of the solve, so a cut of those returns, such as the drop of a Shared Series gap, must reach its weights, see [`shared_series_estimator`](@ref).

# Related

  - [`ArithmeticReturn`](@ref)
  - [`obs_weights_view`](@ref)
"""
function obs_weights_view(rt::ArithmeticReturn, i)::ArithmeticReturn
    return obs_weights_fields(rt, i)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve a Deferred Quantity in [`ArithmeticReturn`](@ref)'s `mu` slot against prior result `pr`.

The estimator has one slot that the prior can supply, so the slot itself admits the Estimator, and the method resolves that one slot. Every `JuMP` path calls it through [`factory`](@ref), which [`resolve_jump_optimiser`](@ref) calls on `opt.ret` before it builds a model. A risk measure has a second entry point, and a return term needs none.

# Algorithm

 1. When `rt.mu` is not a [`DeferredQuantity`](@ref), return `rt` unchanged.
 2. Compute the vector with [`resolve_slot`](@ref) against `pr`.
 3. Rebuild `rt` with the vector in `mu`, through [`rebuild_with_slots`](@ref), and return it.

# Related

  - [`ArithmeticReturn`](@ref)
  - [`ArithRetMu`](@ref)
  - [`resolve_deferred_quantities`](@ref)
  - [`resolve_slot`](@ref)
"""
function resolve_deferred_quantities(rt::ArithmeticReturn, pr::AbstractPriorResult,
                                     ::Any = nothing)
    return rt
end
function resolve_deferred_quantities(rt::ArithmeticReturn{<:Any, <:Any, <:DeferredQuantity},
                                     pr::AbstractPriorResult, ::Any = nothing)
    return rebuild_with_slots(rt, (; mu = resolve_slot(rt.mu, :mu, pr)))
end
# Deferrable slots — see `deferred_slots`. `ucs` holds an Estimator by design, not a Deferred
# Quantity, so it is not declared here. The declaration is what carries this slot into the
# containers that hold a return term — `ExpectedReturn` and `ExpectedReturnRiskRatio`.
deferred_slots(rt::ArithmeticReturn) = (; mu = rt.mu)
"""
    reader_frames(rt::ArithmeticReturn, path::AbstractString, refit::Bool) -> ReturnsFrames

Return the frames of the uncertainty set of `rt`, at `"path.ucs"`, for the frame walk of a head. The set gives the returns data to its own prior, so the prior of the set is a reader of the group of the head.

# Arguments

  - `rt`: The return estimator.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of `rt.ucs`.

# Related

  - [`ArithmeticReturn`](@ref)
  - [`reader_frames`](@ref)
"""
function reader_frames(rt::ArithmeticReturn, path::AbstractString, refit::Bool)
    return @something(slot_frames(rt.ucs, path, :ucs, refit), ReturnsFrames())
end
function factory(rt::ArithmeticReturn, pr::AbstractPriorResult, ::Any, ucs::UcSE_UcS,
                 args...; kwargs...)
    rt = resolve_deferred_quantities(rt, pr)
    return rebuild_struct(rt,
                          (; ucs = ucs_selector(rt.ucs, ucs),
                           mu = nothing_scalar_array_selector(rt.mu, pr.mu)))
end
function factory(rt::ArithmeticReturn, pr::AbstractPriorResult, ::Any; kwargs...)
    rt = resolve_deferred_quantities(rt, pr)
    return rebuild_struct(rt, (; mu = nothing_scalar_array_selector(rt.mu, pr.mu)))
end
function factory(rt::ArithmeticReturn, pr::AbstractPriorResult, ::Any,
                 rd::Option{<:ReturnsResult}, args...; kwargs...)
    # The returns data in the place of a set fits the estimator of the set, as `factory` of
    # an `UncertaintySetVariance` does. `nothing` is the returns data of a call that holds
    # none, so a set that reads the prior fits on `pr` (#2921).
    return ucs_returns_estimator(factory(rt, pr), rd, pr)
end
function factory(rt::ArithmeticReturn, pr::AbstractPriorResult,
                 ucs::Option{<:UcSE_UcS} = nothing; kwargs...)
    rt = resolve_deferred_quantities(rt, pr)
    return rebuild_struct(rt,
                          (; ucs = ucs_selector(rt.ucs, ucs),
                           mu = nothing_scalar_array_selector(rt.mu, pr.mu)))
end
function factory(rt::ArithmeticReturn, ucs::UcSE_UcS, pr::AbstractPriorResult; kwargs...)
    rt = resolve_deferred_quantities(rt, pr)
    return rebuild_struct(rt,
                          (; ucs = ucs_selector(rt.ucs, ucs),
                           mu = nothing_scalar_array_selector(rt.mu, pr.mu)))
end
function factory(rt::ArithmeticReturn, ucs::UcSE_UcS, args...; kwargs...)
    # No prior in hand, so a Deferred Quantity cannot resolve here. It travels on unchanged
    # and the prior-carrying `factory` the sub-problem runs resolves it.
    return rebuild_struct(rt, (; ucs = ucs_selector(rt.ucs, ucs)))
end
function port_opt_view(r::ArithmeticReturn, i, args...)
    uset = port_opt_view(r.ucs, i)
    # A Deferred Quantity crosses the view unsliced: `nothing_scalar_array_view` is the
    # identity on an Estimator. It then computes on the subset, which is the whole
    # fold-stability argument for the feature.
    mu = nothing_scalar_array_view(r.mu, i)
    return rebuild_struct(r, (; ucs = uset, mu = mu))
end
"""
    no_bounds_returns_estimator(r)

Create a version of the return term with its lower bound removed.

The sub-problems of the frontier and of [`NearOptimalCentring`](@ref) call it, because their
corner solves must range over the whole feasible set.

The function removes `lb`, and the term keeps all other fields, `ucs` and `mu` included. The
copy keeps `ucs`, so a corner solve and [`expected_return`](@ref) read the same worst case as
the model of the term. The copy keeps `mu`, because without it the term takes the prior's own
vector as its centre. But a set describes the neighbourhood of the one vector that it was
calibrated on. Also, with several terms, each term then gives the same corner.

# Arguments

  - `r`: One return term, or a vector of them.

# Returns

  - The term, or the vector of terms, without bounds.

# Related

  - [`ArithmeticReturn`](@ref)
  - [`LogarithmicReturn`](@ref)
  - [`no_bounds_optimiser`](@ref)
"""
function no_bounds_returns_estimator(r::AbstractJuMPReturnsEstimator)
    return rebuild_struct(r, (; settings = rebuild_struct(r.settings, (; lb = nothing))))
end
function no_bounds_returns_estimator(r::VecJRE)
    return [no_bounds_returns_estimator(ri) for ri in r]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a copy of return term `r` with its `scale` set to `one(scale)`.

`scale` is the weight of the term in a return expression that several terms build. One term
has nothing to weigh against, so the route for a single term drops the weight. `lb`, `rte`,
`fee` and `mic` are not weights, so the copy keeps them. The bound still binds on the term's
own expression, and the term still charges the same fees. This is the return-side twin of
[`unit_scale_risk_measure`](@ref).

# Algorithm

 1. When `isone(r.settings.scale)`, return `r` unchanged, which allocates nothing.
 2. Otherwise rebuild `r.settings` with `scale = one(scale)`, and keep its other four fields.
 3. Return a copy of `r` that holds the new settings.

# Arguments

  - `r`: An [`AbstractJuMPReturnsEstimator`](@ref).

# Returns

  - The return term with a unit scale.

# Related

  - [`unit_scale_risk_measure`](@ref)
  - [`set_return_constraints!`](@ref)
"""
function unit_scale_returns_estimator(r::AbstractJuMPReturnsEstimator)
    settings = r.settings
    scale = settings.scale
    if isone(scale)
        return r
    end
    s = rebuild_struct(settings, (; scale = one(scale)))
    return rebuild_struct(r, (; settings = s))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a copy of return term `r` with `rte = false`, so its expression joins no return expression of an objective.

This is the copy that a return floor takes when it only bounds the return, as a risk ceiling takes [`no_risk_expr_risk_measure`](@ref). The bound `lb` still binds on the term's own expression, and the term still charges the same fees. `scale` weighs the term only in the return expression, so the copy keeps it and it has no effect.

# Arguments

  - `r`: An [`AbstractJuMPReturnsEstimator`](@ref).

# Returns

  - The return term with `rte = false`, or `r` itself when `rte` is already `false`.

# Related

  - [`no_risk_expr_risk_measure`](@ref)
  - [`unit_scale_returns_estimator`](@ref)
  - [`set_allocation_return_floor!`](@ref)
"""
function no_return_expr_returns_estimator(r::AbstractJuMPReturnsEstimator)
    settings = r.settings
    if !settings.rte
        return r
    end
    s = rebuild_struct(settings, (; rte = false))
    return rebuild_struct(r, (; settings = s))
end
"""
$(DocStringExtensions.TYPEDEF)

Computes the portfolio return as the mean logarithmic return, the Kelly criterion's objective.

The term takes optional observation weights. Unlike [`ArithmeticReturn`](@ref), it holds no
per-asset quantity, which is why this family is named for the return term and not for the
characteristic. [`expected_return`](@ref) computes the same quantity in closed form, and the
model's `:ret` agrees with it when the objective raises the return. The formulation is on
[`set_return_constraints!`](@ref). Page 919 of [kelly1956](@cite) states the criterion for
the bets of a gambler, and Section 7 of [thorp2008](@cite) states it for a portfolio of
securities.

# Mathematical definition

```math
\\begin{align}
r(\\boldsymbol{w}) &= \\frac{\\sum_{t=1}^{T} w_{t} \\ln\\left(1 + \\boldsymbol{x}_t^\\intercal \\boldsymbol{w}\\right)}{\\sum_{t=1}^{T} w_{t}}\\,.
\\end{align}
```

Where:

  - ``r(\\boldsymbol{w})``: Mean logarithmic portfolio return.
  - $(math_dict[:x_t_obs])
  - $(math_dict[:w_port])
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is ``1`` when `w` is `nothing`.
  - $(math_dict[:T])

!!! warning

    This is the mean logarithmic return, not the geometric mean net return
    ``\\prod_t (1 + \\boldsymbol{x}_t^\\intercal \\boldsymbol{w})^{1/T} - 1``. The two are one
    ``\\exp(\\cdot) - 1`` apart, so they order portfolios alike but carry different units.
    `settings.lb` and [`MaximumRatio`](@ref)'s `rf` are therefore stated in log units.
    Apply `exp(r) - 1` to read the value as a net return.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LogarithmicReturn(;
        settings::JuMPReturnsSettings = JuMPReturnsSettings(),
        w::Option{<:ObsWeights} = nothing
    ) -> LogarithmicReturn

Keywords correspond to the struct's fields.

## Validation

  - If `w` is provided: `!isempty(w)`, all elements non-negative and finite.

# Related

  - [`JuMPReturnsSettings`](@ref)
  - [`bounds_returns_estimator`](@ref)
  - [`ArithmeticReturn`](@ref)
  - [`AbstractJuMPReturnsEstimator`](@ref)
  - [`expected_return`](@ref)

# References

  - $(ref_dict[:kelly1956]) Page 919.
  - $(ref_dict[:thorp2008]) Section 7, page 406.
"""
@concrete struct LogarithmicReturn <: AbstractJuMPReturnsEstimator
    """
    $(field_dict[:settings_rt])
    """
    settings
    """
    $(field_dict[:oow])
    """
    w
    function LogarithmicReturn(settings::JuMPReturnsSettings, w::Option{<:ObsWeights})
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(w)}(settings, w)
    end
end
function LogarithmicReturn(; settings::JuMPReturnsSettings = JuMPReturnsSettings(),
                           w::Option{<:ObsWeights} = nothing)
    return LogarithmicReturn(settings, w)
end
function factory(rt::LogarithmicReturn, pr::AbstractPriorResult, args...; kwargs...)
    return LogarithmicReturn(; settings = rt.settings,
                             w = nothing_scalar_array_selector(rt.w, pr.w))
end
"""
    obs_weights_view(rt::LogarithmicReturn, i) -> LogarithmicReturn

Return the estimator with its observation weights cut to the observations `i`, through [`obs_weights_index`](@ref).

The estimator is not [`@propagatable`](@ref), so it needs this method of [`obs_weights_view`](@ref). A cut of the observations of a fit, such as the drop of a Shared Series gap, then cuts the weights of the objective too, see [`shared_series_estimator`](@ref).

# Related

  - [`LogarithmicReturn`](@ref)
  - [`obs_weights_view`](@ref)
"""
function obs_weights_view(rt::LogarithmicReturn, i)::LogarithmicReturn
    return LogarithmicReturn(; settings = rt.settings, w = obs_weights_index(rt.w, i))
end
"""
$(DocStringExtensions.TYPEDEF)

Return term that contributes no return.

`NoReturn` computes nothing. Its value-level twin returns zero, and its formulation adds a
zero return expression. It is the return-side twin of [`NoRisk`](@ref). An optimiser with no
return term states that with it, and then no unused term changes the model class.

[`set_return_constraints!`](@ref) runs in the shared Model Assembly for every optimiser, and
[`JuMPOptimiser`](@ref)'s `ret` slot defaults to [`ArithmeticReturn`](@ref).
[`RiskBudgeting`](@ref), [`RelaxedRiskBudgeting`](@ref) and [`FactorRiskContribution`](@ref)
never read `:ret`. With the default term, they build the whole expression and do not use it.
The expression includes the cones of a mean uncertainty set. An unused term adds rows that the model does not
need, and it can force a conic solver onto a linear programme. `NoReturn` keeps such a model
in its own class, which is the main use of the type. It also lets a caller state that there is
no return term, where the alternative is `settings.rte = false` on every term.

`NoReturn` is coherent only where nothing reads the return expression:

| Optimiser and objective                                     | `NoReturn` |
|:----------------------------------------------------------- |:---------- |
| [`RiskBudgeting`](@ref), [`RelaxedRiskBudgeting`](@ref)     | ok         |
| [`FactorRiskContribution`](@ref) + [`MinimumRisk`](@ref)    | ok         |
| [`FactorRiskContribution`](@ref) + [`MaximumUtility`](@ref) | ok         |
| [`FactorRiskContribution`](@ref) + [`MaximumReturn`](@ref)  | throws     |
| [`FactorRiskContribution`](@ref) + [`MaximumRatio`](@ref)   | throws     |
| [`MeanRisk`](@ref) + [`MinimumRisk`](@ref)                  | ok         |
| [`MeanRisk`](@ref) + [`MaximumUtility`](@ref)               | ok         |
| [`MeanRisk`](@ref) + [`MaximumReturn`](@ref)                | throws     |
| [`MeanRisk`](@ref) + [`MaximumRatio`](@ref)                 | throws     |
| [`NearOptimalCentring`](@ref)                               | throws     |

[`RiskBudgeting`](@ref) and [`RelaxedRiskBudgeting`](@ref) hold no objective, so nothing in
them can read `:ret`. [`FactorRiskContribution`](@ref) holds one, so it refuses the same two
objectives as [`MeanRisk`](@ref).

[`assert_no_return_objective_compatibility`](@ref) makes the objective refusals when the model
is built. Without the refusal, a [`MaximumReturn`](@ref) objective is zero everywhere, and the
solver returns an arbitrary feasible portfolio and reports success. The numerator of a
[`MaximumRatio`](@ref) objective is zero. [`assert_return_term_required`](@ref) makes the
[`NearOptimalCentring`](@ref) refusal in its constructor. That model is infeasible, not
degenerate, because its barrier constrains `exp(log_ret) <= ret - rt`. With no return term,
`ret` and `rt` are both zero. Each refusal also applies to a vector of terms that all carry
`settings.rte = false`. The guards test the expression, not the type of the term.

The term holds no per-asset quantity, so `settings.scale`, `settings.fee` and `settings.mic`
have no effect. A scaled zero is still zero. The builder subtracts no charge, because a charge
makes the expression non-zero, and each guard above uses the zero. A `settings.lb` is legal,
but it binds on a quantity that is always zero, so a positive bound makes the model
infeasible. [`NoRisk`](@ref)'s `settings.ub` has the same effect.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NoReturn(; settings::JuMPReturnsSettings = JuMPReturnsSettings()) -> NoReturn

Keywords correspond to the struct's fields.

# Related

  - [`NoRisk`](@ref)
  - [`JuMPReturnsSettings`](@ref)
  - [`AbstractJuMPReturnsEstimator`](@ref)
  - [`zero_return_expression_flag`](@ref)
  - [`assert_no_return_objective_compatibility`](@ref)
  - [`assert_return_term_required`](@ref)
"""
@concrete struct NoReturn <: AbstractJuMPReturnsEstimator
    """
    $(field_dict[:settings_rt])
    """
    settings
    function NoReturn(settings::JuMPReturnsSettings)
        return new{typeof(settings)}(settings)
    end
end
function NoReturn(; settings::JuMPReturnsSettings = JuMPReturnsSettings())::NoReturn
    return NoReturn(settings)
end
"""
    resolved_expected_return(rt::JRE_VecJRE, wd::VecNum, w::VecNum, X::MatNum,
                             fees::Option{<:Fees}) -> Number
    resolved_expected_return(rt::JRE_VecJRE, wd::VecVecNum, w::VecVecNum, X::MatNum,
                             fees::Option{<:Fees}) -> VecNum

Compute the expected return of the weights `wd` from a return estimator that [`factory`](@ref) resolved against a prior, net of the fee of the portfolio `w`.

A resolved estimator holds every moment that it reads, so the returns matrix `X` is the only data that the function needs. [`expected_return`](@ref) on a prior calls it on `factory(rt, pr)` and `pr.X`, and [`ExpectedReturn`](@ref) and [`ExpectedReturnRiskRatio`](@ref) call it on the returns matrix of the risk path. Thus both routes read one ladder, the ladder of the model that [`set_return_constraints!`](@ref) builds.

[`expected_return`](@ref) states the closed form of each estimator. The function reads the gross return of `wd` and the fee term of `w`. The two are the same vector, except in [`difference_risk`](@ref), where `wd` is the difference of `w` and a benchmark. The `mu` slot of an [`ArithmeticReturn`](@ref) and the `w` slot of a [`LogarithmicReturn`](@ref) take the place of the moments of the prior. An [`ArithmeticReturn`](@ref) reads its `ucs` through [`ucs_expected_return`](@ref). A fitted set gives the worst-case return over the set, and an estimator or `nothing` gives the nominal return. A vector of estimators sums `settings.scale` times the return of each term whose `settings.rte` is `true`.

The second method takes a population, such as the anchors of a sweep of [`NearOptimalCentring`](@ref). It applies the first method to each pair of `wd` and `w`.

# Arguments

  - `rt`: Return estimator that [`factory`](@ref) resolved, or a vector of them.
  - `wd`: The weights whose gross return the function computes, `assets × 1`, or a vector of them.
  - $(arg_dict[:pw])
  - `X`: Asset returns matrix `observations × assets`.
  - `fees`: Fee of the portfolio `w`, or `nothing`.

# Validation

  - The `mu` slot of an [`ArithmeticReturn`](@ref) holds no [`DeferredQuantity`](@ref), from [`assert_resolved_slots`](@ref), and it is not `nothing`. Otherwise the function throws an `ArgumentError` or an `IsNothingError`.
  - The `w` of a [`LogarithmicReturn`](@ref) passes [`checked_observation_weights`](@ref) against the portfolio returns `X * wd`, on which an [`AbstractDynamicWeights`](@ref) resolves. Weights with no entry above zero give the mean no value, so that function raises a [`SingularFitError`](@ref), as a weighted risk measure does.

# Returns

  - `rt::Number`: The expected return of `wd`, net of the fee of `w`. A population gives one number for each member.

# Related

  - [`expected_return`](@ref)
  - [`ExpectedReturn`](@ref)
  - [`ExpectedReturnRiskRatio`](@ref)
  - [`ucs_expected_return`](@ref)
  - [`term_fees`](@ref)
  - [`factory`](@ref)
"""
function resolved_expected_return(rt::ArithmeticReturn, wd::VecNum, w::VecNum, X::MatNum,
                                  fees::Option{<:Fees})
    assert_resolved_slots(rt)
    @argcheck(!isnothing(rt.mu),
              IsNothingError("an `ArithmeticReturn` reads the expected returns `mu` of a prior, and this one holds none. A returns matrix does not hold them. Pass the prior result, for example `expected_risk(r, w, pr)`, or resolve the measure first with `factory(r, pr)`, or state `mu` on the `ArithmeticReturn`."))
    # A fitted set gives the worst case that the model bounds, as the functor of
    # `UncertaintySetVariance` gives the worst-case variance.
    return ucs_expected_return(rt.ucs, rt.mu, wd, rt.mtx_sqrt) -
           term_fees(w, fees, size(X, 1), rt.settings.fee)
end
function resolved_expected_return(rt::LogarithmicReturn, wd::VecNum, w::VecNum, X::MatNum,
                                  fees::Option{<:Fees})
    x = X * wd
    # A dynamic weight resolves on the portfolio returns, as the weights of a risk measure
    # resolve on the series that the measure reads.
    ws = checked_observation_weights(rt.w, x)
    kret = isnothing(ws) ? Statistics.mean(log1p, x) : Statistics.mean(log1p.(x), ws)
    return kret - term_fees(w, fees, size(X, 1), rt.settings.fee)
end
function resolved_expected_return(::NoReturn, wd::VecNum, ::VecNum, ::MatNum,
                                  ::Option{<:Fees})
    # No charge, exactly as `set_return_constraints!` applies none.
    return zero(eltype(wd))
end
function resolved_expected_return(rt::VecJRE, wd::VecNum, w::VecNum, X::MatNum,
                                  fees::Option{<:Fees})
    ret = zero(eltype(wd))
    for rt_i in rt
        if !rt_i.settings.rte
            continue
        end
        ret += rt_i.settings.scale * resolved_expected_return(rt_i, wd, w, X, fees)
    end
    return ret
end
function resolved_expected_return(rt::JRE_VecJRE, wd::VecVecNum, w::VecVecNum, X::MatNum,
                                  fees::Option{<:Fees})
    return [resolved_expected_return(rt, wd[i], w[i], X, fees) for i in eachindex(wd, w)]
end
"""
    ucs_expected_return(ucs, mu::Num_VecNum, w::VecNum,
                        mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())

Compute the expected return of the weights `w` over the mean uncertainty set `ucs`, before the charges.

It is the value level of the return expression that [`set_ucs_return_constraints!`](@ref) builds for the same set. [`resolved_expected_return`](@ref) calls it on the `ucs` of an [`ArithmeticReturn`](@ref), as the functor of [`UncertaintySetVariance`](@ref) calls [`ucs_variance`](@ref). A fitted set gives the worst-case return over the set. An estimator or `nothing` gives the nominal return ``\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w}``, because the set does not exist yet. [`ucs_returns_estimator`](@ref) fits the set before the optimiser builds a model, so every reader of a resolved term reads the worst case.

The model expression lies at or below this value, and the two are equal when the objective raises the return or when the lower bound of the term binds. So a weight vector meets a lower bound on the model expression exactly when this value meets it. A level of a [`Frontier`](@ref) and an anchor of [`NearOptimalCentring`](@ref) read this value, and not the value of the model expression at a corner, which can lie far below it.

# Mathematical definition

```math
\\begin{align}
\\hat{r}_{\\mathrm{box}}(\\boldsymbol{w}) &= \\hat{\\boldsymbol{\\mu}}^\\intercal \\boldsymbol{w} - \\boldsymbol{\\Delta}^\\intercal \\lvert \\boldsymbol{w} \\rvert\\,,\\\\
\\hat{r}_{\\mathrm{ell}}(\\boldsymbol{w}) &= \\hat{\\boldsymbol{\\mu}}^\\intercal \\boldsymbol{w} - \\kappa \\lVert \\mathbf{G}\\boldsymbol{w} \\rVert_2\\,,\\\\
\\hat{r}_{\\ell_1}(\\boldsymbol{w}) &= \\hat{\\boldsymbol{\\mu}}^\\intercal \\boldsymbol{w} - \\epsilon \\lVert \\boldsymbol{\\sigma} \\odot \\boldsymbol{w} \\rVert_\\infty\\,,\\\\
\\hat{r}_{\\pm\\ell_1}(\\boldsymbol{w}) &= \\hat{\\boldsymbol{\\mu}}^\\intercal \\boldsymbol{w} - \\epsilon_{+} \\left(\\underset{i}{\\max}\\, (-\\sigma_i w_i)\\right)_{+} - \\epsilon_{-} \\left(\\underset{i}{\\max}\\, (\\sigma_i w_i)\\right)_{+}\\,,\\\\
\\hat{r}_{\\mathrm{nb}}(\\boldsymbol{w}) &= \\hat{\\boldsymbol{\\mu}}^\\intercal \\boldsymbol{w} - \\kappa_{b} \\lVert \\mathbf{L}^{\\intercal}\\boldsymbol{w} \\rVert_{p^{*}}\\,.
\\end{align}
```

Where:

  - ``\\hat{r}_{\\mathrm{box}}``, ``\\hat{r}_{\\mathrm{ell}}``, ``\\hat{r}_{\\ell_1}``, ``\\hat{r}_{\\pm\\ell_1}``, ``\\hat{r}_{\\mathrm{nb}}``: Worst-case expected return over a [`BoxUncertaintySet`](@ref), an [`EllipsoidalUncertaintySet`](@ref), an [`L1UncertaintySet`](@ref), a [`SignedL1UncertaintySet`](@ref) and a mean [`NormBallUncertaintySet`](@ref).
  - $(math_dict[:mu_hat_ucs])
  - $(math_dict[:w_port])
  - ``\\boldsymbol{\\Delta}``: Half-width of the box, half the difference of its `ub` and `lb` fields.
  - ``\\kappa``, ``\\mathbf{G}``: Radius of the ellipsoid, its `k` field, and the transpose of the square root of its `sigma` field that [`matrix_square_root`](@ref) takes under `mtx_sqrt`.
  - ``\\epsilon``: Radius of the ``\\ell_1`` set, its `eps` field.
  - ``\\epsilon_{+}``, ``\\epsilon_{-}``: Radii of the positive-error and the negative-error sides of the signed set, its `ep` and `en` fields.
  - $(math_dict[:sigma_i_ucs]) ``\\boldsymbol{\\sigma}`` is the vector of these factors, the `sd` field.
  - $(math_dict[:pos_part])
  - ``\\kappa_{b}``, ``\\mathbf{L}``, ``p^{*}``: Radius of the norm ball, its map, and the dual order of its norm, [`dual_norm_order`](@ref) of its `p` field. A map with no column adds nothing.

# Arguments

  - `ucs`: Fitted mean uncertainty set, an estimator of one, or `nothing`.
  - `mu::Num_VecNum`: Fallback centre. The centre that the set carries wins over it.
  - $(arg_dict[:pw])
  - `mtx_sqrt`: Square-root algorithm of the matrix of an ellipsoid, or `nothing` for the plain Cholesky factor. An ellipsoid that states its factor `chol`, and the other sets, ignore it.

# Validation

  - Ellipsoid with no factor: `ucs.sigma` has a square root under `mtx_sqrt`, as [`matrix_square_root`](@ref) states, through [`ellipsoid_chol`](@ref). Raises a [`SingularFitError`](@ref).

# Returns

  - `rt::Number`: The worst-case expected return for a fitted set, and the nominal expected return otherwise.

# Related

  - [`ArithmeticReturn`](@ref)
  - [`resolved_expected_return`](@ref)
  - [`ucs_returns_estimator`](@ref)
  - [`ucs_variance`](@ref)
  - [`set_ucs_return_constraints!`](@ref): The model expression, whose value lies at or below this value.
"""
function ucs_expected_return(::Option{<:AbstractUncertaintySetEstimator}, mu::Num_VecNum,
                             w::VecNum, ::Any = nothing)
    return dot_scalar(mu, w)
end
function ucs_expected_return(ucs::BoxUncertaintySet, mu::Num_VecNum, w::VecNum,
                             ::Any = nothing)
    # The set names its own centre, and `mu` is the fallback (ADR 0050).
    mu = something(ucs.centre, mu)
    return dot_scalar(mu, w) - LinearAlgebra.dot((ucs.ub - ucs.lb) / 2, abs.(w))
end
function ucs_expected_return(ucs::EllipsoidalUncertaintySet, mu::Num_VecNum, w::VecNum,
                             mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot())
    mu = something(ucs.centre, mu)
    G = ellipsoid_chol(ucs, mtx_sqrt)
    return dot_scalar(mu, w) - ucs.k * LinearAlgebra.norm(G * w)
end
function ucs_expected_return(ucs::L1UncertaintySet, mu::Num_VecNum, w::VecNum,
                             ::Any = nothing)
    mu = something(ucs.mu, mu)
    sw = isnothing(ucs.sd) ? w : ucs.sd .* w
    return dot_scalar(mu, w) - ucs.eps * LinearAlgebra.norm(sw, Inf)
end
function ucs_expected_return(ucs::SignedL1UncertaintySet, mu::Num_VecNum, w::VecNum,
                             ::Any = nothing)
    mu = something(ucs.mu, mu)
    sw = isnothing(ucs.sd) ? w : ucs.sd .* w
    z = zero(eltype(sw))
    return dot_scalar(mu, w) - ucs.ep * max(maximum(-sw), z) - ucs.en * max(maximum(sw), z)
end
function ucs_expected_return(ucs::NormBallUncertaintySet{<:Any, <:Any, <:Any,
                                                         <:MuUncertaintySetClass},
                             mu::Num_VecNum, w::VecNum, ::Any = nothing)
    mu = something(ucs.centre, mu)
    # `norm` of an empty vector is zero under every order, so a map with no column pays
    # nothing without a branch, as the builder raises no cone for it.
    penalty = LinearAlgebra.norm(transpose(ucs.L) * w, dual_norm_order(ucs.p))
    return dot_scalar(mu, w) - ucs.kappa * penalty
end
"""
    ucs_returns_estimator(rt, rd::Option{<:ReturnsResult}, pr::AbstractPriorResult)

Fit the estimator in the `ucs` of an [`ArithmeticReturn`](@ref) on the returns data `rd` and the prior result `pr`, so that the set becomes an [`AbstractUncertaintySetResult`](@ref).

[`resolve_jump_optimiser`](@ref) calls it once, on the reduced prior and the reduced returns data that the builder of the model reads. So the model, the levels of a return [`Frontier`](@ref), the anchors of [`NearOptimalCentring`](@ref) and its sub-problems read one fitted set, and [`ucs_expected_return`](@ref) gives the worst case that the model bounds. It is the return twin of [`ucs_risk_measure`](@ref). The prior exists here, so an estimator that reads a prior result is fitted too, through [`mu_ucs`](@ref) of three arguments.

[`factory`](@ref) of an [`ArithmeticReturn`](@ref) calls it too, when its caller passes the returns data in the place of a set. So a [`RiskLoss`](@ref) over an [`ExpectedReturn`](@ref) reads the worst case.

A set that is already fitted, `nothing`, and a term of another type return unchanged. A vector of terms is fitted term by term.

# Arguments

  - `rt`: One return term, or a vector of them.
  - $(arg_dict[:rd])
  - $(arg_dict[:pr])

# Returns

  - The term, or the vector of terms, with each estimator in `ucs` replaced by its fitted set.

# Related

  - [`ArithmeticReturn`](@ref)
  - [`mu_ucs`](@ref)
  - [`ucs_expected_return`](@ref)
  - [`ucs_risk_measure`](@ref)
  - [`resolve_jump_optimiser`](@ref)
"""
function ucs_returns_estimator(rt::ArithmeticReturn{<:Any,
                                                    <:AbstractUncertaintySetEstimator},
                               rd::Option{<:ReturnsResult}, pr::AbstractPriorResult)
    return rebuild_struct(rt, (; ucs = mu_ucs(rt.ucs, rd, pr)))
end
function ucs_returns_estimator(rt::AbstractJuMPReturnsEstimator, ::Option{<:ReturnsResult},
                               ::AbstractPriorResult)
    return rt
end
function ucs_returns_estimator(rt::VecJRE, rd::Option{<:ReturnsResult},
                               pr::AbstractPriorResult)
    return [ucs_returns_estimator(rt_i, rd, pr) for rt_i in rt]
end
function holds_ucs_estimator(::ArithmeticReturn{<:Any, <:AbstractUncertaintySetEstimator})
    return true
end
function holds_ucs_estimator(rt::VecJRE)
    return any(holds_ucs_estimator, rt)
end
"""
    bounds_returns_estimator(r, lb)

Return a copy of return term `r` with its lower bound set to `lb`.

The function pairs bounds with terms one to one. One term takes a scalar bound or `nothing`.
A vector of ``n`` terms takes `nothing`, which clears all ``n`` bounds, or a vector of ``n``
bounds, one for each term. It refuses a single number for a vector of terms. The bound binds on
each term's own expression, and the terms can have different units. Thus no check can find
whether one number has the same meaning for all of the terms.

# Arguments

  - `r`: One return term, or a vector of them.
  - `lb`: The lower bound, which is a number, `nothing`, or a vector with one entry for each term.

# Validation

  - If `r` is a vector and `lb` is a number, the function raises an `ArgumentError`.
  - If `r` and `lb` are vectors: `length(lb) == length(r)`. Otherwise the function raises a `DimensionMismatch`.

# Returns

  - The term, or the vector of terms, with the new lower bound.

# Related

  - [`JuMPReturnsSettings`](@ref)
  - [`ArithmeticReturn`](@ref)
  - [`LogarithmicReturn`](@ref)
"""
function bounds_returns_estimator(r::AbstractJuMPReturnsEstimator, lb::Option{<:RkRtBounds})
    settings = r.settings
    return if lb === settings.lb
        r
    else
        rebuild_struct(r, (; settings = rebuild_struct(settings, (; lb = lb))))
    end
end
function bounds_returns_estimator(r::VecJRE, lb::Nothing)
    return [bounds_returns_estimator(ri, nothing) for ri in r]
end
function bounds_returns_estimator(r::VecJRE, lb::Number)
    return throw(ArgumentError("cannot apply the single bound $lb to $(length(r)) return terms: a bound binds on one term's own expression, and the terms are not guaranteed to share a unit. Pass a vector of $(length(r)) bounds, or `nothing` to clear them all."))
end
function bounds_returns_estimator(r::VecJRE, lb::AbstractVector)
    @argcheck(length(lb) == length(r),
              DimensionMismatch("`lb` must have one entry per return term:\n`length(lb)` => $(length(lb))\n`length(r)` => $(length(r))"))
    return [bounds_returns_estimator(ri, lbi) for (ri, lbi) in zip(r, lb)]
end
function prior_reads(::ArithmeticReturn)
    return true, false
end
function prior_reads(::LogarithmicReturn)
    return false, true
end
function prior_reads(::NoReturn)
    return false, false
end
function prior_reads(rets::VecJRE)
    return mapreduce(prior_reads, (a, b) -> a .| b,
                     Iterators.filter(r -> r.settings.rte, rets); init = (false, false))
end
"""
    joint_period_return(ret::JRE_VecJRE, pr::AbstractPriorResult, prj::AbstractPriorResult) -> JRE_VecJRE

Resolve a return estimator against the prior of the quantity that it joins.

`prj` is the answer of [`joint_period_prior`](@ref) for the whole quantity, such as a ratio. A term that an optimisation resolved holds the mean of `pr` over the horizon. When `prj` describes one period, such a term takes the mean of `prj` in its place. Each other mean belongs to the caller, and the term keeps it. A fitted uncertainty set keeps its centre and its period too.

# Arguments

  - `ret`: Return estimator, or a vector of them.
  - $(arg_dict[:pr])
  - `prj`: `pr`, or its image over one period.

# Returns

  - `ret'::JRE_VecJRE`: The resolved return estimator, or the vector of them.

# Related

  - [`prior_reads`](@ref)
  - [`joint_period_prior`](@ref)
  - [`factory`](@ref)
"""
function joint_period_return(ret::AbstractJuMPReturnsEstimator, pr::AbstractPriorResult,
                             prj::AbstractPriorResult)
    return factory(prj === pr ? ret : release_moments(ret, pr), prj)
end
function joint_period_return(rets::VecJRE, pr::AbstractPriorResult,
                             prj::AbstractPriorResult)
    if prj === pr
        return factory(rets, pr)
    end
    return [joint_period_return(ret, pr, prj) for ret in rets]
end
function release_moments(ret::AbstractJuMPReturnsEstimator, pr::AbstractPriorResult)
    return release_moment_slots(ret, pr)
end
function holds_moments(ret::AbstractJuMPReturnsEstimator)
    return holds_moment_slot(ret)
end

export JuMPReturnsSettings, ArithmeticReturn, LogarithmicReturn, NoReturn,
       bounds_returns_estimator
