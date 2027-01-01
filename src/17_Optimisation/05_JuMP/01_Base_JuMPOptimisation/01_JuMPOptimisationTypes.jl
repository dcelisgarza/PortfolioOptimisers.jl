"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the configuration of a JuMP-based portfolio optimisation.

A subtype, such as [`JuMPOptimiser`](@ref), holds the problem definition that every JuMP-based optimiser shares: the prior, the solvers, the weight bounds and the constraints.

# Related

  - [`AbstractBaseOptimisationEstimator`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
abstract type AbstractBaseJuMPOptimisationEstimator <: AbstractBaseOptimisationEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for portfolio optimisers that build and solve a JuMP model.

A subtype holds a [`JuMPOptimiser`](@ref) in its `opt` field and a fallback in its `fb` field, and adds the fields of its own formulation.

# Related

  - [`AbstractNonFiniteAllocationOptimisationEstimator`](@ref)
  - [`AbstractRiskJuMPOptimisationEstimator`](@ref)
  - [`MeanRisk`](@ref)
"""
abstract type AbstractJuMPOptimisationEstimator <:
              AbstractNonFiniteAllocationOptimisationEstimator end
"""
    const ProgrammeBlockOwner = Union{AbstractProgrammeAllocationSet, AbstractWeightFinaliser}

Groups the owners of a [`ConstraintBlock`](@ref) that project a vector onto its feasible set, and minimise no risk.

A programme Allocation Set projects the step of an online head, and a [`JuMPWeightFinaliser`](@ref) projects the weights of an optimiser with no solver. The builders of a risk constraint and of a tracking error take both as owners.

# Related

  - [`AbstractProgrammeAllocationSet`](@ref)
  - [`AbstractWeightFinaliser`](@ref)
  - [`RiskConstraintOwner`](@ref)
"""
const ProgrammeBlockOwner = Union{AbstractProgrammeAllocationSet, AbstractWeightFinaliser}
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when the optimiser, its inner [`JuMPOptimiser`](@ref) or its fallback carries a time-dependent field.

# Algorithm

 1. Return `true` when [`time_dependent_fields`](@ref) of `opt` is not empty.
 2. Otherwise return `true` when the inner optimiser `opt.opt` is time dependent.
 3. Otherwise return whether the fallback `opt.fb` is time dependent.
"""
function is_time_dependent(opt::AbstractJuMPOptimisationEstimator)
    return (!isempty(time_dependent_fields(opt)) ||
            is_time_dependent(opt.opt) ||
            is_time_dependent(opt.fb))
end
function assert_time_dependent_fold_count(opt::AbstractJuMPOptimisationEstimator,
                                          n::Integer, all_binds::Bool = true)::Nothing
    assert_time_dependent_fields_fold_count(opt, n, all_binds)
    assert_time_dependent_fold_count(opt.opt, n, all_binds)
    assert_time_dependent_fold_count(opt.fb, n, all_binds)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the time-dependent fields of the optimiser for the fold that `ctx` describes.

The optimiser's own scheduled fields take their value for the fold first. The fallback can be one of those fields, so the recursion into the fallback reads the value that the first step put in place.

# Algorithm

 1. Return `opt` unchanged when [`is_time_dependent`](@ref) is `false`.
 2. Replace each scheduled field of `opt` with its value for the fold, through [`update_time_dependent_fields`](@ref), giving the new `opt`.
 3. Resolve the inner optimiser `opt.opt` and the fallback `opt.fb` of the new `opt` with the same `ctx`.
 4. Rebuild `opt` with the two resolved values.
"""
function update_time_dependent_estimator(opt::AbstractJuMPOptimisationEstimator,
                                         ctx::TimeDependentContext, all_binds::Bool = true)
    if !is_time_dependent(opt)
        return opt
    end
    opt = update_time_dependent_fields(opt, ctx, all_binds)
    return rebuild_struct(opt,
                          (; opt = update_time_dependent_estimator(opt.opt, ctx, all_binds),
                           fb = update_time_dependent_estimator(opt.fb, ctx, all_binds)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Replace the time-dependent fields of the optimiser, its inner [`JuMPOptimiser`](@ref) and its fallback with their static defaults.

# Algorithm

 1. Return `opt` unchanged when [`is_time_dependent`](@ref) is `false`.
 2. Replace each scheduled field of `opt` with its static default, through [`reset_time_dependent_fields`](@ref), giving the new `opt`.
 3. Reset the inner optimiser `opt.opt` and the fallback `opt.fb` of the new `opt`.
 4. Rebuild `opt` with the two reset values.
"""
function reset_time_dependent_estimator(opt::AbstractJuMPOptimisationEstimator)
    if !is_time_dependent(opt)
        return opt
    end
    opt = reset_time_dependent_fields(opt)
    return rebuild_struct(opt,
                          (; opt = reset_time_dependent_estimator(opt.opt),
                           fb = reset_time_dependent_estimator(opt.fb)))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for JuMP optimisers whose formulation reads a risk measure.

A subtype minimises a risk measure, or bounds one, as the core of its model.

# Related

  - [`AbstractJuMPOptimisationEstimator`](@ref)
  - [`MeanRisk`](@ref)
  - [`RiskBudgeting`](@ref)
"""
abstract type AbstractRiskJuMPOptimisationEstimator <: AbstractJuMPOptimisationEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the core that every JuMP optimisation result embeds.

It is the result-side twin of [`AbstractBaseJuMPOptimisationEstimator`](@ref). It is not a member of the optimisation result hierarchy. A JuMP result holds its one concrete subtype, [`JuMPOptimisationResult`](@ref), in the field `jr`.

# Related

  - [`JuMPOptimisationResult`](@ref)
  - [`AbstractRiskJuMPOptimisationResult`](@ref)
"""
abstract type AbstractBaseJuMPOptimisationResult <: AbstractResult end
# The concrete core `JuMPOptimisationResult` is defined in 03_JuMPOptimiser_a.jl, after
# `ResolvedJuMPOptimiser` and `JuMPOptimiser` — it is the result-side analogue
# of `JuMPOptimiser` and its typed constructor binds `jor::ResolvedJuMPOptimiser`,
# which must be in scope.
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the JuMP optimisation results that carry a resolved risk measure.

It is the result-side twin of [`AbstractRiskJuMPOptimisationEstimator`](@ref), and [`AbstractNonRiskJuMPOptimisationResult`](@ref) is its sibling for the results that carry no risk measure. A concrete subtype holds an embedded [`JuMPOptimisationResult`](@ref) in its first field `jr`, then its own fields, then the fallback `fb`. Every subtype carries a resolved `r`.

A concrete subtype declares a [`@forward_properties`](@ref) block that reads a field of the subtype directly and forwards every other name, `w` and the fields of `jor` among them, to `jr`. A subtype that holds a composed result in a field forwards into that field first, see [`RJR_NRJR`](@ref).

# Related

  - [`AbstractNonRiskJuMPOptimisationResult`](@ref)
  - [`RJR_NRJR`](@ref)
  - [`AbstractNonJuMPOptimisationResult`](@ref)
  - [`JuMPOptimisationResult`](@ref)
  - [`MeanRiskResult`](@ref)
"""
abstract type AbstractRiskJuMPOptimisationResult <:
              AbstractNonFiniteAllocationOptimisationResult end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the JuMP optimisation results that carry no risk measure.

It is the sibling of [`AbstractRiskJuMPOptimisationResult`](@ref). A relaxed risk budgeting run builds its constraints from the covariance matrix `pr.sigma` and resolves no risk measure, so its result has no `r`. Two branches keep `r` mandatory on the risk branch, where one shared branch would make it optional. A concrete subtype has the same layout as its sibling: the embedded [`JuMPOptimisationResult`](@ref) `jr` first, then its own fields, then the fallback `fb`.

# Related

  - [`AbstractRiskJuMPOptimisationResult`](@ref)
  - [`RJR_NRJR`](@ref)
  - [`RelaxedRiskBudgetingResult`](@ref)
"""
abstract type AbstractNonRiskJuMPOptimisationResult <:
              AbstractNonFiniteAllocationOptimisationResult end
"""
    const RJR_NRJR = Union{AbstractRiskJuMPOptimisationResult, AbstractNonRiskJuMPOptimisationResult}

Union of the two branches of JuMP optimisation results.

Every concrete member declares its own [`@forward_properties`](@ref) block, with `forward(jr)` as its last rule. So a field of the result reads the field, and every other name, `w` and the fields of `jor` among them, reads the embedded [`JuMPOptimisationResult`](@ref) `jr`. The block also gives `ConstructionBase.setproperties`, so `Accessors.set` patches a field of the result, and it refuses a forwarded name with the path that stores it. No property method is written on the union, because the macro does not decorate a `Union`, and a method on it gives no `setproperties`.

# Related

  - [`AbstractRiskJuMPOptimisationResult`](@ref)
  - [`AbstractNonRiskJuMPOptimisationResult`](@ref)
  - [`@forward_properties`](@ref)
"""
const RJR_NRJR = Union{AbstractRiskJuMPOptimisationResult,
                       AbstractNonRiskJuMPOptimisationResult}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the objective functions of a JuMP portfolio optimisation.

Four concrete subtypes are the four classic objectives of Section 8.2 of [cajas2025](@cite), one for each subsection: [`MinimumRisk`](@ref), [`MaximumReturn`](@ref), [`MaximumUtility`](@ref) and [`MaximumRatio`](@ref). The fifth, [`MaximumElementReturn`](@ref), is internal. It maximises one return term, for the corner solves of a return frontier.

[`MinimumRisk`](@ref) and [`MaximumReturn`](@ref) are the two ends of the efficient set of [markowitz1952](@cite). Its expected return-variance rule keeps a portfolio of minimum variance for a given return or more, and of maximum return for a given variance or less, on page 82. [`MaximumRatio`](@ref) picks the portfolio at which a ray from the riskless point is tangent to the opportunity curve, which is the tangency portfolio on page 432 of [sharpe1964](@cite). [`MaximumUtility`](@ref) trades return against risk through a risk aversion parameter, as in Section 8.2.3 of [cajas2025](@cite).

# Related

  - [`MinimumRisk`](@ref)
  - [`MaximumReturn`](@ref)
  - [`MaximumRatio`](@ref)
  - [`MaximumUtility`](@ref)
  - [`MaximumElementReturn`](@ref)

# References

  - $(ref_dict[:cajas2025]) Section 8.2.3, Equation 8.12. $(ref_dict[:no_original_source])
  - $(ref_dict[:markowitz1952]) Page 82.
  - $(ref_dict[:sharpe1964]) Page 432.
"""
abstract type AbstractObjectiveFunction <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the estimators that write the expected portfolio return into a JuMP model.

Two concrete subtypes are the two return definitions of Section 8.1 of [cajas2025](@cite): [`ArithmeticReturn`](@ref), the arithmetic return of its Section 8.1.1, and [`LogarithmicReturn`](@ref), the geometric return of its Section 8.1.2. The third, [`NoReturn`](@ref), writes a return term that is identically zero.

Under a prior with a `horizon`, a return estimator of your own needs a method of [`prior_reads`](@ref). It states whether the estimator reads the moments of the prior, and whether it reads its scenarios.

The arithmetic return is the weighted sum of the expected returns of the assets, on page 81 of [markowitz1952](@cite). The logarithmic return is the expected rate of growth of capital that [kelly1956](@cite) maximises, on pages 919 and 920. The mean of the logarithm of one plus the return of a portfolio is the geometric mean of Chapter 6 of [markowitz1959](@cite), on pages 120 and 121.

# Related

  - [`ArithmeticReturn`](@ref)
  - [`LogarithmicReturn`](@ref)
  - [`NoReturn`](@ref)

# References

  - $(ref_dict[:cajas2025]) Section 8.1.
  - $(ref_dict[:markowitz1952]) Page 81.
  - $(ref_dict[:kelly1956]) Pages 919 and 920.
  - $(ref_dict[:markowitz1959]) Chapter 6, pages 120 and 121.
"""
abstract type AbstractJuMPReturnsEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the constraints that a user adds to a JuMP model.

Do not subtype it directly. Subtype [`AbstractCustomJuMPConstraint`](@ref), implement [`add_custom_constraint!`](@ref) for the subtype, and give an instance to the `ccnt` field of [`JuMPOptimiser`](@ref).

The objective-side extension point, [`AbstractCustomJuMPObjective`](@ref), subtypes [`AbstractEstimator`](@ref) and not this type. It is named here because it is the sibling extension point.

# Related

  - [`AbstractCustomJuMPConstraint`](@ref)
  - [`add_custom_constraint!`](@ref)
  - [`AbstractCustomJuMPObjective`](@ref)
  - [`add_custom_objective_term!`](@ref)
"""
abstract type AbstractJuMPConstraintEstimator <: AbstractConstraintEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for a constraint that the user writes into the JuMP model.

Subtype it and implement [`add_custom_constraint!`](@ref) for the subtype. Give an instance, or a vector of instances, to the `ccnt` field of [`JuMPOptimiser`](@ref).

# Interfaces

To add a constraint, subtype `AbstractCustomJuMPConstraint` with the parameters of the constraint as fields, and implement the method below. The verb is `public` and not exported, so define the method on the qualified name, `PortfolioOptimisers.add_custom_constraint!`.

## `add_custom_constraint!`

  - `add_custom_constraint!(model::JuMP.Model, ccnt::MyConstraint, optimiser, attrs) -> Nothing`: Add the constraint to `model`. The verb has no fallback for a subtype, so a subtype with no method of its own raises. Multiply the constraint by [`get_constraint_scale`](@ref). Under a ratio objective, write the row on the scaled weights `y = get_w(model)` so that it holds on the reported weights. See the rule below.

### Arguments

  - `model`: The JuMP model while it is built. Read the weights with [`get_w`](@ref).
  - `ccnt`: The instance of the subtype.
  - `optimiser`: The owner of the constraint: the outer optimiser, for example the [`MeanRisk`](@ref), or the [`ProgrammeAllocationSet`](@ref) of a constraint in its `ccnt`.
  - `attrs`: For a constraint of a head, the [`ResolvedJuMPOptimiser`](@ref): `attrs.pr` is the prior and `attrs.wb` the weight bounds. For a constraint of a set, `nothing`, because the set has no bundle. Leave `attrs` untyped, so one method serves a constraint of a head and of a set.

### Returns

  - `nothing`.

## A row under a variable `k`

Under a ratio objective the model solves for the scaled weights ``\\boldsymbol{y} = k \\boldsymbol{w}``. [`get_w`](@ref) returns ``\\boldsymbol{y}``, and [`get_k`](@ref) returns the variable `k`.

Write the row in conic form, then multiply the constant part of each cone argument by `get_k(model)`. The row then has degree one in ``(\\boldsymbol{y}, k)``, and it holds on the reported weights ``\\boldsymbol{w} = \\boldsymbol{y} / k``.

An affine row ``\\boldsymbol{a}^\\intercal \\boldsymbol{w} \\leq c`` is ``\\boldsymbol{a}^\\intercal \\boldsymbol{y} \\leq c\\, k``. A row ``\\lVert \\boldsymbol{w} \\rVert_2^2 \\leq c`` is the cone `[sqrt(c) * k; y] in SecondOrderCone()`. Do not write ``\\lVert \\boldsymbol{y} \\rVert_2^2 \\leq c\\, k``, which states ``\\lVert \\boldsymbol{w} \\rVert_2^2 \\leq c / k``.

## A binary, a variable bound and an integer variable

A binary that gates a scaled row under a variable `k` needs the gate ``g = b\\, k``. Do not write `b * get_k(model)`. It is bilinear, and a conic mixed-integer solver refuses it. Do not write a bare `M * b`. It is wrong whenever `k` is not one.

Call [`declare_mip_gate!`](@ref) with an [`AssetMIPSpace`](@ref) of your own prefix and your own key names. Then they do not collide with the keys of the library. Pass the big-M constant of the block, `attrs.cbr.big_m`, so that a stated `big_m` reaches the gate. Its default `nothing` takes the default constant, which under a variable `k` reads the ceiling of `k` after the last row of the model. It returns `(z, g)`, where `g` is `z` when `k` is the number `1`. Write the gated rows on `g`, for example `y[i] <= u * g[i]`, and count the binaries with `z`.

Pass the largest coefficient of your rows on the gate, here `u`, as the last argument `s`. The check of a Gate Leak scales the gate by it, so its tolerance is the largest term that your row lets leak ([`AbstractGateLeakAction`](@ref)).

A bound of a JuMP variable that the constraint creates bounds the scaled variable and cannot take `k`. An example is `@variable(model, 0 <= t[1:N] <= 0.05)`. Write the bound as a row, `t .<= 0.05 * get_k(model)`. An integer variable, such as a lot count, cannot be scaled by a variable `k`, because the row needs ``n\\, k``. The library does not refuse such a variable. The user decides whether the constraint on the scaled variable is what they mean under a ratio objective.

# Related

  - [`add_custom_constraint!`](@ref): the method to implement.
  - [`AbstractCustomJuMPObjective`](@ref): the extension point for an objective term.
  - [`add_custom_objective_term!`](@ref)
  - [`JuMPOptimiser`](@ref): its `ccnt` field holds the custom constraint.
"""
abstract type AbstractCustomJuMPConstraint <: AbstractJuMPConstraintEstimator end
"""
    const VecJuMPConstr = AbstractVector{<:AbstractCustomJuMPConstraint}

Alias for a vector of custom JuMP constraints.

The `ccnt` field of [`JuMPOptimiser`](@ref) accepts a vector, and [`add_custom_constraint!`](@ref) dispatches on this alias to add each entry in order.

# Related

  - [`AbstractCustomJuMPConstraint`](@ref)
"""
const VecJuMPConstr = AbstractVector{<:AbstractCustomJuMPConstraint}
"""
    const JuMPConstr_VecJuMPConstr = Union{AbstractCustomJuMPConstraint, VecJuMPConstr}

Alias for one custom JuMP constraint or a vector of them.

The `ccnt` field of [`JuMPOptimiser`](@ref) accepts a value of this alias, `nothing`, or a time-dependent schedule of either.

# Related

  - [`AbstractCustomJuMPConstraint`](@ref)
  - [`VecJuMPConstr`](@ref)
"""
const JuMPConstr_VecJuMPConstr = Union{AbstractCustomJuMPConstraint, VecJuMPConstr}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for a term that the user adds to the objective of the JuMP model.

Subtype it and implement [`add_custom_objective_term!`](@ref) for the subtype. Give an instance, or a vector of instances, to the `cobj` field of [`JuMPOptimiser`](@ref).

# Interfaces

To add a penalty or a reward, subtype `AbstractCustomJuMPObjective` with the parameters of the term as fields, and implement the method below. The verb is `public` and not exported, so define the method on the qualified name, `PortfolioOptimisers.add_custom_objective_term!`.

## `add_custom_objective_term!`

  - `add_custom_objective_term!(model::JuMP.Model, obj, cobj::MyObjective, optimiser, attrs) -> Nothing`: Add the term to the objective of `model`. The verb has no fallback for a subtype, so a subtype with no method of its own raises. Add the term through [`add_to_objective_penalty!`](@ref), and do not write the objective expression. The model adds the accumulated penalty with the sign that the sense of the objective needs, so a positive term always makes the objective worse, and a reward is a negative term. Under a ratio objective, write the term as a perspective of the scaled weights `y = get_w(model)`, with [`effective_k`](@ref). See the rule below.

### Arguments

  - `model`: The JuMP model while it is built. Read the weights with [`get_w`](@ref).
  - `obj`: The objective of the optimiser that builds the model, see [`add_custom_objective_term!`](@ref). The corners of a [`Frontier`](@ref) sweep solve the same model under other objectives, and the term keeps this `obj` and counts once in each solve.
  - `cobj`: The instance of the subtype.
  - `optimiser`: The owner of the term: the outer optimiser, for example the [`MeanRisk`](@ref), or the [`ProgrammeAllocationSet`](@ref) of a term in its `cobj`.
  - `attrs`: The resolved problem data. For a term of a head it is the [`ResolvedJuMPOptimiser`](@ref), and for a term of a set it is the [`ResolvedConstraintBlock`](@ref) of the set. In both, `attrs.pr` is the prior and `attrs.wb` the weight bounds. Leave `obj` and `attrs` untyped, so one method serves a term of a head and of a set.

### Returns

  - `nothing`.

## A term under a variable `k`

Write the term as the perspective ``k f(\\boldsymbol{y} / k)`` of ``f(\\boldsymbol{w})``. The model solves for the scaled weights ``\\boldsymbol{y} = k \\boldsymbol{w}``, which [`get_w`](@ref) returns.

A constant ``c`` becomes ``c\\, k_e``. An affine term needs nothing. The term ``\\lVert \\boldsymbol{w} \\rVert_2^2`` becomes ``\\lVert \\boldsymbol{y} \\rVert_2^2 / k_e``, where ``k_e`` is [`effective_k`](@ref).

Read `effective_k` in a term and [`get_k`](@ref) in a constraint, because [`RiskBudgeting`](@ref) gives a term the number `1` and a constraint the variable. State ``\\lVert \\boldsymbol{y} \\rVert_2^2 / k_e`` as a rotated second-order cone, as the built-in L2 penalty does. Write the bound of an auxiliary variable of the term as a row. An integer variable cannot take a variable `k`.

# Related

  - [`add_custom_objective_term!`](@ref): the method to implement.
  - [`AbstractCustomJuMPConstraint`](@ref): the extension point for a constraint.
  - [`add_custom_constraint!`](@ref)
  - [`JuMPOptimiser`](@ref): its `cobj` field holds the custom term.
"""
abstract type AbstractCustomJuMPObjective <: AbstractEstimator end
"""
    const VecJuMPObj = AbstractVector{<:AbstractCustomJuMPObjective}

Alias for a vector of custom JuMP objective terms.

The `cobj` field of [`JuMPOptimiser`](@ref) accepts a vector, and [`add_custom_objective_term!`](@ref) dispatches on this alias to add each entry in order.

# Related

  - [`AbstractCustomJuMPObjective`](@ref)
"""
const VecJuMPObj = AbstractVector{<:AbstractCustomJuMPObjective}
"""
    const JuMPObj_VecJuMPObj = Union{AbstractCustomJuMPObjective, VecJuMPObj}

Alias for one custom JuMP objective term or a vector of them.

The `cobj` field of [`JuMPOptimiser`](@ref) accepts a value of this alias, `nothing`, or a time-dependent schedule of either.

# Related

  - [`AbstractCustomJuMPObjective`](@ref)
  - [`VecJuMPObj`](@ref)
"""
const JuMPObj_VecJuMPObj = Union{AbstractCustomJuMPObjective, VecJuMPObj}
"""
$(DocStringExtensions.TYPEDEF)

The default big-M constant of the mixed-integer rows, from the weight bounds.

[`get_mip_ss`](@ref) states the constant. When every weight bound is finite, the bounds give it, and the factor plays no part. An infinite bound holds nothing, so the constant falls back to `fac` times the largest finite magnitude of a bound.

The data do not give that factor. A constant far above the gated terms loosens the relaxation, and a solver can then fail on a book that meets every constraint. A smaller `fac` can help a solver. A larger one keeps a book whose weights are far above the finite bounds.

`BoundBigM()` is the default of a `big_m` slot. A number in the slot states the constant itself.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BoundBigM(; fac::Number = 1000) -> BoundBigM

Keywords correspond to the struct's fields. The default is the factor before it was a field, so the default gives the same constant.

## Validation

  - `fac` is finite and `>= 1`.

# Examples

```jldoctest
julia> BoundBigM(; fac = 100).fac
100
```

# Related

  - [`get_mip_ss`](@ref)
  - [`mip_ss_of_bounds`](@ref)
  - [`JuMPOptimiser`](@ref)
  - [`ConstraintBlock`](@ref)
"""
@concrete struct BoundBigM <: AbstractAlgorithm
    """
    Factor of the largest finite magnitude of a weight bound that makes the constant when a bound is infinite.
    """
    fac
    function BoundBigM(fac::Number)
        assert_finite(fac, :fac)
        @argcheck(fac >= one(fac), DomainError(fac, "fac must be >= 1"))
        return new{typeof(fac)}(fac)
    end
end
function BoundBigM(; fac::Number = 1000)::BoundBigM
    return BoundBigM(fac)
end
"""
    const Num_BoundBigM = Union{Number, BoundBigM}

Alias for a big-M constant that a number states, or that a [`BoundBigM`](@ref) derives from the weight bounds.

The `big_m` field of [`JuMPOptimiser`](@ref) and of [`ConstraintBlock`](@ref) accepts a value of this alias, or a time-dependent schedule of it. The default is `BoundBigM()`.

# Related

  - [`BoundBigM`](@ref)
  - [`get_mip_ss`](@ref)
"""
const Num_BoundBigM = Union{Number, BoundBigM}
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `false`, because a custom JuMP constraint never reads the previous portfolio weights.

The method for a vector returns `true` when one of its entries does, so a vector reports `true` when one of its entries defines its own `true` method.
"""
function needs_previous_weights(::AbstractCustomJuMPConstraint)
    return false
end
function needs_previous_weights(c::VecJuMPConstr)
    return any(needs_previous_weights, c)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `false`, because a custom JuMP objective term never reads the previous portfolio weights.

The method for a vector returns `true` when one of its entries does, so a vector reports `true` when one of its entries defines its own `true` method.
"""
function needs_previous_weights(::AbstractCustomJuMPObjective)
    return false
end
function needs_previous_weights(c::VecJuMPObj)
    return any(needs_previous_weights, c)
end
function port_opt_view(::AbstractCustomJuMPConstraint, ::Any, args...; kwargs...)
    return nothing
end
function port_opt_view(::AbstractCustomJuMPObjective, ::Any, args...; kwargs...)
    return nothing
end
"""
    add_custom_objective_term!(model::JuMP.Model, obj, cobj::Nothing, optimiser, attrs)
    add_custom_objective_term!(model::JuMP.Model, obj, cobj::AbstractCustomJuMPObjective, optimiser, attrs)

Add a custom term to the objective of the JuMP model.

Implement this verb for a subtype of [`AbstractCustomJuMPObjective`](@ref) to price a preference that the library does not name. Add the term with [`add_to_objective_penalty!`](@ref), and do not write the objective expression. [`add_penalty_to_objective!`](@ref) adds the accumulated penalty with the sign that the sense of the objective needs, so a positive term always makes the objective worse, and a reward is a negative term. The implementer therefore does not read the sense, and one method is correct under every objective, [`MaximumRatio`](@ref) included.

`add_to_objective_penalty!` changes an affine accumulator into a quadratic one when a term needs it, so a quadratic term is valid on every configuration.

A term is the perspective ``k_e f(\\boldsymbol{y} / k_e)`` of ``f(\\boldsymbol{w})``. A ratio objective solves for the scaled weights ``\\boldsymbol{y} = k \\boldsymbol{w}``, which [`get_w`](@ref) returns.

A constant ``c`` becomes ``c\\, k_e``. An affine term needs nothing. The term ``\\lVert \\boldsymbol{w} \\rVert_2^2`` becomes ``\\lVert \\boldsymbol{y} \\rVert_2^2 / k_e``. Here ``k_e`` is [`effective_k`](@ref): the variable `k` under [`MaximumRatio`](@ref), and the number `1` under [`RiskBudgeting`](@ref). Read `effective_k` in a term and [`get_k`](@ref) in a constraint.

A variable that the term creates cannot carry a bound of its own under a variable `k`, because the bound limits the scaled variable. Write the bound as a row, `t <= c * get_k(model)`. An integer variable cannot be scaled by a variable `k`.

`nothing`, the value when no custom term is configured, is the only no-op.

[`assemble_jump_model!`](@ref) calls the verb once for each model, while it builds the model. A [`Frontier`](@ref) sweep of [`MeanRisk`](@ref) solves its end points as [`MinimumRisk`](@ref) and [`MaximumReturn`](@ref) on the same model, and the term is in each of these objectives once, with the `obj` of the model. A sweep under [`MaximumRatio`](@ref) solves its end points on a copy of the head built under [`MinimumRisk`](@ref), and the term is in that copy once too.

# Arguments

  - `model::JuMP.Model`: The JuMP model while it is built.
  - `obj`: The objective of the optimiser that builds the model. It is the `obj` of a [`MeanRisk`](@ref) or a [`FactorRiskContribution`](@ref), and [`MinimumRisk`](@ref) for [`RiskBudgeting`](@ref), [`RelaxedRiskBudgeting`](@ref) and the centring solve of [`NearOptimalCentring`](@ref). The end points of a frontier of a [`MaximumRatio`](@ref) solve a copy of the head with [`MinimumRisk`](@ref), so a term there gets [`MinimumRisk`](@ref). The projection programme of a [`ProgrammeAllocationSet`](@ref) gives its Projection Geometry.
  - `cobj`: The custom term, the argument to dispatch on.
  - `optimiser`: The owner of the term. For a term of a head it is the outer optimiser, for example the [`MeanRisk`](@ref), whose `opt` field is the [`JuMPOptimiser`](@ref). For a term in the `cobj` of a [`ProgrammeAllocationSet`](@ref) it is the set.
  - `attrs`: The resolved problem data. For a term of a head it is the [`ResolvedJuMPOptimiser`](@ref): the prior `attrs.pr`, the returns estimator `attrs.ret`, the weight bounds `attrs.wb` and the rest. For a term of a set it is the [`ResolvedConstraintBlock`](@ref) of the set, which holds the prior `attrs.pr`, the rows `attrs.rd` and the slots of the block, and no returns estimator.

# Validation

  - A subtype of [`AbstractCustomJuMPObjective`](@ref) with no method of its own raises an `ArgumentError` that names the subtype and the signature to define. A term with a wrong or stale signature therefore raises, and never adds an empty term in silence.

# Returns

  - `nothing`.

# Related

  - [`AbstractCustomJuMPObjective`](@ref)
  - [`add_to_objective_penalty!`](@ref): how to add a term.
  - [`add_custom_constraint!`](@ref): the verb for a constraint.
"""
function add_custom_objective_term!(::JuMP.Model, ::Any, ::Nothing, ::Any, ::Any)
    return nothing
end
function add_custom_objective_term!(::JuMP.Model, ::Any, cobj::AbstractCustomJuMPObjective,
                                    ::Any, ::Any)
    return throw(ArgumentError("""
                               `$(nameof(typeof(cobj)))` subtypes `AbstractCustomJuMPObjective` but defines no `add_custom_objective_term!` method, so its term would contribute nothing.

                               Define one with the signature:

                                   PortfolioOptimisers.add_custom_objective_term!(model::JuMP.Model, obj, cobj::$(nameof(typeof(cobj))), optimiser, attrs)

                               and contribute the term with `add_to_objective_penalty!(model, expr)`. A reward is a negative contribution; the optimisation sense is applied for you."""))
end
"""
    add_custom_objective_term!(model::JuMP.Model, obj, cobjs::VecJuMPObj, optimiser, attrs)

Add each custom term of a vector to the objective, in order.

The terms add to one shared objective penalty, so a vector in the `cobj` field puts the sum of its terms into the objective.

# Algorithm

 1. For each entry `cobj` of `cobjs`, in order, call [`add_custom_objective_term!`](@ref) with `cobj`.

# Related

  - [`AbstractCustomJuMPObjective`](@ref)
  - [`VecJuMPObj`](@ref)
"""
function add_custom_objective_term!(model::JuMP.Model, obj, cobjs::VecJuMPObj, optimiser,
                                    attrs)
    for cobj in cobjs
        add_custom_objective_term!(model, obj, cobj, optimiser, attrs)
    end
    return nothing
end
"""
    add_custom_constraint!(model::JuMP.Model, ccnt::Nothing, optimiser, attrs)
    add_custom_constraint!(model::JuMP.Model, ccnt::AbstractCustomJuMPConstraint, optimiser, attrs)

Add a custom constraint to the JuMP model.

Implement this verb for a subtype of [`AbstractCustomJuMPConstraint`](@ref) to impose a preference that the library does not name. Multiply the constraint by [`get_constraint_scale`](@ref). Under a ratio objective the model solves for the scaled weights ``\\boldsymbol{y} = k \\boldsymbol{w}``. [`get_w`](@ref) returns ``\\boldsymbol{y}``, and [`get_k`](@ref) returns the variable `k`.

Write the row in conic form, then multiply the constant part of each cone argument by `get_k(model)`. The row then has degree one in ``(\\boldsymbol{y}, k)``, and it holds on the reported weights ``\\boldsymbol{w} = \\boldsymbol{y} / k``.

An affine row ``\\boldsymbol{a}^\\intercal \\boldsymbol{w} \\leq c`` is ``\\boldsymbol{a}^\\intercal \\boldsymbol{y} \\leq c\\, k``. A row ``\\lVert \\boldsymbol{w} \\rVert_2^2 \\leq c`` is the cone `[sqrt(c) * k; y] in SecondOrderCone()`. Do not write ``\\lVert \\boldsymbol{y} \\rVert_2^2 \\leq c\\, k``, which states ``\\lVert \\boldsymbol{w} \\rVert_2^2 \\leq c / k``.

A binary that gates a scaled row needs the gate ``g = b\\, k`` that [`declare_mip_gate!`](@ref) returns, and not `b * get_k(model)`. A bound of a variable that the constraint creates is a row, `t .<= c * get_k(model)`. An integer variable cannot take a variable `k`. See [`AbstractCustomJuMPConstraint`](@ref).

`nothing`, the value when no custom constraint is configured, is the only no-op.

# Arguments

  - `model::JuMP.Model`: The JuMP model while it is built.
  - `ccnt`: The custom constraint, the argument to dispatch on.
  - `optimiser`: The owner of the constraint. For a constraint of a head it is the outer optimiser, for example the [`MeanRisk`](@ref). For a constraint in the `ccnt` of a [`ProgrammeAllocationSet`](@ref) it is the set.
  - `attrs`: The [`ResolvedJuMPOptimiser`](@ref) of a head, or `nothing` for a constraint of a set, which has no bundle.

# Validation

  - A subtype of [`AbstractCustomJuMPConstraint`](@ref) with no method of its own raises an `ArgumentError` that names the subtype and the signature to define. A constraint with a wrong or stale signature therefore raises, and never adds an empty constraint in silence.

# Returns

  - `nothing`.

# Related

  - [`AbstractCustomJuMPConstraint`](@ref)
  - [`add_custom_objective_term!`](@ref): the verb for an objective term.
"""
function add_custom_constraint!(::JuMP.Model, ::Nothing, ::Any, ::Any)
    return nothing
end
function add_custom_constraint!(::JuMP.Model, ccnt::AbstractCustomJuMPConstraint, ::Any,
                                ::Any)
    return throw(ArgumentError("""
                               `$(nameof(typeof(ccnt)))` subtypes `AbstractCustomJuMPConstraint` but defines no `add_custom_constraint!` method, so it would add no constraint.

                               Define one with the signature:

                                   PortfolioOptimisers.add_custom_constraint!(model::JuMP.Model, ccnt::$(nameof(typeof(ccnt))), optimiser, attrs)

                               Scale the constraint by `get_constraint_scale(model)`. Write the row in conic form, and multiply the constant part of each cone argument by `get_k(model)`, the homogenisation variable. The row then has degree one in the scaled weights and holds on the reported weights under a ratio objective (`a'y <= b * k`, and `[sqrt(c) * k; y] in SecondOrderCone()` for `norm(w)^2 <= c`)."""))
end
"""
    add_custom_constraint!(model::JuMP.Model, ccnts::VecJuMPConstr, optimiser, attrs)

Add each custom constraint of a vector to the model, in order.

# Algorithm

 1. For each entry `ccnt` of `ccnts`, in order, call [`add_custom_constraint!`](@ref) with `ccnt`.

# Related

  - [`AbstractCustomJuMPConstraint`](@ref)
  - [`VecJuMPConstr`](@ref)
"""
function add_custom_constraint!(model::JuMP.Model, ccnts::VecJuMPConstr, optimiser, attrs)
    for ccnt in ccnts
        add_custom_constraint!(model, ccnt, optimiser, attrs)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the portfolio weights that one solve of a JuMP model returns.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    JuMPOptimisationSolution(; w::ArrNum) -> JuMPOptimisationSolution

Keywords correspond to the struct's fields.

## Validation

  - `!isempty(w)`.

# Related

  - [`AbstractOptimisationModelResult`](@ref)
  - [`AbstractJuMPOptimisationEstimator`](@ref)
  - [`process_model`](@ref)
"""
@concrete struct JuMPOptimisationSolution <: AbstractOptimisationModelResult
    """
    $(field_dict[:pw])
    """
    w
    function JuMPOptimisationSolution(w::ArrNum)
        @argcheck(!isempty(w), IsEmptyError("w cannot be empty"))
        return new{typeof(w)}(w)
    end
end
function JuMPOptimisationSolution(; w::ArrNum)::JuMPOptimisationSolution
    return JuMPOptimisationSolution(w)
end
"""
    const VecJuMPOptSol = AbstractVector{<:JuMPOptimisationSolution}

Alias for a vector of JuMP optimisation solutions.

A [`Frontier`](@ref) sweep solves one model per point, and its result holds one solution for each point in a vector of this type.

# Related

  - [`JuMPOptimisationSolution`](@ref)
"""
const VecJuMPOptSol = AbstractVector{<:JuMPOptimisationSolution}
"""
    const JuMPOptSol_VecJuMPOptSol = Union{JuMPOptimisationSolution, VecJuMPOptSol}

Alias for one JuMP optimisation solution or a vector of them.

It is the type of the `sol` argument of [`JuMPOptimisationResult`](@ref), which holds one solution for a single solve and a vector for a [`Frontier`](@ref) sweep.

# Related

  - [`JuMPOptimisationSolution`](@ref)
  - [`VecJuMPOptSol`](@ref)
"""
const JuMPOptSol_VecJuMPOptSol = Union{JuMPOptimisationSolution, VecJuMPOptSol}
"""
$(DocStringExtensions.TYPEDEF)

The inputs of the ceiling ``\\bar{k}`` of the variable ``k`` of a head.

The default big-M constant of the mixed-integer rows reads the ceiling.

A head whose ``k`` is a variable passes it to [`set_big_m_rows!`](@ref) after its last row. The ceiling reads the rows of the model. A gate of a model with a variable ``k`` and no stated big-M constant keeps its big-M rows until then, [`big_m_rows!`](@ref).

The ceiling costs a pass over the assets and a sort of the returns. A ratio in its return form also solves the linear rows twice. [`model_scale_ceiling!`](@ref) computes it once for each model, with [`scale_ceiling`](@ref), whose method the type of `head` picks. A model with no gate, or with a stated constant, does not compute it.

# Fields

  - `head`: The head whose ``k`` is a variable: a [`MeanRisk`](@ref) or a [`FactorRiskContribution`](@ref) under [`MaximumRatio`](@ref), or a [`RiskBudgeting`](@ref).
  - `attrs`: The [`ResolvedJuMPOptimiser`](@ref) of the head.
  - `rbr`: The resolved budget of a [`RiskBudgeting`](@ref), from [`set_risk_budgeting_constraints!`](@ref), or `nothing`.
  - `fac`: The factor of the ceiling, of the element type of the returns of the prior. It is `one` of that type, except in a solve again of [`RaiseScaleCeiling`](@ref), which raises the ceiling of an estimate whose certificate failed.

# Related

  - [`scale_ceiling`](@ref)
  - [`model_scale_ceiling!`](@ref)
  - [`set_big_m_rows!`](@ref)
  - [`get_mip_ss`](@ref)
  - [`scale_ceiling_solve`](@ref)
"""
@concrete struct ScaleCeiling <: AbstractResult
    head
    attrs
    rbr
    fac
end

export JuMPOptimisationSolution, JuMPOptimisationResult, BoundBigM
public AbstractCustomJuMPObjective, AbstractCustomJuMPConstraint, VecJuMPObj, VecJuMPConstr,
       Num_BoundBigM, add_custom_objective_term!, add_custom_constraint!,
       add_to_objective_penalty!
