"""
    set_model_scales!(model::JuMP.Model, sc::Number, so::Number)

Register the constraint scale `sc` and the objective scale `so` in the JuMP model.

The constraint scale comes first, in the order in which every head passes `opt.sc, opt.so` from its [`JuMPOptimiser`](@ref). JuMP stores a number given to `@expression` as the number itself, so `model[:sc]` and `model[:so]` hold `sc` and `so` with their own types.

# JuMP formulation

## Expressions

  - `so`: ``s_o``, the factor that multiplies the objective.
  - `sc`: ``s_c``, the factor that multiplies both sides of each scaled row.

Where:

  - $(math_dict[:so_scale])
  - $(math_dict[:sc_scale])

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `sc::Number`: Constraint scale, read back by [`get_constraint_scale`](@ref).
  - `so::Number`: Objective scale, read back by [`get_objective_scale`](@ref).

# Returns

  - `nothing`.

# Related

  - [`JuMPOptimiser`](@ref)
  - [`get_constraint_scale`](@ref)
  - [`get_objective_scale`](@ref)
"""
function set_model_scales!(model::JuMP.Model, sc::Number, so::Number)
    JuMP.@expression(model, so, so)
    JuMP.@expression(model, sc, sc)
    return nothing
end
"""
    set_model_observations!(model::JuMP.Model, T::Integer)

Register the observation count of the fit as the model entry `model[:T]`.

Every head calls it beside [`set_model_scales!`](@ref), before a builder runs. One fit has one returns matrix, and its row count is the holding period that every builder measures against, so the count is one entry for the whole model. A builder can therefore read it with [`get_T`](@ref) whatever else the model carries.

The row count of a fold, of a benchmark or of a stacked meta-optimisation panel is a different number. A builder that needs one of those reads the row count of its own matrix.

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `T::Integer`: Observation count of the fit, read back by [`get_T`](@ref).

# Returns

  - `nothing`.

# Related

  - [`set_model_scales!`](@ref)
  - [`get_T`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
function set_model_observations!(model::JuMP.Model, T::Integer)
    shared_set!(model, :T, T)
    return nothing
end
# ---------------------------------------------------------------------------
# Model-state read interface
#
# The JuMP model is the shared blackboard between every constraint and risk
# builder. These accessors give its always-present singleton entries a named,
# checked interface: each asserts the entry has been populated and returns it,
# turning an absent-key bug into a clear error at the read site instead of an
# opaque `KeyError` (or, worse, silent misbehaviour) deep in a builder.
#
# Prefer these over raw `model[:sym]` for the entries they cover. See ADR 0004.
# ---------------------------------------------------------------------------
"""
    get_constraint_scale(model::JuMP.Model)

Return the constraint scale `model[:sc]`.

# Validation

  - `model[:sc]` is registered, by [`set_model_scales!`](@ref). Otherwise an `ArgumentError` names that builder.

# Related

  - [`set_model_scales!`](@ref)
  - [`get_objective_scale`](@ref)
"""
function get_constraint_scale(model::JuMP.Model)
    @argcheck(haskey(model, :sc),
              ArgumentError("model[:sc] (constraint scale) has not been registered; call set_model_scales! first"))
    return model[:sc]
end
"""
    get_objective_scale(model::JuMP.Model)

Return the objective scale `model[:so]`.

# Validation

  - `model[:so]` is registered, by [`set_model_scales!`](@ref). Otherwise an `ArgumentError` names that builder.

# Related

  - [`set_model_scales!`](@ref)
  - [`get_constraint_scale`](@ref)
"""
function get_objective_scale(model::JuMP.Model)
    @argcheck(haskey(model, :so),
              ArgumentError("model[:so] (objective scale) has not been registered; call set_model_scales! first"))
    return model[:so]
end
"""
    get_T(model::JuMP.Model)

Return the observation count of the fit, `model[:T]`.

It is the row count of the returns matrix of the fit. It is not the row count of a fold, of a tracking benchmark or of a stacked meta-optimisation panel. A builder that needs one of those reads its own matrix.

# Validation

  - `model[:T]` is registered, by [`set_model_observations!`](@ref). Otherwise an `ArgumentError` names that builder.

# Related

  - [`set_model_observations!`](@ref)
  - [`get_constraint_scale`](@ref)
  - [`get_objective_scale`](@ref)
"""
function get_T(model::JuMP.Model)
    @argcheck(haskey(model, :T),
              ArgumentError("model[:T] (observation count of the fit) has not been registered; call set_model_observations! first"))
    return model[:T]
end
"""
    get_w(model::JuMP.Model, prefix::Symbol = Symbol(""))

Return the portfolio weight variables `model[Symbol(prefix, :w)]`.

A nested build passes its `prefix` and reads the shifted weights that it registered under that prefix. The empty prefix reads the weights of the head.

# Validation

  - The weights are registered, by [`set_w!`](@ref) for the empty prefix. Otherwise an `ArgumentError` names the missing key.

# Related

  - [`set_w!`](@ref)
"""
function get_w(model::JuMP.Model, prefix::Symbol = Symbol(""))
    @argcheck(haskey(model, Symbol(prefix, :w)),
              ArgumentError("model[$(Symbol(prefix, :w))] (portfolio weights) have not been registered; call set_w! first"))
    return model[Symbol(prefix, :w)]
end
"""
    get_k(model::JuMP.Model)

Return the homogenisation variable `model[:k]`.

A ratio objective such as [`MaximumRatio`](@ref) solves for the scaled weights ``k \\boldsymbol{w}``, and [`process_model`](@ref) divides the solved weights by `k`. Two builders register `k`, and a head reaches one of them. The error message names both.

  - [`set_maximum_ratio_factor_variables!`](@ref) registers a variable ``k \\geq 0`` under [`MaximumRatio`](@ref), and the number `1` under any other objective. Every head that builds an objective calls it.
  - [`_set_risk_budgeting_constraints!`](@ref) declares a variable ``k \\geq k_{\\min} \\geq 0``, because its log barrier fixes the scale of the unscaled weights. [`risk_budgeting_scale_floor`](@ref) sizes the floor. The same head calls [`set_unit_budget!`](@ref), so a builder of a risk or of a penalty that reads [`effective_k`](@ref) gets `1` and not the variable.

Both builders bound `k` below by zero. A row ``\\boldsymbol{a}^\\intercal \\boldsymbol{y} \\leq c\\, k`` of the scaled weights ``\\boldsymbol{y} = k \\boldsymbol{w}`` states ``\\boldsymbol{a}^\\intercal \\boldsymbol{w} \\leq c`` only when ``k > 0``.

A custom constraint reads `k` so that it holds on the reported weights ``\\boldsymbol{w} = \\boldsymbol{y} / k``. Write the row in conic form, then multiply the constant part of each cone argument by `k`. The row then has degree one in ``(\\boldsymbol{y}, k)``. An affine row ``\\boldsymbol{a}^\\intercal \\boldsymbol{w} \\leq c`` becomes ``\\boldsymbol{a}^\\intercal \\boldsymbol{y} \\leq c\\, k``. A row ``\\lVert \\boldsymbol{w} \\rVert_2 \\leq \\sqrt{c}`` becomes the cone `[sqrt(c) * k; y] in SecondOrderCone()`.

Do not write ``\\lVert \\boldsymbol{y} \\rVert_2^2 \\leq c\\, k``. It states ``\\lVert \\boldsymbol{w} \\rVert_2^2 \\leq c / k``. A custom objective term reads [`effective_k`](@ref) and not `get_k`. The term is the perspective ``k f(\\boldsymbol{y} / k)``, and [`RiskBudgeting`](@ref) needs `1` there.

# Validation

  - `model[:k]` is registered. Otherwise an `ArgumentError` names the two builders and the heads that call each.

# Related

  - [`process_model`](@ref)
  - [`get_w`](@ref)
  - [`effective_k`](@ref)
  - [`set_maximum_ratio_factor_variables!`](@ref)
"""
function get_k(model::JuMP.Model)
    @argcheck(haskey(model, :k),
              ArgumentError("model[:k] (homogenisation variable) has not been registered. A head registers it either through set_maximum_ratio_factor_variables! (objective-shaped heads: MeanRisk, FactorRiskContribution, NearOptimalCentring, RelaxedRiskBudgeting) or through _set_risk_budgeting_constraints!, whose log barrier declares k >= min_k >= 0 (RiskBudgeting). Call the one that matches the head before any builder that reads k."))
    return model[:k]
end
"""
    set_unit_budget!(model::JuMP.Model)

Record that the head fixed the budget scale of the model to one.

A head calls it when its own constraints fix the scale of the unscaled weights ``k \\boldsymbol{w}``. The builder of a risk or of a penalty can then use the number `1` in place of the homogenisation variable `k`, so the objective measures the unscaled weights. A bound, a threshold, a target or the gate of a binary still reads [`get_k`](@ref), because the head divides the weights by `k` after the solve. [`RiskBudgeting`](@ref) is the only such head. Its log barrier fixes the scale, and it normalises the weights after the solve. `k` stays a variable ``k \\geq k_{\\min} \\geq 0`` under this record. The budget scale is one, and `k` is not a constant.

# Returns

  - `nothing`.

# Related

  - [`is_unit_budget`](@ref)
  - [`effective_k`](@ref)
"""
function set_unit_budget!(model::JuMP.Model)
    model[:unit_budget] = true
    return nothing
end
"""
    is_unit_budget(model::JuMP.Model)

Return `true` when the head fixed the budget scale to one through [`set_unit_budget!`](@ref).

A builder that gives one risk to the objective and to a bound reads it, because only there do the two need different scales. The gate of a binary does not read it, [`get_k`](@ref).

# Related

  - [`set_unit_budget!`](@ref)
  - [`effective_k`](@ref)
  - [`set_risk_epigraphs!`](@ref)
"""
function is_unit_budget(model::JuMP.Model)
    return haskey(model, :unit_budget)
end
"""
    effective_k(model::JuMP.Model)

Return the scale that the builder of a risk, of a penalty or of a custom objective term divides a power of the scaled weights by: `1` under a unit budget, and `model[:k]` otherwise.

The model solves for the scaled weights ``\\boldsymbol{y} = k \\boldsymbol{w}``. The objective term ``f(\\boldsymbol{w})`` of the reported weights becomes its perspective ``k f(\\boldsymbol{y} / k)``. It has degree one in ``(\\boldsymbol{y}, k)``. A constant ``c`` becomes ``c\\, k``. An affine term needs nothing. The term ``\\lVert \\boldsymbol{w} \\rVert_2^2`` becomes ``\\lVert \\boldsymbol{y} \\rVert_2^2 / k``.

A [`MeanRisk`](@ref) or a [`FactorRiskContribution`](@ref) under [`MaximumRatio`](@ref) returns the variable `model[:k]`. Under any other objective `k` is the number `1`, so the function returns `1`. [`RiskBudgeting`](@ref) returns the number `1` although its `k` is a variable. Its unit budget fixes the scale of the unscaled weights, and a division by the variable `k` adds a term to the risk contributions. A builder that gives one expression to the objective and to a bound builds it with each scale under a unit budget, [`set_risk_epigraphs!`](@ref).

Read `effective_k` in an objective term, as the built-in penalties do. Read [`get_k`](@ref) in a constraint, under every head. A constraint is a row of the scaled weights. It multiplies the constant part of each cone argument by the variable `k`, also under [`RiskBudgeting`](@ref).

# Validation

  - `model[:k]` is registered, also under a unit budget, because the function reads it on both branches. Otherwise [`get_k`](@ref) raises.

# Returns

  - `1` under a unit budget, and the value of [`get_k`](@ref) otherwise.

# Related

  - [`set_unit_budget!`](@ref)
  - [`is_unit_budget`](@ref)
  - [`get_k`](@ref)
  - [`set_risk_epigraphs!`](@ref)
  - [`AbstractCustomJuMPObjective`](@ref)
"""
function effective_k(model::JuMP.Model)
    return ifelse(is_unit_budget(model), 1, get_k(model))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for how the head relates the weights to their long and short parts.

The weights are `model[:w]`, the long part is `model[:lw]` and the short part is `model[:sw]`. A head builds that relation in one of two ways, and a builder that pins the split into parts needs different constraints for each. The head records its way with [`set_decomposition_contract!`](@ref). A builder reads it back with [`decomposition_contract`](@ref) and dispatches on it.

# Related

  - [`WeightsFromParts`](@ref)
  - [`PartsBoundWeights`](@ref)
  - [`set_decomposition_contract!`](@ref)
  - [`decomposition_contract`](@ref)
"""
abstract type AbstractDecompositionContract end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the rules that find the sides of each asset on which a head that holds each asset can hold it.

The row of the logarithm of [`MixedIntegerRiskBudgeting`](@ref) makes each weight nonzero, so the model holds each asset on a side that its rows leave open. The rows of [`set_held_parts_constraints!`](@ref) read the weight bounds of each call. A linear row other than a bound can close a side too, such as a linear constraint ``w_i \\geq 0`` or a short budget of zero. A member of this family selects whether the build also finds such a side, and holds each asset on its other side. Both members give the same optimum. They differ in the rows that the mixed-integer solver reads, and in the cost of the build. [`set_held_side_constraints!`](@ref) dispatches on the member.

All concrete types that select such a rule should subtype `AbstractHeldSideFormulation`.

# Interfaces

To add a rule, subtype `AbstractHeldSideFormulation` and implement the method below. The verb is `public` and not exported, so define the method on the qualified name, `PortfolioOptimisers.set_held_side_constraints!`.

## `set_held_side_constraints!`

  - `set_held_side_constraints!(model::JuMP.Model, slv::Slv_VecSlv, wbs::Tuple, alg::MyFormulation) -> Nothing`: Holds each asset on a side that the rows of `model` leave open. The build calls it once, after every row of every block, on a head whose contract records `held = true`. The verb has no fallback for a subtype, so a subtype with no method of its own raises. A row that it adds removes only integer solutions with no book, so the optimum does not change. Register each row in the model.

### Arguments

  - `model`: The JuMP model, with every row of every block.
  - `slv`: The solvers of the head.
  - `wbs`: The weight bounds of each block.
  - `alg`: The concrete subtype instance, the field `held_side` of the contract of the head.

### Returns

  - `nothing`. The method adds rows to `model`.

# Related

  - [`WeightBoundsHeldSide`](@ref)
  - [`LinearRelaxationHeldSide`](@ref)
  - [`MixedIntegerRiskBudgeting`](@ref)
  - [`WeightsFromParts`](@ref)
  - [`set_held_side_constraints!`](@ref)
"""
abstract type AbstractHeldSideFormulation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Holds each asset of a head that holds each asset on a side that the weight bounds open, and adds no other row.

This is the default. A side that a linear row other than a bound closes keeps its bit. An integer solution with that bit has no book, and the mixed-integer solver refutes it through its conic subproblem. The build solves no programme.

!!! note

    The rule costs the build nothing. A side that a linear row closes keeps the integer solutions that have no book, and the solver must refute each one. Measured on five assets with Pajarito, HiGHS (seeds 0 to 15) and Clarabel, and a time limit of 20 s, two books solved on each seed under this rule and under [`LinearRelaxationHeldSide`](@ref). The first has the bounds ``\\pm 10`` and a short budget of zero. The second has the bounds ``\\pm 10`` and a [`BudgetCosts`](@ref) budget with `xbgt = true` whose initial weights sum to the budget. Seven other cases of sub-group, cost and linear rows solved on each seed under both rules.

# Related

  - [`AbstractHeldSideFormulation`](@ref)
  - [`LinearRelaxationHeldSide`](@ref)
  - [`MixedIntegerRiskBudgeting`](@ref)
  - [`set_held_parts_constraints!`](@ref)
"""
struct WeightBoundsHeldSide <: AbstractHeldSideFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Holds each asset of a head that holds each asset on a side that the linear relaxation of the model opens.

After every row of every block, the build copies the linear rows of the model, relaxes each binary to ``[0, 1]``, and drops each cone. For each asset whose weight bounds open both sides, it maximises ``w_i`` and ``-w_i`` in that relaxation ([`linear_open_sides`](@ref)). It attaches the solver to the relaxation once and changes the objective of each programme in place. When the maximum of a side is zero, no feasible point of the model has a weight on that side, because the relaxation holds each feasible point. The row `held_side` then holds the asset on its other side, as the row `i_mip_lb` does for a side that a bound closes ([`set_held_side_constraints!`](@ref)). The row removes only integer solutions with no book, so the optimum does not change. A book whose bounds close a side of each asset, such as a long-only book, solves no programme.

!!! note

    The rule removes each integer solution with no book that a linear row makes, and the build pays for it. Measured on five assets with [`Variance`](@ref), `so = 10_000`, Pajarito with HiGHS (seeds 0 to 15) and Clarabel, and a time limit of 20 s, two books solved on each seed under this rule and under [`WeightBoundsHeldSide`](@ref). The first has the bounds ``\\pm 10`` and a short budget of zero. The second has the bounds ``\\pm 10`` and a [`BudgetCosts`](@ref) budget with `xbgt = true` whose initial weights sum to the budget. Seven other cases of sub-group, cost and linear rows solved on each seed under both rules.

    The build of a book with the bounds ``\\pm 10``, the median of repeated builds on one thread, took these times and bytes. Under [`WeightBoundsHeldSide`](@ref) it took 0.3, 0.7 and 1.7 ms.

    | Solvers of the presolve       | 5 assets      | 20 assets      | 50 assets      |
    |:----------------------------- |:------------- |:-------------- |:-------------- |
    | HiGHS                         | 18 ms, 0.7 MB | 67 ms, 1.9 MB  | 257 ms, 4.9 MB |
    | Clarabel                      | 14 ms, 3.7 MB | 97 ms, 36 MB   | 566 ms, 195 MB |
    | Pajarito with HiGHS, Clarabel | 69 ms, 11 MB  | 398 ms, 133 MB | 1.66 s, 779 MB |

    With `slv = nothing`, the rule takes the solvers of the optimiser, so a book solved with Pajarito pays the last row: Pajarito runs an outer approximation of its own on each linear programme. Give the rule a linear programming solver in `slv`. With HiGHS, the same book took 17, 67 and 262 ms.

!!! warning

    Pajarito with HiGHS can stall on a book with a short side beside a [`BudgetCosts`](@ref) budget with `xbgt = true`, under this rule and under [`WeightBoundsHeldSide`](@ref). On the book of the warning of [`MixedIntegerRiskBudgeting`](@ref), 5 of 16 seeds stalled under each rule. That warning gives the cause and the settings that solved each seed.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LinearRelaxationHeldSide(;
        slv::Option{<:Slv_VecSlv} = nothing
    ) -> LinearRelaxationHeldSide

Keywords correspond to the struct's fields.

## Validation

  - If `slv` is a `VecSlv`: `!isempty(slv)`.

# Examples

```jldoctest
julia> MixedIntegerRiskBudgeting(; held_side = LinearRelaxationHeldSide())
MixedIntegerRiskBudgeting
  held_side ┼ LinearRelaxationHeldSide
            │   slv ┴ nothing
```

# Related

  - [`AbstractHeldSideFormulation`](@ref)
  - [`WeightBoundsHeldSide`](@ref)
  - [`MixedIntegerRiskBudgeting`](@ref)
  - [`set_held_side_constraints!`](@ref)
  - [`linear_open_sides`](@ref)
"""
@concrete struct LinearRelaxationHeldSide <: AbstractHeldSideFormulation
    """
    The solvers of the linear programmes. `nothing` takes the solvers of the optimiser. A solver of the vector solves each programme that the solvers before it did not solve.
    """
    slv
    function LinearRelaxationHeldSide(slv::Option{<:Slv_VecSlv})
        if isa(slv, VecSlv)
            @argcheck(!isempty(slv), IsEmptyError("slv cannot be empty"))
        end
        return new{typeof(slv)}(slv)
    end
end
function LinearRelaxationHeldSide(;
                                  slv::Option{<:Slv_VecSlv} = nothing)::LinearRelaxationHeldSide
    return LinearRelaxationHeldSide(slv)
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the relation in which the head defines the weights from their long and short parts.

The relation is ``\\boldsymbol{w} = \\boldsymbol{w}^{l} - \\boldsymbol{w}^{s}``, with `lw` and `sw` the model variables. [`set_rb_mip_w!`](@ref) records it.

The identity always holds, so a long-or-short sign pattern pins the parts. With `sw = 0` the identity gives `lw == w`, and `lw >= 0` makes that ``\\max(w_i, 0)``. No slack is left to close.

A head whose rows make each weight nonzero records `held = true`. Each call that pins the decomposition then holds each asset with one sign, on a side that its bounds open, and links the bits of a bundle of its own to the bits of the weights ([`set_held_parts_constraints!`](@ref)). An integer solution with an inactive asset, with the bit of a closed side, or with two signs for one asset makes no feasible book for such a head, and its continuous subproblem can be infeasible with no certificate. The rows remove these integer solutions before the solve. The bits of a sub-group ([`set_held_group_constraints!`](@ref)) and of an exact cost budget ([`set_held_cost_constraints!`](@ref)) read the signs of the weights in the same way. Under [`LinearRelaxationHeldSide`](@ref), a presolve also finds a side that a linear row other than a bound closes ([`set_held_side_constraints!`](@ref)).

$(DocStringExtensions.FIELDS)

# Constructors

    WeightsFromParts(;
        held::Bool = false,
        held_side::AbstractHeldSideFormulation = WeightBoundsHeldSide()
    ) -> WeightsFromParts

Keywords correspond to the struct's fields.

# Related

  - [`AbstractDecompositionContract`](@ref)
  - [`PartsBoundWeights`](@ref)
  - [`AbstractHeldSideFormulation`](@ref)
  - [`set_held_parts_constraints!`](@ref)
"""
struct WeightsFromParts <: AbstractDecompositionContract
    """
    Whether the rows of the head make each weight nonzero, so that the head holds each asset.
    """
    held::Bool
    """
    The rule that finds the sides on which the head holds each asset, read when `held` is `true`. See [`AbstractHeldSideFormulation`](@ref). The field takes the abstract type, so the contract has one concrete type. A builder that reads the contract from the model then dispatches on it with no allocation. A type parameter cost each build of a held model 1 KB more.
    """
    held_side::AbstractHeldSideFormulation
end
function WeightsFromParts(; held::Bool = false,
                          held_side::AbstractHeldSideFormulation = WeightBoundsHeldSide())::WeightsFromParts
    return WeightsFromParts(held, held_side)
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the relation in which the long and short parts bound the weights.

The relation is ``\\boldsymbol{w}^{l} \\geq \\boldsymbol{w}``, ``\\boldsymbol{w}^{s} \\geq -\\boldsymbol{w}`` and ``\\boldsymbol{w}^{l}, \\boldsymbol{w}^{s} \\geq 0``, with `w` the model variable. [`set_weight_constraints!`](@ref) records it.

The parts are upper bounds on the true long and short exposures. A budget built on them, `bgt`, `sbgt` or `gbgt`, therefore bounds the exposure that the weights realise and does not fix it. A sign pattern leaves that slack in place, so a builder that pins the parts under this relation adds two more rows to close it.

# Related

  - [`AbstractDecompositionContract`](@ref)
  - [`WeightsFromParts`](@ref)
"""
struct PartsBoundWeights <: AbstractDecompositionContract end
"""
    set_decomposition_contract!(model::JuMP.Model, dc::AbstractDecompositionContract)

Record how the head relates `model[:w]` to `model[:lw]` and `model[:sw]`, unless a head already recorded it.

A head can run both builders. The mixed-integer [`RiskBudgeting`](@ref) head calls [`set_rb_mip_w!`](@ref), which records [`WeightsFromParts`](@ref), and then passes the same `lw` and `sw` to [`set_weight_constraints!`](@ref), which adds them as bounds and tries to record [`PartsBoundWeights`](@ref). The identity is the stronger statement and still holds, so the first record stays.

# Algorithm

 1. When the model has no entry `:decomposition_contract`, register `dc` under that key.
 2. Otherwise leave the entry unchanged.

# Returns

  - `nothing`.

# Related

  - [`AbstractDecompositionContract`](@ref)
  - [`decomposition_contract`](@ref)
"""
function set_decomposition_contract!(model::JuMP.Model, dc::AbstractDecompositionContract)
    if !haskey(model, :decomposition_contract)
        model[:decomposition_contract] = dc
    end
    return nothing
end
"""
    decomposition_contract(model::JuMP.Model)

Return the relation that the head recorded, or `nothing` when the head recorded none.

`nothing` means that the model has no short side. The weights are their own long part, `lw` is a second name for `w`, and the model has no `sw`, so no split needs to be pinned.

# Related

  - [`AbstractDecompositionContract`](@ref)
  - [`set_decomposition_contract!`](@ref)
"""
function decomposition_contract(model::JuMP.Model)
    return haskey(model, :decomposition_contract) ? model[:decomposition_contract] : nothing
end
"""
    get_ret(model::JuMP.Model)

Return the expected portfolio return expression `model[:ret]`.

Every reader of the return of the model reads it here, so the expression is checked here, with [`assert_return_value`](@ref).

# Validation

  - `model[:ret]` is registered, by [`scalarise_return_expression!`](@ref). Otherwise an `ArgumentError` names that builder.
  - `model[:ret]` holds no `NaN`. Otherwise [`assert_return_value`](@ref) raises a [`SingularFitError`](@ref).

# Related

  - [`scalarise_return_expression!`](@ref)
  - [`assert_return_value`](@ref)
  - [`get_risk`](@ref)
"""
function get_ret(model::JuMP.Model)
    @argcheck(haskey(model, :ret),
              ArgumentError("model[:ret] (portfolio expected-return expression) has not been registered; call scalarise_return_expression! first"))
    return assert_return_value(model[:ret])
end
"""
    assert_return_value(ret::JuMP.GenericAffExpr) -> JuMP.GenericAffExpr

Refuse a return expression that holds `NaN`, and return it otherwise.

A return term whose value does not exist writes `NaN` into its expression. A [`LogarithmicReturn`](@ref) whose observation weights have no entry above zero over the window is the case: its weighted mean divides zero by zero. A view can cut fixed weights to zeros, and an [`AbstractDynamicWeights`](@ref) can resolve to zeros. The weights are then a value of the window, and the builder of the term registers the expression with its `NaN`.

A solve that never reads the return, such as [`MinimumRisk`](@ref) with no return bound, keeps its weights. A solve that reads the return has no value. Each reader calls this function: [`get_ret`](@ref), [`set_return_bounds!`](@ref) and the objective of [`MaximumElementReturn`](@ref). The function raises a [`SingularFitError`](@ref), as a fit on such weights does, see [`fit_observation_weights`](@ref). A solve of [`optimise`](@ref) catches it and runs its fallback chain.

# Arguments

  - `ret`: The return expression that a reader reads.

# Validation

  - The constant and every coefficient of `ret` are not `NaN`. Otherwise the function raises a [`SingularFitError`](@ref).

# Returns

  - `ret::JuMP.GenericAffExpr`: The expression, unchanged.

# Related

  - [`get_ret`](@ref)
  - [`set_return_bounds!`](@ref)
  - [`fit_observation_weights`](@ref)
  - [`SingularFitError`](@ref)
"""
function assert_return_value(ret::JuMP.GenericAffExpr)
    @argcheck(!isnan(JuMP.constant(ret)) && !any(isnan, values(ret.terms)),
              SingularFitError("the return expression of the model holds `NaN`, so it has no value, and a solve that reads it has none. A `LogarithmicReturn` whose observation weights have no entry above zero over the window gives such an expression: a view that cuts fixed weights to the window, or an `AbstractDynamicWeights` that resolves to zeros on it. Give weights with an entry above zero in each window. A solve that does not read the return, such as `MinimumRisk` with no return bound, keeps its weights."))
    return ret
end
"""
    get_risk(model::JuMP.Model)

Return the scalar portfolio risk expression `model[:risk]`.

# Validation

  - `model[:risk]` is registered, by [`scalarise_risk_expression!`](@ref). Otherwise an `ArgumentError` names that builder.

# Related

  - [`scalarise_risk_expression!`](@ref)
  - [`get_ret`](@ref)
"""
function get_risk(model::JuMP.Model)
    @argcheck(haskey(model, :risk),
              ArgumentError("model[:risk] (scalarised risk expression) has not been registered; call scalarise_risk_expression! first"))
    return model[:risk]
end
"""
    has_net_X(model::JuMP.Model, prefix::Symbol = Symbol(""))

Return `true` when [`set_net_portfolio_returns!`](@ref) registered the net portfolio returns `model[Symbol(prefix, :net_X)]`.

# Related

  - [`get_net_X`](@ref)
"""
function has_net_X(model::JuMP.Model, prefix::Symbol = Symbol(""))
    return haskey(model, Symbol(prefix, :net_X))
end
"""
    get_net_X(model::JuMP.Model, prefix::Symbol = Symbol(""))

Return the net portfolio returns expression `model[Symbol(prefix, :net_X)]`.

# Validation

  - The entry is registered, by [`set_net_portfolio_returns!`](@ref). Otherwise an `ArgumentError` names that builder.

# Related

  - [`set_net_portfolio_returns!`](@ref)
  - [`has_net_X`](@ref)
"""
function get_net_X(model::JuMP.Model, prefix::Symbol = Symbol(""))
    @argcheck(has_net_X(model, prefix),
              ArgumentError("model[$(Symbol(prefix, :net_X))] (net portfolio returns) have not been registered; call set_net_portfolio_returns! first"))
    return model[Symbol(prefix, :net_X)]
end

export WeightBoundsHeldSide, LinearRelaxationHeldSide
public get_w, get_k, effective_k, get_constraint_scale, AbstractHeldSideFormulation
