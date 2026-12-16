"""
    get_mip_ss(ss::Number, args...)
    get_mip_ss(ss::Nothing, wb::WeightBounds, model::JuMP.Model,
               sp::AbstractMIPSpace = AssetMIPSpace())

Return the big-M constant of the MIP constraints in the space `sp`.

A stated `ss` is returned as it is. A `nothing` takes the bound that the model holds on each term that the constant releases. The bound takes no factor of its own. The ceiling ``\\bar{k}`` of a variable ``k`` is the one that [`set_big_m_rows!`](@ref) registers after the last row of the model, so the rows that read it wait for it, [`big_m_rows!`](@ref). A model with a stated constant or with no gate does not compute it.

A row on the weights of the space, such as a threshold or the pin of the decomposition, is slack when its bit is off only if the constant is at or above the size of the gated term. That term is the expression of [`mip_wx!`](@ref), ``k \\boldsymbol{x}``, where ``\\boldsymbol{x}`` is the weights of the asset space or the sums of the groups of a sub-group space. A row that makes a gate ``k z`` from a binary ``z`` needs a constant at or above ``k``. When every weight bound is finite, the bounds hold ``\\lvert x_i \\rvert \\leq B``, so ``B`` is the constant when ``k`` is a number, and the constant is exact. When ``k`` is a variable, ``k \\leq \\bar{k}`` gives ``\\lvert k x_i \\rvert \\leq \\bar{k} B``, and the constant is ``\\bar{k} \\max(1, B)``, which also holds the gate. A sub-group space gates the sum of a group, so its ``B`` is the bound of the largest group sum, which can be larger than the bound of one asset. The bound holds because a selection matrix has no negative entry.

A constant far above the gated terms is not a safe margin. It loosens the relaxation, and a solver can then fail on a book that meets every constraint. A `MixedIntegerRiskBudgeting` with bounds of `±10`, no budget and a cardinality failed as `INFEASIBLE` with Pajarito at the old constant `1000 b = 10^4`, and it solved at every constant from `2` to `1000`.

An infinite bound holds nothing, so the constant then falls back to ``1000 b``, the largest finite magnitude ``b`` times `1000`, and to at least ``\\bar{k} \\max(1, b)`` when ``k`` is a variable. ``\\bar{k}`` is not exact, because the solution sets ``k``. The gate rows keep ``k`` at or below the constant, so state a larger `ss` when ``k`` of the solution is near it, or when a book that meets every constraint fails.

# Mathematical definition

```math
\\begin{align}
M &= \\begin{cases}
B & \\text{if every bound is finite and } k \\text{ is a number}\\,, \\\\
\\bar{k} \\max\\left(1,\\, B\\right) & \\text{if every bound is finite and } k \\text{ is a variable}\\,, \\\\
1000\\, b & \\text{if a bound is infinite and } k \\text{ is a number}\\,, \\\\
\\max\\left(1000\\, b,\\, \\bar{k} \\max\\left(1,\\, b\\right)\\right) & \\text{otherwise}\\,,
\\end{cases} \\\\
B &= \\max_{i} \\left(\\mathbf{S} \\boldsymbol{m}\\right)_{i}\\,, \\quad m_{j} = \\max\\left(\\lvert \\ell_{j} \\rvert,\\, \\lvert u_{j} \\rvert\\right)\\,.
\\end{align}
```

Where:

  - ``M``: Big-M constant.
  - ``B``: The bound on the size of each gated term of `sp`, and ``1`` when it is zero.
  - ``\\mathbf{S}``: The map of `sp` from the bounds of the assets to the bounds of its terms, [`mip_bounds`](@ref). It is the identity for the asset space, and the selection matrix `smtx` for a [`SubsetMIPSpace`](@ref).
  - ``\\ell_{j}``, ``u_{j}``: The lower and upper bounds of asset ``j``.
  - ``b``: The largest magnitude of a finite bound of `wb`, and ``1`` when no bound is finite or every finite bound is zero.
  - $(math_dict[:k_budget])
  - $(math_dict[:k_ceil])

# Arguments

  - $(arg_dict[:ss_arg])
  - $(arg_dict[:wb_arg]) The optimiser expands an absent bound to a vector before the MIP builders run, so both sides are vectors.
  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: The space of the gated terms. Every space except a [`SubsetMIPSpace`](@ref) gates the weights or reads the gate rows alone, so it takes the asset space.

# Returns

  - `ss::Number`: The big-M constant.

# Related

  - [`mip_constraints`](@ref)
  - [`set_mip_ss_expr!`](@ref)
  - [`model_scale_ceiling!`](@ref)
  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`scale_ceiling`](@ref)
  - [`WeightBounds`](@ref)
"""
function get_mip_ss(ss::Number, args...)
    return ss
end
function get_mip_ss(ss::Nothing, wb::WeightBounds, model::JuMP.Model,
                    sp::AbstractMIPSpace = AssetMIPSpace())
    finite = all(isfinite, wb.lb) && all(isfinite, wb.ub)
    # With every bound finite, the bound of each gated term of `sp`, exact for a number `k`.
    # An infinite bound holds nothing, so the largest finite magnitude stands in for it.
    m = if finite
        mip_bounds(sp, max.(abs.(wb.lb), abs.(wb.ub)))
    else
        abs.(filter(isfinite, vcat(wb.lb, wb.ub)))
    end
    B = maximum(m; init = zero(eltype(m)))
    B = ifelse(iszero(B), one(B), B)
    M = isa(get_k(model), Number) ? B : model_scale_ceiling!(model, ss) * max(one(B), B)
    return finite ? M : max(1000 * B, M)
end
"""
    set_mip_ss_expr!(model::JuMP.Model, sp::AbstractMIPSpace, ss::Option{<:Number}, wb::WeightBounds)
    set_mip_ss_expr!(model::JuMP.Model, sp::SubsetMIPSpace, ss::Option{<:Number}, wb::WeightBounds)

Register the big-M constant of the space `sp` as a model expression and return it.

The first caller registers the constant with [`get_mip_ss`](@ref), and every later caller reads the registered expression. The asset space, the factor space and the concentration space share the key `:ss`, with the constant of the asset space: their rows gate the weights, or they read the constant in the gate rows of [`declare_mip_gate!`](@ref) alone. A [`SubsetMIPSpace`](@ref) gates the sums of its groups, which can be larger than the bound of one asset, so it registers its own constant under `mip_key(sp, :ss)`.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: The space of the rows that read the constant.
  - $(arg_dict[:ss_arg])
  - $(arg_dict[:wb_arg])

# Returns

  - `ss`: The registered expression of the big-M constant.

# Related

  - [`get_mip_ss`](@ref)
  - [`short_mip_threshold_constraints`](@ref)
  - [`mip_constraints`](@ref)
"""
function set_mip_ss_expr!(model::JuMP.Model, ::AbstractMIPSpace, ss::Option{<:Number},
                          wb::WeightBounds)
    if shared_has(model, :ss)
        return shared_get(model, :ss)
    end
    return shared_set!(model, :ss, JuMP.@expression(model, get_mip_ss(ss, wb, model)))
end
function set_mip_ss_expr!(model::JuMP.Model, sp::SubsetMIPSpace, ss::Option{<:Number},
                          wb::WeightBounds)
    # `mip_key` composes the whole key, so the interface registers it under the empty prefix.
    pfx = Symbol("")
    key = mip_key(sp, :ss)
    if state_has(model, pfx, key)
        return state_get(model, pfx, key)
    end
    return state_set!(model, pfx, key,
                      JuMP.@expression(model, get_mip_ss(ss, wb, model, sp)))
end
"""
$(DocStringExtensions.TYPEDEF)

The rows of one call that read the big-M constant of a space, kept until the ceiling of a variable ``k`` exists.

[`big_m_rows!`](@ref) keeps them under the Model State entry `:big_m_rows`, and [`set_big_m_rows!`](@ref) writes them, in the order of the calls, after every other row of the model.

# Fields

  - `sp::AbstractMIPSpace`: The space whose big-M constant the rows read.
  - `wb::WeightBounds`: The weight bounds that size the constant, as [`get_mip_ss`](@ref) reads them.
  - `f::Function`: Writes the rows. It takes the registered constant, the value of [`set_mip_ss_expr!`](@ref).

# Related

  - [`big_m_rows!`](@ref)
  - [`set_big_m_rows!`](@ref)
"""
struct BigMRows
    sp::AbstractMIPSpace
    wb::WeightBounds
    f::Function
end
"""
    big_m_rows!(f::Function, model::JuMP.Model, sp::AbstractMIPSpace, ss::Option{<:Number}, wb::WeightBounds)

Write the rows of `f` that read the big-M constant of the space `sp`, now or after every other row of the model.

`f` takes the constant that [`set_mip_ss_expr!`](@ref) registers and writes the rows that read it. When the constant is known, the function calls `f` at once: the caller states `ss`, or ``k`` is a number and the bounds of the weights give the constant. When ``k`` is a variable and `ss` is `nothing`, the constant reads the ceiling ``\\bar{k}`` of ``k``. That ceiling reads every row of the model ([`scale_ceiling`](@ref)), so the function keeps `f` in a [`BigMRows`](@ref) under `:big_m_rows`, and the head writes the rows with [`set_big_m_rows!`](@ref) after its last row. A model with no gate keeps nothing and pays nothing.

A row that reads the constant gates a term with a binary. The other rows of the call do not read it, and the function does not hold them back.

# Arguments

  - `f`: Writes the rows. It takes the registered constant.
  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: The space whose constant the rows read.
  - $(arg_dict[:ss_arg])
  - $(arg_dict[:wb_arg])

# Returns

  - `nothing`.

# Related

  - [`BigMRows`](@ref)
  - [`set_big_m_rows!`](@ref)
  - [`set_mip_ss_expr!`](@ref)
  - [`declare_mip_gate!`](@ref)
"""
function big_m_rows!(f::Function, model::JuMP.Model, sp::AbstractMIPSpace, ss::Number,
                     wb::WeightBounds)
    f(set_mip_ss_expr!(model, sp, ss, wb))
    return nothing
end
function big_m_rows!(f::Function, model::JuMP.Model, sp::AbstractMIPSpace, ss::Nothing,
                     wb::WeightBounds)
    if isa(get_k(model), Number)
        f(set_mip_ss_expr!(model, sp, ss, wb))
        return nothing
    end
    rows = if shared_has(model, :big_m_rows)
        shared_get(model, :big_m_rows)
    else
        shared_set!(model, :big_m_rows, BigMRows[])
    end
    push!(rows, BigMRows(sp, wb, f))
    return nothing
end
"""
    set_big_m_rows!(model::JuMP.Model, kc::ScaleCeiling)

Write the rows that [`big_m_rows!`](@ref) kept, after every other row of the model.

A head whose ``k`` is a variable calls it after its last row and before its objective. The function computes the ceiling ``\\bar{k}`` of ``k`` from the inputs `kc` with [`scale_ceiling`](@ref), which reads the rows of the model, and registers it under `:k_ceil`. It then calls the writer of each [`BigMRows`](@ref), in the order of the calls, with the constant of [`set_mip_ss_expr!`](@ref), which reads the ceiling. A model that kept no row computes nothing, so a model with no gate, or with a number ``k``, pays nothing.

# Arguments

  - $(arg_dict[:model])
  - `kc::ScaleCeiling`: The inputs of the ceiling.

# Returns

  - `nothing`.

# Related

  - [`big_m_rows!`](@ref)
  - [`BigMRows`](@ref)
  - [`scale_ceiling`](@ref)
  - [`model_scale_ceiling!`](@ref)
"""
function set_big_m_rows!(model::JuMP.Model, kc::ScaleCeiling)
    if !shared_has(model, :big_m_rows)
        return nothing
    end
    rows = shared_get(model, :big_m_rows)
    model_scale_ceiling!(model, kc)
    for r in rows
        r.f(set_mip_ss_expr!(model, r.sp, nothing, r.wb))
    end
    empty!(rows)
    return nothing
end
"""
    assert_no_waiting_big_m_rows(model::JuMP.Model) -> Nothing

Check that the model holds no big-M row that waits for the ceiling of ``k``.

A row that [`big_m_rows!`](@ref) keeps is not in the model until the head calls [`set_big_m_rows!`](@ref). A solve before then drops the gate of the row, and the binaries of the gate bind nothing. [`optimise_JuMP_model!`](@ref) calls the function before the solve, so a head that misses the call fails at once.

# Arguments

  - $(arg_dict[:model])

# Validation

  - The Model State entry `:big_m_rows` is absent or empty. Otherwise the function raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`big_m_rows!`](@ref)
  - [`set_big_m_rows!`](@ref)
"""
function assert_no_waiting_big_m_rows(model::JuMP.Model)::Nothing
    @argcheck(!shared_has(model, :big_m_rows) || isempty(shared_get(model, :big_m_rows)),
              ArgumentError("the model holds big-M rows that wait for the ceiling of `k`; the head must call `set_big_m_rows!` after its last row and before the solve"))
    return nothing
end
"""
    set_scale_ceiling_certificate!(model::JuMP.Model, k::Number, rmin)

Register the floor ``\\bar{k} R_{\\min}`` of the risk of each book that the ceiling ``\\bar{k}`` of ``k`` cuts, for [`scale_ceiling_certificate!`](@ref).

[`scale_ceiling`](@ref) calls it for a [`MaximumRatio`](@ref) in the return form when the ceiling is an estimate. Then the excess return of the relaxation does not bound ``k``. A book that the ceiling cuts has ``k > \\bar{k}``. For a risk of degree ``d \\geq 1`` and ``\\bar{k} \\geq 1``, its risk in the model is ``k^{d} R(\\boldsymbol{w}) \\geq \\bar{k} R_{\\min}``.

The return form minimises that risk. A solve whose risk is at or below the floor is then the optimum of the model with no ceiling. A floor that is not positive, that no solver gave, or a ceiling below one registers nothing.

# Arguments

  - $(arg_dict[:model])
  - `k`: The ceiling ``\\bar{k}``.
  - `rmin`: The least risk of [`relaxation_risk_floor`](@ref), or `nothing`.

# Returns

  - `nothing`.

# Related

  - [`scale_ceiling_certificate!`](@ref)
  - [`relaxation_risk_floor`](@ref)
"""
function set_scale_ceiling_certificate!(::JuMP.Model, ::Number, ::Nothing)
    return nothing
end
function set_scale_ceiling_certificate!(model::JuMP.Model, k::Number, rmin::Number)
    if rmin > zero(rmin) && k >= one(k)
        shared_set!(model, :k_cert, k * rmin)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the actions on a failed certificate of the ceiling of the scale ``k``.

A [`MaximumRatio`](@ref) in the return form whose linear rows hold a book with no positive excess return has no exact ceiling ``\\bar{k}`` of ``k``. Its ceiling is an estimate, and the big-M constant of each gate reads it. After the solve, [`scale_ceiling_certificate!`](@ref) checks the certificate ``\\mathrm{obj}^{*} \\leq \\bar{k} R_{\\min}``. When it holds, no book that the ceiling cuts is better. When it fails, a book that the ceiling cuts can be better, and the field `kceil` of [`JuMPOptimiser`](@ref) takes an action.

`nothing`, the default, keeps the solve, warns, and writes the entry `:scale_ceiling` into the `res` of the return code. The entry holds the factor by which to raise the ceiling. The other actions are a trade-off, so the user picks one:

  - [`RefuseScaleCeiling`](@ref): return an [`OptimisationFailure`](@ref), so the fallback of the optimiser runs.
  - [`RaiseScaleCeiling`](@ref): build and solve the model again with the ceiling times the factor, until the certificate holds or a count of solves runs out.

A model whose ceiling is exact, a solve with a stated `ss`, and a [`RiskBudgeting`](@ref) register no certificate, so no action runs.

# Interfaces

To add an action, subtype `ScaleCeilingAction` and implement the method below. The verb is `public` and not exported, so define the method on the qualified name, `PortfolioOptimisers.take_scale_ceiling_action!`.

## `take_scale_ceiling_action!`

  - `take_scale_ceiling_action!(act::MyAction, retcode::OptimisationSuccess) -> OptimisationReturnCode`: Deal with a solve whose certificate failed. The `res` of `retcode` holds the entry `:scale_ceiling` with the keys `:risk`, `:floor` and `:factor`. Return the return code of the solve.

# Related

  - [`RefuseScaleCeiling`](@ref)
  - [`RaiseScaleCeiling`](@ref)
  - [`scale_ceiling_certificate!`](@ref)
  - [`scale_ceiling`](@ref)
"""
abstract type ScaleCeilingAction <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Refuse a solve whose certificate of the ceiling of ``k`` fails, and return a failure.

The return code is an [`OptimisationFailure`](@ref) whose `res` holds the entry `:scale_ceiling` of [`scale_ceiling_certificate!`](@ref). A warning names the factor by which to raise the ceiling. The fallback of the optimiser then runs, as after any failed solve.

# Constructors

    RefuseScaleCeiling() -> RefuseScaleCeiling

# Related

  - [`ScaleCeilingAction`](@ref)
  - [`RaiseScaleCeiling`](@ref)
"""
struct RefuseScaleCeiling <: ScaleCeilingAction end
"""
$(DocStringExtensions.TYPEDEF)

Build and solve the model again with a larger ceiling of ``k``, until the certificate of the ceiling holds.

A failed certificate gives the factor ``\\mathrm{obj}^{*} / (\\bar{k} R_{\\min})``. The floor ``\\bar{k} R_{\\min}`` of a cut book grows with the ceiling. The ceiling times the factor then puts the floor at the value of the solve. A larger ceiling only adds books, so the value of the next solve is at or below the old one. The certificate then holds, up to the tolerance of the solver.

[`scale_ceiling_solve`](@ref) builds and solves the model again with the product of the factors, at most `maxiter` more times. When the certificate still fails, the solve keeps its book, warns, and holds the entry `:scale_ceiling`, as with `nothing`. The book meets every row of the model. The certificate is sufficient and not necessary, so a failed certificate does not prove that a better book exists.

Each solve again pays the build of the model, its relaxations and its solve.

# Fields

  - `maxiter::Integer`: The largest number of solves after the first.

# Constructors

    RaiseScaleCeiling(; maxiter::Integer = 3) -> RaiseScaleCeiling

Keywords correspond to the struct's fields.

## Validation

  - `maxiter` is positive.

# Related

  - [`ScaleCeilingAction`](@ref)
  - [`RefuseScaleCeiling`](@ref)
  - [`scale_ceiling_solve`](@ref)
"""
@concrete struct RaiseScaleCeiling <: ScaleCeilingAction
    maxiter
    function RaiseScaleCeiling(maxiter::Integer)
        assert_nonempty_gt0_finite_val(maxiter, :maxiter)
        return new{typeof(maxiter)}(maxiter)
    end
end
function RaiseScaleCeiling(; maxiter::Integer = 3)
    return RaiseScaleCeiling(maxiter)
end
"""
    scale_ceiling_certificate!(model::JuMP.Model, act, retcode::OptimisationSuccess)

Check a solved model against the floor of [`set_scale_ceiling_certificate!`](@ref), and take the action `act` when the ceiling of ``k`` can cut a better book.

[`optimise_JuMP_model!`](@ref) calls it after a successful solve. A model with no floor passes at once. The return form minimises the risk plus the penalties, `obj_expr`, and a penalty is not negative. When the value of the solve is above the floor, a book that the ceiling cuts can have a lower value.

The function then adds the entry `:scale_ceiling` to the `res` of the return code. The entry holds the value of the solve and the floor. It also holds the factor by which to raise the ceiling to pass the check. Then it calls [`take_scale_ceiling_action!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `act`: The action, the field `kceil` of [`JuMPOptimiser`](@ref).
  - `retcode`: The return code of the solve.

# Returns

  - `retcode::OptimisationReturnCode`: The return code of the solve after the action.

# Related

  - [`ScaleCeilingAction`](@ref)
  - [`set_scale_ceiling_certificate!`](@ref)
  - [`get_mip_ss`](@ref)
"""
function scale_ceiling_certificate!(model::JuMP.Model, act, retcode::OptimisationSuccess)
    if !shared_has(model, :k_cert)
        return retcode
    end
    floor = shared_get(model, :k_cert)
    # The return form minimises the risk and the penalties, which are not negative.
    risk = JuMP.value(model[:obj_expr])
    if risk <= (1 + 1e-6) * floor
        return retcode
    end
    # `Any` is the last resort (#1979): the entry holds three values.
    retcode.res[:scale_ceiling] = Dict{Symbol, Any}(:risk => risk, :floor => floor,
                                                    :factor => risk / floor)
    return take_scale_ceiling_action!(act, retcode)
end
"""
    take_scale_ceiling_action!(act::Nothing, retcode::OptimisationSuccess)
    take_scale_ceiling_action!(act::RefuseScaleCeiling, retcode::OptimisationSuccess)
    take_scale_ceiling_action!(act::RaiseScaleCeiling, retcode::OptimisationSuccess)

Take the action `act` on a solve whose certificate of the ceiling of ``k`` failed.

[`scale_ceiling_certificate!`](@ref) calls it after it writes the entry `:scale_ceiling` into the `res` of `retcode`. `nothing` warns and keeps the solve. [`RefuseScaleCeiling`](@ref) warns and returns an [`OptimisationFailure`](@ref). [`RaiseScaleCeiling`](@ref) keeps the solve and does not warn, because [`scale_ceiling_solve`](@ref) solves again and warns only when the count runs out.

# Arguments

  - `act`: The action.
  - `retcode`: The return code of the solve, with the entry `:scale_ceiling`.

# Returns

  - `retcode::OptimisationReturnCode`: The return code of the solve after the action.

# Related

  - [`ScaleCeilingAction`](@ref)
  - [`scale_ceiling_certificate!`](@ref)
"""
function take_scale_ceiling_action!(::Nothing, retcode::OptimisationSuccess)
    warn_scale_ceiling(retcode.res[:scale_ceiling], "")
    return retcode
end
function take_scale_ceiling_action!(::RefuseScaleCeiling, retcode::OptimisationSuccess)
    warn_scale_ceiling(retcode.res[:scale_ceiling],
                       " The action RefuseScaleCeiling makes the solve a failure.")
    return OptimisationFailure(; res = retcode.res)
end
function take_scale_ceiling_action!(::RaiseScaleCeiling, retcode::OptimisationSuccess)
    return retcode
end
"""
    warn_scale_ceiling(entry::AbstractDict, tail::AbstractString) -> Nothing

Warn that the ceiling of ``k`` can cut a better book, with the values of the entry `:scale_ceiling` of [`scale_ceiling_certificate!`](@ref).

# Arguments

  - `entry`: The entry, with the keys `:risk`, `:floor` and `:factor`.
  - `tail`: The text that the action adds to the warning.

# Returns

  - `nothing`.

# Related

  - [`take_scale_ceiling_action!`](@ref)
  - [`scale_ceiling_solve`](@ref)
"""
function warn_scale_ceiling(entry::AbstractDict, tail::AbstractString)::Nothing
    @warn("The ceiling of the scale `k` can cut a better book. The risk of the solve, $(entry[:risk]), is above the least risk of a book that the ceiling cuts, $(entry[:floor]). State a big-M constant `ss` at least $(entry[:factor]) times the default. Or set the field `kceil` of the `JuMPOptimiser` to `RaiseScaleCeiling()`.$(tail)\nCheck `result.retcode.res[:scale_ceiling]` on the returned result.",
          maxlog = log_limit(:warn), _id = @log_id(:scale_ceiling))
    return nothing
end
"""
    scale_ceiling_solve(f, act, fac::Number)
    scale_ceiling_solve(f, act::RaiseScaleCeiling, fac::Number)

Build and solve a model with `f`. Build and solve it again with a larger ceiling of ``k`` when the action `act` asks for it.

`f` takes the factor of the ceiling, [`ScaleCeiling`](@ref), and builds and solves the model. It returns a tuple whose second entry is the return code, or the return codes of a frontier. Every action but [`RaiseScaleCeiling`](@ref) calls `f(fac)` once. The factor keeps the type of `fac` on each path, so the build compiles for one type of factor.

# Algorithm

`RaiseScaleCeiling` runs these steps.

 1. Call `f(fac)`.
 2. While [`scale_ceiling_entry`](@ref) finds a failed certificate, and fewer than `maxiter` solves followed the first, do these steps:
     1. Multiply the factor of the ceiling by the factor of the entry, converted to the type of `fac`.
     2. Call `f` again.
 3. When the certificate still fails, warn.

# Arguments

  - `f`: Builds and solves the model at a factor of the ceiling.
  - `act`: The action, the field `kceil` of [`JuMPOptimiser`](@ref).
  - `fac::Number`: The factor of the first solve, `one` of the element type of the returns of the prior, so its type comes from the data.

# Returns

  - The value of the last call of `f`.

# Related

  - [`RaiseScaleCeiling`](@ref)
  - [`scale_ceiling_entry`](@ref)
  - [`scale_ceiling`](@ref)
"""
function scale_ceiling_solve(f, ::Any, fac::Number)
    return f(fac)
end
function scale_ceiling_solve(f, act::RaiseScaleCeiling, fac::Number)
    out = f(fac)
    for _ in 1:(act.maxiter)
        entry = scale_ceiling_entry(out[2])
        if isnothing(entry)
            return out
        end
        fac *= oftype(fac, entry[:factor])
        out = f(fac)
    end
    entry = scale_ceiling_entry(out[2])
    if !isnothing(entry)
        warn_scale_ceiling(entry,
                           " The action RaiseScaleCeiling solved $(act.maxiter) more times, and the certificate still fails.")
    end
    return out
end
"""
    scale_ceiling_entry(retcode::OptimisationSuccess)
    scale_ceiling_entry(retcode::OptimisationFailure)
    scale_ceiling_entry(retcode::VecOptRetCode)

Return the entry `:scale_ceiling` of a solve whose certificate of the ceiling of ``k`` failed, or `nothing` when no certificate failed.

A frontier gives one return code for each point, and the function returns the entry whose factor is the largest. A failed solve holds no book, so it gives `nothing`.

# Arguments

  - `retcode`: The return code of the solve, or the return codes of a frontier.

# Returns

  - `entry::Option{<:AbstractDict}`: The entry, or `nothing`.

# Related

  - [`scale_ceiling_solve`](@ref)
  - [`scale_ceiling_certificate!`](@ref)
"""
function scale_ceiling_entry(retcode::OptimisationSuccess)
    return get(retcode.res, :scale_ceiling, nothing)
end
function scale_ceiling_entry(::OptimisationFailure)
    return nothing
end
function scale_ceiling_entry(retcode::VecOptRetCode)
    entries = filter(!isnothing, map(scale_ceiling_entry, retcode))
    return isempty(entries) ? nothing : argmax(e -> e[:factor], entries)
end

export RefuseScaleCeiling, RaiseScaleCeiling
public ScaleCeilingAction, take_scale_ceiling_action!
