"""
    get_mip_ss(ss::Number, args...)
    get_mip_ss(ss::Nothing, wb::WeightBounds, model::JuMP.Model,
               sp::AbstractMIPSpace = AssetMIPSpace())
    get_mip_ss(ss::BoundBigM, wb::WeightBounds, model::JuMP.Model,
               sp::AbstractMIPSpace = AssetMIPSpace())

Return the big-M constant of the MIP constraints in the space `sp`.

A stated `ss` is returned as it is. A [`BoundBigM`](@ref) takes the bound that the model holds on each term that the constant releases, and `nothing` reads `BoundBigM()`. The bound takes no factor of its own. The ceiling ``\\bar{k}`` of a variable ``k`` is the one that [`set_big_m_rows!`](@ref) registers after the last row of the model, so the rows that read it wait for it, [`big_m_rows!`](@ref). A model with a stated constant or with no gate does not compute it.

Every block of a model bounds the same weights, so the model holds the bounds of each block on each weight. The bounds of a weight are then the largest lower bound and the smallest upper bound over the blocks. The default constant of each block, the head included, reads them.

A model of more than one block registers the bounds of its blocks under `:block_wb` ([`assemble_jump_model!`](@ref)). The bounds `wb` of the call join them. A model of one block reads `wb` alone. A stated `ss` of a block holds for that block.

A row on the weights of the space, such as a threshold or the pin of the decomposition, is slack when its bit is off only if the constant is at or above the size of the gated term. That term is the expression of [`mip_wx!`](@ref), ``k \\boldsymbol{x}``, where ``\\boldsymbol{x}`` is the weights of the asset space or the sums of the groups of a sub-group space. A row that makes a gate ``k z`` from a binary ``z`` needs a constant at or above ``k``. When every weight bound is finite, the bounds hold ``\\lvert x_i \\rvert \\leq B``, so ``B`` is the constant when ``k`` is a number, and the constant is exact. When ``k`` is a variable, ``k \\leq \\bar{k}`` gives ``\\lvert k x_i \\rvert \\leq \\bar{k} B``, and the constant is ``\\bar{k} \\max(1, B)``, which also holds the gate. A sub-group space gates the sum of a group, so its ``B`` is the bound of the largest group sum, which can be larger than the bound of one asset. The bound holds because a selection matrix has no negative entry.

A constant far above the gated terms is not a safe margin. It loosens the relaxation, and a solver can then fail on a book that meets every constraint. A `MixedIntegerRiskBudgeting` with bounds of `±10`, no budget and a cardinality failed as `INFEASIBLE` with Pajarito at the old constant `1000 b = 10^4`, and it solved at every constant from `2` to `1000`.

An infinite bound holds nothing, so the constant then falls back to ``a b``. Here ``b`` is the largest finite magnitude, and ``a`` is the field `fac` of the [`BoundBigM`](@ref), ``1000`` at the default. The constant is also at least ``\\bar{k} \\max(1, b)`` when ``k`` is a variable.

``\\bar{k}`` holds every book when the rows bound ``k`` ([`scale_ceiling`](@ref)). The return form needs a positive least excess return of the relaxation, and the risk form a positive least risk. Otherwise it is an estimate, and the solve of a ratio in the return form checks its certificate, [`scale_ceiling_certificate!`](@ref). The gate rows keep ``k`` at or below the constant, so state a larger `ss` when ``k`` of the solution is near it, or when a book that meets every constraint fails.

# Mathematical definition

```math
\\begin{align}
M &= \\begin{cases}
B & \\text{if every bound is finite and } k \\text{ is a number}\\,, \\\\
\\bar{k} \\max\\left(1,\\, B\\right) & \\text{if every bound is finite and } k \\text{ is a variable}\\,, \\\\
a\\, b & \\text{if a bound is infinite and } k \\text{ is a number}\\,, \\\\
\\max\\left(a\\, b,\\, \\bar{k} \\max\\left(1,\\, b\\right)\\right) & \\text{otherwise}\\,,
\\end{cases} \\\\
B &= \\max_{i} \\left(\\mathbf{S} \\boldsymbol{m}\\right)_{i}\\,, \\quad m_{j} = \\max\\left(\\lvert \\ell_{j} \\rvert,\\, \\lvert u_{j} \\rvert\\right)\\,.
\\end{align}
```

Where:

  - ``M``: Big-M constant.
  - ``B``: The bound on the size of each gated term of `sp`, and ``1`` when it is zero.
  - ``\\mathbf{S}``: The map of `sp` from the bounds of the assets to the bounds of its terms, [`mip_bounds`](@ref). It is the identity for the asset space, and the selection matrix `smtx` for a [`SubsetMIPSpace`](@ref).
  - ``\\ell_{j}``, ``u_{j}``: The lower and upper bounds that the model holds on asset ``j``. These are the largest lower bound and the smallest upper bound of `wb` and of each block.
  - ``a``: The field `fac` of the [`BoundBigM`](@ref).
  - ``b``: The largest magnitude of a finite bound of these, and ``1`` when no bound is finite or every finite bound is zero.
  - $(math_dict[:k_budget])
  - $(math_dict[:k_ceil])

# Arguments

  - $(arg_dict[:ss_arg])
  - $(arg_dict[:wb_arg]) The optimiser expands an absent bound to a vector before the MIP builders run, so both sides are vectors.
  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: The space of the gated terms, which [`mip_ss_space`](@ref) gives. Every space except a [`SubsetMIPSpace`](@ref) gates the weights or reads the gate rows alone, so it is an asset space.

# Returns

  - `ss::Number`: The big-M constant.

# Related

  - [`mip_constraints`](@ref)
  - [`set_mip_ss_expr!`](@ref)
  - [`mip_ss_of_bounds`](@ref)
  - [`model_scale_ceiling!`](@ref)
  - [`maximum_ratio_scale_ceiling`](@ref)
  - [`scale_ceiling`](@ref)
  - [`WeightBounds`](@ref)
"""
function get_mip_ss(ss::Number, args...)
    return ss
end
function get_mip_ss(::Nothing, wb::WeightBounds, model::JuMP.Model,
                    sp::AbstractMIPSpace = AssetMIPSpace())
    return get_mip_ss(BoundBigM(), wb, model, sp)
end
function get_mip_ss(ss::BoundBigM, wb::WeightBounds, model::JuMP.Model,
                    sp::AbstractMIPSpace = AssetMIPSpace())
    # Every block of a model of more than one block bounds the same weights, so the model
    # holds the intersection of their bounds (#2878). A model of one block reads the bounds
    # of the call alone, and pays for no intersection.
    if shared_has(model, :block_wb)
        wbs = shared_get(model, :block_wb)
        lb = mapreduce(x -> x.lb, (a, b) -> max.(a, b), wbs; init = wb.lb)
        ub = mapreduce(x -> x.ub, (a, b) -> min.(a, b), wbs; init = wb.ub)
        return mip_ss_of_bounds(lb, ub, model, sp, ss.fac)
    end
    return mip_ss_of_bounds(wb.lb, wb.ub, model, sp, ss.fac)
end
"""
    mip_ss_of_bounds(lb::VecNum, ub::VecNum, model::JuMP.Model, sp::AbstractMIPSpace, fac::Number) -> Number

Return the default big-M constant of the space `sp` from the bounds `lb` and `ub` that the model holds on the weights.

[`get_mip_ss`](@ref) gives the bounds and states the constant. It is the bound `B` of each gated term of `sp` for a number ``k``, and ``\\bar{k} \\max(1, B)`` for a variable ``k``. An infinite bound falls back to `fac * b`.

# Arguments

  - `lb`: The lower bound of each weight.
  - `ub`: The upper bound of each weight.
  - $(arg_dict[:model])
  - `sp`: The space of the gated terms.
  - `fac`: The factor of the largest finite magnitude of a bound when a bound is infinite, the field `fac` of the [`BoundBigM`](@ref).

# Returns

  - `ss::Number`: The big-M constant.

# Related

  - [`get_mip_ss`](@ref)
  - [`mip_bounds`](@ref)
"""
function mip_ss_of_bounds(lb::VecNum, ub::VecNum, model::JuMP.Model, sp::AbstractMIPSpace,
                          fac::Number)
    finite = all(isfinite, lb) && all(isfinite, ub)
    # With every bound finite, the bound of each gated term of `sp`, exact for a number `k`.
    # An infinite bound holds nothing, so the largest finite magnitude stands in for it.
    m = if finite
        mip_bounds(sp, max.(abs.(lb), abs.(ub)))
    else
        abs.(filter(isfinite, vcat(lb, ub)))
    end
    B = maximum(m; init = zero(eltype(m)))
    B = ifelse(iszero(B), one(B), B)
    M = if isa(get_k(model), Number)
        B
    else
        model_scale_ceiling!(model, nothing) * max(one(B), B)
    end
    return finite ? M : max(fac * B, M)
end
"""
    set_mip_ss_expr!(model::JuMP.Model, sp::AbstractMIPSpace, ss::Option{<:Num_BoundBigM}, wb::WeightBounds)

Register the big-M constant of the space `sp` as a model expression and return it.

The constant belongs to the space that [`mip_ss_space`](@ref) gives, under its key `mip_key(mip_ss_space(sp), :big_m)`. The first caller of a key registers the constant with [`get_mip_ss`](@ref), and every later caller of that key reads the registered expression. Each call of the asset space has its own key under its `prefix`, and a later block or a custom gate keeps its stated `ss`. The default constant of each block reads the bounds of every block, [`get_mip_ss`](@ref). The head keeps the bare key `:big_m`, which the bits of the weights read too ([`mip_bit_space`](@ref)).

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: The space of the rows that read the constant.
  - $(arg_dict[:ss_arg])
  - $(arg_dict[:wb_arg])

# Returns

  - `ss`: The registered expression of the big-M constant.

# Related

  - [`get_mip_ss`](@ref)
  - [`mip_ss_space`](@ref)
  - [`short_mip_threshold_constraints`](@ref)
  - [`mip_constraints`](@ref)
"""
function set_mip_ss_expr!(model::JuMP.Model, sp::AbstractMIPSpace,
                          ss::Option{<:Num_BoundBigM}, wb::WeightBounds)
    ssp = mip_ss_space(sp)
    # `mip_key` composes the whole key, so the interface registers it under the empty prefix.
    return state_build!(model, Symbol(""), mip_key(ssp, :big_m)) do
        return JuMP.@expression(model, get_mip_ss(ss, wb, model, ssp))
    end
end
"""
$(DocStringExtensions.TYPEDEF)

The rows of one call that read the big-M constant of a space, kept until the last row of a model with a variable ``k``.

[`big_m_rows!`](@ref) keeps them under the Model State entry `:big_m_rows`, and [`set_big_m_rows!`](@ref) writes them, in the order of the calls, after every other row of the model.

# Fields

  - `sp::AbstractMIPSpace`: The space whose big-M constant the rows read.
  - `wb::WeightBounds`: The weight bounds that size the constant, as [`get_mip_ss`](@ref) reads them.
  - $(arg_dict[:ss_arg])
  - `f::Function`: Writes the rows. It takes the registered constant, the value of [`set_mip_ss_expr!`](@ref).

# Related

  - [`big_m_rows!`](@ref)
  - [`set_big_m_rows!`](@ref)
"""
struct BigMRows
    sp::AbstractMIPSpace
    wb::WeightBounds
    big_m::Option{<:Num_BoundBigM}
    f::Function
end
"""
    big_m_rows!(f::Function, model::JuMP.Model, sp::AbstractMIPSpace, ss::Option{<:Num_BoundBigM}, wb::WeightBounds)

Write the rows of `f` that read the big-M constant of the space `sp`, now or after every other row of the model.

`f` takes the constant that [`set_mip_ss_expr!`](@ref) registers and writes the rows that read it. When ``k`` is a number, the bounds of the weights or the stated `ss` give the constant, and the function calls `f` at once. When ``k`` is a variable, the function keeps `f` and `ss` in a [`BigMRows`](@ref) under `:big_m_rows`. The head writes the rows with [`set_big_m_rows!`](@ref) after its last row.

The default constant reads the ceiling ``\\bar{k}`` of ``k``, and that ceiling reads every row of the model ([`scale_ceiling`](@ref)). A row with a stated `ss` waits too, so the rows of one key register its constant in the order of the calls ([`mip_ss_space`](@ref)). A model with no gate keeps nothing and pays nothing.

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
function big_m_rows!(f::Function, model::JuMP.Model, sp::AbstractMIPSpace,
                     ss::Option{<:Num_BoundBigM}, wb::WeightBounds)
    if isa(get_k(model), Number)
        f(set_mip_ss_expr!(model, sp, ss, wb))
        return nothing
    end
    rows = if shared_has(model, :big_m_rows)
        shared_get(model, :big_m_rows)
    else
        shared_set!(model, :big_m_rows, BigMRows[])
    end
    push!(rows, BigMRows(sp, wb, ss, f))
    return nothing
end
"""
    mip_ss_space(sp::AbstractMIPSpace)
    mip_ss_space(sp::FactorMIPSpace)
    mip_ss_space(sp::ConcentrationMIPSpace)

Return the space whose big-M constant the rows of the space `sp` read.

[`set_mip_ss_expr!`](@ref) registers the constant under `mip_key(mip_ss_space(sp), :big_m)`, and [`get_mip_ss`](@ref) sizes it from the bounds of that space. The asset space and a [`SubsetMIPSpace`](@ref) own their constant, so the general method returns `sp`. The key of the asset space takes its `prefix`, so each block and each custom gate keeps its own constant. A sub-group keeps the constant of the bound of its largest group sum.

The rows of a [`FactorMIPSpace`](@ref) and of a [`ConcentrationMIPSpace`](@ref) read the constant in their gates alone, and they read the constant of the asset space of their call. For the factor space, that is the head. For the concentration space, it is the `prefix` of the rule.

# Arguments

  - `sp`: The space of the rows that read the constant.

# Returns

  - `ssp::AbstractMIPSpace`: The space that owns the constant.

# Related

  - [`set_mip_ss_expr!`](@ref)
  - [`reads_scale_ceiling`](@ref)
  - [`mip_key`](@ref)
"""
function mip_ss_space(sp::AbstractMIPSpace)
    return sp
end
function mip_ss_space(::FactorMIPSpace)
    return AssetMIPSpace()
end
function mip_ss_space(sp::ConcentrationMIPSpace)
    return AssetMIPSpace(sp.prefix)
end
"""
    reads_scale_ceiling(model::JuMP.Model, rows::AbstractVector{BigMRows}) -> Bool

Return `true` when a row of `rows` registers the default big-M constant, which reads the ceiling of ``k``.

[`set_big_m_rows!`](@ref) writes the rows in order, and the first row of a key registers the constant of that key ([`set_mip_ss_expr!`](@ref)). A row whose `big_m` is not a number, `nothing` or a [`BoundBigM`](@ref), reads the ceiling when no constant of its key exists. The model holds none, and no earlier row of `rows` registers one. A model whose rows all state `big_m`, or whose default rows read a constant that a stated row registers, then computes no ceiling.

# Arguments

  - $(arg_dict[:model])
  - `rows`: The rows that wait, in the order of the calls.

# Returns

  - `flag::Bool`: Whether a row reads the ceiling.

# Related

  - [`set_big_m_rows!`](@ref)
  - [`mip_ss_space`](@ref)
"""
function reads_scale_ceiling(model::JuMP.Model, rows::AbstractVector{BigMRows})::Bool
    keys = Set{Symbol}()
    for r in rows
        key = mip_key(mip_ss_space(r.sp), :big_m)
        if !isa(r.big_m, Number) && !state_has(model, Symbol(""), key) && !in(key, keys)
            return true
        end
        push!(keys, key)
    end
    return false
end
"""
    set_big_m_rows!(model::JuMP.Model, kc::ScaleCeiling)

Write the rows that [`big_m_rows!`](@ref) kept, after every other row of the model.

A head whose ``k`` is a variable calls it after its last row and before its objective. A row can register the default constant ([`reads_scale_ceiling`](@ref)). The function then first computes the ceiling ``\\bar{k}`` of ``k`` from `kc` with [`scale_ceiling`](@ref), and registers it under `:k_ceil`. It then calls the writer of each [`BigMRows`](@ref), in the order of the calls, with the constant of [`set_mip_ss_expr!`](@ref) for the `big_m` of the row. A model with no gate, or with a number ``k``, keeps no row and pays nothing. A stated `big_m` computes no ceiling.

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
    if reads_scale_ceiling(model, rows)
        model_scale_ceiling!(model, kc)
    end
    for r in rows
        r.f(set_mip_ss_expr!(model, r.sp, r.big_m, r.wb))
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
    set_scale_ceiling_certificate!(model::JuMP.Model, k::Number, fmin::Option{<:Number},
                                   penalty::Bool, rtol::Number)

Register the floor ``\\bar{k} F_{\\min}`` of the objective of each book that the ceiling ``\\bar{k}`` of ``k`` cuts, for [`scale_ceiling_certificate!`](@ref).

[`scale_ceiling`](@ref) calls it for a [`MaximumRatio`](@ref) in the return form when the ceiling is an estimate. Then the excess return of the relaxation does not bound ``k``. A book that the ceiling cuts has ``k > \\bar{k}``. For ``\\bar{k} \\geq 1``, its objective in the model, the risk plus the Objective Penalty, is at least ``\\bar{k} F_{\\min}``, [`relaxation_objective_floor`](@ref).

The return form minimises that objective. A solve whose objective is at or below the floor is then the optimum of the model with no ceiling. The solver meets its rows to its tolerance. The check thus takes the margin `rtol` of the floor, the margin that the ceiling takes. It registers the pair of the floor and `rtol`.

A floor that is not positive, that no solver gave, or a ceiling below one bounds no cut book. The function then registers the reason in place of the floor, and the solve reports that its ceiling is unchecked.

# Arguments

  - $(arg_dict[:model])
  - `k`: The ceiling ``\\bar{k}``.
  - `fmin`: The least value of [`relaxation_objective_floor`](@ref), or `nothing` when no solver gave one.
  - `penalty`: `true` when `fmin` is the least risk plus the Objective Penalty, `false` when it is the least risk. The reason names that quantity.
  - `rtol`: The relative margin of the check, the [`scale_ceiling_rtol`](@ref) of the [`MaximumRatio`](@ref).

# Returns

  - `nothing`.

# Related

  - [`scale_ceiling_certificate!`](@ref)
  - [`relaxation_objective_floor`](@ref)
  - [`scale_ceiling_rtol`](@ref)
"""
function set_scale_ceiling_certificate!(model::JuMP.Model, ::Number, ::Nothing, ::Bool,
                                        ::Number)
    shared_set!(model, :k_cert,
                "no solver solved the relaxation that gives the floor of the objective")
    return nothing
end
function set_scale_ceiling_certificate!(model::JuMP.Model, k::Number, fmin::Number,
                                        penalty::Bool, rtol::Number)
    cert = if fmin <= zero(fmin)
        what = penalty ? "the least risk plus the Objective Penalty" : "the least risk"
        "$(what) of the relaxation of the rows, $(fmin), is not positive"
    elseif k < one(k)
        "the ceiling of the scale `k`, $(k), is below one"
    else
        (k * fmin, rtol)
    end
    shared_set!(model, :k_cert, cert)
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the actions on a failed certificate of the ceiling of the scale ``k``.

A [`MaximumRatio`](@ref) in the return form whose linear rows hold a book with no positive excess return has no exact ceiling ``\\bar{k}`` of ``k``. Its ceiling is an estimate, and the big-M constant of each gate reads it. After the solve, [`scale_ceiling_certificate!`](@ref) checks the certificate ``\\mathrm{obj}^{*} \\leq \\bar{k} F_{\\min}``. When it holds, no book that the ceiling cuts is better. When it fails, a book that the ceiling cuts can be better, and the field `kceil` of [`JuMPOptimiser`](@ref) takes an action.

`nothing`, the default, keeps the solve, warns, and writes the entry `:scale_ceiling` into the `res` of the return code. The entry holds the factor by which to raise the ceiling. The other actions are a trade-off, so the user picks one:

  - [`RefuseScaleCeiling`](@ref): return an [`OptimisationFailure`](@ref), so the fallback of the optimiser runs.
  - [`RaiseScaleCeiling`](@ref): build and solve the model again with the ceiling times the factor, until the certificate holds or a count of solves runs out.

A model whose ceiling is exact, a solve with a stated `big_m`, and a [`RiskBudgeting`](@ref) register no certificate, so no action runs. A ceiling that is an estimate with no floor is unchecked ([`check_scale_ceiling!`](@ref)). The solve then warns once, writes the reason into the entry `:scale_ceiling`, and takes no action.

# Interfaces

To add an action, subtype `AbstractScaleCeilingAction` and implement the method below. The verb is `public` and not exported, so define the method on the qualified name, `PortfolioOptimisers.take_scale_ceiling_action!`.

## `take_scale_ceiling_action!`

  - `take_scale_ceiling_action!(act::MyAction, retcode::OptimisationSuccess) -> AbstractOptimisationReturnCode`: Deal with a solve whose certificate failed. The `res` of `retcode` holds the entry `:scale_ceiling`, a `NamedTuple` with the keys `:objective`, `:floor`, `:factor` and `:solver`. The last is the solver of the model that the certificate read. Return the return code of the solve.

# Related

  - [`RefuseScaleCeiling`](@ref)
  - [`RaiseScaleCeiling`](@ref)
  - [`scale_ceiling_certificate!`](@ref)
  - [`scale_ceiling`](@ref)
"""
abstract type AbstractScaleCeilingAction <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Refuse a solve whose certificate of the ceiling of ``k`` fails, and return a failure.

The return code is an [`OptimisationFailure`](@ref) whose `res` holds the entry `:scale_ceiling` of [`scale_ceiling_certificate!`](@ref). A warning names the factor by which to raise the ceiling. The fallback of the optimiser then runs, as after any failed solve.

# Constructors

    RefuseScaleCeiling() -> RefuseScaleCeiling

# Related

  - [`AbstractScaleCeilingAction`](@ref)
  - [`RaiseScaleCeiling`](@ref)
"""
struct RefuseScaleCeiling <: AbstractScaleCeilingAction end
"""
$(DocStringExtensions.TYPEDEF)

Build and solve the model again with a larger ceiling of ``k``, until the certificate of the ceiling holds.

A failed certificate gives the factor ``\\mathrm{obj}^{*} / (\\bar{k} F_{\\min})``. The floor ``\\bar{k} F_{\\min}`` of a cut book grows with the ceiling. The ceiling times the factor then puts the floor at the value of the solve. A larger ceiling only adds books, so the value of the next solve is at or below the old one. The certificate then holds, up to the tolerance of the solver.

[`scale_ceiling_solve`](@ref) builds and solves the model again with the product of the factors, at most `max_iters` more times. When the certificate still fails, the solve keeps its book, warns, and holds the entry `:scale_ceiling`, as with `nothing`. The book meets every row of the model.

A larger ceiling loosens the big-M rows, and a mixed-integer solver can fail on them. A new solve that fails, or that fails at more points of a frontier, ends the loop. The action then keeps the last book before it, with its entry, and warns. The certificate is sufficient and not necessary, so a failed certificate does not prove that a better book exists.

Each solve again pays the build of the model, its relaxations and its solve.

# Fields

  - `max_iters::Integer`: The largest number of solves after the first.

# Constructors

    RaiseScaleCeiling(; max_iters::Integer = 3) -> RaiseScaleCeiling

Keywords correspond to the struct's fields.

## Validation

  - `max_iters` is positive.

# Related

  - [`AbstractScaleCeilingAction`](@ref)
  - [`RefuseScaleCeiling`](@ref)
  - [`scale_ceiling_solve`](@ref)
"""
@concrete struct RaiseScaleCeiling <: AbstractScaleCeilingAction
    max_iters
    function RaiseScaleCeiling(max_iters::Integer)
        assert_nonempty_gt0_finite_val(max_iters, :max_iters)
        return new{typeof(max_iters)}(max_iters)
    end
end
function RaiseScaleCeiling(; max_iters::Integer = 3)
    return RaiseScaleCeiling(max_iters)
end
"""
    scale_ceiling_certificate!(model::JuMP.Model, solved::JuMP.Model, act, retcode::OptimisationSuccess, solver)
    scale_ceiling_certificate!(model::JuMP.Model, solved::JuMP.Model, act, retcode::OptimisationFailure, solver)

Check a solved model against the floor of [`set_scale_ceiling_certificate!`](@ref), and take the action `act` when the ceiling of ``k`` can cut a better book.

[`check_solved_model!`](@ref) calls it after the action on a Gate Leak, and `solved` is the model whose weights the result reads. The floor comes from `model`, because a copy holds no number of Model State. A model with no floor passes at once, and so does a failed solve. The return form minimises the risk plus the Objective Penalty, `obj_expr`, and the floor bounds that sum on each book that the ceiling cuts ([`relaxation_objective_floor`](@ref)). When the value of the solve is above the floor, a book that the ceiling cuts can have a lower value.

The function then adds the entry `:scale_ceiling` to the `res` of the return code. The entry holds the value of the solve and the floor. It also holds the factor by which to raise the ceiling to pass the check. It names the solver of `solved`. Then it calls [`take_scale_ceiling_action!`](@ref). A model that registered a reason in place of the floor warns once and writes the reason into the entry, [`check_scale_ceiling!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `solved`: The model whose weights the result reads.
  - `act`: The action, the field `kceil` of [`JuMPOptimiser`](@ref).
  - `retcode`: The return code of the solve.
  - `solver`: The `name` of the solver of `solved`. It is the solver of the polish or of the re-solve of the gate action, else the solver of the first solve.

# Returns

  - `retcode::AbstractOptimisationReturnCode`: The return code of the solve after the action.

# Related

  - [`AbstractScaleCeilingAction`](@ref)
  - [`set_scale_ceiling_certificate!`](@ref)
  - [`check_solved_model!`](@ref)
  - [`get_mip_ss`](@ref)
"""
function scale_ceiling_certificate!(model::JuMP.Model, solved::JuMP.Model, act,
                                    retcode::OptimisationSuccess, solver)
    if !shared_has(model, :k_cert)
        return retcode
    end
    return check_scale_ceiling!(shared_get(model, :k_cert), solved, act, retcode, solver)
end
function scale_ceiling_certificate!(::JuMP.Model, ::JuMP.Model, ::Any,
                                    retcode::OptimisationFailure, ::Any)
    return retcode
end
"""
    check_scale_ceiling!(cert::Tuple{Number, Number}, solved::JuMP.Model, act, retcode::OptimisationSuccess, solver)
    check_scale_ceiling!(reason::AbstractString, solved::JuMP.Model, act, retcode::OptimisationSuccess, solver)

Check the value of the solve against the floor of the certificate of the ceiling of ``k``, or report that no floor registered.

[`scale_ceiling_certificate!`](@ref) calls it with the Model State entry `:k_cert` that [`set_scale_ceiling_certificate!`](@ref) registered. A floor is the pair of the floor and its relative margin `rtol`. A value of the solve above `1 + rtol` times the floor takes the action `act`. It writes the entry `:scale_ceiling`, with the keys `:objective`, `:floor`, `:factor` and `:solver`.

A reason is a text that states why no floor bounds a book that the ceiling cuts. The ceiling is then unchecked, so the function warns once and writes the entry `:scale_ceiling`. Its keys are `:floor`, which is `nothing`, `:reason` and `:solver`. No action runs, because no factor raises the ceiling to a floor that does not exist.

# Arguments

  - `cert`, `reason`: The entry `:k_cert`, the pair of the floor and its margin, or the reason.
  - `solved`: The model whose weights the result reads.
  - `act`: The action, the field `kceil` of [`JuMPOptimiser`](@ref).
  - `retcode`: The return code of the solve.
  - $(arg_dict[:solver_name])

# Returns

  - `retcode::AbstractOptimisationReturnCode`: The return code of the solve after the action.

# Related

  - [`scale_ceiling_certificate!`](@ref)
  - [`set_scale_ceiling_certificate!`](@ref)
"""
function check_scale_ceiling!(cert::Tuple{Number, Number}, solved::JuMP.Model, act,
                              retcode::OptimisationSuccess, solver)
    # The return form minimises the risk plus the Objective Penalty, which the floor bounds.
    floor, rtol = cert
    val = JuMP.value(solved[:obj_expr])
    if val <= (1 + rtol) * floor
        return retcode
    end
    retcode.res[:scale_ceiling] = (; objective = val, floor = floor, factor = val / floor,
                                   solver = solver)
    return take_scale_ceiling_action!(act, retcode)
end
function check_scale_ceiling!(reason::AbstractString, ::JuMP.Model, ::Any,
                              retcode::OptimisationSuccess, solver)
    retcode.res[:scale_ceiling] = (; floor = nothing, reason = reason, solver = solver)
    @warn("The ceiling of the scale `k` is an estimate that no certificate checks: $(reason). A book that the ceiling cuts can be better. State a big-M constant `big_m` to set the ceiling yourself.\nCheck `result.retcode.res[:scale_ceiling]` on the returned result.",
          maxlog = log_limit(:warn, 1), _id = @log_id(:scale_ceiling_unchecked))
    return retcode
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

  - `retcode::AbstractOptimisationReturnCode`: The return code of the solve after the action.

# Related

  - [`AbstractScaleCeilingAction`](@ref)
  - [`scale_ceiling_certificate!`](@ref)
"""
function take_scale_ceiling_action!(::Nothing, retcode::OptimisationSuccess)
    # `check_scale_ceiling!` writes the entry as a `NamedTuple` before it calls the action.
    warn_scale_ceiling(retcode.res[:scale_ceiling]::NamedTuple, "")
    return retcode
end
function take_scale_ceiling_action!(::RefuseScaleCeiling, retcode::OptimisationSuccess)
    warn_scale_ceiling(retcode.res[:scale_ceiling]::NamedTuple,
                       " The action RefuseScaleCeiling makes the solve a failure.")
    return OptimisationFailure(; res = retcode.res)
end
function take_scale_ceiling_action!(::RaiseScaleCeiling, retcode::OptimisationSuccess)
    return retcode
end
"""
    warn_scale_ceiling(entry::NamedTuple, tail::AbstractString) -> Nothing

Warn that the ceiling of ``k`` can cut a better book, with the values of the entry `:scale_ceiling` of [`scale_ceiling_certificate!`](@ref).

# Arguments

  - `entry`: The entry, with the keys `:objective`, `:floor`, `:factor` and `:solver`.
  - `tail`: The text that the action adds to the warning.

# Returns

  - `nothing`.

# Related

  - [`take_scale_ceiling_action!`](@ref)
  - [`scale_ceiling_solve`](@ref)
"""
function warn_scale_ceiling(entry::NamedTuple, tail::AbstractString)::Nothing
    @warn("The ceiling of the scale `k` can cut a better book. The objective of the solve, $(entry[:objective]), is above the floor of the objective of a book that the ceiling cuts, $(entry[:floor]). State a big-M constant `big_m` at least $(entry[:factor]) times the default. Or set the field `kceil` of the `JuMPOptimiser` to `RaiseScaleCeiling()`.$(tail)\nCheck `result.retcode.res[:scale_ceiling]` on the returned result.",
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
 2. While [`scale_ceiling_entry`](@ref) finds a failed certificate, and fewer than `max_iters` solves followed the first, do these steps:
     1. Multiply the factor of the ceiling by the factor of the entry, converted to the type of `fac`.
     2. Call `f` again.
     3. When the new solve holds more failures than the last one, [`solve_failures`](@ref), warn, and return the last one. Its book met every row.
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
    for _ in 1:(act.max_iters)
        entry = scale_ceiling_entry(out[2])
        if isnothing(entry)
            return out
        end
        fac *= oftype(fac, entry[:factor])
        raised = f(fac)
        if solve_failures(raised[2]) > solve_failures(out[2])
            warn_scale_ceiling(entry,
                               " A solve of RaiseScaleCeiling at a larger ceiling failed, so the result keeps the book of the solve before it, which meets every row.")
            return out
        end
        out = raised
    end
    entry = scale_ceiling_entry(out[2])
    if !isnothing(entry)
        warn_scale_ceiling(entry,
                           " The action RaiseScaleCeiling solved $(act.max_iters) more times, and the certificate still fails.")
    end
    return out
end
"""
    solve_failures(retcode::OptimisationSuccess)
    solve_failures(retcode::OptimisationFailure)
    solve_failures(retcode::VecOptRetCode)

Return the number of failed solves of a return code, or of the return codes of a frontier.

# Arguments

  - `retcode`: The return code of the solve, or the return codes of a frontier.

# Returns

  - `n::Int`: The number of failed solves.

# Related

  - [`scale_ceiling_solve`](@ref)
"""
function solve_failures(::OptimisationSuccess)::Int
    return 0
end
function solve_failures(::OptimisationFailure)::Int
    return 1
end
function solve_failures(retcode::VecOptRetCode)::Int
    return count(x -> isa(x, OptimisationFailure), retcode)
end
"""
    scale_ceiling_entry(retcode::OptimisationSuccess)
    scale_ceiling_entry(retcode::OptimisationFailure)
    scale_ceiling_entry(retcode::VecOptRetCode)

Return the entry `:scale_ceiling` of a solve whose certificate of the ceiling of ``k`` failed, or `nothing` when no certificate failed. The entry of a ceiling that no certificate checks holds no factor, so it gives `nothing`.

A frontier gives one return code for each point, and the function returns the entry whose factor is the largest. A failed solve holds no book, so it gives `nothing`.

# Arguments

  - `retcode`: The return code of the solve, or the return codes of a frontier.

# Returns

  - `entry::Option{<:NamedTuple}`: The entry, or `nothing`.

# Related

  - [`scale_ceiling_solve`](@ref)
  - [`scale_ceiling_certificate!`](@ref)
"""
function scale_ceiling_entry(retcode::OptimisationSuccess)
    # `check_scale_ceiling!` writes the entry as a `NamedTuple`.
    entry = get(retcode.res, :scale_ceiling, nothing)::Option{<:NamedTuple}
    # An unchecked ceiling holds no factor, so no solve raises it.
    return isnothing(entry) || !haskey(entry, :factor) ? nothing : entry
end
function scale_ceiling_entry(::OptimisationFailure)
    return nothing
end
function scale_ceiling_entry(retcode::VecOptRetCode)
    entries = filter(!isnothing, map(scale_ceiling_entry, retcode))
    return isempty(entries) ? nothing : argmax(e -> e[:factor], entries)
end

export RefuseScaleCeiling, RaiseScaleCeiling
public AbstractScaleCeilingAction, take_scale_ceiling_action!
