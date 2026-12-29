"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when the weight bound `wb` contains at least one negative value,
indicating a long-short strategy is required.

# Arguments

  - `wb`: Weight bound. Accepts `nothing`, a scalar `Number`, or a `VecNum`.

# Returns

  - `flag::Bool`: `false` when `wb` is `nothing`; `wb < 0` when `wb` is a scalar; `any(x -> x < 0, wb)` when `wb` is a vector.

# Related

  - [`w_finite_flag`](@ref)
  - [`set_weight_constraints!`](@ref)
  - [`WeightBounds`](@ref)
"""
function w_neg_flag(::Nothing)
    return false
end
function w_neg_flag(wb::Number)
    return wb < zero(wb)
end
function w_neg_flag(wb::VecNum)
    return any(x -> x < zero(x), wb)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when `wb` contains at least one finite value, meaning a bound constraint should be added to the model.

# Arguments

  - `wb`: Weight bound. Accepts `nothing`, a scalar `Number`, or a `VecNum`.

# Returns

  - `flag::Bool`: `false` when `wb` is `nothing`; `isfinite(wb)` when `wb` is a scalar; `any(isfinite, wb)` when `wb` is a vector.

# Related

  - [`w_neg_flag`](@ref)
  - [`set_weight_constraints!`](@ref)
  - [`WeightBounds`](@ref)
"""
function w_finite_flag(::Nothing)
    return false
end
function w_finite_flag(wb::Number)
    return isfinite(wb)
end
function w_finite_flag(wb::VecNum)
    return any(isfinite, wb)
end
"""
    finite_bound_row(f, x::AbstractVector, b::Number)
    finite_bound_row(f, x::AbstractVector, b::VecNum)

Write the bound row of `x` with `f`, on the entries where the bound `b` is finite, and return the row.

A bound row multiplies the bound by the budget scale ``k``. When ``k`` is a variable, as in the model of a [`MaximumRatio`](@ref) objective, an infinite entry of `b` gives ``k`` the coefficient `Inf`, and the solver fails. An infinite entry bounds nothing, so the row reads the finite entries alone. The caller writes no row when no entry is finite, see [`w_finite_flag`](@ref).

`f` writes the row in its own `JuMP.@constraint` call. Each branch calls it with arguments of one concrete type, so a bound whose entries are all finite gets the same row as `f(x, b)`, with no added allocation.

# Algorithm

 1. A number, or a vector whose entries are all finite, gives `f(x, b)`.
 2. Otherwise, the function gives `f` views of `x` and of `b` at the finite entries of `b`.

# Arguments

  - `f`: A function of the bounded expression and of its bound that writes the row and returns it.
  - `x::AbstractVector`: The bounded expression, for example the weights.
  - `b`: The bound of `x`, a finite number or a vector of the length of `x`.

# Returns

  - `row`: The row that `f` returns.

# Related

  - [`w_finite_flag`](@ref)
  - [`set_weight_constraints!`](@ref)
  - [`set_trade_bound_constraints!`](@ref)
  - [`set_turnover_constraints!`](@ref)
"""
function finite_bound_row(f, x::AbstractVector, b::Number)
    return f(x, b)
end
function finite_bound_row(f, x::AbstractVector, b::VecNum)
    if all(isfinite, b)
        return f(x, b)
    end
    i = findall(isfinite, b)
    return f(view(x, i), view(b, i))
end
"""
    set_trade_bound_constraints!(model::JuMP.Model, wp::AbstractVector, wn::AbstractVector, up, un)

Add the bounds of the buys and the sales of a budget that pays costs, the rows `wp_ub` and `wn_ub`.

[`set_budget_constraints!`](@ref) calls it for a [`BudgetCosts`](@ref) and for a [`BudgetMarketImpact`](@ref). Each row reads the finite entries of its bound alone ([`finite_bound_row`](@ref)), because an entry `Inf` gives its trade no bound. A bound with no finite entry writes no row.

# JuMP formulation

## Constraints

  - `wp_ub`: ``s_c \\left(\\boldsymbol{w}_p - k\\, \\boldsymbol{u}_p\\right) \\leq \\boldsymbol{0}``, at the finite entries of ``\\boldsymbol{u}_p``.
  - `wn_ub`: ``s_c \\left(\\boldsymbol{w}_n - k\\, \\boldsymbol{u}_n\\right) \\leq \\boldsymbol{0}``, at the finite entries of ``\\boldsymbol{u}_n``.

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:k_budget])
  - ``\\boldsymbol{w}_p``, ``\\boldsymbol{w}_n``: The buys `wp` and the sales `wn`.
  - ``\\boldsymbol{u}_p``, ``\\boldsymbol{u}_n``: The bounds `up` and `un`, as in [`BudgetCosts`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `wp`, `wn`: The buys and the sales.
  - `up`, `un`: The bounds of the buys and of the sales, a number or a vector each.

# Returns

  - `nothing`.

# Related

  - [`finite_bound_row`](@ref)
  - [`set_budget_constraints!`](@ref)
"""
function set_trade_bound_constraints!(model::JuMP.Model, wp::AbstractVector,
                                      wn::AbstractVector, up::Num_VecNum, un::Num_VecNum)
    k = get_k(model)
    sc = get_constraint_scale(model)
    if w_finite_flag(up)
        finite_bound_row(wp, up) do x, b
            return JuMP.@constraint(model, wp_ub, sc * (x ⊖ b * k) <= 0)
        end
    end
    if w_finite_flag(un)
        finite_bound_row(wn, un) do x, b
            return JuMP.@constraint(model, wn_ub, sc * (x ⊖ b * k) <= 0)
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add weight bound constraints to the JuMP optimisation model.

The method on a [`WeightBounds`](@ref) adds lower-bound and upper-bound constraints on the portfolio weight vector `w`, handles long-short decomposition when negative bounds are present via `lw`/`sw` variables, and delegates budget constraints to [`set_budget_constraints!`](@ref).

This is the first step of the block builder, [`set_block_constraints!`](@ref), so each [`ConstraintBlock`](@ref) of a model adds its own bounds. The rows go under `prefix`, the namespace of the block, and the builder reads the weights registered under it. The long and short parts belong to the weights. The first block that admits a short position makes them, with their rows `w_lw` and `w_sw`, and a later block reads them. A later block makes parts of its own under its prefix only when the weights already have a long part and no short part, because a block before it is long-only. Its short and gross budgets then read its own parts.

The method on `wb = nothing` adds no row, with the same arguments and keywords. Any other type or arity is a `MethodError`.

# Mathematical definition

```math
\\begin{align}
k \\boldsymbol{\\ell} &\\leq \\boldsymbol{w} \\leq k \\boldsymbol{u}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:k_budget])
  - ``\\boldsymbol{\\ell}``, ``\\boldsymbol{u}``: Lower and upper bound vectors from `wb`. An infinite entry bounds nothing, so the rows `w_lb` and `w_ub` leave it out ([`finite_bound_row`](@ref)), and a side with no finite entry writes no row.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:wb_arg])
  - `bgt`: Optional total budget constraint. A number, a [`BudgetRange`](@ref), or an [`AbstractBudgetCostEstimator`](@ref), which is the whole of [`JuMPOptimiser`](@ref)'s own `bgt` bound.
  - `sbgt`: Optional short-side budget constraint. An [`AbstractBudgetCostEstimator`](@ref) `bgt` forbids one, so the pair never meets here.
  - `gbgt`: Optional gross (leverage) budget constraint, applied only when the weight bounds admit shorts. See [`set_gross_budget_constraints!`](@ref).
  - $(arg_dict[:prefix_kw])

!!! note

    Optimiser heads do not call this method directly. The block builder [`set_block_constraints!`](@ref) calls it with the net budget of the owner of the block, and with the short and gross budgets of the block, so a budget field cannot reach one head and miss the others.

!!! note

    The budgets set here **bound** the realised exposures rather than pinning them, because `lw` and `sw` are upper bounds on the parts of `w`. Pinning them is the `xbgt` option of [`short_mip_threshold_constraints`](@ref), applied later by [`set_mip_constraints!`](@ref).

# Returns

  - `nothing`.

# Related

  - [`w_neg_flag`](@ref)
  - [`w_finite_flag`](@ref)
  - [`finite_bound_row`](@ref)
  - [`WeightBounds`](@ref)
  - [`set_budget_constraints!`](@ref)
  - [`set_gross_budget_constraints!`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
function set_weight_constraints!(model::JuMP.Model, wb::WeightBounds,
                                 bgt::Option{<:Num_BgtCE}, sbgt::Option{<:Num_BgtRg};
                                 gbgt::Option{<:Num_BgtRg} = nothing,
                                 prefix::Symbol = Symbol(""))
    lb = wb.lb
    ub = wb.ub
    flag = w_neg_flag(lb) || w_neg_flag(ub)
    w = get_w(model, prefix)
    N = length(w)
    k = get_k(model)
    sc = get_constraint_scale(model)
    if w_finite_flag(lb)
        state_set!(model, prefix, :w_lb,
                   finite_bound_row(w, lb) do x, b
                       return JuMP.@constraint(model, sc * (x ⊖ k * b) >= 0)
                   end)
    end
    if w_finite_flag(ub)
        state_set!(model, prefix, :w_ub,
                   finite_bound_row(w, ub) do x, b
                       return JuMP.@constraint(model, sc * (x ⊖ k * b) <= 0)
                   end)
    end
    set_budget_constraints!(model, bgt, w; prefix = prefix)
    set_gross_exposure_bound!(model, gross_exposure_bound(wb, bgt, sbgt, gbgt, N))
    if flag
        set_weight_parts!(model, w, prefix)
        set_long_short_budget_constraints!(model, bgt, sbgt; prefix = prefix)
        set_gross_budget_constraints!(model, gbgt; prefix = prefix)
    elseif !shared_has(model, :lw)
        JuMP.@expression(model, lw, w)
    end
    return nothing
end
function set_weight_constraints!(::JuMP.Model, ::Nothing, ::Option{<:Num_BgtCE},
                                 ::Option{<:Num_BgtRg}; gbgt::Option{<:Num_BgtRg} = nothing,
                                 prefix::Symbol = Symbol(""))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add the long and short parts of the weights, `lw` and `sw`, for a block whose bounds admit a short position.

The parts belong to the weights, so they go in the shared Model State once. The first block that admits a short position makes them, or reads the parts that its head made, and adds the rows that tie them to `w`. A later block reads the same parts and adds no row. A head that derives `w` from the parts keeps its identity, because the rows here only bound the parts.

A block before this one can be long-only. Then the weights already have the long part `lw = w` and no short part. This block cannot change that entry, because the rows of the earlier block read it. So the function adds nothing, and a budget of the block that reads the parts makes parts of its own under `prefix` through [`weight_parts!`](@ref). This is the case of a programme set that admits a short position in the model of a long-only leader.

# JuMP formulation

## Variables

  - `lw`, `sw`: ``N \\times 1``, each bounded below by zero, shared.

## Constraints

  - `w_lw`: ``s_c (\\boldsymbol{w} - \\boldsymbol{lw}) \\leq 0``.
  - `w_sw`: ``s_c (\\boldsymbol{w} + \\boldsymbol{sw}) \\geq 0``.

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:w_port])
  - $(math_dict[:N])

# Arguments

  - $(arg_dict[:model])
  - `w`: The weights registered under `prefix`.
  - `prefix`: The Model State namespace of the block.

# Returns

  - `nothing`.

# Related

  - [`set_weight_constraints!`](@ref)
  - [`weight_parts!`](@ref)
  - [`set_decomposition_contract!`](@ref)
"""
function set_weight_parts!(model::JuMP.Model, w::AbstractVector, ::Symbol)::Nothing
    if state_has(model, Symbol(""), :w_lw) ||
       (shared_has(model, :lw) && !shared_has(model, :sw))
        return nothing
    end
    N = length(w)
    sc = get_constraint_scale(model)
    lw, sw = if !shared_has(model, :sw)
        JuMP.@variable(model, lw[1:N] >= 0)
        JuMP.@variable(model, sw[1:N] >= 0)
        lw, sw
    else
        shared_get(model, :lw), shared_get(model, :sw)
    end
    JuMP.@constraint(model, w_lw, sc * (w - lw) <= 0)
    JuMP.@constraint(model, w_sw, sc * (w + sw) >= 0)
    # Only a declaration when no head made a stronger one: a head that derives `w` from the
    # parts runs this too, and its identity survives these bounds.
    set_decomposition_contract!(model, PartsBoundWeights())
    return nothing
end
"""
    weight_parts!(model::JuMP.Model, prefix::Symbol) -> Tuple

Return the long and short parts of the weights that the budgets of a block read.

A block reads the shared parts of the weights when they exist, see [`set_weight_parts!`](@ref). When a long-only block came first, the weights have the long part `lw = w` and no short part. Then the first budget or [`PositionConstraint`](@ref) of the block that reads the parts makes parts of its own under `prefix`, with their rows, and a later one reads them. So a block that states none of them makes no parts.

# JuMP formulation

## Variables

  - `lw`, `sw`: ``N \\times 1``, each bounded below by zero, under `prefix`, when the function makes parts of the block.

## Constraints

  - `w_lw`: ``s_c (\\boldsymbol{w} - \\boldsymbol{lw}) \\leq 0``, under `prefix`.
  - `w_sw`: ``s_c (\\boldsymbol{w} + \\boldsymbol{sw}) \\geq 0``, under `prefix`.

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:w_port]) It is the weights registered under `prefix`.
  - $(math_dict[:N])

# Arguments

  - $(arg_dict[:model])
  - `prefix`: The Model State namespace of the block.

# Returns

  - `(lw, sw)::Tuple`: The long and the short parts.

# Related

  - [`set_weight_parts!`](@ref)
  - [`set_long_short_budget_constraints!`](@ref)
  - [`set_gross_budget_constraints!`](@ref)
  - [`block_position_reading!`](@ref)
"""
function weight_parts!(model::JuMP.Model, prefix::Symbol)::Tuple
    if !has_block_parts(model, prefix)
        w = get_w(model, prefix)
        N = length(w)
        sc = get_constraint_scale(model)
        lw = state_set!(model, prefix, :lw, JuMP.@variable(model, [1:N], lower_bound = 0))
        sw = state_set!(model, prefix, :sw, JuMP.@variable(model, [1:N], lower_bound = 0))
        state_set!(model, prefix, :w_lw, JuMP.@constraint(model, sc * (w - lw) <= 0))
        state_set!(model, prefix, :w_sw, JuMP.@constraint(model, sc * (w + sw) >= 0))
    end
    return block_parts(model, prefix)
end
"""
    has_block_parts(model::JuMP.Model, prefix::Symbol) -> Bool

Tell whether a block has long and short parts of its weights, see [`block_parts`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `prefix`: The Model State namespace of the block.

# Returns

  - `flag::Bool`: `true` when the model has shared parts, or the block has parts under `prefix`.

# Related

  - [`block_parts`](@ref)
  - [`weight_parts!`](@ref)
  - [`set_mip_constraints!`](@ref)
"""
function has_block_parts(model::JuMP.Model, prefix::Symbol)::Bool
    return shared_has(model, :sw) || state_has(model, prefix, :sw)
end
"""
    block_parts(model::JuMP.Model, prefix::Symbol) -> Tuple

Return the long and short parts of the weights of a block.

The parts of a block are the shared parts when they exist. Otherwise they are the parts that [`weight_parts!`](@ref) made under `prefix`, after a long-only block. The budgets and the [`PositionConstraint`](@ref) of the block read them, and the pin of `xbgt` binds them, see [`pin_decomposition!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `prefix`: The Model State namespace of the block.

# Validation

  - The block has parts, see [`has_block_parts`](@ref). The read of a missing entry raises.

# Returns

  - `(lw, sw)::Tuple`: The long and the short parts.

# Related

  - [`has_block_parts`](@ref)
  - [`weight_parts!`](@ref)
  - [`set_exact_budget_constraints!`](@ref)
"""
function block_parts(model::JuMP.Model, prefix::Symbol)::Tuple
    if shared_has(model, :sw)
        return shared_get(model, :lw), shared_get(model, :sw)
    end
    return state_get(model, prefix, :lw), state_get(model, prefix, :sw)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Check that weight bounds admit no short position, for a head whose formulation is long-only.

[`RiskBudgeting`](@ref) and [`RelaxedRiskBudgeting`](@ref) take the logarithm or the cone of the asset weights, which holds only for non-negative weights. The head calls this check where it builds its weights. The block builder [`set_block_constraints!`](@ref) then adds the bounds.

# Arguments

  - $(arg_dict[:wb_arg])

# Validation

  - No bound is negative. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`w_neg_flag`](@ref)
  - [`set_weight_constraints!`](@ref)
"""
function assert_long_only_weight_bounds(wb::WeightBounds)::Nothing
    @argcheck(!(w_neg_flag(wb.lb) || w_neg_flag(wb.ub)),
              "Long-only strategy cannot have negative weight limits")
    return nothing
end
"""
    budget_upper_bound(bgt) -> Number

Return the upper bound that a budget puts on a sum of weights, or `Inf` when it puts none.

A number pins the sum, so it is its own bound. A [`BudgetRange`](@ref) bounds the sum by its `ub`. A budget that also pays costs bounds the sum of the weights and the costs, and no cost is negative, so it bounds the sum by the bound of its `bgt`. `nothing` and a range without `ub` give `Inf`.

# Arguments

  - `bgt`: The budget, as [`set_weight_constraints!`](@ref) receives it.

# Returns

  - `ub::Number`: The upper bound of the sum, in units of ``k``.

# Related

  - [`gross_exposure_bound`](@ref)
"""
function budget_upper_bound(bgt::Number)
    return bgt
end
function budget_upper_bound(bgt::BudgetRange)
    return isnothing(bgt.ub) ? Inf : bgt.ub
end
function budget_upper_bound(bgt::AbstractBudgetCostEstimator)
    return budget_upper_bound(bgt.bgt)
end
function budget_upper_bound(args...)
    return Inf
end
"""
    budget_lower_bound(bgt) -> Option{<:Number}

Return the lower bound that a budget puts on a sum of weights, or `nothing` when it puts none.

A number pins the sum, so it is its own bound. A [`BudgetRange`](@ref) bounds the sum by its `lb`. A budget that also pays costs bounds the sum of the weights and the costs from above. The function does not read its floor, so it gives `nothing`, as `nothing` and a range without `lb` do.

# Arguments

  - `bgt`: The budget, as [`set_weight_constraints!`](@ref) receives it.

# Returns

  - `lb::Option{<:Number}`: The lower bound of the sum, in units of ``k``, or `nothing`.

# Related

  - [`budget_upper_bound`](@ref)
  - [`box_return_bound`](@ref)
"""
function budget_lower_bound(bgt::Number)
    return bgt
end
function budget_lower_bound(bgt::BudgetRange)
    return bgt.lb
end
function budget_lower_bound(::Option{<:AbstractBudgetCostEstimator})
    return nothing
end
"""
    trade_bounds(bgt, i::Integer) -> Tuple

Return the bounds that the trades of a budget that pays costs put on the weight of asset `i`.

A [`BudgetCosts`](@ref) and a [`BudgetMarketImpact`](@ref) write the trade of each asset as its buy less its sale from the weights `w` that they hold. [`set_trade_bound_constraints!`](@ref) bounds the buy by `up` and the sale by `un`, so the weight of asset `i` stays between ``w_i - u_{n,i}`` and ``w_i + u_{p,i}``. An entry `Inf` gives its side no bound. Every other budget writes no trade, so it gives `(nothing, nothing)`.

# Arguments

  - `bgt`: The budget, as [`set_weight_constraints!`](@ref) receives it.
  - `i::Integer`: The index of the asset.

# Returns

  - `(lo, hi)::Tuple`: The lower and the upper bound of the weight, each a number or `nothing`.

# Related

  - [`set_trade_bound_constraints!`](@ref)
  - [`weight_box`](@ref)
"""
function trade_bounds(bgt::AbstractBudgetCostEstimator, i::Integer)
    w = bgt.w[i]
    return w - nothing_scalar_array_getindex(bgt.un, i),
           w + nothing_scalar_array_getindex(bgt.up, i)
end
function trade_bounds(::Option{<:Num_BgtRg}, ::Integer)
    return nothing, nothing
end
"""
    tighter_bound(f, a, b) -> Option{<:Number}

Return the tighter of the bounds `a` and `b`, where `nothing` is no bound.

`f` picks the tighter of two numbers: `max` for two lower bounds, and `min` for two upper bounds.

# Arguments

  - `f`: `max` or `min`.
  - `a`, `b`: The bounds, each a number or `nothing`.

# Returns

  - `x::Option{<:Number}`: `f(a, b)`, the other bound when one of them is `nothing`, and `nothing` when both are.

# Related

  - [`weight_box`](@ref)
"""
function tighter_bound(f, a, b)
    return isnothing(a) ? b : isnothing(b) ? a : f(a, b)
end
"""
    weight_box(wb::WeightBounds, bgt, tn::Nothing, i::Integer) -> Tuple
    weight_box(wb::WeightBounds, bgt, tn::Tn_VecTn, i::Integer) -> Tuple

Return the bounds that the weight bounds, the trades of the budget and the turnover constraints put on the weight of asset `i`.

Each of them bounds the weight of the asset alone, so the bounds of the weight are the tightest of them. A [`Turnover`](@ref) holds the weight within its `val` of its `w`, and a vector of them holds it within each one. [`trade_bounds`](@ref) gives the bounds of the trades of a budget that pays costs. The method for `tn = nothing` gives the bounds of `wb` and of the trades, and the method for a turnover tightens them.

# Mathematical definition

```math
\\begin{align}
\\ell_{i} &= \\max\\left(\\ell_{w,i},\\, w_{c,i} - u_{n,i},\\, \\max_{j} \\left(w_{j,i} - v_{j,i}\\right)\\right)\\,, \\\\
u_{i} &= \\min\\left(u_{w,i},\\, w_{c,i} + u_{p,i},\\, \\min_{j} \\left(w_{j,i} + v_{j,i}\\right)\\right)\\,.
\\end{align}
```

Where:

  - ``\\ell_{i}``, ``u_{i}``: The bounds of the weight of asset ``i``. A bound that no term sets is `nothing`.
  - ``\\ell_{w,i}``, ``u_{w,i}``: The bounds of `wb`.
  - ``w_{c,i}``, ``u_{p,i}``, ``u_{n,i}``: The weight `w`, and the bounds `up` and `un` of the trades of a budget that pays costs.
  - ``w_{j,i}``, ``v_{j,i}``: The weight `w` and the limit `val` of turnover constraint ``j``.

# Arguments

  - $(arg_dict[:wb_arg])
  - `bgt`: The budget, as [`set_weight_constraints!`](@ref) receives it.
  - `tn`: The resolved turnover constraint, a vector of them, or `nothing`.
  - `i::Integer`: The index of the asset.

# Returns

  - `(lo, hi)::Tuple`: The lower and the upper bound of the weight, each a number or `nothing`.

# Related

  - [`box_return_bound`](@ref)
  - [`trade_bounds`](@ref)
  - [`tighter_bound`](@ref)
  - [`Turnover`](@ref)
"""
function weight_box(wb::WeightBounds, bgt, ::Nothing, i::Integer)
    l, u = trade_bounds(bgt, i)
    return tighter_bound(max, nothing_scalar_array_getindex(wb.lb, i), l),
           tighter_bound(min, nothing_scalar_array_getindex(wb.ub, i), u)
end
function weight_box(wb::WeightBounds, bgt, tn::Tn_VecTn, i::Integer)
    lo, hi = weight_box(wb, bgt, nothing, i)
    for t in tn
        v = nothing_scalar_array_getindex(t.val, i)
        lo = tighter_bound(max, lo, t.w[i] - v)
        hi = tighter_bound(min, hi, t.w[i] + v)
    end
    return lo, hi
end
"""
    box_floor(mu::Num_VecNum, wb::WeightBounds, bgt, tn::Option{<:Tn_VecTn}, N::Integer) -> Option{<:Tuple}

Return the sum and the return of the book at the lower bounds of [`weight_box`](@ref), or `nothing` when one is not finite.

[`box_return_bound`](@ref) starts its fill from this book.

# Arguments

  - `mu`: The returns of the assets.
  - $(arg_dict[:wb_arg])
  - `bgt`: The budget, as [`set_weight_constraints!`](@ref) receives it.
  - `tn`: The resolved turnover constraint, a vector of them, or `nothing`.
  - `N::Integer`: The number of assets.

# Returns

  - `(s, r)::Option{<:Tuple}`: The sum of the lower bounds and their return, or `nothing`.

# Related

  - [`box_return_bound`](@ref)
  - [`weight_box`](@ref)
"""
function box_floor(mu::Num_VecNum, wb::WeightBounds, bgt, tn::Option{<:Tn_VecTn},
                   N::Integer)
    s = r = zero(eltype(mu))
    for i in 1:N
        lo, _ = weight_box(wb, bgt, tn, i)
        if isnothing(lo) || !isfinite(lo)
            return nothing
        end
        s += lo
        r += nothing_scalar_array_getindex(mu, i) * lo
    end
    return s, r
end
"""
    box_return_bound(mu::Num_VecNum, wb::WeightBounds, bgt, tn::Option{<:Tn_VecTn}, N::Integer) -> Option{<:Number}

Return the largest return ``\\boldsymbol{\\mu}^{\\intercal} \\boldsymbol{x}`` of a book in the bounds of [`weight_box`](@ref) and of the budget, or `nothing` when no bound holds it.

The function solves no model, and it costs one sort of the returns. The bounds of each weight and of the sum make a continuous knapsack, and a greedy fill solves it. The fill starts each weight at its lower bound. Then it raises the weights in the order of their returns, each to its upper bound. The fill stops when the sum reaches the upper bound of the budget. It goes on past an asset of a return at or below zero only as far as the lower bound of the budget needs.

The bounds of the rows that the function reads hold each book of the model, so no book earns more. The function does not read the short and the gross budgets, the linear constraints, the cardinality, the thresholds or the rows of another block. Each one only removes books, so the bound holds with them too.

An asset with no lower bound, or a fill with no upper bound, leaves the return unbounded, and the function gives `nothing`. Bounds that admit no book give the return of the fill that comes nearest to them.

# Mathematical definition

```math
\\begin{align}
\\bar{r} &= \\max_{\\boldsymbol{x}} \\left\\{ \\boldsymbol{\\mu}^{\\intercal} \\boldsymbol{x} \\;:\\; \\ell_{i} \\leq x_{i} \\leq u_{i},\\; b^{-} \\leq \\boldsymbol{1}^{\\intercal} \\boldsymbol{x} \\leq b^{+} \\right\\}\\,.
\\end{align}
```

Where:

  - ``\\bar{r}``: The bound.
  - ``\\boldsymbol{\\mu}``: The returns `mu`. A number gives each asset the same return.
  - ``\\boldsymbol{x}``: The weights of a book, of the size of the budget, so ``k = 1``.
  - ``\\ell_{i}``, ``u_{i}``: The bounds of [`weight_box`](@ref).
  - ``b^{-}``, ``b^{+}``: The bounds of the sum, from [`budget_lower_bound`](@ref) and [`budget_upper_bound`](@ref).

# Arguments

  - `mu`: The returns of the assets.
  - $(arg_dict[:wb_arg])
  - `bgt`: The budget, as [`set_weight_constraints!`](@ref) receives it.
  - `tn`: The resolved turnover constraint, a vector of them, or `nothing`.
  - `N::Integer`: The number of assets.

# Returns

  - `r::Option{<:Number}`: The bound, or `nothing`.

# Related

  - [`ratio_excess_bound`](@ref)
  - [`box_floor`](@ref)
  - [`weight_box`](@ref)
  - [`budget_lower_bound`](@ref)
  - [`budget_upper_bound`](@ref)
"""
function box_return_bound(mu::Num_VecNum, wb::WeightBounds, bgt, tn::Option{<:Tn_VecTn},
                          N::Integer)
    sr = box_floor(mu, wb, bgt, tn, N)
    if isnothing(sr)
        return nothing
    end
    s, r = sr
    bl = budget_lower_bound(bgt)
    need = isnothing(bl) ? zero(s) : max(bl - s, zero(s))
    room = max(budget_upper_bound(bgt) - s, zero(s))
    for i in (isa(mu, Number) ? (1:N) : sortperm(mu; rev = true))
        m = nothing_scalar_array_getindex(mu, i)
        lo, hi = weight_box(wb, bgt, tn, i)
        want = m > zero(m) ? room : min(need, room)
        a = isnothing(hi) ? want : min(max(hi - lo, zero(want)), want)
        if !isfinite(a)
            return nothing
        end
        r += m * a
        room -= a
        need = max(need - a, zero(need))
    end
    return r
end
"""
    assert_net_budget_admissible(bgt::Number, sbgt::Nothing)
    assert_net_budget_admissible(bgt::BudgetRange, sbgt::Nothing)
    assert_net_budget_admissible(bgt::TD_Option{<:Num_BgtCE}, sbgt::TD_Option{<:Num_BgtRg})

Assert that a net budget below zero comes with a short budget.

With no short budget, [`set_long_short_budget_constraints!`](@ref) writes the long parts against the net budget: a number pins their sum, and a [`BudgetRange`](@ref) bounds it. The long parts are not negative, so a net budget whose upper end is below zero leaves no feasible weights. A number below zero, or a range whose `ub` is below zero, then raises an `IsNothingError`. A model with no short side writes the net budget on the weights, and the bounds of a long-only book admit no sum below zero either.

The message gives a short budget for a short-only book. For a number, `sbgt = abs(bgt)` gives the net budget `bgt`. For a range, [`short_budget_hint`](@ref) gives a range that keeps the range of the net budget, with or without `lb`. A number in `sbgt` fixes the net budget at its negative.

The general method asserts nothing, and it takes the types of the slots of `bgt` and `sbgt`. Any other type is a `MethodError`. A short budget sets the sum of the long parts to the net budget plus the short budget. An [`AbstractBudgetCostEstimator`](@ref) writes no row on the long parts. A [`TimeDependent`](@ref) schedule is reached through [`assert_time_dependent_substitution`](@ref), which checks each entry as a static budget.

# Arguments

  - `bgt`: The net budget of the optimiser.
  - `sbgt`: The short budget of its block.

# Returns

  - `nothing`.

# Related

  - [`JuMPOptimiser`](@ref)
  - [`budget_upper_bound`](@ref)
  - [`short_budget_hint`](@ref)
  - [`assert_gross_budget_admissible`](@ref)
  - [`set_long_short_budget_constraints!`](@ref)
"""
function assert_net_budget_admissible(bgt::Number, ::Nothing)::Nothing
    @argcheck(bgt >= 0,
              IsNothingError("sbgt cannot be nothing when the net budget is below zero, got bgt = $bgt. With no short budget the long parts sum to the net budget, and they cannot sum below zero. Give a short budget, for example sbgt = $(abs(bgt)) for a short-only book."))
    return nothing
end
function assert_net_budget_admissible(bgt::BudgetRange, ::Nothing)::Nothing
    ub = budget_upper_bound(bgt)
    @argcheck(ub >= 0,
              IsNothingError("sbgt cannot be nothing when the net budget is below zero, got bgt = $bgt. With no short budget the long parts sum to the net budget, and they cannot sum below zero. Give a short budget, for example $(short_budget_hint(ub, bgt.lb))."))
    return nothing
end
function assert_net_budget_admissible(::TD_Option{<:Num_BgtCE},
                                      ::TD_Option{<:Num_BgtRg})::Nothing
    return nothing
end
"""
    short_budget_hint(ub::Number, lb::Nothing)
    short_budget_hint(ub::Number, lb::Number)

Return the short budget that the message of [`assert_net_budget_admissible`](@ref) gives for a [`BudgetRange`](@ref) net budget whose `ub` is below zero, on a short-only book.

The hint is the mirror of the net budget, `sbgt = BudgetRange(; lb = abs(ub), ub = abs(lb))`, and it keeps the range of the net budget. A range without `lb` gets a short budget without `ub`. The message writes `ub = nothing`, because the keyword constructor of [`BudgetRange`](@ref) defaults `ub` to one. A short budget without `ub` gives the long parts no upper row ([`offset_bound`](@ref)), so the net budget keeps its upper end alone.

# Arguments

  - `ub`: The upper end of the net budget, below zero.
  - `lb`: The lower end of the net budget, or `nothing` when the range has none.

# Returns

  - `hint::String`: The short budget, as the message writes it.

# Related

  - [`assert_net_budget_admissible`](@ref)
"""
function short_budget_hint(ub::Number, ::Nothing)::String
    return "sbgt = BudgetRange(; lb = $(abs(ub)), ub = nothing) for a short-only book that keeps the range"
end
function short_budget_hint(ub::Number, lb::Number)::String
    return "sbgt = BudgetRange(; lb = $(abs(ub)), ub = $(abs(lb))) for a short-only book that keeps the range"
end
"""
    gross_exposure_bound(wb::WeightBounds, bgt, sbgt, gbgt, N::Integer) -> Number

Return an upper bound on the gross exposure of every weight vector that the weight bounds and the budgets admit, or `Inf` when they admit no bound.

The bound is the smallest of the bounds below that apply.

```math
\\begin{align}
\\lVert \\boldsymbol{w} \\rVert_{1} &\\leq \\sum_{i=1}^{N} \\max\\left(\\lvert \\ell_{i} \\rvert,\\, \\lvert u_{i} \\rvert\\right)\\,, \\\\
\\lVert \\boldsymbol{w} \\rVert_{1} &\\leq \\overline{B}\\,, \\quad \\text{if } \\boldsymbol{\\ell} \\geq \\boldsymbol{0}\\,, \\\\
\\lVert \\boldsymbol{w} \\rVert_{1} &\\leq \\min\\left(\\overline{G},\\, \\overline{B} + 2 \\overline{S}\\right)\\,, \\quad \\text{if a bound is negative}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - ``\\boldsymbol{\\ell}``, ``\\boldsymbol{u}``: Lower and upper bound vectors from `wb`.
  - ``\\overline{B}``, ``\\overline{S}``, ``\\overline{G}``: Upper bounds of the budget, the short budget and the gross budget, from [`budget_upper_bound`](@ref).
  - ``w^{+}_{i}``, ``w^{-}_{i}``: Long and short parts of weight ``i``, the model's `lw` and `sw`.
  - $(math_dict[:k_budget])
  - $(math_dict[:N])

The first bound holds for all weights. The second holds because non-negative weights have a gross exposure equal to their sum. The third holds because ``\\lvert w_{i} \\rvert \\leq w^{+}_{i} + w^{-}_{i}``, the long budget bounds the sum of the long parts by ``\\overline{B} + \\overline{S}``, and the short budget bounds the sum of the short parts by ``\\overline{S}``. Each bound is in units of ``k``, as the constraints of [`set_weight_constraints!`](@ref) are.

# Arguments

  - $(arg_dict[:wb_arg])
  - `bgt`: The budget.
  - `sbgt`: The short budget.
  - `gbgt`: The gross budget.
  - `N::Integer`: The number of assets.

# Returns

  - `g::Number`: The bound, or `Inf`.

# Related

  - [`set_weight_constraints!`](@ref)
  - [`set_gross_exposure_bound!`](@ref)
  - [`mip_big_m`](@ref)
"""
function gross_exposure_bound(wb::WeightBounds, bgt, sbgt, gbgt, N::Integer)
    lb = wb.lb
    ub = wb.ub
    g = if isnothing(lb) || isnothing(ub)
        Inf
    else
        m = max.(abs.(lb), abs.(ub))
        isa(m, Number) ? N * m : sum(m)
    end
    return if w_neg_flag(lb) || w_neg_flag(ub)
        min(g, budget_upper_bound(gbgt),
            budget_upper_bound(bgt) + 2 * budget_upper_bound(sbgt))
    elseif !isnothing(lb)
        min(g, budget_upper_bound(bgt))
    else
        g
    end
end
"""
    set_gross_exposure_bound!(model::JuMP.Model, g::Number)

Record `g` as the shared Model State entry `:w_gross_ub`, the bound on the gross exposure of the head's weights.

A second call keeps the smaller bound, because the constraints of both calls hold for the same weights. [`mip_big_m`](@ref) reads the entry.

# Arguments

  - $(arg_dict[:model])
  - `g::Number`: The bound, from [`gross_exposure_bound`](@ref).

# Returns

  - `g::Number`: The bound that the model records.

# Related

  - [`gross_exposure_bound`](@ref)
  - [`mip_big_m`](@ref)
"""
function set_gross_exposure_bound!(model::JuMP.Model, g::Number)
    if shared_has(model, :w_gross_ub)
        g = min(g, shared_get(model, :w_gross_ub))
    end
    return shared_set!(model, :w_gross_ub, g)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when `x` is non-zero.

# Arguments

  - `x`: Value to check. Accepts `nothing`, a scalar `Number`, or a `VecNum`.

# Returns

  - `flag::Bool`: `false` when `x` is `nothing`; `!iszero(x)` for a scalar; `any(!iszero, x)` for a vector.

# Related

  - [`set_linear_weight_constraints!`](@ref)
"""
function non_zero_real_or_vec(::Nothing)
    return false
end
function non_zero_real_or_vec(x::Number)
    return !iszero(x)
end
function non_zero_real_or_vec(x::VecNum)
    return any(!iszero, x)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add linear inequality and equality weight constraints to the JuMP optimisation model.

The method on `lcms = nothing` adds no row. Any other type or arity is a `MethodError`. The method on a [`Pc_Lc_VecPc_Lc`](@ref) iterates over the collection `lcms` and adds `A * u ≤ k * B` (inequality) and `A * u = k * B` (equality) constraints for each entry. [`linear_row_reading!`](@ref) gives `u`: the weights for a [`LinearConstraint`](@ref), and the reading of the weights for a [`PositionConstraint`](@ref).

# Mathematical definition

```math
\\begin{align}
\\mathbf{A}_{\\mathrm{ineq}} \\boldsymbol{u} &\\leq k \\boldsymbol{B}_{\\mathrm{ineq}}\\,, \\\\
\\mathbf{A}_{\\mathrm{eq}} \\boldsymbol{u} &= k \\boldsymbol{B}_{\\mathrm{eq}}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{u}``: ``N \\times 1`` vector of the weights, or of their reading.
  - $(math_dict[:k_budget])
  - ``\\mathbf{A}_{\\mathrm{ineq}}``, ``\\mathbf{A}_{\\mathrm{eq}}``: Constraint coefficient matrices for inequality and equality constraints.
  - ``\\boldsymbol{B}_{\\mathrm{ineq}}``, ``\\boldsymbol{B}_{\\mathrm{eq}}``: Constraint response vectors for inequality and equality constraints.

# Arguments

  - $(arg_dict[:model])
  - `lcms`: One [`LinearConstraint`](@ref) or [`PositionConstraint`](@ref), or a vector of them.
  - `name_ineq::Symbol`: Bare Model State entry name seeding the indexed inequality
    constraint entries.
  - `name_eq::Symbol`: Bare Model State entry name seeding the indexed equality constraint
    entries.
  - `wb`: The weight bounds of the block. A [`PositionConstraint`](@ref) reads the parts of the weights when they admit a short position.
  - $(arg_dict[:prefix_kw])

# Returns

  - `nothing`.

# Related

  - [`non_zero_real_or_vec`](@ref)
  - [`linear_row_reading!`](@ref)
  - [`LinearConstraint`](@ref)
  - [`PositionConstraint`](@ref)
  - [`set_weight_constraints!`](@ref)
"""
function set_linear_weight_constraints!(model::JuMP.Model, lcms::Pc_Lc_VecPc_Lc,
                                        name_ineq::Symbol, name_eq::Symbol;
                                        wb::Option{<:WeightBounds} = nothing,
                                        prefix::Symbol = Symbol(""))
    w = get_w(model, prefix)
    k = get_k(model)
    sc = get_constraint_scale(model)
    for (i, lcm) in enumerate(lcms)
        u, lc = linear_row_reading!(model, lcm, i, w, wb, prefix)
        if !isnothing(lc.ineq)
            A = lc.ineq.A
            B = lc.ineq.B
            state_set!(model, prefix, name_ineq, i,
                       JuMP.@constraint(model, sc * (A * u - k * B) <= 0))
        end
        if !isnothing(lc.eq)
            A = lc.eq.A
            B = lc.eq.B
            state_set!(model, prefix, name_eq, i,
                       JuMP.@constraint(model, sc * (A * u - k * B) == 0))
        end
    end
    return nothing
end
function set_linear_weight_constraints!(::JuMP.Model, ::Nothing, ::Symbol, ::Symbol;
                                        kwargs...)
    return nothing
end
"""
    linear_row_reading!(model::JuMP.Model, lc::LinearConstraint, i::Integer,
                        w::AbstractVector, wb::Option{<:WeightBounds},
                        prefix::Symbol) -> (w, lc)
    linear_row_reading!(model::JuMP.Model, pc::PositionConstraint{<:Any, <:NetPosition},
                        i::Integer, w::AbstractVector, wb::Option{<:WeightBounds},
                        prefix::Symbol) -> (w, lc)
    linear_row_reading!(model::JuMP.Model, pc::PositionConstraint, i::Integer,
                        w::AbstractVector, wb::Option{<:WeightBounds},
                        prefix::Symbol) -> (u, lc)

Return the vector that the rows of entry `i` of a linear slot apply to, and the constraint that holds the rows.

# Algorithm

The method that Julia selects is the algorithm:

  - A [`LinearConstraint`](@ref): the weights and the constraint itself.
  - A [`PositionConstraint`](@ref) with a [`NetPosition`](@ref): the weights, which no part of the model adds to, and the constraint `pc.lc`.
  - Any other [`PositionConstraint`](@ref): the reading of the weights from [`block_position_reading!`](@ref), registered as `lcs_pos_i` under `prefix`, and the constraint `pc.lc`.

# Arguments

  - $(arg_dict[:model])
  - `lc`, `pc`: The entry of the slot.
  - `i`: The index of the entry.
  - `w`: The weights registered under `prefix`.
  - `wb`: The weight bounds of the block, or `nothing`.
  - `prefix`: The Model State namespace of the block.

# Returns

  - `(u, lc)::Tuple`: The vector of the rows, and the [`LinearConstraint`](@ref).

# Related

  - [`set_linear_weight_constraints!`](@ref)
  - [`block_position_reading!`](@ref)
"""
function linear_row_reading!(::JuMP.Model, lc::LinearConstraint, ::Integer, w, ::Any,
                             ::Symbol)
    # No type of `w` in the signature: the call compiles in line and allocates nothing.
    return w, lc
end
function linear_row_reading!(::JuMP.Model, pc::PositionConstraint{<:Any, <:NetPosition},
                             ::Integer, w, ::Any, ::Symbol)
    return w, pc.lc
end
function linear_row_reading!(model::JuMP.Model, pc::PositionConstraint, i::Integer, w, wb,
                             prefix::Symbol)
    v = block_position_reading!(model, pc.pos, w, wb, prefix)
    u = state_set!(model, prefix, :lcs_pos_, i, JuMP.@expression(model, v))
    return u, pc.lc
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the reading of the weights of a block that needs their parts, see [`position_reading`](@ref).

# Algorithm

 1. When the bounds admit a short position, or the block has no bounds, `wb = nothing`, return the reading of the weights and of the parts that [`weight_parts!`](@ref) gives the block. A block with no bounds admits a short position, as [`PositionConstraint`](@ref) states.
 2. Otherwise return the reading of long-only weights with [`long_only_reading`](@ref), with no new variable. A direct call with no bounds takes this step too when a long-only block of the same namespace registered the long part `lw = w` and no short part, because the rows of that block keep the weights long-only.

# Arguments

  - $(arg_dict[:model])
  - `pos`: The reading.
  - `w`: The weights registered under `prefix`.
  - `wb`: The resolved weight bounds of the block, or `nothing` for a direct call with no bounds. The resolver fills a side that states no bound, so each side is a vector.
  - `prefix`: The Model State namespace of the block.

# Returns

  - `u::AbstractVector`: The reading of each asset.

# Related

  - [`linear_row_reading!`](@ref)
  - [`position_reading`](@ref)
  - [`long_only_reading`](@ref)
  - [`weight_parts!`](@ref)
"""
function block_position_reading!(model::JuMP.Model, pos::AbstractPositionReading,
                                 w::AbstractVector, wb::WeightBounds, prefix::Symbol)
    if !(w_neg_flag(wb.lb) || w_neg_flag(wb.ub))
        return long_only_reading(pos, w)
    end
    return block_position_reading!(model, pos, w, nothing, prefix)
end
function block_position_reading!(model::JuMP.Model, pos::AbstractPositionReading,
                                 w::AbstractVector, ::Nothing, prefix::Symbol)
    if state_has(model, prefix, :lw) && !has_block_parts(model, prefix)
        return long_only_reading(pos, w)
    end
    lw, sw = weight_parts!(model, prefix)
    return position_reading(pos, w, lw, sw)
end
"""
    set_held_side_constraints!(model::JuMP.Model, slv::Slv_VecSlv, wbs::Tuple, dc)
    set_held_side_constraints!(model::JuMP.Model, slv::Slv_VecSlv, wbs::Tuple, dc::WeightsFromParts)
    set_held_side_constraints!(model::JuMP.Model, slv::Slv_VecSlv, wbs::Tuple, alg::WeightBoundsHeldSide)
    set_held_side_constraints!(model::JuMP.Model, slv::Slv_VecSlv, wbs::Tuple, alg::LinearRelaxationHeldSide)

Hold each asset on a side that the linear rows of the model leave open, when the head holds each asset and its rule is [`LinearRelaxationHeldSide`](@ref).

The rows of [`set_held_parts_constraints!`](@ref) read the weight bounds of each call. A linear row other than a bound can close a side too, such as a linear constraint ``w_i \\geq 0`` or a short budget of zero. Its bit has no book, as the bit of a side that a bound closes. [`assemble_jump_model!`](@ref) calls this function once, after every row of every block, so a presolve can read each row.

The method for a [`WeightsFromParts`](@ref) contract with `held = true` passes its rule `dc.held_side`, an [`AbstractHeldSideFormulation`](@ref), in place of the contract, so the method of the rule runs. A contract with `held = false`, another contract, and the rule [`WeightBoundsHeldSide`](@ref) add no row and solve no programme. Under [`LinearRelaxationHeldSide`](@ref), the presolve runs on the assets whose bounds, in each call, open both sides, because an asset with a side that a bound closes is held on its other side already. A book whose bounds close a side of each asset, such as a long-only book, pays nothing. [`linear_open_sides`](@ref) solves two linear programmes for each such asset, with the solvers `alg.slv`, or the solvers of the head when `alg.slv` is `nothing`.

# Rule and proof

When the linear relaxation has no point with ``w_i > 0``, no feasible point of the model has one, because the relaxation holds each such point. So ``i_{l,i} = 1`` gives ``0 \\leq w_i \\leq 0``, and the integer solution has no book. The short side is the same. The row `held_side` then removes the bits of each closed side, and it keeps each integer solution with a book, as the row `i_mip_lb` does.

# JuMP formulation

## Constraints

  - `held_side`: the row of [`set_open_side_row!`](@ref) on the bundle of the weights, on the assets with a side that the presolve closes.

# Arguments

  - $(arg_dict[:model])
  - `slv::Slv_VecSlv`: The solvers of the head.
  - `wbs::Tuple`: The weight bounds of each block.
  - `dc`: The contract of the head, from [`decomposition_contract`](@ref). The method for a contract other than [`WeightsFromParts`](@ref) adds no row.
  - `alg`: The rule `dc.held_side` of a contract with `held = true`, in place of `dc`.

# Returns

  - `nothing`.

# Related

  - [`AbstractHeldSideFormulation`](@ref)
  - [`linear_open_sides`](@ref)
  - [`set_held_parts_constraints!`](@ref)
  - [`set_open_side_row!`](@ref)
"""
function set_held_side_constraints!(::JuMP.Model, ::Slv_VecSlv, ::Tuple,
                                    ::Option{<:AbstractDecompositionContract})
    return nothing
end
function set_held_side_constraints!(model::JuMP.Model, slv::Slv_VecSlv, wbs::Tuple,
                                    dc::WeightsFromParts)
    if !dc.held
        return nothing
    end
    return set_held_side_constraints!(model, slv, wbs, dc.held_side)
end
function set_held_side_constraints!(::JuMP.Model, ::Slv_VecSlv, ::Tuple,
                                    ::WeightBoundsHeldSide)
    return nothing
end
function set_held_side_constraints!(model::JuMP.Model, slv::Slv_VecSlv, wbs::Tuple,
                                    alg::LinearRelaxationHeldSide)
    both = wb -> (wb.lb .< zero(eltype(wb.lb))) .& (wb.ub .> zero(eltype(wb.ub)))
    i = findall(mapreduce(both, (a, b) -> a .& b, wbs))
    if isempty(i)
        return nothing
    end
    ol, os = linear_open_sides(model, something(alg.slv, slv), i)
    set_open_side_row!(model, AssetMIPSpace(), :held_side, mip_indicators(model), ol, os,
                       findall(.!(ol .& os)))
    return nothing
end
"""
    linear_open_sides(model::JuMP.Model, slv::Slv_VecSlv, i::AbstractVector{<:Integer}) -> Tuple

Return whether the linear relaxation of `model` opens the long and the short side of each asset of `i`.

The relaxation, from [`linear_relaxation`](@ref), keeps each row of `model` whose function is affine and whose set is a half-space, a hyperplane or an interval, and the bounds of each variable. It relaxes each binary to ``[0, 1]`` and drops each cone. Each feasible point of `model` is then a point of the relaxation. For each asset of `i`, the function maximises ``w_i`` and ``-w_i`` under a cap of one with [`linear_side_maximum!`](@ref), so each programme is bounded. A side is closed when its maximum is not above ``\\sqrt{\\varepsilon}`` of the type of the value.

The function attaches each solver of `slv` to the relaxation once, with its settings, and solves each programme that the solvers before it did not solve. Each programme changes the objective and the cap of the attached solver in place, so the relaxation is copied into each solver once. A copy for each programme cost two to six times as much, measured with HiGHS, Clarabel and Pajarito at 5, 20 and 50 assets. A side that no solver solves stays open, so a failure adds no row.

The rows of a head with a variable budget scale are homogeneous in the weights and ``k``, apart from the big-M rows of the bits, so an open side reaches the cap, and a closed side stays at zero. The models that the library returns do not hold this relaxation.

# Arguments

  - $(arg_dict[:model])
  - `slv::Slv_VecSlv`: The solvers of the programmes.
  - `i::AbstractVector{<:Integer}`: The assets to read.

# Returns

  - `(ol, os)::Tuple`: Whether the long and the short side of each asset is open. An asset outside `i` reads open on both sides.

# Related

  - [`set_held_side_constraints!`](@ref)
  - [`linear_relaxation`](@ref)
  - [`linear_side_maximum!`](@ref)
"""
function linear_open_sides(model::JuMP.Model, slv::Slv_VecSlv, i::AbstractVector{<:Integer})
    lp, imap = linear_relaxation(model)
    w = get_w(model)
    o = trues(2, length(w))
    # Each programme is a side `s` (1 long, 2 short) of an asset `n`.
    todo = [(s, n) for n in i for s in 1:2]
    for solver in slv
        if isempty(todo)
            break
        end
        try
            JuMP.set_optimizer(lp, solver.solver; add_bridges = solver.add_bridges)
        catch
            continue
        end
        set_solver_attributes(lp, solver.settings)
        left = empty(todo)
        for (s, n) in todo
            x = ifelse(s == 1, w[n], -w[n])
            y = JuMP.jump_function(lp,
                                   JuMP.MOI.Utilities.map_indices(imap,
                                                                  JuMP.moi_function(x)))
            v = linear_side_maximum!(lp, y, solver)
            if isnothing(v)
                push!(left, (s, n))
            else
                o[s, n] = v > sqrt(eps(typeof(v)))
            end
        end
        todo = left
    end
    return o[1, :], o[2, :]
end
"""
    linear_side_maximum!(lp::JuMP.Model, y::JuMP.AbstractJuMPScalar, solver::Solver)

Return the maximum of `y` under the cap ``y \\leq 1`` in the relaxation `lp`, or `nothing` when `solver` does not solve it.

`solver` is attached to `lp` already, by [`linear_open_sides`](@ref). The function adds the cap, sets the objective, solves, and deletes the cap, so the solver keeps the relaxation for the next programme. A solver that raises when it adds the cap, sets the objective or solves gives `nothing`. The solve succeeds when `JuMP.is_solved_and_feasible` holds under the `check_sol` keywords of `solver`.

# Arguments

  - `lp::JuMP.Model`: The relaxation of [`linear_relaxation`](@ref), with `solver` attached.
  - `y::JuMP.AbstractJuMPScalar`: The side of an asset, ``w_i`` or ``-w_i``, in the variables of `lp`.
  - `solver::Solver`: The attached solver.

# Returns

  - `v::Option{<:Number}`: The maximum, or `nothing` when the solver raises or the solve fails the check.

# Related

  - [`linear_open_sides`](@ref)
  - [`linear_relaxation`](@ref)
"""
function linear_side_maximum!(lp::JuMP.Model, y::JuMP.AbstractJuMPScalar, solver::Solver)
    # A solver that does not support a row raises when the row is added, so the cap is
    # added inside the `try`.
    cap = nothing
    v = try
        cap = JuMP.@constraint(lp, y <= 1)
        JuMP.@objective(lp, Max, y)
        JuMP.optimize!(lp)
        JuMP.is_solved_and_feasible(lp; solver.check_sol...) ? JuMP.value(y) : nothing
    catch
        nothing
    end
    if !isnothing(cap)
        JuMP.delete(lp, cap)
    end
    return v
end
"""
    linear_relaxation(model::JuMP.Model) -> Tuple

Return the linear relaxation of `model` and the map of its indices, for [`linear_open_sides`](@ref).

The copy keeps what [`linear_part`](@ref) keeps. A binary loses its integrality and takes the bounds ``[0, 1]``.

# Returns

  - `(lp, imap)::Tuple`: The relaxation, a new `JuMP.Model` with no solver, and the map from the indices of `model` to the indices of `lp`.

# Related

  - [`linear_open_sides`](@ref)
  - [`linear_part`](@ref)
"""
function linear_relaxation(model::JuMP.Model)
    lp = JuMP.Model()
    imap = JuMP.MOI.copy_to(JuMP.backend(lp),
                            JuMP.MOI.Utilities.ModelFilter(linear_part,
                                                           JuMP.backend(model)))
    for c in JuMP.all_constraints(model, JuMP.VariableRef, JuMP.MOI.ZeroOne)
        v = JuMP.VariableRef(lp, imap[JuMP.index(JuMP.constraint_object(c).func)])
        JuMP.set_lower_bound(v, 0)
        JuMP.set_upper_bound(v, 1)
    end
    return lp, imap
end
"""
    linear_part(x)

Return whether the copy of [`linear_relaxation`](@ref) keeps the item `x` of a model.

It keeps each variable, and each row whose function is a variable, a vector of variables or an affine function, and whose set is a half-space, a hyperplane, an interval, or a vector of them. It drops each other row, such as a cone or the integrality of a binary, and each attribute, such as the objective. The method for a pair of types answers for the list of the kinds of row of the model.

# Related

  - [`linear_relaxation`](@ref)
"""
function linear_part(::JuMP.MOI.VariableIndex)
    return true
end
function linear_part(::JuMP.MOI.ConstraintIndex{F, S}) where {F, S}
    return linear_part((F, S))
end
function linear_part(fs::Tuple{Type, Type})
    return fs[1] <: Union{JuMP.MOI.VariableIndex, JuMP.MOI.VectorOfVariables,
                          JuMP.MOI.ScalarAffineFunction, JuMP.MOI.VectorAffineFunction} &&
           fs[2] <: Union{JuMP.MOI.GreaterThan, JuMP.MOI.LessThan, JuMP.MOI.EqualTo,
                          JuMP.MOI.Interval, JuMP.MOI.Nonnegatives, JuMP.MOI.Nonpositives,
                          JuMP.MOI.Zeros}
end
function linear_part(::Any)
    return false
end

public set_held_side_constraints!
