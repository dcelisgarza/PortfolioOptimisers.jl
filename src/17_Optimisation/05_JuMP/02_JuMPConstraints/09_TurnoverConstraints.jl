"""
    set_turnover_constraints!(model::JuMP.Model, ::Nothing; prefix::Symbol = Symbol(""))
    set_turnover_constraints!(model::JuMP.Model, tns::Tn_VecTn; prefix::Symbol = Symbol(""))

Add turnover constraints to the JuMP optimisation model.

The method on `nothing` adds no row. Any other type or arity is a `MethodError`. The method on a [`Tn_VecTn`](@ref) iterates over the collection of [`Turnover`](@ref) objects `tns` and delegates each to [`_set_turnover_constraints!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `tns`: One or more [`Turnover`](@ref) constraint specifications.
  - $(arg_dict[:prefix_kw])

# Returns

  - `nothing`.

# Related

  - [`_set_turnover_constraints!`](@ref)
  - [`Turnover`](@ref)
  - [`set_turnover_fees!`](@ref)
"""
function set_turnover_constraints!(::JuMP.Model, ::Nothing; prefix::Symbol = Symbol(""))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add a single turnover constraint for a [`Turnover`](@ref) object to the JuMP optimisation model.

Introduces auxiliary variable `t_tn_i`, expression `tn_i = w - wb * k`, and enforces `|w[i] - wb[i] * k| ≤ v[i] * k` for each asset `i`, one NormOneCone constraint per asset, where `v` is `val` broadcast to the assets. The bound is on the change of each asset, not on the sum of the changes. An entry `+Inf` of `val` gives its asset no bound, so the row `ctn_i` leaves it out ([`finite_bound_row`](@ref)). A `val` with no finite entry writes no row `ctn_i`.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{t}_{tn} &\\geq |\\boldsymbol{w} - \\boldsymbol{w}_b k|\\,, \\\\
\\boldsymbol{t}_{tn} &\\leq \\boldsymbol{v} k\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - ``\\boldsymbol{w}_b``: Benchmark weight vector.
  - $(math_dict[:k_budget])
  - ``\\boldsymbol{v}``: Per-asset turnover limit vector.
  - ``\\boldsymbol{t}_{tn}``: Auxiliary absolute-deviation variable.

# Arguments

  - $(arg_dict[:model])
  - `tn::Turnover`: Turnover constraint specification containing benchmark weights `w` and tolerance `val`.
  - `i::Integer = 1`: Index used to generate unique variable and constraint names.
  - $(arg_dict[:prefix_kw])

# Returns

  - `nothing`.

# Related

  - [`set_turnover_constraints!`](@ref)
  - [`Turnover`](@ref)
"""
function _set_turnover_constraints!(model::JuMP.Model, tn::Turnover, i::Integer = 1;
                                    prefix::Symbol = Symbol(""))
    w = get_w(model, prefix)
    k = get_k(model)
    sc = get_constraint_scale(model)
    N = length(w)
    wb = tn.w
    val = tn.val
    t_tn = state_set!(model, prefix, :t_tn_, i, JuMP.@variable(model, [1:N]))
    tn = state_set!(model, prefix, :tn_, i, JuMP.@expression(model, w - wb * k))
    state_set!(model, prefix, :ctn_noc_, i,
               JuMP.@constraint(model, [i = 1:N],
                                [sc * t_tn[i]
                                 sc * tn[i]] in JuMP.MOI.NormOneCone(2)))
    if w_finite_flag(val)
        state_set!(model, prefix, :ctn_, i,
                   finite_bound_row(t_tn, val) do x, b
                       return JuMP.@constraint(model, sc * (x ⊖ b * k) <= 0)
                   end)
    end
    return nothing
end
function set_turnover_constraints!(model::JuMP.Model, tns::Tn_VecTn;
                                   prefix::Symbol = Symbol(""))
    for (i, tn) in enumerate(tns)
        _set_turnover_constraints!(model, tn, i; prefix = prefix)
    end
    return nothing
end
