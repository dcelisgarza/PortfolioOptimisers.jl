"""
$(DocStringExtensions.TYPEDSIGNATURES)

Introduce the worst-realisation risk variable and constraint to `model`.

Creates a scalar variable `wr_risk` and adds `sc * (wr_risk .+ net_X) >= 0` so that
`wr_risk` upper-bounds the negative of every portfolio return. Returns the existing variable
if already present.

# Mathematical definition

```math
\\begin{align}
\\mathrm{WR}(\\boldsymbol{w}) &= \\max_{t} (-\\hat{r}_t) = -\\min_{t} \\hat{r}_t\\,.
\\end{align}
```

Where:

  - ``\\mathrm{WR}(\\boldsymbol{w})``: Worst realisation.
  - ``\\hat{r}_t = \\boldsymbol{x}_t^\\intercal \\boldsymbol{w}``: Portfolio return at time ``t``.

where ``\\hat{r}_t = \\boldsymbol{x}_t^\\intercal \\boldsymbol{w}`` is the net portfolio return at time ``t``.

# Arguments

  - $(arg_dict[:model])
  - `X::MatNum`: Asset returns matrix (`T × N`).

# Returns

  - `wr_risk`: JuMP scalar variable for the worst-realisation risk.

# Related

  - [`set_risk_constraints!`](@ref)
"""
function set_wr_risk_expression!(model::JuMP.Model, X::MatNum; loss::Bool = true,
                                 prefix::Symbol = Symbol(""))
    key1, key2 = ifelse(loss, (:wr_risk, :cwr), (:wr_risk_gain, :cwr_gain))
    return state_build!(model, prefix, key1) do
        sc = get_constraint_scale(model)
        net_X = set_net_portfolio_returns!(model, X; prefix = prefix)
        wr_risk = JuMP.@variable(model)
        # The gain tail subtracts `net_X` inside the macro, which builds the row on one copy
        # of the series. A negated copy made before the macro costs a second copy (#2062).
        cwr = if loss
            JuMP.@constraint(model, sc * (wr_risk .+ net_X) >= 0)
        else
            JuMP.@constraint(model, sc * (wr_risk .- net_X) >= 0)
        end
        state_set!(model, prefix, key2, cwr)
        return wr_risk
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add worst-realisation risk constraints to `model`.

Delegates to [`set_wr_risk_expression!`](@ref) to create `wr_risk`, then calls
[`set_unindexed_risk_bounds_and_expression!`](@ref). [`set_wr_risk_expression!`](@ref) builds
`wr_risk` once for each `prefix`, and [`Range`](@ref) reads the same variable. Each
[`WorstRealisation`](@ref) adds its own bound and its own risk term on that variable.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::WorstRealisation`: Worst-realisation risk measure instance.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Returns

  - `wr_risk`: The risk variable.

# Related

  - [`set_wr_risk_expression!`](@ref)
  - [`set_unindexed_risk_bounds_and_expression!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::WorstRealisation,
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, prefix::Symbol = Symbol(""), kwargs...)
    key = ifelse(loss, :wr_risk, :wr_risk_gain)
    wr_risk = set_wr_risk_expression!(model, pr.X; loss = loss, prefix = prefix)
    set_unindexed_risk_bounds_and_expression!(model, opt, wr_risk, r.settings, key, i;
                                              prefix = prefix)
    return wr_risk
end
