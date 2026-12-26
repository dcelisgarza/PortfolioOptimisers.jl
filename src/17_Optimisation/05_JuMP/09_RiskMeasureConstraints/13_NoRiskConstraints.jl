"""
    set_risk_constraints!(model::JuMP.Model, i::Any, r::NoRisk,
                          opt::RiskConstraintOwner, pr::AbstractPriorResult,
                          args...; loss::Bool = true, prefix::Symbol = Symbol(""),
                          kwargs...)

Add the [`NoRisk`](@ref) risk expression to the JuMP model.

Registers a zero affine expression, so the risk contributes nothing to the objective and no variables or constraints are created. The model class is left untouched — a linear problem stays a linear program.

The expression is built once for each `prefix`. Each [`NoRisk`](@ref) adds its own bound and its own risk term on that expression.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::NoRisk`: No-risk measure instance.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Returns

  - `nr_risk`: The zero risk expression.

# Related

  - [`NoRisk`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::NoRisk,
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, prefix::Symbol = Symbol(""), kwargs...)
    key, name = ifelse(loss, (:nr_risk, :nr_risk_), (:nr_risk_gain, :nr_risk_gain_))
    nr_risk = state_build!(model, prefix, key) do
        return JuMP.@expression(model, zero(JuMP.AffExpr))
    end
    set_risk_bounds_and_expression!(model, opt, nr_risk, r.settings, name, i;
                                    prefix = prefix)
    return nr_risk
end
