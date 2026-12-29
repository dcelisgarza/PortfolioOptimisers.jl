"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add JuMP risk constraints for `ConditionalValueatRisk` (CVaR) to `model`.

Selects the net portfolio returns with [`risk_series`](@ref) and delegates to
[`set_conditional_risk_constraints!`](@ref), which writes the Rockafellar-Uryasev
linearisation. The linearisation adds one scalar Value at Risk variable and `T` non-negative
exceedance variables, and the risk is convex in the portfolio weights.

# Mathematical definition

```math
\\begin{align}
\\hat{r}_{t} &= \\boldsymbol{x}_{t}^{\\intercal} \\boldsymbol{w}\\\\
\\mathrm{CVaR}_{\\alpha}(\\boldsymbol{w}) &= \\begin{cases}
\\underset{\\mathrm{VaR},\\, \\boldsymbol{z}}{\\min} & \\mathrm{VaR} + \\dfrac{1}{\\alpha T} \\sum\\limits_{t=1}^{T} z_{t}\\\\
\\text{s.t.} & z_{t} + \\hat{r}_{t} + \\mathrm{VaR} \\geq 0 \\quad \\forall t = 1,\\, \\ldots,\\, T\\\\
 & \\boldsymbol{z} \\geq \\boldsymbol{0}\\,.
\\end{cases}
\\end{align}
```

When observation weights are present the two sums are weighted by them: the objective becomes
``\\mathrm{VaR} + \\left(\\alpha \\sum_{t} q_{t}\\right)^{-1} \\boldsymbol{q}^{\\intercal} \\boldsymbol{z}``, where
``\\boldsymbol{q}`` is the observation weight vector. `nothing` observation weights means
unweighted, so the count `T` takes the place of the weight sum.

Where:

  - ``\\mathrm{CVaR}_{\\alpha}(\\boldsymbol{w})``: Is the conditional value at risk of the portfolio.
  - ``\\mathrm{VaR}``: Is the scalar value at risk variable.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])
  - ``\\boldsymbol{z}``: Is the `T × 1` vector of non-negative exceedance variables.
  - ``\\hat{\\boldsymbol{r}}``: Is the vector of net portfolio returns, negated when `loss` is `false`.
  - ``\\boldsymbol{q}``: Is the `T × 1` vector of observation weights.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::ConditionalValueatRisk`: The CVaR risk measure.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Keyword arguments

  - `loss::Bool`: If `true` (default), the measure is applied to the net portfolio returns;
    if `false`, to their negation. The method of `set_risk_constraints!` for an [`AbstractRangeRiskMeasure`](@ref)
    sets it to `false` to build the gain tail of [`ConditionalValueatRiskRange`](@ref).
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk`: The CVaR risk expression added to the model.

# Related

  - [`ConditionalValueatRisk`](@ref)
  - [`set_conditional_risk_constraints!`](@ref)
  - [`risk_series`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::ConditionalValueatRisk,
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, prefix::Symbol = Symbol(""), kwargs...)
    series, T = risk_series(model, NetReturnsRiskSeries(), pr; loss = loss, prefix = prefix)
    return set_conditional_risk_constraints!(model, i, r, opt, pr, series, T,
                                             (; var = :var_, z = :z_cvar_,
                                              risk = :cvar_risk_, exceedance = :ccvar_);
                                             prefix = prefix)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Encode the largest loss of `series` among the observations with positive weight, and register it under the names in `keys`.

This is the value at significance level zero of every tail programme but the distributionally robust ones. The builders of the empirical quantile, the conditional, the entropic, the relativistic and the power norm programmes call it at that level. At zero, the tail holds only the worst observation that has probability, so the programme is one variable above each such loss. The loss of observation `t` is `-series[t]`, as in each programme. An observation with zero weight adds no row, so it cannot set the risk. [`worst_positive_weight_loss`](@ref) is the value-level twin.

# Mathematical definition

```math
\\begin{align}
\\rho_{0}(\\boldsymbol{w}) &= \\max_{t \\,:\\, w_{t} > 0} \\left(-s_{t}\\right)\\,.
\\end{align}
```

Where:

  - ``\\rho_{0}(\\boldsymbol{w})``: Tail risk at significance level zero.
  - ``s_{t}``: Entry ``t`` of `series`.
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when the measure and the prior hold no weights.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::AbstractRiskMeasure`: The tail risk measure, read for `settings`.
  - $(arg_dict[:opt_rjumpe])
  - `series`: The per-observation return series from [`risk_series`](@ref).
  - `wi`: The observation weights of the measure, or of the prior when the measure states none, already resolved and checked by [`checked_observation_weights`](@ref) in the caller. `nothing` gives every observation a row.
  - `keys::NamedTuple`: Bare Model State entry names for the variable `var`, the risk `risk` and the constraint `bound`.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk`: The worst-loss variable, which is the risk expression.

# Related

  - [`worst_positive_weight_loss`](@ref)
  - [`set_mip_quantile_risk_constraints!`](@ref)
  - [`set_conditional_risk_constraints!`](@ref)
  - [`set_entropic_risk_constraints!`](@ref)
  - [`set_relativistic_risk_constraints!`](@ref)
  - [`set_power_norm_risk_constraints!`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
"""
function set_worst_loss_constraints!(model::JuMP.Model, i::Any, r::AbstractRiskMeasure,
                                     opt::RiskConstraintOwner, series, wi, keys::NamedTuple;
                                     prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    rows = positive_weight_rows(wi, length(series))
    risk = state_set!(model, prefix, keys.var, i, JuMP.@variable(model))
    state_set!(model, prefix, keys.risk, i, risk)
    state_set!(model, prefix, keys.bound, i,
               JuMP.@constraint(model, sc * (view(series, rows) .+ risk) >= 0))
    set_risk_bounds_and_expression!(model, opt, risk, r.settings, keys.risk, i;
                                    prefix = prefix)
    return risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Encode the mean loss of `series` under the observation weights, and register it under the name in `keys`.

This is the value at significance level one of the conditional, the entropic, the relativistic and the power norm tail programmes. At level one the tail holds the whole sample, so each measure is the mean loss. The entropic, the relativistic and the power norm programmes reach the mean loss only as a variable of the cone goes to infinity. A solver stops short of it.

This function writes the mean loss as one affine expression, which is exact, and adds no variable and no row. The loss of observation `t` is `-series[t]`, as in each programme. An observation with zero weight has the coefficient zero.

# Mathematical definition

```math
\\begin{align}
\\rho_{1}(\\boldsymbol{w}) &= -\\frac{1}{W_{T}} \\sum\\limits_{t=1}^{T} w_{t} s_{t}\\,.
\\end{align}
```

Where:

  - ``\\rho_{1}(\\boldsymbol{w})``: Tail risk at significance level one.
  - ``s_{t}``: Entry ``t`` of `series`.
  - $(math_dict[:w_t_obs]) Every ``w_{t}`` is one when the measure and the prior hold no weights.
  - $(math_dict[:W_T_total])

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::AbstractRiskMeasure`: The tail risk measure, read for `settings`.
  - $(arg_dict[:opt_rjumpe])
  - `series`: The per-observation return series from [`risk_series`](@ref).
  - `wi`: The observation weights of the measure, or of the prior when the measure states none, already resolved and checked by [`checked_observation_weights`](@ref) in the caller. `nothing` gives each observation the same weight.
  - `keys::NamedTuple`: Bare Model State entry names, read for the risk `risk`.
  - `prefix::Symbol`: Keyword, the Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk`: The mean-loss expression, which is the risk expression.

# Related

  - [`set_worst_loss_constraints!`](@ref)
  - [`set_conditional_risk_constraints!`](@ref)
  - [`set_entropic_risk_constraints!`](@ref)
  - [`set_relativistic_risk_constraints!`](@ref)
  - [`set_power_norm_risk_constraints!`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
"""
function set_mean_loss_constraints!(model::JuMP.Model, i::Any, r::AbstractRiskMeasure,
                                    opt::RiskConstraintOwner, series, wi, keys::NamedTuple;
                                    prefix::Symbol = Symbol(""))
    risk = if isnothing(wi)
        JuMP.@expression(model, -sum(series) / length(series))
    else
        JuMP.@expression(model, -LinearAlgebra.dot(wi, series) / sum(wi))
    end
    state_set!(model, prefix, keys.risk, i, risk)
    set_risk_bounds_and_expression!(model, opt, risk, r.settings, keys.risk, i;
                                    prefix = prefix)
    return risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Encode the Rockafellar-Uryasev programme of `series` and register it under the names in
`keys`.

This is the shared body of `ConditionalValueatRisk` and `ConditionalDrawdownatRisk`. The two
are one linearisation over different series, so [`risk_series`](@ref) chooses the series and
this function writes the exceedance constraint once.

At `alpha = 0` the function writes the largest loss with [`set_worst_loss_constraints!`](@ref),
and at `alpha = 1` it writes the mean loss with [`set_mean_loss_constraints!`](@ref). The
linearisation is exact at level one too, but the mean loss needs no variable and no row.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::AbstractRiskMeasure`: The conditional risk measure, read for `alpha`, `w` and `settings`.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])
  - `series`: The per-observation return series from [`risk_series`](@ref).
  - `T::Int`: The number of observations.
  - `keys::NamedTuple`: Bare Model State entry names, one per entry this builder registers.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk`: The conditional risk expression added to the model.

# Related

  - [`risk_series`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
"""
function set_conditional_risk_constraints!(model::JuMP.Model, i::Any,
                                           r::AbstractRiskMeasure, opt::RiskConstraintOwner,
                                           pr::AbstractPriorResult, series, T::Int,
                                           keys::NamedTuple; prefix::Symbol = Symbol(""))
    wi = nothing_scalar_array_selector(r.w, pr.w)
    wi = checked_observation_weights(wi, pr.X)
    if iszero(r.alpha)
        return set_worst_loss_constraints!(model, i, r, opt, series, wi,
                                           (; var = keys.var, risk = keys.risk,
                                            bound = keys.exceedance); prefix = prefix)
    end
    if isone(r.alpha)
        return set_mean_loss_constraints!(model, i, r, opt, series, wi, keys;
                                          prefix = prefix)
    end
    sc = get_constraint_scale(model)
    var = state_set!(model, prefix, keys.var, i, JuMP.@variable(model))
    z = state_set!(model, prefix, keys.z, i, JuMP.@variable(model, [1:T], lower_bound = 0))
    risk = if isnothing(wi)
        iat = inv(r.alpha * T)
        JuMP.@expression(model, var + sum(z) * iat)
    else
        iat = inv(r.alpha * sum(wi))
        JuMP.@expression(model, var + LinearAlgebra.dot(wi, z) * iat)
    end
    state_set!(model, prefix, keys.risk, i, risk)
    state_set!(model, prefix, keys.exceedance, i,
               JuMP.@constraint(model, sc * ((z + series) .+ var) >= 0))
    set_risk_bounds_and_expression!(model, opt, risk, r.settings, keys.risk, i;
                                    prefix = prefix)
    return risk
end
function range_risk_key(::ConditionalValueatRiskRange)
    return :cvar_range_risk_
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add JuMP risk constraints for `DistributionallyRobustConditionalValueatRisk` (DR-CVaR)
to `model`.

Selects the net portfolio returns with [`risk_series`](@ref), builds the gross asset returns
the transport cost is measured against, and delegates to
[`set_dr_conditional_risk_constraints!`](@ref). That function writes the dual programme of the
`r.r`-radius Wasserstein ambiguity ball in its compact linear form. A gross return below zero
puts its observation outside the support of the ball. The function then projects the sample onto
the support first, with [`set_robust_tail_projection!`](@ref).

The gain tail carries its own ambiguity ball, so its Model State entries are namespaced under
a nested prefix rather than allowed to collide with those of the loss tail.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::DistributionallyRobustConditionalValueatRisk`: The DR-CVaR risk measure.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Keyword arguments

  - `loss::Bool`: If `true` (default), the measure is applied to the net portfolio returns;
    if `false`, to their negation. The method of `set_risk_constraints!` for an [`AbstractRangeRiskMeasure`](@ref)
    sets it to `false` to build the gain tail of
    [`DistributionallyRobustConditionalValueatRiskRange`](@ref).
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk`: The DR-CVaR risk expression added to the model.

# Related

  - [`DistributionallyRobustConditionalValueatRisk`](@ref)
  - [`set_dr_conditional_risk_constraints!`](@ref)
  - [`risk_series`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any,
                               r::DistributionallyRobustConditionalValueatRisk,
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               loss::Bool = true, prefix::Symbol = Symbol(""), kwargs...)
    w = get_w(model, prefix)
    series, _ = risk_series(model, NetReturnsRiskSeries(), pr; loss = loss, prefix = prefix)
    # The gain tail carries its own ambiguity ball, and `:Xap1` is not indexed by measure,
    # so the tail's entries are namespaced rather than allowed to collide with the loss
    # tail's.
    X = loss ? pr.X : -pr.X
    prefix = loss ? prefix : nested_prefix(prefix, :gain_)
    ambiguity = set_asset_returns_plus_one!(model, X; prefix = prefix)
    return set_dr_conditional_risk_constraints!(model, i, r, opt, pr, w, series, ambiguity,
                                                (; lb = :lb_drcvar_, tau = :tau_drcvar_,
                                                 pa = :pa_drcvar_, ps = :ps_drcvar_,
                                                 gu = :gu_drcvar_, gv = :gv_drcvar_,
                                                 gd = :gd_drcvar_, cgd = :cgd_drcvar_,
                                                 e = :e_drcvar_, cgu_lb = :cgu_drcvar_lb_,
                                                 cgu_ub = :cgu_drcvar_ub_,
                                                 cgv_lb = :cgv_drcvar_lb_,
                                                 cgv_ub = :cgv_drcvar_ub_, ce = :ce_drcvar_,
                                                 cw_lb = :cw_drcvar_lb_,
                                                 risk = :drcvar_risk_); prefix = prefix)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Encode the Wasserstein-robust conditional programme of `series` and register it under the
names in `keys`.

This is the shared body of `DistributionallyRobustConditionalValueatRisk` and
`DistributionallyRobustConditionalDrawdownatRisk`. The two are one ambiguity-ball programme
over different series, so [`risk_series`](@ref) chooses the series and this function writes
the programme once.

`ambiguity` is the per-observation, per-asset matrix the transport cost is measured against:
gross asset returns for the returns twin, drawdowns-plus-one for the drawdown twin. Row ``t``
of it is the slack of observation ``t`` in the support of the ball.

A negative entry puts its observation outside the support. [`set_robust_tail_projection!`](@ref) then projects the sample
onto the support, and returns the radius ``\\varepsilon - \\bar{d}``. The projection is exact for
the 1-norm transport cost. The function refuses a radius below the mean distance ``\\bar{d}`` of
the sample to the support. Every entry of the matrix is then non-negative, and
[`set_dr_conditional_compact_constraints!`](@ref) writes the programme with `2N + T` variables
and linear rows.

# Mathematical definition

```math
\\begin{align}
\\mathrm{DR}(\\boldsymbol{w}) &= \\begin{cases}
\\underset{\\lambda,\\, \\tau,\\, \\boldsymbol{s},\\, \\boldsymbol{\\gamma}}{\\min} & \\varepsilon \\lambda + \\sum\\limits_{t=1}^{T} q_{t} s_{t}\\\\
\\text{s.t.} & b_{k} \\tau + a_{k} \\hat{r}_{t} + \\boldsymbol{\\gamma}_{kt}^{\\intercal} \\boldsymbol{A}_{t} \\leq s_{t} \\quad \\forall k \\in \\{1, 2\\},\\, t = 1,\\, \\ldots,\\, T\\\\
 & \\left\\lVert \\boldsymbol{\\gamma}_{kt} + a_{k} \\boldsymbol{w} \\right\\rVert_{\\infty} \\leq \\lambda,\\quad \\boldsymbol{\\gamma}_{kt} \\geq \\boldsymbol{0}\\,,
\\end{cases}\\\\
a_{1} &= -1\\,,\\quad b_{1} = l\\,,\\quad a_{2} = -1 - \\frac{l}{\\alpha}\\,,\\quad b_{2} = l \\left(1 - \\frac{1}{\\alpha}\\right)\\,.
\\end{align}
```

The norm holds entry by entry and does not read ``t``. Let every entry of ``\\mathbf{A}`` be non-negative. Then the least feasible vector ``\\max(\\boldsymbol{0}, -a_{k} \\boldsymbol{w} - \\lambda)`` minimises ``\\boldsymbol{\\gamma}^{\\intercal} \\boldsymbol{A}_{t}`` for every ``t`` at once. One vector ``\\boldsymbol{\\gamma}_{k}`` for each piece therefore gives the same optimal value.

Let ``P_{kt}`` be the left side of piece ``k``, and write ``s_{t} = P_{1t} + e_{t}`` with ``e_{t} \\geq \\max(0, P_{2t} - P_{1t})``. The first piece then enters the objective through the weighted means of the series and of the rows of ``\\mathbf{A}``. One row for each observation remains.

At ``\\alpha = 1`` the coefficient ``b_{2}`` is zero, and ``b_{1} = l`` is positive. The first piece falls with ``\\tau`` and the second does not read it, so the infimum over ``\\tau`` leaves the second piece alone. The loss is then ``-(1 + l) \\hat{r}_{t}``, and [`set_robust_mean_loss!`](@ref) writes its worst mean, with no ``\\tau``, no exceedance and no use of `formulation`.

At ``\\alpha = 0`` the programme is the limit of the general one as ``\\alpha`` falls. It is the worst mean of the loss ``-\\hat{r}_{t}``, plus ``l`` times the largest loss that [`set_robust_worst_loss!`](@ref) writes. A short position has no finite value when ``\\varepsilon > 0``, so the model then holds ``\\boldsymbol{w} \\geq \\boldsymbol{0}``. A constraint that forces a short makes the model infeasible.

A ball with ``\\varepsilon = 0`` holds the empirical measure alone. ``\\lambda`` then costs nothing, so each norm bound is slack and ``\\boldsymbol{\\gamma}_{k} = \\boldsymbol{0}`` is optimal. [`set_dr_conditional_empirical_constraints!`](@ref) writes the programme without them.

Where:

  - ``\\mathrm{DR}(\\boldsymbol{w})``: Is the robust conditional risk of the portfolio.
  - ``\\varepsilon``: The radius of the ambiguity ball, `r.r`.
  - ``l``: The scale of the loss, `r.l`.
  - $(math_dict[:alpha_rm])
  - $(math_dict[:T])
  - ``q_{t}``: The weight of observation ``t`` over the sum of the observation weights, ``1/T`` when there are none.
  - ``\\hat{r}_{t}``: Entry ``t`` of `series`.
  - ``\\mathbf{A}``: The matrix `ambiguity`, ``T \\times N``, with row ``t`` written ``\\boldsymbol{A}_{t}``, ``N \\times 1``.
  - $(math_dict[:w_port])

# JuMP formulation

## Variables

  - `w`: read, the portfolio weights.
  - `lb` (the name in `keys.lb`): created when the radius is positive, ``\\lambda``, the bound of the infinity norms.
  - `tau` (the name in `keys.tau`): created below the level one, ``\\tau``. At the level zero it is the largest loss.

## Expressions

  - `risk` (the name in `keys.risk`): ``\\varepsilon \\lambda + m``, and ``m`` alone when the radius is zero. At the level one it is the value that [`set_robust_mean_loss!`](@ref) returns. At the level zero it is that value plus ``l \\tau``.

Where:

  - ``\\varepsilon``: The radius that [`set_robust_tail_projection!`](@ref) returns: `r.r`, less the mean distance of the sample to the support when an observation lies outside it.
  - ``m``: The weighted mean of ``s_{t}`` over the observations, the mean term that [`set_dr_conditional_compact_constraints!`](@ref) returns, or [`set_dr_conditional_empirical_constraints!`](@ref) when the radius is zero.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::AbstractRiskMeasure`: The robust conditional risk measure, read for `alpha`, `l`, `r`, `w`,
    `formulation` and `settings`.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])
  - `w`: The portfolio weight variables, read under the *outer* prefix.
  - `series`: The per-observation return series from [`risk_series`](@ref).
  - `ambiguity`: The `T × N` matrix the ambiguity ball is measured against.
  - `keys::NamedTuple`: Bare Model State entry names, one per entry this builder registers.

# Keyword arguments

  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk`: The robust conditional risk expression added to the model.

# Related

  - [`set_robust_tail_projection!`](@ref): the projection of a sample outside the support.
  - [`set_dr_conditional_compact_constraints!`](@ref): the form of the programme.
  - [`set_dr_conditional_empirical_constraints!`](@ref): the form for a radius of zero.
  - [`set_robust_mean_loss!`](@ref): the form at the level one, and the mean term at the level zero.
  - [`set_robust_worst_loss!`](@ref): the tail term at the level zero.
  - [`risk_series`](@ref)
  - [`set_risk_bounds_and_expression!`](@ref)
"""
function set_dr_conditional_risk_constraints!(model::JuMP.Model, i::Any,
                                              r::AbstractRiskMeasure,
                                              opt::RiskConstraintOwner,
                                              pr::AbstractPriorResult, w, series, ambiguity,
                                              keys::NamedTuple; prefix::Symbol = Symbol(""))
    wi = nothing_scalar_array_selector(r.w, pr.w)
    wi = checked_observation_weights(wi, pr.X)
    series, ambiguity, radius = set_robust_tail_projection!(model, i, r, w, series,
                                                            ambiguity, wi, keys;
                                                            prefix = prefix)
    risk = if isone(r.alpha)
        set_robust_mean_loss!(model, i, -(one(r.l) + r.l), radius, w, series, ambiguity, wi,
                              keys; prefix = prefix)
    elseif iszero(r.alpha)
        mean_loss = set_robust_mean_loss!(model, i, -one(r.l), radius, w, series, ambiguity,
                                          wi, keys; prefix = prefix)
        tau = set_robust_worst_loss!(model, i, radius, w, series, ambiguity, wi, keys;
                                     prefix = prefix)
        JuMP.@expression(model, mean_loss + r.l * tau)
    elseif iszero(radius)
        # The bound costs nothing on a ball of no width, so it is a free direction of the
        # programme. Without it and the dual vectors the programme is exact and bounded.
        tau = state_set!(model, prefix, keys.tau, i, JuMP.@variable(model))
        set_dr_conditional_empirical_constraints!(model, i, r, series, wi, tau, keys;
                                                  prefix = prefix)
    else
        lb = state_set!(model, prefix, keys.lb, i, JuMP.@variable(model))
        tau = state_set!(model, prefix, keys.tau, i, JuMP.@variable(model))
        mean_s = set_dr_conditional_compact_constraints!(model, i, r, w, series, ambiguity,
                                                         wi, lb, tau, keys; prefix = prefix)
        JuMP.@expression(model, radius * lb + mean_s)
    end
    state_set!(model, prefix, keys.risk, i, risk)
    set_risk_bounds_and_expression!(model, opt, risk, r.settings, keys.risk, i;
                                    prefix = prefix)
    return risk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Project a sample onto the support of its Wasserstein ball, and return the series, the ambiguity matrix and the radius of the programme.

A sample inside the support has no negative entry in `ambiguity`. It is returned as it is, with the radius `r.r`, and the model gains no entry.

Otherwise [`robust_tail_support_distance`](@ref) gives the mean distance ``\\bar{d}`` of the sample to the support, and refuses a radius below it. The projection is exact for the 1-norm transport cost. The programme on the sample is the programme on the projected sample with the radius ``r - \\bar{d}``. The `# Mathematical definition` of [`robust_tail_support_distance`](@ref) derives it. Every entry of the projected matrix is non-negative, so [`set_dr_conditional_compact_constraints!`](@ref) is exact on it.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\mathbf{A}} &= \\max\\left(\\mathbf{A},\\, 0\\right)\\,, \\\\
\\tilde{y}_{t} &= \\hat{r}_{t} + \\max\\left(-\\boldsymbol{A}_{t},\\, \\boldsymbol{0}\\right)^{\\intercal} \\boldsymbol{w}\\,, \\\\
\\tilde{\\varepsilon} &= \\varepsilon - \\bar{d}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{A}``: The matrix `ambiguity`, ``T \\times N``, with row ``t`` written ``\\boldsymbol{A}_{t}``, ``N \\times 1``.
  - ``\\hat{r}_{t}``: Entry ``t`` of `series`.
  - ``\\varepsilon``: The radius of the ambiguity ball, `r.r`.
  - ``\\bar{d}``: The mean 1-norm distance of the sample to the support, weighted by `wi` when it holds weights.
  - $(math_dict[:w_port])

# JuMP formulation

## Expressions

  - `p_a` (the name in `keys.p_a`): ``\\tilde{\\mathbf{A}}``, ``T \\times N``, registered only for a sample outside the support.
  - `ps` (the name in `keys.ps`): ``\\tilde{\\boldsymbol{y}}``, ``T \\times 1``, registered only for a sample outside the support.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::AbstractRiskMeasure`: The robust conditional risk measure, read for `r`.
  - `w`: The portfolio weight variables, read under the *outer* prefix.
  - `series`: The per-observation return series from [`risk_series`](@ref).
  - `ambiguity`: The `T × N` matrix the ambiguity ball is measured against.
  - `wi`: The checked observation weights, or `nothing` for none.
  - `keys::NamedTuple`: Bare Model State entry names, read for `p_a` and `ps`.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Validation

  - [`robust_tail_support_distance`](@ref) raises a [`SingularFitError`](@ref) when `r.r` is below ``\\bar{d}``, and names the observation and the asset that lie farthest outside the support.

# Returns

  - `(series, ambiguity, radius)::Tuple`: The series, the ambiguity matrix and the radius that the programme reads.

# Related

  - [`robust_tail_support_distance`](@ref)
  - [`set_dr_conditional_risk_constraints!`](@ref)
  - [`set_dr_conditional_compact_constraints!`](@ref)
"""
function set_robust_tail_projection!(model::JuMP.Model, i::Any, r::AbstractRiskMeasure, w,
                                     series, ambiguity, wi, keys::NamedTuple;
                                     prefix::Symbol = Symbol(""))
    if all(x -> x >= zero(x), ambiguity)
        return series, ambiguity, r.r
    end
    dbar = robust_tail_support_distance(r.r, ambiguity, wi)
    pa = max.(ambiguity, zero(eltype(ambiguity)))
    # The distance of each entry to the support. Only the entries outside it are not zero,
    # so the sparse product adds a term for each of them alone.
    C = SparseArrays.sparse(pa - ambiguity)
    pa = state_set!(model, prefix, keys.p_a, i, JuMP.@expression(model, pa))
    ps = state_set!(model, prefix, keys.ps, i, JuMP.@expression(model, series + C * w))
    return ps, pa, r.r - dbar
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the coefficients of the two affine pieces of the loss of the robust conditional measure `r`.

The compact form of the robust tail programme reads them in its rows.

# Mathematical definition

```math
\\begin{align}
a_{1} &= -1\\,,\\quad b_{1} = l\\,,\\quad a_{2} = -1 - \\frac{l}{\\alpha}\\,,\\quad b_{2} = l \\left(1 - \\frac{1}{\\alpha}\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:ab_rtf])
  - $(math_dict[:l_ek])
  - $(math_dict[:alpha_rm])

# Arguments

  - `r::AbstractRiskMeasure`: The robust conditional risk measure, read for `alpha` and `l`.

# Returns

  - `pieces::NTuple{4, Number}`: The coefficients ``(a_{1}, b_{1}, a_{2}, b_{2})``.

# Related

  - [`set_dr_conditional_risk_constraints!`](@ref)
  - [`set_dr_conditional_compact_constraints!`](@ref)
"""
function robust_tail_pieces(r::AbstractRiskMeasure)
    alpha = r.alpha
    b1 = r.l
    return (-one(alpha), b1, -one(alpha) - b1 * inv(alpha), b1 * (one(alpha) - inv(alpha)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the compact linear form of the Wasserstein-robust conditional programme, and return its mean term.

[`set_dr_conditional_risk_constraints!`](@ref) calls it on the matrix that [`set_robust_tail_projection!`](@ref) returns. That matrix has no negative entry, so the form is exact: the `# Mathematical definition` of that function derives it. Each piece takes one non-negative vector of `N` entries in place of a `T × N` matrix. Its infinity norm becomes two linear rows of `N` entries. The exceedance of the second piece over the first is the one row for each observation. The row reads the difference of the two dual vectors through [`set_robust_tail_difference!`](@ref), in the form that `formulation` states.

# JuMP formulation

## Variables

  - `w`: read, the portfolio weights.
  - `lb`, `tau`: read, ``\\lambda`` and ``\\tau``.
  - `gu` (the name in `keys.gu`): created, ``\\boldsymbol{\\gamma}_{1} \\geq \\boldsymbol{0}``, ``N \\times 1``.
  - `gv` (the name in `keys.gv`): created, ``\\boldsymbol{\\gamma}_{2} \\geq \\boldsymbol{0}``, ``N \\times 1``.
  - `e` (the name in `keys.e`): created, ``\\boldsymbol{e} \\geq \\boldsymbol{0}``, ``T \\times 1``.
  - The variables of `formulation`, which [`set_robust_tail_difference!`](@ref) states.

## Constraints

  - `cgu_lb` (the name in `keys.cgu_lb`): ``s_c \\left(\\boldsymbol{\\gamma}_{1} + a_{1} \\boldsymbol{w} + \\lambda\\right) \\geq 0``
  - `cgu_ub` (the name in `keys.cgu_ub`): ``s_c \\left(\\boldsymbol{\\gamma}_{1} + a_{1} \\boldsymbol{w} - \\lambda\\right) \\leq 0``
  - `cgv_lb` (the name in `keys.cgv_lb`): ``s_c \\left(\\boldsymbol{\\gamma}_{2} + a_{2} \\boldsymbol{w} + \\lambda\\right) \\geq 0``
  - `cgv_ub` (the name in `keys.cgv_ub`): ``s_c \\left(\\boldsymbol{\\gamma}_{2} + a_{2} \\boldsymbol{w} - \\lambda\\right) \\leq 0``
  - `ce` (the name in `keys.ce`): ``s_c \\left((b_{2} - b_{1}) \\tau + (a_{2} - a_{1}) \\hat{r}_{t} + \\boldsymbol{A}_{t}^{\\intercal} \\boldsymbol{d} - e_{t}\\right) \\leq 0``, ``t = 1, \\ldots, T``
  - The rows of `formulation`, which [`set_robust_tail_difference!`](@ref) states.

Where:

  - $(math_dict[:sc_scale])
  - ``a_{k}``, ``b_{k}``: The coefficients of piece ``k`` that [`robust_tail_pieces`](@ref) returns, as the `# Mathematical definition` of [`set_dr_conditional_risk_constraints!`](@ref) states them.
  - ``\\hat{r}_{t}``: Entry ``t`` of `series`.
  - ``\\boldsymbol{A}_{t}``: Row ``t`` of `ambiguity`, ``N \\times 1``.
  - ``\\boldsymbol{d}``: The vector that [`set_robust_tail_difference!`](@ref) returns, equal to ``\\boldsymbol{\\gamma}_{2} - \\boldsymbol{\\gamma}_{1}`` at each feasible point, ``N \\times 1``.
  - $(math_dict[:w_port])
  - $(math_dict[:T])
  - $(math_dict[:N])

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::AbstractRiskMeasure`: The robust conditional risk measure, read for `alpha`, `l` and `formulation`. The field `formulation` is the [`AbstractRobustTailFormulation`](@ref) of the difference of the dual vectors.
  - `w`: The portfolio weight variables, read under the *outer* prefix.
  - `series`: The per-observation return series from [`risk_series`](@ref).
  - `ambiguity`: The `T × N` matrix the ambiguity ball is measured against, with no negative entry.
  - `wi`: The checked observation weights, or `nothing` for none.
  - `lb`, `tau`: The variables ``\\lambda`` and ``\\tau``.
  - `keys::NamedTuple`: Bare Model State entry names, read for `gu`, `gv`, `e`, `cgu_lb`, `cgu_ub`, `cgv_lb`, `cgv_ub`, `ce` and the names that `formulation` reads.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - The mean term ``b_{1} \\tau + a_{1} \\bar{r} + \\bar{\\boldsymbol{A}}^{\\intercal} \\boldsymbol{\\gamma}_{1} + \\bar{e}``, where a bar is the mean over the observations, weighted by `wi` when it holds weights. It equals the mean of ``s_{t}`` in the programme.

# Related

  - [`set_dr_conditional_risk_constraints!`](@ref)
  - [`set_robust_tail_projection!`](@ref): the projection that makes the matrix non-negative.
  - [`set_robust_tail_piece!`](@ref): the vector and the two rows of each piece.
  - [`robust_tail_means`](@ref)
  - [`set_robust_tail_difference!`](@ref)
  - [`AbstractRobustTailFormulation`](@ref)
"""
function set_dr_conditional_compact_constraints!(model::JuMP.Model, i::Any,
                                                 r::AbstractRiskMeasure, w, series,
                                                 ambiguity, wi, lb, tau, keys::NamedTuple;
                                                 prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    a1, b1, a2, b2 = robust_tail_pieces(r)
    T = size(ambiguity, 1)
    gu = set_robust_tail_piece!(model, i, a1, w, lb,
                                (; g = keys.gu, lb = keys.cgu_lb, ub = keys.cgu_ub);
                                prefix = prefix)
    gv = set_robust_tail_piece!(model, i, a2, w, lb,
                                (; g = keys.gv, lb = keys.cgv_lb, ub = keys.cgv_ub);
                                prefix = prefix)
    e = state_set!(model, prefix, keys.e, i, JuMP.@variable(model, [1:T], lower_bound = 0))
    d = set_robust_tail_difference!(model, i, r.formulation, gu, gv, keys; prefix = prefix)
    state_set!(model, prefix, keys.ce, i,
               JuMP.@constraint(model,
                                sc * ((b2 - b1) * tau .+
                                      ((a2 - a1) * series + ambiguity * d - e)) <= 0))
    mseries, abar = robust_tail_means(series, ambiguity, wi)
    me = isnothing(wi) ? Statistics.mean(e) : Statistics.mean(e, wi)
    return b1 * tau + a1 * mseries + LinearAlgebra.dot(abar, gu) + me
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the mean of `series` and the mean row of `ambiguity`, under the observation weights `wi`.

The compact form of the robust tail programme and the robust mean loss read them.

# Mathematical definition

```math
\\begin{align}
\\bar{r} &= \\sum_{t=1}^{T} q_{t} \\hat{r}_{t}\\,, \\\\
\\bar{\\boldsymbol{A}} &= \\sum_{t=1}^{T} q_{t} \\boldsymbol{A}_{t}\\,.
\\end{align}
```

Where:

  - ``\\bar{r}``: The mean of the series.
  - ``\\bar{\\boldsymbol{A}}``: The mean row of the ambiguity matrix, ``N \\times 1``.
  - ``q_{t}``: The weight of observation ``t`` over the sum of the observation weights, ``1/T`` when there are none.
  - $(math_dict[:r_hat_rtf])
  - $(math_dict[:A_t_rtf])
  - $(math_dict[:T])
  - $(math_dict[:N])

# Arguments

  - `series`: The per-observation return series.
  - `ambiguity`: The `T × N` matrix the ambiguity ball is measured against.
  - `wi`: The checked observation weights, or `nothing` for none.

# Returns

  - `(mseries, abar)::Tuple`: The mean of the series, and the mean row as a vector.

# Related

  - [`set_dr_conditional_compact_constraints!`](@ref)
  - [`set_robust_mean_loss!`](@ref)
"""
function robust_tail_means(series, ambiguity, ::Nothing)
    return Statistics.mean(series), vec(Statistics.mean(ambiguity; dims = 1))
end
function robust_tail_means(series, ambiguity, wi)
    return Statistics.mean(series, wi), vec(Statistics.mean(ambiguity, wi; dims = 1))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Create the dual vector of one affine piece of the loss, with the two rows of its infinity norm, and return it.

Each piece of the compact form takes one such vector, and the robust mean loss takes one.

# JuMP formulation

## Variables

  - `w`: read, the portfolio weights.
  - `lb`: read, ``\\lambda``, the bound of the norm.
  - `g` (the name in `keys.g`): created, ``\\boldsymbol{\\gamma} \\geq \\boldsymbol{0}``, ``N \\times 1``.

## Constraints

  - `lb` (the name in `keys.lb`): ``s_c \\left(\\boldsymbol{\\gamma} + a \\boldsymbol{w} + \\lambda\\right) \\geq 0``
  - `ub` (the name in `keys.ub`): ``s_c \\left(\\boldsymbol{\\gamma} + a \\boldsymbol{w} - \\lambda\\right) \\leq 0``

The two rows and ``\\boldsymbol{\\gamma} \\geq \\boldsymbol{0}`` give ``\\lambda \\geq 0``.

Where:

  - $(math_dict[:sc_scale])
  - ``a``: The slope of the piece in the series.
  - $(math_dict[:w_port])
  - $(math_dict[:N])

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `a::Number`: The slope of the piece in the series.
  - `w`: The portfolio weight variables, read under the *outer* prefix.
  - `lb`: The variable ``\\lambda``.
  - `keys::NamedTuple`: Bare Model State entry names of the vector `g` and of the rows `lb` and `ub`.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `g`: The dual vector, ``N \\times 1``.

# Related

  - [`set_dr_conditional_compact_constraints!`](@ref)
  - [`set_robust_mean_loss!`](@ref)
"""
function set_robust_tail_piece!(model::JuMP.Model, i::Any, a::Number, w, lb,
                                keys::NamedTuple; prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    g = state_set!(model, prefix, keys.g, i,
                   JuMP.@variable(model, [1:length(w)], lower_bound = 0))
    state_set!(model, prefix, keys.lb, i,
               JuMP.@constraint(model, sc * ((g + a * w) .+ lb) >= 0))
    state_set!(model, prefix, keys.ub, i,
               JuMP.@constraint(model, sc * ((g + a * w) .- lb) <= 0))
    return g
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the worst mean of the linear loss `a * series` over the Wasserstein ball, and return its value.

[`set_dr_conditional_risk_constraints!`](@ref) calls it on the output of [`set_robust_tail_projection!`](@ref). At the significance level one, the loss of a robust tail measure is linear, so this value is the measure. At the level zero, it is the mean term. The programme is the first piece of [`set_dr_conditional_compact_constraints!`](@ref) alone. It has ``N + 1`` variables and ``2N`` rows, and no row for an observation.

# Mathematical definition

```math
\\begin{align}
\\underset{\\mathbb{Q}}{\\sup}\\; \\mathbb{E}_{\\mathbb{Q}}\\left[a \\hat{r}\\right] &= \\begin{cases}
\\underset{\\lambda,\\, \\boldsymbol{\\gamma}}{\\min} & \\varepsilon \\lambda + a \\bar{r} + \\bar{\\boldsymbol{A}}^{\\intercal} \\boldsymbol{\\gamma}\\\\
\\text{s.t.} & \\left\\lVert \\boldsymbol{\\gamma} + a \\boldsymbol{w} \\right\\rVert_{\\infty} \\leq \\lambda\\,,\\quad \\boldsymbol{\\gamma} \\geq \\boldsymbol{0}\\,.
\\end{cases}
\\end{align}
```

At ``\\varepsilon = 0`` the ball holds the sample alone, and the value is ``a \\bar{r}``. The function then creates no entry, because ``\\lambda`` has no cost and no upper bound there.

Where:

  - ``\\mathbb{Q}``: A distribution of the ball on its support.
  - ``a``: The slope of the loss in the series.
  - ``\\varepsilon``: The radius of the ball about the projected sample.
  - ``\\lambda``: The price of the radius, the bound of the infinity norm.
  - ``\\boldsymbol{\\gamma}``: The dual vector of the support, ``N \\times 1``.
  - ``\\bar{r}``, ``\\bar{\\boldsymbol{A}}``: The means that [`robust_tail_means`](@ref) returns.
  - $(math_dict[:w_port])

# JuMP formulation

## Variables

  - `w`: read, the portfolio weights.
  - `lb` (the name in `keys.lb`): created when the radius is positive, ``\\lambda``.
  - `gu` (the name in `keys.gu`): created when the radius is positive, ``\\boldsymbol{\\gamma}``, with the rows `cgu_lb` and `cgu_ub` of [`set_robust_tail_piece!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `a::Number`: The slope of the loss in the series.
  - `radius::Number`: The radius of the ball about the projected sample.
  - `w`: The portfolio weight variables, read under the *outer* prefix.
  - `series`: The per-observation return series, after the projection.
  - `ambiguity`: The `T × N` matrix the ambiguity ball is measured against, with no negative entry.
  - `wi`: The checked observation weights, or `nothing` for none.
  - `keys::NamedTuple`: Bare Model State entry names, read for `lb`, `gu`, `cgu_lb` and `cgu_ub`.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - The worst mean of the loss, an affine expression.

# Related

  - [`set_dr_conditional_risk_constraints!`](@ref)
  - [`set_robust_tail_piece!`](@ref)
  - [`robust_mean_loss`](@ref): the value at fixed weights.
"""
function set_robust_mean_loss!(model::JuMP.Model, i::Any, a::Number, radius::Number, w,
                               series, ambiguity, wi, keys::NamedTuple;
                               prefix::Symbol = Symbol(""))
    mseries, abar = robust_tail_means(series, ambiguity, wi)
    if iszero(radius)
        return JuMP.@expression(model, a * mseries)
    end
    lb = state_set!(model, prefix, keys.lb, i, JuMP.@variable(model))
    gu = set_robust_tail_piece!(model, i, a, w, lb,
                                (; g = keys.gu, lb = keys.cgu_lb, ub = keys.cgu_ub);
                                prefix = prefix)
    return JuMP.@expression(model, radius * lb + a * mseries + LinearAlgebra.dot(abar, gu))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the largest loss that a robust tail measure reads at the significance level zero, and return its variable.

[`set_dr_conditional_risk_constraints!`](@ref) calls it on the output of [`set_robust_tail_projection!`](@ref). At the level zero the tail reads one point of the distribution. The ball moves a vanishing mass of one observation to the corner of its support, where each asset loses all of its value. That move costs no radius. A ball with no radius moves nothing, so the tail reads the sample.

# Mathematical definition

```math
\\begin{align}
\\tau &\\geq \\begin{cases}
\\boldsymbol{A}_{t}^{\\intercal} \\boldsymbol{w} - \\hat{r}_{t} & \\varepsilon > 0\\,, \\\\
-\\hat{r}_{t} & \\varepsilon = 0\\,,
\\end{cases} \\quad \\forall\\, t \\,:\\, q_{t} > 0\\,.
\\end{align}
```

A short position gains with no limit as its asset falls, and loses with no limit as its asset rises. For ``\\varepsilon > 0`` its loss at the level zero is infinite, so the rows of the weights refuse it. [`register_long_only_row!`](@ref) registers those rows, and [`solved_weights`](@ref) takes the tolerance of the solver out of the weights. The rows do not depend on who reads the risk. A measure with `rke = false` and no bound writes them too, so its entry in the model stays an upper bound of its risk.

Where:

  - ``\\tau``: The largest loss.
  - ``\\varepsilon``: The radius of the ball about the projected sample.
  - ``q_{t}``: The weight of observation ``t``.
  - $(math_dict[:A_t_rtf])
  - $(math_dict[:r_hat_rtf])
  - $(math_dict[:w_port])

# JuMP formulation

## Variables

  - `w`: read, the portfolio weights.
  - `tau` (the name in `keys.tau`): created, ``\\tau``.

## Constraints

  - `cw_lb` (the name in `keys.cw_lb`): ``s_c \\boldsymbol{w} \\geq 0``, written when the radius is positive.
  - `ce` (the name in `keys.ce`): ``s_c \\left(\\boldsymbol{A}_{t}^{\\intercal} \\boldsymbol{w} - \\hat{r}_{t} - \\tau\\right) \\leq 0`` when the radius is positive, and ``s_c \\left(\\hat{r}_{t} + \\tau\\right) \\geq 0`` when it is zero. An observation of zero weight has no row.

Where:

  - $(math_dict[:sc_scale])

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `radius::Number`: The radius of the ball about the projected sample.
  - `w`: The portfolio weight variables, read under the *outer* prefix.
  - `series`: The per-observation return series, after the projection.
  - `ambiguity`: The `T × N` matrix the ambiguity ball is measured against, with no negative entry.
  - `wi`: The checked observation weights, or `nothing` for none.
  - `keys::NamedTuple`: Bare Model State entry names, read for `tau`, `ce` and `cw_lb`.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `tau`: The variable of the largest loss.

# Related

  - [`set_dr_conditional_risk_constraints!`](@ref)
  - [`set_robust_mean_loss!`](@ref)
  - [`register_long_only_row!`](@ref)
  - [`set_worst_loss_constraints!`](@ref): the largest loss of the measures with no ball.
  - [`robust_worst_case_value`](@ref): the value at fixed weights.
"""
function set_robust_worst_loss!(model::JuMP.Model, i::Any, radius::Number, w, series,
                                ambiguity, wi, keys::NamedTuple;
                                prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    rows = positive_weight_rows(wi, length(series))
    y = view(series, rows)
    tau = state_set!(model, prefix, keys.tau, i, JuMP.@variable(model))
    if iszero(radius)
        state_set!(model, prefix, keys.ce, i, JuMP.@constraint(model, sc * (y .+ tau) >= 0))
        return tau
    end
    A = view(ambiguity, rows, :)
    state_set!(model, prefix, keys.cw_lb, i, JuMP.@constraint(model, sc * w >= 0))
    register_long_only_row!(model, w)
    state_set!(model, prefix, keys.ce, i,
               JuMP.@constraint(model, sc * ((A * w - y) .- tau) <= 0))
    return tau
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the robust conditional programme for a ball of no width, and return its value.

[`set_dr_conditional_risk_constraints!`](@ref) calls it when the radius is zero. The ball then holds the empirical measure alone, so the value is the mean loss plus `l` times the conditional risk of `series`. The programme is that of [`set_dr_conditional_compact_constraints!`](@ref) with ``\\boldsymbol{\\gamma}_{1} = \\boldsymbol{\\gamma}_{2} = \\boldsymbol{0}`` and no norm bound. A bound of cost zero can grow with no limit. An interior-point solver can fail on the full form, because the dual has no interior.

# JuMP formulation

## Variables

  - `tau`: read, ``\\tau``.
  - `e` (the name in `keys.e`): created, ``\\boldsymbol{e} \\geq \\boldsymbol{0}``, ``T \\times 1``.

## Constraints

  - `ce` (the name in `keys.ce`): ``s_c \\left((b_{2} - b_{1}) \\tau + (a_{2} - a_{1}) \\hat{r}_{t} - e_{t}\\right) \\leq 0``, ``t = 1, \\ldots, T``

Where:

  - $(math_dict[:sc_scale])
  - ``a_{k}``, ``b_{k}``: The coefficients of piece ``k`` that [`robust_tail_pieces`](@ref) returns.
  - ``\\hat{r}_{t}``: Entry ``t`` of `series`.
  - $(math_dict[:T])

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::AbstractRiskMeasure`: The robust conditional risk measure, read for `alpha` and `l`.
  - `series`: The per-observation return series, after the projection of [`set_robust_tail_projection!`](@ref).
  - `wi`: The checked observation weights, or `nothing` for none.
  - `tau`: The variable ``\\tau``.
  - `keys::NamedTuple`: Bare Model State entry names, read for `e` and `ce`.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - The value ``b_{1} \\tau + a_{1} \\bar{r} + \\bar{e}``, where a bar is the mean over the observations, weighted by `wi` when it holds weights.

# Related

  - [`set_dr_conditional_risk_constraints!`](@ref)
  - [`set_dr_conditional_compact_constraints!`](@ref)
  - [`robust_tail_pieces`](@ref)
"""
function set_dr_conditional_empirical_constraints!(model::JuMP.Model, i::Any,
                                                   r::AbstractRiskMeasure, series, wi, tau,
                                                   keys::NamedTuple;
                                                   prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    a1, b1, a2, b2 = robust_tail_pieces(r)
    e = state_set!(model, prefix, keys.e, i,
                   JuMP.@variable(model, [1:length(series)], lower_bound = 0))
    state_set!(model, prefix, keys.ce, i,
               JuMP.@constraint(model,
                                sc * ((b2 - b1) * tau .+ ((a2 - a1) * series - e)) <= 0))
    mseries, me = if isnothing(wi)
        Statistics.mean(series), Statistics.mean(e)
    else
        Statistics.mean(series, wi), Statistics.mean(e, wi)
    end
    return JuMP.@expression(model, b1 * tau + a1 * mseries + me)
end
"""
    set_robust_tail_difference!(model::JuMP.Model, i::Any, alg::AbstractRobustTailFormulation,
                                gu::AbstractVector, gv::AbstractVector, keys::NamedTuple;
                                prefix::Symbol = Symbol(""))

Register the entries of the formulation `alg` in `model`, and return the difference of the dual vectors.

The exceedance rows of the compact robust tail form multiply the returned vector by the ambiguity matrix.

[`set_dr_conditional_compact_constraints!`](@ref) calls it once for each measure, after it writes the rows of the two dual vectors. The vector equals ``\\boldsymbol{\\gamma}_{2} - \\boldsymbol{\\gamma}_{1}`` at each feasible point, so each formulation gives the same optimal value.

# JuMP formulation

## Variables

  - `gu`, `gv`: read, ``\\boldsymbol{\\gamma}_{1}`` and ``\\boldsymbol{\\gamma}_{2}``.
  - `gd` (the name in `keys.gd`): created by [`AuxiliaryDifferenceRobustTail`](@ref) only, the free vector ``\\boldsymbol{d}``, ``N \\times 1``.

## Constraints

  - `cgd` (the name in `keys.cgd`): written by [`AuxiliaryDifferenceRobustTail`](@ref) only, ``s_c \\left(\\boldsymbol{d} - \\boldsymbol{\\gamma}_{2} + \\boldsymbol{\\gamma}_{1}\\right) = 0``.

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:gamma_rtf])
  - ``\\boldsymbol{d}``: The free vector of the difference, ``N \\times 1``.

[`InlineDifferenceRobustTail`](@ref) creates no entry, and it returns the difference ``\\boldsymbol{\\gamma}_{2} - \\boldsymbol{\\gamma}_{1}`` itself.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `alg::AbstractRobustTailFormulation`: The formulation of the difference.
  - `gu::AbstractVector`: The dual vector ``\\boldsymbol{\\gamma}_{1}``, ``N \\times 1``.
  - `gv::AbstractVector`: The dual vector ``\\boldsymbol{\\gamma}_{2}``, ``N \\times 1``.
  - `keys::NamedTuple`: Bare Model State entry names, read for `gd` and `cgd`.
  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `d::AbstractVector`: The ``N`` JuMP expressions or variables that the exceedance rows multiply by the ambiguity matrix.

# Related

  - [`AbstractRobustTailFormulation`](@ref)
  - [`InlineDifferenceRobustTail`](@ref)
  - [`AuxiliaryDifferenceRobustTail`](@ref)
  - [`set_dr_conditional_compact_constraints!`](@ref)
"""
function set_robust_tail_difference!(::JuMP.Model, ::Any, ::InlineDifferenceRobustTail,
                                     gu::AbstractVector, gv::AbstractVector, ::NamedTuple;
                                     prefix::Symbol = Symbol(""))
    return gv - gu
end
function set_robust_tail_difference!(model::JuMP.Model, i::Any,
                                     ::AuxiliaryDifferenceRobustTail, gu::AbstractVector,
                                     gv::AbstractVector, keys::NamedTuple;
                                     prefix::Symbol = Symbol(""))
    sc = get_constraint_scale(model)
    d = state_set!(model, prefix, keys.gd, i, JuMP.@variable(model, [1:length(gu)]))
    state_set!(model, prefix, keys.cgd, i, JuMP.@constraint(model, sc * (d - gv + gu) == 0))
    return d
end
function range_risk_key(::DistributionallyRobustConditionalValueatRiskRange)
    return :drcvar_range_risk_
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add JuMP risk constraints for `ConditionalDrawdownatRisk` (CDaR) to `model`.

Selects the negated drawdown path with [`risk_series`](@ref) and delegates to
[`set_conditional_risk_constraints!`](@ref). CDaR and CVaR are one Rockafellar-Uryasev
linearisation over two different series, so only the series and the Model State entry names
differ. The scalar variable is the drawdown at risk rather than the value at risk.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::ConditionalDrawdownatRisk`: The CDaR risk measure.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Keyword arguments

  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk`: The CDaR risk expression added to the model.

# Related

  - [`ConditionalDrawdownatRisk`](@ref)
  - [`set_conditional_risk_constraints!`](@ref)
  - [`DrawdownRiskSeries`](@ref)
  - [`risk_series`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any, r::ConditionalDrawdownatRisk,
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               prefix::Symbol = Symbol(""), kwargs...)
    series, T = risk_series(model, DrawdownRiskSeries(), pr; prefix = prefix)
    return set_conditional_risk_constraints!(model, i, r, opt, pr, series, T,
                                             (; var = :dar_, z = :z_cdar_,
                                              risk = :cdar_risk_, exceedance = :ccdar_);
                                             prefix = prefix)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Add JuMP risk constraints for `DistributionallyRobustConditionalDrawdownatRisk`
(DR-CDaR) to `model`.

Selects the negated drawdown path with [`risk_series`](@ref), builds the drawdowns-plus-one
matrix the transport cost is measured against, and delegates to
[`set_dr_conditional_risk_constraints!`](@ref). DR-CDaR and DR-CVaR are one ambiguity-ball
programme over two different series.

# Arguments

  - $(arg_dict[:model])
  - $(arg_dict[:ci])
  - `r::DistributionallyRobustConditionalDrawdownatRisk`: The DR-CDaR risk measure.
  - $(arg_dict[:opt_rjumpe])
  - $(arg_dict[:pr_X])

# Keyword arguments

  - `prefix::Symbol`: Model State namespace (default: empty, i.e. the bare key).

# Returns

  - `risk`: The DR-CDaR risk expression added to the model.

# Related

  - [`DistributionallyRobustConditionalDrawdownatRisk`](@ref)
  - [`set_dr_conditional_risk_constraints!`](@ref)
  - [`DrawdownRiskSeries`](@ref)
  - [`risk_series`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function set_risk_constraints!(model::JuMP.Model, i::Any,
                               r::DistributionallyRobustConditionalDrawdownatRisk,
                               opt::RiskConstraintOwner, pr::AbstractPriorResult, args...;
                               prefix::Symbol = Symbol(""), kwargs...)
    w = get_w(model, prefix)
    series, _ = risk_series(model, DrawdownRiskSeries(), pr; prefix = prefix)
    ambiguity = set_portfolio_drawdowns_plus_one!(model, pr.X; prefix = prefix)
    return set_dr_conditional_risk_constraints!(model, i, r, opt, pr, w, series, ambiguity,
                                                (; lb = :lb_drcdar_, tau = :tau_drcdar_,
                                                 pa = :pa_drcdar_, ps = :ps_drcdar_,
                                                 gu = :gu_drcdar_, gv = :gv_drcdar_,
                                                 gd = :gd_drcdar_, cgd = :cgd_drcdar_,
                                                 e = :e_drcdar_, cgu_lb = :cgu_drcdar_lb_,
                                                 cgu_ub = :cgu_drcdar_ub_,
                                                 cgv_lb = :cgv_drcdar_lb_,
                                                 cgv_ub = :cgv_drcdar_ub_, ce = :ce_drcdar_,
                                                 cw_lb = :cw_drcdar_lb_,
                                                 risk = :drcdar_risk_); prefix = prefix)
end
public set_robust_tail_difference!
