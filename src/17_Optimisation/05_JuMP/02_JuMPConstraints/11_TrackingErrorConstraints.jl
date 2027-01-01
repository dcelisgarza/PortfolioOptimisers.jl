"""
    set_tracking_error_constraints!(model::JuMP.Model, pr::Option{<:AbstractPriorResult}, ::Nothing, args...; kwargs...)
    set_tracking_error_constraints!(model::JuMP.Model, pr::AbstractPriorResult, tres::Tr_VecTr, args...; kwargs...)
    set_tracking_error_constraints!(model::JuMP.Model, i::Integer, pr::AbstractPriorResult, tr, args...; prefix::Symbol = Symbol(""), kwargs...)

Add tracking error constraints to the JuMP optimisation model.

The method on `tres = nothing` adds no row. A tracking error whose type or norm has no method is a `MethodError`. The methods on one tracking error dispatch on the tracking algorithm type:

  - [`L1Norm`](@ref): Enforces `‖net_X - wb * k‖₁ ≤ err * (T - ddof)` via NormOneCone.
  - [`L2Norm`](@ref): Enforces a scaled L2 norm via SecondOrderCone.
  - [`SquaredL2Norm`](@ref): The same cone, with the bound square-rooted, because `err` bounds the *squared* error that [`norm_error`](@ref) reports.
  - [`LpNorm`](@ref): Enforces a scaled Lp norm via power cone.
  - [`LInfNorm`](@ref): Enforces `‖net_X - wb * k‖_∞ ≤ err` via NormInfinityCone.
  - [`IndependentVariableTracking`](@ref): Substitutes `w - wb` for `w` and builds the chosen risk. `err` bounds the expression that the bound of that risk acts on, [`set_tracked_risk_constraints!`](@ref), which has degree one in the weights.
  - [`DependentVariableTracking`](@ref): Constrains the difference between portfolio risk and benchmark risk, with the portfolio risk stated at degree one, [`set_degree_one_tracked_risk!`](@ref). The inner build reads the lifted matrix of the head's weights, [`weights_prefix`](@ref). The bound holds from above only, ``R(\\boldsymbol{w}) \\leq R(\\boldsymbol{w}_b) + \\mathrm{err}``, for every inner measure whose model is an upper bound on the risk, as [`DependentVariableTracking`](@ref) states. A portfolio whose risk is below the benchmark risk by more than `err` also satisfies it.

The bound row of each risk-based method divides by the [`bound_scale`](@ref) of its bound, as the row of [`set_risk_upper_bound!`](@ref) does, so a solver resolves a small bound.

A tracked risk that reads the moments and the scenarios of a prior with a horizon takes its moments over one period, with [`joint_period_inputs`](@ref). `err` then bounds a risk over one period.

The collection method iterates over all tracking errors in `tres`.

# Mathematical definition

```math
\\begin{align}
t_{tr} &\\geq \\lVert \\mathbf{X}\\boldsymbol{w} - \\boldsymbol{b} k \\rVert_p \\cdot c_p^{-1}\\,, \\\\
t_{tr} &\\leq \\mathrm{err} \\cdot k\\,.
\\end{align}
```

Where:

  - ``t_{tr}``: Auxiliary tracking error scalar variable.
  - ``\\mathbf{X}``: Asset returns matrix (``T \\times N``).
  - $(math_dict[:w_port])
  - ``\\boldsymbol{b}``: Benchmark return vector.
  - $(math_dict[:k_budget])
  - $(math_dict[:p_norm_order])
  - ``c_p``: Norm-specific scaling factor, [`norm_factor`](@ref) of the norm (``T - d``, ``\\sqrt{T - d}``, ``1``, etc.).
  - ``\\mathrm{err}``: Tracking error tolerance.

# Arguments

  - $(arg_dict[:model])
  - `i::Integer`: Constraint index for generating unique variable and constraint names.
  - `pr::AbstractPriorResult`: Prior result providing the return matrix `X`.
  - `tr`: Tracking error specification.
  - `tres`: One tracking error, a vector of them, or `nothing`.
  - `opt`: The [`RiskConstraintOwner`](@ref) whose programme the constraint joins, read by the risk-based variants for the solver a Deferred Quantity is resolved against ([`risk_constraint_solver`](@ref)).
  - $(arg_dict[:pl_opt])
  - $(arg_dict[:fees_opt])
  - `prefix::Symbol`: The Model State namespace the entries are registered under, `Symbol("")` for a head's own, so a programme Allocation Set's tracking error joins a leader's model beside the head's own under the namespace of its block, `blk_2_`. The net returns `X w` are formed under the same prefix, over the rows of `pr` and their count.

# Returns

  - `nothing`.

# Related

  - [`TrackingError`](@ref)
  - [`RiskTrackingError`](@ref)
  - [`set_tracked_risk_constraints!`](@ref)
  - [`set_degree_one_tracked_risk!`](@ref)
  - [`bound_scale`](@ref)
  - [`L1Norm`](@ref)
  - [`L2Norm`](@ref)
  - [`LpNorm`](@ref)
  - [`LInfNorm`](@ref)
"""
function set_tracking_error_constraints!(::JuMP.Model, ::Option{<:AbstractPriorResult},
                                         ::Nothing, args...; kwargs...)
    return nothing
end
function set_tracking_error_constraints!(model::JuMP.Model, i::Integer,
                                         pr::AbstractPriorResult,
                                         tr::TrackingError{<:Any, <:Any, <:L1Norm}, args...;
                                         prefix::Symbol = Symbol(""), kwargs...)
    X = pr.X
    k = get_k(model)
    sc = get_constraint_scale(model)
    net_X = set_net_portfolio_returns!(model, X; prefix = prefix)
    wb = tracking_benchmark(tr.tr, X)
    err = tr.err
    T = size(X, 1)
    f = err * norm_factor(tr.norm, T)
    t_tr = state_set!(model, prefix, :t_tr_, i, JuMP.@variable(model))
    tr = state_set!(model, prefix, :tr_, i,
                    JuMP.@expression(model,
                                     net_X -
                                     tracking_benchmark_expression(model, wb, prefix)))
    state_set!(model, prefix, :ctr_noc_, i,
               JuMP.@constraint(model, [sc * t_tr; sc * tr] in JuMP.MOI.NormOneCone(1 + T)))
    state_set!(model, prefix, :ctr_, i, JuMP.@constraint(model, sc * (t_tr - f * k) <= 0))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Convert a [`TrackingError`](@ref) tolerance into the bound on the second-order cone variable.

Both norms share one cone, which bounds ``\\lVert \\mathbf{X}\\boldsymbol{w} - \\boldsymbol{b}k \\rVert_2``. They do not share the quantity that `err` bounds. [`norm_error`](@ref) divides that norm by ``\\sqrt{T - d}`` for an [`L2Norm`](@ref) and squares it before dividing by ``T - d`` for a [`SquaredL2Norm`](@ref), so the second bound is square-rooted here to keep the model, the functor and `set_risk_constraints!` in agreement.

# Arguments

  - `f`: The [`AbstractNormError`](@ref) the tracking error carries.
  - `err::Number`: Tracking error tolerance.
  - `T::Integer`: Number of observations.

# Returns

  - `f::Number`: Upper bound on the cone variable, before the budget scaling by ``k``.

# Related

  - [`set_tracking_error_constraints!`](@ref)
  - [`TrackingError`](@ref)
  - [`norm_error`](@ref)
  - [`L2Norm`](@ref)
  - [`SquaredL2Norm`](@ref)
"""
function tracking_error_soc_factor(f::L2Norm, err::Number, T::Integer)
    return err * norm_factor(f, T)
end
function tracking_error_soc_factor(f::SquaredL2Norm, err::Number, T::Integer)
    return sqrt(err * norm_factor(f, T))
end
function set_tracking_error_constraints!(model::JuMP.Model, i::Integer,
                                         pr::AbstractPriorResult,
                                         tr::TrackingError{<:Any, <:Any,
                                                           <:Union{L2Norm, SquaredL2Norm}},
                                         args...; prefix::Symbol = Symbol(""), kwargs...)
    X = pr.X
    k = get_k(model)
    sc = get_constraint_scale(model)
    net_X = set_net_portfolio_returns!(model, X; prefix = prefix)
    wb = tracking_benchmark(tr.tr, X)
    err = tr.err
    f = tracking_error_soc_factor(tr.norm, err, size(X, 1))
    t_tr = state_set!(model, prefix, :t_tr_, i, JuMP.@variable(model))
    tr = state_set!(model, prefix, :tr_, i,
                    JuMP.@expression(model,
                                     net_X -
                                     tracking_benchmark_expression(model, wb, prefix)))
    state_set!(model, prefix, :ctr_soc_, i,
               JuMP.@constraint(model, [sc * t_tr; sc * tr] in JuMP.SecondOrderCone()))
    state_set!(model, prefix, :ctr_, i, JuMP.@constraint(model, sc * (t_tr - f * k) <= 0))
    return nothing
end
function set_tracking_error_constraints!(model::JuMP.Model, i::Integer,
                                         pr::AbstractPriorResult,
                                         tr::TrackingError{<:Any, <:Any, <:LpNorm}, args...;
                                         prefix::Symbol = Symbol(""), kwargs...)
    @argcheck(tr.norm.p > 1,
              DomainError(tr.norm.p,
                          "`LpNorm.p` is $(tr.norm.p), and the tracking error is the `p`-norm of the deviation, which the model states with a power cone of exponent `1 / p`, so `1 < p` must hold. State a value greater than `1`."))
    X = pr.X
    k = get_k(model)
    sc = get_constraint_scale(model)
    net_X = set_net_portfolio_returns!(model, X; prefix = prefix)
    wb = tracking_benchmark(tr.tr, X)
    T = size(X, 1)
    err = tr.err
    p_inv = inv(tr.norm.p)
    f = err * norm_factor(tr.norm, T)
    t_tr = state_set!(model, prefix, :t_tr_, i, JuMP.@variable(model))
    r_tr = state_set!(model, prefix, :r_tr_, i, JuMP.@variable(model, [1:T]))
    tr = state_set!(model, prefix, :tr_, i,
                    JuMP.@expression(model,
                                     net_X -
                                     tracking_benchmark_expression(model, wb, prefix)))
    state_set!(model, prefix, :ctr_pnorm_, i,
               JuMP.@constraint(model, [i = 1:T],
                                [sc * r_tr[i], sc * t_tr, sc * tr[i]] in
                                JuMP.MOI.PowerCone(p_inv)))
    state_set!(model, prefix, :cstr_, i,
               JuMP.@constraint(model, sc * (sum(r_tr) - t_tr) == 0))
    state_set!(model, prefix, :ctr_, i, JuMP.@constraint(model, sc * (t_tr - f * k) <= 0))
    return nothing
end
function set_tracking_error_constraints!(model::JuMP.Model, i::Integer,
                                         pr::AbstractPriorResult,
                                         tr::TrackingError{<:Any, <:Any, <:LInfNorm},
                                         args...; prefix::Symbol = Symbol(""), kwargs...)
    X = pr.X
    k = get_k(model)
    sc = get_constraint_scale(model)
    net_X = set_net_portfolio_returns!(model, X; prefix = prefix)
    wb = tracking_benchmark(tr.tr, X)
    T = size(X, 1)
    err = tr.err
    f = err * norm_factor(tr.norm, T)
    t_tr = state_set!(model, prefix, :t_tr_, i, JuMP.@variable(model))
    tr = state_set!(model, prefix, :tr_, i,
                    JuMP.@expression(model,
                                     net_X -
                                     tracking_benchmark_expression(model, wb, prefix)))
    state_set!(model, prefix, :ctr_infnorm_, i,
               JuMP.@constraint(model,
                                [sc * t_tr
                                 sc * tr] in JuMP.MOI.NormInfinityCone(1 + T)))
    state_set!(model, prefix, :ctr_, i, JuMP.@constraint(model, sc * (t_tr - f * k) <= 0))
    return nothing
end
function set_tracking_error_constraints!(model::JuMP.Model, i::Integer,
                                         pr::AbstractPriorResult,
                                         tr::RiskTrackingError{<:Any, <:Any, <:Any,
                                                               <:IndependentVariableTracking},
                                         opt::Union{AbstractJuMPOptimisationEstimator,
                                                    ProgrammeBlockOwner},
                                         pl::Option{<:PlC_VecPlC}, fees::Option{<:Fees},
                                         args...; prefix::Symbol = Symbol(""), kwargs...)
    r, pr = joint_period_inputs(pr, tr.r)
    r = resolve_deferred_quantities(r, pr, risk_constraint_solver(opt))
    assert_declared_calibration_resolver(r)
    wb = tr.tr.w
    err = tr.err
    w = get_w(model, prefix)
    k = get_k(model)
    sc = get_constraint_scale(model)
    tprefix = nested_prefix(prefix, :tr_ir_, i)
    state_set!(model, tprefix, :w, JuMP.@expression(model, w - wb * k))
    ask = TrackedRiskBound(tprefix, false, err, false)
    _, expr, map = set_tracked_risk_constraints!(model, r, ask, opt, pr, pl, fees, args...;
                                                 kwargs...)
    ub = variance_risk_bounds_val(map, err)
    state_set!(model, prefix, :cter_, i,
               JuMP.@constraint(model, sc * (expr - ub * k) / bound_scale(ub) <= 0))
    return nothing
end
function set_tracking_error_constraints!(model::JuMP.Model, i::Integer,
                                         pr::AbstractPriorResult,
                                         tr::RiskTrackingError{<:Any, <:Any, <:Any,
                                                               <:DependentVariableTracking},
                                         opt::Union{AbstractJuMPOptimisationEstimator,
                                                    ProgrammeBlockOwner},
                                         pl::Option{<:PlC_VecPlC}, fees::Option{<:Fees},
                                         args...; prefix::Symbol = Symbol(""), kwargs...)
    ri, pr = joint_period_inputs(pr, tr.r)
    ri = resolve_deferred_quantities(ri, pr, risk_constraint_solver(opt))
    assert_declared_calibration_resolver(ri)
    wb = tr.tr.w
    err = tr.err
    rb = tracked_benchmark_risk(ri, wb, opt, pr, fees)
    k = get_k(model)
    sc = get_constraint_scale(model)
    tr_dr = state_set!(model, prefix, :tr_dr_, i, JuMP.@variable(model))
    tprefix = nested_prefix(prefix, :tr_dr_, i)
    state_set!(model, tprefix, :w, get_w(model, prefix))
    state_set!(model, tprefix, :w_owner, weights_prefix(model, prefix))
    ask = TrackedRiskBound(tprefix, false, rb, true)
    _, expr, map = set_tracked_risk_constraints!(model, ri, ask, opt, pr, pl, fees, args...;
                                                 kwargs...)
    risk_expr, m = set_degree_one_tracked_risk!(model, map.bound, expr, map, rb;
                                                prefix = tprefix)
    # The risk difference is its own entry name. It was `Symbol(key, i)` — the *composed*
    # key with the index appended a second time — which put entry 1 at `:tr_dr_11`, the
    # key `tr_dr` itself takes at entry 11.
    dr = state_set!(model, prefix, :tr_dr_diff_, i,
                    JuMP.@expression(model, risk_expr - rb * k))
    state_set!(model, prefix, :cter_noc_, i,
               JuMP.@constraint(model,
                                [sc * tr_dr / m
                                 sc * dr / m] in JuMP.MOI.NormOneCone(2)))
    state_set!(model, prefix, :cter_, i,
               JuMP.@constraint(model, sc * (tr_dr - err * k) / bound_scale(err) <= 0))
    return nothing
end
"""
    tracking_benchmark_expression(model::JuMP.Model, b::VecNum, prefix::Symbol)
    tracking_benchmark_expression(model::JuMP.Model, B::MatNum, prefix::Symbol)

Return the benchmark return series that a tracking constraint subtracts from the net portfolio returns.

The model states the weights scaled by the budget variable ``k``, so both forms carry that scale and stay linear in the weights.

  - A series is fixed, so it scales with the budget variable: ``\\boldsymbol{b}k``.
  - A matrix holds one benchmark per asset, the bound benchmark of a [`DataBenchmarkTracking`](@ref), so the series is ``\\mathbf{B}\\boldsymbol{w}`` on the weights of the model under `prefix`. These are the weights of the net portfolio returns under the same `prefix`, and they carry the scale already.

# Arguments

  - $(arg_dict[:model])
  - `b`, `B`: The benchmark that [`tracking_benchmark`](@ref) returns.
  - `prefix::Symbol`: The Model State namespace of the weights.

# Returns

  - The benchmark return series, a vector of affine expressions with one entry per row.

# Related

  - [`set_tracking_error_constraints!`](@ref)
  - [`DataBenchmarkTracking`](@ref)
  - [`collapse_benchmark`](@ref): The same rule on a numeric weight vector.
"""
function tracking_benchmark_expression(model::JuMP.Model, b::VecNum, ::Symbol)
    return b * get_k(model)
end
function tracking_benchmark_expression(model::JuMP.Model, B::MatNum, prefix::Symbol)
    return B * get_w(model, prefix)
end
function set_tracking_error_constraints!(model::JuMP.Model, pr::AbstractPriorResult,
                                         tres::Tr_VecTr, args...; kwargs...)
    for (i, tr) in enumerate(tres)
        set_tracking_error_constraints!(model, i, pr, tr, args...; kwargs...)
    end
    return nothing
end
