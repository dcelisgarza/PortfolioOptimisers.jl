"""
    compute_risk_ubs(model::JuMP.Model, noc::NearOptimalCentring{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:ConstrainedNearOptimalCentring}, pr::AbstractPriorResult, fees::Option{<:Fees}, min_risk_w::VecNum, max_return_w::VecNum, args...)

Compute risk upper bounds for a constrained `NearOptimalCentring` frontier sweep.

Identifies risk frontier entries that are not yet resolved (i.e. not concrete weight vectors) and rebuilds them using the minimum and maximum portfolio weights.

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model containing `risk_frontier`.
  - `noc::NearOptimalCentring{..., <:ConstrainedNearOptimalCentring}`: Constrained Near Optimal Centering optimiser.
  - `pr::AbstractPriorResult`: Prior result with asset moments.
  - `fees::Option{<:Fees}`: Optional fees configuration.
  - `min_risk_w::VecNum`: Minimum-risk portfolio weights.
  - `max_return_w::VecNum`: Maximum-risk (maximum-return) portfolio weights.

# Returns

  - Updated risk frontier vector of `(keys, vals)` pairs.

# Related

  - [`compute_risk_ubs`](@ref)
  - [`NearOptimalCentring`](@ref)
  - [`solve_noc!`](@ref)
  - [`unresolved_risk_frontier`](@ref)
"""
function compute_risk_ubs(model::JuMP.Model,
                          noc::NearOptimalCentring{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                                   <:Any, <:Any, <:Any, <:Any,
                                                   <:ConstrainedNearOptimalCentring},
                          pr::AbstractPriorResult, fees::Option{<:Fees}, min_risk_w::VecNum,
                          max_return_w::VecNum, args...)
    risk_frontier, idx = unresolved_risk_frontier(model)
    if isempty(idx)
        return risk_frontier
    end
    return rebuild_risk_frontier(noc, pr, fees, risk_frontier, min_risk_w, max_return_w,
                                 idx, args...)
end
function solve_noc!(noc::NearOptimalCentring{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                             <:Any, <:Any, <:Any, <:Any,
                                             <:ConstrainedNearOptimalCentring},
                    model::JuMP.Model, rk_opts::VecNum, rt_opts::VecNum, s_rk::Number,
                    s_rt::Number, opt::AbstractBaseJuMPOptimisationEstimator,
                    attrs::ResolvedJuMPOptimiser, ::Any, ::Any, ::Any, min_risk_w::VecNum,
                    max_return_w::VecNum, ::Val{false}, ::Val{true}, args...)
    risk_frontier = compute_risk_ubs(model, noc, opt.pe, opt.fees, min_risk_w, max_return_w,
                                     args...)
    risk_axis = set_risk_frontier_parameters!(model, risk_frontier)
    p_rk, p_rt, rk_units, rt_units = set_noc_anchor_parameters!(model, noc, attrs, rk_opts,
                                                                rt_opts, s_rk, s_rt)
    return frontier_sweep!(model, noc, frontier_sweep_axes(nothing, risk_axis),
                           i -> set_noc_anchor!(p_rk, p_rt, rk_units, rt_units, i))
end
function solve_noc!(noc::NearOptimalCentring{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                             <:Any, <:Any, <:Any, <:Any,
                                             <:ConstrainedNearOptimalCentring},
                    model::JuMP.Model, rk_opts::VecNum, rt_opts::VecNum, s_rk::Number,
                    s_rt::Number, opt::AbstractBaseJuMPOptimisationEstimator,
                    attrs::ResolvedJuMPOptimiser, ::Any, ::Any, rt_ends::Option{<:VecPair},
                    min_risk_w::VecNum, max_return_w::VecNum, ::Val{true}, ::Val{true},
                    args...)
    ret_frontier = compute_ret_lbs(shared_get(model, :ret_frontier), rt_ends)
    risk_frontier = compute_risk_ubs(model, noc, opt.pe, opt.fees, min_risk_w, max_return_w,
                                     args...)
    risk_axis = set_risk_frontier_parameters!(model, risk_frontier)
    ret_axis = set_ret_frontier_parameters!(model, ret_frontier)
    p_rk, p_rt, rk_units, rt_units = set_noc_anchor_parameters!(model, noc, attrs, rk_opts,
                                                                rt_opts, s_rk, s_rt)
    return frontier_sweep!(model, noc, frontier_sweep_axes(ret_axis, risk_axis),
                           i -> set_noc_anchor!(p_rk, p_rt, rk_units, rt_units, i))
end
"""
    get_overall_retcode(min_risk_w_retcode::AbstractOptimisationReturnCode, opt_w_retcode::AbstractOptimisationReturnCode, max_return_w_retcode::AbstractOptimisationReturnCode, noc_retcode::AbstractOptimisationReturnCode)
    get_overall_retcode(min_risk_w_retcode::AbstractOptimisationReturnCode, opt_w_retcode::OptRetCode_VecOptRetCode, max_return_w_retcode::AbstractOptimisationReturnCode, noc_retcode::VecOptRetCode)

Combine the return codes of the three anchors and of the centring solve into the return code of a [`NearOptimalCentring`](@ref).

A frontier sweep solves the centring once for each point, so it has one combined code for each point. The anchor of `obj` can have one code for each point too. The anchors of minimum risk and of maximum return have one code, which stands for every point.

# Algorithm

 1. For one centring solve, write one line of `msg` for each code that is an [`OptimisationFailure`](@ref), in the order `min_risk_w_retcode`, `opt_w_retcode`, `max_return_w_retcode`, `noc_retcode`.
 2. Return an [`OptimisationSuccess`](@ref) when `msg` is empty. Otherwise warn, and return an [`OptimisationFailure`](@ref) whose `res` is `(; msg, min_risk_w_retcode, opt_w_retcode, max_return_w_retcode, noc_retcode)`. Each return code keeps its own diagnostics.
 3. For a sweep, do steps 1 and 2 for each point, on the code of the point that [`member_retcode`](@ref) reads.

# Arguments

  - `min_risk_w_retcode`: Return code of the sub-problem of minimum risk.
  - `opt_w_retcode`: Return code of the sub-problem of the objective, or one for each point of a frontier sweep.
  - `max_return_w_retcode`: Return code of the sub-problem of maximum return.
  - `noc_retcode`: Return code of the centring solve, or one for each point of a frontier sweep.

# Returns

  - `retcode::OptRetCode_VecOptRetCode`: The combined return code, or one for each point of a frontier sweep.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`member_retcode`](@ref)
"""
function get_overall_retcode(min_risk_w_retcode::AbstractOptimisationReturnCode,
                             opt_w_retcode::AbstractOptimisationReturnCode,
                             max_return_w_retcode::AbstractOptimisationReturnCode,
                             noc_retcode::AbstractOptimisationReturnCode)
    msg = ""
    if isa(min_risk_w_retcode, OptimisationFailure)
        msg *= "min_risk_w_retcode failed.\n"
    end
    if isa(opt_w_retcode, OptimisationFailure)
        msg *= "opt_w_retcode failed.\n"
    end
    if isa(max_return_w_retcode, OptimisationFailure)
        msg *= "max_return_w_retcode failed.\n"
    end
    if isa(noc_retcode, OptimisationFailure)
        msg *= "noc_retcode failed."
    end
    return if isempty(msg)
        OptimisationSuccess()
    else
        @warn("Failed to solve optimisation problem. Check `retcode.res` for details.",
              maxlog = log_limit(:warn), _id = @log_id())
        OptimisationFailure(;
                            res = (; msg = msg, min_risk_w_retcode = min_risk_w_retcode,
                                   opt_w_retcode = opt_w_retcode,
                                   max_return_w_retcode = max_return_w_retcode,
                                   noc_retcode = noc_retcode))
    end
end
function get_overall_retcode(min_risk_w_retcode::AbstractOptimisationReturnCode,
                             opt_w_retcode::OptRetCode_VecOptRetCode,
                             max_return_w_retcode::AbstractOptimisationReturnCode,
                             noc_retcode::VecOptRetCode)
    return AbstractOptimisationReturnCode[get_overall_retcode(min_risk_w_retcode,
                                                              member_retcode(opt_w_retcode,
                                                                             i),
                                                              max_return_w_retcode, rc)
                                          for (i, rc) in pairs(noc_retcode)]
end
"""
    assemble_near_optimal_centring_model!(alg, model, noc, setup, rd; blocks = ())

Run the model-assembly middle of the Near Optimal Centering variant `alg`.

The two variants share a head and a Result, and differ only in the middle and in the solve.
This is the middle. [`ConstrainedNearOptimalCentring`](@ref) delegates to the shared
[`assemble_jump_model!`](@ref), whose block builder adds every block, the weight bounds and the
budgets among them.
[`UnconstrainedNearOptimalCentring`](@ref) adds the weight bounds and the budgets of `opt`
with [`set_weight_constraints!`](@ref), and the weight bounds and the budgets of each block
after the first with [`set_block_weight_constraints!`](@ref). It adds no other row of a block.
It then runs the four steps of that sequence it needs —
non-fixed fees, risk, scalarisation, return — and then the same
[`assert_frontier_sweep_cap`](@ref) tail.

[`set_non_fixed_fees!`](@ref) runs before the risk build, as it does in
[`assemble_jump_model!`](@ref). It is what makes the model's return expression net of fees,
and the barrier compares that expression against the `noc_rt` target, which
[`near_optimal_centring_setup`](@ref) computes net of fees as well.
A fixed fee still does not apply: it needs the cardinality binaries `set_mip_constraints!`
produces, and that builder belongs to the middle this variant does not run.

[`UnconstrainedNearOptimalCentring`](@ref) lists every `opt` setting the resulting model
reads and every setting it does not.

The unconstrained variant reads `setup.opt`, which
[`near_optimal_centring_setup`](@ref) has already replaced with the
[`no_bounds_optimiser`](@ref) copy. So `opt.ret` is the bound-free return estimator, and
`opt.pe`, `opt.fees` and `opt.sca` are the processed values `setup.attrs` carries. The
phylogeny argument is `nothing` because the variant applies no phylogeny constraints.

# Arguments

  - `alg`: NOC algorithm variant ([`UnconstrainedNearOptimalCentring`](@ref) or
    [`ConstrainedNearOptimalCentring`](@ref)).
  - $(arg_dict[:model])
  - `noc::NearOptimalCentring`: Dispatch object for the risk and custom constraint builders.
  - `setup::NearOptimalSetup`: Setup bundle from [`near_optimal_centring_setup`](@ref).
  - $(arg_dict[:rd])
  - `blocks`: The blocks after the block of `noc.opt`, as [`assemble_jump_model!`](@ref) takes them.

# Returns

  - `nothing`. Mutates `model` in place.

# Related

  - [`solve_near_optimal_centring!`](@ref)
  - [`assemble_jump_model!`](@ref)
  - [`set_non_fixed_fees!`](@ref)
  - [`set_risk_and_scalarise!`](@ref)
  - [`NearOptimalCentring`](@ref)
"""
function assemble_near_optimal_centring_model!(::UnconstrainedNearOptimalCentring,
                                               model::JuMP.Model, noc::NearOptimalCentring,
                                               setup::NearOptimalSetup,
                                               rd::Option{<:ReturnsResult};
                                               blocks::Tuple = ())
    (; r, opt, attrs) = setup
    # The centring solve keeps the bounds and the budgets of each block and no other row of
    # a block, so it adds them itself, outside the block builder. A later block takes no net
    # budget, because the head owns it.
    set_weight_constraints!(model, opt.wb, opt)
    for (_, cbri, prefix) in later_constraint_blocks(blocks, attrs)
        set_block_weight_constraints!(model, cbri, nothing; prefix = prefix)
    end
    set_non_fixed_fees!(model, opt.fees)
    set_risk_and_scalarise!(model, r, noc, opt, opt.pe, nothing, opt.fees; rd = rd)
    set_return_constraints!(model, opt.ret, MinimumRisk(), opt.pe; rd = rd)
    assert_frontier_sweep_cap(model)
    return nothing
end
function assemble_near_optimal_centring_model!(::ConstrainedNearOptimalCentring,
                                               model::JuMP.Model, noc::NearOptimalCentring,
                                               setup::NearOptimalSetup,
                                               rd::Option{<:ReturnsResult};
                                               blocks::Tuple = ())
    (; r, opt, attrs) = setup
    assemble_jump_model!(model, noc, opt, attrs, rd, r; blocks = blocks)
    return nothing
end
"""
    anchor_cone_scale(delta::Num_VecNum, anchor::Num_VecNum)

Return the scale that divides the slack of an anchor cone of the barrier of [`NearOptimalCentring`](@ref).

The scale is the width `delta` of the near optimal region, which is the slack of the cone at the anchor of the objective. When the width is negligible against the bound `anchor`, the scale is one, and the cone keeps its slack in the units of the bound. The anchors of a degenerate region are one portfolio, so its width is of the order of the rounding error. A slack divided by that width puts the tolerance of the solver at the scale of the rounding error, and the solve stops without progress. The width can also be negative by a rounding error, so the bound sits outside the region by that error. A scale below one makes the error larger. With the anchors of the factor exposure test of `test_02`, a width of `-1.1e-13` and a risk bound of `0.0073`, the slack divided by the bound stopped at `NUMERICAL_ERROR` under `--check-bounds=yes` and coverage, and the slack in the units of the bound solved.

# Algorithm

 1. Compute ``s = \\max_{i} |\\delta_{i}|`` and ``m``, the [`bound_scale`](@ref) of `anchor`.
 2. Return ``1`` when `isapprox(m + s, m)`, and ``s`` otherwise.

# Arguments

  - `delta::Num_VecNum`: The width, `rk_delta` or `rt_delta` of [`NearOptimalSetup`](@ref).
  - `anchor::Num_VecNum`: The bound of the cone, `rk_opt` or `rt_opt`, or one for each point of a sweep.

# Returns

  - The scale, a positive number.

# Related

  - [`bound_scale`](@ref)
  - [`set_near_optimal_centring_constraints!`](@ref)
  - [`solve_near_optimal_centring!`](@ref)
"""
function anchor_cone_scale(delta::Num_VecNum, anchor::Num_VecNum)
    s = maximum(abs, delta; init = abs(zero(eltype(delta))))
    m = bound_scale(anchor)
    return ifelse(isapprox(m + s, m), one(s), s)
end
"""
    solve_near_optimal_centring!(alg, model, noc, setup)

Run the solve tail of the Near Optimal Centering variant `alg`.

Reads the arguments each [`solve_noc!`](@ref) overload needs off `setup`, so the two variants
share one `optimise_once` head. The constrained variant sweeps both frontier registries, so it
passes the two `Val` flags that select the sweeping overload; the unconstrained variant
registers no frontier bound and passes neither. Both variants pass the
[`anchor_cone_scale`](@ref) of the widths `rk_delta` and `rt_delta` of the near optimal
region, which divide the anchor cones of the barrier.

# Arguments

  - `alg`: NOC algorithm variant ([`UnconstrainedNearOptimalCentring`](@ref) or
    [`ConstrainedNearOptimalCentring`](@ref)).
  - $(arg_dict[:model])
  - `noc::NearOptimalCentring`: NOC estimator configuration.
  - `setup::NearOptimalSetup`: Setup bundle from [`near_optimal_centring_setup`](@ref).

# Returns

  - `(retcode, sol)` or `(retcodes, sols)`, as [`solve_noc!`](@ref) returns.

# Related

  - [`assemble_near_optimal_centring_model!`](@ref)
  - [`solve_noc!`](@ref)
  - [`NearOptimalCentring`](@ref)
"""
function solve_near_optimal_centring!(::UnconstrainedNearOptimalCentring, model::JuMP.Model,
                                      noc::NearOptimalCentring, setup::NearOptimalSetup)
    (; rk_opt, rt_opt, rk_delta, rt_delta, opt, attrs) = setup
    return solve_noc!(noc, model, rk_opt, rt_opt, anchor_cone_scale(rk_delta, rk_opt),
                      anchor_cone_scale(rt_delta, rt_opt), opt, attrs)
end
function solve_near_optimal_centring!(::ConstrainedNearOptimalCentring, model::JuMP.Model,
                                      noc::NearOptimalCentring, setup::NearOptimalSetup)
    (; rk_opt, rt_opt, rk_delta, rt_delta, opt, attrs, min_risk_rt, max_return_rt, rt_ends, min_risk_w, max_return_w) = setup
    return solve_noc!(noc, model, rk_opt, rt_opt, anchor_cone_scale(rk_delta, rk_opt),
                      anchor_cone_scale(rt_delta, rt_opt), opt, attrs, min_risk_rt,
                      max_return_rt, rt_ends, min_risk_w, max_return_w,
                      Val(shared_has(model, :ret_frontier)),
                      Val(shared_has(model, :risk_frontier)))
end
"""
    optimise_once(noc::NearOptimalCentring, rd::Option{<:ReturnsResult} = nothing;
              str_names::Bool = false, save::Bool = true, blocks::Tuple = (),
              kwargs...) -> NearOptimalCentringResult

Build the model of a [`NearOptimalCentring`](@ref), solve it, and return its result.

[`optimise`](@ref) reaches this method through [`shared_series_solve`](@ref), which drops the observations of a Shared Series gap before the solve.

# Algorithm

 1. Replace each schedule of `noc` with its static default through [`reset_time_dependent_estimator`](@ref).
 2. Solve the anchor portfolios and find the bounds of the near optimal region with [`near_optimal_centring_setup`](@ref), with the blocks of `blocks`, giving `setup`. It holds the anchor weights, their return codes, the inner optimiser `opt` and its resolved bundle `attrs`.
 3. Take the view of `noc` and of `rd` at the investable assets with [`investable_view`](@ref). Both are unchanged when every asset is investable.
 4. Build a new model. Register the scales of `opt` with [`set_model_scales!`](@ref), the number of observations of the prior with [`set_model_observations!`](@ref), the expression `k = 1` with [`set_maximum_ratio_factor_variables!`](@ref), and the weights with [`set_w!`](@ref). The weights start at the optimal anchor when `opt_w` is one weight vector. A vector of anchors, of a sweep, sets no start value.
 5. Add the rows of the variant `noc.constraints` with [`assemble_near_optimal_centring_model!`](@ref).
 6. Solve the barrier with [`solve_near_optimal_centring!`](@ref), giving `noc_retcode` and `sol`.
 7. Combine the return codes of the three anchors and of the barrier with [`get_overall_retcode`](@ref), giving `retcode`. A frontier sweep gives one code for each point.
 8. Build the result. It holds `attrs`, `retcode`, `sol`, the model when `save` is `true`, the risk measures resolved against the prior, and the four return codes.

# Arguments

  - `noc::NearOptimalCentring`: The optimiser.
  - $(arg_dict[:rd]) When `noc.opt.pe` is a prior result, the solve does not read `rd`. A fallback or a clustering step can still read it.
  - `str_names::Bool`: `true` gives each variable and each row of the model its string name.
  - `save::Bool`: `true` keeps the model in the result.
  - $(arg_dict[:blocks_head])
  - `kwargs...`: Passed on to [`near_optimal_centring_setup`](@ref).

# Returns

  - [`NearOptimalCentringResult`](@ref): The result, with `fb = nothing`. [`optimise`](@ref) runs the fallback chain when the solve fails, and when each point of a frontier sweep fails.

# Related

  - [`optimise`](@ref)
  - [`NearOptimalCentring`](@ref)
  - [`near_optimal_centring_setup`](@ref)
  - [`assemble_near_optimal_centring_model!`](@ref)
  - [`solve_near_optimal_centring!`](@ref)
  - [`NearOptimalCentringResult`](@ref)
"""
function optimise_once(noc::NearOptimalCentring, rd::Option{<:ReturnsResult} = nothing;
                       str_names::Bool = false, save::Bool = true, blocks::Tuple = (),
                       kwargs...)
    noc = reset_time_dependent_estimator(noc)
    setup = near_optimal_centring_setup(noc, rd; blocks = blocks, kwargs...)
    (; opt_w, r, opt, attrs, min_risk_w_retcode, opt_w_retcode, max_return_w_retcode) = setup
    # The setup reduced its own locals. These are this method's, and they reach
    # `assemble_near_optimal_centring_model!` directly.
    noc, rd = investable_view(noc, rd, attrs.pr, attrs.imsk, attrs.trading)
    model = JuMP.Model()
    JuMP.set_string_names_on_creation(model, str_names)
    set_model_scales!(model, opt.sc, opt.so)
    # Both variants fit on the prior's returns matrix. `rd` defaults to an empty
    # `ReturnsResult` on this path, so the prior is the only matrix that is always there.
    set_model_observations!(model, size(opt.pe.X, 1))
    set_maximum_ratio_factor_variables!(model, MinimumRisk())
    set_w!(model, opt.pe.X, opt_w)
    assemble_near_optimal_centring_model!(noc.constraints, model, noc, setup, rd;
                                          blocks = blocks)
    noc_retcode, sol = solve_near_optimal_centring!(noc.constraints, model, noc, setup)
    retcode = get_overall_retcode(min_risk_w_retcode, opt_w_retcode, max_return_w_retcode,
                                  noc_retcode)
    return NearOptimalCentringResult(;
                                     jr = JuMPOptimisationResult(; jor = attrs,
                                                                 retcode = retcode,
                                                                 sol = sol,
                                                                 model = ifelse(save, model,
                                                                                nothing)),
                                     r = factory(joint_period_measure(noc.r, r), opt.pe,
                                                 opt.slv),
                                     min_risk_w_retcode = min_risk_w_retcode,
                                     opt_w_retcode = opt_w_retcode,
                                     max_return_w_retcode = max_return_w_retcode,
                                     noc_retcode = noc_retcode, fb = nothing)
end
@pipe_delegates NearOptimalCentring opt
@pipe_route_sigma_ucs NearOptimalCentring
