"""
    compute_risk_ubs(model::JuMP.Model, noc::NearOptimalCentering{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:ConstrainedNearOptimalCentering}, pr::AbstractPriorResult, fees::Option{<:Fees}, w_min::VecNum, w_max::VecNum, args...)

Compute risk upper bounds for a constrained `NearOptimalCentering` frontier sweep.

Identifies risk frontier entries that are not yet resolved (i.e. not concrete weight vectors) and rebuilds them using the minimum and maximum portfolio weights.

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model containing `risk_frontier`.
  - `noc::NearOptimalCentering{..., <:ConstrainedNearOptimalCentering}`: Constrained Near Optimal Centering optimiser.
  - `pr::AbstractPriorResult`: Prior result with asset moments.
  - `fees::Option{<:Fees}`: Optional fees configuration.
  - `w_min::VecNum`: Minimum-risk portfolio weights.
  - `w_max::VecNum`: Maximum-risk (maximum-return) portfolio weights.

# Returns

  - Updated risk frontier vector of `(keys, vals)` pairs.

# Related

  - [`compute_risk_ubs`](@ref)
  - [`NearOptimalCentering`](@ref)
  - [`solve_noc!`](@ref)
  - [`unresolved_risk_frontier`](@ref)
"""
function compute_risk_ubs(model::JuMP.Model,
                          noc::NearOptimalCentering{<:Any, <:Any, <:Any, <:Any, <:Any,
                                                    <:Any, <:Any, <:Any, <:Any, <:Any,
                                                    <:ConstrainedNearOptimalCentering},
                          pr::AbstractPriorResult, fees::Option{<:Fees}, w_min::VecNum,
                          w_max::VecNum, args...)
    risk_frontier, idx = unresolved_risk_frontier(model)
    if isempty(idx)
        return risk_frontier
    end
    return rebuild_risk_frontier(noc, pr, fees, risk_frontier, w_min, w_max, idx, args...)
end
function solve_noc!(noc::NearOptimalCentering{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                              <:Any, <:Any, <:Any, <:Any,
                                              <:ConstrainedNearOptimalCentering},
                    model::JuMP.Model, rk_opts::VecNum, rt_opts::VecNum, s_rk::Number,
                    s_rt::Number, opt::BaseJuMPOptimisationEstimator,
                    attrs::ResolvedJuMPOptimiser, ::Any, ::Any, ::Any, w_min::VecNum,
                    w_max::VecNum, ::Val{false}, ::Val{true}, args...)
    risk_frontier = compute_risk_ubs(model, noc, opt.pe, opt.fees, w_min, w_max, args...)
    risk_axis = set_risk_frontier_parameters!(model, risk_frontier)
    p_rk, p_rt, rk_units, rt_units = set_noc_anchor_parameters!(model, noc, attrs, rk_opts,
                                                                rt_opts, s_rk, s_rt)
    return frontier_sweep!(model, noc, eltype(opt.pe.X),
                           frontier_sweep_axes(nothing, risk_axis),
                           i -> set_noc_anchor!(p_rk, p_rt, rk_units, rt_units, i))
end
function solve_noc!(noc::NearOptimalCentering{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                              <:Any, <:Any, <:Any, <:Any,
                                              <:ConstrainedNearOptimalCentering},
                    model::JuMP.Model, rk_opts::VecNum, rt_opts::VecNum, s_rk::Number,
                    s_rt::Number, opt::BaseJuMPOptimisationEstimator,
                    attrs::ResolvedJuMPOptimiser, ::Any, ::Any, rt_ends::Option{<:VecPair},
                    w_min::VecNum, w_max::VecNum, ::Val{true}, ::Val{true}, args...)
    ret_frontier = compute_ret_lbs(shared_get(model, :ret_frontier), rt_ends)
    risk_frontier = compute_risk_ubs(model, noc, opt.pe, opt.fees, w_min, w_max, args...)
    risk_axis = set_risk_frontier_parameters!(model, risk_frontier)
    ret_axis = set_ret_frontier_parameters!(model, ret_frontier)
    p_rk, p_rt, rk_units, rt_units = set_noc_anchor_parameters!(model, noc, attrs, rk_opts,
                                                                rt_opts, s_rk, s_rt)
    return frontier_sweep!(model, noc, eltype(opt.pe.X),
                           frontier_sweep_axes(ret_axis, risk_axis),
                           i -> set_noc_anchor!(p_rk, p_rt, rk_units, rt_units, i))
end
"""
    get_overall_retcode(w_min_retcode::OptimisationReturnCode, w_opt_retcode::OptimisationReturnCode, w_max_retcode::OptimisationReturnCode, noc_retcode::OptimisationReturnCode)
    get_overall_retcode(w_min_retcode::OptimisationReturnCode, w_opt_retcode::OptRetCode_VecOptRetCode, w_max_retcode::OptimisationReturnCode, noc_retcode::VecOptRetCode)

Combine the return codes of the three anchors and of the centring solve into the return code of a [`NearOptimalCentering`](@ref).

A frontier sweep solves the centring once for each point, so it has one combined code for each point. The anchor of `obj` can have one code for each point too. The anchors of minimum risk and of maximum return have one code, which stands for every point.

# Algorithm

 1. For one centring solve, write one line of `msg` for each code that is an [`OptimisationFailure`](@ref), in the order `w_min`, `w_opt`, `w_max`, `noc_opt`.
 2. Return an [`OptimisationSuccess`](@ref) when `msg` is empty. Otherwise warn, and return an [`OptimisationFailure`](@ref) whose `res` is `(; msg, w_min, w_opt, w_max, noc_opt)`. Each return code keeps its own diagnostics.
 3. For a sweep, do steps 1 and 2 for each point, on the code of the point that [`member_retcode`](@ref) reads.

# Arguments

  - `w_min_retcode`: Return code of the sub-problem of minimum risk.
  - `w_opt_retcode`: Return code of the sub-problem of the objective, or one for each point of a frontier sweep.
  - `w_max_retcode`: Return code of the sub-problem of maximum return.
  - `noc_retcode`: Return code of the centring solve, or one for each point of a frontier sweep.

# Returns

  - `retcode::OptRetCode_VecOptRetCode`: The combined return code, or one for each point of a frontier sweep.

# Related

  - [`NearOptimalCentering`](@ref)
  - [`member_retcode`](@ref)
"""
function get_overall_retcode(w_min_retcode::OptimisationReturnCode,
                             w_opt_retcode::OptimisationReturnCode,
                             w_max_retcode::OptimisationReturnCode,
                             noc_retcode::OptimisationReturnCode)
    msg = ""
    if isa(w_min_retcode, OptimisationFailure)
        msg *= "w_min failed.\n"
    end
    if isa(w_opt_retcode, OptimisationFailure)
        msg *= "w_opt failed.\n"
    end
    if isa(w_max_retcode, OptimisationFailure)
        msg *= "w_max failed.\n"
    end
    if isa(noc_retcode, OptimisationFailure)
        msg *= "noc_opt failed."
    end
    return if isempty(msg)
        OptimisationSuccess()
    else
        @warn("Failed to solve optimisation problem. Check `retcode.res` for details.",
              maxlog = log_limit(:warn), _id = @log_id())
        OptimisationFailure(;
                            res = (; msg = msg, w_min = w_min_retcode,
                                   w_opt = w_opt_retcode, w_max = w_max_retcode,
                                   noc_opt = noc_retcode))
    end
end
function get_overall_retcode(w_min_retcode::OptimisationReturnCode,
                             w_opt_retcode::OptRetCode_VecOptRetCode,
                             w_max_retcode::OptimisationReturnCode,
                             noc_retcode::VecOptRetCode)
    return OptimisationReturnCode[get_overall_retcode(w_min_retcode,
                                                      member_retcode(w_opt_retcode, i),
                                                      w_max_retcode, rc)
                                  for (i, rc) in pairs(noc_retcode)]
end
"""
    assemble_near_optimal_centering_model!(alg, model, noc, setup, rd; blocks = ())

Run the model-assembly middle of the Near Optimal Centering variant `alg`.

The two variants share a head and a Result, and differ only in the middle and in the solve.
This is the middle. [`ConstrainedNearOptimalCentering`](@ref) delegates to the shared
[`assemble_jump_model!`](@ref), whose block builder adds every block, the weight bounds and the
budgets among them.
[`UnconstrainedNearOptimalCentering`](@ref) adds the weight bounds and the budgets of `opt`
with [`set_weight_constraints!`](@ref), and the weight bounds and the budgets of each block
after the first with [`set_block_weight_constraints!`](@ref). It adds no other row of a block.
It then runs the four steps of that sequence it needs —
non-fixed fees, risk, scalarisation, return — and then the same
[`assert_frontier_sweep_cap`](@ref) tail.

[`set_non_fixed_fees!`](@ref) runs before the risk build, as it does in
[`assemble_jump_model!`](@ref). It is what makes the model's return expression net of fees,
and the barrier compares that expression against the `noc_rt` target, which
[`near_optimal_centering_setup`](@ref) computes net of fees as well.
A fixed fee still does not apply: it needs the cardinality binaries `set_mip_constraints!`
produces, and that builder belongs to the middle this variant does not run.

[`UnconstrainedNearOptimalCentering`](@ref) lists every `opt` setting the resulting model
reads and every setting it does not.

The unconstrained variant reads `setup.opt`, which
[`near_optimal_centering_setup`](@ref) has already replaced with the
[`no_bounds_optimiser`](@ref) copy. So `opt.ret` is the bound-free return estimator, and
`opt.pe`, `opt.fees` and `opt.sca` are the processed values `setup.attrs` carries. The
phylogeny argument is `nothing` because the variant applies no phylogeny constraints.

# Arguments

  - `alg`: NOC algorithm variant ([`UnconstrainedNearOptimalCentering`](@ref) or
    [`ConstrainedNearOptimalCentering`](@ref)).
  - $(arg_dict[:model])
  - `noc::NearOptimalCentering`: Dispatch object for the risk and custom constraint builders.
  - `setup::NearOptimalSetup`: Setup bundle from [`near_optimal_centering_setup`](@ref).
  - $(arg_dict[:rd])
  - `blocks`: The blocks after the block of `noc.opt`, as [`assemble_jump_model!`](@ref) takes them.

# Returns

  - `nothing`. Mutates `model` in place.

# Related

  - [`solve_near_optimal_centering!`](@ref)
  - [`assemble_jump_model!`](@ref)
  - [`set_non_fixed_fees!`](@ref)
  - [`set_risk_and_scalarise!`](@ref)
  - [`NearOptimalCentering`](@ref)
"""
function assemble_near_optimal_centering_model!(::UnconstrainedNearOptimalCentering,
                                                model::JuMP.Model,
                                                noc::NearOptimalCentering,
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
function assemble_near_optimal_centering_model!(::ConstrainedNearOptimalCentering,
                                                model::JuMP.Model,
                                                noc::NearOptimalCentering,
                                                setup::NearOptimalSetup,
                                                rd::Option{<:ReturnsResult};
                                                blocks::Tuple = ())
    (; r, opt, attrs) = setup
    assemble_jump_model!(model, noc, opt, attrs, rd, r; blocks = blocks)
    return nothing
end
"""
    anchor_cone_scale(delta::Num_VecNum, anchor::Num_VecNum)

Return the scale that divides the slack of an anchor cone of the barrier of [`NearOptimalCentering`](@ref).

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
  - [`set_near_optimal_centering_constraints!`](@ref)
  - [`solve_near_optimal_centering!`](@ref)
"""
function anchor_cone_scale(delta::Num_VecNum, anchor::Num_VecNum)
    s = maximum(abs, delta; init = abs(zero(eltype(delta))))
    m = bound_scale(anchor)
    return ifelse(isapprox(m + s, m), one(s), s)
end
"""
    solve_near_optimal_centering!(alg, model, noc, setup)

Run the solve tail of the Near Optimal Centering variant `alg`.

Reads the arguments each [`solve_noc!`](@ref) overload needs off `setup`, so the two variants
share one `_optimise` head. The constrained variant sweeps both frontier registries, so it
passes the two `Val` flags that select the sweeping overload; the unconstrained variant
registers no frontier bound and passes neither. Both variants pass the
[`anchor_cone_scale`](@ref) of the widths `rk_delta` and `rt_delta` of the near optimal
region, which divide the anchor cones of the barrier.

# Arguments

  - `alg`: NOC algorithm variant ([`UnconstrainedNearOptimalCentering`](@ref) or
    [`ConstrainedNearOptimalCentering`](@ref)).
  - $(arg_dict[:model])
  - `noc::NearOptimalCentering`: NOC estimator configuration.
  - `setup::NearOptimalSetup`: Setup bundle from [`near_optimal_centering_setup`](@ref).

# Returns

  - `(retcode, sol)` or `(retcodes, sols)`, as [`solve_noc!`](@ref) returns.

# Related

  - [`assemble_near_optimal_centering_model!`](@ref)
  - [`solve_noc!`](@ref)
  - [`NearOptimalCentering`](@ref)
"""
function solve_near_optimal_centering!(::UnconstrainedNearOptimalCentering,
                                       model::JuMP.Model, noc::NearOptimalCentering,
                                       setup::NearOptimalSetup)
    (; rk_opt, rt_opt, rk_delta, rt_delta, opt, attrs) = setup
    return solve_noc!(noc, model, rk_opt, rt_opt, anchor_cone_scale(rk_delta, rk_opt),
                      anchor_cone_scale(rt_delta, rt_opt), opt, attrs)
end
function solve_near_optimal_centering!(::ConstrainedNearOptimalCentering, model::JuMP.Model,
                                       noc::NearOptimalCentering, setup::NearOptimalSetup)
    (; rk_opt, rt_opt, rk_delta, rt_delta, opt, attrs, rt_min, rt_max, rt_ends, w_min, w_max) = setup
    return solve_noc!(noc, model, rk_opt, rt_opt, anchor_cone_scale(rk_delta, rk_opt),
                      anchor_cone_scale(rt_delta, rt_opt), opt, attrs, rt_min, rt_max,
                      rt_ends, w_min, w_max, Val(shared_has(model, :ret_frontier)),
                      Val(shared_has(model, :risk_frontier)))
end
"""
    _optimise(noc::NearOptimalCentering, rd::Option{<:ReturnsResult} = nothing;
              str_names::Bool = false, save::Bool = true, blocks::Tuple = (),
              kwargs...) -> NearOptimalCenteringResult

Build the model of a [`NearOptimalCentering`](@ref), solve it, and return its result.

[`optimise`](@ref) reaches this method through [`shared_series_solve`](@ref), which drops the observations of a Shared Series gap before the solve.

# Algorithm

 1. Replace each schedule of `noc` with its static default through [`reset_time_dependent_estimator`](@ref).
 2. Solve the anchor portfolios and find the bounds of the near optimal region with [`near_optimal_centering_setup`](@ref), with the blocks of `blocks`, giving `setup`. It holds the anchor weights, their return codes, the inner optimiser `opt` and its resolved bundle `attrs`.
 3. Take the view of `noc` and of `rd` at the investable assets with [`investable_view`](@ref). Both are unchanged when every asset is investable.
 4. Build a new model. Register the scales of `opt` with [`set_model_scales!`](@ref), the number of observations of the prior with [`set_model_observations!`](@ref), the expression `k = 1` with [`set_maximum_ratio_factor_variables!`](@ref), and the weights with [`set_w!`](@ref). The weights start at the optimal anchor when `w_opt` is one weight vector. A vector of anchors, of a sweep, sets no start value.
 5. Add the rows of the variant `noc.alg` with [`assemble_near_optimal_centering_model!`](@ref).
 6. Solve the barrier with [`solve_near_optimal_centering!`](@ref), giving `noc_retcode` and `sol`.
 7. Combine the return codes of the three anchors and of the barrier with [`get_overall_retcode`](@ref), giving `retcode`. A frontier sweep gives one code for each point.
 8. Build the result. It holds `attrs`, `retcode`, `sol`, the model when `save` is `true`, the risk measures resolved against the prior, and the four return codes.

# Arguments

  - `noc::NearOptimalCentering`: The optimiser.
  - $(arg_dict[:rd]) When `noc.opt.pe` is a prior result, the solve does not read `rd`. A fallback or a clustering step can still read it.
  - `str_names::Bool`: `true` gives each variable and each row of the model its string name.
  - `save::Bool`: `true` keeps the model in the result.
  - $(arg_dict[:blocks_head])
  - `kwargs...`: Passed on to [`near_optimal_centering_setup`](@ref).

# Returns

  - [`NearOptimalCenteringResult`](@ref): The result, with `fb = nothing`. [`optimise`](@ref) runs the fallback chain when the solve fails, and when each point of a frontier sweep fails.

# Related

  - [`optimise`](@ref)
  - [`NearOptimalCentering`](@ref)
  - [`near_optimal_centering_setup`](@ref)
  - [`assemble_near_optimal_centering_model!`](@ref)
  - [`solve_near_optimal_centering!`](@ref)
  - [`NearOptimalCenteringResult`](@ref)
"""
function _optimise(noc::NearOptimalCentering, rd::Option{<:ReturnsResult} = nothing;
                   str_names::Bool = false, save::Bool = true, blocks::Tuple = (),
                   kwargs...)
    noc = reset_time_dependent_estimator(noc)
    setup = near_optimal_centering_setup(noc, rd; blocks = blocks, kwargs...)
    (; w_opt, r, opt, attrs, w_min_retcode, w_opt_retcode, w_max_retcode) = setup
    # The setup reduced its own locals. These are this method's, and they reach
    # `assemble_near_optimal_centering_model!` directly.
    noc, rd = investable_view(noc, rd, attrs.pr, attrs.imsk)
    model = JuMP.Model()
    JuMP.set_string_names_on_creation(model, str_names)
    set_model_scales!(model, opt.sc, opt.so)
    # Both variants fit on the prior's returns matrix. `rd` defaults to an empty
    # `ReturnsResult` on this path, so the prior is the only matrix that is always there.
    set_model_observations!(model, size(opt.pe.X, 1))
    set_maximum_ratio_factor_variables!(model, MinimumRisk())
    set_w!(model, opt.pe.X, w_opt)
    assemble_near_optimal_centering_model!(noc.alg, model, noc, setup, rd; blocks = blocks)
    noc_retcode, sol = solve_near_optimal_centering!(noc.alg, model, noc, setup)
    retcode = get_overall_retcode(w_min_retcode, w_opt_retcode, w_max_retcode, noc_retcode)
    return NearOptimalCenteringResult(;
                                      jr = JuMPOptimisationResult(; jor = attrs,
                                                                  retcode = retcode,
                                                                  sol = sol,
                                                                  model = ifelse(save,
                                                                                 model,
                                                                                 nothing)),
                                      r = factory(r, opt.pe, opt.slv),
                                      w_min_retcode = w_min_retcode,
                                      w_opt_retcode = w_opt_retcode,
                                      w_max_retcode = w_max_retcode,
                                      noc_retcode = noc_retcode, fb = nothing)
end
@pipe_delegates NearOptimalCentering opt
@pipe_route_sigma_ucs NearOptimalCentering
