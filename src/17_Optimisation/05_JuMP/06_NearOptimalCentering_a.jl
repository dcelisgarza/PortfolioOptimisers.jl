"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for Near Optimal Centering algorithm variants.

# Related

  - [`ConstrainedNearOptimalCentring`](@ref)
  - [`UnconstrainedNearOptimalCentring`](@ref)
"""
abstract type AbstractNearOptimalCentringAlgorithm <: AbstractOptimisationAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Constrained Near Optimal Centering algorithm.

It selects the branch whose centring model holds every constraint of `opt`. The model is built
by the shared [`assemble_jump_model!`](@ref), so every setting of the [`JuMPOptimiser`](@ref)
reaches it, and ``\\mathcal{W}`` of [`NearOptimalCentring`](@ref) is the whole feasible set.
Use this variant when a setting must bind on the centring solve itself.
[`UnconstrainedNearOptimalCentring`](@ref) lists the settings that the default variant does
not read.

# Related

  - [`AbstractNearOptimalCentringAlgorithm`](@ref)
  - [`UnconstrainedNearOptimalCentring`](@ref)
  - [`assemble_near_optimal_centring_model!`](@ref)
"""
struct ConstrainedNearOptimalCentring <: AbstractNearOptimalCentringAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Unconstrained Near Optimal Centering algorithm. This is the default `constraints` of
[`NearOptimalCentring`](@ref).

It selects the branch whose centring model holds a part of the constraints of `opt`. The model
holds the weight bounds and the budgets, the risk expression, the return expression and the
fees that are not fixed. The other constraint and penalty builders do not run.
"Unconstrained" names that omission.

The constructor reads and checks the omitted settings, and it does not refuse them. They still
have an effect. The anchor of `obj` is a [`MeanRisk`](@ref) problem that builds every
constraint, so an omitted setting changes that anchor, and through it the bounds of the region.
The anchors of minimum risk and of maximum return solve with the same constraints, without
the bounds of the risk measures and of the return terms. An omitted setting reaches no model at
all only when `min_risk_w`, `opt_w` and `max_return_w` are all given, because then no sub-problem runs.

# Settings the centring model reads

`pe`, `slv`, `wb`, `bgt`, `sbgt`, `gbgt`, `sc`, `so`, `sca`, the part of `fees` that is not
fixed, and `ret`. The model reads the copy of `ret` without bounds, see
[`no_bounds_optimiser`](@ref). It reads the convex form of `bgt`, [`convex_budget`](@ref), so a
[`BudgetCosts`](@ref) with `xbgt = true` keeps its ceiling and the floor of the invested
weights, and not the floor that holds the cost.

# Settings the centring model does not read

`lcse`, `cte`, `card`, `gcarde`, `scard`, `sgcarde`, `smtx`, `sgmtx`, `slt`, `sst`,
`sglt`, `sgst`, `conc`, `lt`, `st`, `xbgt`, `big_m`, `tn`, `tr`, `ple`, `l2c`, `lpc`, `linfc`, `l1`,
`l2`, `linf`, `lp`, `ccnt`, `cobj`, and the fixed part of `fees`. A fixed fee is charged for
each position held, so it needs the binary variables of `set_mip_constraints!`.

`cobj` is the one omission that changes the objective and not the feasible set.
[`set_near_optimal_objective_function!`](@ref) adds no Objective Penalty to the barrier, so a
Custom Objective Term prices the anchor sub-problems and not the centring solve.

# A block after the first

A block that reaches the head through the keyword `blocks` of its entry follows the same rule.
The centring model holds the weight bounds `wb` and the short and gross budgets `sbgt` and
`gbgt` of the block, as rows under the namespace of the block, and no other row. The barrier
holds a term for each bound of `opt.wb` alone. The risk ceilings `r` and the return floor
`ret` of the set do not reach the centring model, as the bounds of the risk measures and of
the return terms of the head do not. Every anchor sub-problem holds every row of every block,
the ceilings and the floor of the set among them.

# Related

  - [`AbstractNearOptimalCentringAlgorithm`](@ref)
  - [`ConstrainedNearOptimalCentring`](@ref)
  - [`assemble_near_optimal_centring_model!`](@ref)
  - [`set_near_optimal_objective_function!`](@ref)
  - [`near_optimal_centring_setup`](@ref)
"""
struct UnconstrainedNearOptimalCentring <: AbstractNearOptimalCentringAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Result type for Near Optimal Centering portfolio optimisation.

# Fields

$(DocStringExtensions.FIELDS)

A property that is a field of this type reads the field. Every other property, the weights `w` and the return code `retcode` included, reads the embedded [`JuMPOptimisationResult`](@ref) `jr`.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`AbstractRiskJuMPOptimisationResult`](@ref)
  - [`JuMPOptimisationResult`](@ref)
"""
@concrete struct NearOptimalCentringResult <: AbstractRiskJuMPOptimisationResult
    """
    Shared JuMP result core, see [`JuMPOptimisationResult`](@ref).
    """
    jr <: JuMPOptimisationResult
    """
    $(field_dict[:r_res])
    """
    r::BaseRM_VecBaseRM
    """
    $(field_dict[:min_risk_w_retcode])
    """
    min_risk_w_retcode
    """
    $(field_dict[:opt_w_retcode])
    """
    opt_w_retcode
    """
    $(field_dict[:max_return_w_retcode])
    """
    max_return_w_retcode
    """
    $(field_dict[:noc_retcode])
    """
    noc_retcode
    """
    $(field_dict[:fb_res])
    """
    fb
    function NearOptimalCentringResult(jr::JuMPOptimisationResult, r::BaseRM_VecBaseRM,
                                       min_risk_w_retcode::AbstractOptimisationReturnCode,
                                       opt_w_retcode::OptRetCode_VecOptRetCode,
                                       max_return_w_retcode::AbstractOptimisationReturnCode,
                                       noc_retcode::OptRetCode_VecOptRetCode,
                                       fb::Option{<:OptE_Opt_FbChain})
        return new{typeof(jr), typeof(min_risk_w_retcode), typeof(opt_w_retcode),
                   typeof(max_return_w_retcode), typeof(noc_retcode), typeof(fb)}(jr, r,
                                                                                  min_risk_w_retcode,
                                                                                  opt_w_retcode,
                                                                                  max_return_w_retcode,
                                                                                  noc_retcode,
                                                                                  fb)
    end
end
function NearOptimalCentringResult(; jr::JuMPOptimisationResult, r::BaseRM_VecBaseRM,
                                   min_risk_w_retcode::AbstractOptimisationReturnCode,
                                   opt_w_retcode::OptRetCode_VecOptRetCode,
                                   max_return_w_retcode::AbstractOptimisationReturnCode,
                                   noc_retcode::OptRetCode_VecOptRetCode,
                                   fb::Option{<:OptE_Opt_FbChain})::NearOptimalCentringResult
    return NearOptimalCentringResult(jr, r, min_risk_w_retcode, opt_w_retcode,
                                     max_return_w_retcode, noc_retcode, fb)
end
"""
    set_retcode(res::NearOptimalCentringResult, retcode::OptRetCode_VecOptRetCode)

Rebuild a [`NearOptimalCentringResult`](@ref) with a different return code.

`retcode` is not a field of this result. It reads the embedded [`JuMPOptimisationResult`](@ref) `jr`, so the rebuild replaces `jr`. The return codes of the three anchor sub-problems and of the centring solve stay unchanged.

# Arguments

  - `res`: Result to rebuild.
  - `retcode`: Return code, or one per member of the population.

# Returns

  - [`NearOptimalCentringResult`](@ref): The result, with the new return code.

# Related

  - [`set_retcode`](@ref)
  - [`mark_ruined_members`](@ref)
  - [`NearOptimalCentringResult`](@ref)
"""
function set_retcode(res::NearOptimalCentringResult, retcode::OptRetCode_VecOptRetCode)
    return rebuild_struct(res, (; jr = set_retcode(res.jr, retcode)))
end
# Each field resolves directly; every other property forwards into the embedded
# [`JuMPOptimisationResult`](@ref) `jr` (the virtual `:w` and `jor` fall-through).
@forward_properties NearOptimalCentringResult begin
    forward(jr)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the static defaults of the [`NearOptimalCentring`](@ref) fields that can hold a [`TimeDependent`](@ref).

The check of the constructor, [`assert_time_dependent_substitution`](@ref), and [`time_dependent_field_defaults`](@ref) both read it, so the value of a field outside a fold loop is stated once. A field whose static default is `nothing` is not in the tuple.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`assert_time_dependent_substitution`](@ref)
"""
function near_optimal_centring_td_defaults()::NamedTuple
    return (; r = StandardDeviation(), obj = MinimumRisk())
end
"""
$(DocStringExtensions.TYPEDEF)

Finds the analytic centre of the near optimal region around the portfolio of an objective.

`NearOptimalCentring` solves three anchor portfolios as [`MeanRisk`](@ref) problems: the portfolio of minimum risk, the portfolio of maximum return, and the portfolio of `obj`. The anchors set a floor on the return and a ceiling on the risk. The portfolios that satisfy both bounds are the near optimal region. The result is the analytic centre of that region, the point that maximises the product of the margins of its inequalities.

# Mathematical definition

The near optimal region holds the portfolios whose return is at least ``\\epsilon_{1}`` and whose risk is at most ``\\epsilon_{2}``:

```math
\\begin{align}
\\mathrm{ret} &\\geq \\epsilon_{1}\\,, \\\\
R(\\boldsymbol{w}) &\\leq \\epsilon_{2}\\,, \\\\
\\boldsymbol{w} &\\in \\mathcal{W}\\,.
\\end{align}
```

The two bounds are the return and the risk of the anchor of `obj`, moved by one part in ``m`` of the span of the other two anchors:

```math
\\begin{align}
\\epsilon_{1} &= \\mathrm{ret}(\\boldsymbol{w}_{\\mathrm{opt}}) - \\frac{\\mathrm{ret}(\\boldsymbol{w}_{\\max}) - \\mathrm{ret}(\\boldsymbol{w}_{\\min})}{m}\\,, \\\\
\\epsilon_{2} &= R(\\boldsymbol{w}_{\\mathrm{opt}}) + \\frac{R(\\boldsymbol{w}_{\\max}) - R(\\boldsymbol{w}_{\\min})}{m}\\,.
\\end{align}
```

The result minimises the logarithmic barrier of the region:

```math
\\begin{align}
\\underset{\\boldsymbol{w}}{\\min} \\; &- \\ln\\left(\\mathrm{ret} - \\epsilon_{1}\\right) - \\ln\\left(\\epsilon_{2} - R(\\boldsymbol{w})\\right) - \\sum_{i \\in \\mathcal{L}} \\ln\\left(w_{i} - w_{l,i}\\right) - \\sum_{i \\in \\mathcal{U}} \\ln\\left(w_{u,i} - w_{i}\\right) \\\\
\\text{s.t.} \\quad &\\boldsymbol{w} \\in \\mathcal{W}\\,.
\\end{align}
```

Section 11.4 of [cajas2025](@cite) states the region for a book with ``\\boldsymbol{w} \\geq \\boldsymbol{0}`` and a unit budget, and its barrier holds the term ``-\\ln(w_{i})`` of the lower bound. Its Listing 11.13 also holds the term ``-\\ln(1 - w_{i})`` of the upper bound. The barrier above has one term for each finite weight bound, so it is the barrier of Section 8.5.3 of [boydvandenberghe2004](@cite) for the bounds of `opt.wb`. With the default bounds ``0`` and ``1``, the two barriers are equal. An asset whose two bounds are equal has a fixed weight. That is an equality, so it has no term.

A positive scale of one inequality does not move its analytic centre. So the scale of the constraints, `opt.sc`, does not move the result, and the combination weight of a single risk measure does not move it either.

A [`Frontier`](@ref) in `opt` makes `obj` give one anchor ``\\boldsymbol{w}_{\\mathrm{opt}}`` for each point of the sweep, and the result holds one centre for each point.

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:W_feas]) [`UnconstrainedNearOptimalCentring`](@ref) and [`ConstrainedNearOptimalCentring`](@ref) state which constraints of `opt` it holds.
  - $(math_dict[:R_w]) The anchors read it with [`near_optimal_centring_risks`](@ref), which leaves out a measure with `rke = false`, as the model does.
  - $(math_dict[:ret_model]) The anchors read it with [`resolved_expected_return`](@ref).
  - ``\\boldsymbol{w}_{\\min}``, ``\\boldsymbol{w}_{\\mathrm{opt}}``, ``\\boldsymbol{w}_{\\max}``: The anchors of minimum risk, of `obj`, and of maximum return, the fields `min_risk_w`, `opt_w` and `max_return_w` when they are given.
  - ``m``: Number of bins, `bins`. The default is ``T / N``, so a wider universe or a shorter history gives a wider region.
  - ``w_{l,i}``, ``w_{u,i}``: Lower and upper weight bounds of asset ``i``, from `opt.wb`.
  - ``\\mathcal{L}``, ``\\mathcal{U}``: The assets whose lower bound, and whose upper bound, is finite and differs from the other bound, see [`barrier_weight_bounds`](@ref).
  - ``T``, ``N``: Number of observations and number of assets.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NearOptimalCentring(;
        opt::JuMPOptimiser,
        r::TD{<:RM_VecRM} = StandardDeviation(),
        obj::TD_Option{<:AbstractObjectiveFunction} = MinimumRisk(),
        bins::Option{<:Number} = nothing,
        min_risk_w::TD_Option{<:VecNum} = nothing,
        min_risk_w_ini::TD_Option{<:VecNum} = nothing,
        opt_w::TD_Option{<:VecNum_VecVecNum} = nothing,
        opt_w_ini::TD_Option{<:VecNum_VecVecNum} = nothing,
        max_return_w::TD_Option{<:VecNum} = nothing,
        max_return_w_ini::TD_Option{<:VecNum} = nothing,
        constraints::AbstractNearOptimalCentringAlgorithm = UnconstrainedNearOptimalCentring(),
        fb::TDO_Option{<:OptE_Opt} = nothing
    ) -> NearOptimalCentring

Keywords correspond to the struct's fields. A field of the type [`TD`](@ref), [`TD_Option`](@ref) or [`TDO_Option`](@ref) can hold a [`TimeDependent`](@ref) schedule in place of a static value. The risk measures, the objective, the anchor weights, the initial weights and the fallback define the problem, so a cross-validation fold loop resolves them for each fold. An `optimise` outside a fold loop uses the static default of each field. `bins` and `constraints` control the solve, and they stay static.

## Validation

  - If `r` is a vector: `!isempty(r)`.
  - If `min_risk_w` is a vector: `!isempty(min_risk_w)`.
  - If `min_risk_w_ini` is a vector: `!isempty(min_risk_w_ini)`.
  - If `opt_w` is a vector: `!isempty(opt_w)`.
  - If `opt_w_ini` is a vector: `!isempty(opt_w_ini)`.
  - If `max_return_w` is a vector: `!isempty(max_return_w)`.
  - If `max_return_w_ini` is a vector: `!isempty(max_return_w_ini)`.
  - If `bins` is a number: `isfinite(bins) && bins > 0`.
  - A schedule in `fb`: `bind !== :nearest`.
  - The constructor refuses a risk expression that is identically zero, and a return expression that is identically zero. The barrier reads both expressions, see [`assert_risk_measure_required`](@ref) and [`assert_return_term_required`](@ref).
  - Each schedule, with the static defaults in the place of the other schedules, must build an estimator, see [`assert_time_dependent_substitution`](@ref).
  - If `r` holds a [`DataBenchmarkTracking`](@ref): `opt.pe` must not state `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).
  - A risk measure whose expression is a `JuMP.QuadExpr` logs a warning, because the barrier needs an affine or a conic risk. The variance with SDP constraints is the trace of a matrix, which is affine, so it works.
  - A part that states no source and reads the raw returns, beside a part that states `x_src = ExcessSource()`, logs one warning that names its path, see [`warn_raw_readers`](@ref). The constructor then builds the estimator as configured.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `opt`: Recursively updated through [`factory`](@ref).
  - `r`: Recursively updated through [`factory`](@ref).
  - `fb`: Recursively updated through [`factory`](@ref).

## View parameters

`NearOptimalCentring` defines its own [`port_opt_view`](@ref) method. It does not derive one from the field tags.

  - The method reads the returns matrix `X` as its third argument. When `opt.pe` holds a prior result, the method uses `opt.pe.X` in place of `X`. So the views of the children read the observations of the prior, and not the matrix of the caller.
  - `opt` and `r` recurse through [`port_opt_view`](@ref) with that matrix.
  - `fb` recurses through [`view_child`](@ref) with that matrix.
  - The six weight vectors `min_risk_w`, `min_risk_w_ini`, `opt_w`, `opt_w_ini`, `max_return_w` and `max_return_w_ini` are sliced to the selected assets.
  - `obj`, `bins` and `constraints` pass through unchanged.

# Related

  - [`optimise`](@ref)
  - [`NearOptimalCentringResult`](@ref)
  - [`AbstractRiskJuMPOptimisationEstimator`](@ref)
  - [`MeanRisk`](@ref)
  - [`AbstractNearOptimalCentringAlgorithm`](@ref)
  - [`near_optimal_centring_setup`](@ref)
  - [`set_near_optimal_centring_constraints!`](@ref)
  - [`NearOptimalSetup`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:cajas2019noc])
  - $(ref_dict[:degraaf2016])
  - $(ref_dict[:cajas2025]) Section 11.4, Equations 11.30 to 11.32. $(ref_dict[:no_original_source])
  - $(ref_dict[:boydvandenberghe2004]) Section 8.5.3, Problem 8.18.
"""
@propagatable @concrete struct NearOptimalCentring <: AbstractRiskJuMPOptimisationEstimator
    """
    $(field_dict[:opt_jmp])
    """
    @fprop opt
    """
    $(field_dict[:r_opt])
    """
    @fprop r
    """
    $(field_dict[:obj])
    """
    obj
    """
    Number of bins ``m``. The near optimal region extends one part in ``m`` of the span of the anchors past the anchor of `obj`. If `nothing`, ``m = T / N``.
    """
    bins
    """
    $(field_dict[:min_risk_w_noc])
    """
    min_risk_w
    """
    $(field_dict[:min_risk_w_ini])
    """
    min_risk_w_ini
    """
    $(field_dict[:opt_w_noc])
    """
    opt_w
    """
    $(field_dict[:opt_w_ini])
    """
    opt_w_ini
    """
    $(field_dict[:max_return_w_noc])
    """
    max_return_w
    """
    $(field_dict[:max_return_w_ini])
    """
    max_return_w_ini
    """
    Near Optimal Centering algorithm variant. It selects the constraints that the centring model builds, so it selects the settings of `opt` that the model reads. [`ConstrainedNearOptimalCentring`](@ref) reads all of them. The default [`UnconstrainedNearOptimalCentring`](@ref) reads the settings that its docstring lists.
    """
    constraints
    """
    $(field_dict[:fb])
    """
    @fprop fb
    function NearOptimalCentring(opt::JuMPOptimiser, r::TD{<:RM_VecRM},
                                 obj::TD_Option{<:AbstractObjectiveFunction},
                                 bins::Option{<:Number}, min_risk_w::TD_Option{<:VecNum},
                                 min_risk_w_ini::TD_Option{<:VecNum},
                                 opt_w::TD_Option{<:VecNum_VecVecNum},
                                 opt_w_ini::TD_Option{<:VecNum_VecVecNum},
                                 max_return_w::TD_Option{<:VecNum},
                                 max_return_w_ini::TD_Option{<:VecNum},
                                 constraints::AbstractNearOptimalCentringAlgorithm,
                                 fb::TDO_Option{<:OptE_Opt})
        assert_no_nearest_bind_optimiser_schedule(fb, :fb, :NearOptimalCentring)
        assert_risk_measure_required(r, :NearOptimalCentring;
                                     flag = zero_risk_expression_flag)
        assert_return_term_required(opt.ret, :NearOptimalCentring)
        if isa(r, AbstractVector)
            @argcheck(!isempty(r), IsEmptyError("r cannot be empty"))
            if any(x -> isa(x, QuadExpressionRiskMeasures), r)
                @warn("Risk measures that produce JuMP.QuadExpr risk expressions are not guaranteed to work. The variance with SDP constraints works because the risk measure is the trace of a matrix, an affine expression.",
                      maxlog = log_limit(:warn), _id = @log_id(typeof(r)))
            end
        elseif isa(r, QuadExpressionRiskMeasures)
            @warn("Risk measures that produce JuMP.QuadExpr risk expressions are not guaranteed to work. The variance with SDP constraints works because the risk measure is the trace of a matrix, an affine expression.",
                  maxlog = log_limit(:warn), _id = @log_id(typeof(r)))
        end
        if isa(min_risk_w, AbstractVector)
            @argcheck(!isempty(min_risk_w), IsEmptyError("min_risk_w cannot be empty"))
        end
        if isa(min_risk_w_ini, AbstractVector)
            @argcheck(!isempty(min_risk_w_ini),
                      IsEmptyError("min_risk_w_ini cannot be empty"))
        end
        if isa(opt_w, AbstractVector)
            @argcheck(!isempty(opt_w), IsEmptyError("opt_w cannot be empty"))
        end
        if isa(opt_w_ini, AbstractVector)
            @argcheck(!isempty(opt_w_ini), IsEmptyError("opt_w_ini cannot be empty"))
        end
        if isa(max_return_w, AbstractVector)
            @argcheck(!isempty(max_return_w), IsEmptyError("max_return_w cannot be empty"))
        end
        if isa(max_return_w_ini, AbstractVector)
            @argcheck(!isempty(max_return_w_ini),
                      IsEmptyError("max_return_w_ini cannot be empty"))
        end
        if isa(bins, Number)
            @argcheck(isfinite(bins) && bins > 0,
                      DomainError(bins, "bins must be finite and > 0"))
        end
        assert_time_dependent_substitution(NearOptimalCentring,
                                           (; opt, r, obj, bins, min_risk_w, min_risk_w_ini,
                                            opt_w, opt_w_ini, max_return_w,
                                            max_return_w_ini, constraints, fb),
                                           near_optimal_centring_td_defaults())
        assert_data_benchmark_prior(r, opt.pe, :r, :NearOptimalCentring, "opt.pe")
        fs = (opt, r, obj, bins, min_risk_w, min_risk_w_ini, opt_w, opt_w_ini, max_return_w,
              max_return_w_ini, constraints, fb)
        est = new{map(typeof, fs)...}(opt, r, obj, bins, min_risk_w, min_risk_w_ini, opt_w,
                                      opt_w_ini, max_return_w, max_return_w_ini,
                                      constraints, fb)
        warn_raw_readers(est)
        return est
    end
end
function NearOptimalCentring(; opt::JuMPOptimiser, r::TD{<:RM_VecRM} = StandardDeviation(),
                             obj::TD_Option{<:AbstractObjectiveFunction} = MinimumRisk(),
                             bins::Option{<:Number} = nothing,
                             min_risk_w::TD_Option{<:VecNum} = nothing,
                             min_risk_w_ini::TD_Option{<:VecNum} = nothing,
                             opt_w::TD_Option{<:VecNum_VecVecNum} = nothing,
                             opt_w_ini::TD_Option{<:VecNum_VecVecNum} = nothing,
                             max_return_w::TD_Option{<:VecNum} = nothing,
                             max_return_w_ini::TD_Option{<:VecNum} = nothing,
                             constraints::AbstractNearOptimalCentringAlgorithm = UnconstrainedNearOptimalCentring(),
                             fb::TDO_Option{<:OptE_Opt} = nothing)::NearOptimalCentring
    return NearOptimalCentring(opt, r, obj, bins, min_risk_w, min_risk_w_ini, opt_w,
                               opt_w_ini, max_return_w, max_return_w_ini, constraints, fb)
end
function time_dependent_field_defaults(::NearOptimalCentring)::NamedTuple
    return near_optimal_centring_td_defaults()
end
# `solve_noc!` sweeps every frontier of the model.
function assert_frontier_sweep_owner(::JuMP.Model, ::NearOptimalCentring)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` if a part of `opt` needs the previous portfolio weights.

The parts are each field that holds a [`TimeDependent`](@ref) schedule, the JuMP optimiser `opt.opt`, the risk measures `opt.r` and the fallback `opt.fb`.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`PreviousWeightsFunction`](@ref)
"""
function needs_previous_weights(opt::NearOptimalCentring)
    return (any(f -> needs_previous_weights(getfield(opt, f)),
                time_dependent_fields(opt)) ||
            needs_previous_weights(opt.opt) ||
            needs_previous_weights(opt.r) ||
            needs_previous_weights(opt.fb))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a copy of [`NearOptimalCentring`](@ref) for the assets `i`.

# Algorithm

 1. If `noc.opt.pe` holds a prior result, replace `X` with its matrix `noc.opt.pe.X`.
 2. View `opt` and `r` through [`port_opt_view`](@ref), and `fb` through [`view_child`](@ref), with that matrix.
 3. Slice the six weight vectors `min_risk_w`, `min_risk_w_ini`, `opt_w`, `opt_w_ini`, `max_return_w` and `max_return_w_ini` to `i`.
 4. Build the estimator, with `obj`, `bins` and `constraints` unchanged.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(noc::NearOptimalCentring, i, X::MatNum, args...)::NearOptimalCentring
    X = isa(noc.opt.pe, AbstractPriorResult) ? noc.opt.pe.X : X
    opt = port_opt_view(noc.opt, i, X)
    r = port_opt_view(noc.r, i, X)
    min_risk_w = nothing_scalar_array_view(noc.min_risk_w, i)
    min_risk_w_ini = nothing_scalar_array_view(noc.min_risk_w_ini, i)
    opt_w = nothing_scalar_array_view(noc.opt_w, i)
    opt_w_ini = nothing_scalar_array_view(noc.opt_w_ini, i)
    max_return_w = nothing_scalar_array_view(noc.max_return_w, i)
    max_return_w_ini = nothing_scalar_array_view(noc.max_return_w_ini, i)
    return NearOptimalCentring(; constraints = noc.constraints, r = r, obj = noc.obj,
                               opt = opt, bins = noc.bins, min_risk_w = min_risk_w,
                               min_risk_w_ini = min_risk_w_ini, opt_w = opt_w,
                               opt_w_ini = opt_w_ini, max_return_w = max_return_w,
                               max_return_w_ini = max_return_w_ini,
                               fb = view_child(noc.fb, i, X))
end
"""
    near_optimal_centring_risks(scalariser, r, pr, fees, slv, min_risk_w, opt_w, max_return_w)

Return the risk of the three anchor portfolios of [`NearOptimalCentring`](@ref).

The barrier compares these values with the model's `:risk` expression, so each value has the units of that expression. The model drops the combination weight `scale` of a single measure, so the method for one measure does not apply it. The model combines a vector of measures with their weights, so the method for a vector applies each `scale` and then the scalariser. The model leaves out a measure whose `settings.rke` is `false`, and so does the method for a vector.

# Algorithm

 1. For a vector of measures, leave out each measure whose `settings.rke` is `false`.
 2. Fit the measures to the prior and the solvers with [`factory`](@ref).
 3. For one measure, return the risk of `min_risk_w`, of `opt_w` and of `max_return_w` from [`expected_risk`](@ref).
 4. For a vector of measures, compute the three risks of each measure times its `settings.scale`, and combine the measures with `scalariser`.

# Arguments

  - `scalariser`: AbstractScalariser of a vector of measures, such as [`SumScalariser`](@ref). The method for one measure does not read it.
  - `r`: Risk measure or vector of risk measures.
  - `pr`: Prior result.
  - `fees`: Fees, or `nothing`.
  - `slv`: Solver or vector of solvers.
  - $(arg_dict[:min_risk_w])
  - $(arg_dict[:opt_w])
  - $(arg_dict[:max_return_w])

# Returns

  - `(min_risk_rk, risk_opt, max_return_rk)`: The risks of the three anchors. `risk_opt` is a vector when `opt_w` holds one anchor for each point of a frontier sweep.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`near_optimal_centring_setup`](@ref)
"""
function near_optimal_centring_risks(::Any, r::AbstractRiskMeasure, pr::AbstractPriorResult,
                                     fees::Option{<:Fees}, slv::Slv_VecSlv,
                                     min_risk_w::VecNum, opt_w::VecNum_VecVecNum,
                                     max_return_w::VecNum)
    X = pr.X
    r = factory(r, pr, slv)
    # No `scale` here. The barrier compares these targets against the model's `:risk`
    # expression, and the model drops a lone measure's combination weight, so the two sides
    # must agree. The vector method below does apply it, because there the measures combine.
    min_risk_rk = expected_risk(r, min_risk_w, X, fees)
    risk_opt = expected_risk(r, opt_w, X, fees)
    max_return_rk = expected_risk(r, max_return_w, X, fees)
    return min_risk_rk, risk_opt, max_return_rk
end
function near_optimal_centring_risks(sca::Option{<:AbstractScalariser}, rs::VecRM,
                                     pr::AbstractPriorResult, fees::Option{<:Fees},
                                     slv::Option{<:Slv_VecSlv}, min_risk_w::VecNum,
                                     opt_w::VecNum_VecVecNum, max_return_w::VecNum)
    X = pr.X
    # The model leaves a measure with `rke = false` out of `:risk`. The constructor refuses a
    # vector with no other measure, so one is left.
    rs = factory(filter(r -> r.settings.rke, rs), pr, slv)
    return scalarise(sca, rs) do r
        scale = r.settings.scale
        return (expected_risk(r, min_risk_w, X, fees) * scale,
                expected_risk(r, opt_w, X, fees) * scale,
                expected_risk(r, max_return_w, X, fees) * scale)
    end
end
"""
$(DocStringExtensions.TYPEDEF)

The data that [`near_optimal_centring_setup`](@ref) computes before the centring model of [`NearOptimalCentring`](@ref) is built.

It holds the three anchors, the bounds ``\\epsilon_{1}`` and ``\\epsilon_{2}`` of the near optimal region, the returns of the anchors, the risk measures and the optimiser that the centring model reads, and the return codes of the anchor sub-problems.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`NearOptimalCentring`](@ref)
  - [`near_optimal_centring_setup`](@ref)
"""
@concrete struct NearOptimalSetup <: AbstractResult
    """
    $(field_dict[:opt_w])
    """
    opt_w
    """
    $(field_dict[:rk_opt])
    """
    rk_opt
    """
    $(field_dict[:rt_opt])
    """
    rt_opt
    """
    $(field_dict[:rk_delta])
    """
    rk_delta
    """
    $(field_dict[:rt_delta])
    """
    rt_delta
    """
    $(field_dict[:min_risk_rt])
    """
    min_risk_rt
    """
    $(field_dict[:max_return_rt])
    """
    max_return_rt
    """
    $(field_dict[:rt_ends])
    """
    rt_ends
    """
    $(field_dict[:min_risk_w])
    """
    min_risk_w
    """
    $(field_dict[:max_return_w])
    """
    max_return_w
    """
    $(field_dict[:r_opt])
    """
    r
    """
    $(field_dict[:opt_jmp])
    """
    opt
    """
    $(field_dict[:attrs_noc])
    """
    attrs
    """
    $(field_dict[:min_risk_w_retcode])
    """
    min_risk_w_retcode
    """
    $(field_dict[:opt_w_retcode])
    """
    opt_w_retcode
    """
    $(field_dict[:max_return_w_retcode])
    """
    max_return_w_retcode
    # Weight and target fields take frontier-safe unions: the sub-problem weights may be a
    # single vector or (in frontier mode) a vector of vectors, and the risk/return targets
    # may likewise be a scalar or a vector.
    function NearOptimalSetup(opt_w::VecNum_VecVecNum, rk_opt::Union{Number, VecNum},
                              rt_opt::Union{Number, VecNum},
                              rk_delta::Union{Number, VecNum},
                              rt_delta::Union{Number, VecNum},
                              min_risk_rt::Union{Number, VecNum},
                              max_return_rt::Union{Number, VecNum},
                              rt_ends::Option{<:VecPair}, min_risk_w::VecNum_VecVecNum,
                              max_return_w::VecNum_VecVecNum, r::RM_VecRM,
                              opt::JuMPOptimiser, attrs::ResolvedJuMPOptimiser,
                              min_risk_w_retcode::AbstractOptimisationReturnCode,
                              opt_w_retcode::OptRetCode_VecOptRetCode,
                              max_return_w_retcode::AbstractOptimisationReturnCode)
        fs = (opt_w, rk_opt, rt_opt, rk_delta, rt_delta, min_risk_rt, max_return_rt,
              rt_ends, min_risk_w, max_return_w, r, opt, attrs, min_risk_w_retcode,
              opt_w_retcode, max_return_w_retcode)
        return new{map(typeof, fs)...}(opt_w, rk_opt, rt_opt, rk_delta, rt_delta,
                                       min_risk_rt, max_return_rt, rt_ends, min_risk_w,
                                       max_return_w, r, opt, attrs, min_risk_w_retcode,
                                       opt_w_retcode, max_return_w_retcode)
    end
end
function NearOptimalSetup(; opt_w::VecNum_VecVecNum, rk_opt::Union{Number, VecNum},
                          rt_opt::Union{Number, VecNum}, rk_delta::Union{Number, VecNum},
                          rt_delta::Union{Number, VecNum},
                          min_risk_rt::Union{Number, VecNum},
                          max_return_rt::Union{Number, VecNum},
                          rt_ends::Option{<:VecPair} = nothing,
                          min_risk_w::VecNum_VecVecNum, max_return_w::VecNum_VecVecNum,
                          r::RM_VecRM, opt::JuMPOptimiser, attrs::ResolvedJuMPOptimiser,
                          min_risk_w_retcode::AbstractOptimisationReturnCode,
                          opt_w_retcode::OptRetCode_VecOptRetCode,
                          max_return_w_retcode::AbstractOptimisationReturnCode)::NearOptimalSetup
    return NearOptimalSetup(opt_w, rk_opt, rt_opt, rk_delta, rt_delta, min_risk_rt,
                            max_return_rt, rt_ends, min_risk_w, max_return_w, r, opt, attrs,
                            min_risk_w_retcode, opt_w_retcode, max_return_w_retcode)
end
"""
    near_optimal_centring_setup(noc::NearOptimalCentring, rd::Option{<:ReturnsResult};
                                 blocks::Tuple = (), kwargs...)

Solve the anchors of [`NearOptimalCentring`](@ref), and compute the bounds of its near optimal region.

# Algorithm

 1. Process the optimiser into its attributes with [`resolve_jump_optimiser`](@ref), with the blocks of `blocks`, reduce `noc` and `rd` to the investable universe, bind a data benchmark to the rows of the view, and fit the uncertainty sets of the risk measures on them with [`ucs_risk_measure`](@ref). Give the blocks after the first of the bundle to every anchor sub-problem below, viewed at the investable universe, with [`constraint_block_steps`](@ref).
 2. If an anchor of minimum risk or of maximum return is missing, if the variant is [`UnconstrainedNearOptimalCentring`](@ref), or if a return term holds a [`Frontier`](@ref), make the copies of the risk measures and of the optimiser without bounds. The copies keep their uncertainty sets, so every anchor and the centring model read the same worst case.
 3. Solve each missing anchor as a [`MeanRisk`](@ref) problem. The anchors of minimum risk and of maximum return solve with the copies without bounds, and the anchor of `obj` solves with `r` and `opt` as they are.
 4. For the unconstrained variant, replace `r` and `opt` with the copies without bounds, which the centring model reads.
 5. Compute the risks of the anchors with [`near_optimal_centring_risks`](@ref) on `r`, and their returns with [`resolved_expected_return`](@ref) on the return terms of `opt`. Thus each anchor is a value of the expression that the centring model bounds. A term with a fitted uncertainty set gives its worst-case return, through [`ucs_expected_return`](@ref).
 6. For each return term that holds a [`Frontier`](@ref), compute its span with [`return_term_ends`](@ref).
 7. Compute ``\\epsilon_{2} = R(\\boldsymbol{w}_{\\mathrm{opt}}) + (R(\\boldsymbol{w}_{\\max}) - R(\\boldsymbol{w}_{\\min})) / m`` and ``\\epsilon_{1} = \\mathrm{ret}(\\boldsymbol{w}_{\\mathrm{opt}}) - (\\mathrm{ret}(\\boldsymbol{w}_{\\max}) - \\mathrm{ret}(\\boldsymbol{w}_{\\min})) / m``, with ``m = T / N`` when `bins` is `nothing`.

# Arguments

  - `noc::NearOptimalCentring`: The estimator.
  - $(arg_dict[:rd])
  - `blocks`: The blocks after the block of `noc.opt`, the keyword `blocks` of [`resolve_jump_optimiser`](@ref).
  - `kwargs...`: Keyword arguments passed to [`resolve_jump_optimiser`](@ref).

# Returns

  - `setup::NearOptimalSetup`: The anchors, the bounds of the region and the return codes of the anchor sub-problems.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`NearOptimalSetup`](@ref)
  - [`near_optimal_centring_risks`](@ref)
"""
function near_optimal_centring_setup(noc::NearOptimalCentring, rd::Option{<:ReturnsResult};
                                     blocks::Tuple = (), kwargs...)
    min_risk_w = noc.min_risk_w
    opt_w = noc.opt_w
    max_return_w = noc.max_return_w
    w_min_flag = isnothing(min_risk_w)
    w_opt_flag = isnothing(opt_w)
    w_max_flag = isnothing(max_return_w)
    min_risk_w_retcode = OptimisationSuccess()
    opt_w_retcode = OptimisationSuccess()
    max_return_w_retcode = OptimisationSuccess()
    unconstrained = isa(noc.constraints, UnconstrainedNearOptimalCentring)
    attrs = resolve_jump_optimiser(noc.opt, rd; blocks = blocks, kwargs...)
    # An optimiser holds one block, so the other blocks reach each corner solve as the
    # keyword of its entry, reduced to the universe of the bundle.
    sblocks = constraint_block_steps(blocks, attrs)
    # The corner solves below run the head's own `opt`, `r` and anchor weights against
    # `rd`, so the head is reduced before any of them, and before the optimiser is
    # repackaged from the bundle. `optimise_once` takes the same view of its own locals.
    noc, rd = investable_view(noc, rd, attrs.pr, attrs.imsk, attrs.trading)
    # A data benchmark binds to the rows of the view, and the set of an uncertainty-set
    # variance fits on them, before the corner solves and the risks of the corners read
    # them. So the anchors, the corner solves and the centring model read one fitted set.
    noc = bind_data_benchmark(noc, rd)
    noc, attrs = joint_period_head(noc, attrs, rd)
    noc = ucs_risk_measure(noc, rd, attrs.pr)
    r = noc.r
    opt = jump_optimiser_from_attributes(noc.opt, attrs)
    # The per-term corner solves need the same unbounded pair the max-return corner uses, so
    # the pair is built whenever a return term declares a frontier bound, even when both
    # anchor portfolios were supplied.
    swept = frontier_return_terms(attrs.ret)
    if w_min_flag || w_max_flag || unconstrained || !isempty(swept)
        nb_r = no_bounds_risk_measure(r)
        nb_opt = no_bounds_optimiser(opt)
    end
    if w_min_flag
        res_min = batch_optimise(MeanRisk(; r = nb_r, obj = MinimumRisk(), opt = nb_opt,
                                          w_ini = noc.min_risk_w_ini), rd; save = false,
                                 blocks = sblocks)
        min_risk_w_retcode = res_min.retcode
        min_risk_w = res_min.w
    end
    if w_opt_flag
        res_opt = batch_optimise(MeanRisk(; r = r, obj = noc.obj, opt = opt,
                                          w_ini = noc.opt_w_ini), rd; save = false,
                                 blocks = sblocks)
        opt_w_retcode = res_opt.retcode
        opt_w = res_opt.w
    end
    if w_max_flag
        res_max = batch_optimise(MeanRisk(; r = nb_r, obj = MaximumReturn(), opt = nb_opt,
                                          w_ini = noc.max_return_w_ini), rd; save = false,
                                 blocks = sblocks)
        max_return_w_retcode = res_max.retcode
        max_return_w = res_max.w
    end
    # The anchors are values of the expressions that the centring model bounds. The
    # unconstrained model reads the copies without bounds, so its anchors read them too.
    if unconstrained
        r, opt = nb_r, nb_opt
    end
    pr = opt.pe
    fees = opt.fees
    ret = opt.ret
    min_risk_rk, rk_opt, max_return_rk = near_optimal_centring_risks(opt.sca, r, pr, fees,
                                                                     opt.slv, min_risk_w,
                                                                     opt_w, max_return_w)
    # The solve has reduced the prior and the fees already.
    rret = factory(ret, pr)
    min_risk_rt = resolved_expected_return(rret, min_risk_w, min_risk_w, pr.X, fees)
    rt_opt = resolved_expected_return(rret, opt_w, opt_w, pr.X, fees)
    max_return_rt = resolved_expected_return(rret, max_return_w, max_return_w, pr.X, fees)
    rt_ends = if isempty(swept)
        nothing
    else
        return_term_ends(swept, attrs.ret, nb_r, nb_opt, rd, pr, fees, min_risk_w,
                         noc.max_return_w_ini; blocks = sblocks)
    end
    ibins = if isnothing(noc.bins)
        T, N = size(pr.X)
        N / T
    else
        inv(noc.bins)
    end
    rk_delta = (max_return_rk - min_risk_rk) * ibins
    rt_delta = (max_return_rt - min_risk_rt) * ibins
    rk_opt = rk_opt ⊕ rk_delta
    rt_opt = rt_opt ⊖ rt_delta
    return NearOptimalSetup(; opt_w = opt_w, rk_opt = rk_opt, rt_opt = rt_opt,
                            rk_delta = rk_delta, rt_delta = rt_delta,
                            min_risk_rt = min_risk_rt, max_return_rt = max_return_rt,
                            rt_ends = rt_ends, min_risk_w = min_risk_w,
                            max_return_w = max_return_w, r = r, opt = opt, attrs = attrs,
                            min_risk_w_retcode = min_risk_w_retcode,
                            opt_w_retcode = opt_w_retcode,
                            max_return_w_retcode = max_return_w_retcode)
end
"""
    frontier_return_terms(ret)

Return the indices of the return terms whose `settings.lb` is a [`Frontier`](@ref).

A term whose `settings.lb` is a vector of numbers states its levels, so it needs no corner
solve and is not in the answer. An empty answer means that no corner solve runs.

# Related

  - [`return_term_ends`](@ref)
  - [`JuMPReturnsSettings`](@ref)
"""
function frontier_return_terms(ret::AbstractJuMPReturnsEstimator)
    return isa(ret.settings.lb, Frontier) ? [1] : Int[]
end
function frontier_return_terms(ret::VecJRE)
    return [i for (i, r) in enumerate(ret) if isa(r.settings.lb, Frontier)]
end
"""
    return_term_ends(swept, ret, nb_r, nb_opt, rd, pr, fees, min_risk_w, w_ini; blocks = ())

Return the span of each return term that holds a [`Frontier`](@ref).

The low end of the span of term ``i`` is its return at the anchor of minimum risk `min_risk_w`.
The high end is its return at the portfolio that maximises term ``i`` alone, so each term
costs one solve. The anchor of maximum return maximises the combined return, so its value
of term ``i`` depends on the `scale` of the other terms, and it can be below the low end.

# Algorithm

 1. For each index ``i`` in `swept`, solve a [`MeanRisk`](@ref) problem with the objective [`MaximumElementReturn`](@ref)`(i)`, the risk measures `nb_r`, the optimiser `nb_opt`, the initial weights `w_ini` and the blocks `blocks`.
 2. Make the pair `i => (rt_min_i, rt_max_i)` of the returns of term ``i`` at `min_risk_w` and at that solution.

# Arguments

  - `swept::VecInt`: Indices of the return terms that hold a [`Frontier`](@ref).
  - `ret`: The return terms of the processed optimiser.
  - `nb_r`: The risk measures without bounds.
  - `nb_opt::JuMPOptimiser`: The optimiser without return bounds.
  - $(arg_dict[:rd])
  - `pr::AbstractPriorResult`: Prior result.
  - `fees`: Fees, or `nothing`.
  - `min_risk_w::VecNum`: Anchor of minimum risk.
  - `w_ini`: Initial weights of each solve, or `nothing`.
  - `blocks`: The blocks after the block of `nb_opt`, on the reduced universe, from [`constraint_block_steps`](@ref).

# Validation

  - Each solve must succeed, `ArgumentError` otherwise.

# Returns

  - A vector of `i => (rt_min_i, rt_max_i)` pairs, one per swept term.

# Related

  - [`frontier_return_terms`](@ref)
  - [`MaximumElementReturn`](@ref)
  - [`compute_ret_lbs`](@ref)
"""
function return_term_ends(swept::VecInt, ret::JRE_VecJRE, nb_r, nb_opt::JuMPOptimiser,
                          rd::Option{<:ReturnsResult}, pr::AbstractPriorResult,
                          fees::Option{<:Fees}, min_risk_w::VecNum, w_ini;
                          blocks::Tuple = ())
    ends = Pair{Int, Tuple{Number, Number}}[]
    for i in swept
        rt = factory(return_term(ret, i), pr)
        res = batch_optimise(MeanRisk(; r = nb_r, obj = MaximumElementReturn(i),
                                      opt = nb_opt, w_ini = w_ini), rd; save = false,
                             blocks = blocks)
        @argcheck(isa(res.retcode, OptimisationSuccess),
                  ArgumentError("maximum-return solve for return term $i failed with retcode $(res.retcode)"))
        push!(ends,
              i => (resolved_expected_return(rt, min_risk_w, min_risk_w, pr.X, fees),
                    resolved_expected_return(rt, res.w, res.w, pr.X, fees)))
    end
    return ends
end
"""
    barrier_weight_bounds(w_lb::VecNum, w_ub::VecNum)

Return the assets whose lower bound and whose upper bound enter the barrier of
[`NearOptimalCentring`](@ref).

A weight bound is an inequality of the near optimal region, so its margin is a term of the
barrier. An infinite bound states no inequality, and it has no term. An asset with
``w_{l,i} = w_{u,i}`` has a fixed weight. That pair is an equality, and an equality has no
term in the barrier: the two margins are zero at every feasible point, so their logarithms
have no finite value.

# Algorithm

 1. Make `il`, the indices ``i`` with a finite ``w_{l,i}`` and ``w_{l,i} \\neq w_{u,i}``.
 2. Make `iu`, the indices ``i`` with a finite ``w_{u,i}`` and ``w_{l,i} \\neq w_{u,i}``.

# Arguments

  - `w_lb::VecNum`: Lower weight bounds, one per asset.
  - `w_ub::VecNum`: Upper weight bounds, one per asset.

# Returns

  - `(il, iu)::Tuple{Vector{Int}, Vector{Int}}`: The assets of the lower terms and of the
    upper terms.

# Related

  - [`set_near_optimal_centring_constraints!`](@ref)
  - [`WeightBounds`](@ref)
"""
function barrier_weight_bounds(w_lb::VecNum, w_ub::VecNum)
    il = [i for i in eachindex(w_lb, w_ub) if isfinite(w_lb[i]) && w_lb[i] != w_ub[i]]
    iu = [i for i in eachindex(w_lb, w_ub) if isfinite(w_ub[i]) && w_lb[i] != w_ub[i]]
    return il, iu
end
"""
    set_near_optimal_centring_constraints!(model::JuMP.Model, wb::WeightBounds, m_rk::Number,
                                            m_rt::Number)

Add the logarithmic barrier of [`NearOptimalCentring`](@ref) to the model, and return it.

Each logarithm is a variable bounded above by an exponential cone, so the barrier is a conic objective. The objective maximises each of these variables, so at the optimum each one equals its logarithm. The barrier reads the risk ceiling `noc_rk` and the return floor `noc_rt` that the caller registers, and [`barrier_weight_bounds`](@ref) selects the weight bounds that have a term.

The two anchor cones divide their slack by a scale, ``m_{R}`` and ``m_{\\mathrm{ret}}``. This subtracts the constant ``\\ln m`` from each logarithm, so the optimum does not move. The scales are the widths `rk_delta` and `rt_delta` of [`NearOptimalSetup`](@ref), which are the slacks of the anchor cones at the anchor of the objective, so each slack is of order one near the centre. [`anchor_cone_scale`](@ref) computes them, and it takes one when the region is degenerate. A slack in the units of the risk is small against the other entries of the cone. With the [`EntropicValueatRisk`](@ref) ceiling of a [`ConstrainedNearOptimalCentring`](@ref) on 5 assets, with Clarabel at its default settings, the undivided cones stopped at `ALMOST_SOLVED` and broke the ceiling by `1.3 %`, or failed. The cones divided by the size of the anchor broke it by `1.4e-5`, or failed. The cones divided by the widths reached `OPTIMAL` at 25, 50 and 75 % of the span of the ceiling, and held it.

!!! note

    The scales give the solver a well-conditioned model, and nothing more. A solver can still stop at an approximate solution. The `check_sol` field of [`Solver`](@ref) decides whether that solution is a success. The default refuses it and tries the next solver.

# JuMP formulation

## Variables

  - `log_risk`, `log_ret`: ``t_{R}``, ``t_{\\mathrm{ret}}``.
  - `log_w`: ``\\boldsymbol{t}_{l}``, one entry for each asset in ``\\mathcal{L}``.
  - `log_delta_w`: ``\\boldsymbol{t}_{u}``, one entry for each asset in ``\\mathcal{U}``.

## Constraints

  - `clog_risk`: ``s\\,(t_{R}, 1, (\\epsilon_{2} - R(\\boldsymbol{w})) / m_{R}) \\in \\mathcal{K}_{\\exp}``, which is ``t_{R} \\leq \\ln((\\epsilon_{2} - R(\\boldsymbol{w})) / m_{R})``.
  - `clog_ret`: ``s\\,(t_{\\mathrm{ret}}, 1, (\\mathrm{ret} - \\epsilon_{1}) / m_{\\mathrm{ret}}) \\in \\mathcal{K}_{\\exp}``, which is ``t_{\\mathrm{ret}} \\leq \\ln((\\mathrm{ret} - \\epsilon_{1}) / m_{\\mathrm{ret}})``.
  - `clog_w[i]`: ``s\\,(t_{l,i}, 1, w_{i} - w_{l,i}) \\in \\mathcal{K}_{\\exp}`` for ``i \\in \\mathcal{L}``.
  - `clog_delta_w[i]`: ``s\\,(t_{u,i}, 1, w_{u,i} - w_{i}) \\in \\mathcal{K}_{\\exp}`` for ``i \\in \\mathcal{U}``.

## Expressions

  - `obj_expr`: ``-\\left(t_{\\mathrm{ret}} + t_{R} + \\sum_{i \\in \\mathcal{L}} t_{l,i} + \\sum_{i \\in \\mathcal{U}} t_{u,i}\\right)``, the barrier.

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:R_w])
  - $(math_dict[:ret_model])
  - ``\\epsilon_{1}``, ``\\epsilon_{2}``: The return floor `noc_rt` and the risk ceiling `noc_rk` of the near optimal region.
  - ``w_{l,i}``, ``w_{u,i}``: Lower and upper weight bounds of asset ``i``, from `wb`.
  - ``\\mathcal{L}``, ``\\mathcal{U}``: The assets that [`barrier_weight_bounds`](@ref) returns.
  - ``m_{R}``, ``m_{\\mathrm{ret}}``: The scales of the anchor cones, `m_rk` and `m_rt`.
  - ``s``: The constraint scale, `sc`.
  - $(math_dict[:K_exp])

# Arguments

  - $(arg_dict[:model])
  - `wb::WeightBounds`: Weight bounds of the model, one entry for each asset.
  - `m_rk::Number`: The scale of the risk cone, the [`anchor_cone_scale`](@ref) of `rk_delta`.
  - `m_rt::Number`: The scale of the return cone, the [`anchor_cone_scale`](@ref) of `rt_delta`.

# Returns

  - `obj_expr`: The barrier, registered under that name.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`set_near_optimal_objective_function!`](@ref)
"""
function set_near_optimal_centring_constraints!(model::JuMP.Model, wb::WeightBounds,
                                                m_rk::Number, m_rt::Number)
    w = get_w(model)
    sc = get_constraint_scale(model)
    w_lb = wb.lb
    w_ub = wb.ub
    risk = get_risk(model)
    ret = get_ret(model)
    rk = shared_get(model, :noc_rk)
    rt = shared_get(model, :noc_rt)
    il, iu = barrier_weight_bounds(w_lb, w_ub)
    JuMP.@variable(model, log_ret)
    JuMP.@variable(model, log_risk)
    JuMP.@variable(model, log_w[il])
    JuMP.@variable(model, log_delta_w[iu])
    JuMP.@constraint(model, clog_risk,
                     [sc * log_risk, sc, sc * (rk - risk) / m_rk] in
                     JuMP.MOI.ExponentialCone())
    JuMP.@constraint(model, clog_ret,
                     [sc * log_ret, sc, sc * (ret - rt) / m_rt] in
                     JuMP.MOI.ExponentialCone())
    JuMP.@constraint(model, clog_w[i = il],
                     [sc * log_w[i], sc, sc * (w[i] - w_lb[i])] in
                     JuMP.MOI.ExponentialCone())
    JuMP.@constraint(model, clog_delta_w[i = iu],
                     [sc * log_delta_w[i], sc, sc * (w_ub[i] - w[i])] in
                     JuMP.MOI.ExponentialCone())
    JuMP.@expression(model, obj_expr,
                     -(log_ret +
                       log_risk +
                       sum(log_w[i] for i in il) +
                       sum(log_delta_w[i] for i in iu)))
    return obj_expr
end
"""
    set_near_optimal_objective_function!(alg, model, noc, attrs, m_rk, m_rt)

Set the Near Optimal Centering objective function in the JuMP model.

The objective minimises ``s_{o}`` times the barrier of [`set_near_optimal_centring_constraints!`](@ref). For [`ConstrainedNearOptimalCentring`](@ref), it also holds the [Objective Penalty](@ref add_to_objective_penalty!), which holds the Custom Objective Terms of `opt.cobj`.

The middle of the constrained variant, [`assemble_jump_model!`](@ref), adds the Custom Objective Terms to the Objective Penalty, with the objective [`MinimumRisk`](@ref) of the assembly, and not `noc.obj`. The centring solve minimises the barrier, and `noc.obj` is the objective of the anchor sub-problem.

The middle of [`UnconstrainedNearOptimalCentring`](@ref) calls no [`add_custom_objective_term!`](@ref), and its objective calls no [`add_penalty_to_objective!`](@ref), so `opt.cobj` prices the anchor sub-problems and not the centring solve. No builder of that variant adds to the Objective Penalty, so the penalty is empty, and its omission changes no number.

# Algorithm

 1. Add the barrier with [`set_near_optimal_centring_constraints!`](@ref).
 2. For [`ConstrainedNearOptimalCentring`](@ref), add the Objective Penalty with [`add_penalty_to_objective!`](@ref).
 3. Set the objective to minimise ``s_{o}`` times that expression, where ``s_{o}`` is the objective scale `so`.

# JuMP formulation

## Objective

  - ``\\min\\; s_{o}\\, b``, where ``b`` is `obj_expr` of [`set_near_optimal_centring_constraints!`](@ref). For [`ConstrainedNearOptimalCentring`](@ref), ``b`` also holds the Custom Objective Terms and the Objective Penalty.

# Arguments

  - `alg`: [`UnconstrainedNearOptimalCentring`](@ref) or [`ConstrainedNearOptimalCentring`](@ref).
  - $(arg_dict[:model])
  - `noc::NearOptimalCentring`: The estimator. The method reads no field of it.
  - `attrs::ResolvedJuMPOptimiser`: The resolved bundle of the optimiser.
  - `m_rk::Number`, `m_rt::Number`: The scales of the anchor cones of [`set_near_optimal_centring_constraints!`](@ref).

# Returns

  - `nothing`.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`set_near_optimal_centring_constraints!`](@ref)
  - [`solve_noc!`](@ref)
"""
function set_near_optimal_objective_function!(::UnconstrainedNearOptimalCentring,
                                              model::JuMP.Model, ::NearOptimalCentring,
                                              attrs::ResolvedJuMPOptimiser, m_rk::Number,
                                              m_rt::Number)
    so = get_objective_scale(model)
    obj_expr = set_near_optimal_centring_constraints!(model, attrs.wb, m_rk, m_rt)
    JuMP.@objective(model, Min, so * obj_expr)
    return nothing
end
function set_near_optimal_objective_function!(::ConstrainedNearOptimalCentring,
                                              model::JuMP.Model, ::NearOptimalCentring,
                                              attrs::ResolvedJuMPOptimiser, m_rk::Number,
                                              m_rt::Number)
    so = get_objective_scale(model)
    obj_expr = set_near_optimal_centring_constraints!(model, attrs.wb, m_rk, m_rt)
    obj_expr = add_penalty_to_objective!(model, 1, obj_expr)
    JuMP.@objective(model, Min, so * obj_expr)
    return nothing
end
"""
    solve_noc!(noc, model, rk_opt, rt_opt, s_rk, s_rt, opt, attrs, args...)

Register the bounds of the near optimal region, set the barrier objective, and solve the centring model.

`s_rk` and `s_rt` divide the anchor cones of the barrier, see [`set_near_optimal_centring_constraints!`](@ref).

# Algorithm

The method dispatches on the type of the bounds, on the variant, and on the frontiers that the model registers.

 1. With one risk ceiling and one return floor, register them as the constant expressions `noc_rk` and `noc_rt`, set the objective with [`set_near_optimal_objective_function!`](@ref), and solve once.
 2. With a vector of bounds, one for each point of a sweep, register `noc_rk` and `noc_rt` as parameters with [`set_noc_anchor_parameters!`](@ref).
 3. For [`UnconstrainedNearOptimalCentring`](@ref), solve once for each point, with the bounds of that point. A point whose bounds are not finite fails with no solve, see [`set_noc_anchor!`](@ref).
 4. For [`ConstrainedNearOptimalCentring`](@ref), resolve the return frontier with [`compute_ret_lbs`](@ref) and the risk frontier with [`compute_risk_ubs`](@ref), make their parameters, and solve once for each point of the product of the two axes, with the bounds of that point, as in step 3.

# JuMP formulation

## Expressions

  - `noc_rk`: ``\\epsilon_{2}``, the risk ceiling, a constant in step 1.
  - `noc_rt`: ``\\epsilon_{1}``, the return floor, a constant in step 1.

[`set_noc_anchor_parameters!`](@ref) registers the two expressions of a sweep.

# Arguments

  - `noc::NearOptimalCentring`: The estimator.
  - $(arg_dict[:model])
  - `rk_opt`: Risk ceiling ``\\epsilon_{2}``, or one for each point of a sweep.
  - `rt_opt`: Return floor ``\\epsilon_{1}``, or one for each point of a sweep.
  - `s_rk::Number`: The [`anchor_cone_scale`](@ref) of `rk_delta` of [`NearOptimalSetup`](@ref), which divides the risk cone of the barrier.
  - `s_rt::Number`: The [`anchor_cone_scale`](@ref) of `rt_delta` of [`NearOptimalSetup`](@ref), which divides the return cone of the barrier.
  - `opt::AbstractBaseJuMPOptimisationEstimator`: The optimiser of the centring model.
  - `attrs::ResolvedJuMPOptimiser`: The resolved bundle of the optimiser.
  - `args...`: For the constrained variant, the returns of the anchors, the spans of [`return_term_ends`](@ref), the anchors of minimum risk and of maximum return, and one `Val` flag for each frontier registry.

# Returns

  - `(retcode, sol)` for one solve, or `(retcodes, sols)` for a sweep.

# Related

  - [`NearOptimalCentring`](@ref)
  - [`set_near_optimal_objective_function!`](@ref)
  - [`near_optimal_centring_setup`](@ref)
"""
function solve_noc!(noc::NearOptimalCentring, model::JuMP.Model, rk_opt::Number,
                    rt_opt::Number, s_rk::Number, s_rt::Number,
                    opt::AbstractBaseJuMPOptimisationEstimator,
                    attrs::ResolvedJuMPOptimiser, args...)
    JuMP.@expression(model, noc_rk, rk_opt)
    JuMP.@expression(model, noc_rt, rt_opt)
    set_near_optimal_objective_function!(noc.constraints, model, noc, attrs, s_rk, s_rt)
    return optimise_JuMP_model!(model, noc)
end
function solve_noc!(noc::NearOptimalCentring{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                             <:Any, <:Any, <:Any, <:Any,
                                             <:UnconstrainedNearOptimalCentring},
                    model::JuMP.Model, rk_opts::VecNum, rt_opts::VecNum, s_rk::Number,
                    s_rt::Number, opt::AbstractBaseJuMPOptimisationEstimator,
                    attrs::ResolvedJuMPOptimiser, args...)
    p_rk, p_rt, rk_units, rt_units = set_noc_anchor_parameters!(model, noc, attrs, rk_opts,
                                                                rt_opts, s_rk, s_rt)
    return frontier_sweep!(model, noc, length(rk_opts),
                           i -> set_noc_anchor!(p_rk, p_rt, rk_units, rt_units, i))
end
"""
    set_noc_anchor_parameters!(model, noc, attrs, rk_opts, rt_opts, s_rk, s_rt)

Register the risk ceiling and the return floor of a swept centring model as parameters, and set the objective.

`noc_rk` and `noc_rt` are the risk ceiling ``\\epsilon_{2}`` and the return floor ``\\epsilon_{1}`` of the near optimal region. A sweep moves them from point to point. So each one is a parameter times a constant, the model is built once, and only the values of the parameters change between solves.

The constant is the [`bound_scale`](@ref) of the bounds, so each parameter takes values in ``[-1, 1]``. A parameter with the size of a risk leaves the exponential cones of the barrier badly scaled.

# Algorithm

 1. Compute the constants ``m_{R}`` and ``m_{\\mathrm{ret}}`` with [`bound_scale`](@ref).
 2. Register the parameters `noc_rk_unit` and `noc_rt_unit`, and the expressions `noc_rk` ``= m_{R}`` `noc_rk_unit` and `noc_rt` ``= m_{\\mathrm{ret}}`` `noc_rt_unit`.
 3. Set the objective with [`set_near_optimal_objective_function!`](@ref).
 4. Divide the bounds by the constants.

# JuMP formulation

## Variables

  - `noc_rk_unit`, `noc_rt_unit`: ``p_{R}``, ``p_{\\mathrm{ret}}``, parameters with the start value zero. [`set_noc_anchor!`](@ref) sets their values.

## Expressions

  - `noc_rk`: ``\\epsilon_{2} = m_{R}\\, p_{R}``.
  - `noc_rt`: ``\\epsilon_{1} = m_{\\mathrm{ret}}\\, p_{\\mathrm{ret}}``.

# Arguments

  - $(arg_dict[:model])
  - `noc::NearOptimalCentring`: The estimator, which selects the objective.
  - `attrs::ResolvedJuMPOptimiser`: The resolved bundle of the optimiser.
  - `rk_opts::VecNum`: The risk ceilings, one for each point of the sweep.
  - `rt_opts::VecNum`: The return floors, one for each point of the sweep.
  - `s_rk::Number`, `s_rt::Number`: The scales of the anchor cones, which [`set_near_optimal_objective_function!`](@ref) receives.

# Returns

  - `(p_rk, p_rt, rk_units, rt_units)`: The two parameters, and the bounds in the units of the parameters, which [`set_noc_anchor!`](@ref) writes.

# Related

  - [`set_noc_anchor!`](@ref)
  - [`set_near_optimal_objective_function!`](@ref)
  - [`solve_noc!`](@ref)
  - [`bound_scale`](@ref)
"""
function set_noc_anchor_parameters!(model::JuMP.Model, noc::NearOptimalCentring,
                                    attrs::ResolvedJuMPOptimiser, rk_opts::VecNum,
                                    rt_opts::VecNum, s_rk::Number, s_rt::Number)
    m_rk, m_rt = bound_scale(rk_opts), bound_scale(rt_opts)
    p_rk = JuMP.@variable(model, base_name = "noc_rk_unit",
                          set = JuMP.Parameter(zero(eltype(rk_opts))))
    p_rt = JuMP.@variable(model, base_name = "noc_rt_unit",
                          set = JuMP.Parameter(zero(eltype(rt_opts))))
    JuMP.@expression(model, noc_rk, m_rk * p_rk)
    JuMP.@expression(model, noc_rt, m_rt * p_rt)
    set_near_optimal_objective_function!(noc.constraints, model, noc, attrs, s_rk, s_rt)
    return p_rk, p_rt, rk_opts ./ m_rk, rt_opts ./ m_rt
end
"""
    set_noc_anchor!(p_rk, p_rt, rk_units, rt_units, i)

Set the risk ceiling and the return floor of the centring model to those of sweep point `i`.

It is the hook that [`frontier_sweep!`](@ref) calls before each solve of a swept `NearOptimalCentring`. [`near_optimal_centring_setup`](@ref) computes the bounds of point `i` from the anchor of `obj` at point `i` of the same sweep, and `i` is the flat index that [`frontier_sweep_axes`](@ref) counts. So each point is centred on the near optimal region of its own anchor.

A point whose anchor did not solve has no near optimal region: its bounds are not finite. The hook then writes nothing and returns a failure, so the sweep does not solve that point, and the other points do not change.

# Arguments

  - `p_rk`: The parameter of the risk ceiling.
  - `p_rt`: The parameter of the return floor.
  - `rk_units::VecNum`: The risk ceilings in the units of `p_rk`, in the flat order of the sweep.
  - `rt_units::VecNum`: The return floors in the units of `p_rt`, in the flat order of the sweep.
  - `i::Integer`: The flat index of the sweep point.

# Returns

  - `failure::Option{<:OptimisationFailure}`: `nothing`, or the failure of a point whose bounds are not finite.

# Related

  - [`set_noc_anchor_parameters!`](@ref)
  - [`frontier_sweep!`](@ref)
  - [`near_optimal_centring_setup`](@ref)
"""
function set_noc_anchor!(p_rk, p_rt, rk_units::VecNum, rt_units::VecNum, i::Integer)
    rk, rt = rk_units[i], rt_units[i]
    if !(isfinite(rk) && isfinite(rt))
        return OptimisationFailure(;
                                   res = "the near optimal region of point $i has no finite bounds: its anchor did not solve")
    end
    JuMP.set_parameter_value(p_rk, rk)
    JuMP.set_parameter_value(p_rt, rt)
    return nothing
end
"""
    compute_ret_lbs(ret_frontier::VecPair, ::Nothing)

Return a `NearOptimalCentring` return frontier unchanged.

`nothing` means that no return term holds a [`Frontier`](@ref). Each term states its levels
as a vector of numbers, so there is no span to resolve.

# Arguments

  - `ret_frontier::VecPair`: The `:ret_frontier` Model State entry.
  - `::Nothing`: No per-term spans were computed.

# Returns

  - `ret_frontier`, unchanged.

# Related

  - [`compute_ret_lbs`](@ref)
  - [`NearOptimalCentring`](@ref)
  - [`solve_noc!`](@ref)
"""
function compute_ret_lbs(ret_frontier::VecPair, ::Nothing)
    # Every swept term stated its sweep points as a vector, so there is nothing to compute.
    return ret_frontier
end
"""
    compute_ret_lbs(ret_frontier::VecPair, rt_ends::VecPair)

Resolve the return frontier of a `NearOptimalCentring` from the spans of its setup.

Unlike the method of [`MeanRisk`](@ref), this method solves no corner.
[`near_optimal_centring_setup`](@ref) already solved the anchor of minimum risk and one
maximum-return problem for each term that holds a [`Frontier`](@ref), so this method only
turns each span into its levels.

# Algorithm

 1. Keep an entry whose levels are a vector of numbers.
 2. For an entry of term ``i`` that holds a [`Frontier`](@ref) of `N` points, find the span `i => (rt_min_i, rt_max_i)` in `rt_ends`.
 3. Replace the [`Frontier`](@ref) with `range(rt_min_i, rt_max_i; length = N)`.

# Arguments

  - `ret_frontier::VecPair`: The `:ret_frontier` Model State entry.
  - `rt_ends::VecPair`: The spans of the terms, as `i => (rt_min_i, rt_max_i)`.

# Validation

  - Each term that holds a [`Frontier`](@ref) has a span in `rt_ends`, `ArgumentError` otherwise.

# Returns

  - The return frontier with every span resolved into a range of sweep points.

# Related

  - [`return_term_ends`](@ref)
  - [`NearOptimalCentring`](@ref)
  - [`solve_noc!`](@ref)
"""
function compute_ret_lbs(ret_frontier::VecPair, rt_ends::VecPair)
    ret_frontier = copy(ret_frontier)
    for (j, rtf) in enumerate(ret_frontier)
        expr, front, i = rtf.second
        if isa(front, VecNum)
            continue
        end
        idx = findfirst(x -> x.first == i, rt_ends)
        @argcheck(!isnothing(idx),
                  ArgumentError("no return span was computed for return term $i; `near_optimal_centring_setup` and `set_return_bounds!` disagree about which terms are swept"))
        min_risk_rt, max_return_rt = rt_ends[idx].second
        ret_frontier[j] = rtf.first =>
            (expr, range(min_risk_rt, max_return_rt; length = front.N), i)
    end
    return ret_frontier
end
function solve_noc!(noc::NearOptimalCentring{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                             <:Any, <:Any, <:Any, <:Any,
                                             <:ConstrainedNearOptimalCentring},
                    model::JuMP.Model, rk_opts::VecNum, rt_opts::VecNum, s_rk::Number,
                    s_rt::Number, opt::AbstractBaseJuMPOptimisationEstimator,
                    attrs::ResolvedJuMPOptimiser, ::Any, ::Any, rt_ends::Option{<:VecPair},
                    ::Any, ::Any, ::Val{true}, ::Val{false}, args...)
    ret_frontier = compute_ret_lbs(shared_get(model, :ret_frontier), rt_ends)
    ret_axis = set_ret_frontier_parameters!(model, ret_frontier)
    p_rk, p_rt, rk_units, rt_units = set_noc_anchor_parameters!(model, noc, attrs, rk_opts,
                                                                rt_opts, s_rk, s_rt)
    return frontier_sweep!(model, noc, frontier_sweep_axes(ret_axis, nothing),
                           i -> set_noc_anchor!(p_rk, p_rt, rk_units, rt_units, i))
end
function rebuild_risk_frontier(noc::NearOptimalCentring{<:Any, <:Any, <:Any, <:Any, <:Any,
                                                        <:Any, <:Any, <:Any, <:Any, <:Any,
                                                        <:ConstrainedNearOptimalCentring},
                               pr::AbstractPriorResult, fees::Option{<:Fees},
                               risk_frontier::VecPair, min_risk_w::VecNum,
                               max_return_w::VecNum, idx::VecInt, args...)
    risk_frontier = copy(risk_frontier)
    for i in idx
        r = factory(risk_frontier[i].second[4], pr, noc.opt.slv)
        risk_frontier[i] = _rebuild_risk_frontier(pr, fees, r, risk_frontier, min_risk_w,
                                                  max_return_w, i)
    end
    return risk_frontier
end

export NearOptimalCentring, UnconstrainedNearOptimalCentring,
       ConstrainedNearOptimalCentring, NearOptimalCentringResult
