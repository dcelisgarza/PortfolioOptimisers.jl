"""
    calibrated(x)
    calibrated(x::AbstractVector)

Whether a penalty slot or a norm-ceiling slot holds a Calibration Rule.

A Calibration Rule resolves against the prior result, so a calibrated slot reads the head's rows. The test reads the slot itself and every slot of the term it holds, which [`calibration_slots`](@ref) lists. A vector is calibrated when one of its entries is.

# Returns

  - `::Bool`: `true` when the slot, or a slot of its term, holds a Calibration Rule.

# Related

  - [`rows_needed`](@ref)
  - [`resolve_constraint_block`](@ref)
  - [`is_calibration_rule`](@ref)
"""
function calibrated(x::Any)
    return is_calibration_rule(x) || any(is_calibration_rule, values(calibration_slots(x)))
end
function calibrated(x::AbstractVector)
    return any(calibrated, x)
end
"""
    set_allocation_set_constraints!(model::JuMP.Model, set::BoundedAllocationSet, w::AbstractVector, X, pr = nothing)
    set_allocation_set_constraints!(model::JuMP.Model, set::BoundedAllocationSet, cbr::Nothing)
    set_allocation_set_constraints!(model::JuMP.Model, set::ProgrammeAllocationSet, w::AbstractVector, X, pr = allocation_set_prior(set, X))
    set_allocation_set_constraints!(model::JuMP.Model, set::ProgrammeAllocationSet, cbr::ResolvedConstraintBlock)

Adds the constraints of a resolved Allocation Set to the bare projection model.

The model must already hold `w`, `k`, the two scales and the observation count. On both kinds of set the function adds the weight bounds and the budget of one. On a [`ProgrammeAllocationSet`](@ref) the projection is the owner of the model, and the set is the owner of its block. The projection writes the budget of one, and the block builder [`set_block_constraints!`](@ref) adds every kind of the block, which a JuMP optimiser adds through the same builder. The bounds builder [`set_allocation_risk_return_bounds!`](@ref) adds the risk ceilings and the return floor of the set between the two phases of the block.

The projection programme of [`project`](@ref) calls the three-argument form. It resolves the block of the set through the shared entry of a bare head, [`resolve_projection_entry`](@ref), and gives the set viewed at the Investable Mask and the Result of its block. The four-argument and the five-argument forms are the direct call. They resolve the step themselves, on a model that already holds the width of `w`, so they cannot drop an asset. A direct call refuses an asset that the prior cannot price, with [`assert_set_prior_priced`](@ref), and a distance reader of the set that refuses an asset raises its [`DistanceReaderRefusalError`](@ref). A JuMP head does not call this function. The leader re-solve of [`FollowTheLeader`](@ref) passes the set as a second block of the entry of the head, and [`assemble_jump_model!`](@ref) adds the block with the same builders under the namespace `blk_2_`.

# Algorithm

 1. In the direct call on a programme set, the default of `pr` fits the set's prior on `X` with [`allocation_set_prior`](@ref).
 2. In the direct call on a programme set, resolve the step with [`resolve_allocation_set_step`](@ref), which gives the set after `factory(set, w)` and the Result `cbr` of its block, and call the three-argument form.
 3. On a bounded set, add the weight bounds and the budget of one with [`set_allocation_set_bounds!`](@ref), and return `set.wb` with no block Result.
 4. On a programme set, add the budget of one with [`set_budget_constraints!`](@ref). Add the block, the ceilings and the floor with [`add_allocation_set_block!`](@ref) under the empty prefix. Return the bounds of the step and `cbr`.

# Arguments

  - $(arg_dict[:model])
  - `set`: The Allocation Set, resolved once per fold. In the three-argument form, the set after `factory(set, w)`, viewed at the Investable Mask of the step.
  - `w`: The Price-Adjusted Allocation the step trades from. It is the reference of the turnover ceilings and of a tracking benchmark that is not fixed.
  - `X`: The rows the head holds through the period, a [`ReturnsResult`](@ref), or `nothing`.
  - `pr`: The prior result that the slots which read the rows are built on, [`allocation_set_prior`](@ref) of the set on `X`, or `nothing` when the set fits no prior ([`set_reads_prior`](@ref)).
  - `cbr`: The [`ResolvedConstraintBlock`](@ref) of the set at the step, or `nothing` for a bounded set.

# Validation

  - A slot that reads the rows, with `X === nothing`. The default of `pr` throws an `ArgumentError`, because a projection gets the rows only inside an Online Update.
  - In the direct call, a prior whose Investable Mask leaves out an asset the model trades. [`assert_set_prior_priced`](@ref) throws an `ArgumentError`.

# Returns

  - `(wb, cbr)::Tuple`: The weight bounds of the step that the model holds, and the [`ResolvedConstraintBlock`](@ref) of the set, or `nothing` for a bounded set. The projection programme of [`project`](@ref) reads the floor of `wb` under a barrier geometry.

# Related

  - [`ProgrammeAllocationSet`](@ref)
  - [`BoundedAllocationSet`](@ref)
  - [`resolve_projection_entry`](@ref)
  - [`leader_block`](@ref)
  - [`assemble_jump_model!`](@ref)
  - [`set_allocation_risk_ceiling!`](@ref)
"""
function set_allocation_set_constraints!(model::JuMP.Model, set::BoundedAllocationSet,
                                         ::AbstractVector, ::Any, ::Any = nothing)::Tuple
    return set_allocation_set_constraints!(model, set, nothing)
end
function set_allocation_set_constraints!(model::JuMP.Model, set::BoundedAllocationSet,
                                         ::Nothing)::Tuple
    set_allocation_set_bounds!(model, set.wb)
    return set.wb, nothing
end
function set_allocation_set_constraints!(model::JuMP.Model, set::ProgrammeAllocationSet,
                                         w::AbstractVector, X::Option{<:ReturnsResult},
                                         pr::Option{<:AbstractPriorResult} = allocation_set_prior(set,
                                                                                                  X))::Tuple
    setw, cbr = resolve_allocation_set_step(set, w, X, pr)
    return set_allocation_set_constraints!(model, setw, cbr)
end
function set_allocation_set_constraints!(model::JuMP.Model, set::ProgrammeAllocationSet,
                                         cbr::ResolvedConstraintBlock)::Tuple
    # The bare projection owns the budget of one, so it writes the row itself and gives the
    # block no net budget (ADR 0237).
    set_budget_constraints!(model, 1, get_w(model))
    add_allocation_set_block!(model, set, cbr, Symbol(""))
    return cbr.wb, cbr
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolves a programme set for one step of an online head, to the set after `factory(set, w)` and the [`ResolvedConstraintBlock`](@ref) of its block.

The direct call of [`set_allocation_set_constraints!`](@ref) has a model of a fixed width, so it resolves the step here and does not drop an asset. Then [`add_allocation_set_block!`](@ref) adds the Result with the block builder. The projection programme of [`project`](@ref) does not call it. It resolves the block through the shared entry of a bare head, [`resolve_projection_entry`](@ref), which drops an asset that the prior cannot price or that a reader refuses.

# Algorithm

 1. Check that the prior prices every asset in `X` with [`assert_set_prior_priced`](@ref).
 2. Give the set the Price-Adjusted Allocation `w` with `factory(set, w)`, so a turnover ceiling, a tracking error, a risk ceiling, a custom constraint and a custom objective term that read the previous weights read the book of the step.
 3. Resolve stage 2 of the block of the set against `pr` and `X` with [`resolve_constraint_block`](@ref). When `X` is `nothing`, the number of assets in `w` takes its place. The step runs under the solver and the `strict` flag of the set.
 4. Check the bounds of the step against the budget of one with [`assert_feasible_bounds`](@ref). A bound that reads the rows resolves only here ([`bounds_read_rows`](@ref)).

# Arguments

  - `set`: The programme set, resolved once per fold.
  - `w`: The Price-Adjusted Allocation the step trades from.
  - `X`: The rows the head holds through the period, a [`ReturnsResult`](@ref), or `nothing`.
  - `pr`: The set's prior result on `X`, or `nothing` when the set fits no prior.

# Validation

  - The rules of [`assert_set_prior_priced`](@ref), [`resolve_constraint_block`](@ref) and [`assert_feasible_bounds`](@ref).

# Returns

  - `(set', cbr)::Tuple`: The set after `factory(set, w)`, and the Result of its block.

# Related

  - [`add_allocation_set_block!`](@ref)
  - [`resolve_constraint_block`](@ref)
"""
function resolve_allocation_set_step(set::ProgrammeAllocationSet, w::AbstractVector,
                                     X::Option{<:ReturnsResult},
                                     pr::Option{<:AbstractPriorResult})::Tuple
    assert_set_prior_priced(pr, X)
    setw = factory(set, w)
    cbr = resolve_constraint_block(setw.cbe, pr, something(X, length(w)); slv = setw.slv,
                                   strict = setw.strict)
    assert_feasible_bounds(cbr.wb)
    return setw, cbr
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Adds the block of a programme set to a model with the block builder, and the set's risk ceilings and return floor with its bounds builder.

The set is the owner of its block, so the builder gets no net budget and no fees, as the set had none before the block. The owner of the model writes the budget of one. The bare projection passes the empty prefix `Symbol("")`. Another prefix puts the rows of the set in that namespace, beside the rows of the owner of the model, as [`assemble_jump_model!`](@ref) puts a later block under `blk_i_`.

# Algorithm

 1. Add phase 1 of the block with [`set_block_constraints!`](@ref), with the set as the owner and its tracking errors from [`allocation_set_tracking`](@ref).
 2. Add the risk ceilings and the return floor with [`set_allocation_risk_return_bounds!`](@ref).
 3. Add phase 2 of the block with [`set_block_post_risk_constraints!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `set`: The programme set, after `factory(set, w)`.
  - `cbr`: The Result of its block, from [`resolve_allocation_set_step`](@ref).
  - `prefix`: The Model State namespace of the block, `Symbol("")` on the bare projection model.

# Returns

  - `nothing`.

# Related

  - [`resolve_allocation_set_step`](@ref)
  - [`set_block_constraints!`](@ref)
  - [`set_allocation_risk_return_bounds!`](@ref)
"""
function add_allocation_set_block!(model::JuMP.Model, set::ProgrammeAllocationSet,
                                   cbr::ResolvedConstraintBlock, prefix::Symbol)::Nothing
    set_block_constraints!(model, cbr, set, nothing, nothing;
                           tr = allocation_set_tracking(set.tr, cbr), prefix = prefix)
    set_allocation_risk_return_bounds!(model, set, cbr; prefix = prefix)
    set_block_post_risk_constraints!(model, cbr, set, nothing; prefix = prefix)
    return nothing
end
"""
    allocation_set_tracking(tr::Nothing, cbr::ResolvedConstraintBlock)
    allocation_set_tracking(tr, cbr::ResolvedConstraintBlock)

Binds the tracking errors of a programme set to the rows of its block, and fits their uncertainty sets on them.

The set comes after `factory(set, w)`, so a benchmark that is not fixed already holds the Price-Adjusted Allocation of the step. The function cuts each benchmark series to the row count of the prior of the block with [`prefix_tracking_benchmark`](@ref), and binds each [`DataBenchmarkTracking`](@ref) to the benchmark of the rows `cbr.rd` with [`bind_data_benchmark`](@ref). The constructor of the set refuses a data benchmark under a prior of the Excess Frame, so a data benchmark binds to the raw rows that the set's prior reads. The uncertainty set of an [`UncertaintySetVariance`](@ref) that a [`RiskTrackingError`](@ref) tracks fits on the rows and the prior of the block with [`ucs_risk_measure`](@ref), so the benchmark risk and the risk expression read one fitted set.

# Arguments

  - `tr`: The tracking errors of the set, or `nothing`.
  - `cbr`: The Result of the block of the set.

# Returns

  - `tr'`: The bound tracking errors with their sets fitted, or `nothing`.

# Related

  - [`add_allocation_set_block!`](@ref)
  - [`prefix_tracking_benchmark`](@ref)
  - [`ucs_risk_measure`](@ref)
"""
function allocation_set_tracking(::Nothing, ::ResolvedConstraintBlock)::Nothing
    return nothing
end
function allocation_set_tracking(tr, cbr::ResolvedConstraintBlock)
    tr = bind_data_benchmark(prefix_tracking_benchmark(tr, size(cbr.pr.X, 1)), cbr.rd)
    return ucs_risk_measure(tr, cbr.rd, cbr.pr)
end
"""
    prefix_tracking_benchmark(tr, T::Integer)
    prefix_tracking_benchmark(tr::TrackingError{<:ReturnsTracking}, T::Integer)
    prefix_tracking_benchmark(trs::AbstractVector, T::Integer)

Cuts a [`ReturnsTracking`](@ref) benchmark of a programme set to its first `T` entries when it is longer.

The head's rows are the first rows of the fold, up to the current period, so a benchmark series stated over the whole fold aligns with them by its first `T` entries. A benchmark shorter than the rows goes to the builder unchanged, and [`tracking_benchmark`](@ref) refuses it with an `ArgumentError` that names the two lengths. A weights benchmark reads the rows themselves and is returned unchanged. A vector of tracking errors is cut entry by entry.

# Arguments

  - `tr`: A tracking error, a vector of them, or any other value.
  - `T`: The row count of the head's rows.

# Returns

  - `tr'`: `tr` with each returns benchmark cut to `T` entries.

# Related

  - [`allocation_set_tracking`](@ref)
  - [`set_tracking_error_constraints!`](@ref)
  - [`ReturnsTracking`](@ref)
"""
function prefix_tracking_benchmark(tr::Any, ::Integer)
    return tr
end
function prefix_tracking_benchmark(tr::TrackingError{<:ReturnsTracking}, T::Integer)
    b = tr.tr.B
    if length(b) <= T
        return tr
    end
    return TrackingError(; tr = ReturnsTracking(; B = b[1:T]), err = tr.err, norm = tr.norm)
end
function prefix_tracking_benchmark(trs::AbstractVector, T::Integer)
    return [prefix_tracking_benchmark(tr, T) for tr in trs]
end
"""
    set_allocation_return_floor!(model::JuMP.Model, ret::Nothing, pr; prefix::Symbol = Symbol(""), kwargs...)
    set_allocation_return_floor!(model::JuMP.Model, ret::AbstractJuMPReturnsEstimator, pr::AbstractPriorResult; prefix::Symbol = Symbol(""), kwargs...)
    set_allocation_return_floor!(model::JuMP.Model, rets::VecJRE, pr::AbstractPriorResult; prefix::Symbol = Symbol(""), kwargs...)

Adds a programme set's return floor.

For each term, the per-index arm of [`set_return_constraints!`](@ref) writes the return expression on the prior's expected returns and the row of its `settings.lb`. The term clears its `rte` first with [`no_return_expr_returns_estimator`](@ref), as a risk ceiling clears its `rke`, so it adds nothing to `ret_vec`, the return expression of the objective of the owner. The terms take the indices one to the number of terms under `prefix`, so in a leader's model they do not replace the head's own. The function does not use a term in the objective, as a scalarised return or the normalisation of a ratio, because the objective of the projection is the geometry's divergence.

# Arguments

  - $(arg_dict[:model])
  - `ret`: The return floor, one return estimator, a vector of them, or `nothing`.
  - `pr`: The set's prior result.
  - $(arg_dict[:prefix_kw])
  - `kwargs...`: Forwarded to [`set_return_constraints!`](@ref). The rows that the head holds arrive as `rd`.

# Returns

  - `nothing`.

# Related

  - [`set_return_constraints!`](@ref)
  - [`set_allocation_risk_return_bounds!`](@ref)
"""
function set_allocation_return_floor!(::JuMP.Model, ::Nothing, ::Any;
                                      prefix::Symbol = Symbol(""), kwargs...)::Nothing
    return nothing
end
function set_allocation_return_floor!(model::JuMP.Model, ret::AbstractJuMPReturnsEstimator,
                                      pr::AbstractPriorResult; prefix::Symbol = Symbol(""),
                                      kwargs...)::Nothing
    set_allocation_return_floor!(model, [ret], pr; prefix = prefix, kwargs...)
    return nothing
end
function set_allocation_return_floor!(model::JuMP.Model, rets::VecJRE,
                                      pr::AbstractPriorResult; prefix::Symbol = Symbol(""),
                                      kwargs...)::Nothing
    for (i, ret) in enumerate(rets)
        set_return_constraints!(model, i, no_return_expr_returns_estimator(ret), pr;
                                prefix = prefix, kwargs...)
    end
    return nothing
end
"""
    set_allocation_set_bounds!(model::JuMP.Model, wb::WeightBounds)

Adds the weight bounds and the budget of one of a [`BoundedAllocationSet`](@ref) to the bare projection model.

[`set_weight_constraints!`](@ref) writes the bounds with no net budget, and the function adds `Σw = k` after that, through [`set_budget_constraints!`](@ref). A [`ProgrammeAllocationSet`](@ref) does not come here: the block builder [`set_block_constraints!`](@ref) adds its bounds and its short and gross budgets.

# Algorithm

 1. Check the bounds against the budget with [`assert_feasible_bounds`](@ref).
 2. Add the bounds with [`set_weight_constraints!`](@ref), with no net budget.
 3. Add the budget `Σw = k` with [`set_budget_constraints!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `wb`: The set's resolved [`WeightBounds`](@ref).

# Validation

  - `Σ lb ≤ 1 ≤ Σ ub` over the resolved bounds, through [`assert_feasible_bounds`](@ref).

# Related

  - [`set_allocation_set_constraints!`](@ref)
  - [`BoundedAllocationSet`](@ref)
"""
function set_allocation_set_bounds!(model::JuMP.Model, wb::WeightBounds)::Nothing
    assert_feasible_bounds(wb)
    set_weight_constraints!(model, wb, nothing, nothing)
    set_budget_constraints!(model, 1, get_w(model))
    return nothing
end
"""
    set_projection_objective!(model::JuMP.Model, proj::EuclideanProjection, q::AbstractVector)
    set_projection_objective!(model::JuMP.Model, proj::EntropicProjection, q::AbstractVector,
                              w::AbstractVector = get_w(model))
    set_projection_objective!(model::JuMP.Model, proj::GramProjection, q::AbstractVector)
    set_projection_objective!(model::JuMP.Model, proj::DiagonalProjection, q::AbstractVector)
    set_projection_objective!(model::JuMP.Model, proj::TsallisProjection, q::AbstractVector,
                              w::AbstractVector = get_w(model))
    set_projection_objective!(model::JuMP.Model, proj::LogBarrierProjection,
                              q::AbstractVector, w::AbstractVector = get_w(model))

Sets the objective of the projection programme to the geometry's divergence from the raw step `q`, plus the Objective Penalty.

Each arm writes its divergence ``f`` as a conic model and hands it to [`set_divergence_objective!`](@ref), which adds the penalty and sets the objective.

# Mathematical definition

```math
\\begin{align}
f_{\\mathrm{E}}(\\boldsymbol{w}) &= \\lVert \\boldsymbol{w} - \\boldsymbol{q} \\rVert_2\\,, \\\\
f_{\\mathrm{E}}^{\\pi}(\\boldsymbol{w}) &= \\frac{1}{2} \\lVert \\boldsymbol{w} - \\boldsymbol{q} \\rVert_2^2\\,, \\\\
f_{\\mathrm{G}}(\\boldsymbol{w}) &= \\lVert \\mathbf{G} (\\boldsymbol{w} - \\boldsymbol{q}) \\rVert_2\\,, \\\\
f_{\\mathrm{G}}^{\\pi}(\\boldsymbol{w}) &= \\frac{1}{2} \\lVert \\mathbf{G} (\\boldsymbol{w} - \\boldsymbol{q}) \\rVert_2^2\\,, \\\\
f_{\\mathrm{KL}}(\\boldsymbol{w}) &= \\sum_{i \\in P} w_i \\log \\frac{w_i}{q_i}\\,, \\\\
f_{\\alpha}(\\boldsymbol{w}) &= \\frac{1}{1 - \\alpha} \\sum_{i \\in P} \\left( q_i^{\\alpha - 1} w_i - \\frac{w_i^{\\alpha}}{\\alpha} \\right)\\,, \\\\
f_{\\mathrm{IS}}(\\boldsymbol{w}) &= \\sum_{i \\in P} \\left( \\frac{w_i}{q_i} - \\log w_i \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:q_raw])
  - ``\\pi``: Objective Penalty, the sum of the set's penalties and of the other terms added to the objective before it.
  - ``f_{\\mathrm{E}}``, ``f_{\\mathrm{E}}^{\\pi}``: Divergence of [`EuclideanProjection`](@ref), without and with an Objective Penalty.
  - ``f_{\\mathrm{G}}``, ``f_{\\mathrm{G}}^{\\pi}``: Divergence of [`GramProjection`](@ref) and of [`DiagonalProjection`](@ref), without and with an Objective Penalty.
  - ``\\mathbf{G}``: Upper Cholesky factor of the geometry's Gram matrix ``\\mathbf{A}``, so ``\\mathbf{G}^\\intercal \\mathbf{G} = \\mathbf{A}``. Under [`DiagonalProjection`](@ref) it is ``\\mathrm{diag}(\\sqrt{\\boldsymbol{h}})`` and ``\\mathbf{A} = \\mathrm{diag}(\\boldsymbol{h})``.
  - ``f_{\\mathrm{KL}}``: Relative entropy, the divergence of [`EntropicProjection`](@ref).
  - ``f_{\\alpha}``: Tsallis divergence, the divergence of [`TsallisProjection`](@ref).
  - ``\\alpha``: Power of the Tsallis potential, in ``(0, 1)``.
  - ``f_{\\mathrm{IS}}``: Itakura–Saito divergence, the divergence of [`LogBarrierProjection`](@ref).
  - ``P = \\{i : q_i > 0\\}``: Positive entries of the raw step. Under the entropic, Tsallis and log-barrier geometries every ``w_i`` with ``i \\notin P`` is zero.
  - $(math_dict[:Psi_pot])
  - $(math_dict[:D_Psi_breg])

Each ``f`` differs from the Bregman divergence ``D_\\Psi(\\boldsymbol{w}, \\boldsymbol{q})`` of its geometry's potential by a term that is constant in ``\\boldsymbol{w}`` on the budget ``\\sum_i w_i = 1``, so each has the minimiser of ``D_\\Psi`` and a penalty added to it weighs against ``D_\\Psi`` itself. ``f_{\\mathrm{E}}^{\\pi}`` and ``f_{\\mathrm{G}}^{\\pi}`` are these Bregman divergences, of ``\\tfrac{1}{2} \\lVert \\boldsymbol{w} \\rVert_2^2`` and ``\\tfrac{1}{2} \\boldsymbol{w}^\\intercal \\mathbf{A} \\boldsymbol{w}``. The norm ``f_{\\mathrm{E}}`` has the same minimiser as ``f_{\\mathrm{E}}^{\\pi}`` when no penalty is present, and ``f_{\\mathrm{G}}`` has the same minimiser as ``f_{\\mathrm{G}}^{\\pi}``. A penalty ``\\pi`` added to the norm does not move the minimiser off a feasible ``\\boldsymbol{q}`` while the dual norm of ``\\nabla \\pi(\\boldsymbol{q})`` is at most one, because the subdifferential of a norm at zero is its dual unit ball. Added to the squared norm, it gives the proximal step.

# JuMP formulation

## Variables

  - `w`: read from the model.
  - `t_proj`: created. It is a scalar under the Euclidean, Gram, diagonal and entropic arms, and a vector with one entry for each index in ``P`` under the Tsallis and log-barrier arms.

## Constraints

  - Euclidean, Gram and diagonal arms: the row of [`set_distance_cone!`](@ref) on ``\\boldsymbol{x} = s_c (\\boldsymbol{w} - \\boldsymbol{q})`` or ``\\boldsymbol{x} = s_c \\mathbf{G} (\\boldsymbol{w} - \\boldsymbol{q})``.
  - Entropic arm, `proj_zero`: ``s_c w_i = 0`` for each ``i \\notin P``, when such an ``i`` exists.
  - Entropic arm, `proj_rec`: ``s_c t \\geq \\sum_{i \\in P} s_c w_i \\log (w_i / q_i)``, the relative entropy cone over ``(s_c t, s_c \\boldsymbol{q}_P, s_c \\boldsymbol{w}_P)``.
  - Tsallis arm, under no name: ``t_j \\leq w_j^{\\alpha}`` for each ``j \\in P``, the power cone of power ``\\alpha`` over ``(s_c w_j, s_c, s_c t_j)``.
  - Log-barrier arm, under no name: ``t_j \\leq \\log w_j`` for each ``j \\in P``, the exponential cone over ``(s_c t_j, s_c, s_c w_j)``.
  - Tsallis and log-barrier arms: the rows of [`barrier_objective_entries`](@ref), which fix ``w_i = 0`` for each ``i \\notin P``.

The divergence each arm hands to [`set_divergence_objective!`](@ref) is ``t`` under the Euclidean, Gram, diagonal and entropic arms, ``\\frac{1}{1 - \\alpha} \\left( \\sum_{j \\in P} q_j^{\\alpha - 1} w_j - \\frac{1}{\\alpha} \\sum_{j \\in P} t_j \\right)`` under the Tsallis arm, and ``\\sum_{j \\in P} w_j / q_j - \\sum_{j \\in P} t_j`` under the log-barrier arm.

Where:

  - $(math_dict[:sc_scale])
  - ``t``, ``t_j``: The entries of `t_proj`.
  - ``\\boldsymbol{q}_P``, ``\\boldsymbol{w}_P``: The entries of ``\\boldsymbol{q}`` and ``\\boldsymbol{w}`` at the indices in ``P``.

# Arguments

  - $(arg_dict[:model])
  - `proj`: The Projection Geometry.
  - `q`: The raw step.
  - `w`: The weights that the divergence reads, one for each entry of `q`. The entropic, Tsallis and log-barrier methods take it, and its default is the `w` of the model. A programme of a [`JuMPWeightFinaliser`](@ref) with Weight Levels gives the assets of level zero, see [`solve_finaliser_programme!`](@ref).

# Validation

  - Under [`EntropicProjection`](@ref), [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref): `all(>= 0, q)` and `sum(q) > 0`. A `DomainError` is thrown otherwise.
  - Under [`GramProjection`](@ref): `proj.A` is not `nothing`. An `ArgumentError` is thrown otherwise: the rule binds the matrix.
  - Under [`GramProjection`](@ref): `proj.A` is positive definite. A `LinearAlgebra.PosDefException` is thrown otherwise. A singular Gram matrix states a seminorm, in which the projection is not unique. [`NewtonStep`](@ref) binds ``\\mathbf{I} + \\sum_{s} \\boldsymbol{g}_s \\boldsymbol{g}_s^\\intercal``, which is positive definite.

# Related

  - [`project`](@ref)
  - [`ProgrammeAllocationSet`](@ref)
"""
function set_projection_objective!(model::JuMP.Model, ::EuclideanProjection,
                                   q::AbstractVector)::Nothing
    w = get_w(model)
    sc = get_constraint_scale(model)
    so = get_objective_scale(model)
    JuMP.@variable(model, t_proj)
    set_distance_cone!(model, t_proj, sc * (w - q), sc)
    set_divergence_objective!(model, t_proj, so)
    return nothing
end
function set_projection_objective!(model::JuMP.Model, ::EntropicProjection,
                                   q::AbstractVector,
                                   w::AbstractVector = get_w(model))::Nothing
    @argcheck(all(x -> x >= zero(x), q),
              DomainError(q,
                          "the entropic projection is defined on non-negative raw steps alone: `log w` is undefined below zero"))
    @argcheck(sum(q) > zero(eltype(q)),
              DomainError(q,
                          "the entropic projection needs a positive entry to normalise: a raw step of zeros has no projection onto the simplex"))
    sc = get_constraint_scale(model)
    so = get_objective_scale(model)
    pos = findall(x -> x > zero(x), q)
    zer = findall(iszero, q)
    JuMP.@variable(model, t_proj)
    # `w_i log(w_i / q_i)` with `q_i = 0` is finite at `w_i = 0` alone: a zero entry stays
    # zero, as it does under the closed form.
    if !isempty(zer)
        JuMP.@constraint(model, proj_zero, sc * w[zer] .== 0)
    end
    JuMP.@constraint(model, proj_rec,
                     [sc * t_proj; sc * q[pos]; sc * w[pos]] in
                     JuMP.MOI.RelativeEntropyCone(1 + 2 * length(pos)))
    set_divergence_objective!(model, t_proj, so)
    return nothing
end
function set_projection_objective!(model::JuMP.Model, proj::GramProjection,
                                   q::AbstractVector)::Nothing
    @argcheck(!isnothing(proj.A),
              ArgumentError("a GramProjection projects in the norm of a Gram matrix the rule binds at each step, and this one has none bound: it is the rule's geometry, not a caller's."))
    G = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(proj.A)).U
    w = get_w(model)
    sc = get_constraint_scale(model)
    so = get_objective_scale(model)
    JuMP.@variable(model, t_proj)
    set_distance_cone!(model, t_proj, sc * (G * (w - q)), sc)
    set_divergence_objective!(model, t_proj, so)
    return nothing
end
function set_projection_objective!(model::JuMP.Model, proj::TsallisProjection,
                                   q::AbstractVector,
                                   w::AbstractVector = get_w(model))::Nothing
    pos, sc, so = barrier_objective_entries(model, q, w)
    a = proj.alpha
    P = length(pos)
    JuMP.@variable(model, t_proj[1:P])
    # `t_i ≤ w_i^α` is the power cone `w_i^α · 1^(1 − α) ≥ |t_i|`.
    JuMP.@constraint(model, [i = 1:P],
                     [sc * w[pos[i]], sc, sc * t_proj[i]] in JuMP.MOI.PowerCone(a))
    # The bracket is `(1 − α)` times the divergence up to a constant. The division restores
    # the divergence, so a penalty weighs against it as under every other geometry.
    set_divergence_objective!(model,
                              (LinearAlgebra.dot(q[pos] .^ (a - 1), w[pos]) -
                               sum(t_proj) / a) / (1 - a), so)
    return nothing
end
function set_projection_objective!(model::JuMP.Model, ::LogBarrierProjection,
                                   q::AbstractVector,
                                   w::AbstractVector = get_w(model))::Nothing
    pos, sc, so = barrier_objective_entries(model, q, w)
    JuMP.@variable(model, t_proj[1:length(pos)])
    # `t_i ≤ log w_i` is the exponential cone `1 · exp(t_i) ≤ w_i`.
    for (i, j) in enumerate(pos)
        JuMP.@constraint(model,
                         [sc * t_proj[i], sc, sc * w[j]] in JuMP.MOI.ExponentialCone())
    end
    set_divergence_objective!(model, LinearAlgebra.dot(inv.(q[pos]), w[pos]) - sum(t_proj),
                              so)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Bounds the distance variable `t` of a projection below by the norm of the scaled deviation `x`.

With an Objective Penalty in the model, the bound is half the square of that norm.

Without a penalty the function writes the second-order cone. Its minimum is sharp, and the solver finds it to a tight tolerance. With a penalty it writes the rotated second-order cone. A penalty added to the norm does not move the minimiser off a feasible raw step while the gradient of the penalty is small. A penalty added to half the square gives the proximal step.

The penalty is present when the set's penalties, a custom objective term or the `p · tr(W)` term of a semidefinite phylogeny were added before the objective. [`set_projection_objective!`](@ref) states the two divergences.

# JuMP formulation

## Variables

  - `t`: read. It is the caller's distance variable.

## Constraints

  - `proj_soc`: ``(s_c t, \\boldsymbol{x}) \\in \\mathcal{K}_{\\mathrm{SOC}}``, that is ``t \\geq \\lVert \\boldsymbol{x} \\rVert_2 / s_c``, when the model holds no Objective Penalty.
  - `proj_rsoc`: ``(s_c t, s_c, \\boldsymbol{x}) \\in \\mathcal{K}_{\\mathrm{RSOC}}``, that is ``t \\geq \\lVert \\boldsymbol{x} \\rVert_2^2 / (2 s_c^2)``, when it holds one.

Where:

  - $(math_dict[:sc_scale])
  - ``\\boldsymbol{x}``: The scaled deviation, ``s_c (\\boldsymbol{w} - \\boldsymbol{q})`` or ``s_c \\mathbf{G} (\\boldsymbol{w} - \\boldsymbol{q})``, so the two rows give ``t \\geq \\lVert \\boldsymbol{w} - \\boldsymbol{q} \\rVert_2`` and ``t \\geq \\tfrac{1}{2} \\lVert \\boldsymbol{w} - \\boldsymbol{q} \\rVert_2^2`` in the Euclidean geometry.
  - ``\\mathcal{K}_{\\mathrm{SOC}} = \\{(u, \\boldsymbol{v}) : u \\geq \\lVert \\boldsymbol{v} \\rVert_2\\}``: Second-order cone.
  - ``\\mathcal{K}_{\\mathrm{RSOC}} = \\{(u, v, \\boldsymbol{z}) : 2 u v \\geq \\lVert \\boldsymbol{z} \\rVert_2^2,\\, u \\geq 0,\\, v \\geq 0\\}``: Rotated second-order cone.

# Arguments

  - $(arg_dict[:model])
  - `t`: The distance variable.
  - `x`: The scaled deviation, a vector of affine expressions.
  - `sc`: The constraint scale.

# Returns

  - `nothing`.

# Related

  - [`set_projection_objective!`](@ref)
  - [`set_divergence_objective!`](@ref)
"""
function set_distance_cone!(model::JuMP.Model, t, x, sc)::Nothing
    if shared_has(model, :op)
        JuMP.@constraint(model, proj_rsoc, [sc * t; sc; x] in JuMP.RotatedSecondOrderCone())
    else
        JuMP.@constraint(model, proj_soc, [sc * t; x] in JuMP.SecondOrderCone())
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Sets the objective of a projection programme to the minimum of the divergence `div` plus the Objective Penalty, times the objective scale.

The projection of a programme Allocation Set and the programme of a [`JuMPWeightFinaliser`](@ref) call it. A deviation of your own for a `JuMPWeightFinaliser` gives its deviation to this function in its method of [`set_clustering_weight_finaliser_alg!`](@ref), so that the penalties of the block join the objective.

The penalty holds the set's penalties, its custom objective terms and the `p · tr(W)` term of its semidefinite phylogeny. It enters through [`add_penalty_to_objective!`](@ref), which every JuMP head's objective also uses. With no penalty the objective is the divergence alone, which is the plain projection of every published rule.

# JuMP formulation

## Expressions

  - `obj_expr`: ``d + \\pi``. The function registers ``d`` first and then adds the model's `op` when it holds one.

## Objective

  - `Min`: ``s_o`` times `obj_expr`.

Where:

  - ``d``: The divergence `div` of the geometry.
  - ``\\pi``: The Objective Penalty `op`, zero when the model holds none.
  - $(math_dict[:so_scale])

# Arguments

  - $(arg_dict[:model])
  - `div`: The divergence, an affine expression or a variable.
  - `so`: The objective scale.

# Returns

  - `nothing`.

# Related

  - [`set_projection_objective!`](@ref)
  - [`set_clustering_weight_finaliser_alg!`](@ref)
  - [`add_penalty_to_objective!`](@ref)
  - [`add_to_objective_penalty!`](@ref)
"""
function set_divergence_objective!(model::JuMP.Model, div, so)::Nothing
    obj_expr = JuMP.@expression(model, obj_expr, 0 + div)
    obj_expr = add_penalty_to_objective!(model, 1, obj_expr)
    JuMP.@objective(model, Min, so * obj_expr)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Prepares the entries that a barrier objective is written over.

It refuses a raw step with a negative entry or with no positive entry. It fixes the weight of every zero entry of `q` at zero. It returns the positive indices and the two scales.

# JuMP formulation

## Variables

  - `w`: read.

## Constraints

  - Under no name, one vector row: ``s_c w_i = 0`` for each ``i`` with ``q_i = 0``. A `q` with no zero entry writes no row.

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:q_raw])

# Arguments

  - $(arg_dict[:model])
  - `q`: The raw step.
  - `w`: The weights of the model that the objective reads, one for each entry of `q`.

# Validation

  - `all(>= 0, q)`. A `DomainError` is thrown otherwise.
  - `sum(q) > 0`. A `DomainError` is thrown otherwise.

# Returns

  - `(pos, sc, so)::Tuple`: The indices of the positive entries of `q`, the constraint scale and the objective scale.

# Related

  - [`set_projection_objective!`](@ref)
  - [`TsallisProjection`](@ref)
  - [`LogBarrierProjection`](@ref)
"""
function barrier_objective_entries(model::JuMP.Model, q::AbstractVector, w::AbstractVector)
    @argcheck(all(x -> x >= zero(x), q),
              DomainError(q,
                          "a barrier projection is defined on non-negative raw steps alone: the potential is undefined below zero"))
    @argcheck(sum(q) > zero(eltype(q)),
              DomainError(q,
                          "a barrier projection needs a positive entry: a raw step of zeros has no projection, because a zero stays zero under the potential"))
    sc = get_constraint_scale(model)
    zs = findall(iszero, q)
    if !isempty(zs)
        JuMP.@constraint(model, sc * view(w, zs) == 0)
    end
    return findall(x -> x > zero(x), q), sc, get_objective_scale(model)
end
"""
    projection_solver(proj::AbstractProjectionGeometry, set::ProgrammeAllocationSet)
    projection_solver(proj::GramProjection, set::AbstractAllocationSet)
    projection_solver(proj::GramProjection, set::ProgrammeAllocationSet)
    projection_solver(proj::GramProjection, set::BoundedAllocationSet)
    projection_solver(proj::AbstractProjectionGeometry, set::BoundedAllocationSet)

Returns the solver a projection programme runs on.

A [`GramProjection`](@ref) carries its own solver, and the programme uses it on every set. Every other geometry uses the programme set's solver. On a [`BoundedAllocationSet`](@ref) every geometry other than the Gram one is a scalar root with no programme, so the function throws an `ArgumentError` that names the geometry. [`project`](@ref) does not call it in that case.

# Returns

  - `slv`: The solver, or a vector of solvers.

# Related

  - [`GramProjection`](@ref)
  - [`ProgrammeAllocationSet`](@ref)
  - [`project`](@ref)
"""
function projection_solver(::AbstractProjectionGeometry, set::ProgrammeAllocationSet)
    return set.slv
end
function projection_solver(proj::GramProjection, ::AbstractAllocationSet)
    return proj.slv
end
function projection_solver(proj::GramProjection, ::ProgrammeAllocationSet)
    return proj.slv
end
function projection_solver(proj::GramProjection, ::BoundedAllocationSet)
    return proj.slv
end
function projection_solver(proj::AbstractProjectionGeometry, ::BoundedAllocationSet)
    return throw(ArgumentError("a `$(nameof(typeof(proj)))` onto a BoundedAllocationSet is a scalar root, not a programme: no solver is read for it."))
end
"""
    allocation_set_ready(set::ProgrammeAllocationSet, X::Nothing)
    allocation_set_ready(set::ProgrammeAllocationSet, X::ReturnsResult)

Fits the prior of a programme set on the rows `X` of the step, and tells whether the set's constraints can be built on them.

A set that fits its prior on the rows, see [`set_reads_prior`](@ref), cannot be built while the head holds fewer than two rows, because a covariance of one observation does not exist. It cannot be built either when no asset is in the Coverage Universe of the rows in the frame of its prior. A plain prior then refuses the rows, because a moment over no asset has no value. An asset that lists late has a gap at the first rows that the head holds. An asset that departs has an inactive row. A set whose prior reads every row of the head can thus meet such rows in the middle of a fold.

The step is then a Held Step, as for a programme that does not solve. When the held book holds an asset that departed, the Recursion Result of the row is an [`OptimisationFailure`](@ref) that the fallback of the head answers. A caller that wants the set to forget the gap states a window on `pe`. The function fits the prior through [`covered_window_fit`](@ref), so it catches that refusal alone, and a window that covers an asset pays nothing for the check.

A set that fits no prior has the prior `nothing`.

A centrality or phylogeny estimator of such a set reads the rows and estimates their correlation. The set cannot be built while the head holds fewer than two rows either.

The set then asks the spaces of its exposure rows. Each space states the assets that its basis cannot cover on the rows, see [`space_fit_gaps`](@ref). The set cannot be built while the spaces mark every asset, because no asset can carry the row yet. A [`FactorSpace`](@ref) that fits its loadings on the rows needs two cells of an asset, so it marks every asset of one row.

A space that marks only some assets leaves them out of the step, see [`exposure_fit_mask`](@ref). The function does not read the mask of the rule. That mask can keep only assets that the spaces mark, as at a row at which every other asset departs. The entry then has no asset left, and [`projection_entry`](@ref) holds the step under every Unpriced Asset Rule. The check here is an early exit of the same rule, with a reason of its own.

A space that fits nothing on the rows marks no asset, so its set is built from the first row. A bounded set reads no rows, so [`project`](@ref) does not call the function for it.

With no rows, `X === nothing` outside an Online Update, the function fits nothing, and [`resolve_projection_entry`](@ref) refuses a set that reads the rows.

# Algorithm

 1. With no rows, return no reason and no prior. Stop.
 2. When the set fits no prior, return no prior. The reason is a graph reader that reads fewer than two rows ([`fitted_on_rows`](@ref)), or [`exposure_fit_gaps`](@ref) that marks every asset. There is no reason otherwise. Stop.
 3. When `X` holds fewer than two rows, return the reason and no prior. Stop.
 4. Fit the prior with [`allocation_set_prior`](@ref), through [`covered_window_fit`](@ref) with the prior of the set as the reader. Return no reason and the prior.
 5. When the fit refuses rows that cover no asset in the frame of the prior, return the reason and no prior.

# Arguments

  - `set`: The resolved Allocation Set.
  - `X`: The rows that the head holds, a [`ReturnsResult`](@ref), or `nothing` outside an Online Update.

# Returns

  - `(reason, pr)::Tuple`: `reason` is `nothing` when the constraints can be built, and otherwise the reason for the Held Step as a `String`. `pr` is the prior of the set on `X` when it fits one, and `nothing` otherwise.

# Related

  - [`ProgrammeAllocationSet`](@ref)
  - [`project`](@ref)
  - [`HeldStep`](@ref)
  - [`allocation_set_prior`](@ref)
  - [`leader_allocation`](@ref)
  - [`space_fit_gaps`](@ref)
"""
function allocation_set_ready(::ProgrammeAllocationSet, ::Nothing)
    return nothing, nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Gives the reason that a programme set which fits no prior holds the step on the rows `X`, or `nothing`.

A set that fits no prior reads the rows through its graph readers and through its exposure rows. A centrality or phylogeny estimator estimates a correlation, which needs two rows. An exposure row fits its basis on the rows, and a space can mark every asset.

# Algorithm

 1. When `X` holds fewer than two rows and a reader of the block is fitted on the rows ([`fitted_on_rows`](@ref)), return the reason for the correlation.
 2. When [`exposure_fit_gaps`](@ref) marks every asset, return the reason for the exposure rows.
 3. Otherwise return `nothing`.

# Arguments

  - `set`: The resolved Allocation Set.
  - `X`: The rows that the head holds, a [`ReturnsResult`](@ref).

# Returns

  - `reason::Option{String}`: The reason for the Held Step, or `nothing` when the constraints can be built.

# Related

  - [`allocation_set_ready`](@ref)
  - [`exposure_fit_gaps`](@ref)
  - [`fitted_on_rows`](@ref)
"""
function no_prior_set_reason(set::ProgrammeAllocationSet, X::ReturnsResult)
    if size(X.X, 1) < 2 && any(fitted_on_rows, (set.cbe.cte, set.cbe.ple))
        return "a centrality or phylogeny estimator of the set reads the correlation of the head's rows, and a correlation of one observation does not exist, so the step trades nothing until the head holds two"
    end
    gap = exposure_fit_gaps(set.cbe.lcse, X)
    return if !isnothing(gap) && all(gap)
        "the space of an exposure row of the set fits its basis on the head's rows, and the rows cover no asset for it yet, so the step trades nothing until they cover one"
    end
end
function allocation_set_ready(set::ProgrammeAllocationSet, X::ReturnsResult)
    if !set_reads_prior(set)
        return no_prior_set_reason(set, X), nothing
    end
    if size(X.X, 1) < 2
        return "the set's prior estimator fits on the head's rows and a covariance of one observation does not exist, so the step trades nothing until the head holds two",
               nothing
    end
    held = () -> ("no asset is in the Coverage Universe of the rows that the prior of the set reads: every asset has a gap or an inactive row in them, so the set prices no asset and the step trades nothing until the rows cover an asset. A window on the `pe` of the set forgets the gap.",
                  nothing)
    return covered_window_fit(held, X, set.pe) do
        return nothing, allocation_set_prior(set, X)
    end
end
"""
    project(proj::AbstractProjectionGeometry, set::ProgrammeAllocationSet, q::AbstractVector, w::AbstractVector)
    project(proj::AbstractProjectionGeometry, set::ProgrammeAllocationSet, q::AbstractVector, w::AbstractVector, imsk::Option{BitVector}, step::Option{<:ProjectionStep})
    project(proj::GramProjection, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector)
    project(proj::GramProjection, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector, imsk::Nothing, step::Option{<:ProjectionStep})

Projects the raw step `q` onto the Allocation Set in the geometry's divergence, as a JuMP programme.

These are the programme arms of the Constrained Update. They cover every pair of a geometry and a set except the scalar roots on the bounded set. A geometry reaches the programme on a [`ProgrammeAllocationSet`](@ref) through the objective that [`set_projection_objective!`](@ref) writes for it. [`GramProjection`](@ref) has no closed form on any set, so it solves the programme on a [`BoundedAllocationSet`](@ref) too. A bounded set reads no rows, so its arm skips the check of [`allocation_set_ready`](@ref).

Under [`EntropicProjection`](@ref), [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref), [`programme_answer`](@ref) sets every entry of the answer within the tolerance of its element type to zero. The solver gives a weight that the set forces to zero slightly above or slightly below zero, and the next step must read it as zero for either sign. A zero then stays zero at every later step, because the divergence from a zero entry is infinite. When the set later needs that asset, the step is a Held Step.

A rule calls the six-argument form with its Investable Mask and the [`ProjectionStep`](@ref) `step` of the row. The four-argument form is a call outside a fold, with no mask and no step.

A solved programme returns its weights. A programme that does not solve, or whose constraints cannot be built on the step's rows ([`allocation_set_ready`](@ref)), is a Held Step. A step whose rows leave the set no asset is a Held Step too, see [`projection_entry`](@ref). Then [`record_held_step!`](@ref) writes the record to `step`, and the function returns a copy of `w`, the book the fund already holds. A Gram projection at a mask reaches its programme through the generic entry, which views the set at the mask.

A set that reads the rows fits its prior on the rows of the step, as a batch head does. The programme then runs on the prior's Investable Mask, also as a batch head does. It solves over the assets the prior prices, and gives a zero weight to every other asset. Under a time-varying panel, an asset without a listing for part of the window is outside the universe of a plain prior until the window no longer holds that part. So the programme gives it a zero, which is the one zero in the recursion's allocation that the rule's step did not make. A batch head gives the same zero. The asset comes back at the first step at which the prior prices it, and the rule's geometry decides whether the raw step then gives it weight, as for a zero in the Start Allocation.

A set fits its prior only when a slot reads it, see [`set_reads_prior`](@ref). A set that reads no rows fits no prior. Neither does a set whose readers read the rows and no prior. An exposure row over a [`DependencySpace`](@ref) is such a reader. A centrality or phylogeny estimator that does not state `x_src = PriorSource()` is one too. Such a set solves over the full universe, less the assets that the rule leaves out and that its readers cannot read on the rows.

An exposure row that fits its loadings on the rows also leaves out an asset with fewer than two cells in the rows, see [`exposure_fit_mask`](@ref).

A rule passes its own Investable Mask as `imsk` when it cannot price every asset: an asset is inactive, or the loss or the forecaster of the rule reads no price of it. The programme then solves on the intersection of that mask with the mask of the set, and gives a zero weight to every asset that either of them leaves out. Under [`HoldWholeStep`](@ref), a mask of the rule that leaves out an active asset holds the step first, see [`unpriced_step_hold!`](@ref).

The programme is a bare head of the shared entry [`resolve_block_entry`](@ref): it holds no block of its own, and it passes the block of its set. So the mask of the step follows the rules of the entry of a JuMP head. An asset that a [`FeatureDistance`](@ref) of a reader of the set cannot read, an asset with a gap in the rows that a plain graph reader of the set reads, and an asset that a distance reader of the set refuses each take a zero weight at the step, with a warning. Under the `strict` flag of the step, the programme refuses them.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w}^{+} &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; D_\\Psi(\\boldsymbol{w}, \\boldsymbol{q}) + \\pi(\\boldsymbol{w})\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_plus_proj])
  - $(math_dict[:W_aset]) Under an Investable Mask it also holds ``w_i = 0`` for every asset ``i`` outside the mask.
  - $(math_dict[:D_Psi_breg])
  - $(math_dict[:Psi_pot])
  - $(math_dict[:q_raw])
  - $(math_dict[:pi_obj_pen])

[`set_projection_objective!`](@ref) states the objective each geometry writes for ``D_\\Psi``.

# Algorithm

 1. With a mask, return a copy of `w` when [`unpriced_step_hold!`](@ref) holds the step on `imsk`. Read the rows `X` of `step`, with [`projection_step_rows`](@ref).
 2. Fit the set's prior on `X` with [`allocation_set_ready`](@ref). When it gives a reason, record the Held Step with it and return a copy of `w`. Stop. The reasons are a head with fewer than two rows, rows that cover no asset in the frame of the prior, and, for a set that fits no prior, rows on which its exposure rows cover no asset.
 3. Resolve the set for the step with [`resolve_projection_entry`](@ref), from that prior, under the `strict` flag of the set. A programme set resolves its block through the shared entry of a bare head, [`resolve_block_entry`](@ref). The entry composes the Investable Mask `imsk`, resolves the block at the mask, and fits again without an asset that a distance reader of the set refuses.
 4. Build and solve the programme at `imsk` with the method that takes the entry of the step and `step`, and return its value. It reduces the geometry and `q` to the mask, adds the set's constraints, the custom objective terms and the objective, and solves on [`projection_solver`](@ref) with [`solve_projection_programme!`](@ref), which solves a second stage only under a geometry whose divergence has many minimisers. A solve that gives an allocation returns it with a zero at every asset outside the mask. Otherwise the method records the Held Step with the solver trials, and returns a copy of `w`.

# JuMP formulation

## Variables

  - `w`: created, with the base name `w`, one variable for each asset in the mask. It is registered in the Model State under the key `w`.

## Expressions

  - `k`: the constant one.

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:k_budget])

# Arguments

  - `proj`: The geometry.
  - `set`: The set, resolved.
  - `q`: The raw step.
  - `w`: The Price-Adjusted Allocation the step trades from.
  - `imsk`: The Investable Mask of the rule, or `nothing` when the step prices every asset.
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold.

# Validation

  - Under [`EntropicProjection`](@ref), [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref): `all(>= 0, lb)` over the bounds of the step, through [`assert_geometry_admits_bounds`](@ref) in the method that takes the entry of the step. A `DomainError` is thrown otherwise.

# Returns

  - `w'::Vector`: The projected allocation, or `w` copied on a Held Step.

# Related

  - [`project`](@ref)
  - [`HeldStep`](@ref)
  - [`resolve_projection_entry`](@ref)
  - [`programme_answer`](@ref)
  - [`optimise_JuMP_model!`](@ref)
"""
function project(proj::AbstractProjectionGeometry, set::ProgrammeAllocationSet,
                 q::AbstractVector, w::AbstractVector, ::Nothing = nothing,
                 step::Option{<:ProjectionStep} = nothing)
    X = projection_step_rows(step)
    reason, pr = allocation_set_ready(set, X)
    if !isnothing(reason)
        record_held_step!(step, reason, nothing)
        return copy(w)
    end
    entry = projection_entry(set, w, X, nothing, pr, step)
    return isnothing(entry) ? copy(w) : project(proj, entry, q, w, step)
end
function project(proj::AbstractProjectionGeometry, set::ProgrammeAllocationSet,
                 q::AbstractVector, w::AbstractVector, imsk::BitVector,
                 step::Option{<:ProjectionStep})
    if unpriced_step_hold!(step, imsk, "a reader of the rule")
        return copy(w)
    end
    X = projection_step_rows(step)
    reason, pr = allocation_set_ready(set, X)
    if !isnothing(reason)
        record_held_step!(step, reason, nothing)
        return copy(w)
    end
    entry = projection_entry(set, w, X, imsk, pr, step)
    return isnothing(entry) ? copy(w) : project(proj, entry, q, w, step)
end
"""
    projection_entry(set::ProgrammeAllocationSet, w::AbstractVector, X::Option{<:ReturnsResult},
                     imsk::Option{BitVector}, pr::Option{<:AbstractPriorResult},
                     step::Option{<:ProjectionStep})

Resolves the entry of a projection step with [`resolve_projection_entry`](@ref), or records a Held Step when the rows of the step leave the set no asset.

A graph reader of the set can need more observations than the rows of the step hold, see [`graph_reader_rows_message`](@ref). A reader can also refuse every asset that the prior of the set kept. The entry of the set then raises a [`NoInvestableAssetError`](@ref), see [`allocation_set_entry_mask`](@ref). A robust scatter of a reader that cannot fit the values of the rows raises a [`SingularFitError`](@ref). A batch solve fails on either error, and its fallback answers.

A step of an Online Update holds its book instead, as it does when the prior of the set cannot fit the rows, see [`allocation_set_ready`](@ref). A reader that needs more rows than the first steps hold thus holds those steps. The fold trades from the first step whose rows allow the fit. Every reader of the set that leaves no asset raises the same error. A mask with no asset left is thus a Held Step at every reader.

The entry reads the Unpriced Asset Rule of the head from `step`, through [`projection_step_unpriced`](@ref). Under [`HoldWholeStep`](@ref), a reader of the set that cannot price an asset raises an [`UnpricedAssetHold`](@ref). A prior of the set can also leave out an active asset with no report, and [`unpriced_step_hold!`](@ref) reads the mask of the entry for it. Both hold the step.

# Algorithm

 1. Resolve the entry with [`resolve_projection_entry`](@ref) on `set`, `w`, `X`, `imsk`, `pr` and the Unpriced Asset Rule of `step`.
 2. When it raises an [`UnpricedAssetHold`](@ref), record the Held Step with the message of the signal through [`record_held_step!`](@ref), and return `nothing`.
 3. When it raises a [`NoInvestableAssetError`](@ref) or a [`SingularFitError`](@ref), record the Held Step with the message of the error, and return `nothing`.
 4. Rethrow every other error.
 5. When [`unpriced_step_hold!`](@ref) holds the step on the mask of the entry, it records the Held Step. Return `nothing`.
 6. Return the entry.

# Arguments

  - `set`: The set, resolved once per fold.
  - `w`: The Price-Adjusted Allocation the step trades from.
  - `X`: The rows the head holds through the period, a [`ReturnsResult`](@ref), or `nothing`.
  - `imsk`: The Investable Mask of the rule, or `nothing` when the step prices every asset.
  - `pr`: The prior of the set on `X`, from [`allocation_set_ready`](@ref), or `nothing`.
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold.

# Returns

  - `entry::Option{<:Tuple}`: The entry `(imsk, set', cbr)` of the step, or `nothing` on a Held Step.

# Related

  - [`project`](@ref)
  - [`resolve_projection_entry`](@ref)
  - [`HeldStep`](@ref)
"""
function projection_entry(set::ProgrammeAllocationSet, w::AbstractVector,
                          X::Option{<:ReturnsResult}, imsk::Option{BitVector},
                          pr::Option{<:AbstractPriorResult}, step::Option{<:ProjectionStep})
    entry = try
        resolve_projection_entry(set, w, X, imsk, pr, projection_step_unpriced(step))
    catch err
        if isa(err, UnpricedAssetHold)
            record_held_step!(step, err.msg, nothing)
            return nothing
        end
        if !(isa(err, NoInvestableAssetError) || isa(err, SingularFitError))
            rethrow()
        end
        # A message that ends with a remedy ends with a full stop already.
        record_held_step!(step,
                          "$(chopsuffix(err.msg, ".")). The step trades nothing until the rows leave the set an asset",
                          nothing)
        return nothing
    end
    # A prior of the set leaves out an asset with no report, so the rule of the head reads
    # the mask of the entry too.
    if unpriced_step_hold!(step, first(entry), "a reader of the Allocation Set")
        return nothing
    end
    return entry
end
function project(proj::GramProjection, set::BoundedAllocationSet, q::AbstractVector,
                 w::AbstractVector, ::Nothing = nothing,
                 step::Option{<:ProjectionStep} = nothing)
    return project(proj, resolve_projection_entry(set, w, projection_step_rows(step)), q, w,
                   step)
end
"""
    project(proj::AbstractProjectionGeometry, e::Tuple, q::AbstractVector,
            w::AbstractVector, step::Option{<:ProjectionStep})

Builds and solves the projection programme of one step at the Investable Mask `imsk`, from the entry `e = (imsk, set, cbr)` that the shared entry resolved for the step, under the [`ProjectionStep`](@ref) `step`.

[`resolve_projection_entry`](@ref) gives the entry. The method takes the three values as one `Tuple`, so a bounded set always comes with no block Result and a programme set with its own block Result. The entry already dropped every asset that a distance reader of the set refuses, so the model is built once, at the final mask. The refused asset takes a zero weight at the step, as an asset that the prior cannot price does. The Investable Mask of the Recursion Result does not change, because it is the active mask of the last row.

A risk ceiling of a programme set fits its Deferred Quantity on the rows of the step, when the build adds the ceiling, see [`fit_deferred_quantity`](@ref). The quantity can need more rows than the first steps hold, and a measure can have no value over the rows. The build then raises a [`NoInvestableAssetError`](@ref) or a [`SingularFitError`](@ref). A batch solve fails on either error, and its fallback answers. The step holds its book instead, as it does when a reader of the set leaves no asset, see [`projection_entry`](@ref).

# Algorithm

 1. Reduce the geometry and `q` to the mask with [`investable_geometry_view`](@ref). Read an absent floor of the block as zero where the geometry has no negative weight, with [`geometry_weight_bounds`](@ref).
 2. Make a bare model with the set's two scales and the row count of the rows `X` of `step`, zero when there are no rows. Register `k = 1`, and the vector `w` of weight variables.
 3. Add the set's constraints with the three-argument form of [`set_allocation_set_constraints!`](@ref). This gives the weight bounds `wb` of the step. When the build raises a [`NoInvestableAssetError`](@ref) or a [`SingularFitError`](@ref), record the Held Step with the message of the error, and return a copy of `w`. Rethrow every other error.
 4. Refuse a floor of `wb` that the geometry does not admit, with [`assert_geometry_admits_bounds`](@ref).
 5. Add the set's custom objective terms with the block builder [`set_block_objective_terms!`](@ref), with the geometry as the objective and the set as the owner. The terms read `cbr`.
 6. Set the objective with [`set_projection_objective!`](@ref).
 7. Solve on [`projection_solver`](@ref) with [`solve_projection_programme!`](@ref). When the solve gives an allocation, take its answer on the mask with [`programme_answer`](@ref), and return it with a zero at every asset outside the mask. Otherwise record the Held Step with the solver trials, and return a copy of `w`.

# JuMP formulation

## Variables

  - `w`: created, with the base name `w`, one variable for each asset in the mask. It is registered in the Model State under the key `w`.

## Expressions

  - `k`: the constant one.

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:k_budget])

# Arguments

  - `proj`: The geometry.
  - `e`: The entry of the step, `(imsk, set, cbr)`: the Investable Mask of the step, or `nothing` when every asset is investable; the set after `factory(set, w)`, viewed at the mask; and the Result of the block of a programme set, or `nothing` for a bounded set.
  - `q`: The raw step.
  - `w`: The Price-Adjusted Allocation the step trades from.
  - `X`: The rows of the step, or `nothing`.

# Validation

  - The rules of [`assert_geometry_admits_bounds`](@ref) on the bounds of the step.

# Returns

  - `w'::Vector`: The projected allocation, or `w` copied on a Held Step.

# Related

  - [`resolve_projection_entry`](@ref)
  - [`resolve_block_entry`](@ref)
  - [`set_block_objective_terms!`](@ref)
  - [`resolve_jump_optimiser`](@ref)
"""
function project(proj::AbstractProjectionGeometry, e::Tuple, q::AbstractVector,
                 w::AbstractVector, step::Option{<:ProjectionStep})
    imsk, set, cbr = e
    projr, qr = investable_geometry_view(imsk, proj, q)
    # Before the build, so each row of the block that reads the bounds reads a floor.
    cbr = geometry_weight_bounds(projr, cbr)
    model = JuMP.Model()
    set_model_scales!(model, projection_scale(set, :sc), projection_scale(set, :so))
    X = projection_step_rows(step)
    set_model_observations!(model, isnothing(X) ? 0 : size(X.X, 1))
    JuMP.@expression(model, k, 1)
    state_set!(model, Symbol(""), :w,
               JuMP.@variable(model, [1:length(qr)], base_name = "w"))
    wb = try
        first(set_allocation_set_constraints!(model, set, cbr))
    catch err
        # A risk ceiling of the set fits its Deferred Quantity on the rows of the step, so a
        # ceiling with no value over them holds the step, as a reader of the set does (#2724).
        if !(isa(err, Union{NoInvestableAssetError, SingularFitError}))
            rethrow()
        end
        record_held_step!(step,
                          "$(chopsuffix(err.msg, ".")). The step trades nothing until the rows let the risk ceilings of the set fit",
                          nothing)
        return copy(w)
    end
    assert_geometry_admits_bounds(projr, wb)
    # A block's custom objective terms get the objective, the owner of the block and the
    # Result of the block (ADR 0237).
    set_block_objective_terms!(model, cbr, projr, set)
    set_projection_objective!(model, projr, qr)
    res, wn = solve_projection_programme!(model, projr, qr, projection_solver(projr, set))
    if !isnothing(wn)
        return expand_investable_weights(imsk, programme_answer(projr, wn, wb))
    end
    record_held_step!(step,
                      "the projection onto the `$(nameof(typeof(set)))` in the `$(nameof(typeof(proj)))` geometry did not solve, and the step trades nothing",
                      res.trials)
    return copy(w)
end
"""
    resolve_projection_entry(set::BoundedAllocationSet, w::AbstractVector, X)
    resolve_projection_entry(set::ProgrammeAllocationSet, w::AbstractVector, X::ReturnsResult, imsk::Option{BitVector} = nothing, pr::Option{<:AbstractPriorResult} = allocation_set_prior(set, X), unpriced::AbstractUnpricedAssetAlgorithm = DropUnpricedAsset())
    resolve_projection_entry(set::ProgrammeAllocationSet, w::AbstractVector, X::Nothing, imsk::Option{BitVector} = nothing, pr::Nothing = nothing, unpriced::AbstractUnpricedAssetAlgorithm = DropUnpricedAsset())

Resolves the Allocation Set of a projection programme for one step, through the shared entry of a bare head.

The projection programme holds no block of its own, so it is a bare head of [`resolve_block_entry`](@ref), with [`no_head_block`](@ref) as the resolver of its block. It passes the block of its set as the one block. The set is the owner of the prior of the step, so the mask of that prior is the mask of the bare head, and the set prices every asset that the head keeps. The entry then composes the mask with the readers of the set, resolves the block at the mask, and fits again without an asset that a distance reader of the set refuses, as for the blocks of a JuMP head. A bounded set holds no block and fits no prior, so it resolves to itself. A programme set with no rows, `X === nothing` outside an Online Update, fits no prior, so it has no mask and runs no reader, and stage 2 of its block resolves alone. [`allocation_set_prior`](@ref) refuses such a set when a slot reads the rows.

# Algorithm

 1. On a bounded set, return no mask, the set and no block Result. Stop.
 2. Give the set the Price-Adjusted Allocation `w` with `factory(set, w)`, so a turnover ceiling, a tracking error, a risk ceiling, a custom constraint and a custom objective term that read the previous weights read the book of the step.
 3. With no rows, view the set at `imsk` with [`programme_investable_reduction`](@ref), resolve the block with [`resolve_constraint_block`](@ref) on no prior and the number of assets of the viewed set, `count(imsk)` under a mask and the length of `w` with no mask, check the bounds with [`assert_feasible_bounds`](@ref), and return `imsk`, the set and the block Result. Stop.
 4. Take the prior `pr` of the set on `X`. [`project`](@ref) passes the prior that [`allocation_set_ready`](@ref) fitted, and a direct call fits it with [`allocation_set_prior`](@ref). Form the block with [`fit_allocation_set_block`](@ref).
 5. Resolve the block through [`resolve_block_entry`](@ref), from the intersection of `imsk` with the mask of the prior, [`investable_mask`](@ref). The entry reads the `strict` flag of the set and the Unpriced Asset Rule `unpriced`.
 6. Check the bounds of the step against the budget of one with [`assert_feasible_bounds`](@ref). A bound that reads the rows resolves only at stage 2 ([`bounds_read_rows`](@ref)).
 7. View the set at the mask with [`programme_investable_reduction`](@ref), for the builders. Return the mask, the viewed set and the block Result.

# Arguments

  - `set`: The set, resolved once per fold.
  - `w`: The Price-Adjusted Allocation the step trades from.
  - `X`: The rows the head holds through the period, a [`ReturnsResult`](@ref), or `nothing`.
  - `imsk`: The Investable Mask of the rule, or `nothing` when the step prices every asset.
  - `pr`: The prior of the set on `X`, or `nothing` for a set that fits no prior.
  - `unpriced`: The Unpriced Asset Rule of the head, which each reader of the set applies, see [`unpriced_asset_mask`](@ref). A set with no rows runs no reader, so it does not read the rule.

# Validation

  - The rules of [`allocation_set_prior`](@ref), [`resolve_block_entry`](@ref) and [`assert_feasible_bounds`](@ref). A direct call on rows that cover no asset in the frame of the prior of the set raises the [`IsEmptyError`](@ref) of the fit. [`project`](@ref) does not reach this function on such rows: [`allocation_set_ready`](@ref) holds the step first.
  - The prior of the set prices at least one asset of `imsk`, through [`allocation_set_priced_mask`](@ref). Raises a [`NoInvestableAssetError`](@ref), or an [`IsNonFiniteError`](@ref) under the `strict` flag of the set. The mask of the rule and the prior of the set disagree, and the refusal names the remedy. [`projection_entry`](@ref) holds the step on the [`NoInvestableAssetError`](@ref).
  - Under the `strict` flag of the set and [`DropUnpricedAsset`](@ref), no reader of the set drops an asset. Raises an [`IsNonFiniteError`](@ref). Under [`HoldWholeStep`](@ref), a reader that cannot price an asset raises an [`UnpricedAssetHold`](@ref).

# Returns

  - `(imsk, set', cbr)::Tuple`: The Investable Mask of the step, the set viewed at it, and the [`ResolvedConstraintBlock`](@ref) of the set, or `nothing` for a bounded set.

# Related

  - [`project`](@ref)
  - [`resolve_block_entry`](@ref)
  - [`resolve_allocation_set_block`](@ref)
"""
function resolve_projection_entry(set::BoundedAllocationSet, ::AbstractVector, ::Any)::Tuple
    return nothing, set, nothing
end
function resolve_projection_entry(set::ProgrammeAllocationSet, w::AbstractVector,
                                  X::ReturnsResult, imsk::Option{BitVector} = nothing,
                                  pr::Option{<:AbstractPriorResult} = allocation_set_prior(set,
                                                                                           X),
                                  unpriced::AbstractUnpricedAssetAlgorithm = DropUnpricedAsset())::Tuple
    b = fit_allocation_set_block((factory(set, w), X, pr))
    imsk = investable_intersection(imsk, investable_mask(b[3]))
    # A bare head holds no block, so the flag of the head is the flag of its set.
    imsk, _, cbrs = resolve_block_entry(no_head_block, (), imsk, (b,), X, set.strict;
                                        unpriced = unpriced)
    # The entry returns after its last fit again, so the one block is resolved.
    cbr = only(cbrs)::ResolvedConstraintBlock
    assert_feasible_bounds(cbr.wb)
    setr, _, _ = programme_investable_reduction(imsk, b[1], X, nothing)
    return imsk, setr, cbr
end
function resolve_projection_entry(set::ProgrammeAllocationSet, w::AbstractVector, ::Nothing,
                                  imsk::Option{BitVector} = nothing, ::Nothing = nothing,
                                  ::AbstractUnpricedAssetAlgorithm = DropUnpricedAsset())::Tuple
    # With no rows the set fits no prior and runs no reader, so the mask is the one of the
    # rule, and stage 2 alone resolves the block. `allocation_set_prior` refuses a set that
    # reads the rows.
    setw, _, _ = programme_investable_reduction(imsk, factory(set, w), nothing, nothing)
    # A count cap of the block resolves against the assets of the viewed set.
    N = isnothing(imsk) ? length(w) : count(imsk)
    cbr = resolve_constraint_block(setw.cbe, allocation_set_prior(setw, nothing), N;
                                   slv = setw.slv, strict = setw.strict)
    assert_feasible_bounds(cbr.wb)
    return imsk, setw, cbr
end
"""
    project(proj::AbstractProjectionGeometry, set::AbstractAllocationSet, q::AbstractVector, w::AbstractVector, imsk::Nothing, step::Option{<:ProjectionStep})
    project(proj::AbstractProjectionGeometry, set::AbstractAllocationSet, q::AbstractVector, w::AbstractVector, imsk::BitVector, step::Option{<:ProjectionStep})

Projects the raw step `q` onto the Allocation Set at the Investable Mask of the step, and gives a zero weight to every asset outside it. This is the entry that a rule calls, with the [`ProjectionStep`](@ref) `step` of the row.

A rule passes the mask when the step cannot price every asset. An asset can be inactive at the row, or the loss of a first-order rule or the forecaster of a rule that reads a forecast can read no price of it. The projection then leaves such an asset out, as a batch optimiser leaves out an asset that its prior cannot price, and its answer holds a zero there. A `nothing` mask is the projection over every asset.

The method serves every set that [`port_opt_view`](@ref) views at the assets of the mask. A [`ProgrammeAllocationSet`](@ref) has a method of its own, which intersects the mask with the mask of the prior of the set.

# Algorithm

With no mask, project with the leaf of the geometry and the set. When the answer does not meet the budget, [`budget_or_held_step`](@ref) records a Held Step on `step` and returns a copy of `w`.

With a mask:

 1. Return a copy of `w` when [`unpriced_step_hold!`](@ref) holds the step under [`HoldWholeStep`](@ref). Reduce the geometry and `q` to the mask with [`investable_geometry_view`](@ref), and view the set at it.
 2. When the bounds of the set at the mask do not reach the budget, by [`feasible_bounds`](@ref), record a Held Step on `step` with [`record_held_step!`](@ref), and return a copy of `w`. Stop.
 3. Project onto the reduced set with the entry with no mask, from `w` cut to the mask and not renormalised. When the answer does not meet the budget, that entry recorded the Held Step, and the method returns a copy of `w`.
 4. Return the answer with a zero at every asset outside the mask, with [`expand_investable_weights`](@ref).

# Arguments

  - `proj`: The geometry, over the full universe.
  - `set`: The set, resolved over the full universe.
  - `q`: The raw step over the full universe. The method does not read an entry outside the mask.
  - `w`: The Price-Adjusted Allocation the step trades from, over the full universe. A Held Step returns it, so it trades nothing, also at an asset outside the mask.
  - `imsk`: The Investable Mask of the step, or `nothing`.
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold.

# Returns

  - `w'::Vector`: The projected allocation over the full universe, or a copy of `w` on a Held Step.

# Related

  - [`investable_mask`](@ref)
  - [`investable_book`](@ref)
  - [`programme_investable_reduction`](@ref)
"""
function project(proj::AbstractProjectionGeometry, set::AbstractAllocationSet,
                 q::AbstractVector, w::AbstractVector, ::Nothing,
                 step::Option{<:ProjectionStep})
    return budget_or_held_step(project(proj, set, q, w), w, proj, set, step)
end
function project(proj::AbstractProjectionGeometry, set::AbstractAllocationSet,
                 q::AbstractVector, w::AbstractVector, imsk::BitVector,
                 step::Option{<:ProjectionStep})
    if unpriced_step_hold!(step, imsk, "a reader of the rule")
        return copy(w)
    end
    projr, qr = investable_geometry_view(imsk, proj, q)
    # The view of a set is a set, which the fallback for an abstract type does not state.
    setr = port_opt_view(set, findall(imsk))::AbstractAllocationSet
    if !feasible_bounds(setr)
        record_held_step!(step, infeasible_mask_msg(imsk), nothing)
        return copy(w)
    end
    # The unmasked entry records the hold of the projection on the viewed set, so a held
    # answer here records nothing more.
    wn = project(projr, setr, qr, w[imsk], nothing, step)
    return if meets_budget(wn, projr, setr)
        expand_investable_weights(imsk, wn)
    else
        copy(w)
    end
end
"""
    programme_investable_reduction(imsk::Nothing, set::AbstractAllocationSet, X::Option{<:ReturnsResult}, pr)
    programme_investable_reduction(imsk::BitVector, set::AbstractAllocationSet, X::ReturnsResult, pr::Option{<:AbstractPriorResult})
    programme_investable_reduction(imsk::BitVector, set::ProgrammeAllocationSet, X::Nothing, pr::Nothing)
    programme_investable_reduction(imsk::BitVector, set::AbstractAllocationSet, X, pr)

Reduces the set, the rows that the head holds and the set's prior to the Investable Mask of the entry, the intersection of the masks of every block.

The projection programme then runs on the assets the prior can price, as a batch head does with [`investable_reduction`](@ref). The shared entry reduces the block of a set to the mask of every block in this way, [`resolve_allocation_set_block`](@ref), and [`resolve_projection_entry`](@ref) views the set for the builders of the projection. The projection views the raw step at the same mask with [`investable_geometry_view`](@ref).

Dispatch selects one of four methods. A `nothing` mask means that every asset is investable, which is true at every step on a static panel. That method returns its arguments unchanged. The `BitVector` method takes the views at `findall(imsk)`. For a set that fits no prior, it views the set and the rows alone. This pair occurs at the entry of a JuMP head, whose blocks give the mask. A programme set that reads no rows, on a head that holds none, gets a mask too, from a row with an inactive asset. The third method views it, and reads the names outside the mask off the `sets` of the set. The fourth method refuses any other mask with no rows. The set is viewed against the full returns matrix of the rows, because a view of a tracking estimator needs it. After the view, the method declares the names outside the mask on the Non-Investable Axis of the set's `sets`, with [`non_investable_universe`](@ref), as [`investable_reduction`](@ref) does for a head. So a row of `lcse` or `gcarde` that names such an asset drops at stage 2 of the block, and `strict` does not refuse the name. The Price-Adjusted Allocation is cut to the mask and is not renormalised, as the batch reduction cuts a turnover reference. So an asset the prior cannot price leaves the reference, and the programme allocates the budget of one over the investable assets. The function writes no warning for such an asset, because the Investable Mask of the Recursion Result already shows it at every step.

# Validation

  - A mask with no rows, and a set that is not a programme set or holds a prior. An `IsNothingError` is thrown.

# Returns

  - `(set, X, pr)::Tuple`: The three reduced to the mask, or unchanged. `pr` stays `nothing` when the set has no prior.

# Related

  - [`project`](@ref)
  - [`allocation_set_prior`](@ref)
  - [`investable_mask`](@ref)
  - [`investable_weights_view`](@ref)
  - [`expand_investable_weights`](@ref)
"""
function programme_investable_reduction(::Nothing, set::AbstractAllocationSet,
                                        X::Option{<:ReturnsResult}, pr)
    return set, X, pr
end
function programme_investable_reduction(imsk::BitVector, set::AbstractAllocationSet,
                                        X::ReturnsResult, pr::Option{<:AbstractPriorResult})
    idx = InvestableIndex(imsk)
    # The view drops the Non-Investable Axis, so the set declares it after the view, as
    # `investable_reduction` declares it for a head. Stage 2 of the block then drops a row
    # that names a departed asset, and does not refuse the name.
    return non_investable_universe(port_opt_view(set, idx, X.X),
                                   non_investable_names(X.nx, imsk)),
           port_opt_view(X, idx.idx), port_opt_view(pr, idx.idx)
end
function programme_investable_reduction(imsk::BitVector, set::ProgrammeAllocationSet,
                                        ::Nothing, ::Nothing)
    # No rows give the names, so the set reads the departed names off its own universe.
    sets = set.sets
    nx = isnothing(sets) ? nothing : sets.dict[sets.xkey]
    return non_investable_universe(port_opt_view(set, findall(imsk)),
                                   non_investable_names(nx, imsk)), nothing, nothing
end
function programme_investable_reduction(::BitVector, ::AbstractAllocationSet, ::Any, ::Any)
    return throw(IsNothingError("an Investable Mask is read on the rows that the head holds, so a mask with no rows cannot be reduced on."))
end
"""
    investable_geometry_view(imsk::Nothing, proj::AbstractProjectionGeometry, q::AbstractVector)
    investable_geometry_view(imsk::BitVector, proj::AbstractProjectionGeometry, q::AbstractVector)
    investable_geometry_view(imsk::BitVector, proj::DiagonalProjection, q::AbstractVector)
    investable_geometry_view(imsk::BitVector, proj::GramProjection{<:Any, <:AbstractMatrix}, q::AbstractVector)

Reduces the Projection Geometry and the raw step `q` to the Investable Mask of a projection programme.

The projection programme of [`project`](@ref) solves over the assets in the mask, and gives a zero weight to every other asset. A `nothing` mask returns both arguments unchanged. A geometry whose divergence is a sum of one term for each asset needs only the view of `q`, because the term of an asset outside the mask is a constant at its zero weight. [`DiagonalProjection`](@ref) is such a sum, and its diagonal is viewed with `q`. The norm of a [`GramProjection`](@ref) couples the assets, so the zero weights move the point that the reduced programme projects.

# Mathematical definition

Let ``P`` be the assets in the mask and ``Z`` the others, with ``\\boldsymbol{w}_Z = \\boldsymbol{0}``. Then

```math
\\begin{align}
(\\boldsymbol{w} - \\boldsymbol{q})^\\intercal \\mathbf{A} (\\boldsymbol{w} - \\boldsymbol{q}) &= (\\boldsymbol{w}_P - \\tilde{\\boldsymbol{q}}_P)^\\intercal \\mathbf{A}_{PP} (\\boldsymbol{w}_P - \\tilde{\\boldsymbol{q}}_P) + c\\,, \\\\
\\tilde{\\boldsymbol{q}}_P &= \\boldsymbol{q}_P + \\mathbf{A}_{PP}^{-1} \\mathbf{A}_{PZ} \\boldsymbol{q}_Z\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:q_raw])
  - ``\\mathbf{A}``: Gram matrix of the geometry, positive definite.
  - ``\\mathbf{A}_{PP}``, ``\\mathbf{A}_{PZ}``: Blocks of ``\\mathbf{A}`` at the rows ``P`` and the columns ``P`` and ``Z``. ``\\mathbf{A}_{PP}`` is positive definite, because ``\\mathbf{A}`` is.
  - ``\\tilde{\\boldsymbol{q}}_P``: Raw step of the reduced programme.
  - ``c``: Term that does not depend on ``\\boldsymbol{w}_P``.

So the reduced Gram geometry holds ``\\mathbf{A}_{PP}`` and projects ``\\tilde{\\boldsymbol{q}}_P``. The Gram method reads a bound matrix. [`NewtonStep`](@ref), the one rule that takes a [`GramProjection`](@ref), binds the matrix before the view through [`gram_geometry`](@ref).

# Returns

  - `(proj, q)::Tuple`: The geometry and the raw step on the assets in the mask.

# Related

  - [`project`](@ref)
  - [`programme_investable_reduction`](@ref)
  - [`investable_weights_view`](@ref)
  - [`DiagonalProjection`](@ref)
  - [`GramProjection`](@ref)
"""
function investable_geometry_view(::Nothing, proj::AbstractProjectionGeometry,
                                  q::AbstractVector)
    return proj, q
end
function investable_geometry_view(imsk::BitVector, proj::AbstractProjectionGeometry,
                                  q::AbstractVector)
    return proj, investable_weights_view(imsk, q)
end
function investable_geometry_view(imsk::BitVector, proj::DiagonalProjection,
                                  q::AbstractVector)
    return DiagonalProjection(proj.h[imsk]), investable_weights_view(imsk, q)
end
function investable_geometry_view(imsk::BitVector,
                                  proj::GramProjection{<:Any, <:AbstractMatrix},
                                  q::AbstractVector)
    A = proj.A
    zmsk = .!imsk
    App = A[imsk, imsk]
    qp = q[imsk] .+ LinearAlgebra.Symmetric(App) \ (A[imsk, zmsk] * q[zmsk])
    return GramProjection(; slv = proj.slv, A = App), qp
end
"""
    solve_projection_programme!(model::JuMP.Model, proj::WfF_ProjG, q::AbstractVector, slv::Slv_VecSlv)
    solve_projection_programme!(model::JuMP.Model, proj::DiagonalProjection, q::AbstractVector, slv::Slv_VecSlv)

Solves a projection programme, and picks one minimiser when the divergence of the geometry has many.

The projection programme of [`project`](@ref) and the programme of a [`JuMPWeightFinaliser`](@ref) call it after they write the objective. Every geometry except [`DiagonalProjection`](@ref) has one minimiser, and the function solves the model once with [`optimise_JuMP_model!`](@ref). A diagonal with a zero entry is a seminorm, so its minimisers share their weights at the positive entries of the diagonal and differ at the zero entries. After a first solve that succeeds, the diagonal arm then solves a second stage on the same model. Its answer is the limit of the projection in ``\\mathrm{diag}(\\boldsymbol{h} + \\delta \\boldsymbol{1})`` as ``\\delta \\to 0^{+}``: the minimiser nearest ``\\boldsymbol{q}`` in the Euclidean norm.

When the second stage fails, the arm returns the weights of the first stage, and the result is a success that holds the trials of the second stage. Those weights are a minimiser of the projection, so the regret bound of [`AdaptiveSubgradient`](@ref) holds on them. The second stage can fail when its face is one point: under a strictly convex Objective Penalty, or when the budget pins the free weights at their bounds. That point is then the limit. On a face of more than one point, the weights of the first stage are a minimiser that need not be the limit.

# JuMP formulation

The second stage of the diagonal arm, when ``Z`` is not empty.

## Variables

  - `w`: read from the model.
  - `t_sel`: created.

## Constraints

  - `proj_face`: ``s_o \\, (d + \\pi) \\leq v``, when the model holds an Objective Penalty. It keeps the objective of the first stage at its minimum, so the penalty stays at its minimum too. The point of the first stage meets it, so the second stage is feasible to the tolerance of the solver. A slack would let the free weights move along the curve of the penalty by the square root of the slack, so the bound has none.
  - `proj_fix`: ``s_c (w_i - w_i^{(1)}) = 0`` for each ``i \\in P``.
  - `proj_sel`: ``(s_c t, s_c (\\boldsymbol{w}_Z - \\boldsymbol{q}_Z)) \\in \\mathcal{K}_{\\mathrm{SOC}}``.

## Objective

  - `Min`: ``s_o t``.

Where:

  - ``P = \\{i : h_i > 0\\}``, ``Z = \\{i : h_i = 0\\}``: Assets at the positive and at the zero entries of the diagonal.
  - ``w_i^{(1)}``: Weight of asset ``i`` at the first stage, which every minimiser shares.
  - ``v``: Objective value of the first stage.
  - ``d + \\pi``: The expression `obj_expr` of the first stage, the divergence and the Objective Penalty.
  - ``t``: The variable `t_sel`.
  - $(math_dict[:sc_scale])
  - $(math_dict[:so_scale])
  - ``\\mathcal{K}_{\\mathrm{SOC}}``: Second-order cone.

# Arguments

  - $(arg_dict[:model])
  - `proj`: The geometry, reduced to the Investable Mask.
  - `q`: The raw step, reduced to the Investable Mask.
  - `slv`: The solver of the programme.

# Returns

  - `(res, w)::Tuple`: `res::JuMPResult` is the result of the last solve, and a first solve that fails is the last one. `w::Option{<:AbstractVector}` is the solved allocation, or `nothing` when no solve gives one.

# Related

  - [`project`](@ref)
  - [`DiagonalProjection`](@ref)
  - [`set_projection_objective!`](@ref)
  - [`optimise_JuMP_model!`](@ref)
"""
function solve_projection_programme!(model::JuMP.Model, ::WfF_ProjG, ::AbstractVector,
                                     slv::Slv_VecSlv)
    res = optimise_JuMP_model!(model, slv)
    return res, res.success ? solved_weights(model) : nothing
end
"""
    projection_scale(set::ProgrammeAllocationSet, f::Symbol)
    projection_scale(set::BoundedAllocationSet, f::Symbol)

Returns the constraint scale `:sc` or the objective scale `:so` that a projection programme registers on its model.

A programme set gives its own field. A bounded set carries no scale, so it gives one.

# Related

  - [`project`](@ref)
  - [`set_model_scales!`](@ref)
"""
function projection_scale(set::ProgrammeAllocationSet, f::Symbol)
    return getfield(set, f)
end
function projection_scale(::BoundedAllocationSet, ::Symbol)
    return 1
end
"""
    programme_answer(proj::WfF_ProjG, w::AbstractVector, wb::WeightBounds)

Returns the answer of a solved projection programme, on the assets of the step.

Under [`EntropicProjection`](@ref), [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref), [`clip_at_zero`](@ref) sets every entry within the tolerance of its element type to its floor in `wb`. Every other geometry returns `w`. The floor is the floor of the bounds of the step, which [`set_allocation_set_constraints!`](@ref) returns, so a bound that reads the rows clips at its own floor.

# Arguments

  - `proj`: The geometry, viewed at the Investable Mask.
  - `w`: The weights of the solve, on the assets of the mask.
  - `wb`: The weight bounds of the step, on the same assets.

# Returns

  - `w'::AbstractVector`: The answer on the assets of the mask.

# Related

  - [`project`](@ref)
  - [`clip_at_zero`](@ref)
"""
function programme_answer(::WfF_ProjG, w::AbstractVector, ::WeightBounds)
    return w
end
function programme_answer(::Union{EntropicProjection, TsallisProjection,
                                  LogBarrierProjection}, w::AbstractVector,
                          wb::WeightBounds)
    return clip_at_zero(w, something(wb.lb, zero(eltype(w))))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Writes the reason of a Held Step whose set has bounds that do not reach the budget on the assets of the mask.

# Related

  - [`project`](@ref)
  - [`feasible_bounds`](@ref)
"""
function infeasible_mask_msg(imsk::BitVector)
    return "no allocation summing to one lies between the bounds of the $(count(imsk)) assets that the step can price, and the step trades nothing"
end
"""
    investable_sample(rows::ReturnsResult, idx, imsk::Nothing)
    investable_sample(rows::ReturnsResult, idx, imsk::BitVector)

Views the rows that the head holds at the sample `idx` of a [`FollowTheLeader`](@ref) rule, with every asset outside the Investable Mask of the row inactive at every row of the view.

The re-solve of the leader then leaves such an asset out as a batch head leaves out an asset that is inactive in its window, also when the sample has every return of it. A `nothing` mask returns the plain view.

# Arguments

  - `rows`: The rows that the head holds, under a static or a time-varying panel with no Panel Field.
  - `idx`: The row indices of the sample.
  - `imsk`: The Investable Mask of the row, or `nothing`.

# Returns

  - `rd::ReturnsResult`: The sample.

# Related

  - [`select_rows`](@ref)
  - [`leader_allocation`](@ref)
  - [`AssetPanel`](@ref)
"""
function investable_sample(rows::ReturnsResult, idx, ::Nothing)
    return port_opt_view(rows, idx, :)
end
function investable_sample(rows::ReturnsResult, idx, imsk::BitVector)
    rd = port_opt_view(rows, idx, :)
    static = isnothing(rd.pnl) || panel_is_static(rd.pnl)
    M = static ? trues(size(rd.X)) : BitMatrix(rd.pnl.amsk)
    M .&= transpose(imsk)
    return rebuild_struct(rd, (; pnl = AssetPanel(; amsk = M, emsk = M)))
end
"""
    reprojection(proj::AbstractProjectionGeometry, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector, imsk::Option{BitVector}, step::Option{<:ProjectionStep})
    reprojection(proj::AbstractProjectionGeometry, set::AbstractAllocationSet, q::AbstractVector, w::AbstractVector, imsk::Option{BitVector}, step::Option{<:ProjectionStep})

Projects onto the head's Allocation Set an allocation that a [`MirrorDescent`](@ref) rule plays without a step to it.

There are two such allocations. One is the uniform mix of the iterate under `alpha`. The other is the Start Allocation that a restart of a Learning-Rate Schedule returns to. Either can lie outside the set. The mix does when the set excludes the uniform allocation. The start does when a turnover ceiling or a MIP kind excludes it from the book the fund now holds. So the head projects them again, in the rule's own geometry, as an [`ExpertMixture`](@ref) projects its blend with [`blend_projection`](@ref).

On a [`BoundedAllocationSet`](@ref), the function returns an allocation inside the bounds unchanged, so the default set costs nothing. On every other set the projection is a programme, and a rule with a positive `alpha` solves two programmes per period. With an Investable Mask, the function projects `q` at the mask on every set.

# Arguments

  - `proj`: The rule's geometry.
  - `set`: The set, resolved.
  - `q`: The allocation to play.
  - `w`: The Price-Adjusted Allocation the step trades from.
  - `imsk`: The Investable Mask of the step, or `nothing`.
  - `step`: The [`ProjectionStep`](@ref) of the row, which takes the Held Step of the projection, or `nothing` outside a fold.

# Returns

  - `w'::AbstractVector`: `q` itself on a bounded set it lies in, its projection at the mask otherwise.

# Related

  - [`project`](@ref)
  - [`blend_projection`](@ref)
  - [`played_allocation`](@ref)
"""
function reprojection(proj::AbstractProjectionGeometry, set::BoundedAllocationSet,
                      q::AbstractVector, w::AbstractVector, imsk::Option{BitVector},
                      step::Option{<:ProjectionStep})
    wb = set.wb
    inside = isnothing(imsk) && all(wb.lb .<= q .<= wb.ub)
    return inside ? q : project(proj, set, q, w, imsk, step)
end
function reprojection(proj::AbstractProjectionGeometry, set::AbstractAllocationSet,
                      q::AbstractVector, w::AbstractVector, imsk::Option{BitVector},
                      step::Option{<:ProjectionStep})
    return project(proj, set, q, w, imsk, step)
end
"""
    blend_projection(proj::EuclideanProjection, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector, imsk::Option{BitVector}, step::Option{<:ProjectionStep})
    blend_projection(proj::EuclideanProjection, set::AbstractAllocationSet, q::AbstractVector, w::AbstractVector, imsk::Option{BitVector}, step::Option{<:ProjectionStep})

Projects the blend of an [`ExpertMixture`](@ref) onto the head's set a second time, when the set needs it.

On a [`BoundedAllocationSet`](@ref) with no mask, the function returns the blend unchanged. The bounds and the budget define a convex set, so a convex blend of allocations in it is in it too, and the projection is the identity. On every other set the function calls [`project`](@ref), which gives the repair that a turnover ceiling or a MIP kind needs. With an Investable Mask, the function projects the blend at the mask on every set, because the book of an expert that held its step can hold an asset outside it. A Held Step of the projection goes to the [`ProjectionStep`](@ref) `step` of the row.

# Related

  - [`ExpertMixture`](@ref)
  - [`project`](@ref)
"""
function blend_projection(proj::EuclideanProjection, set::BoundedAllocationSet,
                          q::AbstractVector, w::AbstractVector, ::Nothing,
                          ::Option{<:ProjectionStep})
    return q
end
function blend_projection(proj::EuclideanProjection, set::AbstractAllocationSet,
                          q::AbstractVector, w::AbstractVector, imsk::Option{BitVector},
                          step::Option{<:ProjectionStep})
    return project(proj, set, q, w, imsk, step)
end
function assert_rule_admits_set(alg::FollowTheLeader{<:Any,
                                                     <:AbstractJuMPOptimisationEstimator},
                                set::ProgrammeAllocationSet)::Nothing
    # The constructor of the rule admits only JuMP members in the chain, see
    # `assert_leader_chain`, so the walk ends at `nothing`.
    member = alg.opt
    while !isnothing(member)
        assert_leader_keeps_programme_set(member, set)
        member = member.fb
    end
    return nothing
end
"""
    assert_leader_keeps_programme_set(opt::AbstractJuMPOptimisationEstimator, set::ProgrammeAllocationSet)
    assert_leader_keeps_programme_set(opt::NearOptimalCentring, set::ProgrammeAllocationSet)
    assert_leader_keeps_programme_set(opt::FactorRiskContribution, set::ProgrammeAllocationSet)

Assert that one member of the fallback chain of the held JuMP estimator of a [`FollowTheLeader`](@ref) rule keeps every constraint of the head's [`ProgrammeAllocationSet`](@ref) in the model of its answer.

The re-solve passes the set as a later block of the entry, and the rule plays the optimum with no projection at `gamma = 0`. So the answer of each member must lie in the set. Every JuMP head adds every row of a later block to its model, and two members drop rows of it:

  - The centring model of [`UnconstrainedNearOptimalCentring`](@ref) holds the weight bounds and the short and gross budgets of the block alone. So a linear constraint, a ceiling or a turnover of the set would not bind the leader, and the allocation of the head would leave the set.
  - The rows of a semidefinite phylogeny of the set bind the lift of the asset weights. A [`FactorRiskContribution`](@ref) writes no term on that lift, so the rows bind nothing, as its constructor states for `opt.ple`.

The configuration alone decides each one, so [`assert_rule_admits_set`](@ref) calls this function on each member of the chain, and the head refuses the pair at construction, as it refuses the solver-free leader under a programme set. A [`BoundedAllocationSet`](@ref) holds bounds alone, so it admits every member.

# Arguments

  - `opt`: The held estimator, or a member of its fallback chain.
  - `set`: The head's Allocation Set.

# Validation

  - `opt` is not a [`NearOptimalCentring`](@ref) under [`UnconstrainedNearOptimalCentring`](@ref). An `ArgumentError` is thrown otherwise. Use [`ConstrainedNearOptimalCentring`](@ref), which adds every row of the set.
  - `opt` is not a [`FactorRiskContribution`](@ref) when the `ple` of `set` holds a semidefinite phylogeny. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`assert_rule_admits_set`](@ref)
  - [`assert_leader_chain`](@ref)
"""
function assert_leader_keeps_programme_set(::AbstractJuMPOptimisationEstimator,
                                           ::ProgrammeAllocationSet)::Nothing
    return nothing
end
function assert_leader_keeps_programme_set(opt::NearOptimalCentring,
                                           ::ProgrammeAllocationSet)::Nothing
    @argcheck(!isa(opt.constraints, UnconstrainedNearOptimalCentring),
              ArgumentError("a `FollowTheLeader` holds a `NearOptimalCentring` leader under `UnconstrainedNearOptimalCentring` beside a `ProgrammeAllocationSet`. The centring model of that algorithm holds the weight bounds and the short and gross budgets of the set alone, and the rule plays the leader with no projection at `gamma = 0`, so a linear constraint, a ceiling or a turnover of the set would not bind the allocation of the head. Use `constraints = ConstrainedNearOptimalCentring()`, which adds every row of the set, or a `BoundedAllocationSet` for bounds alone."))
    return nothing
end
# The rows of a semidefinite phylogeny of the set bind the lift of the asset weights. A factor
# head writes no term on that lift, so the rows bind nothing, as its constructor states for
# `opt.ple` (#2033, #2126).
function assert_leader_keeps_programme_set(::FactorRiskContribution,
                                           set::ProgrammeAllocationSet)::Nothing
    @argcheck(!holds_precomputed(set.cbe.ple,
                                 Union{SemiDefinitePhylogeny,
                                       SemiDefinitePhylogenyEstimator}),
              ArgumentError("a `FollowTheLeader` over a `FactorRiskContribution` cannot take a `ProgrammeAllocationSet` whose `ple` holds a semidefinite phylogeny, and neither can a leader with a `FactorRiskContribution` in its fallback chain. The re-solve gives the set to the leader as a block. The rows of the phylogeny bind the lift of the asset weights, and the factor head writes no term on that lift, so the rows would bind nothing. Put the phylogeny on a `MeanRisk` leader, or use an `IntegerPhylogeny` on the set."))
    return nothing
end
public set_allocation_set_constraints!, set_divergence_objective!
