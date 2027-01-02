"""
$(DocStringExtensions.TYPEDSIGNATURES)

Validate that the [`PipelineContext`](@ref) slot `slot` is populated before step `est` runs.

# Arguments

  - `ctx`: The pipeline context.
  - `slot`: The required slot, one of [`PIPELINE_SLOTS`](@ref).
  - `est`: The step about to run, used in the error message.

# Returns

  - `nothing`.

# Related

  - [`run_step`](@ref)
  - [`PipelineContext`](@ref)
"""
function require_slot(ctx::PipelineContext, slot::Symbol, est)::Nothing
    @argcheck(!isnothing(getproperty(ctx, slot)),
              IsNothingError("the :$slot slot of the pipeline context must be populated before a $(typeof(est)) step can run; add an earlier step that writes :$slot or provide it as the pipeline input"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a new [`PipelineContext`](@ref) with slot `slot` set to `val` and every other slot unchanged.

# Arguments

  - `ctx`: The pipeline context.
  - `slot`: The slot to write, one of [`PIPELINE_SLOTS`](@ref).
  - `val`: The value to write.

# Returns

  - `ctx::PipelineContext`: The updated context.

# Related

  - [`run_step`](@ref)
  - [`PipelineContext`](@ref)
"""
function set_slot(ctx::PipelineContext, slot::Symbol, val)::PipelineContext
    return Accessors.set(ctx, Accessors.PropertyLens{slot}(), val)
end
"""
    run_step(est, ctx::PipelineContext, ps::Option{PipelineStep} = nothing) -> (fitted, ctx′)

Execute one pipeline step: fit `est` on the [`PipelineContext`](@ref) slots it reads and return the fitted object together with a new context whose written slot is updated.

A [`PipelineStep`](@ref) checks the slots that it declares, then runs its estimator with itself in the slot `ps`. A bare step runs with `ps = nothing`. Three estimators read the wrapper. A callable writes its value to the slot that `ps.writes` names. An uncertainty-set estimator reads the parameters that it bounds from `ps.target`, and a bare one is refused. A constraint estimator resolves its routing target from `ps.target`, or from its family when it runs bare. Every other estimator ignores the slot.

Each estimator family dispatches to its native verb — [`prior`](@ref) for prior estimators, [`clusterise`](@ref)/[`phylogeny_matrix`](@ref) for phylogeny estimators, [`optimise`](@ref) for optimisation estimators, [`fit_preprocessing`](@ref)/[`apply_preprocessing`](@ref) for preprocessing estimators. The fitted object is what [`apply_preprocessing`](@ref) later uses to transform unseen data windows; for non-preprocessing steps it is the step's ordinary result.

Estimators whose family is not steppable throw an `ArgumentError` directing the caller to [`PipelineStep`](@ref).

A step that reads the returns reads them from the source that its own reader states in its `x_src` field, as the same reader does in the slot of an optimiser. A [`PipelineStep`](@ref) wrapper holds no source.

# Arguments

  - `est`: The step estimator (or a [`PipelineStep`](@ref) wrapper).
  - `ctx`: The pipeline context.
  - `ps`: The wrapper that holds `est`, or `nothing` for a bare step.

# Returns

  - `(fitted, ctx′)`: The fitted object and the updated context.

# Related

  - [`apply_preprocessing`](@ref)
  - [`fit_preprocessing`](@ref)
  - [`PipelineContext`](@ref)
  - [`PipelineStep`](@ref)
"""
function run_step(est, ::PipelineContext, ::Any = nothing)
    return throw(ArgumentError("a $(typeof(est)) is not steppable; wrap it in a PipelineStep to declare its reads/writes explicitly"))
end
function run_step(pe::AbstractPriorEstimator, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    require_slot(ctx, :returns, pe)
    pr = prior(pe, ctx.returns)
    return pr, set_slot(ctx, :prior, pr)
end
function run_step(cle::AbstractClustersEstimator, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    require_slot(ctx, :returns, cle)
    res = clusterise(cle, ctx.returns; rd = ctx.returns)
    return res, set_slot(ctx, :phylogeny, res)
end
function run_step(ne::AbstractNetworkEstimator, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    require_slot(ctx, :returns, ne)
    res = phylogeny_matrix(ne, ctx.returns; rd = ctx.returns)
    return res, set_slot(ctx, :phylogeny, res)
end
function run_step(opt::AbstractPortfolioOptimiser, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    require_slot(ctx, :returns, opt)
    res = optimise(opt, ctx.returns)
    return res, set_slot(ctx, :opt, res)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Execute a precomputed optimisation result as the optimisation step: there is nothing to solve, so the result is written to the `opt` slot as-is and the fold predicts with its weights.

This is how a *mixed* [`TimeDependent`](@ref) schedule runs its result entries: the fold-loop swap ([`update_time_dependent_estimator`](@ref)) replaces the schedule step with entry `i`, which may be an estimator (the fold optimises) or a result (the fold only predicts). A result cannot consume computed context slots — see [`maybe_inject_step`](@ref) for the fail-closed injection rules.

# Related

  - [`run_step`](@ref)
  - [`maybe_inject_step`](@ref)
  - [`TD_OptE_Opt`](@ref)
"""
function run_step(res::AbstractNonFiniteAllocationOptimisationResult, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    return res, set_slot(ctx, :opt, res)
end
function run_step(est::AbstractPricesPreprocessingEstimator, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    require_slot(ctx, :prices, est)
    res = fit_preprocessing(est, ctx.prices)
    return res, set_slot(ctx, :prices, apply_preprocessing(res, ctx.prices))
end
function run_step(est::AbstractReturnsPreprocessingEstimator, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    require_slot(ctx, :returns, est)
    res = fit_preprocessing(est, ctx.returns)
    return res, set_slot(ctx, :returns, apply_preprocessing(res, ctx.returns))
end
# A wrapper inside a wrapper runs as a bare step of the outer one, so the outer slot is ignored.
function run_step(ps::PipelineStep, ctx::PipelineContext, ::Option{PipelineStep} = nothing)
    for r in ps.reads
        require_slot(ctx, r, ps.est)
    end
    return run_step(ps.est, ctx, ps)
end
# The estimator of the step selects the method. A callable writes its value to the slot the
# step names, a set or a constraint estimator reads the target of the step, and every other
# estimator ignores the step.
function run_step(f::Function, ctx::PipelineContext, ps::PipelineStep)
    val = f(ctx)
    return val, set_slot(ctx, ps.writes, val)
end
function run_step(ue::AbstractUncertaintySetEstimator, ::PipelineContext,
                  ::Nothing = nothing)
    return throw(ArgumentError("a $(typeof(ue)) step must declare which parameter it bounds; wrap it in a PipelineStep with target = :mu, target = :sigma, or target = :both"))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Read the slot an uncertainty-set step fits from, as the arguments its verb takes.

An estimator that reads a prior result — [`reads_prior_result`](@ref) answers `true` — is fitted from the `prior` slot, and never touches the returns; every other estimator is fitted from the `returns` slot, whose `X` and `F` its verb takes. The estimator reads the source that its own prior states, [`returns_source`](@ref) of `ue.pe`, as the verb over a [`ReturnsResult`](@ref) reads it. The observations of a Shared Series gap that the fit reads are dropped first with [`shared_series_fit`](@ref): a gap of a vector benchmark under `ExcessSource()`, and a gap of the factor returns when the prior of the estimator reads them. Each fixed observation weight in the tree of the estimator loses the same observations, so the function returns the cut estimator too. When the optimiser receives the set, the `returns` slot already has the gaps of its group dropped, see [`run_group_step`](@ref), so a raw prior in an excess group reads the same observations as the other readers of the group. The asset returns are then read with [`benchmark_relative_returns`](@ref) under the same source. The required slot is checked here, so a missing one is refused with an error that names it before any fit. The predicate reads the type, so the branch folds.

# Arguments

  - `ue`: The uncertainty-set estimator.
  - `ctx`: The pipeline context.

# Validation

  - The slot the estimator reads is filled, through [`require_slot`](@ref).
  - The rules of [`benchmark_relative_returns`](@ref) and [`shared_series_fit`](@ref).

# Returns

  - `ue::AbstractUncertaintySetEstimator`: The estimator that the fit reads, cut to the observations that the fit keeps. A prior-reading estimator comes back with no change.
  - `src::Tuple`: `(ctx.prior,)` for a prior-reading estimator, `(X, F)` otherwise, where `X` is the asset returns from the source of `ue.pe` and both hold the observations that the fit keeps.

# Related

  - [`run_step`](@ref)
  - [`reads_prior_result`](@ref)
  - [`require_slot`](@ref)
"""
function uncertainty_step_source(ue::AbstractUncertaintySetEstimator, ctx::PipelineContext)
    if reads_prior_result(ue)
        require_slot(ctx, :prior, ue)
        return ue, (ctx.prior,)
    end
    require_slot(ctx, :returns, ue)
    x_src = returns_source(ue.pe)
    ue, rd = shared_series_fit(ue, ctx.returns, x_src, reads_factor_returns(ue.pe))
    return ue, (benchmark_relative_returns(rd, x_src), rd.F)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Execute an uncertainty-set step pinned to a target and merge its result into the `uncertainty` slot.

The target comes from the [`PipelineStep`](@ref) wrapper:

  - `:mu` computes [`mu_ucs`](@ref) and fills the mean half.
  - `:sigma` computes [`sigma_ucs`](@ref) and fills the covariance half.
  - `:both` computes [`ucs`](@ref), which derives *both* halves from one fit — sharing the prior and, for the sampling algorithms, the simulation draws — and is therefore cheaper than the two narrowed calls.

A narrowed step fills its half of the [`PipelineUncertaintySets`](@ref) pair and leaves the other untouched, so separate `:mu` and `:sigma` steps compose. Every populated half must reach the optimiser: each becomes its own [routing target](@ref PIPELINE_ROUTING_TARGETS) — `:mu_ucs` and `:sigma_ucs` — and neither is [optional](@ref PIPELINE_OPTIONAL_TARGETS), so a set that cannot be routed is rejected rather than dropped and `:both` requires an optimiser with an [`ArithmeticReturn`](@ref) *and* an [`UncertaintySetVariance`](@ref) risk measure.

Which slot the step reads is decided by [`reads_prior_result`](@ref). An estimator with a prior of its own is fitted from the `returns` slot. One that reads a prior result — an [`AbstractPriorUncertaintySetEstimator`](@ref), or a returns-data estimator with `pe = nothing` — is fitted from the `prior` slot instead, so a prior step must come earlier; the returns are not read at all, so a pipeline that writes `:prior` from a precomputed result needs no `:returns` slot for such a step.

# Arguments

  - `ue`: The uncertainty-set estimator.
  - `ctx`: The pipeline context; requires the `returns` slot, or the `prior` slot for an estimator that reads a prior result.
  - `ps`: The wrapper of `ue`. Its `target` is `:mu`, `:sigma`, or `:both`; anything else throws an `ArgumentError`.

# Returns

  - `(res, ctx′)`: The computed result and the updated context. For `:both`, `res` is the `(mu, sigma)` [`PipelineUncertaintySets`](@ref) pair; otherwise it is the single [`AbstractUncertaintySetResult`](@ref).

# Related

  - [`run_step`](@ref)
  - [`PipelineStep`](@ref)
  - [`PipelineUncertaintySets`](@ref)
  - [`uncertainty_step_source`](@ref)
  - [`reads_prior_result`](@ref)
  - [`AbstractPriorUncertaintySetEstimator`](@ref)
  - [`ucs`](@ref)
"""
function run_step(ue::AbstractUncertaintySetEstimator, ctx::PipelineContext,
                  ps::PipelineStep)
    target = ps.target
    @argcheck(target in (:mu, :sigma, :both),
              ArgumentError("the PipelineStep target of a $(typeof(ue)) step must be :mu, :sigma, or :both, got $(repr(target))"))
    ue, src = uncertainty_step_source(ue, ctx)
    cur = ctx.uncertainty
    res, pair = if target == :mu
        r = mu_ucs(ue, src...)
        r, PipelineUncertaintySets(; mu = r, sigma = isnothing(cur) ? nothing : cur.sigma)
    elseif target == :sigma
        r = sigma_ucs(ue, src...)
        r, PipelineUncertaintySets(; mu = isnothing(cur) ? nothing : cur.mu, sigma = r)
    else
        mu_set, sigma_set = ucs(ue, src...)
        p = PipelineUncertaintySets(; mu = mu_set, sigma = sigma_set)
        p, p
    end
    return res, set_slot(ctx, :uncertainty, pair)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the [`UniverseSets`](@ref) a constraint-generation step needs from the universe names of the context's `returns` slot.

Every axis the returns declare is declared here: `nx` always, and `nf` whenever the returns carry factors. `nf` is the default `tfkey`, the **time-series** factor axis, and that is the right axis because the returns carry `F` and nothing else: a cross-sectional model's factors are the exposures its own fit was built from, and no returns result carries them. An [`ExposureConstraintEstimator`](@ref) step resolves its names against this axis, and taking it from `rd.nf` is what makes it agree with the loadings by construction — the columns of `rr.M` are the factors the regression was fitted on, which are the columns of `rd.F`. A step whose loadings are a [`CrossSectionalFactorModel`](@ref) therefore finds no `cfkey` entry here and says so through [`factor_universe`](@ref); such a mandate needs sets a caller supplies.

A [`UniverseSets`](@ref) refuses a name that equals one of its keys, and the names here come from the data. Each key therefore starts from its default in [`SETS_KEY_DEFAULTS`](@ref), and [`free_sets_key`](@ref) moves it away from the names. With an asset of the name `"nx"`, the sets take `xkey = "nx_"`, and an equation can name the asset. A step with a [`DependencySpace`](@ref) also names the nodes of the Exogenous Graphs of the returns, so its keys miss the nodes too.

Constraint estimators referencing groups beyond the plain universe names cannot be satisfied by this minimal set; precompute their result instead, or wrap a callable in a [`PipelineStep`](@ref) that supplies richer sets.

# Arguments

  - `ctx`: The pipeline context; requires the `returns` slot.
  - `est`: The step about to run. The error message names it, and [`holds_node_reader`](@ref) tells whether it reads the nodes of a graph.

# Returns

  - `sets::UniverseSets`: Universe sets whose `xkey` entry holds the asset names, plus a `tfkey` entry holding the factor names when the returns carry them.

# Related

  - [`run_step`](@ref)
  - [`UniverseSets`](@ref)
"""
function pipeline_asset_sets(ctx::PipelineContext, est)::UniverseSets
    require_slot(ctx, :returns, est)
    (; nx, nf, G) = ctx.returns
    nodes = if isnothing(G) || !holds_node_reader(est)
        String[]
    else
        String[n for g in G for (_, s) in graph_snapshot_list(g) for n in s.nodes]
    end
    names = vcat(nx, something(nf, String[]), nodes)
    ks = map(k -> free_sets_key(k, names), SETS_KEY_DEFAULTS)
    dict = isnothing(nf) ? Dict(ks.xkey => nx) : Dict(ks.xkey => nx, ks.tfkey => nf)
    return UniverseSets(; ks..., dict = dict)
end
"""
    add_constraint_result(ctx::PipelineContext, res::AbstractConstraintResult) -> PipelineContext
    add_constraint_result(ctx::PipelineContext, res::AbstractVector) -> PipelineContext
    add_constraint_result(ctx::PipelineContext, ::Nothing) -> PipelineContext

Append a constraint result to the `constraints` slot of the context.

The slot accumulates: the first result is stored as-is, later results widen it into a `Vector{AbstractConstraintResult}` preserving step order.

Two shapes constraint generation can return are absorbed rather than rejected, because both are ordinary outcomes of a step rather than errors:

  - `nothing`, which is what [`linear_constraints`](@ref) returns when every row was dropped — a non-`strict` run whose names were all unknown, or a re-basis the loadings annihilated. The step contributed no constraint, so the slot is left untouched; the slot's job is to carry constraints, not to re-diagnose a condition generation already decided was recoverable.
  - a vector, which is what a step wrapping a vector of estimators returns. Its elements are appended individually, so they reach [`constraint_targets`](@ref) as siblings of every other step's result rather than as a nested vector it has no case for.

# Arguments

  - `ctx`: The pipeline context.
  - `target`: The [routing target](@ref PIPELINE_ROUTING_TARGETS) the value must land in. The value is paired with it as a [`TargetedConstraint`](@ref) only when its own type does not already name that target (see [`implicit_constraint_target`](@ref)).
  - `res`: The computed value to append, `nothing`, or a vector of either.

# Returns

  - `ctx′::PipelineContext`: The updated context.

# Related

  - [`run_step`](@ref)
  - [`TargetedConstraint`](@ref)
  - [`PipelineContext`](@ref)
  - [`constraint_targets`](@ref)
"""
function add_constraint_result(ctx::PipelineContext,
                               res::AbstractConstraintResult)::PipelineContext
    cur = ctx.constraints
    val = if isnothing(cur)
        res
    elseif isa(cur, AbstractVector)
        AbstractConstraintResult[cur; res]
    else
        AbstractConstraintResult[cur, res]
    end
    return set_slot(ctx, :constraints, val)
end
function add_constraint_result(ctx::PipelineContext, target::Symbol, res)::PipelineContext
    #! A value whose own type names the target needs no wrapper, so the slot keeps the
    #! bare result wherever it can and a reader of the slot sees what generation returned.
    tagged = if implicit_constraint_target(res) === target
        res
    else
        TargetedConstraint(target, res)
    end
    return add_constraint_result(ctx, tagged)
end
function add_constraint_result(ctx::PipelineContext, ::Symbol, ::Nothing)::PipelineContext
    return ctx
end
function add_constraint_result(ctx::PipelineContext, target::Symbol,
                               res::AbstractVector)::PipelineContext
    for r in res
        ctx = add_constraint_result(ctx, target, r)
    end
    return ctx
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the value a constraint step contributes to the `constraints` slot.

One method per constraint family, each calling that family's constraint-generation verb. The value is paired with its [routing target](@ref PIPELINE_ROUTING_TARGETS) by [`run_step`](@ref); this method decides only *what* is computed, never where it lands.

A family that reads the returns reads them from the source that its own reader states, as it does in the slot of an optimiser. The phylogeny and centrality families pass `ctx.returns` to their verb, which reads the `x_src` of the estimator. An exposure constraint refits through the regression of its [`FactorSpace`](@ref), which states its own source. An estimator of weight bounds gets `ctx.returns` as `rd`, as it does in the `wb` field of an optimiser, so a [`ScoreWeightBounds`](@ref) scores the assets of the window of the step. A [`WeightBoundsEstimator`](@ref) ignores `rd`.

# Arguments

  - `ce`: The constraint estimator.
  - `ctx`: The pipeline context.

# Returns

  - The computed value, `nothing`, or a vector of either.

# Related

  - [`run_step`](@ref)
  - [`pipe_constraint_targets`](@ref)
  - [`pipeline_asset_sets`](@ref)
"""
function constraint_step_value(ce::AbstractWeightBoundsEstimator, ctx::PipelineContext)
    return weight_bounds_constraints(ce, pipeline_asset_sets(ctx, ce); rd = ctx.returns)
end
function constraint_step_value(ce::LinearConstraintEstimator, ctx::PipelineContext)
    return linear_constraints(ce, pipeline_asset_sets(ctx, ce))
end
function constraint_step_value(ce::ThresholdEstimator, ctx::PipelineContext)
    return threshold_constraints(ce, pipeline_asset_sets(ctx, ce))
end
function constraint_step_value(ce::RiskBudgetEstimator, ctx::PipelineContext)
    return risk_budget_constraints(ce, pipeline_asset_sets(ctx, ce))
end
function constraint_step_value(ce::AssetSetsMatrixEstimator, ctx::PipelineContext)
    return asset_sets_matrix(ce, pipeline_asset_sets(ctx, ce))
end
function constraint_step_value(ce::ConcentrationLimitEstimator, ctx::PipelineContext)
    return concentration_limit_constraints(ce, pipeline_asset_sets(ctx, ce))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the [routing target](@ref PIPELINE_ROUTING_TARGETS) a constraint step writes.

The family declares its targets through [`pipe_constraint_targets`](@ref) and the step's [`PipelineStep`](@ref) wrapper supplies `target`. The three outcomes are the three tuple lengths that declaration can have — no target means the family is not a step, one means the step needs no annotation, several mean it must carry one.

# Arguments

  - `ce`: The constraint estimator.
  - `target`: The step's declared target, or `nothing` when it carries no annotation.

# Returns

  - `target::Symbol`: The resolved routing target.

# Related

  - [`pipe_constraint_targets`](@ref)
  - [`run_step`](@ref)
"""
function resolve_constraint_target(ce::AbstractConstraintEstimator,
                                   target::Option{Symbol})::Symbol
    ts = pipe_constraint_targets(ce)
    name = Base.typename(typeof(ce)).wrapper
    @argcheck(!isempty(ts),
              ArgumentError("a $name computes no value for the constraints slot, so it is not a pipeline step; precompute its result and pass it to the optimiser, or wrap a callable in a PipelineStep that writes :constraints"))
    return resolve_constraint_target(target, ts, name)
end
# An unstated target is the one target the estimator names, and a stated one must be among
# them.
function resolve_constraint_target(::Nothing, ts, name)::Symbol
    @argcheck(length(ts) == 1,
              ArgumentError("a $name step must declare which routing target it writes, because its result names $(length(ts)) of them; wrap it in a PipelineStep with target = one of $ts"))
    return ts[1]
end
function resolve_constraint_target(target::Symbol, ts, name)::Symbol
    @argcheck(target in ts,
              ArgumentError("the PipelineStep target of a $name step must be one of $ts, got :$target"))
    return target
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Execute a constraint step and append its value, paired with its [routing target](@ref PIPELINE_ROUTING_TARGETS), to the `constraints` slot.

Every constraint family that computes a value is a step, and every value it computes has a declared destination — that is the whole of the rule, and [`pipe_constraint_targets`](@ref) is where it is written down. The destination travels with the value as a [`TargetedConstraint`](@ref) rather than being re-derived from the result type at injection, so a family whose result type names no unique field (a [`Threshold`](@ref), a centrality [`LinearConstraint`](@ref), an asset-sets matrix) routes as cleanly as one whose does.

# Arguments

  - `ce`: The constraint estimator.
  - `ctx`: The pipeline context.
  - `target`: The [`PipelineStep`](@ref) target, or `nothing` for an unwrapped step. The method for a `PipelineStep` passes the `target` of the wrapper.

# Returns

  - `(res, ctx′)`: The computed value and the updated context. `res` is the bare value, so what a fitted pipeline reports is the constraint result itself rather than the routing wrapper.

# Related

  - [`run_step`](@ref)
  - [`resolve_constraint_target`](@ref)
  - [`constraint_step_value`](@ref)
  - [`add_constraint_result`](@ref)
"""
function run_step(ce::AbstractConstraintEstimator, ctx::PipelineContext,
                  target::Option{Symbol} = nothing)
    target = resolve_constraint_target(ce, target)
    res = constraint_step_value(ce, ctx)
    return res, add_constraint_result(ctx, target, res)
end
function run_step(ce::AbstractConstraintEstimator, ctx::PipelineContext, ps::PipelineStep)
    return run_step(ce, ctx, ps.target)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute an [`ExposureConstraintEstimator`](@ref) step's value: re-base its rows through the basis of its space into an asset-space [`LinearConstraint`](@ref). A [`PositionConstraintEstimator`](@ref) step resolves the constraint that it wraps in the same way, and its value is a [`PositionConstraint`](@ref).

This is the one constraint step that can read a computed slot other than `:returns`. [`pipe_reads`](@ref) of the space gives them. For a [`FactorSpace`](@ref) with no `re`, the basis is `ctx.prior.rr`, so a prior step must come earlier; a prior that carries no regression makes [`constraint_space_basis`](@ref) throw, which is the intended failure — see [`ExposureConstraintEstimator`](@ref).

`ctx.returns` is passed as well, so a space that names a regression **estimator** refits the loadings here rather than throwing. That is the one arrangement in which a prior carrying no factor block still admits a factor mandate — see [`FactorSpace`](@ref). The refit reads the returns from the source that the regression of the space states, as it does in the `lcse` field of an optimiser. A [`DependencySpace`](@ref) reads the Exogenous Graph of `ctx.returns`, and it needs no prior step.

!!! warning

    Under a [`FactorSpace`](@ref) the constraint is **pinned to the pipeline's prior**. Its rows were projected through the loadings this step saw, and a downstream optimiser that refits its own prior does not re-project them. Passing the estimator to the optimiser's `lcse` field instead recomputes the projection with the optimiser's own prior, per fold, which is what a cross-validated factor mandate needs.

# Related

  - [`run_step`](@ref)
  - [`ExposureConstraintEstimator`](@ref)
  - [`linear_constraints`](@ref)
  - [`pipeline_asset_sets`](@ref)
"""
function constraint_step_value(ce::Union{ExposureConstraintEstimator,
                                         PositionConstraintEstimator}, ctx::PipelineContext)
    foreach(s -> require_slot(ctx, s, ce), pipe_reads(ce))
    rr = isnothing(ctx.prior) ? nothing : ctx.prior.rr
    return linear_constraints(ce, pipeline_asset_sets(ctx, ce); rr = rr, rd = ctx.returns)
end
function constraint_step_value(ce::AbstractPhylogenyConstraintEstimator,
                               ctx::PipelineContext)
    require_slot(ctx, :returns, ce)
    return phylogeny_constraints(ce, ctx.returns; rd = ctx.returns)
end
function constraint_step_value(ce::AbstractCentralityConstraint, ctx::PipelineContext)
    require_slot(ctx, :returns, ce)
    return centrality_constraints(ce, ctx.returns; rd = ctx.returns)
end
pipe_reads(::PricesToReturns) = (:prices,)
pipe_writes(::PricesToReturns)::Symbol = :returns
function run_step(ptr::PricesToReturns, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    require_slot(ctx, :prices, ptr)
    return ptr, set_slot(ctx, :returns, apply_preprocessing(ptr, ctx.prices))
end
"""
    pipe_writes(::TrainTestSplit) = :split
    pipe_reads(::TrainTestSplit) = ()

A [`TrainTestSplit`](@ref) narrows whichever data slot the pipeline input filled, so the slot it writes is not a property of its type.

`:split` is a sentinel, deliberately *not* a member of [`PIPELINE_SLOTS`](@ref): it names the step (`pipe.names` reads `"split"`), invalidates nothing, and satisfies nothing. That is sound only because a split is pinned to the first position of a [`Pipeline`](@ref), where both data slots are already available from the input and no derived slot exists to invalidate. Which data slot is actually rewritten — `:prices` or `:returns` — is decided at run time by [`run_step`](@ref).

# Related

  - [`TrainTestSplit`](@ref)
  - [`assert_split_position`](@ref)
  - [`PIPELINE_SLOTS`](@ref)
"""
pipe_writes(::TrainTestSplit)::Symbol = :split
pipe_reads(::TrainTestSplit) = ()
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Execute a [`TrainTestSplit`](@ref) step: replace the input data slot with the training window, and return the fitted [`TrainTestSplitResult`](@ref) holding both windows.

The split runs at whichever level the pipeline input supplied — `prices` when the pipeline was fed price-level data, `returns` otherwise — so the same estimator serves both. Every later step therefore fits on the training window alone, which is the whole point of pinning the split to the first position.

# Related

  - [`TrainTestSplit`](@ref)
  - [`fit_predict`](@ref)
  - [`run_step`](@ref)
"""
function run_step(tts::TrainTestSplit, ctx::PipelineContext,
                  ::Option{PipelineStep} = nothing)
    slot = !isnothing(ctx.prices) ? :prices : :returns
    require_slot(ctx, slot, tts)
    res = fit_preprocessing(tts, getproperty(ctx, slot))
    return res, set_slot(ctx, slot, res.train)
end
"""
    reader_frames(ps::PipelineStep, path::AbstractString, refit::Bool) -> ReturnsFrames

Return the frames that the estimator of a [`PipelineStep`](@ref) adds to the group of a [`Pipeline`](@ref).

The wrapper holds no source. The estimator that it wraps states its own, so the walk enters the field `est`.

# Arguments

  - `ps`: The step wrapper.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of `ps.est`, at the path `"<path>.est"`.

# Related

  - [`reader_frames`](@ref)
  - [`pipeline_frames`](@ref)
"""
function reader_frames(ps::PipelineStep, path::AbstractString, refit::Bool)
    return reader_frames(ps.est, join_path(path, :est), refit)
end
"""
    step_prior(step) -> Option{<:AbstractPriorEstimator}

Return the prior estimator that a step of a [`Pipeline`](@ref) fits into the `prior` slot, or `nothing`.

The answer sees through a [`PipelineStep`](@ref) and an [`Online`](@ref) wrapper. A nested `Pipeline` answers for its last step. A callable and a precomputed Prior Result state no source, so they answer `nothing`.

Internal machinery, not part of the user-facing API.

# Arguments

  - `step`: A step of a `Pipeline`.

# Returns

  - `pe::Option{<:AbstractPriorEstimator}`: The prior estimator of the step, or `nothing`.

# Related

  - [`pipeline_frames`](@ref)
  - [`assert_pipeline_data_benchmark`](@ref)
"""
step_prior(::Any) = nothing
step_prior(pe::AbstractPriorEstimator) = pe
step_prior(ps::PipelineStep) = step_prior(ps.est)
step_prior(o::Online) = step_prior(o.est)
"""
    pipe_step_targets(step) -> Tuple

Return the [routing targets](@ref PIPELINE_ROUTING_TARGETS) that the value of a step of a [`Pipeline`](@ref) fills in the last optimiser.

[`inject_context`](@ref) puts the `prior` slot into `pe`, and a clustering result in the `phylogeny` slot into `cle`. Every other target comes from [`pipe_required_targets`](@ref). A network step writes a phylogeny matrix, which reaches no target.

Internal machinery, not part of the user-facing API.

# Algorithm

 1. A step that writes `:prior` fills `:pe`.
 2. A step that writes `:phylogeny` fills `:cle` when it is a clustering estimator or a clustering result, and nothing otherwise.
 3. Every other step fills the targets that [`pipe_required_targets`](@ref) gives.

# Arguments

  - `step`: A step of a `Pipeline`.

# Returns

  - `targets::Tuple`: The routing targets of the value of the step.

# Related

  - [`pipe_target_paths`](@ref)
  - [`pipeline_frames`](@ref)
"""
function pipe_step_targets(step)
    slot = pipe_writes(step)
    return if slot === :prior
        (:pe,)
    elseif slot === :phylogeny
        est = isa(step, PipelineStep) ? step.est : step
        if isa(est, Union{AbstractClustersEstimator, AbstractClusteringResult})
            (:cle,)
        else
            ()
        end
    else
        pipe_required_targets(step)
    end
end
"""
    pipe_target_paths(x, ::Val{target}) -> Vector{String}

Return the paths, from the optimiser `x`, of the slots that a value at a [routing target](@ref PIPELINE_ROUTING_TARGETS) replaces.

The walk follows [`pipe_route`](@ref). A target goes into the field of the same name, or into the configuration that [`@pipe_delegates`](@ref) names. `:mu_ucs` goes into `ret.ucs` of a [`JuMPOptimiser`](@ref), and `:sigma_ucs` goes into the `ucs` of each [`UncertaintySetVariance`](@ref) in the field `r`. The frame walk of a [`Pipeline`](@ref) leaves these slots out of the group of the optimiser, because the value of the step replaces the reader that they hold.

Internal machinery, not part of the user-facing API.

# Algorithm

 1. `:sigma_ucs`: the path `"r.ucs"`, or `"r[i].ucs"` for each element `i` of a vector that is an `UncertaintySetVariance`. Only an optimiser that [`@pipe_route_sigma_ucs`](@ref) declares accepts this target, and each one has a field `r`.
 2. `:cle` in [`HierarchicalRiskParity`](@ref) or [`SchurComplementHierarchicalRiskParity`](@ref): the paths in the seriation `ser`, after `"ser"`, such as `"ser.cle"`, because [`pipe_route`](@ref) puts the clustering there. `:pe` in a head that holds no prior: the paths in its weight finaliser `wf`, after `"wf"`, because [`pipe_route`](@ref) puts the prior there. `:pe` in a [`TimeDependent`](@ref) schedule of finalisers: the paths in each entry `i`, after `"val[i]"`, and in the `default`, after `"default"`, as [`reader_frames`](@ref) names them.
 3. A target with a field of the same name in `x`: the name of the field.
 4. Otherwise the paths in the configuration of `x`, after its field name, see [`pipe_config_paths`](@ref).

# Arguments

  - `x`: The optimiser or the optimiser configuration.
  - `::Val{target}`: The routing target.

# Returns

  - `paths::Vector{String}`: The paths of the replaced slots. It is empty when `x` has no slot for the target.

# Related

  - [`pipe_step_targets`](@ref)
  - [`pipe_route`](@ref)
  - [`pipeline_frames`](@ref)
"""
function pipe_target_paths(x, t::Val{target})::Vector{String} where {target}
    return hasfield(typeof(x), target) ? [string(target)] : pipe_config_paths(x, t)
end
function pipe_target_paths(::JuMPOptimiser, ::Val{:mu_ucs})::Vector{String}
    return ["ret.ucs"]
end
function pipe_target_paths(x::Union{HierarchicalRiskParity,
                                    SchurComplementHierarchicalRiskParity},
                           t::Val{:cle})::Vector{String}
    # `pipe_route` puts a clustering into the seriation `ser` of HRP and Schur (#2174).
    return [join_path("ser", p) for p in pipe_target_paths(x.ser, t)]
end
function pipe_target_paths(x, t::Val{:sigma_ucs})::Vector{String}
    # Only an optimiser that `@pipe_route_sigma_ucs` declares accepts the target, and each
    # one holds the measures in its own field `r`.
    r = getfield(x, :r)
    return if isa(r, UncertaintySetVariance)
        ["r.ucs"]
    elseif isa(r, AbstractVector)
        [string("r[", i, "].ucs")
         for (i, y) in enumerate(r) if isa(y, UncertaintySetVariance)]
    else
        String[]
    end
end
"""
    pipe_config_paths(x, t::Val) -> Vector{String}

Return the paths of [`pipe_target_paths`](@ref) in the configuration of `x`, after the name of the field that holds it, or an empty vector when `x` delegates to no configuration.

A target that the [`ConstraintBlock`](@ref) of `x` accepts goes into the block, as [`pipe_route`](@ref) puts it there. So its path starts with the field that [`pipe_block_field`](@ref) names, such as `"cbe.ple"`, which is the path that the frame walk gives to the slot.

Internal machinery, not part of the user-facing API.

# Arguments

  - `x`: The optimiser.
  - `t`: The routing target.

# Returns

  - `paths::Vector{String}`: The paths from `x`.

# Related

  - [`pipe_target_paths`](@ref)
  - [`pipe_config_field`](@ref)
"""
function pipe_config_paths(x, t::Val)::Vector{String}
    f = pipe_block_accepts(x, t) ? pipe_block_field(x) : pipe_config_field(x)
    return if isnothing(f)
        String[]
    else
        [join_path(string(f), p) for p in pipe_target_paths(getfield(x, f), t)]
    end
end
"""
    pipe_prior_estimator(x)

Return the prior that the optimiser `x` holds in the field that receives the `:pe` routing target, or `nothing` when it has none.

The walk follows [`pipe_route`](@ref): the field `pe` of `x`, or of the configuration that [`@pipe_delegates`](@ref) names.

Internal machinery, not part of the user-facing API.

# Arguments

  - `x`: The optimiser or the optimiser configuration.

# Returns

  - `pe`: The prior estimator, the Prior Result or the schedule in the field, or `nothing`.

# Related

  - [`refits_regression`](@ref)
  - [`pipeline_frames`](@ref)
"""
function pipe_prior_estimator(x)
    if hasfield(typeof(x), :pe)
        return getfield(x, :pe)
    end
    f = pipe_config_field(x)
    return isnothing(f) ? nothing : pipe_prior_estimator(getfield(x, f))
end
"""
    cut_frames(x, path::AbstractString, refit::Bool, cut::AbstractVector{<:AbstractString}) -> ReturnsFrames

Return the frames that `x` adds to a group, without the slots at the paths in `cut`.

The walk of a [`Pipeline`](@ref) calls this function on its last optimiser. A step value replaces each slot in `cut`, so the reader that the slot holds never runs. The function enters only the values on the way to a cut slot, field by field and element by element, and gives every other value to [`reader_frames`](@ref). The optimiser itself is at the empty path, and it always enters, because a head has no method of `reader_frames`.

Internal machinery, not part of the user-facing API.

# Algorithm

 1. A value at a path in `cut` adds nothing.
 2. A value at a path that no cut path starts below adds `reader_frames(x, path, refit)`.
 3. Otherwise join the frames of each element of a vector, or of each field, with [`cut_children`](@ref).

# Arguments

  - $(arg_dict[:frame_x])
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])
  - `cut`: The paths of the replaced slots, from [`pipe_target_paths`](@ref).

# Returns

  - `fr::ReturnsFrames`: The frames of `x` without the cut slots.

# Related

  - [`pipeline_frames`](@ref)
  - [`reader_frames`](@ref)
  - [`merge_frames`](@ref)
"""
function cut_frames(x, path::AbstractString, refit::Bool,
                    cut::AbstractVector{<:AbstractString})::ReturnsFrames
    if path in cut
        return ReturnsFrames()
    end
    below = any(c -> isempty(path) ||
                     startswith(c, string(path, ".")) ||
                     startswith(c, string(path, "[")), cut)
    if !below
        return reader_frames(x, path, refit)
    end
    return cut_children(x, path, refit, cut)
end
"""
    cut_children(x, path::AbstractString, refit::Bool, cut::AbstractVector{<:AbstractString})
    cut_children(x::AbstractVector, path::AbstractString, refit::Bool,
                 cut::AbstractVector{<:AbstractString})

Return the frames of the fields of `x`, or of the elements of a vector, through [`cut_frames`](@ref), joined in order.

[`cut_frames`](@ref) calls this function on a value on the way to a cut slot. A field is at the path that [`join_path`](@ref) gives, and an element is at `"<path>[i]"`, as [`reader_frames`](@ref) names it. Each field goes through [`cut_slot_frames`](@ref), as each field of [`field_frames`](@ref) goes through [`slot_frames`](@ref). A field whose type holds no reader thus adds no path and no frames.

Internal machinery, not part of the user-facing API.

# Arguments

  - $(arg_dict[:frame_x])
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])
  - `cut`: The paths of the replaced slots.

# Returns

  - `fr::ReturnsFrames`: The frames of the fields or the elements, in order.

# Related

  - [`cut_frames`](@ref)
  - [`cut_slot_frames`](@ref)
"""
function cut_children(x, path::AbstractString, refit::Bool,
                      cut::AbstractVector{<:AbstractString})
    T = typeof(x)
    excess = false
    raw = String[]
    for i in 1:fieldcount(T)
        excess |= append_frames!(raw,
                                 cut_slot_frames(getfield(x, i), path, fieldname(T, i),
                                                 refit, cut))
    end
    return ReturnsFrames(excess, raw)
end
function cut_children(x::AbstractVector, path::AbstractString, refit::Bool,
                      cut::AbstractVector{<:AbstractString})
    excess = false
    raw = String[]
    for (i, y) in enumerate(x)
        excess |= append_frames!(raw, cut_frames(y, string(path, "[", i, "]"), refit, cut))
    end
    return ReturnsFrames(excess, raw)
end
"""
    cut_slot_frames(x, path::AbstractString, name::Union{Symbol, Int}, refit::Bool,
                    cut::AbstractVector{<:AbstractString}) -> ReturnsFrames
    cut_slot_frames(x::Union{NoReaderValue, AbstractRelistingAlgorithm, AbstractBookRestart},
                    path::AbstractString, name::Union{Symbol, Int}, refit::Bool,
                    cut::AbstractVector{<:AbstractString}) -> Nothing

Return the frames that the field `name` of the value at `path` adds to a group without the cut slots. Return `nothing` when the type of `x` holds no reader.

This is the step of [`cut_children`](@ref) into one field, as [`slot_frames`](@ref) is the step of the walk without a cut. A value that holds no reader by its type adds nothing, whether or not a cut names its path. The step thus builds no path for it. These are the values that [`slot_frames`](@ref) skips: a [`NoReaderValue`](@ref), and the relisting rule and the restart rule of an online head.

# Algorithm

The method that Julia selects is the algorithm.

 1. `x` holds no reader by its type: return `nothing`.
 2. Otherwise return `cut_frames(x, join_path(path, name), refit, cut)`.

# Arguments

  - $(arg_dict[:frame_x])
  - $(arg_dict[:frame_path])
  - `name`: The name of the field of the value at `path` that holds `x`, or its position in a `Tuple`, as `fieldname` gives it.
  - $(arg_dict[:frame_refit])
  - `cut`: The paths of the replaced slots.

# Returns

  - `fr::Option{ReturnsFrames}`: The frames of the field, or `nothing`.

# Related

  - [`cut_children`](@ref)
  - [`slot_frames`](@ref)
  - [`NoReaderValue`](@ref)
"""
function cut_slot_frames(x, path::AbstractString, name::Union{Symbol, Int}, refit::Bool,
                         cut::AbstractVector{<:AbstractString})
    return cut_frames(x, join_path(path, name), refit, cut)
end
function cut_slot_frames(::Union{NoReaderValue, AbstractRelistingAlgorithm,
                                 AbstractBookRestart}, ::AbstractString,
                         ::Union{Symbol, Int}, ::Bool, ::AbstractVector{<:AbstractString})
    return nothing
end
"""
    optimisation_steps(ests)

Return the steps of a [`Pipeline`](@ref) without a last allocation step, or `ests` itself when the last step writes no `:allocation` slot.

An allocation step, such as a [`WeightsToShares`](@ref), reads the `:opt` and `:prices` slots and no routing target, and it joins no group of readers. The checks and the walks that compare the earlier steps with the last optimiser read the steps before it: [`assert_routable`](@ref), [`assert_pipeline_data_benchmark`](@ref), [`pipeline_frames`](@ref) and [`pipeline_gap_sources`](@ref).

The steps without the last one come from [`front_steps`](@ref).

Internal machinery, not part of the user-facing API.

# Related

  - [`is_allocation_step`](@ref)
  - [`assert_terminal_order`](@ref)
  - [`pipe_terminal_optimiser`](@ref)
"""
function optimisation_steps(ests)
    return is_allocation_step(ests[end]) ? front_steps(ests) : ests
end
"""
    front_steps(x::Union{Tuple, AbstractVector})

Return the steps or the names of a [`Pipeline`](@ref) without the last entry.

A `Tuple` gives the tuple without its last entry, and a vector gives a new vector. Neither copies a step.

Internal machinery, not part of the user-facing API.

# Related

  - [`optimisation_steps`](@ref)
  - [`pipeline_of_fold`](@ref)
"""
front_steps(x::Tuple) = Base.front(x)
front_steps(x::AbstractVector) = x[begin:(end - 1)]
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the optimiser of the last step of a [`Pipeline`](@ref), or `nothing` when the pipeline has none that a construction check can read.

The checks that compare the earlier steps with the optimiser read it here: [`assert_routable`](@ref), [`assert_pipeline_data_benchmark`](@ref) and [`pipeline_frames`](@ref).

# Algorithm

 1. Read the optimiser from the last step, without its [`PipelineStep`](@ref) wrapper.
 2. Return `nothing` when the pipeline has one step, or when the optimiser is not an [`AbstractPortfolioOptimiser`](@ref). A [`TimeDependent`](@ref) schedule and a precomputed result are such steps, and the fold loop resolves them later. The type is checked first, because [`fit`](@ref) also reads the optimiser for the gap drop of the group, see [`pipeline_gap_sources`](@ref), and in a fold of a mixed schedule the last step is a precomputed result, whose written slot [`pipe_writes`](@ref) cannot infer.
 3. Return the optimiser when its step writes `:opt`, and `nothing` otherwise.

# Arguments

  - `ests`: The step estimators, with the optimisation step last, see [`assert_terminal_order`](@ref).

# Returns

  - `opt::Option{<:AbstractPortfolioOptimiser}`: The optimiser, or `nothing`.

# Related

  - [`assert_routable`](@ref)
  - [`assert_pipeline_data_benchmark`](@ref)
  - [`pipeline_frames`](@ref)
"""
function pipe_terminal_optimiser(ests)
    n = length(ests)
    opt = isa(ests[n], PipelineStep) ? ests[n].est : ests[n]
    if n < 2 || !isa(opt, AbstractPortfolioOptimiser)
        return nothing
    end
    return pipe_writes(ests[n]) === :opt ? opt : nothing
end
"""
    pipeline_frames(steps) -> ReturnsFrames

Return the frames of the group that the steps of a [`Pipeline`](@ref) join: the group of its last optimiser.

[`inject_context`](@ref) puts the value of each step into a slot of the last optimiser, so the step reads the returns for that optimiser. The steps whose values the optimiser receives join its group, and the readers that those values replace leave it. A network step writes a phylogeny matrix that no slot receives, so it stays out. A prior step decides `refit` for the optimiser when the optimiser receives its value, because that prior then replaces the prior of the optimiser. A step reads the `prior` slot, so the last prior step decides `refit` for the steps. With no prior step a step reads a Prior Result that the input gave, which reads as raw. [`group_frames`](@ref) of a `Pipeline` calls this function.

Internal machinery, not part of the user-facing API.

# Algorithm

 1. Drop a last allocation step with [`optimisation_steps`](@ref), which joins no group. Read the optimiser `opt` of the last step with [`pipe_terminal_optimiser`](@ref). Answer that the group holds no reader when there is none.
 2. For each earlier step, keep the targets of [`pipe_step_targets`](@ref) that `opt` accepts ([`pipe_accepts`](@ref)). The value of a step with no such target does not reach `opt`.
 3. Find `refit` for the steps and for `opt` with [`pipeline_refits`](@ref).
 4. Walk each step that `opt` receives with [`reader_frames`](@ref), at the path `"steps[i]"`.
 5. Walk `opt` without the slots that the steps replace with [`terminal_frames`](@ref), and join every part with [`merge_frames`](@ref).

# Arguments

  - `steps`: The step estimators, with the optimisation step last or before a last allocation step, see [`assert_terminal_order`](@ref).

# Returns

  - `fr::ReturnsFrames`: The frames of the group of the last optimiser, with the steps that it receives.

# Related

  - [`group_frames`](@ref)
  - [`warn_raw_readers`](@ref)
  - [`pipeline_refits`](@ref)
  - [`terminal_frames`](@ref)
  - [`pipe_step_targets`](@ref)
"""
function pipeline_frames(steps)::ReturnsFrames
    ests = optimisation_steps(steps)
    opt = pipe_terminal_optimiser(ests)
    if isnothing(opt)
        return ReturnsFrames()
    end
    n = length(ests)
    received = pipeline_received(ests, opt)
    step_refit, opt_refit = pipeline_refits(ests, received, opt)
    fs = ReturnsFrames[reader_frames(ests[i], string("steps[", i, "]"), step_refit)
                       for i in 1:(n - 1) if !isempty(received[i])]
    push!(fs, terminal_frames(ests[n], n, opt, received, opt_refit))
    return merge_frames(fs...)
end
"""
    pipeline_received(ests, opt) -> Vector{Vector{Symbol}}

Return, for each step of a [`Pipeline`](@ref) before the last, the routing targets of the step that the last optimiser `opt` accepts.

A step with no such target does not reach `opt`, so it stays out of the group of `opt`.

Internal machinery, not part of the user-facing API.

# Arguments

  - `ests`: The step estimators, with the optimisation step last, see [`assert_terminal_order`](@ref).
  - `opt`: The optimiser of the last step.

# Returns

  - `received::Vector{Vector{Symbol}}`: The targets that `opt` receives from each earlier step.

# Related

  - [`pipeline_frames`](@ref)
  - [`pipeline_gap_sources`](@ref)
  - [`pipe_step_targets`](@ref)
  - [`pipe_accepts`](@ref)
"""
function pipeline_received(ests, opt)::Vector{Vector{Symbol}}
    return [Symbol[t for t in pipe_step_targets(ests[i]) if pipe_accepts(opt, Val(t))]
            for i in 1:(length(ests) - 1)]
end
"""
    pipeline_gap_sources(ests) -> Vector{Option{ExcessSource}}

Return, for each step of a [`Pipeline`](@ref), the source under which the Pipeline drops a gap of a vector benchmark before the step runs.

The steps whose values the last optimiser receives join its group, see [`pipeline_frames`](@ref). A head drops a gap of a vector benchmark when any reader of its group states [`ExcessSource`](@ref), see [`group_source`](@ref), so every reader of the head pairs the same observations. The Pipeline applies the same rule: each step of the group, and the optimiser, reads the returns data with the gaps of the group dropped. A raw reader of the group loses the observations too. The rule decides which observations a step reads, and not its frame: each reader still reads the frame that its own `x_src` states. A step outside the group gets `nothing`, so it drops by the rule of its own reader alone.

Internal machinery, not part of the user-facing API.

# Algorithm

 1. Answer `nothing` for a last allocation step, which reads no returns data, and answer the other steps without it. Read the optimiser `opt` of the last step with [`pipe_terminal_optimiser`](@ref). When there is none, answer `nothing` for every step, except for a Pipeline of one optimiser step: that step is a head alone, so it gets [`group_source`](@ref) of its optimiser.
 2. Find the source of the group with [`group_source`](@ref) of [`pipeline_frames`](@ref), giving `gsrc`.
 3. Answer `gsrc` for each step that `opt` receives ([`pipeline_received`](@ref)) and for the last step, and `nothing` for every other step.

# Arguments

  - `ests`: The step estimators, with the optimisation step last or before a last allocation step, see [`assert_terminal_order`](@ref).

# Returns

  - `gsrcs::Vector{Option{ExcessSource}}`: One source for each step.

# Related

  - [`run_group_step`](@ref)
  - [`pipeline_frames`](@ref)
  - [`group_source`](@ref)
"""
function pipeline_gap_sources(ests)::Vector{Option{ExcessSource}}
    if is_allocation_step(ests[end])
        # The allocation step reads no returns data, so it drops no gap.
        return push!(pipeline_gap_sources(front_steps(ests)), nothing)
    end
    n = length(ests)
    gsrcs = Vector{Option{ExcessSource}}(nothing, n)
    opt = pipe_terminal_optimiser(ests)
    if isnothing(opt)
        # A Pipeline of one optimiser step routes no value, so the step is a head alone and
        # drops by the group of that head, as the head's own `partial_fit!` does.
        est = step_estimator(ests[n])
        if n == 1 && isa(est, AbstractPortfolioOptimiser)
            gsrcs[n] = group_source(est)
        end
        return gsrcs
    end
    gsrc = group_source(pipeline_frames(ests))
    received = pipeline_received(ests, opt)
    for i in 1:(n - 1)
        if !isempty(received[i])
            gsrcs[i] = gsrc
        end
    end
    gsrcs[n] = gsrc
    return gsrcs
end
"""
    run_group_step(step, ctx::PipelineContext, gsrc::Nothing) -> (fitted, ctx′)
    run_group_step(step, ctx::PipelineContext, gsrc::ExcessSource) -> (fitted, ctx′)

Run one step of a [`Pipeline`](@ref) with the gaps of the group of its optimiser dropped from the returns data that the step reads.

The step reads the `returns` slot with each observation at which a vector benchmark has a gap dropped, through [`shared_series_view`](@ref) under `gsrc`. The returns data is then put back in the slot, so the next step, and the context of the [`PipelineResult`](@ref), hold the returns data that the caller gave. A step of the group never writes the `returns` slot, because the optimiser receives no Data Slot. The reader of the step then drops a gap of the factor returns, and a gap of the benchmark under its own source, as it does in a head. Both drops are idempotent on a view with no gap left.

Internal machinery, not part of the user-facing API.

# Algorithm

The method that Julia selects is the algorithm.

 1. `gsrc` is `nothing`: run the step with [`run_step`](@ref).
 2. `gsrc` is [`ExcessSource`](@ref): view the `returns` slot with [`group_returns_view`](@ref), run the step on that context, and put the returns data back.

# Arguments

  - `step`: The step, after [`maybe_inject_step`](@ref).
  - `ctx`: The pipeline context.
  - `gsrc`: The source of the gap drop of the step, see [`pipeline_gap_sources`](@ref).

# Returns

  - `(fitted, ctx′)`: The fitted object and the updated context.

# Related

  - [`pipeline_gap_sources`](@ref)
  - [`run_step`](@ref)
  - [`shared_series_view`](@ref)
"""
function run_group_step(step, ctx::PipelineContext, ::Nothing)
    return run_step(step, ctx)
end
function run_group_step(step, ctx::PipelineContext, gsrc::ExcessSource)
    rd = ctx.returns
    step, rdv = group_returns_view(step, rd, gsrc)
    fitted, ctx = run_step(step, set_slot(ctx, :returns, rdv))
    return fitted, set_slot(ctx, :returns, rd)
end
"""
    group_returns_view(step, rd::ReturnsResult, gsrc::ExcessSource) -> Tuple{Any, ReturnsResult}
    group_returns_view(step, rd, gsrc::ExcessSource)

Return the step and the returns data that a step of the group of a [`Pipeline`](@ref) reads: `rd` with each gap of a vector benchmark dropped, and `step` with each fixed observation weight of the same observations dropped, see [`shared_series_fit`](@ref).

A slot that holds no [`ReturnsResult`](@ref), such as an empty slot before a step that reads prices, is returned unchanged with the step.

Internal machinery, not part of the user-facing API.

# Related

  - [`run_group_step`](@ref)
  - [`shared_series_fit`](@ref)
"""
function group_returns_view(step, rd::ReturnsResult, gsrc::ExcessSource)
    return shared_series_fit(step, rd, gsrc, false)
end
function group_returns_view(step, rd, ::ExcessSource)
    return step, rd
end
"""
    universe_step_view(step, nx0, ctx::PipelineContext, data::Prices_RR)

Views a step of a [`Pipeline`](@ref) at the assets of the `returns` slot, when the steps before it cut the input universe `nx0`.

A universe step, such as an [`AbstractAssetSelector`](@ref) or a [`MissingDataFilter`](@ref), selects its assets at each fit. As a result, the caller can state a value for each asset of a later step only over the input universe. Such values are a [`WeightBounds`](@ref) vector, the coskewness of a [`NegativeSkewness`](@ref) and a vector of fees. The walk views such a step at the assets that survive, with [`port_opt_view`](@ref), before the context is injected.

`fit(pipe)` with no data views its row owner the same way, through [`view_owner`](@ref). It views its other steps through this function. As a result, the batch walk and the online walk agree.

# Algorithm

 1. Find the index of the assets of the `returns` slot in `nx0` with [`universe_index`](@ref). No index means that no cut happened, or that the slot is empty, and the step runs unchanged.
 2. A data step runs unchanged, because it reads the data slot and holds no value for each asset of a later universe.
 3. Write the charges of the sale of the [`LeftOutAssets`](@ref) into the fees of the step with [`state_selection_exits`](@ref). The book can hold such an asset, and must then sell it.
 4. Read the returns of the slot over the input universe with a [`UniverseMatrix`](@ref), and view the step at the [`SurvivorIndex`](@ref) with [`pipeline_step_view`](@ref).

# Arguments

  - `step`: The step, before [`maybe_inject_step`](@ref).
  - `nx0`: The names of the input universe, from [`input_universe`](@ref), or `nothing`.
  - `ctx`: The pipeline context.
  - `data`: The input data over the assets `nx0` and the rows of the fit, see [`input_rows`](@ref).

# Returns

  - `step′`: The step viewed at the surviving assets, or `step` itself.

# Related

  - [`fit(pipe::Pipeline, data::Prices_RR)`](@ref)
  - [`fit(pipe::Pipeline)`](@ref)
  - [`view_owner`](@ref)
"""
function universe_step_view(step, nx0, ctx::PipelineContext, data::Prices_RR)
    idx = universe_index(nx0, ctx.returns)
    if isnothing(idx) || is_data_step(step)
        return step
    end
    i = SurvivorIndex(idx, LeftOutAssets(data, idx, ctx.returns.X))
    return pipeline_step_view(state_selection_exits(step, i.out), i,
                              UniverseMatrix(ctx.returns.X, idx, length(nx0)))
end
"""
    input_universe(rd::AbstractReturnsResult)
    input_universe(pr::AbstractPricesResult)

Returns the names of the assets of the input data of a [`Pipeline`](@ref).

For returns data, the names are the field `nx`. For price data, they are the column names of the price matrix.

# Related

  - [`universe_step_view`](@ref)
"""
input_universe(rd::AbstractReturnsResult) = rd.nx
function input_universe(pr::AbstractPricesResult)
    return string.(TimeSeries.colnames(pr.X))
end
"""
    input_universe_returns(rd::AbstractReturnsResult)
    input_universe_returns(pr::AbstractPricesResult)

Returns the asset returns of the input data of a [`Pipeline`](@ref), one column for each asset of [`input_universe`](@ref).

Returns data gives its field `X`. Price data gives the simple returns of its price matrix, from [`prices_to_returns`](@ref). A view of a step at a set of assets reads the width of its matrix and the columns of the set, as [`port_opt_view`](@ref) states. Price data holds no returns before its own [`PricesToReturns`](@ref) step, so a view of the whole Pipeline before the fit reads these returns. A missing price gives a `NaN` return, and a view reads only the columns of its own assets.

# Related

  - [`pipeline_path_fit_and_predict`](@ref)
  - [`pipeline_step_view`](@ref)
"""
input_universe_returns(rd::AbstractReturnsResult) = rd.X
function input_universe_returns(pr::AbstractPricesResult)
    return prices_to_returns(pr.X).X
end
"""
    universe_index(nx0::VecStr, rd::AbstractReturnsResult)
    universe_index(nx0::VecStr, ::Nothing)
    universe_index(::Nothing, rd::Option{<:AbstractReturnsResult})

Returns the index into `nx0` of each asset of `rd`, in the order of `rd`, or `nothing` when the walk views no step.

The walk views no step in each of these cases:

  - The slot holds no returns data.
  - Either side has no names.
  - `rd` holds the input universe in its own order.
  - `rd` holds a name outside `nx0`.

Input data with no names of assets, such as returns data of the factors alone, gives a `nothing` universe. A name outside the input universe comes from a callable step that writes returns data of its own. Such a step states its own universe.

# Related

  - [`universe_step_view`](@ref)
"""
function universe_index(nx0::VecStr, rd::AbstractReturnsResult)
    nx = rd.nx
    if isnothing(nx) || nx == nx0
        return nothing
    end
    idx = indexin(nx, nx0)
    return any(isnothing, idx) ? nothing : something.(idx)
end
universe_index(::VecStr, ::Nothing) = nothing
universe_index(::Nothing, ::Option{<:AbstractReturnsResult}) = nothing
"""
$(DocStringExtensions.TYPEDEF)

The returns of the surviving assets, read as a matrix over the `n` assets of the input universe.

Its columns `idx` are the columns of `X`, and its other columns read zero. A [`Pipeline`](@ref) reads it for a step after a universe step. The rows are the rows of `X`, so a cut of the observations, such as a [`TrainTestSplit`](@ref), holds too. The matrix exists for a cut of price data too, before any returns data spans the input universe.

A view reads the width of the matrix and its columns `idx`, and no other column. As a result, a view of columns that `idx` holds is a view of `X`, and the matrix copies nothing. A step with no value for each asset pays only the column map.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    UniverseMatrix(X::AbstractMatrix, idx::AbstractVector{<:Integer}, n::Integer)

## Validation

  - `X` has one column for each entry of `idx`, else a `DimensionMismatch`.
  - Each entry of `idx` is in `1:n`, else a `BoundsError`.

# Related

  - [`universe_step_view`](@ref)
  - [`port_opt_view`](@ref)
"""
struct UniverseMatrix{T, M <: AbstractMatrix{T}, I <: AbstractVector{<:Integer}} <:
       AbstractMatrix{T}
    """
    The returns of the surviving assets, observations × assets.
    """
    X::M
    """
    The position in the input universe of each column of `X`.
    """
    idx::I
    """
    The column of `X` of each asset of the input universe, or `0` for an asset that did not survive.
    """
    col::Vector{Int}
    function UniverseMatrix(X::AbstractMatrix, idx::AbstractVector{<:Integer}, n::Integer)
        @argcheck(size(X, 2) == length(idx),
                  DimensionMismatch("the returns have $(size(X, 2)) columns, but $(length(idx)) positions in the input universe"))
        col = zeros(Int, n)
        col[idx] = eachindex(idx)
        return new{eltype(X), typeof(X), typeof(idx)}(X, idx, col)
    end
end
function Base.size(Xu::UniverseMatrix)
    return (size(Xu.X, 1), length(Xu.col))
end
Base.@propagate_inbounds function Base.getindex(Xu::UniverseMatrix, t::Integer, i::Integer)
    @boundscheck checkbounds(Xu, t, i)
    j = Xu.col[i]
    return iszero(j) ? zero(eltype(Xu)) : Xu.X[t, j]
end
function Base.view(Xu::UniverseMatrix, t, i::AbstractVector{<:Integer})
    j = Xu.col[i]
    return all(!iszero, j) ? view(Xu.X, t, j) : view(Matrix(Xu), t, i)
end
"""
    pipeline_step_view(step, idx, X)
    pipeline_step_view(ps::PipelineStep, idx, X)
    pipeline_step_view(step::Function, idx, X)
    pipeline_step_view(p::AbstractPipelineEstimator, idx, X)
    pipeline_step_view(o::Online, idx, X)

Views one step of a [`Pipeline`](@ref) at the assets `idx` of the input universe, with the matrix `X` over that universe.

An estimator is viewed with [`view_child`](@ref). As a result, a precomputed optimisation result in the step runs on the universe of its own solve. The fold of a mixed [`TimeDependent`](@ref) schedule puts such a result in the step. A [`PipelineStep`](@ref) and an [`Online`](@ref) wrapper view the estimator that they wrap. A callable reads the context itself, so it runs unchanged.

A Pipeline views each of its steps that writes no data slot, because the caller states its values over the input universe. A data step runs unchanged, as [`universe_step_view`](@ref) runs it. A nested Pipeline holds no data step, because [`assert_nested_data_slots`](@ref) refuses one. A path of [`MultipleRandomised`](@ref) views its whole Pipeline at the assets of the path, through [`pipeline_path_fit_and_predict`](@ref).

# Related

  - [`universe_step_view`](@ref)
  - [`pipeline_path_fit_and_predict`](@ref)
  - [`port_opt_view`](@ref)
"""
function pipeline_step_view(step, idx, X)
    return view_child(step, idx, X)
end
function pipeline_step_view(ps::PipelineStep, idx, X)
    return rebuild_struct(ps, (; est = pipeline_step_view(ps.est, idx, X)))
end
function pipeline_step_view(step::Function, ::Any, ::Any)
    return step
end
function pipeline_step_view(p::AbstractPipelineEstimator, idx, X)
    view_step(s) = is_data_step(s) ? s : pipeline_step_view(s, idx, X)
    return rebuild_struct(p, (; steps = map_steps(view_step, p.steps)))
end
function pipeline_step_view(o::Online, idx, X)
    return rebuild_struct(o, (; est = pipeline_step_view(o.est, idx, X)))
end
"""
    pipeline_refits(ests, received, opt) -> Tuple{Bool, Bool}

Return `refit` for the steps of a [`Pipeline`](@ref) and `refit` for its last optimiser, see [`refits_regression`](@ref).

A step reads the `prior` slot, so the last prior step decides `refit` for the steps. With no prior step a step reads a Prior Result that the input gave, which reads as raw. A prior step decides `refit` for the optimiser when the optimiser receives its value, because that prior then replaces the prior of the optimiser.

Internal machinery, not part of the user-facing API.

# Algorithm

 1. Find the last prior step with [`step_prior`](@ref). `refit` for the steps is `refits_regression` of its prior, or `false` when there is none.
 2. Find the last step whose targets in `received` hold `:pe`. `refit` for `opt` is `refits_regression` of its prior, or of the prior of `opt` ([`pipe_prior_estimator`](@ref)) when there is none.

# Arguments

  - `ests`: The step estimators, with the optimisation step last.
  - `received`: The routing targets that `opt` receives from each earlier step.
  - `opt`: The optimiser of the last step.

# Returns

  - `(step_refit, opt_refit)::Tuple{Bool, Bool}`: `refit` for the steps and for `opt`.

# Related

  - [`pipeline_frames`](@ref)
  - [`refits_regression`](@ref)
"""
function pipeline_refits(ests, received, opt)::Tuple{Bool, Bool}
    n = length(ests)
    kp = findlast(i -> !isnothing(step_prior(ests[i])), 1:(n - 1))
    kpe = findlast(i -> :pe in received[i], 1:(n - 1))
    step_refit = !isnothing(kp) && refits_regression(step_prior(ests[kp]))
    opt_refit = refits_regression(if isnothing(kpe)
                                      pipe_prior_estimator(opt)
                                  else
                                      step_prior(ests[kpe])
                                  end)
    return step_refit, opt_refit
end
"""
    terminal_frames(step, n::Integer, opt, received, refit::Bool) -> ReturnsFrames

Return the frames of the last optimiser of a [`Pipeline`](@ref), without the slots that the earlier steps replace, at the path of the last step.

Internal machinery, not part of the user-facing API.

# Algorithm

 1. Find the paths of the slots that the earlier steps replace with [`pipe_target_paths`](@ref).
 2. When there are none, take [`group_frames`](@ref) of `opt`. Otherwise walk `opt` without those slots with [`cut_frames`](@ref).
 3. Put the path of the last step, `"steps[n]"` or `"steps[n].est"` for a [`PipelineStep`](@ref), before each raw path.

# Arguments

  - `step`: The last step, `opt` or its wrapper.
  - `n`: The position of the last step.
  - `opt`: The optimiser of the last step.
  - `received`: The routing targets that `opt` receives from each earlier step.
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of `opt`, with paths from the pipeline.

# Related

  - [`pipeline_frames`](@ref)
  - [`cut_frames`](@ref)
"""
function terminal_frames(step, n::Integer, opt, received, refit::Bool)::ReturnsFrames
    cut = String[p for r in received for t in r for p in pipe_target_paths(opt, Val(t))]
    fo = isempty(cut) ? group_frames(opt) : cut_frames(opt, "", refit, cut)
    head = string("steps[", n, "]", isa(step, PipelineStep) ? ".est" : "")
    return ReturnsFrames(fo.excess, String[join_path(head, p) for p in fo.raw])
end
"""
    pipe_data_benchmark_path(x) -> Option{<:String}
    pipe_data_benchmark_path(x::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio, Blend}) -> Option{<:String}
    pipe_data_benchmark_path(wf::JuMPWeightFinaliser) -> Option{<:String}
    pipe_data_benchmark_path(td::TimeDependent) -> Option{<:String}

Return the path of the first [`DataBenchmarkTracking`](@ref) in a measure that reads the prior of the optimiser `x`, or `nothing`.

Every tracking form compares `pr.X * w` with its benchmark series, so the prior that the measure reads decides its frame. The measures that read the prior of a head are the tracking errors `tr` of its configuration and the risk measures `r`, `ri` and `ro` of the head. The block of its weight finaliser `wf` reads it too. The walk follows the path of the `:pe` routing target through [`pipe_config_field`](@ref), so it reads the fields that hold the prior and the fields beside them. It does not enter an inner optimiser or a fallback, because each one checks its own prior.

Internal machinery, not part of the user-facing API.

# Algorithm

 1. Read the fields `tr`, `r`, `ri`, `ro` and `wf` of `x`, in order. Return the first path that [`data_benchmark_path`](@ref) finds below one of them, after the name of the field. A [`JuMPWeightFinaliser`](@ref) in `wf` reads the prior of the head when it states no prior of its own.
 2. Otherwise return the answer for the [`ConstraintBlock`](@ref) of `x`, after the name of its field, see [`pipe_block_field`](@ref). The block holds the tracking errors `tr` of a [`JuMPOptimiser`](@ref).
 3. An `x` with no block returns the answer for its configuration, after the name of its field. An `x` with neither answers for `nothing`, which is `nothing`.
 4. A head that holds no prior, such as [`EqualWeighted`](@ref), receives the prior in the `pe` of its `JuMPWeightFinaliser`, see [`pipe_route`](@ref). The prior of the step replaces the prior that the finaliser states. Return the path in the block of the finaliser, after `"wf.cbe"`, whatever prior the finaliser states. A [`TimeDependent`](@ref) schedule of finalisers returns the first path in an entry `i`, after `"wf.val[i]"`, or else in its `default`, after `"wf.default"`.

# Arguments

  - `x`: The optimiser or the optimiser configuration.
  - `wf`: The weight finaliser of a head that holds no prior.
  - `td`: A schedule of the weight finalisers of such a head.

# Returns

  - `path::Option{<:String}`: The path of the data benchmark from `x`, or `nothing`.

# Related

  - [`assert_pipeline_data_benchmark`](@ref)
  - [`data_benchmark_path`](@ref)
"""
function pipe_data_benchmark_path(x)::Option{<:String}
    for f in filter(f -> hasfield(typeof(x), f), (:tr, :r, :ri, :ro, :wf))
        p = data_benchmark_path(getfield(x, f))
        if !isnothing(p)
            return tree_path(f, p)
        end
    end
    c = something(pipe_block_field(x), Some(pipe_config_field(x)))
    p = pipe_data_benchmark_path(isnothing(c) ? nothing : getfield(x, c))
    return isnothing(p) ? nothing : tree_path(something(c), p)
end
pipe_data_benchmark_path(::Nothing) = nothing
"""
    assert_pipeline_data_benchmark(steps) -> Nothing

Refuse at construction a [`Pipeline`](@ref) whose prior step states `x_src = ExcessSource()` when the optimiser that receives the prior tracks a [`DataBenchmarkTracking`](@ref).

The optimiser receives the Prior Result of the step in its field `pe`. In the Excess Frame `pr.X` holds `X - B`, so a data benchmark gives the series `(X - B) * w - B`, and the benchmark is subtracted two times. The constructor of the optimiser refuses this pair for its own prior. It cannot see the source of the step, because the step value replaces its prior only when the pipeline runs. So the `Pipeline` constructor refuses it. The configuration alone decides the refusal. A prior step that holds a precomputed Prior Result, or a callable, states no source, so it reads as raw and passes.

Internal machinery, not part of the user-facing API.

# Algorithm

 1. Drop a last allocation step with [`optimisation_steps`](@ref). Read the optimiser `opt` of the last step with [`pipe_terminal_optimiser`](@ref). Stop when there is none, or when it has no field for the `:pe` routing target.
 2. Find the last prior step, whose Prior Result the `prior` slot holds when `opt` runs, with [`step_prior`](@ref). Stop when there is none, or when its source is not `ExcessSource()`.
 3. Find a data benchmark in a measure of `opt` that reads its prior with [`pipe_data_benchmark_path`](@ref).

# Arguments

  - `steps`: The step estimators, with the optimisation step last or before a last allocation step, see [`assert_terminal_order`](@ref).

# Validation

  - The last prior step does not state `x_src = ExcessSource()`, or the optimiser holds no [`DataBenchmarkTracking`](@ref) in a measure that reads its prior. An `ArgumentError` that names the step, the field and the two remedies is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`DataBenchmarkTracking`](@ref)
  - [`ExcessSource`](@ref)
  - [`pipe_data_benchmark_path`](@ref)
  - [`assert_data_benchmark_prior`](@ref)
"""
function assert_pipeline_data_benchmark(steps)::Nothing
    ests = optimisation_steps(steps)
    opt = pipe_terminal_optimiser(ests)
    if isnothing(opt) || !pipe_accepts(opt, Val(:pe))
        return nothing
    end
    n = length(ests)
    k = findlast(i -> !isnothing(step_prior(ests[i])), 1:(n - 1))
    if isnothing(k) || !reads_excess_frame(returns_source(step_prior(ests[k])))
        return nothing
    end
    path = pipe_data_benchmark_path(opt)
    @argcheck(isnothing(path),
              ArgumentError("step $k of $n fits a prior that states `x_src = ExcessSource()`, and the `$(something(path, ""))` of the terminal `$(nameof(typeof(opt)))`, which reads that prior, tracks the benchmark `B` of the returns data with `DataBenchmarkTracking`. Every tracking form compares `pr.X * w` with its benchmark series, so the series would be `(X - B) * w - B`, and the benchmark would be subtracted two times. State `x_src = DataSource()` or `nothing` on the prior of the step to track `X * w - B`, or replace the data benchmark with a plain risk measure on the excess prior. The two models differ: for a vector `B` the plain measure reads `X * w - B * sum(w)`, which equals `X * w - B` only when `sum(w) == 1`."))
    return nothing
end
