"""
$(DocStringExtensions.TYPEDEF)

Moves the weights into their bounds, and into the feasible set of a [`ConstraintBlock`](@ref), with the solution of a JuMP programme.

The programme keeps the sum of the input weights, holds every weight between its bounds, and holds every constraint of the block in `cbe`. The field `alg` selects the objective, the distance from the input that the programme minimises. So a clustering or naive optimiser, which has no solver of its own, takes every constraint kind of a JuMP optimiser.

Each slot of the block is a keyword and a property of the finaliser, as in [`JuMPOptimiser`](@ref), so `wf.card` reads `wf.cbe.card`. The optimiser that holds the finaliser is the one source of the weight bounds `wb` and of the `sets`, and the block holds neither. The split of the optimiser, the finaliser and the result then read one set of bounds.

A finaliser with no slots solves no programme for weights that break no bound, and returns them. With a slot it solves the programme for every input, because it does not test the constraints on the input.

# The block

The finaliser is the owner of its block. The head gives it its prior result, its returns data, its sets, its fees and its `strict` flag, and the block resolves in the two stages of a JuMP optimiser, [`resolve_constraint_block_names`](@ref) and [`resolve_constraint_block`](@ref). These rules hold for the slots:

  - The net budget is the sum of the input weights. A long-short book takes `sbgt`, `gbgt` and `xbgt`.
  - A slot that reads a prior reads the prior `pe` of the finaliser, or the prior of the head when `pe` is `nothing`, see [`finaliser_prior`](@ref). These slots are `tr`, a Calibration Rule, and an exposure row in `lcse` over a space that reads the prior, see [`block_reads_prior`](@ref). A centrality estimator in `cte` or a phylogeny estimator in `ple` that states `x_src = PriorSource()` is one too. Any other centrality or phylogeny estimator reads the returns data of the head, and no prior, so every head takes it, see [`rows_graph_constraints`](@ref). A [`FactorSpace`](@ref) reads the prior when it states no `re`, or a regression estimator under the source `nothing` or [`PriorSource`](@ref). A head that fits no prior, such as [`EqualWeighted`](@ref), [`RandomWeighted`](@ref), [`BestConstantRebalancedPortfolio`](@ref) and [`Blend`](@ref), refuses such a slot when `pe` is `nothing`, see [`assert_prior_free_finaliser`](@ref). Every head takes an exposure row over a [`DependencySpace`](@ref), which reads the Exogenous Graph of the returns data of the head. It also takes a row over a [`FactorSpace`](@ref) that states its loadings, or that fits them under [`DataSource`](@ref) or [`ExcessSource`](@ref).
  - A turnover ceiling in `tn` takes the reference that the caller gives, and a fold loop replaces it with the weights of the previous fold, as in [`JuMPOptimiser`](@ref).
  - A tracking error in `tr` reads the fees of the head. No other slot reads them.
  - The penalties `l1`, `l2`, `lp` and `linf` and the custom objective terms `cobj` add to the objective. A penalty weighs against the distance of `alg`. A norm keeps the answer at a feasible input while the dual norm of the gradient of the penalty is at most one. So a penalty has no effect there. Use a penalty with [`SquaredL2Norm`](@ref), with [`EuclideanProjection`](@ref) or with another geometry.
  - No slot holds a [`TimeDependent`](@ref) schedule. The optimiser schedules the whole finaliser, `wf = TimeDependent([...])`.
  - The constraints that a risk measure states, such as a risk ceiling or a return floor, are not slots of the block.

The prior `pe` takes what the `pe` of a head takes. The fold loop treats it as it treats the `pe` of the head that holds the finaliser.

  - A prior estimator fits on the returns data of the head when a slot of the block reads a prior, see [`fit_finaliser_prior`](@ref). A Prior Result is used as it is.
  - A [`TimeDependent`](@ref) schedule gives each fold its own prior. Every head walks the schedules of its finaliser, as it walks its own. Outside every fold loop the schedule takes its `default`, see [`reset_time_dependent_estimator`](@ref). With no `default` it takes `nothing`, the default of `pe`, as a schedule in the `pe` of a head takes the default of that field. The block then reads the prior of a head that fits one, such as [`InverseVolatility`](@ref). A head that fits none refuses the slot that reads a prior, see [`assert_prior_free_finaliser`](@ref).
  - An [`Online`](@ref) declares a sample buffer. The online arm of the fold loop seeds it and folds the rows of each step into it, see [`step_finaliser`](@ref). A batch fit refuses it, see [`assert_batch_entry`](@ref).
  - In a [`Pipeline`](@ref), the prior of a step goes into `pe` of the finaliser of a head that fits no prior. It replaces the prior that `pe` states, see [`pipe_route`](@ref). A head that fits a prior takes it in its own `pe`, and the finaliser keeps the prior that it states.

# The objective

  - A [`JuMPWeightFinaliserFormulation`](@ref), such as [`ErrorWeightFinaliser`](@ref), minimises a norm of the deviation from the input. A [`RelativeWeightDeviation`](@ref), the default, divides by the input weights, so an input weight at or near zero gives a coefficient of up to `1 / eps`, and some solvers refuse it. Give a sparse book an [`AbsoluteWeightDeviation`](@ref) or a geometry. An asset of zero risk makes the other weights of [`InverseVolatility`](@ref) and of [`HierarchicalEqualRiskContribution`](@ref) exactly zero. Bounds alone then have an exact answer. With a slot, or when the bounds do not cut the asset of zero risk, each of these weights gets a very small target by its inverse risk, see [`divides_by_target`](@ref).
  - An [`AbstractProjectionGeometry`](@ref) minimises the divergence of [`set_projection_objective!`](@ref). [`EntropicProjection`](@ref) keeps the ratios of the free weights of a long-only book, and it refuses a negative input weight and a negative lower bound. [`GramProjection`](@ref) with `A` the covariance matrix gives the book that is nearest to the input in tracking variance. It needs its `A`, and it solves on its own `slv` and not on the solver of the finaliser.

# A failed solve

The finaliser logs a warning and returns the weights of a default [`IterativeWeightFinaliser`](@ref). With no slots, that repair meets every constraint that the finaliser holds, so [`finalise_weight_bounds`](@ref) tests it against the bounds. With a slot, the repair can break the slot, so the return code is an [`OptimisationFailure`](@ref) with the solver trials, and the fallback chain of the head runs.

!!! note

    A mixed-integer slot makes each finalisation a mixed-integer programme, which needs a mixed-integer solver in `slv`. These slots are `card`, `scard`, `gcarde`, `sgcarde`, `smtx` and `sgmtx`, `lt`, `st` and the sub-group thresholds, `conc`, an integer phylogeny in `ple`, and `xbgt`. A fixed fee of the head does the same beside a tracking error. A clustering or naive head has no solve of its own, so the finaliser can be the whole cost of a fit. A cross-validation loop solves the programme once for each fold, and a meta head once for each inner optimisation that holds the finaliser.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    JuMPWeightFinaliser(;
        slv::Slv_VecSlv,
        cbe::Option{<:ConstraintBlock} = nothing,
        sc::Number = 1.0,
        so::Number = 1.0,
        alg::WfF_ProjG = ErrorWeightFinaliser(),
        pe::Option{<:Onl{<:TD{<:PrE_Pr}}} = nothing,
        slots...
    ) -> JuMPWeightFinaliser

Keywords correspond to the struct's fields and to the slots of [`ConstraintBlock`](@ref), except `wb` and `sets`. `slots...` takes each keyword of the block with its type and its default, and the constructor builds the block in `cbe` from them. When the caller gives `cbe`, a flat keyword replaces that slot of the given block, see [`constraint_block`](@ref). The default bounds of a [`ConstraintBlock`](@ref) are not `nothing`, so a block that the caller builds states `wb = nothing`. A name that is neither a field nor a slot raises a `MethodError`.

## Validation

The constructor of [`ConstraintBlock`](@ref) checks each slot on its own.

  - If `slv` is a `VecSlv`: `!isempty(slv)`.
  - `sc` and `so` are finite and `> 0`.
  - `cbe.wb` and `cbe.sets` are `nothing`. An `ArgumentError` is thrown otherwise: state them on the optimiser.
  - No slot of `cbe` holds a [`TimeDependent`](@ref). An `ArgumentError` is thrown otherwise. A schedule in `pe` is valid, and each of its entries meets the rule on `pe` below.
  - A [`GramProjection`](@ref) in `alg` holds its matrix `A`. An `ArgumentError` is thrown otherwise.
  - If `pe` is not `nothing` and `tr` holds a [`DataBenchmarkTracking`](@ref): `pe` does not state `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `cbe`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `cbe`: Recursively viewed through [`port_opt_view`](@ref).
  - `alg`: Recursively viewed through [`port_opt_view`](@ref).
  - `pe`: Recursively viewed through [`port_opt_view`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `cbe`: Recursively indexed through [`obs_weights_view`](@ref).
  - `pe`: Recursively indexed through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> wf = JuMPWeightFinaliser(; slv = Solver(; solver = nothing), card = 10);

julia> wf.card
10

julia> wf.alg
ErrorWeightFinaliser
  alg ┼ L1Norm
      │   ddof ┴ Int64: 0
  dev ┴ RelativeWeightDeviation()
```

# Related

  - [`WeightFinaliser`](@ref)
  - [`IterativeWeightFinaliser`](@ref)
  - [`ConstraintBlock`](@ref)
  - [`JuMPWeightFinaliserFormulation`](@ref)
  - [`AbstractProjectionGeometry`](@ref)
  - [`finalise_weight_bounds`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct JuMPWeightFinaliser <: WeightFinaliser
    """
    $(field_dict[:slv])
    """
    slv
    """
    $(field_dict[:cbe]) In a weight finaliser its `wb` and its `sets` are `nothing`, because the optimiser states both.
    """
    @fprop @vprop @oprop cbe
    """
    $(field_dict[:sc])
    """
    sc
    """
    $(field_dict[:so])
    """
    so
    """
    $(field_dict[:wfalg])
    """
    @vprop alg
    """
    $(field_dict[:pe_wf])
    """
    @vprop @oprop pe
    function JuMPWeightFinaliser(slv::Slv_VecSlv, cbe::ConstraintBlock, sc::Number,
                                 so::Number, alg::WfF_ProjG,
                                 pe::Option{<:Onl{<:TD{<:PrE_Pr}}})
        if isa(slv, VecSlv)
            @argcheck(!isempty(slv), IsEmptyError("slv cannot be empty"))
        end
        # A scale that is not positive and finite flips, removes or breaks the rows and
        # the objective.
        assert_nonempty_gt0_finite_val(sc, :sc)
        assert_nonempty_gt0_finite_val(so, :so)
        @argcheck(isnothing(cbe.wb),
                  ArgumentError("the block of a `JuMPWeightFinaliser` holds no weight bounds: the `wb` of the optimiser is the one source of the bounds. State `wb` on the optimiser that holds the finaliser, and leave it `nothing` in the block."))
        @argcheck(isnothing(cbe.sets),
                  ArgumentError("the block of a `JuMPWeightFinaliser` holds no sets: the `sets` of the optimiser are the one source of the names. State `sets` on the optimiser that holds the finaliser."))
        tdfs = typed_time_dependent_fields(cbe)
        @argcheck(isempty(tdfs),
                  ArgumentError("the slot `$(first(tdfs))` of a `JuMPWeightFinaliser` holds a `TimeDependent` schedule, and no fold loop resolves a schedule inside a weight finaliser. Schedule the finaliser, `wf = TimeDependent([...])`, and give each entry a static slot."))
        @argcheck(!isa(alg, GramProjection{<:Any, Nothing}),
                  ArgumentError("a `GramProjection` in a `JuMPWeightFinaliser` has no rule that binds its matrix: state it, `GramProjection(; slv = slv, A = A)`."))
        if !isnothing(pe)
            assert_data_benchmark_prior(cbe.tr, pe, :tr, :JuMPWeightFinaliser)
        end
        assert_time_dependent_substitution(JuMPWeightFinaliser,
                                           (; slv, cbe, sc, so, alg, pe), (;))
        return new{typeof(slv), typeof(cbe), typeof(sc), typeof(so), typeof(alg),
                   typeof(pe)}(slv, cbe, sc, so, alg, pe)
    end
end
function JuMPWeightFinaliser(; slv::Slv_VecSlv, cbe::Option{<:ConstraintBlock} = nothing,
                             sc::Number = 1.0, so::Number = 1.0,
                             alg::WfF_ProjG = ErrorWeightFinaliser(),
                             pe::Option{<:Onl{<:TD{<:PrE_Pr}}} = nothing,
                             slots...)::JuMPWeightFinaliser
    # The default bounds of a block are not `nothing`, and a finaliser holds none.
    cbe = if isnothing(cbe)
        constraint_block(cbe; wb = nothing, slots...)
    else
        constraint_block(cbe; slots...)
    end
    return JuMPWeightFinaliser(slv, cbe, sc, so, alg, pe)
end
# Each slot of the block is a property of the finaliser, as it is of every owner (ADR 0237).
@forward_properties JuMPWeightFinaliser begin
    forward(cbe, wb, sbgt, gbgt, lt, st, lcse, cte, gcarde, sgcarde, smtx, sgmtx, slt, sst,
            sglt, sgst, conc, tn, sets, tr, ple, ccnt, cobj, ss, card, scard, l2c, lpc,
            linfc, l1, l2, lp, linf, xbgt; settable)
end
function needs_previous_weights(wf::JuMPWeightFinaliser)::Bool
    # A schedule in `pe` can read the weights of the previous fold, as in the `pe` of a head.
    return needs_previous_weights(wf.cbe) || needs_previous_weights(wf.pe)
end
"""
    is_time_dependent(wf::JuMPWeightFinaliser)
    update_time_dependent_estimator(wf::JuMPWeightFinaliser, ctx::TimeDependentContext,
                                    all_binds::Bool = true)
    reset_time_dependent_estimator(wf::JuMPWeightFinaliser)
    assert_finaliser_fold_count(wf::JuMPWeightFinaliser, n::Integer, all_binds::Bool = true)
    reset_schedule_slot(wf::JuMPWeightFinaliser, defaults::NamedTuple, field::Symbol, opt)
    schedule_slot_resolves(wf::JuMPWeightFinaliser, entitled::Bool)
    resolve_schedule_slot(wf::JuMPWeightFinaliser, ctx::TimeDependentContext, all_binds::Bool)
    assert_schedule_slot_fold_count(wf::JuMPWeightFinaliser, n::Integer, field::Symbol, all_binds::Bool)

Walk the [`TimeDependent`](@ref) schedule in the prior `pe` of a [`JuMPWeightFinaliser`](@ref), the one field of the finaliser that admits a schedule.

The head that holds the finaliser calls these methods, as it calls them on its fallback. The schedule then resolves at each fold as the `pe` of a head does. [`programme_finalised_weights`](@ref) resets a schedule that reaches it outside every fold loop. Its value there is its `default`, or `nothing`, the default of `pe`.

The head owns the schedule of its finaliser, as it owns its fallback and as an optimiser owns an inner optimiser. The generic walk of the fields of the head skips the finaliser through the last four methods, as it skips an inner optimiser. Without them the generic walk reaches the schedule too, through [`resolve_schedule_slot`](@ref), and the schedule has two walks. The generic walk still resolves a schedule of whole finalisers in the field `wf`. It leaves the schedule in the `pe` of the entry for the head.

The reset of the head leaves the finaliser as it is, see [`reset_schedule_slot`](@ref). A schedule with no `default` gives `nothing`, and a head that fits no prior refuses a finaliser whose block then reads no prior. [`programme_finalised_weights`](@ref) refuses that schedule by its name and its fix before it resets it.

# Algorithm

The method that Julia selects is the algorithm.

 1. `is_time_dependent`: answer `true` when the fields of [`time_dependent_fields`](@ref) are not empty.
 2. `update_time_dependent_estimator`: put the value of the fold into the field, with [`update_time_dependent_fields`](@ref).
 3. `reset_time_dependent_estimator`: put the value outside every fold loop into the field, with [`reset_time_dependent_fields`](@ref).
 4. `assert_finaliser_fold_count`: check the fold count of the schedule, with [`assert_time_dependent_fields_fold_count`](@ref).
 5. `reset_schedule_slot`: return `wf` unchanged.
 6. `schedule_slot_resolves`: answer `false`, so the generic walk of the head leaves the field `wf` to the head.
 7. `resolve_schedule_slot`: return `wf` unchanged, as the method of an optimiser does. The generic walk calls it only on a value that step 6 accepts, so no walk calls it on a finaliser.
 8. `assert_schedule_slot_fold_count`: check nothing. The generic walk calls it on each entry of a schedule of whole finalisers. The head checks the schedule in the entry with `assert_finaliser_fold_count`.

# Arguments

  - `wf`: The weight finaliser.
  - `ctx`: The context of the fold.
  - `n`: The number of folds.
  - `all_binds`: When `false`, a schedule with `bind === :nearest` stays in place for the nearest fold loop.
  - `defaults`, `field`, `opt`: The static defaults, the field and the head of the reset, which the method does not read.
  - `entitled`: The answer of [`entitled`](@ref) for the field, which the method does not read.

# Validation

  - A vector schedule has `n` entries. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `flag::Bool`, `wf::JuMPWeightFinaliser` or `nothing`.

# Related

  - [`finaliser_prior`](@ref)
  - [`update_time_dependent_estimator`](@ref)
  - [`reset_schedule_slot`](@ref)
  - [`schedule_slot_resolves`](@ref)
  - [`assert_schedule_slot_fold_count`](@ref)
  - [`TimeDependent`](@ref)
"""
function is_time_dependent(wf::JuMPWeightFinaliser)
    return !isempty(time_dependent_fields(wf))
end
function update_time_dependent_estimator(wf::JuMPWeightFinaliser, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    return update_time_dependent_fields(wf, ctx, all_binds)
end
function reset_time_dependent_estimator(wf::JuMPWeightFinaliser)
    return reset_time_dependent_fields(wf)
end
function reset_schedule_slot(wf::JuMPWeightFinaliser, ::NamedTuple, ::Symbol, ::Any)
    return wf
end
function schedule_slot_resolves(::JuMPWeightFinaliser, ::Bool)::Bool
    return false
end
function resolve_schedule_slot(wf::JuMPWeightFinaliser, ::TimeDependentContext, ::Bool)
    return wf
end
function assert_schedule_slot_fold_count(::JuMPWeightFinaliser, ::Integer, ::Symbol,
                                         ::Bool)::Nothing
    return nothing
end
function assert_finaliser_fold_count(wf::JuMPWeightFinaliser, n::Integer,
                                     all_binds::Bool = true)::Nothing
    assert_time_dependent_fields_fold_count(wf, n, all_binds)
    return nothing
end
function name_keyed(wf::JuMPWeightFinaliser)
    return name_keyed(wf.cbe)
end
"""
    reader_frames(wf::JuMPWeightFinaliser, path::AbstractString, refit::Bool) -> ReturnsFrames

Walk the readers in the block of a [`JuMPWeightFinaliser`](@ref), for the frame walk of the head that holds it.

The finaliser fits its own prior `pe` only when it states one and a slot of its block reads a prior, see [`finaliser_prior`](@ref). The walk then counts `pe` as a reader, and the regression readers of the block read the refit rule of `pe`, as in a [`ProgrammeAllocationSet`](@ref). Otherwise the walk leaves `pe` out, and the block reads the refit rule of the head.

# Algorithm

 1. When `wf.pe` is `nothing`, or no slot of the block reads a prior, walk every field but `pe` with [`field_frames`](@ref), under `refit`.
 2. Otherwise walk every field under the refit rule of `wf.pe`, [`refits_regression`](@ref).

# Arguments

  - `wf`: The weight finaliser.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit]) The finaliser reads the rule of its own prior when it fits one.

# Returns

  - `fr::ReturnsFrames`: The frames of the slots of the block, and of `pe` when the finaliser fits it.

# Related

  - [`field_frames`](@ref)
  - [`reader_frames`](@ref)
"""
function reader_frames(wf::JuMPWeightFinaliser, path::AbstractString, refit::Bool)
    # The finaliser fits its own prior only for a block that reads one, as a programme set
    # does, and a regression reader of the block then reads the loadings of that prior.
    return if isnothing(wf.pe)
        # A field that holds `nothing` adds no frame and no path, see `slot_frames`.
        field_frames(wf, path, refit)
    elseif !block_reads_prior(wf.cbe)
        field_frames(wf, path, refit, filter(!=(:pe), fieldnames(typeof(wf))))
    else
        field_frames(wf, path, refits_regression(wf.pe))
    end
end
function finaliser_readers(wf::JuMPWeightFinaliser)::Tuple
    return wf.ple, wf.cte
end
function investable_finaliser(wf::JuMPWeightFinaliser, sets, strict::Bool, imsk, X::MatNum)
    cbe = resolve_constraint_block_names(rebuild_struct(wf.cbe, (; sets = sets)), strict,
                                         eltype(X))
    wf = rebuild_struct(wf, (; cbe = rebuild_struct(cbe, (; sets = nothing))))
    return isnothing(imsk) ? wf : port_opt_view(wf, findall(imsk), X)
end
function fit_finaliser_readers(wf::JuMPWeightFinaliser, pr::Option{<:AbstractPriorResult},
                               rd::Option{<:ReturnsResult}, strict::Bool)
    if !any(fitted_on_rows, finaliser_readers(wf))
        return wf
    end
    # A head that fits no prior gives none. A schedule in `pe` with no `default` is then
    # refused by its name, as the programme refuses it.
    if isnothing(pr)
        assert_prior_free_finaliser(wf.pe, wf.cbe)
    end
    # A reader under `PriorSource()` reads the prior that the block reads, which is the prior
    # `pe` of the finaliser when it states one. That prior takes the place of `pe`, so the
    # programme of the finaliser does not fit it again. With no prior, the readers read the
    # returns data, as the block of a head that fits no prior resolves them.
    wf = reset_time_dependent_estimator(wf)
    prb = finaliser_prior(wf, pr, rd)
    src = something(prb, rd)
    cte = centrality_constraints(wf.cte, src; implied_volatility_kwargs(rd)..., rd = rd,
                                 strict = strict)
    ple = phylogeny_constraints(wf.ple, src; implied_volatility_kwargs(rd)..., rd = rd)
    cbe = rebuild_struct(wf.cbe, (; cte = cte, ple = ple))
    return rebuild_struct(wf, if isnothing(wf.pe)
                              (; cbe = cbe)
                          else
                              (; cbe = cbe, pe = something(prb, wf.pe))
                          end)
end
function assert_prior_free_finaliser(wf::JuMPWeightFinaliser, head::Symbol)::Nothing
    # A finaliser with a prior, a Prior Result or a schedule of them fits the prior that its
    # block reads. The programme checks the value that a schedule takes outside the folds.
    return isnothing(wf.pe) ? assert_prior_free_finaliser(wf.cbe, head) : nothing
end
function assert_prior_free_finaliser(cbe::ConstraintBlock, head::Symbol)::Nothing
    @argcheck(!block_reads_prior(cbe),
              IsNothingError("a slot of the `JuMPWeightFinaliser` reads a prior, `$head` has none, and the finaliser states no prior `pe` of its own: a tracking error, a centrality or phylogeny estimator that states `x_src = PriorSource()`, an exposure row over a space that reads the prior, or a Calibration Rule. A `FactorSpace` reads the prior when it states no `re`, or a regression estimator under `x_src = nothing` or `PriorSource()`. Give the finaliser its prior, `JuMPWeightFinaliser(; pe = EmpiricalPrior(), ...)`, use a head that fits a prior, such as `InverseVolatility`, or state the slot as values. A `FactorSpace` reads no prior when it states its loadings as a `Regression`, or fits them under `x_src = DataSource()` or `ExcessSource()`."))
    return nothing
end
function assert_prior_free_finaliser(pe::TimeDependent, cbe::ConstraintBlock)::Nothing
    @argcheck(!isa(pe.default, NoDefault) || !block_reads_prior(cbe),
              IsNothingError("a slot of the `JuMPWeightFinaliser` reads a prior, the head has none, and the prior `pe` of the finaliser holds a `TimeDependent` schedule with no `default`. Outside every fold loop the schedule takes the default of `pe`, `nothing`, so no prior reaches the block. Give the schedule the prior of a solve with no fold, `TimeDependent([...]; default = EmpiricalPrior())`, or run the head in a fold loop, such as `cross_val_predict`."))
    return nothing
end
function assert_prior_free_finaliser(::Any, ::ConstraintBlock)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Gives the prior that the block of a [`JuMPWeightFinaliser`](@ref) reads.

A finaliser with a prior `pe` fits it on the returns data of the head when a slot of its block reads a prior ([`block_reads_prior`](@ref)). That prior wins over the prior of the head, and a block can read a factor prior while the head reads an empirical one. A head that fits no prior then takes a block that reads one. A finaliser with no `pe`, or a block that reads no prior, reads the prior of the head, and fits nothing.

`pe` takes the forms of the `pe` of a head, see [`fit_finaliser_prior`](@ref). A fold loop resolves a [`TimeDependent`](@ref) schedule in `pe` through the head that holds the finaliser. [`programme_finalised_weights`](@ref) resets one that reaches it outside every fold loop, and `wf.pe` holds no schedule here.

# Algorithm

 1. When `wf.pe` is `nothing`, return `pr`, and refuse a block that reads a prior when `pr` is `nothing` too, with [`assert_prior_free_finaliser`](@ref).
 2. Return `pr` when no slot of the block reads a prior.
 3. Otherwise return the prior of `wf.pe` on `rd`, from [`fit_finaliser_prior`](@ref).

# Arguments

  - `wf`: The weight finaliser.
  - $(arg_dict[:pr]) It is `nothing` for a head that fits no prior.
  - $(arg_dict[:rd]) The prior of the finaliser fits on it.

# Validation

  - A block that reads a prior gets one from `pe` or from `pr`. An [`IsNothingError`](@ref) is thrown otherwise.
  - Everything that [`fit_finaliser_prior`](@ref) refuses.

# Returns

  - `pr::Option{<:AbstractPriorResult}`: The prior that the block reads.

# Related

  - [`assert_prior_free_finaliser`](@ref)
  - [`programme_finalised_weights`](@ref)
  - [`fit_finaliser_prior`](@ref)
"""
function finaliser_prior(wf::JuMPWeightFinaliser, pr::Option{<:AbstractPriorResult},
                         rd::Option{<:ReturnsResult})
    return finaliser_prior(wf, wf.pe, pr, rd)
end
function finaliser_prior(wf::JuMPWeightFinaliser, ::Nothing,
                         pr::Option{<:AbstractPriorResult}, ::Option{<:ReturnsResult})
    if isnothing(pr)
        assert_prior_free_finaliser(wf.cbe, :finalise_weight_bounds)
    end
    return pr
end
function finaliser_prior(wf::JuMPWeightFinaliser, pe::Onl{<:PrE_Pr},
                         pr::Option{<:AbstractPriorResult}, rd::Option{<:ReturnsResult})
    # The assertion keeps `nothing` out of the inferred prior, so a head that gives a prior
    # infers no branch of the block that reads none.
    return if block_reads_prior(wf.cbe)
        fit_finaliser_prior(pe, rd)::AbstractPriorResult
    else
        pr
    end
end
"""
    fit_finaliser_prior(pe::AbstractPriorEstimator, rd::ReturnsResult)
    fit_finaliser_prior(pe::AbstractPriorEstimator, rd::Nothing)
    fit_finaliser_prior(pr::AbstractPriorResult, rd::Option{<:ReturnsResult})
    fit_finaliser_prior(o::Online, rd::Option{<:ReturnsResult})

Fits the prior `pe` of a [`JuMPWeightFinaliser`](@ref) on the returns data of its head, as the head fits its own `pe`.

A prior estimator fits on `rd`. A Prior Result is used as it is, and it reads no returns, as the `pe` of a head that holds one. An [`Online`](@ref) declares a sample buffer. The warm-up of the online arm of the fold loop seeds it, and the step of the head folds it, see [`step_finaliser`](@ref). A batch fit runs no warm-up, so the function refuses a wrapper, as [`assert_batch_entry`](@ref) refuses one in the `pe` of a head.

# Arguments

  - `pe`: The prior of the finaliser, a prior estimator, a Prior Result or a wrapper.
  - $(arg_dict[:rd]) The prior estimator fits on it.

# Validation

  - A prior estimator gets an `rd` that is not `nothing`. An [`IsNothingError`](@ref) is thrown otherwise.
  - `pe` is not an [`Online`](@ref). An `ArgumentError` is thrown otherwise.

# Returns

  - `pr::AbstractPriorResult`: The prior that the block reads.

# Related

  - [`finaliser_prior`](@ref)
  - [`prior`](@ref)
"""
function fit_finaliser_prior(::AbstractPriorEstimator, ::Nothing)
    return throw(IsNothingError("rd cannot be nothing when the prior `pe` of the `JuMPWeightFinaliser` fits the prior that its block reads"))
end
function fit_finaliser_prior(pe::AbstractPriorEstimator, rd::ReturnsResult)
    return prior(pe, rd)
end
function fit_finaliser_prior(pr::AbstractPriorResult, ::Option{<:ReturnsResult})
    return pr
end
function fit_finaliser_prior(::Online, ::Option{<:ReturnsResult})
    return throw(ArgumentError("the prior `pe` of a `JuMPWeightFinaliser` holds an `Online`, and a batch fit cannot resolve it: `Online` declares the sample buffer that the warm-up of the online arm of the fold loop seeds, and that the step of the head folds. Run the head through an Online Scheme, such as `OnlineIndexWalkForward`, or set `pe` to the estimator that the wrapper holds, and the batch fit refits it from the returns data of the head."))
end
# A finaliser that states its own prior checks the pair of its tracking error and that prior
# in its constructor. The check of the head reads the prior of the head, which the block of
# such a finaliser does not read.
function data_benchmark_path(wf::JuMPWeightFinaliser)
    path = isnothing(wf.pe) ? data_benchmark_path(wf.cbe) : nothing
    return isnothing(path) ? nothing : tree_path(:cbe, path)
end
"""
    step_finaliser(wf::JuMPWeightFinaliser, rd::ReturnsResult,
                   gsrc::Option{<:AbstractReturnsSource} = returns_source(wf.pe))
    read_out_finaliser(wf::JuMPWeightFinaliser)
    update_online_estimator(wf::JuMPWeightFinaliser)
    copy_states(wf::JuMPWeightFinaliser)
    finaliser_wrapper_path(wf::JuMPWeightFinaliser)
    online_entry_state(wf::JuMPWeightFinaliser)

Take the online step of the prior `pe` of a [`JuMPWeightFinaliser`](@ref), as a head takes the step of its own `pe`.

An [`Online`](@ref) in `pe` declares the sample buffer of the prior that the block reads. The warm-up of the head seeds it, and each step of the head folds its rows into it. `optimise(opt)` with no returns reads the fitted prior out of it, as for the `pe` of a head, see [`fold_prior`](@ref). The finaliser folds only a prior that carries a state and that its block reads, see [`finaliser_prior`](@ref). A prior estimator with no state is batch configuration: `optimise(opt)` with no returns refits it from the rows that the head folded.

This differs from the `pe` of a head, which folds a prior estimator with no state into a state at each step, see [`fold_prior`](@ref). The two give the same book. The step of the finaliser fits nothing, and `optimise(opt)` with no returns fits the prior once, so a step costs less. A Prior Result reads no rows.

# Algorithm

The method that Julia selects is the algorithm.

 1. `step_finaliser`: fold `rd` into `pe` with [`fold_prior`](@ref) under the source `gsrc`. Do this when `pe` carries a state anywhere in its tree ([`online_entry_state`](@ref)) and a slot of the block reads a prior. Otherwise return `wf`.
 2. `read_out_finaliser`: on the same condition, replace `pe` with `prior(pe)`, the Prior Result of its state. Otherwise return `wf`.
 3. `update_online_estimator`: resolve the wrappers in `pe` with [`update_online_estimator`](@ref).
 4. `copy_states`: copy the state of `pe` with [`copy_states`](@ref), so that a step of the copy leaves the state of `wf` as it is.
 5. `finaliser_wrapper_path`: name an [`Online`](@ref) in `pe`, after `"wf.pe"`, with [`online_wrapper_path`](@ref), so that a batch fit refuses it at its entry.
 6. `online_entry_state`: name the state of `pe`, after `"pe"`, with [`online_entry_state`](@ref).

# Arguments

  - `wf`: The weight finaliser.
  - `rd`: The returns data of the step.
  - `gsrc`: The source of the group of the head, which decides the marks of a gap of a vector benchmark, see [`group_source`](@ref). A head that holds a prior passes the source of its group. A head that holds none passes nothing, and the source of `pe` decides, as in its batch fit.

# Validation

  - Everything that [`fold_prior`](@ref) refuses.

# Returns

  - `wf::JuMPWeightFinaliser`, or the path of the state, or `nothing`.

# Related

  - [`step_head_finaliser`](@ref)
  - [`fit_finaliser_prior`](@ref)
  - [`partial_fit!`](@ref)
"""
function step_finaliser(wf::JuMPWeightFinaliser, rd::ReturnsResult,
                        gsrc::Option{<:AbstractReturnsSource} = returns_source(wf.pe))
    if isnothing(online_entry_state(wf.pe)) || !block_reads_prior(wf.cbe)
        return wf
    end
    return rebuild_struct(wf, (; pe = fold_prior(wf.pe, rd, gsrc)))
end
function read_out_finaliser(wf::JuMPWeightFinaliser)
    if isnothing(online_entry_state(wf.pe)) || !block_reads_prior(wf.cbe)
        return wf
    end
    return rebuild_struct(wf, (; pe = prior(wf.pe)))
end
function update_online_estimator(wf::JuMPWeightFinaliser)
    pe = update_online_estimator(wf.pe)
    return pe === wf.pe ? wf : rebuild_struct(wf, (; pe = pe))
end
function copy_states(wf::JuMPWeightFinaliser)
    pe = copy_states(wf.pe)
    return pe === wf.pe ? wf : rebuild_struct(wf, (; pe = pe))
end
function finaliser_wrapper_path(wf::JuMPWeightFinaliser)
    path = online_wrapper_path(wf.pe)
    return isnothing(path) ? nothing : tree_path(:wf, tree_path(:pe, path))
end
function online_entry_state(wf::JuMPWeightFinaliser)
    path = online_entry_state(wf.pe)
    return isnothing(path) ? nothing : tree_path(:pe, path)
end
"""
    projection_solver(alg::WfF_ProjG, wf::JuMPWeightFinaliser)
    projection_solver(proj::GramProjection, wf::JuMPWeightFinaliser)

Returns the solver that the programme of a [`JuMPWeightFinaliser`](@ref) runs on.

A [`GramProjection`](@ref) carries its own solver, as on every Allocation Set. Every other objective uses the solver of the finaliser.

# Returns

  - `slv`: The solver, or a vector of solvers.

# Related

  - [`JuMPWeightFinaliser`](@ref)
  - [`solve_projection_programme!`](@ref)
"""
function projection_solver(::WfF_ProjG, wf::JuMPWeightFinaliser)
    return wf.slv
end
function projection_solver(proj::GramProjection, ::JuMPWeightFinaliser)
    return proj.slv
end
function risk_constraint_solver(wf::JuMPWeightFinaliser)
    return wf.slv
end
"""
    risk_contribution_constraints(r::Variance, wf::JuMPWeightFinaliser, pr)

Gives the risk contribution rows of a [`Variance`](@ref) that a tracking error of a weight finaliser tracks.

The finaliser holds no sets. [`set_finaliser_block!`](@ref) resolved the names of the rows over the sets of the head with [`resolve_tracked_risk_rows`](@ref), so the rows are values.

# Arguments

  - `r`: The variance.
  - `wf`: The weight finaliser.
  - `pr`: The prior result of the head.

# Returns

  - `rc::Option{<:LinearConstraint}`: The rows, or `nothing` when `r.rc` is `nothing`.

# Related

  - [`RiskConstraintOwner`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
function risk_contribution_constraints(r::Variance, ::JuMPWeightFinaliser, ::Any)
    return r.rc
end
"""
    resolve_tracked_risk_rows(tr, sets, strict::Bool, datatype::DataType)

Resolves the risk contribution rows of each [`Variance`](@ref) that a tracking error of a [`JuMPWeightFinaliser`](@ref) tracks, over the sets of the head.

A JuMP optimiser resolves these rows with its own sets, in [`risk_contribution_constraints`](@ref). A finaliser holds no sets, so [`set_finaliser_block!`](@ref) resolves the rows here, with the sets of the head on the reduced universe, before the block builder reads them. The walk follows [`bind_data_benchmark`](@ref): a vector maps over its entries, a [`RiskTrackingError`](@ref) resolves its risk measure, and any other value comes back unchanged.

# Arguments

  - `tr`: The tracking slot of the block, a vector of them, or a risk measure inside one.
  - $(arg_dict[:sets]) It is `nothing` when the head holds none. The constructor of the head then refused a row keyed by name ([`name_keyed`](@ref)).
  - $(arg_dict[:strict])
  - `datatype`: The element type of the rows.

# Returns

  - `tr`: The slot with the rows of each tracked variance as a [`LinearConstraint`](@ref), or the same object when nothing changes.

# Related

  - [`set_finaliser_block!`](@ref)
  - [`linear_constraints`](@ref)
"""
function resolve_tracked_risk_rows(tr::Any, ::Any, ::Bool, ::DataType)
    return tr
end
function resolve_tracked_risk_rows(v::AbstractVector, sets, strict::Bool,
                                   datatype::DataType)
    out = [resolve_tracked_risk_rows(x, sets, strict, datatype) for x in v]
    return all(splat(===), zip(out, v)) ? v : out
end
function resolve_tracked_risk_rows(tr::RiskTrackingError, sets, strict::Bool,
                                   datatype::DataType)
    r = resolve_tracked_risk_rows(tr.r, sets, strict, datatype)
    return r === tr.r ? tr : rebuild_struct(tr, (; r = r))
end
function resolve_tracked_risk_rows(r::Variance, sets, strict::Bool, datatype::DataType)
    if !name_keyed(r.rc)
        return r
    end
    return rebuild_struct(r,
                          (;
                           rc = linear_constraints(r.rc, sets; datatype = datatype,
                                                   strict = strict)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Tells whether a block holds a slot other than the bounds, the names and the settings.

A [`JuMPWeightFinaliser`](@ref) with no such slot has the programme of its bounds alone.

# Arguments

  - `cbe`: The block.

# Returns

  - `flag::Bool`: `true` when a slot other than `wb`, `sets`, `ss` and `xbgt` is not `nothing`, or when `xbgt` is `true`.

# Related

  - [`ConstraintBlock`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
function holds_block_slot(cbe::ConstraintBlock)::Bool
    slots = Base.structdiff(constraint_block_slots(cbe),
                            NamedTuple{(:wb, :sets, :ss, :xbgt)})
    return cbe.xbgt || any(!isnothing, values(slots))
end
"""
    set_clustering_weight_finaliser_alg!(model::JuMP.Model, alg::ErrorWeightFinaliser,
                                         wi::VecNum)
    set_clustering_weight_finaliser_alg!(model::JuMP.Model,
                                         proj::AbstractProjectionGeometry, wi::VecNum)

Adds the objective of a [`JuMPWeightFinaliser`](@ref) to its programme.

[`opt_weight_bounds`](@ref) adds the weights `w` and the rows before it calls this function. A [`RelativeWeightDeviation`](@ref) divides by `wi`, so [`weight_deviation`](@ref) replaces each zero entry of a copy of `wi` with `eps(eltype(wi))`. It does not change `wi`. The method for a geometry is [`set_projection_objective!`](@ref), which states its rows.

# JuMP formulation

The rows of the method for an [`ErrorWeightFinaliser`](@ref).

## Variables

  - `w`: The weights, read from the model.
  - `t`: The bound on the deviation, created.

## Constraints

  - The rows of [`set_norm_error_epigraph!`](@ref) for the norm `alg.alg`, which bound the norm of the residual ``\\boldsymbol{d}`` by ``t``. They are unnamed.
  - An unnamed row, in place of these rows, for a [`SquaredL2Norm`](@ref) when the model holds an Objective Penalty: ``(s_c t,\\, s_c / 2,\\, s_c \\boldsymbol{d}) \\in \\mathcal{K}_{\\mathrm{RSOC}}``, that is ``t \\geq \\lVert \\boldsymbol{d} \\rVert_2^2``. Without a penalty the norm and its square have the same minimiser.

## Objective

  - `Min`: ``s_o (t + \\pi)``. The objective pulls ``t`` down, so ``t`` equals the norm, or its square, at the optimum.

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:w_0_finaliser])
  - ``\\boldsymbol{d}``: The residual of [`weight_deviation`](@ref) for `alg.dev`, ``\\boldsymbol{w} \\oslash \\tilde{\\boldsymbol{w}}_{0} - \\boldsymbol{1}`` for a [`RelativeWeightDeviation`](@ref), and ``\\boldsymbol{w} - \\boldsymbol{w}_{0}`` for an [`AbsoluteWeightDeviation`](@ref).
  - ``\\tilde{\\boldsymbol{w}}_{0}``: ``\\boldsymbol{w}_{0}`` with each zero entry replaced by `eps(eltype(wi))`, so that the division is defined.
  - ``t``: Bound on the norm of the deviation, or on its square.
  - ``\\pi``: The Objective Penalty of the block, zero when the model holds none.
  - ``\\mathcal{K}_{\\mathrm{RSOC}}``: Rotated second-order cone.
  - $(math_dict[:sc_scale])
  - $(math_dict[:so_scale])
  - $(math_dict[:oslash])
  - ``\\boldsymbol{1}``: Vector of ones.

# Arguments

  - `model`: The JuMP model. It must already hold `w` and the two scales `sc` and `so`.
  - `alg`: The deviation and its norm.
  - `proj`: The Projection Geometry.
  - `wi`: The weights that the optimisation produced.

# Returns

  - `nothing`.

# Related

  - [`JuMPWeightFinaliserFormulation`](@ref)
  - [`AbstractProjectionGeometry`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
  - [`set_divergence_objective!`](@ref)
  - [`opt_weight_bounds`](@ref)
"""
function set_clustering_weight_finaliser_alg!(model::JuMP.Model, alg::ErrorWeightFinaliser,
                                              wi::VecNum)
    w = get_w(model)
    sc = get_constraint_scale(model)
    JuMP.@variable(model, t)
    d = weight_deviation(alg.dev, w, wi, one(eltype(wi)))
    if isa(alg.alg, SquaredL2Norm) && shared_has(model, :op)
        JuMP.@constraint(model, [sc * t; sc / 2; sc * d] in JuMP.RotatedSecondOrderCone())
    else
        set_norm_error_epigraph!(model, t, d, alg.alg)
    end
    set_divergence_objective!(model, t, get_objective_scale(model))
    return nothing
end
function set_clustering_weight_finaliser_alg!(model::JuMP.Model,
                                              proj::AbstractProjectionGeometry, wi::VecNum)
    return set_projection_objective!(model, proj, wi)
end
"""
    divides_by_target(alg::Any) -> Bool
    divides_by_target(alg::ErrorWeightFinaliser) -> Bool
    divides_by_target(alg::Union{RelativeWeightDeviation, EntropicProjection,
                                 TsallisProjection, LogBarrierProjection}) -> Bool

Tells whether an objective of a [`JuMPWeightFinaliser`](@ref) divides by the input weights.

Such an objective has no value at an input weight of zero, and it is not continuous there. A risk of exactly zero makes such zeros, and [`level_weights`](@ref) then gives the programme a very small target in place of each one. A formulation or a deviation of your own that divides by the input weights adds a method.

# Mathematical definition

The targets of the assets with a positive risk go to zero together, in proportion to the inverse risks ``c_{i}``. The active level of [`active_level_weights`](@ref) can be above zero. The minimiser of the programme with no slots then goes to this vector on that level, and [`minimiser_levels`](@ref) gives it with no solve:

```math
\\begin{align}
w_{i} &= \\mathrm{clip}\\left(t\\, c_{i}^{2},\\, o_{i},\\, u_{i}\\right) & \\textrm{L2}\\,,\\\\
w_{i} &= \\mathrm{clip}\\left(t\\, c_{i}^{p / (p - 1)},\\, o_{i},\\, u_{i}\\right) & \\textrm{Lp}\\,,\\\\
w_{i} &= \\mathrm{clip}\\left(t\\, c_{i},\\, o_{i},\\, u_{i}\\right) & \\textrm{L-infinity, entropic}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_i_asset])
  - ``c_{i}``: The coefficient of asset ``i``, its inverse risk.
  - ``o_{i}``, ``u_{i}``: The weight of asset ``i`` when its level gets no weight, and its upper bound.
  - ``p``: The order of the norm.
  - ``t``: The scale that restores the budget.
  - ``\\mathrm{clip}(x, l, u) = \\min(\\max(x, l), u)``: The clip of ``x`` to the interval ``[l, u]``.

The L1 norm, the Tsallis divergence and the log-barrier divergence fill the assets one after the other to their upper bounds, the largest ``c_{i}`` first. Two assets share equally there only when their ``c_{i}`` are the same number. A difference in the last digit gives the whole rest to the larger one, so the answer jumps at a tie. Under the L1 norm any other ratio of two equal assets is also a minimiser.

A programme with a slot has no closed form. It reads targets that are small and not zero, with the ratio ``\\delta`` of [`target_level_ratio`](@ref) between two neighbouring levels. The answer of the entropic divergence differs from the limit by the tolerance of the solver. The answer of each other objective also differs by a term of the order of ``\\delta``. That is about ``1.5 \\cdot 10^{-8}`` with one level above zero, ``1.2 \\cdot 10^{-4}`` with two and ``2.5 \\cdot 10^{-3}`` with three. More than one level needs an asset of zero risk in two clusters, or a mix of such books. Under the Tsallis and the log-barrier divergences the term grows when two inverse risks of one level are nearly equal, and with three levels above zero it can be larger than 0.1. Under the L-infinity norm the minimiser is not unique when a lower bound sets the norm, and the vector above is one of the minimisers.

# Arguments

  - `alg`: The objective of the finaliser, or the deviation of an [`ErrorWeightFinaliser`](@ref).

# Returns

  - `flag::Bool`: `true` when the objective divides by the input weights.

# Related

  - [`JuMPWeightFinaliser`](@ref)
  - [`level_weights`](@ref)
  - [`tail_level_weights`](@ref)
  - [`target_level_ratio`](@ref)
"""
function divides_by_target(::Any)
    return false
end
function divides_by_target(alg::ErrorWeightFinaliser)
    return divides_by_target(alg.dev)
end
function divides_by_target(::Union{RelativeWeightDeviation, EntropicProjection,
                                   TsallisProjection, LogBarrierProjection})
    return true
end
function finaliser_moves_weights(wf::JuMPWeightFinaliser, wb::WeightBounds, w::VecNum)::Bool
    return holds_block_slot(wf.cbe) || weights_break_bounds(wb, w)
end
function level_weights(wf::JuMPWeightFinaliser, wb::WeightBounds, w::VecNum,
                       wl::WeightLevels)
    if !divides_by_target(wf.alg)
        return w
    end
    ml = holds_block_slot(wf.cbe) ? nothing : minimiser_levels(wf.alg, wl)
    if !isnothing(ml)
        assert_geometry_admits_bounds(wf.alg, wb)
        p = active_level_weights(wb, w, ml)
        if p !== w
            return p
        end
    end
    d = target_level_ratio(wf.alg, float(eltype(w)), maximum(wl.k))
    return tail_level_weights(w, wl, d)
end
function moved_weight_levels(wf::JuMPWeightFinaliser, wb::WeightBounds, w0::VecNum,
                             w::VecNum, wl::WeightLevels)
    ml = holds_block_slot(wf.cbe) ? nothing : minimiser_levels(wf.alg, wl)
    if isnothing(ml) || ml !== wl && w != w0
        return nothing
    end
    return bounded_weight_levels(wb, w0, w, wl)
end
"""
    target_level_ratio(alg::Any, T::Type, K::Integer) -> Number
    target_level_ratio(alg::EntropicProjection, T::Type, K::Integer) -> Number

Gives the ratio of two neighbouring levels in the small targets of a programme that divides by them.

[`tail_level_weights`](@ref) states the targets. A small ratio gives an answer near the limit, and a large ratio gives the solver coefficients that it can read.

# Algorithm

 1. `alg` is an [`EntropicProjection`](@ref): return the square root of the machine epsilon of `Float64`, the type of the solver. [`target_scale`](@ref) gives each level a scale of its own, so the number of levels does not change what the solver reads.
 2. `alg` is any other objective: return ``\\epsilon_{64}^{1 / (2K)}``. The smallest target is then near ``\\sqrt{\\epsilon_{64}}`` for each number of levels, and the largest coefficient is near ``10^{8}``. A larger one makes the programme fail: HiGHS refuses a coefficient of ``10^{15}`` or more, and Clarabel reports an infeasible programme before that.
 3. In both cases, return the machine epsilon of `T` when it is larger. The entropic ratio is also not under ``f^{1 / (K + 1)}``, with ``f`` the smallest normal number of `T`, so that the last level does not underflow.

# Arguments

  - `alg`: The objective of the finaliser.
  - `T`: The floating-point type of the weights.
  - `K`: The number of levels above zero.

# Returns

  - `d::Number`: The ratio.

# Related

  - [`level_weights`](@ref)
  - [`divides_by_target`](@ref)
"""
function target_level_ratio(::Any, T::Type, K::Integer)
    return max(eps(T), eps(Float64)^inv(2 * K))
end
function target_level_ratio(::EntropicProjection, T::Type, K::Integer)
    return max(eps(T), sqrt(eps(Float64)), floatmin(T)^inv(K + 1))
end
"""
    minimiser_levels(alg::Any, wl::WeightLevels) -> Option{WeightLevels}
    minimiser_levels(alg::ErrorWeightFinaliser, wl::WeightLevels)
    minimiser_levels(alg::Union{EntropicProjection, LInfNorm}, wl::WeightLevels)
    minimiser_levels(alg::Union{L2Norm, SquaredL2Norm}, wl::WeightLevels)
    minimiser_levels(alg::LpNorm, wl::WeightLevels)
    minimiser_levels(alg::Union{L1Norm, TsallisProjection, LogBarrierProjection},
                     wl::WeightLevels)

Gives the levels whose [`active_level_weights`](@ref) minimise an objective that divides by the input weights, under bounds alone.

[`divides_by_target`](@ref) states the minimiser of each objective.

# Algorithm

 1. `alg` is an [`EntropicProjection`](@ref) or an [`LInfNorm`](@ref): return `wl`.
 2. `alg` is an [`L2Norm`](@ref) or a [`SquaredL2Norm`](@ref): return `wl` with the square of each coefficient.
 3. `alg` is an [`LpNorm`](@ref): return [`powered_weight_levels`](@ref) for the power ``p / (p - 1)``.
 4. `alg` is an [`L1Norm`](@ref), a [`TsallisProjection`](@ref) or a [`LogBarrierProjection`](@ref): return [`powered_weight_levels`](@ref) for an infinite power. Each different coefficient gets a level of its own, the largest first, so the assets fill one after the other.
 5. `alg` is an [`ErrorWeightFinaliser`](@ref): return the levels of its norm for a [`RelativeWeightDeviation`](@ref), and `nothing` for another deviation.
 6. `alg` is any other objective: return `nothing`. The programme then reads the small targets of [`tail_level_weights`](@ref).

# Arguments

  - `alg`: The objective of the finaliser, or the norm of an [`ErrorWeightFinaliser`](@ref).
  - `wl`: The levels of the raw book.

# Returns

  - `ml::Option{WeightLevels}`: The levels of the minimiser, or `nothing`.

# Related

  - [`level_weights`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
function minimiser_levels(::Any, ::WeightLevels)::Nothing
    return nothing
end
function minimiser_levels(alg::ErrorWeightFinaliser, wl::WeightLevels)
    return isa(alg.dev, RelativeWeightDeviation) ? minimiser_levels(alg.alg, wl) : nothing
end
function minimiser_levels(::Union{EntropicProjection, LInfNorm}, wl::WeightLevels)
    return wl
end
function minimiser_levels(::Union{L2Norm, SquaredL2Norm}, wl::WeightLevels)
    return WeightLevels(abs2.(wl.c), wl.k)
end
function minimiser_levels(alg::LpNorm, wl::WeightLevels)
    return powered_weight_levels(wl, inv(one(alg.p) - inv(alg.p)))
end
function minimiser_levels(::Union{L1Norm, TsallisProjection, LogBarrierProjection},
                          wl::WeightLevels)
    return powered_weight_levels(wl, Inf)
end
"""
    powered_weight_levels(wl::WeightLevels, q::Number) -> WeightLevels

Gives the levels of a book whose coefficients above level zero take the power `q`.

The power of an inverse risk can overflow or underflow, because `q` is large for a norm of an order near one. Each level above zero keeps ratios alone, so the function takes the power of a ratio and not of the coefficient. A ratio that is too small for the type starts a new level: the assets of that level then share only after the assets before them are at their upper bounds.

# Mathematical definition

The coefficients of a level, the largest first, are ``c_{1} \\geq c_{2} \\geq \\ldots``, and ``c_{a}`` is the first one of the level. Coefficient ``c_{i}`` becomes:

```math
c'_{i} = \\left(\\dfrac{c_{i}}{c_{a}}\\right)^{q}\\,, \\qquad c'_{i} \\geq \\sqrt{f}\\,.
```

Where:

  - ``c_{i}``, ``c'_{i}``: The coefficient of asset ``i``, and the new one.
  - ``c_{a}``: The largest coefficient of the level.
  - ``q``: The power. At ``q = \\infty`` each different coefficient has a level of its own.
  - ``f``: The smallest normal number of the type. When ``c'_{i}`` is under ``\\sqrt{f}``, asset ``i`` is the first one of a new level.

# Arguments

  - `wl`: The levels of the raw book.
  - `q`: The power, one or more.

# Returns

  - `pl::WeightLevels`: The new levels. An asset of level zero, and an asset whose coefficient is not positive, keep their coefficient and their level.

# Related

  - [`minimiser_levels`](@ref)
  - [`active_level_book`](@ref)
"""
function powered_weight_levels(wl::WeightLevels, q::Number)
    c, k = float.(wl.c), copy(wl.k)
    least = sqrt(floatmin(eltype(c)))
    lead, level, j = zero(eltype(c)), 0, 0
    for i in sort!(findall((k .> 0) .& (c .> zero(eltype(c)))); by = i -> (k[i], -c[i]))
        ratio = k[i] == level ? oftype(least, (c[i] / lead)^q) : zero(least)
        if ratio < least
            lead, level, ratio = c[i], k[i], one(ratio)
            j += 1
        end
        c[i], k[i] = ratio, j
    end
    return WeightLevels(c, k)
end
"""
    target_scale(alg::Any, w::VecNum, wl::WeightLevels) -> Option{VecNum}
    target_scale(alg::EntropicProjection, w::VecNum, wl::WeightLevels) -> Option{VecNum}

Gives a scale for each small target of a programme, for an objective that a solver can read in units of it.

A target ``q_{i} / g_{i}`` in place of ``q_{i}`` adds ``w_{i} \\log(g_{i})`` to the relative entropy. The objective subtracts that term again, so the scales move no minimiser. The solver needs them: beside a target of ``10^{-8}`` its exponential cone does not resolve a weight of 0.1. The scale of an asset is the largest target of its level, so the targets of each level are near one, also with more than one level above zero.

# Arguments

  - `alg`: The objective of the finaliser.
  - `w`: The start of [`level_weights`](@ref).
  - `wl`: The levels of the raw book.

# Returns

  - `g::Option{VecNum}`: One positive scale for each asset, or `nothing` for any other objective. A level with no positive target has the scale one.

# Related

  - [`set_scaled_finaliser_alg!`](@ref)
  - [`tail_level_weights`](@ref)
"""
function target_scale(::Any, ::VecNum, ::WeightLevels)::Nothing
    return nothing
end
function target_scale(::EntropicProjection, w::VecNum, wl::WeightLevels)
    top = zeros(eltype(w), maximum(wl.k) + 1)
    for (x, k) in zip(w, wl.k)
        top[k + 1] = max(top[k + 1], x)
    end
    return [iszero(top[k + 1]) ? one(eltype(top)) : top[k + 1] for k in wl.k]
end
function finalise_start_weights(wf::JuMPWeightFinaliser, wb::WeightBounds, w::VecNum,
                                wl::WeightLevels, ctx...)
    w0 = level_weights(wf, wb, w, wl)
    return finalise_weight_bounds(wf, wb, w0, ctx...; g = target_scale(wf.alg, w0, wl))
end
"""
    set_scaled_finaliser_alg!(model::JuMP.Model, alg, wi::VecNum, g::Option{<:VecNum})
    set_scaled_finaliser_alg!(model::JuMP.Model, proj::EntropicProjection, wi::VecNum,
                              g::VecNum)

Adds the objective of a [`JuMPWeightFinaliser`](@ref) to its programme, in units of the scales `g` of its targets.

The first method is [`set_clustering_weight_finaliser_alg!`](@ref), which reads no scale. The method for an [`EntropicProjection`](@ref) writes the rows for the targets `wi ./ g`.

# JuMP formulation

The entropic method, with the rows of [`set_projection_objective!`](@ref).

## Objective

  - `Min`: ``s_o \\left(t + \\pi - \\sum_{i} w_{i} \\log(g_{i})\\right)``. It equals the objective with no scale at each vector.

Where:

  - ``t``: The relative entropy of the weights to the scaled targets.
  - ``\\pi``: The Objective Penalty of the block, zero when the model holds none.
  - ``w_{i}``, ``g_{i}``: The weight of asset ``i``, and its scale from [`target_scale`](@ref).
  - $(math_dict[:w_port])
  - $(math_dict[:so_scale])

# Arguments

  - `model`: The JuMP model. It must already hold `w` and the two scales `sc` and `so`.
  - `alg`, `proj`: The objective of the finaliser.
  - `wi`: The start of the programme.
  - `g`: One scale for each asset, or `nothing`.

# Returns

  - `nothing`.

# Related

  - [`programme_finalised_weights`](@ref)
"""
function set_scaled_finaliser_alg!(model::JuMP.Model, alg, wi::VecNum,
                                   ::Option{<:VecNum})::Nothing
    set_clustering_weight_finaliser_alg!(model, alg, wi)
    return nothing
end
function set_scaled_finaliser_alg!(model::JuMP.Model, proj::EntropicProjection, wi::VecNum,
                                   g::VecNum)::Nothing
    set_projection_objective!(model, proj, wi ./ g)
    shift = get_objective_scale(model) .* log.(g)
    JuMP.@objective(model, Min,
                    JuMP.objective_function(model) - LinearAlgebra.dot(shift, get_w(model)))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Gives the net budget of the programme of a [`JuMPWeightFinaliser`](@ref), the sum of the input weights.

The sum is a float, and it can pass the ceiling of a gross budget by a rounding error, such as `1 + eps` beside `gbgt = 1`. The budget is then that ceiling, so [`assert_gross_budget_admissible`](@ref) does not refuse it.

# Arguments

  - `wi`: The input weights.
  - `gbgt`: The gross budget of the block, or `nothing`.

# Returns

  - `bgt::Number`: The net budget.

# Related

  - [`weights_bound_tolerance`](@ref)
  - [`gross_budget_ceiling`](@ref)
"""
function finaliser_budget(wi::VecNum, gbgt::Option{<:Num_BgtRg})
    s = sum(wi)
    hi = gross_budget_ceiling(gbgt)
    past = !isnothing(hi) && zero(hi) < abs(s) - hi <= weights_bound_tolerance(eltype(wi))
    return past ? copysign(oftype(s, hi), s) : s
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Adds the bounds and the budget of a [`JuMPWeightFinaliser`](@ref) with no slots to its programme.

It adds no long and short parts of the weights, because no row reads them.

# JuMP formulation

## Constraints

  - `bgt`: ``s_c (\\boldsymbol{1}^\\intercal \\boldsymbol{w} - \\boldsymbol{1}^\\intercal \\boldsymbol{w}_{0}) = 0``.
  - `w_lb`, when `wb.lb` holds a finite bound: ``s_c (\\boldsymbol{w} - \\boldsymbol{l}) \\geq \\boldsymbol{0}``.
  - `w_ub`, when `wb.ub` holds a finite bound: ``s_c (\\boldsymbol{w} - \\boldsymbol{u}) \\leq \\boldsymbol{0}``.

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:w_0_finaliser])
  - $(math_dict[:lb_ub_finaliser])
  - $(math_dict[:sc_scale])
  - ``\\boldsymbol{1}``: Vector of ones.

# Arguments

  - $(arg_dict[:model])
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `bgt`: The net budget, the sum of the input weights.

# Returns

  - `nothing`.

# Related

  - [`set_finaliser_block!`](@ref)
  - [`set_budget_constraints!`](@ref)
"""
function set_finaliser_bounds!(model::JuMP.Model, wb::WeightBounds, bgt::Number)::Nothing
    (; lb, ub) = wb
    w = get_w(model)
    sc = get_constraint_scale(model)
    set_budget_constraints!(model, bgt, w)
    if w_finite_flag(lb)
        state_set!(model, Symbol(""), :w_lb, JuMP.@constraint(model, sc * (w ⊖ lb) >= 0))
    end
    if w_finite_flag(ub)
        state_set!(model, Symbol(""), :w_ub, JuMP.@constraint(model, sc * (w ⊖ ub) <= 0))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolves the block of a [`JuMPWeightFinaliser`](@ref), and adds its rows and its penalties to the programme.

# Algorithm

 1. Refuse a gross budget that the net budget and the bounds do not admit, with [`assert_gross_budget_admissible`](@ref).
 2. Expand a scalar or an absent bound to one bound for each asset. Put the bounds and the sets of the call into the block, and resolve both stages of it, giving `cbr`. A head already resolved the names on its full universe, with [`investable_finaliser`](@ref), and a resolved slot comes back unchanged. Bind a data benchmark of the tracking slot to `rd`, and resolve the risk contribution rows of each tracked variance over `sets`, with [`resolve_tracked_risk_rows`](@ref).
 3. When the bounds admit a short weight and the block states no `sbgt`, write the row of the net budget here, and give the block builder no net budget. The builder would pin the long part at the net budget, which forbids a short.
 4. Add both phases of the block with the block builder [`set_block_constraints!`](@ref), with the finaliser as the owner. The builder gets the fees only beside a tracking error, so a fixed fee makes no other programme mixed-integer.
 5. Add the custom objective terms of the block with [`set_block_objective_terms!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `wf`: The weight finaliser.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `bgt`: The net budget, the sum of the input weights.
  - $(arg_dict[:pr]) It is the prior that the block reads, see [`finaliser_prior`](@ref), and `nothing` when neither the head nor the finaliser fits one.
  - $(arg_dict[:rd])
  - $(arg_dict[:sets]) It is `nothing` when the head holds none.
  - $(arg_dict[:fees_opt])
  - $(arg_dict[:strict])

# Returns

  - `nothing`.

# Related

  - [`programme_finalised_weights`](@ref)
  - [`resolve_constraint_block_names`](@ref)
  - [`resolve_constraint_block`](@ref)
  - [`set_block_constraints!`](@ref)
"""
function set_finaliser_block!(model::JuMP.Model, wf::JuMPWeightFinaliser, wb::WeightBounds,
                              bgt::Number, pr::Option{<:AbstractPriorResult},
                              rd::Option{<:ReturnsResult}, sets::Option{<:UniverseSets},
                              fees::Option{<:Fees}, strict::Bool)::Nothing
    # A mixed-integer builder reads one bound for each asset.
    wb = weight_bounds_constraints(wb; N = length(get_w(model)), datatype = typeof(bgt))
    assert_gross_budget_admissible(bgt, wf.sbgt, wf.gbgt, wb)
    cbe = resolve_constraint_block_names(rebuild_struct(wf.cbe, (; wb = wb, sets = sets)),
                                         strict, typeof(bgt))
    cbr = resolve_constraint_block(cbe, pr, rd; slv = wf.slv, strict = strict)
    tr = resolve_tracked_risk_rows(bind_data_benchmark(cbe.tr, rd), sets, strict,
                                   typeof(bgt))
    # A net budget with no short budget pins the long part of a long-short book at that
    # budget, and so forbids a short. The bounds admit one, so the row of the net budget
    # stands alone, as on the bare projection of an Allocation Set.
    alone = isnothing(cbe.sbgt) && (w_neg_flag(wb.lb) || w_neg_flag(wb.ub))
    if alone
        set_budget_constraints!(model, bgt, get_w(model))
    end
    set_block_constraints!(model, cbr, wf, alone ? nothing : bgt,
                           isnothing(tr) ? nothing : fees; tr = tr, rd = rd)
    set_block_post_risk_constraints!(model, cbr, wf, nothing)
    set_block_objective_terms!(model, cbr, wf.alg, wf)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Builds and solves the programme of a [`JuMPWeightFinaliser`](@ref).

[`opt_weight_bounds`](@ref) and [`finalise_weight_bounds`](@ref) both call it. The return code of the second reads the result of the solve.

# Algorithm

 1. Return `wi` with no solve when an entry is not finite, or when the block holds no slot and `wi` breaks no bound.
 2. Replace a [`TimeDependent`](@ref) schedule in `wf.pe` with its value outside every fold loop, with [`reset_time_dependent_estimator`](@ref). A fold loop resolves the schedule before the call, through the head. When `pr` is `nothing`, first refuse a schedule with no `default` under a block that reads a prior, with [`assert_prior_free_finaliser`](@ref).
 3. Take the prior that the block reads with [`finaliser_prior`](@ref). It is the fit of `wf.pe` on `rd` when a slot of the block reads a prior, and `pr` otherwise. It refuses a slot that reads a prior when both are `nothing`. Refuse a lower bound that the geometry does not admit, with [`assert_geometry_admits_bounds`](@ref).
 4. Build an empty model with the scales of `wf`, the row count of the prior, `k = 1` and the weights `w`.
 5. With a slot, add the resolved block with [`set_finaliser_block!`](@ref). With none, add the bounds and the budget with [`set_finaliser_bounds!`](@ref).
 6. Add the objective of `wf.alg` with [`set_clustering_weight_finaliser_alg!`](@ref).
 7. Solve with [`solve_projection_programme!`](@ref) on [`projection_solver`](@ref). Return the answer of [`programme_answer`](@ref) when the solve succeeds.
 8. Else log a warning, and return the weights of a default [`IterativeWeightFinaliser`](@ref) for `wi`.

# JuMP formulation

## Variables

  - `w`: The weights, created.

## Expressions

  - `k`: the constant one.
  - `sc`: ``s_c``.
  - `so`: ``s_o``.

## Constraints

  - The rows of [`set_finaliser_block!`](@ref) or of [`set_finaliser_bounds!`](@ref).

Where:

  - $(math_dict[:sc_scale])
  - $(math_dict[:so_scale])

# Arguments

  - `wf`: The weight finaliser.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `wi`: The weights that the optimisation produced.
  - $(arg_dict[:pr]) It is `nothing` for a head that fits no prior.
  - $(arg_dict[:rd])
  - $(arg_dict[:sets]) It is `nothing` when the head holds none.
  - $(arg_dict[:fees_opt])
  - $(arg_dict[:strict])
  - `g`: The scale of each target, from [`target_scale`](@ref), or `nothing`.

# Returns

  - `(w, res)::Tuple`: The finalised weights, and the result of the solve, or `nothing` when there was none.

# Related

  - [`JuMPWeightFinaliser`](@ref)
  - [`opt_weight_bounds`](@ref)
  - [`finalise_weight_bounds`](@ref)
  - [`set_block_constraints!`](@ref)
"""
function programme_finalised_weights(wf::JuMPWeightFinaliser, wb::WeightBounds, wi::VecNum,
                                     pr::Option{<:AbstractPriorResult},
                                     rd::Option{<:ReturnsResult},
                                     sets::Option{<:UniverseSets}, fees::Option{<:Fees},
                                     strict::Bool; g::Option{<:VecNum} = nothing)
    (; cbe, alg) = wf
    slotted = holds_block_slot(cbe)
    if !all(isfinite, wi) || !slotted && !weights_break_bounds(wb, wi)
        return wi, nothing
    end
    # A schedule in `pe` that reaches the programme is outside every fold loop. One with no
    # `default` leaves no prior to a head that gives none, and the refusal names it.
    if isnothing(pr)
        assert_prior_free_finaliser(wf.pe, cbe)
    end
    wf = reset_time_dependent_estimator(wf)
    pr = finaliser_prior(wf, pr, rd)
    assert_geometry_admits_bounds(alg, wb)
    model = JuMP.Model()
    set_model_scales!(model, wf.sc, wf.so)
    set_model_observations!(model, isnothing(pr) ? 0 : size(pr.X, 1))
    JuMP.@expression(model, k, 1)
    state_set!(model, Symbol(""), :w,
               JuMP.@variable(model, [1:length(wi)], base_name = "w"))
    bgt = finaliser_budget(wi, cbe.gbgt)
    if slotted
        set_finaliser_block!(model, wf, wb, bgt, pr, rd, sets, fees, strict)
    else
        set_finaliser_bounds!(model, wb, bgt)
    end
    set_scaled_finaliser_alg!(model, alg, wi, g)
    res, w = solve_projection_programme!(model, alg, wi, projection_solver(alg, wf))
    if !isnothing(w)
        return programme_answer(alg, w, wb), res
    end
    @warn("The weight finalisation model of $(alg) could not be solved, so the weights are finalised with IterativeWeightFinaliser() instead, which reads the bounds and no slot of the block.",
          maxlog = log_limit(:warn), _id = @log_id(typeof(alg)))
    return opt_weight_bounds(IterativeWeightFinaliser(), wb, wi), res
end
"""
    opt_weight_bounds(wf::JuMPWeightFinaliser, wb::WeightBounds, wi::VecNum, pr = nothing,
                      rd = nothing, sets = nothing, fees = nothing, strict::Bool = false) -> VecNum

Moves a weight vector into the bounds `wb` and into the feasible set of the block of `wf`, and keeps the sum of the vector.

[`programme_finalised_weights`](@ref) states the programme. When the solve fails, the method logs a warning and gives the weights of a default [`IterativeWeightFinaliser`](@ref).

# Arguments

  - `wf`: The weight finaliser.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `wi`: The weights that the optimisation produced.
  - $(arg_dict[:pr]) It is `nothing` for a head that fits no prior.
  - $(arg_dict[:rd])
  - $(arg_dict[:sets]) It is `nothing` when the head holds none.
  - $(arg_dict[:fees_opt])
  - $(arg_dict[:strict])

# Returns

  - `w::VecNum`: The finalised weights. They are the input when the block holds no slot and the input breaks no bound.

# Related

  - [`JuMPWeightFinaliser`](@ref)
  - [`programme_finalised_weights`](@ref)
  - [`finalise_weight_bounds`](@ref)
"""
function opt_weight_bounds(wf::JuMPWeightFinaliser, wb::WeightBounds, wi::VecNum,
                           pr = nothing, rd = nothing, sets = nothing, fees = nothing,
                           strict::Bool = false)
    return first(programme_finalised_weights(wf, wb, wi, pr, rd, sets, fees, strict))
end
"""
    finalise_weight_bounds(wf::JuMPWeightFinaliser, wb::WeightBounds, wi::VecNum,
                           pr = nothing, rd = nothing, sets = nothing, fees = nothing,
                           strict::Bool = false; g::Option{<:VecNum} = nothing)

Moves the weights into their bounds and into the feasible set of the block of `wf`, and gives the return code that states whether the move succeeded.

# Algorithm

 1. Solve the programme with [`programme_finalised_weights`](@ref), giving `w` and the result `res` of the solve.
 2. When the block holds a slot and there was a solve, the solve decides. A solve that succeeds gives an [`OptimisationSuccess`](@ref), because the solver met every row to its own tolerance. A solve that fails gives an [`OptimisationFailure`](@ref) that holds the solver trials.
 3. Otherwise give the return code of [`weight_bounds_retcode`](@ref).

# Arguments

  - `wf`: The weight finaliser.
  - `wb`: The weight bounds. Either bound can be `nothing`.
  - `wi`: The weights that the optimisation produced.
  - $(arg_dict[:pr]) It is `nothing` for a head that fits no prior.
  - $(arg_dict[:rd])
  - $(arg_dict[:sets]) It is `nothing` when the head holds none.
  - $(arg_dict[:fees_opt])
  - $(arg_dict[:strict])
  - `g`: The scale of each target, from [`target_scale`](@ref), or `nothing`.

# Returns

  - `(retcode, w)`: The return code and the finalised weights.

# Related

  - [`JuMPWeightFinaliser`](@ref)
  - [`programme_finalised_weights`](@ref)
  - [`weight_bounds_retcode`](@ref)
"""
function finalise_weight_bounds(wf::JuMPWeightFinaliser, wb::WeightBounds, wi::VecNum,
                                pr = nothing, rd = nothing, sets = nothing, fees = nothing,
                                strict::Bool = false; g::Option{<:VecNum} = nothing)
    w, res = programme_finalised_weights(wf, wb, wi, pr, rd, sets, fees, strict; g = g)
    retcode = if isnothing(res) || !holds_block_slot(wf.cbe)
        weight_bounds_retcode(wf, wb, w, sum(wi))
    elseif res.success
        OptimisationSuccess()
    else
        OptimisationFailure(; res = res.trials)
    end
    return retcode, w
end

export JuMPWeightFinaliser
public set_clustering_weight_finaliser_alg!, divides_by_target
