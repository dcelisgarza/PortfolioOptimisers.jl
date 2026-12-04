"""
    foreach_step(f, ests::Tuple) -> nothing
    foreach_step(f, ests::AbstractVector) -> nothing

Call `f(e, i)` on each step `e` of a [`Pipeline`](@ref) and its position `i`, in step order.

The steps of a `Tuple` have different types. A `for` loop over them reads each step at a type that inference cannot know, so each call of `f` dispatches at run time and boxes the step. The `Tuple` method walks the steps through `map` over the steps and their positions, which Julia unrolls, so each call of `f` dispatches at compile time and allocates nothing. The `AbstractVector` method walks the steps with a loop, at the element type that the vector holds.

# Arguments

  - `f`: A function of a step and its position. Its value is ignored.
  - `ests`: The step estimators.

# Returns

  - `nothing`.

# Related

  - [`Pipeline`](@ref)
  - [`assert_slot_order`](@ref)
"""
function foreach_step(f, ests::Tuple)
    map(f, ests, ntuple(identity, length(ests)))
    return nothing
end
function foreach_step(f, ests::AbstractVector)
    for i in eachindex(ests)
        f(ests[i], i)
    end
    return nothing
end
"""
    steps_form(ests::Tuple, v::AbstractVector) -> Tuple
    steps_form(ests::AbstractVector, v::AbstractVector) -> Vector

Return `v` in the container form of the steps `ests` of a [`Pipeline`](@ref).

The user chooses the form of the steps, a `Tuple` or a vector, and the library does not convert one to the other. A `Tuple` of steps of different types compiles a method for each pipeline, and a vector of steps compiles one method for each element type, which can cost less time to the first result. The names of the steps and the fitted results of a [`PipelineResult`](@ref) take the same form as the steps. The `AbstractVector` method narrows `v` to the element type of its values.

# Arguments

  - `ests`: The step estimators, which give the form.
  - `v`: A vector with one entry for each step.

# Returns

  - `Tuple(v)` when `ests` is a `Tuple`, and a new vector of the values of `v` otherwise.

# Related

  - [`Pipeline`](@ref)
  - [`PipelineResult`](@ref)
  - [`map_steps`](@ref)
"""
steps_form(::Tuple, v::AbstractVector) = Tuple(v)
steps_form(::AbstractVector, v::AbstractVector) = [x for x in v]
"""
    map_steps(f, ests::Tuple) -> Tuple
    map_steps(f, ests::AbstractVector) -> Vector

Return `f(e)` for each step `e` of a [`Pipeline`](@ref), in the container form of `ests`.

The `Tuple` method calls `map`. The `AbstractVector` method uses a comprehension, which takes the element type of its values as `map` does. Over a vector of two steps of an abstract element type, `map` takes from 1.6 to 10 times the time of the comprehension, measured on the maps of [`update_online_estimator`](@ref), [`copy_states`](@ref) and [`reset_time_dependent_estimator`](@ref). A pipeline maps over its steps at each fold of a prediction and at each online step, so the vector form takes the comprehension.

# Arguments

  - `f`: A function of one step.
  - `ests`: The step estimators.

# Returns

  - The values of `f`, a `Tuple` when `ests` is a `Tuple`, and a vector otherwise.

# Related

  - [`foreach_step`](@ref)
  - [`steps_form`](@ref)
"""
map_steps(f, ests::Tuple) = map(f, ests)
map_steps(f, ests::AbstractVector) = [f(e) for e in ests]
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Validate that a [`TrainTestSplit`](@ref) and an [`ObservationWindow`](@ref) are first steps of a [`Pipeline`](@ref), and that no nested step contains a split.

The split keeps the test window away from every fitted step. A stateful step before the split reads the rows of the test window. A [`MissingDataFilter`](@ref) selects the universe from them, and a [`PriceGapFill`](@ref) computes fill values from them, so the fitted state carries test data into the training workflow. At the first position, no step runs before the split. A window before the split cuts rows and fits no state, so the split can follow a window. The check refuses a split inside a nested pipeline at any position, because [`holdout_window`](@ref) reads the steps of the outer pipeline only.

A window acts as a slice of the input by hand, so it is the first step. A nested pipeline that starts with a window cuts the data that it reads, and only its result reaches the outer pipeline. Its last step must write the `:opt` slot, else the cut rows reach the later steps of the outer pipeline.

# Arguments

  - `ests`: The step estimators.

# Validation

  - A `TrainTestSplit` step is at index 1, or at index 2 after an `ObservationWindow`. Raises an `ArgumentError`.
  - No nested `Pipeline` and no [`PipelineStep`](@ref) contains a `TrainTestSplit`. Raises an `ArgumentError`.
  - Each condition of [`assert_window_step_position`](@ref). Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`Pipeline`](@ref)
  - [`TrainTestSplit`](@ref)
  - [`has_split`](@ref)
"""
function assert_split_position(ests)::Nothing
    foreach_step(ests) do e, i
        if isa(e, TrainTestSplit)
            @argcheck(i == 1 || (i == 2 && is_window_step(ests[1])),
                      ArgumentError("a TrainTestSplit step must be the first step of a Pipeline, or the second after an ObservationWindow, but one appears at step $i; a stateful step fitted before the split would have seen the held-out test rows, leaking them into the fitted workflow"))
        elseif has_split(e)
            throw(ArgumentError("a TrainTestSplit step is nested inside a $(Base.typename(typeof(e)).wrapper) step of a Pipeline; the holdout must be the first step of the outermost Pipeline, where no step has yet touched the data"))
        end
        assert_window_step_position(e, i)
        return nothing
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Validate that each constraint step of a [`Pipeline`](@ref) resolves to one [routing target](@ref PIPELINE_ROUTING_TARGETS).

The check calls [`resolve_constraint_target`](@ref) on each constraint step. [`run_step`](@ref) makes the same call when the step runs, so three failures move from the fold loop to the constructor. The first is a family that computes nothing for the `constraints` slot. The second is a family that names several targets when the step names none. The third is a declared target that another family owns.

# Arguments

  - `ests`: The step estimators.

# Validation

  - The family of each constraint step declares at least one target, see [`pipe_constraint_targets`](@ref).
  - When the family declares several targets, the `target` of the [`PipelineStep`](@ref) names one of them.

# Returns

  - `nothing`.

# Related

  - [`resolve_constraint_target`](@ref)
  - [`pipe_constraint_targets`](@ref)
  - [`assert_routable`](@ref)
"""
function assert_constraint_targets(ests)::Nothing
    foreach_step(ests) do e, _
        est = isa(e, PipelineStep) ? e.est : e
        if isa(est, AbstractConstraintEstimator) && pipe_writes(e) === :constraints
            resolve_constraint_target(est, isa(e, PipelineStep) ? e.target : nothing)
        end
        return nothing
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Validate that each step of a [`Pipeline`](@ref) declares the slot and the target that the step writes when it runs.

[`run_step`](@ref) selects the method for a [`PipelineStep`](@ref) that wraps an estimator from the family of that estimator. So the family decides the slot that the step writes, and the `writes` field does not. An uncertainty-set step computes the halves that its `target` names, and it stops the fit when it has no such target. The constructor calls this check, so a wrong declaration stops the construction and not the first fold.

# Arguments

  - `ests`: The step estimators.

# Validation

  - An uncertainty-set estimator is wrapped in a `PipelineStep` whose `target` is `:mu`, `:sigma` or `:both`. Raises an `ArgumentError`.
  - A `PipelineStep` that wraps a preprocessing, prior, phylogeny, uncertainty-set, constraint, optimisation or allocation estimator declares the slot of that family in `writes`, see [`pipe_writes`](@ref). Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`PipelineStep`](@ref)
  - [`pipe_writes`](@ref)
  - [`run_step`](@ref)
  - [`assert_constraint_targets`](@ref)
"""
function assert_step_declarations(ests)::Nothing
    n = length(ests)
    families = Union{AbstractPricesPreprocessingEstimator,
                     AbstractReturnsPreprocessingEstimator, AbstractPriorEstimator,
                     AbstractPhylogenyEstimator, AbstractUncertaintySetEstimator,
                     AbstractConstraintEstimator, OptimisationEstimator, WeightsToShares}
    foreach_step(ests) do e, i
        est = isa(e, PipelineStep) ? e.est : e
        if isa(est, AbstractUncertaintySetEstimator)
            target = isa(e, PipelineStep) ? e.target : nothing
            @argcheck(target in (:mu, :sigma, :both),
                      ArgumentError("step $i of $n is a $(Base.typename(typeof(est)).wrapper) uncertainty-set step with target $(repr(target)); wrap it in a PipelineStep with target = :mu, :sigma or :both, which names the parameter the set bounds"))
        end
        if isa(e, PipelineStep) && isa(est, families)
            slot = pipe_writes(est)
            @argcheck(e.writes === slot,
                      ArgumentError("step $i of $n wraps a $(Base.typename(typeof(est)).wrapper) in a PipelineStep that declares writes = :$(e.writes), but the step writes the :$slot slot of its family when it runs; declare writes = :$slot"))
        end
        return nothing
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Validate that a nested [`Pipeline`](@ref) step changes no Data Slot that the outer pipeline does not receive.

A nested pipeline gives one slot to the outer Pipeline Context, the slot of its last step. Assume that a step inside it rewrites `:prices` or `:returns`, and that its last step writes a different slot. Then the outer pipeline receives a result for assets that its own Data Slot does not hold. The weights and the prior then describe two different universes, and a prediction fails at [`assert_universe_aligned`](@ref).

# Arguments

  - `ests`: The step estimators.

# Validation

  - A nested `Pipeline` whose last step writes a slot outside [`PIPELINE_DATA_SLOTS`](@ref) contains no step that writes a Data Slot. Raises an `ArgumentError`. Put such a step in the outer pipeline.

# Returns

  - `nothing`.

# Related

  - [`Pipeline`](@ref)
  - [`PIPELINE_DATA_SLOTS`](@ref)
  - [`pipe_writes`](@ref)
"""
function assert_nested_data_slots(ests)::Nothing
    n = length(ests)
    foreach_step(ests) do e, i
        p = isa(e, PipelineStep) ? e.est : e
        if !isa(p, Pipeline) || pipe_writes(p) in PIPELINE_DATA_SLOTS
            return nothing
        end
        foreach_step(p.steps) do s, _
            slot = pipe_writes(s)
            @argcheck(!(slot in PIPELINE_DATA_SLOTS),
                      ArgumentError("step $i of $n is a nested Pipeline that writes the :$(pipe_writes(p)) slot, and one of its steps rewrites the :$slot slot, which the outer pipeline never receives; the :$(pipe_writes(p)) result would describe other assets than the outer :$slot slot. Move the $(Base.typename(typeof(s)).wrapper) step into the outer pipeline"))
            return nothing
        end
        return nothing
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the [routing targets](@ref PIPELINE_ROUTING_TARGETS) of a step that are known before any step runs.

Two kinds of step have such targets. An uncertainty-set step declares the parameters that it bounds in the `target` field of its [`PipelineStep`](@ref). A constraint step takes its target from its family through [`pipe_constraint_targets`](@ref), or from the `target` field of its `PipelineStep` when the family names several. [`run_step`](@ref) resolves the target from the same declaration, so this function returns the target that the step writes.

Every other step returns an empty tuple. A callable step declares no family, and a precomputed result names its target only by its type.

# Arguments

  - `est`: A step estimator.

# Returns

  - `(:mu_ucs,)`, `(:sigma_ucs,)` or `(:mu_ucs, :sigma_ucs)` for a step that writes `:uncertainty` with the target `:mu`, `:sigma` or `:both`.
  - A tuple of one routing target for a constraint step.
  - `()` for every other step. This includes a callable step that writes `:uncertainty` with no such target.

# Related

  - [`assert_routable`](@ref)
  - [`pipe_constraint_targets`](@ref)
  - [`PIPELINE_ROUTING_TARGETS`](@ref)
"""
function pipe_required_targets(ps::PipelineStep)
    if pipe_writes(ps) === :uncertainty
        return if ps.target === :mu
            (:mu_ucs,)
        elseif ps.target === :sigma
            (:sigma_ucs,)
        elseif ps.target === :both
            (:mu_ucs, :sigma_ucs)
        else
            ()
        end
    end
    if isa(ps.est, AbstractConstraintEstimator) && pipe_writes(ps) === :constraints
        return (resolve_constraint_target(ps.est, ps.target),)
    end
    return ()
end
function pipe_required_targets(ce::AbstractConstraintEstimator)
    return (resolve_constraint_target(ce, nothing),)
end
pipe_required_targets(::Any) = ()
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse at construction a pipeline whose last optimiser cannot receive a target that an earlier step writes.

Without this check, [`inject_context`](@ref) finds a target that it cannot route when the optimisation step runs. Under [`cross_val_predict`](@ref), that is after the fold loop fitted every earlier step of the first fold. The check asks the optimiser through [`pipe_accepts`](@ref), so it follows the fields that the optimiser has.

The check is structural. It finds whether the optimiser family can receive the target, and not whether this configuration accepts the value. A [`JuMPOptimiser`](@ref) always accepts `:mu_ucs`, but one with a return estimator other than [`ArithmeticReturn`](@ref) fails at injection. [`pipe_route`](@ref) owns that condition.

# Algorithm

 1. Drop a last allocation step with [`optimisation_steps`](@ref). Read the optimiser `opt` of the last step with [`pipe_terminal_optimiser`](@ref). Stop when there is none. A [`TimeDependent`](@ref) schedule and a precomputed result have none, and the fold loop resolves them later.
 2. Read the targets of each earlier step with [`pipe_required_targets`](@ref).
 3. Check each target with [`pipe_accepts`](@ref).

# Arguments

  - `steps`: The step estimators, with the optimisation step last or before a last allocation step, see [`assert_terminal_order`](@ref).

# Validation

  - `pipe_accepts(opt, Val(target))` holds for each target of each earlier step. Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`pipe_required_targets`](@ref)
  - [`pipe_accepts`](@ref)
  - [`Pipeline`](@ref)
"""
function assert_routable(steps)::Nothing
    # The allocation step reads no routing target, so the checks read the steps before it.
    ests = optimisation_steps(steps)
    opt = pipe_terminal_optimiser(ests)
    if isnothing(opt)
        return nothing
    end
    n = length(ests)
    foreach_step(ests) do e, i
        if i == n
            return nothing
        end
        for target in pipe_required_targets(e)
            @argcheck(pipe_accepts(opt, Val(target)),
                      ArgumentError("step $i of $n writes the :$target target, which the terminal $(Base.typename(typeof(opt)).wrapper) cannot receive; a computed value that reaches no optimiser field would be silently dropped, so change the step's target, drop the step, or use an optimiser that accepts it"))
        end
        return nothing
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the first element of `xs` that repeats an earlier element.

The error for a repeated step name shows this element, and not the whole collection. Only the failure path of the [`Pipeline`](@ref) constructor calls this function.

# Arguments

  - `xs`: A collection of names.

# Returns

  - The first element that repeats an earlier one, or `nothing` when every element is unique.

# Related

  - [`Pipeline`](@ref)
"""
function first_duplicate(xs)
    if isempty(xs)
        return nothing
    end
    #! `typeof(first(xs))`, not `eltype(xs)`: over an abstract `Tuple{Vararg{String}}` the
    #! latter is inferred as `Union{}`, and JET reports the set's lookup.
    seen = Set{typeof(first(xs))}()
    for x in xs
        if x in seen
            return x
        end
        push!(seen, x)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Validate that each step of a [`Pipeline`](@ref) reads only slots that are filled, and makes stale no slot that an earlier step wrote.

The check walks the steps in order, through [`foreach_step`](@ref). `slots` holds the slot that each step writes, see [`pipe_writes`](@ref). [`last_slot_writer`](@ref) reads it to find the last earlier step that writes a slot, so the message can name that step.

# Arguments

  - `ests`: The step estimators.

# Validation

  - Each slot that a step reads, see [`pipe_reads`](@ref), is a Data Slot, see [`PIPELINE_DATA_SLOTS`](@ref), or the slot of an earlier step. Raises an `ArgumentError`.
  - No slot that the write of a step makes stale, see [`PIPELINE_INVALIDATES`](@ref), is the slot of an earlier step. Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`Pipeline`](@ref)
  - [`pipe_writes`](@ref)
  - [`pipe_reads`](@ref)
  - [`PIPELINE_INVALIDATES`](@ref)
"""
function assert_slot_order(ests)::Nothing
    slots = map_steps(pipe_writes, ests)
    foreach_step(ests) do e, k
        # `pipe_writes(e)` and not `slots[k]`: over a `Tuple` the type of `e` is known, so the
        # slot folds to a constant, and so does its entry of `PIPELINE_INVALIDATES`.
        slot = pipe_writes(e)
        for r in pipe_reads(e)
            @argcheck(r in PIPELINE_DATA_SLOTS || !isnothing(last_slot_writer(slots, r, k)),
                      ArgumentError("a $(Base.typename(typeof(e)).wrapper) step reads the :$r slot, which no earlier step writes and the pipeline input cannot fill"))
        end
        for inv in get(PIPELINE_INVALIDATES, slot, ())
            j = last_slot_writer(slots, inv, k)
            if !isnothing(j)
                w = Base.typename(typeof(ests[j])).wrapper
                throw(ArgumentError("a $(Base.typename(typeof(e)).wrapper) step writes the :$slot slot, invalidating the :$inv slot written by an earlier $w step; the stale :$inv result would no longer match the assets of the new :$slot data. Move the $(Base.typename(typeof(e)).wrapper) step before the $w step, or drop one of them."))
            end
        end
        return nothing
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the position of the last step before step `k` that writes the slot `s`.

[`assert_slot_order`](@ref) calls this function with the slot that each step writes, so it needs no set of the filled slots and no dictionary of the writers.

# Arguments

  - `slots`: The slot that each step writes, in step order, see [`pipe_writes`](@ref).
  - `s`: The slot to find.
  - `k`: The position of the step that reads `s` or makes it stale.

# Returns

  - `j::Union{Nothing, Int}`: The largest `j < k` with `slots[j] === s`, or `nothing` when no earlier step writes `s`.

# Related

  - [`assert_slot_order`](@ref)
"""
function last_slot_writer(slots, s::Symbol, k::Integer)
    for j in (k - 1):-1:1
        if slots[j] === s
            return j
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Runs an ordered list of steps as one end-to-end portfolio workflow.

The steps run from left to right over a [`PipelineContext`](@ref). A step is an ordinary estimator. It is a preprocessing, prior, phylogeny, uncertainty-set, constraint or optimisation estimator, a nested `Pipeline`, or a [`PipelineStep`](@ref) wrapper. [`pipe_writes`](@ref) and [`pipe_reads`](@ref) give the slots that the family of a step writes and reads. [`fit`](@ref) runs the steps in order, and the computed slots replace the configuration of the last optimiser, see [`inject_context`](@ref). When the pipeline has no step for a stage, the optimiser computes that value itself, so each stage is optional.

A last optimiser is optional too. A prior-only pipeline is valid, but a prediction needs weights. A [`WeightsToShares`](@ref) step after the optimiser turns its target weights into share counts at the last price of the `prices` slot. One `fit` then goes from price data to share counts. A bare finite allocator, such as a [`GreedyAllocation`](@ref), runs as that step.

# Algorithm

The keyword constructor runs these steps.

 1. Split each element of `steps` into its explicit name, or `nothing`, and its estimator, giving `explicit` and `ests`.
 2. Count the steps that write each slot, giving `counts`. The count includes the steps with an explicit name.
 3. Name each step, giving `names`. A step keeps its explicit name. A step whose slot no other step writes takes the slot name, such as `"prior"`. Every other step takes the slot name and its position among the steps of that slot, such as `"prices_1"` and `"prices_2"`.
 4. Call the positional constructor, which runs each check of `## Validation`.
 5. Log the warning of [`warn_raw_readers`](@ref) when it applies.

The positional constructor runs the checks, so a rebuild through [`rebuild_struct`](@ref) and a lens write through `Accessors.set` run them too. A lens write that changes the steps to an order that the keyword constructor refuses is refused. The keyword constructor alone logs the warning, so a rebuild at each online step does not log it again.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Pipeline(; steps::Union{Tuple, AbstractVector},
               cache::Option{<:AbstractPartialFitState} = nothing) -> Pipeline

Give the steps in the order of execution. Each element is a step estimator or a `"name" => estimator` pair.

The steps keep the form that you give, a `Tuple` or a vector, and the names and the fitted results of a [`PipelineResult`](@ref) take the same form, see [`steps_form`](@ref). The two forms give the same results. A `Tuple` compiles the methods of each pipeline for its own step types. A vector compiles them for its element type, which can cost less time to the first result when you build many pipelines. The positional constructor takes `names` and `steps` as a `Tuple` or a vector too.

## Validation

  - `!isempty(steps)`. Raises an `IsEmptyError`.
  - [`pipe_writes`](@ref) is defined for each step. Raises an `ArgumentError`.
  - A [`TrainTestSplit`](@ref) is the first step only, see [`assert_split_position`](@ref).
  - Each step declares the slot and the target that it writes, see [`assert_step_declarations`](@ref).
  - An optimisation step is the last step, or the step before an allocation step that is last, see [`assert_terminal_order`](@ref). It writes the `:opt` slot. The allocation step writes the `:allocation` slot, and no step runs after it.
  - A nested pipeline changes no Data Slot that the outer pipeline does not receive, see [`assert_nested_data_slots`](@ref).
  - Each constraint step resolves to one routing target, see [`assert_constraint_targets`](@ref).
  - The last optimiser can receive each target that an earlier step writes, see [`assert_routable`](@ref).
  - A prior step that states `x_src = ExcessSource()` does not feed an optimiser that tracks a [`DataBenchmarkTracking`](@ref), see [`assert_pipeline_data_benchmark`](@ref).
  - An earlier step writes each slot that a step reads, or the pipeline input fills it with `prices` or `returns`, see [`assert_slot_order`](@ref). Raises an `ArgumentError`.
  - No step writes a slot that makes stale a slot that an earlier step wrote, see [`PIPELINE_INVALIDATES`](@ref) and [`assert_slot_order`](@ref). A step that rewrites `:returns` after a prior, phylogeny, uncertainty or constraint step leaves that result on an old asset universe. Raises an `ArgumentError`.
  - The step names are unique. Raises an `ArgumentError`.

The steps whose values the last optimiser receives join the group of that optimiser. When a reader of the group states `x_src = ExcessSource()`, and a reader at `x_src = nothing` reads the raw returns data, the constructor logs one warning that names the path of that reader, see [`warn_raw_readers`](@ref) and [`pipeline_frames`](@ref). The pipeline then builds as configured. The group also decides the gap drop, as in a head: when a reader of the group states `ExcessSource()`, each step of the group and the optimiser read the returns data without the observations at which a vector benchmark has a gap, in batch and online, see [`pipeline_gap_sources`](@ref). Each reader still reads the frame that its own `x_src` states.

# Online form

A Pipeline takes the online step. [`partial_fit!`](@ref) runs the steps in order, and folds each block of observations through them into the **row owner**. The row owner is the prior step, or the optimiser step when the pipeline has no prior step. `fit(pipe)` with no data returns the fitted [`PipelineResult`](@ref). Each step before the row owner is one of three kinds.

  - A row-local step folds its rows and emits the transformed rows. [`PricesToReturns`](@ref), [`PriceGapFill`](@ref) with a [`CarriedPrice`](@ref), [`MissingDataFilter`](@ref) at `row_thr = 1`, and [`PriceJumpFilter`](@ref) are row-local.
  - A universe-only step folds nothing. An [`AbstractAssetSelector`](@ref) and the column filter of a `MissingDataFilter` are universe-only. `fit(pipe)` with no data fits such a step again over the rows of the row owner, and applies its universe as a view.
  - A window-valued step, and every other step that writes a Data Slot, stops the warm-up with an error that names it. `Online(pipe)` is the declared refit that accepts such a step.

A cap on the row owner alone, `Online(pe; max_history = w)`, is a window that counts the rows of the row owner. A row-local step before it folds a state across the front edge of that window, so the warm-up refuses that pair with an error that names it. The rolling window through a Pipeline is `Online(pipe; max_history = w)`, which fits every step again over the window. `cache` holds the Fold Context of the Pipeline when a prior step owns the rows, or the buffer of the input data that `Online(pipe)` seeds. It is `nothing` until a step writes one. See [`partial_fit!(pipe::Pipeline{<:Any, <:Any, <:Option{<:Union{PipelineBufferState, ReturnsBufferState}}}, data::Prices_RR)`](@ref) and [`fit(pipe::Pipeline)`](@ref).

# Examples

```jldoctest
julia> pipe = Pipeline(; steps = (PricesToReturns(), EmpiricalPrior(), EqualWeighted()));

julia> pipe.names
("returns", "prior", "opt")
```

# Related

  - [`AbstractPipelineEstimator`](@ref)
  - [`PipelineResult`](@ref)
  - [`PipelineStep`](@ref)
  - [`fit`](@ref)
"""
@concrete struct Pipeline <: AbstractPipelineEstimator
    """
    The name of each step, in the order of `steps`.
    """
    names
    """
    The step estimators, in the order of execution.
    """
    steps
    """
    $(field_dict[:pfcache])
    """
    cache
    function Pipeline(names::Union{Tuple{Vararg{String}}, AbstractVector{<:String}},
                      steps::Union{Tuple, AbstractVector},
                      cache::Option{<:AbstractPartialFitState} = nothing)
        @argcheck(!isempty(steps), IsEmptyError("steps cannot be empty"))
        @argcheck(length(names) == length(steps), DimensionMismatch)
        assert_split_position(steps)
        # A wrong `writes` declaration is named before the slot order that it misreads.
        assert_step_declarations(steps)
        assert_terminal_order(steps)
        assert_nested_data_slots(steps)
        assert_constraint_targets(steps)
        assert_routable(steps)
        assert_pipeline_data_benchmark(steps)
        assert_slot_order(steps)
        @argcheck(allunique(names),
                  ArgumentError("pipeline step names must be unique; the name $(repr(first_duplicate(names))) is repeated among the $(length(names)) steps"))
        return new{typeof(names), typeof(steps), typeof(cache)}(names, steps, cache)
    end
end
function Pipeline(; steps::Union{Tuple, AbstractVector},
                  cache::Option{<:AbstractPartialFitState} = nothing)::Pipeline
    # The steps keep the form that the user gave, a `Tuple` or a vector. A vector
    # takes the element type of its values (#1979).
    ests = map_steps(s -> isa(s, Pair) ? s.second : s, steps)
    explicit = Option{String}[isa(s, Pair) ? String(s.first) : nothing for s in steps]
    slots = Symbol[pipe_writes(e) for e in ests]
    counts = Dict{Symbol, Int}()
    for s in slots
        counts[s] = get(counts, s, 0) + 1
    end
    seen = Dict{Symbol, Int}()
    names = Vector{String}(undef, length(ests))
    for i in eachindex(ests)
        s = slots[i]
        seen[s] = get(seen, s, 0) + 1
        names[i] = if !isnothing(explicit[i])
            explicit[i]
        elseif counts[s] == 1
            string(s)
        else
            string(s, '_', seen[s])
        end
    end
    pipe = Pipeline(steps_form(ests, names), ests, cache)
    warn_raw_readers(pipe)
    return pipe
end
pipe_writes(p::Pipeline) = pipe_writes(p.steps[end])
# A window or a split reads no slot, because it cuts whichever data slot the input fills, so
# the slots that a pipeline reads are those of its first step that reads one.
function pipe_reads(p::Pipeline)
    for s in p.steps
        r = pipe_reads(s)
        if !isempty(r)
            return r
        end
    end
    return ()
end
step_prior(p::Pipeline) = step_prior(p.steps[end])
pipe_step_targets(p::Pipeline) = pipe_step_targets(p.steps[end])
"""
    group_frames(pipe::Pipeline) -> ReturnsFrames
    reader_frames(p::Pipeline, path::AbstractString, refit::Bool) -> ReturnsFrames

The frame walk of a [`Pipeline`](@ref).

A `Pipeline` joins the group of its last optimiser, see [`pipeline_frames`](@ref), and its constructor warns on that group with [`warn_raw_readers`](@ref). A nested `Pipeline` is a step of an outer one, and the outer optimiser receives the value of its last step, so it adds the frames of that step.

# Arguments

  - `pipe`, `p`: The pipeline.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of the group of `pipe`, or the frames of the last step of `p` at the path `"<path>.steps[n]"`.

# Related

  - [`pipeline_frames`](@ref)
  - [`group_frames`](@ref)
  - [`reader_frames`](@ref)
"""
function group_frames(pipe::Pipeline)
    return pipeline_frames(pipe.steps)
end
function reader_frames(p::Pipeline, path::AbstractString, refit::Bool)
    n = length(p.steps)
    return reader_frames(p.steps[n], string(join_path(path, :steps), "[", n, "]"), refit)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether a step is a [`TrainTestSplit`](@ref), or contains one.

The search enters each nested [`Pipeline`](@ref) and each [`PipelineStep`](@ref). A split inside a nested pipeline sees data that an outer step already changed, and the first position of the split exists to prevent that. The same search tells whether a whole pipeline has a Holdout Split, which the cross-validation functions check before they run.

# Returns

  - `true` for a `TrainTestSplit`, and for a `Pipeline` or a `PipelineStep` that contains one. `false` for every other step.

# Related

  - [`assert_split_position`](@ref)
  - [`assert_no_holdout`](@ref)
  - [`TrainTestSplit`](@ref)
"""
has_split(::Any)::Bool = false
has_split(::TrainTestSplit)::Bool = true
has_split(p::Pipeline) = any(has_split, p.steps)
has_split(ps::PipelineStep) = has_split(ps.est)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse a [`Pipeline`](@ref) that contains a [`TrainTestSplit`](@ref) in the cross-validation functions.

A Holdout Split and a cross-validation scheme are two methods of evaluation. The scheme sets the training and the test window of each fold. A split in the pipeline takes a second holdout from the training window of each fold, and keeps a test window that no function reads. So each fold loses training data without a message. One call uses one method of evaluation.

# Arguments

  - `pipe`: The pipeline.

# Validation

  - `!has_split(pipe)`. Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`TrainTestSplit`](@ref)
  - [`search_cross_validation`](@ref)
  - [`has_split`](@ref)
"""
function assert_no_holdout(pipe::Pipeline)::Nothing
    @argcheck(!has_split(pipe),
              ArgumentError("this Pipeline contains a TrainTestSplit step, so it cannot also be cross-validated: cross-validation already defines the train and test window of every fold, and the split would shave a second holdout off each fold's training data. Remove the TrainTestSplit step, or evaluate the pipeline with fit_predict instead of cross-validating it."))
    return nothing
end
"""
    port_opt_view(pipe::AbstractPipelineEstimator, i, args...; kwargs...)

Refuse an asset view of a [`Pipeline`](@ref), or of any other [`AbstractPipelineEstimator`](@ref).

A meta-optimiser such as [`NestedClustered`](@ref), [`Stacking`](@ref) or [`SubsetResampling`](@ref) takes a `port_opt_view` of its inner estimator to build a portfolio over a subset of the assets. The asset universe of a pipeline is fitted state, because a missing-data filter selects it from the training window. So an asset view before the fit has no defined meaning. A meta-optimiser cannot wrap a `Pipeline`, but it can be the optimisation step of one.

[`Blend`](@ref) is the one exception. It puts the weights of a member `Pipeline` on the assets of the call by name, so it needs no view of the member. See [`blend_member_view`](@ref).

# Validation

  - Each call raises an `ArgumentError`.

# Related

  - [`Pipeline`](@ref)
  - [`optimise`](@ref)
"""
function port_opt_view(::AbstractPipelineEstimator, args...; kwargs...)
    return throw(ArgumentError("a Pipeline cannot be sub-selected with port_opt_view: its asset universe is fitted state, so wrapping a Pipeline inside a meta-optimiser is unsupported. A meta-optimiser may be used as the optimisation step of a Pipeline instead."))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the fitted result of each step of a pipeline, the last Pipeline Context, and the weights that a prediction scores.

The context is a [`PipelineContext`](@ref). Its slots hold the computed data, prior, phylogeny, uncertainty sets, constraints, optimisation result and finite allocation result of the [`Pipeline`](@ref).

Read the result of a step by its name with `getindex`, as in `res["prior"]`, or by its position through the `results` field, as in `res.results[2]`. A name that no step has raises an `ArgumentError` that suggests the nearest name. An integer index keeps the length-1 container behaviour of the package, so `res[1] === res`. The `w` property returns the target weights of the optimisation result, `res.ctx.opt.w`, also when the pipeline allocates. It raises a [`PropertyPathError`](@ref) when the pipeline has no optimisation result. The allocation result of a [`WeightsToShares`](@ref) step is `res.ctx.allocation`, and its step name gives it too.

`mws` is the `mws` of the allocation step that ran, and `nothing` when no allocation step ran. [`predict`](@ref) scores the weights that [`weights_source_result`](@ref) reads under it: the realised weights of the allocation under [`RealisedWeights`](@ref), and the target weights otherwise.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PipelineResult(;
        names::Union{Tuple{Vararg{String}}, AbstractVector{<:String}},
        results::Union{Tuple, AbstractVector},
        ctx::PipelineContext,
        mws::Option{<:TargetW_RealisedW} = nothing
    ) -> PipelineResult

Keywords correspond to the struct's fields. [`fit`](@ref) builds the Result, and `Accessors.set` builds it again through this constructor.

# Related

  - [`Pipeline`](@ref)
  - [`AbstractPipelineResult`](@ref)
  - [`fit`](@ref)
"""
@concrete struct PipelineResult <: AbstractPipelineResult
    """
    The name of each step, in the order of `results`.
    """
    names
    """
    The fitted result of each step, in step order.
    """
    results
    """
    The last [`PipelineContext`](@ref).
    """
    ctx
    """
    The Weights Source of the weights that [`predict`](@ref) scores, the `mws` of the allocation step that ran, or `nothing` when no allocation step ran ([`TargetW_RealisedW`](@ref)).
    """
    mws
    function PipelineResult(names::Union{Tuple{Vararg{String}}, AbstractVector{<:String}},
                            results::Union{Tuple, AbstractVector}, ctx::PipelineContext,
                            mws::Option{<:TargetW_RealisedW} = nothing)
        return new{typeof(names), typeof(results), typeof(ctx), typeof(mws)}(names, results,
                                                                             ctx, mws)
    end
end
function PipelineResult(; names::Union{Tuple{Vararg{String}}, AbstractVector{<:String}},
                        results::Union{Tuple, AbstractVector}, ctx::PipelineContext,
                        mws::Option{<:TargetW_RealisedW} = nothing)::PipelineResult
    return PipelineResult(names, results, ctx, mws)
end
@forward_properties PipelineResult begin
    compute(w, ctx.opt.w; broadcast)
end
function Base.getindex(pr::PipelineResult, name::AbstractString)
    names = getfield(pr, :names)
    i = findfirst(==(name), names)
    @argcheck(!isnothing(i),
              ArgumentError("no pipeline step named $(repr(name)) among the $(length(names)) named steps" *
                            did_you_mean(name, names)))
    return getfield(pr, :results)[i]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the elements of the `constraints` slot as one iterable.

# Arguments

  - `x`: `nothing`, one [`AbstractConstraintResult`](@ref), or a vector of them.

# Returns

  - An iterable of constraint results. It is empty for `nothing`, and holds one element for one result.

# Related

  - [`constraint_targets`](@ref)
"""
constraint_results(::Nothing) = ()
constraint_results(c::AbstractConstraintResult) = (c,)
constraint_results(c::AbstractVector{<:AbstractConstraintResult}) = c
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the [routing target](@ref PIPELINE_ROUTING_TARGETS) that a constraint result names by its type alone, or `nothing`.

Five result types name one optimiser field each. A [`WeightBounds`](@ref) goes to `:wb`, a [`LinearConstraint`](@ref) to `:lcse`, a phylogeny constraint result to `:ple`, a [`ConcentrationLimit`](@ref) to `:conc`, and a [`RiskBudget`](@ref) to `:rkb`. Every other type returns `nothing`, and needs a target beside it, see [`TargetedConstraint`](@ref).

This function is the only part of the fan-out that the type decides. It also decides whether the value of a step needs a wrapper. [`add_constraint_result`](@ref) wraps a value only when the value cannot name its own target, so the `constraints` slot holds a bare result where it can.

# Arguments

  - `c`: A constraint result.

# Returns

  - `target::Union{Nothing, Symbol}`: One of [`PIPELINE_ROUTING_TARGETS`](@ref), or `nothing`.

# Related

  - [`constraint_target_of`](@ref)
  - [`TargetedConstraint`](@ref)
"""
implicit_constraint_target(::WeightBounds)::Symbol = :wb
implicit_constraint_target(::LinearConstraint)::Symbol = :lcse
implicit_constraint_target(::AbstractPhylogenyConstraintResult)::Symbol = :ple
implicit_constraint_target(::RiskBudget)::Symbol = :rkb
implicit_constraint_target(::ConcentrationLimit)::Symbol = :conc
implicit_constraint_target(::Any) = nothing
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the [routing target](@ref PIPELINE_ROUTING_TARGETS) that one element of the `constraints` slot goes to.

[`run_step`](@ref) pairs a value that its type cannot place with its target, and this function reads that target. [`implicit_constraint_target`](@ref) places every other element.

# Arguments

  - `c`: One element of the `constraints` slot.

# Validation

  - A [`Threshold`](@ref) without a target raises an `ArgumentError`. It names six optimiser fields, so its type cannot place it. The error names the declaration that places it.
  - A result of any other type that names no target raises an `ArgumentError`. The function refuses it here, before it reaches an optimiser.

# Returns

  - `target::Symbol`: One of [`PIPELINE_ROUTING_TARGETS`](@ref).

# Related

  - [`constraint_targets`](@ref)
  - [`implicit_constraint_target`](@ref)
  - [`constraint_value_of`](@ref)
  - [`TargetedConstraint`](@ref)
"""
function constraint_target_of(c)::Symbol
    target = implicit_constraint_target(c)
    if !isnothing(target)
        return target
    end
    return throw(ArgumentError("cannot route a $(Base.typename(typeof(c)).wrapper) constraint result into any optimiser; supported: WeightBounds, LinearConstraint, RiskBudget, phylogeny constraint results, and any value a constraint step paired with a routing target"))
end
function constraint_target_of(c::TargetedConstraint)::Symbol
    return c.target
end
function constraint_target_of(::Threshold)::Symbol
    return throw(ArgumentError("cannot route a Threshold constraint result on its own: it names $(length(PIPELINE_THRESHOLD_TARGETS)) optimiser fields, $PIPELINE_THRESHOLD_TARGETS, and the result does not say which is meant. Wrap the step in a PipelineStep with target = one of them, or pass the Threshold to the optimiser field directly."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the value that one element of the `constraints` slot delivers, without its routing wrapper.

# Arguments

  - `c`: One element of the `constraints` slot.

# Returns

  - The value to route.

# Related

  - [`constraint_target_of`](@ref)
  - [`TargetedConstraint`](@ref)
"""
constraint_value_of(c) = c
constraint_value_of(c::TargetedConstraint) = c.res
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Combine the values that reached one [accumulating](@ref PIPELINE_ACCUMULATING_TARGETS) routing target.

The default puts the values in a vector, in write order. Each field that holds one result per estimator reads this shape.

`:cte` is different. Its field takes a vector of [`CentralityConstraint`](@ref) estimators, and [`centrality_constraints`](@ref) appends every row of every estimator into one [`LinearConstraint`](@ref). So the values of separate steps merge through [`merge_linear_constraints`](@ref). Then *n* centrality steps in a [`Pipeline`](@ref) give the optimiser the value that one `cte` field with *n* estimators gives.

[`constraint_targets`](@ref) calls this function with more than one value only, because it unwraps a single value first.

# Arguments

  - `::Val{target}`: The routing target that the values reached.
  - `vals`: The values, in write order.

# Validation

  - For `:cte`, each value is a `LinearConstraint`. Raises an `ArgumentError`.

# Returns

  - The combined value.

# Related

  - [`constraint_targets`](@ref)
  - [`PIPELINE_ACCUMULATING_TARGETS`](@ref)
  - [`merge_linear_constraints`](@ref)
"""
function accumulate_constraint_values(::Val, vals)
    return identity.(vals)
end
function accumulate_constraint_values(::Val{:cte}, vals)
    @argcheck(all(v -> isa(v, LinearConstraint), vals),
              ArgumentError("every value routed to :cte must be a LinearConstraint so that separate steps can be merged into the single constraint the field holds, got $(unique(Base.typename(typeof(v)).wrapper for v in vals))"))
    return merge_linear_constraints(identity.(vals))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Split the `constraints` slot into [routing targets](@ref PIPELINE_ROUTING_TARGETS).

# Algorithm

 1. For each element `c` of the `constraints` slot, in write order, read its target with [`constraint_target_of`](@ref) and its value with [`constraint_value_of`](@ref).
 2. Collect the values of each target into its group, in write order. The groups follow the order of the first write to each target, and each group takes the element type of its values.
 3. Return the value itself for a group of one value. This is the scalar shape that the fields accept outside a pipeline. For a larger group, combine the values with [`accumulate_constraint_values`](@ref). It puts them in a vector in write order, or merges them into one constraint for `:cte`.

# Arguments

  - `cs`: The `constraints` slot.

# Validation

  - A second value for a target outside [`PIPELINE_ACCUMULATING_TARGETS`](@ref) raises an `ArgumentError`. Such a field holds one value, and the second value replaces the first without a message.

# Returns

  - A vector of `target => value` pairs, in the order of the first write to each target.

# Related

  - [`inject_context`](@ref)
  - [`constraint_results`](@ref)
  - [`constraint_target_of`](@ref)
  - [`accumulate_constraint_values`](@ref)
  - [`PIPELINE_ACCUMULATING_TARGETS`](@ref)
"""
function constraint_targets(cs)
    rs = constraint_results(cs)
    # The groups are built in parts, so each takes the element type of its values (#1979).
    targets = unique(constraint_target_of(c) for c in rs)
    groups = [[constraint_value_of(c) for c in rs if constraint_target_of(c) === t]
              for t in targets]
    for (t, g) in zip(targets, groups)
        @argcheck(isone(length(g)) || t in PIPELINE_ACCUMULATING_TARGETS,
                  ArgumentError("two constraint steps write the :$t routing target, which holds one value; the second would silently replace the first. Drop one of the steps, or combine them into the single value the field expects."))
    end
    return [t => (isone(length(g)) ? only(g) : accumulate_constraint_values(Val(t), g))
            for (t, g) in zip(targets, groups)]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Replace the configuration of an optimisation step with the computed slots of the Pipeline Context, immediately before the step runs.

This function is the pipeline half of the routing. It turns the slots into a flat sequence of [routing targets](@ref PIPELINE_ROUTING_TARGETS). To do this, it finds which halves of the uncertainty pair are present, which result types the `constraints` slot holds, and how many of each. Then it gives each target to [`pipe_route`](@ref), which finds the field that receives the target. The optimiser owns that choice, so a field rename is a local change.

[`unroutable_target`](@ref) handles a target that an optimiser has no field for. `:pe` and `:cle` pass without a change, and every other target raises an error. So a naive optimiser or a meta-optimiser accepts a computed prior that it can use, and refuses an uncertainty set that it cannot use.

# Algorithm

 1. Return `opt` unchanged when the `prior`, `phylogeny`, `uncertainty` and `constraints` slots are all `nothing`.
 2. Route the `prior` slot to `:pe`.
 3. Route the `phylogeny` slot to `:cle` when it is an [`AbstractClusteringResult`](@ref). A phylogeny result of another type has no `:cle` target, so this step skips it.
 4. Route the mean half of the `uncertainty` slot to `:mu_ucs`, and its covariance half to `:sigma_ucs`, when the half is present.
 5. Route each `target => value` pair of [`constraint_targets`](@ref) to its target.
 6. Return the rebuilt optimiser `opt′`.

# Arguments

  - `opt`: The optimisation step estimator.
  - `ctx`: The pipeline context.

# Returns

  - `opt′`: The estimator that runs. It is `opt` itself when no slot applies, and a rebuilt copy otherwise.

# Related

  - [`pipe_route`](@ref)
  - [`PIPELINE_ROUTING_TARGETS`](@ref)
  - [`constraint_targets`](@ref)
  - [`fit`](@ref)
"""
function inject_context(opt::OptimisationEstimator, ctx::PipelineContext)
    if !isnothing(ctx.prior)
        opt = pipe_route(opt, Val(:pe), ctx.prior)
    end
    #! A phylogeny result that is not a clustering structure has no :cle target; it reaches
    #! the optimiser as constraint results instead, so there is nothing to route here.
    if isa(ctx.phylogeny, AbstractClusteringResult)
        opt = pipe_route(opt, Val(:cle), ctx.phylogeny)
    end
    unc = ctx.uncertainty
    if !isnothing(unc)
        if !isnothing(unc.mu)
            opt = pipe_route(opt, Val(:mu_ucs), unc.mu)
        end
        if !isnothing(unc.sigma)
            opt = pipe_route(opt, Val(:sigma_ucs), unc.sigma)
        end
    end
    for (target, v) in constraint_targets(ctx.constraints)
        opt = pipe_route(opt, Val(target), v)
    end
    return opt
end
# A context that holds no prior, phylogeny, uncertainty set or constraint routes nothing.
function inject_context(opt::OptimisationEstimator,
                        ::PipelineContext{<:Any, <:Any, Nothing, Nothing, Nothing, Nothing})
    return opt
end
"""
    maybe_inject_step(est, ::PipelineContext) = est
    maybe_inject_step(opt::OptimisationEstimator, ctx::PipelineContext)
    maybe_inject_step(ps::PipelineStep{<:OptimisationEstimator}, ctx::PipelineContext)

Return the step that runs, with the Pipeline Context injected when the step is an optimiser.

A step that is not an optimiser runs unchanged. An optimiser takes the context through [`inject_context`](@ref). For a [`PipelineStep`](@ref) that wraps an optimiser, the function builds a new `PipelineStep` around the injected optimiser, with the same `reads`, `writes` and `target`.

# Arguments

  - `est`: A step estimator.
  - `opt`: An optimisation step estimator.
  - `ps`: A [`PipelineStep`](@ref). A `PipelineStep` that wraps no optimiser runs unchanged.
  - `ctx`: The pipeline context.

# Returns

  - `est`: The step estimator, unchanged.
  - `opt′`: The optimiser with the configuration that the context replaced.
  - `ps′`: The pipeline step with the injected optimiser.
"""
maybe_inject_step(est, ::PipelineContext) = est
function maybe_inject_step(opt::OptimisationEstimator, ctx::PipelineContext)
    return inject_context(opt, ctx)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Apply the injection rules to a precomputed optimisation result in the optimisation step.

The predict-only fold of a mixed [`TimeDependent`](@ref) schedule puts a result in the optimisation step. A result is solved, so it has no configuration to replace. It follows the rule of [`inject_context`](@ref) for an optimiser without a field for the target. The computed `prior` and `phylogeny` slots pass, because the result has its own. A computed uncertainty set or constraint must not disappear without a solve, so a populated `uncertainty` or `constraints` slot stops the fit.

# Arguments

  - `res`: The precomputed optimisation result.
  - `ctx`: The pipeline context.

# Validation

  - `isnothing(ctx.uncertainty)`. Raises an `ArgumentError`.
  - `isnothing(ctx.constraints)`. Raises an `ArgumentError`.

# Returns

  - `res`, unchanged.

# Related

  - [`inject_context`](@ref)
  - [`run_step`](@ref)
"""
function maybe_inject_step(res::NonFiniteAllocationOptimisationResult, ctx::PipelineContext)
    @argcheck(isnothing(ctx.uncertainty),
              ArgumentError("cannot route uncertainty sets into a $(Base.typename(typeof(res)).wrapper): a precomputed optimisation result is already solved, so a computed uncertainty set would be silently dropped"))
    @argcheck(isnothing(ctx.constraints),
              ArgumentError("cannot route constraint results into a $(Base.typename(typeof(res)).wrapper): a precomputed optimisation result is already solved, so computed constraints would be silently dropped"))
    return res
end
function maybe_inject_step(ps::PipelineStep{<:OptimisationEstimator}, ctx::PipelineContext)
    return rebuild_struct(ps, (; est = inject_context(ps.est, ctx)))
end
"""
    StatsAPI.fit(pipe::Pipeline, data::Prices_RR) -> PipelineResult

Fit a [`Pipeline`](@ref) on price data or returns data.

`fit` has no folds, so each [`TimeDependent`](@ref) schedule step resolves to its explicit `default`, see [`reset_time_dependent_estimator`](@ref). A schedule with no `default` raises a [`TimeDependentDefaultError`](@ref). Backtest such a pipeline with [`cross_val_predict`](@ref), whose folds resolve the schedule. Inside a fold loop the reset changes nothing, because the loop first replaces each schedule with its value for the fold.

# Algorithm

 1. Refuse returns data when the pipeline has an allocation step, with [`assert_allocation_input`](@ref).
 2. When the pipeline has a schedule step, reset each schedule to its `default`.
 3. Fill the slot of the input type, giving `ctx`. A [`PricesResult`](@ref) fills `prices`, and a [`ReturnsResult`](@ref) fills `returns`. So a pipeline for returns data has no price steps, because a price step raises an `IsNothingError` when the `prices` slot is empty.
 4. Find the source of the gap drop of each step with [`pipeline_gap_sources`](@ref). The steps whose values the last optimiser receives, and the optimiser, drop a gap of a vector benchmark when a reader of their group states `ExcessSource()`, as the readers of one head do.
 5. For each step in order, view the step at the assets of the `returns` slot with [`universe_step_view`](@ref). The view applies when a universe step before it cut the input universe. A value for each asset of the step is stated over the input universe, so the view keeps the values of the assets that survive. Then inject `ctx` into an optimisation step with [`maybe_inject_step`](@ref). Run the step with [`run_group_step`](@ref) under its source. It gives the fitted result of the step and the new `ctx`.
 6. Stop when the first step is an [`ObservationWindow`](@ref) that kept no row, see [`stops_pipeline`](@ref). Return the failed fit of [`empty_window_fit`](@ref).
 7. Return the step names, the fitted results in step order, the last `ctx` and the Weights Source as a [`PipelineResult`](@ref). [`pipeline_weights_source`](@ref) gives the Weights Source of the allocation step that ran.

# Arguments

  - `pipe`: The pipeline.
  - `data`: The input data, a [`PricesResult`](@ref) or a [`ReturnsResult`](@ref).

# Validation

  - A pipeline with an allocation step fits on price data, see [`assert_allocation_input`](@ref). Raises an `ArgumentError`.
  - A window that kept no row needs an optimisation step at the end of the pipeline, or before its allocation step. Raises an `IsEmptyError`, see [`empty_window_fit`](@ref).

# Returns

  - `res::PipelineResult`: The named fitted result of each step, and the last context. Its optimisation result is an [`OptimisationFailure`](@ref) when a window kept no row.

# Examples

```jldoctest
julia> X = TimeArray(Date(2020, 1, 1):Day(1):Date(2020, 1, 4),
                     [100.0 101.0; 102.0 103.0; 101.0 104.0; 103.0 102.0], [\"A\", \"B\"]);

julia> pipe = Pipeline(; steps = (PricesToReturns(), EmpiricalPrior(), EqualWeighted()));

julia> res = fit(pipe, PricesResult(; X = X));

julia> res.w
2-element Vector{Float64}:
 0.5
 0.5
```

# Related

  - [`Pipeline`](@ref)
  - [`PipelineResult`](@ref)
  - [`run_step`](@ref)
  - [`inject_context`](@ref)
"""
function StatsAPI.fit(pipe::Pipeline, data::Prices_RR)::PipelineResult
    assert_allocation_input(pipe, data)
    if is_time_dependent(pipe)
        pipe = reset_time_dependent_estimator(pipe)
    end
    ctx = if isa(data, AbstractPricesResult)
        PipelineContext(; prices = data)
    else
        PipelineContext(; returns = data)
    end
    # `Any` is the last resort (#1979): a `PipelineStep` that wraps a function fits to the
    # value that the function returns, which can have any type.
    fitted = Vector{Any}(undef, length(pipe.steps))
    gsrcs = pipeline_gap_sources(pipe.steps)
    nx0 = input_universe(data)
    for (i, est) in enumerate(pipe.steps)
        step = maybe_inject_step(universe_step_view(est, nx0, ctx), ctx)
        fitted[i], ctx = run_group_step(step, ctx, gsrcs[i])
        # Only a first step can stop the fit, so no later step pays the call (#2534).
        if i == 1 && stops_pipeline(fitted[i])
            return empty_window_fit(pipe, fitted, i, data)
        end
    end
    return PipelineResult(pipe.names, steps_form(pipe.steps, fitted), ctx,
                          pipeline_weights_source(pipe.steps, ctx))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Check that a test window and the training window come from the same ingestion.

The last weights use the asset axis of the training window. A test window with a different asset set, or with the same set from a different universe statement, misaligns the weights and the returns. This check reports that case with an error that names both universes. Without the check, the case shows as a dimension mismatch inside the risk calculation.

The check reads equality of `nx`, which checks the asset axis. [`check_asset_panel`](@ref) binds the asset axis of an [`AssetPanel`](@ref) to the `nx` of the result that holds it, so equality of `nx` also compares the axes of the panels. The check does not compare panel presence. The ingestion layer emits no panel for a window with no gap and no Panel Field, so a gapless training window and a gapped test window of one ingestion differ in panel presence.

Two other parts of the library hold the rest of the alignment. The ingestion layer fixes the asset axis before the split, and [`port_opt_view`](@ref) slices it. So each window of each fold carries every asset, and no policy of the layer drops a row or a column. An asset that is present in both windows and not investable in one is a Held Gap, which `filter_held_gaps` reads from the weights and the returns under the strictness policy.

Two cases remain, and the error message names both. The first is returns data built outside the ingestion layer. The second is a step of the caller that changes the asset set.

# Arguments

  - `res`: The fitted [`PipelineResult`](@ref).
  - `rd`: The returns of the test window, after the fitted steps.

# Validation

  - When the fitted context has no `returns` slot, the check passes.
  - `rd.nx == train.nx`, where `train` is the `returns` slot of the fitted context. Raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`predict(res::PipelineResult, data::AbstractPricesResult, window)`](@ref)
  - [`PriceIngestion`](@ref)
  - [`price_ingestion`](@ref)
  - [`AssetPanel`](@ref)
"""
function assert_universe_aligned(res::PipelineResult, rd::AbstractReturnsResult)::Nothing
    train = res.ctx.returns
    if isnothing(train)
        return nothing
    end
    @argcheck(rd.nx == train.nx,
              ArgumentError("the pipeline's fitted steps produced a test-window universe $(rd.nx) that differs from the training universe $(train.nx), so the weights and the test returns would not be aligned. The ingestion layer fixes the asset axis before the split, so this reaches two situations only: returns data built outside it, and a step of your own that changes the asset set. Build the returns data with price_ingestion(PriceIngestion(), X)."))
    return nothing
end
"""
    apply_fitted_step(fitted, data) -> data′

Apply one fitted step of a pipeline to a data window for a prediction.

A preprocessing step changes the window at its own data level. A price-level fitted object, an [`AbstractPricesPreprocessingResult`](@ref) or an [`AbstractPricesPreprocessingEstimator`](@ref), changes a price window. A returns-level fitted object changes a returns window. [`PricesToReturns`](@ref) converts a price window to returns.

A fitted object of the other data level returns the window unchanged. So a pipeline that was fitted on prices can predict on a returns window, and [`assert_universe_aligned`](@ref) then checks the asset axis of that window. The result of every other step, such as a prior, a phylogeny, an uncertainty set, a constraint or an optimisation result, returns the window unchanged. A nested [`PipelineResult`](@ref) applies its own steps with [`apply_fitted_steps`](@ref).

# Arguments

  - `fitted`: The fitted result of one step, from a [`PipelineResult`](@ref).
  - `data`: The data window, an [`AbstractPricesResult`](@ref) or an [`AbstractReturnsResult`](@ref).

# Returns

  - `data′`: The changed data window, or `data` itself.

# Related

  - [`apply_fitted_steps`](@ref)
  - [`apply_preprocessing`](@ref)
  - [`predict(res::PipelineResult, data::AbstractPricesResult, window)`](@ref)
"""
function apply_fitted_step(::Any, data::Prices_RR)
    return data
end
function apply_fitted_step(f::Union{AbstractPricesPreprocessingResult,
                                    AbstractPricesPreprocessingEstimator, PricesToReturns},
                           pr::AbstractPricesResult)
    return apply_preprocessing(f, pr)
end
function apply_fitted_step(::Union{AbstractPricesPreprocessingResult,
                                   AbstractPricesPreprocessingEstimator, PricesToReturns},
                           rd::AbstractReturnsResult)
    return rd
end
function apply_fitted_step(f::Union{AbstractReturnsPreprocessingResult,
                                    AbstractReturnsPreprocessingEstimator},
                           rd::AbstractReturnsResult)
    return apply_preprocessing(f, rd)
end
function apply_fitted_step(::Union{AbstractReturnsPreprocessingResult,
                                   AbstractReturnsPreprocessingEstimator},
                           pr::AbstractPricesResult)
    return pr
end
function apply_fitted_step(f::PipelineResult, data::Prices_RR)
    return apply_fitted_steps(f.results, data)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Apply the fitted steps of a pipeline to a data window, in step order.

# Algorithm

 1. For each fitted result `f` in `results`, in step order, replace `data` with `apply_fitted_step(f, data)`, see [`apply_fitted_step`](@ref).
 2. Return the last `data`.

# Arguments

  - `results`: The fitted result of each step, from a [`PipelineResult`](@ref).
  - `data`: The data window.

# Returns

  - `data′`: The changed data window. It is returns data when the steps include a [`PricesToReturns`](@ref) step.

# Related

  - [`apply_fitted_step`](@ref)
  - [`predict(res::PipelineResult, data::AbstractPricesResult, window)`](@ref)
"""
function apply_fitted_steps(results::Union{Tuple, AbstractVector}, data::Prices_RR)
    for f in results
        data = apply_fitted_step(f, data)
    end
    return data
end
"""
    predict(res::PipelineResult, data::AbstractPricesResult,
                          test_idx = Colon(), cols = Colon()) -> PredictionResult

    predict(res::PipelineResult, data::AbstractPricesResult,
                          test_idxs::VecVecInt, cols = Colon()) -> Vector{<:PredictionResult}

    predict(res::PipelineResult, data::AbstractReturnsResult,
                          test_idx = Colon(), cols = Colon()) -> PredictionResult

    predict(res::PipelineResult, data::AbstractReturnsResult,
                          test_idxs::VecVecInt, cols = Colon()) -> Vector{<:PredictionResult}

Apply a fitted pipeline to a new data window, and return the [`PredictionResult`](@ref) that the weight-level functions read.

`test_idx` selects the rows of the window, and `cols` selects its asset columns. The fitted preprocessing steps change the window in step order. They use the universe, the imputation parameters and the returns conversion of the training window, so no statistic of the test window changes the window. The weight-level `predict` then reads the window, so the scorers and the risk measures apply without a change.

A vector of index vectors predicts on each window and returns one result per window. The cross-validation functions read this shape.

# Algorithm

 1. Read the optimisation result `opt` whose weights the prediction scores, with [`weights_source_result`](@ref). It is the optimisation result of the pipeline, with the realised weights of its finite allocation when the allocation step states [`RealisedWeights`](@ref).
 2. Take the rows `test_idx` and the columns `cols` of `data` with [`port_opt_view`](@ref), giving the window. Returns data with `:` for both is the window as it is.
 3. Apply the fitted steps to the window with [`apply_fitted_steps`](@ref), giving `rd`. For price data, check that `rd` is returns data.
 4. Check the asset axis of `rd` with [`assert_universe_aligned`](@ref).
 5. Return `predict(opt, rd)`, with the keyword arguments. For returns data, apply the steps with [`apply_fitted_steps_keeping`](@ref) in step 3, and record `test_idx` on the prediction with [`pipeline_fold_prediction`](@ref) when every step keeps the observations, see [`keeps_observations`](@ref). Price data records no rows, because [`PricesToReturns`](@ref) drops the first price row, so the positions of the returns are not those of `test_idx`. Price data carries timestamps, and the timestamps name the rows instead.

# Arguments

  - `res`: The fitted [`PipelineResult`](@ref).
  - `data`: Price data or returns data that contains the window, a [`PricesResult`](@ref) or a [`ReturnsResult`](@ref).
  - `test_idx`: The rows of `data` in the window, as integer indices or `:` for all rows. Price data also takes a vector of timestamps.
  - `test_idxs`: Several such windows, as a vector of index vectors.
  - `cols`: The columns of `data` in the window, as integer indices or `:` for all assets. The columns must give the training universe. So a subset of the columns needs a fit on the same subset, as `fit_and_predict(pipe, data, train_idx, test_idx, cols)` does.

# Keyword Arguments

  - `wd`, `hwd`, `fa`, `store_weight_path`, `strict`, `w_prev`: The keywords of [`predict(res::NonFiniteAllocationOptimisationResult, rd::ReturnsResult)`](@ref), passed on.

# Validation

  - `!isnothing(res.ctx.opt)`. Raises an `IsNothingError`.
  - For price data, the fitted steps convert the window to returns, so the pipeline contains a [`PricesToReturns`](@ref) step. Raises an `ArgumentError`.
  - The window passes [`assert_universe_aligned`](@ref).

# Returns

  - `pred::PredictionResult`: The weight-level prediction on the changed window, or one such result per window when several are given.

# Related

  - [`PipelineResult`](@ref)
  - [`apply_fitted_steps`](@ref)
  - [`port_opt_view`](@ref)
  - [`predict(res::NonFiniteAllocationOptimisationResult, rd::ReturnsResult)`](@ref)
"""
function StatsAPI.predict(res::PipelineResult, data::AbstractPricesResult,
                          test_idx = Colon(), cols = Colon();
                          wd::Option{<:AbstractWeightDrift} = nothing,
                          hwd::Option{<:AbstractWeightDrift} = wd,
                          fa::Option{<:AbstractFeeAmortisation} = nothing,
                          store_weight_path::Bool = false, strict::Bool = false,
                          w_prev::Option{<:VecNum_VecVecNum} = nothing)
    @argcheck(!isnothing(res.ctx.opt),
              IsNothingError("the pipeline produced no optimisation result; add a terminal optimisation step before predicting"))
    opt = weights_source_result(res)
    pr = port_opt_view(data, test_idx, cols)
    rd = apply_fitted_steps(res.results, pr)
    @argcheck(isa(rd, AbstractReturnsResult),
              ArgumentError("the pipeline's fitted steps do not convert price-level data to returns; predicting on a $(Base.typename(typeof(data)).wrapper) requires a PricesToReturns step"))
    assert_universe_aligned(res, rd)
    return StatsAPI.predict(opt, rd; wd = wd, hwd = hwd, fa = fa,
                            store_weight_path = store_weight_path, strict = strict,
                            w_prev = w_prev)
end
function StatsAPI.predict(res::PipelineResult, data::AbstractPricesResult,
                          test_idxs::VecVecInt, cols = Colon(); kwargs...)
    return [StatsAPI.predict(res, data, test_idx, cols; kwargs...)
            for test_idx in test_idxs]
end
function StatsAPI.predict(res::PipelineResult, data::AbstractReturnsResult,
                          test_idx = Colon(), cols = Colon();
                          wd::Option{<:AbstractWeightDrift} = nothing,
                          hwd::Option{<:AbstractWeightDrift} = wd,
                          fa::Option{<:AbstractFeeAmortisation} = nothing,
                          store_weight_path::Bool = false, strict::Bool = false,
                          w_prev::Option{<:VecNum_VecVecNum} = nothing)
    @argcheck(!isnothing(res.ctx.opt),
              IsNothingError("the pipeline produced no optimisation result; add a terminal optimisation step before predicting"))
    opt = weights_source_result(res)
    rd = if isa(test_idx, Colon) && isa(cols, Colon)
        data
    else
        port_opt_view(data, test_idx, cols)
    end
    rd, kept = apply_fitted_steps_keeping(res.results, rd)
    assert_universe_aligned(res, rd)
    pred = StatsAPI.predict(opt, rd; wd = wd, hwd = hwd, fa = fa,
                            store_weight_path = store_weight_path, strict = strict,
                            w_prev = w_prev)
    return pipeline_fold_prediction(pred, test_idx, kept)
end
function StatsAPI.predict(res::PipelineResult, data::AbstractReturnsResult,
                          test_idxs::VecVecInt, cols = Colon(); kwargs...)
    return [StatsAPI.predict(res, data, test_idx, cols; kwargs...)
            for test_idx in test_idxs]
end
function fit_and_predict(res::AbstractPipelineResult, data::Prices_RR, ::Option{<:VecInt},
                         test_idx::VecInt_VecVecInt, cols = :; kwargs...)
    return StatsAPI.predict(res, data, test_idx, cols; kwargs...)
end
function fit_and_predict(pipe::AbstractPipelineEstimator, data::Prices_RR,
                         train_idx::Option{<:VecInt}, test_idx::VecInt_VecVecInt, cols = :;
                         kwargs...)
    res = pipeline_fold_fit(pipe, data, train_idx, cols)
    return StatsAPI.predict(res, data, test_idx, cols; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the test window that the [`TrainTestSplit`](@ref) step of a fitted pipeline keeps, or `nothing` when the pipeline has no split.

The function reads the steps of the outer pipeline only. [`assert_split_position`](@ref) keeps a split there.

# Arguments

  - `res`: The fitted [`PipelineResult`](@ref).

# Returns

  - The `test` window of the [`TrainTestSplitResult`](@ref), or `nothing`.

# Related

  - [`fit_predict`](@ref)
  - [`TrainTestSplitResult`](@ref)
"""
function holdout_window(res::PipelineResult)
    i = findfirst(r -> isa(r, TrainTestSplitResult), getfield(res, :results))
    return isnothing(i) ? nothing : getfield(res, :results)[i].test
end
"""
    fit_predict(pipe::Pipeline, data::Prices_RR) -> PredictionResult

Fit a pipeline on `data`, and predict with it at once.

When the pipeline has a [`TrainTestSplit`](@ref) step, the prediction uses the test window of the split, which no fitted step saw. The split is the first step, or the second step after an [`ObservationWindow`](@ref), whose rows the split cuts. Otherwise the prediction uses `data` itself, in sample. So one call with a split fits on the training rows and scores on the test rows.

# Algorithm

 1. Fit `pipe` on `data` with [`fit`](@ref), giving `res`.
 2. Read the test window of the split with [`holdout_window`](@ref), giving `test`.
 3. Predict with `res` on `test`, or on `data` when `test` is `nothing`.

# Arguments

  - `pipe`: The pipeline.
  - `data::Prices_RR`: Price data or returns data.

# Returns

  - `pred::PredictionResult`: The prediction on the test window when the pipeline has a split, and on `data` otherwise.

# Related

  - [`predict(res::PipelineResult, data::Prices_RR)`](@ref)
  - [`Pipeline`](@ref)
  - [`TrainTestSplit`](@ref)
  - [`PredictionResult`](@ref)
"""
function fit_predict(pipe::Pipeline, data::Prices_RR)
    res = StatsAPI.fit(pipe, data)
    test = holdout_window(res)
    return StatsAPI.predict(res, isnothing(test) ? data : test)
end
function run_step(p::Pipeline, ctx::PipelineContext, ::Option{PipelineStep} = nothing)
    data = if :prices in pipe_reads(p)
        require_slot(ctx, :prices, p)
        ctx.prices
    else
        require_slot(ctx, :returns, p)
        ctx.returns
    end
    res = StatsAPI.fit(p, data)
    slot = pipe_writes(p)
    return res, set_slot(ctx, slot, getproperty(getfield(res, :ctx), slot))
end
function optimise(::AbstractPipelineEstimator, args...; kwargs...)
    return throw(ArgumentError("a Pipeline is a workflow, not an OptimisationEstimator: fit it with fit(pipeline, data). Wrapping a Pipeline inside a meta-optimiser is not supported, except as a member of a Blend, which fits it on the data that it reads."))
end

export Pipeline, PipelineResult
public has_split, assert_no_holdout, assert_split_position, holdout_window
