"""
    pipe_writes(o::Online) = pipe_writes(o.est)
    pipe_reads(o::Online) = pipe_reads(o.est)

An [`Online`](@ref) step writes and reads the slots of the estimator that it wraps.

`Online(EmpiricalPrior(); max_history = w)` is a prior step whose window is capped. The warm-up of the online arm resolves it to a plain prior that carries a buffer.

# Related

  - [`Online`](@ref)
  - [`pipe_writes`](@ref)
  - [`update_online_estimator(p::Pipeline)`](@ref)
"""
pipe_writes(o::Online) = pipe_writes(o.est)
pipe_reads(o::Online) = pipe_reads(o.est)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses an [`Online`](@ref) step that reaches a fit with no folds, with an error that names it.

The warm-up of the online arm resolves a wrapper, and `fit(pipe, data)` runs no warm-up. A wrapper that reaches it has no buffer to seed and no step to fold. A fit of the wrapped estimator as a plain one would return a batch answer under an online declaration, so the method refuses the step instead.

# Validation

  - The method always throws an `ArgumentError`. The message names the wrapped estimator and the two ways out: an Online Scheme, or the plain estimator.

# Related

  - [`run_step`](@ref)
  - [`Online`](@ref)
  - [`update_online_estimator`](@ref)
"""
function run_step(o::Online, ::PipelineContext, ::Option{PipelineStep} = nothing)
    return throw(ArgumentError("an `Online($(typeof(o.est).name.name))` step is a declaration the online arm of the fold loop resolves at its warm-up, and `fit(pipe, data)` has none: run the pipeline through an Online Scheme (`OnlineIndexWalkForward` or `OnlineDateWalkForward`), or hand the step the plain estimator."))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds every block of observations that `Online(pipe)` folds, concatenated, so `fit(pipe)` with no data is a batch fit over them.

This state is the declared refit of a [`Pipeline`](@ref), and no step folds under it. The buffer holds the input of the pipeline as the caller gave it, at the price level or at the returns level, and `fit(pipe)` runs `fit(pipe, data)` over the buffer. So `fit(pipe)` with no data is exact for every configuration, at the cost of a batch fit. With a cap the buffer keeps the last `max_history` rows, and the run equals the rolling batch walk-forward.

The type of the state in `pipe.cache` selects the route. A [`ReturnsBufferState`](@ref) is the Fold Context of the fold route, and a `PipelineBufferState` is the refit route.

`Online(blend)` seeds the same state in the `cache` of a [`Blend`](@ref), with its returns as the input. The type selects the refit of the `Blend` in the same way.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PipelineBufferState(; data::Option{<:Prices_RR} = nothing, max_history::Option{<:Integer} = nothing)

## Validation

  - `max_history > 0` when it is not `nothing`. A `DomainError` is thrown otherwise.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`Online`](@ref)
  - [`vcat_observations`](@ref)
  - [`partial_fit!(pipe::Pipeline{<:Any, <:Any, <:Option{<:Union{PipelineBufferState, ReturnsBufferState}}}, data::Prices_RR)`](@ref)
"""
@concrete struct PipelineBufferState <: AbstractPartialFitState
    """
    The observations folded so far, as one `PricesResult` or `ReturnsResult` at the pipeline's input level, or `nothing` before the first block.
    """
    data
    """
    $(field_dict[:pf_max_history])
    """
    max_history
    function PipelineBufferState(data::Option{<:Prices_RR}, max_history::Option{<:Integer})
        if !isnothing(max_history)
            @argcheck(max_history > 0,
                      DomainError(max_history,
                                  "max_history is the number of observations the buffer keeps, so it must be positive. Pass `nothing`, the default, to keep every observation folded."))
        end
        return new{typeof(data), typeof(max_history)}(data, max_history)
    end
end
function PipelineBufferState(; data::Option{<:Prices_RR} = nothing,
                             max_history::Option{<:Integer} = nothing)::PipelineBufferState
    return PipelineBufferState(data, max_history)
end
"""
    partial_fit!(state::PipelineBufferState, data::Prices_RR) -> PipelineBufferState
    partial_fit!(state::PipelineBufferState, ::Nothing) -> PipelineBufferState

Appends a block of observations to a [`PipelineBufferState`](@ref), and drops the oldest rows past the cap.

The state is immutable, so the method returns a new state and leaves `state` as it was. A `data` of `nothing` holds no row, so that method returns `state` itself. [`merge_states`](@ref) passes the data of a second state, which is `nothing` before its first block.

# Algorithm

 1. Concatenate the held data and `data` by rows through [`vcat_observations`](@ref), giving `held`. When the state holds no data yet, `held` is `data`.
 2. Count the rows of `held`, giving `n`.
 3. When `max_history` is set and `n > max_history`, view the last `max_history` rows of `held`.
 4. Return a new state that holds `held` and carries the same cap.

# Validation

  - Everything [`vcat_observations`](@ref) refuses.

# Related

  - [`PipelineBufferState`](@ref)
  - [`vcat_observations`](@ref)
"""
function partial_fit!(state::PipelineBufferState, data::Prices_RR)
    held = isnothing(state.data) ? data : vcat_observations(state.data, data)
    n = data_row_count(held)
    if !isnothing(state.max_history) && n > state.max_history
        held = port_opt_view(held, (n - state.max_history + 1):n, :)
    end
    return PipelineBufferState(; data = held, max_history = state.max_history)
end
function partial_fit!(state::PipelineBufferState, ::Nothing)
    return state
end
function merge_states(a::PipelineBufferState, b::PipelineBufferState)
    @argcheck(isequal(a.max_history, b.max_history),
              ArgumentError("two PipelineBufferStates merge under one cap; got $(a.max_history) and $(b.max_history)"))
    return partial_fit!(a, b.data)
end
function Base.copy(x::PipelineBufferState)
    return PipelineBufferState(x.data, x.max_history)
end
function port_opt_view(x::PipelineBufferState, i, args...)
    data = isnothing(x.data) ? nothing : port_opt_view(x.data, :, i)
    return PipelineBufferState(; data = data, max_history = x.max_history)
end
function online_state_seed(::Pipeline, max_history::Option{<:Integer})
    return PipelineBufferState(; max_history = max_history)
end
"""
    rebuild_struct(p::Pipeline, repl::NamedTuple)

Rebuilds a [`Pipeline`](@ref) with the fields in `repl` replaced, through the positional constructor.

The keyword constructor derives the names from the steps. A rebuild that seeds a state must keep the names as they are, and only the positional constructor takes them as given.

# Related

  - [`rebuild_struct`](@ref)
  - [`Online`](@ref)
"""
function rebuild_struct(p::Pipeline, repl::NamedTuple)
    return Pipeline(get(repl, :names, p.names), get(repl, :steps, p.steps),
                    get(repl, :cache, p.cache))
end
"""
    step_estimator(step)

Returns the estimator that a [`Pipeline`](@ref) step stands for, unwrapped from a [`PipelineStep`](@ref) and from an [`Online`](@ref) declaration.

The online step classifies each step by this estimator. A callable step comes back as it is.

# Related

  - [`rewrap_step`](@ref)
  - [`pipeline_row_owner`](@ref)
"""
step_estimator(step) = step
step_estimator(ps::PipelineStep) = step_estimator(ps.est)
step_estimator(o::Online) = step_estimator(o.est)
"""
    step_declaration(step)

Returns what a [`Pipeline`](@ref) step declares, unwrapped from a [`PipelineStep`](@ref) and not from an [`Online`](@ref) declaration.

The entry check of the row owner reads it, because `Online(est)` and `est` fold in different ways. `Online(blend)` is the refit of a [`Blend`](@ref), under which no member folds.

# Related

  - [`step_estimator`](@ref)
  - [`assert_online_owner`](@ref)
"""
step_declaration(step) = step
step_declaration(ps::PipelineStep) = step_declaration(ps.est)
"""
    rewrap_step(step, est)

Puts a folded estimator back in the wrapper that its step came in.

A [`PipelineStep`](@ref) keeps its reads, its writes and its target, and a bare step is the estimator itself. An [`Online`](@ref) wrapper never comes back, because the warm-up resolved it before the first fold.

# Related

  - [`step_estimator`](@ref)
"""
rewrap_step(::Any, est) = est
function rewrap_step(ps::PipelineStep, est)
    return rebuild_struct(ps, (; est = est))
end
"""
    is_data_step(step) -> Bool

Answers whether a [`Pipeline`](@ref) step writes a data slot, `:prices` or `:returns`.

A data step changes the rows that the row owner folds.

# Related

  - [`pipeline_row_owner`](@ref)
  - [`assert_online_entry(p::Pipeline)`](@ref)
"""
is_data_step(step) = pipe_writes(step) in PIPELINE_DATA_SLOTS
"""
    is_universe_step(est) -> Bool

Answers whether a data step is universe-only.

A universe-only step folds nothing. In `fit(pipe)` with no data its batch verb runs over the rows of the row owner, and the call applies its universe as a view. The asset selectors are universe-only, and every other step answers `false`.

# Related

  - [`AbstractAssetSelector`](@ref)
  - [`partial_fit!(pipe::Pipeline{<:Any, <:Any, <:Option{<:Union{PipelineBufferState, ReturnsBufferState}}}, data::Prices_RR)`](@ref)
"""
is_universe_step(::Any)::Bool = false
is_universe_step(::AbstractAssetSelector)::Bool = true
"""
    is_row_owner(est) -> Bool

Answers whether a step can own the rows of the online step of a [`Pipeline`](@ref).

A prior estimator can, and so can an optimisation step of any form, a schedule included. A schedule answers `true`, and the fold loop puts the entry of the fold in its place before the step folds, see [`swap_step_schedules`](@ref).

# Related

  - [`pipeline_row_owner`](@ref)
"""
is_row_owner(::Any)::Bool = false
is_row_owner(::AbstractPriorEstimator)::Bool = true
is_row_owner(::Union{OptE_Opt, TD_OptE_Opt})::Bool = true
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds the index of the row owner of a [`Pipeline`](@ref), or answers `0` when the pipeline has none.

A prior step owns the rows when one exists, because [`inject_context`](@ref) replaces the `pe` of the optimiser with it, and the prior of the optimiser is never fitted. Without a prior step, the optimisation step owns the rows. It then takes the online step itself, and it keeps its own Fold Context. The Pipeline keeps the context of a [`PreviousWeights`](@ref) and of an [`OnlinePortfolioSelection`](@ref) head, which keep no returns data. A pipeline with neither has nothing to fold the rows into.

# Algorithm

 1. Find the first step whose estimator ([`step_estimator`](@ref)) is a prior, giving `k`. Return `k` when it exists.
 2. Otherwise find the first step whose estimator is a row owner ([`is_row_owner`](@ref)), giving `k`. Return `k`, or `0` when no step is one.

# Related

  - [`is_row_owner`](@ref)
  - [`partial_fit!(pipe::Pipeline{<:Any, <:Any, <:Option{<:Union{PipelineBufferState, ReturnsBufferState}}}, data::Prices_RR)`](@ref)
"""
function pipeline_row_owner(p::Pipeline)
    k = findfirst(step -> isa(step_estimator(step), AbstractPriorEstimator), p.steps)
    if !isnothing(k)
        return k
    end
    k = findfirst(step -> is_row_owner(step_estimator(step)), p.steps)
    return isnothing(k) ? 0 : k
end
"""
    online_entry_state(p::Pipeline)

Names the first state that a [`Pipeline`](@ref) carries at the entry of the online arm of the fold loop, or answers `nothing`.

The answer is `"cache"` when the pipeline holds a state of its own. Otherwise the method walks the steps in order, and answers the path of the first state under a step, prefixed with the name of the step.

# Related

  - [`online_entry_state`](@ref)
  - [`assert_online_entry(p::Pipeline)`](@ref)
"""
function online_entry_state(::Pipeline)
    return "cache"
end
function online_entry_state(p::Pipeline{<:Any, <:Any, Nothing})
    for (name, step) in zip(p.names, p.steps)
        path = online_entry_state(step_estimator(step))
        if !isnothing(path)
            return string(name, ".", path)
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Names the first [`Online`](@ref) declaration under the steps of a [`Pipeline`](@ref), prefixed with the name of the step, or answers `nothing`.

Two refusals read this walk. Under `Online(pipe)` no member folds, so a wrapper below the root has no fold to seed and its cap would have no effect, and [`assert_online_entry`](@ref) refuses it with an error that names it. On the fold route the warm-up resolves every wrapper, so the fold refuses a wrapper that it still meets.

The fold passes [`fold_step_declaration`](@ref) as `declaration`, which takes out of a step the schedules whose wrappers another part of the run resolves. The walk still reads each other field of the step.

# Related

  - [`assert_online_entry(o::Online{<:Pipeline})`](@ref)
  - [`step_online_member`](@ref)
"""
function pipeline_online_member(p::Pipeline, declaration = (i, step) -> step)
    for (i, (name, step)) in enumerate(zip(p.names, p.steps))
        path = step_online_member(declaration(i, step))
        if !isnothing(path)
            return isempty(path) ? string(name) : string(name, ".", path)
        end
    end
    return nothing
end
function resolve_step_schedules(f, p::Pipeline)
    k = pipeline_row_owner(p)
    if iszero(k)
        return p, ()
    end
    step = p.steps[k]
    est, entries = resolve_step_schedules(f, step_declaration(step))
    if isempty(entries)
        return p, ()
    end
    # A `PipelineStep` cannot hold a precomputed result, so the bare result takes its place,
    # and the entry check then refuses it by the name of the step.
    step = isa(est, AbstractOptimisationResult) ? est : rewrap_step(step, est)
    return rebuild_step_estimator(f, p, (; steps = replace_step(p.steps, step, k))), entries
end
"""
    step_online_member(step)

Names the first [`Online`](@ref) declaration that one [`Pipeline`](@ref) step carries, relative to the step.

The answer is `""` when the step is itself a wrapper, and the dotted path of the wrapper when the estimator of the step holds one at any depth ([`online_wrapper_path`](@ref)). Otherwise it is `nothing`. A [`PipelineStep`](@ref) answers for its estimator, and a nested `Pipeline` answers through [`pipeline_online_member`](@ref). The walk goes to every depth because the warm-up does too. [`update_online_estimator`](@ref) resolves a wrapper under the prior of an optimiser, and under the inner prior of a prior that holds one.

# Related

  - [`pipeline_online_member`](@ref)
  - [`online_wrapper_path`](@ref)
"""
step_online_member(step) = online_wrapper_path(step)
step_online_member(ps::PipelineStep) = step_online_member(ps.est)
step_online_member(p::Pipeline) = pipeline_online_member(p)
"""
    step_online_cap(step)

Reads the first `max_history` that an [`Online`](@ref) declaration of one [`Pipeline`](@ref) step carries, or answers `nothing` when no wrapper of the step carries a cap.

The refusal of a capped owner on the fold route reads this cap. A cap on the owner is a window counted in the rows of the owner, and a row-local step before the owner folds a state across the front edge of that window. The walk goes to every depth, as [`step_online_member`](@ref) does, so a cap on the inner prior of a prior under an optimiser counts.

# Algorithm

 1. A wrapper answers its own `max_history`. An `Online` never wraps another, so the walk does not enter it.
 2. A [`PipelineStep`](@ref) answers for its estimator.
 3. An estimator walks its estimator-valued fields ([`estimator_fields`](@ref)) in order, and answers the first cap that a field answers, or `nothing`.
 4. A vector [`TimeDependent`](@ref) schedule answers the first cap that an entry answers. The value of a function schedule is checked at the fold that takes it.
 5. Any other value answers `nothing`.

# Related

  - [`step_online_member`](@ref)
  - [`assert_online_entry(p::Pipeline)`](@ref)
"""
step_online_cap(::Any) = nothing
step_online_cap(o::Online) = o.max_history
step_online_cap(ps::PipelineStep) = step_online_cap(ps.est)
function step_online_cap(td::TimeDependent)
    for x in schedule_entries(td)
        cap = step_online_cap(x)
        if !isnothing(cap)
            return cap
        end
    end
    return nothing
end
function step_online_cap(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    for f in estimator_fields(est)
        cap = step_online_cap(getfield(est, f))
        if !isnothing(cap)
            return cap
        end
    end
    return nothing
end
"""
    assert_online_entry(p::Pipeline)
    assert_online_entry(o::Online{<:Pipeline})

Refuses a [`Pipeline`](@ref) that cannot take the online step, with an error that names the step.

The fold loop calls it at the entry of its online arm, before any fit. The checks depend on the route. The fold route folds the rows through the steps into a row owner, and it has the most checks. The refit route, `Online(pipe)`, folds no member, so it has two.

The rolling window through a Pipeline is `Online(pipe; max_history = w)`. A capped owner stays on the fold route only when every data step before it is universe-only, because `fit(pipe)` with no data refits a universe-only step over the capped rows of the owner. An [`OnlinePortfolioSelection`](@ref) head and a [`Blend`](@ref) keep every row. A universe-only step before them then reads every row. A cap in a fallback of the head, or in a member, bounds the rows of that optimiser alone.

# Validation

On the fold route, in this order:

  - The pipeline carries no state, in its own `cache` or under a step ([`online_entry_state`](@ref)), because the loop starts cold.
  - The first step is not an [`ObservationWindow`](@ref), see [`assert_window_refit`](@ref).
  - The pipeline has a row owner ([`pipeline_row_owner`](@ref)), a prior step or an optimisation step.
  - The row owner passes [`assert_online_owner`](@ref). An optimisation step that owns the rows passes the checks of [`assert_online_entry`](@ref) for an optimiser. A [`TimeDependent`](@ref) schedule that owns the rows passes when each entry of its vector does. It owns the rows only when no prior step precedes it, see [`swap_step_schedules`](@ref) for the refit at a swap. With a prior step before it, the schedule swaps a stateless step, and no row folds again.
  - Every data step before the owner can fold or defer. The check refuses a nested `Pipeline`, a data step that is not a preprocessing estimator, and a preprocessing estimator with no online form ([`supports_partial_fit`](@ref)). A callable [`PipelineStep`](@ref) that writes `:prices` or `:returns` is not a preprocessing estimator. [`PriceGapFill`](@ref) with a statistic fill and [`MissingDataFilter`](@ref) with `row_t < 1` are window-valued, and have no online form. The message names both ways out, a [`partial_fit_transform`](@ref) for the step or a refit with `Online(pipe)`.
  - When a wrapper on the owner carries a cap ([`step_online_cap`](@ref)), every data step before the owner is universe-only ([`is_universe_step`](@ref)). The owner counts its window in its own rows, and the carry of a row-local step reads rows that the window dropped, so the run equals no batch scheme. This holds on returns input too.

On the refit route:

  - The pipeline carries no state, as on the fold route.
  - No step carries an [`Online`](@ref) declaration of its own ([`pipeline_online_member`](@ref)), because no member folds under a refit and its cap would have no effect.

Each refusal throws an `ArgumentError` that names the step.

# Related

  - [`online_folds`](@ref)
  - [`online_entry_state`](@ref)
  - [`pipeline_row_owner`](@ref)
  - [`step_online_cap`](@ref)
  - [`supports_partial_fit`](@ref)
  - [`is_universe_step`](@ref)
"""
function assert_online_entry(p::Pipeline)
    path = online_entry_state(p)
    @argcheck(isnothing(path),
              ArgumentError("`Pipeline` enters the online arm of the fold loop carrying a partial-fit state at `$(path)`, and the loop starts cold: its argument is the configuration alone, and the warm-up folds the first training window into a pipeline that has folded nothing. Hand the loop the pipeline with every `cache` at `nothing`, or read the stepped pipeline out by hand with `fit_and_predict(pipe, data, nothing, test_idx)`."))
    assert_window_refit(p)
    k = pipeline_row_owner(p)
    @argcheck(k > 0,
              ArgumentError("a `Pipeline` with neither a prior step nor an optimisation step has no row owner, so the online step has nothing to fold the observations into. Add a prior or an optimiser, or refit every fold with a batch scheme, such as `IndexWalkForward`."))
    assert_online_owner(step_declaration(p.steps[k]), p.names[k])
    cap = step_online_cap(p.steps[k])
    for i in 1:(k - 1)
        step = p.steps[i]
        if !is_data_step(step)
            continue
        end
        est = step_estimator(step)
        @argcheck(!isa(est, Pipeline),
                  ArgumentError("the `$(p.names[i])` step is a nested `Pipeline` writing the `:$(pipe_writes(step))` slot before the row owner, and the online step does not recurse into a nested pipeline's data steps yet. Flatten its steps into this pipeline, or declare a refit with `Online(pipe)`."))
        @argcheck(isa(est, AbstractPreprocessingEstimator),
                  ArgumentError("the `$(p.names[i])` step writes the `:$(pipe_writes(step))` slot before the row owner and is not a preprocessing estimator, so the online step cannot fold its rows: an unknown transform applied to one more row may change every earlier row. Give the step's estimator a `partial_fit_transform` and a data-less `fit_preprocessing`, or declare a refit with `Online(pipe)`."))
        @argcheck(supports_partial_fit(est) || is_universe_step(est),
                  ArgumentError("the `$(p.names[i])` step, a `$(typeof(est).name.name)`, has no online form in this configuration: refitting it over one more observation changes what it wrote at earlier ones, so no state folded at one step can be corrected at the next. Give it a `partial_fit_transform` and a data-less `fit_preprocessing` where an exact form exists, or declare a refit with `Online(pipe)`, whose buffer refits every step from the observations seen so far."))
        @argcheck(isnothing(cap) || is_universe_step(est),
                  ArgumentError("the `$(p.names[i])` step, a `$(typeof(est).name.name)`, folds a state that reaches across the front edge of the window the `$(p.names[k])` step declares with `max_history = $(cap)`: the owner's window is counted in its own rows, and the step's carry — the last price row, the carried price, the missing counts — reads observations the window has dropped, so the run equals no batch scheme. Cap the pipeline's window with `Online(pipe; max_history = $(cap))`, which refits every step over the window and equals the rolling batch walk-forward, or drop the cap, under which the fold route equals the expanding one."))
    end
    return nothing
end
function assert_online_entry(o::Online{<:Pipeline})
    path = online_entry_state(o.est)
    @argcheck(isnothing(path),
              ArgumentError("`Online(pipe)` enters the online arm of the fold loop with the pipeline carrying a partial-fit state at `$(path)`, and the loop starts cold. Hand the loop the pipeline with every `cache` at `nothing`."))
    member = pipeline_online_member(o.est)
    @argcheck(isnothing(member),
              ArgumentError("`Online(pipe)` declares a refit of the whole pipeline from a buffer of its input data, under which no member folds, and the `$(member)` step declares an `Online` of its own: it would have no fold to seed, and its `max_history` would be silently ignored. Cap the pipeline's window with `Online(pipe; max_history = …)`, or drop the outer wrapper and let the member's own buffer take the fold route."))
    return nothing
end
"""
    assert_online_owner(owner, name::AbstractString)

Refuses a row owner that cannot fold, with an error that names the step.

A prior passes. An optimisation step passes when it passes the checks of [`assert_online_entry`](@ref) for an optimiser. An [`Online`](@ref) declaration answers as the estimator that it wraps, except `Online(blend)`, which passes the check of the refit of a [`Blend`](@ref). A [`TimeDependent`](@ref) schedule passes when each entry of its vector passes. The loop checks the value of a function schedule at the fold that takes it.

A precomputed result is not a step, so it reaches this check only as an entry of a schedule. The check refuses it, because a result holds no rows. `fit(pipe)` with no data rebuilds the `ReturnsResult` of the fold from the rows of the owner.

An [`OnlinePortfolioSelection`](@ref) head and a [`PreviousWeights`](@ref) keep no returns data, and both pass. The Pipeline keeps the rows for them, see [`fold_pipeline_owner`](@ref).

# Validation

  - The owner is not a precomputed result.
  - An optimisation owner passes [`assert_online_entry`](@ref).

Each refusal throws an `ArgumentError` that names the step.

# Related

  - [`assert_online_entry(p::Pipeline)`](@ref)
  - [`fold_pipeline_owner`](@ref)
"""
function assert_online_owner(::AbstractPriorEstimator, ::AbstractString)
    return nothing
end
function assert_online_owner(td::TimeDependent, name::AbstractString)
    foreach(x -> assert_online_owner(x, name), schedule_entries(td))
    return nothing
end
function assert_online_owner(res::AbstractOptimisationResult, name::AbstractString)
    return throw(ArgumentError("the `$(name)` step is a `TimeDependent` schedule that owns the rows of the online step, because no prior step precedes it, and one of its entries is a precomputed `$(typeof(res).name.name)`: a result holds no rows, so `fit(pipe)` has no `ReturnsResult` to fit the other steps over. Put a prior step before the schedule, whose rows `fit(pipe)` reads, or refit every fold with a batch scheme, such as `IndexWalkForward`."))
end
function assert_online_owner(opt::AbstractPortfolioOptimiser, ::AbstractString)
    return assert_online_entry(opt)
end
function assert_online_owner(o::Online, name::AbstractString)
    return assert_online_owner(o.est, name)
end
"""
    assert_online_fee_source(p::Pipeline, pws)

Refuses a [`Pipeline`](@ref) whose row owner is an [`OnlinePortfolioSelection`](@ref) head with a turnover fee, when the walk-forward threads no Previous-Weights Source.

The head steps as it does with no Pipeline, so its fee needs the same source. The check reads the row owner alone. Every other step is fitted again at each fold.

# Related

  - [`assert_online_fee_source(opt::OnlinePortfolioSelection, pws)`](@ref)
  - [`pipeline_row_owner`](@ref)
"""
function assert_online_fee_source(p::Pipeline, pws)::Nothing
    k = pipeline_row_owner(p)
    return iszero(k) ? nothing : assert_online_fee_source(step_estimator(p.steps[k]), pws)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Runs the entry checks of the `cross_val_predict` methods of a Pipeline.

# Validation

  - The pipeline holds no holdout step ([`assert_no_holdout`](@ref)).
  - An `Online(pipe)` root runs only under an Online Scheme ([`folds_are_stepped`](@ref)). The wrapper resolves at the warm-up of the online arm, and a batch scheme has none.
  - A [`Resume`](@ref) runs only under a scheme that [`assert_resume_scheme`](@ref) accepts.

Each refusal throws an `ArgumentError`.

# Related

  - [`assert_no_holdout`](@ref)
  - [`folds_are_stepped`](@ref)
  - [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CVER)`](@ref)
"""
function assert_pipeline_entry(pipe::Pipeline, ::Any)
    assert_no_holdout(pipe)
    return nothing
end
function assert_pipeline_entry(o::Online{<:Pipeline}, cv)
    assert_no_holdout(o.est)
    @argcheck(folds_are_stepped(cv),
              ArgumentError("`Online(pipe)` declares a refit from a buffer the online arm of the fold loop seeds at its warm-up, and this scheme is not an Online Scheme, so every fold refits from its training window already. Build the scheme with `OnlineIndexWalkForward` or `OnlineDateWalkForward`, or hand `cross_val_predict` the plain pipeline."))
    return nothing
end
"""
    is_time_dependent(o::Online{<:Pipeline})
    needs_previous_weights(o::Online{<:Pipeline})
    assert_time_dependent_fold_count(o::Online{<:Pipeline}, n::Integer, all_binds::Bool = true)

Answers the three traits of the fold loop for an `Online(pipe)` root, as the pipeline that it wraps.

The fold loop reads the traits off the root that it receives. The wrapper resolves at the warm-up of the online arm, and the loop makes its per-fold copy of the pipeline, so the pipeline answers.

# Related

  - [`fold_loop`](@ref)
  - [`is_time_dependent(p::Pipeline)`](@ref)
  - [`needs_previous_weights(p::Pipeline)`](@ref)
"""
is_time_dependent(o::Online{<:Pipeline}) = is_time_dependent(o.est)
needs_previous_weights(o::Online{<:Pipeline}) = needs_previous_weights(o.est)
function assert_time_dependent_fold_count(o::Online{<:Pipeline}, n::Integer,
                                          all_binds::Bool = true)::Nothing
    return assert_time_dependent_fold_count(o.est, n, all_binds)
end
"""
    update_online_estimator(ps::PipelineStep)

Resolves the [`Online`](@ref) declarations of the estimator that a [`PipelineStep`](@ref) wraps, at warm-up.

The method rebuilds the wrapper around the resolved estimator with [`rebuild_struct`](@ref), so the step keeps its reads, its writes and its target. A wrapped `Online` becomes the estimator that it wraps, with a seeded buffer, and a wrapped estimator resolves the wrappers in its own fields. A wrapped callable passes through the fallback of `update_online_estimator` unchanged.

# Related

  - [`update_online_estimator(p::Pipeline)`](@ref)
  - [`update_online_estimator`](@ref)
"""
function update_online_estimator(ps::PipelineStep)
    return rebuild_struct(ps, (; est = update_online_estimator(ps.est)))
end
"""
    update_online_estimator(p::Pipeline)

Resolves the [`Online`](@ref) declarations in the steps of a [`Pipeline`](@ref), at warm-up.

On the fold route [`update_online_estimator`](@ref) resolves every step: a bare `Online` step, an estimator, and a [`PipelineStep`](@ref) through [`update_online_estimator(ps::PipelineStep)`](@ref). A callable and a result pass through its fallback unchanged. So an `Online(EmpiricalPrior(); max_history = w)` step becomes the prior with its buffer, and an optimisation step resolves the wrappers under its own prior. On the refit route the pipeline carries a [`PipelineBufferState`](@ref), which `Online(pipe)` seeded, and the method returns the pipeline unchanged. No member folds under a refit, and [`assert_online_entry`](@ref) already refused any wrapper below the root with an error that names it.

# Related

  - [`update_online_estimator`](@ref)
  - [`update_online_estimator(ps::PipelineStep)`](@ref)
  - [`Online`](@ref)
"""
function update_online_estimator(p::Pipeline)
    return rebuild_struct(p, (; steps = map_steps(update_online_estimator, p.steps)))
end
update_online_estimator(p::Pipeline{<:Any, <:Any, <:PipelineBufferState}) = p
"""
    copy_states(p::Pipeline)

Copies every partial-fit state that a [`Pipeline`](@ref) carries, and rebuilds the pipeline around the copies, for [`Resume`](@ref).

The states are the own `cache` of the pipeline and the states under every step, which [`copy_states`](@ref) copies. A [`PipelineStep`](@ref) copies through [`copy_states(ps::PipelineStep)`](@ref), and a callable and a result pass through the fallback unchanged. A fold of the copy leaves the held rows of the original unchanged.

# Related

  - [`copy_states`](@ref)
  - [`copy_states(ps::PipelineStep)`](@ref)
  - [`Resume`](@ref)
"""
function copy_states(p::Pipeline)
    return Pipeline(p.names, map_steps(copy_states, p.steps), copy_state(p.cache))
end
"""
    copy_states(ps::PipelineStep)

Copies the partial-fit states under the estimator that a [`PipelineStep`](@ref) wraps.

The method rebuilds the wrapper around the copied estimator with [`rebuild_struct`](@ref), so the step keeps its reads, its writes and its target. A wrapped callable passes through the fallback of `copy_states` unchanged.

# Related

  - [`copy_states(p::Pipeline)`](@ref)
  - [`update_online_estimator(ps::PipelineStep)`](@ref)
"""
function copy_states(ps::PipelineStep)
    return rebuild_struct(ps, (; est = copy_states(ps.est)))
end
"""
    held_timestamps(p::Pipeline)
    held_timestamps(p::Pipeline{<:Any, <:Any, Nothing})

Returns the timestamps that a stepped [`Pipeline`](@ref) holds, through the state of its row owner, or `nothing`.

The state that the pipeline carries selects the method, and a state answers through its own method.

  - Under `Online(pipe)` the [`PipelineBufferState`](@ref) holds the input data, and the timestamps of that data are the answer ([`held_timestamps(cache::PipelineBufferState)`](@ref)).
  - A prior owner, a [`PreviousWeights`](@ref) and an [`OnlinePortfolioSelection`](@ref) head leave the Pipeline its own [`ReturnsBufferState`](@ref), which holds them.
  - Any other optimisation owner keeps its own Fold Context, and the pipeline holds none. The method for a pipeline with no state asks the row owner ([`pipeline_row_owner`](@ref)), which answers when it carries a state ([`online_entry_state`](@ref)).
  - A pipeline whose owner carries no state, or that has no owner, has taken no step, and answers `nothing`.

At the price level the answer of the fold route starts one row after the answer of the refit route. A `PricesToReturns` step drops the first price row, so the returns carry the timestamps of the prices from the second row on. Both answers are a run of the timestamps of the price data that ends at the last row folded, which is what the alignment check of [`Resume`](@ref) reads.

# Related

  - [`held_timestamps`](@ref)
  - [`pipeline_row_owner`](@ref)
  - [`Resume`](@ref)
"""
function held_timestamps(p::Pipeline)
    return held_timestamps(p.cache)
end
function held_timestamps(p::Pipeline{<:Any, <:Any, Nothing})
    k = pipeline_row_owner(p)
    owner = iszero(k) ? nothing : step_estimator(p.steps[k])
    return isnothing(online_entry_state(owner)) ? nothing : held_timestamps(owner)
end
"""
    held_timestamps(cache::PipelineBufferState)

Returns the timestamps of the input data that a [`PipelineBufferState`](@ref) holds, or `nothing` when it holds no data.

The buffer of `Online(pipe)` and the buffer of `Online(blend)` answer through this method.

# Related

  - [`held_timestamps(p::Pipeline)`](@ref)
  - [`held_timestamps(bl::Blend)`](@ref)
"""
function held_timestamps(cache::PipelineBufferState)
    return isnothing(cache.data) ? nothing : data_timestamps(cache.data)
end
"""
    PipelineResume = Resume{<:Any, <:Union{Pipeline, ScheduledOnlineEstimator{<:Pipeline}}}

Alias for a [`Resume`](@ref) whose Result carries a [`Pipeline`](@ref), bare or in a [`ScheduledOnlineEstimator`](@ref).

[`Pipeline_OnlPipe`](@ref) holds it, so a resumed pipeline takes the `cross_val_predict` methods of the pipeline, with its own entry check, and not those of an optimiser. The second type parameter of `Resume` is the type of the estimator that the Result carries.

# Related

  - [`Resume`](@ref)
  - [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CVER)`](@ref)
"""
const PipelineResume = Resume{<:Any,
                              <:Union{Pipeline, ScheduledOnlineEstimator{<:Pipeline}}}
function assert_no_holdout(est::ScheduledOnlineEstimator)::Nothing
    return assert_no_holdout(est.est)
end
function StatsAPI.fit(est::ScheduledOnlineEstimator{<:Pipeline})::PipelineResult
    return StatsAPI.fit(est.step)
end
"""
    replace_step(steps::Tuple, step, i::Integer) -> Tuple
    replace_step(steps::AbstractVector, step, i::Integer) -> Vector

Return the steps of a [`Pipeline`](@ref) with `step` at position `i`.

A fold can change the type of a step, so the new container takes the type of `step`. The `Tuple` method calls `Base.setindex`. The `AbstractVector` method copies the steps into a vector whose element type joins the old element type and the type of `step`, through `Base.promote_typejoin`. Neither method changes `steps`, so the pipeline that holds them keeps its state.

# Arguments

  - `steps`: The step estimators, a `Tuple` or an `AbstractVector`, as the user gave them.
  - `step`: The new step.
  - `i`: The position of the new step.

# Returns

  - The steps, in the container form of `steps`, with `step` at position `i`.

# Related

  - [`partial_fit!(pipe::Pipeline{<:Any, <:Any, <:Option{<:Union{PipelineBufferState, ReturnsBufferState}}}, data::Prices_RR)`](@ref)
"""
replace_step(steps::Tuple, step, i::Integer) = Base.setindex(steps, step, i)
function replace_step(steps::AbstractVector, step, i::Integer)
    s = Vector{Base.promote_typejoin(eltype(steps), typeof(step))}(steps)
    s[i] = step
    return s
end
function assert_pipeline_entry(r::PipelineResume, cv)
    assert_no_holdout(r.opt)
    assert_resume_scheme(cv)
    return nothing
end
"""
    fold_step_declaration(step, i::Integer, k::Integer)

Returns the step `i` of a [`Pipeline`](@ref) as the fold reads it for an [`Online`](@ref) that nothing resolves, where `k` is the row owner.

# Algorithm

 1. A step before the owner, and a step with no schedule: return `step`.
 2. The owner: take out the fallback of a selection head that holds a Step Schedule, with a [`StepScheduleMask`](@ref). The head resolves the wrappers of that fallback itself, see [`fallback_result`](@ref). A Step Schedule in the owner stays, because the swap of a fold puts its entry in place before the fold.
 3. A step after the owner: put a function schedule in the place of each Step Schedule. The step folds nothing, and the prior of the owner replaces the prior of an entry.

# Related

  - [`pipeline_online_member`](@ref)
  - [`resolve_step_schedules`](@ref)
"""
function fold_step_declaration(step, i::Integer, k::Integer)
    if i < k || !is_time_dependent(step)
        return step
    end
    f = i == k ? StepScheduleMask(identity) : Returns(TimeDependent(identity))
    return first(resolve_step_schedules(f, step_declaration(step)))
end
"""
    partial_fit!(pipe::Pipeline{<:Any, <:Any, <:Option{<:Union{PipelineBufferState, ReturnsBufferState}}}, data::Prices_RR)

Folds a block of observations into a [`Pipeline`](@ref), without a fit.

This is the online step of the Pipeline, and the pipeline takes it for its steps. The verb hands each step before the **row owner** the block that the step before it emitted, and folds the rows into the owner, which is the prior step, else the optimisation step ([`pipeline_row_owner`](@ref)). The verb leaves every step after the owner untouched, and `fit(pipe)` with no data fits it as batch fits it. Under `Online(pipe)` the pipeline carries a [`PipelineBufferState`](@ref) instead. The verb then appends the block to the buffer, no step folds, and `fit(pipe)` with no data is a batch fit over the buffer.

The arity mirrors the batch verb. `fit(pipe, data)` takes a `PricesResult` or a `ReturnsResult` at the input level of the pipeline, so the online step takes one too, with one observation or a block of them.

# Algorithm

On the fold route:

 1. Find the row owner, giving `k`.
 2. Walk the steps before `k` in order. Skip each step that writes no data slot ([`is_data_step`](@ref)) and each universe-only step ([`is_universe_step`](@ref)). A universe-only step passes the rows through untouched, and `fit(pipe)` with no data applies its universe.
 3. Fold each remaining step through [`partial_fit_transform`](@ref), giving the folded step and the next `block`.
 4. Fold `block` into the owner through [`fold_pipeline_owner`](@ref), giving the folded owner and `cache`. A prior owner folds through [`fold_prior`](@ref), and `cache` is a [`ReturnsBufferState`](@ref) of the Pipeline that records the rest of the `ReturnsResult`, so that `fit(pipe)` can rebuild the `ReturnsResult` that the batch path reads. An optimisation owner folds through its own [`partial_fit!`](@ref) and keeps its own Fold Context, so `cache` is `nothing`.
 5. Return the pipeline rebuilt from the folded steps and `cache`.

On the refit route, append `data` to the buffer through [`partial_fit!`](@ref), and return the pipeline with the new state. The refit route is the method on a pipeline whose `cache` is a [`PipelineBufferState`](@ref), which is more specific than this one, so this method holds the fold route alone.

# Arguments

  - `pipe`: The pipeline to fold into, with its wrappers resolved by [`update_online_estimator`](@ref).
  - `data`: The block of observations, at the price level or at the returns level, as the input of the pipeline.

# Validation

On every block:

  - A pipeline with an allocation step folds price data, see [`assert_allocation_input`](@ref). An `ArgumentError` is thrown otherwise.

On the fold route:

  - The pipeline has a row owner. An `ArgumentError` is thrown otherwise.
  - The first step is not an [`ObservationWindow`](@ref), see [`assert_window_refit`](@ref). An `ArgumentError` that names `Online(pipe)` is thrown otherwise.
  - No step holds an [`Online`](@ref) declaration ([`pipeline_online_member`](@ref)), because the warm-up resolves each one. A wrapper that no warm-up resolved would fold the estimator that it wraps with no buffer, and its cap would have no effect. An `ArgumentError` that names the step is thrown otherwise.
  - The rows reach the owner as a [`ReturnsResult`](@ref). An `ArgumentError` is thrown otherwise.
  - Everything the folds of the steps refuse.

# Returns

  - `pipe`: The pipeline, with the owner and every step before it folded, and its own state recorded.

# Related

  - [`fit(pipe::Pipeline)`](@ref)
  - [`partial_fit_transform`](@ref)
  - [`fold_prior`](@ref)
  - [`ReturnsBufferState`](@ref)
  - [`PipelineBufferState`](@ref)
  - [`update_online_estimator(p::Pipeline)`](@ref)
"""
function partial_fit!(pipe::Pipeline{<:Any, <:Any,
                                     <:Option{<:Union{PipelineBufferState,
                                                      ReturnsBufferState}}},
                      data::Prices_RR)
    assert_allocation_input(pipe, data)
    k = pipeline_row_owner(pipe)
    @argcheck(k > 0,
              ArgumentError("a `Pipeline` with neither a prior step nor an optimisation step has no row owner, so the online step has nothing to fold the observations into."))
    assert_window_refit(pipe)
    member = pipeline_online_member(pipe, (i, step) -> fold_step_declaration(step, i, k))
    @argcheck(isnothing(member),
              ArgumentError("the `$(member)` step holds an `Online` declaration that no warm-up resolved, and `partial_fit!(pipe, data)` would fold the estimator it wraps with no buffer, so its `max_history` would be ignored. Run the pipeline through an Online Scheme (`OnlineIndexWalkForward` or `OnlineDateWalkForward`), whose warm-up resolves the declaration, or hand the step the plain estimator."))
    # A fold can change the type of a step, so each fold replaces one entry through
    # `replace_step`, which keeps the container form that the user gave (#2200).
    steps = pipe.steps
    block = data
    for i in 1:(k - 1)
        step = steps[i]
        if !is_data_step(step)
            continue
        end
        est = step_estimator(step)
        if is_universe_step(est)
            continue
        end
        est, block = partial_fit_transform(est, block)
        steps = replace_step(steps, rewrap_step(step, est), i)
    end
    @argcheck(isa(block, ReturnsResult),
              ArgumentError("the rows reach the `$(pipe.names[k])` step, the row owner, as a `$(typeof(block).name.name)`, and a prior or an optimiser folds a `ReturnsResult`: put a `PricesToReturns` step before it."))
    owner = step_estimator(steps[k])
    owner, cache = fold_pipeline_owner(owner, pipe.cache, block,
                                       pipeline_gap_sources(pipe.steps)[k],
                                       steps_read_estimation_mask(steps, k))
    steps = replace_step(steps, rewrap_step(steps[k], owner), k)
    return rebuild_struct(pipe, (; steps = steps, cache = cache))
end
function partial_fit!(pipe::Pipeline{<:Any, <:Any, <:PipelineBufferState}, data::Prices_RR)
    assert_allocation_input(pipe, data)
    return rebuild_struct(pipe, (; cache = partial_fit!(pipe.cache, data)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answer whether a step of a [`Pipeline`](@ref) other than the row owner reads the estimation mask of the returns data.

`fit(pipe)` with no data rebuilds the returns data from the row owner, and runs each other step over it, before the owner and after it. The online step thus records the mask when one of these steps reads it, see [`fold_pipeline_owner`](@ref).

Each step answers through its tree, with [`reads_estimation_mask`](@ref), so a nested [`Pipeline`](@ref) answers for each of its own steps. A callable step answers `true`, and the record then costs one stored mask.

# Arguments

  - `steps`: The steps of the Pipeline.
  - `k`: The position of the row owner, see [`pipeline_row_owner`](@ref).

# Returns

  - `reads::Bool`: `true` when a step other than step `k` reads the mask, or can read it.

# Related

  - [`fold_pipeline_owner`](@ref)
  - [`reads_estimation_mask`](@ref)
  - [`members_read_estimation_mask`](@ref)
"""
function steps_read_estimation_mask(steps, k::Integer)::Bool
    return any(i -> i != k && reads_estimation_mask(steps[i]), eachindex(steps))
end
# The methods of `reads_estimation_mask`, which `src/10_Prior/12_PriorPartialFit_b.jl`
# documents, for the types that load after it.
function reads_estimation_mask(ps::PipelineStep)::Bool
    return isa(ps.est, Function) || reads_estimation_mask(ps.est)
end
function reads_estimation_mask(p::Pipeline)::Bool
    return any(reads_estimation_mask, p.steps)
end
"""
    fold_pipeline_owner(pe::AbstractPriorEstimator, cache, rd::ReturnsResult,
                        gsrc::Option{<:ExcessSource}, emsk::Bool)
    fold_pipeline_owner(opt::AbstractPortfolioOptimiser, cache, rd::ReturnsResult,
                        gsrc::Option{<:ExcessSource}, emsk::Bool)
    fold_pipeline_owner(opt::Union{PreviousWeights, OnlinePortfolioSelection}, cache,
                        rd::ReturnsResult, gsrc::Option{<:ExcessSource}, emsk::Bool)
    fold_pipeline_owner(td::TimeDependent, cache, rd::ReturnsResult,
                        gsrc::Option{<:ExcessSource}, emsk::Bool)

Folds a block into the row owner of a [`Pipeline`](@ref), and records the own context of the Pipeline where the owner keeps none.

An optimisation owner takes the online step itself. It folds through [`fold_optimiser`](@ref), the step of [`partial_fit!`](@ref) under the source of the group of the Pipeline, and the Pipeline records nothing beside it.

A [`PreviousWeights`](@ref) and an [`OnlinePortfolioSelection`](@ref) head keep no returns data. The first folds the rows into its fallback alone, and the second keeps the rows that its rules read. The Pipeline thus keeps the rows in its own context, and `fit(pipe)` with no data rebuilds the `ReturnsResult` from it. The batch step drops a gap of a vector benchmark of the group before such an optimiser reads the rows ([`run_group_step`](@ref)). The online step gives it the block with the same rows dropped ([`fold_optimiser`](@ref)), and the context keeps them.

A prior owner folds from the source that its own `x_src` states, as the batch step fits from it ([`run_step`](@ref)). The marks of a gap of a vector benchmark follow the group of the optimiser that receives the prior, `gsrc`, as the batch step drops the gaps of that group ([`run_group_step`](@ref)). A prior that no optimiser receives marks by its own source alone. Under a source other than `nothing` and `DataSource()` the buffer of the prior holds another matrix than the raw returns, the excess returns `X - B` under `ExcessSource()`, so the context of the Pipeline keeps the raw rows, and `fit(pipe)` with no data rebuilds the raw `ReturnsResult`, as an optimiser does ([`fold_returns`](@ref)).

`fit(pipe)` with no data runs the other steps over that `ReturnsResult`, and over the one that an optimisation owner rebuilds. A callable step can read the estimation mask of its panel, and so can an optimiser whose fallback fits a prior of its own. The step then records the mask, in the prior, in the context or in the optimisation owner. The context of a head that keeps no returns data records the mask too when the head reads it. [`fit_owner_from_state`](@ref) can run such a head again over the context.

# Algorithm

For a prior owner:

 1. When `emsk` is `true` and the prior folds the raw returns, make it record the estimation mask with [`pin_mask_record`](@ref). Fold `rd` into the prior through [`fold_prior`](@ref), which reads the source of the prior, giving `pe`. The marks of a gap of a vector benchmark read `gsrc` when it is `ExcessSource()`, and the source of the prior otherwise, see [`gap_source`](@ref). This goes first, because the context takes its cap from the buffer that the prior seeds, as the context of an optimiser does ([`fold_returns`](@ref)).
 2. Read the buffer of the prior through [`prior_returns_buffer`](@ref), giving `rows`.
 3. Set `own_factors` when [`needs_factor_returns`](@ref) answers `false` for `pe`. The context keeps the factor columns only then, so the rebuilt `ReturnsResult` holds each factor column once. Set `own_exogenous` when [`reads_exogenous_series`](@ref) answers `false` for `pe`, on the same terms for the Exogenous Series.
 4. Fold `rd` into the context of the Pipeline through [`fold_context`](@ref) under the cap `rows.max_history`, giving `cache`. The context keeps the raw returns when [`folds_raw_returns`](@ref) answers `false` for the source of the prior, with the estimation mask when `emsk` is `true`.
 5. Return `pe` and `cache`.

For an owner that keeps no returns data:

 1. Step the owner with [`fold_optimiser`](@ref) under `gsrc`.
 2. Fold `rd` into the context of the Pipeline through [`fold_context`](@ref), under the cap of the fallback of a [`PreviousWeights`](@ref), from [`fold_context_cap`](@ref). The steps before the owner then read the window of the fallback. A head has no cap. The context keeps the returns, the factor columns and the Exogenous Series.

# Arguments

  - `pe`, `opt`: The row owner, without its [`PipelineStep`](@ref) wrapper.
  - `cache`: The Fold Context of the Pipeline, or `nothing` before the first step.
  - `rd`: The block of returns that reaches the owner.
  - `gsrc`: The source of the gap drop of the owner, see [`pipeline_gap_sources`](@ref).
  - `emsk`: Whether another step reads the estimation mask, see [`steps_read_estimation_mask`](@ref). An optimisation owner also answers for its own members, see [`fold_optimiser`](@ref).

# Validation

  - The owner is not a [`TimeDependent`](@ref) schedule. An `ArgumentError` is thrown otherwise, because a step taken by hand has no fold to read an entry from.

# Related

  - [`partial_fit!(pipe::Pipeline{<:Any, <:Any, <:Option{<:Union{PipelineBufferState, ReturnsBufferState}}}, data::Prices_RR)`](@ref)
  - [`assert_online_owner`](@ref)
  - [`fold_prior`](@ref)
  - [`fold_context`](@ref)
"""
function fold_pipeline_owner(pe::AbstractPriorEstimator,
                             cache::Option{<:ReturnsBufferState}, rd::ReturnsResult,
                             gsrc::Option{<:ExcessSource}, emsk::Bool)
    # The fold keeps the source, and the type of the folded prior is not inferred, so the
    # source is read once, from the prior before the fold.
    x_src = returns_source(pe)
    own_returns = !folds_raw_returns(x_src)
    pe = fold_prior(emsk && !own_returns ? pin_mask_record(pe) : pe, rd,
                    gap_source(gsrc, x_src))
    rows = prior_returns_buffer(pe)
    own_factors = needs_factor_returns(pe) === false
    return pe,
           fold_context(cache, rd, rows.max_history, own_returns, own_factors,
                        !reads_exogenous_series(pe), emsk)
end
function fold_pipeline_owner(opt::AbstractPortfolioOptimiser,
                             ::Option{<:ReturnsBufferState}, rd::ReturnsResult,
                             gsrc::Option{<:ExcessSource}, emsk::Bool)
    return fold_optimiser(opt, rd, gsrc, emsk), nothing
end
function fold_pipeline_owner(td::TimeDependent, ::Nothing, rd::ReturnsResult,
                             ::Option{<:ExcessSource}, ::Bool)
    return partial_fit!(td, rd)
end
function fold_pipeline_owner(opt::Union{PreviousWeights, OnlinePortfolioSelection},
                             cache::Option{<:ReturnsBufferState}, rd::ReturnsResult,
                             gsrc::Option{<:ExcessSource}, emsk::Bool)
    emsk = emsk || reads_estimation_mask(opt)
    opt = fold_optimiser(opt, rd, gsrc)
    return opt, fold_context(cache, rd, fold_context_cap(opt), true, true, true, emsk)
end
"""
    fit(pipe::Pipeline)

Reads a folded [`Pipeline`](@ref) out, with the result that the batch fit over the observations folded so far gives.

This is the call with no data of the online step of the Pipeline, as `optimise(opt)` with no data is for an optimiser. It returns an ordinary [`PipelineResult`](@ref), so [`predict`](@ref), [`assert_universe_aligned`](@ref) and the search take it unchanged.

# Algorithm

 1. Rebuild the `ReturnsResult` of the observations folded so far from the row owner through [`pipeline_returns_result`](@ref), giving `rd₀`. A prior owner gives its rows through [`prior_returns_buffer`](@ref), and the Pipeline adds the rest from its own [`ReturnsBufferState`](@ref). An optimisation owner gives its `ReturnsResult` through [`returns_result`](@ref), and the Pipeline gives the one of an owner that keeps no returns data. The `ReturnsResult` spans the input universe of the pipeline at warm-up width.
 2. Walk the data steps before the owner in order, through [`fit_data_step_from_state`](@ref). A row-local step reads its fitted Result out of its state, restricted to the assets that survive so far. A universe-only step runs its batch verb over `rd₀` viewed to the surviving assets, and narrows the surviving set. The index `idx` of the surviving assets into `rd₀` is the column map, and `rd = port_opt_view(rd₀, :, idx)` is the context's returns.
 3. Run every other step before the owner over that context, as batch runs it, viewed at the surviving assets through [`universe_step_view`](@ref). Such a step is a phylogeny step, an uncertainty-set step or a constraint step.
 4. Read the owner out over the surviving assets through [`fit_owner_from_state`](@ref). A prior owner reads out through `prior(port_opt_view(pe, idx))`, which views its state by asset and never slices its rows again. An optimisation owner reads out through `optimise(opt)` on the viewed estimator, with the context injected. An [`OnlinePortfolioSelection`](@ref) head runs again over the context when the universe or the head changed. A view of a recursion is not the recursion over those assets.
 5. View each step after the owner at the surviving assets of `rd₀` through [`universe_step_view`](@ref), and run it as batch. The view also views the fold memory of the optimisation step. Inject the context into the optimisation step. An allocation step reads the last price row that the [`PricesToReturns`](@ref) step before the owner holds, through [`held_prices`](@ref). Return the result.

So a selection that moves between two steps is a view of a state fitted over the whole universe, which is the batch fit over those columns. The selector ranks the assets again at every step, as the batch loop refits it at every fold.

Under `Online(pipe)`, `fit(pipe)` with no data is `fit(pipe, buffer)`, the batch fit over the observations that the [`PipelineBufferState`](@ref) holds.

# Validation

  - The pipeline has a row owner. An `ArgumentError` is thrown otherwise.
  - The pipeline has taken a step. An `ArgumentError` is thrown otherwise.
  - A prior owner reads out over as many assets as survive the universe steps before it ([`fit_owner_from_state`](@ref)). An `ArgumentError` is thrown otherwise.

# Returns

  - `res::PipelineResult`: The result the batch fit over the observations folded so far gives.

# Related

  - [`partial_fit!(pipe::Pipeline{<:Any, <:Any, <:Option{<:Union{PipelineBufferState, ReturnsBufferState}}}, data::Prices_RR)`](@ref)
  - [`fit_data_step_from_state`](@ref)
  - [`returns_result`](@ref)
  - [`fit`](@ref)
"""
function StatsAPI.fit(pipe::Pipeline)::PipelineResult
    return fit_pipeline_from_state(pipe, pipe.cache)
end
"""
    fit_pipeline_from_state(pipe::Pipeline, cache::PipelineBufferState)
    fit_pipeline_from_state(pipe::Pipeline, cache::Option{<:ReturnsBufferState})

The two routes of [`fit(pipe::Pipeline)`](@ref), selected by dispatch on the state that the Pipeline carries.

A buffer of the input data takes a batch fit. A Fold Context, or no state, takes the walk of the steps. The steps and the refusals are those of the verb.

# Related

  - [`fit(pipe::Pipeline)`](@ref)
  - [`PipelineBufferState`](@ref)
  - [`ReturnsBufferState`](@ref)
"""
function fit_pipeline_from_state(pipe::Pipeline, cache::PipelineBufferState)
    @argcheck(!isnothing(cache.data),
              ArgumentError("`fit(pipe)` with no data reads the buffer `Online(pipe)` seeded, and this pipeline has folded nothing into it. Fold observations with `partial_fit!(pipe, data)` first, or pass the data to `fit(pipe, data)`."))
    return StatsAPI.fit(Pipeline(pipe.names, pipe.steps), cache.data)
end
function fit_pipeline_from_state(pipe::Pipeline, cache::Option{<:ReturnsBufferState})
    k = pipeline_row_owner(pipe)
    @argcheck(k > 0,
              ArgumentError("a `Pipeline` with neither a prior step nor an optimisation step has no row owner, and so no state to read out."))
    owner = step_estimator(pipe.steps[k])
    rd0 = pipeline_returns_result(owner, cache, pipe.names[k])
    n = length(pipe.steps)
    # `Any` is the last resort (#1979): a `PipelineStep` that wraps a function fits to the
    # value that the function returns, which can have any type.
    fitted = Vector{Any}(undef, n)
    idx = collect(1:length(rd0.nx))
    for i in 1:(k - 1)
        step = pipe.steps[i]
        if !is_data_step(step)
            continue
        end
        fitted[i], idx = fit_data_step_from_state(step_estimator(step), rd0, idx)
    end
    rd = port_opt_view(rd0, :, idx)
    ctx = PipelineContext(; prices = held_prices(pipe, k), returns = rd)
    gsrcs = pipeline_gap_sources(pipe.steps)
    # A pipeline that starts from prices keeps the last row of its input.
    data = something(last_price_row(pipe, k), rd0)
    for i in 1:(k - 1)
        step = pipe.steps[i]
        if is_data_step(step)
            continue
        end
        step = universe_step_view(step, rd0.nx, ctx, data)
        fitted[i], ctx = run_group_step(maybe_inject_step(step, ctx), ctx, gsrcs[i])
    end
    fitted[k], ctx = fit_owner_from_state(owner, idx, rd0, data, ctx, gsrcs[k])
    for i in (k + 1):n
        step = universe_step_view(pipe.steps[i], rd0.nx, ctx, data)
        fitted[i], ctx = run_group_step(maybe_inject_step(step, ctx), ctx, gsrcs[i])
    end
    return PipelineResult(pipe.names, steps_form(pipe.steps, fitted), ctx,
                          pipeline_weights_source(pipe.steps, ctx))
end
"""
    pipeline_returns_result(pe::AbstractPriorEstimator, cache::ReturnsBufferState, name)
    pipeline_returns_result(opt::Union{PreviousWeights, OnlinePortfolioSelection},
                            cache::ReturnsBufferState, name)
    pipeline_returns_result(opt::AbstractPortfolioOptimiser, ::Nothing, name)
    pipeline_returns_result(owner, ::Nothing, name)

Rebuilds the [`ReturnsResult`](@ref) of the observations that a [`Pipeline`](@ref) folded, from its row owner.

A prior owner rebuilds it from the Fold Context of the Pipeline and the buffer of the prior. An optimisation owner rebuilds it from its own Fold Context ([`returns_result`](@ref)). A [`PreviousWeights`](@ref) and an [`OnlinePortfolioSelection`](@ref) head keep no returns data, so the Fold Context of the Pipeline holds all of it.

# Validation

  - The pipeline has taken a step, so it carries a Fold Context or its optimisation owner carries a state. Only the Fold Context counts for a [`PreviousWeights`](@ref) and an [`OnlinePortfolioSelection`](@ref) head. An `ArgumentError` that names the owner is thrown otherwise.

# Related

  - [`fit(pipe::Pipeline)`](@ref)
  - [`returns_result`](@ref)
  - [`prior_returns_buffer`](@ref)
"""
function pipeline_returns_result(pe::AbstractPriorEstimator, cache::ReturnsBufferState,
                                 ::AbstractString)
    return returns_result(cache, prior_returns_buffer(pe))
end
function pipeline_returns_result(::Union{PreviousWeights, OnlinePortfolioSelection},
                                 cache::ReturnsBufferState, ::AbstractString)
    return returns_result(cache, cache.X)
end
function pipeline_returns_result(::Union{PreviousWeights, OnlinePortfolioSelection},
                                 ::Nothing, name::AbstractString)
    return throw(ArgumentError("`fit(pipe)` with no data reads the rows that the `Pipeline` keeps for the `$(name)` step, the row owner, because that step keeps no returns data, and this pipeline has folded no row: its `cache` is `nothing`. Fold observations with `partial_fit!(pipe, data)` first, or pass the data to `fit(pipe, data)`."))
end
function pipeline_returns_result(opt::AbstractPortfolioOptimiser, ::Nothing,
                                 name::AbstractString)
    @argcheck(!isnothing(online_entry_state(opt)),
              ArgumentError("`fit(pipe)` with no data reads the state the online step wrote, and the `$(name)` step, the row owner, has taken no step. Fold observations with `partial_fit!(pipe, data)` first, or pass the data to `fit(pipe, data)`."))
    return returns_result(opt)
end
function pipeline_returns_result(::Any, ::Nothing, name::AbstractString)
    return throw(ArgumentError("`fit(pipe)` with no data reads the state the online step wrote, and this pipeline has taken no step: its `cache` is `nothing` and the `$(name)` step, the row owner, carries none. Fold observations with `partial_fit!(pipe, data)` first, or pass the data to `fit(pipe, data)`."))
end
"""
    fit_data_step_from_state(est, rd0::ReturnsResult, idx::AbstractVector{<:Integer}) -> (fitted, idx′)

Reads one data step of a folded [`Pipeline`](@ref) out, and narrows the surviving assets where the universe of the step does.

Dispatch on the estimator of the step selects the method.

  - A [`PriceGapFill`](@ref) reads the [`PriceGapFillResult`](@ref) of the whole history out of its state, restricted to the assets that survive so far, because the batch fit ran over the columns that an earlier filter left.
  - A [`MissingDataFilter`](@ref) and a [`PriceJumpFilter`](@ref) each give the fitted result of their state, restricted the same way. They narrow the surviving assets to the ones that they keep, in the order that they hold.
  - An [`AbstractAssetSelector`](@ref) runs its batch verb over the rows of the owner, viewed to the surviving assets. It narrows them to the fitted universe, in the fitted order, as [`apply_preprocessing`](@ref) orders it.
  - Any other row-local step, such as a [`PricesToReturns`](@ref), reads out its own state through [`fit_preprocessing`](@ref) and narrows nothing.

# Arguments

  - `est`: The step's estimator, carrying its state.
  - `rd0`: The `ReturnsResult` of every observation folded, over the pipeline's input universe.
  - `idx`: The indices into `rd0` of the assets surviving the steps before this one.

# Validation

  - A [`MissingDataFilter`](@ref) and a [`PriceJumpFilter`](@ref) keep one asset at least of the ones that survive. An `IsEmptyError` is thrown otherwise.

# Returns

  - `(fitted, idx′)`: The step's fitted Result, and the surviving indices after it.

# Related

  - [`fit(pipe::Pipeline)`](@ref)
  - [`fit_preprocessing`](@ref)
  - [`is_universe_step`](@ref)
"""
function fit_data_step_from_state(est::AbstractPreprocessingEstimator, ::ReturnsResult,
                                  idx::AbstractVector{<:Integer})
    return fit_preprocessing(est), idx
end
function fit_data_step_from_state(est::PriceGapFill, rd0::ReturnsResult,
                                  idx::AbstractVector{<:Integer})
    res = fit_preprocessing(est)
    cur = rd0.nx[idx]
    keep = findall(n -> string(n) in cur, res.nx)
    return rebuild_struct(res, (; nx = res.nx[keep], vals = res.vals[keep])), idx
end
function fit_data_step_from_state(est::Union{MissingDataFilter, PriceJumpFilter},
                                  rd0::ReturnsResult, idx::AbstractVector{<:Integer})
    res = fit_preprocessing(est)
    cur = rd0.nx[idx]
    keep = findall(n -> string(n) in cur, res.nx)
    @argcheck(!isempty(keep),
              IsEmptyError("$(typeof(est).name.name) drops every asset that the steps before it keep, over the observations folded"))
    names = string.(res.nx[keep])
    sel = findall(in(names), cur)
    return Accessors.set(res, Accessors.PropertyLens{:nx}(), res.nx[keep]), idx[sel]
end
function fit_data_step_from_state(sel::AbstractAssetSelector, rd0::ReturnsResult,
                                  idx::AbstractVector{<:Integer})
    rd = port_opt_view(rd0, :, idx)
    res = fit_preprocessing(sel, rd)
    pos = [findfirst(==(name), rd.nx) for name in res.nx]
    return res, idx[pos]
end
"""
    fit_owner_from_state(pe::AbstractPriorEstimator, idx, rd0::ReturnsResult, data::Prices_RR,
                         ctx::PipelineContext, gsrc::Option{<:ExcessSource})
    fit_owner_from_state(opt::AbstractPortfolioOptimiser, idx, rd0::ReturnsResult,
                         data::Prices_RR, ctx::PipelineContext, gsrc::Option{<:ExcessSource})

Reads the row owner of a folded [`Pipeline`](@ref) out over the surviving assets, and writes its slot.

The method views the state of the owner to the surviving assets `idx`, the indices into the columns of `rd0.X`, the returns of the input universe, through [`view_owner`](@ref) before it reads the owner out. The view is a slice by asset. A state fitted over the full universe, viewed to a set of columns and read out, is the batch fit over that set. A prior owner reads out through `prior(pe)`. The method injects the context into an optimisation owner and reads it out through [`read_out_owner`](@ref). The clustering, the constraints and every uncertainty set thus come from the rebuilt `ReturnsResult`, as batch fits them.

An [`OnlinePortfolioSelection`](@ref) head has no such view. Its allocation is a path, its projection couples the assets, and its wealth reads each of them. When every asset survives and the context changes nothing in the head, its state is the recursion over the rows, and the method reads it. Otherwise the method runs the recursion again over the returns data of the context with [`refold_recursion`](@ref). This is what the batch fit does, and it costs one Causal Pass over the rows.

A [`PreviousWeights`](@ref) holds such a head when its fallback is one, and a [`Blend`](@ref) when a member is one. [`map_recursions`](@ref) finds each of them.

# Arguments

  - `pe`, `opt`: The row owner, with its state.
  - `idx`: The indices into the columns of `rd0.X` of the assets that survive the steps before the owner.
  - `rd0`: The returns data of every observation folded, over the input universe of the pipeline.
  - `data`: The input data over its last row: the [`last_price_row`](@ref) of a pipeline that starts from prices, or `rd0`. The charge of a sale reads it.
  - `ctx`: The pipeline context, whose returns data holds the surviving assets.
  - `gsrc`: The source of the gap drop of the owner, see [`pipeline_gap_sources`](@ref). The states that a prior folds already hold it.

# Validation

  - An observation is left for an optimisation owner once the gaps under `gsrc` go. An `IsEmptyError` is thrown otherwise, as in the batch fit.
  - A prior owner reads out over as many assets as survive. Otherwise its state has no asset view, and the method throws an `ArgumentError` that asks for the universe steps after the prior.

# Related

  - [`fit(pipe::Pipeline)`](@ref)
  - [`prior`](@ref)
  - [`optimise`](@ref)
  - [`inject_context`](@ref)
  - [`map_recursions`](@ref)
  - [`refold_recursion`](@ref)
"""
function fit_owner_from_state(pe::AbstractPriorEstimator, idx, rd0::ReturnsResult,
                              data::Prices_RR, ctx::PipelineContext,
                              ::Option{<:ExcessSource})
    pe = view_owner(pe, idx, rd0, data)
    pr = prior(pe)
    @argcheck(length(pr.mu) == length(idx),
              ArgumentError("the `$(typeof(pe).name.name)` owning the rows read out over $(length(pr.mu)) assets where $(length(idx)) survive the universe steps before it: its state has no asset view, so a selection that moves between two steps cannot be expressed as a view of it. Put the universe steps after the prior, or hold a prior whose state `port_opt_view` slices."))
    return pr, set_slot(ctx, :prior, pr)
end
function fit_owner_from_state(opt::AbstractPortfolioOptimiser, idx, rd0::ReturnsResult,
                              data::Prices_RR, ctx::PipelineContext,
                              gsrc::Option{<:ExcessSource})
    assert_shared_series_rows(shared_series_rows(ctx.returns, gsrc, false))
    run = inject_context(view_owner(opt, idx, rd0, data), ctx)
    if run !== opt
        run = map_recursions(o -> refold_recursion(o, ctx.returns, gsrc), run)
    end
    res = read_out_owner(run, gsrc)
    return res, set_slot(ctx, :opt, res)
end
"""
    view_owner(est, idx, rd0::ReturnsResult, data::Prices_RR = rd0)

Views the row owner's state to the surviving assets, and leaves it alone when every asset of `rd0` survives in its own order.

The view reads `rd0.X`, the returns of the input universe of the pipeline, because `idx` indexes its columns. Every caller of [`port_opt_view`](@ref) passes the matrix of the universe that the index reads, so a view that checks a memory or a stated order against its width sees the universe of that memory. A risk measure that holds its own higher moments views them at `idx` and reads the columns `idx` of that matrix, as in [`cross_val_predict`](@ref) with `cols`.

The recursion of an [`OnlinePortfolioSelection`](@ref) head has no view that is used, because [`fit_owner_from_state`](@ref) runs it again. [`shed_recursion`](@ref) drops its state first, so a rule whose state has no view is not refused.

Before the view, [`state_selection_exits`](@ref) writes the charges of the sale of the other assets into the fees of the owner. [`universe_step_view`](@ref) does the same for a step.

# Arguments

  - `est`: The row owner.
  - `idx`: The indices into the columns of `rd0.X` of the assets that survive the steps before the owner.
  - `rd0`: The returns data of every observation folded, over the input universe of the pipeline.
  - `data`: The input data over its last row: the [`last_price_row`](@ref) of a pipeline that starts from prices, or `rd0`. The charge of a sale reads it.

# Returns

  - `est`: The owner viewed to the assets `idx`, or `est` itself.

# Related

  - [`fit_owner_from_state`](@ref)
  - [`shed_recursion`](@ref)
  - [`port_opt_view`](@ref)
"""
function view_owner(est, idx, rd0::ReturnsResult, data::Prices_RR = rd0)
    if idx == axes(rd0.X, 2)
        return est
    end
    i = SurvivorIndex(idx, LeftOutAssets(data, idx, rd0.X))
    est = state_selection_exits(map_recursions(shed_recursion, est), i.out)
    return port_opt_view(est, i, rd0.X)
end
"""
    carry_fold_state(pipe::Pipeline, pred::PredictionResult)

Write the fold memory of the fit of a fold into the optimisation step of a [`Pipeline`](@ref).

`pred.res` is the result of the optimisation step. A universe step before it can select other assets at each fold, so the step keeps its memory over the input universe of the pipeline, [`universe_names(::Pipeline, ::PipelineBufferState)`](@ref). The names of the assets of the prediction are the universe of the fold, because [`assert_universe_aligned`](@ref) holds the test window to the training universe. Before the next fit, [`universe_step_view`](@ref) views the memory to the assets that the fit selects. A pipeline with no universe step needs no map.

# Algorithm

 1. Carry the memory of `pred.res` into the optimisation step through [`carry_optimisation_step`](@ref).
 2. When the step keeps a memory, find the map from the assets of the prediction to the universe through [`universe_map`](@ref). The memory is then over the universe.

# Arguments

  - `pipe`: The threaded pipeline.
  - `pred`: The prediction of the fold.

# Returns

  - `pipe`: The pipeline with the new memory in its optimisation step, or `pipe` itself.

# Related

  - [`carry_fold_state`](@ref)
  - [`universe_step_view`](@ref)
  - [`universe_names(::Pipeline, ::PipelineBufferState)`](@ref)
"""
function carry_fold_state(pipe::Pipeline, pred::PredictionResult)
    return carry_optimisation_step(pipe, pred.res) do
        return universe_map(universe_names(pipe, pipe.cache), pred.rd.nx)
    end
end
"""
    carry_optimisation_step(umap_of, pipe::Pipeline, res)

Write the fold memory of the optimisation result `res` into the optimisation step of a [`Pipeline`](@ref).

The optimisation step is the last step, or the step before a last allocation step, see [`optimisation_step_index`](@ref). The step keeps its memory over the universe of the pipeline, and `umap_of()` gives the map from the assets of `res` to that universe. The caller knows the universe: [`carry_fold_state(pipe::Pipeline, pred::PredictionResult)`](@ref) for the threaded pipeline, and [`carry_blend_member`](@ref) for a member of a [`Blend`](@ref). The map is found only when the step keeps a memory, so a pipeline whose step keeps none reads no universe.

# Algorithm

 1. Find the optimisation step through [`optimisation_step_index`](@ref), and read its estimator through [`step_estimator`](@ref), giving `est`.
 2. Carry the memory of `res` into `est` through [`carry_fold_state`](@ref), giving `carried`. Return `pipe` when `carried` is `est`, because the step keeps no memory.
 3. Call `umap_of()`, giving `umap`. When `umap` is not `nothing`, carry the memory again with `umap`, so that it is over the universe.
 4. Return `pipe` with the optimisation step replaced through [`rewrap_step`](@ref) and [`replace_step`](@ref).

# Arguments

  - `umap_of`: A function of no argument that gives the map of the universe, as [`universe_map`](@ref) gives it.
  - `pipe`: The pipeline.
  - `res`: The result of the optimisation step.

# Returns

  - `pipe`: The pipeline with the new memory in its optimisation step, or `pipe` itself.

# Related

  - [`carry_fold_state`](@ref)
  - [`optimisation_step_index`](@ref)
"""
function carry_optimisation_step(umap_of, pipe::Pipeline, res)
    i = optimisation_step_index(pipe.steps)
    step = pipe.steps[i]
    est = step_estimator(step)
    carried = carry_fold_state(est, res)
    if carried === est
        return pipe
    end
    umap = umap_of()
    if !isnothing(umap)
        carried = carry_fold_state(est, res, umap)
    end
    return rebuild_struct(pipe,
                          (;
                           steps = replace_step(pipe.steps, rewrap_step(step, carried), i)))
end
"""
    universe_names(pipe::Pipeline, cache::PipelineBufferState)
    universe_names(pipe::Pipeline, cache::ReturnsBufferState)
    universe_names(pipe::Pipeline, ::Nothing)

The names of the input universe of a stepped [`Pipeline`](@ref), over which its optimisation step keeps its fold memory.

Each route reads the universe that its fit starts from. Under `Online(pipe)` the fit is a batch fit over the buffer, so the universe is the universe of the buffer. On the fold route the fit rebuilds the returns data of the row owner, see [`fit(pipe::Pipeline)`](@ref). A prior owner, and an optimiser that keeps no returns data, rebuild them from the Fold Context of the Pipeline. Any other optimisation owner rebuilds them from its own Fold Context, through [`fold_context_names`](@ref).

# Arguments

  - `pipe`: The stepped pipeline.
  - `cache`: The state of `pipe`.

# Returns

  - `nx::AbstractVector`: The names of the assets of the universe.

# Related

  - [`carry_fold_state(pipe::Pipeline, pred::PredictionResult)`](@ref)
  - [`input_universe`](@ref)
  - [`fold_context_names`](@ref)
"""
universe_names(::Pipeline, cache::PipelineBufferState) = input_universe(cache.data)
universe_names(::Pipeline, cache::ReturnsBufferState) = cache.nx
function universe_names(pipe::Pipeline, ::Nothing)
    return fold_context_names(step_estimator(pipe.steps[pipeline_row_owner(pipe)]))
end
"""
    pipeline_fold_fit(pipe::AbstractPipelineEstimator, data::Prices_RR, train_idx::VecInt, cols = :)
    pipeline_fold_fit(pipe::AbstractPipelineEstimator, data::Prices_RR, ::Nothing, cols = :)

The fit of one fold of a pipeline, by whether the fold carries a training window.

This is the pipeline form of [`fit_fold_result`](@ref). A window fits the workflow over it, `fit(pipe, data[train_idx])`, which is the refit that every fold of the batch arms runs. `nothing` means that the pipeline holds its window, because the online arm of [`fold_loop`](@ref) folded every row of it. The fold then reads the pipeline out through `fit(pipe)` with no data. The two methods call only `fit`, so they serve every [`AbstractPipelineEstimator`](@ref). The second method needs `fit(pipe)`, which only a pipeline that holds a partial-fit state implements.

A fold drops an allocation step that states `in_folds = false`, through [`pipeline_of_fold`](@ref).

# Related

  - [`fit_fold_result`](@ref)
  - [`fit(pipe::Pipeline)`](@ref)
  - [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CVER)`](@ref)
"""
function pipeline_fold_fit(pipe::AbstractPipelineEstimator, data::Prices_RR,
                           train_idx::VecInt, cols = :)
    return StatsAPI.fit(pipeline_of_fold(pipe), port_opt_view(data, train_idx, cols))
end
function pipeline_fold_fit(pipe::AbstractPipelineEstimator, ::Prices_RR, ::Nothing,
                           ::Any = :)
    return StatsAPI.fit(pipeline_of_fold(pipe))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Lists the fields that `show` renders for a [`Pipeline`](@ref): the names, the steps, and the `cache` only when it holds a state.

A pipeline that took no step therefore renders no `cache` line.

# Related

  - [`show_fields`](@ref)
"""
function show_fields(p::Pipeline)
    return isnothing(p.cache) ? (:names, :steps) : (:names, :steps, :cache)
end
