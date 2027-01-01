# The fold of a prediction of a Pipeline that ends in a `WeightsToShares` step holds a
# `RealisedWeightsResult`, and this file is the first Blend file that loads after the type.
function blend_member_output(::TargetWeights, res::RealisedWeightsResult)
    return blend_member_output(TargetWeights(), res.opt)
end
function blend_member_output(::RealisedWeights, res::RealisedWeightsResult)
    return res.retcode, res.w, nothing
end
function blend_member_levels(::TargetWeights, res::RealisedWeightsResult)
    return blend_member_levels(TargetWeights(), res.opt)
end
"""
    assert_blend_member(o::Online)

Check that an [`Online`](@ref) declaration can be a member of a [`Blend`](@ref).

`Online(pipe; max_history)` is the declared refit of a [`Pipeline`](@ref) member. The warm-up of the online step resolves it, as it resolves the declaration on any estimator. The wrapper is a member when the estimator that it wraps is one.

# Validation

  - `o.est` passes [`assert_blend_member`](@ref).

# Returns

  - `nothing`.

# Related

  - [`assert_blend_member`](@ref)
  - [`update_online_estimator(bl::Blend)`](@ref)
"""
function assert_blend_member(o::Online)::Nothing
    return assert_blend_member(o.est)
end
function assert_external_optimiser(o::Online)::Nothing
    return assert_external_optimiser(o.est)
end
function assert_internal_optimiser(o::Online)::Nothing
    return assert_internal_optimiser(o.est)
end
"""
    step_blend_member(member, rd::ReturnsResult, k::Integer)

Take the online step of one member of a [`Blend`](@ref) on the rows `rd`.

Each member steps by its own rule, as each step of a [`Pipeline`](@ref) does.

  - An optimisation estimator, a nested `Blend` among them, folds through its own [`partial_fit!`](@ref), and its own refusals stand.
  - A `Pipeline` folds through its own `partial_fit!`, bare or as `Online(pipe)`. A `Pipeline` that starts from prices is refused, because the step of a `Blend` holds returns alone.
  - A Result is held.
  - A [`TimeDependent`](@ref) schedule of optimisers is refused, because a step taken by hand has no fold to read an entry from. The fold loop puts the entry of the fold in place before it steps, see [`swap_step_schedules`](@ref).
  - An [`Online`](@ref) declaration that no warm-up resolved is refused.

# Arguments

  - `member`: The member.
  - $(arg_dict[:rd])
  - `k`: Position of the member, for the messages.

# Validation

  - The refusals above, each an `ArgumentError`, and everything that `partial_fit!` of the member refuses.

# Returns

  - The member, folded or held.

# Related

  - [`partial_fit!`](@ref)
  - [`Blend`](@ref)
"""
function step_blend_member(opt::AbstractPortfolioOptimiser, rd::ReturnsResult, ::Integer)
    return partial_fit!(opt, rd)
end
function step_blend_member(p::Pipeline, rd::ReturnsResult, k::Integer)
    assert_blend_member_returns(p, k)
    return partial_fit!(p, rd)
end
function step_blend_member(res::AbstractResult, ::ReturnsResult, ::Integer)
    return res
end
function step_blend_member(::TimeDependent, ::ReturnsResult, k::Integer)
    return throw(member_schedule_error("members[$k]"))
end
function step_blend_member(o::Online, ::ReturnsResult, k::Integer)
    return throw(ArgumentError("member $k of the Blend holds an `Online($(typeof(o.est).name.name))` that no warm-up resolved, and `partial_fit!(blend, rd)` would fold the estimator that it wraps with no buffer, so its `max_history` would be ignored. Run the Blend through an Online Scheme, whose warm-up resolves the declaration, or call `update_online_estimator(blend)` before the first step."))
end
"""
    assert_blend_member_returns(p::Pipeline, k::Integer)

Refuse a [`Pipeline`](@ref) member of a [`Blend`](@ref) that starts from prices, at its online step.

The online step of a `Blend` takes the rows of a [`ReturnsResult`](@ref). A member that starts from prices has no Data Slot to step on. The refit of a `Pipeline` that holds the `Blend` gives every member the prices of that `Pipeline`.

# Validation

  - The first step of `p` that reads a Data Slot does not read prices. The method throws an `ArgumentError` that names `Online(pipe)` otherwise.

# Returns

  - `nothing`.

# Related

  - [`step_blend_member`](@ref)
  - [`blend_member_result(p::Pipeline, rd::ReturnsResult)`](@ref)
"""
function assert_blend_member_returns(p::Pipeline, k::Integer)::Nothing
    @argcheck(!(:prices in pipe_reads(p)),
              ArgumentError("member $k of the Blend is a Pipeline that starts from prices, and the online step of a Blend takes returns alone, so the member has no prices to step on. Make the Blend the optimisation step of a Pipeline that starts from prices, and declare the refit of that Pipeline, `Online(Pipeline(; steps = [PricesToReturns(), blend]))`, which fits every member on the prices that it buffers."))
    return nothing
end
"""
    blend_member_view(p::Pipeline, i, X::MatNum)
    blend_member_view(o::Online, i, X::MatNum)

View a [`Pipeline`](@ref) member of a [`Blend`](@ref) at the asset indices `i`. The member of an [`Online`](@ref) declaration is viewed inside its wrapper.

The `Blend` fits a `Pipeline` that starts from returns on the returns of the view, as a nested `Pipeline` step fits on the `returns` slot. The caller states the values of its steps over the assets of the `Blend`. The view views each step that writes no data slot at `i`, through [`pipeline_step_view`](@ref). A `Pipeline` that starts from prices reads the `prices` slot of the `Pipeline` that holds the `Blend`. A universe step cuts no prices, so the steps of that member stay unchanged. The `Blend` puts the weights of each member on the assets of the view by name.

A `Pipeline` that folded rows holds a state over all the assets of the `Blend`. Its result must read the assets of the view alone, as the batch fit on the returns of the view does. The buffer of `Online(pipe)` holds the returns of the `Blend`, so the view slices its columns at `i`. A bare `Pipeline` that folded rows holds the fitted universe of the pipeline. That state has no view, so the method refuses it.

# Arguments

  - `p`: The member pipeline.
  - `i`: Indices of the assets that the view keeps.
  - `X`: The returns matrix over the assets of the `Blend`, which the view of a step reads.

# Validation

  - `p` holds no state other than the buffer of `Online(pipe)`. An `ArgumentError` that names the state and `Online(pipe)` is thrown otherwise.

# Returns

  - `p`: The member, with its steps and its buffer viewed at `i`, or with its steps unchanged when it starts from prices.

# Related

  - [`blend_member_view`](@ref)
  - [`port_opt_view(bl::Blend, i, X::MatNum, args...)`](@ref)
  - [`pipeline_step_view`](@ref)
"""
function blend_member_view(p::Pipeline, i, X::MatNum)
    p = pipeline_member_view(p, p.cache, i)
    return :prices in pipe_reads(p) ? p : pipeline_step_view(p, i, X)
end
function blend_member_view(o::Online, i, X::MatNum)
    return rebuild_struct(o, (; est = blend_member_view(o.est, i, X)))
end
"""
    pipeline_member_view(p::Pipeline, cache::PipelineBufferState, i)
    pipeline_member_view(p::Pipeline, cache, i)

The two arms of [`blend_member_view(p::Pipeline, i, X::MatNum)`](@ref), selected by dispatch on the state that the [`Pipeline`](@ref) carries. A buffer is viewed at `i`. Any other state is refused, and no state keeps `p` unchanged. The refusal is that of the method.

# Related

  - [`blend_member_view(p::Pipeline, i, X::MatNum)`](@ref)
"""
function pipeline_member_view(p::Pipeline, cache::PipelineBufferState, i)
    return rebuild_struct(p, (; cache = port_opt_view(cache, i)))
end
function pipeline_member_view(p::Pipeline, ::Any, ::Any)
    path = online_entry_state(p)
    @argcheck(isnothing(path),
              ArgumentError("a Pipeline member of the Blend has folded rows, and holds the state at `$(path)`, and a view of the Blend at a subset of its assets cannot slice that state: the universe of a pipeline is fitted state. Declare the refit of the member, `Online(pipe)`, whose buffer of returns the view slices, or put the universe step inside the member."))
    return p
end
"""
    partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Option{<:Union{ReturnsBufferState, PipelineBufferState}}}, rd::ReturnsResult)

Fold a block of observations into a [`Blend`](@ref), and solve nothing.

The type of the state in `bl.cache` selects one of two forms of the step.

  - **The member step**, the default. Each member steps by its own rule through [`step_blend_member`](@ref), as each step of a [`Pipeline`](@ref) does. A member with a zero Combination Weight steps too, because a schedule on `scale` can turn it on. The `Blend` keeps a [`ReturnsBufferState`](@ref) of the rows, the Fold Context of a head that holds no prior. [`EqualWeighted`](@ref) keeps the same state. The context rebuilds the returns of the call when `optimise(bl)` reads the result.
  - **The refit**, `Online(blend; max_history)`. The warm-up seeds a [`PipelineBufferState`](@ref), the buffer of the input of the `Blend`, as `Online(pipe)` seeds it. The step appends `rd` to the buffer, and no member folds.

`optimise(bl)` with no returns reads the result of the state. After member steps, it equals `optimise(Blend(; members = results, rest...), rows)`. Here `results` holds `optimise(m)` for an estimator, `fit(p)` for a pipeline and the Result itself for a Result. `rows` is every row folded so far. Under `Online(blend)`, it equals `optimise(blend, buffer)`.

# Algorithm

For the member step:

 1. Refuse `rd` with no returns, and a schedule of the whole `members` field.
 2. Step each member with [`step_blend_member`](@ref).
 3. Fold `rd` into the Fold Context with [`fold_context`](@ref). The context keeps the returns, the factors and the Exogenous Series, because the `Blend` holds no prior.
 4. Rebuild `bl` with the stepped members and the context.
 5. Step the prior of the weight finaliser with [`step_head_finaliser`](@ref).

For the refit, append `rd` to the buffer with [`partial_fit!`](@ref), and rebuild `bl` with it.

# Arguments

  - `bl`: The blend, with its [`Online`](@ref) declarations resolved by [`update_online_estimator`](@ref).
  - $(arg_dict[:rd])

# Validation

  - `rd.X` is not `nothing`. An `IsNothingError` is thrown otherwise.
  - For the member step, `members` is not a [`TimeDependent`](@ref) schedule. An `ArgumentError` that names the fold loop and `Online(blend)` is thrown otherwise.
  - Everything that [`step_blend_member`](@ref) refuses.

# Returns

  - `bl::Blend`: The blend, with the rows folded.

# Related

  - [`Blend`](@ref)
  - [`optimise(bl::Blend)`](@ref)
  - [`step_blend_member`](@ref)
  - [`update_online_estimator(bl::Blend)`](@ref)
  - [`assert_online_entry(bl::Blend)`](@ref)
"""
function partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                <:Any, <:Any, <:Any, <:Any,
                                <:Option{<:Union{ReturnsBufferState, PipelineBufferState}}},
                      rd::ReturnsResult)
    return fold_optimiser(bl, rd, nothing)
end
function fold_optimiser(bl::Blend, rd::ReturnsResult, gsrc::Option{<:AbstractReturnsSource},
                        emsk::Bool = false)
    @argcheck(!isnothing(rd.X), IsNothingError("rd.X cannot be nothing"))
    return fold_blend(bl, bl.cache, rd, gsrc, emsk || members_read_estimation_mask(bl))
end
"""
    fold_blend(bl::Blend, cache::Option{<:ReturnsBufferState}, rd::ReturnsResult,
               gsrc::Option{<:AbstractReturnsSource}, emsk::Bool)
    fold_blend(bl::Blend, cache::PipelineBufferState, rd::ReturnsResult,
               gsrc::Option{<:AbstractReturnsSource}, emsk::Bool)

The two forms of [`partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Option{<:Union{ReturnsBufferState, PipelineBufferState}}}, rd::ReturnsResult)`](@ref), selected by dispatch on the state that the [`Blend`](@ref) carries. The steps and the refusals are those of the verb. `emsk` states whether a reader of the rebuilt returns data reads the estimation mask, see [`fold_optimiser`](@ref). The Fold Context then records the mask. The buffer of the refit always records both masks.

`gsrc` is the source of the group of the [`Pipeline`](@ref) whose optimiser is the `Blend`. The batch step of that Pipeline drops a gap of a vector benchmark before the `Blend` reads the rows. The members and the prior of the weight finaliser thus step over the rows that [`shared_series_kept`](@ref) keeps. A block that holds gaps alone steps nothing. A cap that a member declares thus counts the rows with no gap. The Fold Context and the buffer hold every row, and [`read_out_owner`](@ref) drops the gaps at the read.

# Related

  - [`partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Option{<:Union{ReturnsBufferState, PipelineBufferState}}}, rd::ReturnsResult)`](@ref)
"""
function fold_blend(bl::Blend, cache::Option{<:ReturnsBufferState}, rd::ReturnsResult,
                    gsrc::Option{<:AbstractReturnsSource}, emsk::Bool)
    members = bl.members
    @argcheck(isa(members, AbstractVector), member_schedule_error("members"))
    context = fold_context(cache, rd, nothing, true, true, true, emsk)
    kept = shared_series_kept(rd, gsrc)
    if isnothing(kept)
        return rebuild_struct(bl, (; cache = context))
    end
    members = Union{AbstractEstimator, AbstractResult}[step_blend_member(m, kept, k)
                                                       for (k, m) in pairs(members)]
    return step_head_finaliser(rebuild_struct(bl, (; members = members, cache = context)),
                               kept)
end
function fold_blend(bl::Blend, cache::PipelineBufferState, rd::ReturnsResult,
                    ::Option{<:AbstractReturnsSource}, ::Bool)
    return rebuild_struct(bl, (; cache = partial_fit!(cache, rd)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the error that refuses a [`TimeDependent`](@ref) schedule on the members of a [`Blend`](@ref) that steps by hand.

# Arguments

  - `field`: The path of the schedule, `"members"` or `"members[k]"`.

# Returns

  - `err::ArgumentError`: The error, which names the fold loop and `Online(blend)`.

# Related

  - [`resolve_member_schedules`](@ref)
  - [`partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Option{<:Union{ReturnsBufferState, PipelineBufferState}}}, rd::ReturnsResult)`](@ref)
"""
function member_schedule_error(field::AbstractString)::ArgumentError
    return ArgumentError("`Blend.$(field)` holds a `TimeDependent` schedule, and a step taken by hand has no fold to read its entry from. The fold loop of an Online Scheme resolves the schedule at each fold and fits a new entry again from the rows of the fold: run `cross_val_predict(blend, rd, OnlineIndexWalkForward(…))`. To step by hand, hold one member in each place, or declare the refit of the whole Blend with `Online(blend; max_history = …)`, under which no member folds.")
end
"""
    optimise(bl::Blend; kwargs...)

Read out a folded [`Blend`](@ref). It rebuilds the returns of the rows folded so far, and runs the batch path over them.

After member steps, each member with a positive Combination Weight reads out its own result through [`read_out_blend_member`](@ref). The `Blend` of those results then runs the batch path over the rows of its Fold Context. A member with a zero Combination Weight keeps its state. The method does not read it out, as the batch path does not fit it. Under `Online(blend)`, the `Blend` runs the batch path over its buffer.

The method writes no state, so `min_solved` applies at each call. A member that fails at one call keeps its folds, and comes back at the next call where it solves. The fallback `fb` receives the rebuilt returns, as in batch.

# Algorithm

 1. Resolve every [`TimeDependent`](@ref) field of `bl` to its static default, with [`reset_time_dependent_estimator`](@ref). The fold loop resolves the schedules of the fold before it calls this method, so the step changes nothing there.
 2. Rebuild the returns of the rows folded so far with [`returns_result(bl::Blend)`](@ref), giving `rd`.
 3. Read the members and the `Blend` out over `rd` with [`read_out_blend`](@ref).

# Arguments

  - `bl`: The folded blend.
  - `kwargs`: Passed to `optimise` of the `Blend` and of each estimator member.

# Validation

  - Everything that [`returns_result(bl::Blend)`](@ref), [`read_out_blend_member`](@ref) and the batch path refuse.

# Returns

  - `res::BlendResult`: The Result of the batch path over the rows folded so far.

# Related

  - [`partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Option{<:Union{ReturnsBufferState, PipelineBufferState}}}, rd::ReturnsResult)`](@ref)
  - [`optimise_once(bl::Blend, rd::ReturnsResult)`](@ref)
  - [`read_out_blend_member`](@ref)
"""
function optimise(bl::Blend; kwargs...)
    bl = reset_time_dependent_estimator(bl)
    return read_out_blend(bl, returns_result(bl); kwargs...)
end
"""
    read_out_blend(bl::Blend, rd::ReturnsResult; kwargs...)

Run the batch path of a folded [`Blend`](@ref) over the rows `rd`, with the results of its members.

`optimise(bl)` with no returns gives every row that the `Blend` folded. A [`Pipeline`](@ref) whose group drops the gaps of a vector benchmark gives the rows with no gap, see [`read_out_owner`](@ref).

# Algorithm

 1. Read the members out with [`read_out_blend_members`](@ref), under `bl.ex`.
 2. Read the prior of the weight finaliser out with [`read_out_head_finaliser`](@ref).
 3. Run `optimise(bl, rd; kwargs...)` on the `Blend` of those results, with no state.

# Arguments

  - `bl`: The folded blend, with its schedules resolved.
  - `rd`: The rows that the batch path reads.
  - `kwargs`: Passed to `optimise` of the `Blend` and of each estimator member.

# Returns

  - `res::BlendResult`: The Result of the batch path over `rd`.

# Related

  - [`optimise(bl::Blend)`](@ref)
  - [`read_out_owner`](@ref)
"""
function read_out_blend(bl::Blend, rd::ReturnsResult; kwargs...)
    members = read_out_blend_members(bl, bl.cache; kwargs...)
    bl = read_out_head_finaliser(rebuild_struct(bl, (; members = members, cache = nothing)))
    return optimise(bl, rd; kwargs...)
end
"""
    read_out_blend_members(bl::Blend, cache::ReturnsBufferState; kwargs...)
    read_out_blend_members(bl::Blend, cache::PipelineBufferState; kwargs...)

Read out the members of a folded [`Blend`](@ref), by the form that its state selects.

After member steps, each member with a positive Combination Weight reads out its result through [`read_out_blend_member`](@ref) under `bl.ex`. A member with a zero Combination Weight is read by no step of the batch path. Only its [`Online`](@ref) wrappers go, through [`update_online_estimator`](@ref), because the batch path refuses a wrapper. The entry of a schedule in the fallback of an [`OnlinePortfolioSelection`](@ref) member can hold one. Under `Online(blend)` no member folded, so the members are batch configuration and stay as they are.

# Arguments

  - `bl`: The blend, with its schedules resolved.
  - `cache`: The state of `bl`.
  - `kwargs`: Passed to `optimise` of each estimator member.

# Returns

  - The members of the `Blend` that the batch path runs.

# Related

  - [`optimise(bl::Blend)`](@ref)
"""
function read_out_blend_members(bl::Blend, ::ReturnsBufferState; kwargs...)
    members = bl.members
    scale = bl.scale
    out = Vector{Union{AbstractEstimator, AbstractResult}}(members)
    FLoops.@floop bl.ex for k in eachindex(members)
        out[k] = if is_blend_member_active(scale, k)
            read_out_blend_member(members[k]; kwargs...)
        else
            update_online_estimator(members[k])
        end
    end
    return out
end
function read_out_blend_members(bl::Blend, ::PipelineBufferState; kwargs...)
    return bl.members
end
"""
    read_out_blend_member(opt::AbstractPortfolioOptimiser; kwargs...)
    read_out_blend_member(p::Pipeline; kwargs...)
    read_out_blend_member(res::AbstractResult; kwargs...)

Read out one member of a folded [`Blend`](@ref).

An optimisation estimator reads out through `optimise(opt)` with no returns, a nested `Blend` among them. A [`Pipeline`](@ref) reads out through `fit(pipe)` with no data, and ignores `kwargs`. A Result is held, so it returns itself.

# Arguments

  - The member.
  - `kwargs`: Passed to `optimise` of an estimator.

# Returns

  - `res::AbstractResult`: The Result of the member over the rows that it folded.

# Related

  - [`read_out_blend_members`](@ref)
  - [`step_blend_member`](@ref)
"""
function read_out_blend_member(opt::AbstractPortfolioOptimiser; kwargs...)
    return optimise(opt; kwargs...)
end
function read_out_blend_member(p::Pipeline; kwargs...)
    return StatsAPI.fit(p)
end
function read_out_blend_member(res::AbstractResult; kwargs...)
    return res
end
"""
    returns_result(bl::Blend)

Rebuild the [`ReturnsResult`](@ref) of the rows that a [`Blend`](@ref) folded.

After member steps, the Fold Context keeps the rows, as for a head that holds no prior. Under `Online(blend)`, the buffer holds the `ReturnsResult` of the rows as the caller gave them. A [`Pipeline`](@ref) whose optimisation step is the `Blend` calls this method when it reads out the `Blend`.

# Validation

  - `bl` has taken a step. An `ArgumentError` is thrown otherwise.

# Returns

  - `rd::ReturnsResult`: The rows folded so far.

# Related

  - [`optimise(bl::Blend)`](@ref)
  - [`returns_result`](@ref)
"""
function returns_result(bl::Blend)
    return blend_returns_result(bl, bl.cache)
end
"""
    blend_returns_result(bl::Blend, cache::ReturnsBufferState)
    blend_returns_result(bl::Blend, cache::PipelineBufferState)
    blend_returns_result(bl::Blend, ::Nothing)

The three arms of [`returns_result(bl::Blend)`](@ref), selected by dispatch on the state that the [`Blend`](@ref) carries. The refusals are those of that function.

# Related

  - [`returns_result(bl::Blend)`](@ref)
"""
function blend_returns_result(::Blend, cache::ReturnsBufferState)
    return returns_result(cache, cache.X)
end
function blend_returns_result(::Blend, cache::PipelineBufferState)
    @argcheck(!isnothing(cache.data),
              ArgumentError("`optimise(blend)` with no returns reads the buffer that `Online(blend)` seeded, and this Blend has folded nothing into it. Fold observations with `partial_fit!(blend, rd)` first, or pass the returns to `optimise(blend, rd)`."))
    return cache.data
end
function blend_returns_result(bl::Blend, ::Nothing)
    return batch_without_state(bl, nothing)
end
"""
    held_timestamps(bl::Blend)

Read the timestamps that a folded [`Blend`](@ref) holds, or answer `nothing` when it holds none.

The state of the `Blend` answers through its own method. The state is the Fold Context after member steps, or the buffer of `Online(blend)`, which answers as the buffer of `Online(pipe)` does. The alignment check of [`Resume`](@ref) reads this accessor.

# Related

  - [`held_timestamps`](@ref)
  - [`Resume`](@ref)
"""
function held_timestamps(bl::Blend)
    return held_timestamps(bl.cache)
end
"""
    online_state_seed(bl::Blend, max_history::Option{<:Integer})

Seed the buffer that `Online(blend; max_history)` declares: an empty [`PipelineBufferState`](@ref) with the cap `max_history`.

The buffer holds the input of the [`Blend`](@ref), so `optimise(blend)` is the batch fit over its rows, as for `Online(pipe)`. The state is not a [`ReturnsBufferState`](@ref), because that type selects the member step, under which each member folds.

# Related

  - [`Online`](@ref)
  - [`partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Option{<:Union{ReturnsBufferState, PipelineBufferState}}}, rd::ReturnsResult)`](@ref)
"""
function online_state_seed(::Blend, max_history::Option{<:Integer})
    return PipelineBufferState(; max_history = max_history)
end
"""
    update_online_estimator(bl::Blend)

Resolve the [`Online`](@ref) declarations of the members of a [`Blend`](@ref), at the warm-up.

Each member resolves its own declarations, as each step of a [`Pipeline`](@ref) does. `Online(pipe; max_history)` becomes the pipeline with its buffer, and an optimiser resolves the declarations under its own prior. Under `Online(blend)` no member folds, and [`assert_online_entry`](@ref) refuses a declaration below the wrapper, so the walk finds none to resolve there. The prior `pe` of a [`JuMPWeightFinaliser`](@ref) in `wf` resolves too, because the step of the `Blend` folds it, see [`step_head_finaliser`](@ref). A declaration in any other field stays unresolved, as for every optimiser.

# Related

  - [`update_online_estimator`](@ref)
  - [`map_blend_members`](@ref)
"""
function update_online_estimator(bl::Blend)
    return rebuild_struct(bl,
                          (;
                           members = map_blend_members(update_online_estimator, bl.members),
                           wf = update_online_estimator(bl.wf)))
end
"""
    copy_states(bl::Blend)

Copy every partial-fit state that a [`Blend`](@ref) carries, and rebuild the blend around the copies.

The states are the own `cache` of the `Blend`, the states under its fields, and the states of its members. The state of the prior of its weight finaliser is one too. [`copy_states`](@ref) copies the states under the fields. The generic walk does not enter the vector of the members or the finaliser, so this method copies them, and `partial_fit` stays a value verb.

# Related

  - [`copy_states`](@ref)
  - [`map_blend_members`](@ref)
"""
function copy_states(bl::Blend)
    bl = invoke(copy_states, Tuple{Union{AbstractEstimator, StatsBase.CovarianceEstimator}},
                bl)
    return rebuild_struct(bl,
                          (; members = map_blend_members(copy_states, bl.members),
                           wf = copy_states(bl.wf)))
end
"""
    online_wrapper_path(bl::Blend)

Name the first [`Online`](@ref) declaration in a [`Blend`](@ref), or answer `nothing`.

The walk reads each member first, as `"members[k]"` and the path below it. Then it reads the fields that the generic walk reads, and the prior of the weight finaliser, as `"wf.pe"`. The generic walk does not enter the vector of the members or the finaliser. `Online(blend)` refuses a declaration in the finaliser, as it refuses one in a member. The refit fits the finaliser from the buffer of the `Blend`, and no fold seeds it.

# Related

  - [`online_wrapper_path`](@ref)
  - [`element_path`](@ref)
"""
function online_wrapper_path(bl::Blend)
    path = blend_member_wrapper_path(bl.members)
    if !isnothing(path)
        return tree_path(:members, path)
    end
    path = invoke(online_wrapper_path,
                  Tuple{Union{AbstractEstimator, StatsBase.CovarianceEstimator}}, bl)
    return isnothing(path) ? finaliser_wrapper_path(bl.wf) : path
end
"""
    blend_member_wrapper_path(members::AbstractVector)
    blend_member_wrapper_path(members::TimeDependent)
    blend_member_wrapper_path(member)

Name the first member of a [`Blend`](@ref) that holds an [`Online`](@ref) declaration, as `"[k]"` and the path below it, or answer `nothing`. A schedule answers the path in its entries and in its `default`, as [`online_wrapper_path`](@ref) does, for example `"val[2][1]"` for member 1 of entry 2. An entry that is no vector is read as one member.

# Related

  - [`online_wrapper_path(bl::Blend)`](@ref)
"""
function blend_member_wrapper_path(members::AbstractVector)
    return element_path(online_wrapper_path, members)
end
function blend_member_wrapper_path(members::TimeDependent)
    return schedule_wrapper_path(blend_member_wrapper_path, members)
end
function blend_member_wrapper_path(member)
    return online_wrapper_path(member)
end
"""
    step_online_cap(bl::Blend)

Read the first `max_history` that an [`Online`](@ref) declaration of a member of a [`Blend`](@ref) carries, then of its other fields, or answer `nothing`.

The refusal of a capped row owner of a [`Pipeline`](@ref) reads this cap. A member that keeps a window keeps it in the rows of the `Blend`. A `Blend` that owns the rows of a `Pipeline` thus declares the window of its members.

# Related

  - [`step_online_cap`](@ref)
"""
function step_online_cap(bl::Blend)
    for m in blend_members(bl.members)
        cap = step_online_cap(m)
        if !isnothing(cap)
            return cap
        end
    end
    return invoke(step_online_cap,
                  Tuple{Union{AbstractEstimator, StatsBase.CovarianceEstimator}}, bl)
end
"""
    resolve_member_schedules(f, members::AbstractVector) -> (members′, entries)
    resolve_member_schedules(f, members::TimeDependent) -> (members′, entries)

Replace each Step Schedule in the members of a [`Blend`](@ref) with its value under `f`.

Each member steps and carries its own state. A [`TimeDependent`](@ref) schedule of `members`, or of one member, is thus a Step Schedule. A schedule in a slot that the step of a member reads, such as its prior or its Allocation Set, is one too, see [`resolve_step_schedules`](@ref). The method for a schedule goes on in the vector that it gives. A member under `Online(pipe)` or `Online(blend)` folds no member of its own, so the walk does not go on in it.

# Arguments

  - `f`: The function that gives the value of one schedule.
  - `members`: The `members` field of the `Blend`.

# Returns

  - `members′`: The members with the values in place, or `members` itself when they hold no Step Schedule.
  - `entries::Tuple`: The values, in the order of the members.

# Related

  - [`resolve_step_schedules`](@ref)
  - [`swap_step_schedules`](@ref)
  - [`Blend`](@ref)
"""
function resolve_member_schedules(f, members::AbstractVector)
    resolved = [resolve_step_schedules(f, m) for m in members]
    entries = mapreduce(last, (a, b) -> (a..., b...), resolved; init = ())
    if isempty(entries)
        return members, ()
    end
    return Union{AbstractEstimator, AbstractResult}[first(r) for r in resolved], entries
end
function resolve_member_schedules(f, members::TimeDependent)
    return resolve_schedule_value(resolve_member_schedules, f, members)
end
function resolve_step_schedules(f, bl::Blend)
    members, entries = resolve_member_schedules(f, bl.members)
    return if isempty(entries)
        (bl, ())
    else
        (rebuild_step_estimator(f, bl, (; members = members)), entries)
    end
end
"""
    assert_online_entry(bl::Blend)
    assert_online_entry(members::AbstractVector)
    assert_online_entry(o::Online{<:Blend})

Refuse a [`Blend`](@ref) that cannot take the online step, at the entry of the online arm of the fold loop.

A bare `Blend` passes the checks of [`assert_online_entry`](@ref) for an optimiser. It holds no partial-fit state at entry, and no [`Online`](@ref) declaration where the warm-up leaves it unresolved. Each member then passes its own entry check through [`assert_online_blend_member`](@ref), and so does each member in a vector schedule of `members`.

Under `Online(blend)`, the `Blend` carries no state, and no member or field holds an `Online` of its own. No member folds under a refit, so the cap of such a declaration has no effect. A schedule on the members passes under both forms.

# Validation

  - The checks above. Each refusal throws an `ArgumentError` that names the field.

# Related

  - [`assert_online_entry`](@ref)
  - [`assert_online_blend_member`](@ref)
  - [`partial_fit!(bl::Blend{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Option{<:Union{ReturnsBufferState, PipelineBufferState}}}, rd::ReturnsResult)`](@ref)
"""
function assert_online_entry(bl::Blend)
    invoke(assert_online_entry,
           Tuple{Union{AbstractEstimator, StatsBase.CovarianceEstimator}}, bl)
    # The call above read the entries of a schedule of the whole field.
    return isa(bl.members, TimeDependent) ? nothing : assert_online_entry(bl.members)
end
function assert_online_entry(members::AbstractVector)
    for (k, m) in pairs(members)
        assert_online_blend_member(m, k)
    end
    return nothing
end
function assert_online_entry(o::Online{<:Blend})
    path = online_entry_state(o.est)
    @argcheck(isnothing(path),
              ArgumentError("`Online(blend)` enters the online arm of the fold loop with the Blend carrying a partial-fit state at `$(path)`, and the loop starts cold. Hand the loop the Blend with every `cache` at `nothing`."))
    member = online_wrapper_path(o.est)
    @argcheck(isnothing(member),
              ArgumentError("`Online(blend)` declares a refit of the whole Blend from a buffer of its returns, under which no member folds, and `$(member)` declares an `Online` of its own: it would have no fold to seed, and its `max_history` would be silently ignored. Cap the window of the Blend with `Online(blend; max_history = …)`, or drop the outer wrapper and let each member step and keep its own window."))
    return nothing
end
function assert_online_owner(o::Online{<:Blend}, ::AbstractString)
    return assert_online_entry(o)
end
"""
    assert_online_blend_member(member, k::Integer)

Run the entry check of the online step on one member of a [`Blend`](@ref).

An estimator, a nested `Blend`, a [`Pipeline`](@ref) and an [`Online`](@ref) declaration pass their own [`assert_online_entry`](@ref). A `Pipeline`, bare or under `Online(pipe)`, that starts from prices is refused first, through [`assert_blend_member_returns`](@ref). A Result is held, so it passes.

# Arguments

  - `member`: The member.
  - `k`: Position of the member, for the messages.

# Validation

  - The checks above.

# Returns

  - `nothing`.

# Related

  - [`assert_online_entry(bl::Blend)`](@ref)
"""
function assert_online_blend_member(m, ::Integer)::Nothing
    return assert_online_entry(m)
end
function assert_online_blend_member(p::Pipeline, k::Integer)::Nothing
    assert_blend_member_returns(p, k)
    return assert_online_entry(p)
end
function assert_online_blend_member(o::Online{<:Pipeline}, k::Integer)::Nothing
    assert_blend_member_returns(o.est, k)
    return assert_online_entry(o)
end
function assert_online_blend_member(::AbstractResult, ::Integer)::Nothing
    return nothing
end
"""
    is_time_dependent(o::Online{<:Blend})
    needs_previous_weights(o::Online{<:Blend})
    assert_time_dependent_fold_count(o::Online{<:Blend}, n::Integer, all_binds::Bool = true)

Answer the three traits of the fold loop for `Online(blend)`, as the [`Blend`](@ref) that it wraps.

A `Blend` member and a step of a [`Pipeline`](@ref) can hold the declaration before the warm-up resolves it. The walks of the traits read it there.

# Related

  - [`is_time_dependent(bl::Blend)`](@ref)
  - [`needs_previous_weights(bl::Blend)`](@ref)
"""
is_time_dependent(o::Online{<:Blend}) = is_time_dependent(o.est)
needs_previous_weights(o::Online{<:Blend}) = needs_previous_weights(o.est)
function assert_time_dependent_fold_count(o::Online{<:Blend}, n::Integer,
                                          all_binds::Bool = true)::Nothing
    return assert_time_dependent_fold_count(o.est, n, all_binds)
end
"""
    carry_fold_state(bl::Blend, res::BlendResult,
                     umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)

Write the memory of the fit of a fold into the members of a [`Blend`](@ref).

Each member of a `Blend` fits on the returns of the call. The universe of a member is then the universe of the `Blend`, as for an inner optimiser of a [`Stacking`](@ref). The method writes the memory of the Result of each member into the member, through [`carry_blend_member`](@ref). The map `umap` of the universe reaches each member.

The memory reaches the members under both forms of the online step. Under the member step each member folds. Under the refit `Online(blend)` the members are batch configuration, and each fold fits them again.

A member with a zero Combination Weight has no Result, and a Result member holds no memory, so both stay unchanged. A [`TimeDependent`](@ref) schedule of the members stays unchanged, because a schedule replaces the members at each fold.

# Algorithm

 1. Dispatch on the optimisation result `res`. A fallback result takes the generic method, which returns `bl` unchanged.
 2. Carry the Results `res.res` into the members through [`carry_blend_member`](@ref), with the names of the assets of the call, `res.pr.nx`. A vector of members carries each Result into its member. A schedule of the whole field `members` takes the generic method and does not change, as the field `opti` of a `Stacking` does.
 3. Return `bl` when no member changed, and `bl` rebuilt around the new members otherwise.

# Arguments

  - `bl`: The threaded `Blend`.
  - `res`: The optimisation result of the prediction of the fold.
  - `umap`: The map of the universe of the call, as the method of [`carry_fold_state`](@ref) for HRP takes it.

# Returns

  - `bl`: The `Blend` with the new memories, or `bl` itself.

# Related

  - [`carry_fold_state`](@ref)
  - [`carry_blend_member`](@ref)
  - [`Blend`](@ref)
"""
function carry_fold_state(bl::Blend, res::BlendResult,
                          umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)
    members = carry_blend_member(bl.members, res.res, umap, res.pr.nx)
    return members === bl.members ? bl : rebuild_struct(bl, (; members = members))
end
"""
    carry_blend_member(member, res, umap, nx::AbstractVector)
    carry_blend_member(p::Pipeline, res::PipelineResult, umap, nx::AbstractVector)
    carry_blend_member(members::AbstractVector, ress::AbstractVector, umap, nx::AbstractVector)

Write the memory of the Result `res` of one member of a [`Blend`](@ref) into the member.

An optimisation estimator member fits on the returns of the call, and its memory takes the map `umap` of the call, through [`carry_fold_state`](@ref). A [`Pipeline`](@ref) member keeps the memory of its optimisation step over its input universe, through [`carry_optimisation_step`](@ref). The map goes from the assets of its fit, `res.ctx.returns.nx`, to that universe.

  - A `Pipeline` that starts from returns fits on the returns of the call, so its input universe is the universe of the `Blend`. The map of its fit to the call is composed with `umap`. A view of the `Blend` views the memory with the steps of the member, see [`blend_member_view(p::Pipeline, i, X::MatNum)`](@ref).
  - A `Pipeline` that starts from prices reads the prices of the `Pipeline` that holds the `Blend`, and a universe step cuts no prices. Its input universe is the universe of those prices, so `umap` does not reach it.

# Arguments

  - `member`, `p`: The member.
  - `members`, `ress`: The vector of the members of the `Blend`, and their Results in the same order. Each Result goes into its member, and the method returns `members` itself when no member changed.
  - `res`: The Result of the member, or `nothing` for a member with a zero Combination Weight.
  - `umap`: The map of the universe of the call, or `nothing`.
  - `nx`: The names of the assets of the call.

# Returns

  - The member with the new memory, or the member itself. For `members`, the vector of the new members, or `members` itself.

# Related

  - [`carry_fold_state(bl::Blend, res::BlendResult, umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)`](@ref)
  - [`carry_optimisation_step`](@ref)
  - [`universe_map`](@ref)
"""
function carry_blend_member(member, res, umap, ::AbstractVector)
    return carry_fold_state(member, res, umap)
end
function carry_blend_member(members::AbstractVector, ress::AbstractVector, umap,
                            nx::AbstractVector)
    carried = map((m, r) -> carry_blend_member(m, r, umap, nx), members, ress)
    return all(map(===, carried, members)) ? members : carried
end
function carry_blend_member(p::Pipeline, res::PipelineResult, umap, nx::AbstractVector)
    ctx = getfield(res, :ctx)
    return carry_optimisation_step(p, ctx.opt) do
        if :prices in pipe_reads(p)
            return universe_map(input_universe(ctx.prices), ctx.returns.nx)
        end
        fmap = universe_map(nx, ctx.returns.nx)
        if isnothing(umap)
            return fmap
        elseif isnothing(fmap)
            return umap
        end
        return umap[1][fmap[1]], umap[2]
    end
end
function fold_context_names(bl::Blend)
    return fold_context_names(bl.cache)
end
fold_context_names(cache::ReturnsBufferState) = cache.nx
fold_context_names(cache::PipelineBufferState) = input_universe(cache.data)
"""
    read_out_owner(opt::AbstractPortfolioOptimiser, gsrc::Nothing)
    read_out_owner(opt::Union{PreviousWeights, OnlinePortfolioSelection}, gsrc::ExcessSource)
    read_out_owner(opt::AbstractPortfolioOptimiser, gsrc::ExcessSource)
    read_out_owner(opt::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio},
                   gsrc::ExcessSource)
    read_out_owner(bl::Blend, gsrc::ExcessSource)

Read out the optimiser that owns the rows of a folded [`Pipeline`](@ref), without the gaps of a vector benchmark of its group.

The batch step of the Pipeline drops a gap before the optimiser, and each of its fallbacks, reads the returns data ([`run_group_step`](@ref)). The context of an optimiser keeps every row, because the other steps of the Pipeline read it. The gaps thus go here.

# Algorithm

The method that Julia selects is the algorithm.

 1. With no source: read the optimiser out through [`optimise`](@ref) with no returns.
 2. A [`PreviousWeights`](@ref) or an [`OnlinePortfolioSelection`](@ref) head: the same, because its recursion and its fallback folded the rows with no gap.
 3. Any other optimiser holds a prior: rebuild its rows with [`batch_from_state`](@ref), and solve it over them with no fallback. The prior marks the gaps, and the head drops them. When the solve fails, drop the gaps with [`shared_series_view`](@ref), and run the fallbacks over the rows left with [`read_out_fallback`](@ref). A fallback of a head that stands alone drops by its own rule instead, in batch and online.
 4. A head that holds no prior: rebuild its rows, drop the gaps, and run the batch path over the rows left with [`batch_optimise`](@ref).
 5. A [`Blend`](@ref): rebuild and cut its rows in the same way, and read it out over them with [`read_out_blend`](@ref).

# Arguments

  - `opt`, `bl`: The stepped optimiser.
  - `gsrc`: The source of the gap drop of the owner, see [`pipeline_gap_sources`](@ref).

# Returns

  - `res::AbstractOptimisationResult`: The result of the batch fit over the rows with no gap.

# Related

  - [`fit_owner_from_state`](@ref)
  - [`fold_optimiser`](@ref)
"""
function read_out_owner(opt::AbstractPortfolioOptimiser, ::Nothing)
    return optimise(opt)
end
function read_out_owner(opt::Union{PreviousWeights, OnlinePortfolioSelection},
                        ::ExcessSource)
    return optimise(opt)
end
function read_out_owner(opt::AbstractPortfolioOptimiser, gsrc::ExcessSource)
    head, rd = batch_from_state(opt)
    assert_batch_entry(head, "`optimise`")
    head = reset_time_dependent_estimator(head)
    res = batch_optimise(rebuild_struct(head, (; fb = nothing)), rd)
    return read_out_fallback(head, res, shared_series_view(rd, gsrc, false))
end
function read_out_owner(opt::Union{EqualWeighted, RandomWeighted,
                                   BestConstantRebalancedPortfolio}, gsrc::ExcessSource)
    opt, rd = batch_from_state(opt)
    return batch_optimise(opt, shared_series_view(rd, gsrc, false))
end
function read_out_owner(bl::Blend, gsrc::ExcessSource)
    bl = reset_time_dependent_estimator(bl)
    return read_out_blend(bl, shared_series_view(returns_result(bl), gsrc, false))
end
