"""
    fit_fold_result(opt::AbstractNonFiniteAllocationOptimisationEstimator, rd::ReturnsResult, train_idx::VecInt, cols)
    fit_fold_result(opt::AbstractNonFiniteAllocationOptimisationEstimator, rd::ReturnsResult, ::Nothing, cols)

Fits the estimator of one fold. Dispatch on `train_idx` selects the arm.

These are the two arms of the estimator form of [`fit_and_predict`](@ref). A training window selects the refit that every fold of the batch arms runs, `optimise(opt, port_opt_view(rd, train_idx, cols))`. `nothing` means that the estimator holds its window, because the online arm of [`fold_loop`](@ref) folded every row of it. This arm calls `optimise(opt)` with no returns. That call rebuilds the returns data from the state and runs the batch path over it. When `cols` is not `:`, the caller takes the asset view of `opt` before either arm, so it slices a stepped estimator and a cold one by asset in the same way.

# Arguments

  - `opt`: The estimator of the fold, already viewed by asset.
  - `rd`: The returns data of the fold. The arm with no training window does not read it.
  - `train_idx`: The training window of the fold, or `nothing` for a stepped estimator.
  - `cols`: The asset columns of the fold. The arm with no training window does not read them.

# Validation

  - On the arm with no training window, everything that `optimise(opt)` refuses. A cold estimator holds no window, and `optimise(opt)` refuses it with an `ArgumentError`.

# Returns

  - `res::AbstractOptimisationResult`: The fitted result of the fold.

# Related

  - [`fit_and_predict`](@ref)
  - [`online_folds`](@ref)
  - [`optimise`](@ref)
  - [`Fold`](@ref)
"""
function fit_fold_result(opt::AbstractNonFiniteAllocationOptimisationEstimator,
                         rd::ReturnsResult, train_idx::VecInt, cols)
    return optimise(opt, port_opt_view(rd, train_idx, cols))
end
function fit_fold_result(opt::AbstractNonFiniteAllocationOptimisationEstimator,
                         ::ReturnsResult, ::Nothing, ::Any)
    return optimise(opt)
end
function fit_and_predict(opt::AbstractNonFiniteAllocationOptimisationEstimator,
                         rd::ReturnsResult, train_idx::Option{<:VecInt},
                         test_idx::VecInt_VecVecInt, cols = :; kwargs...)
    if !isa(cols, Colon)
        opt = port_opt_view(opt, cols, rd.X)
    end
    #! Add ability to do callbacks
    res = fit_fold_result(opt, rd, train_idx, cols)
    return StatsAPI.predict(res, rd, test_idx, cols; kwargs...)
end
"""
    online_step_fold(est, rd::Prices_RR)
    online_step_fold(est::ScheduledOnlineEstimator, rd::Prices_RR)
    online_step_fold(res::AbstractOptimisationResult, rd::Prices_RR)

Folds the rows that a fold gained into the estimator that the online arm threads.

The default is [`partial_fit!`](@ref). The step reads no schedule. [`swap_step_schedules`](@ref) already put the entry of the fold in each slot that the step reads, and those slots alone are Step Schedules. Every schedule that is left sits in another field. The call with no data that fits the fold reads that field, and it resolves the schedule itself. The programme that this call solves reads a scheduled weight bound, and the buffer that the step fills never reads it.

A [`ScheduledOnlineEstimator`](@ref) steps the estimator that it holds. A schedule of optimisers can give a precomputed result at a fold, which folds nothing and returns itself.

# Arguments

  - `est`: The estimator that the loop threads, with the schedules that the step does not read unresolved.
  - `res`: A precomputed result, which the entry of a fold gave.
  - `rd`: The rows that the fold gained, as returns, or as the prices that a [`Pipeline`](@ref) threads.

# Validation

  - Everything that [`partial_fit!`](@ref) refuses on `est` and `rd`.

# Returns

  - `est`: The estimator, with the rows of the fold folded in and its schedules unresolved.

# Related

  - [`thread_online_folds!`](@ref)
  - [`partial_fit!`](@ref)
  - [`swap_step_schedules`](@ref)
  - [`ScheduledOnlineEstimator`](@ref)
"""
function online_step_fold(est, rd::Prices_RR)
    return partial_fit!(est, rd)
end
"""
    one_previous_portfolio(est, w_prev::VecNum)
    one_previous_portfolio(est, w_prev::VecVecNum)

Returns the one portfolio that a fold reads as its previous weights, and refuses a population.

[`fold_loop`](@ref) passes the weights of the previous fold to [`factory`](@ref) when `est` [`needs_previous_weights`](@ref). A term that reads them measures the trade from one portfolio. A turnover, a tracking error, a fee, and a custom constraint or objective are such terms. A frontier sweep gives a population, with one portfolio per sweep point. Each fold resolves the span of its frontier from its own data, so point `k` at one fold and point `k` at the next fold sit at different return levels. No portfolio of the population is the previous one. So the loop refuses the combination by name, and it does not charge the term against a portfolio that it would have to choose. Fold 1 reads no previous weights, so the refusal comes after the solve of fold 1. The batch arms and the online arm refuse alike.

# Arguments

  - `est`: The estimator of the fold. The error names its type.
  - `w_prev`: The weights that the previous fold gives.

# Validation

  - `w_prev` is one portfolio. The second method throws an `ArgumentError`, because a population holds more than one.

# Returns

  - `w_prev::VecNum`: The weights, unchanged.

# Related

  - [`fold_loop`](@ref)
  - [`previous_weights`](@ref)
  - [`needs_previous_weights`](@ref)
  - [`Frontier`](@ref)
"""
function one_previous_portfolio(::Any, w_prev::VecNum)
    return w_prev
end
"""
    carry_fold_state(est, pred, umap = nothing)
    carry_fold_state(est, pred::PredictionResult)

Write the memory of the fit of a fold into the estimator that the online arm threads.

A member above the prior can keep a memory of its last fit, as a [`SpectralSeriation`](@ref) in the seriation of [`HierarchicalRiskParity`](@ref) or of [`SchurComplementHierarchicalRiskParity`](@ref) does. The fit of a fold reads the threaded estimator and returns a prediction, so the arm writes the memory back after the fit, through this function.

A prediction gives its optimisation result `pred.res` to the method of `est`. A [`Stacking`](@ref) forwards the memory to its inner and outer optimisers, a [`Blend`](@ref) to its members, and a [`Pipeline`](@ref) to its optimisation step. The method for a `Pipeline` takes the prediction itself, because it also reads the names of the assets of the fold. The generic method returns `est`, because most estimators keep no memory of their fit. An ordinary walk-forward fits each fold from the configuration, so it keeps no memory, and it does not call this function.

# Arguments

  - `est`: The threaded estimator, before its schedules resolve.
  - `pred`: The prediction of the fold, or the optimisation result of the prediction.
  - `umap`: The map of the universe of the fold, which the method for a `Pipeline` gives. The generic method does not read it.

# Returns

  - `est`: The estimator with the memory of the fit, or `est` itself.

# Related

  - [`thread_online_folds!`](@ref)
  - [`SpectralSeriationState`](@ref)
"""
function carry_fold_state(est, ::Any, ::Any = nothing)
    return est
end
function carry_fold_state(est, pred::PredictionResult)
    return carry_fold_state(est, pred.res)
end
function one_previous_portfolio(est, w_prev::VecVecNum)
    return throw(ArgumentError("`$(typeof(est).name.name)` reads the previous fold's weights (`needs_previous_weights` is `true`), but the previous fold gave a population of $(length(w_prev)) portfolios, one per point of a frontier sweep. Each fold resolves its own frontier span from its own data, so a sweep point at one fold is not the same portfolio as the point with the same index at the next fold, and no one portfolio is the previous one. A frontier sweep and a term that reads the previous weights (a turnover, a tracking error, a fee, or a custom constraint or objective on the weights) contradict each other in a walk-forward. Optimise one portfolio per fold, or fix the previous weights of the term, for example `fixed = true` on a turnover, so that no fold reads them."))
end
"""
    place_fold_weights(est, rd, prev, w)
    place_fold_weights(est::ScheduledOnlineEstimator, rd, prev, w)
    place_fold_weights(pipe::AbstractPipelineEstimator, rd, prev::PredictionResult, w::VecNum_VecVecNum)

Place the weights `w` of the fold `prev` on the assets of the input data `rd` of the next fold.

Every reader of the previous weights indexes them by the assets of `rd`: [`factory`](@ref), the [`TimeDependentContext`](@ref) and [`predict`](@ref). The Result of an optimiser holds one weight for each asset of `rd`, so the fallback returns `w` itself. A step of a [`Pipeline`](@ref) can keep other assets at each fold, so its weights are over the assets that `prev` kept. The method for a `Pipeline` finds each of these assets by its name.

# Algorithm

The method that Julia selects is the algorithm.

 1. An optimiser, or a fold with no previous weights: return `w`.
 2. A [`ScheduledOnlineEstimator`](@ref): place the weights for the estimator that it holds.
 3. A `Pipeline`: find the position in `rd` of each asset of `prev` with [`universe_index`](@ref). With no index, the two universes are the same, or a callable step states a universe of its own, so return `w`. Otherwise put each weight at its position, with a zero at each other asset, through [`scatter_weights`](@ref).

The names of `prev` leave out the assets off the Investable Mask of its Result. Their weight is zero, so step 3 views `w` at the Investable Mask of the Result first.

# Arguments

  - `est`: The estimator of the fold loop.
  - `rd`: The input data of the fold, prices or returns.
  - `prev`: The prediction of the last threadable fold, or `nothing`.
  - `w`: The weights that [`previous_weights`](@ref) reads from `prev`, one portfolio or a population, or `nothing`.

# Returns

  - `w::Option{<:VecNum_VecVecNum}`: The weights over the assets of `rd`.

# Related

  - [`fold_loop`](@ref)
  - [`previous_weights`](@ref)
  - [`universe_index`](@ref)
  - [`result_investable_mask`](@ref)
"""
function place_fold_weights(::Any, ::Any, ::Any, w)
    return w
end
"""
    step_context(td::Bool, i::Integer, n::Integer, rd, train_idx, test_idx, w_prev, path_id)

Returns the context against which the online arm resolves the Step Schedules of fold `i`, or `nothing` when `td` is `false`.

A usual run carries no Step Schedule. [`thread_online_folds!`](@ref) reads the type of the threaded estimator once per call, and not once per fold. The estimator keeps its schedules unresolved from fold to fold, so one answer holds for every fold.

The per-fold copy of [`fold_loop`](@ref) builds the same record later in the fold, before the callback fits it. Both places call the constructor of [`TimeDependentContext`](@ref) with the same arguments, so [`swap_step_schedules`](@ref) and the call with no data of fold `i` resolve a schedule against equal records.

# Arguments

  - `td`: Whether the threaded estimator carries a Step Schedule.
  - `i`, `n`, `rd`, `train_idx`, `test_idx`, `w_prev`, `path_id`: As the constructor of [`TimeDependentContext`](@ref) takes them.

# Returns

  - `ctx::Option{<:TimeDependentContext}`: The context of the fold, or `nothing`.

# Related

  - [`TimeDependentContext`](@ref)
  - [`swap_step_schedules`](@ref)
  - [`ScheduledOnlineEstimator`](@ref)
"""
function step_context(td::Bool, i::Integer, n::Integer, rd, train_idx, test_idx, w_prev,
                      path_id)
    return if td
        TimeDependentContext(i, n, rd, train_idx, test_idx, w_prev, path_id)
    else
        nothing
    end
end
"""
$(DocStringExtensions.TYPEDEF)

Estimator that the online arm of the fold loop threads under a Step Schedule.

[`thread_online_folds!`](@ref) threads it when a [`TimeDependent`](@ref) schedule sits in a slot that carries a partial-fit state. Three kinds of slot carry the state of an online walk-forward. The first is the `pe` of the optimiser that steps, and the second is the place of an optimiser itself. The third is a field that the step of an [`OnlinePortfolioSelection`](@ref) reads at every row, at any depth below its `set` or its rule. A schedule in such a slot is a **Step Schedule**. The step of a fold needs the entry of the fold in the slot, and the next fold needs the schedule again. This estimator holds the two apart. `est` is the configuration with its schedules. `step` is the same estimator with the entries of the last fold in place of the Step Schedules, and it carries the state.

[`swap_step_schedules`](@ref) decides at each fold whether `step` goes on. It compares the entries of the fold with `entries` by `===`, which is the only test of sameness. Two priors that hold no array are the same when their types and their fields are the same. A function that builds such a prior again at each fold thus gives the same entry.

Two priors that hold two arrays are not the same, also when the arrays hold equal numbers. The loop then fits the entry again. That costs time, and it does not change a weight.

The Result of an online run with a Step Schedule carries this estimator in its field `opt`. [`Resume`](@ref) continues from it. `optimise(res.opt)`, `fit(res.opt)` for a [`Pipeline`](@ref), `fit_and_predict(res.opt, rd, nothing, test_idx)` and `partial_fit(res.opt, rows)` read and step the entry of the last fold. They have no fold, so a schedule in any other field, such as the fees or the bounds of the weights, gives its `default`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ScheduledOnlineEstimator(;
        est,
        entries = nothing,
        step = nothing
    ) -> ScheduledOnlineEstimator

Keywords correspond to the struct's fields. The online arm builds it, see [`step_scheduled_estimator`](@ref).

# Related

  - [`step_scheduled_estimator`](@ref)
  - [`swap_step_schedules`](@ref)
  - [`resolve_step_schedules`](@ref)
  - [`thread_online_folds!`](@ref)
  - [`fit_and_predict`](@ref)
  - [`Resume`](@ref)
"""
@concrete struct ScheduledOnlineEstimator <: AbstractEstimator
    """
    The configuration, with its schedules and with no state.
    """
    est
    """
    The entries of the Step Schedules that `step` holds, in the order in which the step meets them, or `nothing` before the first fold.
    """
    entries
    """
    The estimator that folds, with `entries` in place of the Step Schedules, or `nothing` before the first fold.
    """
    step
end
function ScheduledOnlineEstimator(; est, entries = nothing,
                                  step = nothing)::ScheduledOnlineEstimator
    return ScheduledOnlineEstimator(est, entries, step)
end
"""
    resolve_step_schedules(f, est) -> (est′, entries)
    resolve_step_schedules(f, td::TD_OptE_Opt) -> (est′, entries)

Replaces each Step Schedule of `est` with its value under `f`.

A Step Schedule is a [`TimeDependent`](@ref) in a slot that carries a state from fold to fold. The walk visits the slots that the online step folds, and no other slot. A schedule in any other field stays as it is, because the loop resolves it on the copy that it fits at each fold.

Each family of estimators whose step has a slot that takes a schedule gives its own method:

  - An optimiser that holds a prior, in `pe`. A JuMP head and a hierarchical head pass the walk on to the optimiser in `opt`.
  - An [`OnlinePortfolioSelection`](@ref), in every field that its recursion reads and at any depth below it, see [`step_schedule_fields`](@ref). These are its Allocation Set `set` and its rule `rule`, with the leaders of the rule. Its allocation at each row depends on them, so its state describes a run under them.
  - A [`PreviousWeights`](@ref), in its fallback `fb`, which steps with it.
  - A [`Blend`](@ref), in its field `members`, in one member, and in each slot of a member.
  - A [`Pipeline`](@ref), in the step that owns the rows, see [`pipeline_row_owner`](@ref).
  - A schedule of optimisers in the place of the estimator. Its value can hold a Step Schedule of its own, and the walk goes on in it.

The generic method answers `est` and no entry. It takes every other estimator, `Online(pipe)` and `Online(blend)` among them. Under those two no member folds, so no schedule in them is a Step Schedule.

# Arguments

  - `f`: The function that gives the value of one schedule. The walk does not go on in a value that is itself a schedule, so `f = identity` lists the Step Schedules. It builds no estimator. The entry check passes a [`StepScheduleMask`](@ref).
  - `est`, `td`: The estimator.

# Validation

  - The value of a schedule of optimisers passes [`assert_time_dependent_optimiser`](@ref).
  - Everything that the constructor of an estimator refuses for a value in its slot.

# Returns

  - `est′`: The estimator with the values in place, or `est` itself when it holds no Step Schedule.
  - `entries::Tuple`: The values, in the order of the walk. It is empty when `est` holds no Step Schedule.

# Related

  - [`ScheduledOnlineEstimator`](@ref)
  - [`swap_step_schedules`](@ref)
  - [`assert_online_entry`](@ref)
"""
function resolve_step_schedules(::Any, est)
    return est, ()
end
function resolve_step_schedules(f, td::TD_OptE_Opt)
    est, entries = resolve_schedule_value(resolve_step_schedules, f, td)
    if !isa(est, TimeDependent)
        assert_time_dependent_optimiser(est)
    end
    return est, entries
end
"""
    resolve_schedule_value(walk, f, td::TimeDependent) -> (est, entries)
    resolve_schedule_value(walk, f, x) -> (x, ())

Replaces one Step Schedule with its value under `f`, and goes on in that value with `walk`. A value `x` that is not a schedule comes back with no entry.

A value can hold schedules of its own, and they resolve at the same fold. The value of `td` is the first of `entries`, and the entries that `walk` finds in it follow. A value that is itself a schedule ends the walk.

# Arguments

  - `walk`: The walk of the slot of `td`, called as `walk(f, value)`. A slot that holds a whole estimator passes [`resolve_step_schedules`](@ref), and a field that the step reads passes [`resolve_slot_schedules`](@ref). The members of a [`Blend`](@ref) pass [`resolve_member_schedules`](@ref).
  - `f`: The function that gives the value of one schedule.
  - `td`: The schedule.
  - `x`: A value that is not a schedule.

# Related

  - [`resolve_step_schedules`](@ref)
"""
function resolve_schedule_value(walk::W, f, td::TimeDependent) where {W}
    val = f(td)
    if isa(val, TimeDependent)
        return val, (val,)
    end
    est, entries = walk(f, val)
    return est, (val, entries...)
end
function resolve_schedule_value(::Any, ::Any, x)
    return x, ()
end
"""
    threaded_schedule(td::TimeDependent)

Returns the schedule `td` with `bind = :threaded`, for a field beside a resolved Step Schedule.

The online arm puts the value of fold `i` in a Step Schedule, and it leaves the other schedules of the estimator in place. A constructor checks a static value against every entry of a schedule beside it, see [`assert_time_dependent_substitution`](@ref). That rule is wrong here. The value of fold `i` meets entry `i` and never the other entries. A constructor makes no such check when a schedule binds `:threaded`. The per-fold copy puts the entry of the fold beside the value, and its constructor checks the pair, as in the batch run.

The schedule resolves as one that binds `:outermost`. It keeps its entries and its `default`, so every other reader sees the schedule of the user. The constructor of a [`TimeDependent`](@ref) refuses `:threaded`, so this function is the one source of it. A view or a [`factory`](@ref) of such a schedule keeps the `bind`, because it rebuilds the schedule with [`rebuild_struct`](@ref).

# Related

  - [`rebuild_step_estimator`](@ref)
  - [`time_dependent_stand_in`](@ref)
  - [`TimeDependent`](@ref)
"""
function threaded_schedule(td::TimeDependent)
    return typeof(td)(td.val, :threaded, td.default)
end
"""
    rebuild_step_estimator(f, est, repl::NamedTuple)
    rebuild_step_estimator(::typeof(identity), est, ::NamedTuple)

Rebuilds `est` with the values `repl` of its Step Schedules in place, through [`rebuild_struct`](@ref).

Each other schedule that this fold loop resolves in a field of `est` becomes a [`threaded_schedule`](@ref). The constructor then pairs no value of `repl` with the entry of another fold. A schedule of an inner fold loop stays as it is, see [`inner_fold_fields`](@ref). With `f = identity` every value is the schedule itself, so the second method returns `est` and builds nothing.

# Arguments

  - `f`: The function that gave the values.
  - `est`: The estimator.
  - `repl`: The values, under the names of [`time_dependent_candidate_fields`](@ref).

# Validation

  - Everything that the constructor of `est` refuses for the values of `repl`.

# Related

  - [`resolve_step_schedules`](@ref)
  - [`time_dependent_fields`](@ref)
"""
function rebuild_step_estimator(::Any, est, repl::NamedTuple)
    fns = filter(f -> !haskey(repl, f) && isa(time_dependent_slot(est, f), TimeDependent),
                 time_dependent_fields(est))
    rest = NamedTuple{fns}(map(f -> threaded_schedule(time_dependent_slot(est, f)), fns))
    return rebuild_struct(est, merge(rest, repl))
end
function rebuild_step_estimator(::typeof(identity), est, ::NamedTuple)
    return est
end
"""
$(DocStringExtensions.TYPEDEF)

Masks the slots of an estimator whose wrappers a fold resolves.

The entry checks of the online arm look for an [`Online`](@ref) that nothing resolves. A Step Schedule and the fallback of a selection head are no such place. A fold resolves the wrappers of an entry there when it takes the entry. The mask takes them out at any depth, in a [`Blend`](@ref) and in a [`Pipeline`](@ref) too. The check then reads the rest of the tree.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    StepScheduleMask(f) -> StepScheduleMask

# Related

  - [`assert_online_entry`](@ref)
  - [`mask_head_fallback`](@ref)
  - [`resolve_step_schedules`](@ref)
"""
@concrete struct StepScheduleMask
    """
    The function that gives the value which stands in for one Step Schedule. The mask also calls it on a fallback that it takes out, and drops the answer.
    """
    f
end
function (mask::StepScheduleMask)(td::TimeDependent)
    return mask.f(td)
end
"""
    mask_head_fallback(f, fb) -> (fb′, entries)
    mask_head_fallback(mask::StepScheduleMask, fb) -> (fb′, entries)

Takes the fallback `fb` of an [`OnlinePortfolioSelection`](@ref) head out of the walk of a [`StepScheduleMask`](@ref), when it holds a Step Schedule.

Such a fallback does not step. The head keeps its rows, and [`fallback_result`](@ref) resolves the wrappers of the entry at the fold that fits it. A fallback that steps with the head stays. The walk goes on in it, because its own fallback can hold such a schedule. For any other `f` the fallback is no Step Schedule of the head, so the first method changes nothing.

# Related

  - [`StepScheduleMask`](@ref)
  - [`resolve_step_schedules`](@ref)
  - [`holds_step_schedule`](@ref)
  - [`fallback_result`](@ref)
"""
function mask_head_fallback(::Any, fb)
    return fb, ()
end
function mask_head_fallback(mask::StepScheduleMask, fb)
    if holds_step_schedule(fb)
        mask.f(fb)
        return nothing, (nothing,)
    end
    return resolve_step_schedules(mask, fb)
end
"""
    step_scheduled_estimator(est)

Puts an estimator that holds a Step Schedule in a [`ScheduledOnlineEstimator`](@ref), and returns every other estimator unchanged.

An estimator with no schedule, and one whose schedules are all in fields with no state, threads through the online arm as it is.

# Related

  - [`online_folds`](@ref)
  - [`resolve_step_schedules`](@ref)
"""
function step_scheduled_estimator(est)
    return holds_step_schedule(est) ? ScheduledOnlineEstimator(; est = est) : est
end
"""
    holds_step_schedule(td::TimeDependent) -> Bool
    holds_step_schedule(est) -> Bool

Answers whether an estimator holds a Step Schedule, so that its state is that of one entry.

A schedule in the place of the estimator is one. In any other estimator, [`resolve_step_schedules`](@ref) finds them. An estimator with no schedule answers before that walk, and the walk builds no estimator.

Two callers read it. [`step_scheduled_estimator`](@ref) reads it at the root of an online walk-forward. An [`OnlinePortfolioSelection`](@ref) head reads it on its fallback, because a fallback with such a schedule does not step with the head, see [`step_fallback`](@ref).

# Arguments

  - `td`, `est`: The estimator, or a schedule in its place.

# Returns

  - `flag::Bool`: Whether the estimator holds a Step Schedule.

# Related

  - [`resolve_step_schedules`](@ref)
  - [`step_scheduled_estimator`](@ref)
  - [`step_fallback`](@ref)
"""
function holds_step_schedule(::TimeDependent)::Bool
    return true
end
function holds_step_schedule(est)::Bool
    return is_time_dependent(est) && !isempty(last(resolve_step_schedules(identity, est)))
end
"""
    swap_step_schedules(est, ctx, last_end::Integer, pws)
    swap_step_schedules(est::ScheduledOnlineEstimator, ctx::TimeDependentContext, last_end::Integer, pws)

Puts the entries of a fold in place of the Step Schedules, before the fold steps.

The generic method changes nothing. It takes every estimator with no Step Schedule, and it costs that estimator nothing.

A state describes the rows that its own estimator folded. When a schedule swaps the estimator, the state of the old one says nothing about the new one. The new one starts cold and folds every row that the fold trains on. The fold then has the state of an online run of the new entry alone, and the weights of the batch fit. The refit is exact, and no other form is built. A buffer under `Online(pe; max_history)` keeps the last rows of that range, as it does in a run with one prior.

The refit covers the whole estimator and not the one slot. The Fold Context of the optimiser and the prior of its weight finaliser take their cap and their columns from the prior in `pe`. In a [`Blend`](@ref) the swap of one member fits every member again. A swap in the `set` or in the rule of an [`OnlinePortfolioSelection`](@ref) runs its recursion again from the Start Allocation. The cost is one pass over the rows that the fold trains on, as in the batch walk-forward.

A swap also starts the fold memory of [`carry_fold_state`](@ref) cold.

# Algorithm

 1. Resolve each Step Schedule of `est.est` at the fold of `ctx`, with [`resolve_step_schedules`](@ref), giving `step` and `entries`. Each schedule is called once in a fold. The other schedules stay in `step`, see [`rebuild_step_estimator`](@ref), and the per-fold copy resolves them.
 2. When `entries === est.entries`, return `est` and `last_end` unchanged.
 3. Refuse a `step` that is not configuration alone with [`assert_online_entry`](@ref), and a head whose fee has no source with [`assert_online_fee_source`](@ref). The entries of a function schedule meet these checks here for the first time.
 4. Resolve the [`Online`](@ref) wrappers of `step`, those of its entries among them, with [`update_online_estimator`](@ref).
 5. Return the [`ScheduledOnlineEstimator`](@ref) around the cold `step`, and the row before the first training row. The step of the fold then folds every row up to the end of the training window.

# Arguments

  - `est`: The threaded estimator.
  - `ctx`: The context of the fold, or `nothing` when `est` holds no Step Schedule.
  - `last_end`: The last row that `est` has folded.
  - `pws`: The Previous-Weights Source of the scheme, or `nothing`.

# Validation

  - Everything that [`resolve_step_schedules`](@ref), [`assert_online_entry`](@ref) and [`assert_online_fee_source`](@ref) refuse.

# Returns

  - `est`: The estimator that the fold steps.
  - `last_end::Integer`: The last row that it has folded.

# Related

  - [`thread_online_folds!`](@ref)
  - [`ScheduledOnlineEstimator`](@ref)
  - [`TimeDependentContext`](@ref)
"""
function swap_step_schedules(est, ::Option{<:TimeDependentContext}, last_end::Integer,
                             ::Any)
    return est, last_end
end
function swap_step_schedules(est::ScheduledOnlineEstimator, ctx::TimeDependentContext,
                             last_end::Integer, pws)
    step, entries = resolve_step_schedules(td -> time_dependent_value(td, ctx), est.est)
    if entries === est.entries
        return est, last_end
    end
    assert_online_entry(step)
    assert_online_fee_source(step, pws)
    est = rebuild_struct(est, (; entries = entries, step = update_online_estimator(step)))
    return est, first(ctx.train_idx[1]) - 1
end
"""
    stepped_estimator(est)
    stepped_estimator(est::ScheduledOnlineEstimator)

Returns the estimator that holds the state of a fold, which the fold fits.

It is `est` itself, except for a [`ScheduledOnlineEstimator`](@ref), whose `step` holds the state.

# Related

  - [`thread_online_folds!`](@ref)
  - [`ScheduledOnlineEstimator`](@ref)
"""
function stepped_estimator(est)
    return est
end
function stepped_estimator(est::ScheduledOnlineEstimator)
    return est.step
end
function online_step_fold(est::ScheduledOnlineEstimator, rd::Prices_RR)
    return rebuild_struct(est, (; step = online_step_fold(est.step, rd)))
end
function online_step_fold(res::AbstractOptimisationResult, ::Prices_RR)
    # A schedule of optimisers can predict from a precomputed result at a fold.
    return res
end
function partial_fit!(est::ScheduledOnlineEstimator, rd::Prices_RR)
    return online_step_fold(est, rd)
end
function optimise(est::ScheduledOnlineEstimator; kwargs...)
    return optimise(est.step; kwargs...)
end
function fit_and_predict(est::ScheduledOnlineEstimator, rd::Prices_RR,
                         train_idx::Option{<:VecInt}, test_idx::VecInt_VecVecInt, cols = :;
                         kwargs...)
    return fit_and_predict(est.step, rd, train_idx, test_idx, cols; kwargs...)
end
function place_fold_weights(est::ScheduledOnlineEstimator, rd, prev, w)
    return place_fold_weights(est.est, rd, prev, w)
end
function carry_fold_state(est::ScheduledOnlineEstimator, pred::PredictionResult)
    return rebuild_struct(est, (; step = carry_fold_state(est.step, pred)))
end
"""
    thread_online_folds!(predictions, fit_fold, est, folds, prev; rd, train_idx, test_idx, n, last_end, pws, path_id)

Folds and reads out the folds `folds` of a walk-forward, and threads `est` from one fold to the next.

The online arm and the resumed arm of [`fold_loop`](@ref) share this body, so a resume continues the loop that started the run.

# Algorithm

 1. Test once whether `est` is a [`ScheduledOnlineEstimator`](@ref), which alone holds a Step Schedule, giving `td_flag`.
 2. For each fold `i` in `folds`, take the last row of its training window, giving `stop`.
 3. Read the weights of `prev` with [`previous_weights`](@ref), and place them on the assets of `rd` with [`place_fold_weights`](@ref). Build the context of the fold with them through [`step_context`](@ref), giving `ctx`. Put the entries of the fold in place of the Step Schedules with [`swap_step_schedules`](@ref). A swap gives a cold `est`, and sets `last_end` to the row before the first training row.
 4. When `stop > last_end`, fold the rows `(last_end + 1):stop` of `rd` into `est` through [`online_step_fold`](@ref), and set `last_end` to `stop`. Otherwise the fold gained no row, which is the case of fold 1 after the warm-up, and `est` does not change.
 5. Call `fit_fold(i, prev, stepped_estimator(est), rd, nothing)`, which makes the per-fold copy as the batch arms make it, giving the prediction of fold `i`. Store it at `predictions[i - first(folds) + 1]`.
 6. Write the memory of the fit into `est` through [`carry_fold_state`](@ref). An estimator with no memory of its fit does not change.
 7. Advance `prev` past the prediction through [`advance_previous_fold`](@ref).
 8. After the last fold, return `est`.

# Arguments

  - `predictions`: The vector that receives the predictions, with one slot per fold of `folds`.
  - `fit_fold`: The per-fold resolution and callback that [`fold_loop`](@ref) builds.
  - `est`: The estimator, folded through `last_end`.
  - `folds`: The indices of the folds to run, a contiguous range of the enumeration of the scheme.
  - `prev`: The prediction of the last threadable fold before `first(folds)`, or `nothing`.
  - `rd`: The returns or the prices of the walk-forward.
  - `train_idx`: The training windows of every fold, in split order.
  - `test_idx`: The test windows of every fold, in split order. The context of each fold reads them.
  - `n`: The number of folds that the scheme enumerates. The context of each fold reads it.
  - `last_end`: The last row that `est` has folded.
  - `pws`: The Previous-Weights Source of the scheme, or `nothing`.
  - `path_id`: The path that the folds belong to, or `nothing`. Only the context of a fold reads it.

# Returns

  - `est`: The estimator, folded through `last(train_idx[last(folds)])`, with its schedules unresolved.

# Related

  - [`online_folds`](@ref)
  - [`Resume`](@ref)
  - [`swap_step_schedules`](@ref)
  - [`advance_previous_fold`](@ref)
"""
function thread_online_folds!(predictions, fit_fold, est, folds::AbstractUnitRange, prev;
                              rd, train_idx, test_idx, n::Integer, last_end::Integer, pws,
                              path_id = nothing)
    # The swap alone reads the context, and only this carrier swaps. The loop threads the
    # carrier from fold to fold, so one answer holds for every fold.
    td_flag = isa(est, ScheduledOnlineEstimator)
    offset = first(folds) - 1
    for i in folds
        stop = last(train_idx[i])
        ctx = step_context(td_flag, i, n, rd, train_idx, test_idx,
                           place_fold_weights(est, rd, prev, previous_weights(pws, prev)),
                           path_id)
        (est, last_end) = swap_step_schedules(est, ctx, last_end, pws)
        if stop > last_end
            est = online_step_fold(est, port_opt_view(rd, (last_end + 1):stop, :))
            last_end = stop
        end
        predictions[i - offset] = fit_fold(i, prev, stepped_estimator(est), rd, nothing)
        est = carry_fold_state(est, predictions[i - offset])
        prev = advance_previous_fold(pws, prev, predictions[i - offset])
    end
    return est
end
"""
    online_folds(fit_fold, est, n::Integer, ::Type{ElT}, path_id = nothing; rd, train_idx, test_idx, fold_view, pws)

Runs the `n` folds of a walk-forward through the online step, and threads one estimator from fold to fold.

This is the online arm of [`fold_loop`](@ref), which the loop takes when the scheme is an Online Scheme ([`folds_are_stepped`](@ref)). The arm logs no message. The caller chooses an Online Scheme by name through its constructor, so the arm has no accident to report. [`run_folds`](@ref) is different, because it reports a sequential run that the loop chose on its own. A [`Resume`](@ref) in the estimator slot takes the method of `Resume`, which skips the warm-up and the folds that the Result holds, and runs the same body from the fold after them.

Fold for fold, the run reaches the weights of the batch expanding walk-forward, to the tolerance of the moment layer and of the solver. A purged scheme folds a row when the training window reaches it, and it never drops a row. So fold `i` has folded the rows `1:last(train_idx[i])`, which are the rows that the batch expanding fold reads, and the call with no data rebuilds the training window of the batch fold.

# Algorithm

 1. Refuse, through [`assert_online_entry`](@ref), an estimator that is not the configuration alone. The check refuses a partial-fit state at entry, because the loop starts cold.
 2. Refuse, through [`assert_online_fee_source`](@ref), an [`OnlinePortfolioSelection`](@ref) head whose fees carry a turnover term when the scheme threads no Previous-Weights Source.
 3. Under a multiple-randomised path, take the asset view of the path through `fold_view(1)`, giving `est` and `rd`. A path is one asset subset crossed with the folds of the walk-forward, and a view slices a state by asset, so the arm threads the sliced estimator.
 4. When `est` holds a Step Schedule, put it in a [`ScheduledOnlineEstimator`](@ref) with [`step_scheduled_estimator`](@ref). Go to step 7 with `last_end` at the row before `train_idx[1]`. Fold 1 is then the first swap, and its step is the warm-up.
 5. Otherwise resolve every [`Online`](@ref) wrapper through [`update_online_estimator`](@ref), giving `est`.
 6. Fold the first training window `train_idx[1]` into `est` through [`online_step_fold`](@ref). This is the warm-up. The loop folds no more rows for fold 1.
 7. Run the folds `1:n` through [`thread_online_folds!`](@ref) from `last_end`, which is `last(train_idx[1])` after the warm-up of step 6, giving `predictions` and the threaded `est`.

# Arguments

  - `fit_fold`: The per-fold resolution and callback that [`fold_loop`](@ref) builds. It takes `(i, prev, est, rd, train)`: the index of the fold, the prediction of the last threadable fold or `nothing`, the estimator to resolve, `rd`, and the training window, which is `nothing` here. The arm advances `prev` through [`advance_previous_fold`](@ref), as [`run_folds`](@ref) advances it, so a failed step does not move the previous weights.
  - `est`: The estimator, as the caller gave it to the loop.
  - `n`: The number of folds.
  - `ElT`: The element type of the per-fold result. It is positional for the reason that [`parallel_folds`](@ref) gives.
  - `path_id`: The path that the folds belong to, or `nothing`. Only the context of a fold reads it.
  - `rd`: The returns or the prices of the walk-forward.
  - `train_idx`: The training windows of every fold, in split order.
  - `test_idx`: The test windows of every fold, in split order. The context of each fold reads them.
  - `fold_view`: The asset view of a multiple-randomised path, or `nothing`.
  - `pws`: The Previous-Weights Source of the scheme, or `nothing`. It decides what [`threads_weights`](@ref) tests, and [`assert_online_fee_source`](@ref) reads it.

# Validation

  - Everything that [`assert_online_entry`](@ref), [`assert_online_fee_source`](@ref) and [`swap_step_schedules`](@ref) refuse.

# Returns

  - `predictions::Vector{ElT}`: One prediction per fold, in split order.
  - `est`: The threaded estimator, folded through `last(train_idx[n])`, for the Result to carry.

# Related

  - [`fold_loop`](@ref)
  - [`thread_online_folds!`](@ref)
  - [`online_step_fold`](@ref)
  - [`step_scheduled_estimator`](@ref)
  - [`run_folds`](@ref)
  - [`parallel_folds`](@ref)
  - [`assert_online_entry`](@ref)
  - [`update_online_estimator`](@ref)
  - [`partial_fit!`](@ref)
  - [`fit_and_predict`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
  - [`Resume`](@ref)
"""
function online_folds(fit_fold, est, n::Integer, ::Type{ElT}, path_id = nothing; rd,
                      train_idx, test_idx = nothing, fold_view = nothing,
                      pws = nothing) where {ElT}
    assert_online_entry(est)
    assert_online_fee_source(est, pws)
    (est, rd) = isnothing(fold_view) ? (est, rd) : fold_view(1)
    est = step_scheduled_estimator(est)
    last_end = first(train_idx[1]) - 1
    if !isa(est, ScheduledOnlineEstimator)
        # The warm-up is the training window of fold 1, and the loop below folds nothing more
        # for that fold.
        est = online_step_fold(update_online_estimator(est),
                               port_opt_view(rd, train_idx[1], :))
        last_end = last(train_idx[1])
    end
    predictions = Vector{ElT}(undef, n)
    est = thread_online_folds!(predictions, fit_fold, est, 1:n, nothing; rd = rd,
                               train_idx = train_idx, test_idx = test_idx, n = n,
                               last_end = last_end, pws = pws, path_id = path_id)
    return predictions, est
end
