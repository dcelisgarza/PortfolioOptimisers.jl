"""
    copy_states(est)
    copy_states(td::TimeDependent)
    copy_states(est::ScheduledOnlineEstimator)

Copies every partial-fit state that an estimator tree carries, and returns the tree rebuilt around the copies.

The walk reads the fields of [`estimator_fields`](@ref), as [`online_wrapper_path`](@ref) does, with a rebuild where that verb makes a report. It does not enter a vector, because no fold writes a state into one, and [`online_entry_state`](@ref) refuses at the entry a state that a caller put there. An estimator whose subtree holds no state comes back as it is. A [`TimeDependent`](@ref) schedule comes back unchanged, because its entries are configuration, and no state is in them.

A [`ScheduledOnlineEstimator`](@ref) copies the states of the estimator that it stepped. It keeps its configuration and its entries as they are, and a [`Resume`](@ref) finds each entry by `===`. Any value that is not an estimator comes back unchanged.

Two callers use it. [`Resume`](@ref) calls it once at entry, so the Result it holds is never written. That copy is necessary because [`partial_fit!`](@ref) keeps an estimator for one step alone, and a buffer appends into its backing array. The generic method of [`partial_fit`](@ref) calls it before every fold. The value form therefore keeps its promise on an estimator that folds through the states of its members, such as a [`HighOrderPriorEstimator`](@ref) or a hierarchical optimiser, as well as on a leaf that carries its own `cache`. Every state type defines `Base.copy`, so one copy per state is enough.

# Algorithm

 1. Read the `cache` field of `est`, or `nothing` when `est` has no such field, and copy it through [`copy_state`](@ref), giving `cache`.
 2. Call `copy_states` on every estimator-valued field of `est` ([`estimator_fields`](@ref)), giving `repl`.
 3. Set `moved` when an entry of `repl` is not the object (`!==`) that `est` holds in that field.
 4. Return `est` when `cache` is `nothing` and `moved` is false.
 5. Otherwise rebuild `est` through [`rebuild_struct`](@ref) from `repl`, and from `cache` too when it is not `nothing`.

# Arguments

  - `est`: The estimator, or any value that a field holds.

# Returns

  - `est`: The tree, with every state copied.

# Related

  - [`Resume`](@ref)
  - [`partial_fit`](@ref)
  - [`online_entry_state`](@ref)
  - [`estimator_fields`](@ref)
  - [`rebuild_struct`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
function copy_states(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    T = typeof(est)
    # The field tuple is read by index, which names nothing, so an estimator without a
    # `cache` field reads as one carrying nothing.
    props = NamedTuple{fieldnames(T)}(ntuple(i -> getfield(est, i), Val(fieldcount(T))))
    cache = copy_state(get(props, :cache, nothing))
    fns = estimator_fields(est)
    repl = NamedTuple{fns}(map(f -> copy_states(getfield(est, f)), fns))
    moved = any(f -> getfield(repl, f) !== getfield(est, f), fns)
    if isnothing(cache) && !moved
        return est
    end
    return rebuild_struct(est, isnothing(cache) ? repl : merge(repl, (; cache = cache)))
end
function copy_states(td::TimeDependent)
    return td
end
function copy_states(est::ScheduledOnlineEstimator)
    return rebuild_struct(est, (; step = copy_states(est.step)))
end
function copy_states(x)
    return x
end
"""
    copy_state(state::AbstractPartialFitState)
    copy_state(::Nothing)

Copies the partial-fit state in a `cache` field, and returns `nothing` when the field holds none.

This is the `cache` arm of [`copy_states`](@ref).

# Related

  - [`copy_states`](@ref)
"""
function copy_state(state::AbstractPartialFitState)
    return copy(state)
end
function copy_state(::Nothing)
    return nothing
end
"""
    data_timestamps(rd::ReturnsResult)
    data_timestamps(pr::PricesResult)

Returns the timestamps of `rd` or of `pr`, or `nothing` when it holds none.

A `PricesResult` always holds them, because its `TimeArray` has a timestamp column.

# Related

  - [`held_timestamps`](@ref)
  - [`resume_fold_count`](@ref)
"""
function data_timestamps(rd::ReturnsResult)
    return rd.ts
end
function data_timestamps(pr::PricesResult)
    return TimeSeries.timestamp(pr.X)
end
"""
$(DocStringExtensions.TYPEDEF)

Continues an online walk-forward from the folds that its Result holds, over a longer history.

`Resume` is a transient declaration in the estimator slot, like [`Online`](@ref) and [`TimeDependent`](@ref). The [`MultiPeriodPredictionResult`](@ref) of an online run carries in `opt` the estimator that the fold loop threaded, folded through the last training end. `Resume(res)` hands that Result back to [`cross_val_predict`](@ref), with the same scheme and the **full history extended**, which is the old returns data with the new rows appended. The loop skips the folds that the Result holds, folds the new rows into a copy of `res.opt`, and runs the folds after them. No warm-up runs. The resumed Result holds the new folds only and carries `opt` again, so it can be resumed in turn, and `vcat` stacks the two Results for scoring.

The oracle is the one-shot run. For an online scheme `cv`, a history `rd_T` and its extension `rd_{T+k}`,

```julia
res  = cross_val_predict(mr, rd_T, cv)
res2 = cross_val_predict(Resume(res), rd_{T+k}, cv)
vcat(res.pred, res2.pred) ≈ cross_val_predict(mr, rd_{T+k}, cv).pred   # fold for fold
```

The weights agree to the tolerance of the moment layer and of the solver. The training returns that the call with no data rebuilds from the state agree exactly, under a cap too. `Resume` copies every state at entry, so `res` is never written. One Result can be resumed any number of times, and a terminal view does not change a later continuation.

`cross_val_predict` refuses a resume in five cases, each with an `ArgumentError` that names the cause.

  - The scheme is not an Online Scheme.
  - `rd` adds no fold.
  - `rd` or the state holds no timestamps, or the timestamps that the state holds differ from their rows of `rd`. An index-only caller attaches a synthetic calendar, `ts = Date(1) .+ Day.(0:(T - 1))`.
  - The last fold of the Result was partial. With `reduce_test = true` that fold predicted the rows left at the end of the old history, and in the longer history those rows are the first part of a full window. The fold can be neither skipped nor completed. Resume the same Result with `reduce_test = true` for the live view of the leftover rows, and resume it again with `reduce_test = false` when the rows arrive.
  - The head is an [`OnlinePortfolioSelection`](@ref) whose fees carry a turnover term, and the scheme has no Previous-Weights Source. The one-shot online arm refuses the same head.

The timestamp check reads the training ends of the scheme. It refuses a scheme with a different window, step or purge, because such a scheme moves the training ends. A change of the Weight Drift or of the Previous-Weights Source moves no training end, so the check does not see it. The new folds then run under the scheme handed, and the identity above does not hold. Under a cap the state holds its last rows only, and the check pins those rows and nothing before them.

A run with a Step Schedule, see [`resolve_step_schedules`](@ref), resumes from the entry of its last fold. The Result carries that entry, see [`ScheduledOnlineEstimator`](@ref). When the schedule gives the same entry at the first new fold, by `===`, the fold steps from the state that the Result holds. Otherwise it fits the new entry again from every row that it trains on, as a swap in a one-shot run does.

A vector schedule has one entry for each fold. Its length fits either the old history or the longer one, so only a function schedule can resume. The deserialised copy of an entry that holds an array is another object. The first new fold after a deserialisation can fit such an entry again, which does not change the weights.

The previous weights come from the Result alone. When no fold of `res` passes its weights on, for example because every fold of a short resumed Result failed, the first new fold gets no previous weights. The one-shot run hands it the last threadable fold of the earlier run instead. Resume `vcat(old, res)` in that case, because the stacked Result holds the earlier folds too.

Every state is an immutable struct of arrays, names, integers and a timestamp vector. The Result of an online run therefore round-trips through the stdlib `Serialization` as it stands, and the deserialised Result resumes to the same weights. That format is bound to the Julia version that wrote it, and the package gives no other format.

The constructor refuses a batch Result and a [`PopulationPredictionResult`](@ref) from a [`MultipleRandomised`](@ref) run. `cross_val_predict` refuses a scheme that is not a walk-forward, a walk-forward that is not an Online Scheme, and a search. A [`Pipeline`](@ref) resumes on the same terms, through the state that its row owner keeps.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Resume(res::MultiPeriodPredictionResult)
    Resume(; res::MultiPeriodPredictionResult)

`opt` is a derived field, so `Accessors.set` reads it again from the new `res`, and it refuses a patch of `opt`.

## Validation

  - `res.opt` is not `nothing`. An `ArgumentError` is thrown otherwise, because a batch run threads no estimator.
  - `res` is not a [`PopulationPredictionResult`](@ref). An `ArgumentError` is thrown otherwise.

# Related

  - [`MultiPeriodPredictionResult`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
  - [`online_folds`](@ref)
  - [`cross_val_predict`](@ref)
  - [`Base.vcat(a::MultiPeriodPredictionResult, b::MultiPeriodPredictionResult)`](@ref)
  - [`Online`](@ref)
  - [`TimeDependent`](@ref)
"""
@concrete struct Resume <: AbstractResult
    """
    The Result of the online run to continue, carrying the threaded estimator in `opt`.
    """
    res
    """
    The estimator that `res` carries in `opt`, the same object. The Result does not carry the type of its estimator in a type parameter, so `Resume` carries it here, and the methods for an optimiser and for a [`Pipeline`](@ref) dispatch on it.
    """
    opt
    function Resume(res::MultiPeriodPredictionResult)
        @argcheck(!isnothing(res.opt),
                  ArgumentError("`Resume` continues an online run, and this Result carries no estimator (`res.opt === nothing`), so it is a batch run and there is nothing to continue. Run the walk-forward as an Online Scheme (`OnlineIndexWalkForward`, `OnlineDateWalkForward` or `OnlineHindsightSplit`), and resume the Result it returns."))
        return new{typeof(res), typeof(res.opt)}(res, res.opt)
    end
end
function Resume(::PopulationPredictionResult)
    return throw(ArgumentError("`Resume` takes the `MultiPeriodPredictionResult` of one online walk-forward, and a `PopulationPredictionResult` is a population of paths from a `MultipleRandomised` run: whether a longer history reproduces each path's asset subset is not established, so a resumed population is refused."))
end
function Resume(; res::MultiPeriodPredictionResult)::Resume
    return Resume(res)
end
# The inner constructor reads `opt` from `res`, so a lens write leaves it out.
@forward_properties Resume begin
    derived(opt)
end
"""
    is_time_dependent(r::Resume)
    needs_previous_weights(r::Resume)
    assert_time_dependent_fold_count(r::Resume, n::Integer, all_binds::Bool = true)

Answers the three traits of the fold loop for the estimator that the Result of a [`Resume`](@ref) carries.

The fold loop reads the traits off the root that it is handed. The loop resolves a `Resume` at entry and makes the per-fold copy of the estimator that its Result carries, so that estimator answers.

# Related

  - [`fold_loop`](@ref)
  - [`is_time_dependent`](@ref)
  - [`needs_previous_weights`](@ref)
"""
is_time_dependent(r::Resume) = is_time_dependent(r.opt)
needs_previous_weights(r::Resume) = needs_previous_weights(r.opt)
function assert_time_dependent_fold_count(r::Resume, n::Integer,
                                          all_binds::Bool = true)::Nothing
    return assert_time_dependent_fold_count(r.opt, n, all_binds)
end
"""
    is_time_dependent(est::ScheduledOnlineEstimator)
    needs_previous_weights(est::ScheduledOnlineEstimator)
    assert_time_dependent_fold_count(est::ScheduledOnlineEstimator, n::Integer, all_binds::Bool = true)
    assert_online_fee_source(est::ScheduledOnlineEstimator, pws)
    assert_internal_optimiser(est::ScheduledOnlineEstimator)
    assert_external_optimiser(est::ScheduledOnlineEstimator)

Answers the traits and the entry checks of the fold loop for the configuration that a [`ScheduledOnlineEstimator`](@ref) holds.

A [`Resume`](@ref) hands this estimator back to the loop. Its configuration `est` holds the schedules, and `step` holds the entries of one fold alone, so the configuration answers. It holds a schedule by construction, so [`is_time_dependent`](@ref) is `true`.

# Related

  - [`Resume`](@ref)
  - [`fold_loop`](@ref)
  - [`ScheduledOnlineEstimator`](@ref)
"""
is_time_dependent(::ScheduledOnlineEstimator)::Bool = true
needs_previous_weights(est::ScheduledOnlineEstimator) = needs_previous_weights(est.est)
function assert_time_dependent_fold_count(est::ScheduledOnlineEstimator, n::Integer,
                                          all_binds::Bool = true)::Nothing
    return assert_time_dependent_fold_count(est.est, n, all_binds)
end
function assert_online_fee_source(est::ScheduledOnlineEstimator, pws)::Nothing
    return assert_online_fee_source(est.est, pws)
end
function assert_internal_optimiser(est::ScheduledOnlineEstimator)::Nothing
    return assert_internal_optimiser(est.est)
end
function assert_external_optimiser(est::ScheduledOnlineEstimator)::Nothing
    return assert_external_optimiser(est.est)
end
"""
    assert_resume_scheme(::Online{<:AbstractWalkForwardEstimator})
    assert_resume_scheme(cv::WFCVER)
    assert_resume_scheme(cv::CVER)

Refuses, by name, a scheme that a [`Resume`](@ref) cannot re-enter.

Two kinds of scheme are refused: a scheme that is not a walk-forward, and a walk-forward that is not an Online Scheme. Each refusal is a method on the refused type, so dispatch decides it and the message names the cause.

# Validation

  - `cv` is an Online Scheme over a walk-forward. An `ArgumentError` is thrown otherwise.

# Related

  - [`Resume`](@ref)
  - [`folds_are_stepped`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
"""
function assert_resume_scheme(::Online{<:AbstractWalkForwardEstimator})::Nothing
    return nothing
end
function assert_resume_scheme(cv::WFCVER)::Nothing
    return throw(ArgumentError("`Resume` continues the online arm of the fold loop, and this walk-forward is not an Online Scheme, so every fold would refit from its training window and there is no state to continue. Build the scheme the Result came from with `OnlineIndexWalkForward`, `OnlineDateWalkForward` or `OnlineHindsightSplit`."))
end
function assert_resume_scheme(cv::CVER)::Nothing
    return throw(ArgumentError("`Resume` continues an online walk-forward, and a `$(typeof(cv).name.name)` is not one: only a walk-forward threads one estimator from fold to fold, so only a walk-forward has a fold to continue from. A `MultipleRandomised` run is a population of paths, and its resume is not established."))
end
"""
    resume_fold_count(opt, rd, train_idx) -> Int

Finds, by timestamp, the last fold that a [`Resume`](@ref) holds, and refuses an `rd` whose rows do not carry the state.

The last timestamp that the state holds names the last row it folded. The fold whose training window ends at that row is the last fold that the run holds, and the loop continues from the fold after it. The count comes from the state and not from `length(res.pred)`, because a resumed Result holds the new folds only, and the chain `Resume(res2)` must skip every fold before it.

The check is exact over the held span, and it costs one comparison per held timestamp. Without a cap the state holds every row that it folded, so the check pins the whole prefix. A row dropped or inserted before `r` moves the row of `rd` at `r`, and a scheme with a different window, step or purge moves the training ends. Under a cap the state holds its last rows only, so the check pins those rows and nothing before them. An `rd` that differs before the held span then resumes to the same weights, because no row before the span reaches the state.

# Algorithm

 1. Read the timestamps of `rd` through [`data_timestamps`](@ref), giving `given`. Refuse `nothing`.
 2. Read the timestamps of the state through [`held_timestamps`](@ref), giving `held`. Refuse `nothing`.
 3. Take the last entry of `held`, giving `stop`.
 4. Find the first fold whose training window ends at a row with timestamp `stop`, giving `n_old`. Refuse when no fold ends there.
 5. Take the last row of that training window, giving `r`, and the length of `held`, giving `h`.
 6. Refuse unless `h <= r` and `held` equals `given[(r - h + 1):r]`.
 7. Return `n_old`.

# Arguments

  - `opt`: The stepped estimator that the Result carries.
  - `rd`: The full history extended.
  - `train_idx`: The training windows of every fold that the scheme enumerates over `rd`.

# Validation

  - `rd` holds timestamps. An `ArgumentError` is thrown otherwise.
  - The state holds timestamps. An `ArgumentError` is thrown otherwise.
  - The training window of some fold ends at the last timestamp that the state holds. An `ArgumentError` is thrown otherwise.
  - The held timestamps equal the timestamps of `rd` over the held span. An `ArgumentError` is thrown otherwise.

# Returns

  - `n_old::Int`: The index of the last fold that the run holds.

# Related

  - [`Resume`](@ref)
  - [`held_timestamps`](@ref)
  - [`data_timestamps`](@ref)
"""
function resume_fold_count(opt, rd, train_idx)
    given = data_timestamps(rd)
    @argcheck(!isnothing(given),
              ArgumentError("`Resume` aligns `rd` with the state by their timestamps, and `rd` holds none. Give `rd` the timestamps the run was made over; an index-only caller attaches a synthetic calendar, `ts = Date(1) .+ Day.(0:(T - 1))`."))
    held = held_timestamps(opt)
    @argcheck(!isnothing(held),
              ArgumentError("`Resume` aligns `rd` with the state by their timestamps, and the `$(typeof(opt).name.name)` the Result carries holds none: either the run was made over an `rd` without timestamps, or the estimator keeps no Fold Context. Run the walk-forward over an `rd` with `ts` set; an index-only caller attaches a synthetic calendar, `ts = Date(1) .+ Day.(0:(T - 1))`."))
    stop = last(held)
    n_old = findfirst(i -> given[last(train_idx[i])] == stop, eachindex(train_idx))
    @argcheck(!isnothing(n_old),
              ArgumentError("`Resume` continues from the fold whose training window ends where the state stopped, $(repr(stop)), and no fold of the scheme over this `rd` ends there: the training ends run $(repr(given[last(train_idx[1])])) to $(repr(given[last(train_idx[end])])). Hand `Resume` the full history the run was made over with the new rows appended, and the same scheme."))
    r = last(train_idx[n_old])
    h = length(held)
    @argcheck(h <= r && held == view(given, (r - h + 1):r),
              ArgumentError("`Resume` continues a run whose state folded through row $(r), holding the last $(h) timestamp(s), and the rows $(max(r - h + 1, 1)):$(r) of `rd` do not carry them: the held span runs $(repr(first(held))) to $(repr(stop)), and the span of `rd` runs $(repr(given[max(r - h + 1, 1)])) to $(repr(given[r])). Hand `Resume` the full history the run was made over with the new rows appended, and the same scheme."))
    return n_old
end
"""
    assert_resume_folds(n_old::Integer, n::Integer)

Refuses an extended history that adds no fold to the run that a [`Resume`](@ref) continues.

# Arguments

  - `n_old`: The index of the last fold that the Result holds.
  - `n`: The number of folds that the scheme enumerates over the extended history.

# Validation

  - `n > n_old`. An `ArgumentError` is thrown otherwise.

# Related

  - [`Resume`](@ref)
  - [`resume_fold_count`](@ref)
"""
function assert_resume_folds(n_old::Integer, n::Integer)::Nothing
    @argcheck(n > n_old,
              ArgumentError("`Resume` continues from fold $(n_old + 1), and the scheme enumerates $(n) fold(s) over this `rd`, so `rd` adds no fold to the $(n_old) the run holds. Hand it the full history with the new rows appended."))
    return nothing
end
"""
    assert_resume_full_fold(test_idx::VecInt, pred::PredictionResult, ts)

Refuses a [`Resume`](@ref) whose last held fold was partial.

A fold was partial when its test window in the longer history runs past the last row that the fold predicted. With `reduce_test = true` the last fold of the old run predicted the rows left at the end of its history. In the longer history those rows are the first part of a full window, with the same training end and the same weights. The fold cannot be skipped without a loss of rows, and it cannot be completed without an entry in the middle of a window, so it is terminal.

The check compares timestamps and not counts. A price-level window of `L` rows predicts `L - 1` returns, and the last return has the timestamp of the last price, so one comparison of timestamps holds at both levels. The message names the workaround with two resumes.

# Arguments

  - `test_idx`: The test window of the last held fold, over the extended history.
  - `pred`: The prediction of the last held fold.
  - `ts`: The timestamps of the extended history.

# Validation

  - The last timestamp that `pred` predicted equals `ts[last(test_idx)]`. An `ArgumentError` is thrown otherwise.

# Related

  - [`Resume`](@ref)
  - [`IndexWalkForward`](@ref)
"""
function assert_resume_full_fold(test_idx::VecInt, pred::PredictionResult, ts)::Nothing
    predicted = last(pred.rd.ts)
    window = ts[last(test_idx)]
    @argcheck(predicted == window,
              ArgumentError("`Resume` continues from the fold after the last one the Result holds, and that fold was partial: it predicted through $(repr(predicted)) and its test window over the longer history runs through $(repr(window)), so the leftover rows of the old history were a reduced last window (`reduce_test = true`). A partial last fold is terminal, because the fold cannot be skipped without losing rows or completed without a mid-window entry. Resume the same Result terminally with `reduce_test = true` for the live view of the leftover rows, and resume it again with `reduce_test = false` to continue when the rows arrive."))
    return nothing
end
"""
    online_folds(fit_fold, r::Resume, n::Integer, ::Type{ElT}, path_id = nothing; rd, train_idx, test_idx, fold_view, pws)

Runs the resumed arm of [`fold_loop`](@ref), which continues an online walk-forward from the folds that its Result holds.

The loop takes this arm when the estimator slot holds a [`Resume`](@ref). The arm resolves the declaration at entry, so no verb below the loop meets it. The new folds run through [`thread_online_folds!`](@ref), the body that the online arm runs, so a resume continues exactly the loop that started the run. The [`TimeDependentContext`](@ref) of a schedule carries the `i` and `n` of the enumeration over the extended history. Every step checks the context that the state pinned, such as the asset names, a static panel and the column presence, as the one-shot run checks it.

# Algorithm

 1. Refuse, through [`assert_online_fee_source`](@ref), a head whose fee cannot be measured without a Previous-Weights Source, as the one-shot online arm refuses it.
 2. Find the index of the last fold that the Result holds through [`resume_fold_count`](@ref), giving `n_old`.
 3. Refuse an `rd` that adds no fold, through [`assert_resume_folds`](@ref).
 4. Take the last row of the training window of fold `n_old`, giving `last_end`.
 5. Refuse a partial last held fold, through [`assert_resume_full_fold`](@ref).
 6. Advance over every fold of `res.pred` through [`advance_previous_fold`](@ref), as the one-shot loop advanced over them, giving `prev`, the last threadable fold.
 7. Copy every state of `res.opt` through [`copy_states`](@ref).
 8. Run the folds `(n_old + 1):n` on the copy from `last_end` through [`thread_online_folds!`](@ref), giving `predictions` and the threaded `est`.

# Arguments

  - `fit_fold`: The per-fold resolution and callback that [`fold_loop`](@ref) builds.
  - `r`: The declaration, holding the Result to continue.
  - `n`: The number of folds that the scheme enumerates over the extended history.
  - `path_id`: The path that the folds belong to, or `nothing`. Only the context of a fold reads it.
  - `rd`: The full history extended.
  - `train_idx`: The training windows of every fold, in split order.
  - `test_idx`: The test windows of every fold, in split order.
  - `fold_view`: Not read, because a multiple-randomised path never reaches this arm.
  - `pws`: The Previous-Weights Source of the scheme, or `nothing`.

# Validation

  - Everything that [`assert_online_fee_source`](@ref), [`resume_fold_count`](@ref), [`assert_resume_folds`](@ref) and [`assert_resume_full_fold`](@ref) refuse.

# Returns

  - `predictions::Vector{ElT}`: One prediction per new fold, in split order.
  - `est`: The threaded estimator, folded through `last(train_idx[n])`.

# Related

  - [`Resume`](@ref)
  - [`fold_loop`](@ref)
  - [`thread_online_folds!`](@ref)
  - [`resume_fold_count`](@ref)
  - [`copy_states`](@ref)
"""
function online_folds(fit_fold, r::Resume, n::Integer, ::Type{ElT}, path_id = nothing; rd,
                      train_idx, test_idx, fold_view = nothing, pws = nothing) where {ElT}
    res = r.res
    assert_online_fee_source(r.opt, pws)
    n_old = resume_fold_count(r.opt, rd, train_idx)
    assert_resume_folds(n_old, n)
    last_end = last(train_idx[n_old])
    assert_resume_full_fold(test_idx[n_old], res.pred[end], data_timestamps(rd))
    prev = nothing
    for pred in res.pred
        prev = advance_previous_fold(pws, prev, pred)
    end
    predictions = Vector{ElT}(undef, n - n_old)
    est = thread_online_folds!(predictions, fit_fold, copy_states(r.opt), (n_old + 1):n,
                               prev; rd = rd, train_idx = train_idx, test_idx = test_idx,
                               n = n, last_end = last_end, pws = pws, path_id = path_id)
    return predictions, est
end
"""
    const OptimiserResume = Resume{<:Any, <:Union{AbstractNonFiniteAllocationOptimisationEstimator, ScheduledOnlineEstimator{<:OptE_TD}}}

Groups the [`Resume`](@ref) declarations whose Result carries an optimiser, bare or in a [`ScheduledOnlineEstimator`](@ref), so that the methods that take an optimiser can take them.

The methods of [`cross_val_predict`](@ref) and [`fit_and_predict`](@ref) that take an optimiser dispatch on this alias. A `Resume` whose Result carries a [`Pipeline`](@ref) takes the methods for a `Pipeline` instead, through [`PipelineResume`](@ref). The second type parameter of `Resume` is the type of the estimator that the Result carries.

# Related

  - [`Resume`](@ref)
  - [`PipelineResume`](@ref)
  - [`cross_val_predict`](@ref)
"""
const OptimiserResume = Resume{<:Any,
                               <:Union{AbstractNonFiniteAllocationOptimisationEstimator,
                                       ScheduledOnlineEstimator{<:OptE_TD}}}
"""
    cross_val_predict(r::OptimiserResume, rd::ReturnsResult, cv::CVER; cols = :, ex = FLoops.ThreadedEx())
    fit_and_predict(r::OptimiserResume, rd::ReturnsResult, cv::CVER, cv_res = split(cv, rd); cols = :, ex = FLoops.ThreadedEx(), id = nothing)

Continues an online walk-forward from a Result, over the full history extended.

The methods that take an optimiser in the estimator slot take a [`Resume`](@ref) too. `cross_val_predict` views `rd` by `cols` as the one-shot method views it, but it leaves the estimator of the Result as it is. That estimator was threaded over the view of the old run already, and its state refuses a different view at the first step. The Result that the methods return holds the new folds only.

# Algorithm

 1. For `cross_val_predict` only, run [`assert_internal_optimiser`](@ref) and [`assert_external_optimiser`](@ref) on `r.opt`, and view `rd` by `cols` when `cols` is not `:`.
 2. Refuse a scheme that a `Resume` cannot re-enter, through [`assert_resume_scheme`](@ref).
 3. Read `train_idx` and `test_idx` from the split of `rd` by `cv`, which `fit_and_predict` takes as `cv_res`, and refuse shuffled folds through [`assert_unshuffled_folds`](@ref).
 4. Read the evaluation settings of `cv` through [`fold_evaluation`](@ref), giving `wd`, `pws`, `fa`, `store_weight_path` and `strict`, and the drift of the held weights through [`held_weights_drift`](@ref), giving `hwd`.
 5. Run [`fold_loop`](@ref) on `r`, which takes the resumed arm of [`online_folds`](@ref). Each fold calls the one-fold `fit_and_predict` with its estimator, its test window, its previous weights and the settings of step 4, giving `predictions` and the threaded `est`.
 6. Return a [`MultiPeriodPredictionResult`](@ref) of `predictions`, with `id`, and with `est` as `opt`.

# Arguments

  - `r`: The declaration, holding the Result to continue.
  - $(arg_dict[:rd])
  - `cv`: The scheme that the Result came from, an Online Scheme.
  - $(arg_dict[:cv_res]) `cross_val_predict` takes no `cv_res`, because it views `rd` by `cols` before the split.
  - `cols`: The asset view. `cross_val_predict` views `rd` by it. `fit_and_predict` hands it to every fold, which views its estimator and its prediction by it.
  - `ex`: Not read, because the resumed arm runs the folds in order.
  - `id`: The identifier that the Result carries.

# Validation

  - Everything that [`assert_resume_scheme`](@ref) and the resumed arm of [`online_folds`](@ref) refuse.
  - For `cross_val_predict`, everything that [`assert_internal_optimiser`](@ref) and [`assert_external_optimiser`](@ref) refuse on `r.opt`.

# Returns

  - `res::MultiPeriodPredictionResult`: The new folds, carrying the threaded estimator.

# Related

  - [`Resume`](@ref)
  - [`online_folds`](@ref)
  - [`cross_val_predict`](@ref)
  - [`fit_and_predict`](@ref)
"""
function cross_val_predict(r::OptimiserResume, rd::ReturnsResult, cv::CVER; cols = :,
                           ex::FLoops.Transducers.Executor = FLoops.ThreadedEx())
    assert_internal_optimiser(r.opt)
    assert_external_optimiser(r.opt)
    if !isa(cols, Colon)
        rd = port_opt_view(rd, cols)
    end
    return fit_and_predict(r, rd, cv; ex = ex)
end
function fit_and_predict(r::OptimiserResume, rd::ReturnsResult, cv::CVER,
                         cv_res::AbstractCrossValidationResult = split(cv, rd); cols = :,
                         ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                         id = nothing)
    assert_resume_scheme(cv)
    (; train_idx, test_idx) = cv_res
    assert_unshuffled_folds(cv, train_idx)
    (; wd, pws, fa, store_weight_path, strict) = fold_evaluation(cv)
    hwd = held_weights_drift(wd, pws)
    predictions, est = fold_loop(r, length(train_idx), ex; rd = rd, train_idx = train_idx,
                                 test_idx = test_idx, cv = cv, pws = pws) do fold
        return fit_and_predict(fold.est, fold.rd, fold.train, fold.test, cols; wd = wd,
                               hwd = hwd, fa = fa, store_weight_path = store_weight_path,
                               strict = strict, w_prev = fold.w_prev)
    end
    return MultiPeriodPredictionResult(; pred = predictions, id = id, opt = est)
end
"""
    search_cross_validation(::Resume, ::AbstractSearchCrossValidationEstimator, ::Any)

Refuses a [`Resume`](@ref) in a search, by name.

A search scores every candidate through one fold loop. A resumed search would need one Result per candidate, and the Result of a search does not carry them. The message names the resume of the walk-forward of the chosen candidate instead.

# Validation

  - A search never takes a `Resume`. An `ArgumentError` is always thrown.

# Related

  - [`Resume`](@ref)
  - [`search_cross_validation`](@ref)
"""
function search_cross_validation(::Resume, ::AbstractSearchCrossValidationEstimator, ::Any)
    return throw(ArgumentError("a search takes the configuration it searches over and scores every candidate through the one fold loop, so a `Resume` has no place in it: a resumed search would need one Result per candidate, which a search Result does not carry. Resume the walk-forward of the candidate the search picked, `Resume(cross_val_predict(res.opt, rd, cv))`."))
end
"""
    Base.vcat(a::MultiPeriodPredictionResult, b::MultiPeriodPredictionResult)

Stacks the folds of a run and of its resume into one Result, for scoring.

The stacked Result carries the `id` of `a` and the `opt` of `b`, which is the estimator that the later run threaded, so it can be resumed too. The two Results must abut in time. The check reads the timestamps of the stacked return series, so a pair that overlaps and a pair from runs without timestamps are refused with an error that names the cause.

# Algorithm

 1. Read the timestamps of the stacked return series, giving `ta = a.mrd.ts` and `tb = b.mrd.ts`. Refuse when either is `nothing`.
 2. Refuse unless the last entry of `ta` is before the first entry of `tb`.
 3. Build a [`MultiPeriodPredictionResult`](@ref) from `vcat(a.pred, b.pred)`, the `id` of `a` and the `opt` of `b`. Its constructor stacks `mrd` again from the folds.

# Arguments

  - `a`: The earlier Result.
  - `b`: The later Result, a resume of `a`.

# Validation

  - Both carry timestamps, and `a` ends before `b` starts. An `ArgumentError` is thrown otherwise.

# Returns

  - `res::MultiPeriodPredictionResult`: The stacked Result.

# Related

  - [`Resume`](@ref)
  - [`MultiPeriodPredictionResult`](@ref)
"""
function Base.vcat(a::MultiPeriodPredictionResult, b::MultiPeriodPredictionResult)
    ta = a.mrd.ts
    tb = b.mrd.ts
    @argcheck(!isnothing(ta) && !isnothing(tb),
              ArgumentError("two `MultiPeriodPredictionResult`s stack by their timestamps, and $(isnothing(ta) ? "the earlier" : "the later") one holds none. Make the runs over an `rd` with `ts` set; an index-only caller attaches a synthetic calendar, `ts = Date(1) .+ Day.(0:(T - 1))`."))
    @argcheck(ta[end] < tb[1],
              ArgumentError("two `MultiPeriodPredictionResult`s stack when the earlier ends before the later starts, and this pair does not: the earlier ends at $(repr(ta[end])) and the later starts at $(repr(tb[1])). Stack a run and its resume, in order."))
    return MultiPeriodPredictionResult(; pred = vcat(a.pred, b.pred), id = a.id,
                                       opt = b.opt)
end

export Resume
