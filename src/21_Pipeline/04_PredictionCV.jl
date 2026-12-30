"""
    const Pipeline_OnlPipe = Union{Pipeline, Online{<:Pipeline},
                               Resume{<:Any, <:Union{Pipeline, ScheduledOnlineEstimator{<:Pipeline}}}}

Alias for the three estimators that the `cross_val_predict` methods of a Pipeline give to the fold loop. The group exists because the three share one body for each scheme, and this alias is the type that the method of each scheme dispatches on. [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CVER)`](@ref) and [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::MultipleRandomised)`](@ref) are the two methods.

A plain pipeline takes the fold route. `Online(pipe)` declares a refit from a buffer of the input data. `Resume(res)` continues an online run whose Result holds a pipeline.

# Related

  - [`Pipeline`](@ref)
  - [`Online`](@ref)
  - [`Resume`](@ref)
  - [`PipelineBufferState`](@ref)
"""
const Pipeline_OnlPipe = Union{Pipeline, Online{<:Pipeline},
                               Resume{<:Any,
                                      <:Union{Pipeline,
                                              ScheduledOnlineEstimator{<:Pipeline}}}}
#! Begin: TimeDependent schedules as pipeline optimisation steps.
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when a step of the [`Pipeline`](@ref) holds a schedule.

Four steps can hold one: a [`TimeDependent`](@ref) step in the place of the optimiser, an optimisation step with a scheduled field, an estimator with a scheduled field, and a nested pipeline that holds one of them. A prior whose robust covariance estimator holds a schedule is such an estimator, see [`NestedScheduleHolder`](@ref). A nested pipeline in an [`Online`](@ref) wrapper answers as the pipeline that it wraps, and the online arm of the fold loop resolves its schedule at each fold. A [`PipelineStep`](@ref) answers for the estimator that it wraps. A callable answers `false` through the fallback of [`is_time_dependent`](@ref).

# Related

  - [`is_time_dependent`](@ref)
"""
function is_time_dependent(p::Pipeline)
    return any(is_time_dependent, p.steps)
end
function is_time_dependent(ps::PipelineStep)
    return is_time_dependent(ps.est)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when a step of the [`Pipeline`](@ref) reads the weights of the previous fold.

When the folds of the scheme are a timeline ([`folds_are_time_ordered`](@ref)), a `true` answer makes [`fold_loop`](@ref) run the folds in sequence. The loop then fills `w_prev` of the [`TimeDependentContext`](@ref) with the weights of the previous fold. The folds of any other scheme run in parallel with no previous weights.

A [`PipelineStep`](@ref) answers for the estimator that it wraps, and a wrapped callable answers `false`. A nested pipeline answers for its own steps. A schedule answers by the conventions of [`needs_previous_weights`](@ref). Its entries count, and its `default` does not.

# Related

  - [`needs_previous_weights`](@ref)
  - [`fold_loop`](@ref)
  - [`run_folds`](@ref)
"""
function needs_previous_weights(p::Pipeline)
    return any(needs_previous_weights, p.steps)
end
function needs_previous_weights(ps::PipelineStep)
    return isa(ps.est, Function) ? false : needs_previous_weights(ps.est)
end
"""
    assert_pipeline_step_fold_count(x, n::Integer, all_binds::Bool)

Check the number of folds `n` against the schedules of one [`Pipeline`](@ref) step.

An optimisation step, a [`TimeDependent`](@ref) step, another estimator and a nested pipeline, bare or in an [`Online`](@ref) wrapper, answer through [`assert_time_dependent_fold_count`](@ref). That check sizes the entries of a schedule to the loop, and it does not read the `default`. A [`PipelineStep`](@ref) answers for the estimator that it wraps, and a wrapped callable passes. Every other step passes. The steps that this check reads are the steps for which [`is_time_dependent`](@ref) can answer `true`, so a schedule that the loop resolves at each fold is always sized.

# Validation

  - Everything [`assert_time_dependent_fold_count`](@ref) refuses.

# Related

  - [`assert_time_dependent_fold_count`](@ref)
"""
assert_pipeline_step_fold_count(::Any, ::Integer, ::Bool)::Nothing = nothing
function assert_pipeline_step_fold_count(x::Union{NestedScheduleHolder, OptE_Opt,
                                                  TD_OptE_Opt}, n::Integer,
                                         all_binds::Bool)::Nothing
    assert_time_dependent_fold_count(x, n, all_binds)
    return nothing
end
function assert_pipeline_step_fold_count(ps::PipelineStep, n::Integer,
                                         all_binds::Bool)::Nothing
    assert_pipeline_step_fold_count(ps.est, n, all_binds)
    return nothing
end
function assert_time_dependent_fold_count(p::Pipeline, n::Integer,
                                          all_binds::Bool = true)::Nothing
    for est in p.steps
        assert_pipeline_step_fold_count(est, n, all_binds)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve the schedules of a [`Pipeline`](@ref) for the fold that `ctx` describes.

The fold loop does this swap before [`fit`](@ref) runs, so `fit` and [`run_step`](@ref) never see a fold. When `fit` runs on the training window of the fold, each schedule step is an optimiser or a precomputed result. So [`inject_context`](@ref) and [`maybe_inject_step`](@ref) never receive a schedule.

# Algorithm

 1. Resolve each step with [`update_time_dependent_estimator`](@ref), giving the new steps. A schedule step gives its entry for the fold, an estimator or a precomputed result. An optimisation step resolves its scheduled fields, and a nested pipeline resolves its own steps. Every other step, a callable among them, comes back unchanged through the fallback.
 2. Return a pipeline with the same names, the new steps and the same `cache`, through [`rebuild_struct`](@ref).

# Validation

  - Everything [`update_time_dependent_estimator`](@ref) refuses for a step. This includes an entry of a callable schedule that is not an optimiser.

# Related

  - [`update_time_dependent_estimator`](@ref)
  - [`cross_val_predict`](@ref)
"""
function update_time_dependent_estimator(p::Pipeline, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    steps = map_steps(est -> update_time_dependent_estimator(est, ctx, all_binds), p.steps)
    return rebuild_struct(p, (; steps = steps))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Resolve one [`PipelineStep`](@ref) of a [`Pipeline`](@ref) for the fold that `ctx` describes.

# Algorithm

 1. Resolve a wrapper of a schedule to the entry of the schedule for the fold, through the [`TD_OptE_Opt`](@ref) method of `update_time_dependent_estimator`, with no wrapper. The wrapper only declares the slot that dispatch cannot infer, and [`run_step`](@ref) dispatches on the entry. An entry can be a result, and a wrapper cannot hold one.
 2. Resolve the estimator of any other wrapper by `update_time_dependent_estimator`, giving `newest`. A callable comes back unchanged.
 3. Rebuild the wrapper around `newest` with [`rebuild_struct`](@ref) when `newest` is a new value. Return the wrapper unchanged otherwise.

# Validation

  - Everything [`update_time_dependent_estimator`](@ref) refuses for the estimator of the wrapper.

# Related

  - [`update_time_dependent_estimator`](@ref)
  - [`PipelineStep`](@ref)
"""
function update_time_dependent_estimator(ps::PipelineStep, ctx::TimeDependentContext,
                                         all_binds::Bool = true)
    est = ps.est
    if isa(est, TimeDependent)
        return update_time_dependent_estimator(est, ctx, all_binds)
    end
    newest = update_time_dependent_estimator(est, ctx, all_binds)
    return newest === est ? ps : rebuild_struct(ps, (; est = newest))
end
"""
    reset_time_dependent_step(est)

Replace one [`Pipeline`](@ref) step with its value outside a fold.

# Algorithm

 1. Replace a [`TimeDependent`](@ref) step with its `default`, reset in turn through [`reset_time_dependent_estimator`](@ref). An optimisation step has a static value to fall back to, and a schedule step has none, so the `default` is the only value outside a fold.
 2. Reset an optimisation step and a nested pipeline through [`reset_time_dependent_estimator`](@ref).
 3. Replace a [`PipelineStep`](@ref) that wraps a schedule with the value of step 1, with no wrapper. Return a [`PipelineStep`](@ref) that wraps a callable unchanged. Reset the estimator of any other [`PipelineStep`](@ref) by this algorithm, giving `newest`. Rebuild the wrapper around `newest` when `newest` is a new value.
 4. Return every other step unchanged.

# Validation

  - A [`TimeDependent`](@ref) step has a `default`. A [`TimeDependentDefaultError`](@ref) that names [`cross_val_predict`](@ref) is thrown otherwise.

# Related

  - [`reset_time_dependent_estimator`](@ref)
  - [`TimeDependentDefaultError`](@ref)
"""
reset_time_dependent_step(est) = est
function reset_time_dependent_step(x::Union{OptE_Opt, Pipeline})
    return reset_time_dependent_estimator(x)
end
function reset_time_dependent_step(td::TD_OptE_Opt)
    if isa(td.default, NoDefault)
        throw(TimeDependentDefaultError("a TimeDependent schedule is the optimisation step of a Pipeline but supplies no `default`, so a fold-less fit has no optimiser to run. A schedule is defined only over the folds of a cross-validation scheme; fit has none. Give the schedule a fold-less optimiser (TimeDependent(val; default = opt)), or backtest the pipeline with cross_val_predict, whose folds the schedule resolves against."))
    end
    return reset_time_dependent_estimator(td.default)
end
function reset_time_dependent_step(ps::PipelineStep)
    est = ps.est
    if isa(est, TimeDependent)
        return reset_time_dependent_step(est)
    end
    if isa(est, Function)
        return ps
    end
    newest = reset_time_dependent_step(est)
    return newest === est ? ps : rebuild_struct(ps, (; est = newest))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Replace each schedule of a [`Pipeline`](@ref) with its value outside a fold, through [`reset_time_dependent_step`](@ref).

The fold-less [`fit`](@ref) calls this function first when the pipeline [`is_time_dependent`](@ref). A pipeline that [`update_time_dependent_estimator`](@ref) resolved for one fold holds no schedule, so a fit inside the fold loop does not call it.

# Validation

  - Everything [`reset_time_dependent_step`](@ref) refuses.

# Related

  - [`reset_time_dependent_step`](@ref)
  - [`fit`](@ref)
"""
function reset_time_dependent_estimator(p::Pipeline)
    return rebuild_struct(p, (; steps = map_steps(reset_time_dependent_step, p.steps)))
end
"""
    pipeline_step_factory(est, w)

Give the weights `w` of the previous fold to one [`Pipeline`](@ref) step.

# Algorithm

 1. Give `w` to an optimisation step and to a nested pipeline through [`factory`](@ref). A turnover, a fee and a tracking term read the weights, and every other field passes through.
 2. Return a [`PipelineStep`](@ref) that wraps a callable unchanged. Give `w` to the estimator of any other [`PipelineStep`](@ref) by this algorithm, giving `newest`. Rebuild the wrapper around `newest` when `newest` is a new value.
 3. Return every other step unchanged.

# Related

  - [`factory`](@ref)
  - [`cross_val_predict`](@ref)
"""
pipeline_step_factory(est, ::Any) = est
function pipeline_step_factory(x::Union{OptE_Opt, Pipeline}, w)
    return factory(x, w)
end
function pipeline_step_factory(ps::PipelineStep, w)
    est = ps.est
    if isa(est, Function)
        return ps
    end
    newest = pipeline_step_factory(est, w)
    return newest === est ? ps : rebuild_struct(ps, (; est = newest))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rebuild a [`Pipeline`](@ref) with the weights `w` of the previous fold in each optimisation step, through [`pipeline_step_factory`](@ref).

The fold loop applies it after the swap of the schedules, so an optimiser that the swap puts in also receives the weights.

# Related

  - [`pipeline_step_factory`](@ref)
  - [`cross_val_predict`](@ref)
"""
function factory(p::Pipeline, w::VecNum)
    return rebuild_struct(p,
                          (;
                           steps = map_steps(est -> pipeline_step_factory(est, w), p.steps)))
end
"""
    cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CombCVER, cv_res = split(cv, data); ex = FLoops.ThreadedEx(), kwargs...) -> PopulationPredictionResult

Run combinatorial cross-validation over a [`Pipeline`](@ref) on price-level or returns-level data.

Each split fits the whole pipeline on its training rows and predicts each of its test groups. [`sort_predictions`](@ref) then puts the predictions of the test groups into the paths of the scheme, as the combinatorial loop of an optimiser does. A schedule step resolves for each split against the [`TimeDependentContext`](@ref) of the split, before `fit` runs.

The training rows of a split can be non-contiguous, because a test group that the split holds out can sit between them. On returns-level data, each fold fits on returns that the data holds, and the method adds no approximation. On price-level data, [`PricesToReturns`](@ref) converts the training prices of the fold, and it makes one return across each gap. That return spans the prices from the last row before the gap to the first row after it. So a training window in `b` blocks holds `b - 1` returns that span a gap. The test groups are contiguous, so no prediction holds such a return. Use [`MultipleRandomised`](@ref) for contiguous training rows on price-level data.

`cv` is the scheme or its split, a [`CombinatorialCrossValidationResult`](@ref) from `split(cv, data)`. A split result runs the folds it holds, and evaluates them with the defaults of [`fold_evaluation`](@ref), as the direct route does. The fourth argument `cv_res` takes the split of `data` by the scheme `cv`, and the default splits `data` there. A search splits once and passes the split to the call of each candidate, so every candidate scores the same folds and evaluates them with the settings of `cv`.

`ex` is the FLoops executor of the splits. The method accepts every other keyword, such as the `id` of the single-path method, and ignores it.

# Algorithm

 1. Check the entry with [`assert_pipeline_entry`](@ref) and [`assert_allocation_entry`](@ref).
 2. Read `train_idx` and `test_idx` from `cv_res`, and refuse shuffled folds with [`assert_unshuffled_folds`](@ref).
 3. Read the evaluation keywords of `cv` with [`fold_evaluation`](@ref), giving `wd`, `pws`, `fa`, `store_weight_path` and `strict`. Read the drift of the held weights with [`held_weights_drift`](@ref), giving `hwd`.
 4. Through [`fold_loop`](@ref), fit the pipeline on the training rows of each split with [`pipeline_fold_fit`](@ref), and predict each test group of the split. This gives one vector of predictions for each split.
 5. Put the predictions into the paths of the scheme with [`sort_predictions`](@ref), and return the paths as a [`PopulationPredictionResult`](@ref).

# Validation

  - Everything [`assert_pipeline_entry`](@ref), [`assert_allocation_entry`](@ref), [`assert_unshuffled_folds`](@ref) and [`fold_loop`](@ref) refuse.

# Related

  - [`CombinatorialCrossValidation`](@ref)
  - [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CVER)`](@ref)
"""
function cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CombCVER,
                           cv_res::CombinatorialCrossValidationResult = split(cv, data);
                           ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(), kwargs...)
    assert_pipeline_entry(pipe, cv)
    assert_allocation_entry(pipe, data)
    (; train_idx, test_idx) = cv_res
    assert_unshuffled_folds(cv, train_idx)
    (; wd, pws, fa, store_weight_path, strict) = fold_evaluation(cv)
    hwd = held_weights_drift(wd, pws)
    predictions, _ = fold_loop(pipe, length(train_idx), ex, Vector{PredictionResult};
                               rd = data, train_idx = train_idx, test_idx = test_idx,
                               cv = cv) do fold
        res = pipeline_fold_fit(fold.est, fold.rd, fold.train)
        return [StatsAPI.predict(res, fold.rd, group; wd = wd, hwd = hwd, fa = fa,
                                 store_weight_path = store_weight_path, strict = strict,
                                 w_prev = fold.w_prev) for group in fold.test]
    end
    return PopulationPredictionResult(; pred = sort_predictions(cv_res, predictions))
end
"""
    pipeline_path_fit_and_predict(pipe::Pipeline_OnlPipe, data::Prices_RR, X::AbstractMatrix, folds, path_id; ex, wd, hwd, fa, pws, store_weight_path, strict, cv) -> MultiPeriodPredictionResult

Run one path of [`MultipleRandomised`](@ref) over a [`Pipeline`](@ref) on price-level or returns-level data. The path is an inner walk-forward over a subset of the assets.

The path views the pipeline at its assets, because the caller states each value for an asset of a step over the universe of `data`. [`path_fit_and_predict`](@ref) views an optimiser in the same way. `X` holds the returns of `data` over that universe, from [`input_universe_returns`](@ref).

# Algorithm

 1. Read the training rows `train_idx` and the test rows `test_idx` of each fold from `folds`. `folds` holds one `(train, test, asset)` tuple for each fold of the path, in the order of the split.
 2. For fold `i`, view `data` on the asset subset `cols` of the fold with `port_opt_view(data, :, cols)`, which takes the assets third at both levels. View the pipeline at `cols` with [`pipeline_step_view`](@ref) and `X`, which views every step that writes no data slot. The pipeline fits again on each subset, so it never selects from a fitted universe.
 3. Through [`fold_loop`](@ref), fit the pipeline on the training rows of each fold with [`pipeline_fold_fit`](@ref), and predict its test rows. The loop resolves each schedule for the fold, and the context holds `path_id`. When the folds of `cv` are a timeline and the pipeline [`needs_previous_weights`](@ref), the loop runs the folds of the path in sequence and gives each fold the weights of the previous fold. This gives the predictions and `est`, the estimator that the online arm threaded.
 4. Sort the predictions by their test rows with [`sort_predictions`](@ref).

# Returns

  - [`MultiPeriodPredictionResult`](@ref): The predictions of the path, with the `id` `path_id` and the estimator `est`.

# Related

  - [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::MultipleRandomised)`](@ref)
  - [`path_fit_and_predict`](@ref)
"""
function pipeline_path_fit_and_predict(pipe::Pipeline_OnlPipe, data::Prices_RR,
                                       X::AbstractMatrix, folds, path_id;
                                       ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                                       wd::Option{<:AbstractWeightDrift} = nothing,
                                       hwd::Option{<:AbstractWeightDrift} = wd,
                                       fa::Option{<:AbstractFeeAmortisation} = nothing,
                                       pws::Option{<:AbstractPreviousWeightsSource} = nothing,
                                       store_weight_path::Bool = false,
                                       strict::Bool = false, cv = nothing)
    train_idx = map(x -> x[1], folds)
    test_idx = map(x -> x[2], folds)
    function asset_view(i)
        cols = folds[i][3]
        return (pipeline_step_view(pipe, cols, X), port_opt_view(data, :, cols))
    end
    predictions, est = fold_loop(pipe, length(folds), ex; rd = data, train_idx = train_idx,
                                 test_idx = test_idx, path_id = path_id,
                                 fold_view = asset_view, pws = pws, cv = cv) do fold
        res = pipeline_fold_fit(fold.est, fold.rd, fold.train)
        return StatsAPI.predict(res, fold.rd, fold.test; wd = wd, hwd = hwd, fa = fa,
                                store_weight_path = store_weight_path, strict = strict,
                                w_prev = fold.w_prev)
    end
    return MultiPeriodPredictionResult(; pred = sort_predictions(test_idx, predictions),
                                       id = path_id, opt = est)
end
"""
    cross_val_predict(pipe::Pipeline_OnlPipe, data::Prices_RR, cv::MRCVR, cv_res = split(cv, data, pipe); ex = FLoops.ThreadedEx(), kwargs...) -> PopulationPredictionResult

Run asset-resampling cross-validation, [`MultipleRandomised`](@ref), over a [`Pipeline`](@ref) on price-level or returns-level data.

`pipe` is a [`Pipeline`](@ref), `Online(pipe)` or `Resume(res)`, the three roots that [`Pipeline_OnlPipe`](@ref) names. The entry check of each root runs first, so `Online(pipe)` is refused here unless `cv` is an Online Scheme, and `Resume(res)` is refused by [`assert_resume_scheme`](@ref).

Each path is an inner walk-forward over a random subset of the assets. The subset applies as a view through [`port_opt_view`](@ref) to the input data and to each step that writes no data slot. The pipeline fits again on the subset, and never selects from its fitted universe. A value for each asset that a step states over the assets of `data` reaches the right asset, as it does for an optimiser. The scheme draws assets and not rows, so each window of observations stays contiguous. Unlike combinatorial cross-validation, the method adds no approximation on price-level data.

`cv` is the scheme or its split, a [`MultipleRandomisedResult`](@ref) from `split(cv, data)`. A split result runs the paths and the asset subsets it holds, and evaluates them with the defaults of [`fold_evaluation`](@ref), as the direct route does. The fourth argument `cv_res` takes the split of `data` by the scheme `cv`. The default splits `data` in the frame of `pipe`, as [`fit_and_predict`](@ref) splits in the frame of its optimiser, see [`reader_coverage_flags`](@ref). A search splits once and passes the split to the call of each candidate, so every candidate scores the same folds and evaluates them with the settings of `cv`.

`ex` is the FLoops executor of the paths, and of the folds in each path. The method accepts every other keyword, such as the `id` of the single-path method, and ignores it. Each path carries its own `id`.

# Algorithm

 1. Check the entry with [`assert_pipeline_entry`](@ref) and [`assert_allocation_entry`](@ref).
 2. Read `train_idx`, `test_idx`, `asset_idx` and `path_ids` from `cv_res`, and refuse shuffled folds with [`assert_unshuffled_folds`](@ref).
 3. Put the `(train, test, asset)` tuples of the folds into one vector for each path, giving `dict`.
 4. Read the evaluation keywords of `cv` with [`fold_evaluation`](@ref), and the drift of the held weights with [`held_weights_drift`](@ref), giving `hwd`.
 5. Read the returns of `data` over its assets once with [`input_universe_returns`](@ref), giving `X`, which views each step.
 6. Run each path with [`pipeline_path_fit_and_predict`](@ref) through [`parallel_folds`](@ref), and return the paths as a [`PopulationPredictionResult`](@ref).

# Validation

  - Everything [`assert_pipeline_entry`](@ref), [`assert_allocation_entry`](@ref), [`assert_unshuffled_folds`](@ref) and [`fold_loop`](@ref) refuse.

# Returns

  - [`PopulationPredictionResult`](@ref): One [`MultiPeriodPredictionResult`](@ref) for each path.

# Related

  - [`MultipleRandomised`](@ref)
  - [`pipeline_path_fit_and_predict`](@ref)
  - [`port_opt_view`](@ref)
  - [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CVER)`](@ref)
"""
function cross_val_predict(pipe::Pipeline_OnlPipe, data::Prices_RR, cv::MRCVR,
                           cv_res::AbstractNonOptimisationSequentialCrossValidationResult = split(cv,
                                                                                                  data,
                                                                                                  pipe);
                           ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(), kwargs...)
    assert_pipeline_entry(pipe, cv)
    assert_allocation_entry(pipe, data)
    (; train_idx, test_idx, asset_idx, path_ids) = cv_res
    assert_unshuffled_folds(cv, train_idx)
    unique_ids = unique(path_ids)
    dict = [Vector{Tuple{eltype(train_idx), eltype(test_idx), eltype(asset_idx)}}(undef, 0)
            for _ in unique_ids]
    for (train, test, asset, path_id) in zip(train_idx, test_idx, asset_idx, path_ids)
        push!(dict[path_id], (train, test, asset))
    end
    (; wd, pws, fa, store_weight_path, strict) = fold_evaluation(cv)
    hwd = held_weights_drift(wd, pws)
    X = input_universe_returns(data)
    predictions = parallel_folds(length(unique_ids), ex, MultiPeriodPredictionResult) do i
        return pipeline_path_fit_and_predict(pipe, data, X, dict[i], i; ex = ex, wd = wd,
                                             hwd = hwd, fa = fa, pws = pws,
                                             store_weight_path = store_weight_path,
                                             strict = strict, cv = cv)
    end
    return PopulationPredictionResult(; pred = predictions)
end
"""
    reader_coverage_flags(rd::ReturnsResult, pipe::Pipeline) -> BitVector

Flag each asset of the returns data `rd` that the step that owns the rows of `pipe` can price.

The owner is the first prior step, or the optimisation step when the pipeline has no prior step, see [`pipeline_row_owner`](@ref). It reads `rd` in its own frame, with the gaps of a vector benchmark of the group of `pipe` dropped, see [`optimiser_gap_source`](@ref). A gap of a matrix benchmark is then a gap of the asset in the Excess Frame, as in the fit.

The steps before the owner must leave the values of `rd` as they are. An asset selector only removes assets, see [`is_universe_step`](@ref). Any other step before the owner changes the values or the rows that the owner reads, so the function reads the raw window. That window is the one that the split read before.

# Algorithm

 1. Find the owner `k` with `pipeline_row_owner`. With no owner, or with a step before it that is not a universe step, return the flags of the raw window.
 2. Otherwise return [`owner_coverage_flags`](@ref) of the estimator of step `k`.

# Arguments

  - $(arg_dict[:rd])
  - `pipe`: The pipeline that fits the window.

# Returns

  - `flags::BitVector`: `true` at each asset that the owner can price.

# Related

  - [`reader_coverage_flags`](@ref)
  - [`owner_coverage_flags`](@ref)
  - [`pipeline_row_owner`](@ref)
  - [`MultipleRandomised`](@ref)
"""
function reader_coverage_flags(rd::ReturnsResult, pipe::Pipeline)::BitVector
    k = pipeline_row_owner(pipe)
    if iszero(k) || !all(i -> is_universe_step(step_estimator(pipe.steps[i])), 1:(k - 1))
        return coverage_flags(rd.X, rd.pnl; dims = 1)
    end
    return owner_coverage_flags(rd, step_estimator(pipe.steps[k]), pipe)
end
"""
    owner_coverage_flags(rd::ReturnsResult, pe::AbstractPriorEstimator, pipe::Pipeline) -> BitVector
    owner_coverage_flags(rd::ReturnsResult, opt::AbstractPortfolioOptimiser, pipe::Pipeline) -> BitVector
    owner_coverage_flags(rd::ReturnsResult, owner, pipe::Pipeline) -> BitVector

Flag each asset of the returns data `rd` that the row owner `owner` of `pipe` can price.

# Algorithm

The method that Julia selects is the algorithm.

 1. A prior: frame `rd` at its source, drop the rows at the source of [`optimiser_gap_source`](@ref) of `pipe`, and return [`window_coverage_flags`](@ref).
 2. An optimiser: return [`optimiser_coverage_flags`](@ref) with the group of `pipe`.
 3. Any other owner, such as a schedule: return the flags of the raw window.

# Arguments

  - $(arg_dict[:rd])
  - `owner`: The estimator of the step that owns the rows, see [`pipeline_row_owner`](@ref).
  - `pipe`: The pipeline, whose group decides the drop of a gap of a vector benchmark.

# Returns

  - `flags::BitVector`: `true` at each asset that `owner` can price.

# Related

  - [`reader_coverage_flags`](@ref)
"""
function owner_coverage_flags(rd::ReturnsResult, pe::AbstractPriorEstimator,
                              pipe::Pipeline)::BitVector
    x_src = returns_source(pe)
    return window_coverage_flags(rd, optimiser_gap_source(rd, pipe, x_src), x_src,
                                 reads_factor_returns(pe), false)
end
function owner_coverage_flags(rd::ReturnsResult, opt::AbstractPortfolioOptimiser,
                              pipe::Pipeline)::BitVector
    return optimiser_coverage_flags(rd, opt, false, pipe)
end
function owner_coverage_flags(rd::ReturnsResult, ::Any, ::Pipeline)::BitVector
    return coverage_flags(rd.X, rd.pnl; dims = 1)
end
"""
    cross_val_predict(pipe::Pipeline_OnlPipe, data::Prices_RR, cv::CVER = KFold(), cv_res = split(cv, data); ex = FLoops.ThreadedEx(), id = nothing)

Run cross-validated prediction over a whole [`Pipeline`](@ref), and return a [`MultiPeriodPredictionResult`](@ref).

`pipe` is a [`Pipeline`](@ref), `Online(pipe)` or `Resume(res)`, the three roots that [`Pipeline_OnlPipe`](@ref) names. They share this method, and [`assert_pipeline_entry`](@ref) holds the check of each root.

# Return type by cross-validation scheme

`cross_val_predict` is the one entry point for every scheme, but the type of the Result depends on `cv`. A single-path scheme returns one series, and a multi-path scheme returns one series for each path. Code that reads the Result of one scheme, such as a `KFold` run, fails on the Result of the other kind. Branch on the scheme, not on the run.

| `cv` scheme                                     | Return type                           | `.pred` holds                       |
|:----------------------------------------------- |:------------------------------------- |:----------------------------------- |
| [`KFold`](@ref) / walk-forward ([`CVER`](@ref)) | [`MultiPeriodPredictionResult`](@ref) | one series, one prediction per fold |
| [`CombinatorialCrossValidation`](@ref)          | [`PopulationPredictionResult`](@ref)  | a per-path collection               |
| [`MultipleRandomised`](@ref)                    | [`PopulationPredictionResult`](@ref)  | a per-path collection               |

A split result of either multi-path scheme, from `split(cv, data)`, returns the same type as its scheme ([`CombCVER`](@ref), [`MRCVR`](@ref)).

The combinatorial scheme and the asset-resampling scheme have their own methods, and both take price-level or returns-level data. See [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CombinatorialCrossValidation)`](@ref) and [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::MultipleRandomised)`](@ref). The rest of this docstring is about the method for the contiguous, single-path schemes, [`KFold`](@ref) and the walk-forwards.

The method splits the input at its own level. The `split` methods of price-level data give contiguous windows, so a preprocessing step with state stays inside the fold. For each fold, the method fits the whole pipeline on the training window and predicts the test window, as [`fit`](@ref) and [`predict`](@ref) do for a holdout.

When the pipeline is time-dependent, fold `i` makes a [`TimeDependentContext`](@ref), and [`update_time_dependent_estimator`](@ref) swaps each schedule for its value at fold `i` before `fit` runs. The `rd` of the context is the input `data` before any step transforms it, so a callable of the pipeline sees the raw data of the fold. A schedule step can resolve to an estimator, and the fold optimises, or to a precomputed result, and the fold only predicts.

The scheme states through [`folds_are_time_ordered`](@ref) whether its folds are a timeline. A walk-forward answers `true`. So the folds of a pipeline that [`needs_previous_weights`](@ref) run in sequence. Each fold receives the weights of the previous fold in `w_prev` of the context. After the swap, [`factory`](@ref) also gives them to the optimisation steps. A [`KFold`](@ref) answers `false`, because its folds do not depend on each other. Its folds run in parallel with no previous weights and no [`factory`](@ref) pass, as the `KFold` path of an optimiser does.

Under an Online Scheme, the loop takes its online arm. The loop warms the pipeline up once, on the first training window. [`partial_fit!`](@ref) folds the new rows of each fold through the steps into the row owner. Where a refit would run, the fold calls `fit(pipe)` with no data, through [`pipeline_fold_fit`](@ref). At each fold, the run gives the same weights as the batch expanding walk-forward.

`Online(pipe)` declares a refit of the pipeline from a buffer of its input data. The online arm resolves the wrapper at its warm-up into a pipeline that carries a [`PipelineBufferState`](@ref). Every fold appends its new rows to the buffer, and `fit(pipe)` with no data is `fit(pipe, buffer)`. So the run is exact for every configuration, at the cost of a batch fit per fold. This includes the window-valued steps that the fold route refuses. With `max_history = w` the buffer keeps the last `w` input rows, and the run equals the rolling batch walk-forward whose purged training window holds `w` rows. Build both schemes with the training size `w + purged_size` and the same `purged_size`, such as `IndexWalkForward(w + p, t; purged_size = p)` and `OnlineIndexWalkForward(w + p, t; purged_size = p)`.

`Resume(res)` continues an online walk-forward over a pipeline from its Result, over the full history extended. The fold loop takes its resumed arm. The fold route and the refit route of `Online(pipe)` resume alike, because the entry reads the state off the pipeline through walks that take any estimator.

# Algorithm

 1. Check the entry with [`assert_pipeline_entry`](@ref) and [`assert_allocation_entry`](@ref).
 2. Read `train_idx` and `test_idx` from `cv_res`, and refuse shuffled folds with [`assert_unshuffled_folds`](@ref).
 3. Read the evaluation keywords of `cv` with [`fold_evaluation`](@ref), and the drift of the held weights with [`held_weights_drift`](@ref), giving `hwd`.
 4. Run the folds through [`fold_loop`](@ref). Each fold fits with [`pipeline_fold_fit`](@ref) and predicts its test rows. The online arm of the loop resolves `Online(pipe)` at its warm-up, and passes the pipeline from each fold to the next.
 5. Return the predictions as a [`MultiPeriodPredictionResult`](@ref) with `id` and the estimator that the online arm threaded.

# Arguments

  - `pipe`: The pipeline, `Online(pipe)`, or `Resume(res)` of a Result that holds a pipeline.
  - `data`: Price-level or returns-level input data ([`Prices_RR`](@ref)).
  - `cv::CVER`: The cross-validation scheme, with contiguous test folds and one path. The default is `KFold()`. [`folds_are_time_ordered`](@ref) decides whether its folds receive the weights of the previous fold, and [`folds_are_stepped`](@ref) decides whether the folds refit or fold.
  - $(arg_dict[:cv_res])
  - `ex`: The FLoops executor of the folds. The default is `FLoops.ThreadedEx()`.
  - `id`: The identifier that the Result stores.

# Validation

  - The pipeline holds no holdout step, an `Online(pipe)` runs only under an Online Scheme, and a `Resume(res)` runs only under a scheme that [`assert_resume_scheme`](@ref) accepts ([`assert_pipeline_entry`](@ref)).
  - A pipeline with an allocation step takes price data, and an allocation step that skips the folds scores the target weights ([`assert_allocation_entry`](@ref)).
  - The folds of `cv` are not shuffled ([`assert_unshuffled_folds`](@ref)).
  - The number of entries of each schedule is the number of folds, and the batch arms hold no [`Online`](@ref) ([`fold_loop`](@ref)).
  - Everything [`assert_online_entry`](@ref) refuses on the refit route of `Online(pipe)`, and everything the resumed arm of the fold loop refuses ([`Resume`](@ref)).

# Returns

  - [`MultiPeriodPredictionResult`](@ref): One prediction for each fold, in the order of the folds.

# Related

  - [`Pipeline`](@ref)
  - [`fit`](@ref)
  - [`TimeDependent`](@ref)
  - [`folds_are_time_ordered`](@ref)
  - [`search_cross_validation`](@ref)
  - [`MultiPeriodPredictionResult`](@ref)
  - [`PopulationPredictionResult`](@ref)
  - [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::CombinatorialCrossValidation)`](@ref)
  - [`cross_val_predict(pipe::Pipeline, data::Prices_RR, cv::MultipleRandomised)`](@ref)
  - [`Online`](@ref)
  - [`Resume`](@ref)
  - [`PipelineBufferState`](@ref)
"""
function cross_val_predict(pipe::Pipeline_OnlPipe, data::Prices_RR, cv::CVER = KFold(),
                           cv_res::AbstractCrossValidationResult = split(cv, data);
                           ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                           id = nothing)
    assert_pipeline_entry(pipe, cv)
    assert_allocation_entry(pipe, data)
    (; train_idx, test_idx) = cv_res
    assert_unshuffled_folds(cv, train_idx)
    (; wd, pws, fa, store_weight_path, strict) = fold_evaluation(cv)
    hwd = held_weights_drift(wd, pws)
    predictions, est = fold_loop(pipe, length(train_idx), ex; rd = data,
                                 train_idx = train_idx, test_idx = test_idx, cv = cv,
                                 pws = pws) do fold
        res = pipeline_fold_fit(fold.est, fold.rd, fold.train)
        return StatsAPI.predict(res, fold.rd, fold.test; wd = wd, hwd = hwd, fa = fa,
                                store_weight_path = store_weight_path, strict = strict,
                                w_prev = fold.w_prev)
    end
    return MultiPeriodPredictionResult(; pred = predictions, id = id, opt = est)
end
#! End: TimeDependent schedules as pipeline optimisation steps.
"""
    fitted_step_keeps_observations(fitted, data::AbstractReturnsResult) -> Bool

Return `true` when one fitted step of a pipeline keeps every observation of a returns window.

It is the companion of [`apply_fitted_step`](@ref), and it reads the same data levels. The window is always returns data, because its one caller is the returns-data [`predict`](@ref) of a [`PipelineResult`](@ref), and no step converts returns to prices. A returns preprocessing step changes the window, so it keeps the observations exactly when [`keeps_observations`](@ref) says so. A prices preprocessing step, a [`PricesToReturns`](@ref) step, and the result of every other step, such as a prior or an optimisation result, return the window unchanged, so they keep the observations. A nested [`PipelineResult`](@ref) keeps them when each of its own steps does.

# Arguments

  - `fitted`: The fitted result of one step, from a [`PipelineResult`](@ref).
  - `data`: The data window that the step receives.

# Returns

  - `flag::Bool`: `true` when the window that the step returns holds the observations of `data`, in the same order.

# Related

  - [`keeps_observations`](@ref)
  - [`apply_fitted_step`](@ref)
  - [`apply_fitted_steps_keeping`](@ref)
"""
function fitted_step_keeps_observations(::Any, ::AbstractReturnsResult)::Bool
    return true
end
function fitted_step_keeps_observations(f::Union{AbstractPreprocessingEstimator,
                                                 AbstractPreprocessingResult},
                                        ::AbstractReturnsResult)::Bool
    return keeps_observations(f)
end
function fitted_step_keeps_observations(::Union{AbstractPricesPreprocessingResult,
                                                AbstractPricesPreprocessingEstimator,
                                                PricesToReturns},
                                        ::AbstractReturnsResult)::Bool
    return true
end
function fitted_step_keeps_observations(f::PipelineResult,
                                        data::AbstractReturnsResult)::Bool
    return last(apply_fitted_steps_keeping(f.results, data))
end
"""
    apply_fitted_steps_keeping(results::Union{Tuple, AbstractVector}, data::AbstractReturnsResult) -> (data′, kept::Bool)

Apply the fitted steps of a pipeline to a data window, in step order, and say whether the window kept its observations.

It is [`apply_fitted_steps`](@ref) with one more answer. The returns-data method of [`predict(res::PipelineResult, data::AbstractReturnsResult, window)`](@ref) reads `kept`, and the fold records its rows when it is `true`.

# Algorithm

 1. Set `kept` to `true`.
 2. For each fitted result `f` in `results`, in step order, set `kept` to `false` when [`fitted_step_keeps_observations`](@ref) is `false` for `f` and the current `data`. Then replace `data` with `apply_fitted_step(f, data)`.
 3. Return the last `data` and `kept`.

# Arguments

  - `results`: The fitted result of each step, from a [`PipelineResult`](@ref).
  - `data`: The data window.

# Returns

  - `data′`: The changed data window, as [`apply_fitted_steps`](@ref) returns it.
  - `kept::Bool`: `true` when every step keeps the observations of the window.

# Related

  - [`apply_fitted_steps`](@ref)
  - [`fitted_step_keeps_observations`](@ref)
  - [`pipeline_fold_prediction`](@ref)
"""
function apply_fitted_steps_keeping(results::Union{Tuple, AbstractVector},
                                    data::AbstractReturnsResult)
    kept = true
    for f in results
        kept = kept && fitted_step_keeps_observations(f, data)
        data = apply_fitted_step(f, data)
    end
    return data, kept
end
"""
    pipeline_fold_prediction(pred::PredictionResult, test_idx::Colon, kept::Bool)
    pipeline_fold_prediction(pred::PredictionResult, test_idx::VecInt, kept::Bool)

Record the rows of a pipeline fold on its prediction, when the fitted steps kept them.

The weight-level [`predict`](@ref) of the optimisation result receives the window after the fitted steps, so it cannot know the rows of the window and records `idx = nothing`. When every step kept the observations, the rows of the window are `test_idx`, and the method records them. A realised [`factor_attribution`](@ref) of the cross-validation then finds the block rows of each fold by position. A whole-sample prediction, `test_idx = :`, records no rows, as the whole-sample `predict` of an optimisation result does.

# Arguments

  - `pred`: The prediction on the changed window.
  - `test_idx`: The rows of the input data in the window, or `:`.
  - `kept`: Whether the fitted steps kept every observation of the window, from [`apply_fitted_steps_keeping`](@ref).

# Validation

  - When `kept` is `true`, the prediction has one observation for each entry of `test_idx`. Raises a `DimensionMismatch`, because a step answered [`keeps_observations`](@ref) with `true` and changed the number of observations.

# Returns

  - `pred::PredictionResult`: `pred` with `idx = test_idx` when `kept` is `true`, and `pred` itself otherwise.

# Related

  - [`PredictionResult`](@ref)
  - [`apply_fitted_steps_keeping`](@ref)
  - [`keeps_observations`](@ref)
"""
function pipeline_fold_prediction(pred::PredictionResult, ::Colon, ::Bool)
    return pred
end
function pipeline_fold_prediction(pred::PredictionResult, test_idx::VecInt, kept::Bool)
    if !kept
        return pred
    end
    T = size(pred.rd.X, 1)
    @argcheck(T == length(test_idx),
              DimensionMismatch("the fitted steps of the pipeline state that they keep every observation, but the window of $(length(test_idx)) observations became $T. A step whose keeps_observations method returns true must not drop, add or move an observation."))
    return rebuild_struct(pred, (; idx = test_idx))
end
