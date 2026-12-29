"""
    cross_val_predict(opt, rd::ReturnsResult, cv::CVER = KFold(); cols = :, ex = FLoops.ThreadedEx())
    cross_val_predict(opt, rd::ReturnsResult, cv::CVER, cv_res::AbstractCrossValidationResult; ex = FLoops.ThreadedEx())

Run cross-validated portfolio optimisation and return predictions over all folds.

Accepts either an optimisation estimator or an optimisation result. When `cols` is
provided, restricts the optimisation to that subset of assets. Parallel fold execution
is controlled by `ex`.

The form with `cv_res` runs the folds of a split that the caller made already. A caller that runs many estimators over one scheme splits once, and every estimator then scores the same folds. That form takes no `cols`, because the split belongs to the data as the caller passes it. View `rd` by the columns before the split.

`opt` can be the declaration `Online(opt)` of an optimiser, such as `Online(blend; max_history = …)` of a [`Blend`](@ref). The online arm of the fold loop resolves it at its warm-up, as it resolves the step `Online(opt)` of a [`Pipeline`](@ref). The call gives the folds of `cross_val_predict(Pipeline(; steps = [Online(opt)]), rd, cv)`. The Result holds the optimiser that the loop threaded, and `Resume(res)` continues the run. A declaration needs an Online Scheme, see [`assert_online_optimiser_entry`](@ref).

# Arguments

  - `opt`: Optimisation estimator or result, or the declaration `Online(opt)` of an optimisation estimator.
  - `rd::ReturnsResult`: Returns data used for fitting and prediction.
  - `cv::CVER`: Cross-validation scheme. Defaults to `KFold()`.
  - $(arg_dict[:cv_res])
  - `cols`: Column selector. Defaults to `:` (all assets).
  - `ex`: FLoops executor controlling parallelism. Defaults to `FLoops.ThreadedEx()`.

# Validation

  - Everything that [`assert_internal_optimiser`](@ref), [`assert_external_optimiser`](@ref) and [`assert_online_optimiser_entry`](@ref) refuse.

# Returns

  - Cross-validation prediction result.

# Related

  - [`KFold`](@ref)
  - [`AbstractWalkForwardEstimator`](@ref)
  - [`fit_and_predict`](@ref)
  - [`Online`](@ref)
  - [`Resume`](@ref)
"""
function cross_val_predict(opt::Union{OptE_TD,
                                      Online{<:AbstractNonFiniteAllocationOptimisationEstimator}},
                           rd::ReturnsResult, cv::CVER = KFold(); cols = :,
                           ex::FLoops.Transducers.Executor = FLoops.ThreadedEx())
    assert_internal_optimiser(opt)
    assert_external_optimiser(opt)
    assert_online_optimiser_entry(opt, cv)
    if !isa(cols, Colon)
        # The view indexes the matrix by `cols`, so it reads the matrix before the cut.
        opt = port_opt_view(opt, cols, rd.X)
        rd = port_opt_view(rd, cols)
    end
    return fit_and_predict(opt, rd, cv; ex = ex)
end
function cross_val_predict(opt::Union{OptE_TD,
                                      Online{<:AbstractNonFiniteAllocationOptimisationEstimator}},
                           rd::ReturnsResult, cv::CVER,
                           cv_res::AbstractCrossValidationResult;
                           ex::FLoops.Transducers.Executor = FLoops.ThreadedEx())
    assert_internal_optimiser(opt)
    assert_external_optimiser(opt)
    assert_online_optimiser_entry(opt, cv)
    return fit_and_predict(opt, rd, cv, cv_res; ex = ex)
end
"""
    assert_online_optimiser_entry(opt, cv)
    assert_online_optimiser_entry(o::Online{<:AbstractNonFiniteAllocationOptimisationEstimator}, cv)

Refuse the declaration `Online(opt)` of an optimiser at the entry of [`cross_val_predict`](@ref), under a scheme that is not an Online Scheme.

`Online(opt)` declares the state that the online arm of the fold loop seeds at its warm-up. Only an Online Scheme runs that arm, so under any other scheme no fold resolves the declaration. Every fold of such a scheme refits from its training window already. The check names the two ways out, as [`assert_pipeline_entry`](@ref) does for `Online(pipe)`.

# Algorithm

The method that Julia selects is the algorithm.

 1. `opt` is not a declaration: pass.
 2. `opt` is a declaration: refuse unless [`folds_are_stepped`](@ref) answers `true` for `cv`.

# Arguments

  - `opt`: The estimator that `cross_val_predict` receives.
  - `cv`: The cross-validation scheme.

# Validation

  - `cv` is an Online Scheme when `opt` is a declaration `Online(opt)`. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`cross_val_predict`](@ref)
  - [`Online`](@ref)
  - [`folds_are_stepped`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
"""
function assert_online_optimiser_entry(::Any, ::Any)::Nothing
    return nothing
end
function assert_online_optimiser_entry(o::Online{<:AbstractNonFiniteAllocationOptimisationEstimator},
                                       cv)::Nothing
    @argcheck(folds_are_stepped(cv),
              ArgumentError("`Online($(typeof(o.est).name.name))` declares a state that the online arm of the fold loop seeds at its warm-up, and this scheme is not an Online Scheme, so no fold resolves it, and every fold refits from its training window already. Build the scheme with `OnlineIndexWalkForward` or `OnlineDateWalkForward`, or hand `cross_val_predict` the plain optimiser."))
    return nothing
end
function cross_val_predict(opt::AbstractNonFiniteAllocationOptimisationResult,
                           rd::ReturnsResult, cv::CVER = KFold(),
                           cv_res::AbstractCrossValidationResult = split(cv, rd);
                           ex::FLoops.Transducers.Executor = FLoops.ThreadedEx())
    return fit_and_predict(opt, rd, cv, cv_res; ex = ex)
end

export cross_val_predict
