"""
    step_panel_kwargs(ce::AbstractCovarianceEstimator, state::SampleBufferState,
                      rd::ReturnsResult) -> NamedTuple
    step_panel_kwargs(ce::AbstractCovarianceEstimator, state, rd::ReturnsResult) -> NamedTuple

Read the parts of the Asset Panel of a step that the fold of a covariance estimator takes, as keywords of [`partial_fit!`](@ref).

A [`SampleBufferState`](@ref) records the masks and the Panel Fields beside its rows, and the call with no data fits the panel of these rows. [`reads_panel_fields`](@ref) and [`reads_estimation_mask`](@ref) answer what the estimator reads. The buffer thus gives the same estimate as a batch fit. A [`BlockDiagonalCovariance`](@ref) that names a `group` reads a Panel Field. An exact fold reads no Panel Field, and it takes the masks that its batch fit reads.

The step skips a static panel, so it records none of its Panel Fields. A call with no data of a [`BlockDiagonalCovariance`](@ref) that names a `group` then holds no Asset Panel. The keyword `groups` of that call gives the Known Groups.

# Algorithm

 1. `state` is a buffer, `ce` reads Panel Fields, and `rd.pnl` holds time-varying Panel Fields: return both masks and the fields.
 2. Otherwise, read the active mask with [`step_active_mask`](@ref). Return no keyword when there is none.
 3. `state` is a buffer: return the active mask, and the estimation mask too when `ce` reads it.
 4. Any other state: return the masks that [`fold_mask_keywords`](@ref) gives.

# Arguments

  - $(arg_dict[:ce])
  - `state`: The state that the estimator carries, or `nothing` before the first fold.
  - `rd`: The returns data of the step.

# Validation

  - Everything [`step_active_mask`](@ref) refuses, in step 2, but an estimation mask that differs from the active mask.

# Returns

  - `kwargs::NamedTuple`: The keywords of the fold.

# Related

  - [`partial_fit!`](@ref)
  - [`step_active_mask`](@ref)
  - [`fold_mask_keywords`](@ref)
  - [`step_implied_volatility_kwargs`](@ref)
"""
function step_panel_kwargs(ce::AbstractCovarianceEstimator, ::SampleBufferState,
                           rd::ReturnsResult)
    pnl = rd.pnl
    if reads_panel_fields(ce) &&
       !isnothing(pnl) &&
       !panel_is_static(pnl) &&
       !isnothing(pnl.pf)
        return (; amsk = pnl.amsk, emsk = pnl.emsk, panel_fields = pnl.pf)
    end
    amsk = step_active_mask(nothing, rd)
    return if isnothing(amsk)
        (;)
    elseif reads_estimation_mask(ce)
        (; amsk = amsk, emsk = pnl.emsk)
    else
        (; amsk = amsk)
    end
end
function step_panel_kwargs(ce::AbstractCovarianceEstimator, ::Any, rd::ReturnsResult)
    amsk = step_active_mask(nothing, rd)
    return isnothing(amsk) ? (;) : fold_mask_keywords(ce, amsk, rd.pnl.emsk)
end
"""
    batch_from_state(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator, InverseVolatility, NestedClustered, AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator})
    batch_from_state(opt::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio})
    batch_from_state(opt::AbstractJuMPOptimisationEstimator)
    batch_from_state(opt::Union{HierarchicalRiskParity, HierarchicalEqualRiskContribution, SchurComplementHierarchicalRiskParity})
    batch_from_state(opt::AbstractFiniteAllocationOptimisationEstimator)
    batch_from_state(opt::AbstractPortfolioOptimiser)

Turns a folded optimiser into the batch call that reads it out, an estimator and a [`ReturnsResult`](@ref) or `nothing`.

`optimise(opt)` with no returns rebuilds the `ReturnsResult` and calls the ordinary batch path, so no member above the prior needs a method of its own. The prior becomes `prior(pe)`, a prior result, which the batch path does not refit, so the solve reads the folded prior.

The rebuilt `ReturnsResult` holds every observation that the step folded, and the folded prior drops the observations of a Shared Series gap, see [`shared_series_buffer`](@ref). The folded prior records the observations that it dropped in its `ss_gaps`, see [`shared_series_record`](@ref), so the function returns the whole `ReturnsResult`. The head then drops the marked observations itself, see [`prior_shared_series_rows`](@ref), and the prior and every reader that pairs its observations with the last observations of the returns data read the same observations, as in the batch fit. Each fallback receives the whole `ReturnsResult` and drops by its own rule, as in the batch fit. This function drops the context, because the estimator it returns is a batch configuration over the rebuilt `ReturnsResult`. It never writes the state, so two calls on one estimator give the same answer.

The `cache` of the optimiser selects the branch. An optimiser whose `cache` is `nothing` has taken no step, and [`batch_without_state`](@ref) answers for it. This function returns any other optimiser with `nothing` as its returns data. Its batch function decides whether it answers without returns. `optimise(opt)` with no returns does not reach this function for a [`PreviousWeights`](@ref), because that head has its own method of `optimise(opt)` with no data.

# Algorithm

 1. A JuMP head or a hierarchical head reads out the bundle it holds in `opt`, and rebuilds itself around the bundle.
 2. An optimiser with no state goes to [`batch_without_state`](@ref).
 3. Rebuild `rd` with [`returns_result`](@ref).
 4. Rebuild the optimiser with `cache = nothing`. An optimiser that holds a prior also replaces `pe` with the result of the folded prior, through [`read_folded_prior`](@ref). When the read refuses a window that covers no asset, `pe` stays, and the solve refits it over `rd`. When the read prices no asset, `pe` is a prior result that prices no asset, and the solve fails on it. The prior of its weight finaliser reads out in the same way, with [`read_out_head_finaliser`](@ref).
 5. Return the optimiser and `rd`.

# Arguments

  - `opt`: The optimiser to read out.

# Validation

  - `opt` is not a finite allocation. An `ArgumentError` is thrown otherwise, because a finite allocation has no step.
  - Everything [`batch_without_state`](@ref) and [`returns_result`](@ref) refuse.

# Returns

  - `(opt, rd)::Tuple`: The batch estimator and the `ReturnsResult` to run it over, or `nothing`.

# Related

  - [`optimise`](@ref)
  - [`returns_result`](@ref)
  - [`partial_fit!`](@ref)
  - [`prior`](@ref)
  - [`prior_shared_series_rows`](@ref)
  - [`read_folded_prior`](@ref)
"""
function batch_from_state(opt::Union{JuMPOptimiser,
                                     AbstractBaseClusteringOptimisationEstimator,
                                     InverseVolatility, NestedClustered,
                                     AbstractBaseStackingOptimisationEstimator,
                                     AbstractBaseSubsetResamplingOptimisationEstimator})
    return batch_from_state(opt, opt.cache, opt.pe)
end
function batch_from_state(opt::Union{EqualWeighted, RandomWeighted,
                                     BestConstantRebalancedPortfolio})
    return batch_from_state(opt, opt.cache, nothing)
end
# The `cache` selects the branch, and the prior, `nothing` for an optimiser that holds none,
# is rebuilt beside it.
function batch_from_state(opt, ::Nothing, pe)
    return batch_without_state(opt, pe)
end
function batch_from_state(opt, ::AbstractPartialFitState, ::Nothing)
    rd = returns_result(opt)
    return read_out_head_finaliser(rebuild_struct(opt, (; cache = nothing))), rd
end
function batch_from_state(opt, ::AbstractPartialFitState, pe)
    rd = returns_result(opt)
    return read_out_head_finaliser(rebuild_struct(opt,
                                                  (; pe = read_folded_prior(pe, rd),
                                                   cache = nothing))), rd
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the folded prior `pe` out for the batch call of [`batch_from_state`](@ref), or returns what the solve reads when the read refuses its window.

A prior read refuses a window with no asset in its Coverage Universe with an `IsEmptyError`, as the batch prior refuses it, see [`assert_carry_covers_an_asset`](@ref). The batch solve meets that refusal inside [`optimise`](@ref), where [`covered_solve`](@ref) turns it into an [`OptimisationFailure`](@ref) and the fallback chain runs.

The function therefore returns the estimator itself. The solve refits it over the rebuilt returns, which hold every observation that the step folded. A batch fit reads no partial-fit state, so the refit is the batch fit over those rows. The online read then answers the window as the batch walk-forward answers it. A read that covers an asset pays nothing for the check.

A prior of the library gives the `NaN` estimate for a covered window whose assets it cannot price, and the read returns it. A prior that a user writes can refuse such a window with a [`NoInvestableAssetError`](@ref), as [`investable_mask`](@ref) does. A refit of such a prior can need data that `rd` does not hold, such as the Panel Fields. The function then returns [`no_asset_prior`](@ref) over the returns of `rd`. The solve fails on it with the same error, see [`covered_solve`](@ref). The fallback chain then runs, as in the batch solve over the same window.

# Arguments

  - `pe`: The folded prior estimator.
  - $(arg_dict[:rd]) It holds the rows that the head folded.

# Returns

  - `pr::Union{AbstractPriorResult, AbstractPriorEstimator}`: The prior that the state gives, or `pe` when the read raises an `IsEmptyError`. On a [`NoInvestableAssetError`](@ref), a prior result that prices no asset.

# Related

  - [`batch_from_state`](@ref)
  - [`prior`](@ref)
  - [`assert_carry_covers_an_asset`](@ref)
  - [`covered_solve`](@ref)
  - [`NoInvestableAssetError`](@ref)
  - [`no_asset_prior`](@ref)
"""
function read_folded_prior(pe, rd::ReturnsResult)
    return try
        prior(pe)
    catch err
        if isa(err, NoInvestableAssetError)
            # A refit needs data that the buffer of the head may not keep, such as the Panel
            # Fields of a Cross-Sectional Factor Prior, so the read states the prior that
            # prices no asset (#2582). A prior of the library states it itself (#2587), so
            # only a prior that a user writes reaches this arm.
            no_asset_prior(rd.X)
        elseif isa(err, IsEmptyError)
            pe
        else
            rethrow()
        end
    end
end
function batch_from_state(opt::AbstractJuMPOptimisationEstimator)
    inner, rd = batch_from_state(opt.opt)
    return rebuild_struct(opt, (; opt = inner)), rd
end
function batch_from_state(opt::Union{HierarchicalRiskParity,
                                     HierarchicalEqualRiskContribution,
                                     SchurComplementHierarchicalRiskParity})
    inner, rd = batch_from_state(opt.opt)
    return rebuild_struct(opt, (; opt = inner)), rd
end
"""
    batch_without_state(opt, pe::AbstractPriorResult)
    batch_without_state(opt, pe)

Answers for an optimiser that has taken no step.

An optimiser whose prior is already a result needs no returns to solve. This function returns it with no returns data, `nothing`, and the batch function solves on the prior result alone. Any other optimiser has no state and no prior result to answer from, and this function refuses it with an `ArgumentError`. The message names the step that fills the state and the batch function that takes the returns.

# Validation

  - `pe` is an [`AbstractPriorResult`](@ref). An `ArgumentError` is thrown otherwise.

# Related

  - [`batch_from_state`](@ref)
  - [`partial_fit!`](@ref)
"""
function batch_without_state(opt, ::AbstractPriorResult)
    return opt, nothing
end
function batch_without_state(opt, ::Any)
    return throw(ArgumentError("`optimise(opt)` with no returns reads the state the online step wrote, and this `$(typeof(opt).name.name)` has taken no step: its `cache` is `nothing`. Fold observations with `partial_fit!(opt, rd)` first, or pass the returns to `optimise(opt, rd)`."))
end
"""
    step_head_finaliser(opt, rd::ReturnsResult, args...)
    step_head_finaliser(opt::JuMPOptimiser, rd::ReturnsResult, args...)
    step_finaliser(wf, rd::ReturnsResult, args...)

Take the online step of the weight finaliser `wf` of a head, see [`step_finaliser`](@ref).

The step of a head folds its rows into its own prior and context, and then into the prior of its finaliser. A [`JuMPOptimiser`](@ref) holds no finaliser. A finaliser that holds no state, and every finaliser but a [`JuMPWeightFinaliser`](@ref), passes unchanged, so the head is not rebuilt.

# Algorithm

The method that Julia selects is the algorithm.

 1. `step_head_finaliser`: step `opt.wf` with `step_finaliser(opt.wf, rd, args...)`, and rebuild `opt` with the result when it is a new finaliser.
 2. `step_finaliser` of any finaliser but a `JuMPWeightFinaliser`: return `wf`.

# Arguments

  - `opt`: The head that holds the finaliser.
  - `wf`: The weight finaliser.
  - `rd`: The returns data of the step.
  - `args...`: The source of the group of the head, when the head holds a prior.

# Returns

  - `opt` or `wf`, stepped.

# Related

  - [`partial_fit!`](@ref)
  - [`read_out_head_finaliser`](@ref)
"""
function step_head_finaliser(opt, rd::ReturnsResult, args...)
    wf = step_finaliser(opt.wf, rd, args...)
    return wf === opt.wf ? opt : rebuild_struct(opt, (; wf = wf))
end
function step_head_finaliser(opt::JuMPOptimiser, ::ReturnsResult, args...)
    return opt
end
function step_finaliser(wf, ::ReturnsResult, args...)
    return wf
end
"""
    read_out_head_finaliser(opt)
    read_out_head_finaliser(opt::JuMPOptimiser)

Read the prior of the weight finaliser `wf` of a head out of its state, see [`step_finaliser`](@ref).

`optimise(opt)` with no returns reads the prior of the finaliser out beside the prior of the head, with [`batch_from_state`](@ref). A [`JuMPOptimiser`](@ref) holds no finaliser. A finaliser that holds no state, and every finaliser but a [`JuMPWeightFinaliser`](@ref), passes unchanged, so the head is not rebuilt.

# Algorithm

The method that Julia selects is the algorithm.

 1. Read `opt.wf` out with [`read_out_finaliser`](@ref), and rebuild `opt` with the result when it is a new finaliser.
 2. A `JuMPOptimiser`: return `opt`.

# Arguments

  - `opt`: The head that holds the finaliser.

# Returns

  - `opt`, read out.

# Related

  - [`batch_from_state`](@ref)
  - [`step_head_finaliser`](@ref)
"""
function read_out_head_finaliser(opt)
    wf = read_out_finaliser(opt.wf)
    return wf === opt.wf ? opt : rebuild_struct(opt, (; wf = wf))
end
function read_out_head_finaliser(opt::JuMPOptimiser)
    return opt
end
"""
    read_out_finaliser(wf)
    read_out_finaliser(wf::JuMPWeightFinaliser)

Read the prior of a weight finaliser out of its state, for [`read_out_head_finaliser`](@ref).

A [`JuMPWeightFinaliser`](@ref) whose prior `pe` holds a state, and whose block reads a prior, replaces `pe` with `prior(pe)`, see [`step_finaliser`](@ref). Every other finaliser holds no state of a prior, and passes unchanged.

# Arguments

  - `wf`: The weight finaliser.

# Returns

  - `wf`: The finaliser, read out, or `wf` itself.

# Related

  - [`step_finaliser`](@ref)
  - [`read_out_head_finaliser`](@ref)
"""
function read_out_finaliser(wf)
    return wf
end
"""
    online_wrapper_path(opt::Union{InverseVolatility, EqualWeighted, RandomWeighted,
                                   BestConstantRebalancedPortfolio,
                                   AbstractBaseClusteringOptimisationEstimator, NestedClustered,
                                   AbstractBaseStackingOptimisationEstimator,
                                   AbstractBaseSubsetResamplingOptimisationEstimator})

Name the first [`Online`](@ref) declaration in a head that holds a weight finaliser, or answer `nothing`.

The generic walk of [`online_wrapper_path`](@ref) reads the fields that hold an estimator, and a weight finaliser is an algorithm. The warm-up resolves a declaration in the prior `pe` of a [`JuMPWeightFinaliser`](@ref), see [`update_online_estimator`](@ref). A batch fit refuses it at the entry by its path, `"wf.pe"`, as it refuses one in the prior of the head.

# Algorithm

 1. Answer the path that the generic walk finds in the fields of the head.
 2. Otherwise answer the path in the finaliser, after `"wf"`, with `finaliser_wrapper_path`. A [`JuMPWeightFinaliser`](@ref) answers the path in its prior, after `"pe"`, see [`step_finaliser`](@ref). Every other finaliser, and a schedule, answers `nothing`.

# Arguments

  - `opt`: The head.

# Returns

  - `path::Option{<:String}`: The dotted path of the first wrapper found, or `nothing`.

# Related

  - [`assert_batch_entry`](@ref)
  - [`online_wrapper_path`](@ref)
"""
function online_wrapper_path(opt::Union{InverseVolatility, EqualWeighted, RandomWeighted,
                                        BestConstantRebalancedPortfolio,
                                        AbstractBaseClusteringOptimisationEstimator,
                                        NestedClustered,
                                        AbstractBaseStackingOptimisationEstimator,
                                        AbstractBaseSubsetResamplingOptimisationEstimator})
    path = invoke(online_wrapper_path,
                  Tuple{Union{AbstractEstimator, StatsBase.CovarianceEstimator}}, opt)
    return isnothing(path) ? finaliser_wrapper_path(opt.wf) : path
end
"""
    finaliser_wrapper_path(wf)

Name the first [`Online`](@ref) declaration in the weight finaliser `wf` of a head, after `"wf"`, or answer `nothing`.

A [`JuMPWeightFinaliser`](@ref) answers the path in its prior `pe`, see [`step_finaliser`](@ref). Every other finaliser, and a [`TimeDependent`](@ref) schedule, answers `nothing`, because the warm-up resolves no declaration in it.

# Arguments

  - `wf`: The weight finaliser.

# Returns

  - `path::Option{<:String}`: The dotted path of the wrapper from the head, or `nothing`.

# Related

  - [`online_wrapper_path`](@ref)
  - [`assert_batch_entry`](@ref)
"""
function finaliser_wrapper_path(wf)
    return nothing
end
"""
    copy_states(opt::Union{InverseVolatility, EqualWeighted, RandomWeighted,
                           BestConstantRebalancedPortfolio, AbstractBaseClusteringOptimisationEstimator,
                           NestedClustered, AbstractBaseStackingOptimisationEstimator,
                           AbstractBaseSubsetResamplingOptimisationEstimator})

Copy every partial-fit state of a head that holds a weight finaliser, the state of its finaliser among them.

The generic walk of [`copy_states`](@ref) reads the fields that hold an estimator, and a weight finaliser is an algorithm. The step of the head folds the prior of its finaliser, see [`step_head_finaliser`](@ref). This method copies that state too, so `partial_fit` stays a value verb.

# Related

  - [`copy_states`](@ref)
  - [`step_finaliser`](@ref)
"""
function copy_states(opt::Union{InverseVolatility, EqualWeighted, RandomWeighted,
                                BestConstantRebalancedPortfolio,
                                AbstractBaseClusteringOptimisationEstimator,
                                NestedClustered, AbstractBaseStackingOptimisationEstimator,
                                AbstractBaseSubsetResamplingOptimisationEstimator})
    opt = invoke(copy_states,
                 Tuple{Union{AbstractEstimator, StatsBase.CovarianceEstimator}}, opt)
    wf = copy_states(opt.wf)
    return wf === opt.wf ? opt : rebuild_struct(opt, (; wf = wf))
end
function batch_from_state(opt::AbstractFiniteAllocationOptimisationEstimator)
    return throw(ArgumentError("a `$(typeof(opt))` has no online step, so `optimise(opt)` with no returns has no state to read: a finite allocation reads no returns window. Allocate the result `res` of an optimiser with `optimise(da, FiniteAllocationInput(res; prices))`, or end a `Pipeline` with a `WeightsToShares` step, which allocates at the last price row."))
end
function batch_from_state(opt::AbstractPortfolioOptimiser)
    return opt, nothing
end
"""
    no_returns_data_refusal(opt::AbstractPortfolioOptimiser) -> IsNothingError

Refusal of a head that reads the returns matrix of its window, when the call holds no returns data.

A call on a prior result alone holds no returns data. A solve, `optimise(opt)`, passes `rd = nothing` to a fallback, and to the inner optimisers of a meta head such as [`NestedClustered`](@ref). The fit of an uncertainty set passes it to the reference optimiser of a [`VarianceFraction`](@ref). These heads read the returns matrix `rd.X`: [`EqualWeighted`](@ref), [`RandomWeighted`](@ref), [`BestConstantRebalancedPortfolio`](@ref), [`OnlinePortfolioSelection`](@ref), [`Blend`](@ref) and [`BudgetedHindsightPath`](@ref). The method of [`optimise_once`](@ref) on `Nothing` of each throws this error.

# Arguments

  - `opt`: The head.

# Returns

  - `err::IsNothingError`: The error. Its text names the head, the calls that reach it, and the remedy of each.

# Related

  - [`optimise_once`](@ref)
  - [`batch_optimise`](@ref)
  - [`assert_returns_data_entry`](@ref)
"""
function no_returns_data_refusal(opt::AbstractPortfolioOptimiser)
    return IsNothingError("`$(nameof(typeof(opt)))` reads the returns matrix `rd.X` of its window, and this call holds no returns data. A call on a prior result alone passes none to this head: a solve, `optimise(opt)`, to the inner optimiser of a meta head or to a fallback, and the fit of an uncertainty set to the reference optimiser of a `VarianceFraction`. Pass the returns data to the call, as in `optimise(opt, rd)` or the fit of the set with `rd`, or state the reference portfolio `w0` of the `VarianceFraction` as a weight vector.")
end
# The docstring of `no_returns_data_refusal` states the methods on `Nothing`.
function optimise_once(opt::Union{EqualWeighted, RandomWeighted,
                                  BestConstantRebalancedPortfolio}, ::Nothing; kwargs...)
    return throw(no_returns_data_refusal(opt))
end
"""
    optimise(opt::AbstractPortfolioOptimiser; kwargs...)

Reads out a folded optimiser. It rebuilds the [`ReturnsResult`](@ref) from the state and solves once over it.

This method reads the state of the online step, and it is also the one entry of every optimiser that takes no returns. The method of `optimise` that takes data refuses `nothing` and an empty `ReturnsResult`, see [`assert_returns_data_entry`](@ref). The optimiser answers from what it holds. That is a prior that is already a result, which this entry has always served, or the state that its [`partial_fit!`](@ref) steps wrote. The batch path of `optimise(opt, rd)`, [`batch_optimise`](@ref), then runs over the rebuilt `ReturnsResult`, and it fits the constraint estimators, the clustering, the uncertainty sets and the inner optimisers as a batch run does. A failed solve changes no state, so the fallback chain runs as in batch.

```julia
mr = MeanRisk(; opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv))
for t in 1:warmup
    mr = partial_fit!(mr, port_opt_view(rd, t:t, :))   # folds; solves nothing
end
res = optimise(mr)                                     # reads out; solves once
```

# Algorithm

 1. Turn `opt` into a batch estimator and its `rd` with [`batch_from_state`](@ref).
 2. Run [`batch_optimise`](@ref) on them. It takes `rd = nothing` for an optimiser whose prior is a result, which `optimise(opt, rd)` refuses.

# Arguments

  - `opt`: The optimiser to read out.
  - `kwargs...`: The keyword arguments of the batch function, `dims`, `str_names` and `save`, passed on unchanged.

# Validation

  - Everything [`batch_from_state`](@ref) refuses.

# Returns

  - `res::AbstractOptimisationResult`: The result that the batch function gives over the observations folded so far.

# Related

  - [`partial_fit!`](@ref)
  - [`batch_from_state`](@ref)
  - [`batch_optimise`](@ref)
  - [`returns_result`](@ref)
  - [`update_online_estimator`](@ref): resolves an [`Online`](@ref) prior before the first step.
"""
function optimise(opt::AbstractPortfolioOptimiser; kwargs...)
    opt, rd = batch_from_state(opt)
    return batch_optimise(opt, rd; kwargs...)
end
"""
    optimise(pw::PreviousWeights; kwargs...)

Reads out a [`PreviousWeights`](@ref) with no returns data, with or without a fallback.

The head holds `w` when `w` is set, as the batch verb does. With nothing to hold the head fails, and the batch verb hands its returns data to the fallback. Here no returns data exists to hand on, so the fallback reads itself out from the rows that [`partial_fit!`](@ref) folded into it through [`step_fallback`](@ref). So the head answers online as it answers in batch, also when it is the fallback of an [`OnlinePortfolioSelection`](@ref) head. A head with no fallback takes this method too, and [`read_out_fallback`](@ref) returns its Result as it is. That is the held weights, or a failure when the head has nothing to hold.

# Algorithm

 1. Set every [`TimeDependent`](@ref) field of `pw` to its static default, with [`reset_time_dependent_estimator`](@ref).
 2. Hold `w` with [`optimise_once`](@ref), giving `res`.
 3. Walk the fallback chain after `res` with [`read_out_fallback`](@ref).

# Arguments

  - `pw`: The hold-only head.
  - `kwargs`: The keyword arguments of `optimise` with no data on the fallback, passed on unchanged.

# Validation

  - Everything that `optimise(fb)` with no data refuses on the fallback `fb`, when `w` is `nothing`.

# Returns

  - `res::AbstractOptimisationResult`: The held weights, or the Result of the fallback chain when `w` is `nothing`.

# Related

  - [`PreviousWeights`](@ref)
  - [`partial_fit!`](@ref)
  - [`step_fallback`](@ref)
  - [`read_out_fallback`](@ref)
"""
function optimise(pw::PreviousWeights; kwargs...)
    pw = reset_time_dependent_estimator(pw)
    return read_out_fallback(pw, optimise_once(pw); kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of an optimiser that takes the online step, except its `cache`.

The `cache` holds the state of an incremental fit, not the configuration that a reader looks up, and it would print under every optimiser that holds it. `set_show_nothing_fields!(:Name, true)` renders it for the type `Name`.

# Arguments

  - `opt`: The optimiser.

# Returns

  - `fields::Tuple`: Every field name except `cache`.

# Related

  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator,
                                InverseVolatility, EqualWeighted, RandomWeighted,
                                BestConstantRebalancedPortfolio, NestedClustered,
                                AbstractBaseStackingOptimisationEstimator,
                                AbstractBaseSubsetResamplingOptimisationEstimator})
    return filter(!=(:cache), fieldnames(typeof(opt)))
end
"""
    step_fallback(fb::AbstractPortfolioOptimiser, rd::ReturnsResult)
    step_fallback(fb, rd::ReturnsResult)

Folds the rows of an online step into the fallback of a head that rebuilds no returns data.

Two heads read out with no returns data to hand on: an [`OnlinePortfolioSelection`](@ref) head reads out a Recursion Result, and a [`PreviousWeights`](@ref) reads only its `w`. So their fallback gets no rows when `optimise(opt)` runs with no data. A fallback that steps with the head holds its own state, and `optimise(fb)` with no data reads that state out as the online step of any optimiser does. So every fallback that the batch verb admits also answers online, and so does the fallback of a `PreviousWeights` that is itself a fallback. A fallback estimator steps through [`partial_fit!`](@ref). Any other value passes unchanged: `nothing`, and a precomputed result, which answers itself.

In the fold loop, the entry of a schedule in the fallback of a `PreviousWeights` is in place before this step, see [`resolve_step_schedules`](@ref). A fallback of an `OnlinePortfolioSelection` head that holds a Step Schedule does not step. A swap of its entry must not start the recursion of the head again. The head keeps its rows instead, and [`fallback_result`](@ref) fits the entry of the fold on them.

# Arguments

  - `fb`: The fallback of the head.
  - `rd`: The returns data of the step.

# Validation

  - Everything [`partial_fit!`](@ref) refuses on `fb`.

# Returns

  - `fb`: The fallback, stepped when it is an estimator.

# Related

  - [`partial_fit!`](@ref)
  - [`read_out_fallback`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`PreviousWeights`](@ref)
"""
function step_fallback(fb::AbstractPortfolioOptimiser, rd::ReturnsResult)
    return partial_fit!(fb, rd)
end
function step_fallback(fb, ::ReturnsResult)
    return fb
end
"""
    fallback_result(fb, ::Nothing; kwargs...)
    fallback_result(fb, rd::ReturnsResult; kwargs...)
    fallback_result(fb, rows::ReturnsBufferState; kwargs...)

Returns the Result of the fallback `fb` of a head that reads out with no data.

A fallback that stepped with the head holds its own state, and the head keeps no rows for it. The first method reads that state out.

A head that holds a prior folds nothing into its fallback. Such a head can own the rows of a [`Pipeline`](@ref). The second method then fits the fallback on the rows `rd` that the Pipeline gives, see [`read_out_owner`](@ref).

A fallback that holds a Step Schedule does not step, see [`holds_step_schedule`](@ref), and the head keeps every row for it in `rows`. The fold loop puts the entry of the fold in `fb`, and the third method fits it on these rows, as the batch walk-forward does. It runs only at a fold whose head fails, so an entry that no fold needs costs no fit.

# Algorithm

 1. With no kept rows, return `optimise(fb; kwargs...)`.
 2. With the returns data `rd`, return the batch answer of `fb` on it, from [`batch_optimise`](@ref). Steps 3 to 5 are for kept rows.
 3. Refuse an entry that is not the configuration alone with [`assert_online_entry`](@ref). The entry of a function schedule meets its first check here. Then rebuild the returns data of the rows with [`returns_result`](@ref), giving `rd`.
 4. When no [`Online`](@ref) is in `fb`, return the batch answer of `fb` on `rd`, from [`batch_optimise`](@ref). A precomputed result answers itself.
 5. Otherwise resolve the wrappers with [`update_online_estimator`](@ref), fold `rd` with [`partial_fit!`](@ref), and read the state out. The batch verb refuses a wrapper, and each entry declares its own window.

# Arguments

  - `fb`: The fallback of the head, with the entry of the fold in place.
  - `rd`: The returns data that the fallback reads.
  - `rows`: The rows that the head keeps for the fallback.
  - `kwargs`: The keyword arguments of `optimise`, passed on unchanged.

# Validation

  - Everything that `optimise` refuses on `fb`.
  - With kept rows, everything that [`assert_online_entry`](@ref) refuses on `fb`.

# Returns

  - `res::AbstractOptimisationResult`: The Result of the fallback.

# Related

  - [`read_out_fallback`](@ref)
  - [`step_fallback`](@ref)
  - [`holds_step_schedule`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
"""
function fallback_result(fb, ::Nothing; kwargs...)
    return optimise(fb; kwargs...)
end
function fallback_result(fb, rd::ReturnsResult; kwargs...)
    return batch_optimise(fb, rd; kwargs...)
end
function fallback_result(fb, rows::ReturnsBufferState; kwargs...)
    assert_online_entry(fb)
    rd = returns_result(rows, rows.X)
    if isnothing(online_wrapper_path(fb))
        return batch_optimise(fb, rd; kwargs...)
    end
    return optimise(partial_fit!(update_online_estimator(fb), rd); kwargs...)
end
"""
    read_out_fallback(opt::AbstractPortfolioOptimiser, res::AbstractOptimisationResult, rows::Option{<:Union{ReturnsBufferState, ReturnsResult}} = nothing; kwargs...)

Walks the fallback chain of a head that reads out with no data, after its own result `res`. The callers are the methods of `optimise(opt)` with no data for [`OnlinePortfolioSelection`](@ref) and [`PreviousWeights`](@ref). [`read_out_owner`](@ref) calls it too, for a head that owns the rows of a [`Pipeline`](@ref).

The batch verb hands the returns data of the head to each fallback. A head that reads out with no data has none to hand on. Each fallback then answers from the rows that [`step_fallback`](@ref) folded into it, or from the rows that the head or the Pipeline keeps for it. The chain of the answer then starts with the failed pair of the head, and the chain that the fallback walked follows it, as in the batch verb.

# Algorithm

 1. Return `res` when [`any_solved`](@ref) holds of its return code, or when `opt.fb` is `nothing`.
 2. Otherwise warn, and read the fallback out with [`fallback_result`](@ref), giving `fbres`.
 3. Return `fbres` through [`factory`](@ref) with the chain of the failed pair of `opt` and `res`, followed by the chain of `fbres` when the fallback is an estimator that walked one. A precomputed result answers itself, and its own `fb` is not a chain that this function walked.

# Arguments

  - `opt`: The head, with its [`TimeDependent`](@ref) schedules reset.
  - `res`: The result of the head with no data.
  - `rows`: The rows that the head keeps for a fallback that did not step, or the returns data that a Pipeline gives to the fallback. It is `nothing` when there are none.
  - `kwargs`: The keyword arguments of `optimise` with no data on the fallback, passed on unchanged.

# Returns

  - `res::AbstractOptimisationResult`: `res`, or the Result of the fallback chain when `res` failed.

# Related

  - [`fallback_result`](@ref)
  - [`step_fallback`](@ref)
  - [`optimise`](@ref)
  - [`FbChain`](@ref)
"""
function read_out_fallback(opt::AbstractPortfolioOptimiser, res::AbstractOptimisationResult,
                           rows::Option{<:Union{ReturnsBufferState, ReturnsResult}} = nothing;
                           kwargs...)
    if any_solved(res.retcode) || isnothing(opt.fb)
        return res
    end
    fb = Tuple{AbstractPortfolioOptimiser, AbstractOptimisationResult}[(opt, res)]
    @warn("Using fallback method. Please ignore previous optimisation failure warnings.",
          maxlog = log_limit(:warn), _id = @log_id(typeof(opt)))
    fbres = fallback_result(opt.fb, rows; kwargs...)
    if isa(opt.fb, AbstractPortfolioOptimiser) && isa(fbres.fb, FbChain)
        append!(fb, fbres.fb)
    end
    return factory(fbres, fb)
end
