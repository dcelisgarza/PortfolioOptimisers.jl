"""
    step_active_mask(est, rd::ReturnsResult, args...) -> Option{<:AbstractMatrix{<:Bool}}

Reads the active mask of the Asset Panel that a step carries to a fold that is not a prior, and refuses what that fold cannot carry.

The step of a covariance estimator in [`covariance_forecast_evaluation`](@ref) and the step of an online portfolio selection read the mask through this function. Each caller decides on the implied volatilities itself: the head of an online portfolio selection records them with its rows, and the covariance step gives them to a buffer and nothing to an exact fold. A prior does not: it folds through [`partial_fit!`](@ref) over the `ReturnsResult`, whose route decides what the step honours. A [`ReturnsResult`](@ref) with no panel, or with a static one, gives no mask, because the fold context pins a static panel. A time-varying panel that holds masks alone, which is the shape the ingestion layer writes, gives its active mask, and the fold records the mask beside the rows. This function refuses a time-varying panel that holds Panel Fields, because these folds read none and hold numbers alone.

The caller gets the active mask alone. The function accepts an estimation mask that differs from it only when no member of `est` reads the estimation mask, as [`step_reads_estimation_mask`](@ref) answers. Without the refusal, a member that reads it fits the wrong universe, and nothing reports it. The fallback of an online portfolio selection is not such a member, because it gets both masks apart from the rows of the rules, see [`step_reads_estimation_mask`](@ref). The step of a covariance estimator takes the estimation mask itself, through [`step_panel_kwargs`](@ref).

# Algorithm

 1. Refuse `rd` without returns with [`assert_prior_fold_returns`](@ref).
 2. Return `nothing` when `rd` holds no panel, or when its panel is static.
 3. Refuse a time-varying panel that holds a Panel Field.
 4. Refuse a time-varying panel whose estimation mask differs from its active mask, when `est` reads the estimation mask.
 5. Return the active mask `pnl.amsk`.

# Arguments

  - `est`: The estimator that takes the step, or `nothing` when the caller passes the estimation mask itself.
  - `rd`: The returns data to fold.
  - `args...`: The other arguments of [`step_reads_estimation_mask`](@ref), such as the Allocation Set of the fold.

# Validation

  - The rules of [`assert_prior_fold_returns`](@ref).
  - A time-varying `rd.pnl` holds no Panel Field. An `ArgumentError` is thrown otherwise.
  - When `est` reads the estimation mask, a time-varying `rd.pnl` has an estimation mask equal to its active mask. An `ArgumentError` is thrown otherwise.

# Returns

  - `amsk::Option{<:AbstractMatrix{<:Bool}}`: The active mask of the observations, or `nothing`.

# Related

  - [`partial_fit!`](@ref)
  - [`step_reads_estimation_mask`](@ref)
  - [`ReturnsBufferState`](@ref)
  - [`AssetPanel`](@ref)
"""
function step_active_mask(est, rd::ReturnsResult, args...)
    assert_prior_fold_returns(rd)
    pnl = rd.pnl
    if isnothing(pnl) || panel_is_static(pnl)
        return nothing
    end
    @argcheck(isnothing(pnl.pf),
              ArgumentError("the online step carries a time-varying Asset Panel through its masks alone, and this one holds $(length(pnl.pf)) Panel Field(s): this fold reads no Panel Field and records none, so the step has nowhere to keep them and a call with no returns could not rebuild the panel. Drop the fields from the panel handed to the step, or fit in batch."))
    @argcheck(pnl.emsk == pnl.amsk || !step_reads_estimation_mask(est, args...),
              ArgumentError("a member of `$(nameof(typeof(est)))` reads the estimation mask, or a schedule that is a function can give a member that reads it, and this online step records the active mask alone, so the member would fit an estimation universe that is not the one of the panel. This panel's `emsk` differs from its `amsk` at $(count(pnl.emsk .!= pnl.amsk)) cell(s). Pass the active mask as both, or fit in batch."))
    return pnl.amsk
end
"""
    step_reads_estimation_mask(est) -> Bool
    step_reads_estimation_mask(opt::OnlinePortfolioSelection, set = opt.set) -> Bool

Answer whether the fold that takes the active mask from [`step_active_mask`](@ref) feeds a member that reads the estimation mask.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any estimator: the answer of [`reads_estimation_mask`](@ref) for its tree.
 2. An [`OnlinePortfolioSelection`](@ref): the answer for `set` and for every other field but its fallback and its fees. The fallback never reads the rows of the rules. [`step_fallback`](@ref) folds the returns data with both masks into it. For a fallback that holds a Step Schedule, the head keeps rows with the mask that an entry reads, and [`fallback_result`](@ref) fits the entry on them. A fee holds numbers and fits nothing. The fold loop gives the set of the fold, so a schedule of sets answers for the set that the step uses.

# Arguments

  - `est`, `opt`: The estimator that takes the step.
  - `set`: The Allocation Set of the step.

# Returns

  - `reads::Bool`: `true` when a member that the fold feeds reads the estimation mask.

# Related

  - [`step_active_mask`](@ref)
  - [`reads_estimation_mask`](@ref)
  - [`step_fallback`](@ref)
  - [`fallback_result`](@ref)
"""
function step_reads_estimation_mask(est)::Bool
    return reads_estimation_mask(est)
end
"""
    prior_step_returns(rd::ReturnsResult, x_src::Nothing)
    prior_step_returns(rd::ReturnsResult, x_src::DataSource)
    prior_step_returns(rd::ReturnsResult, x_src::AbstractReturnsSource)

Returns the observations that the prior of an optimiser folds in its online step.

The step of a prior reads a [`ReturnsResult`](@ref), and the batch fit of the prior reads the matrix that its source picks. Under [`ExcessSource`](@ref) that is the returns in excess of the benchmark. So the function gives the prior a `ReturnsResult` that holds `X - B` in its `X` and every other field of `rd` unchanged. The prior is the one reader of this `ReturnsResult` in an optimiser. The Fold Context records `rd` itself, with its raw `X`, so `optimise(opt)` with no returns rebuilds the raw returns data.

[`covariance_forecast_evaluation`](@ref) reads this `ReturnsResult` too. Every reader of an evaluation reads one frame, the fit, the online step and the test rows, so the whole fold loop of the evaluation runs on it.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing` or [`DataSource`](@ref): return `rd`.
 2. Any other source: read its matrix with [`benchmark_relative_returns`](@ref), giving `X`, and return a `ReturnsResult` with `X` in place of `rd.X`.

# Arguments

  - $(arg_dict[:rd])
  - $(arg_dict[:x_src_read])

# Validation

  - The rules of [`benchmark_relative_returns`](@ref).

# Returns

  - `rd::ReturnsResult`: The observations that the prior folds.

# Related

  - [`fold_prior`](@ref)
  - [`fold_returns`](@ref)
  - [`benchmark_relative_returns`](@ref)
  - [`covariance_forecast_evaluation`](@ref)
"""
function prior_step_returns(rd::ReturnsResult, ::Nothing)
    return rd
end
function prior_step_returns(rd::ReturnsResult, ::DataSource)
    return rd
end
function prior_step_returns(rd::ReturnsResult, x_src::AbstractReturnsSource)
    return rebuild_struct(rd, (; X = benchmark_relative_returns(rd, x_src)))
end
"""
    fold_prior(pe::AbstractPriorEstimator, rd::ReturnsResult,
               gsrc::Option{<:AbstractReturnsSource} = returns_source(pe))
    fold_prior(pe::AbstractPriorResult, rd::ReturnsResult,
               gsrc::Option{<:AbstractReturnsSource} = nothing)
    fold_prior(pe::TimeDependent, rd::ReturnsResult,
               gsrc::Option{<:AbstractReturnsSource} = nothing)

Forwards the observations of `rd` to the prior, in the arity of the prior's own step.

This is the one forward that the step of an optimiser makes. An optimiser forwards each observation to its prior and to nothing else. `optimise(opt)` with no returns fits every other member in batch, from the fold context it rebuilds. The step folds `rd` through [`fold_prior_step`](@ref), the verb of [`partial_fit!`](@ref) over the `ReturnsResult`, which reads it as [`prior`](@ref) reads it in batch. The route of the prior decides what the step records. A refit records both masks, and the Panel Fields of a prior that reads them. The carry of [`EmpiricalPrior`](@ref) records the estimation mask as its field `mask_record` states, and each route refuses a Panel Field that its prior does not read. The tree of the prior decides what to do with `F`, as its batch function does.

A prior that is already an [`AbstractPriorResult`](@ref) has no state to fold into. It is batch configuration, and an optimiser that holds one runs `optimise(opt, rd)`. This function also refuses a [`TimeDependent`](@ref) schedule on the prior. The fold loop puts the entry of the fold in place before it steps, see [`swap_step_schedules`](@ref). A step taken by hand has no fold to read an entry from.

The prior folds the returns that its batch fit reads, in the frame that its own `x_src` states. Under [`ExcessSource`](@ref) these are the returns in excess of the benchmark, as [`prior`](@ref) reads them, so [`prior_step_returns`](@ref) gives the prior the observations of `rd` with `X - B` in place of `X`.

A batch fit drops an observation with a gap in a Shared Series that it reads, see [`shared_series_view`](@ref). The step cannot drop the row, because the buffer of the prior and the Fold Context hold one row each for every observation, and `optimise(opt)` with no returns rebuilds the returns data from both. So the step marks the observation, and the prior keeps the mark in its buffer: every fit through the buffer drops the observation, and a carry fold leaves it out of its running moments. The prior cannot find a gap of the benchmark, because in the Excess Frame it reads `X - B` and not `B`, so this function finds the marks and hands them to the prior. A gap of a vector benchmark follows the group of the head, `gsrc`, and not the prior alone: a head drops it when any reader of its group states `ExcessSource()`, so a raw prior beside an excess reader marks it too. `optimise(opt)` with no returns cuts the rebuilt returns data by the same rule, see [`batch_from_state`](@ref).

# Algorithm

 1. Mark the observations with a Shared Series gap with [`shared_series_gaps`](@ref): a gap of a vector benchmark under the source of the group `gsrc`, and a gap of the factor returns when [`reads_factor_returns`](@ref) answers `true` for `pe`. Mark a gap of a matrix benchmark in the estimation mask under the source of `pe` with [`benchmark_estimation_mask`](@ref), as the batch fit of the prior marks it.
 2. Take the observations that the prior folds with [`prior_step_returns`](@ref) under the source of `pe`, giving `rdp`.
 3. Fold `rdp` and the marks into `pe` with [`fold_prior_step`](@ref), which refuses by route what the prior cannot honour.

# Arguments

  - `pe`: The prior that the optimiser holds.
  - `rd`: The returns data to fold, `observations × assets`.
  - `gsrc`: The source of the group of the head, see [`group_source`](@ref). It decides the marks of a gap of a vector benchmark. The default is the source of `pe`, for a prior that no head holds. The prior step of a [`Pipeline`](@ref) passes the source of the group of the optimiser that receives it, see [`fold_pipeline_owner`](@ref).

# Validation

  - `pe` is an [`AbstractPriorEstimator`](@ref). An `ArgumentError` is thrown for a prior result or a schedule.
  - The rules of [`benchmark_relative_returns`](@ref).
  - Everything [`partial_fit!`](@ref) of the prior over `rd` refuses.

# Returns

  - `pe`: The prior, with the observations folded into its state.

# Related

  - [`partial_fit!`](@ref)
  - [`fold_prior_step`](@ref)
  - [`shared_series_gaps`](@ref)
  - [`reads_panel_fields`](@ref)
  - [`needs_factor_returns`](@ref)
  - [`prior`](@ref)
  - [`swap_step_schedules`](@ref): resolves a schedule of priors before the step of the fold loop.
"""
function fold_prior(pe::AbstractPriorEstimator, rd::ReturnsResult,
                    gsrc::Option{<:AbstractReturnsSource} = returns_source(pe))
    x_src = returns_source(pe)
    gaps = shared_series_gaps(rd, gsrc, reads_factor_returns(pe))
    return fold_prior_step(pe,
                           prior_step_returns(benchmark_estimation_mask(rd, x_src), x_src),
                           gaps)
end
function fold_prior(pe::AbstractPriorResult, ::ReturnsResult,
                    ::Option{<:AbstractReturnsSource} = nothing)
    return throw(ArgumentError("`pe` holds a fitted `$(typeof(pe))`, which has no state to fold an observation into: a prior result is batch configuration. Hand the optimiser the prior estimator to take the online step, or run `optimise(opt, rd)`."))
end
function fold_prior(pe::TimeDependent, ::ReturnsResult,
                    ::Option{<:AbstractReturnsSource} = nothing)
    return throw(ArgumentError("`pe` holds a `TimeDependent` schedule of priors, and a step taken by hand has no fold to read its entry from. The fold loop of an Online Scheme resolves the schedule at each fold and fits a new entry again from the rows of the fold: run `cross_val_predict(opt, rd, OnlineIndexWalkForward(…))`. To step by hand, hold one prior in `pe`."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds the observations of `rd` into the fold context of an optimiser, and seeds the context on the first step.

# Algorithm

 1. Take `cache` as the context `state`. When `cache` is `nothing`, seed an empty [`ReturnsBufferState`](@ref) with the cap `max_history` instead.
 2. Fold `rd` into `state` with [`partial_fit!`](@ref), under `own_returns`, `own_factors`, `own_exogenous` and `emsk`.

# Arguments

  - `cache`: The context that the optimiser holds, or `nothing` before the first step.
  - `rd`: The returns data to fold.
  - `max_history`: The cap of a new context. It is the cap of the buffer that holds the returns, so the context and that buffer drop the same rows.
  - `own_returns`: Whether the context keeps the returns itself. It is `true` for a head that holds no prior.
  - `own_factors`: Whether the context keeps the factor column itself. It is `true` for a head that holds no prior, and for an optimiser whose prior never reads factor returns.
  - `own_exogenous`: Whether the context keeps the Exogenous Series itself. It is `true` for a head that holds no prior, and for an optimiser whose prior never reads the series.
  - `emsk`: Whether a context that keeps the returns records the estimation mask beside them. It is `true` when an optimiser that the head holds reads the mask, see [`members_read_estimation_mask`](@ref).

# Validation

  - Everything the step of [`ReturnsBufferState`](@ref) refuses.

# Returns

  - `state::ReturnsBufferState`: The context after the observations.

# Related

  - [`ReturnsBufferState`](@ref)
  - [`partial_fit!`](@ref)
"""
function fold_context(cache::Option{<:ReturnsBufferState}, rd::ReturnsResult,
                      max_history::Option{<:Integer}, own_returns::Bool, own_factors::Bool,
                      own_exogenous::Bool, emsk::Bool)
    state = isnothing(cache) ? ReturnsBufferState(; max_history = max_history) : cache
    return partial_fit!(state, rd; own_returns = own_returns, own_factors = own_factors,
                        own_exogenous = own_exogenous, emsk = emsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Takes the step of an optimiser that holds a prior and a fold context. It forwards the observations to the prior, then records `rd` in the context.

The prior folds first, because the context takes its cap from the buffer of the prior. The `max_history` of an [`Online`](@ref) wrapper caps the rows of the prior, and the context must drop the same rows at the same step, so the [`ReturnsResult`](@ref) that `optimise(opt)` with no returns rebuilds matches the rows of the prior.

The prior folds the returns in the frame that its own `x_src` states. Under [`ExcessSource`](@ref) the buffer of the prior holds the returns in excess of the benchmark, and the context keeps the raw returns beside them. Under `nothing` or [`DataSource`](@ref) the buffer holds the raw returns, and the context keeps no copy. So the `ReturnsResult` that `optimise(opt)` with no returns rebuilds holds the raw `X` and `B`, as the batch path reads them, and `optimise(opt)` with no returns equals `optimise(opt, rd[1:t])` in every frame. The marks of a gap of a vector benchmark follow the group of the head, `gsrc`.

One place holds `F`. The context keeps the factor column only when the tree of the prior never reads it, that is, when [`needs_factor_returns`](@ref) answers `false`. Otherwise the buffer of the prior records it, and `optimise(opt)` with no returns reads it back through [`prior_returns_buffer`](@ref), as it reads the returns. One place holds the Exogenous Series on the same terms. The context keeps it only when [`reads_exogenous_series`](@ref) answers `false`, and the buffer of the prior records it otherwise.

The buffer that holds the raw returns also holds the masks of a time-varying Asset Panel. A plain [`EmpiricalPrior`](@ref) records the active mask alone, and the rebuilt panel then has a copy of it as its estimation mask. An optimiser that the head holds, such as a fallback, can read the estimation mask, see [`members_read_estimation_mask`](@ref).

The step then records the mask of the panel. The buffer of the prior records it through [`pin_mask_record`](@ref), or the context records it when it keeps the raw returns. The member then fits the panel that the batch call gives it. A head with no such member stores one mask.

# Algorithm

 1. When `emsk` is `true` and the buffer of the prior holds the raw returns, make the prior record the estimation mask with [`pin_mask_record`](@ref). Fold `rd` into it with [`fold_prior`](@ref) under the source of the group `gsrc`, giving the folded prior `pe`.
 2. Read the buffer `rows` of `pe` with [`prior_returns_buffer`](@ref).
 3. Set `own_factors` to `true` when `needs_factor_returns(pe) === false`, and `own_exogenous` to `true` when `reads_exogenous_series(pe)` is `false`.
 4. Fold `rd` into `opt.cache` with [`fold_context`](@ref), under the cap `rows.max_history`, giving `cache`. The context keeps the raw returns when the prior states a source other than `nothing` and [`DataSource`](@ref). The buffer of the prior then holds another matrix. The context then records the estimation mask too when `emsk` is `true`. Otherwise it keeps no returns.
 5. Rebuild `opt` with `pe` and `cache`.

# Arguments

  - `opt`: An estimator that holds `pe` and `cache`.
  - `rd`: The returns data to fold, `observations × assets`.
  - `gsrc`: The source of the group of the head that holds `opt`, see [`group_source`](@ref). The default is the group of `opt` itself.
  - `emsk`: Whether a member optimiser of the head reads the estimation mask, see [`members_read_estimation_mask`](@ref). The default is the answer of `opt` itself.

# Validation

  - Everything [`fold_prior`](@ref) and [`fold_context`](@ref) refuse.

# Returns

  - `opt`: The optimiser, with its prior folded and its context recorded.

# Related

  - [`fold_prior`](@ref)
  - [`fold_context`](@ref)
  - [`prior_returns_buffer`](@ref)
  - [`needs_factor_returns`](@ref)
  - [`reads_exogenous_series`](@ref)
  - [`members_read_estimation_mask`](@ref)
"""
function fold_returns(opt, rd::ReturnsResult,
                      gsrc::Option{<:AbstractReturnsSource} = group_source(opt),
                      emsk::Bool = members_read_estimation_mask(opt))
    # A buffer of another matrix, such as `X - B` in the Excess Frame, makes the context keep
    # the raw rows, and `optimise(opt)` with no returns rebuilds the returns data the caller gave.
    own_returns = !folds_raw_returns(returns_source(opt.pe))
    # The mask of the Excess Frame marks the gaps of the benchmark, so the raw mask goes beside
    # the raw rows.
    pe = fold_prior(emsk && !own_returns ? pin_mask_record(opt.pe) : opt.pe, rd, gsrc)
    rows = prior_returns_buffer(pe)
    own_factors = needs_factor_returns(pe) === false
    cache = fold_context(opt.cache, rd, rows.max_history, own_returns, own_factors,
                         !reads_exogenous_series(pe), emsk)
    return rebuild_struct(opt, (; pe = pe, cache = cache))
end
"""
    members_read_estimation_mask(opt) -> Bool
    members_read_estimation_mask(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator}) -> false
    members_read_estimation_mask(opt::Union{NestedClustered, AbstractBaseStackingOptimisationEstimator}) -> Bool
    members_read_estimation_mask(opt::AbstractBaseSubsetResamplingOptimisationEstimator) -> Bool

Answer whether an optimiser that another optimiser holds reads the estimation mask of the Asset Panel.

`optimise(opt)` with no returns gives the rebuilt returns data to each optimiser that `opt` holds. Such a member fits a prior of its own over the panel. The online step of `opt` thus records the estimation mask when a member reads it, see [`fold_returns`](@ref). No other field of `opt` reads it. A clustering estimator and an uncertainty set get the returns with no panel, in batch and online.

The step does not change these members, so the answer is the same at each step. Each member answers through its whole tree, with [`reads_estimation_mask`](@ref). A [`TimeDependent`](@ref) schedule of a member answers for each of its entries. A schedule that is a function answers `true`, because the function can give a member that reads the mask. A clustering over a [`RegimeAdjustedExpWeightedCovariance`](@ref) inside a member also gives `true`. The step then records a mask that nothing reads, and no result changes.

# Algorithm

The method that Julia selects is the algorithm.

 1. A head, or a [`Blend`](@ref) whose members step themselves: the answer for its fallback `fb`.
 2. The bundle of a JuMP head or of a hierarchical head: `false`. It holds no optimiser, and its head passes its own answer to the step.
 3. A [`NestedClustered`](@ref) or a [`Stacking`](@ref): `true` when `fb`, an inner optimiser `opti` or the outer optimiser `opto` reads the mask.
 4. A [`SubsetResampling`](@ref): `true` when `fb` or the inner optimiser `opt` reads the mask.

# Arguments

  - `opt`: The optimiser that takes the step.

# Returns

  - `reads::Bool`: `true` when a member optimiser reads the estimation mask.

# Related

  - [`fold_returns`](@ref)
  - [`reads_estimation_mask`](@ref)
  - [`pin_mask_record`](@ref)
"""
function members_read_estimation_mask(opt)::Bool
    return reads_estimation_mask(opt.fb)
end
function members_read_estimation_mask(::Union{JuMPOptimiser,
                                              AbstractBaseClusteringOptimisationEstimator})::Bool
    return false
end
function members_read_estimation_mask(opt::Union{NestedClustered,
                                                 AbstractBaseStackingOptimisationEstimator})::Bool
    return reads_estimation_mask(opt.fb) ||
           reads_estimation_mask(opt.opti) ||
           reads_estimation_mask(opt.opto)
end
function members_read_estimation_mask(opt::AbstractBaseSubsetResamplingOptimisationEstimator)::Bool
    return reads_estimation_mask(opt.fb) || reads_estimation_mask(opt.opt)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses, at the online step of an optimiser, a [`ReturnsTracking`](@ref) anywhere in its tree, with an error that names the field.

A returns series is fixed at construction, and each step changes the rows that a tracking error reads. An expanding step adds rows, so the series has the length of the rows at no more than one step, and [`tracking_benchmark`](@ref) refuses every other step. A capped step under `max_history` drops the oldest rows, so the series and the window keep the same length and cover different rows. No length check sees that misalignment, so the step refuses the series before it folds a row. The walk is [`returns_tracking_path`](@ref).

# Arguments

  - `opt`: The optimiser that takes the step.

# Validation

  - No field in the tree of `opt` holds a [`ReturnsTracking`](@ref). An `ArgumentError` that names the field is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`partial_fit!`](@ref)
  - [`returns_tracking_path`](@ref)
  - [`WeightsTracking`](@ref)
  - [`DataBenchmarkTracking`](@ref): The form that follows the rows, because each step binds it to the benchmark of the buffer.
"""
function assert_step_tracks_no_series(opt)
    path = returns_tracking_path(opt)
    @argcheck(isnothing(path),
              ArgumentError("`$(typeof(opt).name.name)` takes an online step holding a `ReturnsTracking` at `$(path)`, and a fixed series cannot follow the rows: each step adds rows, and a window under `max_history` drops the oldest, so the series covers the rows of no more than one step, and a rolling window misaligns it with no error. Track the benchmark that the returns data carries with `DataBenchmarkTracking`, which binds to the `B` of the rows at each step, or a benchmark portfolio with `WeightsTracking`, which reads the rows themselves."))
    return nothing
end
"""
    partial_fit!(opt::Union{AbstractJuMPOptimisationEstimator, HierarchicalRiskParity, HierarchicalEqualRiskContribution, SchurComplementHierarchicalRiskParity}, rd::ReturnsResult)
    partial_fit!(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator, InverseVolatility, NestedClustered, AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator}, rd::ReturnsResult)
    partial_fit!(opt::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio}, rd::ReturnsResult)
    partial_fit!(opt::PreviousWeights, rd::ReturnsResult)
    partial_fit!(opt::AbstractFiniteAllocationOptimisationEstimator, rd::ReturnsResult)
    partial_fit!(td::TD_OptE_Opt, rd::ReturnsResult)

Folds observations into an optimiser, and solves nothing.

The online step of an optimiser has two functions. `partial_fit!(opt, rd)` folds the observations and returns the estimator, and `optimise(opt)` with no returns reads the state out and solves once. The step forwards the observations to the prior alone, through [`fold_prior`](@ref), and records the rest of `rd` in a [`ReturnsBufferState`](@ref), so `optimise(opt)` with no returns can rebuild the [`ReturnsResult`](@ref) that the batch path reads. The step does not change the members above the prior: the clustering estimator, the constraint estimators, the uncertainty sets, and the inner optimisers of a meta-optimiser. `optimise(opt)` with no returns fits each of them as a batch run does.

The step takes a `ReturnsResult`, as `optimise(opt, rd)` does. `rd` holds one observation or a block of them, and the step unpacks it into the arity of the prior's step. A JuMP head forwards to the [`JuMPOptimiser`](@ref) it holds, and a hierarchical head to its [`HierarchicalOptimiser`](@ref). The optimiser that holds the prior and the context takes the step. The three meta-optimisers and [`InverseVolatility`](@ref) hold their prior directly, so each takes its own step. [`EqualWeighted`](@ref), [`RandomWeighted`](@ref) and [`BestConstantRebalancedPortfolio`](@ref) hold no prior but read the observations, so their context keeps the rows itself. [`PreviousWeights`](@ref) reads no observation and carries no context, but its fallback can read them. So its step folds `rd` into its fallback through [`step_fallback`](@ref), and `optimise(opt)` with no returns reads that fallback out when `w` is `nothing`.

After `t` observations, `optimise(opt)` equals `optimise(opt, rd[1:t])`. The `ReturnsResult` that `optimise(opt)` with no returns rebuilds equals `rd[1:t]` field by field, in every frame that the readers of the optimiser state. The weights of a family that solves no programme agree to rounding, and the weights of a JuMP family agree to the tolerance of its solver.

# Algorithm

 1. An optimiser that holds a prior refuses a [`ReturnsTracking`](@ref) anywhere in its tree, through [`assert_step_tracks_no_series`](@ref).
 2. A JuMP head or a hierarchical head steps the bundle it holds in `opt` through [`fold_returns`](@ref), under the source of its own group, see [`group_source`](@ref). It rebuilds itself around the result.
 3. An optimiser that holds a prior steps through [`fold_returns`](@ref).
 4. A head that holds no prior checks that `rd.X` is present. It then folds `rd` into its own context with [`fold_context`](@ref), and the context keeps the returns and the factor column. The context also keeps the estimation mask when the fallback reads it. The head steps the prior of its weight finaliser with [`step_head_finaliser`](@ref).
 5. [`PreviousWeights`](@ref) steps its fallback through [`step_fallback`](@ref), and rebuilds itself around the result. It keeps `w`.

# Arguments

  - `opt`: The optimiser to fold into.
  - `rd`: The returns data to fold, `observations × assets`. One row is one step of a walk-forward, and a block is a warm-up.

# Validation

  - `opt` is not a finite allocation. An `ArgumentError` is thrown otherwise, because a finite allocation converts a weight vector and prices into share counts and reads no returns window.
  - `opt` is not a [`TimeDependent`](@ref) schedule of optimisers. An `ArgumentError` is thrown otherwise, because a step taken by hand has no fold to read an entry from.
  - No field in the tree of an optimiser that holds a prior holds a [`ReturnsTracking`](@ref). An `ArgumentError` that names the field is thrown otherwise.
  - `rd.X` is not `nothing`. An `IsNothingError` is thrown otherwise.
  - Everything [`fold_prior`](@ref) and the step of [`ReturnsBufferState`](@ref) refuse.

# Returns

  - `opt`: The optimiser, with its prior folded and its context recorded.

# Related

  - [`optimise`](@ref)
  - [`fold_prior`](@ref)
  - [`ReturnsBufferState`](@ref)
  - [`returns_result`](@ref)
  - [`update_online_estimator`](@ref)
"""
function partial_fit!(opt::Union{AbstractJuMPOptimisationEstimator, HierarchicalRiskParity,
                                 HierarchicalEqualRiskContribution,
                                 SchurComplementHierarchicalRiskParity}, rd::ReturnsResult)
    # The configuration does not see the risk measures of the head, so the head passes the
    # source of its whole group, which decides the marks of a gap of a vector benchmark.
    return fold_optimiser(opt, rd, group_source(opt))
end
function partial_fit!(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator,
                                 InverseVolatility, NestedClustered,
                                 AbstractBaseStackingOptimisationEstimator,
                                 AbstractBaseSubsetResamplingOptimisationEstimator},
                      rd::ReturnsResult)
    return fold_optimiser(opt, rd, group_source(opt))
end
"""
    fold_optimiser(opt::Union{AbstractJuMPOptimisationEstimator, HierarchicalRiskParity,
                              HierarchicalEqualRiskContribution,
                              SchurComplementHierarchicalRiskParity},
                   rd::ReturnsResult, gsrc::Option{<:AbstractReturnsSource},
                   emsk::Bool = false)
    fold_optimiser(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator,
                              InverseVolatility, NestedClustered, AbstractBaseStackingOptimisationEstimator,
                              AbstractBaseSubsetResamplingOptimisationEstimator},
                   rd::ReturnsResult, gsrc::Option{<:AbstractReturnsSource},
                   emsk::Bool = false)
    fold_optimiser(opt::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio, Blend},
                   rd::ReturnsResult, gsrc::Option{<:AbstractReturnsSource}, emsk::Bool = false)
    fold_optimiser(opt::AbstractPortfolioOptimiser, rd::ReturnsResult,
                   gsrc::Option{<:AbstractReturnsSource}, emsk::Bool = false)

Takes the online step of an optimiser, with the marks of a gap of a vector benchmark under the group source `gsrc`.

This is the step of [`partial_fit!`](@ref), which passes the source of the group of `opt` itself, see [`group_source`](@ref). A [`Pipeline`](@ref) whose optimiser owns the rows passes the source of the group of the Pipeline instead, because the steps whose values the optimiser receives join that group, see [`pipeline_gap_sources`](@ref). An optimiser that holds no prior marks no gap, so it ignores `gsrc`.

`optimise(opt)` with no returns gives the rebuilt returns data to the optimisers that `opt` holds. `fit(pipe)` with no data gives it to the other steps of the Pipeline. `emsk` states that one of those steps reads the estimation mask. The step records the mask when `emsk` is `true`, or when [`members_read_estimation_mask`](@ref) answers `true` for `opt`.

# Algorithm

The method that Julia selects is the algorithm.

 1. A JuMP head or a hierarchical head refuses a [`ReturnsTracking`](@ref) in its tree, through [`assert_step_tracks_no_series`](@ref). It folds the bundle it holds in `opt` under `gsrc` with the method of step 2. The bundle does not see the risk measures of the head, nor its fallback, so the head passes `gsrc`. It passes `true` for `emsk` when one of its own members reads the mask. It rebuilds itself around the result.
 2. A configuration or a meta-optimiser refuses a `ReturnsTracking` in the same way, and folds through `fold_returns` under `gsrc`. It then steps the prior of its weight finaliser under `gsrc`, with [`step_head_finaliser`](@ref).
 3. A head that holds no prior checks that `rd.X` is present, and folds `rd` into its own context with [`fold_context`](@ref). It then steps the prior of its weight finaliser. A [`Blend`](@ref) also steps its members.
 4. Any other optimiser takes its step through [`partial_fit!`](@ref), and ignores `emsk`.

# Arguments

  - `opt`: The optimiser to fold into.
  - `rd`: The returns data to fold, `observations × assets`.
  - `gsrc`: The source that decides the marks of a gap of a vector benchmark, see [`group_source`](@ref).
  - `emsk`: Whether a reader outside `opt` reads the estimation mask of the rebuilt returns data, see [`steps_read_estimation_mask`](@ref).

# Validation

  - Everything [`partial_fit!`](@ref) of `opt` refuses.

# Returns

  - `opt`: The optimiser, with its prior folded and its context recorded.

# Related

  - [`partial_fit!`](@ref)
  - [`fold_returns`](@ref)
  - [`fold_pipeline_owner`](@ref)
"""
function fold_optimiser(opt::Union{AbstractJuMPOptimisationEstimator,
                                   HierarchicalRiskParity,
                                   HierarchicalEqualRiskContribution,
                                   SchurComplementHierarchicalRiskParity},
                        rd::ReturnsResult, gsrc::Option{<:AbstractReturnsSource},
                        emsk::Bool = false)
    assert_step_tracks_no_series(opt)
    emsk = emsk || members_read_estimation_mask(opt)
    return rebuild_struct(opt, (; opt = fold_optimiser(opt.opt, rd, gsrc, emsk)))
end
function fold_optimiser(opt::Union{JuMPOptimiser,
                                   AbstractBaseClusteringOptimisationEstimator,
                                   InverseVolatility, NestedClustered,
                                   AbstractBaseStackingOptimisationEstimator,
                                   AbstractBaseSubsetResamplingOptimisationEstimator},
                        rd::ReturnsResult, gsrc::Option{<:AbstractReturnsSource},
                        emsk::Bool = false)
    assert_step_tracks_no_series(opt)
    emsk = emsk || members_read_estimation_mask(opt)
    return step_head_finaliser(fold_returns(opt, rd, gsrc, emsk), rd, gsrc)
end
function fold_optimiser(opt::Union{EqualWeighted, RandomWeighted,
                                   BestConstantRebalancedPortfolio}, rd::ReturnsResult,
                        ::Option{<:AbstractReturnsSource}, emsk::Bool = false)
    @argcheck(!isnothing(rd.X), IsNothingError("rd.X cannot be nothing"))
    max_history = isnothing(opt.cache) ? nothing : opt.cache.max_history
    emsk = emsk || members_read_estimation_mask(opt)
    opt = rebuild_struct(opt,
                         (;
                          cache = fold_context(opt.cache, rd, max_history, true, true, true,
                                               emsk)))
    return step_head_finaliser(opt, rd)
end
function fold_optimiser(opt::AbstractPortfolioOptimiser, rd::ReturnsResult,
                        ::Option{<:AbstractReturnsSource}, ::Bool = false)
    return partial_fit!(opt, rd)
end
"""
    optimiser_shared_series_rows(rd::ReturnsResult,
                                 opt::Union{AbstractPortfolioOptimiser, AbstractOptimisationResult})
    optimiser_shared_series_rows(rd::ReturnsResult,
                                 opt::Union{AbstractJuMPOptimisationEstimator,
                                            HierarchicalRiskParity,
                                            HierarchicalEqualRiskContribution,
                                            SchurComplementHierarchicalRiskParity})
    optimiser_shared_series_rows(rd::ReturnsResult,
                                 opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator,
                                            InverseVolatility, NestedClustered,
                                            AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator})

Return the observations of `rd` that one solve of `opt` keeps, or `nothing` when it keeps every observation, see [`shared_series_solve`](@ref).

The optimisers that hold a prior are the ones whose online step folds the prior, so the two unions are the unions of [`partial_fit!`](@ref). An optimiser drops a gap of a vector benchmark when any reader of its group states [`ExcessSource`](@ref), see [`group_source`](@ref), and a gap of the factor returns when [`reads_factor_returns`](@ref) answers `true` for its prior, see [`prior_shared_series_rows`](@ref). A raw reader of the group loses the rows too, so every reader of the head pairs the same observations. An outer estimator reads the group of the whole head and the prior of the configuration that it holds in `opt`. An optimiser that holds no prior and reads no benchmark, and a precomputed result, keep every observation.

# Algorithm

The method that Julia selects is the algorithm.

 1. An optimiser with no prior, or a result: return `nothing`.
 2. An outer estimator: return `prior_shared_series_rows(rd, group_source(opt), opt.opt.pe)`.
 3. A configuration or a meta-optimiser: return `prior_shared_series_rows(rd, group_source(opt), opt.pe)`.

# Related

  - [`optimiser_shared_series_view`](@ref)
  - [`shared_series_solve`](@ref)
  - [`prior_shared_series_rows`](@ref)
"""
function optimiser_shared_series_rows(::ReturnsResult,
                                      ::Union{AbstractPortfolioOptimiser,
                                              AbstractOptimisationResult})
    return nothing
end
function optimiser_shared_series_rows(rd::ReturnsResult,
                                      opt::Union{AbstractJuMPOptimisationEstimator,
                                                 HierarchicalRiskParity,
                                                 HierarchicalEqualRiskContribution,
                                                 SchurComplementHierarchicalRiskParity})
    return prior_shared_series_rows(rd, group_source(opt), opt.opt.pe)
end
function optimiser_shared_series_rows(rd::ReturnsResult,
                                      opt::Union{JuMPOptimiser,
                                                 AbstractBaseClusteringOptimisationEstimator,
                                                 InverseVolatility, NestedClustered,
                                                 AbstractBaseStackingOptimisationEstimator,
                                                 AbstractBaseSubsetResamplingOptimisationEstimator})
    return prior_shared_series_rows(rd, group_source(opt), opt.pe)
end
"""
    prior_shared_series_rows(rd::ReturnsResult, gsrc::Option{<:AbstractReturnsSource}, pe)
        -> Option{Vector{Int}}

Return the observations of `rd` that a head keeps for its group and its prior, or `nothing` when it keeps every observation.

The head drops the observations of a gap that [`shared_series_rows`](@ref) finds under the source of its group `gsrc`, and of a gap of the factor returns when its prior estimator reads them. A prior that is already a result reads no factor return in this solve, so the head reads the record of the result instead. When `rd` is the returns data that the result read, the head also drops the observations that `pe.ss_gaps` marks, see [`shared_series_kept_rows`](@ref). Then the readers of the head pair the rows of `pe.X` with the last rows of the cut data, as they do for a prior that the head fits. So after an online fold the head reads the whole returns data, and each fallback cuts it by its own rule, see [`batch_from_state`](@ref).

# Algorithm

 1. Find the observations that the group and the prior estimator keep with [`shared_series_rows`](@ref), giving `rows`.
 2. Find the observations that the record of a prior result keeps with [`shared_series_kept_rows`](@ref), giving `kept`. An estimator, and `rd` with no asset returns, give `nothing`.
 3. Return the observations that both keep, with [`intersect_kept_rows`](@ref).

# Arguments

  - $(arg_dict[:rd])
  - `gsrc`: The source of the group of the head, see [`group_source`](@ref).
  - `pe`: The prior of the head, an estimator, a prior result, or `nothing`.

# Returns

  - `rows::Option{Vector{Int}}`: The positions of the kept observations, or `nothing`.

# Related

  - [`optimiser_shared_series_rows`](@ref)
  - [`shared_series_rows`](@ref)
  - [`shared_series_kept_rows`](@ref)
"""
function prior_shared_series_rows(rd::ReturnsResult, gsrc::Option{<:AbstractReturnsSource},
                                  pe)
    rows = shared_series_rows(rd, gsrc, reads_factor_returns(pe))
    kept = isnothing(rd.X) ? nothing : shared_series_kept_rows(pe, size(rd.X, 1))
    return intersect_kept_rows(rows, kept)
end
"""
    intersect_kept_rows(a::Option{<:VecInt}, b::Option{<:VecInt}) -> Option{<:VecInt}

Return the observations that two cuts both keep, where `nothing` keeps every observation.

# Related

  - [`prior_shared_series_rows`](@ref)
"""
function intersect_kept_rows(::Nothing, b::Option{<:VecInt})
    return b
end
function intersect_kept_rows(a::VecInt, ::Nothing)
    return a
end
function intersect_kept_rows(a::VecInt, b::VecInt)
    return intersect(a, b)
end
"""
    optimiser_shared_series_view(rd::ReturnsResult,
                                 opt::Union{AbstractPortfolioOptimiser, AbstractOptimisationResult},
                                 rows = nothing)
    optimiser_shared_series_view(rd::ReturnsResult,
                                 opt::Union{AbstractJuMPOptimisationEstimator,
                                            HierarchicalRiskParity,
                                            HierarchicalEqualRiskContribution,
                                            SchurComplementHierarchicalRiskParity,
                                            JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator,
                                            InverseVolatility, NestedClustered,
                                            AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator},
                                 rows::Option{<:VecInt} = optimiser_shared_series_rows(rd, opt))

Return the returns data that one solve of `opt` reads, with the observations that [`optimiser_shared_series_rows`](@ref) drops dropped, see [`shared_series_solve`](@ref).

An optimiser that holds a prior cuts `rd` with [`shared_series_cut`](@ref) under the source of its group, which also refreshes the estimation mask of a matrix benchmark. An optimiser that holds no prior, and a precomputed result, return `rd`.

# Related

  - [`shared_series_solve`](@ref)
  - [`optimiser_shared_series_rows`](@ref)
  - [`shared_series_cut`](@ref)
"""
function optimiser_shared_series_view(rd::ReturnsResult,
                                      ::Union{AbstractPortfolioOptimiser,
                                              AbstractOptimisationResult}, ::Any = nothing)
    return rd
end
function optimiser_shared_series_view(rd::ReturnsResult,
                                      opt::Union{AbstractJuMPOptimisationEstimator,
                                                 HierarchicalRiskParity,
                                                 HierarchicalEqualRiskContribution,
                                                 SchurComplementHierarchicalRiskParity,
                                                 JuMPOptimiser,
                                                 AbstractBaseClusteringOptimisationEstimator,
                                                 InverseVolatility, NestedClustered,
                                                 AbstractBaseStackingOptimisationEstimator,
                                                 AbstractBaseSubsetResamplingOptimisationEstimator},
                                      rows::Option{<:VecInt} = optimiser_shared_series_rows(rd,
                                                                                            opt))
    return shared_series_cut(rd, group_source(opt), rows)
end
"""
    window_coverage_flags(rows::ReturnsResult, gsrc::Option{<:AbstractReturnsSource},
                          x_src::Option{<:AbstractReturnsSource}, rf::Bool,
                          iv::Bool = true) -> BitVector

Flags each asset that is in the Coverage Universe of the rows `rows` in the frame of a reader.

The frame is the one of the batch fit. [`shared_series_rows`](@ref) drops each row with a gap of a Shared Series. [`benchmark_relative_returns`](@ref) reads the returns at the source of the reader. A gap of a matrix benchmark is then a gap of the asset of its cell. [`coverage_flags`](@ref) reads the framed returns and the Asset Panel of the kept rows, and the implied volatilities when `iv` is `true`. A window whose every row has a gap of a Shared Series keeps no row, so it covers no asset.

# Algorithm

 1. Keep the rows of `shared_series_rows` at `gsrc`, with the factor returns when `rf` is `true`.
 2. Return a flag of `false` for each asset when no row is kept.
 3. Otherwise frame the kept rows at `x_src`. Return the flags of `coverage_flags` over the framed returns and the Asset Panel, with the implied volatilities when `iv` is `true`.

# Arguments

  - `rows`: The rows of the window.
  - `gsrc`: The source whose Shared Series gaps drop a row.
  - `x_src`: The source of the frame of the reader.
  - `rf`: `true` when the reader reads the factor returns of `rows`.
  - `iv`: `true` when a gap of the implied volatilities puts the asset out.

# Returns

  - `flags::BitVector`: `true` at each asset in the Coverage Universe of the framed window.

# Related

  - [`optimiser_coverage_flags`](@ref)
  - [`window_covers_an_asset`](@ref)
  - [`coverage_flags`](@ref)
"""
function window_coverage_flags(rows::ReturnsResult, gsrc::Option{<:AbstractReturnsSource},
                               x_src::Option{<:AbstractReturnsSource}, rf::Bool,
                               iv::Bool = true)::BitVector
    kept = shared_series_rows(rows, gsrc, rf)
    if !isnothing(kept) && isempty(kept)
        return falses(size(rows.X, 2))
    end
    rd = shared_series_cut(rows, x_src, kept)
    return coverage_flags(benchmark_relative_returns(rd, x_src), iv ? rd.iv : nothing,
                          rd.pnl; dims = 1)
end
"""
    optimiser_coverage_flags(rd::ReturnsResult,
                             opt::Union{AbstractPortfolioOptimiser, AbstractOptimisationResult},
                             iv::Bool = true, grp = nothing) -> BitVector
    optimiser_coverage_flags(rd::ReturnsResult,
                             opt::Union{AbstractJuMPOptimisationEstimator,
                                        HierarchicalRiskParity,
                                        HierarchicalEqualRiskContribution,
                                        SchurComplementHierarchicalRiskParity},
                             iv::Bool = true, grp = opt) -> BitVector
    optimiser_coverage_flags(rd::ReturnsResult,
                             opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator,
                                        InverseVolatility, NestedClustered,
                                        AbstractBaseStackingOptimisationEstimator,
                                        AbstractBaseSubsetResamplingOptimisationEstimator},
                             iv::Bool = true, grp = opt) -> BitVector

Flags each asset that is in the Coverage Universe of the returns data `rd` in the frame of one solve of `opt`.

The frame is the frame of the prior of `opt`, on the observations that the solve keeps, see [`optimiser_shared_series_rows`](@ref). A gap of a matrix benchmark is a gap of the asset in the Excess Frame, as in the fit of the prior. An optimiser that holds no prior reads the raw returns, and so does a precomputed result.

# Algorithm

The method that Julia selects is the algorithm.

 1. An optimiser with no prior, or a result: return [`window_coverage_flags`](@ref) of the raw rows.
 2. An outer estimator: read the prior `opt.opt.pe`.
 3. A configuration or a meta-optimiser: read the prior `opt.pe`.
 4. With the prior: drop the rows at the source of [`optimiser_gap_source`](@ref), which reads the group `grp` and the prior. Frame the rows at the source of the prior, and return `window_coverage_flags`.

# Arguments

  - $(arg_dict[:rd])
  - `opt`: The estimator of the solve, or a precomputed result.
  - `iv`: `true` when a gap of the implied volatilities puts the asset out.
  - `grp`: The head whose group decides the drop of a gap of a vector benchmark. It is `opt` alone, and the [`Pipeline`](@ref) when `opt` is the last step of one.

# Returns

  - `flags::BitVector`: `true` at each asset in the Coverage Universe of the solve.

# Related

  - [`window_coverage_flags`](@ref)
  - [`covered_solve`](@ref)
  - [`cv_live_assets`](@ref)
"""
function optimiser_coverage_flags(rd::ReturnsResult,
                                  ::Union{AbstractPortfolioOptimiser,
                                          AbstractOptimisationResult}, iv::Bool = true,
                                  ::Any = nothing)
    return window_coverage_flags(rd, nothing, nothing, false, iv)
end
function optimiser_coverage_flags(rd::ReturnsResult,
                                  opt::Union{AbstractJuMPOptimisationEstimator,
                                             HierarchicalRiskParity,
                                             HierarchicalEqualRiskContribution,
                                             SchurComplementHierarchicalRiskParity},
                                  iv::Bool = true, grp = opt)
    pe = opt.opt.pe
    x_src = returns_source(pe)
    return window_coverage_flags(rd, optimiser_gap_source(rd, grp, x_src), x_src,
                                 reads_factor_returns(pe), iv)
end
function optimiser_coverage_flags(rd::ReturnsResult,
                                  opt::Union{JuMPOptimiser,
                                             AbstractBaseClusteringOptimisationEstimator,
                                             InverseVolatility, NestedClustered,
                                             AbstractBaseStackingOptimisationEstimator,
                                             AbstractBaseSubsetResamplingOptimisationEstimator},
                                  iv::Bool = true, grp = opt)
    x_src = returns_source(opt.pe)
    return window_coverage_flags(rd, optimiser_gap_source(rd, grp, x_src), x_src,
                                 reads_factor_returns(opt.pe), iv)
end
"""
    optimiser_gap_source(rd::ReturnsResult, opt, x_src::Option{<:AbstractReturnsSource})
        -> Option{<:AbstractReturnsSource}

Return the source that decides which observations of `rd` one solve of `opt` drops for a gap of a vector benchmark.

The source is [`gap_source`](@ref) of the group of `opt` and of `x_src`, the source of its prior. Only a vector benchmark reads it, see [`shared_series_rows`](@ref). [`group_source`](@ref) walks the frames of every reader of `opt` and allocates. With no vector benchmark in `rd`, the function returns `x_src` and walks nothing.

# Algorithm

 1. Return `gap_source(group_source(opt), x_src)` when `rd.B` is a vector.
 2. Return `x_src` otherwise.

# Arguments

  - $(arg_dict[:rd])
  - `opt`: The head of the solve: the estimator, or the [`Pipeline`](@ref) that holds it.
  - `x_src`: The source of the prior that fits the window.

# Returns

  - `src::Option{<:AbstractReturnsSource}`: The source of the drop.

# Related

  - [`optimiser_coverage_flags`](@ref)
  - [`gap_source`](@ref)
  - [`group_source`](@ref)
"""
function optimiser_gap_source(rd::ReturnsResult, opt,
                              x_src::Option{<:AbstractReturnsSource})
    return isa(rd.B, AbstractVector) ? gap_source(group_source(opt), x_src) : x_src
end
"""
    fits_prior(opt::Union{AbstractJuMPOptimisationEstimator, HierarchicalRiskParity,
                          HierarchicalEqualRiskContribution,
                          SchurComplementHierarchicalRiskParity})
    fits_prior(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator, InverseVolatility,
                          NestedClustered, AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator})

Answer `true` when one solve of `opt` fits its prior on the returns data, so that the prior of its result counts the observations of the data after the cut of the solve.

A prior that is already a result is not fitted again, and it keeps the record of the data that it read. [`shared_series_solve`](@ref) asks only after a cut that dropped an observation, and only an optimiser that holds a prior drops one, so the function has no method for an optimiser that holds no prior.

# Returns

  - `flag::Bool`: Whether the solve fits a prior.

# Related

  - [`shared_series_solve`](@ref)
"""
function fits_prior(opt::Union{AbstractJuMPOptimisationEstimator, HierarchicalRiskParity,
                               HierarchicalEqualRiskContribution,
                               SchurComplementHierarchicalRiskParity})
    return fits_prior(opt.opt)
end
function fits_prior(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator,
                               InverseVolatility, NestedClustered,
                               AbstractBaseStackingOptimisationEstimator,
                               AbstractBaseSubsetResamplingOptimisationEstimator})
    return !isa(opt.pe, AbstractPriorResult)
end
"""
    set_result_prior(res::Union{NaiveOptimisationResult, NestedClusteredResult,
                                StackingResult, SubsetResamplingResult,
                                SchurComplementHierarchicalRiskParityResult,
                                HierarchicalResult, ResolvedConstraintBlock},
                     f::Function)
    set_result_prior(res::VecRcb, f::Function)
    set_result_prior(res::ResolvedJuMPOptimiser, f::Function)
    set_result_prior(res::JuMPOptimisationResult, f::Function)
    set_result_prior(res::Union{AbstractRiskJuMPOptimisationResult,
                                AbstractNonRiskJuMPOptimisationResult,
                                HierarchicalRiskParityResult,
                                HierarchicalEqualRiskContributionResult},
                     f::Function)

Rebuild an optimisation result with the prior result `f(pr)` in place of its own prior `pr`.

[`shared_series_solve`](@ref) is the one caller. It replaces the prior with the same prior plus the record of the cut, so every other field stays correct. The function reads the prior from the field that holds it, by the type of the result, so no caller reads `res.pr` of a result whose type it does not know.

# Algorithm

The method that Julia selects is the algorithm.

 1. A result that holds the prior `pr` in its first field, and a [`ResolvedConstraintBlock`](@ref): rebuild it through its positional constructor with `f(pr)` as the first field.
 2. The [`ResolvedJuMPOptimiser`](@ref) of a JuMP head: compute `f(pr)` once, and rebuild the bundle with it in its first field. Rebuild its block Result in `cbr` with the same prior, by step 1, so that the block and the bundle hold one prior. When `cbr` is a vector of block Results, rebuild its first entry, the block of the head, by step 1. Each later block keeps its own prior, because it resolved against the prior of its own block on its own rows.
 3. The shared core of a JuMP head: rebuild it with the bundle of step 2, through the inner constructor, as [`set_retcode`](@ref) does.
 4. A JuMP head, or a hierarchical head, that holds the core in its first field `jr` or `hr`: rebuild it through its positional constructor with the core of step 1 or step 2.

# Validation

  - The prior of each type is in its first field, or in the core in its first field. Every concrete type above obeys this rule, so the method checks nothing.

# Returns

  - `res`: The rebuilt result.

# Related

  - [`shared_series_solve`](@ref)
  - [`factory`](@ref)
"""
function set_result_prior(res::Union{NaiveOptimisationResult, NestedClusteredResult,
                                     StackingResult, SubsetResamplingResult,
                                     SchurComplementHierarchicalRiskParityResult,
                                     HierarchicalResult, ResolvedConstraintBlock},
                          f::Function)
    flds = ntuple(i -> getfield(res, i), Val(fieldcount(typeof(res))))
    return (typeof(res).name.wrapper)(f(first(flds)), Base.tail(flds)...)
end
function set_result_prior(res::VecRcb, f::Function)
    return [set_result_prior(first(res), f), res[2:end]...]
end
function set_result_prior(res::ResolvedJuMPOptimiser, f::Function)
    # The block Result of the head holds the prior of the bundle, so both take the one prior.
    pr = f(res.pr)
    return rebuild_struct(res, (; pr = pr, cbr = set_result_prior(res.cbr, _ -> pr)))
end
function set_result_prior(res::JuMPOptimisationResult, f::Function)
    # The keyword constructor expands `sol` through the investable mask, so the positional
    # constructor keeps the weights that the result already expanded.
    return JuMPOptimisationResult(set_result_prior(getfield(res, :jor), f), res.retcode,
                                  res.sol, res.model)
end
function set_result_prior(res::Union{AbstractRiskJuMPOptimisationResult,
                                     AbstractNonRiskJuMPOptimisationResult,
                                     HierarchicalRiskParityResult,
                                     HierarchicalEqualRiskContributionResult}, f::Function)
    flds = ntuple(i -> getfield(res, i), Val(fieldcount(typeof(res))))
    return (typeof(res).name.wrapper)(set_result_prior(first(flds), f), Base.tail(flds)...)
end
function partial_fit!(opt::Union{EqualWeighted, RandomWeighted,
                                 BestConstantRebalancedPortfolio}, rd::ReturnsResult)
    return fold_optimiser(opt, rd, nothing)
end
function partial_fit!(opt::PreviousWeights, rd::ReturnsResult)
    return rebuild_struct(opt, (; fb = step_fallback(opt.fb, rd)))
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
    fallback_result(fb, rows::ReturnsBufferState; kwargs...)

Returns the Result of the fallback `fb` of a head that reads out with no data.

A fallback that stepped with the head holds its own state, and the head keeps no rows for it. The first method reads that state out. A fallback that holds a Step Schedule does not step, see [`holds_step_schedule`](@ref), and the head keeps every row for it in `rows`. The fold loop puts the entry of the fold in `fb`, and the second method fits it on these rows, as the batch walk-forward does. It runs only at a fold whose head fails, so an entry that no fold needs costs no fit.

# Algorithm

 1. With no kept rows, return `optimise(fb; kwargs...)`.
 2. With kept rows, refuse an entry that is not the configuration alone with [`assert_online_entry`](@ref). The entry of a function schedule meets its first check here. Then rebuild the returns data of the rows with [`returns_result`](@ref), giving `rd`.
 3. When no [`Online`](@ref) is in `fb`, return the batch answer of `fb` on `rd`, from [`batch_optimise`](@ref). A precomputed result answers itself.
 4. Otherwise resolve the wrappers with [`update_online_estimator`](@ref), fold `rd` with [`partial_fit!`](@ref), and read the state out. The batch verb refuses a wrapper, and each entry declares its own window.

# Arguments

  - `fb`: The fallback of the head, with the entry of the fold in place.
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
function fallback_result(fb, rows::ReturnsBufferState; kwargs...)
    assert_online_entry(fb)
    rd = returns_result(rows, rows.X)
    if isnothing(online_wrapper_path(fb))
        return batch_optimise(fb, rd; kwargs...)
    end
    return optimise(partial_fit!(update_online_estimator(fb), rd); kwargs...)
end
"""
    read_out_fallback(opt::AbstractPortfolioOptimiser, res::AbstractOptimisationResult, rows::Option{<:ReturnsBufferState} = nothing; kwargs...)

Walks the fallback chain of a head that reads out with no data, after its own result `res`. The two callers are the methods of `optimise(opt)` with no data for [`OnlinePortfolioSelection`](@ref) and [`PreviousWeights`](@ref).

The batch verb hands the returns data of the head to each fallback. A head that reads out with no data has none to hand on. Each fallback then answers from the rows that [`step_fallback`](@ref) folded into it, or from the rows that the head keeps for it. The chain of the answer then starts with the failed pair of the head, and the chain that the fallback walked follows it, as in the batch verb.

# Algorithm

 1. Return `res` when [`any_solved`](@ref) holds of its return code, or when `opt.fb` is `nothing`.
 2. Otherwise warn, and read the fallback out with [`fallback_result`](@ref), giving `fbres`.
 3. Return `fbres` through [`factory`](@ref) with the chain of the failed pair of `opt` and `res`, followed by the chain of `fbres` when the fallback is an estimator that walked one. A precomputed result answers itself, and its own `fb` is not a chain that this function walked.

# Arguments

  - `opt`: The head, with its [`TimeDependent`](@ref) schedules reset.
  - `res`: The result of the head with no data.
  - `rows`: The rows that the head keeps for a fallback that did not step, or `nothing`.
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
                           rows::Option{<:ReturnsBufferState} = nothing; kwargs...)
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
function partial_fit!(opt::AbstractFiniteAllocationOptimisationEstimator, ::ReturnsResult)
    return throw(ArgumentError("a `$(typeof(opt))` has no online step: a finite allocation converts a weight vector and prices into share counts and reads no returns window, so there is nothing to fold. Take the step on the optimiser that produces the weights, and allocate its result with `optimise(da, FiniteAllocationInput(res; prices))`, or end a `Pipeline` with a `WeightsToShares` step, which allocates at the last price row."))
end
function partial_fit!(::TD_OptE_Opt, ::ReturnsResult)
    return throw(ArgumentError("a `TimeDependent` schedule of optimisers has no online step: a step taken by hand has no fold to read an entry from. The fold loop of an Online Scheme resolves the schedule at each fold and fits a new entry again from the rows of the fold: run `cross_val_predict(td, rd, OnlineIndexWalkForward(…))`. To step by hand, step one optimiser."))
end
"""
    online_state_seed(opt::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio}, max_history)
    online_state_seed(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator, InverseVolatility, NestedClustered, AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator}, max_history)

Seeds the fold context that an [`Online`](@ref) wrapper declares on a head with no prior, and refuses the wrapper on an optimiser that holds a prior.

`Online(EqualWeighted(); max_history = w)` caps the rows that the head keeps, so its seed is an empty [`ReturnsBufferState`](@ref) with the cap `w`. An optimiser that holds a prior takes its cap from the prior. `Online` wraps the prior, and the context follows the buffer of the prior, so a wrapper on the optimiser would declare a second cap over the same rows.

# Arguments

  - `opt`: The estimator that the wrapper wraps.
  - `max_history`: The cap of the wrapper.

# Validation

  - `opt` holds no prior. An `ArgumentError` is thrown otherwise, and it tells the caller to wrap the prior.

# Returns

  - `state::ReturnsBufferState`: The empty context to seed.

# Related

  - [`Online`](@ref)
  - [`ReturnsBufferState`](@ref)
  - [`update_online_estimator`](@ref)
"""
function online_state_seed(::Union{EqualWeighted, RandomWeighted,
                                   BestConstantRebalancedPortfolio},
                           max_history::Option{<:Integer})
    return ReturnsBufferState(; max_history = max_history)
end
function online_state_seed(opt::Union{JuMPOptimiser,
                                      AbstractBaseClusteringOptimisationEstimator,
                                      InverseVolatility, NestedClustered,
                                      AbstractBaseStackingOptimisationEstimator,
                                      AbstractBaseSubsetResamplingOptimisationEstimator},
                           ::Option{<:Integer})
    return throw(ArgumentError("`Online` wraps the prior, not the `$(typeof(opt).name.name)` that holds it: the optimiser's window is its prior's, so declare the step as `pe = Online(prior; max_history = …)` and the fold context follows the prior's buffer."))
end
"""
    carry_fold_state(est::Union{HierarchicalRiskParity{<:Any, <:SpectralSeriation},
                                SchurComplementHierarchicalRiskParity{<:Any, <:SpectralSeriation}},
                     res::Union{HierarchicalRiskParityResult{<:Any, <:SpectralSeriationResult},
                                SchurComplementHierarchicalRiskParityResult{<:Any, <:Any,
                                                                            <:SpectralSeriationResult}},
                     umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)

Write the coordinates and the order of the spectral fit of a fold into the memory `cache` of the seriation of HRP or Schur.

This is the fold memory of [`SpectralSeriation`](@ref) in the online arm of a walk-forward. The next fold projects these coordinates onto its own eigenspace, and breaks a tie by this order. The memory is over the universe of the estimator, `NaN` at an asset that the fold did not order, see [`seriation_state`](@ref).

The memory reaches a bare HRP or Schur. It reaches an inner or the outer optimiser of a [`Stacking`](@ref) through the method of [`carry_fold_state`](@ref) for a `Stacking`. It reaches a member of a [`Blend`](@ref) through the method for a `Blend`. It reaches the optimisation step of a [`Pipeline`](@ref) through the method for a `Pipeline`, also when the `Pipeline` is a member of a `Blend`. A universe step of the pipeline can select other assets at each fold, so that method gives `umap`, and the memory goes over the input universe of the pipeline through [`expand_seriation_state`](@ref).

!!! warning

    In these cases each fold fits the seriation from its configuration, with no memory of the last fold:

      - A [`TimeDependent`](@ref) schedule in `ser`. A schedule replaces the value of its field at each fold, and no schedule carries a state across a swap.
      - A fold at which a Step Schedule swaps its entry, see [`swap_step_schedules`](@ref). The refit starts cold.
      - An inner or the outer optimiser of a [`NestedClustered`](@ref). The clusters change from fold to fold, so the universe of an inner optimiser changes, and the coordinates of two clusters are not comparable.
      - The inner optimiser of a [`SubsetResampling`](@ref). Each subset is another universe, so the coordinates of two subsets are not comparable.
      - The optimisation step of a `Pipeline` nested in the optimisation step of a `Pipeline`.
      - A [`TimeDependent`](@ref) schedule of the members of a `Blend`, or of one member, under `Online(blend)`. A schedule replaces the member at each fold.
      - A fallback in `fb`.

    A finite allocation takes no online step, so [`partial_fit!`](@ref) refuses it before the first fold.

# Algorithm

 1. When `res` is the result of HRP or Schur with a [`SpectralSeriationResult`](@ref) in `ser`, find the memory of the fit through [`seriation_state`](@ref). A fallback result, or a result of another seriation, takes the generic method, which returns `est` unchanged.
 2. Place the memory over the universe of `umap` through [`expand_seriation_state`](@ref). `umap = nothing` keeps it as it is.
 3. Return `est` with its seriation rebuilt around the new memory.

# Arguments

  - `est`: The threaded estimator.
  - `res`: The optimisation result of the prediction of the fold.
  - `umap`: The position in the universe of each asset of the fold, and the number of assets of the universe, or `nothing` when the universe of the fold is the universe of the estimator.

# Returns

  - `est`: The estimator with the new memory, or `est` itself.

# Related

  - [`carry_fold_state`](@ref)
  - [`SpectralSeriationState`](@ref)
  - [`seriation_state`](@ref)
"""
function carry_fold_state(est::Union{HierarchicalRiskParity{<:Any, <:SpectralSeriation},
                                     SchurComplementHierarchicalRiskParity{<:Any,
                                                                           <:SpectralSeriation}},
                          res::Union{HierarchicalRiskParityResult{<:Any,
                                                                  <:SpectralSeriationResult},
                                     SchurComplementHierarchicalRiskParityResult{<:Any,
                                                                                 <:Any,
                                                                                 <:SpectralSeriationResult}},
                          umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)
    cache = expand_seriation_state(seriation_state(res.ser, result_investable_mask(res)),
                                   umap)
    return rebuild_struct(est, (; ser = rebuild_struct(est.ser, (; cache = cache))))
end
"""
    carry_fold_state(est::Stacking, res::StackingResult,
                     umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)
    carry_fold_state(opti::AbstractVector, resi::AbstractVector,
                     umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)

Write the memory of the fit of a fold into the inner and the outer optimisers of a [`Stacking`](@ref).

Each inner optimiser of a `Stacking` solves over every asset, and the outer optimiser solves over one synthetic asset for each inner optimiser. So the universe of each optimiser is the same at each fold, and the memory of its last fit is over that universe. The method writes the memory of each inner result into its inner optimiser, and the memory of the outer result into the outer optimiser, with [`carry_fold_state`](@ref) on each. The map `umap` of the universe reaches the inner optimisers alone, because the universe of the outer optimiser does not change.

# Algorithm

 1. Dispatch on the optimisation result `res`. A fallback result takes the generic method, which returns `est` unchanged.
 2. Carry each inner result of `res.resi` into its inner optimiser of `est.opti`. A schedule of the whole field `opti` takes the generic method and does not change.
 3. Carry the outer result `res.reso` into `est.opto`.
 4. Return `est` when no optimiser changed, and `est` rebuilt around the new optimisers otherwise.

# Arguments

  - `est`: The threaded `Stacking`.
  - `res`: The optimisation result of the prediction of the fold.
  - `opti`, `resi`: The inner optimisers, and their results in the same order.
  - `umap`: The map of the universe of the fold, as the method for HRP takes it.

# Returns

  - `est`: The `Stacking` with the new memories, or `est` itself.
  - `opti`: The inner optimisers with the new memories, or `opti` itself when none changed.

# Related

  - [`carry_fold_state`](@ref)
  - [`Stacking`](@ref)
"""
function carry_fold_state(est::Stacking, res::StackingResult,
                          umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)
    opti = carry_fold_state(est.opti, res.resi, umap)
    opto = carry_fold_state(est.opto, res.reso)
    if opti === est.opti && opto === est.opto
        return est
    end
    return rebuild_struct(est, (; opti = opti, opto = opto))
end
function carry_fold_state(opti::AbstractVector, resi::AbstractVector,
                          umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)
    carried = map((o, r) -> carry_fold_state(o, r, umap), opti, resi)
    return all(map(===, carried, opti)) ? opti : carried
end
"""
    universe_map(nx::AbstractVector, snx::AbstractVector)

The map from the assets `snx` of a fit to the assets `nx` of a universe, or `nothing` when `snx` is `nx`.

[`carry_fold_state`](@ref) reads the map to place a fold memory over the universe. Before the next fit, [`universe_step_view`](@ref) views the memory to the assets that the fit selects.

# Arguments

  - `nx`: The names of the assets of the universe.
  - `snx`: The names of the assets of the fit, each one an asset of `nx`.

# Returns

  - `umap::Option{<:Tuple{Vector{Int}, Int}}`: The position in `nx` of each asset of `snx`, and the number of assets of `nx`, or `nothing`.

# Related

  - [`carry_fold_state`](@ref)
  - [`universe_step_view`](@ref)
  - [`universe_names(::Pipeline, ::PipelineBufferState)`](@ref)
"""
function universe_map(nx::AbstractVector, snx::AbstractVector)
    if snx == nx
        return nothing
    end
    return Vector{Int}(indexin(snx, nx)), length(nx)
end
"""
    fold_context_names(opt::Union{AbstractBaseClusteringOptimisationEstimator, AbstractBaseStackingOptimisationEstimator})
    fold_context_names(opt::Union{HierarchicalRiskParity, SchurComplementHierarchicalRiskParity})
    fold_context_names(bl::Blend)

The names of the assets of the Fold Context of an optimiser that keeps a fold memory.

An optimisation step that owns the rows of a [`Pipeline`](@ref) keeps the Fold Context of the pipeline. So the names of its context are the input universe of the pipeline, see [`universe_names(::Pipeline, ::PipelineBufferState)`](@ref). HRP and Schur forward to the bundle that they hold, as [`held_timestamps`](@ref) does. A [`Blend`](@ref) forwards to its state. That is the [`ReturnsBufferState`](@ref) of its member step, or the [`PipelineBufferState`](@ref) of `Online(blend)`, which gives the names of the input that it buffers.

# Arguments

  - `opt`, `bl`: The stepped optimiser.

# Validation

  - `opt` holds a Fold Context. [`partial_fit_cache`](@ref) throws an `ArgumentError` otherwise. `bl` holds a state, or no method answers.

# Returns

  - `nx::AbstractVector`: The names of the assets of the context.

# Related

  - [`universe_names(::Pipeline, ::PipelineBufferState)`](@ref)
  - [`held_timestamps`](@ref)
"""
function fold_context_names(opt::Union{AbstractBaseClusteringOptimisationEstimator,
                                       AbstractBaseStackingOptimisationEstimator})
    return partial_fit_cache(opt).nx
end
function fold_context_names(opt::Union{HierarchicalRiskParity,
                                       SchurComplementHierarchicalRiskParity})
    return fold_context_names(opt.opt)
end
"""
    update_online_estimator(opt::AbstractJuMPOptimisationEstimator)
    update_online_estimator(opt::Union{HierarchicalRiskParity, HierarchicalEqualRiskContribution, SchurComplementHierarchicalRiskParity})
    update_online_estimator(opt::JuMPOptimiser)
    update_online_estimator(opt::Union{AbstractBaseClusteringOptimisationEstimator, InverseVolatility, NestedClustered, AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator})
    update_online_estimator(opt::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio})

Resolves the [`Online`](@ref) wrappers in the prior of an optimiser, and in the prior `pe` of its weight finaliser, at the warm-up.

The JuMP and hierarchical heads resolve the bundle they hold, and the bundle, the meta-optimisers and [`InverseVolatility`](@ref) resolve their `pe`. The slot takes a prior estimator, a prior result or a schedule. A prior result holds no wrapper to resolve, so it passes unchanged, and [`fold_prior`](@ref) refuses it later at the step with the reason. A schedule passes unchanged too. The fold loop puts the entry of a fold in its place first, and then this function resolves the wrapper of the entry, see [`swap_step_schedules`](@ref).

Every optimiser that holds a weight finaliser `wf` also resolves the wrappers in it. Its step folds the prior of a [`JuMPWeightFinaliser`](@ref) too, see [`step_head_finaliser`](@ref). The step forwards observations to these priors alone, so this function resolves no other wrapper. A wrapper in an inner optimiser of a meta-optimiser, in a fallback, or in any other field stays unresolved, and the entry of the online arm of the fold loop refuses it with an error that names the field.

# Arguments

  - `opt`: The optimiser.

# Validation

  - Everything [`online_state_seed`](@ref) refuses.

# Returns

  - `opt`: The optimiser, with each wrapper in its prior resolved to an estimator that carries a seeded buffer.

# Related

  - [`Online`](@ref)
  - [`fold_prior`](@ref)
  - [`online_unreached_path`](@ref)
  - [`partial_fit!`](@ref)
"""
function update_online_estimator(opt::AbstractJuMPOptimisationEstimator)
    return rebuild_struct(opt, (; opt = update_online_estimator(opt.opt)))
end
function update_online_estimator(opt::Union{HierarchicalRiskParity,
                                            HierarchicalEqualRiskContribution,
                                            SchurComplementHierarchicalRiskParity})
    return rebuild_struct(opt, (; opt = update_online_estimator(opt.opt)))
end
function update_online_estimator(opt::JuMPOptimiser)
    return rebuild_struct(opt, (; pe = update_online_estimator(opt.pe)))
end
function update_online_estimator(opt::Union{AbstractBaseClusteringOptimisationEstimator,
                                            InverseVolatility, NestedClustered,
                                            AbstractBaseStackingOptimisationEstimator,
                                            AbstractBaseSubsetResamplingOptimisationEstimator})
    return rebuild_struct(opt,
                          (; pe = update_online_estimator(opt.pe),
                           wf = update_online_estimator(opt.wf)))
end
function update_online_estimator(opt::Union{EqualWeighted, RandomWeighted,
                                            BestConstantRebalancedPortfolio})
    wf = update_online_estimator(opt.wf)
    return wf === opt.wf ? opt : rebuild_struct(opt, (; wf = wf))
end
"""
    online_unreached_path(opt)

Names the first [`Online`](@ref) wrapper in an optimiser that the warm-up leaves unresolved, or answers `nothing`.

The warm-up of an optimiser resolves the wrappers in its prior alone, through [`update_online_estimator`](@ref). A wrapper in any other field, such as an inner optimiser of a meta-optimiser or a fallback, never gets a seeded buffer, and the batch fit of `optimise(opt)` with no returns refuses it. This function runs the warm-up and names the wrapper that is left, so the entry of the online arm can refuse it before the first fold. One method answers every estimator. An estimator with no wrapper outside the route of the warm-up answers `nothing`, so a user optimiser that holds an `Online` outside its prior gets its path too. An [`OnlinePortfolioSelection`](@ref) head and a [`PreviousWeights`](@ref) step their fallback, so their warm-up resolves the fallback, and the function names a wrapper that is left there, such as one in an inner optimiser of a meta-optimiser that is the fallback.

# Algorithm

 1. Resolve the wrappers of `opt` with [`update_online_estimator`](@ref).
 2. Return the dotted path of the first wrapper in the result, from [`online_wrapper_path`](@ref).

# Arguments

  - `opt`: The optimiser that enters the online arm.

# Validation

  - Everything [`update_online_estimator`](@ref) refuses.

# Returns

  - `path::Option{<:String}`: The dotted path of the unresolved wrapper, or `nothing`.

# Related

  - [`assert_online_entry`](@ref)
  - [`update_online_estimator`](@ref)
  - [`online_wrapper_path`](@ref)
  - [`assert_batch_entry`](@ref): the refusal that `optimise(opt)` with no returns would reach later.
"""
function online_unreached_path(opt)
    return online_wrapper_path(update_online_estimator(opt))
end
function resolve_step_schedules(f,
                                opt::Union{AbstractJuMPOptimisationEstimator,
                                           HierarchicalRiskParity,
                                           HierarchicalEqualRiskContribution,
                                           SchurComplementHierarchicalRiskParity})
    bundle, entries = resolve_step_schedules(f, opt.opt)
    return if isempty(entries)
        (opt, ())
    else
        (rebuild_step_estimator(f, opt, (; opt = bundle)), entries)
    end
end
function resolve_step_schedules(f,
                                opt::Union{JuMPOptimiser,
                                           AbstractBaseClusteringOptimisationEstimator,
                                           InverseVolatility, NestedClustered,
                                           AbstractBaseStackingOptimisationEstimator,
                                           AbstractBaseSubsetResamplingOptimisationEstimator})
    pe, entries = resolve_schedule_value(resolve_step_schedules, f, opt.pe)
    return if isempty(entries)
        (opt, ())
    else
        (rebuild_step_estimator(f, opt, (; pe = pe)), entries)
    end
end
function resolve_step_schedules(f, opt::PreviousWeights)
    # An entry `nothing` turns the fallback off at a fold, so the value of the schedule takes no
    # check for an optimiser here. The constructor checks it.
    (fb, entries) = if isa(opt.fb, TimeDependent)
        resolve_schedule_value(resolve_step_schedules, f, opt.fb)
    else
        resolve_step_schedules(f, opt.fb)
    end
    return if isempty(entries)
        (opt, ())
    else
        (rebuild_step_estimator(f, opt, (; fb = fb)), entries)
    end
end
function online_entry_state(::TimeDependent)
    # The entries of a schedule off the route of the step are batch configuration. The entry
    # check reads the entries of a schedule on that route itself, see `assert_online_entry`.
    return nothing
end
"""
    assert_online_entry(est::TimeDependent)
    assert_online_entry(est)

Refuses, at the entry of the online arm of the fold loop, an estimator that is not the configuration alone. The loop calls it again on the entries that a schedule swaps in, see [`swap_step_schedules`](@ref).

The loop starts cold. It reads its argument as configuration, as the batch loop does, where `prior(pe, X)` ignores any state that `pe` carries. The warm-up folds the first training window into an estimator that has folded nothing, so a state at entry would count its rows twice. [`Resume`](@ref) is the entry for an estimator that carries a state. Every refusal runs before the first solve.

# Algorithm

 1. For a [`TimeDependent`](@ref) schedule, check each entry of a vector with this function. The value of a function schedule does not exist yet, so the check of its first swap reads it.
 2. For any other estimator, find the first state in the tree of `est` with [`online_entry_state`](@ref), and refuse `est` when there is one.
 3. Check the entries of each Step Schedule by step 1, and take these schedules out of `est` with [`resolve_step_schedules`](@ref) and a [`StepScheduleMask`](@ref). The loop resolves the wrappers in them at a swap. Treat a fallback of a selection head that holds a Step Schedule in the same way, in each estimator that can hold the head.
 4. Find the first wrapper that is left and that the warm-up leaves unresolved with [`online_unreached_path`](@ref), and refuse `est` when there is one.

# Arguments

  - `est`: The estimator that the loop takes.

# Validation

  - No `cache` in the tree of `est` holds a state. An `ArgumentError` that names the field is thrown otherwise.
  - Every [`Online`](@ref) wrapper in `est` sits where the warm-up or a swap resolves it. An `ArgumentError` that names the field is thrown otherwise.
  - Each entry of a Step Schedule passes the same checks.

# Related

  - [`online_folds`](@ref)
  - [`resolve_step_schedules`](@ref)
  - [`StepScheduleMask`](@ref)
  - [`online_entry_state`](@ref)
  - [`online_unreached_path`](@ref)
  - [`OnlineIndexWalkForward`](@ref)
  - [`Resume`](@ref)
"""
function assert_online_entry(td::TimeDependent)
    foreach(assert_online_entry, schedule_entries(td))
    return nothing
end
"""
    assert_online_fee_source(est, pws)

Refuses, at the entry of the online arm of the fold loop, an estimator whose fee needs a Previous-Weights Source that the scheme does not give.

This method passes every estimator. The one family that refuses, [`OnlinePortfolioSelection`](@ref), adds its own method. A vector schedule of optimisers checks each entry, and [`swap_step_schedules`](@ref) checks the value of a function schedule at the fold that takes it.

# Related

  - [`online_folds`](@ref)
  - [`assert_online_entry`](@ref)
"""
function assert_online_fee_source(::Any, ::Any)::Nothing
    return nothing
end
function assert_online_fee_source(td::TimeDependent, pws)::Nothing
    foreach(x -> assert_online_fee_source(x, pws), schedule_entries(td))
    return nothing
end
function assert_online_entry(est)
    path = online_entry_state(est)
    @argcheck(isnothing(path),
              ArgumentError("`$(typeof(est).name.name)` enters the online arm of the fold loop carrying a partial-fit state at `$(path)`, and the loop starts cold: its argument is the configuration alone, and the warm-up folds the first training window into an estimator that has folded nothing. Hand the loop the estimator with every `cache` at `nothing`, or read the stepped estimator out by hand with `fit_and_predict(opt, rd, nothing, test_idx)`."))
    # An opaque function schedule stands in for each schedule that the loop resolves before a
    # step, so the walk below reads the rest of the tree alone.
    mask = StepScheduleMask(slot -> (assert_online_entry(slot); TimeDependent(identity)))
    rest = first(resolve_step_schedules(mask, est))
    wpath = online_unreached_path(rest)
    @argcheck(isnothing(wpath),
              ArgumentError("`$(typeof(est).name.name)` enters the online arm of the fold loop holding an `Online` at `$(wpath)`, where the warm-up does not resolve it. The online step forwards each observation to the prior of the optimiser alone, so a wrapper in any other field never gets a buffer, and the batch fit of `optimise(opt)` with no returns would refuse it. Move the wrapper to the prior of the optimiser, or set `$(wpath)` to the estimator it wraps, and `optimise(opt)` with no returns refits it from the folded rows."))
    return nothing
end
"""
    returns_result(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator, InverseVolatility, NestedClustered, AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator})
    returns_result(opt::Union{EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio})
    returns_result(opt::AbstractJuMPOptimisationEstimator)
    returns_result(opt::Union{HierarchicalRiskParity, HierarchicalEqualRiskContribution, SchurComplementHierarchicalRiskParity})

Rebuilds the [`ReturnsResult`](@ref) of the observations that an optimiser has folded.

This is the step of `optimise(opt)` with no returns that rebuilds the returns data. The rows come from the context when it keeps them: in a head that holds no prior, and in an optimiser whose prior folds the returns in excess of the benchmark under `x_src = ExcessSource()`. Otherwise they come from the buffer of the prior. Every other column and the pinned context come from the [`ReturnsBufferState`](@ref) of the optimiser. The factor column comes from the context when the tree of the prior never reads it, and from the buffer of the prior otherwise. The result is a new `ReturnsResult`, equal field by field to the one that a batch fit over the same observations reads.

# Arguments

  - `opt`: The optimiser, or the bundle it holds.

# Validation

  - `opt` carries a fold context. An `ArgumentError` is thrown otherwise.

# Returns

  - `rd::ReturnsResult`: The observations folded so far.

# Related

  - [`ReturnsBufferState`](@ref)
  - [`prior_returns_buffer`](@ref)
  - [`partial_fit!`](@ref)
  - [`optimise`](@ref)
"""
function returns_result(opt::Union{JuMPOptimiser,
                                   AbstractBaseClusteringOptimisationEstimator,
                                   InverseVolatility, NestedClustered,
                                   AbstractBaseStackingOptimisationEstimator,
                                   AbstractBaseSubsetResamplingOptimisationEstimator})
    return returns_result(partial_fit_cache(opt), prior_returns_buffer(opt.pe))
end
function returns_result(opt::Union{EqualWeighted, RandomWeighted,
                                   BestConstantRebalancedPortfolio})
    state = partial_fit_cache(opt)
    return returns_result(state, state.X)
end
function returns_result(opt::AbstractJuMPOptimisationEstimator)
    return returns_result(opt.opt)
end
function returns_result(opt::Union{HierarchicalRiskParity,
                                   HierarchicalEqualRiskContribution,
                                   SchurComplementHierarchicalRiskParity})
    return returns_result(opt.opt)
end
"""
    held_timestamps(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator, InverseVolatility, NestedClustered, AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator, EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio})
    held_timestamps(opt::AbstractJuMPOptimisationEstimator)
    held_timestamps(opt::Union{HierarchicalRiskParity, HierarchicalEqualRiskContribution, SchurComplementHierarchicalRiskParity})
    held_timestamps(::Union{PreviousWeights, AbstractOptimisationResult})
    held_timestamps(est::ScheduledOnlineEstimator)
    held_timestamps(cache::ReturnsBufferState)
    held_timestamps(::Nothing)

Reads the timestamps that the fold context of an optimiser holds, or answers `nothing` when it holds none.

The alignment check of [`Resume`](@ref) reads this accessor. The [`ReturnsBufferState`](@ref) keeps the timestamps of the folded observations and drops the oldest under a cap, so under `Online(pe; max_history = w)` it holds the last `w`. A head forwards to the bundle it holds, and an optimiser that holds the context reads its `cache`, as in [`returns_result`](@ref). A Fold Context answers its timestamps. An optimiser that has taken no step holds no context, so it answers `nothing`. [`PreviousWeights`](@ref) reads no observation and keeps no context, so it answers `nothing`, and a resume refuses it.

A [`ScheduledOnlineEstimator`](@ref) answers for the estimator that it stepped. That can be a precomputed result, which folded nothing and answers `nothing`.

# Arguments

  - `opt`: The stepped optimiser.

# Returns

  - `ts::Option{<:AbstractVector}`: The held timestamps, in order, or `nothing`.

# Related

  - [`ReturnsBufferState`](@ref)
  - [`returns_result`](@ref)
  - [`resume_fold_count`](@ref)
  - [`Resume`](@ref)
  - [`Pipeline`](@ref): its method reads the state that the row owner keeps.
"""
function held_timestamps(opt::Union{JuMPOptimiser,
                                    AbstractBaseClusteringOptimisationEstimator,
                                    InverseVolatility, NestedClustered,
                                    AbstractBaseStackingOptimisationEstimator,
                                    AbstractBaseSubsetResamplingOptimisationEstimator,
                                    EqualWeighted, RandomWeighted,
                                    BestConstantRebalancedPortfolio})
    return held_timestamps(opt.cache)
end
function held_timestamps(cache::ReturnsBufferState)
    return cache.ts
end
function held_timestamps(::Nothing)
    return nothing
end
function held_timestamps(opt::AbstractJuMPOptimisationEstimator)
    return held_timestamps(opt.opt)
end
function held_timestamps(opt::Union{HierarchicalRiskParity,
                                    HierarchicalEqualRiskContribution,
                                    SchurComplementHierarchicalRiskParity})
    return held_timestamps(opt.opt)
end
function held_timestamps(::Union{PreviousWeights, AbstractOptimisationResult})
    return nothing
end
function held_timestamps(est::ScheduledOnlineEstimator)
    return held_timestamps(est.step)
end
