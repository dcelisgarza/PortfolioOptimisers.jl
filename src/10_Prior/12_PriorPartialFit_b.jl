"""
    prior(pe::EmpiricalPrior{<:Any, <:Any, Nothing, <:Any, <:Any,
                             <:Option{<:PriorCarryState}}; strict::Bool = false,
          fill_labels::Option{<:FactorFillLabels} = nothing, kwargs...)
    prior(pe::EmpiricalPrior{<:Any, <:Any, <:Number, <:Any, <:Any,
                             <:Option{<:PriorCarryState}}; strict::Bool = false,
          fill_labels::Option{<:FactorFillLabels} = nothing, kwargs...)

Reads an [`EmpiricalPrior`](@ref) out of its fold, with no data matrix.

`mu` comes from `pe.me`, `sigma` comes from `pe.ce`, and `X` is the matrix that the carry state already holds, less the observations that it marks with a Shared Series gap. The members never folded those observations, and [`shared_series_buffer`](@ref) drops them from the rows, so the result is the batch fit over the observations that the batch fit keeps. The method copies the rows, and does not refit a member that folded. The horizon method then applies the algebra of the batch method through [`horizon_moments`](@ref), which holds that algebra once.

`pe.max_scenarios` cuts the rows that the result carries, as it does in batch, and the fill runs over the rows that remain. `eoc` holds the effective number of observations of `mu` and of `sigma` over the buffered rows, through [`scenario_moment_counts`](@ref). When the cap cuts, an unweighted moment counts the number of observations folded, so a consumer that prices a sample size reads ``T`` and not the number of rows carried. The named-asset set of the carry state limits the notice of the fill, so a walk-forward names an asset at the first step whose fill reaches it, and at no later step.

A member that the method refits takes the [`AssetPanel`](@ref) that [`buffer_asset_panel`](@ref) rebuilds from the carried buffer, as the batch fit gives it `rd.pnl`. The buffer records the active mask of each step, and the Panel Fields when a member reads them. So a member that the method refits answers on the Coverage Universe of a batch fit, on a gapped sample and under a time-varying panel. A member that folds read the active mask at each step of its fold, as the keyword form of its verb reads it.

# Mathematical definition

```math
\\begin{align}
\\mathcal{P}_T &= \\mathcal{P}(\\mathbf{X})\\,, \\\\
\\mathbf{X} &= \\begin{bmatrix} \\boldsymbol{x}_1 & \\cdots & \\boldsymbol{x}_T \\end{bmatrix}^\\intercal\\,.
\\end{align}
```

Where:

  - $(math_dict[:P_fold_prior])
  - $(math_dict[:P_batch_prior])
  - $(math_dict[:X_returns])
  - $(math_dict[:x_t_obs])
  - $(math_dict[:T])

The equality holds for `mu`, `sigma`, `X` and `eoc`, with and without a horizon, and under a Scenario Cap. In floating point, the moments of a member that folds differ from the batch moments by rounding, and every other entry is equal.

# Algorithm

 1. Read the carry state with [`partial_fit_cache`](@ref), giving `state`. Refuse a state whose arrays a later step wrote over, with [`assert_owns_arrays`](@ref).
 2. Resolve the fill limit against the coverage floor of the members with [`resolve_fill_limit`](@ref), as the batch method does, giving `fill_limit`.
 3. Drop the carried rows of a Shared Series gap with [`shared_series_buffer`](@ref), and read the rows that remain with [`sample_buffer`](@ref), giving `X`. Under the horizon method, take `log1p` of the rows, giving `Xl`.
 4. Read `mu` and `sigma` through [`read_member`](@ref), which refits a member that did not fold over `X`, or over `Xl` under the horizon method. The mean comes from [`mean_with_count`](@ref), with the count `T_mu` that its fit states. A member that it refits also takes the panel of [`buffer_asset_panel`](@ref) and the keywords of [`sample_buffer_fit_kwargs`](@ref). These give the implied volatilities with `ivpa`, the Exogenous Series and the timestamps, when the buffer records them. The batch verb gives the same data to both members. A covariance that it refits is the [`library_covariance_estimator`](@ref) of `pe.ce`, as in the batch verb. An [`ImpliedVolatility`](@ref) has no fold, so it is such a member. Refuse a window that covers no asset with [`assert_carry_covers_an_asset`](@ref), where the batch prior refuses it. The check reads the coverage record of `state`.
 5. Under the horizon method, convert `mu` and `sigma` with [`horizon_moments`](@ref). When a moment is outside the range of its element type, warn and return the `NaN` estimate, as the batch fit does.
 6. Cut the carried rows to `pe.max_scenarios` with [`scenario_window`](@ref), and copy them into a new matrix `Xs`, because the next fold writes into the storage of the buffer.
 7. Fill `Xs` with [`scenario_fill`](@ref), and build a [`LowOrderPrior`](@ref) whose `eoc` [`scenario_moment_counts`](@ref) reads from `T_mu` and the rows before the cut, the log-returns under a horizon.
 8. Record the observations of the buffer that step 3 dropped with [`shared_series_record`](@ref), and return the prior.

# Arguments

  - `pe`: Empirical prior estimator carrying a [`PriorCarryState`](@ref).
  - `strict`: Whether a zero-filled scenario raises rather than warns. It also reaches the covariance, where a peel of a [`CoveragePolicy`](@ref) refuses under `strict` and warns otherwise.
  - `fill_labels`: The names of the factors of a [`CrossSectionalFactorPrior`](@ref) whose factor prior `pe` is, see [`FactorFillLabels`](@ref), or `nothing`. A notice of the fill names them in place of the assets. Only the fill reads it.
  - `kwargs...`: Additional keyword arguments, forwarded to the batch verb of a member that did not fold.

# Validation

  - `pe.cache` is not `nothing`. An `ArgumentError` is thrown otherwise.
  - No later step wrote over the arrays of `pe`, see [`assert_owns_arrays`](@ref). An `ArgumentError` is thrown otherwise.
  - Under `strict`, no investable column needs a fill. An `ArgumentError` is thrown otherwise.
  - The rules of [`shared_series_buffer`](@ref).
  - The rows that a plain member folded cover an asset, see [`assert_carry_covers_an_asset`](@ref). An `IsEmptyError` is thrown otherwise, as the batch prior throws over the same rows. A mask-aware member gives its estimate, which can be `NaN` at every asset.

# Returns

  - `pr::LowOrderPrior`: Result object containing asset returns, mean vector, and covariance matrix.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`PriorCarryState`](@ref)
  - [`partial_fit!`](@ref)
  - [`scenario_window`](@ref)
  - [`scenario_fill`](@ref)
  - [`horizon_moments`](@ref)
  - [`buffer_asset_panel`](@ref)
  - [`sample_buffer_fit_kwargs`](@ref)
"""
function prior(pe::EmpiricalPrior{<:Any, <:Any, Nothing, <:Any, <:Any,
                                  <:Option{<:PriorCarryState}}; strict::Bool = false,
               fill_labels::Option{<:FactorFillLabels} = nothing, kwargs...)
    state = partial_fit_cache(pe)
    assert_owns_arrays(state)
    fill_limit = resolve_fill_limit(pe.fill_limit, coverage_floor(pe))
    # A member that refits on the buffer loses the weights of the dropped observations (#1960).
    pb, buf = buffer_refit_members(pe, state.buf)
    X = sample_buffer(buf)
    pnl = buffer_asset_panel(buf)
    kw = sample_buffer_fit_kwargs(buf, pnl)
    # The batch fit over the same rows gives the `NaN` estimate here (#2503, #2604).
    msg = fit_rows_message(pb, X, pnl; kwargs...)
    if !isnothing(msg)
        pr = warned_no_asset_prior("EmpiricalPrior", msg, @log_id(),
                                   Matrix(scenario_window(pe.max_scenarios, X));
                                   x_src = pe.x_src)
        return shared_series_record(pr, state.buf)
    end
    # A raw `StatsBase` estimator has no Coverage Policy, so it peels nothing and takes no
    # `strict`.
    shared = isa(pb.ce, AbstractCovarianceEstimator) ? (; strict = strict) : (;)
    # A robust member that cannot fit the values of the rows gives the `NaN` estimate, as the
    # batch fit does (#2647).
    (mu, T_mu), sigma = try
        read_member(mean_with_count, pb.me, X, pnl; kw..., kwargs...),
        read_member(Statistics.cov, pb.ce, X, pnl;
                    batch = library_covariance_estimator(pb.ce), shared = shared, kw...,
                    kwargs...)
    catch err
        if !(isa(err, SingularFitError))
            rethrow()
        end
        pr = warned_no_asset_prior("EmpiricalPrior", err.msg, @log_id(),
                                   Matrix(scenario_window(pe.max_scenarios, X));
                                   x_src = pe.x_src)
        return shared_series_record(pr, state.buf)
    end
    assert_carry_covers_an_asset(pb.me, mu, pb.ce, sigma, state.cmsk)
    # Materialised, not viewed: the buffer's backing matrix is written and reallocated by the
    # next fold, and a Result holding a view of it would change under its holder.
    Xs = Matrix(scenario_window(pe.max_scenarios, X))
    pr = LowOrderPrior(;
                       X = scenario_fill(Xs, mu, sigma, strict, fill_limit, state.named;
                                         fill_labels = fill_labels), mu = mu, sigma = sigma,
                       eoc = scenario_moment_counts(pb, X, size(Xs, 1), T_mu; kw...,
                                                    kwargs...), x_src = pe.x_src)
    return shared_series_record(pr, state.buf)
end
function prior(pe::EmpiricalPrior{<:Any, <:Any, <:Number, <:Any, <:Any,
                                  <:Option{<:PriorCarryState}}; strict::Bool = false,
               fill_labels::Option{<:FactorFillLabels} = nothing, kwargs...)
    state = partial_fit_cache(pe)
    assert_owns_arrays(state)
    fill_limit = resolve_fill_limit(pe.fill_limit, coverage_floor(pe))
    # A member that refits on the buffer loses the weights of the dropped observations (#1960).
    pb, buf = buffer_refit_members(pe, state.buf)
    X = sample_buffer(buf)
    # The arms were folded on the log-returns, so a member that did not fold is refitted on
    # them too. The carried rows are the arithmetic ones the caller handed in.
    Xl = log1p.(X)
    pnl = buffer_asset_panel(buf)
    kw = sample_buffer_fit_kwargs(buf, pnl)
    # The batch fit over the same rows gives the `NaN` estimate here (#2503, #2604).
    msg = fit_rows_message(pb, Xl, pnl; kwargs...)
    if !isnothing(msg)
        pr = warned_no_asset_prior("EmpiricalPrior", msg, @log_id(),
                                   Matrix(scenario_window(pe.max_scenarios, X));
                                   x_src = pe.x_src, horizon = pe.horizon)
        return shared_series_record(pr, state.buf)
    end
    # A raw `StatsBase` estimator has no Coverage Policy, so it peels nothing and takes no
    # `strict`.
    shared = isa(pb.ce, AbstractCovarianceEstimator) ? (; strict = strict) : (;)
    # A robust member that cannot fit the values of the rows gives the `NaN` estimate, as the
    # batch fit does (#2647).
    (mu, sigma), T_mu = try
        mu_log, T_log = read_member(mean_with_count, pb.me, Xl, pnl; kw..., kwargs...)
        sigma_log = read_member(Statistics.cov, pb.ce, Xl, pnl;
                                batch = library_covariance_estimator(pb.ce),
                                shared = shared, kw..., kwargs...)
        horizon_moments(mu_log, sigma_log, pe.horizon), T_log
    catch err
        if !(isa(err, SingularFitError))
            rethrow()
        end
        pr = warned_no_asset_prior("EmpiricalPrior", err.msg, @log_id(),
                                   Matrix(scenario_window(pe.max_scenarios, X));
                                   x_src = pe.x_src, horizon = pe.horizon)
        return shared_series_record(pr, state.buf)
    end
    assert_carry_covers_an_asset(pb.me, mu, pb.ce, sigma, state.cmsk)
    Xs = Matrix(scenario_window(pe.max_scenarios, X))
    pr = LowOrderPrior(;
                       X = scenario_fill(Xs, mu, sigma, strict, fill_limit, state.named;
                                         fill_labels = fill_labels), mu = mu, sigma = sigma,
                       eoc = scenario_moment_counts(pb, Xl, size(Xs, 1), T_mu; kw...,
                                                    kwargs...), x_src = pe.x_src,
                       horizon = pe.horizon)
    return shared_series_record(pr, state.buf)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answers whether the read of a folded member refuses rows that cover no asset, as its batch fit refuses them.

A plain member fits the Coverage Universe of its window, and [`coverage_sentinel`](@ref) refuses a window that covers no asset. A mask-aware member, by [`reads_active_mask`](@ref), reads the whole window. Its batch fit gives `NaN` at an asset that it cannot answer and refuses no window, so its read refuses none either. An example is a day on which no asset is listed. An exponentially weighted mean then starts again at each asset, and its estimate is `NaN` until its warm-up ends.

A member that did not fold gives the answer `false`, because the read runs its batch verb, and that verb refuses the window itself.

# Arguments

  - `est`: A member of a prior, or `nothing`.

# Returns

  - `refuses::Bool`: `true` for a plain member that folded.

# Related

  - [`reads_active_mask`](@ref)
  - [`supports_partial_fit`](@ref)
  - [`assert_carry_covers_an_asset`](@ref)
  - [`assert_comoments_cover_an_asset`](@ref)
"""
function refuses_empty_coverage(est)::Bool
    return supports_partial_fit(est) && !reads_active_mask(est)
end
function refuses_empty_coverage(::Nothing)::Bool
    return false
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses the moments that a carry read gives over a window that covers no asset, where the batch prior refuses that window.

A batch fit reduces each plain statistic to the Coverage Universe of its window, and [`coverage_sentinel`](@ref) refuses a window that covers no asset. A member that folds has no reduction. Its estimate is `NaN` at an asset outside the Coverage Universe of the rows that it folded. A window that covers no asset then gives a mean or a covariance with no finite entry. The batch fit of a mask-aware member refuses no window, so the function refuses the estimate of a plain member alone, see [`refuses_empty_coverage`](@ref).

An estimate with no finite entry does not show that the window covers no asset. A plain covariance of one row gives `NaN` at every asset of a covered window. The batch prior over those rows returns that estimate and raises nothing. The function then reads `cmsk`, the Coverage Universe of every row that the members folded, which the [`PriorCarryState`](@ref) records. It refuses only a window that covers no asset.

The record reads the rows as the members read them, the log-returns under a horizon included. The batch fit over the folded rows reads them in the same form.

For such a window, this function raises the refusal of the batch fit. The call with no data then meets the error of the batch prior over the same rows. [`batch_from_state`](@ref) catches the refusal and gives the prior to the solve to refit. A solve over such a window then fails as a batch solve fails. A member that refits meets the refusal in its own verb.

For a plain member, the check stops at the first finite entry of `mu` or of the diagonal of `sigma`. An estimate that covers an asset costs nothing. The function reads the record only for an estimate with no finite entry.

# Arguments

  - `me`: The expected returns estimator of the prior.
  - `mu`: The expected returns of the read.
  - `ce`: The covariance estimator of the prior.
  - `sigma`: The covariance of the read.
  - `cmsk`: The Coverage Universe of every row that the members folded, see [`fold_coverage`](@ref).

# Validation

  - When the estimate of a plain member, `mu` or the diagonal of `sigma`, holds no finite entry, `cmsk` holds a `true`. [`coverage_sentinel`](@ref) throws its `IsEmptyError` otherwise.

# Returns

  - `nothing`.

# Related

  - [`prior`](@ref)
  - [`refuses_empty_coverage`](@ref)
  - [`coverage_sentinel`](@ref)
  - [`fold_coverage`](@ref)
  - [`PriorCarryState`](@ref)
  - [`batch_from_state`](@ref)
"""
function assert_carry_covers_an_asset(me, mu::VecNum, ce, sigma::MatNum,
                                      cmsk::BitVector)::Nothing
    if (refuses_empty_coverage(me) && !any(isfinite, mu)) ||
       (refuses_empty_coverage(ce) && !any(i -> isfinite(sigma[i, i]), axes(sigma, 1)))
        coverage_sentinel(cmsk)
    end
    return nothing
end
"""
    fold_coverage(cmsk::BitVector, flags::BitVector) -> BitVector
    fold_coverage(cmsk::BitVector, X::MatNum, amsk::Option{<:AbstractMatrix{<:Bool}},
                  gaps::Option{<:AbstractVector{Bool}}) -> BitVector
    fold_coverage(cmsk::BitVector, buf::SampleBufferState) -> BitVector
    fold_coverage(state::PriorCarryState, X::MatNum; dims::Int = 1,
                  amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                  gaps::Option{<:AbstractVector{Bool}} = nothing, kwargs...) -> PriorCarryState
    fold_coverage(state::PriorCarryState, x::VecNum;
                  amsk::Option{<:AbstractVector{<:Bool}} = nothing,
                  kwargs...) -> PriorCarryState

Joins the Coverage Universe of new observations to the coverage record of a [`PriorCarryState`](@ref).

The record `cmsk` is `true` at each asset that every folded row covers, by the rule of [`coverage_flags`](@ref). That rule asks for a finite return and an active row at every row of the window. An asset is then in the Coverage Universe of two blocks when each block covers it. The join of two records is their elementwise `&`. One flag for each asset holds all that the rule reads, and a count of the covered rows adds nothing. The record is empty before the first fold, and an empty record joins as the identity.

The forms of [`coverage_flags`](@ref) reach the record as follows:

  - With no Asset Panel, or a panel with no mask, the rule is finiteness alone. The fold receives no `amsk`.
  - With a mask or a time-varying Asset Panel, the fold receives the active mask of the rows as `amsk`. [`fold_prior_step`](@ref) gives it from `rd.pnl`. The buffer method reads the mask that the buffer keeps.
  - With implied volatilities, the record leaves the surface out. No member that folds reads it. A member that reads it, such as an [`ImpliedVolatility`](@ref), refits over the carried rows and refuses an empty window in its own verb.

A row with a mark in `gaps` is a Shared Series gap. The members never fold it, so the record leaves it out too.

# Algorithm

 1. Orient `X` and `amsk` to `observations × assets` with [`dims_oriented`](@ref). Take one observation and its mask as a one-row block with [`observation_row`](@ref).
 2. Keep the rows with no mark in `gaps`, and flag the assets that they cover with [`coverage_flags`](@ref).
 3. Join the flags to the record: an empty side gives a copy of the other side, and two records give their elementwise `&`.
 4. The buffer method reads the rows of [`sample_buffer`](@ref), and the active mask and the marks of the buffer. It then runs steps 2 and 3.

# Arguments

  - `cmsk`: The record before the fold.
  - `flags`: The Coverage Universe of the new observations.
  - $(arg_dict[:X])
  - `x`: One observation, with one entry per asset.
  - `amsk`, `amsk`: The active mask of the observations, or `nothing`.
  - `gaps`: One mark for each observation, `true` at an observation with a Shared Series gap, or `nothing`.
  - `buf`: The buffer whose rows the record reads.
  - `state`: The carry state whose record the fold joins.
  - $(arg_dict[:dims])
  - `kwargs...`: The other keyword arguments of the fold of the state. The record reads none of them.

# Validation

  - $(val_dict[:dims])
  - Two records that are not empty describe the same number of assets. A `DimensionMismatch` is thrown otherwise.
  - The rules of [`coverage_flags`](@ref) hold for `X` and the active mask.

# Returns

  - `cmsk::BitVector`: The record after the fold, for a record.
  - `state::PriorCarryState`: The state with the record after the fold, for a state.

# Related

  - [`PriorCarryState`](@ref)
  - [`coverage_flags`](@ref)
  - [`assert_carry_covers_an_asset`](@ref)
  - [`partial_fit!`](@ref)
"""
function fold_coverage(cmsk::BitVector, flags::BitVector)::BitVector
    if isempty(cmsk)
        return copy(flags)
    elseif isempty(flags)
        return copy(cmsk)
    end
    return cmsk .& flags
end
function fold_coverage(cmsk::BitVector, X::MatNum, amsk::Option{<:AbstractMatrix{<:Bool}},
                       gaps::Option{<:AbstractVector{Bool}})::BitVector
    rows = isnothing(gaps) ? axes(X, 1) : findall(!, gaps)
    return fold_coverage(cmsk,
                         coverage_flags(view(X, rows, :), buffer_rows_view(amsk, rows);
                                        dims = 1))
end
function fold_coverage(cmsk::BitVector, buf::SampleBufferState)::BitVector
    rows = (buf.off + 1):(buf.off + buf.n)
    return fold_coverage(cmsk, sample_buffer(buf), buffer_rows_view(buf.A, rows),
                         buffer_gap_marks(buf))
end
function fold_coverage(state::PriorCarryState, X::MatNum; dims::Int = 1,
                       amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                       gaps::Option{<:AbstractVector{Bool}} = nothing,
                       kwargs...)::PriorCarryState
    Xo, Ao = dims_oriented(dims, X, amsk)
    return PriorCarryState(state.buf, state.named, fold_coverage(state.cmsk, Xo, Ao, gaps),
                           state.spare, state.lease)
end
function fold_coverage(state::PriorCarryState, x::VecNum;
                       amsk::Option{<:AbstractVector{<:Bool}} = nothing,
                       kwargs...)::PriorCarryState
    return fold_coverage(state, observation_row(x); amsk = observation_row(amsk))
end
"""
    reads_estimation_mask(est) -> false
    reads_estimation_mask(ests::AbstractVector) -> Bool
    reads_estimation_mask(w::VecNum) -> false
    reads_estimation_mask(p::Pair) -> Bool
    reads_estimation_mask(ests::Union{Tuple, NamedTuple, AbstractDict}) -> Bool
    reads_estimation_mask(td::TimeDependent) -> Bool
    reads_estimation_mask(data::Union{UniverseSets, Solver, DictStrNum,
                                      AbstractVector{<:PairStrNum},
                                      AbstractVector{<:Union{AbstractString, Symbol,
                                                             Expr}}}) -> false
    reads_estimation_mask(ps::PipelineStep) -> Bool
    reads_estimation_mask(p::Pipeline) -> Bool
    reads_estimation_mask(est::Union{AbstractEstimator, AbstractAlgorithm,
                                     StatsBase.CovarianceEstimator}) -> Bool
    reads_estimation_mask(ce::Union{RegimeAdjustedExpWeightedVariance,
                                    RegimeAdjustedExpWeightedCovariance}) -> true
    reads_estimation_mask(pe::CrossSectionalFactorPrior) -> true
    reads_estimation_mask(de::Union{ExpWeightedResidualVolatility, ExpWeightedBeta,
                                    ExpWeightedMacroSensitivity,
                                    ExpWeightedDownsideBeta}) -> true

Answer whether the fit of an estimator reads the estimation mask of its Asset Panel, from its estimator tree.

Most estimators read the active mask alone. The regime-adjusted estimators and a [`CrossSectionalFactorPrior`](@ref) read the estimation mask too. A Descriptor that reads the market return is also a reader, because [`market_return_series`](@ref) takes its mean over the estimation universe. The carry of an [`EmpiricalPrior`](@ref) records the mask when a member that the call with no data fits again answers `true`, see [`records_estimation_mask`](@ref). The step of an optimiser asks the question of the optimisers that it holds, see [`members_read_estimation_mask`](@ref). The step of a [`Pipeline`](@ref) asks it of the steps that do not own the rows, see [`steps_read_estimation_mask`](@ref).

A [`TimeDependent`](@ref) schedule with a vector answers for each entry and for its `default`, so the answer is the same at each fold. A schedule with a function answers `true`, because no code can find out which estimator the function gives. A record then costs one stored mask, and an unrecorded mask can give a wrong estimation universe with no message.

A [`Pipeline`](@ref) answers for each of its steps, at each depth. A callable [`PipelineStep`](@ref) answers `true`, because it gets the whole [`PipelineContext`](@ref), and no code can find out which field it reads.

Every other estimator answers for its fields with [`any_member`](@ref). A vector, a tuple, a named tuple or a dictionary answers for its values, and a Pair for its value. The grid `p` of a [`WeightMassScorer`](@ref) can be such a dictionary. The answer can be `true` for a member that no fit gives the mask, such as an estimator inside the mean of a co-moment. A record then costs its bytes and changes no result.

A [`UniverseSets`](@ref), a [`Solver`](@ref), a map from names to numbers and a vector of names or expressions hold data, and no estimator. The answer is `false` with no walk, so the cost of a step does not grow with the number of names in them. An estimator of your own that reads the estimation mask must define a method that answers `true`.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any value that is not an estimator or an algorithm: `false`.
 2. A vector of numbers: `false`. Any other vector, a tuple, a named tuple or a dictionary: `true` when one of its values answers `true`. A Pair: the answer of its value.
 3. A [`UniverseSets`](@ref), a [`Solver`](@ref), a map from names to numbers, or a vector of names or expressions: `false`.
 4. A regime-adjusted estimator, a [`CrossSectionalFactorPrior`](@ref) or a Descriptor that reads the market return: `true`.
 5. A schedule: `true` when its `val` is not a vector. Otherwise `true` when an entry of `val` or its `default` answers `true`.
 6. A [`PipelineStep`](@ref): `true` when it holds a function. Otherwise the answer of the estimator that it holds.
 7. A [`Pipeline`](@ref): `true` when one of its steps answers `true`.
 8. Any other estimator or algorithm: `true` when one of its fields answers `true`.

# Arguments

  - `est`, `ce`, `pe`, `de`: An estimator of the tree, or one field of an estimator.
  - `ests`: A vector, a tuple, a named tuple or a dictionary of estimators.
  - `w`: A vector of numbers.
  - `p`: A Pair that holds an estimator, such as a member of a factor list, or a Pipeline.
  - `data`: A field of an estimator that holds data, such as asset sets, a solver or a map of bounds.
  - `ps`: A step of a Pipeline.
  - `td`: A schedule in a field of an estimator.

# Returns

  - `reads::Bool`: `true` when the tree holds a member that reads the estimation mask, or a schedule that can give one.

# Related

  - [`records_estimation_mask`](@ref)
  - [`reads_panel_fields`](@ref)
  - [`fold_mask_keywords`](@ref)
  - [`any_member`](@ref)
"""
function reads_estimation_mask(::Any)::Bool
    return false
end
function reads_estimation_mask(ests::AbstractVector)::Bool
    return any(reads_estimation_mask, ests)
end
function reads_estimation_mask(::VecNum)::Bool
    return false
end
function reads_estimation_mask(::Union{UniverseSets, Solver, DictStrNum,
                                       AbstractVector{<:PairStrNum},
                                       AbstractVector{<:Union{AbstractString, Symbol, Expr}}})::Bool
    return false
end
function reads_estimation_mask(p::Pair)::Bool
    return reads_estimation_mask(last(p))
end
function reads_estimation_mask(ests::Union{Tuple, NamedTuple, AbstractDict})::Bool
    return any(reads_estimation_mask, values(ests))
end
function reads_estimation_mask(est::Union{AbstractEstimator, AbstractAlgorithm,
                                          StatsBase.CovarianceEstimator})::Bool
    return any_member(reads_estimation_mask, est)
end
function reads_estimation_mask(td::TimeDependent)::Bool
    return !isa(td.val, AbstractVector) ||
           reads_estimation_mask(td.val) ||
           reads_estimation_mask(td.default)
end
function reads_estimation_mask(::Union{RegimeAdjustedExpWeightedVariance,
                                       RegimeAdjustedExpWeightedCovariance,
                                       CrossSectionalFactorPrior,
                                       ExpWeightedResidualVolatility, ExpWeightedBeta,
                                       ExpWeightedMacroSensitivity,
                                       ExpWeightedDownsideBeta})::Bool
    return true
end
"""
    records_estimation_mask(pe::AbstractPriorEstimator) -> true
    records_estimation_mask(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior}) -> Bool
    records_estimation_mask(pe::EmpiricalPrior) -> Bool
    records_estimation_mask(record::Nothing, pe::EmpiricalPrior) -> Bool
    records_estimation_mask(record::RecordEstimationMask, pe::EmpiricalPrior) -> true

Answer whether the online step of a prior records the estimation mask of its Asset Panel.

A prior under [`Online`](@ref) and the carry of a [`CrossSectionalFactorPrior`](@ref) record both masks at each step. The carry of an [`EmpiricalPrior`](@ref) follows its field `mask_record`, so a plain prior stores one mask. The step of an optimiser asks the question before it folds. [`pin_mask_record`](@ref) turns the record on when an optimiser that the head holds reads the mask.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: `true`.
 2. A prior that forwards its fold: the answer of the prior that it embeds.
 3. An [`EmpiricalPrior`](@ref) with a [`SampleBufferState`](@ref): `true`, because [`Online`](@ref) gave it the buffer, which records both masks. Otherwise the answer of its `mask_record`.
 4. `mask_record` is `nothing`: `true` when [`reads_panel_fields`](@ref) answers `true` for the prior, or [`refit_reads_estimation_mask`](@ref) answers `true` for `me` or `ce`. A member that folds keeps what it read, so the carry stores no mask for it.
 5. `mask_record` is [`RecordEstimationMask`](@ref): `true`.

# Arguments

  - `record`: The rule in the field `mask_record`, or `nothing`.
  - `pe`: The prior.

# Returns

  - `records::Bool`: `true` when the step records the estimation mask.

# Related

  - [`AbstractMaskRecord`](@ref)
  - [`reads_estimation_mask`](@ref)
  - [`carry_step_kwargs`](@ref)
"""
function records_estimation_mask(::AbstractPriorEstimator)::Bool
    return true
end
function records_estimation_mask(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})::Bool
    return records_estimation_mask(pe.pe)
end
function records_estimation_mask(pe::EmpiricalPrior)::Bool
    return isa(pe.cache, SampleBufferState) || records_estimation_mask(pe.mask_record, pe)
end
function records_estimation_mask(::Nothing, pe::EmpiricalPrior)::Bool
    return reads_panel_fields(pe) || any(refit_reads_estimation_mask, (pe.me, pe.ce))
end
function records_estimation_mask(::RecordEstimationMask, ::EmpiricalPrior)::Bool
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answer whether the call with no data fits a member of a carry over the estimation mask of the carried rows.

A member that folds reads the mask at the step and keeps it in its own state, so the carry records nothing for it.

# Arguments

  - `est`: The member of the prior.

# Returns

  - `reads::Bool`: `true` when `est` does not fold and reads the estimation mask.

# Related

  - [`records_estimation_mask`](@ref)
  - [`reads_estimation_mask`](@ref)
  - [`supports_partial_fit`](@ref)
"""
function refit_reads_estimation_mask(est)::Bool
    return !supports_partial_fit(est) && reads_estimation_mask(est)
end
"""
    pin_mask_record(pe) -> typeof(pe)
    pin_mask_record(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})
    pin_mask_record(pe::EmpiricalPrior) -> EmpiricalPrior

Return a prior whose online step records the estimation mask of its Asset Panel.

The step of an optimiser calls it when an optimiser that the head holds, such as its fallback, reads the mask. The rebuilt returns data then has the mask that the batch call reads. The rule stays in the prior after the step, as the choice of a [`PinnedChoice`](@ref) does.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other prior: return `pe`. Its step records both masks, or it takes no step.
 2. A prior that forwards its fold: rebuild it around the pinned prior that it embeds.
 3. An [`EmpiricalPrior`](@ref): return `pe` when [`records_estimation_mask`](@ref) answers `true`. Otherwise rebuild it with [`RecordEstimationMask`](@ref) in `mask_record`.

# Arguments

  - `pe`: The prior of an optimiser, before the step.

# Returns

  - `pe`: The prior that the step folds.

# Related

  - [`records_estimation_mask`](@ref)
  - [`members_read_estimation_mask`](@ref)
  - [`RecordEstimationMask`](@ref)
"""
function pin_mask_record(pe)
    return pe
end
function pin_mask_record(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})
    return rebuild_struct(pe, (; pe = pin_mask_record(pe.pe)))
end
function pin_mask_record(pe::EmpiricalPrior)
    return if records_estimation_mask(pe)
        pe
    else
        rebuild_struct(pe, (; mask_record = RecordEstimationMask()))
    end
end
"""
    carry_step_kwargs(pe::EmpiricalPrior, pnl::Nothing) -> NamedTuple
    carry_step_kwargs(pe::EmpiricalPrior, pnl::AssetPanel{<:Any, Nothing, Nothing}) -> NamedTuple
    carry_step_kwargs(pe::EmpiricalPrior, pnl::AssetPanel) -> NamedTuple

Reads the parts of an Asset Panel that an [`EmpiricalPrior`](@ref) records at a step, and refuses a Panel Field that it does not read.

The carry state records the Panel Fields when the `me` or the `ce` of the prior reads them, as [`reads_panel_fields`](@ref) answers. [`step_panel_fields`](@ref) refuses a Panel Field for any other prior. The step reads the estimation mask when a member of the prior reads it, or when the carry state records it. The carry state records it when [`records_estimation_mask`](@ref) answers `true`, see [`carry_record_kwargs`](@ref). For a plain prior it records the active mask alone, and the step costs no byte more.

# Algorithm

The method that Julia selects is the algorithm.

 1. `pnl` is `nothing` or static: return an empty `NamedTuple`.
 2. `pnl` is time-varying: ask [`step_panel_fields`](@ref) whether the carry records the Panel Fields. When it does, return `emsk = pnl.emsk` and `panel_fields = pnl.pf`. A buffer that records the fields records both masks. Otherwise return `emsk = pnl.emsk` when [`reads_estimation_mask`](@ref) or [`records_estimation_mask`](@ref) answers `true`. When both answer `false`, return an empty `NamedTuple`.

# Arguments

  - `pe`: Empirical prior estimator that folds the step into its carry state.
  - `pnl`: The Asset Panel of the step, or `nothing`.

# Validation

  - The rules of [`step_panel_fields`](@ref).

# Returns

  - `kwargs::NamedTuple`: The estimation mask and the Panel Fields, or no keyword.

# Related

  - [`fold_carry_block`](@ref)
  - [`refit_step_kwargs`](@ref)
  - [`step_panel_fields`](@ref)
  - [`records_estimation_mask`](@ref)
  - [`carry_record_kwargs`](@ref)
"""
function carry_step_kwargs(::EmpiricalPrior, ::Nothing)
    return (;)
end
function carry_step_kwargs(::EmpiricalPrior, ::AssetPanel{<:Any, Nothing, Nothing})
    return (;)
end
function carry_step_kwargs(pe::EmpiricalPrior, pnl::AssetPanel)
    if step_panel_fields(pe, pnl, "the carry of `EmpiricalPrior`")
        return (; emsk = pnl.emsk, panel_fields = pnl.pf)
    end
    return if reads_estimation_mask(pe) || records_estimation_mask(pe)
        (; emsk = pnl.emsk)
    else
        (;)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Give the parts of a step that the carry state of an [`EmpiricalPrior`](@ref) records.

A covariance that folds reads the estimation mask of the step, and no later call reads it again. The carry state drops the mask unless [`records_estimation_mask`](@ref) answers `true`.

# Arguments

  - `pe`: The prior that carries its rows.
  - `rows`: The parts of the step, see [`fold_carry_block`](@ref), or the keywords of a step of one observation.

# Returns

  - `rows::NamedTuple`: `rows`, without `emsk` when the carry does not record it.

# Related

  - [`fold_carry_block`](@ref)
  - [`carry_step_kwargs`](@ref)
  - [`records_estimation_mask`](@ref)
"""
function carry_record_kwargs(pe::EmpiricalPrior, rows::NamedTuple)
    return if haskey(rows, :emsk) && !records_estimation_mask(pe)
        Base.structdiff(rows, NamedTuple{(:emsk,)})
    else
        rows
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Give the estimation mask that a step of a carry holds as the keyword that the members fold with.

# Arguments

  - `rows`: The parts of the step, see [`fold_carry_block`](@ref).

# Returns

  - `kwargs::NamedTuple`: `emsk` when `rows` holds one, or no keyword.

# Related

  - [`fold_carry_block`](@ref)
  - [`fold_carry_members`](@ref)
"""
function member_estimation_kwargs(rows::NamedTuple)
    return haskey(rows, :emsk) ? (; emsk = rows.emsk) : (;)
end
"""
    fold_carry_members(pe::EmpiricalPrior, cache::PriorCarryState, X::VecNum_MatNum,
                       rd::Option{<:ReturnsResult}, gaps::Option{<:AbstractVector{Bool}},
                       rows::NamedTuple; kwargs...) -> EmpiricalPrior

Folds observations into the two members of an [`EmpiricalPrior`](@ref) that carries its rows.

Each step of the carry folds `pe.me` and `pe.ce` on the same observations, so the four methods of the carry fold them here. The first step of the carry also refuses a member that holds a state. The carried rows start empty, and that member reads rows that they do not hold.

A covariance gets the masks that its batch fit reads, which [`fold_mask_keywords`](@ref) gives.

# Algorithm

 1. Refuse a member that holds a state at the first step, when `pe.cache` is `nothing`, with [`assert_cold_carry_entry`](@ref). Refuse a rule that the step cannot keep with [`assert_carry_members`](@ref).
 2. Fold `pe.me` through [`fold_step_member`](@ref). It takes `X` with no estimation mask, and it folds the returns data of the step into a prior that a [`PriorExpectedReturns`](@ref) holds under [`FoldOnStep`](@ref).
 3. Fold `pe.ce` with `X` through [`fold_member`](@ref). When the step gives an estimation mask, the masks are those of [`fold_mask_keywords`](@ref). Both folds write into the Spare State of `pe.cache`, which [`carry_spare`](@ref) reads, and into no array of `pe.me` or `pe.ce`.
 4. Record the members from before the step as the Spare State of `cache`, with [`carry_spare`](@ref), and give each new member its lease, with [`carry_lease`](@ref).
 5. Return the estimator with both members and its `cache` field rebound.

# Arguments

  - `pe`: Empirical prior estimator that carries its rows.
  - `cache`: The carry state after the step appended its rows, with the leases of the members of `pe`. [`fold_carry`](@ref) gives it.
  - `X`: The observations that the members fold, one observation as a vector or one per row of a matrix.
  - `rd`: The returns data of the step, or `nothing` for the matrix form of the step.
  - `gaps`: One mark for each observation of `rd` and of `rows`, `true` at an observation with a Shared Series gap, or `nothing`. `X` holds no marked observation.
  - `rows`: The parts of the step that a plain member does not fold, see [`fold_carry_block`](@ref).
  - `kwargs...`: Additional keyword arguments, forwarded to the two folds.

# Validation

  - The rules of [`assert_cold_carry_entry`](@ref) and of [`assert_carry_members`](@ref).
  - Every condition that the fold of `pe.me` or `pe.ce` checks.

# Returns

  - `pe`: The estimator, with its two members folded and its `cache` field rebound.

# Related

  - [`fold_step_member`](@ref)
  - [`fold_member`](@ref)
  - [`carry_spare`](@ref)
  - [`carry_lease`](@ref)
  - [`fold_mask_keywords`](@ref)
  - [`assert_cold_carry_entry`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
function fold_carry_members(pe::EmpiricalPrior, cache::PriorCarryState, X::VecNum_MatNum,
                            rd::Option{<:ReturnsResult},
                            gaps::Option{<:AbstractVector{Bool}}, rows::NamedTuple;
                            kwargs...)
    assert_cold_carry_entry(pe, pe.cache, "EmpiricalPrior")
    assert_carry_members(pe, pe.cache)
    kw = values(kwargs)
    kwc = if haskey(kw, :emsk)
        (; Base.structdiff(kw, NamedTuple{(:emsk,)})...,
         fold_mask_keywords(pe.ce, get(kw, :amsk, nothing), kw.emsk)...)
    else
        kw
    end
    spare_me = carry_spare(pe.cache, pe.me, 1)
    spare_ce = carry_spare(pe.cache, pe.ce, 2)
    me = fold_step_member(pe.me, spare_me, rd, gaps, rows, X; kw...)
    ce = fold_member(pe.ce, spare_ce, X; kwc...)
    lease = (carry_lease(me, pe.me, cache.lease[1], spare_me),
             carry_lease(ce, pe.ce, cache.lease[2], spare_ce))
    cache = PriorCarryState(cache.buf, cache.named, cache.cmsk, carry_spare(cache, pe),
                            lease)
    return rebuild_struct(pe, (; me = me, ce = ce, cache = cache))
end
"""
    partial_fit!(pe::BlackLittermanPrior, X, F = nothing; kwargs...)

Folds observations into a [`BlackLittermanPrior`](@ref) by forwarding them to its embedded prior.

The estimator keeps no buffer, for the reason that [`HighOrderPriorEstimator`](@ref) keeps none. It returns [`forward_prior`](@ref) of the result of its embedded prior, so the rows it needs are one level down. The factor observations go down with the rows, as the batch verb passes `F` down. The views are configuration, and they fold nothing.

# Arguments

  - `pe`: Black-Litterman prior estimator.
  - `X`: Observations to fold, a matrix of rows or one observation.
  - `F`: The factor observations beside `X`, or `nothing`. The method forwards them to the embedded prior.
  - `kwargs...`: Additional keyword arguments, forwarded to the embedded prior.

# Validation

  - `pe.pe` folds. The embedded prior refuses the fold otherwise, with an error that names the wrapper that gives it a buffer.

# Returns

  - `pe`: The estimator, with its embedded prior folded.

# Related

  - [`BlackLittermanPrior`](@ref)
  - [`prior`](@ref)
  - [`bl_posterior`](@ref)
"""
function partial_fit!(pe::BlackLittermanPrior, X::VecNum_MatNum,
                      F::Option{<:VecNum_MatNum} = nothing; kwargs...)
    return rebuild_struct(pe, (; pe = partial_fit!(pe.pe, X, F; kwargs...)))
end
"""
    prior(pe::BlackLittermanPrior; strict::Bool = false, kwargs...)

Reads a [`BlackLittermanPrior`](@ref) out of its fold, with no data matrix.

The embedded prior answers first, and [`bl_posterior`](@ref) is the body of the batch method, unchanged. That body reads every number from the result and none from a returns matrix. These numbers are the number of observations behind `tau`, the asset axis, and the matrix that the processing runs over. So the fold and the batch fit run one body.

# Mathematical definition

```math
\\begin{align}
\\mathcal{P}_T &= \\mathcal{P}(\\mathbf{X})\\,.
\\end{align}
```

Where:

  - $(math_dict[:P_fold_prior])
  - $(math_dict[:P_batch_prior])
  - $(math_dict[:X_returns])

# Algorithm

 1. Set each [`TimeDependent`](@ref) schedule that a fold loop did not resolve to its value outside every fold loop, with [`reset_time_dependent_fit`](@ref). Then read the embedded result `prior_model` out of `pe.pe` with [`prior`](@ref), passing `strict`.
 2. Check the asset axis of the views against `prior_model.X` with [`assert_bl_views_axis`](@ref).
 3. Compute the posterior with [`bl_posterior`](@ref), and return it.

# Arguments

  - `pe`: Black-Litterman prior estimator whose embedded prior carries a state.
  - `strict`: Whether an unresolved view raises rather than warns.
  - `kwargs...`: Additional keyword arguments, forwarded to the embedded prior and the processing.

# Validation

  - Every condition that `prior(pe.pe)` with no data checks.
  - The views of a [`LinearConstraintEstimator`](@ref) name one entry per asset of `prior_model.X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `pr::AbstractPriorResult`: The embedded result with its two moments replaced by the posteriors.

# Related

  - [`BlackLittermanPrior`](@ref)
  - [`bl_posterior`](@ref)
  - [`assert_bl_views_axis`](@ref)
  - [`partial_fit!`](@ref)
"""
function prior(pe::BlackLittermanPrior; strict::Bool = false, kwargs...)
    pe = reset_time_dependent_fit(pe)
    prior_model = prior(pe.pe; strict = strict, kwargs...)
    assert_bl_views_axis(pe, prior_model.X)
    return stamp_returns_source(bl_posterior(pe, prior_model, strict; kwargs...), pe)
end
"""
    update_online_estimator(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})

Resolves the [`Online`](@ref) declarations under the prior that a wrapping prior embeds, at warm-up.

The generic method scans the fields of the wrapping prior alone, and a wrapping prior holds its embedded prior in its own `pe` field, so the wrapping prior defines the recursion itself. `HighOrderPriorEstimator(; pe = BlackLittermanPrior(; pe = Online(EmpiricalPrior()), ...))` resolves through this method. The generic scan of the own fields of the wrapping prior finds no wrapper there, because `pe` holds a plain prior, so the generic method would leave the wrapper two levels down unseeded. A wrapper in the own `pe` of the wrapping prior, as in `HighOrderPriorEstimator(; pe = Online(EmpiricalPrior()))`, is seeded the same way, because the recursion meets it at the first level. The generic method still scans the co-moments of a [`HighOrderPriorEstimator`](@ref).

# Algorithm

 1. Resolve every field that [`online_fields`](@ref) names with [`update_online_estimator`](@ref), giving `repl`.
 2. Resolve `pe.pe` with [`update_online_estimator`](@ref), which recurses through a wrapping prior.
 3. Rebuild the prior from `repl` and the resolved `pe.pe`, the second taking precedence for `pe`, and return it.

# Arguments

  - `pe`: The wrapping prior.

# Returns

  - `pe`: The prior, with every wrapper under its embedded prior resolved.

# Related

  - [`update_online_estimator`](@ref)
  - [`Online`](@ref)
"""
function update_online_estimator(pe::Union{HighOrderPriorEstimator, BlackLittermanPrior})
    fns = online_fields(pe)
    repl = NamedTuple{fns}(map(f -> update_online_estimator(getfield(pe, f)), fns))
    return rebuild_struct(pe, merge(repl, (; pe = update_online_estimator(pe.pe))))
end
"""
    pin_buffer_choice(pe::AbstractPriorEstimator)

Applies the Choice Rule of each fit in the tree of a prior over the rows that the prior stores, after an online step.

The matrix form of [`partial_fit!`](@ref) and [`fold_prior_step`](@ref) call it when the prior refits. The step of an [`EmpiricalPrior`](@ref) that folds its members calls it too. The call with no data then fits a prior in `me` over the stored rows. It gives [`pin_prior_choice`](@ref) the data that the call with no data, [`buffer_prior`](@ref), gives the batch verb: the rows that a fit keeps, which [`shared_series_buffer`](@ref) answers, the panel of [`sample_buffer_panel`](@ref), and the keywords of [`sample_buffer_fit_kwargs`](@ref). So a prior in the tree that reads a Panel Field, a mask or the Exogenous Series pins the choice of the batch fit over the same rows.

A fixed weight vector in the tree, such as the `weights` of the target of a regression, holds one entry for each observation of the buffer. When the buffer marks an observation for a Shared Series gap, the fit drops it, and the weight of the observation must drop too, as [`observed_weights`](@ref) states. So the function pins a copy of `pe` cut at the kept observations, with [`shared_series_buffer_fit`](@ref). The step keeps its estimator for every later step, and a later buffer marks other observations, so the cut copy must not be the estimator that the step returns. [`adopt_pinned_choice`](@ref) writes the pinned choice of the copy into `pe`, and `pe` keeps its weights at the full length of the buffer.

# Algorithm

 1. Return `pe` when [`pending_choice`](@ref) of `pe` is `false`, or when [`buffer_fits_none`](@ref) of the stored rows, [`returns_buffer`](@ref) of `pe.cache`, is `true`. The step then copies no row.
 2. Read the estimator and the rows that a fit keeps with [`shared_series_buffer_fit`](@ref), giving `cut` and `fit`. `cut` is `pe` when the buffer marks no observation.
 3. Read the panel of `fit` with [`sample_buffer_panel`](@ref), and the keywords of `fit` with [`sample_buffer_fit_kwargs`](@ref).
 4. Apply [`pin_prior_choice`](@ref) to `cut` over the returns and the factor returns of `fit`, with no weights, the panel and the keywords, giving `pinned`.
 5. Return `pinned` when `cut` is `pe`. Otherwise write the choice of `pinned` into `pe` with [`adopt_pinned_choice`](@ref).

# Arguments

  - `pe`: The prior after the fold, whose `cache` holds a [`SampleBufferState`](@ref) or a [`PriorCarryState`](@ref).

# Validation

  - The rules of [`pin_prior_choice`](@ref).

# Returns

  - `pe::AbstractPriorEstimator`: The prior that the step returns.

# Related

  - [`pin_prior_choice`](@ref)
  - [`fold_prior_step`](@ref)
  - [`partial_fit!`](@ref)
  - [`buffer_prior`](@ref)
  - [`sample_buffer_fit_kwargs`](@ref)
  - [`pending_choice`](@ref)
"""
function pin_buffer_choice(pe::AbstractPriorEstimator)
    if !pending_choice(pe)
        return pe
    end
    state = returns_buffer(pe.cache)
    if buffer_fits_none(state)
        return pe
    end
    cut, fit = shared_series_buffer_fit(pe, state)
    pnl = sample_buffer_panel(fit)
    pinned = pin_prior_choice(cut, sample_buffer(fit), factor_buffer(fit), nothing, pnl;
                              sample_buffer_fit_kwargs(fit, pnl)...)
    return cut === pe ? pinned : adopt_pinned_choice(pe, pinned)
end
"""
    pin_prior_choice(est::Union{Nothing, AbstractEstimator}, X, F, w = nothing,
                     pnl = nothing; kwargs...)
    pin_prior_choice(re::AbstractTimeSeriesRegressionEstimator, X::MatNum, F::MatNum,
                     w::Option{<:PinWeights} = nothing, pnl = nothing; kwargs...)
    pin_prior_choice(pe::CrossSectionalFactorPrior, X::MatNum, F, w = nothing,
                     pnl::Option{<:AssetPanel} = nothing; kwargs...)
    pin_prior_choice(pe::EmpiricalPrior, X::MatNum, F, w = nothing,
                     pnl::Option{<:AssetPanel} = nothing; kwargs...)
    pin_prior_choice(me::PriorExpectedReturns, X::MatNum, F, w = nothing,
                     pnl::Option{<:AssetPanel} = nothing; kwargs...)
    pin_prior_choice(me::WindowedExpectedReturns, X::MatNum, F, w = nothing,
                     pnl::Option{<:AssetPanel} = nothing; kwargs...)
    pin_prior_choice(pe::Union{FactorPrior, FactorBlackLittermanPrior}, X::MatNum,
                     F::MatNum, w::Option{<:PinWeights} = nothing,
                     pnl::Option{<:AssetPanel} = nothing; kwargs...)
    pin_prior_choice(pe::AugmentedBlackLittermanPrior, X::MatNum, F::MatNum,
                     w::Option{<:PinWeights} = nothing,
                     pnl::Option{<:AssetPanel} = nothing; kwargs...)
    pin_prior_choice(pe::Union{HighOrderPriorEstimator, HighOrderFactorPriorEstimator,
                               BlackLittermanPrior, BayesianBlackLittermanPrior,
                               EntropyPoolingPrior, MeucciEntropyPoolingPrior}, X, F,
                     w = nothing, pnl = nothing; kwargs...)
    pin_prior_choice(pe::OpinionPoolingPrior, X::MatNum, F::Option{<:MatNum},
                     w::Option{<:PinWeights} = nothing,
                     pnl::Option{<:AssetPanel} = nothing; kwargs...)

Applies the Choice Rule of each fit in the tree of a prior, after an online step that fits the prior again over its stored rows, and in the batch fit of an entropy-pooling prior.

A [`StepwiseRegression`](@ref) or a [`DimensionReductionRegression`](@ref) under a [`PinnedChoice`](@ref) keeps the choice of its first fit. The step holds no state for it: it writes the choice into the configuration of the regression, with [`pin_regression_choice`](@ref), over the rows of the buffer. A prior that embeds another prior fits the embedded prior on the same returns and factor returns, so the method passes the same rows to it. A prior with no choice in its tree returns unchanged.

A [`CrossSectionalFactorPrior`](@ref) under a [`PinnedChoice`](@ref) keeps the dropped member of each Factor Family in the same way. The method writes the member into `families`. Such a prior can sit inside each prior below, and inside the expected returns of an [`EmpiricalPrior`](@ref), through a [`PriorExpectedReturns`](@ref).

An [`OpinionPoolingPrior`](@ref) does not give each prior the same rows. Its batch fit gives `data_pe` the returns of the buffer, gives each prior of `pes` the returns of `data_pe`, and refits `pe` on those returns under the pooled weights. When `data_pe` drops observations, the factor returns, the panel and the keywords drop them too. The method gives each prior the rows and the weights that the batch fit gives it, so the choice that it pins is the choice of the batch fit over the same rows.

The method runs `data_pe` and the opinions only when a prior of `pes` or `pe` holds a choice that the fit can pin. [`pending_choice`](@ref) answers that from the rows of the buffer. An asset that is constant so far, or that has a gap in the buffer, can keep a choice open for many steps. Such a step runs no fit.

Every method passes `pnl` and `kwargs` to each prior in the tree, as the batch fit passes its panel and its keywords. So a prior that reads a Panel Field, a mask or the Exogenous Series runs the fit of the batch fit. [`pin_buffer_choice`](@ref) gives the panel and the keywords of the buffer.

An [`EntropyPoolingPrior`](@ref) or a [`MeucciEntropyPoolingPrior`](@ref) fits `pe.pe` under its prior probabilities `w0`, builds its views on that fit, and refits `pe.pe` under the posterior weights. Its batch fit applies this function to itself at the `w0` fit, so every refit reads the choice that the views read. The method pins `pe.pe` under the weights of that fit, which [`embedded_pin_weights`](@ref) answers, so the batch fit and the step pin the same choice, and the step runs no view and no solve.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other estimator, `nothing`, or a prior that fits a regression when `F` is `nothing`: return it.
 2. A time series regression: apply [`pin_regression_choice`](@ref) to it under [`scenario_weights`](@ref) of `w` on the rows of `F`. A Scenario Cap makes `w` shorter than `F`, and the rows that the cap removed take a zero weight, as in the batch fit. When the pin raises a [`SingularFitError`](@ref), return `re`. Rethrow every other error.
 3. A [`CrossSectionalFactorPrior`](@ref): return `pe` when [`pending_choice`](@ref) of it is `false`. Otherwise write the families of [`cross_sectional_pinned_families`](@ref) into `pe`, and return `pe` unchanged when the rows give no fit.
 4. An [`EmpiricalPrior`](@ref): return `pe` when [`pending_choice`](@ref) of it is `false`. Otherwise apply this function to `pe.me` over `X`, or over `log1p` of `X` under a horizon, and with no `F`.
 5. A [`PriorExpectedReturns`](@ref): apply this function to the prior `me.pe` with no `F`.
 6. A [`WindowedExpectedReturns`](@ref): return `me` when [`pending_choice`](@ref) of it is `false`. Otherwise cut the rows, the panel and the keywords to the window, as the batch fit does. Apply this function to `me.me` over them, and write the choice into `me.me` with [`adopt_pinned_choice`](@ref).
 7. A prior that fits `pe.re` on the returns: apply this function to `pe.re`, and rebuild `pe` with the answer when it differs. For an [`AugmentedBlackLittermanPrior`](@ref), apply it also to `pe.a_pe` with no `F`.
 8. A prior that embeds a prior in `pe.pe`: apply this function to `pe.pe` under the weights of [`embedded_pin_weights`](@ref), and rebuild `pe` with the answer when it differs.
 9. An [`OpinionPoolingPrior`](@ref):
     1. Return `pe` when `X` holds fewer than two rows, or when [`pending_choice`](@ref) of `pe` is `false`.
     2. Apply this function to `pe.data_pe` over `X` under `w`.
     3. Ask [`pending_choice`](@ref) of each prior of `pe.pes` and of `pe.pe` over `X` and `pe.data_pe`. When each answer is `false`, return `pe`.
     4. Read the returns and the weights of `pe.data_pe` over `X`, `pnl` and `kwargs` with [`pool_scenarios`](@ref), and make the sample of the pool with [`pool_sample`](@ref). Apply this function to each prior of `pe.pes` over that sample, under the weights that [`opinion_pin_weights`](@ref) gives.
     5. When [`pending_choice`](@ref) of `pe.pe` over the sample is `true`, apply this function to `pe.pe` over the sample under the pooled weights. [`opinion_pooling_weights`](@ref) gives them from the opinions over the same sample. When [`choice_reads_weights`](@ref) of `pe.pe` is `false`, pool no opinion and give no weights.
     6. Rebuild `pe` with the answers.

When `w` is not `nothing`, the method reads the pool that [`prior_probability_factory`](@ref) makes under `w`, as the batch fit does.

# Arguments

  - `est`, `re`, `me`, `pe`: The estimator after the fold of the step.
  - `X`: The returns of the rows that the fit reads, `observations × assets`.
  - `F`: The factor returns of the rows of the buffer, `observations × factors`, or `nothing`.
  - $(arg_dict[:w_pin])
  - $(arg_dict[:pnl_prior])
  - $(arg_dict[:kwargs])

# Validation

  - The rules of [`pin_regression_choice`](@ref).
  - A regression that cannot fit the rows is not refused. Observation weights with no entry above zero over the rows are one cause, see [`fit_observation_weights`](@ref). The pin raises a [`SingularFitError`](@ref), and the method returns `pe`. The batch fit over the same rows gives the `NaN` estimate, see [`factor_determined_fit`](@ref). The step pins no choice from them. A later step pins the choice at the first fit.
  - The rules of the batch verb of `pe.data_pe` and of each prior of `pe.pes`, and of [`opinion_pooling_weights`](@ref), when the method runs them.

# Returns

  - `est`: The estimator that the step returns.

# Related

  - [`pin_regression_choice`](@ref)
  - [`cross_sectional_pinned_families`](@ref)
  - [`choice_reads_weights`](@ref)
  - [`pending_choice`](@ref)
  - [`embedded_pin_weights`](@ref)
  - [`pool_sample`](@ref)
  - [`opinion_pin_weights`](@ref)
  - [`pin_buffer_choice`](@ref)
  - [`fold_prior_step`](@ref)
  - [`PinnedChoice`](@ref)
  - [`partial_fit!`](@ref)
"""
function pin_prior_choice(est::Union{Nothing, AbstractEstimator}, ::Any, ::Any,
                          ::Any = nothing, ::Any = nothing; kwargs...)
    return est
end
function pin_prior_choice(re::AbstractTimeSeriesRegressionEstimator, X::MatNum, F::MatNum,
                          w::Option{<:PinWeights} = nothing, ::Any = nothing; kwargs...)
    # The regression reads every row of `F`. Under a Scenario Cap, `w` weighs the
    # scenarios alone, and the rows that the cap removed take a zero weight, as the batch
    # fit gives them through `prior_probability_factory` (ADR 0209). A regression that
    # cannot fit the rows pins nothing from them, as the batch fit over the same rows gives
    # the `NaN` estimate through `factor_determined_fit` (#2709).
    return try
        pin_regression_choice(re, X, F, scenario_weights(w, size(F, 1)))
    catch err
        if !(isa(err, SingularFitError))
            rethrow()
        end
        re
    end
end
function pin_prior_choice(pe::Union{FactorPrior, FactorBlackLittermanPrior}, X::MatNum,
                          F::MatNum, w::Option{<:PinWeights} = nothing,
                          pnl::Option{<:AssetPanel} = nothing; kwargs...)
    re = pin_prior_choice(pe.re, X, F, w, pnl; kwargs...)
    return re === pe.re ? pe : rebuild_struct(pe, (; re = re))
end
function pin_prior_choice(pe::AugmentedBlackLittermanPrior, X::MatNum, F::MatNum,
                          w::Option{<:PinWeights} = nothing,
                          pnl::Option{<:AssetPanel} = nothing; kwargs...)
    re = pin_prior_choice(pe.re, X, F, w, pnl; kwargs...)
    # The batch fit gives the asset prior no factor returns.
    a_pe = pin_prior_choice(pe.a_pe, X, nothing, w, pnl; kwargs...)
    return if re === pe.re && a_pe === pe.a_pe
        pe
    else
        rebuild_struct(pe, (; a_pe = a_pe, re = re))
    end
end
function pin_prior_choice(pe::EmpiricalPrior, X::MatNum, ::Any, ::Any = nothing,
                          pnl::Option{<:AssetPanel} = nothing; kwargs...)
    if !pending_choice(pe)
        return pe
    end
    # The members read the log-returns under a horizon, as in the batch fit.
    Xm = isnothing(pe.horizon) ? X : log1p.(X)
    me = pin_prior_choice(pe.me, Xm, nothing, nothing, pnl; kwargs...)
    return me === pe.me ? pe : rebuild_struct(pe, (; me = me))
end
function pin_prior_choice(me::WindowedExpectedReturns, X::MatNum, ::Any, ::Any = nothing,
                          pnl::Option{<:AssetPanel} = nothing; kwargs...)
    if !pending_choice(me)
        return me
    end
    pw = windowed_panel(pnl, get_window(me.window, X, 1), X, 1)
    cut, Xw, iv, kw = windowed_preamble(me.me, me.w, me.window, X; dims = 1, kwargs...)
    pinned = pin_prior_choice(cut, Xw, nothing, nothing, pw; iv = iv, kw...)
    # The window cuts the observation weights of `cut`, and `me` keeps its own.
    return rebuild_struct(me, (; me = adopt_pinned_choice(me.me, pinned)))
end
function pin_prior_choice(pe::Union{HighOrderPriorEstimator, HighOrderFactorPriorEstimator,
                                    BlackLittermanPrior, BayesianBlackLittermanPrior,
                                    EntropyPoolingPrior, MeucciEntropyPoolingPrior}, X, F,
                          w = nothing, pnl = nothing; kwargs...)
    inner = pin_prior_choice(pe.pe, X, F, embedded_pin_weights(pe, w), pnl; kwargs...)
    return inner === pe.pe ? pe : rebuild_struct(pe, (; pe = inner))
end
function pin_prior_choice(pe::OpinionPoolingPrior, X::MatNum, F::Option{<:MatNum},
                          w::Option{<:PinWeights} = nothing,
                          pnl::Option{<:AssetPanel} = nothing; kwargs...)
    if size(X, 1) < 2 || !pending_choice(pe)
        return pe
    end
    pe = rebuild_struct(pe,
                        (; data_pe = pin_prior_choice(pe.data_pe, X, F, w, pnl; kwargs...)))
    # The fit of `data_pe` is most of the cost of a step. A series that is constant or has a gap in
    # `X`, and that `data_pe` gives back so, pins nothing from it (#3002).
    pe1s = (pe.data_pe,)
    if !any(p -> pending_choice(p, X, pe1s), pe.pes) && !pending_choice(pe.pe, X, pe1s)
        return pe
    end
    # `w` weighs the scenarios of the pool, and `data_pe` can read more rows than those.
    pool = isnothing(w) ? pe : prior_probability_factory(pe, w, X, F, pnl; kwargs...)
    X1, w1 = pool_scenarios(pool.data_pe, X, F, pnl; kwargs...)
    # The opinions and `pe` read the rows of `data_pe`, as in the batch fit.
    Xp, Fp, pnlp, kw = pool_sample(X1, X, F, pnl; kwargs...)
    # Each opinion pins its choice under the probabilities from which it starts, and keeps its
    # own `w`.
    wo = opinion_pin_weights(reweighting_prior(scenario_source(pe.data_pe)), w, w1)
    pes = [pin_prior_choice(p, Xp, Fp, wo, pnlp; kw...) for p in pe.pes]
    pe = rebuild_struct(pe, (; pes = pes))
    # `Xp` is the matrix that `pe` reads, so no prior stands between them.
    if !pending_choice(pe.pe, Xp, ())
        return pe
    end
    wp = if choice_reads_weights(pe.pe)
        pool = isnothing(w) ? pe : prior_probability_factory(pe, w, X, F, pnl; kwargs...)
        first(opinion_pooling_weights(pool, Xp, Fp, pnlp, w1; kw...))
    else
        nothing
    end
    return rebuild_struct(pe, (; pe = pin_prior_choice(pe.pe, Xp, Fp, wp, pnlp; kw...)))
end
"""
    choice_reads_weights(est) -> false
    choice_reads_weights(ests::AbstractVector) -> Bool
    choice_reads_weights(w::VecNum) -> false
    choice_reads_weights(est::AbstractEstimator) -> Bool
    choice_reads_weights(re::AbstractTimeSeriesRegressionEstimator) -> Bool

Answer whether a choice that no fit has pinned yet, in the tree of an estimator, reads the observation weights of the fit.

The choice of a time series regression reads them. The dropped member of a Factor Family of a [`CrossSectionalFactorPrior`](@ref) reads the exposures and the benchmark weights alone. A fit under posterior weights thus drops the same member as the fit under the prior weights. An entropy-pooling prior then has nothing to pin in its batch fit.

# Algorithm

The method that Julia selects is the algorithm.

 1. A time series regression: the answer of [`pending_choice`](@ref).
 2. A vector: `true` when one element answers `true`. A vector of numbers answers `false`.
 3. Any other estimator: ask each field with [`any_member`](@ref).
 4. Any other value: `false`.

# Arguments

  - `est`, `re`: The estimator, or any value that a field holds.
  - `ests`: The elements of a field.
  - `w`: A vector of numbers.

# Returns

  - `flag::Bool`: `true` when such a choice is open.

# Related

  - [`pin_weighted_choice`](@ref)
  - [`pin_prior_choice`](@ref)
  - [`pending_choice`](@ref)
"""
function choice_reads_weights(::Any)::Bool
    return false
end
function choice_reads_weights(ests::AbstractVector)::Bool
    return any(choice_reads_weights, ests)
end
function choice_reads_weights(::VecNum)::Bool
    return false
end
function choice_reads_weights(est::AbstractEstimator)::Bool
    return any_member(choice_reads_weights, est)
end
function choice_reads_weights(re::AbstractTimeSeriesRegressionEstimator)::Bool
    return pending_choice(re)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Pin the choices of an entropy-pooling prior that read the observation weights, in its batch fit.

The batch fit builds its views on one fit and refits the prior under the posterior weights. A choice that reads the weights can then change between the two fits, so the batch fit pins it here. Every other choice is the same in both fits, and the batch fit makes no extra fit for it.

# Algorithm

 1. Return `pe` when [`choice_reads_weights`](@ref) of it is `false`.
 2. Otherwise return [`pin_prior_choice`](@ref) of `pe` over `X`, `F`, `pnl` and `kwargs`.

# Arguments

  - `pe`: The entropy-pooling prior.
  - $(arg_dict[:X])
  - $(arg_dict[:F])
  - $(arg_dict[:pnl_prior])
  - $(arg_dict[:kwargs])

# Returns

  - `pe::AbstractPriorEstimator`: The prior with each such choice pinned.

# Related

  - [`choice_reads_weights`](@ref)
  - [`pin_prior_choice`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function pin_weighted_choice(pe::Union{EntropyPoolingPrior, MeucciEntropyPoolingPrior},
                             X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                             kwargs...)
    if !choice_reads_weights(pe)
        return pe
    end
    return pin_prior_choice(pe, X, F, nothing, pnl; kwargs...)
end
"""
    pending_choice(est::Union{Nothing, AbstractEstimator})
    pending_choice(est::Union{Nothing, AbstractEstimator}, X::Option{<:MatNum}, pe1s::Tuple)
    pending_choice(re::StepwiseRegression{<:Any, <:Any, <:Any, <:PinnedChoice},
                   X::Nothing = nothing, pe1s::Tuple = ())
    pending_choice(re::StepwiseRegression{<:Any, <:Any, <:Any, <:PinnedChoice},
                   X::MatNum, pe1s::Tuple)
    pending_choice(re::DimensionReductionRegression{<:Any, <:Any, <:Any, <:PinnedChoice,
                                                    Nothing},
                   X::Option{<:MatNum} = nothing, pe1s::Tuple = ())
    pending_choice(pe::CrossSectionalFactorPrior)
    pending_choice(pe::EmpiricalPrior)
    pending_choice(me::PriorExpectedReturns)
    pending_choice(me::WindowedExpectedReturns)
    pending_choice(pe::Union{FactorPrior, FactorBlackLittermanPrior},
                   X::Option{<:MatNum} = nothing, pe1s::Tuple = ())
    pending_choice(pe::AugmentedBlackLittermanPrior, X::Option{<:MatNum} = nothing,
                   pe1s::Tuple = ())
    pending_choice(pe::Union{HighOrderPriorEstimator, HighOrderFactorPriorEstimator,
                             BlackLittermanPrior, BayesianBlackLittermanPrior,
                             EntropyPoolingPrior, MeucciEntropyPoolingPrior},
                   X::Option{<:MatNum} = nothing, pe1s::Tuple = ())
    pending_choice(pe::OpinionPoolingPrior, X::Nothing = nothing, pe1s::Tuple = ())
    pending_choice(pe::OpinionPoolingPrior, X::MatNum, pe1s::Tuple)

Answers whether an estimator, or a member of its tree, holds a choice under a [`PinnedChoice`](@ref) that no fit has pinned yet.

With `X`, it answers whether a fit can pin such a choice. [`pin_prior_choice`](@ref) asks this before it runs `data_pe` and the opinions of an [`OpinionPoolingPrior`](@ref) over the rows of the buffer. That run is a batch fit, so the step makes it only when a choice can come out of it. The answer `false` is exact, but for a constant of `-0.0`. The pin over the returns of the last prior of `pe1s` then writes no choice. The answer `true` can be wrong, and the step then makes a fit that pins nothing.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other estimator, or `nothing`: `false`. With `X`, the answer of the method with no `X`, so a type with that method alone is fitted while its choice is open.
 2. A [`StepwiseRegression`](@ref) under a [`PinnedChoice`](@ref) with no `X`: `true` when `re.included` is `nothing`, or when one of its entries is `nothing`.
 3. The same regression with `X`: `true` when `re.included` is `nothing`, and when the pin refuses its length against the columns of `X`. Otherwise `true` when one entry `j` is `nothing` and column `j` of `X` does not wait. A column waits when each prior of `pe1s` keeps it, by [`keeps_series`](@ref), and one of these holds:
      + The column has a value that is not finite.
      + The column is constant, [`is_constant_preserving`](@ref) of `re` is `true`, and [`constant_factor_set`](@ref) of `re.choice.constant` is `nothing`.
 4. A [`DimensionReductionRegression`](@ref) under a [`PinnedChoice`](@ref) whose `proj` is `nothing`: `true`.
 5. A [`CrossSectionalFactorPrior`](@ref) under a [`PinnedChoice`](@ref): `true` when a family of `pe.families` names no dropped member. When its `cache` holds the state of its own fold, `false`, because that state keeps the choice.
 6. An [`EmpiricalPrior`](@ref) or a [`WindowedExpectedReturns`](@ref): the answer for its `me`. A [`PriorExpectedReturns`](@ref): the answer for its prior.
 7. A prior that fits `pe.re` on the returns: the answer for `pe.re`. For an [`AugmentedBlackLittermanPrior`](@ref), also `true` when the answer for `pe.a_pe` is `true`.
 8. A prior that embeds a prior in `pe.pe`: the answer for `pe.pe`.
 9. An [`OpinionPoolingPrior`](@ref): `true` when the answer for `pe.data_pe`, for a prior of `pe.pes`, or for `pe.pe` is `true`. With `X`, `pe.pes` and `pe.pe` take a `pe1s` with `pe.data_pe` at its end, because they read its returns.

# Arguments

  - `est`, `re`, `me`, `pe`: The estimator to read.
  - `X`: Returns, `observations × assets`, or `nothing` to read the configuration alone.
  - `pe1s`: The first prior of each pool around `est`, from the outer pool to the inner one. A pool with no first prior gives `nothing`. It is empty when `est` reads `X` itself.

# Returns

  - `flag::Bool`: `true` when a choice is still to pin. With `X`, `true` when a fit over `X` can pin one.

# Related

  - [`pin_prior_choice`](@ref)
  - [`keeps_series`](@ref)
  - [`pin_regression_choice`](@ref)
  - [`PinnedChoice`](@ref)
"""
function pending_choice(::Union{Nothing, AbstractEstimator})
    return false
end
# A type that states its choice with no question about the rows, such as a regression of the
# caller, is fitted while it is pending.
function pending_choice(est::Union{Nothing, AbstractEstimator}, ::Option{<:MatNum}, ::Tuple)
    return pending_choice(est)
end
function pending_choice(pe::Union{EmpiricalPrior, WindowedExpectedReturns})
    return pending_choice(pe.me)
end
function pending_choice(pe::Union{FactorPrior, FactorBlackLittermanPrior},
                        X::Option{<:MatNum} = nothing, pe1s::Tuple = ())
    return pending_choice(pe.re, X, pe1s)
end
function pending_choice(pe::AugmentedBlackLittermanPrior, X::Option{<:MatNum} = nothing,
                        pe1s::Tuple = ())
    return pending_choice(pe.re, X, pe1s) || pending_choice(pe.a_pe, X, pe1s)
end
function pending_choice(pe::Union{HighOrderPriorEstimator, HighOrderFactorPriorEstimator,
                                  BlackLittermanPrior, BayesianBlackLittermanPrior,
                                  EntropyPoolingPrior, MeucciEntropyPoolingPrior},
                        X::Option{<:MatNum} = nothing, pe1s::Tuple = ())
    return pending_choice(pe.pe, X, pe1s)
end
function pending_choice(pe::OpinionPoolingPrior, ::Nothing = nothing, ::Tuple = ())
    return pending_choice(pe.data_pe) ||
           any(pending_choice, pe.pes) ||
           pending_choice(pe.pe)
end
function pending_choice(pe::OpinionPoolingPrior, X::MatNum, pe1s::Tuple)
    inner = (pe1s..., pe.data_pe)
    return pending_choice(pe.data_pe, X, pe1s) ||
           any(p -> pending_choice(p, X, inner), pe.pes) ||
           pending_choice(pe.pe, X, inner)
end
"""
    keeps_series(pe::Union{Nothing, AbstractEstimator}, x::VecNum)
    keeps_series(pe::EmpiricalPrior, x::VecNum)
    keeps_series(pe::LowDimensionEnsemblePrior, x::VecNum)
    keeps_series(pe::Union{FactorPrior, FactorBlackLittermanPrior}, x::VecNum)
    keeps_series(pe::AugmentedBlackLittermanPrior, x::VecNum)
    keeps_series(pe::Union{BlackLittermanPrior, BayesianBlackLittermanPrior,
                           EntropyPoolingPrior, MeucciEntropyPoolingPrior}, x::VecNum)
    keeps_series(pe::OpinionPoolingPrior, x::VecNum)

Return whether the returns that a prior gives for a series pin no more than the series itself does.

The series `x` is constant, or it has a gap. The answer is `true` when the prior is sure to give back a gap for a gap, and a constant or a gap for a constant. The online step of an [`OpinionPoolingPrior`](@ref) then pins no factor set for the series, and [`pending_choice`](@ref) knows it without a fit.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing` stands for no prior, and a [`LowDimensionEnsemblePrior`](@ref) gives the returns back as they are: `true`.
 2. An [`EmpiricalPrior`](@ref): `true` when `x` is finite. It can fill a gap, and its Scenario Cap can cut the rows of a gap.
 3. A [`FactorPrior`](@ref) or a [`FactorBlackLittermanPrior`](@ref): `true` when `x` has a gap, because the prior fits no asset with a gap. Otherwise the answer of [`is_constant_preserving`](@ref) for `pe.re`, whose fit then gives a constant with loadings of exactly zero. A constant of `-0.0` can come back as zeros of both signs, which the pin does not read as a constant. The series waits all the same, because the signs hold no data.
 4. An [`AugmentedBlackLittermanPrior`](@ref): `true` when `x` is finite, `pe.a_pe` keeps it, and [`is_constant_preserving`](@ref) of `pe.re` is `true`. The regression reads each asset that `pe.a_pe` prices, and `pe.a_pe` can price an asset with a gap.
 5. A prior that embeds a prior in `pe.pe`: the answer for `pe.pe`, whose returns it gives back.
 6. An [`OpinionPoolingPrior`](@ref): `true` when `pe.data_pe` and `pe.pe` both keep the series.
 7. Any other prior: `false`. The step then fits it.

# Arguments

  - `pe`: The prior, or `nothing`.
  - `x`: The returns of one asset, `observations × 1`. They are constant, or one of them is not finite.

# Returns

  - `flag::Bool`: `true` when the prior is sure to keep the series.

# Related

  - [`pending_choice`](@ref)
  - [`pin_prior_choice`](@ref)
  - [`is_constant_preserving`](@ref)
"""
function keeps_series(::AbstractEstimator, ::VecNum)::Bool
    return false
end
function keeps_series(::Nothing, ::VecNum)::Bool
    return true
end
function keeps_series(::EmpiricalPrior, x::VecNum)::Bool
    return all(isfinite, x)
end
function keeps_series(pe::Union{FactorPrior, FactorBlackLittermanPrior}, x::VecNum)::Bool
    return is_constant_preserving(pe.re) || !all(isfinite, x)
end
function keeps_series(pe::AugmentedBlackLittermanPrior, x::VecNum)::Bool
    return is_constant_preserving(pe.re) && all(isfinite, x) && keeps_series(pe.a_pe, x)
end
function keeps_series(pe::Union{BlackLittermanPrior, BayesianBlackLittermanPrior,
                                EntropyPoolingPrior, MeucciEntropyPoolingPrior},
                      x::VecNum)::Bool
    return keeps_series(pe.pe, x)
end
function keeps_series(pe::OpinionPoolingPrior, x::VecNum)::Bool
    return keeps_series(pe.data_pe, x) && keeps_series(pe.pe, x)
end
"""
    adopt_pinned_choice(est, pinned)
    adopt_pinned_choice(re::StepwiseRegression{<:Any, <:Any, <:Any, <:PinnedChoice},
                        pinned::StepwiseRegression)
    adopt_pinned_choice(re::DimensionReductionRegression{<:Any, <:Any, <:Any,
                                                         <:PinnedChoice, Nothing},
                        pinned::DimensionReductionRegression)
    adopt_pinned_choice(pe::CrossSectionalFactorPrior, pinned::CrossSectionalFactorPrior)
    adopt_pinned_choice(pe::EmpiricalPrior, pinned)
    adopt_pinned_choice(me::PriorExpectedReturns, pinned)
    adopt_pinned_choice(me::WindowedExpectedReturns, pinned)
    adopt_pinned_choice(pe::Union{FactorPrior, FactorBlackLittermanPrior}, pinned)
    adopt_pinned_choice(pe::AugmentedBlackLittermanPrior, pinned)
    adopt_pinned_choice(pe::Union{HighOrderPriorEstimator, HighOrderFactorPriorEstimator,
                                  BlackLittermanPrior, BayesianBlackLittermanPrior,
                                  EntropyPoolingPrior, MeucciEntropyPoolingPrior}, pinned)
    adopt_pinned_choice(pe::OpinionPoolingPrior, pinned::OpinionPoolingPrior)

Write the choice that [`pin_prior_choice`](@ref) pinned into `pinned` into the estimator `est`, and keep every other field of `est`.

[`pin_buffer_choice`](@ref) pins a copy of the prior cut at the observations that a Shared Series gap keeps, because the fit that the pin runs drops the marked observations and their weights. The copy is the same tree as the prior, with its observation weights cut and with no `cache`. The pin writes only the choice fields, so this function reads the choice fields of the copy and writes them into the prior, which keeps its full weights and its buffer. The methods follow the tree of [`pending_choice`](@ref).

# Algorithm

The method that Julia selects on `est` is the algorithm.

 1. Any other value, `nothing` among them: return `est`. It holds no choice to pin. The method takes a value of any type, as the fallback of [`obs_weights_view`](@ref) does, because a field of a prior can hold a value that is not an estimator.
 2. A [`StepwiseRegression`](@ref) under a [`PinnedChoice`](@ref): return `re` rebuilt with `pinned.included`.
 3. A [`DimensionReductionRegression`](@ref) under a [`PinnedChoice`](@ref) whose `proj` is `nothing`: return `re` when `pinned.proj` is `nothing`, and otherwise `re` rebuilt with `pinned.proj`.
 4. A [`CrossSectionalFactorPrior`](@ref): return `pe` rebuilt with `pinned.families` when they differ.
 5. An [`EmpiricalPrior`](@ref), a [`WindowedExpectedReturns`](@ref) or a [`PriorExpectedReturns`](@ref): apply this function to its member and to that of `pinned`, and rebuild it with the answer when it differs.
 6. A prior that fits `pe.re` on the returns: apply this function to `pe.re` and `pinned.re`, and rebuild `pe` with the answer when it differs. For an [`AugmentedBlackLittermanPrior`](@ref), do the same with `pe.a_pe`.
 7. A prior that embeds a prior in `pe.pe`: apply this function to `pe.pe` and `pinned.pe`, and rebuild `pe` with the answer when it differs.
 8. An [`OpinionPoolingPrior`](@ref): apply this function to `pe.data_pe`, to each prior of `pe.pes` and to `pe.pe`, each with its counterpart in `pinned`, and rebuild `pe` with the answers.

# Arguments

  - `est`, `re`, `me`, `pe`: The estimator that the step keeps, or another value of its tree.
  - `pinned`: The same estimator, cut at the kept observations, after [`pin_prior_choice`](@ref).

# Returns

  - `est`: The estimator with the pinned choice.

# Related

  - [`pin_buffer_choice`](@ref)
  - [`pin_prior_choice`](@ref)
  - [`pending_choice`](@ref)
  - [`shared_series_buffer_fit`](@ref)
"""
function adopt_pinned_choice(est, ::Any)
    return est
end
function adopt_pinned_choice(pe::Union{EmpiricalPrior, WindowedExpectedReturns}, pinned)
    me = adopt_pinned_choice(pe.me, pinned.me)
    return me === pe.me ? pe : rebuild_struct(pe, (; me = me))
end
function adopt_pinned_choice(pe::Union{FactorPrior, FactorBlackLittermanPrior}, pinned)
    re = adopt_pinned_choice(pe.re, pinned.re)
    return re === pe.re ? pe : rebuild_struct(pe, (; re = re))
end
function adopt_pinned_choice(pe::AugmentedBlackLittermanPrior, pinned)
    re = adopt_pinned_choice(pe.re, pinned.re)
    a_pe = adopt_pinned_choice(pe.a_pe, pinned.a_pe)
    return if re === pe.re && a_pe === pe.a_pe
        pe
    else
        rebuild_struct(pe, (; a_pe = a_pe, re = re))
    end
end
function adopt_pinned_choice(pe::Union{HighOrderPriorEstimator,
                                       HighOrderFactorPriorEstimator, BlackLittermanPrior,
                                       BayesianBlackLittermanPrior, EntropyPoolingPrior,
                                       MeucciEntropyPoolingPrior}, pinned)
    inner = adopt_pinned_choice(pe.pe, pinned.pe)
    return inner === pe.pe ? pe : rebuild_struct(pe, (; pe = inner))
end
function adopt_pinned_choice(pe::OpinionPoolingPrior, pinned::OpinionPoolingPrior)
    pes = [adopt_pinned_choice(p, q) for (p, q) in zip(pe.pes, pinned.pes)]
    return rebuild_struct(pe,
                          (; data_pe = adopt_pinned_choice(pe.data_pe, pinned.data_pe),
                           pes = pes, pe = adopt_pinned_choice(pe.pe, pinned.pe)))
end

public reads_estimation_mask, records_estimation_mask
