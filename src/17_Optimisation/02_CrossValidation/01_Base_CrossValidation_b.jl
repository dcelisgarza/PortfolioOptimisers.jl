"""
    fit_predict(opt::OptE_Opt, rd::ReturnsResult)

Fit optimisation estimator `opt` on returns data `rd`, and predict over the same data.

The prediction is in-sample, so it measures the fit and not a backtest. Use
[`fit_and_predict`](@ref) or [`cross_val_predict`](@ref) for an out-of-sample series.

# Algorithm

 1. Fit `opt` on `rd` with [`optimise`](@ref), giving `res`.
 2. Predict `res` over the whole of `rd` with [`predict`](@ref).

# Arguments

  - `opt`: Optimisation estimator or result.
  - `rd::ReturnsResult`: Returns data.

# Returns

  - [`PredictionResult`](@ref).

# Related

  - [`predict(res::AbstractNonFiniteAllocationOptimisationResult, rd::ReturnsResult)`](@ref)
  - [`PredictionResult`](@ref)
  - [`fit_and_predict`](@ref)
"""
function fit_predict(opt::OptE_Opt, rd::ReturnsResult)
    res = optimise(opt, rd)
    return StatsAPI.predict(res, rd)
end
"""
    reconstruct_rd(res::AbstractNonFiniteAllocationOptimisationResult, rd::ReturnsResult, X, hw = nothing, w = res.w)

Reconstruct a `PredictionReturnsResult` from an optimisation result and returns data.

It collapses the benchmark returns, the implied volatilities and the implied volatility risk premium adjustment of `rd` with the weights of the fold, and pairs them with the portfolio series `X`.

A benchmark matrix collapses as [`collapse_benchmark`](@ref) states: against the weight path when the fold carries a [`HeldWeightsResult`](@ref), and against the target weights when it does not. `iv` and `ivpa` are rates, so they collapse as convex combinations, against the weights of [`synthetic_asset_weights`](@ref).

The fold does not collapse the panel of `rd`. A *square* feature matrix needs the weights of every synthetic asset at once for its second contraction, and only one weight vector is known here. [`rebuild_returns_result`](@ref) instead computes the collapse for the whole synthetic universe from the original `rd.pnl` and the fold weights `pred[f].res.w`.

# Algorithm

 1. Collapse the cells of `rd.B` that [`benchmark_cells`](@ref) reads with [`collapse_benchmark`](@ref), from `w` and `hw`. A gap in the benchmark or in the returns, or an inactive cell, gives zero, as the portfolio series zeroes it.
 2. When `rd.iv` is given or `rd.ivpa` is a vector, compute the convex weights `cw` of `w` with [`synthetic_asset_weights`](@ref), one vector per member under a population.
 3. Collapse `rd.iv` and a vector `rd.ivpa` with [`collapse_fold_rate`](@ref), which reads the active mask of `rd.pnl` and the finite cells, as the collapse of a meta-optimiser does. A scalar `ivpa` stays as it is.
 4. Under a population, repeat a scalar `ivpa` once per member.
 5. Build the [`PredictionReturnsResult`](@ref) from `nx`, `X`, the factor block, `nb`, the collapsed values, the Exogenous Series, the Exogenous Graphs of the window and `ts`.

# Arguments

  - `res::AbstractNonFiniteAllocationOptimisationResult`: Fitted optimisation result.
  - `rd::ReturnsResult`: Original returns data.
  - `X`: Portfolio returns (vector or vector of vectors).
  - `hw`: Held Weights record of the fold, or `nothing`.
  - `w`: The weights the fold's series was formed from. It defaults to `res.w`, and a fold that viewed its window at the Investable Mask passes the view instead, so the collapse reads the same asset axis `rd` carries.

# Returns

  - [`PredictionReturnsResult`](@ref) with updated benchmark returns, implied volatilities and implied volatility risk premium adjustment.

# Related

  - [`predict(res::AbstractNonFiniteAllocationOptimisationResult, rd::ReturnsResult)`](@ref)
  - [`PredictionReturnsResult`](@ref)
  - [`rebuild_returns_result`](@ref)
  - [`collapse_benchmark`](@ref)
  - [`HeldWeightsResult`](@ref)
"""
function reconstruct_rd(res::AbstractNonFiniteAllocationOptimisationResult,
                        rd::ReturnsResult, X::VecNum,
                        hw::Option{<:HeldWeightsResult} = nothing,
                        w::VecNum_VecVecNum = res.w)
    B = collapse_benchmark(benchmark_cells(rd), w, hw)
    iv = rd.iv
    ivpa = rd.ivpa
    iv_flag = !isnothing(iv)
    ivpa_flag = isa(ivpa, AbstractVector)
    if iv_flag || ivpa_flag
        # `iv` and `ivpa` are intensive, so they collapse as convex combinations. They are
        # collapsed against the same weights the series was formed from, which is the view
        # at the Investable Mask when the fold took one.
        cw = synthetic_asset_weights(w)
        if iv_flag
            iv = collapse_fold_rate(iv, cw, rd.pnl)
        end
        if ivpa_flag
            ivpa = collapse_fold_rate(rd.ivpa, cw, rd.pnl)
        end
    end
    return PredictionReturnsResult(; nx = rd.nx, X = X, nf = rd.nf, F = rd.F, nb = rd.nb,
                                   B = B, ne = rd.ne, E = rd.E, ng = rd.ng, G = rd.G,
                                   ts = rd.ts, iv = iv, ivpa = ivpa)
end
function reconstruct_rd(res::AbstractNonFiniteAllocationOptimisationResult,
                        rd::ReturnsResult, X::VecVecNum,
                        hw::Option{<:HeldWeightsResult} = nothing,
                        w::VecNum_VecVecNum = res.w)
    nb = rd.nb
    B = collapse_benchmark(benchmark_cells(rd), w, hw)
    iv = rd.iv
    ivpa = rd.ivpa
    iv_flag = !isnothing(iv)
    ivpa_flag = isa(ivpa, AbstractVector)
    if iv_flag || ivpa_flag
        # `iv` and `ivpa` are intensive, so they collapse as convex combinations, against
        # the same weights the series was formed from — see the singular twin above.
        cw = [synthetic_asset_weights(wi) for wi in w]
        if iv_flag
            iv = [collapse_fold_rate(rd.iv, wi, rd.pnl) for wi in cw]
        end
        if ivpa_flag
            ivpa = [collapse_fold_rate(rd.ivpa, wi, rd.pnl) for wi in cw]
        end
    end
    if isa(ivpa, Number)
        ivpa = range(; start = ivpa, stop = ivpa, length = length(res.w))
    end
    return PredictionReturnsResult(; nx = rd.nx, X = X, nf = rd.nf, F = rd.F, nb = nb,
                                   B = B, ne = rd.ne, E = rd.E, ng = rd.ng, G = rd.G,
                                   ts = rd.ts, iv = iv, ivpa = ivpa)
end
"""
    held_start_weights(retcode::OptimisationSuccess, w::VecNum_VecVecNum, w_prev)
    held_start_weights(retcode::OptimisationFailure, w::VecNum_VecVecNum, w_prev::Nothing)
    held_start_weights(retcode::OptimisationFailure, w::VecNum, w_prev::VecNum)
    held_start_weights(retcode::OptimisationFailure, w::VecNum, w_prev::VecVecNum)
    held_start_weights(retcode::OptimisationFailure, w::VecVecNum, w_prev::VecNum)
    held_start_weights(retcode::OptimisationFailure, w::VecVecNum, w_prev::VecVecNum)
    held_start_weights(retcode::VecOptRetCode, w::VecVecNum, w_prev::Nothing)
    held_start_weights(retcode::VecOptRetCode, w::VecVecNum, w_prev::VecNum)
    held_start_weights(retcode::VecOptRetCode, w::VecVecNum, w_prev::VecVecNum)

Name the weights a fold's drift starts from: its own on a solved fold, the previous weights on a failed one.

A fold that could not rebalance holds what it held. So under a Weight Drift or a Previous-Weights Source, a failed fold drifts the weights it was handed and not its `NaN` target. The return code decides, read per member under a population, and the previous weights are one vector for every member or one vector per member. A population with one return code reads that code for every member. A failed fold or member with no previous weights keeps its `NaN` weights, and [`held_weights_result`](@ref) records `NaN` for it without a drift.

# Algorithm

The method that Julia selects is the algorithm. A population with one return code takes the same answer for every member, so its methods agree with the per-member methods under that code repeated once per member.

 1. On an [`OptimisationSuccess`](@ref), give `w`, one vector or a population.
 2. With no `w_prev`, give `w`.
 3. On an [`OptimisationFailure`](@ref) over one vector, give `w_prev`.
 4. On an [`OptimisationFailure`](@ref) over one vector with one `w_prev` per member, give `w`. The fold before held a population, and one vector cannot hold its members, so the fold keeps its `NaN` weights.
 5. On an [`OptimisationFailure`](@ref) over a population, give `w_prev` to each member: the one vector repeated once per member, or a copy of the vector of one `w_prev` per member.
 6. Over a population with one return code per member, give each member its own vector on a success, and on a failure the one `w_prev` vector or its own entry of `w_prev`.

# Arguments

  - `retcode`: Return code of the fold, or one per member of the population.
  - `w`: Target weights of the fold, on the universe the fold is scored on.
  - `w_prev`: Previous weights the fold was handed, on the same universe, or `nothing`.

# Validation

  - A per-member `w_prev` that a failure reads has one entry per member of `w`, else a `DimensionMismatch` is raised. A success reads no `w_prev`, so it does not check it.
  - A vector of return codes with one `w_prev` vector has one code per member of `w`, else a `DimensionMismatch` is raised.

# Returns

  - `VecNum_VecVecNum`: The start weights, `w0` of the fold's [`HeldWeightsResult`](@ref).

# Related

  - [`held_weights_result`](@ref)
  - [`HeldWeightsResult`](@ref)
  - [`previous_weights`](@ref)
  - [`predict(res::AbstractNonFiniteAllocationOptimisationResult, rd::ReturnsResult)`](@ref)
"""
function held_start_weights(::OptimisationSuccess, w::VecNum_VecVecNum, ::Any)
    return w
end
function held_start_weights(::OptimisationFailure, w::VecNum_VecVecNum, ::Nothing)
    return w
end
function held_start_weights(::OptimisationFailure, ::VecNum, w_prev::VecNum)
    return w_prev
end
function held_start_weights(::OptimisationFailure, w::VecNum, ::VecVecNum)
    return w
end
function held_start_weights(::OptimisationFailure, w::VecVecNum, w_prev::VecNum)
    return fill(w_prev, length(w))
end
function held_start_weights(::OptimisationFailure, w::VecVecNum, w_prev::VecVecNum)
    @argcheck(length(w_prev) == length(w),
              DimensionMismatch("`length(w_prev) == length(w)` must hold.\nlength(w_prev) => $(length(w_prev))\nlength(w) => $(length(w))"))
    return collect(w_prev)
end
function held_start_weights(::VecOptRetCode, w::VecVecNum, ::Nothing)
    return w
end
function held_start_weights(retcode::VecOptRetCode, w::VecVecNum, w_prev::VecNum)
    return [isa(retcode[i], OptimisationSuccess) ? w[i] : w_prev
            for i in eachindex(retcode, w)]
end
function held_start_weights(retcode::VecOptRetCode, w::VecVecNum, w_prev::VecVecNum)
    @argcheck(length(w_prev) == length(w),
              DimensionMismatch("`length(w_prev) == length(w)` must hold.\nlength(w_prev) => $(length(w_prev))\nlength(w) => $(length(w))"))
    return [isa(rc, OptimisationSuccess) ? wi : wp
            for (rc, wi, wp) in zip(retcode, w, w_prev)]
end
"""
    predict(res::AbstractNonFiniteAllocationOptimisationResult, rd::ReturnsResult)
    predict(res, rd, test_idx, cols = :)
    predict(res, rd, test_idxs::VecVecInt, cols = :)

Apply an optimisation result `res` to returns data `rd` to produce a
[`PredictionResult`](@ref) or a vector of prediction results.

When `test_idx` is given, only the rows of `rd` that `test_idx` indexes, and the columns that
`cols` selects, are used for the prediction.

The fee holds no horizon. `charge_fees` receives the length of the series it charges, so a fold
spreads a one-off cost over its own observations and the whole-sample method spreads it over the
whole sample. `fees.fa` names the clock alone: a `nothing` or `FirstObservationFees` charges the
two fixed terms on the first observation of the series, and an `AmortisedFees` spreads them
evenly over it. The `fa` keyword **overrides** that clock for the series this method builds, and
changes nothing that the result holds. A report can then charge a fixed fee as a fund saw it, while
the optimiser prices the same fee as its own objective needs.

A test window over a point-in-time universe holds two kinds of gap. The column of a
non-investable asset has weight `0`, and the view at the Investable Mask removes it before
anything reads it. A **Held Gap** is an `(observation, asset)` pair at which the weight is not
zero and the return is missing, which an asset that delists **inside** the test window makes. The
mask comes from the fit and cannot see it. Nothing is renormalised, so the missing weight is held
in cash on that observation. Without a drift, the series of the fold is

```text
returns[t] == sum_i w_i * (isfinite(X[t, i]) ? X[t, i] : 0) - fee
```

with the fee taken over the whole weight vector. Under a drift, `w_i` is the weight of asset `i`
on the weight path at observation `t`.

A failed fold carries `NaN` weights, so its series is `NaN` and `res.w` and `rd.X` show the
failure to a scorer. Under a drift the fold still held a book. [`held_start_weights`](@ref)
starts the drift from the previous weights `w_prev`, member by member under a population, so the
next fold reads that book. With no `w_prev`, which is fold 1 or a scheme whose folds are not a
timeline, the record is `NaN` and nothing throws.

# Algorithm

 1. For the index methods, view the rows `test_idx` and the columns `cols` of `rd` with [`port_opt_view`](@ref).
 2. Give a failed result with no weights the weights of a failed fold with [`fold_result`](@ref). View the weights and the window at the Investable Mask of `res` with [`investable_fold_view`](@ref). The fee of the result is on the investable universe already, and is not viewed.
 3. Override the clock of the fee with `fa` through [`override_fee_amortisation`](@ref).
 4. Set every non-finite entry of the window to zero with [`filter_held_gaps`](@ref), giving `Xf`. A Held Gap warns, or raises an `ArgumentError` under `strict`, through [`strict_diagnostic`](@ref).
 5. Compute the net return series from the weights, `Xf`, the fee and `wd` with [`calc_net_returns`](@ref).
 6. Choose the weights the drift starts from with [`held_start_weights`](@ref), from the return code, the weights and `w_prev` viewed at the mask.
 7. Drift them over `Xf` under `hwd` with [`held_weights_result`](@ref), giving the record and the ruined members.
 8. Warn about the ruined members with [`warn_ruined_members`](@ref), and mark them failed with [`mark_ruined_members`](@ref).
 9. Collapse the data aligned to the series with [`reconstruct_rd`](@ref).
10. Expand the record to the caller's universe with [`expand_held_weights`](@ref), because the turnover of the next fold reads it, and build the [`PredictionResult`](@ref). The index methods record `test_idx` in its `idx`, and the whole-sample method records `nothing`, because it cannot know which rows of a larger returns data `rd` holds.

The method over `test_idxs` runs the method over one `test_idx` for each fold.

# Arguments

  - `res::AbstractNonFiniteAllocationOptimisationResult`: Fitted optimisation result.
  - `rd::ReturnsResult`: Returns data for the prediction period.
  - `test_idx`: Observation index or vector of observation indices for the test fold.
  - `cols`: Column selector. Defaults to `:` (all assets).

# Keyword Arguments

  - `wd::Option{<:AbstractWeightDrift} = nothing`: The Weight Drift of the series, or `nothing` for a series formed from the target weights.
  - `hwd::Option{<:AbstractWeightDrift} = wd`: The drift of the Held Weights record, or `nothing` for no record. The schemes pass [`held_weights_drift`](@ref)`(wd, pws)`, so a Previous-Weights Source records the held weights of a series that is not drifted.
  - `fa::Option{<:AbstractFeeAmortisation} = nothing`: The clock the series charges the two fixed fee terms on, or `nothing` to inherit the clock the fee itself states.
  - `store_weight_path::Bool = false`: Whether the record stores the weight path, in place of rebuilding it on demand.
  - `strict::Bool = false`: Whether a Held Gap raises an `ArgumentError` rather than warning.
  - `w_prev::Option{<:VecNum_VecVecNum} = nothing`: The previous weights the fold was handed, which a failed fold holds under a drift, or `nothing`.

# Returns

  - [`PredictionResult`](@ref) or vector of [`PredictionResult`](@ref).

# Related

  - [`fit_predict`](@ref)
  - [`fit_and_predict`](@ref)
  - [`PredictionResult`](@ref)
  - [`MultiPeriodPredictionResult`](@ref)
  - [`extract_fees`](@ref)
  - [`override_fee_amortisation`](@ref)
  - [`held_start_weights`](@ref)
"""
function StatsAPI.predict(res::AbstractNonFiniteAllocationOptimisationResult,
                          rd::ReturnsResult; wd::Option{<:AbstractWeightDrift} = nothing,
                          hwd::Option{<:AbstractWeightDrift} = wd,
                          fa::Option{<:AbstractFeeAmortisation} = nothing,
                          store_weight_path::Bool = false, strict::Bool = false,
                          w_prev::Option{<:VecNum_VecVecNum} = nothing)
    # The window is viewed at the Investable Mask first, so the column of an asset the fit
    # found non-investable is never read, and the Held Gaps of the reduced window are
    # zeroed once, before the series is formed and before a drift compounds on it. The
    # fees are already on that universe, because the result carries what it solved on. The
    # record expands back to the caller's universe on the way out, because the next fold's
    # turnover reads its held weights.
    res = fold_result(res, rd.X)
    imsk = result_investable_mask(res)
    w, rdv, fees = investable_fold_view(imsk, res.w, rd, extract_fees(res, nothing))
    # The clock the series is charged on is the caller's, not the fit's: `fa` overrides
    # `fees.fa` here and reaches nothing the result carries, so `res.fees` still states
    # what the optimiser priced. A `nothing` `fa` inherits and rebuilds no fee.
    fees = override_fee_amortisation(fees, fa)
    Xf = filter_held_gaps(w, rdv.X, strict; nx = rdv.nx)
    X = calc_net_returns(w, Xf, fees, wd, rdv.ts)
    w0 = held_start_weights(res.retcode, w, investable_weights_view(imsk, w_prev))
    (hw, ruined) = held_weights_result(hwd, w0, Xf, store_weight_path, rdv.ts)
    warn_ruined_members(wd, ruined, length(res.w))
    res = mark_ruined_members(res, ruined)
    rdv = reconstruct_rd(res, rdv, X, hw, w)
    return PredictionResult(; res = res, rd = rdv, hw = expand_held_weights(imsk, hw))
end
function StatsAPI.predict(res::AbstractNonFiniteAllocationOptimisationResult,
                          rd::ReturnsResult, test_idx::VecInt, cols = :;
                          wd::Option{<:AbstractWeightDrift} = nothing,
                          hwd::Option{<:AbstractWeightDrift} = wd,
                          fa::Option{<:AbstractFeeAmortisation} = nothing,
                          store_weight_path::Bool = false, strict::Bool = false,
                          w_prev::Option{<:VecNum_VecVecNum} = nothing)
    rdi = port_opt_view(rd, test_idx, cols)
    res = fold_result(res, rdi.X)
    fees = extract_fees(res, nothing)
    # The mask view and the Held Gap filter, in that order — see the whole-sample method.
    imsk = result_investable_mask(res)
    w, rdi, fees = investable_fold_view(imsk, res.w, rdi, fees)
    fees = override_fee_amortisation(fees, fa)
    obs = drift_observations(rdi.ts, test_idx)
    Xf = filter_held_gaps(w, rdi.X, strict; nx = rdi.nx)
    X = calc_net_returns(w, Xf, fees, wd, obs)
    w0 = held_start_weights(res.retcode, w, investable_weights_view(imsk, w_prev))
    (hw, ruined) = held_weights_result(hwd, w0, Xf, store_weight_path, obs)
    warn_ruined_members(wd, ruined, length(res.w))
    res = mark_ruined_members(res, ruined)
    rdi = reconstruct_rd(res, rdi, X, hw, w)
    return PredictionResult(; res = res, rd = rdi, hw = expand_held_weights(imsk, hw),
                            idx = test_idx)
end
function StatsAPI.predict(res::AbstractNonFiniteAllocationOptimisationResult,
                          rd::ReturnsResult, test_idxs::VecVecInt, cols = :; kwargs...)
    return [StatsAPI.predict(res, rd, test_idx, cols; kwargs...) for test_idx in test_idxs]
end
"""
    fit_and_predict(opt, rd::ReturnsResult, cv::NonSeqCVER, cv_res = split(cv, rd); cols, ex, id) -> MultiPeriodPredictionResult
    fit_and_predict(opt, rd::ReturnsResult, cv::CombCVER, cv_res = split(cv, rd); cols, ex) -> PopulationPredictionResult
    fit_and_predict(opt, rd::ReturnsResult, train_idx, test_idx, cols = :; kwargs...) -> PredictionResult
    fit_and_predict(est::ScheduledOnlineEstimator, data::Prices_RR, train_idx, test_idx, cols = :; kwargs...) -> PredictionResult
    fit_and_predict(res::AbstractNonFiniteAllocationOptimisationResult, rd::ReturnsResult, train_idx, test_idx, cols = :; kwargs...) -> PredictionResult
    fit_and_predict(pipe::AbstractPipelineEstimator, data::Prices_RR, train_idx, test_idx, cols = :; kwargs...) -> PredictionResult
    fit_and_predict(res::AbstractPipelineResult, data::Prices_RR, train_idx, test_idx, cols = :; kwargs...) -> PredictionResult

Fit an optimisation estimator on training data and predict on test data using cross-validation.

The method over a scheme `cv` predicts over every fold of `cv`. The methods without a scheme predict over one train/test split, or apply a result that is already fitted.

The method over a scheme takes the split `cv_res` of `rd` by `cv` as its fourth argument, and the default splits `rd` there. A search splits its scheme once and passes the split to the call of each candidate. So every candidate scores the same folds, and a [`MultipleRandomised`](@ref) with no `seed` draws from its `rng` once. The scheme stays an argument, because the method reads its evaluation settings and its fold predicates.

A combinatorial `cv` takes its own method, because its folds recombine into several paths and not one. That method regroups the fold predictions by path, and returns one [`MultiPeriodPredictionResult`](@ref) per path in a [`PopulationPredictionResult`](@ref).

The estimator form reads a `train_idx` of `nothing` as *the estimator holds its window*. It reads the estimator out through `optimise(opt)` in place of a fit over `port_opt_view(rd, train_idx, cols)`, and predicts over `test_idx` as before. The online arm of [`fold_loop`](@ref) reads a fold out this way. It is also the public entry for an estimator stepped by hand, warmed up with [`update_online_estimator`](@ref) and folded with [`partial_fit!`](@ref). `fit_and_predict(opt, rd, nothing, test_idx)` on a stepped estimator equals `fit_and_predict(opt, rd, train_idx, test_idx)` on the cold one over the same rows. The two arms belong to [`fit_fold_result`](@ref), and the method is defined beside them.

A [`ScheduledOnlineEstimator`](@ref), which the Result of an online run with a Step Schedule carries, passes the call to the estimator of its last fold.

The result form is fitted already, so it ignores `train_idx`. The fold loop passes the same arguments to an estimator and to a result, and the type of the estimator of the fold selects the form. Each form over one split passes its keywords to [`predict`](@ref).

The two pipeline methods take price data or returns data. They call only `fit` and `predict`, so they serve every [`AbstractPipelineEstimator`](@ref) and every [`AbstractPipelineResult`](@ref). The estimator method fits the pipeline over the rows `train_idx` and the columns `cols` with [`pipeline_fold_fit`](@ref), or reads a stepped pipeline out when `train_idx` is `nothing`. It then predicts over `test_idx` with [`predict(res::PipelineResult, data::AbstractPricesResult, window)`](@ref). The result method is fitted already, and predicts over `test_idx`.

# Algorithm

For a scheme `cv` that is not combinatorial:

 1. Read `train_idx` and `test_idx` from `cv_res`.
 2. Check that the folds are not shuffled with [`assert_unshuffled_folds`](@ref).
 3. Read the evaluation settings of `cv` with [`fold_evaluation`](@ref), and the drift of the Held Weights record with [`held_weights_drift`](@ref).
 4. Run the folds with [`fold_loop`](@ref). Each fold fits its estimator on its training rows and predicts over its test rows, giving one [`PredictionResult`](@ref) per fold, in split order.
 5. Concatenate the folds into a [`MultiPeriodPredictionResult`](@ref) carrying `id`.

# Arguments

  - `opt`: Optimisation estimator or an existing optimisation result.
  - `rd::ReturnsResult`: Returns data.
  - `cv::NonSeqCVER`: Non-sequential cross-validation estimator or result, such as [`KFold`](@ref).
  - `cv::CombCVER`: Combinatorial cross-validation estimator or result ([`CombinatorialCrossValidation`](@ref)).
  - $(arg_dict[:cv_res])
  - `train_idx::Option{<:VecInt}`: Training indices of one split, or `nothing` to read a stepped estimator out.
  - `test_idx::VecInt_VecVecInt`: Test indices of one split, one vector or one vector per window.
  - `cols = :`: Column selector of one split.

# Keyword Arguments

  - `cols = :`: Column selector of the forms over a scheme.
  - `ex::FLoops.Transducers.Executor = FLoops.ThreadedEx()`: Executor of the folds that run in parallel.
  - `id = nothing`: Identifier of the path.
  - `kwargs...`: The keywords of [`predict`](@ref), `wd`, `hwd`, `fa`, `store_weight_path`, `strict` and `w_prev`, which the forms over one split pass on.

# Validation

  - A form over one split raises the `MethodError` of [`predict`](@ref) for a keyword that `predict` does not take.

# Returns

  - [`MultiPeriodPredictionResult`](@ref), [`PopulationPredictionResult`](@ref), or [`PredictionResult`](@ref).

# Related

  - [`predict(res::AbstractNonFiniteAllocationOptimisationResult, rd::ReturnsResult)`](@ref)
  - [`optimise`](@ref)
  - [`fit_fold_result`](@ref)
  - [`KFold`](@ref)
  - [`CombinatorialCrossValidation`](@ref)
"""
function fit_and_predict(res::AbstractNonFiniteAllocationOptimisationResult,
                         rd::ReturnsResult, ::Option{<:VecInt}, test_idx::VecInt_VecVecInt,
                         cols = :; kwargs...)
    return StatsAPI.predict(res, rd, test_idx, cols; kwargs...)
end
"""
    sort_predictions(res::VecVecInt, predictions::VecPredRes) -> VecPredRes
    sort_predictions(res::AbstractCrossValidationResult, predictions::VecPredRes) -> VecPredRes

Sort the prediction results of the folds by the first observation of their test windows.

The function returns a sorted copy, and does not change `predictions`. The key is the first entry of each test window, so the folds come back in time order when each window starts at its earliest row, which is true of every scheme in the library.

[`CombinatorialCrossValidationResult`](@ref) has its own method with a different shape and a different job. Its folds do not form one timeline, so that method takes a vector of per-split vectors and regroups them by path into [`MultiPeriodPredictionResult`](@ref)s.

# Algorithm

 1. Check that every test window holds unique indices.
 2. Compute the permutation that sorts the test windows by their first entry, giving `idx`.
 3. Return `predictions[idx]`.

# Arguments

  - `res`:

      + `::VecVecInt`: Vector of test index vectors.
      + `::AbstractCrossValidationResult`: Cross validation result object, uses the test indices stored in `res.test_idx`.

  - `predictions`: Vector of prediction results, one per fold, in split order.

# Validation

  - Every test window holds unique indices, else an `ArgumentError` is raised.

# Returns

  - A new vector of the predictions, sorted.

# Related

  - [`fit_and_predict`](@ref)
  - [`path_fit_and_predict`](@ref)
  - [`CombinatorialCrossValidationResult`](@ref)
"""
function sort_predictions(test_idx::VecVecInt, predictions::VecPredRes)
    @argcheck(all(x -> allunique(x), test_idx), "Test indices must be unique.")
    idx = sortperm(test_idx; by = x -> x[1])
    return predictions[idx]
end
function sort_predictions(res::AbstractCrossValidationResult, predictions::VecPredRes)
    return sort_predictions(res.test_idx, predictions)
end
"""
    cv_sequential_info()

Build the informational message emitted when a cross-validation run runs its folds
sequentially. [`run_folds`](@ref) is the only site that emits it, and it is the sequential
loop, so the message states the two facts that sent the run there rather than quoting a
value back.

The two facts are the conjunction [`fold_loop`](@ref) computes. The fold enumeration of the
scheme is a timeline ([`folds_are_time_ordered`](@ref)), and the estimator needs the
previous fold's weights ([`needs_previous_weights`](@ref)). Either one alone leaves the
folds independent. Time dependence is neither of them: a [`TimeDependent`](@ref) schedule is
known for every fold before the loop starts, so [`fold_loop`](@ref) resolves it in parallel.

# Returns

  - `String`: The message.

# Related

  - [`run_folds`](@ref)
  - [`fold_loop`](@ref)
  - [`folds_are_time_ordered`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function cv_sequential_info()
    return "Running cross-validation sequentially because the folds of the cross-validation scheme are a timeline (folds_are_time_ordered(cv) == true) and the optimiser must use the previous optimisation's weights (needs_previous_weights(opt) == true). The second fact is because somewhere within the optimisation estimator is contained at least one of the following:\n\t- Turnover and/or TurnoverEstimator,\n\t- BudgetCosts and/or BudgetMarketImpact,\n\t- WeightsTracking,\n\t- TurnoverRiskMeasure,\n\t- custom constraints which use asset weights,\n\t- custom objective penalties which use asset weights,\n\t- a time-dependent constraint whose entries need previous weights (e.g. a PreviousWeightsFunction).\nTo enable parallel processing please either mark the weights as fixed or remove the offending component(s). Time-dependent constraints alone do not force sequential processing."
end
"""
    parallel_folds(fit_fold, n::Integer, ex::FLoops.Transducers.Executor,
                   ::Type{ElT} = PredictionResult)

Run `n` cross-validation folds in parallel over the executor `ex`. `ElT` is the element type of
the result of one fold: a single [`PredictionResult`](@ref) for a time-ordered scheme, and a
`Vector{PredictionResult}` for the multi-path combinatorial scheme.

This is the sibling of [`run_folds`](@ref). A fold here takes no previous fold, so `fit_fold`
takes the fold index alone. [`fold_loop`](@ref) decides which of the two runs.

`ElT` is a *positional* `::Type{ElT}` argument, not a keyword, so a method always
specialises on it and `Vector{ElT}(undef, n)` is built at compile time. The value of a
keyword survives only by constant propagation, which one forwarding call can lose.

# Algorithm

 1. Allocate `predictions = Vector{ElT}(undef, n)`.
 2. For each `i in 1:n`, in parallel over `ex`, set `predictions[i] = fit_fold(i)`.

# Related

  - [`run_folds`](@ref)
  - [`fold_loop`](@ref)
  - [`fit_and_predict`](@ref)
"""
function parallel_folds(fit_fold, n::Integer, ex::FLoops.Transducers.Executor,
                        ::Type{ElT} = PredictionResult) where {ElT}
    predictions = Vector{ElT}(undef, n)
    FLoops.@floop ex for i in 1:n
        predictions[i] = fit_fold(i)
    end
    return predictions
end
"""
    run_folds(fit_fold, n::Integer, ::Type{ElT} = PredictionResult; pws = nothing)

Run `n` cross-validation folds in order, and emit [`cv_sequential_info`](@ref).

`prev` is the last fold whose weights the next fold can be handed. Fold 1 takes `nothing`,
because it has no fold behind it. A failed fold is skipped, and the fold before it stays
`prev`. The caller uses `prev` to thread its weights into fold `i`. `pws` is the
Previous-Weights Source of the scheme, and it decides what [`threads_weights`](@ref) tests.

[`fold_loop`](@ref) is the only caller, and it calls this loop only when the folds are a
timeline *and* the estimator needs the weights of the previous fold. The loop therefore takes
no executor, and its sibling [`parallel_folds`](@ref) runs every other case. `ElT` is a
*positional* `::Type{ElT}` argument for the reason that [`parallel_folds`](@ref) gives.

# Algorithm

 1. Emit [`cv_sequential_info`](@ref) as an `@info` message.
 2. Allocate `predictions = Vector{ElT}(undef, n)`, and set `prev = nothing`.
 3. For each `i in 1:n` in order, set `predictions[i] = fit_fold(i, prev)`.
 4. After fold `i`, set `prev` with [`advance_previous_fold`](@ref): `predictions[i]` when [`threads_weights`](@ref) holds of it, and `prev` unchanged otherwise.

# Related

  - [`parallel_folds`](@ref)
  - [`fold_loop`](@ref)
  - [`threads_weights`](@ref)
  - [`cv_sequential_info`](@ref)
  - [`folds_are_time_ordered`](@ref)
  - [`fit_and_predict`](@ref)
"""
function run_folds(fit_fold, n::Integer, ::Type{ElT} = PredictionResult;
                   pws = nothing) where {ElT}
    @info(cv_sequential_info(), maxlog = log_limit(:info), _id = @log_id())
    predictions = Vector{ElT}(undef, n)
    prev = nothing
    for i in 1:n
        predictions[i] = fit_fold(i, prev)
        prev = advance_previous_fold(pws, prev, predictions[i])
    end
    return predictions
end
"""
    advance_previous_fold(pws, prev, pred::PredictionResult)

Give the fold the next fold is handed: `pred` when [`threads_weights`](@ref) holds of it, `prev` otherwise.

[`run_folds`](@ref) and [`online_folds`](@ref) both call it, so the two sequential loops advance by the same rule.

# Related

  - [`threads_weights`](@ref)
  - [`run_folds`](@ref)
  - [`online_folds`](@ref)
"""
function advance_previous_fold(pws, prev, pred::PredictionResult)
    return threads_weights(pws, pred) ? pred : prev
end
"""
    assert_unshuffled_folds(cv, train_idx)

Assert that the cross-validation scheme `cv` enumerates unshuffled folds.

A shuffled fold breaks the time order in which the fold loop, the [`TimeDependentContext`](@ref)
schedules and the rolling transforms read the rows of the fold. A scheme may leave gaps, as
purging, embargoing and the combinatorial splits do, but it must never reorder rows.

# Arguments

  - `cv`: The cross-validation scheme, or any value.
  - `train_idx`: The training indices of every fold.

# Validation

  - `cv` does not have a `shuffle` property set to `true`. The check reads the property by `hasproperty`, so it holds for a scheme a user defines. No scheme of the library has such a property.
  - The training indices of every fold increase strictly.
  - Either failure raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`fold_loop`](@ref)
  - [`fit_and_predict`](@ref)
  - [`cross_val_predict`](@ref)
"""
function assert_unshuffled_folds(cv, train_idx)
    # `hasproperty`, not `hasfield`: JET does not fold `hasfield` over a `Union` of schemes, and
    # reports the read of the field on every scheme of the `Union` that lacks it.
    @argcheck(!(hasproperty(cv, :shuffle) && getproperty(cv, :shuffle)),
              "Cross validation estimator must not be shuffled.")
    @argcheck(all(x -> all(>(zero(eltype(x))), diff(x)), train_idx),
              "Cross validation estimator must not be shuffled.")
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

One fold of a cross-validation scheme, as [`fold_loop`](@ref) hands it to its callback.

The record holds everything the fold loop gives its callback. `est` and `rd` are already
resolved: the loop took the asset view, swapped every [`TimeDependent`](@ref) schedule for its
value at fold `i`, and threaded in the weights of the previous fold. `train` and `test` are the
windows of this fold, so a callback never indexes `train_idx` or `test_idx` itself. `w_prev`
holds the weights that were threaded, a second time, so that a failed fold can hold them. They
are over the assets of `rd`.
[`held_start_weights`](@ref) reads it inside `predict`.

`train === nothing` says *the estimator holds its window*. The online arm of the loop,
[`online_folds`](@ref), hands its callback a `Fold` of that shape. `est` has already folded
every row of the training window through [`partial_fit!`](@ref), so a callback reads it out
with `optimise(est)` and no returns, in place of a fit over rows the record does not carry.
[`fit_and_predict`](@ref) takes a `train_idx` of `nothing` for that case, so the callback of every
entry point is the same under both arms.

The type is immutable and every field is concretely typed at the construction site, so the
record costs nothing at run time. [`fold_loop`](@ref) is the only site that builds one,
which is why there is no keyword constructor.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`fold_loop`](@ref)
  - [`TimeDependentContext`](@ref)
  - [`fit_and_predict`](@ref)
"""
@concrete struct Fold
    """
    Index of the fold within the scheme's `split` enumeration (1-based).
    """
    i
    """
    Number of folds in the enumeration.
    """
    n
    """
    The fold's resolved estimator: asset-viewed, schedule-swapped, weights-threaded.
    """
    est
    """
    The fold's (possibly asset-viewed) input data.
    """
    rd
    """
    The fold's training indices, or `nothing` when the estimator holds its window.
    """
    train
    """
    The fold's test indices.
    """
    test
    """
    The previous weights threaded into `est`, or `nothing` when there are none.
    """
    w_prev
end
"""
    folds_are_time_ordered(cv)

Return `true` if the fold enumeration of a cross-validation scheme is a timeline.

This is one half of the conjunction [`fold_loop`](@ref) computes, so a scheme states for
itself whether its folds carry history. A walk-forward, a multiple-randomised path, and any
scheme with no more specific method enumerate their folds in time order. Fold `i` has fold
`i - 1` behind it, so the loop may run the folds in order and thread the previous fold's
weights. [`needs_previous_weights`](@ref) is the other half, and it decides whether the loop
does so.

A [`NonSeqCVER`](@ref) scheme answers `false`. A k-fold and a combinatorial enumeration are
not timelines: each fold is independent of the others, so no fold has a previous fold, and
the loop runs them in parallel. A `KFold` training window holds rows that follow its test
window, so a quantity measured against another fold's weights is not a backtest reading.

The method is per type and takes the scheme itself, so inference reads the answer from the
type of `cv` and never needs the value. The fallback over `::Any` also answers `true` for
`nothing`, which is what [`fold_loop`](@ref) receives from a call site that holds no scheme.

# Related

  - [`fold_loop`](@ref)
  - [`NonSeqCVER`](@ref)
  - [`needs_previous_weights`](@ref)
  - [`cross_val_predict`](@ref)
"""
folds_are_time_ordered(::Any)::Bool = true
folds_are_time_ordered(::NonSeqCVER)::Bool = false

"""
$(DocStringExtensions.TYPEDEF)

The evaluation switches of a cross-validation scheme, in one record.

This type is an implementation detail and is not intended for direct use. [`fold_evaluation`](@ref) makes it. [`fold_loop`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`fold_evaluation`](@ref)
  - [`fold_loop`](@ref)
"""
@concrete struct FoldEvaluation
    """
    `wd`: The Weight Drift.
    """
    wd
    """
    `pws`: The Previous-Weights Source.
    """
    pws
    """
    `fa`: The Fee Clock of the fold's realised series.
    """
    fa
    """
    `store_weight_path`: The flag that stores a fold's weight path.
    """
    store_weight_path
    """
    `strict`: The flag that makes a Held Gap raise rather than warn.
    """
    strict
end
"""
    fold_evaluation(cv)

Read the evaluation switches of a cross-validation scheme, in one record.

Every scheme entry point reads the same settings before it runs its folds, and each scheme states them through a method of its own. A scheme that carries none of them, and a call site that holds a split result in place of the scheme that made it, reach the fallback. The fallback sets no drift, no drifted previous weights, no override of the fee clock, no stored weight path, and a Held Gap that warns.

The method is per type and takes the scheme itself, so inference reads the answer from the type of `cv`, exactly as [`folds_are_time_ordered`](@ref) does.

# Returns

  - `fe::FoldEvaluation`: The Weight Drift, the Previous-Weights Source, the Fee Clock of the fold's realised series, the flag that stores a fold's weight path, and the flag that makes a Held Gap raise rather than warn.

# Related

  - [`FoldEvaluation`](@ref)
  - [`folds_are_time_ordered`](@ref)
  - [`held_weights_drift`](@ref)
  - [`override_fee_amortisation`](@ref)
  - [`AbstractWeightDrift`](@ref)
  - [`AbstractPreviousWeightsSource`](@ref)
  - [`AbstractFeeAmortisation`](@ref)
  - [`fold_loop`](@ref)
"""
function fold_evaluation(::Any)
    return FoldEvaluation(nothing, nothing, nothing, false, false)
end
"""
    folds_are_stepped(cv)

Whether [`fold_loop`](@ref) fits each fold of `cv` by the online step, or by a refit from the fold's training window.

`false` is a refit every fold, which is what every scheme answers unless it is an Online Scheme: an [`Online`](@ref) around a walk-forward, built by [`OnlineIndexWalkForward`](@ref), [`OnlineDateWalkForward`](@ref) or [`OnlineHindsightSplit`](@ref), answers `true` through a method of its own, and a [`MultipleRandomised`](@ref) answers for the walk-forward it wraps. A plain scheme, a split result, and a call site that holds no scheme reach this fallback.

The method is per type and takes the scheme itself, so inference reads the answer from the type of `cv`, exactly as [`fold_evaluation`](@ref) and [`folds_are_time_ordered`](@ref) do, and the arm that cannot run is eliminated.

# Related

  - [`Online`](@ref)
  - [`fold_evaluation`](@ref)
  - [`folds_are_time_ordered`](@ref)
  - [`fold_loop`](@ref)
"""
folds_are_stepped(::Any)::Bool = false
"""
    fold_loop(fit_fold, est, n::Integer, ex::FLoops.Transducers.Executor,
              ::Type{ElT} = PredictionResult; rd, train_idx, test_idx,
              path_id = nothing, cv = nothing, fold_view = nothing, pws = nothing)

Run the `n` folds of a cross-validation scheme over `est`, and resolve the estimator of each
fold before the callback sees it.

This is the fold loop of the package. Every cross-validation entry point goes through it, the
optimiser-level schemes and the [`Pipeline`](@ref) ones alike. The callback takes the one
[`Fold`](@ref) record, so a call site names what it reads (`fold.est`, `fold.train`) and does
not rely on the position of an argument.

The loop is also the one site that decides how the folds run, and it has three arms. The online
arm, [`online_folds`](@ref), runs when the scheme is an Online Scheme. It warms one estimator up
on the first training window, folds the new rows of each fold into it, and hands the callback a
[`Fold`](@ref) whose `train` is `nothing`. Steps 5 and 6 below run on a per-fold copy of the
threaded estimator, and a schedule that the *step* reads is resolved earlier in the same fold
through [`swap_step_schedules`](@ref). Otherwise the folds run in order only when the folds of `cv`
are a timeline *and* `est` needs the weights of the previous fold. Every other case runs in
parallel, because such a fold does not depend on the other folds.

The loop reads the three predicates of `cv` by type, so inference folds the choice and removes
the arms that cannot run. A `Bool` keyword cannot do this: its value survives only by constant
propagation, which one call can lose, and the sequential arm is then inferred where it can never
run. The two path-level sites, of the optimiser and of the Pipeline, pass the
[`MultipleRandomised`](@ref) that they run, which answers for the walk-forward that it wraps.

`ElT` is the element type of the result of one fold: a single [`PredictionResult`](@ref) for a
time-ordered scheme, and a `Vector{PredictionResult}` for the multi-path combinatorial scheme.
It is positional for the reason that [`parallel_folds`](@ref) gives.

`PredictionResult` is a `UnionAll`, so the loop fills a vector of an abstract element type. The
loop does not narrow the folds. [`MultiPeriodPredictionResult`](@ref) narrows them to their one
concrete type, which does not hold the type of the optimiser, because `res` is not a type
parameter of [`PredictionResult`](@ref).

The arms run under [`IN_FOLD`](@ref). The walk of step 5 below does not enter a tuple, a Pair or a field whose type is not concrete. A schedule below one stays in place, and [`reset_time_dependent_fit`](@ref) refuses it at the fit that reads it.

# Algorithm

 1. When `est` [`is_time_dependent`](@ref), check the number of folds against its schedules with [`assert_time_dependent_fold_count`](@ref).
 2. When `cv` is not an Online Scheme ([`folds_are_stepped`](@ref)), refuse an [`Online`](@ref) anywhere in `est` with [`assert_batch_entry`](@ref). When `n > 1`, refuse a [`ReturnsTracking`](@ref) series too, with [`assert_folds_track_no_series`](@ref). The batch arms refit every fold from its training window and run no warm-up, so the loop refuses both once here and not once per fold on the workers of `ex`.
 3. Choose the arm: [`online_folds`](@ref) for an Online Scheme; [`run_folds`](@ref) when [`folds_are_time_ordered`](@ref) holds of `cv` and `est` [`needs_previous_weights`](@ref); and [`parallel_folds`](@ref) otherwise.
 4. For fold `i`, take the view of `(est, rd)` that `fold_view(i)` gives, or `(est, rd)` when `fold_view` is `nothing`. An asset-resampling scheme gives a view.
 5. Read the previous weights with [`previous_weights`](@ref), and place them on the assets of the input data with [`place_fold_weights`](@ref), giving `w_prev`. Swap every [`TimeDependent`](@ref) schedule for its value at fold `i` against a [`TimeDependentContext`](@ref). The swap runs first, so a per-fold entry that it swaps in also receives the weights of step 6.
 6. When `w_prev` is not `nothing` and `est` needs previous weights, thread them in through [`factory`](@ref). [`one_previous_portfolio`](@ref) refuses the population of a frontier, because no one portfolio of it is the previous one.
 7. Call `fit_fold` with the [`Fold`](@ref) of fold `i`.

# Returns

  - `predictions::Vector{ElT}`: One result per fold, in split order. Under a [`Resume`](@ref), the new folds only.
  - `opt`: The estimator that the online arm threaded, folded through the last training end, or
    `nothing` from the batch arms. The Result of an online walk-forward carries it.

# Related

  - [`Fold`](@ref)
  - [`online_folds`](@ref)
  - [`Resume`](@ref)
  - [`run_folds`](@ref)
  - [`parallel_folds`](@ref)
  - [`assert_unshuffled_folds`](@ref)
  - [`assert_folds_track_no_series`](@ref)
  - [`folds_are_stepped`](@ref)
  - [`folds_are_time_ordered`](@ref)
  - [`fit_and_predict`](@ref)
  - [`cross_val_predict`](@ref)
"""
function fold_loop(fit_fold, est, n::Integer, ex::FLoops.Transducers.Executor,
                   ::Type{ElT} = PredictionResult; rd, train_idx, test_idx,
                   path_id = nothing, cv = nothing, fold_view = nothing,
                   pws = nothing) where {ElT}
    # The folds are a `Vector{ElT}` with `ElT = PredictionResult`. The Result that holds them
    # narrows them (ADR 0067, amendment of 2026-11-18).
    td_flag = is_time_dependent(est)
    if td_flag
        assert_time_dependent_fold_count(est, n)
    end
    if !folds_are_stepped(cv)
        assert_batch_entry(est, "the fold loop under a scheme that is not an Online Scheme")
        assert_folds_track_no_series(est, n)
    end
    # Each fold is a view that drops the snapshots of its future, so the graphs of the
    # whole data are checked here, before fold 1.
    assert_graph_entry(est, rd)
    prev_w_flag = needs_previous_weights(est)
    # The per-fold copy. `esti` is the fold's estimator before resolution: the configuration
    # in the batch arms, the threaded estimator in the online arm.
    function resolve(i, prev, esti, rdi, train)
        # A `Pipeline` keeps other assets at each fold, so its weights go back to the assets
        # of the input data, which every reader below indexes.
        w_prev = place_fold_weights(esti, rdi, prev, previous_weights(pws, prev))
        # Resolve time-dependent entries first, so a freshly swapped-in per-fold entry also
        # receives the previous weights from the factory pass below. The online arm builds
        # the same record earlier in the fold, for the schedules its step reads.
        if td_flag
            esti = update_time_dependent_estimator(esti,
                                                   TimeDependentContext(i, n, rdi,
                                                                        train_idx, test_idx,
                                                                        w_prev, path_id))
        end
        if !isnothing(w_prev) && prev_w_flag
            esti = factory(esti, one_previous_portfolio(esti, w_prev))
        end
        return fit_fold(Fold(i, n, esti, rdi, train, test_idx[i], w_prev))
    end
    function fold(i, prev)
        (esti, rdi) = isnothing(fold_view) ? (est, rd) : fold_view(i)
        return resolve(i, prev, esti, rdi, train_idx[i])
    end
    # All three predicates are per-type methods over the concretely-typed `cv` and `est`,
    # so inference decides the route from types alone and eliminates the arms that cannot
    # run. A `Bool` keyword would leave the `run_folds` arm inferred, and its
    # abstractly-typed `predictions[i - 1]` is a runtime dispatch. See the ADR 0067
    # amendments. The folds run under `IN_FOLD`, so a fit refuses a schedule that the walk
    # did not reach.
    return Base.ScopedValues.with(IN_FOLD => true) do
        if folds_are_stepped(cv)
            online_folds(resolve, est, n, ElT, path_id; rd = rd, train_idx = train_idx,
                         test_idx = test_idx, fold_view = fold_view, pws = pws)
        elseif folds_are_time_ordered(cv) && prev_w_flag
            (run_folds(fold, n, ElT; pws = pws), nothing)
        else
            (parallel_folds(i -> fold(i, nothing), n, ex, ElT), nothing)
        end
    end
end
function fit_and_predict(opt::OptE_Opt_TD, rd::ReturnsResult, cv::NonSeqCVER,
                         cv_res::AbstractNonSequentialCrossValidationResult = split(cv, rd);
                         cols = :, ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                         id = nothing)
    (; train_idx, test_idx) = cv_res
    assert_unshuffled_folds(cv, train_idx)
    (; wd, pws, fa, store_weight_path, strict) = fold_evaluation(cv)
    hwd = held_weights_drift(wd, pws)
    predictions, _ = fold_loop(opt, length(train_idx), ex; rd = rd, train_idx = train_idx,
                               test_idx = test_idx, cv = cv, pws = pws) do fold
        return fit_and_predict(fold.est, fold.rd, fold.train, fold.test, cols; wd = wd,
                               hwd = hwd, fa = fa, store_weight_path = store_weight_path,
                               strict = strict, w_prev = fold.w_prev)
    end
    return MultiPeriodPredictionResult(; pred = predictions, id = id)
end
"""
    assert_prediction_series(names::Option{<:VecStr}, A::Option{<:MatNum},
                             X::Option{<:VecNum_VecVecNum}, ts::Option{<:VecDate},
                             nsym::Symbol, sym::Symbol) -> nothing

Check one named matrix of a [`PredictionReturnsResult`](@ref), the factor returns or the Exogenous Series, against the portfolio series and the timestamps.

The matrix rides beside the portfolio series `X` on the observation axis, so it holds one row per observation of each series of `X`, and one per timestamp.

# Arguments

  - `names`: The column names, or `nothing`.
  - `A`: The matrix, `observations × columns`, or `nothing`.
  - `X`: The portfolio series, one vector or one vector per member of a population, or `nothing`.
  - `ts`: The timestamps, or `nothing`.
  - `nsym`: The name of the names field, which the messages print.
  - `sym`: The name of the matrix field, which the messages print.

# Validation

  - The rules of [`check_names_and_returns_matrix`](@ref).
  - When `A` and `X` are given, every series of `X` has `size(A, 1)` entries. Raises a `DimensionMismatch`.
  - When `A` and `ts` are given, `length(ts) == size(A, 1)`. Raises a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`PredictionReturnsResult`](@ref)
  - [`check_names_and_returns_matrix`](@ref)
"""
function assert_prediction_series(names::Option{<:VecStr}, A::Option{<:MatNum},
                                  X::Option{<:VecNum_VecVecNum}, ts::Option{<:VecDate},
                                  nsym::Symbol, sym::Symbol)::Nothing
    check_names_and_returns_matrix(names, A, nsym, sym)
    return assert_prediction_series(A, X, ts, sym)
end
function assert_prediction_series(::Nothing, X::Option{<:VecNum_VecVecNum},
                                  ts::Option{<:VecDate}, sym::Symbol)
    return nothing
end
function assert_prediction_series(A::MatNum, X::Option{<:VecNum_VecVecNum},
                                  ts::Option{<:VecDate}, sym::Symbol)::Nothing
    n = size(A, 1)
    if isa(X, VecNum)
        @argcheck(length(X) == n,
                  DimensionMismatch("X must have one entry per row of $sym, got length(X) = $(length(X)) and size($sym, 1) = $n"))
    elseif isa(X, VecVecNum)
        @argcheck(all(x -> length(x) == n, X),
                  DimensionMismatch("each element of X must have the same length as the number of rows in $sym"))
    end
    if !isnothing(ts)
        @argcheck(length(ts) == n,
                  DimensionMismatch("ts must have one entry per row of $sym, got length(ts) = $(length(ts)) and size($sym, 1) = $n"))
    end
    return nothing
end

export fit, fit_predict
public folds_are_time_ordered
