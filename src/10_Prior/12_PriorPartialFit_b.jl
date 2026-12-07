"""
    partial_fit!(pe::EmpiricalPrior, X::VecNum_MatNum, F::Option{<:VecNum_MatNum} = nothing;
                 kwargs...)

Folds observations into an [`EmpiricalPrior`](@ref), which folds its moments and carries its rows.

The method dispatches on the type of the prior alone. It passes `pe.cache` and `pe.horizon` to [`empirical_partial_fit!`](@ref), a private function with one method for each type of the state and of the horizon. No state or a [`PriorCarryState`](@ref) takes the carry. Any other state, such as the [`SampleBufferState`](@ref) of [`Online`](@ref), takes the refit of every prior. That is the generic method of `partial_fit!` over a matrix. A field added to the prior then leaves the method of each state unchanged.

`pe.me` and `pe.ce` fold exactly, so a step of the prior is their two steps and an append to the carried rows. The cost of a step grows with the square of the number of assets, and does not grow with the number of observations already folded. The cost of a refit from a buffer grows with that number too. This difference is the reason the carry route exists. A call with no data that is written as `prior(pe, sample_buffer(pe.cache))` passes every parity test and discards both exact folds, so a review must refuse that form.

The two carry methods of each form of `X` differ in one line. The method with no horizon folds the observation as it is. The horizon method folds `log1p` of the observation, because the batch horizon method fits its moments on log returns. It carries the observation itself, because the [`LowOrderPrior`](@ref) it returns carries the arithmetic returns that the caller passed. A buffer of log rows would change the matrix that every scenario risk measure reads.

A matrix of observations can carry the marks `gaps` of its Shared Series gaps, see [`shared_series_gaps`](@ref). A batch fit drops a marked observation, so the two members fold the unmarked observations alone, and the carry state keeps every observation with its mark, because the Fold Context of an optimiser holds one row for each observation. The call with no data reads the unmarked rows, see [`shared_series_buffer`](@ref).

A member that does not fold, such as a `SemiMoment` covariance or a composite whose `mp.alg` reads the sample, stays as it is under [`fold_member`](@ref), and `prior(pe)` with no data refits it over the carried rows. So a caller writes the estimator that they would write in batch, and no member keeps a second copy of the sample.

The fold takes a factor observation and drops it, because `prior(EmpiricalPrior(), X, F)` declares `F` and never reads it. The fold has the arity of the batch verb, so an outer estimator that passes `F` down its tree meets no `MethodError` here. [`needs_factor_returns`](@ref) answers `false` for this estimator, so no estimator above it keeps a factor row for it.

# Algorithm

 1. Pass `pe.cache` and `pe.horizon` to [`empirical_partial_fit!`](@ref). A state other than a [`PriorCarryState`](@ref) takes the generic method of `partial_fit!` over a matrix, and steps 2 to 6 do not run.
 2. Orient a matrix `X` and a matrix `iv` to `observations × assets` with `dims_oriented`, transposing them when `dims == 2`. Under a matrix `X`, take its unmarked observations and their active mask with [`shared_series_member_rows`](@ref).
 3. Under the horizon method, take `log1p` of the observations of step 2.
 4. Fold `pe.me` and `pe.ce` through [`fold_carry_members`](@ref), on the observations of step 3 under the horizon method and on the observations of step 2 otherwise. At the first step, when `pe.cache` is `nothing`, it first refuses a member that holds a state.
 5. Append every arithmetic observation, with `iv`, `ivpa` and the marks `gaps`, to the carry state through [`fold_carry`](@ref). The carry state records the Coverage Universe of the unmarked observations. No member that folds reads `iv`, and a member that does not fold reads it from the carried buffer at the call with no data.
 6. Under the horizon method, join the Coverage Universe of the log-returns of step 3 to that record with [`fold_coverage`](@ref). A return of -1 has no finite log, so the asset leaves the record, as it leaves the batch fit. Return the estimator with its members and its `cache` field rebound.

# Arguments

  - `pe`: Empirical prior estimator.
  - `X`: Observations to fold. A matrix holds one observation per row when `dims == 1`, and one per column when `dims == 2`. A vector is one observation across the assets.
  - `F`: The factor observations beside `X`, or `nothing`. The fold drops them, as the batch verb does.
  - $(arg_dict[:dims])
  - `iv`: The implied volatilities of the observations, oriented as `X` is, or `nothing`. The carry state records them.
  - `ivpa`: The implied volatility risk premium adjustment, or `nothing`. The carry state pins it.
  - `gaps`: Under a matrix `X`, one mark for each observation, `true` at an observation with a Shared Series gap, or `nothing`. The carry state records them.
  - `kwargs...`: Additional keyword arguments, forwarded to the two members and to the carry state.

# Validation

  - $(val_dict[:dims])
  - Every condition that the fold of `pe.me` or `pe.ce` checks. A member that holds observation weights refuses the fold with an `ArgumentError` that names the member, because a weight vector reweights every past observation when a new one arrives.
  - At the first step, no member holds a partial-fit state, see [`assert_cold_carry_entry`](@ref). The carried rows start empty, so a warm member would read rows that the carried rows, the refitted members and `X` do not read. An `ArgumentError` that names the path of the state is thrown otherwise.
  - Under a state other than a [`PriorCarryState`](@ref), the rules of the generic method of `partial_fit!` over a matrix.

# Returns

  - `pe`: The estimator, with its members folded and its `cache` field rebound.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`PriorCarryState`](@ref)
  - [`prior`](@ref)
  - [`fold_carry_members`](@ref)
  - [`fold_carry`](@ref)
  - [`shared_series_member_rows`](@ref)
"""
function partial_fit!(pe::EmpiricalPrior, X::VecNum_MatNum,
                      F::Option{<:VecNum_MatNum} = nothing; kwargs...)
    return empirical_partial_fit!(pe, X, F, pe.cache, pe.horizon; kwargs...)
end
"""
    empirical_partial_fit!(pe::EmpiricalPrior, X::VecNum_MatNum, F::Option{<:VecNum_MatNum},
                           cache::Option{<:PriorCarryState}, horizon::Option{<:Number};
                           kwargs...)
    empirical_partial_fit!(pe::EmpiricalPrior, X::VecNum_MatNum, F::Option{<:VecNum_MatNum},
                           cache::AbstractPartialFitState, horizon::Option{<:Number};
                           kwargs...)

Folds observations into an [`EmpiricalPrior`](@ref), by the type of its state and of its horizon.

[`partial_fit!`](@ref) passes `pe.cache` and `pe.horizon` here, and its docstring states the fold. The function is private, so no call can pass a state or a horizon that differs from the fields of `pe`. No state or a [`PriorCarryState`](@ref) takes the carry, one method for each form of `X` and each type of the horizon. Any other state takes the generic method of `partial_fit!` over a matrix.

# Arguments

  - `pe`: Empirical prior estimator.
  - `X`: Observations to fold, as in [`partial_fit!`](@ref).
  - `F`: The factor observations beside `X`, or `nothing`. The fold drops them.
  - `cache`: The state of `pe`, `pe.cache`.
  - `horizon`: The horizon of `pe`, `pe.horizon`.
  - `kwargs...`: The keyword arguments of [`partial_fit!`](@ref).

# Validation

  - The rules of [`partial_fit!`](@ref).

# Returns

  - `pe`: The estimator, with its members folded and its `cache` field rebound.

# Related

  - [`partial_fit!`](@ref)
  - [`PriorCarryState`](@ref)
"""
function empirical_partial_fit!(pe::EmpiricalPrior, X::VecNum_MatNum,
                                F::Option{<:VecNum_MatNum}, ::AbstractPartialFitState,
                                ::Option{<:Number}; kwargs...)
    # A buffer takes the refit of every prior, the method that the prior reached before
    # it took a method of its own.
    return invoke(partial_fit!, Tuple{AbstractPriorEstimator, typeof(X), typeof(F)}, pe, X,
                  F; kwargs...)
end
function empirical_partial_fit!(pe::EmpiricalPrior, x::VecNum, ::Option{<:VecNum_MatNum},
                                ::Option{<:PriorCarryState}, ::Nothing;
                                iv::Option{<:VecNum} = nothing,
                                ivpa::Option{<:Num_VecNum} = nothing, kwargs...)
    pe = fold_carry_members(pe, x; kwargs...)
    cache = fold_carry(pe.cache, x; iv = iv, ivpa = ivpa, kwargs...)
    return rebuild_struct(pe, (; cache = cache))
end
function empirical_partial_fit!(pe::EmpiricalPrior, X::MatNum, ::Option{<:VecNum_MatNum},
                                ::Option{<:PriorCarryState}, ::Nothing; dims::Int = 1,
                                iv::Option{<:MatNum} = nothing,
                                ivpa::Option{<:Num_VecNum} = nothing,
                                gaps::Option{<:AbstractVector{Bool}} = nothing, kwargs...)
    X, iv = dims_oriented(dims, X, iv)
    Xm, kw = shared_series_member_rows(X, gaps; kwargs...)
    pe = fold_carry_members(pe, Xm; dims = 1, kw...)
    cache = fold_carry(pe.cache, X; dims = 1, iv = iv, ivpa = ivpa, gaps = gaps, kwargs...)
    return rebuild_struct(pe, (; cache = cache))
end
function empirical_partial_fit!(pe::EmpiricalPrior, x::VecNum, ::Option{<:VecNum_MatNum},
                                ::Option{<:PriorCarryState}, ::Number;
                                iv::Option{<:VecNum} = nothing,
                                ivpa::Option{<:Num_VecNum} = nothing, kwargs...)
    xl = log1p.(x)
    pe = fold_carry_members(pe, xl; kwargs...)
    cache = fold_carry(pe.cache, x; iv = iv, ivpa = ivpa, kwargs...)
    # The members fold the log-returns, and a return of -1 has no finite log.
    return rebuild_struct(pe, (; cache = fold_coverage(cache, xl; kwargs...)))
end
function empirical_partial_fit!(pe::EmpiricalPrior, X::MatNum, ::Option{<:VecNum_MatNum},
                                ::Option{<:PriorCarryState}, ::Number; dims::Int = 1,
                                iv::Option{<:MatNum} = nothing,
                                ivpa::Option{<:Num_VecNum} = nothing,
                                gaps::Option{<:AbstractVector{Bool}} = nothing, kwargs...)
    X, iv = dims_oriented(dims, X, iv)
    Xm, kw = shared_series_member_rows(X, gaps; kwargs...)
    Xl = log1p.(Xm)
    pe = fold_carry_members(pe, Xl; dims = 1, kw...)
    cache = fold_carry(pe.cache, X; dims = 1, iv = iv, ivpa = ivpa, gaps = gaps, kwargs...)
    # The members fold the log-returns, and a return of -1 has no finite log.
    return rebuild_struct(pe, (; cache = fold_coverage(cache, Xl; dims = 1, kw...)))
end
"""
    fold_prior_step(pe::EmpiricalPrior, rd::ReturnsResult,
                    gaps::Option{<:AbstractVector{Bool}})
    fold_prior_step(pe::EmpiricalPrior, cache::Option{<:PriorCarryState}, rd::ReturnsResult,
                    gaps::Option{<:AbstractVector{Bool}})
    fold_prior_step(pe::EmpiricalPrior, cache::AbstractPartialFitState, rd::ReturnsResult,
                    gaps::Option{<:AbstractVector{Bool}})

Folds the observations of a [`ReturnsResult`](@ref) into an [`EmpiricalPrior`](@ref), by the type of its `cache`.

This is the method of [`fold_prior_step`](@ref) for an `EmpiricalPrior`, the fold of every prior that [`partial_fit!`](@ref) over a `ReturnsResult` takes. It dispatches on the type of the prior alone, and passes `pe.cache` to the method that takes the state. No state or a [`PriorCarryState`](@ref) takes the carry. Any other state, such as the [`SampleBufferState`](@ref) of [`Online`](@ref), takes the refit of every prior. That is the fold of [`refit_prior_fold`](@ref), then the Choice Rule with [`pin_buffer_choice`](@ref). A field added to the prior then leaves the method of each state unchanged.

In the carry, the members fold the observations that `gaps` does not mark, and the carry state keeps every observation with its mark. The carry folds `pe.me` and `pe.ce` exactly, and the exact folds of the moment layer take an active mask and no estimation mask. So the route cannot honour an estimation mask that differs from the active mask, and it refuses one by name. The refit route honours it: wrap the prior in [`Online`](@ref). The prior reads no Panel Field, so a Panel Field is refused as the refit route refuses it for such a prior.

# Algorithm

The method that Julia selects is the algorithm.

 1. Pass `pe.cache` as `cache` to the method that takes the state.

 2. The refit, `cache` a state other than a [`PriorCarryState`](@ref): take the generic method of this verb. It folds `rd` and `gaps` with [`refit_prior_fold`](@ref), and applies the Choice Rule with [`pin_buffer_choice`](@ref).

 3. The carry, `cache` at `nothing` or a [`PriorCarryState`](@ref):

     1. Refuse `rd` without returns with [`assert_prior_fold_returns`](@ref).
     2. Refuse the Panel Fields and an estimation mask that differs from the active mask with [`assert_carry_step_panel`](@ref).
     3. Fold `rd.X` with the active mask that [`step_active_kwargs`](@ref) reads, with `rd.iv` and `rd.ivpa`, and with the marks `gaps`, through the matrix form of the carry. The carried buffer records the implied volatilities, and the call with no data gives them to a member that it refits.

# Arguments

  - `pe`: Empirical prior estimator.
  - `cache`: The state of `pe`, `pe.cache`.
  - $(arg_dict[:rd])
  - `gaps`: One mark for each observation of `rd`, `true` at an observation with a Shared Series gap, or `nothing`.

# Validation

  - In the carry, the rules of [`assert_prior_fold_returns`](@ref) and of [`assert_carry_step_panel`](@ref), and every condition that the matrix form of the carry checks.
  - In the refit, the rules of [`refit_prior_fold`](@ref).

# Returns

  - `pe`: The estimator, with its members folded and its `cache` field rebound.

# Related

  - [`EmpiricalPrior`](@ref)
  - [`PriorCarryState`](@ref)
  - [`assert_carry_step_panel`](@ref)
  - [`step_active_kwargs`](@ref)
"""
function fold_prior_step(pe::EmpiricalPrior, rd::ReturnsResult,
                         gaps::Option{<:AbstractVector{Bool}})
    return fold_prior_step(pe, pe.cache, rd, gaps)
end
function fold_prior_step(pe::EmpiricalPrior, ::AbstractPartialFitState, rd::ReturnsResult,
                         gaps::Option{<:AbstractVector{Bool}})
    # A buffer takes the refit of every prior, the method that the prior reached before it
    # took a method of its own.
    return invoke(fold_prior_step,
                  Tuple{AbstractPriorEstimator, ReturnsResult, typeof(gaps)}, pe, rd, gaps)
end
function fold_prior_step(pe::EmpiricalPrior, ::Option{<:PriorCarryState}, rd::ReturnsResult,
                         gaps::Option{<:AbstractVector{Bool}})
    assert_prior_fold_returns(rd)
    assert_carry_step_panel(pe, rd.pnl)
    return partial_fit!(pe, rd.X; step_active_kwargs(rd.pnl)..., iv = rd.iv, ivpa = rd.ivpa,
                        gaps = gaps)
end
"""
    prior(pe::EmpiricalPrior; kwargs...)

Reads an [`EmpiricalPrior`](@ref) out of its fold, with no data matrix.

The call with no data dispatches on the type of the prior alone. It passes `pe.cache` and `pe.horizon` to [`empirical_prior`](@ref), a private function with one method for each type of the state and of the horizon. A [`PriorCarryState`](@ref) takes the carry read below, one method for each type of the horizon. Any other state, and `nothing`, take the generic call with no data of every prior. That call reads the state with [`partial_fit_cache`](@ref), and refits over a buffer. A field added to the prior then leaves the method of each state and of each horizon unchanged.

The carry read sets the returns source of its result itself. It skips the stamp of the generic call, a run-time dispatch on a result that inference does not make concrete.

`mu` comes from `pe.me`, `sigma` comes from `pe.ce`, and `X` is the matrix that the carry state already holds, less the observations that it marks with a Shared Series gap. The members never folded those observations, and [`shared_series_buffer`](@ref) drops them from the rows, so the result is the batch fit over the observations that the batch fit keeps. The method copies the rows, and does not refit a member that folded. The horizon method then applies the algebra of the batch method through [`horizon_moments`](@ref), which holds that algebra once.

`pe.max_scenarios` cuts the rows that the result carries, as it does in batch, and the fill runs over the rows that remain. `eoc` holds the effective number of observations of `mu` and of `sigma` over the buffered rows, through [`scenario_moment_counts`](@ref). When the cap cuts, an unweighted moment counts the number of observations folded, so a consumer that prices a sample size reads ``T`` and not the number of rows carried. The named-asset set of the carry state limits the notice of the fill, so a walk-forward names an asset at the first step whose fill reaches it, and at no later step.

A member that the method refits takes the [`AssetPanel`](@ref) that [`buffer_asset_panel`](@ref) rebuilds from the carried buffer, as the batch fit gives it `rd.pnl`. The buffer records the active mask of each step. So a member that the method refits answers on the Coverage Universe of a batch fit, on a gapped sample and under a time-varying panel. A member that folds read the active mask at each step of its fold, as the keyword form of its verb reads it.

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

 1. Pass `pe.cache` as `state` and `pe.horizon` as `horizon` to [`empirical_prior`](@ref). A state other than a [`PriorCarryState`](@ref) takes the generic call with no data, and steps 2 to 8 do not run.
 2. Resolve the fill limit against the coverage floor of the members with [`resolve_fill_limit`](@ref), as the batch method does, giving `fill_limit`.
 3. Drop the carried rows of a Shared Series gap with [`shared_series_buffer`](@ref), and read the rows that remain with [`sample_buffer`](@ref), giving `X`. Under the horizon method, take `log1p` of the rows, giving `Xl`.
 4. Read `mu` and `sigma` through [`read_member`](@ref), which refits a member that did not fold over `X`, or over `Xl` under the horizon method. The mean comes from [`mean_with_count`](@ref), with the count `T_mu` that its fit states. A member that it refits also takes the panel of [`buffer_asset_panel`](@ref), and the implied volatilities and `ivpa` that [`implied_volatility_buffer_kwargs`](@ref) reads from the carried buffer, as the batch verb gives `rd.pnl`, `rd.iv` and `rd.ivpa` to both members. A covariance that it refits is the [`library_covariance_estimator`](@ref) of `pe.ce`, as in the batch verb. An [`ImpliedVolatility`](@ref) has no fold, so it is such a member. Refuse a window that covers no asset with [`assert_carry_covers_an_asset`](@ref), as the batch prior refuses it. The check reads the coverage record of `state`.
 5. Under the horizon method, convert `mu` and `sigma` with [`horizon_moments`](@ref).
 6. Cut the carried rows to `pe.max_scenarios` with [`scenario_window`](@ref), and copy them into a new matrix `Xs`, because the next fold writes into the storage of the buffer.
 7. Fill `Xs` with [`scenario_fill`](@ref), and build a [`LowOrderPrior`](@ref) whose `eoc` [`scenario_moment_counts`](@ref) reads from `T_mu` and the rows before the cut, the log-returns under a horizon.
 8. Record the observations of the buffer that step 3 dropped with [`shared_series_record`](@ref), and return the prior.

# Arguments

  - `pe`: Empirical prior estimator.
  - `strict`: Whether a zero-filled scenario raises rather than warns. It also reaches the covariance, where a peel of a [`CoveragePolicy`](@ref) refuses under `strict` and warns otherwise.
  - `kwargs...`: Additional keyword arguments, forwarded to the batch verb of a member that did not fold.

# Validation

  - `pe.cache` is not `nothing`. The generic call with no data throws an `ArgumentError` otherwise, see [`partial_fit_cache`](@ref).
  - Under `strict`, no investable column needs a fill. An `ArgumentError` is thrown otherwise.
  - The rules of [`shared_series_buffer`](@ref).
  - The rows that the members folded cover an asset, see [`assert_carry_covers_an_asset`](@ref). An `IsEmptyError` is thrown otherwise, as the batch prior throws over the same rows.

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
"""
function prior(pe::EmpiricalPrior; kwargs...)
    return empirical_prior(pe, pe.cache, pe.horizon; kwargs...)
end
"""
    empirical_prior(pe::EmpiricalPrior, state::PriorCarryState, horizon::Nothing;
                    strict::Bool = false, kwargs...)
    empirical_prior(pe::EmpiricalPrior, state::PriorCarryState, horizon::Number;
                    strict::Bool = false, kwargs...)
    empirical_prior(pe::EmpiricalPrior, state::Option{<:AbstractPartialFitState},
                    horizon::Option{<:Number}; kwargs...)

Reads an [`EmpiricalPrior`](@ref) out of its fold, by the type of its state and of its horizon.

`prior(pe)` with no data passes `pe.cache` and `pe.horizon` here, and its docstring states the read. The function is private, so no call can pass a state or a horizon that differs from the fields of `pe`. A [`PriorCarryState`](@ref) takes the carry read, one method for each type of the horizon. Any other state, and `nothing`, take the generic call with no data of every prior.

# Arguments

  - `pe`: Empirical prior estimator.
  - `state`: The state of `pe`, `pe.cache`.
  - `horizon`: The horizon of `pe`, `pe.horizon`.
  - `strict`: Whether a zero-filled scenario raises rather than warns.
  - `kwargs...`: The keyword arguments of `prior(pe)`.

# Validation

  - The rules of `prior(pe)` with no data.

# Returns

  - `pr::LowOrderPrior`: The prior that the fold holds.

# Related

  - [`prior`](@ref)
  - [`PriorCarryState`](@ref)
"""
function empirical_prior(pe::EmpiricalPrior, ::Option{<:AbstractPartialFitState},
                         ::Option{<:Number}; kwargs...)
    # Any state but the carry state takes the call with no data of every prior, the method
    # that the prior reached before it took a method of its own.
    return invoke(prior, Tuple{AbstractPriorEstimator}, pe; kwargs...)
end
function empirical_prior(pe::EmpiricalPrior, state::PriorCarryState, ::Nothing;
                         strict::Bool = false, kwargs...)
    fill_limit = resolve_fill_limit(pe.fill_limit, coverage_floor(pe))
    # A member that refits on the buffer loses the weights of the dropped observations (#1960).
    pb, buf = buffer_refit_members(pe, state.buf)
    X = sample_buffer(buf)
    pnl = buffer_asset_panel(buf)
    vols = implied_volatility_buffer_kwargs(buf)
    # The batch fit over the same rows gives the `NaN` estimate here (#2503, #2604).
    msg = fit_rows_message(pb, X, pnl; kwargs...)
    if !isnothing(msg)
        pr = warned_no_asset_prior("EmpiricalPrior", msg, @log_id(),
                                   Matrix(scenario_window(pe.max_scenarios, X));
                                   x_src = pe.x_src)
        return shared_series_record(pr, state.buf)
    end
    mu, T_mu = read_member(mean_with_count, pb.me, X, pnl; vols..., kwargs...)
    # A raw `StatsBase` estimator has no Coverage Policy, so it peels nothing and takes no
    # `strict`.
    shared = isa(pb.ce, AbstractCovarianceEstimator) ? (; strict = strict) : (;)
    sigma = read_member(Statistics.cov, pb.ce, X, pnl;
                        batch = library_covariance_estimator(pb.ce), shared = shared,
                        vols..., kwargs...)
    assert_carry_covers_an_asset(mu, sigma, state.cmsk)
    # Materialised, not viewed: the buffer's backing matrix is written and reallocated by the
    # next fold, and a Result holding a view of it would change under its holder.
    Xs = Matrix(scenario_window(pe.max_scenarios, X))
    pr = LowOrderPrior(; X = scenario_fill(Xs, mu, sigma, strict, fill_limit, state.named),
                       mu = mu, sigma = sigma,
                       eoc = scenario_moment_counts(pb, X, size(Xs, 1), T_mu; vols...,
                                                    kwargs...), x_src = pe.x_src)
    return shared_series_record(pr, state.buf)
end
function empirical_prior(pe::EmpiricalPrior, state::PriorCarryState, horizon::Number;
                         strict::Bool = false, kwargs...)
    fill_limit = resolve_fill_limit(pe.fill_limit, coverage_floor(pe))
    # A member that refits on the buffer loses the weights of the dropped observations (#1960).
    pb, buf = buffer_refit_members(pe, state.buf)
    X = sample_buffer(buf)
    # The arms were folded on the log-returns, so a member that did not fold is refitted on
    # them too. The carried rows are the arithmetic ones the caller handed in.
    Xl = log1p.(X)
    pnl = buffer_asset_panel(buf)
    vols = implied_volatility_buffer_kwargs(buf)
    # The batch fit over the same rows gives the `NaN` estimate here (#2503, #2604).
    msg = fit_rows_message(pb, Xl, pnl; kwargs...)
    if !isnothing(msg)
        pr = warned_no_asset_prior("EmpiricalPrior", msg, @log_id(),
                                   Matrix(scenario_window(pe.max_scenarios, X));
                                   x_src = pe.x_src)
        return shared_series_record(pr, state.buf)
    end
    mu, T_mu = read_member(mean_with_count, pb.me, Xl, pnl; vols..., kwargs...)
    # A raw `StatsBase` estimator has no Coverage Policy, so it peels nothing and takes no
    # `strict`.
    shared = isa(pb.ce, AbstractCovarianceEstimator) ? (; strict = strict) : (;)
    sigma = read_member(Statistics.cov, pb.ce, Xl, pnl;
                        batch = library_covariance_estimator(pb.ce), shared = shared,
                        vols..., kwargs...)
    assert_carry_covers_an_asset(mu, sigma, state.cmsk)
    mu, sigma = horizon_moments(mu, sigma, horizon)
    Xs = Matrix(scenario_window(pe.max_scenarios, X))
    pr = LowOrderPrior(; X = scenario_fill(Xs, mu, sigma, strict, fill_limit, state.named),
                       mu = mu, sigma = sigma,
                       eoc = scenario_moment_counts(pb, Xl, size(Xs, 1), T_mu; vols...,
                                                    kwargs...), x_src = pe.x_src)
    return shared_series_record(pr, state.buf)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses the moments that a carry read gives over a window that covers no asset, as the batch prior refuses that window.

A batch fit reduces each statistic to the Coverage Universe of its window, and [`coverage_sentinel`](@ref) refuses a window that covers no asset. A member that folds has no reduction. Its estimate is `NaN` at an asset outside the Coverage Universe of the rows that it folded. A window that covers no asset then gives a mean or a covariance with no finite entry.

An estimate with no finite entry does not show that the window covers no asset. A member in its own warm-up gives `NaN` at every asset of a covered window. The batch prior over those rows returns that estimate and raises nothing. The function then reads `cmsk`, the Coverage Universe of every row that the members folded, which the [`PriorCarryState`](@ref) records. It refuses only a window that covers no asset.

The record reads the rows as the members read them, the log-returns under a horizon included. The batch fit over the folded rows reads them in the same form.

For such a window, this function raises the refusal of the batch fit. The call with no data then meets the error of the batch prior over the same rows. [`batch_from_state`](@ref) catches the refusal and gives the prior to the solve to refit. A solve over such a window then fails as a batch solve fails. A member that refits meets the refusal in its own verb.

The check stops at the first finite entry of `mu` and of the diagonal of `sigma`. An estimate that covers an asset costs nothing. The function reads the record only for an estimate with no finite entry.

# Arguments

  - `mu`: The expected returns of the read.
  - `sigma`: The covariance of the read.
  - `cmsk`: The Coverage Universe of every row that the members folded, see [`fold_coverage`](@ref).

# Validation

  - When `mu` or the diagonal of `sigma` holds no finite entry, `cmsk` holds a `true`. [`coverage_sentinel`](@ref) throws its `IsEmptyError` otherwise.

# Returns

  - `nothing`.

# Related

  - [`prior`](@ref)
  - [`coverage_sentinel`](@ref)
  - [`fold_coverage`](@ref)
  - [`PriorCarryState`](@ref)
  - [`batch_from_state`](@ref)
"""
function assert_carry_covers_an_asset(mu::VecNum, sigma::MatNum, cmsk::BitVector)::Nothing
    if !any(isfinite, mu) || !any(i -> isfinite(sigma[i, i]), axes(sigma, 1))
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
                  active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                  gaps::Option{<:AbstractVector{Bool}} = nothing, kwargs...) -> PriorCarryState
    fold_coverage(state::PriorCarryState, x::VecNum;
                  active_mask::Option{<:AbstractVector{<:Bool}} = nothing,
                  kwargs...) -> PriorCarryState

Joins the Coverage Universe of new observations to the coverage record of a [`PriorCarryState`](@ref).

The record `cmsk` is `true` at each asset that every folded row covers, by the rule of [`coverage_flags`](@ref). That rule asks for a finite return and an active row at every row of the window. An asset is then in the Coverage Universe of two blocks when each block covers it. The join of two records is their elementwise `&`. One flag for each asset holds all that the rule reads, and a count of the covered rows adds nothing. The record is empty before the first fold, and an empty record joins as the identity.

The forms of [`coverage_flags`](@ref) reach the record as follows:

  - With no Asset Panel, or a panel with no mask, the rule is finiteness alone. The fold receives no `active_mask`.
  - With a mask or a time-varying Asset Panel, the fold receives the active mask of the rows as `active_mask`. [`fold_prior_step`](@ref) gives it from `rd.pnl`. The buffer method reads the mask that the buffer keeps.
  - With implied volatilities, the record leaves the surface out. No member that folds reads it. A member that reads it, such as an [`ImpliedVolatility`](@ref), refits over the carried rows and refuses an empty window in its own verb.

A row with a mark in `gaps` is a Shared Series gap. The members never fold it, so the record leaves it out too.

# Algorithm

 1. Orient `X` and `active_mask` to `observations × assets` with [`dims_oriented`](@ref). Take one observation and its mask as a one-row block with [`observation_row`](@ref).
 2. Keep the rows with no mark in `gaps`, and flag the assets that they cover with [`coverage_flags`](@ref).
 3. Join the flags to the record: an empty side gives a copy of the other side, and two records give their elementwise `&`.
 4. The buffer method reads the rows of [`sample_buffer`](@ref), and the active mask and the marks of the buffer. It then runs steps 2 and 3.

# Arguments

  - `cmsk`: The record before the fold.
  - `flags`: The Coverage Universe of the new observations.
  - $(arg_dict[:X])
  - `x`: One observation, with one entry per asset.
  - `amsk`, `active_mask`: The active mask of the observations, or `nothing`.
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
                       active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                       gaps::Option{<:AbstractVector{Bool}} = nothing,
                       kwargs...)::PriorCarryState
    Xo, Ao = dims_oriented(dims, X, active_mask)
    return PriorCarryState(state.buf, state.named, fold_coverage(state.cmsk, Xo, Ao, gaps))
end
function fold_coverage(state::PriorCarryState, x::VecNum;
                       active_mask::Option{<:AbstractVector{<:Bool}} = nothing,
                       kwargs...)::PriorCarryState
    return fold_coverage(state, observation_row(x);
                         active_mask = observation_row(active_mask))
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

 1. Read the embedded result `prior_model` out of `pe.pe` with [`prior`](@ref), passing `strict`.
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
