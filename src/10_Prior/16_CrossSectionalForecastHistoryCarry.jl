"""
    cross_sectional_forecast_refits(rfe::AbstractReturnForecastEstimator)
    cross_sectional_forecast_refits(rfe::Union{FixedWeightedReturnForecast,
                                               ExpWeightedReturnForecast})

Answers whether the history of a Return Forecast Estimator comes from a refit at each observation.

[`FixedWeightedReturnForecast`](@ref) and [`ExpWeightedReturnForecast`](@ref) publish their history in the Result of one fit, so the call with no data of the carry fold reads it there and the state carries no row. Every other member answers `true`. A member that publishes a history and answers `true` costs a fit at each step unless it folds its rows, as [`folds_forecast_rows`](@ref) states, and the call with no data still reads the history of its Result.

# Arguments

  - `rfe`: Return Forecast Estimator.

# Returns

  - `refits::Bool`: `true` when the history comes from a refit.

# Related

  - [`cross_sectional_carries_history`](@ref)
  - [`forecast_history`](@ref)
"""
function cross_sectional_forecast_refits(::AbstractReturnForecastEstimator)
    return true
end
function cross_sectional_forecast_refits(::Union{FixedWeightedReturnForecast,
                                                 ExpWeightedReturnForecast})
    return false
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answers whether the carry fold of a Cross-Sectional Factor Prior carries the Return Forecast history.

It does when a slot of the prior answers `true` to [`reads_forecast_history`](@ref), and the history of its Return Forecast comes from a refit, as [`cross_sectional_forecast_refits`](@ref) answers.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.

# Returns

  - `carries::Bool`: `true` when the state carries the history.

# Related

  - [`CrossSectionalCarryState`](@ref)
  - [`cross_sectional_carry_history`](@ref)
"""
function cross_sectional_carries_history(pe::CrossSectionalFactorPrior)::Bool
    return (reads_forecast_history(pe.lambda) || reads_forecast_history(pe.c)) &&
           cross_sectional_forecast_refits(pe.rfe)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the Return Forecast history that a Cross-Sectional Factor Prior hands a slot that reads it.

The batch fit and the call with no data of the carry fold both take the history here, from the Result `rf` that the prior fitted on the whole sample. A Result that carries a history gives it, so the member is fitted once. Otherwise the batch fit refits the member at each observation with [`forecast_history_refit`](@ref), and the carry fold appends the forecast of the last observation to the rows `H` that it carried.

# Arguments

  - `rf`: The Return Forecast Result of the whole sample.
  - `rfe`: Return Forecast Estimator.
  - $(arg_dict[:rd]) It is the returns data the member was fitted on.
  - `csfm`: The factor-model block the member was fitted on.
  - `H`: The rows that the carry fold carries, at every observation of the block but the last, or `nothing`.

# Validation

  - The rules of [`forecast_history_refit`](@ref) when `H` is `nothing` and `rf` carries no history.

# Returns

  - `hist::MatNum`: Return Forecast history, `observations × assets`, on the rows of the block.

# Related

  - [`forecast_history`](@ref)
  - [`cross_sectional_return_forecast`](@ref)
  - [`cross_sectional_carry_history`](@ref)
"""
function cross_sectional_forecast_history(rf::AbstractReturnForecastResult,
                                          rfe::AbstractReturnForecastEstimator,
                                          rd::ReturnsResult,
                                          csfm::CrossSectionalFactorModel,
                                          H::Option{<:MatNum})::MatNum
    hist = rf.hist
    if !isnothing(hist)
        return hist
    end
    return if isnothing(H)
        forecast_history_refit(rfe, rd, csfm, rf.mu, 1)
    else
        vcat(H, transpose(rf.mu))
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Brings the Return Forecast history of the carry fold of a Cross-Sectional Factor Prior up to its fitted observations.

The row of a block observation `t` is the forecast of the member fitted on the returns data through that observation and on the block rows `1:t`, as [`forecast_history_refit`](@ref) fits it. No row reads a later observation, so a step that fits the new observations alone keeps the rows it carried and fits one row for each new observation. The state keeps no row for the last observation: the call with no data fits the member there anyway, and appends that forecast with [`cross_sectional_forecast_history`](@ref).

# Algorithm

 1. Return `st` unchanged when the state carries no history, as [`cross_sectional_carries_history`](@ref) answers. When the member folds, as [`folds_forecast_rows`](@ref) answers, its rows at every fitted observation but the last are the history, so return the state with them. The row of an observation is the forecast that the member publishes there, which is the forecast of a fit through that observation.
 2. Keep the carried rows when `keep` is `true`, and none otherwise.
 3. Build the block of the fitted observations from the state, with [`cross_sectional_carry_append`](@ref) and the returns data of [`cross_sectional_carry_forecast_returns`](@ref). The member reads no idiosyncratic covariance, so the block carries none. Take the member of the Orthogonal Forecast Fit `pe.ofit` with [`orthogonal_forecast_member`](@ref), the member whose history the batch fit reads.
 4. Fit that member at each block row after the kept rows and before the last, on the returns data and the block that [`forecast_history_block`](@ref) cuts to that row.
 5. Append the new rows to the kept rows.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `st`: The state after the step, after its first fit.
  - `keep`: Whether the step fitted the new observations alone, so that the carried rows stay.

# Validation

  - The rules of [`return_forecast`](@ref).

# Returns

  - `st::CrossSectionalCarryState`: The state with its history brought up to its fitted observations.

# Related

  - [`CrossSectionalCarryState`](@ref)
  - [`cross_sectional_carry_fold`](@ref)
  - [`forecast_history_refit`](@ref)
"""
function cross_sectional_carry_history(pe::CrossSectionalFactorPrior,
                                       st::CrossSectionalCarryState, keep::Bool)
    if !cross_sectional_carries_history(pe)
        return st
    end
    # A member that folds publishes at each fitted observation the forecast that a fit through
    # that observation gives, so its rows are the history.
    if folds_forecast_rows(pe.rfe)
        return cross_sectional_carry_with(st, (; hist = st.fh[1:(end - 1), :]))
    end
    H = keep ? st.hist : nothing
    rd = cross_sectional_carry_forecast_returns(pe, st)
    r, ca = cross_sectional_carry_append(pe, st)
    # The observed factor returns fill the reduced factor axis, so the model carries the
    # reduced loadings and the basis, as the batch fit does.
    fnow = factor_basis_slice(ca.fcb, r)
    csfm = CrossSectionalFactorModel(; M = view(ca.Ms, :, :, size(ca.Ms, 3)),
                                     L = cross_sectional_reduced_loadings(fnow, ca.L),
                                     b = zeros(real(eltype(st.vs)), size(st.X, 2)),
                                     csr = st.csr, Ms = ca.Ms, vs = st.vs, rw = st.W,
                                     bw = view(st.bw, r, :), nf = ca.nf, fam = ca.fam,
                                     fcb = fnow, unseen = pe.unseen, lag = pe.lag,
                                     fx = ca.fx, amr = view(st.amsk, r, :),
                                     variance_leverage_one_mask = pe.variance_leverage_one_mask)
    rows = return_forecast_rows(rd, csfm)
    # The rows are the history of the member that the batch fit reads under its Orthogonal
    # Forecast Fit, so the carried rows and the appended one come from the same member.
    rfo = orthogonal_forecast_member(pe.ofit, pe.rfe, csfm)
    k = isnothing(H) ? 0 : size(H, 1)
    # The fit of `forecast_history_refit` at block row `tb`. A fit holds two block rows at
    # least, and a step after it brings one new row at least, so a row is always new.
    new = [return_forecast(rfo, port_opt_view(rd, 1:rows[tb], :),
                           forecast_history_block(csfm, tb)).mu
           for tb in (k + 1):(length(rows) - 1)]
    R = permutedims(reduce(hcat, new))
    return cross_sectional_carry_with(st, (; hist = cross_sectional_fold_append(H, R)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Brings the standardised idiosyncratic returns of the carry fold of a Cross-Sectional Factor Prior up to its fitted observations.

The standardised return of an observation reads the residual, the variance and the active mask of that observation alone, and the fill reads at most the other assets of the same observation. A step that fits the new observations alone changes no past residual and no past variance, so the state keeps its rows and appends the rows of the new observations. A step that fits every observation again can change every row, so it makes every row again. The call with no data then reads the rows as they are, and its cost does not grow with the history. The residuals of the step take the Leverage-One Mask of the prior through [`leverage_one_residuals`](@ref) before the standardisation, and the fill takes the rule `residual_fill` of the prior, as in the batch fit, so the carry fold equals the batch fit.

When the prior holds a covariance estimator `ce`, the idiosyncratic correlation reads the rows with no fill, and [`cross_sectional_carry_correlation`](@ref) brings them up. An estimator that folds, as [`cross_sectional_correlation_folds`](@ref) answers, folds the rows of the step with [`fold_spare`](@ref), under the rule of [`cross_sectional_correlation_rows`](@ref) for the gaps. The state then keeps the folded estimator and no row with no fill, and the call with no data reads the correlation from its state. A step that fits every observation again folds every row into the estimator of the prior again. An estimator that does not fold makes the state keep the rows with no fill. The call with no data estimates the correlation over them again.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `st`: The state after the fit of the step.
  - `csr`: The cross-sectional regression result of the state, `st.csr`, which gives the residuals.
  - `stepped`: `true` when the step fitted the new observations alone, `false` when it fitted every observation.

# Returns

  - `st::CrossSectionalCarryState`: The state with `S` at every fitted observation. When the prior holds a covariance estimator `ce` that folds, the state also holds the folded estimator. When `ce` does not fold, the state holds `Sc` at every fitted observation.

# Related

  - [`cross_sectional_standardised_residuals`](@ref)
  - [`leverage_one_residuals`](@ref)
  - [`cross_sectional_carry_correlation`](@ref)
  - [`cross_sectional_correlation_rows`](@ref)
  - [`cross_sectional_carry_fold`](@ref)
  - [`cross_sectional_assemble`](@ref)
"""
function cross_sectional_carry_standardised(pe::CrossSectionalFactorPrior,
                                            st::CrossSectionalCarryState, csr,
                                            stepped::Bool)
    eps = csr.eps
    k = stepped && !isnothing(st.S) ? size(st.S, 1) : 0
    rn = (k + 1):size(eps, 1)
    # The fitted rows sit after the first `lag` rows of the histories. The rows take the
    # Leverage-One Mask of the batch fit (#1720).
    h1 = csr.h1
    E = leverage_one_residuals(pe.leverage_one_mask,
                               isnothing(h1) ? nothing : view(h1, rn, :), view(eps, rn, :))
    V = view(st.vs, rn, :)
    A = view(st.amsk, pe.lag .+ rn, :)
    # A step that fits every observation again makes every row again, and folds them into
    # the `ce` of the prior.
    S0, Sc0, ce0 = iszero(k) ? (nothing, nothing, nothing) : (st.S, st.Sc, st.ce)
    S = cross_sectional_fold_append(S0,
                                    cross_sectional_standardised_residuals(E, V, A,
                                                                           pe.residual_fill))
    return cross_sectional_carry_with(st,
                                      (; S = S,
                                       cross_sectional_carry_correlation(pe.ce, pe.min_core,
                                                                         Sc0, ce0, E, st.vp,
                                                                         A)...))
end
"""
    standardises_in_warmup(ve::StatsBase.CovarianceEstimator) -> Bool
    standardises_in_warmup(ve::Union{ExpWeightedVariance, RegimeAdjustedExpWeightedVariance}) -> Bool

Answer whether the variance of `ve` in its warm-up can standardise a return for a correlation.

An exponentially weighted variance about the known centre of [`PreCentred`](@ref) holds the square of the last return with its full weight. A return divided by its square root thus has a bound that the decay alone sets. A variance about an estimated centre has no such bound: after two returns it reads their difference alone, and two returns that are close give a standardised return of any size. One such row then rules the correlation. The correlation leaves the warm-up of such a `ve` out, as it does for an estimator with no recursion of its own.

# Mathematical definition

```math
\\begin{align}
\\frac{\\lvert \\varepsilon_{n} \\rvert}{\\hat{\\sigma}_{n}} &\\leq \\sqrt{\\frac{1 - \\lambda^{n}}{1 - \\lambda}}\\,.
\\end{align}
```

Where:

  - ``\\varepsilon_{n}``: The return of the asset at its ``n``-th observation.
  - ``\\hat{\\sigma}_{n}``: The exponentially weighted volatility after that observation, about zero, with no lag term and no regime adjustment.
  - ``\\lambda``: Decay factor.

# Arguments

  - `ve`: The variance estimator of the prior.

# Returns

  - `flag::Bool`: `true` for the two exponentially weighted estimators under [`PreCentred`](@ref), and `false` for every other estimator.

# Related

  - [`warmup_variance`](@ref)
  - [`cross_sectional_variance_history`](@ref)
"""
function standardises_in_warmup(::StatsBase.CovarianceEstimator)::Bool
    return false
end
function standardises_in_warmup(ve::Union{ExpWeightedVariance,
                                          RegimeAdjustedExpWeightedVariance})::Bool
    return isa(ve.centring, PreCentred)
end
"""
    cross_sectional_variance_history(ce::Nothing, ve, E::MatNum, em, am) -> Tuple
    cross_sectional_variance_history(ce::StatsBase.CovarianceEstimator, ve, E::MatNum, em, am)
        -> Tuple

Return the idiosyncratic variance history of a [`CrossSectionalFactorPrior`](@ref), and the variances that standardise the returns of the idiosyncratic correlation.

A variance in its warm-up is `NaN` in the published history, because its value has a large error. A correlation needs no such level, because it does not change with the scale of each asset. Where [`standardises_in_warmup`](@ref) answers `true` for `ve`, the correlation reads the variance that the state holds. The correlations of a young asset then read the rows of the warm-up too, once its variance is published. Every other `ve` gives the published history two times. The scenarios and the diagonal of the idiosyncratic covariance read the published history.

# Arguments

  - `ce`: The covariance estimator `ce` of the prior, or `nothing` for a diagonal.
  - `ve`: The variance estimator.
  - `E`: Residuals, `observations × assets`, as [`leverage_one_variance_residuals`](@ref) gives them under the rule `variance_leverage_one_mask` of the prior.
  - `em`: Estimation mask of the rows of `E`.
  - `am`: Active mask of the rows of `E`.

# Returns

  - `V::MatNum`: The [`variance_series`](@ref) of `ve`.
  - `P::Option{<:MatNum}`: The variances that standardise the returns of the correlation: the second series of [`warmup_variance_series`](@ref) or `V`. It is `nothing` when `ce` is `nothing`.

# Related

  - [`standardises_in_warmup`](@ref)
  - [`cross_sectional_fold_variance`](@ref)
  - [`cross_sectional_standardised_residuals`](@ref)
"""
function cross_sectional_variance_history(::Nothing, ve, E::MatNum,
                                          em::AbstractMatrix{Bool},
                                          am::AbstractMatrix{Bool})
    return variance_series(ve, E; dims = 1, emsk = em, amsk = am), nothing
end
function cross_sectional_variance_history(::StatsBase.CovarianceEstimator, ve, E::MatNum,
                                          em::AbstractMatrix{Bool},
                                          am::AbstractMatrix{Bool})
    if standardises_in_warmup(ve)
        return warmup_variance_series(ve, E; dims = 1, emsk = em, amsk = am)
    end
    V = variance_series(ve, E; dims = 1, emsk = em, amsk = am)
    return V, V
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds a variance estimator over a block of residuals, and returns its variance after each row. It also returns the variances that the idiosyncratic correlation reads.

The first `seed` rows fold as one block: the series of those rows is the batch series, and a [`SeedWindow`](@ref) cuts the block. Each later row folds alone, and the variance after it is read from the folded state, so a row reads no residual after its own. An estimator that does not fold, as [`supports_partial_fit`](@ref) answers, gives the batch series of `E`, and the carry fold then gives it every fitted row at each step.

A plain estimator, as [`reads_active_mask`](@ref) answers, has no correct answer for a gapped sample, so its batch fit refuses a gap. Its fold has one count for every asset, and a gap writes a non-finite value into its state. The function therefore refuses a gap in the rows that it folds, with the error of the batch fit.

# Algorithm

 1. When `ve` does not fold, return its batch series from [`cross_sectional_variance_history`](@ref) and `ve`.
 2. Copy the state of `ve` with [`spare_states`](@ref), because each row folds in place and the state from before the step keeps its `ve`.
 3. When `seed > 0`, take the batch series of the first `seed` rows, which refuses a gap itself, and fold those rows as one block.
 4. When `ve` is plain, refuse a gap in the later rows with [`assert_finite_sample`](@ref), before a row writes into the state.
 5. Fold each later row with [`partial_fit!`](@ref), and read the variance after it. Each fold takes the masks that [`fold_mask_keywords`](@ref) gives.

# Arguments

  - `ce`: The covariance estimator `ce` of the prior, or `nothing`. The second series exists only for an estimator.
  - `ve`: The variance estimator, folded so far.
  - `E`: Residuals, `observations × assets`.
  - `em`: Estimation mask of the rows of `E`.
  - `am`: Active mask of the rows of `E`.
  - `seed`: Number of leading rows to fold as one block, `0` when `ve` already folded.

# Validation

  - When `ve` is plain, every cell of `E` is finite and active. An [`IsNonFiniteError`](@ref) is thrown otherwise.

# Returns

  - `V::Matrix`: The variance after each row of `E`.
  - `P::Option{<:Matrix}`: The variances that standardise the returns of the correlation, as [`cross_sectional_variance_history`](@ref) states them, or `nothing` when `ce` is `nothing`.
  - `ve`: The estimator after the last row.

# Related

  - [`variance_series`](@ref)
  - [`partial_fit!`](@ref)
  - [`spare_states`](@ref)
  - [`fold_mask_keywords`](@ref)
  - [`reads_active_mask`](@ref)
  - [`cross_sectional_carry_fold`](@ref)
"""
function cross_sectional_fold_variance(ce::Option{<:StatsBase.CovarianceEstimator}, ve,
                                       E::MatNum, em::AbstractMatrix{Bool},
                                       am::AbstractMatrix{Bool}, seed::Integer)
    if !supports_partial_fit(ve)
        return cross_sectional_variance_history(ce, ve, E, em, am)..., ve
    end
    ve = spare_states(ve, nothing)
    # Each row folds the estimator into the next, so the rows are not a comprehension. A row
    # is a matrix of numbers (#1979).
    rows = MatNum[]
    pre = MatNum[]
    early = !isnothing(ce) && standardises_in_warmup(ve)
    if seed > 0
        b = 1:seed
        V, P = cross_sectional_variance_history(ce, ve, E[b, :], em[b, :], am[b, :])
        push!(rows, V)
        if early
            push!(pre, P)
        end
        ve = partial_fit!(ve, E[b, :]; dims = 1,
                          fold_mask_keywords(ve, view(am, b, :), view(em, b, :))...)
    end
    q = (seed + 1):size(E, 1)
    if !reads_active_mask(ve)
        assert_finite_sample(view(E, q, :), view(am, q, :))
    end
    for t in q
        ve = partial_fit!(ve, E[t:t, :]; dims = 1,
                          fold_mask_keywords(ve, view(am, t:t, :), view(em, t:t, :))...)
        push!(rows, copy(asset_axis_moment(Statistics.var(ve), 1)))
        if early
            push!(pre, copy(asset_axis_moment(warmup_variance(ve), 1)))
        end
    end
    V = reduce(vcat, rows)
    P = early ? reduce(vcat, pre) : V
    return V, isnothing(ce) ? nothing : P, ve
end
"""
    cross_sectional_scatter_estimator(ce::StatsBase.CovarianceEstimator)
    cross_sectional_scatter_estimator(ce::Union{ThresholdedCovariance, BlockDiagonalCovariance})

Return the estimator that fits the covariance of the standardised idiosyncratic returns, for the `ce` of a [`CrossSectionalFactorPrior`](@ref).

A [`ThresholdedCovariance`](@ref) and a [`BlockDiagonalCovariance`](@ref) keep a part of the correlations of their inner estimator. The prior fits the inner estimator, and applies the rule of the outer one with [`cross_sectional_structured_covariance`](@ref). The two steps are apart for two readers. The Scatter Completion states the pairs that a robust estimator leaves out, and the carry fold folds the inner estimator.

# Arguments

  - `ce`: The covariance estimator `ce` of the prior.

# Returns

  - `sce::StatsBase.CovarianceEstimator`: The inner estimator of the two types, and `ce` itself otherwise.

# Related

  - [`cross_sectional_idiosyncratic_covariance`](@ref)
  - [`cross_sectional_correlation_folds`](@ref)
"""
function cross_sectional_scatter_estimator(ce::StatsBase.CovarianceEstimator)
    return ce
end
function cross_sectional_scatter_estimator(ce::Union{ThresholdedCovariance,
                                                     BlockDiagonalCovariance})
    return ce.ce
end
"""
    cross_sectional_correlation_folds(ce::Nothing) -> Bool
    cross_sectional_correlation_folds(ce::BlockDiagonalCovariance) -> Bool
    cross_sectional_correlation_folds(ce::StatsBase.CovarianceEstimator) -> Bool

Answer whether the carry fold of a [`CrossSectionalFactorPrior`](@ref) reads its idiosyncratic correlation from a state, and keeps no row for it.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing`: return `true`. A diagonal reads no residual.
 2. [`BlockDiagonalCovariance`](@ref): return `false`. The correlations inside a block read the rows.
 3. Any other estimator: return `true` when its [`cross_sectional_scatter_estimator`](@ref) folds, as [`supports_partial_fit`](@ref) answers. An estimator that answers `true` to [`needs_general_position`](@ref) and has a finite [`gap_fill_value`](@ref) does not fold here. It reads the assets of [`cross_sectional_scatter_assets`](@ref) over every fitted observation, and a step does not know them.

# Arguments

  - `ce`: The covariance estimator `ce` of the prior, or `nothing`.

# Returns

  - `folds::Bool`: Whether the carry fold keeps no row with no fill.

# Related

  - [`cross_sectional_carry_correlation`](@ref)
  - [`carry_growing_parts`](@ref)
"""
function cross_sectional_correlation_folds(::Nothing)::Bool
    return true
end
function cross_sectional_correlation_folds(::BlockDiagonalCovariance)::Bool
    return false
end
function cross_sectional_correlation_folds(ce::StatsBase.CovarianceEstimator)::Bool
    sce = cross_sectional_scatter_estimator(ce)
    return supports_partial_fit(sce) &&
           !(needs_general_position(sce) && isfinite(gap_fill_value(sce)))
end
"""
    cross_sectional_carry_correlation(ce::Nothing, min_core, Sc0, ce0, E, V, A) -> NamedTuple
    cross_sectional_carry_correlation(ce::StatsBase.CovarianceEstimator, min_core, Sc0, ce0,
                                      E::MatNum, V::MatNum, A::AbstractMatrix{<:Bool})
        -> NamedTuple

Brings the input of the idiosyncratic correlation of the carry fold of a Cross-Sectional Factor Prior up to its fitted observations.

[`cross_sectional_carry_standardised`](@ref) calls it with the rows of a step. When the prior holds a covariance estimator `ce`, the correlation reads the standardised idiosyncratic returns with no fill.

# Algorithm

 1. Return no rows and no estimator when `ce` is `nothing`, because a diagonal reads no residual.
 2. Standardise the rows of the step with no fill with [`cross_sectional_standardised_residuals`](@ref), by the variances of [`cross_sectional_variance_history`](@ref).
 3. When the correlation does not fold, as [`cross_sectional_correlation_folds`](@ref) answers, append the rows to `Sc0`. The call with no data estimates the correlation over them again.
 4. Otherwise, fold the rows into new arrays from the state of `ce0` with [`fold_spare`](@ref). The state from before the step keeps its `ce`. The fold follows the rule of [`cross_sectional_correlation_rows`](@ref) for the gaps, and keeps no row. When `ce0` is `nothing`, fold them into the [`cross_sectional_scatter_estimator`](@ref) of `ce`. The call with no data reads the correlation from its state. A step that this rule leaves with no row folds nothing and keeps `ce0`. While `ce0` is `nothing`, the state carries no estimator. The call with no data then estimates the correlation over every fitted observation, as the batch fit does.

# Arguments

  - `ce`: The covariance estimator `ce` of the prior, or `nothing`.
  - `min_core`: The Core Bound of the prior.
  - `Sc0`: The rows with no fill that the state carries, or `nothing`.
  - `ce0`: The folded estimator that the state carries, or `nothing` at a fit of every observation and while no step has kept a row.
  - `E`: The idiosyncratic returns of the rows of the step, under the Leverage-One Mask of the prior.
  - `V`: The variances that standardise the rows of the step for the correlation, or `nothing` when `ce` is `nothing`.
  - `A`: The active mask of the rows of the step.

# Returns

  - `(; Sc, ce)::NamedTuple`: The fields `Sc` and `ce` of [`CrossSectionalCarryState`](@ref).

# Related

  - [`cross_sectional_carry_standardised`](@ref)
  - [`cross_sectional_correlation_rows`](@ref)
  - [`cross_sectional_idiosyncratic_covariance`](@ref)
  - [`fold_spare`](@ref)
"""
function cross_sectional_carry_correlation(::Nothing, ::Any, ::Any, ::Any, ::Any, ::Any,
                                           ::Any)
    return (; Sc = nothing, ce = nothing)
end
function cross_sectional_carry_correlation(ce::StatsBase.CovarianceEstimator,
                                           min_core::Option{<:AbstractCountOrFraction}, Sc0,
                                           ce0, E::MatNum, V::MatNum,
                                           A::AbstractMatrix{<:Bool})
    Sc = cross_sectional_standardised_residuals(E, V, A, nothing)
    # A scatter that needs general position reads the assets of every fitted observation,
    # which no step knows, so it keeps its rows (#2655).
    if !cross_sectional_correlation_folds(ce)
        return (; Sc = cross_sectional_fold_append(Sc0, Sc), ce = nothing)
    end
    # An estimator that folds carries the correlation, so the state keeps no row with no fill
    # (#1594). A step whose rows hold no finite cell under a finite fill brings no row, and
    # folds nothing. Before its first row the state carries no estimator, so the call with no
    # data reads the rows as the batch fit does (#2637).
    ce1 = something(ce0, cross_sectional_scatter_estimator(ce))
    # The fold keeps `ce1`, whose state the view of its weights would drop.
    _, X, kw, _ = cross_sectional_correlation_rows(ce1, min_core, Sc, A)
    return (; Sc = nothing,
            ce = isempty(X) ? ce0 : fold_spare(ce1, nothing, X; dims = 1, kw...))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the estimator, the rows, the keyword arguments and the assets with which a covariance estimator reads the standardised idiosyncratic returns.

The batch fit passes them to `Statistics.cov`, and the carry fold passes the rows of each step to [`partial_fit!`](@ref). So the two routes read the gaps of the rows by one rule. The guard of the batch fit, [`cross_sectional_scatter_message`](@ref), reads the same rows. The carry fold keeps the rows of a `ce` that needs data in general position. The call with no data reads them as the batch fit does.

# Algorithm

 1. Get `fv` from `ce` with [`gap_fill_value`](@ref). `fv` is the value that `ce` gives a gapped cell of `S`. A cell of `S` is non-finite where the asset is inactive, and where it is active with no finite standardised return: a missing return, or a variance in its warm-up.
 2. If `fv` is finite, take the assets `cmsk` of [`cross_sectional_scatter_assets`](@ref), and the columns of `S` at those assets. Every asset is in `cmsk` unless `ce` needs data in general position. Then keep the rows with at least one finite cell. Write `fv` over every non-finite cell of a copy of them, and give no keyword argument. Cut each fixed observation weight of `ce` to the kept rows with [`obs_weights_view`](@ref), as the gap of a Shared Series does. When no row is kept, give `ce` as it stands. The view of a weight over no row is empty, and no reader fits `ce` over no row. The fallback `fv` is zero, which is the mean of a standardised series. A row with no finite cell observes no pair, as a row in the warm-up of every variance. Filled, it is the same point at each such row, and the subset of a robust scatter fits that point.
 3. If `fv` is not finite, give `ce` and `S` as they stand, with `amsk` as the `amsk`. Give every asset. A gap-aware `ce`, such as [`ExpWeightedCovariance`](@ref), then resets the block of an asset that turns inactive, so a relisting starts a new history, and it takes an active non-finite cell as a holiday, which holds the block and does not decay it.

# Arguments

  - `ce`: Covariance estimator of the standardised idiosyncratic returns.
  - `min_core`: The Core Bound of the prior, which [`cross_sectional_scatter_assets`](@ref) reads.
  - `S`: Standardised idiosyncratic returns with no fill, `observations × assets`.
  - `amsk`: The active mask of the rows of `S`, `observations × assets`.

# Returns

  - `(ce, X, kw, cmsk)::Tuple`: The estimator over the rows, the rows `X`, their keyword arguments `kw`, and the assets `cmsk` of the columns of `X`. A `nothing` `cmsk` stands for every asset.

# Related

  - [`cross_sectional_idiosyncratic_covariance`](@ref)
  - [`cross_sectional_carry_standardised`](@ref)
  - [`cross_sectional_scatter_assets`](@ref)
  - [`gap_fill_value`](@ref)
  - [`obs_weights_view`](@ref)
"""
function cross_sectional_correlation_rows(ce::StatsBase.CovarianceEstimator,
                                          min_core::Option{<:AbstractCountOrFraction},
                                          S::MatNum, amsk::AbstractMatrix{<:Bool})
    fv = gap_fill_value(ce)
    if !isfinite(fv)
        return ce, S, (; amsk = amsk), nothing
    end
    # The fill of a late listing makes a block of one value in its column, so a scatter
    # that needs general position reads only the assets that are active at every row and
    # finite at the kept rows that the Core Bound asks for. The fill of a holiday is one
    # cell, so it stays (#2655, #2660).
    cmsk = cross_sectional_scatter_assets(ce, min_core, S, amsk)
    Sc = coverage_columns(S, cmsk, 1)
    # A row with no finite cell is not filled: `fv` repeated over every asset is a point
    # that no observation made. A fixed observation weight leaves with its row (#2637).
    obs = [any(isfinite, r) for r in eachrow(Sc)]
    Z = Matrix{real(eltype(S))}(view(Sc, obs, :))
    for k in CartesianIndices(Z)
        if !isfinite(Z[k])
            Z[k] = fv
        end
    end
    # The view of a weight over no row is empty, and an estimator refuses it. No reader fits
    # `ce` over no row, so it stays as it is.
    return any(obs) ? obs_weights_view(ce, obs) : ce, Z, (;), cmsk
end
"""
    cross_sectional_scatter_assets(ce::StatsBase.CovarianceEstimator,
                                   min_core::Option{<:AbstractCountOrFraction}, S::MatNum,
                                   amsk::AbstractMatrix{<:Bool}) -> Option{BitVector}

Return the assets whose standardised idiosyncratic returns a covariance estimator reads under a finite fill, or `nothing` for every asset.

A late listing has a gap at each row before it lists, and at each row of the warm-up of its variance. The fill writes one value into each such cell, so the column holds one value over a block of rows. An estimator that answers `true` to [`needs_general_position`](@ref) can raise on such a block. Such an estimator reads the assets that the active mask keeps at every row, as the Coverage Universe reads the active mask.

An asset that is active at every row can still hold a block of gaps. A Leverage-One Pair under [`MaskedLeverageOne`](@ref) holds one at each row. An asset that lists inside the warm-up of a Descriptor holds one until its exposure starts.

Such an estimator also leaves out each asset whose column is finite at too few of the kept rows. The Core Bound `min_core` states that number, see [`cross_sectional_core_rows`](@ref).

Under the default `FractionOf(0.5)`, it leaves out each asset that is finite at no more than half of the kept rows. The column of such an asset holds one value at no fewer than half of the kept rows. An estimator of breakdown point one half can fit such rows on a hyperplane. MCD at the default `alpha`, and S and MM at the default `bdp`, are such estimators. An estimator of a lower breakdown point, such as MCD at a larger `alpha` or Tyler, tolerates a longer block. The bound of one half serves each of them.

The fill keeps each other gap, such as a missing return. A panel with holidays then reads the same assets.

# Algorithm

 1. Return `nothing` when `ce` answers `false` to [`needs_general_position`](@ref).
 2. Otherwise, flag each asset that `amsk` keeps at every row.
 3. Count the kept rows `n`: the rows of `S` with a finite cell at a flagged asset. When `n` is above zero, unflag each asset whose column of `S` is finite at fewer than `cross_sectional_core_rows(min_core, n)` rows. An asset that leaves removes only rows at which no other flagged asset is finite. Each finite cell of a flagged asset lies in a kept row, so the count of the column is its count over the kept rows. With no kept row the flags stay, and the guard reads the row limit of `ce`.
 4. Return `nothing` when every asset is flagged, and the flags otherwise. A mask with no flag gives every asset the diagonal.

# Arguments

  - `ce`: Covariance estimator of the standardised idiosyncratic returns.
  - `min_core`: The Core Bound of the prior, the `min_core` field of [`CrossSectionalFactorPrior`](@ref).
  - `S`: Standardised idiosyncratic returns with no fill, `observations × assets`.
  - `amsk`: The active mask of the rows of `S`, `observations × assets`.

# Returns

  - `cmsk::Option{BitVector}`: `true` at each asset that `ce` reads, or `nothing` when it reads every asset.

# Related

  - [`cross_sectional_correlation_rows`](@ref)
  - [`cross_sectional_core_rows`](@ref)
  - [`needs_general_position`](@ref)
  - [`coverage_mask`](@ref)
"""
function cross_sectional_scatter_assets(ce::StatsBase.CovarianceEstimator,
                                        min_core::Option{<:AbstractCountOrFraction},
                                        S::MatNum, amsk::AbstractMatrix{<:Bool})
    if !needs_general_position(ce)
        return nothing
    end
    cmsk = BitVector([all(view(amsk, :, i)) for i in axes(amsk, 2)])
    # An asset that is active at every row can still hold a block of gaps, which the fill
    # makes a block of one value. A column that is finite at fewer of the kept rows than the
    # Core Bound asks for leaves (#2660). With no kept row, the flags stay, and the guard
    # reads the row limit. Each finite cell of a flagged asset lies in a kept row.
    obs = [any(i -> cmsk[i] && isfinite(S[t, i]), axes(S, 2)) for t in axes(S, 1)]
    n = count(obs)
    if !iszero(n)
        m = cross_sectional_core_rows(min_core, n)
        cmsk .&= [count(isfinite, view(S, :, i)) >= m for i in axes(S, 2)]
    end
    return all(cmsk) ? nothing : cmsk
end
"""
    cross_sectional_core_rows(min_core::Nothing, n::Integer)
    cross_sectional_core_rows(min_core::CountOf, n::Integer)
    cross_sectional_core_rows(min_core::FractionOf{<:Any, Nothing}, n::Integer)
    cross_sectional_core_rows(min_core::FractionOf, n::Integer)

Returns the least number of the `n` kept rows at which a robust idiosyncratic scatter needs the column of an asset to be finite.

This is the reader of the Core Bound `min_core` of [`CrossSectionalFactorPrior`](@ref). A fraction that states no mode is a strict bound: it asks for more than its part of the kept rows. The column of an asset that is finite at exactly half of them holds one value at the other half. An estimator of breakdown point one half can fit those rows on a hyperplane. The bound asks for every kept row at `FractionOf(1)`.

A fraction that states a mode asks for its part of the kept rows, rounded by that mode. `FractionOf(0.5; rounding = RoundUp)` admits an asset that is finite at exactly half of an even number of rows. State a mode for an estimator that tolerates such a column.

A count clamps to the kept rows, so a count above `n` asks for every kept row too.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing`: return zero. No bound leaves out no asset.
 2. [`CountOf`](@ref): return `min(min_core.val, n)`.
 3. [`FractionOf`](@ref) with no mode: return `min(fraction_floor(min_core.val, n) + 1, n)`, the least count whose share of the kept rows is more than the fraction, see [`fraction_floor`](@ref).
 4. [`FractionOf`](@ref) with a mode: return `clamp(fraction_round(min_core.val, n, min_core.rounding), 1, n)`, see [`fraction_round`](@ref).

# Arguments

  - `min_core`: The Core Bound.
  - `n`: The number of kept rows, `n >= 1`.

# Returns

  - `m::Int`: The number of finite rows that the bound asks for, in `0:n`.

# Examples

```jldoctest
julia> PortfolioOptimisers.cross_sectional_core_rows(FractionOf(0.5), 10)
6

julia> PortfolioOptimisers.cross_sectional_core_rows(FractionOf(0.5; rounding = RoundUp), 10)
5

julia> PortfolioOptimisers.cross_sectional_core_rows(FractionOf(1), 10)
10

julia> PortfolioOptimisers.cross_sectional_core_rows(CountOf(40), 10)
10
```

# Related

  - [`cross_sectional_scatter_assets`](@ref)
  - [`fraction_floor`](@ref)
  - [`fraction_round`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_core_rows(::Nothing, ::Integer)
    return 0
end
function cross_sectional_core_rows(min_core::CountOf, n::Integer)
    return min(min_core.val, n)
end
# With no stated mode the bound is strict, and no `RoundingMode` gives a strict bound: each
# leaves a whole number as it is, and half of an even `n` is one.
function cross_sectional_core_rows(min_core::FractionOf{<:Any, Nothing}, n::Integer)
    return min(fraction_floor(min_core.val, n) + 1, n)
end
function cross_sectional_core_rows(min_core::FractionOf, n::Integer)
    return clamp(fraction_round(min_core.val, n, min_core.rounding), 1, n)
end
"""
    cross_sectional_complete_scatter(scomp::DiagonalCompletion,
                                     ce::StatsBase.CovarianceEstimator, C::MatNum, S::MatNum,
                                     cmsk::BitVector) -> MatNum
    cross_sectional_complete_scatter(scomp::PairwiseCompletion,
                                     ce::StatsBase.CovarianceEstimator, C::MatNum, S::MatNum,
                                     cmsk::BitVector) -> MatNum

Return the matrix whose correlations a Cross-Sectional Factor Prior reads, with the pairs that a robust scatter leaves out.

[`cross_sectional_idiosyncratic_covariance`](@ref) calls it when `ce` reads only the assets of `cmsk`, which [`cross_sectional_scatter_assets`](@ref) gives. The batch fit and the call with no data of the carry fold reach it over the same rows, and the two agree.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`DiagonalCompletion`](@ref): return `C`. Each pair with an asset outside the core keeps `NaN`, so the idiosyncratic covariance gives it zero. The asset has no variance there, so a [`BlockDiagonalCovariance`](@ref) puts it in no block.
 2. [`PairwiseCompletion`](@ref):
     1. Convert `C` to a correlation. The core block is the correlation that the later steps compute from `C`, and the diagonal is one.
     2. Resolve `min_obs` to a number of rows `m` with [`cross_sectional_least_count`](@ref). A fraction is a part of the rows that the joint fit keeps. These are the rows of `S` with a finite cell at an asset of `cmsk`.
     3. For each pair with an asset outside `cmsk`, take the rows of `S` at which both assets are finite. With fewer than `m` such rows, keep `NaN`.
     4. Otherwise, fit `ce` on the two columns over those rows, and write the correlation of the fit at the pair. [`obs_weights_view`](@ref) cuts each fixed observation weight of `ce` to the rows. A fit that refuses its rows with a `DomainError` or a [`SingularFitError`](@ref), or that warns, keeps `NaN`, see [`refit_correlation`](@ref).
     5. Warn once with the pairs that keep `NaN` after a fit, and return the correlation.

# Arguments

  - `scomp`: The Scatter Completion of the prior.
  - `ce`: Covariance estimator of the standardised idiosyncratic returns.
  - `C`: The covariance of the core, expanded onto every asset with `NaN` outside the core.
  - `S`: Standardised idiosyncratic returns with no fill, `observations × assets`.
  - `cmsk`: `true` at each asset of the core.

# Returns

  - `C::MatNum`: `C` under [`DiagonalCompletion`](@ref), and the correlation under [`PairwiseCompletion`](@ref).

# Related

  - [`AbstractScatterCompletion`](@ref)
  - [`cross_sectional_idiosyncratic_covariance`](@ref)
  - [`cross_sectional_structured_covariance`](@ref)
  - [`refit_correlation`](@ref)
"""
function cross_sectional_complete_scatter(::DiagonalCompletion,
                                          ::StatsBase.CovarianceEstimator, C::MatNum,
                                          ::MatNum, ::BitVector)
    return C
end
function cross_sectional_complete_scatter(scomp::PairwiseCompletion,
                                          ce::StatsBase.CovarianceEstimator, C::MatNum,
                                          S::MatNum, cmsk::BitVector)
    # The later steps divide by the square roots of the diagonal, which are one here, so the
    # core block reaches them as the correlation that they compute from `C` itself.
    R = StatsBase.cov2cor(Matrix(C), sqrt.(LinearAlgebra.diag(C)))
    F = isfinite.(S)
    # A fraction in `min_obs` is a part of the rows that the joint fit of the core keeps: the
    # rows with a finite cell at an asset of the core (#2661).
    m = cross_sectional_least_count(scomp.min_obs,
                                    count(t -> any(i -> cmsk[i] && F[t, i], axes(F, 2)),
                                          axes(F, 1)))
    bad = Tuple{Int, Int}[]
    for j in axes(R, 2), i in 1:(j - 1)
        if cmsk[i] && cmsk[j]
            continue
        end
        rows = view(F, :, i) .& view(F, :, j)
        if count(rows) < m
            continue
        end
        r = refit_correlation(obs_weights_view(ce, rows), S[rows, [i, j]])[1, 2]
        if !(isfinite(r))
            push!(bad, (i, j))
        end
        R[i, j] = R[j, i] = r
    end
    for i in axes(R, 1)
        R[i, i] = one(eltype(R))
    end
    if !isempty(bad)
        @warn("The pairwise fit of the idiosyncratic scatter refused its rows or warned for the asset pairs $(bad). Each such pair takes no correlation.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return R
end
"""
$(DocStringExtensions.TYPEDEF)

A logger that records whether a call warned, and passes each message of a lower level on.

[`refit_correlation`](@ref) runs a fit under it, so that a warning of the fit marks the fit as failed. A message of the level `Warn` or above sets `warned` and goes no further. Each other message goes to `parent` under its own filters.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Related

  - [`refit_correlation`](@ref)
"""
@concrete struct WarnFlagLogger <: Base.CoreLogging.AbstractLogger
    """
    The logger that takes each message below the level `Warn`.
    """
    parent
    """
    `true` once a message of the level `Warn` or above arrives.
    """
    warned
    function WarnFlagLogger(parent::Base.CoreLogging.AbstractLogger,
                            warned::Base.RefValue{Bool})
        return new{typeof(parent), typeof(warned)}(parent, warned)
    end
end
function Base.CoreLogging.min_enabled_level(lg::WarnFlagLogger)
    return min(Base.CoreLogging.Warn, Base.CoreLogging.min_enabled_level(lg.parent))
end
function Base.CoreLogging.shouldlog(lg::WarnFlagLogger, level, args...)
    return level >= Base.CoreLogging.Warn ||
           (level >= Base.CoreLogging.min_enabled_level(lg.parent) &&
            Base.CoreLogging.shouldlog(lg.parent, level, args...))
end
function Base.CoreLogging.catch_exceptions(lg::WarnFlagLogger)
    return Base.CoreLogging.catch_exceptions(lg.parent)
end
function Base.CoreLogging.handle_message(lg::WarnFlagLogger, level, args...; kwargs...)
    if level >= Base.CoreLogging.Warn
        lg.warned[] = true
        return nothing
    end
    return Base.CoreLogging.handle_message(lg.parent, level, args...; kwargs...)
end
"""
    cross_sectional_scatter_message(ce::Option{<:StatsBase.CovarianceEstimator},
                                    min_core::Option{<:AbstractCountOrFraction},
                                    S::Option{<:StatsBase.CovarianceEstimator},
                                    amsk::AbstractMatrix{<:Bool}) -> nothing
    cross_sectional_scatter_message(ce::StatsBase.CovarianceEstimator,
                                    min_core::Option{<:AbstractCountOrFraction}, S::MatNum,
                                    amsk::AbstractMatrix{<:Bool}) -> Option{String}

Return the cause when the covariance estimator `ce` of a [`CrossSectionalFactorPrior`](@ref) cannot fit the standardised idiosyncratic returns `S`, and `nothing` when it can.

The [`cross_sectional_scatter_estimator`](@ref) of `ce` reads the rows and the assets of [`cross_sectional_correlation_rows`](@ref). The function reads the limit of [`fit_rows_message`](@ref) over them. A robust scatter, such as [`MinimumCovarianceDeterminant`](@ref), needs more observations than assets. With an `S` that is `nothing` or an estimator, the prior reads no residual: it takes a diagonal, or the carry fold folded the estimator.

# Arguments

  - `ce`: The covariance estimator `ce` of the prior, or `nothing`.
  - `min_core`: The Core Bound of the prior, which [`cross_sectional_scatter_assets`](@ref) reads.
  - `S`: Standardised idiosyncratic returns with no fill, `observations × assets`, the estimator that the carry fold folded over them, or `nothing`.
  - `amsk`: The active mask of the rows of `S`, `observations × assets`.

# Returns

  - `msg::Option{String}`: The cause, or `nothing`.

# Related

  - [`cross_sectional_assemble`](@ref)
  - [`cross_sectional_idiosyncratic_covariance`](@ref)
  - [`fit_rows_message`](@ref)
"""
function cross_sectional_scatter_message(::Option{<:StatsBase.CovarianceEstimator},
                                         ::Option{<:AbstractCountOrFraction},
                                         ::Option{<:StatsBase.CovarianceEstimator},
                                         ::AbstractMatrix{<:Bool})
    return nothing
end
function cross_sectional_scatter_message(ce::StatsBase.CovarianceEstimator,
                                         min_core::Option{<:AbstractCountOrFraction},
                                         S::MatNum, amsk::AbstractMatrix{<:Bool})
    cex, X, kw, _ = cross_sectional_correlation_rows(cross_sectional_scatter_estimator(ce),
                                                     min_core, S, amsk)
    return fit_rows_message(cex, X; kw...)
end
"""
    cross_sectional_least_count(part::CountOf, n::Integer)
    cross_sectional_least_count(part::FractionOf, n::Integer)

Returns the least number of members of a set of `n` members that a floor of a Cross-Sectional Factor Prior asks for.

The floors `min_assets` of [`CrossSectionalFactorPrior`](@ref) and `min_obs` of [`PairwiseCompletion`](@ref) take a [`CountOf`](@ref) or a [`FractionOf`](@ref). A count gives its number, and is not clamped to the set, so a count above `n` admits no member. A fraction rounds with [`fraction_count`](@ref) to at least one member, also on a set with no member.

A joint fit with no asset in its core has no row. A fraction in `min_obs` then asks for one shared row, and a pair with no shared row is not fitted. The default direction is up, because a floor that rounds down can ask for less than the stated part.

# Arguments

  - `part`: The floor.
  - `n`: The size of the set, `n >= 0`.

# Returns

  - `m::Integer`: The number of members that the floor asks for.

# Examples

```jldoctest
julia> PortfolioOptimisers.cross_sectional_least_count(FractionOf(0.25), 10)
3

julia> PortfolioOptimisers.cross_sectional_least_count(CountOf(30), 10)
30
```

# Related

  - [`fraction_count`](@ref)
  - [`cross_sectional_minra`](@ref)
  - [`cross_sectional_complete_scatter`](@ref)
"""
function cross_sectional_least_count(part::CountOf, ::Integer)
    return part.val
end
function cross_sectional_least_count(part::FractionOf, n::Integer)
    return max(fraction_count(part, n, RoundUp), 1)
end
"""
    cross_sectional_known_groups(ce::Option{<:StatsBase.CovarianceEstimator},
                                 pnl::Option{<:AssetPanel}, rows) -> nothing
    cross_sectional_known_groups(ce::BlockDiagonalCovariance, pnl::AssetPanel, rows)
        -> Option{<:KnownGroups}

Return the Known Groups that the idiosyncratic covariance of a [`CrossSectionalFactorPrior`](@ref) reads at its fitted observations.

The fit starts after the warm-up of the Descriptors and the lag of the exposures. The label of an asset can have its only observation in those rows. The function therefore reads the labels over every row of the panel, and then cuts them to the fitted rows. An inactive cell of the panel holds no label. It warns with the assets that lose their label over the whole panel, see [`warn_lost_labels`](@ref).

# Arguments

  - `ce`: The covariance estimator `ce` of the prior, or `nothing`. Only a [`BlockDiagonalCovariance`](@ref) reads Known Groups.
  - `pnl`: The Asset Panel of the returns data of the prior.
  - `rows`: The position of each fitted observation in the panel.

# Returns

  - `grp::Option{<:KnownGroups}`: The groups over the fitted observations, or `nothing`.

# Related

  - [`known_groups`](@ref)
  - [`cross_sectional_idiosyncratic_covariance`](@ref)
"""
function cross_sectional_known_groups(::Option{<:StatsBase.CovarianceEstimator},
                                      ::Option{<:AssetPanel}, ::Any)
    return nothing
end
function cross_sectional_known_groups(ce::BlockDiagonalCovariance, pnl::AssetPanel, rows)
    warn_lost_labels(ce.group, nothing, pnl, pnl.amsk)
    T, N = size(pnl.amsk)
    return known_groups_view(known_groups(ce.group, nothing, pnl, pnl.amsk, T, N), rows, :)
end
"""
    cross_sectional_idiosyncratic_covariance(ce::Nothing, scomp, min_core, S, ev::VecNum, amsk,
                                             grp = nothing) -> VecNum
    cross_sectional_idiosyncratic_covariance(ce::StatsBase.CovarianceEstimator,
                                             scomp::AbstractScatterCompletion,
                                             min_core::Option{<:AbstractCountOrFraction},
                                             S::MatNum, ev::VecNum,
                                             amsk::AbstractMatrix{<:Bool},
                                             grp::Option{<:KnownGroups} = nothing) -> MatNum
    cross_sectional_idiosyncratic_covariance(ce::StatsBase.CovarianceEstimator, scomp, min_core,
                                             S::StatsBase.CovarianceEstimator, ev::VecNum, amsk,
                                             grp = nothing) -> MatNum

Return the idiosyncratic covariance of the latest observation.

The variances come from the latest idiosyncratic variances alone, and `ce` gives only the correlations. The diagonal of the answer does not depend on `ce`.

# Mathematical definition

```math
\\begin{align}
\\rho_{ij} &= \\frac{C_{ij}}{\\sqrt{C_{ii} \\, C_{jj}}}\\,, \\\\
D_{ij} &= \\begin{cases}
    v_{Ti} & i = j\\,, \\\\
    \\sqrt{v_{Ti} \\, v_{Tj}} \\, \\rho_{ij} & i \\neq j\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``C_{ij}``: Entry of the covariance that `ce` estimates from the standardised idiosyncratic returns ``z_{ti}``, with no fill. A cell with no finite value stays a gap for `ce`, because a value written into it is not an observation of the pair. A fill with the mean of the other assets of its observation, as the scenarios take, correlates the asset with each of them.
  - ``\\rho_{ij}``: Correlation of assets ``i`` and ``j``. It is ``0`` when ``C`` gives no finite one.
  - ``D_{ij}``: Entry of ``\\mathbf{D}``.
  - $(math_dict[:D_orth])
  - $(math_dict[:z_ti_idio])
  - $(math_dict[:v_ti_idio])
  - $(math_dict[:T])

# Algorithm

 1. If `ce` is `nothing`, return `ev`, the latest idiosyncratic variances. The block then carries a vector, and the asset covariance takes a diagonal.
 2. If `S` is an estimator, the carry fold folded it over the rows. Read `C` from its state with the call of `Statistics.cov` with no data.
 3. Otherwise, take the [`cross_sectional_scatter_estimator`](@ref) of `ce`, and its rows with [`cross_sectional_correlation_rows`](@ref), with their keyword arguments. Estimate the covariance `C` of the rows. When it keeps no row, the rows observe no pair, so `C` is the identity and no estimator runs. Expand `C` with [`expand_moment`](@ref) onto every asset, with `NaN` at each asset that the rows leave out. Such an asset takes the diagonal, unless the Scatter Completion `scomp` gives its pairs a correlation through [`cross_sectional_complete_scatter`](@ref).
 4. Apply the rule of `ce` to `C`, and give it the variances `ev`, with [`cross_sectional_structured_covariance`](@ref).

# Arguments

  - `ce`: The covariance estimator `ce` of the prior, or `nothing`.
  - `scomp`: Scatter Completion, a member of [`AbstractScatterCompletion`](@ref). Only the method with rows reads it.
  - `min_core`: Core Bound, which [`cross_sectional_scatter_assets`](@ref) reads. Only the method with rows reads it.
  - `S`: Standardised idiosyncratic returns with no fill, `observations × assets`, from [`cross_sectional_standardised_residuals`](@ref) with no rule, or the estimator that carries their fold.
  - `ev`: The latest idiosyncratic variances, one per asset.
  - `amsk`: The active mask, `observations × assets`. A `ce` with a non-finite [`gap_fill_value`](@ref) reads it, and so does a [`BlockDiagonalCovariance`](@ref).
  - `grp`: The Known Groups at the rows of `S`, from [`cross_sectional_known_groups`](@ref), or `nothing`.

# Returns

  - `esigma::VecNum`: The latest idiosyncratic variances, when `ce` is `nothing`.
  - `esigma::MatNum`: The idiosyncratic covariance otherwise.

# Related

  - [`cross_sectional_standardised_residuals`](@ref)
  - [`cross_sectional_correlation_rows`](@ref)
  - [`cross_sectional_structured_covariance`](@ref)
  - [`cross_sectional_complete_scatter`](@ref)
  - [`gap_fill_value`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`CrossSectionalFactorModel`](@ref)
"""
function cross_sectional_idiosyncratic_covariance(::Nothing, ::Any, ::Any, ::Any,
                                                  ev::VecNum, ::Any, ::Any = nothing)
    return ev
end
function cross_sectional_idiosyncratic_covariance(ce::StatsBase.CovarianceEstimator,
                                                  scomp::AbstractScatterCompletion,
                                                  min_core::Option{<:AbstractCountOrFraction},
                                                  S::MatNum, ev::VecNum,
                                                  amsk::AbstractMatrix{<:Bool},
                                                  grp::Option{<:KnownGroups} = nothing)
    sce = cross_sectional_scatter_estimator(ce)
    cex, X, kw, cmsk = cross_sectional_correlation_rows(sce, min_core, S, amsk)
    # No row observes no pair, so the correlation is the identity, and the block is the
    # diagonal. Some estimators raise over no row, so none runs (#2637). An asset that the
    # estimator does not read takes the diagonal too (#2655). Rows with no asset hold no
    # finite cell, so an estimator that reads no asset keeps no row.
    N = size(X, 2)
    C = if iszero(size(X, 1))
        Matrix{real(eltype(X))}(LinearAlgebra.I, N, N)
    else
        Statistics.cov(cex, X; dims = 1, kw...)
    end
    # A pair with an asset outside the core takes the answer of the Scatter Completion
    # (#2661). With no core, there is no such pair.
    C = if isnothing(cmsk)
        C
    else
        cross_sectional_complete_scatter(scomp, sce, expand_moment(C, cmsk), S, cmsk)
    end
    return cross_sectional_structured_covariance(ce, C, S, ev, amsk, grp)
end
function cross_sectional_idiosyncratic_covariance(ce::StatsBase.CovarianceEstimator, ::Any,
                                                  ::Any, S::StatsBase.CovarianceEstimator,
                                                  ev::VecNum, ::Any, ::Any = nothing)
    return cross_sectional_structured_covariance(ce, Statistics.cov(S), nothing, ev,
                                                 nothing, nothing)
end
"""
    cross_sectional_structured_covariance(ce::StatsBase.CovarianceEstimator, C::MatNum, S,
                                          ev::VecNum, amsk, grp) -> MatNum
    cross_sectional_structured_covariance(ce::ThresholdedCovariance, C::MatNum, S, ev::VecNum,
                                          amsk, grp) -> MatNum
    cross_sectional_structured_covariance(ce::BlockDiagonalCovariance, C::MatNum, S::MatNum,
                                          ev::VecNum, amsk::AbstractMatrix{<:Bool}, grp)
        -> MatNum

Return the idiosyncratic covariance of the latest observation from the covariance of the standardised idiosyncratic returns, under the rule of the `ce` of the prior.

[`cross_sectional_idiosyncratic_covariance`](@ref) states the definition. The batch fit and the carry fold estimate `C` by different routes, and both reach this function.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`ThresholdedCovariance`](@ref): set the small correlations of `C` to zero with [`threshold_correlations!`](@ref). Give the result the variances `ev` with [`cross_sectional_rescaled_covariance`](@ref). Then repair it under `ce.pdm` with [`repair_finite_block!`](@ref). The repair reads the matrix that the prior adds to the systematic part.
 2. [`BlockDiagonalCovariance`](@ref): reduce `C` to its blocks with [`block_diagonal!`](@ref), over the rows `S`, their mask and the Known Groups `grp`. Then give the result the variances `ev`. The correlations of each block have their own repair, and new variances keep a positive semidefinite matrix positive semidefinite.
 3. Any other estimator: give `C` the variances `ev`. The estimator states its own repair.

# Arguments

  - `ce`: The covariance estimator `ce` of the prior.
  - `C`: The covariance of the standardised idiosyncratic returns, `assets × assets`.
  - `S`: Standardised idiosyncratic returns with no fill, `observations × assets`. Only a [`BlockDiagonalCovariance`](@ref) reads them.
  - `ev`: The latest idiosyncratic variances, one per asset.
  - `amsk`: The active mask of the rows of `S`.
  - `grp`: The Known Groups at the rows of `S`, or `nothing`.

# Returns

  - `D::MatNum`: The idiosyncratic covariance.

# Related

  - [`cross_sectional_idiosyncratic_covariance`](@ref)
  - [`cross_sectional_scatter_estimator`](@ref)
"""
function cross_sectional_structured_covariance(::StatsBase.CovarianceEstimator, C::MatNum,
                                               ::Any, ev::VecNum, ::Any, ::Any)
    return cross_sectional_rescaled_covariance(C, ev)
end
function cross_sectional_structured_covariance(ce::ThresholdedCovariance, C::MatNum, ::Any,
                                               ev::VecNum, ::Any, ::Any)
    D = cross_sectional_rescaled_covariance(threshold_correlations!(Matrix(C), ce.t), ev)
    return repair_finite_block!(ce.pdm, D)
end
function cross_sectional_structured_covariance(ce::BlockDiagonalCovariance, C::MatNum,
                                               S::MatNum, ev::VecNum,
                                               amsk::AbstractMatrix{<:Bool},
                                               grp::Option{<:KnownGroups})
    B, _ = block_diagonal!(ce, Matrix(C), S, nothing; amsk = amsk, groups = grp)
    return cross_sectional_rescaled_covariance(B, ev)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the covariance with the correlations of one matrix and the variances of another estimate.

# Algorithm

 1. Convert `C` to the correlation `R`.
 2. Set a correlation that is not finite to zero, and set the diagonal to one.
 3. Scale `R` by the square roots of `ev`, giving `D`. Copy the lower triangle of `D` into the upper one, so `D` is symmetric to the last bit. Write `ev` on its diagonal.

# Arguments

  - `C`: The covariance that gives the correlations, `assets × assets`.
  - `ev`: The variances of the result, one per asset. An asset with no finite variance gets a row and a column of `NaN`.

# Returns

  - `D::MatNum`: The covariance.

# Related

  - [`cross_sectional_structured_covariance`](@ref)
"""
function cross_sectional_rescaled_covariance(C::MatNum, ev::VecNum)
    R = StatsBase.cov2cor(Matrix(C), sqrt.(LinearAlgebra.diag(C)))
    R .= ifelse.(isfinite.(R), R, zero(eltype(R)))
    R[LinearAlgebra.diagind(R)] .= one(eltype(R))
    se = sqrt.(ev)
    # The two triangles multiply in a different order, so they differ by round-off. The clip
    # accepts such a block, and its square root then refuses it as not Hermitian. Each repair
    # reads the lower triangle, so the copy leaves the input of a repair as it was.
    D = Matrix(LinearAlgebra.Symmetric(R .* se .* transpose(se), :L))
    D[LinearAlgebra.diagind(D)] .= ev
    return D
end
"""
    assert_idiosyncratic_slot(ce::Nothing)
    assert_idiosyncratic_slot(ce::StatsBase.CovarianceEstimator)

Refuse a covariance estimator that a [`CrossSectionalFactorPrior`](@ref) cannot fit over its standardised idiosyncratic returns.

The prior gives the residuals and their mask to `ce`, and no Asset Panel. A [`BlockDiagonalCovariance`](@ref) that is the `ce` of the prior itself gets its Known Groups from [`cross_sectional_known_groups`](@ref). One that lies inside another estimator gets none.

# Arguments

  - `ce`: The covariance estimator `ce` of the prior, or `nothing`.

# Validation

  - `ce` is not an [`AbstractVarianceEstimator`](@ref), see [`assert_covariance_estimator`](@ref).
  - The estimator that [`cross_sectional_scatter_estimator`](@ref) gives for `ce` answers `false` to [`reads_panel_fields`](@ref). An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`CrossSectionalFactorPrior`](@ref)
  - [`cross_sectional_known_groups`](@ref)
"""
function assert_idiosyncratic_slot(::Nothing)::Nothing
    return nothing
end
function assert_idiosyncratic_slot(ce::StatsBase.CovarianceEstimator)::Nothing
    assert_covariance_estimator(ce, :ce)
    # The prior reads the labels of the outer `BlockDiagonalCovariance`, and fits the inner
    # estimator with no panel.
    @argcheck(!reads_panel_fields(cross_sectional_scatter_estimator(ce)),
              ArgumentError("the `ce` of a `CrossSectionalFactorPrior` reads a Panel Field inside a $(nameof(typeof(ce))), and the prior fits that estimator over its idiosyncratic returns with no panel. For the correlations inside the groups of a Panel Field, make the `BlockDiagonalCovariance` with the field `group` the `ce` of the prior, and put the other estimator inside it."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the returns data that the Return Forecast of the carry fold of a Cross-Sectional Factor Prior scores its Descriptors over.

The batch fit gives the forecast the returns data that the estimated members read: the returns with the benchmark weights on the panel, and under observed factors the returns net of them. The benchmark weights of a row read that row and its membership in `members`, so the rows of `win` are enough to build them. The timestamps of `win` stay on the data, because a forecast that cuts its folds at dates reads them.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `win`: Panel rows, with their returns, Asset Panel and Exogenous Series.
  - `der`: The derived series of the rows of `win`, `(; Xn, Xl)`, or `nothing` without an observed factor.
  - `members`: The benchmark membership of the rows of `win`.

# Returns

  - `rd::ReturnsResult`: The returns data of the forecast over the rows of `win`.

# Related

  - [`cross_sectional_carry_forecast_returns`](@ref)
  - [`cross_sectional_carry_scores`](@ref)
  - [`cross_sectional_benchmark_stage`](@ref)
"""
function cross_sectional_forecast_window(pe::CrossSectionalFactorPrior, win::ReturnsResult,
                                         der::Option{<:NamedTuple},
                                         members::AbstractMatrix{Bool})
    (; rdb) = cross_sectional_benchmark_stage(pe, win.X, nothing, win.pnl; ne = win.ne,
                                              E = win.E, iv = win.iv, ivpa = win.ivpa,
                                              members = members)
    return if isnothing(der) && isnothing(win.ts)
        rdb
    else
        ReturnsResult(; nx = rdb.nx, X = isnothing(der) ? rdb.X : der.Xl, nf = rdb.nf,
                      F = rdb.F, ne = rdb.ne, E = rdb.E, ts = win.ts, iv = rdb.iv,
                      ivpa = rdb.ivpa, pnl = rdb.pnl)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Appends the Descriptor scores of the new observations of a step to the carry fold of a Cross-Sectional Factor Prior.

A Return Forecast that computes its history one observation at a time, as [`folds_forecast_rows`](@ref) answers, reads its scores at each fitted observation. A score reads the last [`lookback`](@ref) panel rows of its observation and no factor-model block, so a step computes the scores of its new observations alone, from the rows that it carries. A Descriptor that carries a state reads the new observations alone, as [`descriptor_carry`](@ref) folds them, so it adds no row: the state carries the Descriptor Scores with the state of each such Descriptor. A fit of every observation then reads the scores that the state carries, and no panel row before the carried ones. A member that trains on rows before the block also reads the last rows of the warm-up that [`cross_sectional_forecast_lead`](@ref) counts, so the state keeps their scores before the scores of the first row of the histories.

# Algorithm

 1. Return `st` unchanged when the forecast does not fold.
 2. Take the Descriptor Scores that the state carries, or the ones of the forecast at the first step. Keep the last `carry_lookback(ds.descriptors) + n - 1` rows of `win` and of its derived series, as [`carry_lookback`](@ref) counts them, and build the returns data of the forecast over them with [`cross_sectional_forecast_window`](@ref).
 3. Fold the `n` rows of the step into the Descriptors that carry a state with [`descriptor_carry`](@ref).
 4. Count the rows of the step to score: the `m` observations after the warm-up and the last `a` rows of the warm-up before them, as [`cross_sectional_forecast_lead`](@ref) counts them, up to `n`. When the histories hold a row before the step, every row of the step follows the warm-up, so the count is `m`. When the count is zero, return the state with the folded Descriptor Scores alone.
 5. Score the Descriptors of the forecast over those rows with [`descriptor_panel_scores`](@ref), with the Descriptors that the fold reads off the states, and keep the counted rows.
 6. Append them to the scores that the state carries with [`cross_sectional_fold_append`](@ref), and keep the last `a` rows before the histories and every row of the histories with [`cross_sectional_window_trim`](@ref). Keep the folded Descriptor Scores.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `st`: The state, with the rows of the step appended to its histories.
  - `win`: The carried rows followed by the rows of the step.
  - `rows`: The rows of the step, as [`cross_sectional_fold_rows`](@ref) returns them. Its `Ms` holds the `m` new observations after the warm-up, the last rows of `win`, and its `der` the derived series of every row of `win`, or `nothing` without an observed factor.
  - `n`: Number of rows of the step, the last rows of `win`.

# Returns

  - `st::CrossSectionalCarryState`: The state with the scores of the new observations appended, and the Descriptor Scores after the rows of the step in `fds`.

# Related

  - [`cross_sectional_carry_fold`](@ref)
  - [`cross_sectional_carry_forecast`](@ref)
  - [`cross_sectional_forecast_lead`](@ref)
"""
function cross_sectional_carry_scores(pe::CrossSectionalFactorPrior,
                                      st::CrossSectionalCarryState, win::ReturnsResult,
                                      rows::StepRows, n::Integer)
    if !folds_forecast_rows(pe.rfe)
        return st
    end
    ds = something(st.fds, pe.rfe.scores)
    der = rows.der
    T = size(win.X, 1)
    # A Descriptor that carries a state reads the rows of the step alone, so the window holds
    # the rows that the other Descriptors read before the rows of the step.
    k = min(T, something(carry_lookback(ds.descriptors), T) + n - 1)
    r = (T - k + 1):T
    dk = isnothing(der) ? nothing : (; Xl = view(der.Xl, r, :))
    rdk = cross_sectional_forecast_window(pe, k == T ? win : port_opt_view(win, r, :), dk,
                                          view(rows.members, r, :))
    dc = descriptor_carry(ds, rdk, n)
    m = size(rows.Ms, 3)
    # The state also keeps the scores of the last `a` rows of the warm-up, which a member that
    # trains on rows before the block reads. Once the histories hold a row before the step,
    # every row of the step follows the warm-up, so `m == n` and `c == m`.
    a = cross_sectional_forecast_lead(pe.rfe, pe.lag)
    c = min(n, m + a)
    if iszero(c)
        return cross_sectional_carry_with(st, (; fds = dc.xf))
    end
    P = descriptor_panel_scores(dc.xv, rdk)
    # The bound keeps JET from pairing an untyped `st.fsc` with another append method.
    fsc = cross_sectional_fold_append(st.fsc::Option{<:PanelScores},
                                      return_forecast_cut(P, (k - c + 1):k))
    # The scores hold the rows of the histories and at most `a` rows before them, so the cut
    # drops rows of the warm-up alone, until the histories hold a row before the step.
    h = size(something(st.Ms, rows.Ms), 3) + a
    return cross_sectional_carry_with(st,
                                      (; fsc = cross_sectional_window_trim(fsc, h),
                                       fds = dc.xf))
end
function carry_lookback(rfe::Union{FixedWeightedReturnForecast, ExpWeightedReturnForecast,
                                   TargetReturnForecast})::Option{<:Integer}
    return carry_lookback(rfe.scores.descriptors)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Brings the Return Forecast rows of the carry fold of a Cross-Sectional Factor Prior up to its fitted observations.

A Return Forecast that computes its history one observation at a time, as [`folds_forecast_rows`](@ref) answers, computes the rows of its new observations from its fold state and from the scores and the block at those observations and at the [`forecast_target_gap`](@ref) observations before them. A step that fits the new observations alone changes no past row of the block, so the state keeps its rows and its fold state, and computes the rows of the new observations. A step that fits every observation again can change every row of the block, so it computes every row again from an empty fold state, from the scores that the state carries.

# Algorithm

 1. Return `st` unchanged when the forecast does not fold. The fold calls this function after a fit, so `st` always holds a regression.
 2. Keep the carried rows and the fold state when `stepped` is `true`, and none otherwise. Take the fitted observations after the kept rows, and the last `forecast_target_gap(pe.rfe)` kept rows before them, or every kept row when there are fewer.
 3. Build the block of those observations from the state, with [`cross_sectional_carry_append`](@ref). Its leverage-one mask is that of [`leverage_one_variance_mask`](@ref), which reads the whole history under the active mask of the state. A variance then keeps a mark whose residual is before those observations. A block of every fitted observation takes the mask of the fit. Under a `variance_leverage_one_mask` that reads a gap at each Leverage-One Pair, each block takes it. The block holds the active mask too, so [`forecast_idiosyncratic_returns`](@ref) keeps the finite residual of an inactive asset, which the fit does not mark. Take the member of the Orthogonal Forecast Fit `pe.ofit` with [`orthogonal_forecast_member`](@ref).
 4. Compute the rows of those observations and the new fold state with [`return_forecast_step`](@ref), with the regression that [`orthogonal_forecast_regression`](@ref) gives, as the batch fit gives it to [`return_forecast`](@ref). Read them from a copy of the scores that the state carries at the rows of [`cross_sectional_forecast_rows`](@ref) and from the kept fold state. A member that trains on the rows before the block reads them too.
 5. Append the rows of the new observations to the kept rows, and keep the new fold state.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `st`: The state after the fit of the step.
  - `stepped`: `true` when the step fitted the new observations alone, `false` when it fitted every observation.

# Validation

  - The rules of [`return_forecast_step`](@ref).

# Returns

  - `st::CrossSectionalCarryState`: The state with its Return Forecast rows at every fitted observation, and the fold state of the forecast after them.

# Related

  - [`leverage_one_variance_mask`](@ref)
  - [`cross_sectional_carry_scores`](@ref)
  - [`cross_sectional_carry_fold`](@ref)
  - [`return_forecast_result`](@ref)
"""
function cross_sectional_carry_forecast(pe::CrossSectionalFactorPrior,
                                        st::CrossSectionalCarryState, stepped::Bool)
    if !folds_forecast_rows(pe.rfe)
        return st
    end
    k = stepped && !isnothing(st.fh) ? size(st.fh, 1) : 0
    # The targets of the last `g` kept rows mature at this step, so the step reads them again.
    g = forecast_target_gap(pe.rfe)
    j = (k + 1 - min(k, g)):size(st.vs, 1)
    r, ca = cross_sectional_carry_append(pe, st)
    csr = st.csr
    amr = view(st.amsk, r, :)
    # The mark of a variance can come from a row before `j`, so the mask reads the whole history.
    # A block of every row holds that row, and a variance that reads a gap holds no mark.
    h1 = if iszero(k) ||
            isnothing(leverage_one_variance_marks(pe.variance_leverage_one_mask, csr.h1))
        nothing_scalar_array_getindex_odd_order(csr.h1, j, :)
    else
        leverage_one_variance_mask(csr.h1, csr.eps, st.vs, amr, j)
    end
    fnow = factor_basis_slice(ca.fcb, r[j])
    csfm = CrossSectionalFactorModel(; M = view(ca.Ms, :, :, size(ca.Ms, 3)),
                                     L = cross_sectional_reduced_loadings(fnow, ca.L),
                                     b = zeros(real(eltype(st.vs)), size(st.X, 2)),
                                     csr = CrossSectionalRegression(; f = csr.f[j, :],
                                                                    eps = csr.eps[j, :],
                                                                    n = csr.n[j],
                                                                    edof = nothing_scalar_array_getindex(csr.edof,
                                                                                                         j),
                                                                    h1 = h1,
                                                                    dc = nothing_scalar_array_getindex_odd_order(csr.dc,
                                                                                                                 j,
                                                                                                                 :),
                                                                    lv = csr.lv,
                                                                    uf = nothing_scalar_array_getindex_odd_order(csr.uf,
                                                                                                                 j,
                                                                                                                 :)),
                                     Ms = ca.Ms[:, :, j], vs = st.vs[j, :], rw = st.W[j, :],
                                     bw = st.bw[r[j], :], nf = ca.nf, fam = ca.fam,
                                     fcb = fnow, unseen = pe.unseen, lag = pe.lag,
                                     fx = nothing_scalar_array_getindex_odd_order(ca.fx, j,
                                                                                  :),
                                     amr = view(amr, j, :),
                                     variance_leverage_one_mask = pe.variance_leverage_one_mask)
    rfo = orthogonal_forecast_member(pe.ofit, pe.rfe, csfm)
    # The scores sit on the histories after the warm-up, and the fitted rows after the first
    # `lag` of them. The cut copies, so the step can neutralise the copy in place.
    # A fit of every observation makes every row again, from an empty fold state.
    H0, fs0 = iszero(k) ? (nothing, nothing) : (st.fh, st.fst)
    # The scores also hold the rows of the warm-up that `cross_sectional_forecast_lead` counts,
    # before the first row of the histories.
    fsc::PanelScores = st.fsc
    i = cross_sectional_forecast_rows(rfo, r, k, g, size(fsc.S, 3) - size(st.Ms, 3))
    (; hist, fs) = return_forecast_step(rfo, return_forecast_cut(fsc, i), csfm, fs0,
                                        orthogonal_forecast_regression(pe.ofit, pe.cre))
    # The new rows are the last rows of the history of the step.
    H = view(hist, (size(hist, 1) - length(r) + k + 1):size(hist, 1), :)
    return cross_sectional_carry_with(st,
                                      (; fh = cross_sectional_fold_append(H0, H), fst = fs))
end
"""
    cross_sectional_forecast_rows(rfe, r::AbstractUnitRange, k::Integer, g::Integer,
                                  a::Integer)
    cross_sectional_forecast_rows(rfe::TargetReturnForecast, r::AbstractUnitRange,
                                  k::Integer, g::Integer, a::Integer)

Returns the rows of the carried Descriptor scores that a step of the carry fold of a Cross-Sectional Factor Prior hands its Return Forecast.

The step hands the member its new observations, and before them the observations whose target matures at the step: the last `g` observations that the member read, or all of them when it read fewer. The scores start `a` rows before the histories after the warm-up, as [`cross_sectional_forecast_lead`](@ref) counts them, so row `t` of the histories is row `a + t` of the scores.

# Algorithm

The method that Julia selects is the algorithm.

 1. A member that reads the block alone: the fitted observations after the first `k`, and the last `g` of the first `k`, as rows of the scores.
 2. [`TargetReturnForecast`](@ref) under `whole_history`: the member also trains on a row before the block whose forward window reaches into the block, so its observations are the rows of the scores. Return the rows after the first `k` fitted observations, and the `g` rows before them, or every row before them when there are fewer. Without `whole_history`, method 1.

# Arguments

  - `rfe`: The Return Forecast Estimator that the step fits.
  - `r`: The fitted observations, as rows of the histories after the warm-up.
  - `k`: Number of fitted observations that the state keeps.
  - `g`: The observations that a target takes to mature, as [`forecast_target_gap`](@ref) answers.
  - `a`: Number of rows of the warm-up that the scores hold before the histories.

# Returns

  - `rows::AbstractUnitRange`: Rows of the carried scores.

# Related

  - [`cross_sectional_forecast_lead`](@ref)
  - [`cross_sectional_carry_forecast`](@ref)
  - [`return_forecast_step`](@ref)
"""
function cross_sectional_forecast_rows(::Any, r::AbstractUnitRange, k::Integer, g::Integer,
                                       a::Integer)
    return (a + r[k + 1 - min(k, g)]):(a + last(r))
end
function cross_sectional_forecast_rows(rfe::TargetReturnForecast, r::AbstractUnitRange,
                                       k::Integer, g::Integer, a::Integer)
    i = rfe.whole_history ? max(1, a + r[k + 1] - g) : a + r[k + 1 - min(k, g)]
    return i:(a + last(r))
end
"""
    cross_sectional_forecast_lead(rfe, lag::Integer)
    cross_sectional_forecast_lead(rfe::TargetReturnForecast, lag::Integer)

Returns the number of rows of the Descriptor warm-up whose scores the carry fold of a Cross-Sectional Factor Prior keeps for its Return Forecast.

The histories of the carry start `lag` rows before the first fitted observation. A member that trains on a row before the block trains on the last [`forecast_target_gap`](@ref) rows before it, because their forward windows reach into the block. When the gap is longer than `lag`, the first of those rows are rows of the warm-up, and the histories hold no such row. So the state keeps their scores, once, before the scores of the first row of the histories.

# Algorithm

The method that Julia selects is the algorithm.

 1. A member that reads the block alone trains on no row before it. Return zero.
 2. [`TargetReturnForecast`](@ref) under `whole_history`: return `forecast_target_gap(rfe) - lag`, or zero when the gap is not longer than `lag`. Without `whole_history`, method 1.

# Arguments

  - `rfe`: The Return Forecast Estimator that the step fits.
  - `lag`: The lag of the exposures of the prior, `pe.lag`.

# Returns

  - `a::Integer`: The number of rows of the warm-up.

# Related

  - [`cross_sectional_carry_scores`](@ref)
  - [`cross_sectional_forecast_rows`](@ref)
"""
function cross_sectional_forecast_lead(::Any, ::Integer)
    return 0
end
function cross_sectional_forecast_lead(rfe::TargetReturnForecast, lag::Integer)
    return rfe.whole_history ? max(forecast_target_gap(rfe) - lag, 0) : 0
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Brings the outputs of the carry fold of a Cross-Sectional Factor Prior that read the fit up to its fitted observations.

# Algorithm

 1. Bring the Return Forecast rows up with [`cross_sectional_carry_forecast`](@ref).
 2. Bring the Return Forecast history that a slot reads up with [`cross_sectional_carry_history`](@ref). It reads the rows of step 1 when the member folds.
 3. Bring the standardised idiosyncratic returns up with [`cross_sectional_carry_standardised`](@ref).

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `st`: The state after the fit of the step.
  - `stepped`: `true` when the step fitted the new observations alone, `false` when it fitted every observation.

# Returns

  - `st::CrossSectionalCarryState`: The state with the three outputs at every fitted observation.

# Related

  - [`cross_sectional_carry_fold`](@ref)
"""
function cross_sectional_carry_outputs(pe::CrossSectionalFactorPrior,
                                       st::CrossSectionalCarryState, stepped::Bool)
    st = cross_sectional_carry_forecast(pe, st, stepped)
    st = cross_sectional_carry_history(pe, st, stepped)
    return cross_sectional_carry_standardised(pe, st, st.csr, stepped)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the returns data that the Return Forecast of the carry fold of a Cross-Sectional Factor Prior reads at the call with no data.

The batch fit gives the forecast the returns data that the estimated members read: the returns with the benchmark weights on the panel, and under observed factors the returns net of them. A forecast that reads the panel at the call with no data makes the state carry every row, so the carried rows and their derived series give that returns data, through [`cross_sectional_forecast_window`](@ref). Any other forecast reads no row, and gets the carried rows.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `st`: The state of its carry fold.

# Returns

  - `rd::ReturnsResult`: The returns data of the forecast.

# Related

  - [`cross_sectional_forecast_reads_panel`](@ref)
  - [`cross_sectional_benchmark_stage`](@ref)
  - [`cross_sectional_exposure_series`](@ref)
"""
function cross_sectional_carry_forecast_returns(pe::CrossSectionalFactorPrior,
                                                st::CrossSectionalCarryState)
    if !cross_sectional_forecast_reads_panel(pe.rfe)
        return st.win
    end
    return cross_sectional_forecast_window(pe, st.win, st.der, st.members)
end

public cross_sectional_complete_scatter
