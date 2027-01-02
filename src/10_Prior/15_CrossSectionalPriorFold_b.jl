"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads a Cross-Sectional Factor Prior out of its carry fold, with no data.

The call with no data builds the Prior Result with [`cross_sectional_assemble`](@ref), the code of the batch fit, from the histories that the state carries and the factor prior that it folded. The idiosyncratic correlation reads the estimator that the state folded. A `ce` that does not fold refits there from the carried rows. A [`BlockDiagonalCovariance`](@ref) reads its Known Groups off the carried panel rows.

The Return Forecast refits there too, unless the state carries its rows, as [`folds_forecast_rows`](@ref) answers. Then the call reads its Result off those rows with [`return_forecast_result`](@ref). The standardised idiosyncratic returns are the rows that the state carries, so the call does not standardise the history again.

# Algorithm

 1. Take a state with no first fit. Its kept rows can lie wholly inside the Descriptor warm-up, see [`cross_sectional_warmup_message`](@ref). Or its rows after the warm-up can be too few for the lag, see [`cross_sectional_lag_rows_message`](@ref). Warn and return the `NaN` estimate over the rows of the buffer with [`cross_sectional_no_asset_prior`](@ref), as the batch fit over the same rows does. Refuse a state that holds no kept row.
 2. Append the observed factors of the fitted observations to the fitted factors with [`cross_sectional_carry_append`](@ref).
 3. Read the factor prior with [`cross_sectional_factor_prior`](@ref) over the factor returns of the factors that are not empty and the observed returns, with the [`FactorFillLabels`](@ref) of the factors. Process and expand its moments with [`cross_sectional_factor_moments`](@ref). An Observed Factor is never empty.
 4. Count the residuals of each asset with [`variance_count`](@ref) on the folded `ve`, over the residuals that it read under the rule `variance_leverage_one_mask` of `pe`.
 5. Take the returns data of the Return Forecast with [`cross_sectional_carry_forecast_returns`](@ref).
 6. Build the result with [`cross_sectional_assemble`](@ref), with the Return Forecast history and the standardised idiosyncratic returns that the state carries. The block records the position of each fitted row among the kept observations, and no timestamp. The state keeps the timestamps only for a Return Forecast that reads them.
 7. Record the Shared Series cut of the buffer with [`shared_series_record`](@ref), which writes the marks of the dropped observations and maps each position to its observation among the folded observations.

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `st`: The state of its carry fold.
  - $(arg_dict[:strict]) It is forwarded to the factor prior.
  - $(arg_dict[:cache_reg]) It is forwarded to [`cross_sectional_assemble`](@ref).
  - `kwargs...`: Additional keyword arguments passed to the matrix processing and the lift.

# Validation

  - `st` holds a fit, or holds at least one kept observation. An `ArgumentError` is thrown otherwise.
  - The rules of [`cross_sectional_assemble`](@ref).

# Returns

  - `pr::LowOrderPrior`: The prior that the folded observations state. It is the `NaN` estimate when they lie inside the Descriptor warm-up or are too few for the lag.

# Related

  - [`CrossSectionalCarryState`](@ref)
  - [`cross_sectional_carry_fold`](@ref)
  - [`cross_sectional_assemble`](@ref)
"""
function prior(pe::CrossSectionalFactorPrior, st::CrossSectionalCarryState;
               strict::Bool = false, cache_reg::Bool = false, kwargs...)
    Tf = isnothing(st.Ms) ? 0 : size(st.Ms, 3)
    # Kept rows that lie wholly inside the warm-up, or rows after it that are too few for the
    # lag, give the `NaN` estimate, as the batch fit over the same rows gives it (#2601,
    # #2602). The fold keeps no exposure history of the warm-up, so its cause names no factor.
    msg = if !iszero(Tf)
        cross_sectional_lag_rows_message(Tf, pe.lag)
    elseif !iszero(buffer_fit_count(st.buf))
        cross_sectional_warmup_message("")
    end
    if isnothing(st.csr) && !isnothing(msg)
        pr = cross_sectional_no_asset_prior(msg, @log_id(),
                                            sample_buffer(shared_series_buffer(st.buf)))
        return shared_series_record(pr, st.buf)
    end
    @argcheck(!isnothing(st.csr),
              ArgumentError("the carry fold of this Cross-Sectional Factor Prior holds $Tf observation(s) after the Descriptor warm-up, and a fit needs at least lag + 2 = $(pe.lag + 2) of them. Fold more observations before the call with no data."))
    csr = st.csr
    r, ca = cross_sectional_carry_append(pe, st)
    lv = vcat(st.lv, trues(size(ca.f, 2) - length(st.lv)))
    fr = cross_sectional_expand(ca.fcb, r, pe.lag, ca.f)
    bwr = view(st.bw, r, :)
    s = cross_sectional_prior_sample(pe, ca, (; csr = csr, fr = fr, bwr = bwr), lv)
    f = live_factor_returns(s)
    # Every row of the sample moves with the latest zero-sum condition, so a prior with a
    # constrained family folds its factor prior here, over the whole sample. The factor prior
    # of the state holds the constants of the earlier answers.
    fpe = isnothing(s.cs) ? st.pe : cross_sectional_refold_factors(st.pe, f, st.seed)
    pr = cross_sectional_factor_prior(fpe, f; strict = strict, fill_labels = s.labels)
    f_pr = cross_sectional_factor_moments(pr, pe.f_mp, s; kwargs...)
    # The histories hold every observation after the warm-up, the last `Tf` of the
    # observations with no Shared Series gap that the fold read, so the fitted rows sit at
    # these positions of the folded returns that a fit keeps. The buffer keeps every folded
    # observation with its mark, so the record of the cut maps each position to its
    # observation, as it does after a batch fit.
    amr = view(st.amsk, r, :)
    idx = (buffer_fit_count(st.buf) - Tf) .+ r
    Ev = leverage_one_variance_residuals(pe.variance_leverage_one_mask, st.ve, csr.h1,
                                         csr.eps, 0)
    # A state with no rows and no estimator for the correlation holds no finite standardised
    # return, so the published variances give the same rows.
    fit = (; csr = csr, fr = fr, W = st.W, vs = st.vs, vp = st.vs,
           cnt = variance_count(st.ve, Ev, amr), amr = amr, bwr = bwr,
           Xo = view(st.X, r, :), r = r, hist = st.hist, S = st.S, Sc = st.Sc, ce = st.ce,
           idx = idx, groups = cross_sectional_known_groups(pe.ce, st.win.pnl, idx),
           ts = nothing, forecast = if folds_forecast_rows(pe.rfe)
               return_forecast_result(pe.rfe, st.fh, st.fst)
           else
               nothing
           end)
    pr = cross_sectional_assemble(pe, f_pr, ca, fit,
                                  cross_sectional_carry_forecast_returns(pe, st);
                                  cache_reg = cache_reg, kwargs...)
    return shared_series_record(pr, st.buf)
end
function fold_prior_step(pe::CrossSectionalFactorPrior, ::AbstractPartialFitState,
                         rd::ReturnsResult, gaps::Option{<:AbstractVector{Bool}})
    return pin_buffer_choice(refit_prior_fold(pe, rd, gaps))
end
# The methods of `pending_choice`, `pin_prior_choice` and `adopt_pinned_choice`, which
# `src/10_Prior/12_PriorPartialFit_b.jl` documents. They live here, beside the choice they pin.
# The state of the carry fold keeps the choice itself, so no other step pins it.
function pending_choice(pe::CrossSectionalFactorPrior)
    return isa(pe.choice, PinnedChoice) &&
           isa(pe.cache, Option{<:SampleBufferState}) &&
           !isnothing(pe.families) &&
           any(p -> isnothing(last(p)), pe.families)
end
function pin_prior_choice(pe::CrossSectionalFactorPrior, X::MatNum, ::Any, ::Any = nothing,
                          pnl::Option{<:AssetPanel} = nothing; kwargs...)
    if !pending_choice(pe)
        return pe
    end
    families = cross_sectional_pinned_families(pe, X, pnl; kwargs...)
    return isnothing(families) ? pe : rebuild_struct(pe, (; families = families))
end
function adopt_pinned_choice(pe::CrossSectionalFactorPrior,
                             pinned::CrossSectionalFactorPrior)
    return if pinned.families == pe.families
        pe
    else
        rebuild_struct(pe, (; families = pinned.families))
    end
end
