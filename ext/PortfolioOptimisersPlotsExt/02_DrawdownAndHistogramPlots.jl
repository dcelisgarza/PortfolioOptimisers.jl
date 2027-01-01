## plot_drawdowns
# The series arity holds the keywords of the figure and their defaults, so the arities that
# take weights forward them.
function PortfolioOptimisers.plot_drawdowns(w::ArrNum, rd::ReturnsResult,
                                            fees::Option{<:Fees} = nothing;
                                            strict::Bool = false, kwargs...)
    ts = isnothing(rd.ts) ? (1:size(rd.X, 1)) : rd.ts
    ret = calc_net_returns(w, filter_held_gaps(w, rd.X, strict; nx = rd.nx), fees)
    return PortfolioOptimisers.plot_drawdowns(ret; ts = ts, kwargs...)
end
function PortfolioOptimisers.plot_drawdowns(res::AbstractOptimisationResult,
                                            rd::ReturnsResult; compound::Bool = false,
                                            alpha::Number = 0.05, kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing, kwargs...)
    _, w, rd, fees = result_investable_view(res, rd)
    return PortfolioOptimisers.plot_drawdowns(w, rd, fees; compound = compound,
                                              alpha = alpha, kappa = kappa, rw = rw,
                                              kwargs...)
end
function PortfolioOptimisers.plot_drawdowns(pred::PredictionResult; compound::Bool = false,
                                            alpha::Number = 0.05, kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing, kwargs...)
    rd = pred.rd
    ret = isa(rd.X, VecVecNum) ? first(rd.X) : rd.X
    ts = isnothing(rd.ts) ? (1:length(ret)) : rd.ts
    return PortfolioOptimisers.plot_drawdowns(ret; ts = ts, compound = compound,
                                              alpha = alpha, kappa = kappa, rw = rw,
                                              kwargs...)
end
## plot_histogram
function PortfolioOptimisers.plot_histogram(w::ArrNum, rd::ReturnsResult,
                                            fees::Option{<:Fees} = nothing;
                                            strict::Bool = false, kwargs...)
    ret = calc_net_returns(w, filter_held_gaps(w, rd.X, strict; nx = rd.nx), fees)
    return PortfolioOptimisers.plot_histogram(ret; kwargs...)
end
function PortfolioOptimisers.plot_histogram(res::AbstractOptimisationResult,
                                            rd::ReturnsResult; alpha::Number = 0.05,
                                            kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing,
                                            points::Integer = 0, reference::Bool = true,
                                            kwargs...)
    _, w, rd, fees = result_investable_view(res, rd)
    return PortfolioOptimisers.plot_histogram(w, rd, fees; alpha = alpha, kappa = kappa,
                                              rw = rw, points = points,
                                              reference = reference, kwargs...)
end
function PortfolioOptimisers.plot_histogram(pred::PredictionResult; alpha::Number = 0.05,
                                            kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing,
                                            points::Integer = 0, reference::Bool = true,
                                            kwargs...)
    rd = pred.rd
    ret = isa(rd.X, VecVecNum) ? first(rd.X) : rd.X
    return PortfolioOptimisers.plot_histogram(ret; alpha = alpha, kappa = kappa, rw = rw,
                                              points = points, reference = reference,
                                              kwargs...)
end
## ────────────────────────────────────────────────────────────────────────────
## Drawdowns
## ────────────────────────────────────────────────────────────────────────────

function PortfolioOptimisers.plot_drawdowns(w::ArrNum, X::MatNum,
                                            fees::Option{<:Fees} = nothing;
                                            ts::AbstractVector = 1:size(X, 1),
                                            strict::Bool = false, kwargs...)
    ret = calc_net_returns(w, filter_held_gaps(w, X, strict), fees)
    return PortfolioOptimisers.plot_drawdowns(ret; ts = ts, kwargs...)
end
# A series of the observed returns on the full time axis of the figure: the entry of a return
# that the figure leaves out is `NaN`, so the line breaks there.
function gapped_series(v::VecNum, obs::AbstractVector{Bool})
    if all(obs)
        return v
    end
    out = fill(eltype(v)(NaN), length(obs))
    out[obs] = v
    return out
end
# The cumulative returns that a figure draws. A return that is not finite is absent, so the
# curve breaks there, and it continues at the next finite return from the value before the
# break, as the curves of `plot_drawdowns` do. A matrix is one series for each column.
function observed_cumulative_returns(ret::VecNum, compound::Bool)
    obs = isfinite.(ret)
    return gapped_series(cumulative_returns(ret[obs], compound), obs)
end
function observed_cumulative_returns(ret::VecVecNum, compound::Bool)
    return [observed_cumulative_returns(x, compound) for x in ret]
end
function observed_cumulative_returns(ret::MatNum, compound::Bool)
    if all(isfinite, ret)
        return cumulative_returns(ret, compound)
    end
    return stack(x -> observed_cumulative_returns(x, compound), eachcol(ret))
end
# The confidence level `1 - alpha` in percent, as the label of a tail measure states it. The
# tail keeps six significant digits, so a label of 100 % names a tail below the round-off of 100 alone, such as `alpha = 0`. The
# difference from 100 has the decimals of the tail, and the rounding removes the last digits
# of the subtraction.
function confidence_percent(alpha::Number)
    tail = round(100 * float(alpha); sigdigits = 6)
    if iszero(tail)
        return 100 - tail
    end
    return round(100 - tail; digits = 5 - floor(Int, log10(tail)))
end
function PortfolioOptimisers.plot_drawdowns(ret::VecNum; ts::AbstractVector,
                                            compound::Bool = false, alpha::Number = 0.05,
                                            kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing, kwargs...)
    if !(zero(alpha) <= alpha <= one(alpha))
        throw(DomainError(alpha, "alpha must satisfy 0 <= alpha <= 1"))
    end
    if !(zero(kappa) < kappa < one(kappa))
        throw(DomainError(kappa, "kappa must satisfy 0 < kappa < 1"))
    end
    # A return that is not finite, such as the return of a fold that failed to solve, is absent
    # for the figure, and it takes its observation weight with it (ADR 0229). Each line reads
    # the finite returns, as the lines of `plot_histogram` do.
    kind = compound ? "Compounded" : "Uncompounded"
    dd_axes = (; ylabel = "$kind\nDrawdown %", xlabel = "Date", yguidefontsize = 10)
    ret_axes = (; ylabel = "$kind\nCumulative Returns", legend = false, yguidefontsize = 10)
    layout = (; layout = (2, 1), size = (750, ceil(Integer, 750 / 1.618)))
    obs = isfinite.(ret)
    ret, rw = PortfolioOptimisers.observed_sample(ret, rw, obs)
    if !PortfolioOptimisers.has_positive_weight(rw, length(ret))
        return plot(plot(; ret_axes...), plot(; legend = false, dd_axes...); layout...,
                    kwargs...)
    end
    cret = cumulative_returns(ret, compound)
    dd = drawdowns(cret, compound; cumulative = true) .* 100

    losses = if !compound
        [AverageDrawdown(; w = rw)(ret), UlcerIndex(; w = rw)(ret),
         DrawdownatRisk(; w = rw, alpha = alpha)(ret),
         ConditionalDrawdownatRisk(; w = rw, alpha = alpha)(ret), MaximumDrawdown()(ret),
         EntropicDrawdownatRisk(; w = rw, alpha = alpha)(ret),
         RelativisticDrawdownatRisk(; w = rw, alpha = alpha, kappa = kappa)(ret)]
    else
        [RelativeAverageDrawdown(; w = rw)(ret), RelativeUlcerIndex(; w = rw)(ret),
         RelativeDrawdownatRisk(; w = rw, alpha = alpha)(ret),
         RelativeConditionalDrawdownatRisk(; w = rw, alpha = alpha)(ret),
         RelativeMaximumDrawdown()(ret),
         RelativeEntropicDrawdownatRisk(; w = rw, alpha = alpha)(ret),
         RelativeRelativisticDrawdownatRisk(; w = rw, alpha = alpha, kappa = kappa)(ret)]
    end
    risks = 100 * PortfolioOptimisers.zero_safe_neg.(losses)

    conf = confidence_percent(alpha)
    labels = ["Average Drawdown: $(round(risks[1]; digits=2))%",
              "Ulcer Index: $(round(risks[2]; digits=2))%",
              "$(conf)% DaR: $(round(risks[3]; digits=2))%",
              "$(conf)% CDaR: $(round(risks[4]; digits=2))%",
              "Maximum Drawdown: $(round(risks[5]; digits=2))%",
              "$(conf)% EDaR: $(round(risks[6]; digits=2))%",
              "$(conf)% RLDaR ($(round(kappa; sigdigits = 6))): $(round(risks[7]; digits=2))%"]

    theme_cols = palette(:Dark2_5, length(labels) + 1)
    f_dd = plot(ts, gapped_series(dd, obs); label = "$kind Drawdown", linewidth = 2,
                color = theme_cols[1], ylim = extrema(dd) .* [1.2, 1.01], dd_axes...)
    for (i, (risk, lbl)) in enumerate(zip(risks, labels))
        hline!(f_dd, [risk]; label = lbl, color = theme_cols[mod1(i + 1, end)],
               linewidth = 2, legend = :bottomleft)
    end
    f_ret = plot(ts, gapped_series(cret, obs); linewidth = 2, color = theme_cols[1],
                 ret_axes...)
    return plot(f_ret, f_dd; layout..., kwargs...)
end
## ────────────────────────────────────────────────────────────────────────────
## Return distribution histogram
## ────────────────────────────────────────────────────────────────────────────

function PortfolioOptimisers.plot_histogram(w::ArrNum, X::MatNum,
                                            fees::Option{<:Fees} = nothing;
                                            strict::Bool = false, kwargs...)
    ret = calc_net_returns(w, filter_held_gaps(w, X, strict), fees)
    return PortfolioOptimisers.plot_histogram(ret; kwargs...)
end
# The mean and the standard deviation of the lines, and the Normal law that maximises the
# likelihood of the returns. With observation weights all three read them. The standard
# deviation takes the bias correction of the type of the weights, and a plain `Weights`, which
# `eweights` also gives, has none, so `StatsBase` raises, as on every path (ADR 0087).
function histogram_moments(ret::VecNum, ::Nothing)
    return mean(ret), std(ret), StatsAPI.fit(Normal, ret)
end
function histogram_moments(ret::VecNum, w::StatsBase.AbstractWeights)
    mu = mean(ret, w)
    return mu, std(SimpleVariance(; w = w), ret),
           Normal(mu, std(ret, w; corrected = false, mean = mu))
end
function PortfolioOptimisers.plot_histogram(ret::VecNum; alpha::Number = 0.05,
                                            alpha_i::Number = 1e-4, a_sim::Integer = 100,
                                            kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing,
                                            points::Integer = 0, reference::Bool = true,
                                            kwargs...)
    if !(zero(alpha) <= alpha <= one(alpha))
        throw(DomainError(alpha, "alpha must satisfy 0 <= alpha <= 1"))
    end
    if !(zero(kappa) < kappa < one(kappa))
        throw(DomainError(kappa, "kappa must satisfy 0 < kappa < 1"))
    end
    if !(points >= 0)
        throw(DomainError(points, "points must be >= 0"))
    end
    # The constructor checks the inner level of the tail Gini against `alpha`, and its grid.
    tg = OrderedWeightsArrayTailGini(; alpha_i = alpha_i, alpha = alpha, a_sim = a_sim)
    # A return that is not finite, such as the return of a fold that failed to solve, is
    # absent for the figure: the bins, the moments and every line read the finite returns.
    # The weight of an absent return goes with it (ADR 0229). A series with no finite return of
    # positive weight, such as a path whose every fold failed, draws the axes alone, as every
    # other figure of the path does.
    ret, rw = PortfolioOptimisers.observed_sample(ret, rw)
    if !PortfolioOptimisers.has_positive_weight(rw, length(ret))
        return plot(; ylabel = "Probability Density", xlabel = "Returns", legend = false,
                    kwargs...)
    end
    T = length(ret)
    if T < 2
        throw(DomainError(T,
                          "the series has $T finite return. The Gini mean difference line of the histogram averages over the pairs of distinct returns, so the figure needs 2 finite returns or more."))
    end
    npts = points == 0 ? ceil(Int, 4 * sqrt(T)) : points
    mu_r, sigma_r, D = histogram_moments(ret, rw)
    mir, mar = extrema(ret)
    x_range = range(mir, mar; length = npts)
    mad = LowOrderMoment(; w = rw, moment = MeanAbsoluteDeviation())(ret)
    gmd = OrderedWeightsArray(; w = rw)(ret)

    losses = [ValueatRisk(; w = rw, alpha = alpha)(ret),
              ConditionalValueatRisk(; w = rw, alpha = alpha)(ret),
              OrderedWeightsArray(; owa = tg, w = rw)(ret),
              EntropicValueatRisk(; w = rw, alpha = alpha)(ret),
              RelativisticValueatRisk(; w = rw, alpha = alpha, kappa = kappa)(ret)]
    tail_rets = PortfolioOptimisers.zero_safe_neg.(losses)
    base_risks = [mu_r, mu_r - sigma_r, mu_r - mad, mu_r - gmd, tail_rets[1], tail_rets[2],
                  tail_rets[3]]

    conf = confidence_percent(alpha)
    base_labels = ["Mean: $(round(100*base_risks[1]; digits=2))%",
                   "Mean - Std ($(round(100*sigma_r; digits=2))%): $(round(100*base_risks[2]; digits=2))%",
                   "Mean - MAD ($(round(100*mad; digits=2))%): $(round(100*base_risks[3]; digits=2))%",
                   "Mean - GMD ($(round(100*gmd; digits=2))%): $(round(100*base_risks[4]; digits=2))%",
                   "$(conf)% VaR: $(round(100*base_risks[5]; digits=2))%",
                   "$(conf)% CVaR: $(round(100*base_risks[6]; digits=2))%",
                   "$(conf)% Tail Gini: $(round(100*base_risks[7]; digits=2))%"]

    risks = copy(base_risks)
    risk_labels = copy(base_labels)
    push!(risks, tail_rets[4], tail_rets[5])
    push!(risk_labels, "$(conf)% EVaR: $(round(100*risks[8]; digits=2))%",
          "$(conf)% RLVaR ($(round(kappa; sigdigits = 6))): $(round(100*risks[9]; digits=2))%")
    push!(risks, mir)
    push!(risk_labels, "Worst: $(round(100*mir; digits=2))%")

    colours = palette(:Paired_10, length(risk_labels) + 2)
    plt = histogram(ret; weights = rw, normalize = :pdf, label = "", color = colours[1],
                    alpha = 0.5, ylabel = "Probability Density", xlabel = "Returns",
                    kwargs...)
    for (i, (risk, lbl)) in enumerate(zip(risks, risk_labels))
        vline!([risk]; label = lbl, color = colours[i + 1], linewidth = 2)
    end
    if reference
        plot!(x_range, pdf.(D, x_range);
              label = "Normal: μ=$(round(100*mean(D); digits=2))%, σ=$(round(100*std(D); digits=2))%",
              color = colours[end], linewidth = 2)
    end
    return plt
end
## ────────────────────────────────────────────────────────────────────────────
## MultiPeriodPredictionResult: drawdowns, histogram, rolling measure
## ────────────────────────────────────────────────────────────────────────────

function PortfolioOptimisers.plot_drawdowns(pred::MultiPeriodPredictionResult;
                                            compound::Bool = false, alpha::Number = 0.05,
                                            kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing, kwargs...)
    mrd = pred.mrd
    ret = isa(mrd.X, VecVecNum) ? first(mrd.X) : mrd.X
    ts = isnothing(mrd.ts) ? (1:length(ret)) : mrd.ts
    return PortfolioOptimisers.plot_drawdowns(ret; ts = ts, compound = compound,
                                              alpha = alpha, kappa = kappa, rw = rw,
                                              kwargs...)
end
function PortfolioOptimisers.plot_histogram(pred::MultiPeriodPredictionResult;
                                            alpha::Number = 0.05, kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing,
                                            points::Integer = 0, reference::Bool = true,
                                            kwargs...)
    mrd = pred.mrd
    ret = isa(mrd.X, VecVecNum) ? first(mrd.X) : mrd.X
    return PortfolioOptimisers.plot_histogram(ret; alpha = alpha, kappa = kappa, rw = rw,
                                              points = points, reference = reference,
                                              kwargs...)
end
## ────────────────────────────────────────────────────────────────────────────
## PopulationPredictionResult: drawdowns, histogram, rolling measure
## ────────────────────────────────────────────────────────────────────────────

# The mean of the return series of the members at each observation, over the members that have a
# finite return there. A failed fold of one member has `NaN` returns, and it takes no observation
# from the others. An observation with no finite return at any member stays `NaN`. A mean over
# every member keeps the sum of `mean`, so a population with no absent return has the same bits.
function population_mean_returns(ppred::PopulationPredictionResult)
    rets = map(ppred.pred) do m
        mrd = isa(m, PredictionResult) ? m.rd : m.mrd
        return isa(mrd.X, VecVecNum) ? first(mrd.X) : mrd.X
    end
    R = hcat(rets...)
    ret = vec(mean(R; dims = 2))
    for t in findall(!isfinite, ret)
        row = filter(isfinite, view(R, t, :))
        ret[t] = isempty(row) ? oftype(ret[t], NaN) : mean(row)
    end
    return ret
end
function PortfolioOptimisers.plot_drawdowns(ppred::PopulationPredictionResult;
                                            compound::Bool = false, alpha::Number = 0.05,
                                            kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing, kwargs...)
    avg_ret = population_mean_returns(ppred)
    member = first(ppred.pred)
    first_mrd = isa(member, PredictionResult) ? member.rd : member.mrd
    ts = isnothing(first_mrd.ts) ? (1:length(avg_ret)) : first_mrd.ts
    return PortfolioOptimisers.plot_drawdowns(avg_ret; ts = ts, compound = compound,
                                              alpha = alpha, kappa = kappa, rw = rw,
                                              kwargs...)
end
function PortfolioOptimisers.plot_histogram(ppred::PopulationPredictionResult;
                                            alpha::Number = 0.05, kappa::Number = 0.3,
                                            rw::Option{<:ObsWeights} = nothing,
                                            points::Integer = 0, reference::Bool = true,
                                            kwargs...)
    avg_ret = population_mean_returns(ppred)
    return PortfolioOptimisers.plot_histogram(avg_ret; alpha = alpha, kappa = kappa,
                                              rw = rw, points = points,
                                              reference = reference, kwargs...)
end
## ────────────────────────────────────────────────────────────────────────────
## Rolling maximum drawdown
## ────────────────────────────────────────────────────────────────────────────

function PortfolioOptimisers.plot_rolling_drawdowns(w::ArrNum, X::MatNum,
                                                    fees::Option{<:Fees} = nothing;
                                                    ts::AbstractVector = 1:size(X, 1),
                                                    window::Integer = 0,
                                                    compound::Bool = false,
                                                    strict::Bool = false, kwargs...)
    ret = calc_net_returns(w, filter_held_gaps(w, X, strict), fees)
    return PortfolioOptimisers.plot_rolling_drawdowns(ret; ts = ts, window = window,
                                                      compound = compound, kwargs...)
end
function PortfolioOptimisers.plot_rolling_drawdowns(ret::VecNum; ts::AbstractVector,
                                                    window::Integer = 0,
                                                    compound::Bool = false, kwargs...)
    if !(window >= 0)
        throw(DomainError(window, "window must be >= 0"))
    end
    T = length(ret)
    width = window == 0 ? ceil(Int, sqrt(T)) : window
    if width > T
        throw(DomainError(window,
                          "window must be no longer than the return series, which has $T observations"))
    end
    # Each window is drawn down from its own entry value, so hand `drawdowns` the window's
    # returns rather than a slice of the whole-history cumulative series -- the running peak
    # is seeded with the capital at the start of the window, not the capital at inception.
    rolling_mdd = [minimum(drawdowns(view(ret, (t - width + 1):t), compound)) * 100
                   for t in width:T]
    ts_rolling = ts[width:end]
    label_str = "$(compound ? "Compound" : "Simple") Max Drawdown (window=$width)"
    return plot(ts_rolling, rolling_mdd; title = "Rolling Maximum Drawdown",
                ylabel = "Max Drawdown %", xlabel = "Date", legend = false, linewidth = 2,
                label = label_str, kwargs...)
end
function PortfolioOptimisers.plot_rolling_drawdowns(w::ArrNum, rd::ReturnsResult,
                                                    fees::Option{<:Fees} = nothing;
                                                    window::Integer = 0,
                                                    compound::Bool = false,
                                                    strict::Bool = false, kwargs...)
    ts = isnothing(rd.ts) ? (1:size(rd.X, 1)) : rd.ts
    ret = calc_net_returns(w, filter_held_gaps(w, rd.X, strict; nx = rd.nx), fees)
    return PortfolioOptimisers.plot_rolling_drawdowns(ret; ts = ts, window = window,
                                                      compound = compound, kwargs...)
end
function PortfolioOptimisers.plot_rolling_drawdowns(res::AbstractOptimisationResult,
                                                    rd::ReturnsResult; window::Integer = 0,
                                                    compound::Bool = false, kwargs...)
    _, w, rd, fees = result_investable_view(res, rd)
    return PortfolioOptimisers.plot_rolling_drawdowns(w, rd, fees; window = window,
                                                      compound = compound, kwargs...)
end
function PortfolioOptimisers.plot_rolling_drawdowns(pred::PredictionResult;
                                                    window::Integer = 0,
                                                    compound::Bool = false, kwargs...)
    rd = pred.rd
    ret = isa(rd.X, VecVecNum) ? first(rd.X) : rd.X
    ts = isnothing(rd.ts) ? (1:length(ret)) : rd.ts
    return PortfolioOptimisers.plot_rolling_drawdowns(ret; ts = ts, window = window,
                                                      compound = compound, kwargs...)
end
function PortfolioOptimisers.plot_rolling_drawdowns(pred::MultiPeriodPredictionResult;
                                                    window::Integer = 0,
                                                    compound::Bool = false, kwargs...)
    mrd = pred.mrd
    ret = isa(mrd.X, VecVecNum) ? first(mrd.X) : mrd.X
    ts = isnothing(mrd.ts) ? (1:length(ret)) : mrd.ts
    return PortfolioOptimisers.plot_rolling_drawdowns(ret; ts = ts, window = window,
                                                      compound = compound, kwargs...)
end
