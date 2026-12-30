## ────────────────────────────────────────────────────────────────────────────
## Portfolio dashboard (multi-panel composite)
## ────────────────────────────────────────────────────────────────────────────

function PortfolioOptimisers.plot_portfolio_dashboard(res::AbstractOptimisationResult,
                                                      rd::Pr_RR; ts = 1:size(rd.X, 1),
                                                      nx = 1:size(rd.X, 2),
                                                      r::PortfolioOptimisers.BaseRM_VecBaseRM = Variance(),
                                                      compound::Bool = false,
                                                      N::Option{<:Number} = nothing,
                                                      delta::Number = 1e-6,
                                                      marginal::Bool = false,
                                                      percentage::Bool = true,
                                                      alpha::Number = 0.05,
                                                      kappa::Number = 0.3,
                                                      rw::Option{<:ObsWeights} = nothing,
                                                      sca::Option{<:AbstractScalariser} = nothing,
                                                      strict::Bool = false, kwargs...)
    _, w, rd, fees, nx = result_investable_view(res, rd, nothing, nx)
    if isa(rd, ReturnsResult)
        nx = isnothing(rd.nx) ? nx : rd.nx
        ts = isnothing(rd.ts) ? ts : rd.ts
    end
    # One filter for the whole figure, and `nx` is on the axis of the view, so one message
    # names the Held Gaps by the names of the caller. The risk panel takes a filtered prior,
    # so it names no gap again.
    rd = filter_held_gaps(w, rd, strict; nx = string.(nx))
    X = rd.X
    p1 = PortfolioOptimisers.plot_composition(w, nx; N = N)
    p2 = PortfolioOptimisers.plot_portfolio_cumulative_returns(w, X, fees; ts = ts,
                                                               compound = compound)
    # `rd` is handed whole where it is a prior, so a measure with an unstated slot,
    # the default `Variance()` among them, resolves it there; a returns result carries no
    # moment to resolve against, so the panel reads its filtered matrix.
    p3 = PortfolioOptimisers.plot_risk_contribution(r, w, isa(rd, ReturnsResult) ? X : rd,
                                                    fees; nx = nx, N = N, delta = delta,
                                                    marginal = marginal,
                                                    percentage = percentage, sca = sca)
    p4 = PortfolioOptimisers.plot_drawdowns(w, X, fees; ts = ts, compound = compound,
                                            alpha = alpha, kappa = kappa, rw = rw)
    return plot(p1, p2, p3, p4; layout = (2, 2), size = (1200, 800), kwargs...)
end
## ────────────────────────────────────────────────────────────────────────────
## Efficient frontier
## ────────────────────────────────────────────────────────────────────────────

function PortfolioOptimisers.plot_efficient_frontier(res_vec::AbstractVector{<:AbstractOptimisationResult},
                                                     pr::Pr_RR;
                                                     x::PortfolioOptimisers.BaseRM_VecBaseRM = Variance(),
                                                     y::PortfolioOptimisers.BaseRM_VecBaseRM = ExpectedReturn(),
                                                     c::PortfolioOptimisers.BaseRM_VecBaseRM = ExpectedReturnRiskRatio(;
                                                                                                                       r = x,
                                                                                                                       ret = ArithmeticReturn(),
                                                                                                                       rf = 0),
                                                     slv::Option{<:Slv_VecSlv} = nothing,
                                                     fees::Option{<:Fees} = nothing,
                                                     min_risk::Bool = true,
                                                     max_score::Bool = true,
                                                     factory::Bool = true,
                                                     strict::Bool = false, kwargs...)
    # One reduction for every axis, so one message names a held asset.
    _, pr, w, fees = investable_reduction(pr, getproperty.(res_vec, :w), fees, strict)
    if factory
        x = PortfolioOptimisers.factory(x, pr, slv)
        y = PortfolioOptimisers.factory(y, pr, slv)
        c = PortfolioOptimisers.factory(c, pr, slv)
    end
    xr = expected_risk(x, w, pr, fees)
    yr = expected_risk(y, w, pr, fees)
    cr = expected_risk(c, w, pr, fees)
    return efficient_frontier_plot(xr, yr, cr, measure_label(x), measure_label(y),
                                   measure_label(c); min_risk = min_risk,
                                   max_score = max_score, kwargs...)
end
# Mark the best portfolio by `score` with a star, among the portfolios that the figure draws and
# that have a finite score: `argmin` and `argmax` return the position of a `NaN`, and an infinite
# number has no point on an axis and no place on the scale of the colours. With no such portfolio
# the figure takes no star.
function frontier_star!(plt, best::F, score::VecNum, x::VecNum, y::VecNum;
                        kwargs...) where {F}
    fin = findall(i -> isfinite(score[i]) && isfinite(x[i]) && isfinite(y[i]),
                  eachindex(score, x, y))
    if isempty(fin)
        return plt
    end
    i = fin[best(view(score, fin))]
    return scatter!(plt, [x[i]], [y[i]]; markershape = :star5, markersize = 12,
                    legend = true, kwargs...)
end
function efficient_frontier_plot(xr::VecNum, yr::VecNum, cr::VecNum, xname::AbstractString,
                                 yname::AbstractString, cname::AbstractString;
                                 min_risk::Bool = true, max_score::Bool = true, kwargs...)
    order = sortperm(xr)
    xr_s = xr[order]
    yr_s = yr[order]
    cr_s = cr[order]
    plt = plot(xr_s, yr_s; zcolor = cr_s, line_z = cr_s, title = "Efficient Frontier",
               xlabel = xname, ylabel = yname, colorbar_title = cname, label = nothing,
               linewidth = 2, markershape = :circle, markersize = 4, kwargs...)
    if min_risk
        frontier_star!(plt, argmin, xr_s, xr_s, yr_s; label = "Min Risk", color = :blue)
    end
    if max_score
        frontier_star!(plt, argmax, cr_s, xr_s, yr_s; label = "Max $(cname)", color = :red)
    end
    return plt
end
function PortfolioOptimisers.plot_efficient_frontier(res_vec::AbstractVector{<:AbstractOptimisationResult},
                                                     ::ReturnsResult;
                                                     x::PortfolioOptimisers.BaseRM_VecBaseRM = Variance(),
                                                     y::PortfolioOptimisers.BaseRM_VecBaseRM = ExpectedReturn(),
                                                     c::PortfolioOptimisers.BaseRM_VecBaseRM = ExpectedReturnRiskRatio(;
                                                                                                                       r = x,
                                                                                                                       ret = ArithmeticReturn(),
                                                                                                                       rf = 0),
                                                     slv::Option{<:Slv_VecSlv} = nothing,
                                                     fees::Option{<:Fees} = nothing,
                                                     min_risk::Bool = true,
                                                     max_score::Bool = true,
                                                     factory::Bool = true,
                                                     strict::Bool = false, kwargs...)
    # Each result carries its own prior, on its own investable universe, so each point is
    # scored against the three the result carries, as `plot_measures` scores a vector of
    # results. The returns result is the tag that asks for the results' own priors. One
    # reduction for each result, so one message names a Held Gap for every axis.
    views = map(res_vec) do res
        imsk, wi, pri, fi = result_investable_view(res, nothing, fees)
        # A result with no prior of its own leaves the refusal to the measure.
        return if isnothing(pri)
            (imsk, pri, wi, fi)
        else
            investable_reduction(pri, wi, fi, strict;
                                 nx = result_axis_names(imsk, pri, nothing))
        end
    end
    pr = getindex.(views, 2)
    w = getindex.(views, 3)
    fs = getindex.(views, 4)
    n = length(res_vec)
    function per_result(m)
        return factory ? PortfolioOptimisers.factory.(Ref(m), pr, Ref(slv)) : fill(m, n)
    end
    xr = expected_risk.(per_result(x), w, pr, fs)
    yr = expected_risk.(per_result(y), w, pr, fs)
    cr = expected_risk.(per_result(c), w, pr, fs)
    return efficient_frontier_plot(xr, yr, cr, measure_label(x), measure_label(y),
                                   measure_label(c); min_risk = min_risk,
                                   max_score = max_score, kwargs...)
end
function PortfolioOptimisers.plot_efficient_frontier(w::VecVecNum, pr::Pr_RR;
                                                     x::PortfolioOptimisers.BaseRM_VecBaseRM = Variance(),
                                                     y::PortfolioOptimisers.BaseRM_VecBaseRM = ExpectedReturn(),
                                                     c::PortfolioOptimisers.BaseRM_VecBaseRM = ExpectedReturnRiskRatio(;
                                                                                                                       r = x,
                                                                                                                       ret = ArithmeticReturn(),
                                                                                                                       rf = 0),
                                                     slv::Option{<:Slv_VecSlv} = nothing,
                                                     fees::Option{<:Fees} = nothing,
                                                     min_risk::Bool = true,
                                                     max_score::Bool = true,
                                                     factory::Bool = true,
                                                     strict::Bool = false,
                                                     nx::Option{<:Union{VecStr, VecInt}} = nothing,
                                                     kwargs...)
    # One reduction for every axis, so one message names a held asset or a Held Gap.
    _, pr, w, fees = investable_reduction(pr, w, fees, strict; nx = nx)
    if factory
        x = PortfolioOptimisers.factory(x, pr, slv)
        y = PortfolioOptimisers.factory(y, pr, slv)
        c = PortfolioOptimisers.factory(c, pr, slv)
    end
    xr = expected_risk(x, w, pr, fees)
    yr = expected_risk(y, w, pr, fees)
    cr = expected_risk(c, w, pr, fees)
    return efficient_frontier_plot(xr, yr, cr, measure_label(x), measure_label(y),
                                   measure_label(c); min_risk = min_risk,
                                   max_score = max_score, kwargs...)
end
function PortfolioOptimisers.plot_efficient_frontier(res::AbstractOptimisationResult,
                                                     pr::Pr_RR;
                                                     fees::Option{<:Fees} = nothing,
                                                     kwargs...)
    imsk, w, pr, fees = result_investable_view(res, pr, fees)
    return PortfolioOptimisers.plot_efficient_frontier(isa(w, VecVecNum) ? w : [w], pr;
                                                       fees = fees,
                                                       nx = result_axis_names(imsk, pr,
                                                                              nothing),
                                                       kwargs...)
end
function PortfolioOptimisers.plot_efficient_frontier(res::AbstractOptimisationResult,
                                                     ::ReturnsResult;
                                                     fees::Option{<:Fees} = nothing,
                                                     kwargs...)
    # The returns result is the tag that asks for the result's own prior.
    imsk, w, pr, fees = result_investable_view(res, nothing, fees)
    return PortfolioOptimisers.plot_efficient_frontier(isa(w, VecVecNum) ? w : [w], pr;
                                                       fees = fees,
                                                       nx = result_axis_names(imsk, pr,
                                                                              nothing),
                                                       kwargs...)
end
