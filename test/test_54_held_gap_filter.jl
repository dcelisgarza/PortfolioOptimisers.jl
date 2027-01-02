using Clarabel, Statistics
using JuMP: JuMP
using InteractiveUtils: subtypes

#=
The Held Gap filter, the value-level doors, and the tripwire that keeps them honest.

`#856` builds the first half of `#673` (ADR 0118) and the first decision of `#674` (ADR 0120):

  - A fold views its test window and its weights at the Investable Mask, then zeroes the Held
    Gaps of the reduced window **once**, before the series is formed and before a Weight Drift
    compounds on it. A Held Gap is an (observation, asset) pair at which the weight is non-zero and
    the return is missing, which is what an asset that delists *inside* the test window makes. The
    fees are not viewed: the result carries them on the universe it solved on (#892).
  - A value-level verb against a Prior Result reduces to the Investable Mask at its entry and
    expands a per-asset answer back to the full length.
  - A series the caller holds is documented, not checked.

The oracle everywhere is the same problem with the non-investable asset removed **by hand**, which
is the oracle `test/test_50_investable_reduction.jl` uses for the optimiser side.
=#

const PO = PortfolioOptimisers

slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             check_sol = (; allow_local = true, allow_almost = true),
             settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                             "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12,
                             "tol_infeas_abs" => 1e-12, "tol_infeas_rel" => 1e-12))

rng = StableRNG(198654321)
T, N = 180, 5
X = randn(rng, T, N) ./ 100 .+ 0.0005
nx = ["a", "b", "c", "d", "e"]
rd = ReturnsResult(; nx = nx, X = X)
pr = prior(EmpiricalPrior(), rd)

# Asset 3 is the one the prior could not estimate, and `keep` is the universe that survives it.
k = 3
keep = [1, 2, 4, 5]
imsk = BitVector([1, 1, 0, 1, 1])

function nan_prior(pr, k)
    mu = collect(pr.mu)
    sigma = collect(pr.sigma)
    Xn = collect(pr.X)
    mu[k] = NaN
    sigma[k, :] .= NaN
    sigma[:, k] .= NaN
    Xn[:, k] .= NaN
    return LowOrderPrior(; X = Xn, mu = mu, sigma = sigma)
end
prn = nan_prior(pr, k)
prk = LowOrderPrior(; X = pr.X[:, keep], mu = pr.mu[keep], sigma = pr.sigma[keep, keep])

# The weights: the same portfolio, once on the full universe with a zero at the dead asset, and
# once on the hand-reduced one.
w_full = [0.3, 0.2, 0.0, 0.35, 0.15]
w_keep = w_full[keep]
# The same portfolio, but holding the asset the prior could not estimate.
w_held = [0.3, 0.2, 0.1, 0.3, 0.1]

# The prior that states the moments of asset 2 and leaves a gap in its scenarios, and the same
# prior with a zero at each gap. `w_out` holds no asset with a gap.
prg = let Xg = copy(pr.X)
    Xg[1:30, 2] .= NaN
    LowOrderPrior(; X = Xg, mu = pr.mu, sigma = pr.sigma)
end
prz = let Xz = copy(pr.X)
    Xz[1:30, 2] .= 0
    LowOrderPrior(; X = Xz, mu = pr.mu, sigma = pr.sigma)
end
w_out = [0.5, 0.0, 0.0, 0.35, 0.15]

@testset "filter_held_gaps: the window is cleaned once, and only a held pair is named" begin
    Y = [0.01 0.02 0.03
         0.04 NaN 0.06
         0.07 0.08 NaN]
    # A finite window is returned unchanged, and it is the very same object: the filter costs a
    # scan and nothing else on the path every existing fold takes.
    Z = [0.01 0.02; 0.03 0.04]
    @test PO.filter_held_gaps([0.5, 0.5], Z, false) === Z
    # A zero weight at a gap is silent, and the gap is still zeroed, because `0 * NaN` is `NaN`
    # and the product would poison the whole observation.
    Yf = @test_logs min_level=Logging.Warn PO.filter_held_gaps([1.0, 0.0, 0.0], Y, false)
    @test all(isfinite, Yf)
    @test Yf[2, 2] == 0
    @test Yf[3, 3] == 0
    @test Yf[1, :] == Y[1, :]
    # A non-zero weight at a gap is a Held Gap: one warning, naming the assets.
    Yg = @test_logs (:warn, r"non-finite return at 2 held \(observation, asset\) pair\(s\)") PO.filter_held_gaps([0.5,
                                                                                                                  0.3,
                                                                                                                  0.2],
                                                                                                                 Y,
                                                                                                                 false)
    @test all(isfinite, Yg)
    @test Yg == Yf
    # Under `strict` it refuses instead.
    @test_throws ArgumentError PO.filter_held_gaps([0.5, 0.3, 0.2], Y, true)
    # A fold filters the window viewed at the Investable Mask, so a column index of it is a
    # reduced one that names nothing to the caller: given the view's names, the message names
    # the assets, and with none it reports the columns it was handed.
    @test_logs (:warn, r"Assets \[\"b\", \"c\"\] carry") PO.filter_held_gaps([0.5, 0.3,
                                                                              0.2], Y,
                                                                             false;
                                                                             nx = ["a", "b",
                                                                                   "c"])
    @test occursin("Assets [2, 3] carry", PO.held_gap_msg([(2, 2), (3, 3)]))
    @test occursin("Assets [\"b\", \"c\"] carry",
                   PO.held_gap_msg([(2, 2), (3, 3)], ["a", "b", "c"]))
    # The pairs themselves, so the message cannot drift from what it counted.
    @test PO.held_gap_pairs([0.5, 0.3, 0.2], Y) == [(2, 2), (3, 3)]
    @test PO.held_gap_pairs([0.5, 0.0, 0.5], Y) == [(3, 3)]
    # A population holds a column when any member does.
    @test PO.held_gap_pairs([[0.5, 0.0, 0.5], [0.4, 0.6, 0.0]], Y) == [(2, 2), (3, 3)]
    # A weight path judges each pair by the weights held through its own observation.
    U = [0.5 0.3 0.2
         0.5 0.0 0.5
         0.5 0.3 0.2]
    @test PO.held_gap_pairs(U, Y) == [(3, 3)]
    # The rest that a solver leaves near zero is no holding, so its gap is no Held Gap, and the
    # Investable Mask drops no holding with it (#3309). A weight above the tolerance is one.
    d = [0.5, 2.4e-7, 0.5]
    @test PO.held_gap_pairs(d, Y) == [(3, 3)]
    @test PO.held_gap_pairs([d, d], Y) == [(3, 3)]
    @test PO.held_gap_pairs(vcat(d', d', d'), Y) == [(3, 3)]
    @test PO.held_gap_pairs([0.5, 2e-4, 0.5], Y) == [(2, 2), (3, 3)]
    @test PO.filter_held_gaps([1.0, 2.4e-7, -3e-7], Y, true) == Yf
    imsk = BitVector([true, false, false])
    @test PO.held_non_investable(imsk, d) == [3]
    @test PO.held_non_investable(imsk, [d, d]) == [3]
    @test PO.held_non_investable(imsk, vcat(d', d')) == [3]
    # Weights of a wrong size raise the error of the product, also on a gapped window.
    @test_throws DimensionMismatch PO.held_gap_pairs([0.5, 0.5], Y)
    @test_throws DimensionMismatch PO.held_gap_pairs([[0.5, 0.3, 0.2], [0.5, 0.5]], Y)
    @test_throws DimensionMismatch PO.held_gap_pairs(U[1:2, :], Y)
end

# `performance_summary` of weights or of a result reads a gap as `predict` does (#1992).
@testset "performance_summary filters the gaps of the returns once" begin
    figs = (:n_periods, :ann_return, :ann_volatility, :sharpe, :sharpe_stderr, :sortino,
            :calmar, :max_drawdown, :cvar)
    agree(a, b) = all(f -> isapprox(getproperty(a, f), getproperty(b, f); nans = true),
                      figs)
    # A late listing and an early delisting of two assets.
    Xg = copy(X)
    Xg[1:30, 2] .= NaN
    Xg[150:end, 4] .= NaN
    Xz = map(x -> isfinite(x) ? x : 0.0, Xg)
    rdg = ReturnsResult(; nx = nx, X = Xg)
    w0 = [0.5, 0.0, 0.3, 0.0, 0.2]
    wh = [0.4, 0.1, 0.3, 0.0, 0.2]
    fees = Fees(; l = 0.001)

    # A gap at a zero weight is silent, also under `strict`, and every figure is finite.
    for strict in (false, true)
        ps = @test_logs min_level=Logging.Warn performance_summary(w0, rdg, fees;
                                                                   strict = strict)
        @test agree(ps, performance_summary(w0[[1, 3, 5]], X[:, [1, 3, 5]], fees))
        @test all(f -> isfinite(getproperty(ps, f)), figs)
        ps = @test_logs min_level=Logging.Warn performance_summary(w0, Xg, fees;
                                                                   strict = strict)
        @test agree(ps, performance_summary(w0, X, fees))
    end

    # A Held Gap is one warning that names the asset, and it contributes zero.
    ps = @test_logs (:warn, r"Assets \[\"b\"\] carry") performance_summary(wh, rdg)
    @test agree(ps, performance_summary(wh, Xz))
    @test ps.n_eff == performance_summary(wh, X).n_eff
    @test_logs (:warn, r"Assets \[2\] carry") performance_summary(wh, Xg)
    @test_throws ArgumentError performance_summary(wh, rdg; strict = true)
    @test_throws ArgumentError performance_summary(wh, Xg; strict = true)

    # Many weight vectors are filtered once, so one warning names each held asset.
    W = [wh, [0.4, 0.0, 0.3, 0.1, 0.2]]
    pv = @test_logs (:warn, r"Assets \[\"b\", \"d\"\] carry") performance_summary(W, rdg)
    for j in eachindex(W)
        @test pv.ann_return[j] ≈ performance_summary(W[j], Xz).ann_return
    end
    @test_throws ArgumentError performance_summary(W, rdg; strict = true)

    # A weight path judges each pair by the weights of its own observation.
    U = repeat(wh', T)
    U[1:30, 2] .= 0
    pu = @test_logs min_level=Logging.Warn performance_summary(U, rdg; strict = true)
    @test agree(pu, performance_summary(U, Xz))

    # A result reads its universe and its names through its mask, and agrees with `predict`.
    res = optimise(EqualWeighted(), rd)
    pr_w = @test_logs (:warn, r"Assets \[\"b\", \"d\"\] carry") match_mode=:any predict(res,
                                                                                        rdg)
    ps = @test_logs (:warn, r"Assets \[\"b\", \"d\"\] carry") performance_summary(res, rdg)
    @test agree(ps, performance_summary(pr_w))
    @test_throws ArgumentError performance_summary(res, rdg; strict = true)
    Xd = copy(Xg)
    Xd[:, 1] .= NaN
    resm = optimise(EqualWeighted(), ReturnsResult(; nx = nx, X = Xd[40:140, :]))
    @test PO.result_investable_mask(resm) == BitVector([0, 1, 1, 1, 1])
    rdd = ReturnsResult(; nx = nx, X = Xd)
    ps = @test_logs (:warn, r"Assets \[\"b\", \"d\"\] carry") performance_summary(resm, rdd)
    @test agree(ps, performance_summary([0.25, 0.25, 0.25, 0.25], Xz[:, 2:5]))

    # A vector of results takes `strict` too.
    pc = performance_summary([res, resm], rdd)
    @test all(isfinite, pc.ann_return)
    @test_throws ArgumentError performance_summary([res, resm], rdd; strict = true)
    @test performance_summary([res, res], rd; strict = true).sharpe ==
          fill(performance_summary(res, rd).sharpe, 2)

    # A series and a prediction are scored as they are, so they take no `strict`.
    @test_throws MethodError performance_summary(X * w0; strict = true)
    @test_throws MethodError performance_summary(pr_w; strict = true)

    # The type is inferred, and a wrong size raises the error of the product.
    @test @inferred(performance_summary(w0, Xg)) isa PerformanceSummaryResult
    @test @inferred(performance_summary(w0, rdg)) isa PerformanceSummaryResult
    @test_throws DimensionMismatch performance_summary([0.5, 0.5], Xg)
    @test_throws DimensionMismatch performance_summary([0.5, 0.5], X)
end

# The value-level verbs of a `ReturnsResult` or a result read a gap as `predict` does (#2313).
@testset "A value-level verb of a ReturnsResult filters the gaps once" begin
    Xg = copy(X)
    Xg[1:30, 2] .= NaN
    Xg[150:end, 4] .= NaN
    Xz = map(x -> isfinite(x) ? x : 0.0, Xg)
    rdg = ReturnsResult(; nx = nx, X = Xg, nb = ["idx"], B = vec(sum(X; dims = 2)) ./ N)
    rdz = ReturnsResult(; nx = nx, X = Xz, nb = ["idx"], B = rdg.B)
    w0 = [0.5, 0.0, 0.3, 0.0, 0.2]
    wh = [0.4, 0.1, 0.3, 0.0, 0.2]
    fees = Fees(; l = 0.001)
    cvar = ConditionalValueatRisk()
    rs = [cvar, LowOrderMoment()]
    named = (:warn, r"Assets \[\"b\"\] carry")

    # A tail measure of the bare matrix is finite and wrong, and a moment measure is `NaN`.
    @test isfinite(expected_risk(cvar, wh, Xg))
    @test !isapprox(expected_risk(cvar, wh, Xg), expected_risk(cvar, wh, Xz))
    @test isnan(expected_risk(LowOrderMoment(), wh, Xg))

    U = repeat(wh', T)
    figs = ((v, d; kw...) -> expected_risk(cvar, v, d; kw...),
            (v, d; kw...) -> expected_risk(LowOrderMoment(), v, d, fees; kw...),
            (v, d; kw...) -> expected_risk(MaximumScalariser(), rs, v, d; kw...),
            (v, d; kw...) -> risk_contribution(cvar, v, d; kw...),
            (v, d; kw...) -> risk_contribution(rs, v, d, fees; marginal = true, kw...),
            (v, d; kw...) -> risk_gradient(cvar, v, d; kw...))
    for f in figs
        # A gap at a zero weight is silent, also under `strict`.
        for strict in (false, true)
            got = @test_logs min_level=Logging.Warn f(w0, rdg; strict = strict)
            @test got == f(w0, Xz)
        end
        @test f(w0, rdg)[1] ≈ f(w0, X)[1]
        # A Held Gap contributes zero, with one warning that names the asset.
        got = @test_logs named f(wh, rdg)
        @test got == f(wh, Xz)
        @test_throws ArgumentError f(wh, rdg; strict = true)
    end
    # A weight path judges each pair by the weights of its own observation.
    for r in (cvar, [cvar, WorstRealisation()])
        @test @test_logs(named, expected_risk(r, U, rdg)) == expected_risk(r, U, Xz)
        @test_throws ArgumentError expected_risk(r, U, rdg; strict = true)
    end
    U[1:30, 2] .= 0
    @test @test_logs(min_level = Logging.Warn,
                     expected_risk(cvar, U, rdg; strict = true)) ==
          expected_risk(cvar, U, Xz)
    # A population is filtered once, so one warning names each held asset.
    W = [wh, [0.4, 0.0, 0.3, 0.1, 0.2]]
    for r in (cvar, rs)
        got = @test_logs (:warn, r"Assets \[\"b\", \"d\"\] carry") expected_risk(r, W, rdg)
        @test got == expected_risk(r, W, Xz)
    end
    # The benchmark of the returns data still binds, and the measure reads the filtered rows.
    te = TrackingRiskMeasure(; tr = DataBenchmarkTracking())
    @test @test_logs(named, expected_risk(te, wh, rdg)) == expected_risk(te, wh, rdz)

    # Returns with no gap are not copied, and returns data with no `X` raise as before.
    @test PO.investable_reduction(rd, wh, nothing, true)[2] === rd
    @test PO.investable_reduction(rdg, wh, nothing, false)[2].X == Xz
    rd0 = ReturnsResult()
    @test PO.investable_reduction(rd0, wh, nothing, true)[2] === rd0
    @test_throws PO.IsNothingError expected_risk(cvar, wh, rd0)
    @test @inferred(expected_risk(cvar, w0, rdg)) isa Float64
    @test @inferred(risk_gradient(cvar, w0, rdg)) isa Vector{Float64}
    @test_throws DimensionMismatch expected_risk(cvar, [0.5, 0.5], rdg)

    # A result agrees with `predict` on a `ReturnsResult` and on a matrix.
    res = optimise(EqualWeighted(), rd)
    both = (:warn, r"Assets \[\"b\", \"d\"\] carry")
    want = @test_logs both match_mode=:any expected_risk(cvar, predict(res, rdg))
    @test @test_logs(both, expected_risk(cvar, res, rdg)) ≈ want
    @test @test_logs(both, expected_risk(rs, res, rdg; sca = MaximumScalariser())) ≈
          expected_risk(MaximumScalariser(), rs, res.w, Xz)
    @test @test_logs((:warn, r"Assets \[2, 4\] carry"), expected_risk(cvar, res, Xg)) ≈ want
    @test_throws ArgumentError expected_risk(cvar, res, rdg; strict = true)
    @test_throws ArgumentError expected_risk(cvar, res, Xg; strict = true)
    # The message of a masked result names the columns of the caller.
    Xd = copy(Xg)
    Xd[:, 1] .= NaN
    resm = optimise(EqualWeighted(), ReturnsResult(; nx = nx, X = Xd[40:140, :]))
    @test PO.result_investable_mask(resm) == BitVector([0, 1, 1, 1, 1])
    want = expected_risk(cvar, fill(0.25, 4), Xz[:, 2:5])
    @test @test_logs(both, expected_risk(cvar, resm, ReturnsResult(; nx = nx, X = Xd))) ≈
          want
    @test @test_logs((:warn, r"Assets \[2, 4\] carry"), expected_risk(cvar, resm, Xd)) ≈
          want
end

# A regression of a caller whose method takes no `amsk` keyword. The struct lives at
# top level because `@testset` cannot hold a `struct`.
struct NoMaskRegression <: PO.AbstractTimeSeriesRegressionEstimator end
function PO.regression(::NoMaskRegression, X::PO.MatNum, F::PO.MatNum)
    return Regression(; M = transpose(F \ X))
end

@testset "factor_risk_contribution filters the gaps of the returns it measures" begin
    rngf = StableRNG(56781234)
    F = randn(rngf, T, 2) ./ 100
    re = Regression(; M = randn(rngf, N, 2), b = zeros(N))
    Xg = copy(X)
    Xg[1:30, 2] .= NaN
    Xz = map(x -> isfinite(x) ? x : 0.0, Xg)
    rdg = ReturnsResult(; nx = nx, X = Xg, nf = ["f1", "f2"], F = F)
    w0 = [0.5, 0.0, 0.3, 0.1, 0.1]
    wh = [0.4, 0.1, 0.3, 0.0, 0.2]
    cvar = ConditionalValueatRisk()
    f(v, d; kw...) = factor_risk_contribution(cvar, v, d; re = re, rd = rdg, kw...)
    @test @test_logs(min_level = Logging.Warn, f(w0, rdg; strict = true)) == f(w0, Xz)
    @test @test_logs((:warn, r"Assets \[\"b\"\] carry"), f(wh, rdg)) == f(wh, Xz)
    @test_throws ArgumentError f(wh, rdg; strict = true)
    @test !isapprox(f(wh, Xg), f(wh, Xz))
    # A prior that rebuilds its scenarios keeps the gaps in `original_X`, and the attribution
    # reads that matrix. Asset 3 is not investable, so the message names the positions of the
    # caller and not those of the view.
    Xo = copy(Xg)
    Xo[1:30, 4] .= NaN
    Xs = copy(X)
    Xs[:, 3] .= NaN
    mu = collect(pr.mu)
    sigma = collect(pr.sigma)
    mu[3] = NaN
    sigma[3, :] .= NaN
    sigma[:, 3] .= NaN
    prf = LowOrderPrior(; X = Xs, o_X = Xo, mu = mu, sigma = sigma, rr = re,
                        f_pr = prior(EmpiricalPrior(), F))
    wp = [0.4, 0.1, 0.0, 0.2, 0.3]
    Xoz = map(x -> isfinite(x) ? x : 0.0, Xo)
    g(v; kw...) = factor_risk_contribution(cvar, v, prf; kw...)
    @test @test_logs((:warn, r"Assets \[2, 4\] carry"), g(wp)) ≈
          factor_risk_contribution(cvar, wp[keep], Xoz[:, keep];
                                   re = PO.port_opt_view(re, keep))
    @test_throws ArgumentError g(wp; strict = true)
    # With no mask, the message names the columns.
    pro = LowOrderPrior(; X = X, o_X = Xo, mu = pr.mu, sigma = pr.sigma, rr = re,
                        f_pr = prior(EmpiricalPrior(), F))
    @test @test_logs((:warn, r"Assets \[2, 4\] carry"),
                     factor_risk_contribution(cvar, wp, pro)) ≈ f(wp, Xoz)
    # A regression estimator fits each asset on the rows where its return is finite, so the
    # default `StepwiseRegression` fits the loadings of `rd` with its gap and raises no
    # `BoundsError` (#2370). The loadings of asset 2 are those of its own history.
    sw = StepwiseRegression()
    @test regression(sw, Xg, F).M[2, :] ≈
          regression(sw, Xg[31:end, 2:2], F[31:end, :]).M[1, :]
    # The active mask of an Asset Panel states the same universe as the gap.
    amsk = trues(size(X))
    amsk[1:30, 2] .= false
    rdp = ReturnsResult(; nx = nx, X = X, nf = ["f1", "f2"], F = F,
                        pnl = AssetPanel(; amsk = amsk, emsk = copy(amsk)))
    for res in (sw, DimensionReductionRegression())
        rr = regression(res, Xg, F)
        frc = factor_risk_contribution(cvar, wh, rdg; re = res, rd = rdg)
        @test frc ≈ factor_risk_contribution(cvar, wh, Xz; re = rr)
        @test sum(frc) ≈ expected_risk(cvar, wh, Xz)
        @test PO.refit_factor_regression(res, rdp).M ≈ rr.M
        @test PO.reads_active_mask(res)
    end
    # A regression that does not read the mask gets the returns alone, as before the mask
    # reached the fit, so a method with no keyword fits a panel with a mask.
    @test !PO.reads_active_mask(NoMaskRegression())
    @test regression(NoMaskRegression(), rdp).M ≈ transpose(F \ X)
end

@testset "investable_reduction: the value-level door reduces, names and passes through" begin
    # A bare matrix and a `ReturnsResult` carry no moments, so no mask exists.
    m, Xr, wr, fr = PO.investable_reduction(X, w_full, nothing, false)
    @test isnothing(m)
    @test Xr === X
    @test wr === w_full
    m, rdr, wr, fr = PO.investable_reduction(rd, w_full, nothing, false)
    @test isnothing(m)
    @test rdr === rd
    # An all-investable prior takes the path it took before the mask existed.
    m, prr, wr, fr = PO.investable_reduction(pr, w_full, nothing, false)
    @test isnothing(m)
    @test prr === pr
    @test wr === w_full
    # A gapped prior reduces, and a zero weight at the dead asset is silent.
    m, prr, wr, fr = @test_logs min_level=Logging.Warn PO.investable_reduction(prn, w_full,
                                                                               nothing,
                                                                               false)
    @test m == imsk
    @test wr == w_keep
    @test prr.mu == prk.mu
    @test prr.sigma == prk.sigma
    @test prr.X == prk.X
    # A held non-investable asset is named once.
    m, prr, wr, fr = @test_logs (:warn, r"Assets \[3\] are not investable") PO.investable_reduction(prn,
                                                                                                    w_held,
                                                                                                    nothing,
                                                                                                    false)
    @test wr == w_held[keep]
    @test_throws ArgumentError PO.investable_reduction(prn, w_held, nothing, true)
    # The fees ride the same axis as the weights, so they are sliced with them.
    fees = Fees(; l = [0.001, 0.002, 0.003, 0.004, 0.005])
    m, prr, wr, fr = PO.investable_reduction(prn, w_full, fees, false)
    @test fr.l == [0.001, 0.002, 0.004, 0.005]
    # The expansion is the inverse of the view on a per asset answer.
    @test PO.expand_investable_weights(imsk, w_keep) == w_full
    @test PO.expand_investable_weights(nothing, w_keep) === w_keep
    @test_throws DimensionMismatch PO.expand_investable_weights(imsk, w_full)
end

#=
The tripwire. It walks the concrete subtypes of `AbstractBaseRiskMeasure` rather than a written
list, because a written list is exactly what a new measure is forgotten in.

Two filters keep it honest. Only types defined in `PortfolioOptimisers` are taken, so a probe type
left in a shared session cannot join the census; and only measures that answer both sides of the
oracle are compared, so a measure that needs a slot the fixture does not state is skipped rather
than failed.
=#
function all_concrete(@nospecialize(T))
    acc = Any[]
    for S in subtypes(T)
        isabstracttype(S) ? append!(acc, all_concrete(S)) : push!(acc, S)
    end
    return acc
end

@testset "The tripwire: every value-level measure reduces to the Investable Mask" begin
    measures = Any[]
    for U in all_concrete(PO.AbstractBaseRiskMeasure)
        if parentmodule(U) !== PO
            continue
        end
        r = try
            U()
        catch
            continue
        end
        # The oracle side must answer, else the fixture does not state what this measure needs.
        ok = try
            isfinite(expected_risk(r, w_keep, prk))
        catch
            false
        end
        if ok
            push!(measures, r)
        end
    end
    # The census is worthless if it walked nothing.
    @test length(measures) >= 10
    for r in measures
        # A zero weight at the dead asset: the same answer as the hand-reduced problem.
        rk = @test_logs min_level=Logging.Warn expected_risk(r, w_full, prn)
        @test isapprox(rk, expected_risk(r, w_keep, prk))
        # A held weight at the dead asset: one warning, and the answer of the reduced problem.
        rh = @test_logs (:warn, r"Assets \[3\] are not investable") expected_risk(r, w_held,
                                                                                  prn)
        @test isapprox(rh, expected_risk(r, w_held[keep], prk))
        # And a refusal under `strict`.
        @test_throws ArgumentError expected_risk(r, w_held, prn; strict = true)
        # A gap of the scenarios at a priced asset reads as a gap of a `ReturnsResult` (#3116):
        # one warning that names the asset, a contribution of zero, a refusal under `strict`.
        rg = @test_logs (:warn, r"Assets \[2\] carry") expected_risk(r, w_full, prg)
        @test isequal(rg, expected_risk(r, w_full, prz))
        @test_throws ArgumentError expected_risk(r, w_full, prg; strict = true)
        # A gap that no weight holds is silent.
        rs = @test_logs min_level=Logging.Warn expected_risk(r, w_out, prg; strict = true)
        @test isequal(rs, expected_risk(r, w_out, prz))
    end
end

# The scenarios of a prior read a gap as the returns of a `ReturnsResult` do (#3116).
@testset "A value-level verb of a prior filters the gaps of its scenarios once" begin
    @testset "The scan of each form of a matrix finds a gap at each entry" begin
        A = randn(StableRNG(31), 4, 3)
        forms = [identity, transpose, adjoint, M -> view(M, 2:4, :),
                 M -> view(M, :, [3, 1]), M -> view(M, [1, 4], :),
                 M -> view(transpose(M), :, [2, 1]), M -> transpose(view(M, :, [3, 1])),
                 M -> transpose(view(M, [1, 4], :))]
        for f in forms
            @test @inferred(PO.all_finite(f(A)))
            for i in eachindex(A), v in (NaN, Inf, -Inf)
                B = copy(A)
                B[i] = v
                @test PO.all_finite(f(B)) == all(isfinite, f(B))
            end
            # The scan makes no copy of the data.
            @test PO.filter_held_gaps(ones(size(f(A), 2)), f(A), true) == f(A)
        end
        @test PO.all_finite(zeros(0, 3)) && PO.all_finite(zeros(3, 0))
        @test PO.all_finite([1 2; 3 4]) && !PO.all_finite(Any[1.0 NaN] .+ 0.0)
    end
    @testset "The reduction keeps a finite prior, and copies nothing" begin
        @test PO.filter_held_gaps(w_full, pr, true) === pr
        @test PO.filter_held_gaps(w_full, rd, true) === rd
        ho = prior(HighOrderPriorEstimator(), rd)
        @test PO.filter_held_gaps(w_full, ho, true) === ho
        _, p, _, _ = PO.investable_reduction(ho, w_full, nothing, true)
        @test p === ho
        # The filter leaves the matrix of the caller as it is.
        _, p, w, _ = @test_logs((:warn, r"Assets \[2\] carry"),
                                PO.investable_reduction(prg, w_full, nothing, false))
        @test p.X == prz.X && w === w_full
        @test p.mu === prg.mu && p.sigma === prg.sigma
        @test count(isnan, prg.X) == 30
        # A high order prior filters the low order prior that it holds.
        hg = PO.forward_prior(ho; pr = prg)
        _, p, _, _ = @test_logs((:warn, r"Assets \[2\] carry"),
                                PO.investable_reduction(hg, w_full, nothing, false))
        @test p.X == prz.X && p.kt === ho.kt && p.sk === ho.sk
        cvar = ConditionalValueatRisk()
        @test @test_logs((:warn, r"Assets \[2\] carry"), expected_risk(cvar, w_full, hg)) ==
              expected_risk(cvar, w_full, prz)
        @test_throws ArgumentError expected_risk(cvar, w_full, hg; strict = true)
    end
    @testset "The message names the positions of the caller, not those of the view" begin
        # Asset 3 is not investable, and assets 2 and 4 hold a gap.
        prm = nan_prior(prg, k)
        prm.X[1:10, 4] .= NaN
        zk = copy(prz.X)
        zk[1:10, 4] .= 0
        prmz = LowOrderPrior(; X = zk[:, keep], mu = pr.mu[keep],
                             sigma = pr.sigma[keep, keep])
        cvar = ConditionalValueatRisk()
        rk = @test_logs((:warn, r"Assets \[2, 4\] carry"), expected_risk(cvar, w_full, prm))
        @test isapprox(rk, expected_risk(cvar, w_keep, prmz))
        rc = @test_logs((:warn, r"Assets \[2, 4\] carry"),
                        risk_contribution(cvar, w_full, prm))
        @test isapprox(rc[keep], risk_contribution(cvar, w_keep, prmz))
        @test iszero(rc[k])
        @test_throws ArgumentError risk_contribution(cvar, w_full, prm; strict = true)
        # A verb of a result views the prior at the mask of the result, where asset 4 is
        # the third asset. The message keeps the position of the caller. The constructor
        # takes the weights of the investable assets, and expands them.
        res_on(w, m) = NaiveOptimisationResult(; pr = isnothing(m) ? pr : prk, wb = nothing,
                                               retcode = OptimisationSuccess(), w = w,
                                               imsk = m, fb = nothing)
        res = res_on(w_keep, imsk)
        Xv = copy(pr.X)
        Xv[1:10, 4] .= NaN
        prv = LowOrderPrior(; X = Xv, mu = pr.mu, sigma = pr.sigma)
        rk = @test_logs((:warn, r"Assets \[4\] carry"), expected_risk(cvar, res, prv))
        @test rk == expected_risk(cvar, w_keep, replace(Xv, NaN => 0.0)[:, keep])
        err = try
            expected_risk(cvar, res, prv; strict = true)
        catch e
            e
        end
        @test err isa ArgumentError && occursin("Assets [4] carry", err.msg)
        # Without a mask, the view moves no asset.
        @test_logs((:warn, r"Assets \[4\] carry"),
                   expected_risk(cvar, res_on(w_full, nothing), prv))
        # An asset that the prior of the caller leaves out takes the same position.
        @test_logs((:warn, r"Assets \[4\] are not investable"),
                   expected_risk(cvar, res, nan_prior(pr, 4)))
        # A result that holds no prior has nothing to reduce. A measure that reads the weights
        # alone answers, and one that reads a series refuses by its own message.
        bare = NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                       retcode = OptimisationSuccess(), w = w_full,
                                       fb = nothing)
        rv = Variance(; sigma = pr.sigma)
        @test expected_risk(rv, bare) == rv(w_full)
        @test_throws IsNothingError expected_risk(cvar, bare)
    end
    @testset "Each verb gives one message, and the answer of the filtered scenarios" begin
        cvar = ConditionalValueatRisk()
        lret = LogarithmicReturn()
        aret = ArithmeticReturn()
        fees = Fees(; l = 0.001)
        W = [w_full, w_out]
        verbs = [(p; kw...) -> expected_risk(cvar, w_full, p, fees; kw...),
                 (p; kw...) -> expected_risk(cvar, W, p; kw...),
                 (p; kw...) -> expected_risk([cvar, Variance()], w_full, p; kw...),
                 (p; kw...) -> expected_risk(cvar, repeat(w_full', T), p; kw...),
                 (p; kw...) -> risk_contribution(cvar, w_full, p; kw...),
                 (p; kw...) -> PO.risk_gradient(cvar, w_full, p; kw...),
                 (p; kw...) -> expected_return(lret, w_full, p; kw...),
                 (p; kw...) -> expected_return(aret, W, p; kw...),
                 (p; kw...) -> expected_return(lret, W, p; kw...),
                 (p; kw...) -> expected_ratio(cvar, lret, w_full, p; kw...),
                 (p; kw...) -> [expected_risk_ret_ratio(cvar, lret, w_full, p; kw...)...],
                 (p; kw...) -> expected_sric(cvar, lret, w_full, p; kw...),
                 (p; kw...) -> [expected_risk_ret_sric(cvar, lret, w_full, p; kw...)...]]
        for (i, f) in enumerate(verbs)
            @testset "verb $(i)" begin
                a = @test_logs (:warn, r"Assets \[2\] carry") f(prg)
                b = @test_logs min_level=Logging.Warn f(prz)
                @test isequal(a, b)
                @test_throws ArgumentError f(prg; strict = true)
            end
        end
    end
end

@testset "risk_contribution expands, and a dead asset reports exactly zero" begin
    r = Variance()
    rc = @test_logs min_level=Logging.Warn risk_contribution(r, w_full, prn)
    @test length(rc) == N
    @test rc[k] === zero(eltype(rc))
    @test isapprox(rc[keep], risk_contribution(r, w_keep, prk))
    # The marginal figures expand the same way.
    mrc = risk_contribution(r, w_full, prn; marginal = true)
    @test length(mrc) == N
    @test mrc[k] === zero(eltype(mrc))
    # A held weight names the asset once and refuses under `strict`.
    @test_logs (:warn, r"Assets \[3\] are not investable") risk_contribution(r, w_held, prn)
    @test_throws ArgumentError risk_contribution(r, w_held, prn; strict = true)
    # A bare matrix is unchanged: no mask exists, so nothing is dropped or expanded.
    @test length(risk_contribution(ConditionalValueatRisk(), w_full, X)) == N
end

@testset "factor_risk_contribution reduces the prior and the factor block together" begin
    # The factor door is the one value-level verb that also has to cut the returns it
    # regresses against, because the loadings are fitted per asset. The oracle is the same
    # regression over the hand-reduced universe.
    rngf = StableRNG(56781234)
    F = randn(rngf, T, 2) ./ 100
    rdf = ReturnsResult(; nx = nx, X = X, nf = ["f1", "f2"], F = F)
    rdk = PO.port_opt_view(rdf, keep)
    r = Variance()
    frc = factor_risk_contribution(r, w_full, prn; rd = rdf)
    @test length(frc) == size(F, 2) + 1
    @test isapprox(frc, factor_risk_contribution(r, w_keep, prk; rd = rdk))
    # A held weight names the asset, and refuses under `strict`. The stepwise regression
    # warns on its own over these synthetic factors, so the match is loose on purpose.
    @test_logs (:warn, r"Assets \[3\] are not investable") match_mode=:any factor_risk_contribution(r,
                                                                                                    w_held,
                                                                                                    prn;
                                                                                                    rd = rdf)
    @test_throws ArgumentError factor_risk_contribution(r, w_held, prn; rd = rdf,
                                                        strict = true)
end

@testset "expected_return reduces, and a composite names a held asset once" begin
    @test isapprox(expected_return(ArithmeticReturn(), w_full, prn),
                   expected_return(ArithmeticReturn(), w_keep, prk))
    @test isapprox(expected_return(LogarithmicReturn(), w_full, prn),
                   expected_return(LogarithmicReturn(), w_keep, prk))
    # The ratio composite calls both doors, and it is the outermost entry that names the asset,
    # so the caller reads one diagnostic and not two.
    @test_logs (:warn, r"Assets \[3\] are not investable") expected_ratio(Variance(),
                                                                          ArithmeticReturn(),
                                                                          w_held, prn)
    @test isapprox(expected_ratio(Variance(), ArithmeticReturn(), w_full, prn),
                   expected_ratio(Variance(), ArithmeticReturn(), w_keep, prk))
end

@testset "result_investable_mask: a result that carries a mask cannot hide it" begin
    fallback = which(PO.result_investable_mask, Tuple{PO.AbstractOptimisationResult})
    base_getproperty = which(Base.getproperty, Tuple{Any, Symbol})
    # Every concrete result that carries an `imsk` field must answer it through the verb the
    # fold reads. Nothing else keeps a family that gains a mask from being scored on the wrong
    # window, in silence. A leaf that overrides `getproperty` carries its core's mask as a
    # forwarded property, which `fieldnames` cannot see and the verb cannot dispatch on, so
    # such a leaf is held to the same rule (#892: the two hierarchical leaves fell back).
    # `BudgetedHindsightPathResult` is a path, so its `w` and its `imsk` are `rows × assets`,
    # one allocation and one mask per row. No fold reads it: its `predict` answers one
    # `NaiveOptimisationResult` per row with that row's mask, and those leaves are held here.
    per_row = (PO.BudgetedHindsightPathResult,)
    for U in all_concrete(PO.AbstractOptimisationResult)
        parentmodule(U) === PO || continue
        U in per_row && continue
        forwards = which(Base.getproperty, Tuple{U, Symbol}) !== base_getproperty
        if :imsk in fieldnames(U) || forwards
            @test which(PO.result_investable_mask, Tuple{U}) !== fallback
        end
    end
    # The JuMP side answers the mask its own reduction derived.
    res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = prn, slv = slv)), rd)
    @test PO.result_investable_mask(res) == imsk
    @test length(res.w) == N
    @test res.w[k] == 0
    res_all = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr, slv = slv)), rd)
    @test isnothing(PO.result_investable_mask(res_all))
    # Every family that carries the mask on the result itself answers it directly. The
    # results are built by hand, because the verb is what the fold reads and a family that
    # gains a mask must answer it whatever route built the result.
    nres = NaiveOptimisationResult(; pr = prk, wb = nothing,
                                   retcode = OptimisationSuccess(), w = w_keep, imsk = imsk,
                                   fb = nothing)
    @test PO.result_investable_mask(nres) == imsk
    sres = SubsetResamplingResult(; pr = prk, wb = nothing, fees = nothing, res = [nres],
                                  idx = reshape([1.0, 2.0], 2, 1),
                                  retcode = OptimisationSuccess(), w = w_keep, imsk = imsk,
                                  fb = nothing)
    @test PO.result_investable_mask(sres) == imsk
    kres = StackingResult(; pr = prk, wb = nothing, fees = nothing, resi = [nres],
                          reso = nres, cv = nothing, scorer = nothing,
                          retcode = OptimisationSuccess(), w = w_keep, imsk = imsk,
                          fb = nothing)
    @test PO.result_investable_mask(kres) == imsk
    # The hierarchical core answers directly, and its two leaves answer through the core.
    hres = HierarchicalResult(; pr = prk, wb = nothing, fees = nothing,
                              retcode = OptimisationSuccess(), w = w_keep, imsk = imsk)
    @test PO.result_investable_mask(hres) == imsk
    @test hres.w == w_full
    hrp = HierarchicalRiskParityResult(; hr = hres,
                                       ser = FixedSeriationResult(; order = [1, 2]),
                                       r = Variance(), sca = SumScalariser(), fb = nothing)
    @test PO.result_investable_mask(hrp) == imsk
    herc = HierarchicalEqualRiskContributionResult(; hr = hres,
                                                   clr = clusterise(ClustersEstimator(),
                                                                    prk), ri = Variance(),
                                                   ro = Variance(), scai = SumScalariser(),
                                                   scao = SumScalariser(), fb = nothing)
    @test PO.result_investable_mask(herc) == imsk
    ncres = NestedClusteredResult(; pr = prk, clr = nothing, wb = nothing, fees = nothing,
                                  resi = [nres], reso = nres, cv = nothing,
                                  scorer = nothing, retcode = OptimisationSuccess(),
                                  w = w_keep, imsk = imsk, fb = nothing)
    @test PO.result_investable_mask(ncres) == imsk
    scres = SchurComplementHierarchicalRiskParityResult(; pr = prk, wb = nothing,
                                                        ser = FixedSeriationResult(;
                                                                                   order = [1,
                                                                                            2]),
                                                        fees = nothing, r = Variance(),
                                                        gamma = 0.5,
                                                        retcode = OptimisationSuccess(),
                                                        w = w_keep, imsk = imsk,
                                                        fb = nothing)
    @test PO.result_investable_mask(scres) == imsk
end

#=
The fold. A walk-forward whose training window sees a non-investable asset and whose **test**
window holds a delisting of an investable one. The two gaps are taken in order: the dead column is
never read, and the delisting is a Held Gap that is zeroed once and named once.
=#
@testset "The fold zeroes a Held Gap once, and expands its Held Weights record" begin
    # Asset 5 delists inside the test window; asset 3 is the column the prior could not estimate.
    Xd = copy(X)
    delist = 160
    Xd[delist:end, 5] .= NaN
    Xd[:, k] .= NaN
    rdd = ReturnsResult(; nx = nx, X = Xd)
    test_idx = collect(150:T)

    res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = prn, slv = slv)), rd)
    @test PO.result_investable_mask(res) == imsk

    # The window is viewed at the Investable Mask, so asset 5 is column 4 of it; the message
    # names the asset rather than reporting that column.
    pred = @test_logs (:warn, r"Assets \[\"e\"\] carry a non-finite return") predict(res,
                                                                                     rdd,
                                                                                     test_idx)
    # The series is finite, and it is the identity ADR 0118 pins, with the dead column never
    # read and every gap of the reduced window contributing zero.
    @test all(isfinite, pred.rd.X)
    wk = res.w[keep]
    Xk = Xd[test_idx, keep]
    hand = [sum(wk[i] * (isfinite(Xk[t, i]) ? Xk[t, i] : zero(eltype(Xk)))
                for i in eachindex(wk)) for t in axes(Xk, 1)]
    @test isapprox(pred.rd.X, hand)
    # An all-gap row earns nothing at all.
    Xa = copy(Xd)
    Xa[test_idx, keep] .= NaN
    rda = ReturnsResult(; nx = nx, X = Xa)
    preda = @test_logs (:warn, r"carry a non-finite return") predict(res, rda, test_idx)
    @test all(iszero, preda.rd.X)
    # Under `strict` the fold refuses rather than warning.
    @test_throws ArgumentError predict(res, rdd, test_idx; strict = true)
    # A window with no delisting reads the dead column, warns nothing, and scores the live set.
    Xc = copy(X)
    Xc[:, k] .= NaN
    rdc = ReturnsResult(; nx = nx, X = Xc)
    predc = @test_logs min_level=Logging.Warn predict(res, rdc, test_idx)
    @test isapprox(predc.rd.X, Xc[test_idx, keep] * wk)
end

@testset "The fold's Held Weights record comes back on the caller's universe" begin
    Xd = copy(X)
    Xd[160:end, 5] .= NaN
    Xd[:, k] .= NaN
    rdd = ReturnsResult(; nx = nx, X = Xd)
    test_idx = collect(150:T)
    res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = prn, slv = slv)), rd)
    pred = @test_logs (:warn, r"carry a non-finite return") predict(res, rdd, test_idx;
                                                                    wd = SelfFinancingDrift(),
                                                                    store_weight_path = true)
    # The next fold's turnover reads these weights against the caller's own universe.
    @test length(pred.hw.w) == N
    @test pred.hw.w[k] == 0
    @test size(pred.hw.X, 2) == N
    @test all(iszero, view(pred.hw.X, :, k))
    @test size(pred.hw.U, 2) == N
    @test all(iszero, view(pred.hw.U, :, k))
    # The rebuilt path is the stored one, on the expanded record as on the reduced one.
    @test PO.weight_path(pred.hw, res.w) == pred.hw.U
end

@testset "The fold-taking consumers read the expanded record at the result's mask" begin
    # The record and `res.w` come back on the caller's universe, and `res.fees` stays on the
    # investable one (ADR 0115), so a consumer that hands the three to a value-level verb
    # unviewed meets a `DimensionMismatch` on the fee, or pairs the fold's reduced `nx` with
    # a full-width matrix. The oracle is the same fold solved on the hand-reduced universe.
    Xc = copy(X)
    Xc[:, k] .= NaN
    rdc = ReturnsResult(; nx = nx, X = Xc)
    rdk = ReturnsResult(; nx = nx[keep], X = X[:, keep])
    test_idx = collect(150:T)
    rate = [0.001, 0.002, 0.010, 0.003, 0.004]
    fees = Fees(; tn = Turnover(; w = fill(0.2, N), val = rate), l = 0.001)
    fees_keep = Fees(; tn = Turnover(; w = fill(0.2, 4), val = rate[keep]), l = 0.001)
    res = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = prn, slv = slv, fees = fees)), rd)
    resk = optimise(MeanRisk(;
                             opt = JuMPOptimiser(; pe = prk, slv = slv, fees = fees_keep)),
                    rdk)
    pred = @test_logs min_level=Logging.Warn predict(res, rdc, test_idx;
                                                     wd = SelfFinancingDrift())
    predk = predict(resk, rdk, test_idx; wd = SelfFinancingDrift())
    @test isapprox(res.w[keep], resk.w; atol = 1e-6)
    r = LowOrderMoment(; moment = SecondMoment())
    # The per asset split is on the caller's universe, with a zero column at the dead asset,
    # and its rows still sum to the fold's series.
    nar = calc_net_asset_returns(pred)
    @test size(nar, 2) == N
    @test all(iszero, view(nar, :, k))
    @test isapprox(vec(sum(nar; dims = 2)), pred.rd.X)
    # The risk contributions expand, and the dead asset reports exactly zero.
    rc = risk_contribution(r, pred)
    @test length(rc) == N
    @test rc[k] == 0
    @test isapprox(rc[keep], risk_contribution(r, predk); rtol = 1e-4)
    mrc = risk_contribution(r, pred; marginal = true)
    @test length(mrc) == N
    @test mrc[k] == 0
    # The factor contributions fit the loadings over the live assets alone, from the fold's
    # own block and from a caller's `rd` on the full universe alike.
    F = X[:, keep] * [0.5, 0.3, 0.1, 0.1] .+ 0.001 .* randn(StableRNG(54), T)
    rdf = ReturnsResult(; nx = nx, X = Xc, nf = ["f"], F = reshape(F, :, 1))
    rdfk = ReturnsResult(; nx = nx[keep], X = X[:, keep], nf = ["f"], F = reshape(F, :, 1))
    predf = @test_logs min_level=Logging.Warn predict(res, rdf, test_idx;
                                                      wd = SelfFinancingDrift())
    predfk = predict(resk, rdfk, test_idx; wd = SelfFinancingDrift())
    frc = factor_risk_contribution(r, predf)
    @test length(frc) == 2
    @test isapprox(frc, factor_risk_contribution(r, predfk); rtol = 1e-4)
    @test isapprox(factor_risk_contribution(r, predf; rd = rdf),
                   factor_risk_contribution(r, predfk; rd = rdfk); rtol = 1e-4)
    # A caller's own `fees` is stated on the caller's universe, as a caller's `rd` is, and
    # the three consumers view it at the result's mask through `fold_fees`. A per-asset rate
    # on the full universe therefore charges the live assets at their own rates, exactly as
    # the same rate stated on the hand-reduced universe does; unviewed it met the reduced
    # weights with a `BoundsError`.
    lrate = [0.001, 0.002, 0.010, 0.003, 0.004]
    fees_c = Fees(; l = lrate)
    fees_ck = Fees(; l = lrate[keep])
    narc = calc_net_asset_returns(pred, fees_c)
    @test all(iszero, view(narc, :, k))
    @test isapprox(narc[:, keep], calc_net_asset_returns(predk, fees_ck); atol = 1e-6)
    @test isapprox(risk_contribution(r, pred, fees_c)[keep],
                   risk_contribution(r, predk, fees_ck); rtol = 1e-4)
    @test isapprox(factor_risk_contribution(r, predf, fees_c),
                   factor_risk_contribution(r, predfk, fees_ck); rtol = 1e-4)
    # A caller's carrier on the full universe lands on the complement, where the exit is,
    # and nowhere else: the dead asset's column holds the exit charge alone, and a fold whose
    # result reduced nothing strips the carrier rather than liquidating the whole book.
    fees_lq = Fees(; lq = Turnover(; w = fill(0.2, N), val = lrate))
    narq = calc_net_asset_returns(pred, fees_lq)
    @test all(==(-0.2 * lrate[k]), view(narq, :, k))
    @test isapprox(narq[:, keep], calc_net_asset_returns(predk, Fees()); atol = 1e-6)
    res_full = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr, slv = slv)), rd)
    pred_full = predict(res_full, rd, test_idx; wd = SelfFinancingDrift())
    @test isnothing(PO.result_investable_mask(res_full))
    @test isapprox(calc_net_asset_returns(pred_full, fees_lq),
                   calc_net_asset_returns(pred_full); atol = 1e-12)
    @test isnothing(PO.fold_fees(res_full, fees_lq, pred_full.hw.X).lq)
end

@testset "The fold charges the fees the result carries, and views them no second time" begin
    # A result carries its `Fees` on the universe it solved on (ADR 0115), so the fold must not
    # view them again at the mask: a per-asset rate indexed by full-universe positions is a
    # `BoundsError`, and a scalar rate hides it because a scalar passes through the view (#892).
    # The oracle is the hand-reduced fee: the same rates and previous weights on `keep`.
    w_prev = [0.2, 0.2, 0.2, 0.2, 0.2]
    rate = [0.001, 0.002, 0.010, 0.003, 0.004]
    l = [0.0005, 0.0010, 0.0015, 0.0020, 0.0025]
    fees = Fees(; tn = Turnover(; w = w_prev, val = rate), l = l)
    fees_keep = Fees(; tn = Turnover(; w = w_prev[keep], val = rate[keep]), l = l[keep])
    Xc = copy(X)
    Xc[:, k] .= NaN
    rdc = ReturnsResult(; nx = nx, X = Xc)
    test_idx = collect(150:T)
    for opt in (MeanRisk(; opt = JuMPOptimiser(; pe = prn, slv = slv, fees = fees)),
                HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = prn, fees = fees)))
        res = optimise(opt, rd)
        @test PO.result_investable_mask(res) == imsk
        @test length(res.w) == N
        @test res.w[k] == 0
        @test length(res.fees.tn.val) == length(keep)
        wk = res.w[keep]
        # The whole-sample door and the fold door both charge the reduced fee once.
        pred = predict(res, rdc)
        @test isapprox(pred.rd.X, Xc[:, keep] * wk .- PO.calc_periodic_fees(wk, fees_keep))
        predf = predict(res, rdc, test_idx)
        @test isapprox(predf.rd.X,
                       Xc[test_idx, keep] * wk .- PO.calc_periodic_fees(wk, fees_keep))
    end
    # Issue #898: the clock reaches the two fixed terms alone, and this fee carries none,
    # so an `AmortisedFees()` leaves every number where it was. The pass-through still
    # carries the clock through to the reduced fee on the result.
    feesa = Fees(; tn = Turnover(; w = w_prev, val = rate), l = l, fa = AmortisedFees())
    resa = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = prn, slv = slv, fees = feesa)),
                    rd)
    wk = resa.w[keep]
    feesa_keep = Fees(; tn = Turnover(; w = w_prev[keep], val = rate[keep]), l = l[keep],
                      fa = AmortisedFees())
    preda = predict(resa, rdc, test_idx)
    @test isa(resa.fees.fa, AmortisedFees)
    @test isapprox(preda.rd.X,
                   Xc[test_idx, keep] * wk .- PO.calc_periodic_fees(wk, feesa_keep))
end

@testset "The scheme carries `strict`, and the fold reads it" begin
    for cv in (KFold(), CombinatorialCrossValidation(), IndexWalkForward(60, 20),
               DateWalkForward(60, 20))
        @test cv.strict === false
        @test PO.fold_evaluation(cv).strict === false
    end
    @test KFold(; strict = true).strict === true
    @test CombinatorialCrossValidation(; strict = true).strict === true
    @test IndexWalkForward(60, 20; strict = true).strict === true
    @test DateWalkForward(60, 20; strict = true).strict === true
    @test PO.fold_evaluation(IndexWalkForward(60, 20; strict = true)).strict === true
    # A scheme that states nothing keeps the library's default.
    @test PO.fold_evaluation(nothing).strict === false
end

#=
The doors that take a caller's series take no finiteness check, so what is pinned here is the
documented compaction identity: dropping the gaps first is what reproduces the oracle's
drop-per-column answer. One measure of each kernel class.
=#
@testset "The Precomputed-returns contract: compaction is the documented cure" begin
    xc = collect(range(; start = -0.05, stop = 0.05, length = 20))
    x = vcat(xc, fill(NaN, 10))
    xf = x[isfinite.(x)]
    @test xf == xc
    for r in (ConditionalValueatRisk(), ValueatRisk(), MeanReturn())
        @test isfinite(expected_risk_from_returns(r, xf))
        @test expected_risk_from_returns(r, xf) == r(xf)
    end
    # The gapped series is not refused, and it is not silently right either: a tail measure
    # answers a finite wrong number, which is what the docstrings state. `partialsort` orders
    # a `NaN` after every real, so the order statistic is read off the finite prefix and
    # divided by the poisoned length.
    @test isfinite(expected_risk_from_returns(ConditionalValueatRisk(), x))
    @test expected_risk_from_returns(ConditionalValueatRisk(), x) !=
          expected_risk_from_returns(ConditionalValueatRisk(), xf)
    # The summary and the two accumulations carry the gap forward rather than dropping it.
    @test isnan(performance_summary(x).ann_return)
    @test isfinite(performance_summary(xf).ann_return)
    @test !all(isfinite, cumulative_returns(x))
    @test all(isfinite, cumulative_returns(xf))
    @test !all(isfinite, drawdowns(x))
    @test all(isfinite, drawdowns(xf))
end

using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, StatsBase, Statistics, Clarabel

# The scenario fill of a mask-aware prior, issue #858, under ADR 0118.
#
# A mask-aware moment estimator answers a young asset from the observations it has, so the
# asset is investable and its column of the returns matrix still carries a `NaN` at every row
# before it listed. The prior writes `0` there ONCE, so that every consumer -- the JuMP model,
# the hierarchical families and the value-level doors -- reads a finite investable column.
#
# A non-investable asset keeps its whole `NaN` column, because the Investable Mask is derived
# from that gap. `mu` and `sigma` are untouched, because the estimator computed them from the
# rows it saw.
#
# The fill is a trade: a scenario-based measure reads a zero return where the asset had none.
# How much of that trade passes in silence is the FITTING ESTIMATOR'S OWN ANSWER, carried in
# `EmpiricalPrior`'s `fill_limit` field, issue #975. It is silent at or below `fill_limit`,
# warns above it, and refuses any fill under `strict`.
#
# THE SHARE IS PER ASSET, issue #1000: the worst investable column's own count of filled
# entries over the number of observations. A matrix-wide denominator scales with the universe,
# so the column the notice exists to catch disappears inside it -- one asset of a hundred whose
# column is seven-tenths invented is seven thousandths of the matrix. The matrix-wide share is
# reported in the message as context and trips nothing.
#
# `fill_limit` AND `min_coverage` ARE ONE NUMBER. `admits` reads an asset's coverage share as
# its own observation count over the observations folded, and the fill counts that column's
# non-finite entries over the same denominator, so admission IS the fill test. `fill_limit`
# defaults to `nothing`, which therefore DERIVES at the fit: `1 - maximum(min_coverage)` over
# the arms that state a floor, which never fires; and, where no arm states one -- the
# exponentially weighted family gates on `min_obs`, a count -- every fill is named. An explicit
# value must be TIGHTER than admission, and a looser one refuses as dead by construction.
#
# `EmpiricalPrior` is the only estimator eligible for the field. A prior is eligible when it
# holds a mask-aware moment estimator DIRECTLY and puts the CALLER'S OWN returns matrix into
# the result's `X`; every other prior wraps an inner prior estimator and synthesises its `X`,
# so the fill is paid once, at the `EmpiricalPrior` at the bottom of the chain.
#
# The oracle fills the same scenario cells with zero and warns once for each asset whose own
# filled share is above a fixed `0.05`; it never refuses, so `fill_limit = 0.05` gives its
# decision to warn or stay silent (#1416). It is silent only on its portfolio return series,
# which it fills at one line. The matrix-wide share -- filled entries over the entries of the
# whole returns matrix -- is pinned below as the context the message reports rather than as
# the number that trips.

const PO = PortfolioOptimisers

slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             check_sol = (; allow_local = true, allow_almost = true),
             settings = Dict("verbose" => false))

rng = StableRNG(987654321)
T, N = 60, 4
X0 = randn(rng, T, N) ./ 100 .+ 0.0005
nx = ["a", "b", "c", "d"]

# Asset 4 lists at observation 31, and asset 3 delists at observation 50. The young asset is
# investable under a mask-aware estimator; the dead one is not, whatever the estimator.
Xmix = copy(X0)
Xmix[1:30, 4] .= NaN
Xmix[50:end, 3] .= NaN
amsk_mix = trues(T, N)
amsk_mix[1:30, 4] .= false
amsk_mix[50:end, 3] .= false

# A holiday: asset 2 misses one quote mid-window. The recursion freezes over it, so the asset
# stays investable and exactly one entry is filled.
Xhol = copy(X0)
Xhol[15, 2] = NaN

function make_panel(amsk)
    return AssetPanel(; pf = [NumericPanelField(; name = "mcap", vals = ones(T, N))],
                      amsk = amsk, emsk = amsk)
end

pnl_mix = make_panel(amsk_mix)
pnl_full = make_panel(trues(T, N))

me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2)
ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2, centring = PreCentred())
# The estimator that accepts the whole matrix in silence, and the one that accepts none.
pe = EmpiricalPrior(; me = me, ce = ce, fill_limit = 1)
pe0 = EmpiricalPrior(; me = me, ce = ce)

@testset "The fill writes zero at the investable gap alone" begin
    pr = prior(pe, Xmix, nothing, pnl_mix)
    # The young asset is investable, the dead one is not, and the fill did not move the mask.
    @test PO.investable_mask(pr) == BitVector([1, 1, 0, 1])
    @test all(isfinite, view(pr.X, :, [1, 2, 4]))
    @test count(!isfinite, view(pr.X, :, 3)) == 11
    # Zero exactly where the young asset's gap was, and nowhere else.
    @test all(iszero, view(pr.X, 1:30, 4))
    @test view(pr.X, 31:T, 4) == view(Xmix, 31:T, 4)
    @test view(pr.X, :, [1, 2]) == view(Xmix, :, [1, 2])
    @test isequal(view(pr.X, :, 3), view(Xmix, :, 3))
    # `mu` and `sigma` are the estimator's own answer, untouched by the fill.
    @test isequal(pr.mu, vec(Statistics.mean(me, Xmix, pnl_mix; dims = 1)))
    @test isequal(pr.sigma, Statistics.cov(ce, Xmix, pnl_mix; dims = 1))

    # The horizon variant travels the same seam, on the arithmetic returns it carries.
    prh = prior(EmpiricalPrior(; me = me, ce = ce, horizon = 5, fill_limit = 1), Xmix,
                nothing, pnl_mix)
    @test PO.investable_mask(prh) == BitVector([1, 1, 0, 1])
    @test all(isfinite, view(prh.X, :, [1, 2, 4]))
    @test all(iszero, view(prh.X, 1:30, 4))
    @test count(!isfinite, view(prh.X, :, 3)) == 11

    # A plain estimator never reaches the fill: the young asset leaves the Coverage Universe,
    # so its gap belongs to a non-investable column and the matrix is the caller's own.
    pp = @test_logs prior(EmpiricalPrior(), Xmix, nothing, pnl_mix)
    @test PO.investable_mask(pp) == BitVector([1, 1, 0, 0])
    @test pp.X === Xmix

    # A complete window returns the caller's matrix untouched, with no scan of the mask.
    pc = @test_logs prior(pe, X0, nothing, pnl_full)
    @test pc.X === X0
    # The default `fill_limit` reaches the same conclusion by the same short circuit: there is
    # nothing to fill, so there is nothing to name.
    @test (@test_logs prior(pe0, X0, nothing, pnl_full)).X === X0
end

@testset "The share, the diagnostic and the refusal" begin
    # THE DENOMINATOR IS THE GAPPED COLUMN'S OWN OBSERVATIONS, not the entries of the matrix.
    # Asset 4 is half invented; the matrix is an eighth invented, which is only context.
    filled = PO.scenario_fill_pairs(Xmix, BitVector([1, 1, 0, 1]))
    @test length(filled) == 30
    @test length(Xmix) == 240
    @test length(filled) / length(Xmix) == 0.125
    @test count(i -> last(i) == 4, filled) / T == 0.5
    @test unique(last.(filled)) == [4]
    # The dead column is never a pair, whatever its gap.
    @test isempty(PO.scenario_fill_pairs(view(Xmix, :, 3:3), BitVector([0])))

    # Above the estimator's own share: one warning, naming the asset, the count, the limit it
    # was measured against and the consequence.
    pe5 = EmpiricalPrior(; me = me, ce = ce, fill_limit = 0.05)
    @test_logs (:warn, r"Assets \[4\]") prior(pe5, Xmix, nothing, pnl_mix)
    @test_logs (:warn, r"30 \(observation, asset\) pair") prior(pe5, Xmix, nothing, pnl_mix)
    @test_logs (:warn, r"against a limit of 0\.05") prior(pe5, Xmix, nothing, pnl_mix)
    @test_logs (:warn, r"understates its risk") prior(pe5, Xmix, nothing, pnl_mix)
    # The worst column and its own share are named, and the matrix-wide share rides along as
    # context, labelled as context.
    @test_logs (:warn, r"The worst column is asset 4, 0\.5 of whose own observations") prior(pe5,
                                                                                             Xmix,
                                                                                             nothing,
                                                                                             pnl_mix)
    @test_logs (:warn,
                r"the whole matrix is 0\.125 invented, which is context and trips nothing") prior(pe5,
                                                                                                  Xmix,
                                                                                                  nothing,
                                                                                                  pnl_mix)
    # THE NOTICE NAMES EVERY CONSUMER OF AN INVENTED COLUMN, not the tail alone: the four the
    # census of the readers of `pr.X` found, and the tail's cost as the identity.
    @test_logs (:warn, r"four consumers read them") prior(pe5, Xmix, nothing, pnl_mix)
    @test_logs (:warn, r"they inflate the denominator") prior(pe5, Xmix, nothing, pnl_mix)
    @test_logs (:warn, r"at `c = 0\.3` a 5% CVaR is a 16\.7% CVaR") prior(pe5, Xmix,
                                                                          nothing, pnl_mix)
    @test_logs (:warn,
                r"whose graph reader reads the prior, `x_src = PriorSource\(\)`, may branch the asset alone") prior(pe5,
                                                                                                                    Xmix,
                                                                                                                    nothing,
                                                                                                                    pnl_mix)
    @test_logs (:warn, r"entropy pooling view on the asset is calibrated") prior(pe5, Xmix,
                                                                                 nothing,
                                                                                 pnl_mix)
    @test_logs (:warn, r"meta-optimiser carries the fill into the outer problem") prior(pe5,
                                                                                        Xmix,
                                                                                        nothing,
                                                                                        pnl_mix)
    # The remedy the message names is the field, not a global.
    @test_logs (:warn, r"EmpiricalPrior\(; fill_limit = \.\.\.\)") prior(pe5, Xmix, nothing,
                                                                         pnl_mix)
    # A limit the MATRIX-WIDE share would have passed in silence still warns, because the
    # column is half invented. This is the blindness the per-asset denominator removes.
    @test_logs (:warn, r"Assets \[4\]") prior(EmpiricalPrior(; me = me, ce = ce,
                                                             fill_limit = 0.2), Xmix,
                                              nothing, pnl_mix)
    # Raise the share above the COLUMN'S OWN and the same fit is silent.
    @test_logs prior(EmpiricalPrior(; me = me, ce = ce, fill_limit = 0.6), Xmix, nothing,
                     pnl_mix)

    # TWO PRIORS IN ONE PROGRAM, TWO ANSWERS. This is what the field buys over the global that
    # preceded it: the share travels with the estimator that fills, not with the session.
    loud = EmpiricalPrior(; me = me, ce = ce, fill_limit = 0.05)
    quiet = EmpiricalPrior(; me = me, ce = ce, fill_limit = 0.6)
    @test_logs (:warn, r"Assets \[4\]") prior(loud, Xmix, nothing, pnl_mix)
    @test_logs prior(quiet, Xmix, nothing, pnl_mix)
    @test isequal(prior(quiet, Xmix, nothing, pnl_mix).X,
                  (@test_logs (:warn, r"Assets \[4\]") prior(loud, Xmix, nothing, pnl_mix)).X)

    # One filled entry is 1/60 of asset 2's own observations, so a 5% share passes it in
    # silence under the per-asset denominator as it did under the matrix-wide one.
    ph = @test_logs prior(pe5, Xhol, nothing, pnl_full)
    @test iszero(ph.X[15, 2])
    @test count(!isfinite, ph.X) == 0
    @test isnothing(PO.investable_mask(ph))

    # THE DEFAULT. `fill_limit = nothing` accepts no share at all, so a single filled entry is
    # named, and the message says what was asked rather than printing a share no caller chose.
    @test_logs (:warn, r"Assets \[2\]") prior(pe0, Xhol, nothing, pnl_full)
    @test_logs (:warn, r"`fill_limit = nothing`") prior(pe0, Xhol, nothing, pnl_full)
    @test_logs (:warn, r"cover every observation") prior(pe0, Xhol, nothing, pnl_full)
    @test_logs (:warn, r"Assets \[4\]") prior(pe0, Xmix, nothing, pnl_mix)
    # It changes what is SAID, never what is COMPUTED.
    @test isequal((@test_logs (:warn, r"Assets \[4\]") prior(pe0, Xmix, nothing, pnl_mix)).X,
                  prior(pe, Xmix, nothing, pnl_mix).X)

    # `strict` refuses any fill, whatever the share.
    @test_throws ArgumentError prior(pe5, Xhol, nothing, pnl_full; strict = true)
    @test_throws ArgumentError prior(pe, Xmix, nothing, pnl_mix; strict = true)
    @test_throws ArgumentError prior(pe0, Xmix, nothing, pnl_mix; strict = true)
    # A fit with nothing to fill is silent under `strict` too.
    @test_logs prior(pe, X0, nothing, pnl_full; strict = true)
    @test_logs prior(pe0, X0, nothing, pnl_full; strict = true)
    @test_logs prior(EmpiricalPrior(), Xmix, nothing, pnl_mix; strict = true)
end

@testset "The field, its validation and its default" begin
    # The default is `nothing`: no share passes in silence.
    @test isnothing(EmpiricalPrior().fill_limit)
    @test isnothing(EmpiricalPrior(; me = me, ce = ce).fill_limit)
    @test EmpiricalPrior(; fill_limit = 0.2).fill_limit == 0.2
    # The value is inspectable on the estimator, which is the whole point of the field.
    @test :fill_limit in fieldnames(EmpiricalPrior)
    @test occursin("fill_limit", sprint(show, EmpiricalPrior(; fill_limit = 0.2)))

    # The share is a fraction, so nothing outside the unit interval names a reachable one.
    @test_throws DomainError EmpiricalPrior(; fill_limit = -0.1)
    @test_throws DomainError EmpiricalPrior(; fill_limit = 1.5)
    @test_throws DomainError EmpiricalPrior(; fill_limit = -eps())
    @test_throws DomainError EmpiricalPrior(; fill_limit = 2)
    # ZERO IS NOT A VALUE. `nothing` already means that no fill passes in silence, so a `0`
    # that also meant it would be a second spelling of one answer.
    @test_throws DomainError EmpiricalPrior(; fill_limit = 0)
    @test_throws DomainError EmpiricalPrior(; fill_limit = 0.0)
    # The closed upper end is reachable, and it accepts the whole matrix.
    @test EmpiricalPrior(; fill_limit = 1).fill_limit == 1
    @test EmpiricalPrior(; fill_limit = 1.0).fill_limit == 1.0

    # The field rides along a nested prior through `factory`, so a caller who buries an
    # `EmpiricalPrior` inside another prior still sets the share in one place. It survives a
    # view too, because a share is not per-asset configuration.
    inner = EmpiricalPrior(; me = me, ce = ce, fill_limit = 0.2)
    @test PO.factory(inner).fill_limit == 0.2
    @test PO.factory(FactorPrior(; pe = inner)).pe.fill_limit == 0.2
    @test PO.factory(HighOrderPriorEstimator(; pe = inner)).pe.fill_limit == 0.2
    @test PO.port_opt_view(inner, [1, 2]).fill_limit == 0.2

    # THE GLOBAL IS GONE. Nothing in the package answers to the scoped config that preceded
    # the field, and no preference key seeds it.
    @test !isdefined(PO, :SCENARIO_FILL_LIMIT)
    @test !isdefined(PO, :set_scenario_fill_limit!)
    @test !isdefined(PO, :with_scenario_fill_limit)
    @test !isdefined(PO, :assert_scenario_fill_limit)
    @test !("scenario_fill_limit" in PO.PREFERENCE_KEYS)
    @test !occursin("scenario_fill_limit",
                    PO.relaxed_preferences_msg([("max_bins", 500, 900)]))
end

@testset "The filled prior reaches every consumer" begin
    rd = ReturnsResult(; nx = nx, X = Xmix, pnl = pnl_mix)
    resj = optimise(MeanRisk(; r = ConditionalValueatRisk(),
                             opt = JuMPOptimiser(; pe = pe, slv = slv)), rd)
    # The clustering states the prior as its source, so it reads the filled matrix too. A
    # clustering of the returns data meets the gap itself (ADR 0211, decision 8).
    resh = optimise(HierarchicalRiskParity(; r = ConditionalValueatRisk(),
                                           opt = HierarchicalOptimiser(; pe = pe),
                                           ser = HierarchicalSeriation(;
                                                                       cle = ClustersEstimator(;
                                                                                               x_src = PriorSource()))),
                    rd)
    # A scenario measure over a `NaN` column has no answer at all, so both solves are the
    # proof that the fill reached the model.
    @test isa(resj.retcode, PO.OptimisationSuccess)
    @test all(isfinite, resj.w)
    @test all(isfinite, resh.w)
    # The dead asset is expanded back as a zero by ADR 0115's rule, and the young one is held.
    @test iszero(resj.w[3])
    @test iszero(resh.w[3])
    @test !iszero(resj.w[4])
    @test !iszero(resh.w[4])

    # The value-level door reduces to the Investable Mask and reads the filled matrix, so it
    # equals the same measure on the filled columns by hand.
    pr = prior(pe, Xmix, nothing, pnl_mix)
    w = fill(0.25, N)
    keep = [1, 2, 4]
    r = @test_logs (:warn, r"not investable") expected_risk(ConditionalValueatRisk(), w, pr)
    @test r == expected_risk(ConditionalValueatRisk(), w[keep], pr.X[:, keep])
end

@testset "A graph reader decides a gap with its own moment estimator (#1694)" begin
    # The prior fills the gap of the young asset `d` in its own returns only. The clustering
    # reads the returns data, which keep the gap, so its `ce` decides (ADR 0211, decision 8).
    rd = ReturnsResult(; nx = nx, X = Xmix, pnl = pnl_mix)
    function hrp(; cle = ClustersEstimator(), kwargs...)
        return HierarchicalRiskParity(; r = ConditionalValueatRisk(),
                                      opt = HierarchicalOptimiser(; pe = pe, kwargs...),
                                      ser = HierarchicalSeriation(; cle = cle))
    end
    cvg_ce = PortfolioOptimisersCovariance(; ce = Covariance(; cvg = CoveragePolicy()))
    # The announcement of the reduction names `c` alone: the warning of the graph reader names
    # `d` with its own cause, and the prior prices `d` (#2710).
    left_c = (:info, r"left the investable universe.*: \[\"c\"\]\.")

    # A plain clustering leaves `d` out of the Investable Mask at the entry of the head, and
    # names it with the two remedies and with its cost.
    plain = (:warn,
             r"plain moment estimator, and the rows that it reads hold a gap for 1 asset\(s\) that the prior kept: \[\"d\"\].*liquidation charge.*`CoveragePolicy`.*`x_src = PriorSource\(\)`")
    res = @test_logs left_c plain optimise(hrp(), rd)
    @test res.imsk == BitVector([1, 1, 0, 0])
    @test iszero(res.w[4])
    @test isapprox(sum(res.w), 1)
    # Under `strict` the head refuses the gap.
    @test_throws IsNonFiniteError optimise(hrp(; strict = true), rd)

    # A mask-aware clustering reads the observed cells, and the prior source reads the
    # filled matrix. Both keep `d`, and only the dead asset departs.
    aware = @test_logs left_c optimise(hrp(; cle = ClustersEstimator(; ce = cvg_ce)), rd)
    @test aware.imsk == BitVector([1, 1, 0, 1])
    @test aware.w[4] > 0
    filled = @test_logs left_c optimise(hrp(;
                                            cle = ClustersEstimator(;
                                                                    x_src = PriorSource())),
                                        rd)
    @test filled.imsk == aware.imsk
    @test filled.w[4] > 0

    # The JuMP head narrows on its phylogeny estimator as the hierarchical head does.
    mr = MeanRisk(;
                  opt = JuMPOptimiser(; pe = pe, slv = slv,
                                      ple = SemiDefinitePhylogenyEstimator()))
    resj = @test_logs left_c plain match_mode = :any optimise(mr, rd)
    @test resj.imsk == BitVector([1, 1, 0, 0])
    @test iszero(resj.w[4])

    # Every asset that the prior kept holds a gap, so the plain clustering leaves none.
    Xall = copy(X0)
    amsk_all = trues(T, N)
    for k in 1:N
        Xall[k, k] = NaN
        amsk_all[k, k] = false
    end
    rd_all = ReturnsResult(; nx = nx, X = Xall, pnl = make_panel(amsk_all))
    @test isnothing(PO.investable_mask(prior(pe, rd_all)))
    # The window covers no asset, so the solve states no universe and fails.
    res_all = optimise(hrp(), rd_all)
    @test isa(res_all.retcode, OptimisationFailure)
    @test all(isnan, res_all.w)

    # A direct call has no entry of a fit, so it refuses the gap and names the remedies.
    pr = prior(pe, rd)
    pr3 = PO.port_opt_view(pr, [1, 2, 4])
    rd3 = PO.port_opt_view(rd, [1, 2, 4])
    @test_throws IsNonFiniteError clusterise(ClustersEstimator(), pr3; rd = rd3)
    @test_throws "x_src = PriorSource()" clusterise(ClustersEstimator(), pr3; rd = rd3)
    @test isa(clusterise(ClustersEstimator(; x_src = PriorSource()), pr3; rd = rd3),
              PO.AbstractClusteringResult)
    @test isa(clusterise(ClustersEstimator(; ce = cvg_ce), pr3; rd = rd3),
              PO.AbstractClusteringResult)

    # A `ce` is mask-aware when a policy sits anywhere in its tree, so the wrapper reads the
    # gapped sample as the `Covariance` inside it does.
    X3 = Xmix[:, [1, 2, 4]]
    @test isnan(PO.gap_fill_value(cvg_ce))
    @test iszero(PO.gap_fill_value(PortfolioOptimisersCovariance()))
    @test cor(cvg_ce, X3) == cor(Covariance(; cvg = CoveragePolicy()), X3)

    # The readers that the heads hold, one method each.
    @test !PO.plain_graph_reader(nothing)
    @test PO.plain_graph_reader(ClustersEstimator())
    @test !PO.plain_graph_reader(ClustersEstimator(; ce = cvg_ce))
    @test !PO.plain_graph_reader(ClustersEstimator(; ce = ExpWeightedCovariance()))
    # A window reads no cell, so its `ce` decides. The direct call then reads the gap.
    win_ce = WindowedCovariance(; ce = cvg_ce, window = size(X3, 1))
    @test !PO.plain_graph_reader(ClustersEstimator(; ce = win_ce))
    @test PO.plain_graph_reader(ClustersEstimator(; ce = WindowedCovariance()))
    @test isa(clusterise(ClustersEstimator(; ce = win_ce), pr3; rd = rd3),
              PO.AbstractClusteringResult)
    @test isapprox(cor(win_ce, X3), cor(cvg_ce, X3); nans = true, rtol = 1e-10)
    @test !PO.plain_graph_reader(ClustersEstimator(; de = FeatureDistance()))
    @test PO.plain_graph_reader(NetworkClustersEstimator())
    @test !PO.plain_graph_reader(SemiDefinitePhylogenyEstimator(;
                                                                pl = NetworkEstimator(;
                                                                                      ce = cvg_ce)))
    @test PO.plain_graph_reader((nothing, [CentralityConstraint()]))
end

@testset "A fit drops an asset that its distance reader refuses (#2015)" begin
    # The prior keeps the young asset `d`, which holds 30 of the 60 observations. The reader's
    # own policy asks for 60 %, so its correlation has a NaN row for `d`. The fit learns of it
    # from the distance matrix it builds, drops `d`, and fits again from the same prior.
    rd = ReturnsResult(; nx = nx, X = Xmix, pnl = pnl_mix)
    sce = PortfolioOptimisersCovariance(;
                                        ce = Covariance(;
                                                        cvg = CoveragePolicy(;
                                                                             min_coverage = 0.6)))
    cle = ClustersEstimator(; ce = sce)
    nte = NetworkEstimator(; ce = sce)
    hopt(s) = HierarchicalOptimiser(; pe = pe, strict = s)
    hser = HierarchicalSeriation(; cle = cle)
    jopt(s; kwargs...) = JuMPOptimiser(; pe = pe, slv = slv, strict = s, kwargs...)
    heads = [s -> HierarchicalRiskParity(; opt = hopt(s), ser = hser),
             s -> HierarchicalRiskParity(; r = [Variance(), ConditionalValueatRisk()],
                                         opt = hopt(s), ser = hser),
             s -> HierarchicalEqualRiskContribution(; opt = hopt(s), cle = cle),
             s -> SchurComplementHierarchicalRiskParity(; opt = hopt(s), ser = hser),
             s -> SchurComplementHierarchicalRiskParity(;
                                                        params = [SchurComplementParameters(),
                                                                  SchurComplementParameters(;
                                                                                            gamma = 0.2)],
                                                        opt = hopt(s), ser = hser),
             s -> NestedClustered(; pe = pe, cle = cle, strict = s,
                                  opti = MeanRisk(; opt = JuMPOptimiser(; slv = slv)),
                                  opto = MeanRisk(; opt = JuMPOptimiser(; slv = slv))),
             s -> MeanRisk(;
                           opt = jopt(s; ple = SemiDefinitePhylogenyEstimator(; pl = nte))),
             s -> MeanRisk(;
                           opt = jopt(s;
                                      cte = CentralityConstraint(;
                                                                 A = CentralityEstimator(;
                                                                                         pl = nte),
                                                                 B = MinimumValue(),
                                                                 comp = <=)))]
    refused = (:warn,
               r"distance reader of this optimiser cannot estimate the correlation of 1 asset\(s\) that the prior kept: \[\"d\"\].*`x_src = PriorSource\(\)`")
    for h in heads
        res = @test_logs refused match_mode = :any optimise(h(false), rd)
        # The fit again after the refusal names no asset a second time: the prior left `c`
        # out, and the warning alone names `d`, which the prior prices (#2710).
        logs, _ = Test.collect_test_logs() do
            return optimise(h(false), rd)
        end
        departed = filter(m -> occursin("left the investable universe", m),
                          [string(l.message) for l in logs])
        @test length(departed) == 1
        @test occursin(r": \[\"c\"\]\.", only(departed))
        @test res.imsk == BitVector([1, 1, 0, 0])
        w = res.w isa AbstractVector{<:Number} ? res.w : res.w[1]
        @test iszero(w[3]) && iszero(w[4])
        @test isapprox(sum(w), 1)
        # Under `strict` the fit refuses the asset.
        @test_throws IsNonFiniteError optimise(h(true), rd)
    end
    # The fit again equals the problem reduced to `a` and `b` by hand.
    pr = prior(pe, rd)
    hrp = HierarchicalRiskParity(; opt = hopt(false), ser = hser)
    res = @test_logs refused match_mode = :any optimise(hrp, rd)
    resk = optimise(HierarchicalRiskParity(;
                                           opt = HierarchicalOptimiser(;
                                                                       pe = PO.port_opt_view(pr,
                                                                                             [1,
                                                                                              2])),
                                           ser = hser), PO.port_opt_view(rd, [1, 2]))
    @test res.w[[1, 2]] == resk.w
    # A direct call has no fit to drop the asset from, so each verb refuses it and names the
    # column of `d` in the matrix that it read.
    Xd = Xmix[:, [1, 2, 4]]
    for f in (() -> clusterise(cle, Xd),
              () -> clusterise(ClustersEstimator(; ce = sce, alg = DBHT()), Xd),
              () -> clusterise(ClustersEstimator(; ce = sce, alg = KMeansAlgorithm()), Xd),
              () -> phylogeny_matrix(nte, Xd),
              () -> phylogeny_matrix(NetworkEstimator(; ce = sce,
                                                      graph = MaximumDistanceSimilarity()), Xd),
              () -> centrality_vector(CentralityEstimator(;
                                                          pl = NetworkEstimator(; ce = sce,
                                                                                graph = MaximumDistanceSimilarity()),
                                                          ct = ClosenessCentrality()), Xd),
              () -> clusterise(NetworkClustersEstimator(; nte = nte), Xd),
              () -> clusterise(NetworkClustersEstimator(;
                                                        nte = NetworkEstimator(; ce = sce,
                                                                               graph = MaximumDistanceSimilarity())),
                               Xd))
        err = try
            f()
        catch e
            e
        end
        @test err isa DistanceReaderRefusalError
        @test err.idx == [3]
    end
    @test isa(clusterise(cle, Xmix[:, [1, 2, 3]]), Clusters)
    # The fit catches the refusal alone. Every other error reaches the caller.
    @test PO.distance_reader_call(clusterise, cle, Xd) isa DistanceReaderRefusalError
    @test_throws ArgumentError PO.distance_reader_call(x -> throw(ArgumentError("other")),
                                                       1)
    # Two assets that share no observation are an undetermined pair: each has a variance, the
    # pair has no correlation, and no peel removes it. A dendrogram refuses that cell.
    Xp = copy(X0[:, 1:3])
    Xp[1:30, 1] .= NaN
    Xp[31:end, 2] .= NaN
    cep = Covariance(; cvg = CoveragePolicy(; min_coverage = 0.4, peel = nothing))
    @test_throws r"share too few observations.*D\[2, 1\] => NaN"s clusterise(ClustersEstimator(;
                                                                                               ce = cep),
                                                                             Xp)
end

@testset "A clustering refuses a NaN pair by name, and a zero variance is one cause (R44 of #1817)" begin
    # k-means gave the NaN of an undetermined pair to `Clustering.kmeans`, which refused it as
    # a weight and named neither the cell nor the cause.
    Xp = copy(X0[:, 1:3])
    Xp[1:30, 1] .= NaN
    Xp[31:end, 2] .= NaN
    cep = Covariance(; cvg = CoveragePolicy(; min_coverage = 0.4, peel = nothing))
    @test_throws r"a k-means partition has no place for a NaN distance.*D\[2, 1\] => NaN"s clusterise(ClustersEstimator(;
                                                                                                                        ce = cep,
                                                                                                                        alg = KMeansAlgorithm()),
                                                                                                      Xp)
    # An asset with zero variance has a correlation of 0 / 0 with every asset, itself included
    # (#2029). Its diagonal entry is NaN, so it is a refused row, and each clustering raises
    # the refusal that a fit catches.
    Xz = copy(X0)
    Xz[:, 3] .= 0.0
    S, D = cor_and_dist(Distance(), Covariance(), Xz)
    @test isnan(S[3, 3]) && isnan(D[3, 3])
    @test all(isnan, D[3, [1, 2, 4]])
    for alg in (HierarchicalClusteringAlgorithm(), KMeansAlgorithm())
        err = try
            clusterise(ClustersEstimator(; ce = Covariance(), alg = alg), Xz)
        catch e
            e
        end
        @test err isa DistanceReaderRefusalError && err.idx == [3]
    end
    # The refusal of a row names both causes and the readers that drop it.
    err = try
        PO.assert_distance_reader_rows([NaN 0.0; 0.0 0.0])
    catch e
        e
    end
    @test err isa DistanceReaderRefusalError && err.idx == [1] && err.N == 2
    @test occursin("Every other caller receives this error", err.msg)
    @test occursin("zero variance", err.msg)
end

@testset "A fit drops an asset with zero variance (#2029)" begin
    # Cash at a zero return is a constant column. The prior keeps it, and its correlation is
    # 0 / 0 at every asset, itself included. So the default reader of each head gives it a
    # NaN row, its diagonal included, and the fit drops it as it drops a refused asset.
    Xc = 0.01 .* randn(StableRNG(7), 200, 5) .+ 0.0005
    Xc[:, 4] .= 0.0
    rdc = ReturnsResult(; nx = ["a", "b", "c", "d", "e"], X = Xc)
    pec = EmpiricalPrior()
    keepc = [1, 2, 3, 5]
    hopt(s) = HierarchicalOptimiser(; pe = pec, strict = s)
    jopt(s; kwargs...) = JuMPOptimiser(; pe = pec, slv = slv, strict = s, kwargs...)
    heads = [s -> HierarchicalRiskParity(; opt = hopt(s)),
             s -> HierarchicalRiskParity(; r = [Variance(), ConditionalValueatRisk()],
                                         opt = hopt(s)),
             s -> HierarchicalEqualRiskContribution(; opt = hopt(s)),
             s -> SchurComplementHierarchicalRiskParity(; opt = hopt(s)),
             s -> SchurComplementHierarchicalRiskParity(;
                                                        params = [SchurComplementParameters(),
                                                                  SchurComplementParameters(;
                                                                                            gamma = 0.2)],
                                                        opt = hopt(s)),
             s -> NestedClustered(; pe = pec, strict = s,
                                  opti = MeanRisk(; opt = JuMPOptimiser(; slv = slv)),
                                  opto = MeanRisk(; opt = JuMPOptimiser(; slv = slv))),
             s -> MeanRisk(;
                           opt = jopt(s;
                                      ple = SemiDefinitePhylogenyEstimator(;
                                                                           pl = NetworkEstimator()))),
             s -> MeanRisk(;
                           opt = jopt(s;
                                      cte = CentralityConstraint(;
                                                                 A = CentralityEstimator(;
                                                                                         pl = NetworkEstimator()),
                                                                 B = MinimumValue(),
                                                                 comp = <=)))]
    refused = (:warn,
               r"distance reader of this optimiser cannot estimate the correlation of 1 asset\(s\) that the prior kept: \[\"d\"\]")
    for h in heads
        res = @test_logs refused match_mode = :any optimise(h(false), rdc)
        @test res.imsk == BitVector([1, 1, 1, 0, 1])
        w = res.w isa AbstractVector{<:Number} ? res.w : res.w[1]
        @test iszero(w[4])
        @test isapprox(sum(w), 1)
        @test_throws IsNonFiniteError optimise(h(true), rdc)
    end
    # The fit again equals the problem reduced to the other assets by hand.
    prc = prior(pec, rdc)
    res = @test_logs refused match_mode = :any optimise(HierarchicalRiskParity(;
                                                                               opt = hopt(false)),
                                                        rdc)
    resk = optimise(HierarchicalRiskParity(;
                                           opt = HierarchicalOptimiser(;
                                                                       pe = PO.port_opt_view(prc,
                                                                                             keepc))),
                    PO.port_opt_view(rdc, keepc))
    @test res.w[keepc] == resk.w
    # Each estimator whose correlation of a constant is 0 / 0 gives the asset a NaN row, its
    # diagonal included, and keeps a unit diagonal for every other asset.
    for ce in (Covariance(), Covariance(; cvg = CoveragePolicy()), GeneralCovariance(),
               SpearmanCovariance(), KendallCovariance(), ExpWeightedCovariance(),
               MutualInformationCovariance(), DistanceCovariance(),
               PortfolioOptimisersCovariance(), GeodesicShrinkageCovariance())
        S = cor(ce, Xc)
        @test all(isnan, S[4, :]) && all(isnan, S[:, 4])
        @test all(i -> isapprox(S[i, i], 1), keepc)
        @test all(isfinite, S[keepc, keepc])
    end
    # An estimator that defines the dependence of a constant keeps its own values.
    @test isone(cor(GerberCovariance(), Xc)[4, 4])
    # A covariance with a zero variance becomes a correlation with the NaN row, and a
    # correlation that holds the row keeps its other rows as they are.
    sc = cov(Covariance(), Xc)
    rc = PO._as_correlation(sc)
    @test all(isnan, rc[4, :]) && isapprox(rc[keepc, keepc], cor(Xc[:, keepc]))
    rr = cor(Covariance(), Xc)
    @test isequal(PO._as_correlation(rr), rr)
    # A constant asset has no edge in a redundancy graph, so it keeps its own group.
    @test PO.redundancy_keep(CorrelationComponents(; t = 0.5), rdc, nothing, false)[4]
    @test 4 in PO.find_uncorrelated_indices(Xc; t = 0.5)
    # A standard deviation that is not finite gives the NaN diagonal too.
    m = [1.0 0.5 0.2; 0.5 Inf 0.1; 0.2 0.1 4.0]
    @test isnan(PO.cov2cor_nan!(copy(m))[2, 2])
    @test isone(PO.cov2cor_nan!(copy(m))[3, 3])
end

@testset "A constant other than zero leaves the universe too (R47 of #1817)" begin
    using CovarianceEstimation: LinearShrinkage, DiagonalUnitVariance
    # The mean of a constant can differ from it by one unit in the last place, so the variance
    # of cash at 0.0005 is about 1e-38, not zero. The Pearson correlation of its row was then
    # rounding noise, not NaN, and a hierarchical fit gave the cash the whole weight.
    keepc = [1, 2, 3, 5]
    for c in (0.0005, 0.01, 0.07)
        Xc = 0.01 .* randn(StableRNG(7), 200, 5) .+ 0.0005
        Xc[:, 4] .= c
        c == 0.0005 && @test !iszero(var(Xc[:, 4]))
        wc = AnalyticWeights(collect(eweights(200, 0.01)))
        # The plain, general, default, weighted and transposed Pearson correlations. Then the
        # mutual information: the entropy of a constant is zero, and the rounding of its mutual
        # information gave Inf in place of 0 / 0.
        for S in (cor(Covariance(), Xc), cor(GeneralCovariance(), Xc),
                  cor(PortfolioOptimisersCovariance(), Xc), cor(Covariance(; w = wc), Xc),
                  cor(Covariance(), permutedims(Xc); dims = 2),
                  cor(MutualInformationCovariance(), Xc),
                  cor(MutualInformationCovariance(; bins = 10), Xc),
                  PO.mutual_variation_info(Xc, Knuth(), true)[1])
            @test all(isnan, S[4, :]) && all(isnan, S[:, 4])
            @test all(isfinite, S[keepc, keepc])
        end
        rdc = ReturnsResult(; nx = ["a", "b", "c", "d", "e"], X = Xc)
        res = @test_logs (:warn, r"cannot estimate the correlation of 1 asset\(s\)") match_mode = :any optimise(HierarchicalRiskParity(),
                                                                                                                rdc)
        @test res.imsk == BitVector([1, 1, 1, 0, 1])
        prc = prior(EmpiricalPrior(), rdc)
        resk = optimise(HierarchicalRiskParity(;
                                               opt = HierarchicalOptimiser(;
                                                                           pe = PO.port_opt_view(prc,
                                                                                                 keepc))),
                        PO.port_opt_view(rdc, keepc))
        @test res.w[keepc] == resk.w
    end
    # A fit on a precomputed prior holds no returns data. Its reader refuses the constant asset
    # as the fit on the returns does, and the mask takes its width from the refusal.
    Xp = 0.01 .* randn(StableRNG(7), 200, 5) .+ 0.0005
    Xp[:, 4] .= 0.01
    rdp = ReturnsResult(; nx = ["a", "b", "c", "d", "e"], X = Xp)
    prp = prior(EmpiricalPrior(), rdp)
    for h in (HierarchicalRiskParity, HierarchicalEqualRiskContribution,
              SchurComplementHierarchicalRiskParity)
        res = @test_logs (:warn,
                          r"cannot estimate the correlation of 1 asset\(s\) that the prior kept: \[4\]") match_mode = :any optimise(h(;
                                                                                                                                      opt = HierarchicalOptimiser(;
                                                                                                                                                                  pe = prp)))
        @test res.imsk == BitVector([1, 1, 1, 0, 1])
        @test res.w ≈ optimise(h(), rdp).w
    end
    Xc = 0.01 .* randn(StableRNG(7), 200, 5) .+ 0.0005
    # A column that is constant on the observations of positive weight alone is constant for
    # the weighted moments, and for them alone.
    X0 = copy(Xc)
    X0[101:end, 1] .= 0.3
    w0 = AnalyticWeights([zeros(100); ones(100)])
    @test all(isnan, cor(Covariance(; w = w0), X0)[1, :])
    @test all(isfinite, cor(Covariance(), X0))
    # A shrinkage defines the dependence of a constant, so it keeps its values.
    Xc[:, 4] .= 0.0005
    ls = LinearShrinkage(DiagonalUnitVariance(), :lw)
    # The `Covariance` passes it the mean of its `me`, which is exact on a constant (#2869).
    @test isequal(cor(Covariance(; ce = ls), Xc),
                  PO.robust_cor(ls, Xc; mean = mean(SimpleExpectedReturns(), Xc)))
    @test isone(cor(Covariance(; ce = ls), Xc)[4, 4])
    # Another estimator in a `GeneralCovariance` gets the NaN diagonal of a zero variance where
    # its matrix holds a NaN.
    Xc[:, 4] .= 0.0
    S = cor(GeneralCovariance(; ce = SpearmanCovariance()), Xc)
    @test all(isnan, S[4, :]) && all(i -> isone(S[i, i]), keepc)
    # The refusal names a remedy for each cause, and a reader whose estimator defines the
    # dependence of a constant keeps the asset.
    rdc = ReturnsResult(; nx = ["a", "b", "c", "d", "e"], X = Xc)
    @test_logs (:warn, r"To keep an asset with zero variance.*GerberCovariance"s) match_mode = :any optimise(HierarchicalRiskParity(),
                                                                                                             rdc)
    reg = optimise(HierarchicalRiskParity(;
                                          ser = HierarchicalSeriation(;
                                                                      cle = ClustersEstimator(;
                                                                                              ce = GerberCovariance()))),
                   rdc)
    @test isnothing(reg.imsk) || all(reg.imsk)
end

@testset "A fit whose reader refuses every asset of a covered window fails, and its fallback runs (#2586)" begin
    # Every asset is constant, and every row is finite, so the window covers every asset and
    # the prior prices every asset, with a zero variance. The distance reader refuses each
    # one, so the fit has no asset left. Before #2586 the refusal was an IsEmptyError, which
    # the solve rethrew over a covered window, so no fallback ran.
    Xc = repeat([0.01 0.02 0.0 -0.01], 50)
    rdc = ReturnsResult(; nx = ["a", "b", "c", "d"], X = Xc)
    @test all(PO.optimiser_coverage_flags(rdc, HierarchicalRiskParity()))
    for head in (HierarchicalRiskParity, HierarchicalEqualRiskContribution)
        res = with_logger(NullLogger()) do
            return optimise(head(), rdc)
        end
        @test isa(res.retcode, OptimisationFailure)
        @test occursin("refuses every asset that the prior kept", res.retcode.res)
        @test all(isnan, res.w)
        resf = with_logger(NullLogger()) do
            return optimise(head(; fb = EqualWeighted()), rdc)
        end
        @test isa(resf.retcode, OptimisationSuccess)
        @test resf.w ≈ fill(0.25, 4)
    end
end

@testset "A programme set drops an asset that its distance reader refuses (#2028)" begin
    # The asset `e` holds the last 60 of 120 observations. The prior of the set keeps it with
    # its fill, and the reader asks for 60 %, so it refuses `e` at every step after row 60.
    rng8 = StableRNG(424242)
    T8, N8 = 120, 8
    F8 = randn(rng8, T8, 2)
    X8 = (F8 * randn(rng8, 2, N8) .+ randn(rng8, T8, N8)) ./ 100 .+ 0.0005
    X8[1:60, 5] .= NaN
    amsk8 = trues(T8, N8)
    amsk8[1:60, 5] .= false
    rd8 = ReturnsResult(; nx = string.('a':'h'), X = X8,
                        pnl = AssetPanel(; pf = nothing, amsk = amsk8, emsk = amsk8))
    pe8 = EmpiricalPrior(; me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2),
                         ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                    centring = PreCentred()),
                         fill_limit = 1)
    sce8 = PortfolioOptimisersCovariance(;
                                         ce = Covariance(;
                                                         cvg = CoveragePolicy(;
                                                                              min_coverage = 0.6)))
    nte8 = NetworkEstimator(; ce = sce8)
    plset(pe) = ProgrammeAllocationSet(; slv = slv, pe = pe,
                                       ple = SemiDefinitePhylogenyEstimator(; pl = nte8))
    ctset(pe) = ProgrammeAllocationSet(; slv = slv, pe = pe,
                                       cte = CentralityConstraint(;
                                                                  A = CentralityEstimator(;
                                                                                          pl = nte8),
                                                                  B = MinimumValue(),
                                                                  comp = <=))
    ops(set; strict = false) = OnlinePortfolioSelection(; rule = ExponentiatedGradient(),
                                                        set = set, strict = strict)
    # The warning names the set as the owner of the reader (R50 of #1817).
    refused = (:warn,
               r"distance reader of the Allocation Set cannot estimate the correlation of 1 asset\(s\) that the prior kept: \[\"e\"\]")
    for mk in (plset, ctset)
        r = @test_logs refused match_mode = :any optimise(ops(mk(pe8)), rd8)
        @test iszero(r.w[5])
        @test isapprox(sum(r.w), 1)
        # A plain prior drops `e` at the same steps for its gap, and the programme reads no
        # moment of the prior. So the fit equals the one whose prior reduced the problem.
        @test r.w == optimise(ops(mk(EmpiricalPrior())), rd8).w
        # Under the strict flag of the step, the programme refuses the asset.
        @test_throws IsNonFiniteError optimise(ops(mk(pe8); strict = true), rd8)
        # The fold step by step gives the batch weights.
        o = ops(mk(pe8))
        @test_logs refused match_mode = :any for t in 1:T8
            o = PO.partial_fit!(o, PO.port_opt_view(rd8, t:t, :))
        end
        @test optimise(o).w == r.w
    end
end

@testset "An asset that never lists takes no part in the step (#2127, #2346)" begin
    # The asset `e` has no row. The uniform start gives it 1/8, and the first row holds that
    # book. The step of every later row reads the active assets alone (ADR 0170), so the fit
    # is the one without `e`, from the uniform start and from a start with a zero at `e`.
    rng7 = StableRNG(424242)
    T7, N7 = 24, 8
    F7 = randn(rng7, T7, 2)
    X7 = (F7 * randn(rng7, 2, N7) .+ randn(rng7, T7, N7)) ./ 100 .+ 0.0005
    X7[:, 5] .= NaN
    amsk7 = trues(T7, N7)
    amsk7[:, 5] .= false
    rd7 = ReturnsResult(; nx = string.('a':'h'), X = X7,
                        pnl = AssetPanel(; pf = nothing, amsk = amsk7, emsk = amsk7))
    k7 = [1, 2, 3, 4, 6, 7, 8]
    rdk7 = ReturnsResult(; nx = string.('a':'h')[k7], X = X7[:, k7])
    pe7 = EmpiricalPrior(; me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2),
                         ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                    centring = PreCentred()),
                         fill_limit = 1)
    sce7 = PortfolioOptimisersCovariance(;
                                         ce = Covariance(;
                                                         cvg = CoveragePolicy(;
                                                                              min_coverage = 0.6)))
    set7 = ProgrammeAllocationSet(; slv = slv, pe = pe7,
                                  ple = SemiDefinitePhylogenyEstimator(;
                                                                       pl = NetworkEstimator(;
                                                                                             ce = sce7)))
    ops7(w0) = OnlinePortfolioSelection(; rule = ExponentiatedGradient(), set = set7,
                                        w0 = w0)
    held = (:warn, r"Held Step at 1")
    wk7 = (@test_logs held match_mode = :any optimise(ops7(nothing), rdk7)).w
    w7 = (@test_logs held match_mode = :any optimise(ops7(nothing), rd7)).w
    @test iszero(w7[5])
    # The step reads the active assets alone, so the parked share enters no gross return
    # (#2346). Measured: 4.9e-5, and 1.8e-7 at a solver tolerance of 1e-11. A start moved by
    # 1e-15 moves the book over the seven assets as much.
    @test isapprox(w7[k7], wk7; rtol = 0, atol = 2e-4)
    w07 = [i == 5 ? 0.0 : 1 / 7 for i in 1:N7]
    wz7 = (@test_logs held match_mode = :any optimise(ops7(w07), rd7)).w
    @test iszero(wz7[5])
    @test isapprox(wz7[k7], wk7; rtol = 0, atol = 2e-4)
end

@testset "The projection resolves its set through the entry of a bare head (#2046)" begin
    # The data of #2028. The prior of the set fills the gap of `e`, and a plain graph
    # reader of the set reads that gap. The entry drops `e` before the reader runs, as the
    # entry of a batch head does. The old projection raised the reader's IsNonFiniteError.
    rng8 = StableRNG(424242)
    T8, N8 = 120, 8
    F8 = randn(rng8, T8, 2)
    X8 = (F8 * randn(rng8, 2, N8) .+ randn(rng8, T8, N8)) ./ 100 .+ 0.0005
    X8[1:60, 5] .= NaN
    amsk8 = trues(T8, N8)
    amsk8[1:60, 5] .= false
    rd8 = ReturnsResult(; nx = string.('a':'h'), X = X8,
                        pnl = AssetPanel(; pf = nothing, amsk = amsk8, emsk = amsk8))
    pe8 = EmpiricalPrior(; me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2),
                         ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                    centring = PreCentred()),
                         fill_limit = 1)
    mk(; kw...) = ProgrammeAllocationSet(; slv = slv, pe = pe8,
                                         wb = WeightBounds(; ub = 0.5),
                                         ple = SemiDefinitePhylogenyEstimator(;
                                                                              pl = NetworkEstimator()),
                                         kw...)
    ops(set; strict = false) = OnlinePortfolioSelection(; rule = ExponentiatedGradient(),
                                                        set = set, strict = strict)
    # The warning names the set as the owner of the reader (R50 of #1817).
    gap = (:warn,
           r"a graph reader of the Allocation Set reads the returns data with a plain moment estimator, and the rows that it reads hold a gap for 1 asset\(s\) that the prior kept: \[\"e\"\]")
    r = @test_logs gap match_mode = :any optimise(ops(mk()), rd8)
    @test iszero(r.w[5])
    @test isapprox(sum(r.w), 1)
    @test_throws IsNonFiniteError optimise(ops(mk(); strict = true), rd8)
    # The fold step by step gives the batch weights.
    o = ops(mk())
    @test_logs gap match_mode = :any for t in 1:T8
        o = PO.partial_fit!(o, PO.port_opt_view(rd8, t:t, :))
    end
    @test optimise(o).w == r.w
    # At one step, the entry gives the mask, the set viewed at it and the block Result. The
    # three-argument form adds the block, and a set with `r = nothing` and `ret = nothing`
    # adds no ceiling and no floor.
    Xt = PO.port_opt_view(rd8, 1:100, :)
    function step_keys(set0)
        set = PO.resolve_allocation_set(set0, N8, false, Float64)
        imsk, setr, cbr = @test_logs gap match_mode = :any PO.resolve_projection_entry(set,
                                                                                       fill(1 /
                                                                                            N8,
                                                                                            N8),
                                                                                       Xt)
        @test imsk == BitVector([1, 1, 1, 1, 0, 1, 1, 1])
        @test length(setr.wb.ub) == 7
        # A set whose graph reader reads the rows fits no prior (#2654).
        @test PO.set_reads_prior(set0) ? size(cbr.pr.X, 2) == 7 : isnothing(cbr.pr)
        m = JuMP.Model()
        PO.set_model_scales!(m, 1, 1)
        PO.set_model_observations!(m, size(Xt.X, 1))
        JuMP.@expression(m, k, 1)
        PO.state_set!(m, Symbol(""), :w, JuMP.@variable(m, [1:count(imsk)]))
        wb, c = PO.set_allocation_set_constraints!(m, setr, cbr)
        @test c === cbr && wb === cbr.wb
        return String.(collect(keys(JuMP.object_dictionary(m))))
    end
    @test !any(k -> occursin("risk", k) || occursin("ret", k), step_keys(mk()))
    @test "variance_risk_1_ub" in
          step_keys(mk(; r = Variance(; settings = RiskMeasureSettings(; ub = 1.0))))
    # A bounded set holds no block, and resolves to itself with no mask.
    bset = BoundedAllocationSet()
    @test PO.resolve_projection_entry(bset, fill(1 / N8, N8), Xt) ===
          (nothing, bset, nothing)
    @test isnothing(PO.set_block_objective_terms!(JuMP.Model(), nothing, nothing, bset))
end

@testset "The entry of a JuMP head drops the assets that the readers of each block refuse (#2043)" begin
    # The head reads the rows 61 to 120, and the block of the set reads all 120 rows, as the
    # leader of a follow-the-leader rule does. The asset `f` is constant on the rows of the
    # head, so the reader of the head refuses it. The asset `e` holds only the rows of the
    # head, so the reader of the set, which asks for 60 %, refuses it.
    rng9 = StableRNG(20432043)
    T9, N9 = 120, 6
    X9 = 0.01 .* randn(rng9, T9, N9) .+ 0.0005
    X9[1:60, 5] .= NaN
    X9[61:end, 6] .= 0.0
    amsk9 = trues(T9, N9)
    amsk9[1:60, 5] .= false
    rd9 = ReturnsResult(; nx = string.('a':'f'), X = X9,
                        pnl = AssetPanel(; pf = nothing, amsk = amsk9, emsk = amsk9))
    rdh = PO.port_opt_view(rd9, 61:T9, :)
    pe9 = EmpiricalPrior(; me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2),
                         ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                    centring = PreCentred()),
                         fill_limit = 1)
    sce9 = PortfolioOptimisersCovariance(;
                                         ce = Covariance(;
                                                         cvg = CoveragePolicy(;
                                                                              min_coverage = 0.6)))
    cte9 = CentralityConstraint(; A = CentralityEstimator(; pl = NetworkEstimator()),
                                B = MinimumValue(), comp = <=)
    head(s) = MeanRisk(; opt = JuMPOptimiser(; slv = slv, strict = s, cte = cte9))
    # The flag `s` is the one of the online head, which the resolution ORs into the set.
    stage1(set, s = false) = PO.resolve_allocation_set(set, N9, s, Float64)
    raw9 = ProgrammeAllocationSet(; slv = slv, pe = pe9,
                                  ple = SemiDefinitePhylogenyEstimator(;
                                                                       pl = NetworkEstimator(;
                                                                                             ce = sce9)))
    set9 = stage1(raw9)
    @test !set9.strict && stage1(raw9, true).strict
    # Each warning names the owner of the reader that refused (R50 of #1817): the reader of
    # the head refuses `f`, and the reader of the set refuses `e`.
    refused(a, who = "this optimiser") = (:warn,
                                          Regex("distance reader of $who cannot estimate the correlation of 1 asset\\(s\\) that the prior kept: \\[\"$a\"\\]"))
    res = @test_logs refused("f") refused("e", "the Allocation Set") match_mode = :any optimise(head(false),
                                                                                                rdh;
                                                                                                blocks = ((set9,
                                                                                                           rd9),))
    @test res.imsk == BitVector([1, 1, 1, 1, 0, 0])
    @test iszero(res.w[5]) && iszero(res.w[6])
    @test isapprox(sum(res.w), 1)
    # The bundle holds one block Result for each block, the block of the head first. The
    # block of the head keeps the prior of its own rows. The reader of the set reads the
    # rows and no prior, so the block of the set holds none (#2654). It still reads all 120
    # rows, which is why it refuses `e`.
    cbr = res.jor.cbr
    @test length(cbr) == 2
    @test PO.owner_block(cbr) === cbr[1]
    for f in
        (:wb, :lt, :st, :lcsr, :ctr, :gcardr, :sgcardr, :smtx, :sgmtx, :slt, :sst, :sglt,
         :sgst, :tn, :plr)
        @test getproperty(res.jor, f) === getproperty(cbr[1], f)
    end
    @test size(cbr[1].rd.X, 1) == 60 && size(cbr[1].pr.X, 2) == 4
    @test isnothing(cbr[2].rd) && isnothing(cbr[2].pr)
    # The head with one block is the head of today.
    res1 = @test_logs refused("f") match_mode = :any optimise(head(false), rdh)
    @test res1.imsk == BitVector([1, 1, 1, 1, 1, 0])
    @test res1.jor.cbr isa ResolvedConstraintBlock
    # The flag of the head refuses the asset of its own reader, and the flag of the online
    # head that holds the set refuses the asset of the reader of the set.
    @test_throws IsNonFiniteError optimise(head(true), rdh; blocks = ((set9, rd9),))
    @test_throws IsNonFiniteError optimise(head(false), rdh;
                                           blocks = ((stage1(raw9, true), rd9),))
    # A plain prior of the set cannot price `e`, so `e` departs with the warning of the set
    # prior, before any reader of the set runs. The ceiling makes the set read its rows.
    rawp(s) = ProgrammeAllocationSet(; slv = slv, pe = EmpiricalPrior(), strict = s,
                                     r = Variance(;
                                                  settings = RiskMeasureSettings(;
                                                                                 ub = 1.0)))
    setp = stage1(rawp(false))
    priced = (:warn,
              r"prior of the Allocation Set cannot price 1 asset\(s\) that the programme keeps: \[\"e\"\]")
    resp = @test_logs priced match_mode = :any optimise(head(false), rdh;
                                                        blocks = ((setp, rd9),))
    @test resp.imsk == BitVector([1, 1, 1, 1, 0, 0])
    # The flag of the set itself refuses as well.
    @test stage1(rawp(true)).strict
    @test_throws IsNonFiniteError optimise(head(false), rdh;
                                           blocks = ((stage1(rawp(true)), rd9),))
    # The prior of the set that prices no asset of the head leaves no asset.
    rd2 = PO.port_opt_view(rd9, :, 1:2)
    ma = BitVector([1, 0])
    mb = BitVector([0, 1])
    @test_logs (:warn, r"\[\"a\"\]") @test_throws NoInvestableAssetError PO.allocation_set_priced_mask(ma,
                                                                                                       mb,
                                                                                                       rd2,
                                                                                                       false)
    @test (@test_logs (:warn, r"\[\"b\"\]") PO.allocation_set_priced_mask(nothing, ma, rd2,
                                                                          false)) == ma
    # A prior of the set that prices every asset that the head keeps adds no warning.
    @test PO.allocation_set_priced_mask(ma, ma, rd2, true) == ma
    # The argument refuses the asset in a direct call, with no step.
    @test_throws IsNonFiniteError PO.allocation_set_priced_mask(nothing, ma, rd2, true)
    # A set that reads no rows fits no prior, and its block resolves at the mask of the head.
    setn = stage1(ProgrammeAllocationSet(; slv = slv,
                                         wb = WeightBounds(; lb = 0, ub = 0.5)))
    resn = @test_logs refused("f") match_mode = :any optimise(head(false), rdh;
                                                              blocks = ((setn, rd9),))
    @test resn.imsk == BitVector([1, 1, 1, 1, 1, 0])
    @test isnothing(resn.jor.cbr[2].pr) && length(resn.jor.cbr[2].wb.ub) == 5
    # The entry of a sub-problem holds the set and the rows viewed at the mask, and the
    # prior of the block, so it fits no prior again and resolves to the same block.
    steps = PO.constraint_block_steps(((set9, rd9),), res.jor)
    s1, Xs, ps = only(steps)
    @test ps === cbr[2].pr && size(Xs.X, 2) == 4
    @test PO.fit_allocation_set_block(only(steps)) === only(steps)
    @test isnothing(PO.allocation_set_entry_mask(nothing, only(steps)))
    @test PO.resolve_allocation_set_block(only(steps), nothing).plr == cbr[2].plr
    @test PO.constraint_block_steps((), res1.jor) === ()
    # A sub-problem of `NearOptimalCentring` reads the reduced blocks.
    noc = NearOptimalCentring(; opt = JuMPOptimiser(; slv = slv, cte = cte9))
    resc = @test_logs refused("f") refused("e", "the Allocation Set") match_mode = :any optimise(noc,
                                                                                                 rdh;
                                                                                                 blocks = ((set9,
                                                                                                            rd9),))
    @test resc.imsk == BitVector([1, 1, 1, 1, 0, 0])
    @test iszero(resc.w[5]) && iszero(resc.w[6])
    # The prior of a cut replaces the prior of the block of the head alone.
    jor = PO.set_result_prior(res.jor, identity)
    @test jor.cbr[1].pr === res.jor.pr && jor.cbr[2] === cbr[2]
end

@testset "A leader re-solve drops an asset that a reader of its programme set refuses (#2030)" begin
    # The data of #2028. The held optimiser takes the prior of the set, so its prior keeps
    # `e`, and the reader of the set asks for 60 %. The old leader raised the reader's
    # DistanceReaderRefusalError, because the set entered the model of the head after the
    # entry of the head had fixed its mask.
    rng8 = StableRNG(424242)
    T8, N8 = 120, 8
    F8 = randn(rng8, T8, 2)
    X8 = (F8 * randn(rng8, 2, N8) .+ randn(rng8, T8, N8)) ./ 100 .+ 0.0005
    X8[1:60, 5] .= NaN
    amsk8 = trues(T8, N8)
    amsk8[1:60, 5] .= false
    rd8 = ReturnsResult(; nx = string.('a':'h'), X = X8,
                        pnl = AssetPanel(; pf = nothing, amsk = amsk8, emsk = amsk8))
    pe8 = EmpiricalPrior(; me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2),
                         ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                    centring = PreCentred()),
                         fill_limit = 1)
    cvg(c) = PortfolioOptimisersCovariance(;
                                           ce = Covariance(;
                                                           cvg = CoveragePolicy(;
                                                                                min_coverage = c)))
    plc(c) = SemiDefinitePhylogenyEstimator(; pl = NetworkEstimator(; ce = cvg(c)))
    set8 = ProgrammeAllocationSet(; slv = slv, pe = pe8, ple = plc(0.6))
    jopt(; kw...) = JuMPOptimiser(; pe = pe8, slv = slv, kw...)
    ops(opt; strict = false) = OnlinePortfolioSelection(;
                                                        rule = FollowTheLeader(; opt = opt),
                                                        set = set8, strict = strict)
    # Each warning names the owner of the reader that refused (R50 of #1817).
    refused(a, who = "the Allocation Set") = (:warn,
                                              Regex("distance reader of $who cannot estimate the correlation of 1 asset\\(s\\) that the prior kept: \\[\"$a\"\\]"))
    for opt in (MeanRisk(; opt = jopt()), RiskBudgeting(; opt = jopt()))
        r = @test_logs refused("e") match_mode = :any optimise(ops(opt), rd8)
        @test iszero(r.w[5])
        @test isapprox(sum(r.w), 1)
        # Under the strict flag of the step, the leader refuses the asset.
        @test_throws IsNonFiniteError optimise(ops(opt; strict = true), rd8)
        # The fold step by step gives the batch weights.
        o = ops(opt)
        @test_logs refused("e") match_mode = :any for t in 1:T8
            o = PO.partial_fit!(o, PO.port_opt_view(rd8, t:t, :))
        end
        @test optimise(o).w == r.w
    end
    # The asset `d` is constant, so the reader of the head refuses it for its zero variance.
    # That reader asks for 10 %, so it keeps `e` at every step after row 66. The reader of the
    # set refuses `e` at those steps, and each warning names its owner. Both assets depart.
    X9 = copy(X8)
    X9[:, 4] .= 0.0005
    rd9 = ReturnsResult(; nx = string.('a':'h'), X = X9,
                        pnl = AssetPanel(; pf = nothing, amsk = amsk8, emsk = amsk8))
    r9 = @test_logs refused("d", "this optimiser") refused("e") match_mode = :any optimise(ops(MeanRisk(;
                                                                                                        opt = jopt(;
                                                                                                                   ple = plc(0.1)))),
                                                                                           rd9)
    @test iszero(r9.w[4]) && iszero(r9.w[5])
    @test isapprox(sum(r9.w), 1)
end

# The panel for a window of `t` observations over `N2` assets, so an expanding walk-forward can
# be driven a fold at a time without the cross-validation machinery in the way: a fold's fit is
# exactly this call.
function window_panel(amsk, t)
    return AssetPanel(;
                      pf = [NumericPanelField(; name = "mcap",
                                              vals = ones(t, size(amsk, 2)))],
                      amsk = view(amsk, 1:t, :), emsk = view(amsk, 1:t, :))
end

@testset "The share the notice tests is the worst column's own, not the matrix's" begin
    # THE CASE THE MATRIX-WIDE DENOMINATOR IS BLIND TO. One asset of twenty is seven-tenths
    # invented, and that is thirty-five thousandths of the matrix -- under any limit a caller
    # would set. The per-asset denominator gives one number with one meaning whatever the
    # width of the panel.
    rngw = StableRNG(24680)
    Tw, Nw = 100, 20
    Xw = randn(rngw, Tw, Nw) ./ 100 .+ 0.0005
    Xw[1:70, 1] .= NaN
    amsk_w = trues(Tw, Nw)
    amsk_w[1:70, 1] .= false
    pnl_w = window_panel(amsk_w, Tw)

    @test 70 / length(Xw) == 0.035
    @test 70 / Tw == 0.7

    # A 5% limit passes the matrix-wide share and fails the column's own, so it warns.
    wide = EmpiricalPrior(; me = me, ce = ce, fill_limit = 0.05)
    @test_logs (:warn, r"Assets \[1\]") prior(wide, Xw, nothing, pnl_w)
    @test_logs (:warn, r"The worst column is asset 1, 0\.7 of whose own observations") prior(wide,
                                                                                             Xw,
                                                                                             nothing,
                                                                                             pnl_w)
    @test_logs (:warn, r"the whole matrix is 0\.035 invented") prior(wide, Xw, nothing,
                                                                     pnl_w)
    # Only a limit above the COLUMN'S share buys silence.
    @test_logs prior(EmpiricalPrior(; me = me, ce = ce, fill_limit = 0.75), Xw, nothing,
                     pnl_w)
    @test_logs (:warn, r"Assets \[1\]") prior(EmpiricalPrior(; me = me, ce = ce,
                                                             fill_limit = 0.65), Xw,
                                              nothing, pnl_w)
end

@testset "The dilution identity a scenario measure reads" begin
    # THE COST OF THE FILL IS EXACT, and the invented zeros are not the reason a reader might
    # expect: they do not enter the tail, they inflate the denominator. For an admitted column
    # of coverage `c` whose asset carries at least `floor(alpha * T) + 1` losses, the measure at
    # level `alpha` over the FILLED column equals the measure at level `alpha / c` over that
    # column's OBSERVED rows -- to the last bit, because `alpha * T` and `(alpha / c) * (c * T)`
    # are the same count, the same order statistic and the same denominator.
    #
    # The shares are exact binary fractions so that the two `floor(Int, alpha * T)` agree
    # without a rounding argument. ADR 0118's own illustration is the same statement at
    # `c = 0.3`, where a 5% CVaR is a 16.7% CVaR.
    rngd = StableRNG(13579)
    Td, Nd = 64, 3
    Xd = randn(rngd, Td, Nd) ./ 100
    Xd[1:32, 2] .= NaN
    amsk_d = trues(Td, Nd)
    amsk_d[1:32, 2] .= false
    pnl_d = window_panel(amsk_d, Td)

    c = 0.5
    alpha = 0.0625
    @test alpha * Td == 4.0
    @test (alpha / c) * (c * Td) == 4.0

    prd = @test_logs prior(EmpiricalPrior(; me = me, ce = ce, fill_limit = 1), Xd, nothing,
                           pnl_d)
    @test isnothing(PO.investable_mask(prd))
    @test all(iszero, view(prd.X, 1:32, 2))
    observed = Xd[33:Td, 2]
    # The column carries more than the five losses the identity needs: the four of the tail
    # and the boundary loss, which the tail takes at zero weight.
    @test count(<(0), observed) >= floor(Int, alpha * Td) + 1

    filled_col = reshape(prd.X[:, 2], :, 1)
    obs_col = reshape(observed, :, 1)
    @test expected_risk(ConditionalValueatRisk(; alpha = alpha), [1.0], filled_col) ==
          expected_risk(ConditionalValueatRisk(; alpha = alpha / c), [1.0], obs_col)
    # And the naive reading -- the same level over the observed rows -- is a different number,
    # which is what makes the identity worth stating.
    @test expected_risk(ConditionalValueatRisk(; alpha = alpha), [1.0], filled_col) !=
          expected_risk(ConditionalValueatRisk(; alpha = alpha), [1.0], obs_col)
end

@testset "The notice's truth table, and the limit that derives" begin
    cvgp = CoveragePolicy(; min_coverage = 0.1)
    me_p = SimpleExpectedReturns(; cvg = cvgp)
    ce_p = Covariance(; cvg = cvgp)

    # THE FLOOR IS READ OFF THE ARMS, and the binding one is the maximum, because admission is
    # their conjunction and both arms read the same per-asset count.
    @test PO.coverage_floor(EmpiricalPrior(; me = me_p, ce = ce_p)) == 0.1
    @test PO.coverage_floor(EmpiricalPrior(; me = me_p)) == 0.1
    @test PO.coverage_floor(EmpiricalPrior(; ce = ce_p)) == 0.1
    @test PO.coverage_floor(EmpiricalPrior(; me = me_p,
                                           ce = Covariance(;
                                                           cvg = CoveragePolicy(;
                                                                                min_coverage = 0.4)))) ==
          0.4
    # A policy inside the default wrapper is still the estimator's own floor.
    @test PO.coverage_floor(EmpiricalPrior(;
                                           ce = PortfolioOptimisersCovariance(; ce = ce_p))) ==
          0.1
    # No arm states one, so there is no floor -- not a floor of zero.
    @test isnothing(PO.coverage_floor(EmpiricalPrior()))
    @test isnothing(PO.coverage_floor(EmpiricalPrior(; me = me, ce = ce)))
    # The verb reads the policy off a carrier and off the policy itself, and answers `nothing`
    # for an arm that carries none.
    @test PO.coverage_floor(cvgp) == 0.1
    @test isnothing(PO.coverage_floor(nothing))
    @test PO.coverage_floor(SimpleVariance(; cvg = cvgp)) == 0.1
    @test isnothing(PO.coverage_floor(SimpleVariance()))
    @test isnothing(PO.coverage_floor(SimpleExpectedReturns()))
    @test isnothing(PO.coverage_floor(Covariance()))

    # `nothing` DERIVES `1 - min_coverage` where a floor is stated, and keeps its original
    # meaning where none is.
    @test PO.resolve_fill_limit(nothing, 0.1) ≈ 0.9
    @test isnothing(PO.resolve_fill_limit(nothing, nothing))
    @test PO.resolve_fill_limit(0.5, nothing) == 0.5
    @test PO.resolve_fill_limit(0.9, 0.1) == 0.9

    # ROW 1. No policy and `fill_limit = nothing` names every fill: the exponentially weighted
    # family is mask-aware without a policy, gating on `min_obs`, a count.
    @test_logs (:warn, r"Assets \[4\]") prior(pe0, Xmix, nothing, pnl_mix)
    @test_logs (:warn, r"`fill_limit = nothing`") prior(pe0, Xhol, nothing, pnl_full)

    # ROW 2. A policy and `fill_limit = nothing` names NONE, on every fold of an expanding
    # walk-forward over a panel with a listing and a delisting. The derived limit cannot fire:
    # an admitted column satisfies it by construction.
    pe_p = EmpiricalPrior(; me = me_p, ce = ce_p)
    filled_any = false
    for t in 10:5:T
        pnl_t = window_panel(amsk_mix, t)
        prt = @test_logs prior(pe_p, Xmix[1:t, :], nothing, pnl_t)
        filled_any |= any(iszero, view(prt.X, :, 4))
    end
    # The silence is not vacuous: at least one fold actually filled a column.
    @test filled_any
    pnl_40 = window_panel(amsk_mix, 40)
    pr40 = @test_logs prior(pe_p, Xmix[1:40, :], nothing, pnl_40)
    # Every asset is admitted at this window -- asset 3 still quotes, and asset 4 clears the
    # floor at 10/40 -- so the mask is the all-investable `nothing`.
    @test isnothing(PO.investable_mask(pr40))
    @test count(iszero, view(pr40.X, :, 4)) == 30
    @test 30 / 40 == 0.75

    # ROW 3. An explicit limit LOOSER than admission refuses at the fit, because nothing that
    # reaches the fill could trip it. It refuses whether or not this window has a gap: the
    # configuration is dead by construction, not by data.
    dead = EmpiricalPrior(; me = me_p, ce = ce_p, fill_limit = 0.95)
    @test_throws DomainError prior(dead, Xmix[1:40, :], nothing, pnl_40)
    @test_throws DomainError prior(dead, X0, nothing, pnl_full)
    @test_throws DomainError prior(EmpiricalPrior(; me = me_p, ce = ce_p, horizon = 5,
                                                  fill_limit = 0.95), X0, nothing, pnl_full)
    # The boundary is closed: exactly `1 - min_coverage` is admissible.
    @test_logs prior(EmpiricalPrior(; me = me_p, ce = ce_p, fill_limit = 0.9),
                     Xmix[1:40, :], nothing, pnl_40)
    # A TIGHTER value is the one configuration the derivation cannot express: admit broadly and
    # be told anyway.
    @test_logs (:warn, r"Assets \[4\]") prior(EmpiricalPrior(; me = me_p, ce = ce_p,
                                                             fill_limit = 0.5),
                                              Xmix[1:40, :], nothing, pnl_40)

    # ROW 4. `strict` refuses any fill under either configuration, whatever the limit derives.
    @test_throws ArgumentError prior(pe_p, Xmix[1:40, :], nothing, pnl_40; strict = true)
    @test_throws ArgumentError prior(EmpiricalPrior(; me = me_p, ce = ce_p,
                                                    fill_limit = 0.9), Xmix[1:40, :],
                                     nothing, pnl_40; strict = true)
    @test_throws ArgumentError prior(pe0, Xmix, nothing, pnl_mix; strict = true)
    # A fold with nothing to fill is silent under `strict` too.
    @test_logs prior(pe_p, X0, nothing, pnl_full; strict = true)
end

@testset "A coverage share and a fill limit are exact at the floor" begin
    # `1 - 0.8` rounds to a number below `0.2`, and `6 / 10` in `Float64` is below `0.6f0`. A
    # threshold that a caller states with two decimals keeps the count of observations that it
    # names, and one observation less is past it.
    lit(::Type{BigFloat}, c) = parse(BigFloat, "0." * lpad(c, 2, '0'))
    lit(::Type{Rational{Int}}, c) = c // 100
    lit(::Type{T}, c) where {T <: AbstractFloat} = T(c / 100)
    Ts = (Float32, Float64, BigFloat, Rational{Int})
    admitted(f, k) = PO.admits(DecayCoverage(), PO.count_share(k, 100, f), true, 0, f)
    invented(l, k) = PO.count_share(k, 100, l) > l
    function accepted(l, f)
        try
            return PO.resolve_fill_limit(l, f) === l
        catch e
            isa(e, DomainError) || rethrow()
            return false
        end
    end
    for F in Ts
        @test all(c -> admitted(lit(F, c), c) && !admitted(lit(F, c), c - 1), 1:99)
        derived(c) = PO.resolve_fill_limit(nothing, lit(F, c))
        @test all(c -> !invented(derived(c), 100 - c) && invented(derived(c), 101 - c),
                  1:99)
        for L in Ts
            @test all(c -> accepted(lit(L, 100 - c), lit(F, c)), 1:99)
            @test !any(c -> accepted(lit(L, 101 - c), lit(F, c)), 2:99)
        end
    end
    @test PO.resolve_fill_limit(nothing, 0) == 1
    @test PO.resolve_fill_limit(nothing, 1) == 0
    @test PO.count_share(6, 10, 0.6f0) === 0.6f0
    @test PO.count_share(6, 10, 0.6) === 0.6
    # The binding floor of two arms keeps its own type.
    @test PO.coverage_floor(0.6f0, 0.6) === 0.6f0
    @test PO.coverage_floor(0.6, 0.6f0) === 0.6f0
    @test PO.coverage_floor(0.4f0, 0.6) === 0.6
    @test PO.coverage_floor(0.6, 0.4f0) === 0.6

    # At the fit: ten rows, and the last asset lists at row `11 - k`, so it has `k` rows.
    n = 10
    X = randn(StableRNG(3_143), n, 3) ./ 100
    function late(k)
        A = copy(X)
        A[1:(n - k), 3] .= NaN
        msk = trues(n, 3)
        msk[1:(n - k), 3] .= false
        return A, window_panel(msk, n)
    end
    function fit(k, me_floor, ce_floor = me_floor; kw...)
        A, pnl = late(k)
        me = SimpleExpectedReturns(; cvg = CoveragePolicy(; min_coverage = me_floor))
        ce = Covariance(; cvg = CoveragePolicy(; min_coverage = ce_floor))
        return prior(EmpiricalPrior(; me = me, ce = ce, kw...), A, nothing, pnl)
    end
    for floor in (0.8, 0.6f0, 0.8f0, big"0.8")
        k = round(Int, 10 * floor)
        # At the floor the asset is admitted, and the fill gives no message. With a row less it
        # is not admitted.
        pr = @test_logs fit(k, floor)
        @test isnothing(PO.investable_mask(pr))
        @test PO.investable_mask(@test_logs fit(k - 1, floor)) == [true, true, false]
    end
    # Two arms that state one floor in two types.
    @test isnothing(PO.investable_mask(@test_logs fit(6, 0.6f0, 0.6)))
    # A limit equal to the complement of the floor is accepted, and a looser one is refused.
    @test isnothing(PO.investable_mask(@test_logs fit(8, 0.8; fill_limit = 0.2)))
    @test_throws DomainError fit(8, 0.8; fill_limit = 0.21)
    # A tighter limit is silent at its own share, and warns one row past it.
    @test_logs fit(7, 0.5; fill_limit = 0.3f0)
    @test_logs (:warn, r"Assets \[3\]") fit(6, 0.5; fill_limit = 0.3f0)

    # The variance of one series reads the same rule, with and without observation weights.
    # Exponential weights have no bias correction.
    for w in (nothing, eweights(n, 0.1))
        ve = SimpleVariance(; w = w, corrected = false,
                            cvg = CoveragePolicy(; min_coverage = 0.6f0))
        @test isfinite(var(ve, late(6)[1][:, 3]))
        @test isnan(var(ve, late(5)[1][:, 3]))
    end
end
