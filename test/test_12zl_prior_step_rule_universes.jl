#=
`FoldOnStep()` over a universe that changes (#3074).

Late listings, delistings, relistings and holidays change the state of an asset inside a step, at
the edge of a step, or in a step of one observation. After each step, the call with no data equals
the batch fit over the rows so far.
=#
using PortfolioOptimisers, Dates, LinearAlgebra, StableRNGs, Test
include(joinpath(@__DIR__, "test06c_setup.jl"))

@testset "FoldOnStep over a universe that changes (#3074)" begin
    PO = PortfolioOptimisers
    T, N = 120, 12
    cuts = (1:100, 101:117, 118:118, 119:T)
    base = synthetic_asset_panel(; n_assets = N, n_observations = T, n_industries = 3,
                                 rng = StableRNG(3_063), late_listing_proba = 0.0,
                                 delisting_proba = 0.0, missing_ratio = 0.0).rd
    m = 0.004 .* randn(StableRNG(3_064), T)
    ts = collect(Date(2024, 1, 1):Day(1):(Date(2024, 1, 1) + Day(T - 1)))
    X = base.X .+ m
    # The function edits the active mask and the returns. The estimation mask leaves out each
    # gap, and one asset more for a part of the stream.
    function universe(edit!)
        A, Y = trues(T, N), copy(X)
        edit!(A, Y)
        Y[.!A] .= NaN
        E = A .& isfinite.(Y)
        E[1:30, 4] .= false
        return (; X = Y, amsk = A, emsk = E)
    end
    function late!(A, _)
        A[1:15, 2] .= false
        A[1:104, 3] .= false
        return nothing
    end
    # A delisting inside a step, at the edge of a step, in the step of one row, and at the end.
    function delisted!(A, _)
        A[90:T, 5] .= false
        A[101:T, 6] .= false
        A[118:T, 7] .= false
        A[T, 8] = false
        return nothing
    end
    function relisted!(A, _)
        A[50:70, 8] .= false
        A[95:104, 9] .= false
        return nothing
    end
    # A holiday is a gap of an asset that stays listed.
    function holiday!(_, Y)
        Y[60, 9] = NaN
        Y[100:101, 9] .= NaN
        Y[118, 10] = NaN
        Y[T, 11] = NaN
        return nothing
    end
    cases = (; late = universe(late!), delisted = universe(delisted!),
             relisted = universe(relisted!), holiday = universe(holiday!))
    panel(c, pf) = AssetPanel(; pf = pf, amsk = c.amsk, emsk = c.emsk)
    function fields(c; k...)
        return ReturnsResult(; nx = base.nx, X = c.X, ne = ["SPX"], E = reshape(m, :, 1),
                             ts = ts, pnl = panel(c, base.pnl.pf), k...)
    end
    masks(c) = ReturnsResult(; nx = base.nx, X = c.X, ts = ts, pnl = panel(c, nothing))
    csfp = CrossSectionalFactorPrior(; min_assets = 5,
                                     factors = ["size" => CompositeExposure(;
                                                                            descriptors = [LogMarketCap()],
                                                                            family = "style"),
                                                "mkt" => ObservedExposure(;
                                                                          xe = ConstantExposure(),
                                                                          series = "SPX")])
    decay = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                           ce = ExpWeightedCovariance())
    regime = EmpiricalPrior(;
                            ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.95,
                                                                     min_obs = 10))
    semi = EmpiricalPrior(; ce = Covariance(; deviation = DownsideDeviation()))
    rows(rd, r) = PO.port_opt_view(rd, r, :)
    function agrees(a, b; rtol = 1e-8)
        return isapprox(a.mu, b.mu; rtol = rtol, nans = true) &&
               isapprox(a.sigma, b.sigma; rtol = rtol, nans = true)
    end
    function outer(p, horizon; k...)
        me = PriorExpectedReturns(; pe = p, step_rule = FoldOnStep())
        return EmpiricalPrior(; me = me, horizon = horizon, k...)
    end
    # A read after a step leaves the next step unchanged. No universe takes more than four
    # assets out, so the estimate covers eight at least, or none where `priced` is false.
    function follows(pe, rd; priced = (true, true, true, true))
        o = PO.update_online_estimator(pe)
        return map(cuts, priced) do r, p
            o = partial_fit!(o, rows(rd, r))
            b = prior(pe, rows(rd, 1:last(r)))
            n = count(isfinite, b.mu)
            return agrees(prior(o), b) && (p ? n >= N - 4 : iszero(n))
        end
    end
    for (label, p, horizons, data) in (("plain", EmpiricalPrior(), (nothing, 5), masks),
                                       ("weights", decay, (nothing,), masks), ("regime", regime, (nothing, 5), masks),
                                       ("semi", semi, (nothing,), masks),
                                       ("high order", HighOrderPriorEstimator(), (nothing,), masks),
                                       ("cross-sectional", csfp, (nothing, 5), fields)),
        horizon in horizons

        @testset "$label, horizon $horizon, $name" for (name, c) in pairs(cases)
            @test follows(outer(p, horizon), data(c)) == (true, true, true, true)
        end
    end
    # Every asset has a gap on one row, which is also the only row of its step. No asset is
    # listed on it, or each stays listed and has no quote. Each prior gives under each rule what
    # its batch fit gives.
    @testset "A holiday of every asset on one row" begin
        unlisted = universe((A, _) -> (A[118, :] .= false; nothing))
        unquoted = universe((_, Y) -> (Y[118, :] .= NaN; nothing))
        aware = EmpiricalPrior(; me = ExpWeightedExpectedReturns(), ce = regime.ce)
        young = EmpiricalPrior(; me = ExpWeightedExpectedReturns(; min_obs = 1),
                               ce = ExpWeightedCovariance(; min_obs = 2))
        @testset "$name" for (name, c) in pairs((; unlisted, unquoted))
            rd = masks(c)
            # A mask-aware moment holds its value over a row with no quote. It starts again
            # at an asset that is not listed, so it gives `NaN` until its warm-up ends, which
            # is after two rows for `young`. The outer prior is mask-aware too, or it refuses
            # the window.
            for (p, back) in ((decay, false), (aware, false), (young, true))
                priced = if name === :unlisted
                    (true, true, false, back)
                else
                    (true, true, true, true)
                end
                @test follows(outer(p, nothing; ce = p.ce), rd; priced = priced) ==
                      (true, true, true, true)
            end
            # A plain moment needs an asset with a return at each row. The batch fit refuses a
            # window with the holiday, and the fold takes the step and refuses at the read.
            for p in (EmpiricalPrior(), semi, HighOrderPriorEstimator())
                pe = outer(p, nothing)
                @test_throws PO.IsEmptyError prior(pe, rd)
                o = foldl((e, r) -> partial_fit!(e, rows(rd, r)), cuts;
                          init = PO.update_online_estimator(pe))
                @test_throws PO.IsEmptyError prior(o)
            end
            # A cross-sectional factor prior refuses a row with too few eligible assets. The
            # fold refuses it at the step, and the refit takes the step and refuses it at the
            # read.
            rf = fields(c)
            refused = "fewer than"
            @test_throws refused prior(outer(csfp, nothing), rows(rf, 1:118))
            o = partial_fit!(PO.update_online_estimator(outer(csfp, nothing)),
                             rows(rf, 1:117))
            @test_throws refused partial_fit!(o, rows(rf, 118:118))
            me = PriorExpectedReturns(; pe = csfp)
            o = PO.update_online_estimator(EmpiricalPrior(; me = me))
            o = partial_fit!(o, rows(rf, 1:117))
            o = partial_fit!(o, rows(rf, 118:118))
            @test_throws refused prior(o)
        end
    end
    @testset "A marked row and a delisting in one step" begin
        B = 0.5 .* m .+ 0.001 .* randn(StableRNG(3_065), T)
        B[[40, 101, 118]] .= NaN
        rd = fields(cases.delisted; nb = ["bench"], B = B)
        for p in (EmpiricalPrior(), csfp)
            r = if p === csfp
                rd
            else
                PO.rebuild_struct(rd, (; pnl = panel(cases.delisted, nothing)))
            end
            @test follows(outer(p, nothing; x_src = ExcessSource()), r) ==
                  (true, true, true, true)
        end
    end
end
