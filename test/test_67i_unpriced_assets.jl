#=
An asset that a reader of the online step cannot price (issue #2339): a Risk Loss whose window
does not cover it, or a forecaster that gives no forecast for it. The step removes the asset,
as a batch optimiser does with an asset that its prior cannot price, and the book holds a zero
there. The reference of most blocks is the same rule over the priced assets alone, a run that
never meets the reduction.
=#
using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Statistics, Dates, Clarabel,
      JuMP, Logging

# A loss that prices the assets of a fixed mask alone, and a hint that prices others.
struct PartialLoss <: PortfolioOptimisers.AbstractOnlineObjective
    g::Vector{Float64}
end
function PortfolioOptimisers.loss_gradient(obj::PartialLoss, ::AbstractVector,
                                           ::AbstractVector, ::Any)
    return copy(obj.g)
end
PortfolioOptimisers.rows_needed(::PartialLoss) = 0
# A set of a user, which holds no bounds.
struct OwnSimplex <: PortfolioOptimisers.AbstractAllocationSet end
PortfolioOptimisers.port_opt_view(set::OwnSimplex, ::Any, args...) = set
function PortfolioOptimisers.project(::EuclideanProjection, ::OwnSimplex, q::AbstractVector,
                                     ::AbstractVector)
    return PortfolioOptimisers.project_simplex(q)
end
struct PartialHint <: PortfolioOptimisers.AbstractGradientPredictor
    m::Vector{Float64}
end
function PortfolioOptimisers.predict_gradient!(pred::PartialHint, ps,
                                               ::PortfolioOptimisers.AbstractOnlineObjective,
                                               ::AbstractVector, ::AbstractVector,
                                               ::AbstractVector, ::AbstractVector, ::Any,
                                               ::Integer, ::Any)
    return ps, copy(pred.m)
end

@testset "Online portfolio selection: an asset that the step cannot price" begin
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection
    maxerr(a, b) = maximum(abs, a .- b)
    quiet(f) = with_logger(f, NullLogger())
    resolve(set, n) = po.resolve_allocation_set(set, n, false, Float64)
    rows(r, i) = po.port_opt_view(r, i, :)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                 "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12),
                 check_sol = (; allow_local = true, allow_almost = true))
    # The fixture of the issue: the eighth asset is inactive at every row.
    T, N = 300, 8
    X = 0.01 .* randn(StableRNG(1), T, N)
    am = trues(T, N)
    am[:, N] .= false
    X[.!am] .= NaN
    ts = Date(2020, 1, 1) .+ Day.(0:(T - 1))
    nx = string.("A", 1:N)
    panel(m) = AssetPanel(; amsk = m, emsk = copy(m))
    rd = ReturnsResult(; nx = nx, X = X, ts = ts, pnl = panel(am))
    rdn = ReturnsResult(; nx = nx, X = X, ts = ts)
    pd = ReturnsResult(; nx = nx[1:7], X = X[:, 1:7], ts = ts, pnl = panel(am[:, 1:7]))
    risk = RiskLoss(; r = StandardDeviation(), window = 5)

    @testset "A step on a Risk Loss is the step over the priced assets" begin
        # The call of the issue: NaN weights before, and one on the first asset now.
        w = optimise(OPS(; alg = GradientProjection(; eta = 1e5, obj = risk)), rd)
        @test isa(w.retcode, OptimisationSuccess)
        @test w.w == [1.0; zeros(7)]
        # A stated covariance of the order of one, at the default rate. The minimiser over the
        # seven priced assets is the inverse-variance portfolio. The measure is cut to them.
        stated(n) = RiskLoss(; r = Variance(; sigma = Matrix(Diagonal(1.0:n))), window = 5)
        wm = optimise(OPS(; alg = GradientProjection(; obj = stated(N))), rd)
        iv = 1 ./ (1:7)
        @test wm.w[N] == 0 && maxerr(wm.w[1:7], iv ./ sum(iv)) < 1e-8
        algs = [GradientProjection(; eta = 1e5, obj = risk),
                GradientProjection(; eta = 0.05, obj = risk),
                GradientProjection(; eta = 1.0, obj = RiskLoss(; window = 5)),
                ExponentiatedGradient(; eta = 10.0, obj = risk),
                ExponentiatedGradient(; eta = 10.0, alpha = 0.1, obj = risk),
                MirrorDescent(; eta = 1.0, obj = risk, grad = GradientMomentum()),
                MirrorDescent(; eta = 0.1, obj = risk, grad = RootMeanSquareGradient()),
                MirrorDescent(; eta = 0.1, obj = risk,
                              grad = AdaptiveMomentGradient(; gamma2 = 0.9)),
                MirrorDescent(; eta = 10.0, proj = TsallisProjection(), obj = risk),
                MirrorDescent(; eta = 10.0, proj = LogBarrierProjection(), obj = risk),
                MirrorDescent(; eta = InverseSquareRootRate(), obj = risk),
                ExponentiatedGradient(; eta = DoublingTrickRate(; N = 7), obj = risk),
                GradientProjection(; eta = 1.0, obj = risk, predictor = LastGradient()),
                GradientProjection(; eta = 1.0, obj = risk, predictor = MeanGradient()),
                GradientProjection(; eta = 1e5, obj = risk,
                                   predictor = LastGradient(; at_played = false)),
                ExponentiatedGradient(; eta = DoublingTrickRate(; N = 7), obj = risk,
                                      alpha = 0.1, predictor = LastGradient()),
                AdaptiveSubgradient(; obj = risk),
                AdaptiveSubgradient(; delta = 0.1, obj = risk),
                ExpertMixture(;
                              experts = [GradientProjection(; obj = risk),
                                         ExponentiatedGradient(; obj = risk)],
                              grad = BlendPoint())]
        for alg in algs
            ref = optimise(OPS(; alg = alg), pd).w
            for r in (rd, rdn)
                a = quiet(() -> optimise(OPS(; alg = alg), r))
                @test isa(a.retcode, OptimisationSuccess)
                @test a.w[N] == 0
                @test maxerr(a.w[1:7], ref) < 1e-12
            end
            # Every prefix past the two rows that a covariance needs answers, and the book
            # of the head holds no weight there.
            o = OPS(; alg = alg)
            for t in 1:40
                o = po.partial_fit!(o, rows(rd, t:t))
                t < 2 && continue
                @test iszero(o.cache.w[N]) && sum(o.cache.w) ≈ 1
            end
        end
        # A Held Gap is a weight on a missing return, so a book with a zero there has none.
        warned = Test.TestLogger()
        with_logger(() -> optimise(OPS(; alg = GradientProjection(; obj = risk)),
                                   rows(rdn, 1:20)), warned)
        @test length(warned.logs) == 2
    end

    @testset "The iterate keeps the weight of a leg, and the leg comes back" begin
        Xl = 0.01 .* randn(StableRNG(2), 40, 4)
        al = trues(40, 4)
        al[1:20, 4] .= false
        Xl[.!al] .= NaN
        rl = ReturnsResult(; nx = nx[1:4], X = Xl, ts = ts[1:40], pnl = panel(al))
        o = OPS(; alg = ExponentiatedGradient(; eta = 10.0, obj = risk))
        s4 = Float64[]
        for t in 1:40
            o = po.partial_fit!(o, rows(rl, t:t))
            push!(s4, o.cache.w[4])
            @test sum(o.cache.st.u) ≈ 1
            2 <= t < 25 && @test o.cache.st.u[4] == 0.25
        end
        # The window of five rows clears the unlisted span at row 25. A multiplicative step
        # from a zero would hold it for ever.
        @test all(iszero, s4[2:24]) && all(>(0.1), s4[25:end])
        # The adaptive rule keeps the weight of the leg on its iterate, and the leg adds
        # nothing to its gradient mass while it is out.
        oa = po.partial_fit!(OPS(; alg = AdaptiveSubgradient(; obj = risk)), rows(rl, 1:24))
        @test oa.cache.w[4] == 0 && oa.cache.st.s[4] == 0
        oa = po.partial_fit!(oa, rows(rl, 25:40))
        @test oa.cache.st.s[4] > 0 && sum(oa.cache.w) ≈ 1
        # An iterate with no mass on the priced legs keeps the parked weight, and the priced
        # legs take the mass of a whole book (#2480).
        imsk = BitVector([1, 1, 0])
        v = [0.4, 0.6, 0.0]
        @test po.parked_iterate([0.0, 0.0, 1.0], v, imsk, nothing) ≈ [0.2, 0.3, 0.5]
        @test po.parked_iterate([0.25, 0.25, 0.5], v, imsk, nothing) ≈ [0.2, 0.3, 0.5]
        @test po.parked_iterate([0.25, 0.25, 0.5], v, nothing, nothing) === v
        @test po.investable_book([0.0, 0.0, 1.0], imsk, nothing) == [0.5, 0.5, 0.0]
        @test po.investable_book(v, nothing, nothing) === v
        # A book on a leg that departs is sold, and the other legs take the whole mass.
        ad = trues(20, 4)
        ad[10:20, 1] .= false
        Xd = 0.01 .* randn(StableRNG(3), 20, 4)
        Xd[.!ad] .= NaN
        rdd = ReturnsResult(; nx = nx[1:4], X = Xd, ts = ts[1:20], pnl = panel(ad))
        od = optimise(OPS(; alg = GradientProjection(; obj = risk), w0 = [1.0, 0, 0, 0]),
                      rdd)
        @test isa(od.retcode, OptimisationSuccess) && od.w[1] == 0 && sum(od.w) ≈ 1
    end

    @testset "The mask of a gradient, of a hint and of a forecast" begin
        @test isnothing(po.investable_mask([1.0, Inf]))
        @test isnothing(po.investable_mask([NaN, NaN]))
        @test po.investable_mask([1.0, NaN]) == BitVector([1, 0])
        @test po.investable_gradient([1.0, NaN], ones(2)) == ([1.0, 0.0], BitVector([1, 0]))
        g = [1.0, 2.0]
        @test po.investable_gradient(g, ones(2))[1] === g
        @test isnothing(po.investable_gradient(g, ones(2))[2])
        a, b = BitVector([1, 1, 0]), BitVector([0, 1, 1])
        @test isnothing(po.investable_intersection(nothing, nothing))
        @test po.investable_intersection(nothing, b) === b
        @test po.investable_intersection(a, nothing) === a
        @test po.investable_intersection(a, b) == BitVector([0, 1, 0])
        @test po.forecast_where_defined([1.1, NaN, Inf])[1] == 1.1
        @test all(isnan, po.forecast_where_defined([1.1, NaN, Inf])[2:3])
        @test po.forecast_where_defined([NaN, NaN]) == [1.0, 1.0]
        @test po.played_allocation([0.5, 0.5, 0.0], 0.2, a) ≈ [0.5, 0.5, 0.0]
        # A loss that prices no asset states no universe, so its raw step is refused.
        set3 = resolve(BoundedAllocationSet(), 3)
        u = fill(1 / 3, 3)
        x = ones(3)
        none = GradientProjection(; obj = PartialLoss(fill(NaN, 3)))
        @test_throws DomainError po.online_update!(none, po.rule_state_seed(none, u), u, x,
                                                   nothing, set3)
        # Both half-steps run on the mask of the loss, and the hint is zero where it cannot
        # price (#2380). The first moves [1, 2] by the gradient [1, 0] at rate 0.1:
        # [0.45, 0.55]. The hint [0, 1] on them moves the book to [0.5, 0.5], as a hint
        # that prices every asset with the same values does.
        opti(m) = GradientProjection(; eta = 0.1, obj = PartialLoss([1.0, 0.0, NaN]),
                                     predictor = PartialHint(m))
        step(m) = po.online_update!(opti(m), po.rule_state_seed(opti(m), u), u, x, nothing,
                                    set3)
        st, w = step([NaN, 1.0, 1.0])
        @test w ≈ [0.5, 0.5, 0.0] && w == step([0.0, 1.0, 0.0])[2]
        @test st.v ≈ [0.45 * 2 / 3, 0.55 * 2 / 3, 1 / 3]
        # A hint that prices no asset of the loss moves nothing.
        st, w = step([NaN, NaN, 1.0])
        @test w ≈ [0.45, 0.55, 0.0] && st.u == w
        # The hint of a forecaster that prices a part of the universe does not remove an
        # asset that log wealth prices: the eighth keeps a weight, as under `LastGradient`.
        # With no panel the eighth is active, and log wealth reads its gap as cash. With the
        # panel of `rd` it is inactive, and the step removes it (#2346).
        fhint = ForecastGradient(;
                                 me = PriceLevelExpectedReturns(;
                                                                alg = MovingAverage(;
                                                                                    window = 3)))
        ho = OPS(; alg = GradientProjection(; eta = 0.1, predictor = fhint))
        for t in 1:10
            ho = quiet(() -> po.partial_fit!(ho, rows(rdn, t:t)))
            @test ho.cache.w[N] > 0 && sum(ho.cache.w) ≈ 1 && all(isfinite, ho.cache.w)
        end
    end

    @testset "The mask of a loss with no gradient" begin
        u, x = fill(1 / N, N), ones(N)
        @test isnothing(po.loss_mask(LogWealth(), u, x, nothing))
        part = PartialLoss([1.0, NaN, 2.0])
        @test po.loss_mask(part, u[1:3], x[1:3], nothing) == BitVector([1, 0, 1])
        @test isnothing(po.loss_mask(risk, u, x, nothing))
        @test isnothing(po.loss_mask(risk, u, x, rows(rd, 1:1)))
        # The mask of the prior is the mask of the gradient: on rows with a panel, with no
        # panel, and with no gap.
        for r in (rows(rd, 1:10), rows(rdn, 1:10), rows(pd, 1:10))
            n = size(r.X, 2)
            un, xn = fill(1 / n, n), ones(n)
            @test po.loss_mask(risk, un, xn, r) ==
                  po.investable_mask(po.loss_gradient(risk, un, xn, r))
        end
        @test isnothing(po.loss_mask(risk, fill(1 / 7, 7), ones(7), rows(pd, 1:10)))
        @test po.loss_mask(risk, u, x, rows(rd, 1:10)) == (1:N .!= N)
        # A prior whose mask reads the returns alone skips its fit on rows with no gap. The
        # weighted mean needs 40 rows, so its fit prices no asset of a window of five. The
        # loss then states no universe, as a batch solve over the window does (#2559): the
        # gradient is zero, and the mask is the mask of `x`.
        ew = RiskLoss(; r = StandardDeviation(), window = 5,
                      pe = EmpiricalPrior(; me = ExpWeightedExpectedReturns()))
        u7 = fill(1 / 7, 7)
        @test isnothing(po.loss_mask(ew, u7, ones(7), rows(pd, 1:10)))
        @test po.loss_gradient(ew, u7, ones(7), rows(pd, 1:10)) == zeros(7)
        @test isnothing(po.loss_mask(ew, fill(1 / 8, 8), ones(8), rows(rd, 1:10)))
        # Each method reads the mark of an inactive asset in `x`, as the gradient does.
        xi = po.MarkedRelatives([NaN; ones(N - 1)], 1:N .!= 1)
        @test po.loss_mask(LogWealth(), u, xi, nothing) == (1:N .!= 1)
        @test po.loss_mask(part, u[1:3],
                           po.MarkedRelatives([1.0, 1.0, NaN], BitVector([1, 1, 0])),
                           nothing) == BitVector([1, 0, 0])
        @test po.loss_mask(risk, u, xi, nothing) == (1:N .!= 1)
        @test po.loss_mask(ew, u7, po.MarkedRelatives([NaN; ones(6)], 1:7 .!= 1),
                           rows(pd, 1:10)) == (1:7 .!= 1)
        @test po.loss_mask(risk, u, xi, rows(rd, 1:10)) ==
              (1 .< (1:N) .< N) ==
              po.investable_gradient(po.loss_gradient(risk, u, xi, rows(rd, 1:10)), xi)[2]
    end

    @testset "The prior whose mask reads the returns alone" begin
        mr = po.mask_reads_returns
        iv = ImpliedVolatility(; ppy = 252)
        @test mr(EmpiricalPrior()) &&
              mr(EmpiricalPrior(; me = ExpWeightedExpectedReturns()))
        @test !mr(EmpiricalPrior(; horizon = 1))
        @test !mr(EmpiricalPrior(; me = PriorExpectedReturns()))
        @test !mr(EmpiricalPrior(; me = CustomValueExpectedReturns()))
        @test !mr(EmpiricalPrior(; ce = iv))
        @test !mr(EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; ce = iv)))
        @test !mr(FactorPrior())
        @test mr([1.0, 2.0]) && !mr([SimpleExpectedReturns(), PriorExpectedReturns()])
        @test !mr(:a => PriorExpectedReturns())
        pe0 = EmpiricalPrior()
        mr(pe0)
        @test @allocated(mr(pe0)) == 0
        # The rows hold no gap: no return, benchmark or mask is missing.
        wg = po.window_without_gap
        @test wg(rows(pd, 1:10)) && !wg(rows(rd, 1:10)) && !wg(rows(rdn, 1:10))
        em = trues(T, 7)
        em[3, 2] = false
        pde = ReturnsResult(; nx = nx[1:7], X = X[:, 1:7], ts = ts,
                            pnl = AssetPanel(; amsk = trues(T, 7), emsk = em))
        @test !wg(rows(pde, 1:10)) && wg(rows(pde, 4:10))
        B = fill(0.001, T)
        B[5] = NaN
        pdb = ReturnsResult(; nx = nx[1:7], X = X[:, 1:7], ts = ts, B = B)
        @test !wg(rows(pdb, 1:10)) && wg(rows(pdb, 10:20))
    end

    @testset "A forecast step is the step over the priced assets" begin
        algs = [MovingAverageReversion(), RobustMedianReversion(),
                ReweightedPriceRelativeTracking(), GaussianWeightingReversion(),
                ForecastReversion(; me = SimpleExpectedReturns()), PeakPriceTracking(),
                ForecastTracking(; me = SimpleExpectedReturns()),
                KernelTrendPatternTracking(), TransactionCostOptimisation(),
                ShortTermSparsePortfolio(), ShortTermSparsePortfolio(; alg = L1Optimum())]
        for alg in algs
            o8, o7 = OPS(; alg = alg), OPS(; alg = alg)
            quiet() do
                for t in 1:60
                    o8 = po.partial_fit!(o8, rows(rd, t:t))
                    o7 = po.partial_fit!(o7, rows(pd, t:t))
                end
            end
            r8, r7 = optimise(o8), optimise(o7)
            @test isa(r8.retcode, OptimisationSuccess)
            @test r8.w[N] == 0 && maxerr(r8.w[1:7], r7.w) < 1e-10
        end
        # The rows at which the whole book was on the asset with no forecast.
        for t in (9, 33)
            @test isa(optimise(OPS(; alg = MovingAverageReversion()), rows(rd, 1:t)).retcode,
                      OptimisationSuccess)
        end
    end

    @testset "The projection at a mask" begin
        imsk = BitVector([1, 0, 1, 1])
        q = [0.9, NaN, 0.2, 0.1]
        wh = [0.2, 0.4, 0.2, 0.2]
        simplex = resolve(BoundedAllocationSet(), 4)
        e = EuclideanProjection()
        @test po.project(e, simplex, [0.4, 0.3, 0.2, 0.1], wh, nothing, nothing) ==
              po.project(e, simplex, [0.4, 0.3, 0.2, 0.1], wh)
        wm = po.project(e, simplex, q, wh, imsk, nothing)
        @test wm[2] == 0 &&
              wm[[1, 3, 4]] ==
              po.project(e, resolve(BoundedAllocationSet(), 3), q[[1, 3, 4]], wh[[1, 3, 4]])
        # A set of a user takes the same reduction.
        @test po.project(e, OwnSimplex(), q, wh, imsk, nothing) == wm
        # The bounds bind on the assets of the mask.
        cap = WeightBounds(; lb = 0.0, ub = [0.5, 1.0, 0.5, 0.5])
        bset = resolve(BoundedAllocationSet(; wb = cap), 4)
        wc = po.project(e, bset, q, wh, imsk, nothing)
        @test wc ≈ [0.5, 0.0, 0.3, 0.2]
        # Bounds that do not reach the budget on the mask hold the step.
        low = resolve(BoundedAllocationSet(; wb = WeightBounds(; lb = 0.0, ub = 0.3)), 4)
        lstep = po.ProjectionStep(; ts = 1)
        out = po.project(e, low, q, wh, imsk, lstep)
        held = lstep.held
        @test out == wh && out !== wh && length(held) == 1
        @test occursin("the 3 assets that the step can price", only(held).reason)
        # A mirror-descent walk through such a step warns, and goes on.
        caps = OPS(; alg = GradientProjection(; obj = risk),
                   set = BoundedAllocationSet(; wb = WeightBounds(; lb = 0.0, ub = 0.14)))
        @test_logs (:warn, r"the 7 assets") match_mode = :any optimise(caps, rows(rd, 1:8))
        # A diagonal and a Gram geometry reduce with the raw step.
        h = [1.0, 2.0, 3.0, 4.0]
        @test po.project(po.DiagonalProjection(h), simplex, q, wh, imsk, nothing)[[1, 3, 4]] ==
              po.project(po.DiagonalProjection(h[[1, 3, 4]]),
                         resolve(BoundedAllocationSet(), 3), q[[1, 3, 4]], wh[[1, 3, 4]])
        qg = [0.9, 0.0, 0.2, 0.1]
        gr = po.project(GramProjection(; slv = slv, A = Matrix(Diagonal(h))), simplex, qg,
                        wh, imsk, nothing)
        @test gr[2] == 0 && isapprox(gr,
                                     po.project(po.DiagonalProjection(h), simplex, q, wh, imsk, nothing);
                                     atol = 1e-6)
        # A solve that does not answer holds the step over the full universe.
        bad = Solver(; name = :bad, solver = () -> error("refused"))
        bstep = po.ProjectionStep(; ts = 1)
        hb = quiet() do
            po.project(GramProjection(; slv = bad, A = Matrix(Diagonal(h))), simplex, qg,
                       wh, imsk, bstep)
        end
        @test hb == wh && length(bstep.held) == 1
        # The reprojection of a mix reads the bounds on the mask alone: a floor of 0.1 does
        # not bind on the second asset.
        floor = resolve(BoundedAllocationSet(; wb = WeightBounds(; lb = 0.1, ub = 1.0)), 4)
        qm = [0.4, 0.0, 0.3, 0.3]
        @test po.reprojection(e, floor, qm, wh, imsk, nothing) ≈ qm
        @test po.reprojection(e, floor, qm, wh, nothing, nothing) != qm
    end

    @testset "A programme set intersects its mask with the one of the rule" begin
        cap = WeightBounds(; lb = 0.0, ub = 0.3)
        plain = ProgrammeAllocationSet(; slv = slv, wb = cap)
        bounded = BoundedAllocationSet(; wb = cap)
        for alg in (GradientProjection(; eta = 50, obj = risk),
                    ExponentiatedGradient(; eta = 50, alpha = 0.1, obj = risk),
                    MovingAverageReversion())
            a = optimise(OPS(; alg = alg, set = plain), rows(rd, 1:20))
            b = optimise(OPS(; alg = alg, set = bounded), rows(rd, 1:20))
            @test isa(a.retcode, OptimisationSuccess) && a.w[N] == 0
            @test maxerr(a.w, b.w) < 1e-5
        end
        # A set that fits a prior: its rows start at row 1, so its plain prior leaves out an
        # asset that the window of the loss prices.
        Xf = copy(X[1:20, 1:4])
        af = trues(20, 4)
        af[1:3, 2] .= false
        af[:, 4] .= false
        Xf[.!af] .= NaN
        rf = ReturnsResult(; nx = nx[1:4], X = Xf, ts = ts[1:20], pnl = panel(af))
        fitted = ProgrammeAllocationSet(; slv = slv,
                                        r = Variance(;
                                                     settings = RiskMeasureSettings(;
                                                                                    ub = 1.0)))
        wf = optimise(OPS(; alg = GradientProjection(; eta = 50, obj = risk), set = fitted,
                          strict = true), rf)
        @test isa(wf.retcode, OptimisationSuccess)
        @test iszero(wf.w[2]) && iszero(wf.w[4]) && sum(wf.w) ≈ 1
        # The two masks share no asset.
        set4 = resolve(fitted, 4)
        wh = fill(0.25, 4)
        only2 = BitVector([0, 1, 0, 0])
        # The entry has no asset left. The projection holds the step on the error (#2599).
        @test_throws NoInvestableAssetError po.resolve_projection_entry(set4, wh, rf, only2)
        # One row fits no prior, so the projection holds.
        ostep = po.ProjectionStep(; rows = rows(rf, 4:4), ts = 1)
        out = po.project(EuclideanProjection(), set4, wh, wh, BitVector([1, 1, 0, 0]),
                         ostep)
        @test out == wh && length(ostep.held) == 1
        # A set that reads no rows takes a mask with none (#2346).
        imsk, setr, _ = po.resolve_projection_entry(resolve(plain, 4), wh, nothing,
                                                    BitVector([1, 1, 1, 1]))
        @test imsk == trues(4) && isa(setr, ProgrammeAllocationSet)
    end

    @testset "A mask with no asset left is a Held Step" begin
        fx = ["A", "B", "C", "D", "E", "F"]
        M = [1.0 0.0; 0.5 0.5; 0.0 1.0; 0.8 0.2; 0.2 0.8; 0.3 0.3]
        F = 0.01 .* randn(StableRNG(5), 60, 2)
        Xe = F * transpose(M) .+ 0.001 .* randn(StableRNG(6), 60, 6)
        fsets = UniverseSets(; dict = Dict("nx" => fx, "nf" => ["f1", "f2"]))
        row = ExposureConstraintEstimator(;
                                          lce = LinearConstraintEstimator(;
                                                                          val = "f1 <= 2.0"),
                                          space = FactorSpace(;
                                                              re = StepwiseRegression(;
                                                                                      x_src = DataSource())))
        fset = ProgrammeAllocationSet(; slv = slv, sets = fsets, lcse = row)
        # A handover: the first five assets depart at row 31, and the sixth lists there. At
        # row 31 the rule keeps the sixth asset alone, and the rows hold one cell of it.
        am6 = trues(60, 6)
        am6[31:end, 1:5] .= false
        am6[1:30, 6] .= false
        Xh = copy(Xe)
        Xh[.!am6] .= NaN
        hand = ReturnsResult(; nx = fx, X = Xh, nf = ["f1", "f2"], F = F, pnl = panel(am6))
        o = OPS(; set = fset)
        ws, hs = Vector{Float64}[], Bool[]
        quiet() do
            for t in 1:33
                o = partial_fit!(o, rows(hand, t:t))
                push!(ws, copy(o.cache.w))
                push!(hs, !isnothing(o.cache.hold))
            end
        end
        @test hs[31] && !hs[32]
        @test ws[31] ≈ ws[30]
        X31 = rows(hand, 1:31)
        only6 = BitVector([0, 0, 0, 0, 0, 1])
        st = po.ProjectionStep(; rows = X31, ts = 31)
        w6 = fill(1 / 6, 6)
        @test quiet(() -> po.project(EntropicProjection(), resolve(fset, 6), w6, w6, only6,
                                     st)) == w6
        @test occursin("two cells of no asset", only(st.held).reason)
        # The mask of the rule and the mask of the prior of the set share no asset.
        Xf = copy(X[1:20, 1:4])
        af = trues(20, 4)
        af[1:3, 2] .= false
        af[:, 4] .= false
        Xf[.!af] .= NaN
        rf = ReturnsResult(; nx = nx[1:4], X = Xf, ts = ts[1:20], pnl = panel(af))
        pset = resolve(ProgrammeAllocationSet(; slv = slv,
                                              r = Variance(;
                                                           settings = RiskMeasureSettings(;
                                                                                          ub = 1.0))),
                       4)
        sp = po.ProjectionStep(; rows = rf, ts = 20)
        w4 = fill(0.25, 4)
        @test quiet(() -> po.project(EuclideanProjection(), pset, w4, w4,
                                     BitVector([0, 1, 0, 0]), sp)) == w4
        @test occursin("prices no asset that the programme keeps", only(sp.held).reason)
    end
end
