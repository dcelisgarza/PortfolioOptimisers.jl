#=
An asset that the panel marks inactive at a row of the online recursion (issue #2346). The step
of every rule leaves the asset out, and the book holds a zero there. The reference of the first
blocks is the same rule over the other assets, a run that never meets the reduction.
=#
using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Statistics, Dates, Clarabel,
      JuMP, Logging, StatsBase

# A forecaster with stated expected returns, and a loss that prices a part of the assets.
struct StatedMean <: PortfolioOptimisers.AbstractExpectedReturnsEstimator
    mu::Vector{Float64}
end
function Statistics.mean(me::StatedMean, ::PortfolioOptimisers.MatNum,
                         ::PortfolioOptimisers.Option{<:AssetPanel}; kwargs...)
    return me.mu
end
PortfolioOptimisers.rows_needed(::StatedMean) = 1
struct StatedLoss <: PortfolioOptimisers.AbstractOnlineObjective
    g::Vector{Float64}
end
function PortfolioOptimisers.loss_gradient(obj::StatedLoss, ::AbstractVector,
                                           ::AbstractVector, ::Any)
    return copy(obj.g)
end
PortfolioOptimisers.rows_needed(::StatedLoss) = 0

@testset "Online portfolio selection: an asset that is inactive at the row" begin
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection
    maxerr(a, b) = maximum(abs, a .- b)
    quiet(f) = with_logger(f, NullLogger())
    resolve(set, n) = po.resolve_allocation_set(set, n, false, Float64)
    rows(r, i) = po.port_opt_view(r, i, :)
    success(o) = isa(optimise(o).retcode, OptimisationSuccess)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                 "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12),
                 check_sol = (; allow_local = true, allow_almost = true))
    function books(rule, r, n; kwargs...)
        o = OPS(; rule = rule, kwargs...)
        out = Vector{Float64}[]
        for t in 1:n
            o = po.partial_fit!(o, rows(r, t:t))
            push!(out, copy(o.cache.w))
        end
        return out, o
    end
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
    pd = ReturnsResult(; nx = nx[1:7], X = X[:, 1:7], ts = ts, pnl = panel(am[:, 1:7]))
    rates = [0.05, 5.0]
    mix = [ExponentiatedGradient(), GradientProjection(; eta = 1e4), BuyAndHold()]
    roster = [BuyAndHold(), ConstantRebalancedPortfolio(), NewtonStep(; eta = 0.1),
              NewtonStep(; proj = GramProjection(; slv = slv)),
              PassiveAggressiveMeanReversion(; eps = 0.9, slack = QuadraticSlack()),
              ExponentiatedGradient(), ExponentiatedGradient(; eta = 10.0, alpha = 0.1),
              GradientProjection(; eta = 1e5), MirrorDescent(; proj = TsallisProjection()),
              MirrorDescent(; proj = LogBarrierProjection()), EGE(), EGR(; gamma2 = 0.9),
              EGA(; gamma2 = 0.9), MAEG(; etas = rates, window = 5), AEG(; etas = rates),
              ExponentiatedGradient(; eta = SelfConfidentRate()),
              ExponentiatedGradient(; eta = DoublingTrickRate(; N = 3)),
              GradientProjection(; eta = 1.0, predictor = LastGradient()),
              GradientProjection(; eta = DoublingTrickRate(; N = 3),
                                 predictor = LastGradient(; at_played = false)),
              ExponentiatedGradient(; eta = HintResidualRate(), alpha = 0.1,
                                    predictor = MeanGradient()), AdaptiveSubgradient(),
              ConfidenceWeightedMeanReversion(),
              ConfidenceWeightedMeanReversion(; eps = 0.99,
                                              formulation = StandardDeviationUpdate()),
              AntiCorrelation(; window = 3), ExpectationMaximisation(),
              ExpectationMaximisation(; eta = InverseSquareRootRate(; c = 0.5)),
              ExpectationMaximisation(; eta = DoublingTrickRate(; N = 3)),
              AggregatingAlgorithm(; eta = 2), TopK(; k = 2), WeakAggregatingAlgorithm(),
              SwitchingWeighting(), SwitchingWeighting(; gamma = 0),
              ExpertMixture(; experts = mix, grad = BlendPoint()),
              ExpertMixture(; experts = mix, weighting = TopK(; k = 1)),
              Ader(; min_eta = 0.1, K = 3, eps = 0.1), FollowTheLeadingHistory(),
              FollowTheLeader(),
              FollowTheLeader(; sel = KernelMatch(; window = 2, radius = 0.05),
                              gamma = 0.1),
              FollowTheLeader(; sel = CorrelationMatch(; window = 2)),
              FollowTheLeader(; sel = LastRows(; window = 10),
                              opt = MeanRisk(; opt = JuMPOptimiser(; slv = slv))),
              MovingAverageReversion()]

    @testset "The book of a rule is its book over the other assets" begin
        # The call of the issue, at the row where every priced asset fell.
        res = optimise(OPS(; rule = GradientProjection(; eta = 1e5)), rows(rd, 1:242))
        @test isa(res.retcode, OptimisationSuccess)
        @test res.w[N] == 0 && sum(res.w) == 1
        # Measured over the roster: 1e-5 under the Gram programme, the accuracy of its solver,
        # and 3e-11 elsewhere. The two runs of the leader on a `MeanRisk` give its solver the
        # same inputs here, but inputs that differ by a rounding move its books by 1.3e-5, and
        # the CI run of #2358 measured 1.2e-5. So each rule that solves takes the accuracy of
        # its solver.
        for (k, alg) in enumerate(roster)
            @testset "$(k). $(nameof(typeof(alg)))" begin
                n = isa(alg, FollowTheLeader) || isa(alg, NewtonStep) ? 40 : 120
                (w8, o), (w7, _) = quiet() do
                    return books(alg, rd, n), books(alg, pd, n)
                end
                solves = (isa(alg, NewtonStep) && isa(alg.proj, GramProjection)) ||
                         (isa(alg, FollowTheLeader) && isa(alg.opt, MeanRisk))
                tol = solves ? 1e-4 : 1e-9
                @test maximum(t -> maxerr(w8[t][1:7], w7[t]), 1:n) < tol
                @test all(w -> iszero(w[N]), w8)
                @test success(o)
            end
        end
        # The default rule of the family is the exponentiated gradient over the listed names.
        full = optimise(OPS(), rows(pd, 1:5)).w
        @test maxerr(optimise(OPS(), rows(rd, 1:5)).w[1:7], full) < 1e-15
    end

    # Listings and delistings in blocks of ten rows. The first asset is active at every row.
    Tr = 60
    amr = trues(Tr, N)
    rng = StableRNG(9)
    for j in 2:N, b in 1:6
        if rand(rng) < 0.35
            amr[((b - 1) * 10 + 1):(b * 10), j] .= false
        end
    end
    Xr = 0.01 .* randn(StableRNG(4), Tr, N)
    Xr[.!amr] .= NaN
    rdr = ReturnsResult(; nx = nx, X = Xr, ts = ts[1:Tr], pnl = panel(amr))
    Xs = copy(Xr)
    Xs[.!amr] .= 0.5
    rds = ReturnsResult(; nx = nx, X = Xs, ts = ts[1:Tr], pnl = panel(amr))

    @testset "Listings and delistings, and a stale finite return" begin
        cap = BoundedAllocationSet(; wb = WeightBounds(; lb = 0.0, ub = 0.6))
        for alg in roster
            n = isa(alg, FollowTheLeader) ? 35 : Tr
            (wr, o), (ws, _), (wc, oc) = quiet() do
                return books(alg, rdr, n), books(alg, rds, n), books(alg, rdr, n;
                                                                     set = cap)
            end
            @test all(t -> all(iszero, wr[t][.!amr[t, :]]), 1:n)
            @test all(w -> sum(w) ≈ 1, wr) && success(o)
            # The return of an inactive asset is not read. The gap of a window that spans a
            # listing is the one of the rows, so the kernels over the rows read it.
            if !isa(alg, Union{AntiCorrelation, FollowTheLeader})
                @test maximum(t -> maxerr(wr[t], ws[t]), 1:n) < 1e-12
            end
            # The bounds hold on the book of the fund, with no renormalisation after.
            @test all(t -> all(iszero, wc[t][.!amr[t, :]]), 1:n)
            @test maximum(maximum, wc) < 0.6 + 1e-8 && success(oc)
        end
    end

    @testset "A set that reads no rows, on a head that keeps none" begin
        cap = WeightBounds(; lb = 0.0, ub = 0.3)
        plain = ProgrammeAllocationSet(; slv = slv, wb = cap)
        for alg in (BuyAndHold(), GradientProjection(; eta = 5),
                    ExpectationMaximisation(; eta = DoublingTrickRate(; N = 2)),
                    ExpertMixture(; experts = mix[1:2]))
            a = optimise(OPS(; rule = alg, set = plain), rows(rd, 1:12))
            b = optimise(OPS(; rule = alg, set = BoundedAllocationSet(; wb = cap)),
                         rows(rd, 1:12))
            @test isa(a.retcode, OptimisationSuccess) && a.w[N] == 0
            @test maxerr(a.w, b.w) < 1e-4
        end
        # A row that names the inactive asset drops, and the rest of it binds.
        sets = UniverseSets(; dict = Dict("nx" => nx))
        lc = LinearConstraintEstimator(; val = ["A1 + A8 <= 0.1"])
        named = ProgrammeAllocationSet(; slv = slv, lcse = lc, sets = sets)
        imsk = BitVector([trues(7); false])
        setr, Xn, pr = po.programme_investable_reduction(imsk, named, nothing, nothing)
        @test isnothing(Xn) && isnothing(pr)
        @test setr.sets.dict["ni"] == ["A8"] && setr.sets.dict["nx"] == nx[1:7]
        w = optimise(OPS(; rule = GradientProjection(; eta = 5), set = named,
                         strict = true), rows(rd, 1:12))
        @test isa(w.retcode, OptimisationSuccess) && w.w[N] == 0
        @test sum(w.w) ≈ 1
        # A set with no names takes the mask too.
        setp, _, _ = po.programme_investable_reduction(imsk, plain, nothing, nothing)
        @test isnothing(setp.sets)
    end

    @testset "An asset that lists again" begin
        al = trues(30, 4)
        al[11:20, 4] .= false
        Xl = 0.01 .* randn(StableRNG(2), 30, 4)
        Xl[.!al] .= NaN
        rl = ReturnsResult(; nx = nx[1:4], X = Xl, ts = ts[1:30], pnl = panel(al))
        r3 = ReturnsResult(; nx = nx[1:3], X = Xl[:, 1:3], ts = ts[1:30])
        # A rule that multiplies its allocation keeps the weight of the asset on its iterate.
        for alg in (BuyAndHold(), AggregatingAlgorithm(), SwitchingWeighting(; gamma = 0),
                    ExpectationMaximisation(), ExponentiatedGradient())
            w, o = books(alg, rl, 10)
            u4 = o.cache.w[4]
            o = po.partial_fit!(o, rows(rl, 11:20))
            @test o.cache.w[4] == 0 && o.cache.st.u[4] == u4
            @test sum(o.cache.st.u) ≈ 1
            o = po.partial_fit!(o, rows(rl, 21:21))
            @test isapprox(o.cache.w[4], u4; rtol = 0.05)
        end
        # The weight of the buy-and-hold at the listing: its parked share, drifted one row.
        w, o = books(BuyAndHold(), rl, 20)
        u = copy(o.cache.st.u)
        v = u .* (1 .+ Xl[21, :])
        @test books(BuyAndHold(), rl, 21)[1][21] ≈ v ./ sum(v)
        # Over the other assets it does not trade while the asset is out.
        x3 = vec(prod(1 .+ Xl[12:20, 1:3]; dims = 1))
        b = w[11][1:3] .* x3
        @test w[20][1:3] ≈ b ./ sum(b)
        # A constant rebalanced portfolio holds its target, cut to the active assets. A
        # target with no mass on them is the uniform allocation over them.
        crp, _ = books(ConstantRebalancedPortfolio(; w = [0.1, 0.2, 0.3, 0.4]), rl, 21)
        @test crp[10] ≈ [0.1, 0.2, 0.3, 0.4] ≈ crp[21]
        @test crp[11] ≈ [1 / 6, 1 / 3, 1 / 2, 0]
        one4, _ = books(ConstantRebalancedPortfolio(; w = [0, 0, 0, 1]), rl, 11)
        @test one4[10] == [0, 0, 0, 1] && one4[11] ≈ [1 / 3, 1 / 3, 1 / 3, 0]
        # An additive step starts from the iterate, which kept the weight of the asset.
        _, o = books(PassiveAggressiveMeanReversion(), rl, 20)
        u = o.cache.st.u
        @test o.cache.w[4] == 0 && u[4] > 0.1
        xn = 1 .+ Xl[21, :]
        dev = xn .- mean(xn)
        tau = max(0, dot(u, xn) - 0.5) / sum(abs2, dev)
        @test books(PassiveAggressiveMeanReversion(), rl, 21)[1][21] ≈
              po.project_simplex(u .- tau .* dev)
        # The states keep the entry of the asset.
        s10, s20 = books(ConfidenceWeightedMeanReversion(), rl, 10)[2].cache.st,
                   books(ConfidenceWeightedMeanReversion(), rl, 20)[2].cache.st
        @test s20.sigma[4] == s10.sigma[4] && sum(s20.sigma) ≈ 1 / 4
        # The mean keeps the weight that it held after the row of the departure. A book on
        # the departed asset alone restarts there, so the weight can halve at that row.
        s11 = books(ConfidenceWeightedMeanReversion(), rl, 11)[2].cache.st
        @test s20.u[4] == s11.u[4] && s11.u[4] >= s10.u[4] / 2 && sum(s20.u) ≈ 1
        # The asset of a Newton step takes the gradient of the learner, one, at each row.
        s10, s20 = books(NewtonStep(), rl, 10)[2].cache.st,
                   books(NewtonStep(), rl, 20)[2].cache.st
        @test s20.A[4, 4] ≈ s10.A[4, 4] + 10 && s20.b[4] ≈ s10.b[4] + 20 && s20.n == 20
        # The wealth of the asset earns the return of the fund on the active assets.
        (wt, o20), o10 = books(TopK(; k = 4), rl, 20), books(TopK(; k = 4), rl, 10)[2]
        fund = sum(t -> log(dot(wt[t - 1][1:3] ./ sum(wt[t - 1][1:3]), 1 .+ Xl[t, 1:3])),
                   11:20)
        s10, s20 = o10.cache.st, o20.cache.st
        @test s20.G[4] ≈ s10.G[4] + fund &&
              s20.G[1:3] ≈ vec(sum(log1p.(Xl[1:20, 1:3]); dims = 1))
        # Fewer active assets than `k`: the rule holds them all.
        @test count(!iszero, books(TopK(; k = 4), rl, 20)[1][20]) == 3
        s10, s20 = books(MAEG(; etas = rates, window = 5), rl, 10)[2].cache.st.s,
                   books(MAEG(; etas = rates, window = 5), rl, 20)[2].cache.st.s
        @test s20.B[4, :] == s10.B[4, :] && all(≈(1), sum(s20.B; dims = 1))
        # The self-confident rate reads the number of active assets.
        sc = ExponentiatedGradient(; eta = SelfConfidentRate())
        @test books(sc, rl, 20)[2].cache.st.s[2] == log(3)
        @test books(sc, rl, 21)[2].cache.st.s[2] == log(4)
        # A copy of the state shares no array, and a view cuts the iterate.
        _, o = books(BuyAndHold(), rl, 15)
        c = copy(o.cache.st)
        @test c.u == o.cache.st.u && c.u !== o.cache.st.u && c.n == 15
        @test sum(po.port_opt_view(c, [1, 4]).u) ≈ 1
        @test_throws ArgumentError po.merge_states(c, c)
        @test optimise(po.partial_fit!(po.partial_fit(o, rows(rl, 16:16)), rows(rl, 17:30))).w ==
              optimise(po.partial_fit!(o, rows(rl, 16:30))).w
    end

    @testset "The leader holds no departed asset" begin
        # The fourth asset wins at every row of the sample and departs at the last row.
        ad = trues(8, 4)
        ad[8, 4] = false
        Xd = 0.01 .* randn(StableRNG(3), 8, 4)
        Xd[:, 4] .= 0.2
        Xd[.!ad] .= NaN
        rdd = ReturnsResult(; nx = nx[1:4], X = Xd, ts = ts[1:8], pnl = panel(ad))
        rd3 = ReturnsResult(; nx = nx[1:3], X = Xd[:, 1:3], ts = ts[1:8])
        sel = NearestNeighbourMatch(; window = 1, neighbours = FractionOf(0.5))
        mr = MeanRisk(; obj = MaximumReturn(), opt = JuMPOptimiser(; slv = slv))
        for opt in (BestConstantRebalancedPortfolio(), mr)
            alg = FollowTheLeader(; sel = sel, opt = opt)
            a, b = optimise(OPS(; rule = alg), rdd), optimise(OPS(; rule = alg), rd3)
            @test isa(a.retcode, OptimisationSuccess) && a.w[4] == 0
            @test maxerr(a.w[1:3], b.w) < 1e-8
        end
        # A held optimiser that names the departed asset drops the name under `strict`.
        sets = UniverseSets(; dict = Dict("nx" => nx[1:4]))
        lc = LinearConstraintEstimator(; val = ["A1 + A4 >= 0.4"])
        jo = JuMPOptimiser(; slv = slv, lcse = lc, sets = sets, strict = true)
        lead = FollowTheLeader(; sel = sel, opt = MeanRisk(; opt = jo))
        w = optimise(OPS(; rule = lead), rdd)
        @test isa(w.retcode, OptimisationSuccess) && w.w[4] == 0
        # A sample that is too small gives the uniform portfolio over the active assets.
        none = FollowTheLeader(; sel = KernelMatch(; window = 1, radius = 1e-9),
                               gamma = 0.5)
        _, o7 = books(none, rdd, 7)
        u3 = o7.cache.w[1:3] ./ sum(o7.cache.w[1:3])
        @test books(none, rdd, 8)[1][8] ≈ [(1 / 3 .+ u3) ./ 2; 0]
        # Bounds that do not reach the budget on the active assets hold the step.
        low = BoundedAllocationSet(; wb = WeightBounds(; lb = 0.0, ub = 0.3))
        hold = OPS(; rule = FollowTheLeader(; sel = LastRows(; window = 3)), set = low)
        @test_logs (:warn, r"the 3 assets that the step can price") match_mode = :any optimise(hold,
                                                                                               rdd)
    end

    @testset "A row with no active asset" begin
        ao = trues(6, 3)
        ao[4, :] .= false
        Xo = 0.01 .* randn(StableRNG(6), 6, 3)
        Xo[.!ao] .= NaN
        ro = ReturnsResult(; nx = nx[1:3], X = Xo, ts = ts[1:6], pnl = panel(ao))
        for alg in (BuyAndHold(), ExponentiatedGradient(), GradientProjection(; eta = 5))
            w, _ = books(alg, ro, 6)
            # The step reads one at every asset, so it moves nothing.
            @test w[4] ≈ w[3]
            @test isa(optimise(OPS(; rule = alg), rows(ro, 1:4)).retcode,
                      OptimisationFailure)
            @test isa(optimise(OPS(; rule = alg), ro).retcode, OptimisationSuccess)
        end
        # A book that a hold keeps on departed assets alone is a failure, and the fallback
        # answers it.
        ah = trues(3, 3)
        ah[3, 1] = false
        Xh = 0.01 .* randn(StableRNG(8), 3, 3)
        Xh[3, 1] = NaN
        rh = ReturnsResult(; nx = nx[1:3], X = Xh, ts = ts[1:3], pnl = panel(ah))
        set = BoundedAllocationSet(; wb = WeightBounds(; lb = 0.0, ub = [1.0, 0.4, 0.4]))
        held(fb) = quiet(() -> optimise(OPS(; rule = BuyAndHold(), set = set,
                                            w0 = [1.0, 0.0, 0.0], fb = fb), rh))
        @test isa(held(nothing).retcode, OptimisationFailure)
        @test isa(held(EqualWeighted()).retcode, OptimisationSuccess)
        # A residue of a rounding on the active assets is no mass. The CI run of #2358 left
        # about 2e-16 there, and the read-out renormalised it to a book above the caps.
        function residue_head(noise)
            o = OPS(; rule = BuyAndHold(), set = set, w0 = [1.0, 0.0, 0.0])
            o = po.partial_fit!(o, rows(rh, 1:2))
            o.cache.w[2:3] .= noise
            o.cache.st.u[2:3] .= noise
            return quiet(() -> po.partial_fit!(o, rows(rh, 3:3)))
        end
        @test isa(optimise(residue_head([2.06e-16, 2.14e-16])).retcode, OptimisationFailure)
        # The iterate keeps the weight of the departed asset, and the restart takes the mass
        # of a whole book (#2480).
        @test residue_head([2.06e-16, 2.14e-16]).cache.st.u ≈ [0.5, 0.25, 0.25]
        # A real mass on the active assets is not enough when their bounds miss the budget:
        # the step holds the book of the departed asset, and no renormalisation of it lies in
        # the set.
        heldm(fb) = quiet(() -> optimise(OPS(; rule = BuyAndHold(), set = set,
                                             w0 = [0.8, 0.1, 0.1], fb = fb), rh))
        @test isa(heldm(nothing).retcode, OptimisationFailure)
        @test occursin("bounds", heldm(nothing).retcode.res)
        @test heldm(EqualWeighted()).w ≈ [0, 0.5, 0.5]
        # The same book under bounds that reach the budget reads out in proportion.
        free = BoundedAllocationSet(; wb = WeightBounds(; lb = 0.0, ub = [1.0, 0.6, 0.6]))
        rf = quiet(() -> optimise(OPS(; rule = BuyAndHold(), set = free,
                                      w0 = [0.8, 0.1, 0.1]), rh))
        @test isa(rf.retcode, OptimisationSuccess) && rf.w[1] == 0 && sum(rf.w) ≈ 1
    end

    @testset "The mask of the row meets the mask of a reader" begin
        # A forecaster that prices an inactive asset.
        fc = ForecastTracking(; me = StatedMean([0.01, 0.0, 0.02, 0.5]))
        Xm = 0.01 .* randn(StableRNG(7), 3, 4)
        Xm[:, 4] .= NaN
        amm = trues(3, 4)
        amm[:, 4] .= false
        rm = ReturnsResult(; nx = nx[1:4], X = Xm, ts = ts[1:3], pnl = panel(amm))
        w = optimise(OPS(; rule = fc), rm)
        @test isa(w.retcode, OptimisationSuccess) && w.w[4] == 0
        ref = OPS(; rule = ForecastTracking(; me = StatedMean([0.01, 0.0, 0.02])))
        @test maxerr(w.w[1:3],
                     optimise(ref, ReturnsResult(; nx = nx[1:3], X = Xm[:, 1:3])).w) < 1e-14
        # A forecaster that prices no active asset: the step is flat on them.
        x = po.MarkedRelatives([1.01, 0.99, 1.0, NaN], BitVector([1, 1, 1, 0]))
        u = fill(0.25, 4)
        set4 = resolve(BoundedAllocationSet(), 4)
        none = ForecastTracking(; me = StatedMean([NaN, NaN, NaN, 0.5]))
        _, wn = po.online_update!(none, nothing, u, x, rm, set4)
        @test wn ≈ [1 / 3, 1 / 3, 1 / 3, 0]
        # A hint of the same forecaster moves nothing.
        hint = GradientProjection(; eta = 1.0,
                                  predictor = ForecastGradient(;
                                                               me = StatedMean([NaN, NaN,
                                                                                NaN, 0.5])),
                                  obj = StatedLoss([1.0, 0.0, 0.0, 0.0]))
        st, wp = po.online_update!(hint, po.rule_state_seed(hint, u), u, x, rm, set4)
        @test wp == [st.v[1:3] ./ sum(st.v[1:3]); 0] && st.v[4] == 0.25
        # A loss that prices no active asset holds the step on them, and one that prices a
        # part steps on that part.
        part(g) = begin
            alg = GradientProjection(; eta = 0.1, obj = StatedLoss(g))
            return po.online_update!(alg, po.rule_state_seed(alg, u), u, x, nothing, set4)
        end
        @test part([NaN, NaN, NaN, 1.0])[2] ≈ [1 / 3, 1 / 3, 1 / 3, 0]
        @test part([1.0, 0.0, NaN, -9.0])[2] ≈ [0.45, 0.55, 0, 0]
        @test part([1.0, 0.0, NaN, -9.0])[1].u ≈ [0.225, 0.275, 0.25, 0.25]
        # A Risk Loss reads the book of the active assets that its prior prices.
        g = po.loss_gradient(RiskLoss(; r = Variance(; sigma = Matrix(Diagonal(1.0:4)))), u,
                             x,
                             ReturnsResult(; nx = nx[1:4],
                                           X = 0.01 .* randn(StableRNG(5), 6, 4)))
        @test g[1:3] ≈ 2 .* (1:3) ./ 3 && isnan(g[4])
    end

    @testset "The relisting rule and the restart rule of the head (#2346, #2480)" begin
        # The first asset is out of the step at rows 11 to 20, and the second lists at row 15.
        Tl, Nl = 30, 5
        aq = trues(Tl, Nl)
        aq[11:20, 1] .= false
        aq[1:14, 2] .= false
        Xq = 0.01 .* randn(StableRNG(12), Tl, Nl) .+ 0.001
        Xq[.!aq] .= NaN
        rq = ReturnsResult(; nx = nx[1:Nl], X = Xq, ts = ts[1:Tl], pnl = panel(aq))
        # The defaults, the refusal and the view.
        o = OPS()
        @test o.relist === ResumeRelisting() && o.restart === UniformRestart()
        @test_throws ArgumentError OPS(; relist = ZeroRelisting())
        v = po.port_opt_view(OPS(; relist = ResetRelisting(), restart = nothing), 1:2)
        @test v.relist === ResetRelisting() && isnothing(v.restart)
        @test isnothing(BuyAndHold().relist) &&
              BuyAndHold(; relist = ZeroRelisting()).relist === ZeroRelisting()
        @test po.projection_step_relist(nothing) === ResumeRelisting() &&
              po.projection_step_restart(nothing) === UniformRestart() &&
              isnothing(po.projection_step_start(nothing))
        reset = (; relist = ResetRelisting())
        # Every rule keeps an iterate: under the default rule the asset keeps its weight in
        # the gap, and under the reset it holds its share of the Start Allocation, 1 / 5.
        iterates = (PassiveAggressiveMeanReversion(), AntiCorrelation(; window = 2),
                    FollowTheLeader(; sel = LastRows(; window = 5), gamma = 0.5),
                    MovingAverageReversion(), TransactionCostOptimisation(), BuyAndHold(),
                    ExponentiatedGradient(), AggregatingAlgorithm())
        # The weight is the one after the row of the departure: a rule whose book is on the
        # departed asset alone restarts at that row, and the iterate halves the weight.
        for alg in iterates
            _, o10 = quiet(() -> books(alg, rq, 10))
            _, o11 = quiet(() -> books(alg, rq, 11))
            _, o20 = quiet(() -> books(alg, rq, 20))
            _, r20 = quiet(() -> books(alg, rq, 20; reset...))
            @test o20.cache.st.u[1] == o11.cache.st.u[1] && o20.cache.w[1] == 0
            @test o11.cache.st.u[1] >= o10.cache.st.u[1] / 2 - 1e-12
            @test r20.cache.st.u[1] ≈ sum(r20.cache.st.u) / 5 && r20.cache.w[1] == 0
            @test sum(o20.cache.st.u) ≈ 1 && sum(r20.cache.st.u) ≈ 1
        end
        # A leader cannot price the asset while its sample holds a row at which the asset was
        # inactive, so the asset stays out of the step to row 24, and the iterate keeps its
        # entry. At row 25 the damped mix gives it the parked entry (#2358 review).
        ftl = FollowTheLeader(; sel = LastRows(; window = 5), gamma = 0.5)
        wlead, _ = quiet(() -> books(FollowTheLeader(; sel = LastRows(; window = 5)), rq,
                                     25))
        for kw in ((;), reset)
            wf, _ = quiet(() -> books(ftl, rq, 25; kw...))
            _, o24 = quiet(() -> books(ftl, rq, 24; kw...))
            u24 = o24.cache.st.u
            @test all(t -> iszero(wf[t][1]), 11:24) && sum(u24) ≈ 1
            u10 = quiet(() -> books(ftl, rq, 10))[2].cache.st.u[1]
            @test u24[1] ≈ (isempty(kw) ? u10 : 1 / 5)
            @test wf[25][1] ≈ 0.5 * wlead[25][1] + 0.5 * u24[1]
        end
        # The confidence-weighted reversion keeps the variance and the mean, or resets both.
        s10 = books(ConfidenceWeightedMeanReversion(), rq, 10)[2].cache.st
        s11 = books(ConfidenceWeightedMeanReversion(), rq, 11)[2].cache.st
        s20 = books(ConfidenceWeightedMeanReversion(), rq, 20)[2].cache.st
        t20 = books(ConfidenceWeightedMeanReversion(), rq, 20; reset...)[2].cache.st
        @test s20.sigma[1] == s10.sigma[1] && s20.u[1] == s11.u[1] && s11.u[1] ≈ 0.4
        @test t20.sigma[1] ≈ 1 / 25 && t20.u[1] ≈ 1 / 5 && sum(t20.sigma) ≈ 1 / 5
        # The adaptive subgradient keeps the gradient mass and the weight, or resets both.
        a10 = books(AdaptiveSubgradient(), rq, 10)[2].cache.st
        a20 = books(AdaptiveSubgradient(), rq, 20)[2].cache.st
        b20 = books(AdaptiveSubgradient(), rq, 20; reset...)[2].cache.st
        @test a20.s[1] == a10.s[1] && a20.u[1] == a10.u[1] && a10.s[1] > 0
        @test iszero(b20.s[1]) && b20.u[1] ≈ 1 / 5
        # The wealth of the weak aggregating algorithm and of the top k: the return of the
        # fund, or the seed.
        for alg in (WeakAggregatingAlgorithm(), TopK(; k = 3))
            w20, o20 = books(alg, rq, 20)
            g10 = books(alg, rq, 10)[2].cache.st.G[1]
            act(t) = aq[t, :]
            fund = sum(t -> log(dot(w20[t - 1][act(t)] ./ sum(w20[t - 1][act(t)]),
                                    1 .+ Xq[t, act(t)])), 11:20)
            @test o20.cache.st.G[1] ≈ g10 + fund
            @test iszero(books(alg, rq, 20; reset...)[2].cache.st.G[1])
        end
        # The Newton step: the gradient of the learner, or the seed of the sums.
        n10 = books(NewtonStep(), rq, 10)[2].cache.st
        n20 = books(NewtonStep(), rq, 20)[2].cache.st
        m20 = books(NewtonStep(), rq, 20; reset...)[2].cache.st
        @test n20.b[1] ≈ n10.b[1] + 20 && n20.A[1, 1] ≈ n10.A[1, 1] + 10
        @test m20.A[1, :] == [1, 0, 0, 0, 0] &&
              m20.A[:, 1] == [1, 0, 0, 0, 0] &&
              iszero(m20.b[1])
        # The two rules move the asset when it lists again.
        for alg in
            (BuyAndHold(), NewtonStep(), WeakAggregatingAlgorithm(), AdaptiveSubgradient())
            @test books(alg, rq, 21)[1][21][1] != books(alg, rq, 21; reset...)[1][21][1]
        end
        # A direct call with no state keeps no iterate.
        x = po.MarkedRelatives([NaN, 1.01, 0.99, 1.0, 1.02], BitVector([0, 1, 1, 1, 1]))
        set5 = resolve(BoundedAllocationSet(), 5)
        for alg in (PassiveAggressiveMeanReversion(), AntiCorrelation(; window = 2),
                    ForecastTracking(; me = StatedMean(fill(0.01, 5))))
            st, wn = po.online_update!(alg, nothing, fill(0.2, 5), x, nothing, set5)
            @test isnothing(st) && wn[1] == 0 && sum(wn) ≈ 1
        end
        # A buy-and-hold of its own: the literal zero never buys the asset again, and never
        # buys an asset that lists after the start.
        z = BuyAndHold(; relist = ZeroRelisting())
        wz, oz = books(z, rq, Tl)
        @test all(t -> iszero(wz[t][1]), 11:Tl) && all(t -> iszero(wz[t][2]), 1:Tl)
        @test sum(oz.cache.st.u) ≈ 1 && iszero(oz.cache.st.u[1])
        wd, _ = books(BuyAndHold(), rq, Tl)
        @test wd[21][1] > 0.1 && wd[15][2] > 0.1
        # It takes its own rule over the rule of the head.
        _, oh = books(BuyAndHold(; relist = ResumeRelisting()), rq, 20; reset...)
        @test oh.cache.st.u[1] == books(BuyAndHold(), rq, 10)[2].cache.st.u[1]
        # A book whose every asset departs (#2480): the iterate keeps the parked weights in
        # proportion, the restart takes the mass of a whole book, and the asset comes back.
        ah2 = trues(Tl, Nl)
        ah2[11:20, 1:2] .= false
        Xh2 = copy(Xq)
        Xh2[.!ah2] .= NaN
        Xh2[ah2 .& .!aq] .= 0.001
        rh2 = ReturnsResult(; nx = nx[1:Nl], X = Xh2, ts = ts[1:Tl], pnl = panel(ah2))
        for alg in (BuyAndHold(), ExponentiatedGradient())
            for (w0, data) in (([1.0, 0, 0, 0, 0], rq), ([0.6, 0.4, 0, 0, 0], rh2))
                w10, o10 = books(alg, data, 10; w0 = w0)
                _, o11 = books(alg, data, 11; w0 = w0)
                u = o11.cache.st.u
                k = findall(>(0), w0)
                @test u[k] ≈ o10.cache.st.u[k] ./ 2 && sum(u) ≈ 1
                @test isapprox(u[k[1]] / sum(u[k]), w10[10][k[1]] / sum(w10[10][k]))
                @test o11.cache.w[k] == zeros(length(k)) && success(o11)
                w21, _ = books(alg, data, 21; w0 = w0)
                @test isapprox(w21[21][1], 0.5 * w10[10][1]; rtol = 0.1)
            end
        end
        # The restart rules: uniform, the Start Allocation, and none.
        crp = ConstantRebalancedPortfolio(; w = [1.0, 0, 0, 0, 0])
        start = [0.1, 0.1, 0.5, 0.2, 0.1]
        wu, _ = books(crp, rq, 11; w0 = start)
        ws, _ = books(crp, rq, 11; w0 = start, restart = StartAllocationRestart())
        # At row 11 the first two assets are out of the step.
        @test wu[11] ≈ [0, 0, 1 / 3, 1 / 3, 1 / 3]
        @test ws[11] ≈ [0, 0, 0.5, 0.2, 0.1] ./ 0.8
        wn, on = quiet(() -> books(BuyAndHold(), rq, 15; w0 = [1.0, 0, 0, 0, 0],
                                   restart = nothing))
        @test wn[15] ≈ [1, 0, 0, 0, 0] && !success(on) && on.cache.st.u ≈ [1, 0, 0, 0, 0]
        fbk = quiet(() -> optimise(OPS(; rule = BuyAndHold(), w0 = [1.0, 0, 0, 0, 0],
                                       restart = nothing, fb = EqualWeighted()),
                                   rows(rq, 1:15)))
        @test isa(fbk.retcode, OptimisationSuccess) && fbk.w[1] == 0
        wb, ob = books(BuyAndHold(), rq, 21; w0 = [1.0, 0, 0, 0, 0], restart = nothing)
        @test success(ob) && wb[21][1] ≈ 1
        # The helpers of the rules.
        imsk = BitVector([0, 1, 1])
        out = zeros(3)
        @test po.relisted_iterate!(out, ResetRelisting(), [0.5, 0.25, 0.25], [0, 0.5, 0.5],
                                   imsk, [2.0, 1.0, 1.0], nothing) ≈ [0.5, 0.25, 0.25]
        @test po.relisted_iterate!(out, ResetRelisting(), [0.5, 0.25, 0.25], [0, 0.5, 0.5],
                                   imsk, [1.0, 1.0], nothing) ≈ [1 / 3, 1 / 3, 1 / 3]
        @test po.relisted_iterate!(out, ZeroRelisting(), [0.5, 0.25, 0.25], [0, 0.2, 0.8],
                                   imsk, nothing, nothing) ≈ [0, 0.2, 0.8]
        # A book with no mass on the active assets earns the return of the uniform start there.
        xg = po.MarkedRelatives([NaN, 1.1, 0.9], imsk)
        @test po.relisted_log_wealth!(zeros(3), [1.0, 0, 0], xg, nothing) ≈
              [0, log(1.1), log(0.9)]
        @test po.relisted_log_wealth!(zeros(3), [0.2, 0.2, 0.6], xg, nothing) ≈
              [log(0.2 * 1.1 / 0.8 + 0.6 * 0.9 / 0.8), log(1.1), log(0.9)]
        # A held step returns a book with no mass on the mask: the mask then takes its mass
        # at the start of the restart rule.
        @test po.relisted_iterate!(out, ResumeRelisting(), [0.5, 0.5, 0], [1.0, 0, 0], imsk,
                                   nothing, nothing) ≈ [0.5, 0.25, 0.25]
        rstep(w0) = po.ProjectionStep(; ts = 1, restart = StartAllocationRestart(), w0 = w0)
        @test po.investable_start([1.0, 0, 0], imsk, rstep([0.2, 0.2, 0.6])) ≈ [0.25, 0.75]
        @test po.investable_start([1.0, 0, 0], imsk, nothing) == [0.5, 0.5]
        @test po.investable_start([1.0, 0, 0], imsk, rstep([0.5, 0.5])) == [0.5, 0.5]
        @test po.relisted_zero!([1.0, 2.0], nothing, nothing) == [1.0, 2.0]
        @test !po.holds_book(nothing, [1.0, 0], [1.0, 1.0]) &&
              !po.holds_book(UniformRestart(), [1.0, 0], x)
    end

    @testset "A window that covers no asset states no universe (#2501)" begin
        # The sixth asset lists at row 16, the fifth departs at row 25, and the first four
        # depart at rows 30 to 35. From row 30 on, no asset that is active at the row is
        # listed and quoted at every row that the head holds.
        Tc, Nc = 40, 6
        Xc = 0.01 .* randn(StableRNG(2485), Tc, Nc)
        ac = trues(Tc, Nc)
        ac[1:15, 6] .= false
        ac[25:40, 5] .= false
        ac[30:35, 1:4] .= false
        Xc[.!ac] .= NaN
        rc = ReturnsResult(; nx = nx[1:Nc], X = Xc, ts = ts[1:Tc], pnl = panel(ac))
        ma50 = MovingAverage(; window = 50)
        leaders = [FollowTheLeader(),
                   FollowTheLeader(; sel = KernelMatch(; window = 2, radius = 0.05),
                                   gamma = 0.1),
                   FollowTheLeader(; sel = CorrelationMatch(; window = 2)),
                   FollowTheLeader(; opt = MeanRisk(; opt = JuMPOptimiser(; slv = slv)))]
        readers = [LocalAdaptiveLearning(), AdaptiveInputCompositeTrend(),
                   ForecastTracking(; me = PriceLevelExpectedReturns(; stat = ma50)),
                   ForecastReversion(; scale = ma50),
                   ExponentiatedGradient(; obj = RiskLoss()),
                   GradientProjection(; eta = 1.0, obj = RiskLoss(; window = 40))]
        for alg in [leaders; readers]
            w, o = quiet(() -> books(alg, rc, Tc))
            @test success(o)
            # At row 30 the sixth asset is the one active asset.
            @test w[30] ≈ [0, 0, 0, 0, 0, 1]
            @test all(t -> iszero(w[t][5]), 25:Tc)
        end
        # The leader of a sample that covers no asset plays the uniform start on the mask, as
        # on a sample with too few rows. At row 36 the prefix holds an inactive row of each of
        # the first four assets, and a gap of the sixth.
        @test books(FollowTheLeader(), rc, 36)[1][36] ≈ [0.2, 0.2, 0.2, 0.2, 0, 0.2]
        # A reader that prices no asset states no universe.
        r37 = rows(rc, 1:37)
        x37 = po.row_relatives(Xc[37, :], ac[37, :])
        u = fill(1 / Nc, Nc)
        @test po.forecast_relative(LocalAdaptiveLearning().me, nothing, x37, r37,
                                   nothing) == (nothing, ones(Nc))
        @test po.scale_relative(ma50, x37, r37, nothing) == ones(Nc)
        @test po.loss_gradient(RiskLoss(; window = 40), u, x37, r37) == zeros(Nc)
        @test po.loss_mask(RiskLoss(; window = 40), u, x37, r37) == ac[37, :]
        # The refusal of a window that covers an asset, and every other error, pass through.
        refuse = () -> throw(IsEmptyError("no asset"))
        none = () -> 0
        @test po.covered_window_fit(refuse, none, fill(NaN, 3, 2), nothing, nothing) == 0
        @test po.covered_window_fit(() -> 1, none, ones(3, 2), nothing, nothing) == 1
        @test_throws IsEmptyError po.covered_window_fit(refuse, none, ones(3, 2), nothing,
                                                        nothing)
        @test_throws DomainError po.covered_window_fit(() -> throw(DomainError(1)), none,
                                                       fill(NaN, 3, 2), nothing, nothing)
        @test po.covered_window_fit(refuse, none, r37, EmpiricalPrior()) == 0
        # A prior that prices no asset of a covered window states no universe too, as a
        # batch solve does (#2559). A mean in its own warm-up is `NaN` at every asset.
        noinv = () -> throw(NoInvestableAssetError("no asset"))
        @test po.covered_window_fit(noinv, none, ones(3, 2), nothing, nothing) == 0
        @test po.covered_window_fit(noinv, none, rows(rc, 1:5), EmpiricalPrior()) == 0
        pew = EmpiricalPrior(; me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 8))
        r5 = rows(rc, 1:5)
        x5 = po.row_relatives(Xc[5, :], ac[5, :])
        @test po.window_covers_an_asset(r5, pew)
        @test all(isnan, prior(pew, r5).mu)
        @test po.loss_gradient(RiskLoss(; pe = pew), u, x5, r5) == zeros(Nc)
        res5 = optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv, pe = pew)), r5)
        @test isa(res5.retcode, OptimisationFailure)
    end

    @testset "A gap of the benchmark in the frame of a reader (#2503)" begin
        Tb, Nb = 25, 6
        Xb = 0.01 .* randn(StableRNG(7), Tb, Nb)
        Bb = 0.005 .* randn(StableRNG(1), Tb)
        Bb[20] = NaN
        rb = ReturnsResult(; nx = nx[1:Nb], X = Xb, nb = ["BM"], B = Bb, ts = ts[1:Tb])
        keep = setdiff(1:Tb, 20)
        sb = po.ProjectionStep(OPS(; rule = LocalAdaptiveLearning(),
                                   x_src = ExcessSource()), rb, rb.ts[end])
        xb = po.row_relatives(Xb[Tb, :] .- Bb[Tb], nothing)
        ma50 = MovingAverage(; window = 50)
        lal = LocalAdaptiveLearning().me
        refuse = () -> throw(IsEmptyError("no asset"))
        none = () -> 0
        # (a) The refit arm cuts the row of a gap of a vector benchmark, as the batch prior
        # does under the Shared Series rule, so the forecast is the forecast of the other
        # rows. Before #2503 every window that held the row raised.
        @test po.forecast_relative(lal, nothing, xb, rb, sb) ==
              po.forecast_relative(lal, nothing, xb, rows(rb, keep), sb)
        @test po.scale_relative(ma50, xb, rb, sb) ==
              po.scale_relative(ma50, xb, rows(rb, keep), sb)
        # A fixed observation weight of the forecaster loses the row too.
        mew = SimpleExpectedReturns(; w = StatsBase.aweights(collect(1.0:Tb)))
        mek = SimpleExpectedReturns(; w = StatsBase.aweights(collect(1.0:Tb)[keep]))
        @test po.forecast_relative(mew, nothing, xb, rb, sb) ==
              po.forecast_relative(mek, nothing, xb, rows(rb, keep), sb)
        # A window whose every row has a gap keeps no row: the forecast is flat, and the
        # scale is the identity.
        r20 = rows(rb, 20:20)
        @test po.forecast_relative(lal, nothing, xb, r20, sb) == (nothing, ones(Nb))
        @test po.scale_relative(ma50, xb, r20, sb) == ones(Nb)
        # The fold arm folds nothing at such a row, so its state is the state of the rows
        # with no gap.
        ema = ExponentialMovingAverageReversion().me
        fold(r) = foldl((st, t) -> first(po.forecast_relative(ema, st, xb, rows(r, 1:t),
                                                              sb)), 1:size(r.X, 1);
                        init = po.forecaster_seed(ema))
        @test isequal(fold(rb).me.cache.stat, fold(rows(rb, keep)).me.cache.stat)
        # (b) A gap of a matrix benchmark at every asset of row 10 is a gap of each asset in
        # the Excess Frame, so a window that holds it covers no asset, and the reader falls
        # back as for a listing gap. The raw frame covers every asset.
        Bm = 0.005 .* randn(StableRNG(3), Tb, Nb)
        Bm[10, :] .= NaN
        rbm = ReturnsResult(; nx = nx[1:Nb], X = Xb, nb = nx[1:Nb], B = Bm, ts = ts[1:Tb])
        pex = EmpiricalPrior(; x_src = ExcessSource())
        u = fill(1 / Nb, Nb)
        @test po.loss_gradient(RiskLoss(; pe = pex), u, xb, rbm) == zeros(Nb)
        @test isnothing(po.loss_mask(RiskLoss(; pe = pex), u, xb, rbm))
        @test all(isfinite, po.loss_gradient(RiskLoss(; pe = pex), u, xb, rows(rbm, 11:Tb)))
        @test po.forecast_relative(lal, nothing, xb, rbm, sb) == (nothing, ones(Nb))
        @test !po.window_covers_an_asset(rbm, pex)
        @test po.window_covers_an_asset(rbm, EmpiricalPrior())
        @test po.covered_window_fit(refuse, none, rbm, pex) == 0
        @test_throws IsEmptyError po.covered_window_fit(refuse, none, rbm, EmpiricalPrior())
        # A window whose every row has a gap of a vector benchmark covers no asset in the
        # Excess Frame.
        @test !po.window_covers_an_asset(r20, pex)
        @test po.window_covers_an_asset(r20, EmpiricalPrior())
        # A JuMP leader reads the frame of each member of its chain, and the end of the
        # chain covers.
        jraw = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
        jex = MeanRisk(; opt = JuMPOptimiser(; slv = slv, pe = pex))
        @test po.window_covers_an_asset(rbm, jraw)
        @test !po.window_covers_an_asset(rbm, MeanRisk(; opt = jraw.opt, fb = jex))
        @test po.window_covers_an_asset(rbm, nothing)
        # The batch solve reads the same frame: where the leader falls back, the batch solve
        # fails and its fallback answers. The raw frame covers every asset and solves.
        @test isa(optimise(jex, rbm).retcode, OptimisationFailure)
        @test isa(optimise(jraw, rbm).retcode, OptimisationSuccess)
        jfb = optimise(MeanRisk(; opt = jex.opt, fb = EqualWeighted()), rbm)
        @test jfb.w == fill(1 / Nb, Nb)
        @test isa(jfb.fb[1][2].retcode, OptimisationFailure)
        # Whole folds: each reader in the Excess Frame runs, where it raised before #2503.
        for alg in [LocalAdaptiveLearning(), ExponentialMovingAverageReversion(),
                    ForecastReversion(; scale = ma50),
                    ExponentiatedGradient(; obj = RiskLoss(; pe = pex)),
                    FollowTheLeader(; opt = jex)], r in (rb, rbm)

            _, o = quiet(() -> books(alg, r, Tb; x_src = ExcessSource()))
            @test success(o)
        end
    end

    @testset "A programme set whose prior covers no asset holds the step (#2502)" begin
        # The fixture of #2501: from row 30 on, every asset has a gap or an inactive row in
        # the rows that the head holds, so the prior of the set over them prices no asset.
        Tc, Nc = 40, 6
        Xc = 0.01 .* randn(StableRNG(2485), Tc, Nc)
        ac = trues(Tc, Nc)
        ac[1:15, 6] .= false
        ac[25:40, 5] .= false
        ac[30:35, 1:4] .= false
        Xc[.!ac] .= NaN
        rc = ReturnsResult(; nx = nx[1:Nc], X = Xc, ts = ts[1:Tc], pnl = panel(ac))
        set = ProgrammeAllocationSet(; slv = slv,
                                     r = Variance(;
                                                  settings = RiskMeasureSettings(;
                                                                                 ub = 1.0)))
        leader = FollowTheLeader(; opt = MeanRisk(; opt = JuMPOptimiser(; slv = slv)),
                                 sel = LastRows(; window = 5))
        for alg in (ExponentiatedGradient(), leader)
            o = OPS(; rule = alg, set = set)
            rcs = map(1:Tc) do t
                o = quiet(() -> po.partial_fit!(o, rows(rc, t:t)))
                return optimise(o).retcode
            end
            # The step at row 30 holds the book of the departed fifth asset, so the
            # Recursion Result fails there, and the fallback answers it. At row 36 the first
            # four assets are active again, and the held book lies on them.
            @test isa(rcs[29], OptimisationSuccess)
            @test isa(rcs[30], OptimisationFailure)
            @test isa(rcs[36], OptimisationSuccess)
            @test occursin("Coverage Universe", o.cache.hold.reason)
        end
        rset = resolve(set, Nc)
        reason, pr = po.allocation_set_ready(rset, rows(rc, 1:30))
        @test occursin("Coverage Universe", reason) && isnothing(pr)
        reason, pr = po.allocation_set_ready(rset, rows(rc, 1:29))
        @test isnothing(reason) && isa(pr, po.AbstractPriorResult)
        @test po.allocation_set_ready(rset, nothing) == (nothing, nothing)
        @test occursin("two", first(po.allocation_set_ready(rset, rows(rc, 1:1))))
        # A direct call of the entry still raises the refusal of the fit.
        @test_throws IsEmptyError po.resolve_projection_entry(rset, fill(1 / Nc, Nc),
                                                              rows(rc, 1:30))
    end

    @testset "The helpers" begin
        r = [0.1, NaN, 0.2]
        @test po.row_relatives(r, nothing) == [1.1, 1.0, 1.2]
        @test isequal(po.row_relatives(r, [true, true, false]), [1.1, 1.0, NaN])
        @test po.row_relatives(r, falses(3)) == [1.1, 1.0, 1.2]
        @test eltype(po.row_relatives(Float32[0.1, 0.2], [true, false])) == Float32
        # The mark is in the type: a row with no inactive asset is a plain vector, whose
        # mask is `nothing` and reads no entry.
        @test po.row_relatives(r, trues(3)) isa Vector{Float64}
        @test po.row_relatives(r, falses(3)) isa Vector{Float64}
        @test po.relative_mask(po.row_relatives(r, [true, false, true])) == [1, 0, 1]
        @test isnothing(po.relative_mask([1.1, NaN]))
        @test_throws DimensionMismatch po.MarkedRelatives([1.0, NaN], BitVector([1, 0, 0]))
        @test_throws DomainError po.MarkedRelatives([1.0, 1.0], trues(2))
        @test_throws DomainError po.MarkedRelatives([NaN, NaN], falses(2))
        imsk = BitVector([1, 0])
        x = po.MarkedRelatives([1.1, NaN], imsk)
        @test po.relative_mask(x) === imsk && po.investable_mask(x) == imsk
        @test po.cash_relative(x) == [1.1, 1.0]
        @test po.cash_relative(r[[1, 3]]) == r[[1, 3]]
        @test po.price_adjusted_allocation([0.5, 0.5], x) ≈ [0.55, 0.5] ./ 1.05
        w = [0.25, 0.75]
        @test po.renormalised_view(w, nothing) === w
        # A part whose mass is a rounding has no proportion, at any scale of the vector.
        @test po.below_rounding(4e-16, [1.0, 4e-16])
        @test !po.below_rounding(1e-14, [1.0, 1e-14])
        @test !po.below_rounding(1e-20, [1e-12, 1e-20])
        @test po.below_rounding(0, [1, 0]) &&
              !po.below_rounding(1 // 10^9, [1 // 1, 0 // 1])
        @test po.renormalised_view([1.0, 1e-16, 3e-16], [2, 3]) == [0.5, 0.5]
        @test po.renormalised_view([1.0, 1e-14, 3e-14], [2, 3]) ≈ [0.25, 0.75]
        @test po.renormalised_view([1e-12, 1e-20, 3e-20], [2, 3]) ≈ [0.25, 0.75]
        @test po.parked_iterate([1.0, 1e-16, 3e-16], [0.0, 0.2, 0.8], BitVector([0, 1, 1]),
                                nothing) ≈ [0.5, 0.1, 0.4]
        @test po.investable_belief(w, nothing) === w
        @test po.investable_belief(w, imsk) == [1.0]
        b = copy(w)
        @test po.rate_step!(b, 0.5, x, imsk, nothing) == 1.1 && b == w
        @test isequal(po.loss_gradient(LogWealth(), w, x, nothing), [-1.0, NaN])
        m3 = BitVector([1, 1, 0])
        xm = po.mixed_relatives(po.MarkedRelatives([1.2, 1.0, NaN], m3), 0.2)
        @test isequal(xm, [0.9 * 1.2 + 0.1 * 1.2, 1.02, NaN]) && po.relative_mask(xm) == m3
        @test po.mixed_relatives([1.2, 1.0], 0.2) == xm[1:2]
        @test po.investable_gradient([NaN, 1.0], x) == ([0.0, 0.0], imsk)
        st = po.AllocationIterateState(0, w)
        wh = [0.3, 0.7]
        @test po.price_adjusted_iterate(st, w, wh, [1.0, 1.0], nothing, nothing) === wh
        @test po.price_adjusted_iterate(st, copy(w), wh, [1.0, 1.0], nothing, nothing) == w
        @test po.price_adjusted_iterate(st, w, wh, x, imsk, nothing) == [1.0, 0.0]
        # A blend at a mask projects on every set, because a held expert can be outside it.
        set2 = resolve(BoundedAllocationSet(), 2)
        e = EuclideanProjection()
        @test po.blend_projection(e, set2, w, wh, nothing, nothing) === w
        @test po.blend_projection(e, set2, w, wh, imsk, nothing) == [1.0, 0.0]
    end
end
