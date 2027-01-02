#=
A `SeedWindow` in a part of an `OnlinePortfolioSelection` that the head fits again at each step
(#3164).

The rule keeps the window of the first fit, and a new fit has no first fit to remember. So the
window rolled with each row, with no message. The constructor of the part refuses it by name. A
forecaster that folds keeps it, which `test_42e_blend_online.jl` measures against the batch pass.

The same parts refuse an `Online` (#3094). The head holds the rows, so the wrapper got no buffer, and
the first step that fitted the part raised a `MethodError` that named no cause.
=#
@testset "A seed window in a part that the head fits again (#3164)" begin
    using Test, PortfolioOptimisers, StableRNGs, Dates
    PO = PortfolioOptimisers
    seed, roll = SeedWindow(), RollingWindow()
    ew = ExpWeightedExpectedReturns(; decay = 0.95, min_obs = 5)
    mean_of(rule) = WindowedExpectedReturns(; me = ew, window = 10, rule = rule)
    prior_of(rule) = EmpiricalPrior(; me = mean_of(rule))
    again(rule) = PriorExpectedReturns(; pe = prior_of(rule))
    ve_of(rule) = WindowedVariance(; window = 10, rule = rule)
    ce_of(rule) = WindowedCovariance(; ce = PortfolioOptimisersCovariance(), window = 10,
                                     rule = rule)
    # The message of a call that must raise an `ArgumentError`, alone or from a fold.
    function message(f)
        try
            f()
        catch e
            return sprint(showerror, e)
        end
        return "no error"
    end
    # The constructor `f` takes the rolling window, and names the seed window at `path`.
    function refused(f, path)
        f(roll)
        @test_throws ArgumentError f(seed)
        msg = message(() -> f(seed))
        return occursin("`SeedWindow` at `$path`", msg) &&
               occursin("`RollingWindow()`", msg)
    end

    @testset "The forecaster of each rule" begin
        for rule in (ForecastReversion, ForecastTracking, KernelTrendTracking,
                     TransactionCostOptimisation, ShortTermSparsePortfolio, ForecastGradient)
            @test refused(w -> rule(; me = again(w)), "me.pe.me.rule")
            # A forecaster that folds keeps the window of its first fit.
            @test rule(; me = mean_of(seed)).me.rule === seed
        end
        # The variance estimator of the implied volatilities is a field of an algorithm.
        iv(w) = ImpliedVolatility(; ppy = 252,
                                  predictor = ImpliedVolatilityRegression(; ve = ve_of(w)))
        @test refused(w -> ForecastTracking(;
                                            me = PriorExpectedReturns(;
                                                                      pe = EmpiricalPrior(;
                                                                                          ce = iv(w)))),
                      "me.pe.ce.predictor.ve.rule")
        # The rolling window gives the numbers that the seed window gave.
        X = 0.01 .* randn(StableRNG(3_164), 40, 3)
        @test PO.mean(again(seed), X) == PO.mean(again(roll), X)
        # The regression target of this statistic reads the assets of one row, and no window
        # over the rows, so the rule takes it as a forecaster and as a scale.
        trend = KernelTrendPattern(; target = ElasticNet(; ve = ve_of(seed)))
        me = PriceLevelExpectedReturns(; stat = trend)
        @test ForecastReversion(; me = me, scale = trend).scale === trend
    end

    @testset "The rules over rules" begin
        # An expert and a base rule are rules, so their own constructors refuse the window.
        @test refused(w -> ExpertMixture(;
                                         experts = [ExponentiatedGradient(),
                                                    ForecastTracking(; me = again(w))]),
                      "me.pe.me.rule")
        @test refused(w -> FollowTheLeadingHistory(;
                                                   rule = MirrorDescent(;
                                                                        obj = RiskLoss(;
                                                                                       pe = prior_of(w)))),
                      "pe.me.rule")
    end

    @testset "The Risk Loss" begin
        @test refused(w -> RiskLoss(; pe = prior_of(w)), "pe.me.rule")
        moment(w) = LowOrderMoment(; moment = SecondMoment(; ve = ve_of(w)))
        @test refused(w -> RiskLoss(; r = moment(w)), "r.moment.ve.rule")
        @test refused(w -> RiskLoss(; r = [Variance(), moment(w)]), "r[2].moment.ve.rule")
        ucs(w) = UncertaintySetVariance(; ucs = NormalUncertaintySet(; pe = prior_of(w)))
        @test refused(w -> RiskLoss(; r = ucs(w)), "r.ucs.pe.me.rule")
        # The window of a Descriptor or of `cre` belongs to one observation. The walk enters each
        # field, as the one of `Online` does, so it refuses the window there too.
        cap = CompositeExposure(; descriptors = [LogMarketCap()], family = "style")
        vol(w) = CompositeExposure(; family = "style",
                                   descriptors = [ExpWeightedVolatility(; ce = ve_of(w))])
        cre(w) = CrossSectionalTargetRegression(; solve = UncheckedSolve(),
                                                target = ElasticNet(; ve = ve_of(w)))
        csfp(factor; kw...) = CrossSectionalFactorPrior(; min_assets = 5,
                                                        factors = ["style" => factor],
                                                        kw...)
        @test refused(w -> RiskLoss(; pe = csfp(vol(w))),
                      "pe.factors[1].descriptors[1].ce.rule")
        @test refused(w -> RiskLoss(; pe = csfp(cap; cre = cre(w))),
                      "pe.cre.target.ve.rule")
        # A step builds the loss again, so a tree with no seed window costs nothing.
        for slots in ((; r = Variance(), pe = EmpiricalPrior()),
                      (; pe = EmpiricalPrior(), cbe = PO.ConstraintBlock(), r = nothing, ret = nothing))
            @test Base.infer_return_type(PO.seed_window_path, Tuple{typeof(slots)}) ===
                  Nothing
        end
    end

    slv = Solver(; solver = nothing)
    @testset "The programme set" begin
        set(; kw...) = ProgrammeAllocationSet(; slv = slv, kw...)
        @test refused(w -> set(; pe = prior_of(w)), "pe.me.rule")
        ub = RiskMeasureSettings(; ub = 0.1)
        @test refused(w -> set(;
                               r = LowOrderMoment(; settings = ub,
                                                  moment = SecondMoment(; ve = ve_of(w)))),
                      "r.moment.ve.rule")
        ucs(w) = NormalUncertaintySet(; pe = prior_of(w))
        @test refused(w -> set(; ret = ArithmeticReturn(; ucs = ucs(w))),
                      "ret.ucs.pe.me.rule")
        cte(w) = CentralityConstraint(;
                                      A = CentralityEstimator(;
                                                              pl = NetworkEstimator(;
                                                                                    ce = ce_of(w))))
        @test refused(w -> set(; cte = cte(w)), "cbe.cte.A.pl.ce.rule")
    end

    leader(pe; kw...) = MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv), kw...)
    ftl(pe; kw...) = FollowTheLeader(; opt = leader(pe; kw...))
    @testset "The leader, and its fallback" begin
        @test refused(w -> ftl(prior_of(w)), "opt.opt.pe.me.rule")
        @test refused(w -> ftl(EmpiricalPrior(); fb = leader(prior_of(w))),
                      "opt.fb.opt.pe.me.rule")
        # The cle reads the entries of the windows of one step, and no row of the head.
        sel = ClusterMatch(; cle = ClustersEstimator(; ce = ce_of(seed)))
        @test FollowTheLeader(; sel = sel).sel === sel
    end

    @testset "A schedule in a field of the leader" begin
        vals(w) = [EmpiricalPrior(), prior_of(w)]
        @test refused(w -> ftl(TimeDependent(vals(w))), "opt.opt.pe.val[2].me.rule")
        @test refused(w -> ftl(TimeDependent(Returns(prior_of(w)))),
                      "opt.opt.pe.val.me.rule")
        @test refused(w -> ftl(TimeDependent([EmpiricalPrior()]; default = prior_of(w))),
                      "opt.opt.pe.default.me.rule")
        # `Online` reads a schedule with the same walk.
        @test refused(w -> Online(InverseVolatility(;
                                                    pe = TimeDependent(Returns(prior_of(w))))),
                      "pe.val.me.rule")
        # A function has no value before its fold, so the fold refuses it.
        head = PO.OnlinePortfolioSelection(;
                                           rule = ftl(TimeDependent(ctx -> prior_of(seed))))
        rd = ReturnsResult(; nx = ["A", "B", "C"], X = 0.01 .* randn(StableRNG(2), 40, 3),
                           ts = Date(2020, 1, 1) .+ Day.(0:39))
        for cv in
            (IndexWalkForward(20, 10; expand_train = true), OnlineIndexWalkForward(20, 10))
            @test occursin("a `FollowTheLeader` holds a `SeedWindow` at `opt.opt.pe.me.rule`",
                           message(() -> cross_val_predict(head, rd, cv)))
        end
    end

    @testset "An `Online` in the same parts (#3094)" begin
        plain = EmpiricalPrior()
        sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]))
        views = LinearConstraintEstimator(; val = ["A == 0.001"])
        bl(pe) = BlackLittermanPrior(; pe = pe, sets = sets, views = views)
        high(pe) = HighOrderPriorEstimator(; pe = pe)
        inner(pe) = EmpiricalPrior(; me = PriorExpectedReturns(; pe = high(pe)))
        pool(pe) = OpinionPoolingPrior(; pes = [EntropyPoolingPrior(; pe = inner(pe))])
        # The constructor `f` takes the prior, and names the wrapper at `path`.
        function unwrapped(f, holder, path)
            f(plain)
            @test_throws ArgumentError f(Online(plain))
            return occursin("$holder holds an `Online` at `$path`",
                            message(() -> f(Online(plain))))
        end
        set(pe; kw...) = ProgrammeAllocationSet(; slv = slv, pe = pe, kw...)
        ub = RiskMeasureSettings(; ub = 0.1)
        ucs(pe; kw...) = UncertaintySetVariance(; ucs = NormalUncertaintySet(; pe = bl(pe)),
                                                kw...)
        for (f, holder) in ((pe -> RiskLoss(; pe = pe), "a `RiskLoss`"),
                            (set, "a `ProgrammeAllocationSet`"))
            @test unwrapped(f ∘ bl, holder, "pe.pe")
            @test unwrapped(f ∘ high, holder, "pe.pe")
            # The fit reaches a prior in a vector, which no warm-up does.
            @test unwrapped(f ∘ pool, holder, "pe.pes[1].pe.me.pe.pe")
            @test unwrapped(f ∘ high ∘ inner, holder, "pe.pe.me.pe.pe")
        end
        @test unwrapped(pe -> RiskLoss(; r = [Variance(), ucs(pe)]), "a `RiskLoss`",
                        "r[2].ucs.pe.pe")
        @test unwrapped(pe -> set(plain; r = [ucs(pe; settings = ub)]),
                        "a `ProgrammeAllocationSet`", "r[1].ucs.pe.pe")
        @test unwrapped(ftl, "a `FollowTheLeader`", "opt.opt.pe")
        @test unwrapped(ftl ∘ high, "a `FollowTheLeader`", "opt.opt.pe.pe")
        @test unwrapped(pe -> ftl(TimeDependent([plain, high(pe)])), "a `FollowTheLeader`",
                        "opt.opt.pe.val[2].pe")
        @test unwrapped(pe -> ftl(TimeDependent(Returns(pe))), "a `FollowTheLeader`",
                        "opt.opt.pe.val")
        # The forecaster of a rule reads the same walk.
        @test occursin("holds an `Online` at `pe.pes[1].pe.me.pe.pe`",
                       message(() -> ForecastTracking(;
                                                      me = PriorExpectedReturns(;
                                                                                pe = pool(Online(plain))))))
        # A weight finaliser resolves its wrapper, and an Online Scheme holds no rows.
        wf = JuMPWeightFinaliser(; slv = slv, pe = Online(plain))
        @test wf.pe isa Online
        @test PO.refit_wrapper_path(OnlineIndexWalkForward(20, 10)) === nothing
        for slots in ((; r = Variance(), pe = high(plain)),
                      (; pe = plain, cbe = PO.ConstraintBlock(), r = nothing, ret = nothing))
            @test Base.infer_return_type(PO.refit_wrapper_path, Tuple{typeof(slots)}) ===
                  Nothing
        end
    end
end
