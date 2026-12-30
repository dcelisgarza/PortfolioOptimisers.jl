#=
The schedules of an `OnlinePortfolioSelection` head under an Online Scheme.

The step of the head projects every row onto `set`, and a leader of the rule tree solves at every
row. So a schedule there is a Step Schedule: fold `i` runs its whole history under entry `i`, as
the batch walk-forward does (#2992). A schedule in the fallback swaps the fallback alone: the head
keeps its rows, and a fold whose head fails fits the entry on them (#2991). The oracle is the batch
expanding walk-forward, and on small markets the weights by hand.
=#
@testset "The schedules of an online selection head" begin
    using Test, PortfolioOptimisers, StableRNGs, Dates, TimeSeries, Clarabel
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection
    rows(r, i) = po.port_opt_view(r, i, :)
    weights(res) = [q.res.w for q in res.pred]
    maxdiff(a, b) = maximum(maximum(abs, x - y) for (x, y) in zip(weights(a), weights(b)))
    box(u) = BoundedAllocationSet(; wb = WeightBounds(; lb = 0.0, ub = u))

    # A random market for the runs whose oracle is the batch arm.
    T, N = 60, 4
    R = 0.02 .* randn(StableRNG(2992), T, N)
    nx = ["A", "B", "C", "D"]
    ts = Date(2020, 1, 1) .+ Day.(0:(T - 1))
    rd = ReturnsResult(; nx = nx, X = R, ts = ts)
    online_cv = OnlineIndexWalkForward(20, 10)
    batch_cv = IndexWalkForward(20, 10; expand_train = true)
    K = n_splits(online_cv, rd)
    @test K == 4

    # Asset A doubles at each row and asset B is flat. `BuyAndHold` from `(1/2, 1/2)` holds
    # `2^t / (2^t + 1)` of A after `t` rows with no bound. A cap of 0.6 binds at each row.
    rd2 = ReturnsResult(; nx = ["A", "B"], X = [1.0 0.0; 1.0 0.0; 1.0 0.0; 1.0 0.0],
                        ts = ts[1:4])
    on2 = OnlineIndexWalkForward(2, 1)
    ba2 = IndexWalkForward(2, 1; expand_train = true)
    want = [[0.6, 0.4], [8 / 9, 1 / 9]]
    bah(set; kw...) = OPS(; rule = BuyAndHold(), set = set, kw...)
    vec2 = TimeDependent([box(0.6), box(1.0)])
    fun2 = TimeDependent(ctx -> box(ctx.i == 1 ? 0.6 : 1.0))
    hits(res) = all(isapprox(w, v; atol = 1e-14) for (w, v) in zip(weights(res), want))

    @testset "Fold `i` runs its whole history under set `i` (#2992)" begin
        for td in (vec2, fun2)
            head = bah(td)
            # The head alone, as the member of a `Blend` and of a `Blend` in a `Blend`, as an
            # entry of a schedule of optimisers, and as the owner of the rows of a `Pipeline`
            # through a `Blend`.
            for est in (head, Blend(; members = [head]),
                        Blend(; members = [Blend(; members = [head])]), TimeDependent(ctx -> head),
                        Pipeline(; steps = [Blend(; members = [head])]))
                o = cross_val_predict(est, rd2, on2)
                @test length(o.pred) == 2
                @test hits(o)
                @test hits(cross_val_predict(est, rd2, ba2))
            end
        end
        # Fold 1 has no previous weights, so the fallback of a `PreviousWeights` answers it.
        pw = cross_val_predict(PreviousWeights(; fb = bah(vec2)), rd2, on2)
        @test isapprox(pw.pred[1].res.w, want[1]; atol = 1e-14)
        # The step of a `Pipeline` that starts from prices has other rows than the loop.
        # A window of `n` prices gives `n - 1` returns, so fold 2 folds four rows, not five.
        P = [2.0 .^ (0:6) ones(7)]
        pr = PricesResult(; X = TimeArray(collect(ts[1:7]), P, [:A, :B]))
        pipe = Pipeline(; steps = [PricesToReturns(), Blend(; members = [bah(vec2)])])
        for cv in
            (OnlineIndexWalkForward(3, 2), IndexWalkForward(3, 2; expand_train = true))
            w = weights(cross_val_predict(pipe, pr, cv))
            @test length(w) == 2
            @test isapprox(w[1], [0.6, 0.4]; atol = 1e-14)
            @test isapprox(w[2], [16 / 17, 1 / 17]; atol = 1e-14)
        end
        # The reported bounds are those of the entry of the fold.
        o = cross_val_predict(bah(vec2), rd2, on2)
        @test all(==(0.6), o.pred[1].res.wb.ub) && all(==(1.0), o.pred[2].res.wb.ub)
    end

    @testset "Online equals batch, beside a member that swaps its prior (#2992)" begin
        eg(set) = OPS(; rule = ExponentiatedGradient(; eta = 0.5), set = set)
        # The set changes at folds 3 and 4, and the prior of the other member at folds 2 and 4.
        sets = TimeDependent([box(0.4), box(0.4), box(0.27), box(0.9)])
        plain = EmpiricalPrior()
        caps = TimeDependent([po.Online(plain; max_history = c) for c in (15, 10, 10, 15)])
        iv = InverseVolatility(; pe = caps)
        o = cross_val_predict(eg(sets), rd, online_cv)
        @test maxdiff(o, cross_val_predict(eg(sets), rd, batch_cv)) < 1e-12
        @test maxdiff(o, cross_val_predict(eg(box(0.9)), rd, online_cv)) > 1e-3
        both = cross_val_predict(Blend(; members = [eg(sets), iv]), rd, online_cv)
        other = cross_val_predict(iv, rd, online_cv)
        for (b, h, v) in zip(weights(both), weights(o), weights(other))
            @test isapprox(b, (h .+ v) ./ 2; atol = 1e-12)
        end
    end

    @testset "A schedule in a leader (#2992)" begin
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = "verbose" => false)
        # A leader that solves keeps its own bounds beside the set of the head. The solver-free
        # leader takes the bounds of the set, so a schedule of its `wb` moves no weight.
        minvar(wb) = MeanRisk(; opt = JuMPOptimiser(; slv = slv, wb = wb))
        lo, hi = WeightBounds(; lb = 0.0, ub = 0.26), WeightBounds(; lb = 0.0, ub = 1.0)
        # The damping `gamma` gives the recursion a memory of the leaders of earlier rows.
        ftl(wb) = FollowTheLeader(; opt = minvar(wb), gamma = 0.5)
        for td in
            (TimeDependent([lo, lo, hi, lo]), TimeDependent(ctx -> ctx.i == 3 ? hi : lo))
            lead = OPS(; rule = ftl(td))
            mix = OPS(; rule = ExpertMixture(; experts = [BuyAndHold(), ftl(td)]))
            for est in (lead, mix, Blend(; members = [lead]))
                @test isa(po.step_scheduled_estimator(est), po.ScheduledOnlineEstimator)
                o = cross_val_predict(est, rd, online_cv)
                @test maxdiff(o, cross_val_predict(est, rd, batch_cv)) < 1e-8
            end
        end
        o = cross_val_predict(OPS(; rule = ftl(TimeDependent([lo, lo, hi, lo]))), rd,
                              online_cv)
        @test maxdiff(o, cross_val_predict(OPS(; rule = ftl(lo)), rd, online_cv)) > 1e-3
        # A schedule that reads the previous weights gives a new leader at each fold, and the
        # loop calls the function once in each fold.
        seen = Bool[]
        pwf = TimeDependent(PreviousWeightsFunction(ctx -> begin
                                                        push!(seen, isnothing(ctx.w_prev))
                                                        return if isnothing(ctx.w_prev)
                                                            hi
                                                        else
                                                            lo
                                                        end
                                                    end))
        o = cross_val_predict(OPS(; rule = ftl(pwf)), rd, online_cv)
        @test seen == [true; falses(K - 1)]
        @test maxdiff(o, cross_val_predict(OPS(; rule = ftl(pwf)), rd, batch_cv)) < 1e-8
    end

    @testset "Two coupled schedules pair by fold alone (#2992, #2861)" begin
        us = UniverseSets(; dict = Dict("nx" => nx))
        named(u) = BoundedAllocationSet(; wb = WeightBounds(; lb = 0.0, ub = u), sets = us)
        fe(l) = FeesEstimator(; l = Dict("A" => l, "B" => 2l))
        eg(set, fees) = OPS(; rule = ExponentiatedGradient(; eta = 0.5), set = set,
                            fees = fees)
        # The fee of folds 3 and 4 reads the sets of its own entry of `set`. The set of folds 1
        # and 2 holds none, and the fee changes at fold 2 where the set does not.
        s1, s3, s4 = box(0.4), named(0.27), named(0.9)
        sets = TimeDependent([s1, s1, s3, s4])
        fees = TimeDependent([Fees(; l = 0.01), Fees(; l = 0.02), fe(0.01), fe(0.02)])
        late = TimeDependent(ctx -> ctx.i == 1 ? nothing : Fees(; l = 0.01);
                             default = fe(0.01))
        all_named = TimeDependent([s3, s3, s4, s3])
        all_fees = TimeDependent([fe(0.01), fe(0.02), fe(0.01), fe(0.03)])
        setf = TimeDependent(ctx -> ctx.i < 3 ? s1 : s4; default = s4)
        for head in
            (eg(sets, fees), eg(setf, late), eg(all_named, all_fees), eg(setf, fees))
            for est in (head, Blend(; members = [head]))
                o = cross_val_predict(est, rd, online_cv)
                b = cross_val_predict(est, rd, batch_cv)
                @test maxdiff(o, b) < 1e-12
                @test maximum(maximum(abs, p.rd.X - q.rd.X)
                              for (p, q) in zip(o.pred, b.pred)) < 1e-14
            end
        end
        # A pair of one fold that does not fit is refused at its fold, as in batch.
        bad = eg(TimeDependent(ctx -> ctx.i < 4 ? s4 : s1; default = s4), all_fees)
        @test_throws IsNothingError cross_val_predict(bad, rd, online_cv)
        @test_throws Exception cross_val_predict(bad, rd, batch_cv)
        # The members of a `Blend` and its `scale`, whose lengths agree fold by fold.
        ew, iv = EqualWeighted(), InverseVolatility()
        bl = Blend(; members = TimeDependent([[ew, iv], [ew, iv], [iv, ew, iv], [ew, iv]]),
                   scale = TimeDependent([[1.0, 1.0], [1.0, 3.0], [1.0, 1.0, 2.0],
                                          [2.0, 1.0]]))
        @test maxdiff(cross_val_predict(bl, rd, online_cv),
                      cross_val_predict(bl, rd, batch_cv)) < 1e-12
        # The prior of an optimiser and a data benchmark, which an excess prior refuses. The
        # benchmark stands in the optimiser, and in the risk measure of its head.
        rdb = ReturnsResult(; nx = nx, X = R, nb = ["BM"], B = vec(sum(R; dims = 2)) ./ N,
                            ts = ts)
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = "verbose" => false)
        raw, exc = EmpiricalPrior(), EmpiricalPrior(; x_src = ExcessSource())
        pes = TimeDependent([raw, raw, exc, raw])
        tr = TrackingError(; tr = DataBenchmarkTracking(), err = 0.01)
        trs = TimeDependent([tr, nothing, nothing, tr])
        rm = TrackingRiskMeasure(; tr = DataBenchmarkTracking())
        rms = TimeDependent([rm, Variance(), Variance(), rm])
        for est in (MeanRisk(; opt = JuMPOptimiser(; pe = pes, slv = slv, tr = trs)),
                    MeanRisk(; opt = JuMPOptimiser(; pe = pes, slv = slv), r = rms))
            o = cross_val_predict(est, rdb, online_cv)
            @test all(q -> isa(q.res.retcode, OptimisationSuccess), o.pred)
            @test maxdiff(o, cross_val_predict(est, rdb, batch_cv)) < 1e-5
        end
        # The stepped estimator keeps the entries and the default of the schedule beside a swap.
        step = cross_val_predict(eg(setf, late), rd, online_cv).opt.step
        @test step.fees.bind === :threaded && step.fees.default === late.default
        @test late.bind === :outermost
        near = TimeDependent([1, 2], :nearest)
        @test po.time_dependent_value(po.threaded_schedule(near),
                                      TimeDependentContext(; i = 2, n_folds = 2, rd = rd,
                                                           train_idx = [1:2, 1:3],
                                                           test_idx = [3:3, 4:4])) == 2
    end

    @testset "Only the fold loop writes `:threaded`, and a copy keeps it (#2992)" begin
        # The mark turns off a check of the constructor, so a caller cannot write it.
        fees = [Fees(; l = 0.001), FeesEstimator(; l = Dict("A" => 0.01))]
        for make in (() -> TimeDependent(fees, :threaded),
                     () -> TimeDependent(; val = fees, bind = :threaded),
                     () -> TimeDependent(ctx -> fees[1], :threaded),
                     () -> TimeDependent(po.Online(EmpiricalPrior()), :threaded))
            @test_throws "bind must be :outermost or :nearest, got :threaded" make()
        end
        # Each function that copies a schedule keeps the mark, and it changes the values.
        threaded(v, d) = po.threaded_schedule(TimeDependent(v; default = d))
        a, b, c = [0.1, 0.2, 0.7], [0.3, 0.3, 0.4], [0.5, 0.25, 0.25]
        td = threaded([a, b], c)
        for cut in (po.nothing_scalar_array_view(td, [1, 3]), po.port_opt_view(td, [1, 3]))
            @test cut.bind === :threaded
            @test cut.val == [[0.1, 0.7], [0.3, 0.4]] && cut.default == [0.5, 0.25]
        end
        msk = po.allocation_input_view(threaded([trues(3), BitVector([1, 0, 0])],
                                                BitVector([0, 1, 1])), [1, 3])
        @test msk.bind === :threaded
        @test msk.val == [[true, true], [true, false]] && msk.default == [false, true]
        tn(w, fixed) = Turnover(; w = w, val = 0.1, fixed = fixed)
        new = po.factory(threaded([tn(a, false), tn(a, true)], tn(b, false)), c)
        @test new.bind === :threaded
        @test [x.w for x in new.val] == [c, a] && new.default.w == c
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer)
        wf, pr = JuMPWeightFinaliser(; slv = slv, pe = EmpiricalPrior(), card = 3),
                 prior(EmpiricalPrior(), rd)
        out = po.pipe_route(threaded([wf, IterativeWeightFinaliser()], wf), Val(:pe), pr)
        @test out.bind === :threaded
        @test out.val[1].pe === out.default.pe === pr
        # The rebuild checks the values as the constructor does, and stores them as it does.
        @test_throws ArgumentError po.rebuild_struct(td, (; val = [td, td]))
        @test_throws ArgumentError po.rebuild_struct(td, (; bind = :nearest))
        # A vector of optimisers keeps its element type, and a `Vector{Any}` of them takes
        # `OptE_Opt`. A field that holds an optimiser takes both.
        for val in
            ([EqualWeighted(), EqualWeighted()], Any[EqualWeighted(), InverseVolatility()])
            opts = po.rebuild_struct(td, (; val = val, default = po.NoDefault()))
            @test typeof(opts) === typeof(TimeDependent(val))
            @test isa(opts, po.TD_OptE_Opt) && opts.bind === :threaded
        end
        near = TimeDependent([a, b], :nearest; default = c)
        @test po.port_opt_view(near, [1, 3]).bind === :nearest
        # The mark still turns off the check of a pair that no fold makes.
        eg(fees) = OPS(; rule = ExponentiatedGradient(; eta = 0.5), fees = fees)
        @test_throws IsNothingError eg(TimeDependent(fees))
        @test isa(eg(po.threaded_schedule(TimeDependent(fees))), OPS)
    end

    @testset "A schedule at any depth of the set and of the rule (#2992)" begin
        us = UniverseSets(; dict = Dict("nx" => nx))
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = "verbose" => false)
        view(a) = LinearConstraintEstimator(; val = "$a == 0.02")
        bl(views) = BlackLittermanPrior(; views = views, sets = us)
        # The floor of the return reads the posterior mean, so the views move the set.
        prog(views) = ProgrammeAllocationSet(; slv = slv, pe = bl(views),
                                             ret = ArithmeticReturn(;
                                                                    settings = JuMPReturnsSettings(;
                                                                                                   lb = 0.002)))
        gp(set) = OPS(; rule = GradientProjection(; eta = 0.5), set = set)
        va, vd = view("A"), view("D")
        vecv = TimeDependent([va, va, vd, va])
        funv = TimeDependent(ctx -> ctx.i == 3 ? vd : va)
        inner = prog(vecv)
        for set in (inner, prog(funv), TimeDependent([box(0.4), inner, inner, box(0.9)]))
            head = gp(set)
            @test isa(po.step_scheduled_estimator(head), po.ScheduledOnlineEstimator)
            for est in (head, Blend(; members = [head]))
                @test maxdiff(cross_val_predict(est, rd, online_cv),
                              cross_val_predict(est, rd, batch_cv)) < 1e-8
            end
        end
        @test maxdiff(cross_val_predict(gp(inner), rd, online_cv),
                      cross_val_predict(gp(prog(va)), rd, online_cv)) > 1e-3
        # The forecaster of a rule, and the prior of its loss, alone and as an expert.
        # The shrinkage lets the forecaster fit from row 2, with fewer rows than assets.
        shr = MinimumCovarianceDeterminantShrinkage()
        mcd(a) = RobustExpectedReturns(;
                                       ce = MinimumCovarianceDeterminant(; alpha = a,
                                                                         shr = shr))
        # The target return is inside the range of the forecasts. A target out of their reach
        # puts each fold on a corner of the simplex, and the entry of the fold does not show.
        fr(a) = ForecastReversion(; me = mcd(a), eps = 1.002)
        md(views) = MirrorDescent(; eta = 50.0,
                                  obj = RiskLoss(; window = 10, pe = bl(views)))
        alphas = TimeDependent([0.5, 0.5, 0.9, 0.5])
        ex(a) = ExpertMixture(; experts = [BuyAndHold(), fr(a)])
        for (alg, still, other) in
            ((fr(alphas), fr(0.5), fr(0.9)), (md(vecv), md(va), md(vd)),
             (ex(alphas), ex(0.5), ex(0.9)))
            head = OPS(; rule = alg)
            @test po.holds_step_schedule(head)
            o = cross_val_predict(head, rd, online_cv)
            @test maxdiff(o, cross_val_predict(head, rd, batch_cv)) < 1e-10
            # Fold 3 is the static head of its entry, and each other fold is that of the first
            # entry. The two static heads differ at each fold, so a fold under the wrong entry
            # fails.
            s = weights(cross_val_predict(OPS(; rule = still), rd, online_cv))
            z = weights(cross_val_predict(OPS(; rule = other), rd, online_cv))
            @test all(isapprox(weights(o)[i], (i == 3 ? z : s)[i]; atol = 1e-10)
                      for i in 1:K)
            @test all(maximum(abs, z[i] - s[i]) > 1e-3 for i in 1:K)
        end
        # An entry that repeats keeps the state, also below a vector of rules.
        ctx(i) = TimeDependentContext(; i = i, n_folds = K, rd = rd,
                                      train_idx = [1:20, 1:30, 1:40, 1:50],
                                      test_idx = [21:30, 31:40, 41:50, 51:60])
        mix = OPS(; rule = ex(alphas))
        e1, _ = po.swap_step_schedules(po.step_scheduled_estimator(mix), ctx(1), 0, nothing)
        e2, l2 = po.swap_step_schedules(e1, ctx(2), 20, nothing)
        @test e2 === e1 && l2 == 20 && !po.is_time_dependent(e1.step)
        @test last(po.swap_step_schedules(e2, ctx(3), 30, nothing)) == 0
        # A walk that finds nothing gives the value back, and a check builds no estimator.
        @test po.resolve_step_schedules(identity, mix) == (mix, (alphas,))
        @test po.resolve_slot_schedules(identity, [0.1, 0.2]) == ([0.1, 0.2], ())
    end

    @testset "One entry for two folds steps, and starts nothing again (#2992)" begin
        train = [1:20, 1:30, 1:40, 1:50]
        test = [21:30, 31:40, 41:50, 51:60]
        ctx(i) = TimeDependentContext(; i = i, n_folds = K, rd = rd, train_idx = train,
                                      test_idx = test)
        s = box(0.4)
        bcrp = BestConstantRebalancedPortfolio(;
                                               wb = TimeDependent(fill(WeightBounds(;
                                                                                    lb = 0.0,
                                                                                    ub = 0.3),
                                                                       K)))
        for est in (OPS(; rule = ExponentiatedGradient(), set = TimeDependent(fill(s, K))),
                    OPS(; rule = FollowTheLeader(; opt = bcrp)))
            e1, l1 = po.swap_step_schedules(po.step_scheduled_estimator(est), ctx(1), 0,
                                            nothing)
            @test l1 == 0 && length(e1.entries) == 1
            @test !po.is_time_dependent(e1.step)
            e1 = po.online_step_fold(e1, rows(rd, 1:20))
            e2, l2 = po.swap_step_schedules(e1, ctx(2), 20, nothing)
            @test e2 === e1 && l2 == 20
        end
        # The run is the run of the static head, to the last bit.
        eg(set) = OPS(; rule = ExponentiatedGradient(), set = set)
        o = cross_val_predict(eg(TimeDependent(fill(s, K))), rd, online_cv)
        @test weights(o) == weights(cross_val_predict(eg(s), rd, online_cv))
        # A head with no schedule on the route of the step threads as it is.
        fees = TimeDependent(fill(Fees(; l = 0.01), K))
        for est in (eg(s), OPS(; rule = BuyAndHold(), fees = fees))
            @test po.step_scheduled_estimator(est) === est
            @test po.resolve_step_schedules(identity, est) === (est, ())
        end
        experts = [BuyAndHold(), ExponentiatedGradient()]
        @test po.resolve_slot_schedules(identity, experts) === (experts, ())
        # A `Pipeline` with no owner of the rows has no step that can hold a Step Schedule.
        pp = Pipeline(; steps = [PricesToReturns()])
        @test po.resolve_step_schedules(identity, pp) === (pp, ())
    end

    @testset "A resume and an asset view of a scheduled set (#2992)" begin
        sched = OPS(; rule = ExponentiatedGradient(; eta = 0.5),
                    set = TimeDependent(ctx -> ctx.i >= 3 ? box(0.9) : box(0.27)))
        one = cross_val_predict(sched, rd, online_cv)
        # The entry changes at the first new fold, or the resumed fold steps the old entry.
        for est in (sched, Blend(; members = [sched])), m in (40, 50)
            old = cross_val_predict(est, rows(rd, 1:m), online_cv)
            @test isa(old.opt, po.ScheduledOnlineEstimator)
            # The carrier holds a schedule by construction, and a `Resume` reads its trait.
            # The call is dynamic, so the compiler does not fold the constant answer.
            @test Base.invokelatest(po.is_time_dependent, old.opt)
            new = cross_val_predict(Resume(old), rd, online_cv)
            @test maxdiff(vcat(old, new), one) < 1e-12
        end
        old = cross_val_predict(sched, rows(rd, 1:40), online_cv)
        @test isa(old.opt.est.set, TimeDependent)
        @test optimise(old.opt).w == old.pred[end].res.w
        # `fit_and_predict` passes the call to the estimator of the last fold too.
        last_test = split(online_cv, rows(rd, 1:40)).test_idx[end]
        hand = po.fit_and_predict(old.opt, rows(rd, 1:40), nothing, last_test)
        @test hand.res.w == old.pred[end].res.w && hand.rd.X == old.pred[end].rd.X
        sub = MultipleRandomised(online_cv; subset_size = 3, n_subsets = 2, seed = 1)
        bub = MultipleRandomised(batch_cv; subset_size = 3, n_subsets = 2, seed = 1)
        capped = OPS(; rule = ExponentiatedGradient(; eta = 0.5),
                     set = TimeDependent([box(0.5), box(0.4), box(0.4), box(0.9)]))
        for (a, b) in zip(cross_val_predict(capped, rd, sub).pred,
                          cross_val_predict(capped, rd, bub).pred)
            @test maxdiff(a, b) < 1e-12
        end
    end

    #=
    Assets A and B leave at row 4, and the head holds only them. The caps of C and D are 0.4, so
    no book of C and D sums to one, and the Recursion Result fails at each fold. C returns 0.01
    and -0.01 in turn, and D returns twice C. So the volatility of D is twice that of C, and the
    inverse volatility weights are 2/3 and 1/3 on every window.
    =#
    c = [isodd(t) ? 0.01 : -0.01 for t in 1:12]
    Xf = hcat(fill(0.001, 12), fill(0.002, 12), c, 2 .* c)
    amsk = trues(12, 4)
    amsk[4:end, 1:2] .= false
    Xf[4:end, 1:2] .= NaN
    rdf = ReturnsResult(; nx = nx, X = Xf, ts = ts[1:12],
                        pnl = AssetPanel(; amsk = amsk, emsk = copy(amsk)))
    caps = box([1.0, 1.0, 0.4, 0.4])
    failing(fb; set = caps) = OPS(; rule = BuyAndHold(), set = set,
                                  w0 = [0.5, 0.5, 0.0, 0.0], fb = fb)
    onf = OnlineIndexWalkForward(6, 2)
    baf = IndexWalkForward(6, 2; expand_train = true)
    ew, iv = [0, 0, 1 / 2, 1 / 2], [0, 0, 2 / 3, 1 / 3]
    turns = [ew, iv, ew]
    gives(res, w; atol = 1e-12) = length(res.pred) == length(w) &&
                                  all(isapprox(a, b; atol = atol)
                                      for (a, b) in zip(weights(res), w))
    vecf = TimeDependent([EqualWeighted(), InverseVolatility(), EqualWeighted()])
    funf = TimeDependent(ctx -> ctx.i == 2 ? InverseVolatility() : EqualWeighted())

    @testset "A schedule of fallbacks fits the entry of the fold (#2991)" begin
        @test n_splits(onf, rdf) == 3
        for fb in (vecf, funf, PreviousWeights(; fb = vecf))
            @test po.holds_step_schedule(fb)
            head = failing(fb)
            b = cross_val_predict(head, rdf, baf)
            o = cross_val_predict(head, rdf, onf)
            @test maxdiff(o, b) < 1e-14
            @test [length(q.res.fb) for q in o.pred] == [length(q.res.fb) for q in b.pred]
        end
        for head in (failing(vecf), failing(funf), failing(failing(vecf)))
            @test gives(cross_val_predict(head, rdf, baf), turns)
            # The head alone, as a member of a `Blend`, and as an entry of a schedule.
            for est in (head, Blend(; members = [head]), TimeDependent(ctx -> head))
                @test gives(cross_val_predict(est, rdf, onf), turns)
            end
        end
        # Fold 1 has no previous weights, so the head answers it as the fallback.
        pw = cross_val_predict(PreviousWeights(; fb = failing(vecf)), rdf, onf)
        @test isapprox(pw.pred[1].res.w, ew; atol = 1e-12)
        # An inner head with a scheduled `set` runs its history under the entry of the fold.
        open_set = TimeDependent([box(0.5), box([1.0, 1.0, 0.7, 0.7]), box(0.5)])
        inner = OPS(; rule = BuyAndHold(), set = open_set, w0 = [0.0, 0.0, 0.8, 0.2])
        @test po.holds_step_schedule(inner)
        o = cross_val_predict(failing(inner), rdf, onf)
        b = cross_val_predict(failing(inner), rdf, baf)
        @test maxdiff(o, b) < 1e-14
        @test isapprox(o.pred[1].res.w, ew; atol = 1e-12)
        @test maximum(abs, o.pred[2].res.w - ew) > 0.1
    end

    @testset "A schedule in the prior of the fallback (#2991)" begin
        # Rows 1 to 6 of C swing ten times wider than its rows after them, so a window of
        # four rows and the whole history give other weights.
        Xs = copy(Xf)
        Xs[1:6, 3] .*= 10
        rds = ReturnsResult(; nx = nx, X = Xs, ts = ts[1:12], pnl = rdf.pnl)
        plain = EmpiricalPrior()
        capped = po.Online(plain; max_history = 4)
        pes = TimeDependent([plain, EmpiricalPrior(; me = ShrunkExpectedReturns()), plain])
        head = failing(InverseVolatility(; pe = pes))
        @test maxdiff(cross_val_predict(head, rds, onf),
                      cross_val_predict(head, rds, baf)) < 1e-12
        # An entry declares its own window, in the prior and in the place of the fallback.
        for fb in (InverseVolatility(; pe = TimeDependent([plain, capped, capped])),
                   TimeDependent([InverseVolatility(), InverseVolatility(; pe = capped),
                                  InverseVolatility(; pe = capped)]),
                   TimeDependent(ctx -> InverseVolatility(; pe = ctx.i == 1 ? plain : capped)))
            for est in (failing(fb), failing(failing(fb)))
                o = cross_val_predict(est, rds, onf)
                hand = [optimise(InverseVolatility(), rows(rds, i)).w
                        for i in (1:6, 5:8, 7:10)]
                @test gives(o, hand)
                @test maximum(abs, hand[2] - hand[3]) > 1e-2
            end
        end
        # The value of a function schedule meets the entry checks at the fold that fits it.
        warm = po.partial_fit!(plain, randn(StableRNG(1), 5, 4))
        late = TimeDependent(ctx -> InverseVolatility(; pe = ctx.i == 2 ? warm : plain))
        @test_throws ArgumentError cross_val_predict(failing(late), rdf, onf)
        # A fold whose head succeeds fits no entry, so that value meets no check.
        free = OPS(; rule = BuyAndHold(), fb = late)
        @test length(cross_val_predict(free, rd, OnlineIndexWalkForward(20, 10)).pred) == K
    end

    @testset "An `Online` in an entry of the fallback, in each host (#2991)" begin
        plain = EmpiricalPrior()
        capped = po.Online(plain; max_history = 4)
        hand = [optimise(InverseVolatility(), rows(rdf, i)).w for i in (1:6, 5:8, 7:10)]
        for fb in (TimeDependent([InverseVolatility(), InverseVolatility(; pe = capped),
                                  InverseVolatility(; pe = capped)]),
                   InverseVolatility(; pe = TimeDependent([plain, capped, capped])))
            for head in (failing(fb), failing(failing(fb)))
                bl = Blend(; members = [head])
                for est in (bl, Blend(; members = [bl]), Pipeline(; steps = [bl]),
                            TimeDependent(ctx -> bl), PreviousWeights(; fb = bl))
                    o = cross_val_predict(est, rdf, onf)
                    @test isapprox(o.pred[1].res.w, hand[1]; atol = 1e-12)
                    isa(est, PreviousWeights) || @test gives(o, hand)
                end
                # A member with a zero weight is not read out, and its wrapper goes.
                off = Blend(; members = [EqualWeighted(), head], scale = [1.0, 0.0])
                @test gives(cross_val_predict(off, rdf, onf), [ew, ew, ew])
            end
        end
        # A wrapper that no fold resolves is still refused, in the head and in its hosts.
        # The fallback of an `InverseVolatility` fits the returns of its head, and never steps.
        bad = InverseVolatility(; fb = InverseVolatility(; pe = capped))
        for est in (failing(bad), Blend(; members = [failing(bad)]),
                    failing(TimeDependent([bad, bad, bad])),
                    Blend(; members = [failing(TimeDependent([bad, bad, bad]))]))
            @test_throws ArgumentError cross_val_predict(est, rdf, onf)
        end
        # So is a state in an entry of the fallback.
        warm = po.partial_fit!(plain, randn(StableRNG(1), 5, 4))
        hot = TimeDependent([InverseVolatility(; pe = warm), EqualWeighted(),
                             EqualWeighted()])
        @test_throws ArgumentError cross_val_predict(Blend(; members = [failing(hot)]), rdf,
                                                     onf)
        # Behind a prior step the head takes no step, so nothing resolves the wrapper there.
        behind = Pipeline(;
                          steps = [EmpiricalPrior(),
                                   failing(TimeDependent([InverseVolatility(; pe = capped)
                                                          for _ in 1:3]))])
        @test_throws ArgumentError cross_val_predict(behind, rdf, onf)
    end

    @testset "Entries that read no rows, and the kept rows (#2991)" begin
        held = optimise(EqualWeighted(), rows(rdf, 1:6))
        fitted = InverseVolatility(; pe = prior(EmpiricalPrior(), rdf))
        for fb in (TimeDependent(po.OptE_Opt[held, InverseVolatility(), held]),
                   TimeDependent([fitted, InverseVolatility(), EqualWeighted()]))
            head = failing(fb)
            @test maxdiff(cross_val_predict(head, rdf, onf),
                          cross_val_predict(head, rdf, baf)) < 1e-14
        end
        # An entry `nothing` turns the fallback off, and the fold keeps the failure of the head.
        off = cross_val_predict(failing(TimeDependent([EqualWeighted(), nothing,
                                                       EqualWeighted()])), rdf, onf)
        @test isapprox(off.pred[1].res.w, ew; atol = 1e-12)
        @test isa(off.pred[2].res.retcode, OptimisationFailure)
        @test isapprox(off.pred[3].res.w, ew; atol = 1e-12)
        # The schedule does not change the recursion, and a static fallback keeps no rows.
        step(head) = po.partial_fit!(po.partial_fit!(head, rows(rdf, 1:7)), rows(rdf, 8:12))
        stat, sched = step(failing(InverseVolatility())), step(failing(vecf))
        @test isnothing(stat.cache.fbr) && !isnothing(stat.fb.cache)
        @test sched.cache.w == stat.cache.w == step(failing(nothing)).cache.w
        @test sched.fb === vecf
        @test isequal(po.returns_result(sched.cache.fbr, sched.cache.fbr.X).X, rdf.X)
        # Only a schedule in a slot with a state keeps the rows.
        fees = InverseVolatility(; fees = TimeDependent([nothing, nothing, nothing]))
        @test po.is_time_dependent(fees) && !po.holds_step_schedule(fees)
        @test isnothing(step(failing(fees)).cache.fbr)
        # A step by hand reads the `default` of the schedule on the kept rows.
        byhand = step(failing(TimeDependent([EqualWeighted()];
                                            default = InverseVolatility())))
        @test isapprox(optimise(byhand).w, iv; atol = 1e-12)
        # The copy shares no row with the original, and a view slices the rows.
        dup = copy(sched.cache)
        po.partial_fit!(po.rebuild_struct(sched, (; cache = dup)), rows(rdf, 12:12))
        @test sched.cache.fbr.n == 12
        @test po.port_opt_view(sched.cache, 3:4).fbr.nx == ["C", "D"]
    end

    @testset "A resume keeps the rows of the fallback (#2991)" begin
        head = failing(funf)
        one = cross_val_predict(head, rdf, onf)
        for est in (head, Blend(; members = [head])), m in (8, 10)
            old = cross_val_predict(est, rows(rdf, 1:m), onf)
            new = cross_val_predict(Resume(old), rdf, onf)
            @test maxdiff(vcat(old, new), one) < 1e-14
        end
        # The `set` swaps at fold 2, so the head starts again, and its rows do too.
        both = failing(funf; set = TimeDependent(ctx -> if ctx.i == 1
                                                     caps
                                                 else
                                                     box([0.9, 0.9, 0.4, 0.4])
                                                 end))
        @test gives(cross_val_predict(both, rdf, onf), turns)
        @test gives(cross_val_predict(both, rdf, baf), turns)
    end
end
