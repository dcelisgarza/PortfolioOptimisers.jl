@testset "the online step of a Blend" begin
    using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, TimeSeries, Dates

    #=
    The tests of `src/21_Pipeline/12_OnlineBlend.jl`. Each testset asserts a claim of the
    docstring of `Blend`, section *Online step*, with numbers:

    - The host route: the read-out after a warm-up and single steps equals the batch `Blend`
      over the same rows, with estimator members whose priors fold exactly, a `Pipeline`
      member, a Result member, a nested `Blend` and a prediction member.
    - The refit route, `Online(blend; max_history)`, equals the batch `Blend` over the last
      `max_history` rows, and refuses an `Online` member.
    - An Online Scheme over a `Blend` equals the batch expanding walk-forward, fold for fold,
      with a member that a schedule on `scale` turns off and on.
    - `min_solved` drops a member at one read-out, and the member comes back at the next.
    - A schedule on the members is refused on the host route and names `Online(blend)`. It
      passes on the refit route.
    - A member `Online(pipe; max_history)` with an `ObservationWindow`, and a member with a
      capped prior: each keeps its own window.
    - A `Blend` that owns the rows of a `Pipeline` folds there, and the view of a universe
      step before it slices the buffer of `Online(pipe)` and refuses a folded `Pipeline`.
    - The value verb `partial_fit` leaves the folded states of the members unchanged.
    =#

    PO = PortfolioOptimisers
    seq = PO.FLoops.SequentialEx()
    rng = StableRNG(2536)
    T, N = 400, 8
    X = 0.0005 .+ 0.01 .* randn(rng, T, N) .+ 0.005 .* randn(rng, T)
    nx = ["A$i" for i in 1:N]
    rd = ReturnsResult(; nx = nx, X = X)
    rows(r) = PO.port_opt_view(rd, r, :)
    ts = collect(Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(T)))
    P = vcat(ones(1, N), cumprod(1 .+ X; dims = 1)) .* 100
    pr = PricesResult(; X = TimeArray(ts, P, Symbol.(nx)))
    owf = OnlineIndexWalkForward(200, 50)
    bwf = IndexWalkForward(200, 50; expand_train = true)
    maxdiff(a, b) = maximum(maximum(abs.(x.res.w - y.res.w))
                            for (x, y) in zip(a.pred, b.pred))
    res0 = optimise(InverseVolatility(), rows(1:100))
    bl = Blend(;
               members = [EqualWeighted(), InverseVolatility(), res0,
                          Pipeline(; steps = [InverseVolatility()]),
                          Blend(; members = [EqualWeighted(), InverseVolatility()])],
               scale = [1, 2, 1, 1, 1], ex = seq)

    @testset "the host route equals the batch Blend over the folded rows" begin
        PO.assert_online_entry(bl)
        b = partial_fit!(PO.update_online_estimator(bl), rows(1:200))
        for t in 201:250
            b = partial_fit!(b, rows(t:t))
        end
        @test b.cache isa PO.ReturnsBufferState
        @test b.members[3] === res0
        r = optimise(b)
        @test r isa BlendResult
        @test r.w ≈ optimise(bl, rows(1:250)).w
        # The read-out is the batch Blend of the read-outs of the members.
        outs = [optimise(b.members[1]), optimise(b.members[2]), res0, fit(b.members[4]),
                optimise(b.members[5])]
        @test r.w ≈
              optimise(Blend(; members = outs, scale = [1, 2, 1, 1, 1]), rows(1:250)).w
        @test PO.held_timestamps(b) === nothing
        @test isequal(PO.returns_result(b).X, X[1:250, :])
        # A member with a zero Combination Weight steps, and the read-out skips it.
        bz = partial_fit!(Blend(; members = [EqualWeighted(), InverseVolatility()],
                                scale = [1, 0], ex = seq), rows(1:200))
        @test !isnothing(bz.members[2].cache)
        @test optimise(bz).w ≈ fill(1 / N, N)
        # A prediction member is a Result, so it is held.
        cp = cross_val_predict(InverseVolatility(), rd, IndexWalkForward(200, 50))
        bp = Blend(; members = [cp.pred[1], cp.pred[1]], ex = seq)
        bq = partial_fit!(bp, rows(1:200))
        @test bq.members[1] === cp.pred[1]
        @test optimise(bq).w ≈ optimise(bp, rows(1:200)).w
        # The value verb leaves the folded states unchanged.
        w0 = optimise(b).w
        b1 = PO.partial_fit(b, rows(251:270))
        @test optimise(b).w == w0
        @test optimise(b1).w ≈ optimise(bl, rows(1:270)).w
        # The fallback receives the rows of the read-out, as in batch.
        bad = optimise(PreviousWeights(), rows(1:100))
        bf = Blend(; members = [bad], fb = InverseVolatility(), ex = seq)
        bfs = partial_fit!(partial_fit!(bf, rows(1:200)), rows(201:230))
        @test optimise(bfs).w ≈ optimise(InverseVolatility(), rows(1:230)).w
        @test optimise(bfs).w ≈ optimise(bf, rows(1:230)).w
        @test_throws ArgumentError optimise(Blend(; members = [EqualWeighted()]))
        @test_throws IsNothingError partial_fit!(bl, ReturnsResult(; nx = nx))
    end

    @testset "the refit route equals the batch Blend over the buffer" begin
        o = Online(bl; max_history = 100)
        PO.assert_online_entry(o)
        b = partial_fit!(PO.update_online_estimator(o), rows(1:200))
        @test b.cache isa PO.PipelineBufferState
        @test_throws ArgumentError optimise(PO.update_online_estimator(o))
        for t in 201:260
            b = partial_fit!(b, rows(t:t))
        end
        # No member folds under the refit.
        @test b.members[3] === res0
        @test all(m -> isnothing(PO.online_entry_state(m)), b.members[[1, 2, 4, 5]])
        @test PO.update_online_estimator(b).cache === b.cache
        @test optimise(b).w ≈ optimise(bl, rows(161:260)).w
        rdt = ReturnsResult(; nx = nx, X = X, ts = ts[2:end])
        bt = partial_fit!(PO.update_online_estimator(o), PO.port_opt_view(rdt, 1:150, :))
        @test PO.held_timestamps(bt) == ts[52:151]
        @test PO.held_timestamps(PO.update_online_estimator(o)) === nothing
        po = Blend(;
                   members = [Online(Pipeline(; steps = [InverseVolatility()])),
                              EqualWeighted()])
        @test_throws "declares an `Online` of its own" PO.assert_online_entry(Online(po))
        @test_throws ArgumentError PO.assert_online_entry(Online(b))
        @test_throws "holding an `Online` at `members[1]`" optimise(po, rd)
        @test_throws "that no warm-up resolved" partial_fit!(po, rd)
    end

    @testset "a refit keeps the seed window of a selection head (#3072)" begin
        # A fit of the head is a pass from the first row that it gets, and the pass folds the
        # forecaster. So the refit, the member step and the batch pass read one window.
        ew = ExpWeightedExpectedReturns(; decay = 0.95, min_obs = 5)
        mean_of(rule) = WindowedExpectedReturns(; me = ew, window = 10, rule = rule)
        head(me) = OnlinePortfolioSelection(;
                                            rule = ForecastReversion(; me = me,
                                                                     eps = 1.001))
        blend(h) = Blend(; members = [h, EqualWeighted()], ex = seq)
        pipeline(h) = Pipeline(; steps = [h])
        stepped(o) = foldl((e, r) -> partial_fit!(e, rows(r)), (1:200, 201:201, 202:260);
                           init = PO.update_online_estimator(o))
        weights(o::Blend) = optimise(o).w
        weights(o::Pipeline) = fit(o).ctx.opt.w
        weights(o::Blend, r) = optimise(o, r).w
        weights(o::Pipeline, r) = fit(o, r).ctx.opt.w
        h, roll = head(mean_of(SeedWindow())), head(mean_of(RollingWindow()))
        for make in (blend, pipeline)
            w = weights(stepped(Online(make(h))))
            @test w ≈ weights(make(h), rows(1:260))
            @test !isapprox(w, weights(make(roll), rows(1:260)); rtol = 1e-3)
            # A cap starts the pass at the first row of the window, the allocation too.
            c = weights(stepped(Online(make(h); max_history = 100)))
            @test c ≈ weights(make(h), rows(161:260))
            @test !isapprox(c, w; rtol = 1e-3)
        end
        @test weights(stepped(Online(blend(h)))) ≈ weights(stepped(blend(h)))
        # A window that holds one row or more keeps the first row of the pass, so the numbers
        # are those of the forecaster with no window.
        @test weights(stepped(Online(blend(h)))) ≈ weights(blend(head(ew)), rows(1:260))
        # The forecaster of a Gradient Predictor folds in the same way.
        hint = MirrorDescent(; predictor = ForecastGradient(; me = mean_of(SeedWindow())))
        @test isnothing(PO.seed_window_path(OnlinePortfolioSelection(; rule = hint)))
        @test Online(blend(OnlinePortfolioSelection(; rule = hint))) isa Online
        # The head fits a forecaster that does not fold again at each row, so no pass keeps its
        # window. The constructor of the rule refuses it, and `Online` refuses a member that
        # folds alone and is fitted again under the wrapper (#3164).
        again = PriorExpectedReturns(; pe = EmpiricalPrior(; me = mean_of(SeedWindow())))
        @test_throws "`me.pe.me.rule`" head(again)
        alone = InverseVolatility(; pe = again.pe)
        @test_throws "`members[1].pe.me.rule`" Online(blend(alone))
        @test_throws "`steps[1].pe.me.rule`" Online(pipeline(alone))
    end

    @testset "an Online Scheme equals the batch expanding walk-forward" begin
        sc = TimeDependent([[1, 0, 1], [1, 1, 1], [0, 1, 0], [1, 1, 1]])
        blc = Blend(;
                    members = [EqualWeighted(), InverseVolatility(),
                               Pipeline(; steps = [InverseVolatility()])], scale = sc,
                    ex = seq)
        c1 = cross_val_predict(blc, rd, owf)
        @test length(c1.pred) == 4
        @test maxdiff(c1, cross_val_predict(blc, rd, bwf)) < 1e-12
        # A member fails at one read-out, and comes back at the next.
        ivf = InverseVolatility(;
                                wb = TimeDependent([WeightBounds(),
                                                    WeightBounds(; lb = 0.5, ub = 1.0),
                                                    WeightBounds(), WeightBounds()]))
        bm = Blend(; members = [ivf, EqualWeighted()], min_solved = 0.5, ex = seq)
        cm = cross_val_predict(bm, rd, owf)
        @test [PO.any_solved(p.res.res[1].retcode) for p in cm.pred] == [1, 0, 1, 1]
        iv(i) = optimise(InverseVolatility(), rows(1:(200 + 50 * (i - 1)))).w
        @test cm.pred[2].res.w ≈ fill(1 / N, N)
        @test cm.pred[3].res.w ≈ (iv(3) + fill(1 / N, N)) / 2
    end

    @testset "a schedule on the members, and the windows of the members" begin
        btd = Blend(;
                    members = TimeDependent([[EqualWeighted()], [InverseVolatility()],
                                             [EqualWeighted(), InverseVolatility()],
                                             [InverseVolatility()]]), ex = seq)
        @test maxdiff(cross_val_predict(btd, rd, owf), cross_val_predict(btd, rd, bwf)) <
              1e-12
        be = Blend(;
                   members = [TimeDependent([InverseVolatility(), EqualWeighted(),
                                             InverseVolatility(), EqualWeighted()]),
                              EqualWeighted()])
        @test maxdiff(cross_val_predict(be, rd, owf), cross_val_predict(be, rd, bwf)) <
              1e-12
        # A schedule of the prior of one member swaps that member too.
        pes = TimeDependent([EmpiricalPrior(), Online(EmpiricalPrior(); max_history = 120),
                             EmpiricalPrior(), EmpiricalPrior()])
        bp = Blend(; members = [InverseVolatility(; pe = pes), EqualWeighted()], ex = seq)
        cp = cross_val_predict(bp, rd, owf)
        ivw(r) = optimise(InverseVolatility(), rows(r)).w
        for (i, r) in enumerate((1:200, 131:250, 1:300, 1:350))
            @test cp.pred[i].res.w ≈ (ivw(r) + fill(1 / N, N)) / 2
        end
        @test_throws "Blend.members" partial_fit!(btd, rd)
        @test_throws "Blend.members[1]" partial_fit!(be, rd)
        # On the refit route the schedule passes, and the run is the rolling walk-forward.
        pp = Pipeline(; steps = [Online(btd; max_history = 200)])
        @test maxdiff(cross_val_predict(pp, rd, owf),
                      cross_val_predict(btd, rd, IndexWalkForward(200, 50))) < 1e-12
        # Two members, two windows: the window of a pipeline nests in its cap.
        pw = Pipeline(; steps = [ObservationWindow(; length = 50), InverseVolatility()])
        bc = Blend(;
                   members = [Online(pw; max_history = 100),
                              InverseVolatility(;
                                                pe = Online(EmpiricalPrior();
                                                            max_history = 150)),
                              EqualWeighted()], ex = seq)
        @test PO.step_online_cap(bc) == 100
        @test PO.step_online_cap(Blend(; members = [EqualWeighted()])) === nothing
        c5 = cross_val_predict(bc, rd, owf)
        for i in 1:4
            n = 200 + 50 * (i - 1)
            ref = Blend(;
                        members = [optimise(InverseVolatility(), rows((n - 49):n)),
                                   optimise(InverseVolatility(), rows((n - 149):n)),
                                   optimise(EqualWeighted(), rows(1:n))])
            @test c5.pred[i].res.w ≈ optimise(ref, rows(1:n)).w
        end
        @test PO.is_time_dependent(Online(btd))
        @test !PO.needs_previous_weights(Online(btd))
        @test_throws DimensionMismatch PO.assert_time_dependent_fold_count(Online(btd), 2)
        # The view of a member goes through its `Online`, a `Pipeline` included.
        v = PO.port_opt_view(bc, 1:3, X)
        @test isa(v.members[1], Online) && v.members[1].max_history == 100
        @test isa(v.members[1].est, Pipeline)
        @test v.members[2].pe.max_history == 150
        # An entry that is no vector is read as one member.
        ow = InverseVolatility(; pe = Online(EmpiricalPrior()))
        @test PO.blend_member_wrapper_path(ow) == "pe"
        @test PO.blend_member_wrapper_path(InverseVolatility()) === nothing
        @test PO.blend_member_wrapper_path(true) === nothing
    end

    @testset "cross_val_predict takes `Online(opt)` as a Pipeline takes it (#2700)" begin
        # The direct form runs the online arm of the fold loop that the one-step Pipeline
        # runs, so the two give the same books, fold for fold.
        books(c) = [p.res.w for p in c.pred]
        same(a, b) = length(a.pred) == length(b.pred) && books(a) == books(b)
        ob = Online(bl; max_history = 100)
        d = cross_val_predict(ob, rd, owf; ex = seq)
        @test same(d, cross_val_predict(Pipeline(; steps = [ob]), rd, owf; ex = seq))
        @test d.opt isa Blend
        @test d.opt.cache isa PO.PipelineBufferState
        rw = split(owf, rd)
        @test same(cross_val_predict(ob, rd, owf, rw; ex = seq), d)
        oe = Online(EqualWeighted())
        @test same(cross_val_predict(oe, rd, owf),
                   cross_val_predict(Pipeline(; steps = [oe]), rd, owf))
        # Each path of an asset-resampling scheme over an Online Scheme takes the same arm.
        # A Result member cannot be viewed by asset, so these members are estimators.
        mr = MultipleRandomised(owf; subset_size = 5, n_subsets = 2, seed = 7)
        oa = Online(Blend(; members = [EqualWeighted(), InverseVolatility()], ex = seq);
                    max_history = 100)
        dm = cross_val_predict(oa, rd, mr; ex = seq)
        pm = cross_val_predict(Pipeline(; steps = [oa]), rd, mr; ex = seq)
        @test length(dm.pred) == 2
        @test all(same(a, b) for (a, b) in zip(dm.pred, pm.pred))
        # The Result holds the threaded optimiser, so `Resume` continues the run as it
        # continues the run of the Pipeline.
        rdt = ReturnsResult(; nx = nx, X = X, ts = ts[2:end])
        old = cross_val_predict(ob, PO.port_opt_view(rdt, 1:300, :), owf; ex = seq)
        oldp = cross_val_predict(Pipeline(; steps = [ob]), PO.port_opt_view(rdt, 1:300, :),
                                 owf; ex = seq)
        new = cross_val_predict(Resume(old), rdt, owf; ex = seq)
        @test same(new, cross_val_predict(Resume(oldp), rdt, owf; ex = seq))
        @test books(new) == books(cross_val_predict(ob, rdt, owf; ex = seq))[3:4]
        # A scheme that is not an Online Scheme refits every fold already, and refuses the
        # declaration by name.
        msg = "`Online(Blend)` declares a state"
        @test_throws msg cross_val_predict(ob, rd, bwf)
        @test_throws msg cross_val_predict(ob, rd)
        @test_throws msg cross_val_predict(ob, rd, bwf, split(bwf, rd))
        @test_throws msg cross_val_predict(ob, rd, CombinatorialCrossValidation())
        @test isnothing(PO.assert_online_optimiser_entry(bl, bwf))
    end

    @testset "a Blend in a Pipeline, and a member that starts from prices" begin
        pb = Pipeline(; steps = [PricesToReturns(), bl])
        @test maxdiff(cross_val_predict(pb, pr, owf), cross_val_predict(pb, pr, bwf)) <
              1e-12
        pprice = Pipeline(; steps = [PricesToReturns(), InverseVolatility()])
        bpp = Blend(; members = [pprice, EqualWeighted()], ex = seq)
        @test_throws "Online(Pipeline(; steps = [PricesToReturns(), blend]))" cross_val_predict(Pipeline(;
                                                                                                         steps = [PricesToReturns(),
                                                                                                                  bpp]),
                                                                                                pr,
                                                                                                owf)
        @test_throws "starts from prices" PO.assert_online_entry(Blend(;
                                                                       members = [Online(pprice),
                                                                                  EqualWeighted()]))
        @test_throws "starts from prices" partial_fit!(bpp, rd)
        # The refit of the outer pipeline gives every member its prices.
        op = Online(Pipeline(; steps = [PricesToReturns(), bpp]))
        @test maxdiff(cross_val_predict(op, pr, owf),
                      cross_val_predict(Pipeline(; steps = [PricesToReturns(), bpp]), pr,
                                        bwf)) < 1e-12
        # A universe step before the Blend views it: the buffer of `Online(pipe)` is sliced,
        # and a pipeline that folded on its fold route is refused.
        sel = ScoreSelector(; score = MeanReturn(), rule = RankRule(; best = 5))
        mk(p) = Blend(; members = [EqualWeighted(), InverseVolatility(), p],
                      scale = [1, 2, 1], ex = seq)
        pv = Pipeline(; steps = [InverseVolatility()])
        bat = cross_val_predict(Pipeline(; steps = [PricesToReturns(), sel, mk(pv)]), pr,
                                bwf)
        onl = cross_val_predict(Pipeline(;
                                         steps = [PricesToReturns(), sel, mk(Online(pv))]),
                                pr, owf)
        @test maxdiff(onl, bat) < 1e-12
        @test_throws "the universe of a pipeline is fitted state" cross_val_predict(Pipeline(;
                                                                                             steps = [PricesToReturns(),
                                                                                                      sel,
                                                                                                      mk(pv)]),
                                                                                    pr, owf)
    end
end
