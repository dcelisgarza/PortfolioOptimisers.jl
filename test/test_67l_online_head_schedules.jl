#=
The schedules of an `OnlinePortfolioSelection` head under an Online Scheme.

The step of the head projects every row onto `set`, and a leader of the rule tree solves at every
row. So a schedule there is a Step Schedule: fold `i` runs its whole history under entry `i`, as
the batch walk-forward does (#2992). The oracle is the batch expanding walk-forward and, on the
doubling asset, the recursion by hand.
=#
@testset "The schedules of an online selection head" begin
    using Test, PortfolioOptimisers, StableRNGs, Dates, TimeSeries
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
    bah(set; kw...) = OPS(; alg = BuyAndHold(), set = set, kw...)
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
        P = [1.0 1.0; 2.0 1.0; 4.0 1.0; 8.0 1.0; 16.0 1.0]
        pr = PricesResult(; X = TimeArray(collect(ts[1:5]), P, [:A, :B]))
        pipe = Pipeline(; steps = [PricesToReturns(), Blend(; members = [bah(vec2)])])
        @test hits(cross_val_predict(pipe, pr, OnlineIndexWalkForward(3, 1)))
        # The reported bounds are those of the entry of the fold.
        o = cross_val_predict(bah(vec2), rd2, on2)
        @test all(==(0.6), o.pred[1].res.wb.ub) && all(==(1.0), o.pred[2].res.wb.ub)
    end

    @testset "Online equals batch, beside a member that swaps its prior (#2992)" begin
        eg(set) = OPS(; alg = ExponentiatedGradient(; eta = 0.5), set = set)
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
        bcrp(wb) = BestConstantRebalancedPortfolio(; wb = wb)
        lo, hi = WeightBounds(; lb = 0.0, ub = 0.3), WeightBounds(; lb = 0.0, ub = 1.0)
        # The damping `gamma` gives the recursion a memory of the leaders of earlier rows.
        ftl(wb) = FollowTheLeader(; opt = bcrp(wb), gamma = 0.5)
        for td in
            (TimeDependent([lo, lo, hi, lo]), TimeDependent(ctx -> ctx.i == 3 ? hi : lo))
            lead = OPS(; alg = ftl(td))
            mix = OPS(; alg = ExpertMixture(; experts = [BuyAndHold(), ftl(td)]))
            for est in (lead, mix, Blend(; members = [lead]))
                @test isa(po.step_scheduled_estimator(est), po.ScheduledOnlineEstimator)
                o = cross_val_predict(est, rd, online_cv)
                @test maxdiff(o, cross_val_predict(est, rd, batch_cv)) < 1e-12
            end
        end
        o = cross_val_predict(OPS(; alg = ftl(TimeDependent([lo, lo, hi, lo]))), rd,
                              online_cv)
        @test maxdiff(o, cross_val_predict(OPS(; alg = ftl(lo)), rd, online_cv)) > 1e-3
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
        o = cross_val_predict(OPS(; alg = ftl(pwf)), rd, online_cv)
        @test seen == [true; falses(K - 1)]
        @test maxdiff(o, cross_val_predict(OPS(; alg = ftl(pwf)), rd, batch_cv)) < 1e-12
    end

    @testset "One entry for two folds steps, and starts nothing again (#2992)" begin
        train = [1:20, 1:30, 1:40, 1:50]
        test = [21:30, 31:40, 41:50, 51:60]
        ctx(i) = TimeDependentContext(i, K, rd, train, test, nothing)
        s = box(0.4)
        bcrp = BestConstantRebalancedPortfolio(;
                                               wb = TimeDependent(fill(WeightBounds(;
                                                                                    lb = 0.0,
                                                                                    ub = 0.3),
                                                                       K)))
        for est in (OPS(; alg = ExponentiatedGradient(), set = TimeDependent(fill(s, K))),
                    OPS(; alg = FollowTheLeader(; opt = bcrp)))
            e1, l1 = po.swap_step_schedules(po.step_scheduled_estimator(est), ctx(1), 0,
                                            nothing)
            @test l1 == 0 && length(e1.entries) == 1
            @test !po.is_time_dependent(e1.step)
            e1 = po.online_step_fold(e1, rows(rd, 1:20))
            e2, l2 = po.swap_step_schedules(e1, ctx(2), 20, nothing)
            @test e2 === e1 && l2 == 20
        end
        # The run is the run of the static head, to the last bit.
        eg(set) = OPS(; alg = ExponentiatedGradient(), set = set)
        o = cross_val_predict(eg(TimeDependent(fill(s, K))), rd, online_cv)
        @test weights(o) == weights(cross_val_predict(eg(s), rd, online_cv))
        # A head with no schedule on the route of the step threads as it is.
        fees = TimeDependent(fill(Fees(; l = 0.01), K))
        for est in (eg(s), OPS(; alg = BuyAndHold(), fees = fees))
            @test po.step_scheduled_estimator(est) === est
            @test po.resolve_step_schedules(identity, est) === (est, ())
        end
        experts = [BuyAndHold(), ExponentiatedGradient()]
        @test po.resolve_leader_schedules(identity, experts) === (experts, ())
    end

    @testset "A resume and an asset view of a scheduled set (#2992)" begin
        sched = OPS(; alg = ExponentiatedGradient(; eta = 0.5),
                    set = TimeDependent(ctx -> ctx.i >= 3 ? box(0.9) : box(0.27)))
        one = cross_val_predict(sched, rd, online_cv)
        # The entry changes at the first new fold, or the resumed fold steps the old entry.
        for est in (sched, Blend(; members = [sched])), m in (40, 50)
            old = cross_val_predict(est, rows(rd, 1:m), online_cv)
            @test isa(old.opt, po.ScheduledOnlineEstimator)
            new = cross_val_predict(Resume(old), rd, online_cv)
            @test maxdiff(vcat(old, new), one) < 1e-12
        end
        old = cross_val_predict(sched, rows(rd, 1:40), online_cv)
        @test isa(old.opt.est.set, TimeDependent)
        @test optimise(old.opt).w == old.pred[end].res.w
        sub = MultipleRandomised(online_cv; subset_size = 3, n_subsets = 2, seed = 1)
        bub = MultipleRandomised(batch_cv; subset_size = 3, n_subsets = 2, seed = 1)
        capped = OPS(; alg = ExponentiatedGradient(; eta = 0.5),
                     set = TimeDependent([box(0.5), box(0.4), box(0.4), box(0.9)]))
        for (a, b) in zip(cross_val_predict(capped, rd, sub).pred,
                          cross_val_predict(capped, rd, bub).pred)
            @test maxdiff(a, b) < 1e-12
        end
    end
end
