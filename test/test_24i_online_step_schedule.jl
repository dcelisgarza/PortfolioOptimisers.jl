#=
A schedule that swaps the estimator with the state runs in the online arm, issue #2861.

A `TimeDependent` in the prior of the optimiser that steps, or in the place of an optimiser
itself, is a Step Schedule. A state describes the rows that its own estimator folded, so at a
fold that swaps the entry the loop starts the entry cold and folds every row that the fold
trains on. The oracle is the batch expanding walk-forward under the same schedule, fold for
fold, and the rolling one where an entry is `Online(pe; max_history)`.

The fixture is synthetic, because the identities are structural.
=#
@testset "A schedule swaps the estimator that carries the state" begin
    using Test, PortfolioOptimisers, Clarabel, StableRNGs, Statistics, Dates, StatsBase
    po = PortfolioOptimisers
    T, N = 160, 6
    X = randn(StableRNG(2861), T, N) ./ 100 .+ 0.0003
    nx = ["A$i" for i in 1:N]
    ts = Date(2024, 1, 1) .+ Day.(0:(T - 1))
    rd = ReturnsResult(; nx = nx, X = X, ts = ts)
    # A listing at row 31 and a delisting at row 131.
    amsk = trues(T, N)
    amsk[1:30, 3] .= false
    amsk[131:end, 5] .= false
    Xg = copy(X)
    Xg[.!amsk] .= NaN
    rdg = ReturnsResult(; nx = nx, X = Xg, ts = ts,
                        pnl = AssetPanel(; amsk = amsk, emsk = copy(amsk)))
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = false, allow_almost = false),
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-10,
                                 "tol_gap_rel" => 1e-10, "tol_feas" => 1e-10))
    w, t, p = 60, 20, 3
    online_cv = OnlineIndexWalkForward(w, t; purged_size = p)
    batch_cv = IndexWalkForward(w, t; purged_size = p, expand_train = true)
    cvr = split(online_cv, rd)
    n = length(cvr.train_idx)
    ends = last.(cvr.train_idx)
    rows(r, i) = po.port_opt_view(r, i, :)
    weights(res) = [q.res.w for q in res.pred]
    maxdiff(a, b) = maximum(maximum(abs, x - y) for (x, y) in zip(weights(a), weights(b)))
    function refusal(f)
        err = try
            f()
            nothing
        catch e
            e
        end
        @test isa(err, ArgumentError)
        return isnothing(err) ? "" : err.msg
    end
    plain = EmpiricalPrior()
    shrunk = EmpiricalPrior(; me = ShrunkExpectedReturns())
    # Utility maximisation reads `mu`, so the two priors give different weights.
    mrp(pe) = MeanRisk(; obj = MaximumUtility(), opt = JuMPOptimiser(; pe = pe, slv = slv))
    hrp(pe) = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pe))
    iv(pe) = InverseVolatility(; pe = pe)
    # Two folds with one entry, a swap, two folds with the other, and a swap back.
    pick(a, b) = [i in (3, 4) ? b : a for i in 1:n]
    @test n == 5

    @testset "A schedule of priors equals the batch expanding walk-forward" begin
        for r in (rd, rdg), (mk, tol) in ((mrp, 1e-5), (iv, 1e-10))
            sched = mk(TimeDependent(pick(plain, shrunk)))
            o = cross_val_predict(sched, r, online_cv)
            b = cross_val_predict(sched, r, batch_cv)
            @test length(o.pred) == length(b.pred) == n
            @test maxdiff(o, b) < tol
            @test [q.res.imsk for q in o.pred] == [q.res.imsk for q in b.pred]
        end
        # The schedule has an effect on the weights, so the identity above is not vacuous.
        @test maxdiff(cross_val_predict(mrp(plain), rd, batch_cv),
                      cross_val_predict(mrp(shrunk), rd, batch_cv)) > 1e-3
        # A function schedule gives the same run, and so does a hierarchical head.
        fn = TimeDependent(ctx -> ctx.i in (3, 4) ? shrunk : plain)
        @test maxdiff(cross_val_predict(mrp(fn), rd, online_cv),
                      cross_val_predict(mrp(fn), rd, batch_cv)) < 1e-5
        @test maxdiff(cross_val_predict(hrp(fn), rd, online_cv),
                      cross_val_predict(hrp(fn), rd, batch_cv)) < 1e-10
        # Beside a schedule in a field with no state.
        wbs = TimeDependent([WeightBounds(; lb = 0.0, ub = 0.3 + 0.05 * i) for i in 1:n])
        both = MeanRisk(; opt = JuMPOptimiser(; pe = fn, slv = slv, wb = wbs))
        @test maxdiff(cross_val_predict(both, rd, online_cv),
                      cross_val_predict(both, rd, batch_cv)) < 1e-5
        # And under a scheme that threads the previous weights, where a function schedule
        # reads the weights of the fold before.
        seen = Bool[]
        fw = TimeDependent(PreviousWeightsFunction(ctx -> begin
                                                       push!(seen, isnothing(ctx.w_prev))
                                                       return if ctx.i in (3, 4)
                                                           shrunk
                                                       else
                                                           plain
                                                       end
                                                   end))
        o = cross_val_predict(iv(fw), rd, online_cv)
        # The loop calls the function once in each fold, and only fold 1 has no weights.
        @test seen == [true; falses(n - 1)]
        @test maxdiff(o, cross_val_predict(iv(fn), rd, batch_cv)) < 1e-10
    end

    @testset "A fold steps when its entry is the entry of the last fold" begin
        # The entries of the carrier are compared by `===`, so a function that builds an equal
        # prior with no array again at each fold steps.
        same = iv(TimeDependent(ctx -> EmpiricalPrior()))
        ctx(i) = TimeDependentContext(; i = i, n_folds = n, rd = rd,
                                      train_idx = cvr.train_idx, test_idx = cvr.test_idx)
        est = po.step_scheduled_estimator(same)
        @test isa(est, po.ScheduledOnlineEstimator)
        e1, l1 = po.swap_step_schedules(est, ctx(1), 99, nothing)
        @test l1 == 0
        @test isnothing(po.online_entry_state(e1.step))
        e1 = po.online_step_fold(e1, rows(rd, 1:ends[1]))
        e2, l2 = po.swap_step_schedules(e1, ctx(2), ends[1], nothing)
        @test e2 === e1
        @test l2 == ends[1]
        # A swap starts cold, at the first row, and a swap back does too.
        alt = po.step_scheduled_estimator(iv(TimeDependent(pick(plain, shrunk))))
        for i in 1:n
            prev = alt
            alt, l = po.swap_step_schedules(alt, ctx(i), i == 1 ? 0 : ends[i - 1], nothing)
            if i in (1, 3, 5)
                @test l == 0
                @test isnothing(po.online_entry_state(alt.step))
                alt = po.online_step_fold(alt, rows(rd, 1:ends[i]))
            else
                @test alt === prev
                @test l == ends[i - 1]
                alt = po.online_step_fold(alt, rows(rd, (l + 1):ends[i]))
            end
            @test po.returns_result(alt.step).X == X[1:ends[i], :]
        end
        # An entry that holds an array of its own at each fold swaps, and no weight changes.
        fresh = iv(TimeDependent(ctx -> EmpiricalPrior(;
                                                       me = SimpleExpectedReturns(;
                                                                                  w = StatsBase.pweights(ones(ctx.i))))))
        fe = po.step_scheduled_estimator(fresh)
        f1, _ = po.swap_step_schedules(fe, ctx(1), 0, nothing)
        f2, l = po.swap_step_schedules(f1, ctx(1), 10, nothing)
        @test f2 !== f1 && l == 0
        # An estimator with no schedule on the route of the step passes both seams as it is.
        for est in (mrp(plain), iv(plain),
                    MeanRisk(;
                             opt = JuMPOptimiser(; pe = plain, slv = slv,
                                                 wb = TimeDependent([WeightBounds() for _ in 1:n]))))
            @test po.step_scheduled_estimator(est) === est
            @test po.swap_step_schedules(est, nothing, 7, nothing) === (est, 7)
            @test po.stepped_estimator(est) === est
            @test po.resolve_step_schedules(identity, est) === (est, ())
        end
    end

    @testset "An entry of a schedule is an `Online`" begin
        cap = w - p
        roll_cv = IndexWalkForward(w, t; purged_size = p)
        capped = po.Online(plain; max_history = cap)
        full = cross_val_predict(mrp(plain), rd, batch_cv)
        roll = cross_val_predict(mrp(plain), rd, roll_cv)
        # One declaration for every fold, in the three spellings.
        for td in (TimeDependent(capped), TimeDependent(; val = capped),
                   TimeDependent(fill(capped, n)))
            @test maxdiff(cross_val_predict(mrp(td), rd, online_cv), roll) < 1e-5
        end
        # An expanding entry beside a capped one.
        o = cross_val_predict(mrp(TimeDependent(pick(plain, capped))), rd, online_cv)
        for i in 1:n
            want = (i in (3, 4) ? roll : full).pred[i].res.w
            @test isapprox(o.pred[i].res.w, want; atol = 1e-5)
        end
        # A function schedule that builds the wrapper again at each fold.
        fn = TimeDependent(ctx -> po.Online(EmpiricalPrior(); max_history = cap))
        @test maxdiff(cross_val_predict(mrp(fn), rd, online_cv), roll) < 1e-5
        # A batch door names the entry that holds the wrapper.
        msg = refusal(() -> cross_val_predict(mrp(TimeDependent(pick(plain, capped))), rd,
                                              batch_cv))
        @test occursin("opt.pe.val[3]", msg)
    end

    @testset "A schedule of optimisers" begin
        held = optimise(iv(plain), rows(rd, 1:50))
        inner = hrp(TimeDependent(pick(shrunk, plain)))
        sched = TimeDependent([mrp(plain), mrp(plain), inner, inner, held])
        o = cross_val_predict(sched, rd, online_cv)
        b = cross_val_predict(sched, rd, batch_cv)
        @test maxdiff(o, b) < 1e-5
        @test o.pred[n].res.w == held.w
        # The last fold gave a precomputed result, so the carrier holds it.
        @test o.opt.step === held
        @test isnothing(po.held_timestamps(o.opt))
        # Entries under `Online`.
        capped = hrp(po.Online(plain; max_history = w - p))
        o = cross_val_predict(TimeDependent([capped for _ in 1:n]), rd, online_cv)
        @test maxdiff(o,
                      cross_val_predict(hrp(plain), rd,
                                        IndexWalkForward(w, t; purged_size = p))) < 1e-10
        # A value that is not an optimiser is refused at the fold that gives it.
        @test_throws ArgumentError cross_val_predict(TimeDependent(ctx -> 1.0), rd,
                                                     online_cv)
    end

    @testset "The fallback of a `PreviousWeights`" begin
        # Fold 1 has no previous weights, so the fallback answers it.
        pw = PreviousWeights(;
                             fb = TimeDependent([iv(plain), nothing, nothing, nothing,
                                                 nothing]))
        o = cross_val_predict(pw, rd, online_cv)
        b = cross_val_predict(pw, rd, batch_cv)
        @test maxdiff(o, b) < 1e-10
        @test isapprox(o.pred[1].res.w, optimise(iv(plain), rows(rd, 1:ends[1])).w)
    end

    @testset "Under a multiple-randomised path and an asset view" begin
        sched = mrp(TimeDependent(pick(plain, shrunk)))
        mb = MultipleRandomised(batch_cv; subset_size = 4, n_subsets = 2, seed = 7)
        mo = MultipleRandomised(online_cv; subset_size = 4, n_subsets = 2, seed = 7)
        b = cross_val_predict(sched, rdg, mb)
        o = cross_val_predict(sched, rdg, mo)
        for (pb, q) in zip(b.pred, o.pred)
            @test maxdiff(q, pb) < 1e-5
        end
        @test maxdiff(cross_val_predict(sched, rd, online_cv; cols = 1:4),
                      cross_val_predict(sched, rd, batch_cv; cols = 1:4)) < 1e-5
        # A constant schedule of a wrapper is viewed through its value.
        td = TimeDependent(po.Online(plain))
        @test isa(po.port_opt_view(td, 1:4, X).val(nothing), po.Online)
    end

    @testset "The Result carries the schedule and the estimator of the last fold" begin
        sched = iv(TimeDependent(pick(plain, shrunk)))
        o = cross_val_predict(sched, rd, online_cv)
        @test isa(o.opt, po.ScheduledOnlineEstimator)
        @test o.opt.est === sched
        @test po.held_timestamps(o.opt) == ts[1:ends[n]]
        @test optimise(o.opt).w == o.pred[n].res.w
        # The value verb steps the entry of the last fold, and the Result keeps its state.
        more = po.partial_fit(o.opt, rows(rd, (ends[n] + 1):T))
        @test isapprox(optimise(more).w, optimise(iv(plain), rd).w; atol = 1e-10)
        @test po.held_timestamps(o.opt) == ts[1:ends[n]]
        # The configuration of the caller holds no state after the run.
        @test isnothing(po.online_entry_state(sched))
        @test all(x -> isnothing(po.online_entry_state(x)), sched.pe.val)
    end

    @testset "A resume steps the same entry, and fits a new one again" begin
        T0 = 120
        rd0 = rows(rd, 1:T0)
        n0 = n_splits(online_cv, rd0)
        @test n0 == 3
        for (opt, tol) in ((mrp, 1e-5), (iv, 1e-10)), at in (n0, n0 + 1, n0 + 2)
            # The entry changes at the last old fold, at the first new fold and after it.
            fn = opt(TimeDependent(ctx -> ctx.i >= at ? shrunk : plain))
            old = cross_val_predict(fn, rd0, online_cv)
            held = po.held_timestamps(old.opt)
            new = cross_val_predict(Resume(old), rd, online_cv)
            @test maxdiff(vcat(old, new), cross_val_predict(fn, rd, online_cv)) < tol
            @test isa(Resume(old), po.OptimiserResume)
            @test !isa(Resume(old), po.PipelineResume)
            @test po.is_time_dependent(Resume(old))
            # The resume copies the states, so the Result resumes again.
            @test po.held_timestamps(old.opt) == held
            again = cross_val_predict(Resume(old), rd, online_cv)
            @test weights(again) == weights(new)
        end
        # A schedule of optimisers, a `Blend` and a `Pipeline`.
        root = TimeDependent(ctx -> ctx.i >= 3 ? hrp(plain) : iv(plain))
        blend = Blend(; members = [root, EqualWeighted()])
        pipe = Pipeline(; steps = [iv(TimeDependent(ctx -> ctx.i >= 3 ? shrunk : plain))])
        for est in (root, blend, pipe)
            old = cross_val_predict(est, rd0, online_cv)
            new = cross_val_predict(Resume(old), rd, online_cv)
            one = cross_val_predict(est, rd, online_cv)
            @test maxdiff(vcat(old, new), one) < 1e-10
            @test maxdiff(one, cross_val_predict(est, rd, batch_cv)) < 1e-10
        end
        old = cross_val_predict(pipe, rd0, online_cv)
        @test isa(Resume(old), po.PipelineResume)
        @test po.allocation_pipeline(Resume(old)) === pipe
        @test isapprox(fit(old.opt).ctx.opt.w, old.pred[end].res.w; atol = 1e-10)
        # A vector schedule has one entry for each fold of one enumeration.
        vec = cross_val_predict(iv(TimeDependent(fill(plain, n0))), rd0, online_cv)
        @test_throws DimensionMismatch cross_val_predict(Resume(vec), rd, online_cv)
    end

    @testset "What the online arm and a step by hand still refuse" begin
        warm = partial_fit!(EmpiricalPrior(), X[1:10, :])
        # A vector entry with a state is refused before the first fold, a function value at
        # the fold that gives it.
        for td in (TimeDependent(pick(plain, warm)),
                   TimeDependent(ctx -> ctx.i == 3 ? warm : plain))
            msg = refusal(() -> cross_val_predict(iv(td), rd, online_cv))
            @test occursin("carrying a partial-fit state", msg)
        end
        # A wrapper in an entry where the step does not reach it.
        wf = JuMPWeightFinaliser(; pe = TimeDependent(fill(po.Online(plain), n)), slv = slv)
        msg = refusal(() -> cross_val_predict(InverseVolatility(; wf = wf), rd, online_cv))
        @test occursin("wf.pe.val[1]", msg)
        # The entries of a schedule in the fallback of an online selection head meet the same
        # checks before the first fold, at each depth of the chain (#2991).
        for fb in
            (iv(TimeDependent(pick(plain, warm))), TimeDependent(pick(iv(plain), iv(warm))),
             PreviousWeights(; fb = TimeDependent(pick(iv(plain), iv(warm)))))
            ops = OnlinePortfolioSelection(; rule = BuyAndHold(), fb = fb)
            for est in (ops, OnlinePortfolioSelection(; rule = BuyAndHold(), fb = ops))
                msg = refusal(() -> cross_val_predict(est, rd, online_cv))
                @test occursin("carrying a partial-fit state", msg)
            end
        end
        # A step by hand has no fold.
        for est in (iv(TimeDependent(fill(plain, n))), mrp(TimeDependent(fill(plain, n))),
                    TimeDependent(fill(iv(plain), n)),
                    Pipeline(; steps = [TimeDependent(fill(iv(plain), n))]))
            msg = refusal(() -> partial_fit!(est, rows(rd, 1:10)))
            @test occursin("no fold", msg) && occursin("cross_val_predict", msg)
        end
    end
end
