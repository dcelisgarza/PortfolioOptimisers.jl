#=
The fold loop takes the online step, issue #969, against the decision of #870 (ADR 0140),
with the declaration moved onto the scheme's type by #1211 (ADR 0167).

An Online Scheme — `OnlineIndexWalkForward(w, t)`, the walk-forward wrapped in `Online` by its
function constructor — sends `fold_loop` down a third arm: warm up once on the first training
window, fold each fold's new rows into one threaded estimator, and read it out where a refit
would have run. Two identities are the contract. The expanding one — the map's closing test's
first half — says the online run reaches the weights of `expand_train = true` fold for fold,
over a panel with a listing and a delisting, through a JuMP optimiser and a hierarchical one.
The capped one says a rolling batch scheme equals the online scheme with the prior's buffer
capped at the window. Around them sit the constructors, the purge, the refusals, the
ordering, and the public read-out entry.

The fixture is synthetic, because the identities are structural and a solver run over eight
assets is what keeps the JuMP families cheap.
=#
@testset "Online fold loop: the walk-forward wrapped in `Online` steps" begin
    using Test, PortfolioOptimisers, Clarabel, StableRNGs, Statistics, Dates, LinearAlgebra,
          FLoops
    po = PortfolioOptimisers
    rng = StableRNG(20260911)
    T, N = 160, 8
    X = randn(rng, T, N) ./ 100 .+ 0.0003
    nx = ["A$i" for i in 1:N]
    ts = Date(2024, 1, 1) .+ Day.(0:(T - 1))
    rd = ReturnsResult(; nx = nx, X = X, ts = ts)
    # A listing at row 31 and a delisting at row 131, expressed by the panel's masks.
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
    jopt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)
    hopt = HierarchicalOptimiser(; pe = EmpiricalPrior())
    mr = MeanRisk(; opt = jopt)
    hrp = HierarchicalRiskParity(; opt = hopt)
    w, t, p = 60, 20, 3
    rows(r, i) = po.port_opt_view(r, i, :)
    weights(res) = [pr.res.w for pr in res.pred]
    same_fields(a, b) = all(f -> isequal(getfield(a, f), getfield(b, f)),
                            (:nx, :X, :nf, :F, :nb, :B, :ts, :iv, :ivpa))
    function weight_tol(opt)
        solved = isa(opt, po.JuMPOptimisationEstimator) || isa(opt, NestedClustered)
        return isa(opt, RiskBudgeting) ? 5e-5 : (solved ? 1e-5 : 1e-10)
    end
    batch_cv = IndexWalkForward(w, t; purged_size = p, expand_train = true)
    online_cv = OnlineIndexWalkForward(w, t; purged_size = p)

    @testset "The expanding identity, over a panel with a listing and a delisting" begin
        fams = (mr, RiskBudgeting(; opt = jopt), hrp,
                HierarchicalEqualRiskContribution(; opt = hopt), InverseVolatility(),
                NestedClustered(; opti = mr, opto = mr))
        for r in (rd, rdg), opt in fams
            b = cross_val_predict(opt, r, batch_cv)
            o = cross_val_predict(opt, r, online_cv)
            @test length(o.pred) == length(b.pred) == n_splits(online_cv, r)
            for (pb, po_) in zip(b.pred, o.pred)
                @test isapprox(po_.res.w, pb.res.w; atol = weight_tol(opt))
                @test po_.res.imsk == pb.res.imsk
                # The test window is read the same way: the fold's returns series agrees to
                # the weights' own tolerance.
                @test isapprox(po_.rd.X, pb.rd.X; atol = weight_tol(opt))
            end
        end
        # The carrier the read-out rebuilds is exactly the batch fold's training window, and
        # the fold hands its callback no window of its own.
        cvr = split(online_cv, rdg)
        n = length(cvr.train_idx)
        seen = Int[]
        po.fold_loop(mr, n, FLoops.SequentialEx(); rd = rdg, train_idx = cvr.train_idx,
                     test_idx = cvr.test_idx, cv = online_cv) do fold
            push!(seen, fold.i)
            @test isnothing(fold.train)
            @test fold.test == cvr.test_idx[fold.i]
            @test same_fields(po.returns_result(fold.est), rows(rdg, cvr.train_idx[fold.i]))
            return po.fit_and_predict(fold.est, fold.rd, nothing, fold.test)
        end
        @test seen == 1:n
    end

    @testset "A meta-optimiser steps its inner cross-validation under an Online Scheme" begin
        # The `cv` field of a meta-optimiser takes an Online Scheme, and the outer problem
        # reads the same returns as under the expanding batch scheme.
        metas = (cv -> Stacking(; opti = [mr, InverseVolatility()],
                                opto = InverseVolatility(), cv = cv),
                 cv -> NestedClustered(; opti = mr, opto = InverseVolatility(), cv = cv))
        for mk in metas
            b = optimise(mk(batch_cv), rd)
            o = optimise(mk(online_cv), rd)
            @test o.cv === online_cv
            @test isapprox(o.reso.w, b.reso.w; atol = weight_tol(mr))
            @test isapprox(o.w, b.w; atol = weight_tol(mr))
        end
        # The inner Online Scheme is a scheme, not a sample buffer, so neither the batch
        # entry nor the entry of an outer online arm refuses it.
        st = first(metas)(online_cv)
        @test isnothing(po.online_wrapper_path(st))
        @test isnothing(po.online_unreached_path(st))
        @test length(cross_val_predict(st, rd, OnlineIndexWalkForward(100, 30)).pred) ==
              n_splits(OnlineIndexWalkForward(100, 30), rd)
    end

    @testset "A benchmark-relative walk fits X - B at every fold (#1645, #1651)" begin
        # A prior that states `x_src = ExcessSource()` fits `X - B` at every fold. The step
        # folds `X - B` into the prior and keeps the raw rows, so the online walk reaches the
        # batch weights fold for fold (ADR 0215, decision 1).
        Bv = randn(StableRNG(1645), T) ./ 100
        rdb = ReturnsResult(; nx = nx, X = X, ts = ts, nb = ["BM"], B = Bv)
        epx = EmpiricalPrior(; x_src = ExcessSource())
        for opt in (MeanRisk(; opt = JuMPOptimiser(; pe = epx, slv = slv)),
                    HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = epx),
                                           ser = HierarchicalSeriation(;
                                                                       cle = ClustersEstimator(;
                                                                                               x_src = ExcessSource()))))
            b = cross_val_predict(opt, rdb, batch_cv)
            o = cross_val_predict(opt, rdb, online_cv)
            @test length(o.pred) == length(b.pred)
            for (pb, po_) in zip(b.pred, o.pred)
                @test isapprox(po_.res.w, pb.res.w; atol = weight_tol(opt))
            end
        end
    end

    @testset "The capped identity: a rolling scheme equals an online one with a capped prior" begin
        rolling = IndexWalkForward(w + p, t; purged_size = p)
        stepped = OnlineIndexWalkForward(w + p, t; purged_size = p)
        @test all(length.(split(rolling, rd).train_idx) .== w)
        for (opt, capped) in ((mr,
                               MeanRisk(;
                                        opt = JuMPOptimiser(;
                                                            pe = po.Online(EmpiricalPrior(); max_history = w), slv = slv))),
                              (InverseVolatility(),
                               InverseVolatility(; pe = po.Online(EmpiricalPrior(); max_history = w))))
            b = cross_val_predict(opt, rd, rolling)
            o = cross_val_predict(capped, rd, stepped)
            for (pb, po_) in zip(b.pred, o.pred)
                # A capped buffer reads out over exactly the rolling window's rows, so the
                # two fits see the same sample and the weights agree to the solver's own
                # precision.
                @test isapprox(po_.res.w, pb.res.w; atol = weight_tol(opt))
            end
        end
    end

    @testset "The date form" begin
        bd = DateWalkForward(w, t; period = Day(1), purged_size = p, expand_train = true)
        od = OnlineDateWalkForward(w, t; period = Day(1), purged_size = p)
        @test split(od, rd).train_idx == split(bd, rd).train_idx
        for opt in (mr, hrp)
            b = cross_val_predict(opt, rdg, bd)
            o = cross_val_predict(opt, rdg, od)
            for (pb, po_) in zip(b.pred, o.pred)
                @test isapprox(po_.res.w, pb.res.w; atol = weight_tol(opt))
            end
        end
    end

    @testset "The purge: a row is folded when the window reaches it, never dropped" begin
        cvr = split(online_cv, rd)
        n = length(cvr.train_idx)
        folded = Vector{Int}(undef, n)
        po.fold_loop(InverseVolatility(), n, FLoops.SequentialEx(); rd = rd,
                     train_idx = cvr.train_idx, test_idx = cvr.test_idx, cv = online_cv
                     ) do fold
            i = fold.i
            rdp = po.returns_result(fold.est)
            folded[i] = size(rdp.X, 1)
            # Fold `i` has folded `1 : test_start_i - p`, and nothing beyond.
            @test rdp.X == X[1:(first(cvr.test_idx[i]) - 1 - p), :]
            @test folded[i] == last(cvr.train_idx[i])
            return po.fit_and_predict(fold.est, fold.rd, nothing, fold.test)
        end
        # The purged rows of fold `i` are folded by fold `i + 1`.
        for i in 1:(n - 1)
            @test first(cvr.test_idx[i]) - 1 <= folded[i + 1]
        end
    end

    @testset "The function constructors are the only door, and the window knob is set" begin
        # A plain scheme keeps the released default, stated by the caller.
        @test IndexWalkForward(252, 21).expand_train == false
        @test IndexWalkForward(252, 21; expand_train = true).expand_train == true
        @test DateWalkForward(252, 21).expand_train == false
        @test !hasfield(typeof(IndexWalkForward(252, 21)), :ff)
        # The constructor wraps the scheme with the window knob `true`, and forwards the
        # rest of the keywords.
        o = OnlineIndexWalkForward(252, 21; purged_size = 2, pws = DriftedWeights())
        @test isa(o, Online{<:IndexWalkForward, Nothing})
        @test o.est.expand_train == true
        @test o.est.purged_size == 2
        @test isa(o.est.pws, DriftedWeights)
        @test isnothing(o.max_history)
        od = OnlineDateWalkForward(252, 21; period = Day(1), purged_size = 2)
        @test isa(od, Online{<:DateWalkForward, Nothing})
        @test od.est.expand_train == true
        oh = OnlineHindsightSplit(; start = 5)
        @test isa(oh, Online{<:HindsightSplit, Nothing})
        @test oh.est.prefix == true && oh.est.start == 5
        # The window mismatch cannot be written: the knob is not a keyword of the
        # constructor, and neither is the wrapper's cap.
        @test_throws MethodError OnlineIndexWalkForward(252, 21; expand_train = false)
        @test_throws MethodError OnlineIndexWalkForward(252, 21; expand_train = true)
        @test_throws MethodError OnlineDateWalkForward(252, 21; expand_train = false)
        @test_throws MethodError OnlineHindsightSplit(; prefix = false)
        @test_throws MethodError OnlineIndexWalkForward(252, 21; max_history = 10)
        # `Online(cv)` by hand is refused by name, for every scheme, and the message points
        # at the constructors.
        for cv in
            (IndexWalkForward(252, 21; expand_train = true), DateWalkForward(252, 21),
             HindsightSplit(), KFold(), batch_cv)
            err = try
                Online(cv)
                nothing
            catch e
                e
            end
            @test isa(err, ArgumentError)
            @test occursin("OnlineIndexWalkForward", err.msg)
        end
        @test_throws ArgumentError Online(; est = IndexWalkForward(252, 21))
        # An Online Scheme in an estimator slot is refused at the warm-up.
        err = try
            po.update_online_estimator(online_cv)
            nothing
        catch e
            e
        end
        @test isa(err, ArgumentError) && occursin("`cv` argument", err.msg)
        # The predicate is read off the type, and every other scheme answers `false`.
        @test po.folds_are_stepped(online_cv)
        @test !po.folds_are_stepped(batch_cv)
        @test !po.folds_are_stepped(KFold())
        @test !po.folds_are_stepped(split(online_cv, rd))
        @test po.folds_are_stepped(MultipleRandomised(online_cv; seed = 1))
        @test !po.folds_are_stepped(MultipleRandomised(batch_cv; seed = 1))
        @test !po.folds_are_stepped(nothing)
        @test !po.folds_are_stepped(HindsightSplit())
        @test po.folds_are_stepped(OnlineHindsightSplit())
        # The scheme verbs forward to the wrapped walk-forward.
        @test split(online_cv, rd).train_idx == split(online_cv.est, rd).train_idx
        @test n_splits(online_cv, rd) == n_splits(online_cv.est, rd)
        @test po.fold_evaluation(online_cv) == po.fold_evaluation(online_cv.est)
    end

    @testset "A state at entry is refused, before any solve, and the error names the field" begin
        function refusal(opt, r = rd)
            try
                cross_val_predict(opt, r, online_cv)
                nothing
            catch e
                e
            end
        end
        # A stepped head: the context sits on the bundle.
        err = refusal(partial_fit!(mr, rows(rd, 1:5)))
        @test isa(err, ArgumentError) && occursin("`opt.cache`", err.msg)
        # A stepped host: the context sits on the host itself.
        err = refusal(partial_fit!(InverseVolatility(), rows(rd, 1:5)))
        @test isa(err, ArgumentError) && occursin("`cache`", err.msg)
        # A state three levels down, on a moment estimator the prior holds.
        me = partial_fit!(SimpleExpectedReturns(), X[1:5, :])
        err = refusal(MeanRisk(;
                               opt = JuMPOptimiser(; pe = EmpiricalPrior(; me = me),
                                                   slv = slv)))
        @test isa(err, ArgumentError) && occursin("`opt.pe.me.cache`", err.msg)
        # The walk itself, on the tree and on what is not one.
        @test isnothing(po.online_entry_state(mr))
        @test po.online_entry_state(partial_fit!(mr, rows(rd, 1:5))) == "opt.cache"
        @test isnothing(po.online_entry_state(nothing))
        @test isnothing(po.online_entry_state(TimeDependent([me]; default = me)))
        # Found by #1638: the walk read the fields of `estimator_fields` alone, which skips a
        # vector, so a Descriptor that the caller folded in a factor list escaped it, and the
        # first step of the carry fold read its state.
        pnl = asset_panel([NumericPanelInput(; name = "market_cap", vals = ones(20, N))])
        cold = RollingLogReturn(; window = 5)
        warm = partial_fit!(cold, ReturnsResult(; nx = nx, X = X[1:20, :], pnl = pnl))
        function listed(de)
            return CrossSectionalFactorPrior(;
                                             factors = ["market" => ConstantExposure(),
                                                        "mom" => CompositeExposure(;
                                                                                   descriptors = [de],
                                                                                   family = "style")])
        end
        @test po.online_entry_state(listed(warm)) == "factors[2].descriptors[1].cache"
        @test isnothing(po.online_entry_state(listed(cold)))
        scored = CrossSectionalFactorPrior(; factors = ["market" => ConstantExposure()],
                                           rfe = ExpWeightedReturnForecast(;
                                                                           scores = DescriptorScores(;
                                                                                                     descriptors = [warm])))
        @test po.online_entry_state(scored) == "rfe.scores.descriptors[1].cache"
        @test po.online_entry_state([[nothing], [me]]) == "[2][1].cache"
        # The batch arms read a stepped estimator as configuration, as they always did.
        @test isapprox(weights(cross_val_predict(partial_fit!(mr, rows(rd, 1:5)), rd,
                                                 batch_cv)),
                       weights(cross_val_predict(mr, rd, batch_cv)); atol = 1e-5)
    end

    @testset "A wrapper the warm-up does not reach is refused at entry, by its path" begin
        # The warm-up resolves the prior of the optimiser alone. A wrapper in an inner
        # optimiser of a meta-optimiser, or in a fallback, never got a buffer, and the batch
        # door of the read-out refused it by telling the caller to run the Online Scheme the
        # caller was already running.
        wrapped = MeanRisk(;
                           opt = JuMPOptimiser(; pe = po.Online(EmpiricalPrior()),
                                               slv = slv))
        for (opt, path) in ((NestedClustered(; opti = wrapped, opto = mr), "opti.opt.pe"),
                            (MeanRisk(; opt = jopt, fb = wrapped), "fb.opt.pe"))
            @test po.online_unreached_path(opt) == path
            err = try
                cross_val_predict(opt, rd, online_cv)
                nothing
            catch e
                e
            end
            @test isa(err, ArgumentError)
            @test occursin("`$(path)`", err.msg)
            @test occursin("the warm-up does not resolve it", err.msg)
        end
        # A wrapper on the prior of the optimiser is resolved, and passes.
        @test isnothing(po.online_unreached_path(wrapped))
        @test isnothing(po.online_unreached_path(InverseVolatility(;
                                                                   pe = po.Online(EmpiricalPrior()))))
        @test isnothing(po.online_unreached_path(EqualWeighted()))
        # One untyped method answers every value (#2108). A pipeline runs its own warm-up and
        # leaves no wrapper. A value that is not an estimator holds no wrapper, and the
        # warm-up passes it unchanged, as the traversal owns the identity on a leaf (#2109).
        @test isnothing(po.online_unreached_path(Pipeline(; steps = (PricesToReturns(),))))
        @test isnothing(po.online_unreached_path(1.5))
        @test po.update_online_estimator(1.5) === 1.5
    end

    @testset "A schedule reaches stateless fields only" begin
        cvr = split(online_cv, rd)
        n = length(cvr.train_idx)
        # On the prior: refused at warm-up. The schedule is as long as the enumeration, so
        # the fold count admits it and the refusal is the online arm's own. (A JuMP or
        # hierarchical head's `opt` cannot hold a schedule at all: its bound refuses one at
        # construction.)
        sched_pe = MeanRisk(;
                            opt = JuMPOptimiser(;
                                                pe = TimeDependent(fill(EmpiricalPrior(),
                                                                        n);
                                                                   default = EmpiricalPrior()),
                                                slv = slv))
        err = try
            cross_val_predict(sched_pe, rd, online_cv)
            nothing
        catch e
            e
        end
        @test isa(err, ArgumentError) && occursin("`JuMPOptimiser.pe`", err.msg)
        @test occursin("a batch scheme, such as `IndexWalkForward`", err.msg)
        @test_throws TypeError MeanRisk(; opt = TimeDependent([jopt]; default = jopt))
        # A schedule of optimisers at the root.
        sched_root = TimeDependent(fill(mr, n); default = mr)
        err = try
            cross_val_predict(sched_root, rd, online_cv)
            nothing
        catch e
            e
        end
        @test isa(err, ArgumentError) && occursin("stateless fields only", err.msg)
        @test occursin("a batch scheme, such as `IndexWalkForward`", err.msg)
        # Both schedules run in batch, where a fold resolves them before it fits.
        @test length(cross_val_predict(sched_pe, rd, batch_cv).pred) == n
        @test length(cross_val_predict(sched_root, rd, batch_cv).pred) == n
        # The step's own refusals say the same thing.
        for bad in (sched_pe, sched_root)
            err = try
                partial_fit!(bad, rows(rd, 1:1))
                nothing
            catch e
                e
            end
            @test isa(err, ArgumentError) && occursin("stateless fields only", err.msg)
        end
        # A schedule on `wb` composes, and the state threads unchanged through the swap:
        # the online run equals the expanding batch run under the same schedule.
        wbs = [WeightBounds(; lb = 0.0, ub = 0.3 + 0.05 * (i - 1)) for i in 1:n]
        tdmr = MeanRisk(;
                        opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv,
                                            wb = TimeDependent(wbs)))
        b = cross_val_predict(tdmr, rd, batch_cv)
        o = cross_val_predict(tdmr, rd, online_cv)
        for (i, (pb, po_)) in enumerate(zip(b.pred, o.pred))
            @test isapprox(po_.res.w, pb.res.w; atol = 1e-5)
            @test maximum(po_.res.w) <= wbs[i].ub + 1e-6
        end
        # And the callback sees the schedule resolved on its copy while the threaded
        # estimator keeps its state.
        po.fold_loop(tdmr, n, FLoops.SequentialEx(); rd = rd, train_idx = cvr.train_idx,
                     test_idx = cvr.test_idx, cv = online_cv) do fold
            @test fold.est.opt.wb == wbs[fold.i]
            @test !isnothing(fold.est.opt.cache)
            return po.fit_and_predict(fold.est, fold.rd, nothing, fold.test)
        end
        # A schedule on an inner optimiser of a meta-optimiser carries no state either, so
        # the online arm takes it and resolves it per fold.
        mr_sd = MeanRisk(; opt = jopt, r = StandardDeviation())
        sched_in = NestedClustered(;
                                   opti = TimeDependent([isodd(i) ? mr : mr_sd for i in 1:n]),
                                   opto = mr)
        @test length(cross_val_predict(sched_in, rd, online_cv).pred) == n
    end

    @testset "The warm-up resolves every wrapper" begin
        cvr = split(online_cv, rd)
        n = length(cvr.train_idx)
        wrapped = MeanRisk(;
                           opt = JuMPOptimiser(; pe = po.Online(EmpiricalPrior()),
                                               slv = slv))
        po.fold_loop(wrapped, n, FLoops.SequentialEx(); rd = rd, train_idx = cvr.train_idx,
                     test_idx = cvr.test_idx, cv = online_cv) do fold
            @test !isa(fold.est.opt.pe, po.Online)
            @test isa(fold.est.opt.pe, EmpiricalPrior)
            @test isa(po.partial_fit_cache(fold.est.opt.pe), po.SampleBufferState)
            @test isnothing(po.online_entry_state(wrapped))
            return po.fit_and_predict(fold.est, fold.rd, nothing, fold.test)
        end
        # A wrapped prior refits from its buffer and reaches the expanding batch weights.
        @test isapprox(weights(cross_val_predict(wrapped, rd, online_cv)),
                       weights(cross_val_predict(mr, rd, batch_cv)); atol = 1e-5)
    end

    @testset "A wrapper at a batch door is refused by name, not by the method table (#1033)" begin
        function refusal(f)
            try
                f()
                nothing
            catch e
                e
            end
        end
        ope = po.Online(EmpiricalPrior())
        iv = InverseVolatility(; pe = ope)
        jmr = MeanRisk(; opt = JuMPOptimiser(; pe = ope, slv = slv))
        hrp = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = ope))
        nco = NestedClustered(; opti = iv, opto = InverseVolatility())
        # The walk names the path from the root, `""` for a wrapper itself, and nothing
        # for a wrapper-free tree, a schedule, and what is not an estimator.
        @test po.online_wrapper_path(iv) == "pe"
        @test po.online_wrapper_path(jmr) == "opt.pe"
        @test po.online_wrapper_path(hrp) == "opt.pe"
        @test po.online_wrapper_path(nco) == "opti.pe"
        @test po.online_wrapper_path(ope) == ""
        @test isnothing(po.online_wrapper_path(mr))
        @test isnothing(po.online_wrapper_path(nothing))
        @test isnothing(po.online_wrapper_path(TimeDependent([EmpiricalPrior()];
                                                             default = EmpiricalPrior())))
        # The plain `optimise`, on a naive host, a JuMP head, a hierarchical head, and a
        # meta-optimiser: the path and both exits are in the message.
        for (opt, path) in
            ((iv, "`pe`"), (jmr, "`opt.pe`"), (hrp, "`opt.pe`"), (nco, "`opti.pe`"))
            err = refusal(() -> optimise(opt, rd))
            @test isa(err, ArgumentError)
            @test occursin("enters `optimise`", err.msg)
            @test occursin(path, err.msg)
            @test occursin("OnlineIndexWalkForward", err.msg)
        end
        # A fallback chain takes the generic door, and the walk reaches the chain's head.
        err = refusal(() -> optimise(MeanRisk(; opt = JuMPOptimiser(; pe = ope, slv = slv),
                                              fb = InverseVolatility()), rd))
        @test isa(err, ArgumentError) && occursin("`opt.pe`", err.msg)
        # The fold loop's batch arms, once at the door: a plain walk-forward,
        # and a combinatorial scheme.
        for cv in (batch_cv, CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 2))
            err = refusal(() -> cross_val_predict(iv, rd, cv))
            @test isa(err, ArgumentError)
            @test occursin("not an Online Scheme", err.msg) && occursin("`pe`", err.msg)
        end
        # The online arm resolves the same estimators, and reads them out through
        # `optimise(opt)` without meeting the door.
        res = cross_val_predict(iv, rd, online_cv)
        @test isa(optimise(res.opt), po.OptimisationResult)
        @test isa(cross_val_predict(jmr, rd, online_cv), MultiPeriodPredictionResult)
        # A schedule on `pe` with plain entries passes the batch door.
        @test isa(optimise(InverseVolatility(;
                                             pe = TimeDependent([EmpiricalPrior()];
                                                                default = EmpiricalPrior())),
                           rd), po.OptimisationResult)
    end

    @testset "Ordering: the online arm runs in order and announces nothing" begin
        # A `MeanRisk` needs no previous weights, so its batch run takes the parallel arm
        # and says nothing; the online run says nothing either, because an Online Scheme is
        # chosen by name through its constructor and there is no accident to report.
        @test_logs cross_val_predict(mr, rd, batch_cv)
        @test_logs cross_val_predict(mr, rd, online_cv)
        # An optimiser that needs the previous weights still takes the online arm first,
        # and only the batch run, which the loop made sequential on its own, says so.
        tn = MeanRisk(;
                      opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv,
                                          tn = Turnover(; w = fill(inv(N), N), val = 0.5)))
        @test_logs (:info, po.cv_sequential_info()) cross_val_predict(tn, rd, batch_cv)
        @test_logs cross_val_predict(tn, rd, online_cv)
        @test isapprox(weights(cross_val_predict(tn, rd, online_cv)),
                       weights(cross_val_predict(tn, rd, batch_cv)); atol = 1e-5)
        # Under a multiple-randomised scheme every path threads its own sliced estimator,
        # and reaches the batch path's weights.
        mb = MultipleRandomised(batch_cv; subset_size = 5, n_subsets = 2, seed = 7)
        mo = MultipleRandomised(online_cv; subset_size = 5, n_subsets = 2, seed = 7)
        @test split(mo, rd).asset_idx == split(mb, rd).asset_idx
        b = cross_val_predict(mr, rdg, mb)
        o = @test_logs cross_val_predict(mr, rdg, mo)
        for (pathb, patho) in zip(b.pred, o.pred)
            @test length(patho.pred) == length(pathb.pred)
            for (pb, po_) in zip(pathb.pred, patho.pred)
                @test isapprox(po_.res.w, pb.res.w; atol = 1e-5)
                @test po_.rd.nx == pb.rd.nx
            end
        end
    end

    @testset "A failed step leaves the previous weights where they were (#1021)" begin
        # The oracle's online loop skips `set_params(previous_weights = …)` on a failed
        # step. Here the online arm advances `prev` by the same rule as the batch arm, so a
        # failed step threads nothing and the step after it reads the last threadable one.
        ok = WeightBounds(; lb = zeros(N), ub = ones(N))
        bad = WeightBounds(; lb = fill(0.5, N), ub = ones(N))
        sets = UniverseSets(; dict = Dict("nx" => nx))
        tnw = fill(inv(N), N)
        n = n_splits(online_cv, rd)
        @test n >= 3
        sched(k) = TimeDependent([i == k ? bad : ok for i in 1:n])
        function mk(k; fb = nothing)
            return MeanRisk(;
                            opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv,
                                                tn = Turnover(; w = tnw, val = 0.5),
                                                wb = sched(k), sets = sets), fb = fb)
        end
        threaded(p) = p.res.jr.jor.tn.w
        sfd = SelfFinancingDrift()
        online_d = OnlineIndexWalkForward(w, t; purged_size = p, wd = sfd,
                                          pws = DriftedWeights())
        batch_d = IndexWalkForward(w, t; purged_size = p, expand_train = true, wd = sfd,
                                   pws = DriftedWeights())
        for (cvo, cvb) in ((online_cv, batch_cv), (online_d, batch_d))
            o = cross_val_predict(mk(2), rd, cvo)
            b = cross_val_predict(mk(2), rd, cvb)
            @test isa(o.pred[2].res.retcode, OptimisationFailure)
            @test all(isnan, o.pred[2].res.w)
            @test isa(o.pred[3].res.retcode, OptimisationSuccess)
            # The online step reads what the batch fold reads, to the batch identity's
            # tolerance: fold 1's target with no source, fold 2's held book with one.
            @test isapprox(threaded(o.pred[3]), threaded(b.pred[3]); atol = 1e-5)
            @test isapprox(o.pred[3].res.w, b.pred[3].res.w; atol = 1e-5)
        end
        o = cross_val_predict(mk(2), rd, online_cv)
        @test threaded(o.pred[3]) == o.pred[1].res.w
        od = cross_val_predict(mk(2), rd, online_d)
        @test od.pred[2].hw.w0 == od.pred[1].hw.w
        @test threaded(od.pred[3]) == od.pred[2].hw.w
        # The hold-only fallback rescues the step, online as in batch.
        of = cross_val_predict(mk(2; fb = PreviousWeights()), rd, online_cv)
        @test isa(of.pred[2].res.retcode, OptimisationSuccess)
        @test of.pred[2].res.w == of.pred[1].res.w
        @test threaded(of.pred[3]) == of.pred[1].res.w
        # An estimator fallback fits its own prior over the window that the read-out
        # rebuilds, not the carried prior of the primary, so it answers the step as it
        # answers the batch fold (#1633).
        ofi = cross_val_predict(mk(2; fb = InverseVolatility()), rd, online_cv)
        bfi = cross_val_predict(mk(2; fb = InverseVolatility()), rd, batch_cv)
        @test isa(ofi.pred[2].res.retcode, OptimisationSuccess)
        @test isa(only(ofi.pred[2].res.fb)[1], MeanRisk)
        @test isapprox(ofi.pred[2].res.w, bfi.pred[2].res.w; atol = 1e-10)
        # A failure at step 1 threads nothing, so step 2 reads the estimator's own `w`.
        o1 = cross_val_predict(mk(1), rd, online_d)
        @test isa(o1.pred[1].res.retcode, OptimisationFailure)
        @test all(isnan, o1.pred[1].hw.w)
        @test threaded(o1.pred[2]) == tnw
    end

    @testset "A frontier population is refused after fold 1, and one fold equals batch" begin
        # The online arm refuses a population as the batch arms do: fold 1 reads no previous
        # weights and solves, and fold 2 is refused by name. A fixed turnover reads none.
        front_tn(tn) = MeanRisk(;
                                opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv,
                                                    tn = tn,
                                                    ret = ArithmeticReturn(;
                                                                           settings = JuMPReturnsSettings(;
                                                                                                          lb = Frontier(;
                                                                                                                        N = 5)))))
        cvr = split(online_cv, rd)
        n = length(cvr.train_idx)
        seen = Int[]
        err = try
            po.fold_loop(front_tn(Turnover(; val = 0.5, w = fill(inv(N), N))), n,
                         FLoops.SequentialEx(); rd = rd, train_idx = cvr.train_idx,
                         test_idx = cvr.test_idx, cv = online_cv) do fold
                push!(seen, fold.i)
                return po.fit_and_predict(fold.est, fold.rd, nothing, fold.test)
            end
            nothing
        catch e
            e
        end
        @test seen == [1]
        @test isa(err, ArgumentError) && occursin("population of 5 portfolios", err.msg)
        fx = front_tn(Turnover(; val = 0.5, w = fill(inv(N), N), fixed = true))
        @test length(cross_val_predict(fx, rd, online_cv).pred) == n
        # A scheme with one fold: the warm-up is the whole run, and fold 1 gains no row.
        one_b = IndexWalkForward(T - t, t; expand_train = true)
        one_o = OnlineIndexWalkForward(T - t, t)
        @test n_splits(one_o, rd) == 1
        @test isapprox(cross_val_predict(mr, rd, one_o).pred[1].res.w,
                       cross_val_predict(mr, rd, one_b).pred[1].res.w; atol = 1e-5)
    end

    @testset "The read-out entry: a hand-stepped estimator equals the cold one" begin
        cvr = split(online_cv, rd)
        for i in (1, 3)
            train, test = cvr.train_idx[i], cvr.test_idx[i]
            stepped = partial_fit!(po.update_online_estimator(mr), rows(rd, train))
            cold = po.fit_and_predict(mr, rd, train, test)
            warm = po.fit_and_predict(stepped, rd, nothing, test)
            @test isapprox(warm.res.w, cold.res.w; atol = 1e-5)
            @test isapprox(warm.rd.X, cold.rd.X; atol = 1e-5)
            # The result form ignores the training window and predicts as `predict` does.
            # It passes every keyword to `predict`, which refuses a wrong one (#2066). The
            # message names `predict`, so the call reached it: a missing method of
            # `fit_and_predict` would name `fit_and_predict`.
            @test po.fit_and_predict(cold.res, rd, train, test).rd.X == cold.rd.X
            @test_throws r"no method matching predict\(" po.fit_and_predict(cold.res, rd,
                                                                            train, test;
                                                                            w_previous = nothing)
            # And with an asset view: the stepped estimator is sliced as the cold one is.
            cold = po.fit_and_predict(mr, rd, train, test, 2:6)
            warm = po.fit_and_predict(stepped, rd, nothing, test, 2:6)
            @test isapprox(warm.res.w, cold.res.w; atol = 1e-5)
            @test warm.rd.nx == cold.rd.nx == nx[2:6]
        end
        # A cold estimator with no window has nothing to read out.
        @test_throws ArgumentError po.fit_and_predict(mr, rd, nothing, cvr.test_idx[1])
    end

    @testset "The context of a fold carries what the fold loop hands it (#1912)" begin
        cvr = split(online_cv, rd)
        n = length(cvr.test_idx)
        # A schedule that is a function of the context records what the online arm hands it.
        seen = TimeDependentContext[]
        function record(ctx)
            push!(seen, ctx)
            return mr
        end
        sched_fn = NestedClustered(; opti = TimeDependent(record), opto = mr)
        res = cross_val_predict(sched_fn, rd, online_cv)
        @test length(res.pred) == n
        @test sort!(unique(c.i for c in seen)) == 1:n
        @test all(c -> c.n == n && c.test_idx == cvr.test_idx, seen)
        @test all(c -> c.train_idx == cvr.train_idx, seen)
        @test all(c -> isnothing(c.path_id) && c.rd.nx == nx, seen)
        # The first fold has no previous weights, and each later fold carries the weights
        # that the fold before it gave.
        for c in seen
            if c.i == 1
                @test isnothing(c.w_prev)
            else
                @test c.w_prev == res.pred[c.i - 1].res.w
            end
        end
    end

    @testset "The search and the Pipeline take the loop at their doors" begin
        # The search took the loop in #1020 and the Pipeline in #1022, so no door refuses a
        # Online Scheme any more; the Pipeline's identities are pinned in test_24f.
        pgrid = ["opt.l1" => range(; start = 0.0005, stop = 0.001, length = 2)]
        @test isa(search_cross_validation(MeanRisk(;
                                                   opt = JuMPOptimiser(;
                                                                       pe = EmpiricalPrior(),
                                                                       slv = slv,
                                                                       l1 = 0.0005)),
                                          GridSearchCrossValidation(pgrid; cv = online_cv,
                                                                    r = ConditionalValueatRisk()),
                                          rd), SearchCrossValidationResult)
        pipe = Pipeline(; steps = (EmpiricalPrior(), EqualWeighted()))
        o = cross_val_predict(pipe, rd, online_cv)
        b = cross_val_predict(pipe, rd, batch_cv)
        @test length(o.pred) == length(b.pred) == n_splits(batch_cv, rd)
        @test all(isapprox(x.res.w, y.res.w; atol = 1e-10)
                  for (x, y) in zip(o.pred, b.pred))
        @test isa(cross_val_predict(pipe, rd,
                                    MultipleRandomised(online_cv; subset_size = 5,
                                                       seed = 1)),
                  PopulationPredictionResult)
        # And the arm's entry walk refuses a pipeline carrying a state, by name.
        warm = po.partial_fit!(pipe, rows(rd, 1:w))
        @test_throws ArgumentError po.assert_online_entry(warm)
    end
end
