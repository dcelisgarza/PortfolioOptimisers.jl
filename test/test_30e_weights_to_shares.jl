#=
`WeightsToShares`, the last step of a `Pipeline`, which turns the target weights of the `opt`
slot into share counts at the last price of the `prices` slot. One equality defines it: the
`allocation` slot equals `optimise(alg, FiniteAllocationInput(res.ctx.opt; prices = <last
row>))` by hand. The testsets check that equality, its consequences in the folds, the search,
the prediction and the online step, and every refusal.
=#
using Test, PortfolioOptimisers, TimeSeries, Dates, StableRNGs, Clarabel, HiGHS

# An executor that runs no fold: an entry check that refuses before the folds runs first.
struct NoFoldEx <: PortfolioOptimisers.FLoops.Transducers.Executor end

@testset "WeightsToShares" begin
    po = PortfolioOptimisers

    T, N = 80, 4
    ts = Date(2020, 1, 1) .+ Day.(0:(T - 1))
    P = 100 .* cumprod(1 .+ 0.01 .* randn(StableRNG(11), T, N); dims = 1)
    nx = string.("A", 1:N)
    pr = PricesResult(; X = TimeArray(ts, P, nx))
    rd = po.prices_to_returns(pr.X)
    cv = IndexWalkForward(40, 10)
    nf = length(split(cv, pr).train_idx)
    mk(opt = InverseVolatility(); kw...) = Pipeline(;
                                                    steps = (PricesToReturns(), opt,
                                                             WeightsToShares(; cash = 1e4,
                                                                             kw...)))
    by_hand(res, alg, p; kw...) = optimise(alg,
                                           FiniteAllocationInput(res.ctx.opt; prices = p,
                                                                 cash = 1e4, kw...))
    mip = Solver(; name = :highs, solver = HiGHS.Optimizer,
                 settings = Dict("log_to_console" => false))

    @testset "the fields are those of the input, with its defaults" begin
        fs = filter(f -> !(f in (:w, :prices, :wl)), fieldnames(FiniteAllocationInput))
        @test fieldnames(WeightsToShares) == (:allocator, fs..., :mws, :in_folds)
        @test po.WEIGHTS_TO_SHARES_FIELDS == fs
        s = WeightsToShares()
        fai = FiniteAllocationInput(; w = [1.0], prices = [1.0])
        for f in fs
            @test isequal(getfield(s, f), getfield(fai, f))
        end
        @test WeightsToShares(; cash = 7.0).prev_cash == 7.0
        @test s.allocator isa GreedyAllocation
        @test s.mws isa RealisedWeights
        @test s.in_folds === true
        # Each generated field takes the type of the input, and a schedule.
        @test_throws TypeError WeightsToShares(; cash = "1")
        @test_throws TypeError WeightsToShares(; imsk = [true, false])
        # The inner constructor takes the argument types of the input, or a schedule. The
        # positional constructor of `@concrete` is broader still (#264), so the check reads
        # the typed method of each.
        typed(T, n) = only(filter(m -> !isa(m.sig, UnionAll) && m.nargs == n + 1,
                                  collect(methods(T))))
        fa = fieldnames(FiniteAllocationInput)
        tys = NamedTuple{fa}(Base.tail(fieldtypes(typed(FiniteAllocationInput, length(fa)).sig)))
        m = typed(WeightsToShares, length(fs) + 3)
        # The cash before the trade also takes the rule that reads the cash of the step.
        bound(f) = f === :prev_cash ? Union{tys[f], SameAsCounterpart} : tys[f]
        @test fieldtypes(m.sig)[3:(end - 2)] ==
              Tuple(Union{bound(f), TimeDependent} for f in fs)
        @test tys.cash === Number && tys.imsk === Union{Nothing, BitVector}
        @test_throws DomainError WeightsToShares(; cash = 0.0)
        @test_throws DomainError WeightsToShares(; prev_cash = -1.0)
        @test_throws po.IsEmptyError WeightsToShares(; imsk = falses(2))
        @test po.time_dependent_field_defaults(WeightsToShares(; cash = 5.0)).prev_cash ==
              5.0
        @test po.time_dependent_field_defaults(WeightsToShares(;
                                                               cash = TimeDependent([1.0];
                                                                                    default = 3.0))).prev_cash ==
              3.0
        @test po.time_dependent_field_defaults(WeightsToShares(;
                                                               cash = TimeDependent([1.0]))).prev_cash ==
              1e6
    end

    @testset "the cash before the trade follows the cash under the rule" begin
        same = SameAsCounterpart()
        fees = Fees(; tn = Turnover(; w = fill(0.25, N), val = 0.05))
        opt = InverseVolatility()
        shares(s) = fit(Pipeline(; steps = (PricesToReturns(), opt, s)), pr).ctx.allocation
        rule = WeightsToShares(; cash = 1e4, prev_cash = same, fees = fees)
        a, b = shares(rule), shares(WeightsToShares(; cash = 1e4, fees = fees))
        @test (a.shares, a.cash) == (b.shares, b.cash)
        # A rebuild with another cash moves both under the rule, and leaves a copy.
        moved = po.rebuild_struct(rule, (; cash = 5e4))
        a, b = shares(moved), shares(WeightsToShares(; cash = 5e4, fees = fees))
        @test (a.shares, a.cash) == (b.shares, b.cash)
        copied = po.rebuild_struct(WeightsToShares(; cash = 1e4, fees = fees),
                                   (; cash = 5e4))
        @test copied.prev_cash == 1e4
        @test shares(copied).cash != a.cash
        # The view of a universe step and a schedule of the cash keep the rule.
        @test po.pipeline_step_view(rule, 1:N, nothing).prev_cash === same
        td = WeightsToShares(; cash = TimeDependent([1e4, 2e4]; default = 3e4),
                             prev_cash = same)
        @test po.reset_time_dependent_step(td).prev_cash === same
        @test_throws r"cash" WeightsToShares(; cash = same)
    end

    @testset "the allocation equals the allocation by hand" begin
        for alg in (GreedyAllocation(), DiscreteAllocation(; slv = mip))
            res = fit(mk(; allocator = alg), pr)
            hand = by_hand(res, alg, P[end, :])
            @test res.ctx.allocation.shares == hand.shares
            @test res.ctx.allocation.cash ≈ hand.cash
            @test res["allocation"] === res.ctx.allocation
            @test res.w == res.ctx.opt.w
            @test res.mws isa RealisedWeights
        end
        pipe = mk()
        @test pipe.names == ("returns", "opt", "allocation")
        @test po.pipe_writes(pipe) === :allocation
        # A bare allocator runs as the step, and a PipelineStep of the step too.
        bare = fit(Pipeline(;
                            steps = (PricesToReturns(), InverseVolatility(),
                                     GreedyAllocation())), pr)
        @test bare.ctx.allocation.shares ==
              by_hand(bare, GreedyAllocation(), P[end, :]; cash = 1e6).shares
        @test bare.mws isa RealisedWeights
        ps = fit(Pipeline(;
                          steps = (PricesToReturns(), InverseVolatility(),
                                   PipelineStep(; est = WeightsToShares(; cash = 1e4),
                                                writes = :allocation))), pr)
        @test ps.ctx.allocation.shares == by_hand(ps, GreedyAllocation(), P[end, :]).shares
        # A PipelineStep of a bare allocator runs as the step, and the context injects
        # nothing into it.
        alg = GreedyAllocation()
        psa = PipelineStep(; est = alg, writes = :allocation)
        pa = fit(Pipeline(; steps = (PricesToReturns(), InverseVolatility(), psa)), pr)
        @test pa.ctx.allocation.shares == bare.ctx.allocation.shares
        @test po.maybe_inject_step(psa, pa.ctx) === psa
        @test po.maybe_inject_step(alg, pa.ctx) === alg
        # A step and a bare allocator write the allocation slot from the weights and the
        # prices.
        for s in (WeightsToShares(), alg)
            @test po.pipe_writes(s) === :allocation
            @test po.pipe_reads(s) == (:opt, :prices)
            @test po.is_allocation_step(s)
        end
        # A pipeline with no allocation step records no source.
        @test isnothing(fit(Pipeline(; steps = (PricesToReturns(), InverseVolatility())),
                            pr).mws)
        # The step reads the prices by the names of the returns.
        rev = PricesResult(; X = TimeArray(ts, P[:, N:-1:1], reverse(nx)))
        @test po.allocation_prices(rev, rd) == P[end, :]
        @test_throws "names no asset" po.allocation_prices(pr, nothing)
        @test_throws ArgumentError po.allocation_prices(pr,
                                                        ReturnsResult(; nx = ["Z", "A2"],
                                                                      X = rd.X[:, 1:2]))
    end

    @testset "the terminal order" begin
        @test_throws ArgumentError Pipeline(;
                                            steps = (PricesToReturns(), WeightsToShares(),
                                                     InverseVolatility()))
        @test_throws ArgumentError Pipeline(;
                                            steps = (PricesToReturns(), WeightsToShares()))
        @test_throws ArgumentError Pipeline(; steps = (WeightsToShares(),))
        @test_throws "allocation step writes" Pipeline(;
                                                       steps = (PricesToReturns(),
                                                                InverseVolatility(),
                                                                WeightsToShares(),
                                                                GreedyAllocation()))
        @test_throws "nested Pipeline" Pipeline(;
                                                steps = (PricesToReturns(),
                                                         Pipeline(;
                                                                  steps = (InverseVolatility(),
                                                                           WeightsToShares()))))
        @test_throws "nested Pipeline" Pipeline(;
                                                steps = (PricesToReturns(),
                                                         PipelineStep(;
                                                                      est = Pipeline(;
                                                                                     steps = (InverseVolatility(),
                                                                                              WeightsToShares())),
                                                                      writes = :allocation)))
        @test_throws "declares writes" Pipeline(;
                                                steps = (PricesToReturns(),
                                                         InverseVolatility(),
                                                         PipelineStep(;
                                                                      est = WeightsToShares(),
                                                                      writes = :opt)))
        @test_throws "optimisation step writes" Pipeline(;
                                                         steps = (PricesToReturns(),
                                                                  InverseVolatility(),
                                                                  EqualWeighted(),
                                                                  WeightsToShares()))
        # A vector of steps follows the same rules.
        @test Pipeline(;
                       steps = Any[PricesToReturns(), InverseVolatility(),
                                   WeightsToShares()]).names[end] == "allocation"
        @test (:opt, :allocation) == po.PIPELINE_TERMINAL_SLOTS
        @test all(s -> !(:allocation in s), values(po.PIPELINE_INVALIDATES))
        # The walks that compare the steps with the last optimiser read the optimiser
        # before the allocation step: a target that it cannot receive is refused, and a
        # reader of the Excess Frame warns as it does with no allocation step.
        thr = PipelineStep(; est = ThresholdEstimator(; val = 0.05), reads = (:returns,),
                           writes = :constraints, target = :lt)
        @test_throws ArgumentError Pipeline(;
                                            steps = (thr, EqualWeighted(),
                                                     WeightsToShares()))
        hexc = HierarchicalRiskParity(;
                                      ser = HierarchicalSeriation(;
                                                                  cle = ClustersEstimator(;
                                                                                          x_src = ExcessSource())))
        @test_logs (:warn, r": `steps\[1\]`\.") Pipeline(;
                                                         steps = (EmpiricalPrior(), hexc,
                                                                  WeightsToShares()))
    end

    @testset "returns data is refused at each entry" begin
        pipe = mk()
        @test_throws "holds no price" fit(pipe, rd)
        @test_throws "holds no price" cross_val_predict(pipe, rd, cv)
        @test_throws "holds no price" cross_val_predict(Online(pipe), rd,
                                                        OnlineIndexWalkForward(40, 10))
        @test_throws "holds no price" search_cross_validation(pipe,
                                                              GridSearchCrossValidation(["allocation.cash" =>
                                                                                             [1e4,
                                                                                              2e4]];
                                                                                        cv = cv),
                                                              rd)
        @test_throws "holds no price" po.partial_fit!(po.update_online_estimator(pipe), rd)
        @test_throws "holds no price" po.partial_fit!(po.update_online_estimator(Online(pipe)),
                                                      rd)
        # Each entry refuses before any fold runs. An executor that runs no fold shows it:
        # a fold that started would fail on the executor, not on the check.
        nofold = NoFoldEx()
        ccv = CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 2)
        mrs = MultipleRandomised(cv; subset_size = 3, n_subsets = 2)
        for scheme in (cv, ccv, mrs)
            @test_throws "holds no price" cross_val_predict(pipe, rd, scheme; ex = nofold)
        end
        grid(p, scheme) = GridSearchCrossValidation(p; cv = scheme, ex = nofold)
        @test_throws "holds no price" search_cross_validation(pipe,
                                                              grid(["allocation.cash" =>
                                                                        [1e4, 2e4]], cv),
                                                              rd)
        @test_throws "holds no price" search_cross_validation(pipe,
                                                              grid(["allocation.cash" =>
                                                                        [1e4, 2e4]], ccv),
                                                              rd)
        @test_throws "no fold has realised weights" search_cross_validation(pipe,
                                                                            grid(["allocation.in_folds" =>
                                                                                      [true,
                                                                                       false]],
                                                                                 cv), pr)
        # A pipeline with no allocation step takes returns, as before.
        @test fit(Pipeline(; steps = (InverseVolatility(),)), rd).w isa AbstractVector
    end

    @testset "an unpriced asset and a filled price" begin
        P2 = copy(P)
        P2[end, 2] = NaN
        pw = PreviousWeights(; w = fill(0.25, N))
        pr2 = PricesResult(; X = TimeArray(ts, P2, nx))
        r0 = fit(mk(pw), pr2)
        r1 = fit(mk(pw; wr = ProportionalRedistribution()), pr2)
        @test r0.ctx.allocation.shares[2] == 0
        @test r1.ctx.allocation.shares[2] == 0
        @test r0.ctx.allocation.shares == by_hand(r0, GreedyAllocation(), P2[end, :]).shares
        @test r1.ctx.allocation.shares ==
              by_hand(r1, GreedyAllocation(), P2[end, :]; wr = ProportionalRedistribution()).shares
        # The rule spends the weight that `nothing` leaves in cash.
        @test r1.ctx.allocation.cash < r0.ctx.allocation.cash
        # A gap fill before the returns prices the asset on the last row.
        pr2s = PricesResult(; X = TimeArray(ts, P2, nx), span = trues(T, N))
        r2 = fit(Pipeline(;
                          steps = (PriceGapFill(), PricesToReturns(), pw,
                                   WeightsToShares(; cash = 1e4))), pr2s)
        @test r2.ctx.allocation.shares[2] > 0
        @test r2.ctx.allocation.shares ==
              by_hand(r2, GreedyAllocation(), [P2[end, 1]; P2[end - 1, 2]; P2[end, 3:4]]).shares
    end

    @testset "a long-short book keeps the budget of each side" begin
        w = [0.7, 0.5, -0.12, -0.08]
        for alg in (GreedyAllocation(), DiscreteAllocation(; slv = mip))
            res = fit(mk(PreviousWeights(; w = w); allocator = alg), pr)
            a = res.ctx.allocation
            @test isa(a.retcode, OptimisationSuccess)
            @test a.shares == by_hand(res, alg, P[end, :]).shares
            # A short holds a negative count, and each side keeps the sign of its weights.
            @test sign.(a.shares) == sign.(w)
            # The realised weights of each side sum to the budget of that side.
            @test sum(x -> max(x, 0), a.w) ≈ 1.2
            @test sum(x -> min(x, 0), a.w) ≈ -0.2
            # A prediction scores the realised weights, the default Weights Source.
            @test po.weights_source_result(res).w == a.w
        end
    end

    @testset "a universe cut views the step" begin
        lu = LotUnit(; val = [1.0, 2.0, 5.0, 10.0])
        sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = CountOf(3)))
        step = WeightsToShares(; cash = 1e4, allocator = GreedyAllocation(; unit = lu),
                               wr = AssetRedistribution(; idx = [2, 4]), imsk = trues(N))
        res = fit(Pipeline(; steps = (PricesToReturns(), sel, InverseVolatility(), step)),
                  pr)
        kept = indexin(res.ctx.returns.nx, nx)
        @test length(kept) == 3
        vstep = po.pipeline_step_view(step, kept, nothing)
        @test vstep.allocator.unit.val == lu.val[kept]
        @test vstep.imsk == trues(3) && vstep.imsk isa BitVector
        @test vstep.wr.idx == findall(in([2, 4]), kept)
        hand = optimise(vstep.allocator,
                        FiniteAllocationInput(res.ctx.opt; prices = P[end, kept],
                                              cash = 1e4, wr = vstep.wr, imsk = vstep.imsk))
        @test res.ctx.allocation.shares == hand.shares
        @test all(iszero, rem.(res.ctx.allocation.shares, lu.val[kept]))
        # A rule that keeps no position is `nothing`, and a side rule views each side.
        @test isnothing(po.port_opt_view(AssetRedistribution(; idx = 2), [1, 3]))
        @test po.port_opt_view(AssetRedistribution(; idx = 2), :).idx == 2
        @test po.port_opt_view(AssetRedistribution(; idx = [2, 3]),
                               BitVector([false, true, true])).idx == [1, 2]
        sr = po.port_opt_view(SideRedistribution(; l = AssetRedistribution(; idx = 3),
                                                 s = AssetRedistribution(; idx = 1)),
                              [2, 3])
        @test sr.l.idx == [2] && isnothing(sr.s)
        # A plain function and a schedule view their entries.
        f = (w, m) -> w
        @test po.allocation_input_view(f, [1]) === f
        td = po.allocation_input_view(TimeDependent([trues(4), falses(4)];
                                                    default = trues(4)), [1, 2])
        @test td.val == [trues(2), falses(2)] && td.default == trues(2)
        @test all(x -> x isa BitVector, td.val)
        # A constant function reads no context, so its value goes to the view too.
        fee = Fees(; l = [0.1, 0.2, 0.3, 0.4])
        td = po.allocation_input_view(TimeDependent(Returns(fee); default = fee), [1, 3])
        @test td.val(nothing).l == td.default.l == [0.1, 0.3]
    end

    @testset "the folds" begin
        c1 = cross_val_predict(mk(), pr, cv)
        @test all(p -> p.res isa po.RealisedWeightsResult, c1.pred)
        # Each fold allocates at the last price of its training window.
        tr = split(cv, pr).train_idx
        for (k, p) in enumerate(c1.pred)
            fr = fit(mk(), po.port_opt_view(pr, tr[k], :))
            @test p.res.w == fr.ctx.allocation.w
            @test fr.ctx.allocation.shares ==
                  by_hand(fr, GreedyAllocation(), P[tr[k][end], :]).shares
            @test p.res.fees === fr.ctx.opt.fees
        end
        c2 = cross_val_predict(mk(; mws = TargetWeights()), pr, cv)
        c3 = cross_val_predict(mk(; mws = TargetWeights(), in_folds = false), pr, cv)
        @test all(p -> p.res isa NaiveOptimisationResult, c2.pred)
        @test [p.res.w for p in c2.pred] == [p.res.w for p in c3.pred]
        @test [p.res.w for p in c1.pred] != [p.res.w for p in c2.pred]
        @test_throws "no fold has realised weights" cross_val_predict(mk(;
                                                                         in_folds = false),
                                                                      pr, cv)
        # A dropped step leaves no allocation in the fold, and a kept one stays.
        @test isnothing(po.pipeline_fold_fit(mk(; mws = TargetWeights(), in_folds = false),
                                             pr, tr[1]).ctx.allocation)
        @test !isnothing(po.pipeline_fold_fit(mk(; mws = TargetWeights()), pr, tr[1]).ctx.allocation)
        vp = Pipeline(;
                      steps = Any[PricesToReturns(), InverseVolatility(),
                                  WeightsToShares(; mws = TargetWeights(),
                                                  in_folds = false)])
        @test po.pipeline_of_fold(vp).names == ["returns", "opt"]
        @test po.pipeline_of_fold(Online(vp)) isa Online
        # A plain fit allocates whatever `in_folds` states.
        @test !isnothing(fit(mk(; in_folds = false), pr).ctx.allocation)
        # The threaded weights follow the scored weights.
        @test po.previous_weights(nothing, c1.pred[1]) == c1.pred[1].res.w
        @test po.result_investable_mask(c1.pred[1].res) ==
              po.result_investable_mask(c1.pred[1].res.opt)
    end

    @testset "predict scores the source" begin
        res = fit(mk(), pr)
        @test predict(res, pr).res.w == res.ctx.allocation.w
        @test predict(res, pr).res.retcode == res.ctx.allocation.retcode
        @test po.weights_source_result(TargetWeights(), res) === res.ctx.opt
        rt = fit(mk(; mws = TargetWeights()), pr)
        @test predict(rt, pr).res.w == rt.ctx.opt.w
        r0 = fit(Pipeline(; steps = (PricesToReturns(), InverseVolatility())), pr)
        @test_throws "ran none" po.weights_source_result(RealisedWeights(), r0)
        # The realised series is the series of the realised weights.
        X = values(po.prices_to_returns(pr.X).X)
        @test predict(res, pr).rd.X ≈ X * res.ctx.allocation.w
        @test predict(res, rd).res.w == res.ctx.allocation.w
        # The realised weights keep the Investable Mask of the optimisation result.
        P3 = copy(P)
        P3[1:5, 4] .= NaN
        r3 = fit(mk(), PricesResult(; X = TimeArray(ts, P3, nx)))
        m3 = po.result_investable_mask(po.weights_source_result(r3))
        @test m3 == po.result_investable_mask(r3.ctx.opt) == BitVector([1, 1, 1, 0])
        # A lens write and a rebuild of the realised result read `retcode` and `w` from the
        # allocation again, and a write of one of them is refused.
        rw = po.weights_source_result(RealisedWeights(), res)
        rb = po.rebuild_struct(rw, (; alc = r3.ctx.allocation))
        @test rb.w == r3.ctx.allocation.w && rb.retcode == r3.ctx.allocation.retcode
        @test po.RealisedWeightsResult(; opt = rw.opt, alc = rw.alc).w == rw.w
        @test_throws ArgumentError po.rebuild_struct(rw, (; w = rw.w))
    end

    @testset "the search reaches the step" begin
        gp = Pipeline(;
                      steps = (PricesToReturns(), InverseVolatility(),
                               "alloc" => WeightsToShares(; cash = 1e4)))
        p = ["alloc.allocator.unit" => [LotUnit(; val = 1.0), LotUnit(; val = 10.0)],
             "alloc.cash" => [1e4, 1e5],
             "alloc.mws" => [TargetWeights(), RealisedWeights()]]
        g = search_cross_validation(gp,
                                    GridSearchCrossValidation(p; cv = cv,
                                                              r = ConditionalValueatRisk()),
                                    pr)
        @test size(g.test_scores, 2) == 8
        @test g.opt.steps[3] isa WeightsToShares
        @test_throws "no fold has realised weights" search_cross_validation(gp,
                                                                            GridSearchCrossValidation(["alloc.in_folds" =>
                                                                                                           [true,
                                                                                                            false]];
                                                                                                      cv = cv),
                                                                            pr)
    end

    @testset "the online step" begin
        rows(d, i) = po.port_opt_view(d, i, :)
        function stepped(pipe, blocks)
            pipe = po.update_online_estimator(pipe)
            for b in blocks
                pipe = po.partial_fit!(pipe, rows(pr, b))
            end
            return pipe
        end
        op = Pipeline(;
                      steps = (PricesToReturns(), EmpiricalPrior(), InverseVolatility(),
                               WeightsToShares(; cash = 1e4)))
        batch = fit(op, pr)
        @test fit(stepped(op, [1:40, 41:60, 61:80])).ctx.allocation.shares ==
              batch.ctx.allocation.shares
        @test fit(stepped(Online(op), [1:40, 41:80])).ctx.allocation.shares ==
              batch.ctx.allocation.shares
        # The row owner is never the allocator.
        @test po.pipeline_row_owner(Pipeline(;
                                             steps = (PricesToReturns(),
                                                      InverseVolatility(),
                                                      GreedyAllocation()))) == 2
        @test isnothing(po.held_prices(Pipeline(;
                                                steps = (PricesToReturns(),
                                                         InverseVolatility())), 2))
        # An allocation pipeline whose returns step holds no state holds no price row.
        @test isnothing(po.held_prices(Pipeline(;
                                                steps = (PricesToReturns(),
                                                         InverseVolatility(),
                                                         WeightsToShares())), 3))
        on = cross_val_predict(op, pr, OnlineIndexWalkForward(40, 10))
        bt = cross_val_predict(op, pr, IndexWalkForward(40, 10; expand_train = true))
        @test [p.res.w for p in on.pred] ≈ [p.res.w for p in bt.pred]
        # An entry reads the pipeline that a `Resume` carries, and the state of an
        # `Online(pipe)` holds the price rows through the last training end.
        @test po.allocation_pipeline(Resume(on)) === on.opt
        won = cross_val_predict(Online(op), pr, OnlineIndexWalkForward(40, 10))
        @test po.allocation_pipeline(Resume(won)) === won.opt
        @test po.held_timestamps(won.opt) == ts[1:70]
        # A bare allocator has no online step, and each refusal names the allocation step.
        @test_throws "end a `Pipeline` with a `WeightsToShares` step" partial_fit!(GreedyAllocation(),
                                                                                   rd)
        @test_throws "FiniteAllocationInput(res; prices)" optimise(GreedyAllocation())
        # The method that takes data refuses no data, and names the input of an allocator,
        # not the solve with no returns data of a continuous optimiser (#2823).
        for x in (nothing, ReturnsResult())
            @test_throws IsNothingError optimise(GreedyAllocation(), x)
            @test_throws "FiniteAllocationInput(res; prices)" optimise(GreedyAllocation(),
                                                                       x)
        end
    end

    @testset "a schedule on each field" begin
        cs = [1e4 * k for k in 1:nf]
        c = cross_val_predict(Pipeline(;
                                       steps = (PricesToReturns(), InverseVolatility(),
                                                WeightsToShares(; cash = TimeDependent(cs)))),
                              pr, cv)
        @test [sum(p.res.alc.cost) for p in c.pred] ≈ cs rtol = 0.02
        # A plain fit resets each schedule to its default.
        @test sum(fit(mk(; cash = TimeDependent(cs)), pr).ctx.allocation.cost) > 9e5
        @test_throws DomainError WeightsToShares(; cash = TimeDependent([1e4, -1.0]))
        vals = (; allocator = [GreedyAllocation(), DiscreteAllocation(; slv = mip)],
                prev_cash = [1e4, 2e4], horizon = [1, 2],
                fees = [nothing, Fees(; l = 1e-3)],
                imsk = [trues(N), BitVector([true, true, false, true])],
                ca = [ProceedsCollateral(), CashCollateral()],
                wr = [nothing, ProportionalRedistribution()],
                mws = [TargetWeights(), RealisedWeights()], in_folds = [true, true])
        for (k, v) in pairs(vals)
            s = WeightsToShares(; NamedTuple{(k,)}((TimeDependent(v),))...)
            @test po.is_time_dependent(s)
            @test !po.is_time_dependent(po.reset_time_dependent_step(s))
        end
        tf = Pipeline(;
                      steps = (PricesToReturns(), InverseVolatility(),
                               WeightsToShares(; mws = TargetWeights(),
                                               in_folds = TimeDependent(repeat([true,
                                                                                false],
                                                                               nf ÷ 2)))))
        @test cross_val_predict(tf, pr, cv) isa MultiPeriodPredictionResult
        @test_throws "no fold has realised weights" cross_val_predict(Pipeline(;
                                                                               steps = (PricesToReturns(),
                                                                                        InverseVolatility(),
                                                                                        WeightsToShares(;
                                                                                                        in_folds = TimeDependent(fill(false,
                                                                                                                                      nf))))),
                                                                      pr, cv)
        @test_throws DimensionMismatch cross_val_predict(mk(;
                                                            cash = TimeDependent(cs[1:(end - 1)])),
                                                         pr, cv)
    end

    @testset "an empty window and a failed optimiser" begin
        pipe = Pipeline(;
                        steps = (ObservationWindow(; start = Date(2030, 1, 1)),
                                 PricesToReturns(), InverseVolatility(), WeightsToShares()))
        res = fit(pipe, pr)
        @test isnothing(res.ctx.allocation)
        @test isnothing(res.mws)
        @test res.results[3].retcode isa OptimisationFailure
        @test isnothing(res.results[4])
        @test predict(res, pr).res === res.ctx.opt
        # A failed optimisation has no weights to allocate, so the step allocates nothing.
        fail = po.empty_window_answer(InverseVolatility(), fill(NaN, N))
        ctx = po.PipelineContext(; prices = pr, returns = rd, opt = fail)
        @test po.run_step(WeightsToShares(), ctx) === (nothing, ctx)
        @test_throws po.IsNothingError po.run_step(WeightsToShares(),
                                                   po.PipelineContext(; returns = rd,
                                                                      opt = fail))
    end

    @testset "a frontier is refused where the weights are read" begin
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false))
        ret = ArithmeticReturn(;
                               settings = po.JuMPReturnsSettings(; lb = Frontier(; N = 3)))
        mr = MeanRisk(; opt = JuMPOptimiser(; slv = slv, ret = ret))
        err = try
            fit(mk(mr), pr)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("frontier of 3 portfolios", err.msg)
        @test occursin("w = res.w[i]", err.msg)
        # One point of the frontier, stated by hand, allocates.
        fr = optimise(mr, rd)
        @test_throws ArgumentError FiniteAllocationInput(fr; prices = P[end, :])
        fai = FiniteAllocationInput(fr; prices = P[end, :], cash = 1e4, w = fr.w[2])
        @test fai.w == fr.w[2]
    end
end
