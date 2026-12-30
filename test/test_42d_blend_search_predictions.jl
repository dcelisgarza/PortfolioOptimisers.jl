@testset "Blend of the kept candidates of a search, and of predictions" begin
    using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Dates, TimeSeries

    #=
    The tests of `src/17_Optimisation/13_Blend/02_BlendCandidates.jl` and
    `src/17_Optimisation/13_Blend/03_BlendPredictions.jl`. Each testset asserts a claim of a
    docstring with numbers:

    - Each rule of `AbstractCandidateWeightAlgorithm` gives the weights of its formula, and
      refuses what its docstring names.
    - `Blend(res; v, ranks, scale, pred, kwargs...)` equals the keyword constructor with the
      members and the weights of the search, under one ranking, under `EachValue` with `K`
      measures, and under a `K × L` matrix. Each refusal of the method.
    - `predict` of a `Blend` of predictions equals `cross_val_predict` of a `Blend` whose
      members are the held fold Results, with and without a drift and a turnover fee, for a
      walk-forward and a combinatorial population. A `MultipleRandomised` population blends
      by name. Each refusal of the mixed kinds, of the folds and of the bounds.
    - A nested `Blend` of two searches equals the flat `Blend` with the product weights,
      and a search over a `Pipeline` that starts with an `ObservationWindow` gives members.
    =#

    PO = PortfolioOptimisers
    seq = PO.FLoops.SequentialEx()
    rng = StableRNG(2535)
    T, N = 400, 8
    X = 0.0005 .+ 0.01 .* randn(rng, T, N) .+ 0.005 .* randn(rng, T)
    nx = ["A$i" for i in 1:N]
    ts = collect(Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(T - 1)))
    rd = ReturnsResult(; nx = nx, X = X, ts = ts)
    cv = IndexWalkForward(200, 50)
    base = Blend(; members = [InverseVolatility(), EqualWeighted()], ex = seq)
    grid = ["scale" => [[1, 0], [0, 1], [1, 1], [1, 3]]]
    r1 = search_cross_validation(base,
                                 GridSearchCrossValidation(grid; cv = cv,
                                                           r = ConditionalValueatRisk(),
                                                           n_best = 3,
                                                           rank_prediction = true), rd)

    @testset "the weight of a candidate" begin
        cw = PO.candidate_weights
        r = [1, 2, 4]
        s = [-0.010, -0.012, -0.015]
        @test isnothing(cw(nothing, s, r, 5))
        @test cw([3.0, 2.0, 1.0], s, r, 5) == [3.0, 2.0, 1.0]
        @test_throws DimensionMismatch cw([1.0, 2.0], s, r, 5)
        @test cw(InverseRankWeight(), nothing, r, 5) == [1, 1 / 2, 1 / 4]
        @test cw(LinearRankWeight(), nothing, r, 5) == [5, 4, 2]
        e = cw(ExponentialScoreWeight(; eta = 100), s, r, 5)
        @test e ≈ exp.(100 .* (s .+ 0.010))
        @test e[1] == 1
        @test cw(ProportionalScoreWeight(), [0.3, 0.2, 0.1], r, 5) == [0.3, 0.2, 0.1]
        @test_throws DomainError cw(ProportionalScoreWeight(), s, r, 5)
        @test_throws DomainError cw(ProportionalScoreWeight(), [0.3, 0.0, 0.1], r, 5)
        # A ratio at a risk of exactly zero is `Inf`, and it gives no proportion (#3173).
        @test_throws DomainError cw(ProportionalScoreWeight(), [Inf, 0.2, 0.1], r, 5)
        @test_throws DomainError cw(ExponentialScoreWeight(; eta = 1), [Inf, 0.2, 0.1], r,
                                    5)
        @test_throws DomainError cw(ExponentialScoreWeight(; eta = 1), [0.1, NaN, 0.0], r,
                                    5)
        @test_throws IsNothingError cw(ExponentialScoreWeight(; eta = 1), nothing, r, 5)
        @test_throws IsNothingError cw(ProportionalScoreWeight(), nothing, r, 5)
        @test_throws DomainError ExponentialScoreWeight(; eta = 0)
        @test_throws DomainError ExponentialScoreWeight(; eta = -1)
        @test_throws DomainError ExponentialScoreWeight(; eta = Inf)
    end

    @testset "Blend(res) equals the keyword constructor" begin
        n = length(r1.ranked)
        for (ranks, rr) in ((nothing, 1:n), (1:2, 1:2), ([1, 3], [1, 3]), ([3, 1], [3, 1])),
            scale in
            (nothing, collect(1.0:length(rr)), InverseRankWeight(), LinearRankWeight(),
             ExponentialScoreWeight(; eta = 1e3))

            bl = Blend(r1; ranks = ranks, scale = scale, ex = seq)
            hand = Blend(; members = r1.ranked[rr],
                         scale = PO.candidate_weights(scale, r1.rank_scores[rr], rr, n),
                         ex = seq)
            @test bl.members == hand.members
            @test bl.scale == hand.scale
            @test optimise(bl, rd).w ≈ optimise(hand, rd).w
            bp = Blend(r1; ranks = ranks, scale = scale, pred = true)
            @test all(bp.members .=== r1.rank_predictions[rr])
        end
        # Member k is rank ranks[k], and a stated keyword passes through.
        bl = Blend(r1; ranks = [3, 1], scale = InverseRankWeight(), wb = WeightBounds(),
                   ex = seq)
        @test bl.members[1] == r1.ranked[3]
        @test bl.scale == [1 / 3, 1]
        @test bl.wb isa WeightBounds
        @test optimise(Blend(r1; ranks = [1, 3], scale = LinearRankWeight(), ex = seq),
                       rd).w ≈
              (3 * optimise(r1.ranked[1], rd).w + optimise(r1.ranked[3], rd).w) / 4
        # One ranking for each of K measures.
        r2 = search_cross_validation(base,
                                     GridSearchCrossValidation(grid; cv = cv,
                                                               r = [ConditionalValueatRisk(),
                                                                    MaximumDrawdown()],
                                                               r_sca = EachValue(),
                                                               n_best = 3), rd)
        @test size(r2.ranked) == (2,)
        # One measure under `EachValue` gives one ranking, which needs no `v`.
        r5 = search_cross_validation(base,
                                     GridSearchCrossValidation(grid; cv = cv,
                                                               r = [ConditionalValueatRisk()],
                                                               r_sca = EachValue(),
                                                               n_best = 2), rd)
        @test size(r5.ranked) == (1,)
        @test Blend(r5).members == r5.ranked[1]
        # Under `EachValue`, `pred = true` takes the predictions of ranking `v`.
        r6 = search_cross_validation(base,
                                     GridSearchCrossValidation(grid; cv = cv,
                                                               r = [ConditionalValueatRisk(),
                                                                    MaximumDrawdown()],
                                                               r_sca = EachValue(),
                                                               n_best = 2,
                                                               rank_prediction = true), rd)
        for v in 1:2
            bp = Blend(r6; v = v, pred = true, scale = InverseRankWeight())
            @test all(bp.members .=== r6.rank_predictions[v])
            @test bp.scale == [1, 1 / 2]
        end
        for v in 1:2
            bl = Blend(r2; v = v, ranks = 1:2, scale = ExponentialScoreWeight(; eta = 1e3))
            @test bl.members == r2.ranked[v][1:2]
            @test bl.scale == PO.candidate_weights(ExponentialScoreWeight(; eta = 1e3),
                                                   r2.rank_scores[v][1:2], 1:2, length(r2.ranked[v]))
        end
        # A K × L matrix of rankings, with an index scorer in column 2.
        fsc = x -> vec(minimum(x; dims = 1))
        r3 = search_cross_validation(base,
                                     GridSearchCrossValidation(grid; cv = cv,
                                                               r = [ConditionalValueatRisk(),
                                                                    MaximumDrawdown()],
                                                               r_sca = EachValue(),
                                                               scorer = [HighestMeanScore(),
                                                                         fsc],
                                                               s_sca = EachValue(),
                                                               n_best = 3), rd)
        @test size(r3.ranked) == (2, 2)
        v = CartesianIndex(2, 2)
        bl = Blend(r3; v = v, ranks = [2, 3], scale = LinearRankWeight())
        @test bl.members == r3.ranked[v][[2, 3]]
        @test bl.scale == [2, 1]
        @test Blend(r3; v = 3).members == r3.ranked[3]
        # The refusals.
        @test_throws ArgumentError Blend(r2)
        @test_throws ArgumentError Blend(r3)
        @test_throws ArgumentError Blend(r1; v = 1)
        @test_throws BoundsError Blend(r2; v = 3)
        @test_throws BoundsError Blend(r1; ranks = [1, 4])
        @test_throws BoundsError Blend(r1; ranks = [0])
        @test_throws DimensionMismatch Blend(r1; ranks = 1:2, scale = [1.0, 2.0, 3.0])
        @test_throws ArgumentError Blend(r1; members = [EqualWeighted()])
        err = try
            Blend(r2; v = 1, pred = true)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("rebuild_struct(search, (; rank_prediction = true))", err.msg)
        r4 = search_cross_validation(base,
                                     GridSearchCrossValidation(grid; cv = cv,
                                                               r = ConditionalValueatRisk(),
                                                               scorer = x -> argmax(vec(sum(x;
                                                                                            dims = 1))),
                                                               n_best = 1), rd)
        @test isnothing(r4.rank_scores)
        @test Blend(r4; scale = InverseRankWeight()).scale == [1.0]
        @test_throws IsNothingError Blend(r4; scale = ExponentialScoreWeight(; eta = 1))
        @test_throws IsNothingError Blend(r4; scale = ProportionalScoreWeight())
        @test_throws DomainError Blend(r1; scale = ProportionalScoreWeight())
        # A ranking with no candidate.
        emp = SearchCrossValidationResult(; opt = [r2.opt[1], nothing],
                                          test_scores = r2.test_scores,
                                          train_scores = nothing, lens_grid = r2.lens_grid,
                                          val_grid = r2.val_grid,
                                          idx = [r2.idx[1], nothing],
                                          ranked = [r2.ranked[1], empty(r2.ranked[1])],
                                          rank_idx = [r2.rank_idx[1], Int[]],
                                          rank_scores = [r2.rank_scores[1], Float64[]])
        @test_throws IsEmptyError Blend(emp; v = 2)
        @test Blend(emp; v = 1).members == r2.ranked[1]
    end

    preds = r1.rank_predictions
    F = length(preds[1].pred)
    fees = Fees(; tn = Turnover(; w = fill(1 / N, N), val = 0.002))
    held(ps) = TimeDependent([[p.pred[f].res for p in ps] for f in 1:F];
                             default = [p.pred[1].res for p in ps])

    @testset "a Blend of predictions equals cross_val_predict of the held folds" begin
        a = [1.0, 2.0, 3.0]
        pb = predict(Blend(; members = preds, scale = a), rd)
        @test pb isa MultiPeriodPredictionResult
        @test length(pb.pred) == F
        ph = cross_val_predict(Blend(; members = held(preds), scale = a, ex = seq), rd, cv)
        @test pb.mrd.X ≈ ph.mrd.X
        for f in 1:F
            @test pb.pred[f].res.w ≈ ph.pred[f].res.w
            @test pb.pred[f].idx == ph.pred[f].idx
            @test pb.pred[f].res.res[2] === preds[2].pred[f]
            @test pb.pred[f].res.w ≈
                  sum(a[k] * preds[k].pred[f].res.w for k in 1:3) / sum(a)
        end
        # With a Weight Drift and a turnover fee, the folds thread their weights.
        wd = SelfFinancingDrift()
        pd = predict(Blend(r1; pred = true, scale = ExponentialScoreWeight(; eta = 1e3),
                           fees = fees), rd; wd = wd)
        hd = cross_val_predict(Blend(; members = held(preds),
                                     scale = PO.candidate_weights(ExponentialScoreWeight(;
                                                                                         eta = 1e3),
                                                                  r1.rank_scores, 1:3, 3),
                                     fees = fees, ex = seq), rd,
                               IndexWalkForward(200, 50; wd = wd))
        @test pd.mrd.X == hd.mrd.X
        @test all(pd.pred[f].res.w == hd.pred[f].res.w for f in 1:F)
        @test !isnothing(pd.pred[1].hw)
        # The fee moves the series, so the threaded weights reach it.
        @test pd.mrd.X !=
              predict(Blend(; members = preds, scale = pd.pred[1].res.scale), rd; wd = wd).mrd.X
        # One fold gives one blended fold, and a fold is also a member of `optimise`.
        f2 = [p.pred[2] for p in preds]
        p1 = predict(Blend(; members = f2), rd)
        @test p1 isa PredictionResult
        @test p1.res.w ≈ sum(p.res.w for p in f2) / 3
        @test optimise(Blend(; members = f2), rd).w ≈ p1.res.w
        # A fold of a prediction is held in each fold of a cross-validation, and a view of
        # the Blend keeps it, because its weights carry the names of its assets.
        ck = cross_val_predict(Blend(; members = f2, ex = seq), rd, KFold(; n_folds = 2))
        @test all(p.res.w ≈ p1.res.w for p in ck.pred)
        @test PO.port_opt_view(Blend(; members = f2), 1:4, X).members[2] === f2[2]
        # A finite allocation Result is read by position, so a view refuses it as it
        # refuses an optimisation Result.
        P = 100 .* cumprod(1 .+ X; dims = 1)
        ga = optimise(GreedyAllocation(),
                      FiniteAllocationInput(; w = f2[1].res.w, prices = P[end, :],
                                            cash = 1e5))
        @test_throws "cannot be viewed" cross_val_predict(Blend(;
                                                                members = [ga,
                                                                           InverseVolatility()],
                                                                ex = seq), rd,
                                                          KFold(; n_folds = 2); cols = 1:4)
        # A zero Combination Weight leaves a member out.
        pz = predict(Blend(; members = [preds[1], Blend(; members = preds[2:3])],
                           scale = [1, 0]), rd)
        @test pz.mrd.X ≈ preds[1].mrd.X
    end

    @testset "a population blends each fold of each path" begin
        ccv = CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 2)
        q = [cross_val_predict(o, rd, ccv) for o in (EqualWeighted(), InverseVolatility())]
        qb = predict(Blend(; members = q, scale = [1, 3]), rd)
        @test qb isa PopulationPredictionResult
        @test length(qb.pred) == length(q[1].pred)
        for j in eachindex(q[1].pred), f in eachindex(q[1].pred[j].pred)
            pf = [p.pred[j].pred[f] for p in q]
            ref = predict(optimise(Blend(; members = [p.res for p in pf], scale = [1, 3]),
                                   rd), rd, pf[1].idx)
            @test qb.pred[j].pred[f].rd.X ≈ ref.rd.X
        end
        # Under a turnover fee, each path is a timeline of its own: its first fold reads no
        # previous weights, and each later fold reads the weights of the fold before it.
        qf = predict(Blend(; members = q, scale = [1, 3], fees = fees), rd)
        for j in eachindex(q[1].pred)
            pj = [p.pred[j] for p in q]
            first_fold = predict(Blend(; members = [p.pred[1] for p in pj], scale = [1, 3],
                                       fees = fees), rd)
            @test qf.pred[j].pred[1].rd.X ≈ first_fold.rd.X
            second_fold = predict(Blend(; members = [p.pred[2] for p in pj], scale = [1, 3],
                                        fees = fees), rd)
            @test !(qf.pred[j].pred[2].rd.X ≈ second_fold.rd.X)
            @test qf.pred[j].pred[2].res.w ≈ second_fold.res.w
        end
        # The paths of MultipleRandomised hold other assets, and the Blend reads their names.
        mr = MultipleRandomised(; cv = IndexWalkForward(200, 100), n_subsets = 3,
                                subset_size = 5, seed = 7)
        m = [cross_val_predict(o, rd, mr) for o in (EqualWeighted(), InverseVolatility())]
        mb = predict(Blend(; members = m), rd)
        for j in 1:3
            fj = mb.pred[j].pred[1]
            @test count(!iszero, fj.res.w) == 5
            @test fj.rd.X ≈ (m[1].pred[j].pred[1].rd.X + m[2].pred[j].pred[1].rd.X) / 2
        end
    end

    @testset "the refusals of prediction members" begin
        # A mix of kinds.
        @test_throws ArgumentError Blend(; members = [preds[1], EqualWeighted()])
        @test_throws ArgumentError Blend(; members = [EqualWeighted(), preds[1]])
        @test_throws ArgumentError Blend(;
                                         members = [Blend(; members = preds),
                                                    EqualWeighted()])
        # Other shapes and other folds.
        ccv = CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 2)
        @test_throws ArgumentError Blend(;
                                         members = [preds[1],
                                                    cross_val_predict(EqualWeighted(), rd,
                                                                      ccv)])
        @test_throws ArgumentError Blend(; members = [preds[1], preds[2].pred[1]])
        p5 = cross_val_predict(EqualWeighted(), rd, IndexWalkForward(200, 40))
        @test_throws DimensionMismatch Blend(; members = [preds[1], p5])
        p6 = cross_val_predict(EqualWeighted(), rd, IndexWalkForward(150, 60))
        err = try
            Blend(; members = [preds[1], p6])
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("member 2", err.msg)
        @test occursin("fold 1", err.msg)
        # The same rows of another clock.
        rd2 = ReturnsResult(; nx = nx, X = X, ts = ts .+ Day(1000))
        p7 = cross_val_predict(EqualWeighted(), rd2, cv)
        @test p7.pred[1].idx == preds[1].pred[1].idx
        @test_throws ArgumentError Blend(; members = [preds[1], p7])
        @test_throws IsEmptyError Blend(; members = [PopulationPredictionResult()])
        # `optimise` reads one weight vector for each member.
        err = try
            optimise(Blend(; members = preds, ex = seq), rd)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("predict(blend, rd)", err.msg)
        # `predict` blends predictions alone, with no fallback and no bound on the returns.
        @test_throws ArgumentError predict(base, rd)
        @test_throws ArgumentError predict(Blend(; members = preds, fb = EqualWeighted()),
                                           rd)
        sw = ScoreWeightBounds(; score = PanelFieldScorer(; fields = "volume"))
        @test_throws ArgumentError predict(Blend(; members = preds, wb = sw), rd)
        # `predict` runs no fold loop, so it refuses a schedule in a field, in a nested
        # Blend and on the whole members field, and the refusal names the route that
        # resolves one.
        sc = TimeDependent([[1, 0, 0], [0, 1, 0], [1, 1, 1], [0, 0, 1]];
                           default = [1, 1, 1])
        @test_throws "cross_val_predict" predict(Blend(; members = preds, scale = sc), rd)
        sc2 = TimeDependent([[1, 0], [0, 1], [1, 1], [1, 1]])
        @test_throws "TimeDependent" predict(Blend(;
                                                   members = [preds[1],
                                                              Blend(; members = preds[2:3],
                                                                    scale = sc2)]), rd)
        @test_throws "TimeDependent" predict(Blend(;
                                                   members = TimeDependent([preds, preds];
                                                                           default = preds)),
                                             rd)
        @test_throws "not predictions" predict(base, rd)
        # The rows of a fold come from its timestamps, or from its rows.
        @test_throws ArgumentError predict(Blend(; members = preds),
                                           ReturnsResult(; nx = nx, X = X[1:300, :],
                                                         ts = ts[1:300]))
        rdn = ReturnsResult(; nx = nx, X = X)
        @test predict(Blend(; members = preds), rdn).mrd.X ≈
              predict(Blend(; members = preds), rd).mrd.X
        @test PO.prediction_fold_rows(nothing, ts, 3:4) == 3:4
        @test PO.prediction_fold_rows(ts[3:4], ts, nothing) == [3, 4]
        @test_throws ArgumentError PO.prediction_fold_rows(nothing, ts, nothing)
        @test_throws ArgumentError PO.prediction_fold_rows(ts[1:2], nothing, nothing)
        # The rows of a prediction fold are not the rows that a state folds.
        @test PO.prediction_fold_rows !== PO.fold_rows
    end

    @testset "a nested Blend of two searches, and a search over a windowed Pipeline" begin
        pipe(L) = Pipeline(;
                           steps = (ObservationWindow(; length = L),
                                    "bl" => Blend(;
                                                  members = [InverseVolatility(), EqualWeighted()], ex = seq)))
        gp = GridSearchCrossValidation(["bl.scale" => [[1, 0], [0, 1], [1, 1]]]; cv = cv,
                                       r = ConditionalValueatRisk(), n_best = 2,
                                       rank_prediction = true)
        rA = search_cross_validation(pipe(100), gp, rd)
        rB = search_cross_validation(pipe(150), gp, rd)
        @test rA.ranked[1] isa Pipeline
        nest = Blend(; members = [Blend(rA; ranks = 1:2), Blend(rB)], scale = [1, 2],
                     ex = seq)
        flat = Blend(; members = [rA.ranked[1:2]; rB.ranked[1:2]], scale = [1, 1, 2, 2],
                     ex = seq)
        wn = optimise(nest, rd).w
        @test wn ≈ optimise(flat, rd).w
        @test wn ≈
              (fit(rA.ranked[1], rd).w + fit(rA.ranked[2], rd).w) / 6 +
              (fit(rB.ranked[1], rd).w + fit(rB.ranked[2], rd).w) / 3
        # The backtest of the nested Blend from the predictions of the two searches.
        pn = predict(Blend(; members = [Blend(rA; pred = true), Blend(rB; pred = true)],
                           scale = [1, 2]), rd)
        pf = predict(Blend(; members = [rA.rank_predictions; rB.rank_predictions],
                           scale = [1, 1, 2, 2]), rd)
        @test pn.mrd.X ≈ pf.mrd.X
        @test all(pn.pred[f].res.w ≈ pf.pred[f].res.w for f in eachindex(pn.pred))
    end

    @testset "a Blend of predictions takes a threshold finaliser" begin
        wf = ThresholdWeightFinaliser(; lt = Threshold(fill(0.17, N)))
        a = [1.0, 2.0, 3.0]
        pw = predict(Blend(r1; pred = true, scale = a, wf = wf), rd)
        pn = predict(Blend(r1; pred = true, scale = a), rd)
        ph = cross_val_predict(Blend(; members = held(preds), scale = a, wf = wf, ex = seq),
                               rd, cv)
        @test all(PO.weights_meet_thresholds(wf, p.res.w) for p in pw.pred)
        @test !all(PO.weights_meet_thresholds(wf, p.res.w) for p in pn.pred)
        @test all(sum(p.res.w) ≈ 1 for p in pw.pred)
        @test pw.mrd.X ≈ ph.mrd.X
        @test all(pw.pred[f].res.w ≈ ph.pred[f].res.w for f in 1:F)
    end

    @testset "a Blend of predictions of pipelines that end in WeightsToShares" begin
        P = 100 .* cumprod(1 .+ X; dims = 1)
        pr = PricesResult(; X = TimeArray(ts, P, nx))
        mkp(o) = Pipeline(; steps = (PricesToReturns(), o, WeightsToShares(; cash = 1e4)))
        qa = cross_val_predict(mkp(InverseVolatility()), pr, cv)
        qb = cross_val_predict(mkp(EqualWeighted()), pr, cv)
        rdp = prices_to_returns(pr)
        pq = predict(Blend(; members = [qa, qb], scale = [1, 3]), rdp)
        @test pq isa MultiPeriodPredictionResult
        @test length(pq.pred) == length(qa.pred)
        # A fold holds the realised weights and the Result of the optimisation step.
        # `TargetWeights`, the default, reads the target weights, and `RealisedWeights`
        # reads the realised weights, as for the PipelineResult of the same Pipeline.
        @test all(pq.pred[f].res.w ≈ (qa.pred[f].res.opt.w + 3 * qb.pred[f].res.opt.w) / 4
                  for f in eachindex(pq.pred))
        @test !(qa.pred[1].res.opt.w ≈ qa.pred[1].res.w)
        pr2 = predict(Blend(; members = [qa, qb], scale = [1, 3], mws = RealisedWeights()),
                      rdp)
        @test all(pr2.pred[f].res.w ≈ (qa.pred[f].res.w + 3 * qb.pred[f].res.w) / 4
                  for f in eachindex(pr2.pred))
        f1 = qa.pred[1]
        @test optimise(Blend(; members = [f1]), rdp).w ≈ f1.res.opt.w
        @test optimise(Blend(; members = [f1], mws = RealisedWeights()), rdp).w ≈
              f1.res.alc.w
        # A search over such a Pipeline gives prediction members of the same kind.
        sp = mkp(Blend(; members = [InverseVolatility(), EqualWeighted()], ex = seq))
        rs = search_cross_validation(sp,
                                     GridSearchCrossValidation(["opt.scale" =>
                                                                    [[1, 0], [0, 1],
                                                                     [1, 1]]]; cv = cv,
                                                               r = ConditionalValueatRisk(),
                                                               n_best = 2,
                                                               rank_prediction = true), pr)
        pb = predict(Blend(rs; pred = true), rdp)
        @test all(sum(p.res.w) ≈ 1 for p in pb.pred)
        # A Pipeline that starts from prices is no member of a call on returns, and the
        # refusal names the remedy.
        @test_throws "PricesToReturns(), blend" optimise(Blend(;
                                                               members = [qa.pred[1].res,
                                                                          mkp(EqualWeighted())]),
                                                         rdp)
    end
end
