#=
The Pipeline takes the online step, issue #1022, against the decision of #872 (ADR 0142).

A Pipeline is a host: `partial_fit!(pipe, data)` walks the steps in order and folds each
block into the row owner — the prior step, else the optimiser step — and `fit(pipe)` with no
data reads the fitted `PipelineResult` out. The steps before the owner fall into three
classes. A row-local step (`PricesToReturns`, `PriceGapFill` with a carried price,
`MissingDataFilter` at `row_t = 1`) folds and emits the transformed rows; a universe-only
step (a selector, the column filter) folds nothing and is refitted at the read-out over the
owner's rows, its universe applied as a view of the owner's state; a window-valued step is
refused at warm-up by name, and `Online(pipe)` is the declared refit that admits it.

Seven identities are the contract, ADR 0142's list: the hand-stepped fit against the batch
fit step for step; each row-local form alone against its batch fit, exactly; a re-selection
between two steps; the map's closing test through the Pipeline, over a gapped panel with a
listing and a delisting, through a JuMP optimiser, a hierarchical one and a schedule after a
prior step; the capped refit against the rolling batch walk-forward; every refusal by
message; and the search door.

The fixture is synthetic: the identities are structural, and a solver run over six assets is
what keeps the JuMP families cheap.
=#
@testset "Pipeline partial fit: a Pipeline is a host of the online step" begin
    using Test, PortfolioOptimisers, Clarabel, StableRNGs, Statistics, Dates, TimeSeries,
          FLoops
    po = PortfolioOptimisers
    rng = StableRNG(20260912)
    T, N = 160, 6
    P = 100 .* exp.(cumsum(randn(rng, T, N) ./ 100 .+ 0.0003; dims = 1))
    # A listing at row 31, a delisting after row 130, and three gaps inside the span.
    P[1:30, 3] .= NaN
    P[131:end, 5] .= NaN
    P[70, 1] = NaN
    P[95:97, 4] .= NaN
    P[62, 2] = NaN
    ts = Date(2024, 1, 1) .+ Day.(0:(T - 1))
    nx = ["A$i" for i in 1:N]
    pr = price_ingestion(PriceIngestion(), TimeArray(ts, P, nx))
    # The returns twin: the filled panel converted, so its estimation mask is its active
    # mask and a prior folds it exactly as the optimiser's step does.
    rd = apply_preprocessing(PricesToReturns(),
                             apply_preprocessing(fit_preprocessing(PriceGapFill(), pr), pr))
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = false, allow_almost = false),
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-10,
                                 "tol_gap_rel" => 1e-10, "tol_feas" => 1e-10))
    mr = MeanRisk(; opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv))
    hrp = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = EmpiricalPrior()))
    w, t, p = 60, 20, 3
    batch_cv = IndexWalkForward(w, t; purged_size = p, expand_train = true)
    online_cv = OnlineIndexWalkForward(w, t; purged_size = p)
    rows(d, i) = po.port_opt_view(d, i, :)
    weight_tol(pipe) =
        if isa(pipe.steps[end], po.AbstractJuMPOptimisationEstimator)
            1e-5
        else
            1e-10
        end
    same_carrier(a, b) = isequal(a.nx, b.nx) &&
                         isequal(a.ts, b.ts) &&
                         isequal(Matrix(a.X), Matrix(b.X)) &&
                         isequal(a.pnl.amsk, b.pnl.amsk) &&
                         isequal(a.pnl.emsk, b.pnl.emsk)
    function stepped(pipe, data, blocks)
        pipe = po.update_online_estimator(pipe)
        for b in blocks
            pipe = po.partial_fit!(pipe, rows(data, b))
        end
        return pipe
    end
    blocks = [1:60, 61:61, 62:75, 76:80]

    @testset "Stepped 1:t then fit(pipe) equals fit(pipe, data[1:t]), step for step" begin
        prices_pipe = Pipeline(;
                               steps = (PriceGapFill(), MissingDataFilter(; col_t = 0.05),
                                        PricesToReturns(), EmpiricalPrior(), mr))
        returns_pipe = Pipeline(;
                                steps = (ScoreSelector(; score = MeanReturn(),
                                                       rule = RankRule(; best = 4)),
                                         EmpiricalPrior(), hrp))
        # A prior-less head owns the rows itself, and an optimiser owns them when no prior
        # step precedes it.
        head_pipe = Pipeline(; steps = (PricesToReturns(), EqualWeighted()))
        opt_pipe = Pipeline(; steps = (PriceGapFill(), PricesToReturns(), mr))
        for (pipe, data) in
            ((prices_pipe, pr), (returns_pipe, rd), (head_pipe, pr), (opt_pipe, pr))
            spipe = stepped(pipe, data, blocks)
            o = fit(spipe)
            b = fit(pipe, rows(data, 1:80))
            @test isapprox(o.w, b.w; atol = weight_tol(pipe))
            @test o.ctx.returns.nx == b.ctx.returns.nx
            @test isequal(Matrix(o.ctx.returns.X), Matrix(b.ctx.returns.X))
            for (ro, rb) in zip(o.results, b.results)
                if isa(rb, PriceGapFillResult)
                    @test ro.nx == rb.nx && ro.vals == rb.vals && ro.fill == rb.fill
                elseif isa(rb, Union{<:MissingDataFilterResult, <:AssetSelectorResult})
                    @test ro.nx == rb.nx
                elseif isa(rb, PricesToReturns)
                    @test isequal(ro, rb)
                elseif isa(rb, po.AbstractPriorResult)
                    @test isequal(ro.X, rb.X)
                    @test isapprox(ro.mu, rb.mu; atol = 1e-15)
                    @test isapprox(ro.sigma, rb.sigma; atol = 1e-15)
                end
            end
            # The read-out is pure: a second call answers the same, and a further step
            # moves it.
            @test isapprox(fit(spipe).w, o.w; atol = weight_tol(pipe))
            spipe2 = po.partial_fit!(spipe, rows(data, 81:90))
            @test isapprox(fit(spipe2).w, fit(pipe, rows(data, 1:90)).w;
                           atol = weight_tol(pipe))
        end
        # The public door reads a hand-stepped pipeline out and predicts on a window.
        spipe = stepped(prices_pipe, pr, blocks)
        pred = po.fit_and_predict(spipe, pr, nothing, 84:100)
        @test isapprox(pred.res.w, fit(prices_pipe, rows(pr, 1:80)).w; atol = 1e-5)
        # The state and the Fold Context render only where set.
        @test !occursin("cache", sprint(show, MIME"text/plain"(), prices_pipe))
        @test occursin("cache", sprint(show, MIME"text/plain"(), spipe))
        # And a Pipeline with no owner has nothing to fold into.
        @test_throws ArgumentError po.partial_fit!(Pipeline(; steps = (PricesToReturns(),)),
                                                   rows(pr, 1:10))
        @test_throws ArgumentError fit(prices_pipe)
    end

    @testset "Each row-local form alone against its batch fit, exactly" begin
        uneven = [1:10, 11:11, 12:21, 22:22, 23:30, 31:70, 71:100, 101:160]
        function online_rows(est, data, blocks)
            parts = []
            for b in blocks
                est, out = po.partial_fit_transform(est, rows(data, b))
                push!(parts, out)
            end
            return est, reduce(po.vcat_observations, parts)
        end
        for ptr in (PricesToReturns(), PricesToReturns(; gap_return = CatchUpGapReturn()),
                    PricesToReturns(; padding = true, gap_return = CatchUpGapReturn()),
                    PricesToReturns(; ret_method = :log, gap_return = CatchUpGapReturn()))
            est, online = online_rows(ptr, pr, uneven)
            @test same_carrier(online, apply_preprocessing(ptr, pr))
            @test isequal(fit_preprocessing(est), ptr)
            # `partial_fit!` is the first half of the transform.
            c1 = po.partial_fit!(ptr, rows(pr, 1:10)).cache
            c2 = po.partial_fit_transform(ptr, rows(pr, 1:10))[1].cache
            @test isequal(values(c1.tail.X), values(c2.tail.X)) &&
                  isequal(c1.anchor, c2.anchor)
        end
        est, online = online_rows(PriceGapFill(), pr, uneven)
        bres = fit_preprocessing(PriceGapFill(), pr)
        @test isequal(values(online.X), values(apply_preprocessing(bres, pr).X))
        @test fit_preprocessing(est).nx == bres.nx
        # A delisted asset has a `missing` seed on both sides (#1330).
        @test isequal(fit_preprocessing(est).vals, bres.vals)
        @test fit_preprocessing(est).ts_last == bres.ts_last == ts[end]
        # Issue #1068: the online form takes the batch rule. A first block that opens inside
        # an asset's suspension has no price before its leading gap, so the gap is not filled
        # from a price later in the block; a block that follows one is filled from the carried
        # price, which precedes it. A1's gap is row 70, so a history opened at row 70 is the
        # case, and rows 69:70 seed the carry for the same history opened one row earlier.
        late = [70:75, 76:100]
        est_l, online_l = online_rows(PriceGapFill(), pr, late)
        bres_l = fit_preprocessing(PriceGapFill(), rows(pr, 70:100))
        @test isnan(values(online_l.X)[1, 1])
        @test isequal(values(online_l.X),
                      values(apply_preprocessing(bres_l, rows(pr, 70:100)).X))
        @test fit_preprocessing(est_l).ts_last == bres_l.ts_last == ts[100]
        est_s, online_s = online_rows(PriceGapFill(), pr, [69:69, 70:75, 76:94])
        @test values(online_s.X)[2, 1] == P[69, 1]
        @test isequal(values(online_s.X),
                      values(apply_preprocessing(fit_preprocessing(PriceGapFill(),
                                                                   rows(pr, 69:94)),
                                                 rows(pr, 69:94)).X))
        # A block that opens inside A4's gap at rows 95:97 takes the carried price, which the
        # batch read-out replays as its seed on the same window.
        blk = po.partial_fit_transform(est_s, rows(pr, 95:120))[2]
        @test values(blk.X)[1:3, 4] == fill(P[94, 4], 3)
        @test isequal(values(blk.X),
                      values(apply_preprocessing(fit_preprocessing(est_s),
                                                 rows(pr, 95:120)).X))
        for col_t in (0.0, 0.05, 0.5)
            est, online = online_rows(MissingDataFilter(; col_t = col_t), pr, uneven)
            @test isequal(values(online.X), values(pr.X))
            @test fit_preprocessing(est).nx ==
                  fit_preprocessing(MissingDataFilter(; col_t = col_t), pr).nx
        end
        # A state merges by block: two halves fold to the whole.
        a = po.partial_fit!(PricesToReturns(; gap_return = CatchUpGapReturn()),
                            rows(pr, 1:70))
        b = po.partial_fit!(PricesToReturns(; gap_return = CatchUpGapReturn()),
                            rows(pr, 71:160))
        m = po.merge_states(a.cache, b.cache)
        @test isequal(m.anchor, po.partial_fit!(a, rows(pr, 71:160)).cache.anchor)
        gm = po.merge_states(po.partial_fit!(PriceGapFill(), rows(pr, 1:70)).cache,
                             po.partial_fit!(PriceGapFill(), rows(pr, 71:160)).cache)
        @test isequal(gm.vals, po.partial_fit!(PriceGapFill(), pr).cache.vals)
        @test gm.ts_last == ts[end]
        # A copy of a state aliases nothing.
        gs = po.partial_fit!(PriceGapFill(), pr).cache
        gc = copy(gs)
        @test isequal(gc.vals, gs.vals) && gc.held == gs.held && gc.ts_last == gs.ts_last
        @test gc.vals !== gs.vals && gc.held !== gs.held && gc.nx !== gs.nx
        # The gap counts of a filter add over blocks, and the copy aliases nothing.
        fa = po.partial_fit!(MissingDataFilter(), rows(pr, 1:70)).cache
        fb = po.partial_fit!(MissingDataFilter(), rows(pr, 71:160)).cache
        fm = po.merge_states(fa, fb)
        @test fm.miss == fa.miss .+ fb.miss && fm.n == fa.n + fb.n == 160
        @test fm.miss == po.partial_fit!(MissingDataFilter(), pr).cache.miss
        fc = copy(fm)
        @test fc.miss == fm.miss && fc.miss !== fm.miss && fc.n == fm.n
        # The price jump filter: each cut of the rows gives the universe of the batch fit,
        # where a jump crosses a block edge, a gap, or an absence that ends its pair.
        J = [1.0 1.0 1.0 1.0 1.0 NaN
             NaN 9.0 NaN 1.0 1.0 NaN
             NaN 9.0 9.0 1.0 1.0 1.0
             9.0 9.0 9.0 1.0 NaN NaN
             9.0 9.0 9.0 1.0 1.0 9.0]
        sp = trues(size(J))
        sp[2, 3] = false
        sp[2, 6] = false
        prj = PricesResult(; X = TimeArray(ts[1:5], J, nx), span = sp)
        batch = fit_preprocessing(PriceJumpFilter(), prj)
        @test batch.nx == [:A3, :A4, :A5]
        whole = po.partial_fit!(PriceJumpFilter(), prj).cache
        same_state(a, b) = all(f -> isequal(getfield(a, f), getfield(b, f)),
                               fieldnames(po.PriceJumpFilterState))
        for cut in ([1:1, 2:2, 3:3, 4:4, 5:5], [1:2, 3:5], [1:3, 4:5], [1:1, 2:5], [1:5])
            est, online = online_rows(PriceJumpFilter(), prj, cut)
            @test isequal(values(online.X), J)
            @test fit_preprocessing(est).nx == batch.nx
            @test same_state(est.cache, whole)
            # A merge of states is associative, so a right fold gives the same state.
            st = [po.partial_fit!(PriceJumpFilter(), rows(prj, r)).cache for r in cut]
            @test same_state(foldr(po.merge_states, st), whole)
        end
        # Without a span, no absence is stated, and the gaps of `A3` and `A6` end no pair.
        prn = PricesResult(; X = prj.X)
        est, _ = online_rows(PriceJumpFilter(), prn, [1:1, 2:3, 4:5])
        @test fit_preprocessing(est).nx ==
              fit_preprocessing(PriceJumpFilter(), prn).nx ==
              [:A4, :A5]
        wc = copy(whole)
        @test same_state(wc, whole)
        @test all(f -> getfield(wc, f) !== getfield(whole, f),
                  (:nx, :jump, :head, :tail, :open))
        @test po.supports_partial_fit(PriceJumpFilter())
        @test occursin("cache", sprint(show, MIME"text/plain"(), est))
        @test !occursin("cache", sprint(show, MIME"text/plain"(), PriceJumpFilter()))
        @test_throws ArgumentError fit_preprocessing(PriceJumpFilter())
        @test_throws ArgumentError po.partial_fit!(est, po.port_opt_view(prj, :, 1:3))
        # Two filters of different factors state two universes, so their states refuse.
        @test_throws ArgumentError po.merge_states(whole,
                                                   po.partial_fit!(PriceJumpFilter(;
                                                                                   factor = 6),
                                                                   prj).cache)
        @test_throws DimensionMismatch po.PriceJumpFilterState(; nx = [:a], factor = 5,
                                                               jump = [true, false],
                                                               head = [1.0], tail = [1.0],
                                                               open = [true])
        # A Pipeline steps it as batch, after a filter that narrowed the universe, and it
        # refuses a universe that the two filters empty together.
        Pj = copy(P)
        Pj[100:end, 1] .*= 10
        prp = price_ingestion(PriceIngestion(), TimeArray(ts, Pj, nx))
        jpipe = Pipeline(;
                         steps = (PriceGapFill(), MissingDataFilter(; col_t = 0.05),
                                  PriceJumpFilter(), PricesToReturns(), EmpiricalPrior(),
                                  InverseVolatility()))
        spipe = stepped(jpipe, prp, [1:60, 61:99, 100:100, 101:130])
        o = fit(spipe)
        b = fit(jpipe, rows(prp, 1:130))
        @test o.results[3] isa PriceJumpFilterResult
        @test o.results[3].nx == b.results[3].nx == [:A2, :A4, :A5, :A6]
        @test o.ctx.returns.nx == b.ctx.returns.nx
        @test isapprox(o.w, b.w; atol = 1e-10)
        Pe = [NaN 1.0; 10.0 1.0; 10.0 9.0; 10.0 9.0]
        pre = price_ingestion(PriceIngestion(), TimeArray(ts[1:4], Pe, ["A", "B"]))
        epipe = Pipeline(;
                         steps = (MissingDataFilter(; col_t = 0.0), PriceJumpFilter(),
                                  PricesToReturns(), EmpiricalPrior(), InverseVolatility()))
        @test_throws po.IsEmptyError fit(epipe, pre)
        @test_throws po.IsEmptyError fit(stepped(epipe, pre, [1:2, 3:4]))
        # The two window-valued configurations and a caller's algorithm answer `false`.
        @test !po.supports_partial_fit(PriceGapFill(; fill = MeanValue()))
        @test !po.supports_partial_fit(MissingDataFilter(; row_t = 0.5))
        @test po.supports_partial_fit(PriceGapFill()) &&
              po.supports_partial_fit(MissingDataFilter()) &&
              po.supports_partial_fit(PricesToReturns())
        struct SpreadGapReturn <: po.AbstractGapReturnAlgorithm end
        @test !po.supports_partial_fit(PricesToReturns(; gap_return = SpreadGapReturn()))
        @test_throws ArgumentError po.partial_fit!(PriceGapFill(; fill = MeanValue()),
                                                   rows(pr, 1:10))
        @test_throws ArgumentError po.partial_fit!(MissingDataFilter(; row_t = 0.5),
                                                   rows(pr, 1:10))
        # A block that changes the universe is refused by name.
        @test_throws ArgumentError po.partial_fit!(po.partial_fit!(PriceGapFill(),
                                                                   rows(pr, 1:10)),
                                                   po.port_opt_view(pr, 11:20, 1:3))
    end

    @testset "A carrier with factors and a benchmark converts online as batch, catch-up included" begin
        F = TimeArray(ts, 50 .* exp.(cumsum(randn(StableRNG(2), T, 2) ./ 100; dims = 1)),
                      ["F1", "F2"])
        Fv = values(F)
        Fv[40:42, 1] .= NaN
        F = TimeArray(ts, Fv, ["F1", "F2"])
        Bv = 80 .* exp.(cumsum(randn(StableRNG(3), T, 1) ./ 100; dims = 1))
        Bv[77, 1] = NaN
        B1 = TimeArray(ts, Bv, ["B"])
        BN = TimeArray(ts, P .* 0.5, ["B$i" for i in 1:N])
        uneven = [1:39, 40:41, 42:76, 77:77, 78:160]
        for B in (B1, BN)
            prfb = price_ingestion(PriceIngestion(), TimeArray(ts, P, nx); F = F, B = B)
            ptr = PricesToReturns(; gap_return = CatchUpGapReturn())
            est = ptr
            parts = []
            for b in uneven
                est, out = po.partial_fit_transform(est, rows(prfb, b))
                push!(parts, out)
            end
            online = reduce(po.vcat_observations, parts)
            batch = apply_preprocessing(ptr, prfb)
            @test same_carrier(online, batch)
            @test isequal(Matrix(online.F), Matrix(batch.F))
            @test isequal(online.nf, batch.nf) && isequal(online.nb, batch.nb)
            @test isequal(if isa(online.B, AbstractVector)
                              collect(online.B)
                          else
                              Matrix(online.B)
                          end,
                          isa(batch.B, AbstractVector) ? collect(batch.B) : Matrix(batch.B))
            @test isequal(fit_preprocessing(est), ptr)
        end
        # A plain conversion's state merges too, and a static panel is pinned and kept.
        a = po.partial_fit!(PricesToReturns(), rows(pr, 1:70)).cache
        b = po.partial_fit!(PricesToReturns(), rows(pr, 71:160)).cache
        @test isnothing(po.merge_states(a, b).anchor)
        static = AssetPanel(; pf = [NumericPanelField(; name = "size", vals = ones(N))])
        @test vcat(static, static) === static
        @test_throws ArgumentError po.vcat_optional(static, nothing, :pnl)
        @test isnothing(po.vcat_optional(nothing, nothing, :pnl))
        rds = ReturnsResult(; nx = nx, X = rd.X[1:10, :], pnl = static)
        @test po.vcat_observations(rds, rds).pnl === static
        @test_throws ArgumentError po.vcat_observations(rds, rows(rd, 1:10))
        @test_throws ArgumentError po.vcat_observations(rd,
                                                        ReturnsResult(; nx = nx,
                                                                      X = rd.X[1:10, :]))
    end

    @testset "A re-selection between two steps: the state is viewed, never re-sliced" begin
        # Four assets. Over 1:40 the means rank A > B > C > D, so the selector keeps {A, B};
        # row 41 lifts C above B, so over 1:41 it keeps {A, C}. D carries every gap, so the
        # column filter keeps it at 40 rows and drops it at 41.
        T4 = 41
        R = fill(0.001, T4, 4)
        R[:, 1] .= 0.004
        R[:, 2] .= 0.003
        R[:, 3] .= 0.002
        R[41, 3] = 0.1
        R .+= randn(StableRNG(4), T4, 4) ./ 10_000
        P4 = 100 .* cumprod(1 .+ R; dims = 1)
        P4[38:41, 4] .= NaN
        ts4 = Date(2024, 1, 1) .+ Day.(0:(T4 - 1))
        pr4 = price_ingestion(PriceIngestion(), TimeArray(ts4, P4, ["A", "B", "C", "D"]))
        sel = ScoreSelector(; score = MeanReturn(), rule = RankRule(; best = 2))
        pipe4 = Pipeline(;
                         steps = (PriceGapFill(), MissingDataFilter(; col_t = 0.09),
                                  PricesToReturns(), sel, EmpiricalPrior(),
                                  InverseVolatility()))
        spipe = stepped(pipe4, pr4, [1:40])
        o40 = fit(spipe)
        b40 = fit(pipe4, rows(pr4, 1:40))
        @test o40.results[2].nx == b40.results[2].nx == [:A, :B, :C, :D]
        @test o40.results[4].nx == b40.results[4].nx == ["A", "B"]
        @test isapprox(o40.w, b40.w; atol = 1e-10)
        spipe = po.partial_fit!(spipe, rows(pr4, 41:41))
        o41 = fit(spipe)
        b41 = fit(pipe4, rows(pr4, 1:41))
        @test o41.results[2].nx == b41.results[2].nx == [:A, :B, :C]
        @test o41.results[4].nx == b41.results[4].nx == ["A", "C"]
        @test isapprox(o41.w, b41.w; atol = 1e-10)
        @test o41.ctx.returns.nx == b41.ctx.returns.nx == ["A", "C"]
        @test isequal(o41.ctx.prior.X, b41.ctx.prior.X)
        # The owner's state holds the input universe at warm-up width throughout, and the
        # Pipeline's Fold Context pins the same names.
        pe = spipe.steps[5]
        @test length(spipe.cache.nx) == 4
        @test size(po.sample_buffer(po.prior_returns_buffer(pe)), 2) == 4
        @test length(po.returns_result(spipe.cache, po.prior_returns_buffer(pe)).nx) == 4
    end

    @testset "The closing identity through the Pipeline: online equals batch, fold for fold" begin
        prep = (PriceGapFill(), PricesToReturns())
        sched = TimeDependent([iseven(i) ? mr : hrp for i in 1:n_splits(online_cv, pr)])
        shrunk = EmpiricalPrior(; me = ShrunkExpectedReturns())
        pes = TimeDependent([iseven(i) ? EmpiricalPrior() : shrunk
                             for i in 1:n_splits(online_cv, pr)])
        pipes = (Pipeline(; steps = (prep..., EmpiricalPrior(), mr)),
                 Pipeline(; steps = (prep..., EmpiricalPrior(), hrp)),
                 Pipeline(; steps = (prep..., EmpiricalPrior(), sched)),
                 Pipeline(; steps = (prep..., mr)),
                 # The two schedules that swap the owner of the rows.
                 Pipeline(; steps = (prep..., sched)),
                 Pipeline(;
                          steps = (prep...,
                                   MeanRisk(; opt = JuMPOptimiser(; pe = pes, slv = slv)))),
                 Pipeline(;
                          steps = (prep...,
                                   ScoreSelector(; score = MeanReturn(),
                                                 rule = RankRule(; best = 5)),
                                   EmpiricalPrior(), hrp)))
        for pipe in pipes
            b = cross_val_predict(pipe, pr, batch_cv)
            o = cross_val_predict(pipe, pr, online_cv)
            @test length(o.pred) == length(b.pred) == n_splits(online_cv, pr)
            for (pb, po_) in zip(b.pred, o.pred)
                @test isapprox(po_.res.w, pb.res.w; atol = 1e-5)
                @test po_.res.imsk == pb.res.imsk
                @test isapprox(po_.rd.X, pb.rd.X; atol = 1e-5)
            end
        end
        # A derived-slot step before the owner and wrapped steps run at the read-out as
        # batch runs them: a clustering step, a prior in a `PipelineStep`, and a callable
        # writing the constraints slot.
        wpipe = Pipeline(;
                         steps = (prep..., ClustersEstimator(),
                                  PipelineStep(; est = EmpiricalPrior(),
                                               reads = (:returns,), writes = :prior),
                                  PipelineStep(;
                                               est = ctx -> WeightBounds(;
                                                                         lb = zeros(length(ctx.returns.nx)),
                                                                         ub = fill(0.6,
                                                                                   length(ctx.returns.nx))),
                                               reads = (:returns,), writes = :constraints),
                                  hrp))
        # A clustering step reads every column, so it runs over a panel with no gap.
        prc = price_ingestion(PriceIngestion(),
                              TimeArray(ts,
                                        100 .*
                                        exp.(cumsum(randn(StableRNG(5), T, N) ./ 100;
                                                    dims = 1)), nx))
        b = cross_val_predict(wpipe, prc, batch_cv)
        o = cross_val_predict(wpipe, prc, online_cv)
        @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-10)
                  for (pb, po_) in zip(b.pred, o.pred))
        @test all(maximum(po_.res.w) <= 0.6 + 1e-10 for po_ in o.pred)
        # The returns-level pipeline reaches the same identity, and so does the date form.
        rpipe = Pipeline(; steps = (EmpiricalPrior(), mr))
        b = cross_val_predict(rpipe, rd, batch_cv)
        o = cross_val_predict(rpipe, rd, online_cv)
        @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-5)
                  for (pb, po_) in zip(b.pred, o.pred))
        bd = DateWalkForward(w, t; period = Day(1), purged_size = p, expand_train = true)
        od = OnlineDateWalkForward(w, t; period = Day(1), purged_size = p)
        b = cross_val_predict(pipes[2], pr, bd)
        o = cross_val_predict(pipes[2], pr, od)
        @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-10)
                  for (pb, po_) in zip(b.pred, o.pred))
        # The fold's callback receives no window, and the read-out rebuilds the batch
        # fold's training window exactly.
        cvr = split(online_cv, pr)
        n = length(cvr.train_idx)
        seen = Int[]
        po.fold_loop(pipes[1], n, FLoops.SequentialEx(); rd = pr, train_idx = cvr.train_idx,
                     test_idx = cvr.test_idx, cv = online_cv) do fold
            push!(seen, fold.i)
            @test isnothing(fold.train)
            train = fit(pipes[1], rows(pr, cvr.train_idx[fold.i])).ctx.returns
            @test same_carrier(fit(fold.est).ctx.returns, train)
            return po.fit_and_predict(fold.est, fold.rd, nothing, fold.test)
        end
        @test seen == 1:n
        # The multiple-randomised form views the data and folds the pipeline afresh per
        # path; the returns twin holds four assets in its Coverage Universe.
        mrb = MultipleRandomised(batch_cv; subset_size = 3, seed = 7)
        mro = MultipleRandomised(online_cv; subset_size = 3, seed = 7)
        rpipe_h = Pipeline(; steps = (EmpiricalPrior(), hrp))
        b = cross_val_predict(rpipe_h, rd, mrb)
        o = cross_val_predict(rpipe_h, rd, mro)
        @test length(b.pred) == length(o.pred) == 2
        for (pb, po_) in zip(b.pred, o.pred)
            @test all(isapprox(y.res.w, x.res.w; atol = 1e-10)
                      for (x, y) in zip(pb.pred, po_.pred))
        end
    end

    @testset "A benchmark-relative prior step folds the excess returns (#1659, #1702)" begin
        # The prior step of the online pipeline folds from the source of its own prior, as
        # the prior of an optimiser folds from its own source, and the Fold Context of the
        # Pipeline keeps the raw rows. So the read-out equals the batch fit
        # field by field, and online equals batch fold for fold.
        Xb = randn(StableRNG(1659), T, N) ./ 100
        Bb = Xb * fill(1 / N, N) .+ randn(StableRNG(16590), T) ./ 1000
        rdb = ReturnsResult(; nx = nx, X = Xb, nb = ["BM"], B = Bb, ts = ts)
        pex = EmpiricalPrior(; x_src = ExcessSource())
        pstep = PipelineStep(; est = pex, writes = :prior)
        mrb = MeanRisk(; opt = JuMPOptimiser(; pe = pex, slv = slv))
        hrpb = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pex),
                                      ser = HierarchicalSeriation(;
                                                                  cle = ClustersEstimator(;
                                                                                          x_src = ExcessSource())))
        for opt in (mrb, hrpb)
            pipe = Pipeline(; steps = (pstep, opt))
            on = fit(stepped(pipe, rdb, blocks))
            ba = fit(pipe, rows(rdb, 1:80))
            @test on.ctx.prior.mu ≈ ba.ctx.prior.mu
            @test on.ctx.prior.sigma ≈ ba.ctx.prior.sigma
            @test on.ctx.prior.mu ≈ prior(pex, rows(rdb, 1:80)).mu
            # The rebuilt returns data is raw, as the caller gave it.
            @test isequal(Matrix(on.ctx.returns.X), Matrix(ba.ctx.returns.X))
            @test isequal(collect(on.ctx.returns.B), collect(ba.ctx.returns.B))
            @test isapprox(on.w, ba.w; atol = weight_tol(pipe))
            b = cross_val_predict(pipe, rdb, batch_cv)
            o = cross_val_predict(pipe, rdb, online_cv)
            @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-5)
                      for (pb, po_) in zip(b.pred, o.pred))
        end
    end

    @testset "The group of the optimiser decides the gap drop of every step it receives (#1774)" begin
        # A raw reader in a group with an excess reader loses the observations of a gap of
        # the vector benchmark, in a head and in a Pipeline alike. The rule picks the
        # observations, never the frame: each reader keeps its own `x_src`.
        Xb = randn(StableRNG(1774), T, N) ./ 100
        Bb = Xb * fill(1 / N, N) .+ randn(StableRNG(17740), T) ./ 1000
        Bb[[50, 90]] .= NaN
        rdb = ReturnsResult(; nx = nx, X = Xb, nb = ["BM"], B = Bb, ts = ts)
        keep = setdiff(1:80, [50])
        pd = EmpiricalPrior(; x_src = DataSource())
        pstep = PipelineStep(; est = pd, writes = :prior)
        cex = ClustersEstimator(; x_src = ExcessSource())
        hrpg = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pd),
                                      ser = HierarchicalSeriation(; cle = cex))
        # A prior owner. The step drops the gap, as the head drops it for its own prior.
        pipe = Pipeline(; steps = (pstep, hrpg))
        @test po.pipeline_gap_sources(pipe.steps) == [ExcessSource(), ExcessSource()]
        ba = fit(pipe, rows(rdb, 1:80))
        @test size(ba.ctx.prior.X, 1) == length(keep)
        @test ba.ctx.prior.mu ≈ prior(pd, rows(rdb, keep)).mu
        @test ba.w ≈ optimise(hrpg, rows(rdb, 1:80)).w
        # The context keeps the returns data that the caller gave.
        @test size(ba.ctx.returns.X, 1) == 80
        on = fit(stepped(pipe, rdb, blocks))
        @test on.ctx.prior.mu ≈ ba.ctx.prior.mu
        @test isapprox(on.w, ba.w; atol = 1e-10)
        # An optimiser owner. A clustering step in the Excess Frame joins the group of a raw
        # head, so the head drops the gap in batch and marks it online.
        hrpd = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pd))
        cstep = PipelineStep(; est = cex, writes = :phylogeny)
        pipe = Pipeline(; steps = (cstep, hrpd))
        ba = fit(pipe, rows(rdb, 1:80))
        @test ba.w ≈ optimise(hrpd, rows(rdb, keep)).w
        @test isapprox(fit(stepped(pipe, rdb, blocks)).w, ba.w; atol = 1e-10)
        b = cross_val_predict(pipe, rdb, batch_cv)
        o = cross_val_predict(pipe, rdb, online_cv)
        @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-10)
                  for (pb, po_) in zip(b.pred, o.pred))
        # An uncertainty step over a raw prior, in a group with an excess constraint.
        ue = DeltaUncertaintySet(; pe = pd)
        ustep = PipelineStep(; est = ue, reads = (:returns,), writes = :uncertainty,
                             target = :sigma)
        jo = JuMPOptimiser(; pe = pd, cte = CentralityConstraint(; x_src = ExcessSource()),
                           slv = slv)
        mru = MeanRisk(; r = UncertaintySetVariance(; ucs = ue), opt = jo)
        pipe = Pipeline(; steps = (pstep, ustep, mru))
        ba = fit(pipe, rows(rdb, 1:80))
        @test ba.ctx.uncertainty.sigma.ub ≈ sigma_ucs(ue, rows(rdb, keep)).ub
        @test isapprox(ba.w, optimise(mru, rows(rdb, 1:80)).w; atol = 1e-5)
        @test isapprox(fit(stepped(pipe, rdb, blocks)).w, ba.w; atol = 1e-5)
        # A step that no optimiser receives drops by its own reader alone, in batch and
        # online.
        pex = PipelineStep(; est = EmpiricalPrior(; x_src = ExcessSource()),
                           writes = :prior)
        @test po.pipeline_gap_sources((pex,)) == [nothing]
        ba = fit(Pipeline(; steps = (pex,)), rows(rdb, 1:80))
        @test size(ba.ctx.prior.X, 1) == length(keep)
        on = fit(stepped(Pipeline(; steps = (pex,)), rdb, blocks))
        @test on.ctx.prior.mu ≈ ba.ctx.prior.mu
        # A Pipeline of one optimiser step is a head alone, so it drops by the group of the
        # head online as in batch. With `nothing` the fold kept the `NaN` rows of `X - B`.
        mrx = MeanRisk(;
                       opt = JuMPOptimiser(; pe = EmpiricalPrior(; x_src = ExcessSource()),
                                           slv = slv))
        @test po.pipeline_gap_sources((mrx,)) == [ExcessSource()]
        ba = fit(Pipeline(; steps = (mrx,)), rows(rdb, 1:80))
        @test isapprox(ba.w, optimise(mrx, rows(rdb, 1:80)).w; atol = 1e-10)
        @test isapprox(fit(stepped(Pipeline(; steps = (mrx,)), rdb, blocks)).w, ba.w;
                       atol = 1e-10)
        # A raw prior step in an excess group keeps its frame, so a data benchmark subtracts
        # the benchmark once and builds. A prior step in the Excess Frame is still refused.
        dbt = TrackingRiskMeasure(; tr = DataBenchmarkTracking())
        jt = JuMPOptimiser(; pe = pd, cte = CentralityConstraint(; x_src = ExcessSource()),
                           slv = slv)
        res = fit(Pipeline(; steps = (pstep, MeanRisk(; r = dbt, opt = jt))),
                  rows(rdb, 1:80))
        @test all(isfinite, res.w)
        @test_throws ArgumentError Pipeline(;
                                            steps = (PipelineStep(;
                                                                  est = EmpiricalPrior(;
                                                                                       x_src = ExcessSource()),
                                                                  writes = :prior),
                                                     MeanRisk(; r = dbt, opt = jt)))
    end

    @testset "A benchmark-relative uncertainty or constraint step reads the excess returns (#1670, #1702)" begin
        # The steps before the owner run over the Fold Context of the Pipeline, which keeps
        # the raw rows and the benchmark, so each reads the returns from the source of its
        # own reader, as in batch.
        Xb = randn(StableRNG(1670), T, N) ./ 100
        Bb = Xb * fill(1 / N, N) .+ randn(StableRNG(16700), T) ./ 1000
        rdb = ReturnsResult(; nx = nx, X = Xb, nb = ["BM"], B = Bb, ts = ts)
        pex = EmpiricalPrior(; x_src = ExcessSource())
        pstep = PipelineStep(; est = pex, writes = :prior)
        ue = DeltaUncertaintySet(; pe = pex)
        ustep = PipelineStep(; est = ue, reads = (:returns,), writes = :uncertainty,
                             target = :sigma)
        cstep = PipelineStep(; est = CentralityConstraint(; x_src = ExcessSource()),
                             writes = :constraints)
        jo = JuMPOptimiser(; pe = pex, slv = slv)
        for pipe in (Pipeline(;
                              steps = (pstep, ustep,
                                       MeanRisk(; r = UncertaintySetVariance(), opt = jo))),
                     Pipeline(; steps = (pstep, cstep, MeanRisk(; opt = jo))))
            on = fit(stepped(pipe, rdb, blocks))
            ba = fit(pipe, rows(rdb, 1:80))
            @test isapprox(on.w, ba.w; atol = weight_tol(pipe))
            b = cross_val_predict(pipe, rdb, batch_cv)
            o = cross_val_predict(pipe, rdb, online_cv)
            @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-5)
                      for (pb, po_) in zip(b.pred, o.pred))
        end
        on = fit(stepped(Pipeline(; steps = (pstep, ustep)), rdb, blocks))
        @test on.ctx.uncertainty.sigma.ub ≈ sigma_ucs(ue, rows(rdb, 1:80)).ub
    end

    @testset "Online(pipe; max_history = w) is the rolling batch walk-forward; Online(pipe) is the fold route" begin
        # A statistic fill is window-valued, which the fold route refuses and the refit
        # route admits: every fold is a batch fit over the buffer.
        pipe = Pipeline(;
                        steps = (PriceGapFill(; fill = MeanValue()), PricesToReturns(),
                                 EmpiricalPrior(), hrp))
        rolling = IndexWalkForward(w + p, t; purged_size = p)
        capped = OnlineIndexWalkForward(w + p, t; purged_size = p)
        b = cross_val_predict(pipe, pr, rolling)
        o = cross_val_predict(po.Online(pipe; max_history = w), pr, capped)
        @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-10)
                  for (pb, po_) in zip(b.pred, o.pred))
        b = cross_val_predict(pipe, pr, batch_cv)
        o = cross_val_predict(po.Online(pipe), pr, online_cv)
        @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-10)
                  for (pb, po_) in zip(b.pred, o.pred))
        # The refit route equals the fold route where both run.
        hpipe = Pipeline(;
                         steps = (PriceGapFill(), PricesToReturns(), EmpiricalPrior(), hrp))
        h = cross_val_predict(hpipe, pr, online_cv)
        o = cross_val_predict(po.Online(hpipe), pr, online_cv)
        @test all(isapprox(po_.res.w, ph.res.w; atol = 1e-10)
                  for (ph, po_) in zip(h.pred, o.pred))
        # And the returns level, and the multiple-randomised door.
        rpipe = Pipeline(; steps = (EmpiricalPrior(), hrp))
        b = cross_val_predict(rpipe, rd, rolling)
        o = cross_val_predict(po.Online(rpipe; max_history = w), rd, capped)
        @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-10)
                  for (pb, po_) in zip(b.pred, o.pred))
        # A capped owner on returns input, behind a universe-only step alone, stays on the
        # fold route and equals the rolling batch walk-forward: the read-out refits the
        # selector over the owner's capped rows (#1076).
        sel = ScoreSelector(; score = MeanReturn(), rule = RankRule(; best = 4))
        b = cross_val_predict(Pipeline(; steps = (sel, EmpiricalPrior(), hrp)), rd, rolling)
        o = cross_val_predict(Pipeline(;
                                       steps = (sel,
                                                po.Online(EmpiricalPrior();
                                                          max_history = w), hrp)), rd,
                              capped)
        @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-10)
                  for (pb, po_) in zip(b.pred, o.pred))
        # #1076's fixture: asset 2 gapped over rows 5:40, so fold 2's window starts inside
        # the gap. The rolling batch fit seeds no price the window did not see and the column
        # filter drops asset 2; the refit route drops it too. A capped owner on the fold route
        # would have kept it, filled from row 4 at fold 1, and is refused below.
        P2 = copy(P)
        P2[5:40, 2] .= NaN
        pr2 = price_ingestion(PriceIngestion(), TimeArray(ts, P2, nx))
        gpipe = Pipeline(;
                         steps = (PriceGapFill(), MissingDataFilter(; col_t = 0.1),
                                  PricesToReturns(), EmpiricalPrior(), hrp))
        b = cross_val_predict(gpipe, pr2, rolling)
        o = cross_val_predict(po.Online(gpipe; max_history = w), pr2, capped)
        @test !("A2" in b.pred[2].rd.nx) && !("A2" in o.pred[2].rd.nx)
        @test all(isapprox(po_.res.w, pb.res.w; atol = 1e-10)
                  for (pb, po_) in zip(b.pred, o.pred))
        mro = MultipleRandomised(online_cv; subset_size = 3, seed = 7)
        b = cross_val_predict(rpipe, rd,
                              MultipleRandomised(batch_cv; subset_size = 3, seed = 7))
        o = cross_val_predict(po.Online(rpipe), rd, mro)
        for (pb, po_) in zip(b.pred, o.pred)
            @test all(isapprox(y.res.w, x.res.w; atol = 1e-10)
                      for (x, y) in zip(pb.pred, po_.pred))
        end
        # The buffer by hand: append, cap, read out.
        opipe = po.update_online_estimator(po.Online(pipe; max_history = 30))
        @test isa(opipe.cache, po.PipelineBufferState)
        @test_throws ArgumentError fit(opipe)
        opipe = po.partial_fit!(po.partial_fit!(opipe, rows(pr, 1:20)), rows(pr, 21:50))
        @test po.data_row_count(opipe.cache.data) == 30
        @test isapprox(fit(opipe).w, fit(pipe, rows(pr, 21:50)).w; atol = 1e-10)
        half = po.partial_fit!(po.PipelineBufferState(), rows(pr, 1:20))
        @test isequal(values(po.merge_states(half,
                                             po.partial_fit!(po.PipelineBufferState(),
                                                             rows(pr, 21:50))).data.X),
                      values(rows(pr, 1:50).X))
        @test po.merge_states(half, po.PipelineBufferState()) === half
        @test_throws ArgumentError po.merge_states(half,
                                                   po.PipelineBufferState(;
                                                                          max_history = 3))
    end

    @testset "Every refusal, by message" begin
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
        prep = (PriceGapFill(), PricesToReturns())
        # A schedule that owns the rows runs, and an entry that is a precomputed result does
        # not, because it holds no rows.
        n = n_splits(online_cv, pr)
        held = optimise(InverseVolatility(), rd)
        sched = TimeDependent([isodd(i) ? hrp : held for i in 1:n])
        msg = refusal(() -> cross_val_predict(Pipeline(; steps = (prep..., sched)), pr,
                                              online_cv))
        @test occursin("precomputed", msg) && occursin("prior step", msg)
        @test occursin("a batch scheme, such as `IndexWalkForward`", msg)
        # A callable data-slot step.
        cal = PipelineStep(; est = ctx -> ctx.returns, reads = (:returns,),
                           writes = :returns)
        msg = refusal(() -> cross_val_predict(Pipeline(;
                                                       steps = (prep..., cal,
                                                                EmpiricalPrior(), hrp)), pr,
                                              online_cv))
        @test occursin("partial_fit_transform", msg) && occursin("Online(pipe)", msg)
        # The two window-valued configurations.
        for step in (PriceGapFill(; fill = MeanValue()), MissingDataFilter(; row_t = 0.5))
            msg = refusal(() -> cross_val_predict(Pipeline(;
                                                           steps = (step, PricesToReturns(),
                                                                    EmpiricalPrior(), hrp)),
                                                  pr, online_cv))
            @test occursin("no online form", msg) && occursin("Online(pipe)", msg)
        end
        # A nested pipeline writing a data slot, and a caller's estimator without a form.
        nested = Pipeline(; steps = (PriceGapFill(), PricesToReturns()))
        msg = refusal(() -> po.assert_online_entry(Pipeline(;
                                                            steps = (nested,
                                                                     EmpiricalPrior(), hrp))))
        @test occursin("nested", msg)
        struct NoFormFilter <: po.AbstractReturnsPreprocessingEstimator end
        msg = refusal(() -> po.assert_online_entry(Pipeline(;
                                                            steps = (prep...,
                                                                     NoFormFilter(),
                                                                     EmpiricalPrior(), hrp))))
        @test occursin("NoFormFilter", msg) && occursin("no online form", msg)
        @test_throws ArgumentError po.partial_fit_transform(NoFormFilter(), rd)
        # An Online below an Online(pipe).
        msg = refusal(() -> cross_val_predict(po.Online(Pipeline(;
                                                                 steps = (prep...,
                                                                          po.Online(EmpiricalPrior()),
                                                                          hrp))), pr,
                                              online_cv))
        @test occursin("Online(pipe)", msg) && occursin("prior", msg)
        msg = refusal(() -> cross_val_predict(po.Online(Pipeline(;
                                                                 steps = (prep...,
                                                                          MeanRisk(;
                                                                                   opt = JuMPOptimiser(;
                                                                                                       pe = po.Online(EmpiricalPrior()),
                                                                                                       slv = slv))))),
                                              pr, online_cv))
        @test occursin("opt.opt.pe", msg)
        # A capped owner behind a row-local step (#1076): each of the three steps by name, on
        # a prior owner and on an optimisation owner's prior; the cap is read through
        # `step_online_cap`, and an uncapped owner stays on the fold route.
        cpe = po.Online(EmpiricalPrior(); max_history = w)
        for (steps, name) in ((PricesToReturns(),) => "PricesToReturns",
                              (PriceGapFill(), PricesToReturns()) => "PriceGapFill",
                              (MissingDataFilter(), PricesToReturns()) => "MissingDataFilter")
            msg = refusal(() -> cross_val_predict(Pipeline(; steps = (steps..., cpe, hrp)),
                                                  pr, online_cv))
            @test occursin(name, msg) &&
                  occursin("max_history = $(w)", msg) &&
                  occursin("Online(pipe; max_history = $(w))", msg)
        end
        msg = refusal(() -> cross_val_predict(Pipeline(;
                                                       steps = (prep...,
                                                                MeanRisk(;
                                                                         opt = JuMPOptimiser(;
                                                                                             pe = cpe,
                                                                                             slv = slv)))),
                                              pr, online_cv))
        @test occursin("max_history = $(w)", msg)
        @test po.step_online_cap(hrp) === nothing
        @test po.step_online_cap(po.Online(EmpiricalPrior())) === nothing
        @test po.step_online_cap(cpe) == w
        @test po.step_online_cap(PipelineStep(; est = cpe, reads = (:returns,),
                                              writes = :prior)) == w
        @test po.step_online_cap(HierarchicalRiskParity(;
                                                        opt = HierarchicalOptimiser(;
                                                                                    pe = cpe))) ==
              w
        @test po.step_online_cap(MeanRisk(; opt = JuMPOptimiser(; pe = cpe, slv = slv))) ==
              w
        @test po.step_online_cap(PortfolioOptimisersCovariance()) === nothing
        # The two walks read a wrapper at any depth, as the warm-up resolves it: a capped
        # prior two levels under a hierarchical owner is refused behind a row-local step,
        # and a wrapper there under `Online(pipe)` is refused by the refit route's message,
        # not by the batch door's.
        deep(pe) = HierarchicalRiskParity(;
                                          opt = HierarchicalOptimiser(;
                                                                      pe = HighOrderPriorEstimator(;
                                                                                                   pe = pe)))
        @test po.step_online_cap(deep(cpe)) == w
        @test po.step_online_member(deep(cpe)) == "opt.pe.pe"
        msg = refusal(() -> cross_val_predict(Pipeline(; steps = (prep..., deep(cpe))), pr,
                                              online_cv))
        @test occursin("PriceGapFill", msg) && occursin("max_history = $(w)", msg)
        wrapped = po.Online(Pipeline(;
                                     steps = (prep..., deep(po.Online(EmpiricalPrior())))))
        msg = refusal(() -> cross_val_predict(wrapped, pr, online_cv))
        @test occursin("opt.opt.pe.pe", msg) && occursin("Online(pipe)", msg)
        @test po.pipeline_online_member(Pipeline(;
                                                 steps = (Pipeline(;
                                                                   steps = (po.Online(EmpiricalPrior()),
                                                                            hrp)),))) ==
              "opt.prior"
        # A row-local step on returns input is refused before a capped owner too.
        msg = refusal(() -> cross_val_predict(Pipeline(;
                                                       steps = (MissingDataFilter(), cpe,
                                                                hrp)), rd,
                                              OnlineIndexWalkForward(w + p, t;
                                                                     purged_size = p)))
        @test occursin("MissingDataFilter", msg) && occursin("max_history = $(w)", msg)
        # A hand-driven fold of a wrapper no warm-up resolved is refused, where it would
        # drop the wrapper and fold the prior with no cap.
        msg = refusal(() -> po.partial_fit!(Pipeline(; steps = (cpe, hrp)), rows(rd, 1:80)))
        @test occursin("`prior` step", msg) && occursin("warm-up", msg)
        # So is one in a step after the owner, beside a schedule of another field. The
        # entries of a schedule of the prior there are not read.
        after(pe; kw...) = Pipeline(;
                                    steps = (EmpiricalPrior(),
                                             MeanRisk(;
                                                      opt = JuMPOptimiser(; pe = pe,
                                                                          slv = slv, kw...))))
        wbs = TimeDependent([WeightBounds() for _ in 1:n])
        msg = refusal(() -> po.partial_fit!(after(cpe; wb = wbs), rows(rd, 1:80)))
        @test occursin("`opt.opt.pe` step", msg) && occursin("warm-up", msg)
        kept = po.partial_fit!(after(TimeDependent(fill(cpe, n))), rows(rd, 1:80))
        @test !isnothing(kept.cache)
        # A cold pipeline holds no timestamps, whatever its owner.
        @test isnothing(po.held_timestamps(Pipeline(;
                                                    steps = (prep..., EmpiricalPrior(),
                                                             hrp))))
        @test isnothing(po.held_timestamps(Pipeline(; steps = (prep..., sched))))
        @test isnothing(po.held_timestamps(Pipeline(; steps = (PricesToReturns(),))))
        # An Online(pipe) under a batch scheme, and an Online step at a fold-less fit.
        hpipe = Pipeline(; steps = (prep..., EmpiricalPrior(), hrp))
        msg = refusal(() -> cross_val_predict(po.Online(hpipe), pr, batch_cv))
        @test occursin("not an Online Scheme", msg)
        msg = refusal(() -> fit(Pipeline(;
                                         steps = (prep..., po.Online(EmpiricalPrior()),
                                                  hrp)), pr))
        @test occursin("warm-up", msg)
        # A state at entry, at the pipeline and at a step, naming the field.
        spipe = stepped(hpipe, pr, [1:60])
        msg = refusal(() -> cross_val_predict(spipe, pr, online_cv))
        @test occursin("`cache`", msg)
        msg = refusal(() -> cross_val_predict(Pipeline(;
                                                       steps = (prep..., spipe.steps[3],
                                                                hrp)), pr, online_cv))
        @test occursin("prior.cache", msg)
        msg = refusal(() -> cross_val_predict(po.Online(Pipeline(;
                                                                 steps = (prep...,
                                                                          spipe.steps[3],
                                                                          hrp))), pr,
                                              online_cv))
        @test occursin("prior.cache", msg)
        # A prices pipeline whose rows never become returns.
        msg = refusal(() -> po.partial_fit!(Pipeline(; steps = (PriceGapFill(), hrp)),
                                            rows(pr, 1:10)))
        @test occursin("PricesToReturns", msg)
        # A holdout and a finite allocation keep their refusals.
        @test_throws ArgumentError cross_val_predict(Pipeline(;
                                                              steps = (TrainTestSplit(;
                                                                                      test_size = 0.2),
                                                                       EmpiricalPrior(),
                                                                       hrp)), rd, online_cv)
    end

    @testset "The search door picks the batch candidate" begin
        pipe = Pipeline(;
                        steps = (PriceGapFill(), PricesToReturns(), EmpiricalPrior(),
                                 MeanRisk(;
                                          opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                              slv = slv, l1 = 0.0005))))
        grid = ["opt.opt.l1" => [0.0005, 0.005]]
        r = ConditionalValueatRisk()
        b = search_cross_validation(pipe,
                                    GridSearchCrossValidation(grid; cv = batch_cv, r = r),
                                    pr)
        o = search_cross_validation(pipe,
                                    GridSearchCrossValidation(grid; cv = online_cv, r = r),
                                    pr)
        @test size(o.test_scores) == size(b.test_scores) == (n_splits(online_cv, pr), 2)
        @test isapprox(o.test_scores, b.test_scores; atol = 1e-6)
        @test o.idx == b.idx
        rs = search_cross_validation(pipe,
                                     RandomisedSearchCrossValidation(grid; n_iter = 2,
                                                                     seed = 3,
                                                                     cv = online_cv, r = r),
                                     pr)
        @test isa(rs, SearchCrossValidationResult)
        # A warm pipeline is refused once, before the grid.
        spipe = stepped(pipe, pr, [1:60])
        @test_throws ArgumentError search_cross_validation(spipe,
                                                           GridSearchCrossValidation(grid;
                                                                                     cv = online_cv,
                                                                                     r = r),
                                                           pr)
    end

    @testset "The online data steps: the universe, the first block and a caller's step" begin
        function message(f)
            err = try
                f()
                nothing
            catch e
                e
            end
            return isnothing(err) ? "" : sprint(showerror, err)
        end
        # A block of prices with other column names is refused by the field, for the
        # assets and for the factors, and a factor column that one block lacks by presence.
        other = price_ingestion(PriceIngestion(),
                                TimeArray(ts[11:20], P[11:20, :], ["B$i" for i in 1:N]))
        msg = message(() -> po.vcat_observations(rows(pr, 1:10), other))
        @test occursin("the columns of `X`", msg) && occursin("\"B1\"", msg)
        @test occursin("the columns of `X`",
                       message(() -> po.partial_fit_transform(po.partial_fit!(PricesToReturns(),
                                                                              rows(pr,
                                                                                   1:10)),
                                                              other)))
        F1 = TimeArray(ts, P[:, 1:2], ["F1", "F2"])
        F2 = TimeArray(ts, P[:, 1:2], ["F2", "F1"])
        prf1 = price_ingestion(PriceIngestion(), TimeArray(ts, P, nx); F = F1)
        prf2 = price_ingestion(PriceIngestion(), TimeArray(ts, P, nx); F = F2)
        @test occursin("the columns of `F`",
                       message(() -> po.vcat_observations(rows(prf1, 1:10),
                                                          rows(prf2, 11:20))))
        @test occursin("the `F` column",
                       message(() -> po.vcat_observations(rows(prf1, 1:10), rows(pr, 11:20))))

        # A first block of one price row has no return without padding, and the batch
        # conversion of that row refuses it as empty rather than out of bounds. With
        # padding the row converts, and the stream from one row equals the batch.
        @test_throws po.IsEmptyError po.partial_fit_transform(PricesToReturns(),
                                                              rows(pr, 1:1))
        @test_throws po.IsEmptyError apply_preprocessing(PricesToReturns(), rows(pr, 1:1))
        @test isnothing(po.assert_panel_masks((0, 2), po.AllTrueMask(0, 2),
                                              po.AllTrueMask(0, 2)))
        for ptr in (PricesToReturns(; padding = true),
                    PricesToReturns(; padding = true, gap_return = CatchUpGapReturn()))
            e1, o1 = po.partial_fit_transform(ptr, rows(pr, 1:1))
            e2, o2 = po.partial_fit_transform(e1, rows(pr, 2:160))
            @test same_carrier(po.vcat_observations(o1, o2), apply_preprocessing(ptr, pr))
        end

        # A caller's Gap Return rule that reads the next price. The batch writes a zero at
        # row 97 of A4, whose next price is observed; a block that ends at row 97 cannot
        # see that price, so the verb refuses the rule by name.
        struct NextPriceGapReturn <: po.AbstractGapReturnAlgorithm end
        function po.gap_return(::NextPriceGapReturn, p::AbstractVector, r::AbstractVector,
                               ::Symbol)
            out = copy(r)
            off = length(p) - length(r)
            for j in eachindex(r)
                if j + off < length(p) && !isnan(p[j + off + 1])
                    out[j] = zero(eltype(r))
                end
            end
            return out
        end
        nptr = PricesToReturns(; gap_return = NextPriceGapReturn())
        @test Matrix(apply_preprocessing(nptr, pr).X)[96, 4] == 0
        msg = message(() -> po.partial_fit!(nptr, rows(pr, 1:97)))
        @test occursin("NextPriceGapReturn", msg) && occursin("no online form", msg)

        # A caller's own row-local step joins the fold route with three methods and no
        # `partial_fit!`: the stepped pipeline reads out as the batch fit.
        struct PriceDoubler{C} <: po.AbstractPricesPreprocessingEstimator
            cache::C
        end
        doubled(x) = PricesResult(;
                                  X = TimeArray(timestamp(x.X), 2 .* values(x.X),
                                                colnames(x.X)), F = x.F, B = x.B, iv = x.iv,
                                  ivpa = x.ivpa, pnl = x.pnl, span = x.span)
        po.fit_preprocessing(d::PriceDoubler, ::PricesResult) = d
        po.apply_preprocessing(::PriceDoubler, x::PricesResult) = doubled(x)
        po.partial_fit_transform(d::PriceDoubler, x::PricesResult) = (d, doubled(x))
        po.fit_preprocessing(d::PriceDoubler) = d
        po.supports_partial_fit(::PriceDoubler) = true
        dpipe = Pipeline(;
                         steps = (PriceGapFill(), PriceDoubler(nothing), PricesToReturns(),
                                  EmpiricalPrior(), hrp))
        @test isnothing(po.assert_online_entry(dpipe))
        @test isapprox(fit(stepped(dpipe, pr, blocks)).w, fit(dpipe, rows(pr, 1:80)).w;
                       atol = 1e-10)
        @test_throws MethodError po.partial_fit!(PriceDoubler(nothing), rows(pr, 1:10))

        # The anchor moves to the last observed price of a column, keeps its value where
        # the block observes none, and is a new vector.
        a0 = [1.0, 2.0, NaN]
        a1 = po.advance_anchor(a0, [3.0 NaN NaN; NaN NaN 5.0])
        @test isequal(a1, [3.0, 2.0, 5.0]) && isequal(a0, [1.0, 2.0, NaN])
        # The series of a carrier lie side by side: the assets, the factors, the benchmark.
        prfb = price_ingestion(PriceIngestion(), TimeArray(ts, P, nx); F = F1,
                               B = TimeArray(ts, P[:, 1:1] .* 3, ["B"]))
        S = po.series_values(rows(prfb, 1:3))
        @test isequal(S, hcat(P[1:3, :], P[1:3, 1:2], P[1:3, 1:1] .* 3))
        rfb = apply_preprocessing(PricesToReturns(), rows(prfb, 1:3))
        R = po.series_values_returns(rfb)
        @test isequal(R, hcat(Matrix(rfb.X), Matrix(rfb.F), collect(rfb.B)))
        R[1, 1] = 99.0
        @test Matrix(rfb.X)[1, 1] != 99.0
    end

    @testset "An Online(pipe) step with a schedule resolves at each fold, and the loop sizes it (R60 of #1817)" begin
        # Since #2106 a pipeline asks each step `is_time_dependent`, so an `Online(pipe)`
        # step answers for the pipeline that it wraps. At v0.33 the step answered `false`, and
        # each fold ran the `default`. The step now gives the answer of `Online(pipe)` run
        # alone, and the fold count of its schedule is checked as for a bare step.
        X4 = randn(StableRNG(1), 150, 4) ./ 100
        rd4 = ReturnsResult(; nx = ["A", "B", "C", "D"], X = X4,
                            ts = Date(2024, 1, 1) .+ Day.(0:149))
        sched = TimeDependent([EqualWeighted(), InverseVolatility(), EqualWeighted()];
                              default = EqualWeighted())
        inner = Pipeline(; steps = (EmpiricalPrior(), sched))
        outer = Pipeline(; steps = (EmpiricalPrior(), po.Online(inner)))
        @test po.is_time_dependent(outer)
        cv3 = OnlineIndexWalkForward(60, 30)
        a = cross_val_predict(outer, rd4, cv3)
        d = cross_val_predict(po.Online(inner), rd4, cv3)
        @test length(a.pred) == length(d.pred) == 3
        @test all(isapprox(pa.res.w, pd.res.w; atol = 1e-14)
                  for (pa, pd) in zip(a.pred, d.pred))
        @test isa(a.pred[2].res, po.NaiveOptimisationResult) &&
              a.pred[2].res.w != fill(0.25, 4)
        # Four folds and three entries: the named refusal of the schedule, as for `Online(inner)`.
        cv4 = OnlineIndexWalkForward(30, 30)
        @test_throws DimensionMismatch cross_val_predict(po.Online(inner), rd4, cv4)
        @test_throws DimensionMismatch cross_val_predict(outer, rd4, cv4)
    end

    @testset "An optimiser with no step of its own in the Pipeline takes the step of partial_fit!" begin
        # The method of any other optimiser: `PreviousWeights` folds its fallback, and it
        # ignores the source of the group and the mask that a reader outside it needs.
        rdf = ReturnsResult(; nx = ["a", "b", "c", "d"],
                            X = 0.01 .* randn(StableRNG(7), 40, 4))
        opt = PreviousWeights(; w = nothing, fb = InverseVolatility())
        own = PortfolioOptimisers.partial_fit!(opt, rdf)
        for emsk in (false, true)
            folded = PortfolioOptimisers.fold_optimiser(opt, rdf, nothing, emsk)
            @test isa(folded, PreviousWeights)
            @test optimise(folded.fb).w == optimise(own.fb).w
            @test isapprox(optimise(folded.fb).w, optimise(opt.fb, rdf).w; rtol = 1e-12)
        end
    end
end

# A rule whose state is a plain vector, which the library cannot slice by asset.
using PortfolioOptimisers
struct TallyRule{T} <: PortfolioOptimisers.AbstractOnlinePortfolioSelectionAlgorithm
    proj::T
end
function PortfolioOptimisers.rule_state_seed(::TallyRule, w::AbstractVector,
                                             ::PortfolioOptimisers.Option{<:PortfolioOptimisers.AbstractAllocationSet} = nothing,
                                             ::PortfolioOptimisers.Option{<:PortfolioOptimisers.ProjectionStep} = nothing)
    return zero(w)
end
PortfolioOptimisers.rows_needed(::TallyRule) = 0
function PortfolioOptimisers.online_update!(alg::TallyRule, st, w::AbstractVector,
                                            x::AbstractVector, rows,
                                            set::PortfolioOptimisers.AbstractAllocationSet,
                                            step = nothing, point = nothing)
    st = st .+ x .- 1
    wh = PortfolioOptimisers.price_adjusted_allocation(w, x)
    return st, PortfolioOptimisers.project(alg.proj, set, w .+ st, wh, nothing, step)
end

@testset "The Pipeline keeps the rows of an owner that keeps none (#3194)" begin
    using Test, PortfolioOptimisers, StableRNGs, Dates
    po = PortfolioOptimisers
    # `PreviousWeights` and an online selection head rebuild no returns data, so
    # `fit(pipe)` raised after a step that it took. Each read-out is the batch fit.
    nx = ["a", "b", "c", "d", "e"]
    X = 0.01 .* randn(StableRNG(7), 40, 5)
    B = 0.01 .* randn(StableRNG(8), 40)
    ts = Date(2024, 1, 1) .+ Day.(0:39)
    rdf = ReturnsResult(; nx = nx, X = X, ts = ts, nb = ["m"], B = B, nf = ["f", "g"],
                        F = 0.01 .* randn(StableRNG(9), 40, 2))
    rowsof(r, i) = po.port_opt_view(r, i, :)
    OPS = OnlinePortfolioSelection
    function stepped(pipe, rd; by = 7)
        for i in Iterators.partition(1:size(rd.X, 1), by)
            pipe = po.partial_fit!(pipe, rowsof(rd, i))
        end
        return pipe
    end
    fixed = PreviousWeights(; w = fill(0.2, 5))
    back = PreviousWeights(; w = nothing, fb = InverseVolatility())
    eg = OPS(; rule = ExponentiatedGradient())
    newton = OPS(; rule = NewtonStep(), w0 = [0.1, 0.2, 0.3, 0.2, 0.2])
    anti = OPS(; rule = AntiCorrelation())
    chain = PreviousWeights(; w = nothing, fb = PreviousWeights(; fb = eg))
    excess = OPS(; rule = NewtonStep(), x_src = ExcessSource())
    sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = 3))
    for opt in (fixed, back, eg, newton, anti, chain, excess),
        steps in ((opt,), (sel, opt), (PipelineStep(; est = opt, writes = :opt),))

        pipe = Pipeline(; steps = steps)
        on = fit(stepped(pipe, rdf))
        off = fit(pipe, rdf)
        @test on.ctx.opt.w ≈ off.ctx.opt.w rtol = 1e-12
        @test on.ctx.returns.nx == off.ctx.returns.nx
        # The context is the returns data of the caller, with each column.
        @test on.ctx.returns.X == off.ctx.returns.X
        @test on.ctx.returns.F == off.ctx.returns.F
        @test on.ctx.returns.B == off.ctx.returns.B
        @test on.ctx.returns.ts == off.ctx.returns.ts
    end
    # A head with no universe step reads its state, with no new pass over the rows.
    pipe = stepped(Pipeline(; steps = (eg,)), rdf)
    @test fit(pipe).ctx.opt.w == optimise(stepped(eg, rdf)).w
    @test po.held_timestamps(pipe) == ts
    @test po.universe_names(pipe, pipe.cache) == nx
    # A copy shares no row with the original.
    c = po.partial_fit!(po.copy_states(stepped(Pipeline(; steps = (sel, eg)),
                                               rowsof(rdf, 1:30))), rowsof(rdf, 31:40))
    @test fit(c).ctx.opt.w == fit(Pipeline(; steps = (sel, eg)), rdf).ctx.opt.w
    # A gap of a vector benchmark drops its row for the group, as in batch, also a block
    # that holds nothing else, and the context keeps the row.
    Bg = copy(B)
    Bg[[3, 15, 16, 40]] .= NaN
    rdg = ReturnsResult(; nx = nx, X = X, ts = ts, nb = ["m"], B = Bg)
    for steps in ((excess,), (sel, excess)), by in (1, 7)
        pipe = Pipeline(; steps = steps)
        on = fit(stepped(pipe, rdg; by = by))
        @test on.ctx.opt.w ≈ fit(pipe, rdg).ctx.opt.w rtol = 1e-12
        @test isequal(on.ctx.returns.B, Bg)
    end
    # A time-varying panel: `d` leaves at row 30.
    amsk = trues(40, 5)
    amsk[30:end, 4] .= false
    Xg = copy(X)
    Xg[.!amsk] .= NaN
    emsk = copy(amsk)
    emsk[1:5, 1] .= false
    rdp = ReturnsResult(; nx = nx, X = Xg, ts = ts,
                        pnl = AssetPanel(; amsk = amsk, emsk = emsk))
    for opt in (back, eg, OPS(; rule = NewtonStep(), fb = EqualWeighted())),
        steps in ((opt,), (CompleteAssetSelector(), opt))

        pipe = Pipeline(; steps = steps)
        on, off = fit(stepped(pipe, rdp)), fit(pipe, rdp)
        @test on.ctx.opt.w ≈ off.ctx.opt.w rtol = 1e-12
        @test on.ctx.returns.pnl.amsk == off.ctx.returns.pnl.amsk
    end
    # A step that reads the estimation mask, or the owner itself, makes the context record it.
    seen = Ref{Any}(nothing)
    spy = PipelineStep(; est = ctx -> (seen[] = copy(ctx.returns.pnl.emsk); nothing),
                       reads = (:returns,), writes = :constraints)
    fit(stepped(Pipeline(; steps = (spy, eg)), rdp))
    @test seen[] == emsk
    # An Online Scheme gives the expanding walk-forward, with a schedule of owners too.
    on = OnlineIndexWalkForward(20, 5)
    off = IndexWalkForward(20, 5; expand_train = true)
    sched = TimeDependent([fixed, eg, back, eg])
    inner = Blend(; members = [newton, anti])
    for steps in
        ((fixed,), (back,), (eg,), (sched,), (sel, eg), (sel, newton), (sel, inner))
        pipe = Pipeline(; steps = steps)
        a, b = cross_val_predict(pipe, rdf, on), cross_val_predict(pipe, rdf, off)
        @test length(a.pred) == length(b.pred) == 4
        @test all(isapprox(p.res.w, q.res.w; rtol = 1e-12)
                  for (p, q) in zip(a.pred, b.pred))
    end
    # A wrapper in the fallback keeps the window that it declares, over the assets left. The
    # fold loop gives each fold after the first one the weights of the last, so the test steps.
    capped = PreviousWeights(; w = nothing,
                             fb = InverseVolatility(;
                                                    pe = po.Online(EmpiricalPrior();
                                                                   max_history = 20)))
    # The window bounds the rows of the Pipeline, so a selector before the owner reads it too, as
    # in the rolling walk-forward.
    plain = PreviousWeights(; fb = PreviousWeights(; fb = InverseVolatility()))
    for steps in (o -> (o,), o -> (sel, o))
        pipe = Pipeline(; steps = steps(PreviousWeights(; fb = capped)))
        a = fit(stepped(po.update_online_estimator(pipe), rdf))
        b = fit(Pipeline(; steps = steps(plain)), rowsof(rdf, 21:40))
        @test a.ctx.returns.nx == b.ctx.returns.nx
        @test a.ctx.returns.X == b.ctx.returns.X
        @test a.ctx.opt.w ≈ b.ctx.opt.w rtol = 1e-12
    end
    held = stepped(po.update_online_estimator(Pipeline(; steps = (sel, capped))), rdf)
    @test size(fit(held).ctx.returns.X, 1) == 20
    # Each head that keeps rows states its cap, and a head that reads each row has none.
    hrp = HierarchicalRiskParity(;
                                 opt = HierarchicalOptimiser(;
                                                             pe = po.Online(EmpiricalPrior();
                                                                            max_history = 9)))
    @test po.fold_context_cap(stepped(po.update_online_estimator(hrp), rdf)) == 9
    for opt in (stepped(eg, rdf), stepped(EqualWeighted(), rdf), EqualWeighted(), nothing)
        @test isnothing(po.fold_context_cap(opt))
    end
    # A head inside a `Blend` is a recursion too, at each depth.
    for opt in (Blend(; members = [eg, EqualWeighted()]),
                Blend(; members = [inner, eg, PreviousWeights(; fb = anti)]),
                PreviousWeights(; w = nothing, fb = Blend(; members = [eg, back])),
                Blend(; members = [excess, newton])), steps in ((opt,), (sel, opt))

        pipe = Pipeline(; steps = steps)
        @test fit(stepped(pipe, rdf)).ctx.opt.w ≈ fit(pipe, rdf).ctx.opt.w rtol = 1e-12
    end
    refit = Pipeline(; steps = (sel, po.Online(inner)))
    a = cross_val_predict(refit, rdf, on)
    b = cross_val_predict(Pipeline(; steps = (sel, inner)), rdf, off)
    @test all(isapprox(p.res.w, q.res.w; rtol = 1e-12) for (p, q) in zip(a.pred, b.pred))
    # A rule whose state has no view: the state of the whole universe is read by nothing.
    tally = OPS(; rule = TallyRule(EuclideanProjection()))
    @test_throws "cannot be sliced by asset" po.port_opt_view(stepped(tally, rdf), 1:3, X)
    for opt in (tally, PreviousWeights(; fb = tally), Blend(; members = [tally, eg]))
        pipe = Pipeline(; steps = (sel, opt))
        @test fit(stepped(pipe, rdf)).ctx.opt.w ≈ fit(pipe, rdf).ctx.opt.w rtol = 1e-12
    end
    # A fallback with a schedule takes no step, so it has no recursion to run again.
    late = OPS(; rule = ExponentiatedGradient(), fb = TimeDependent([newton, eg, anti, eg]))
    pipe = Pipeline(; steps = (sel, late))
    a, b = cross_val_predict(pipe, rdf, on), cross_val_predict(pipe, rdf, off)
    @test all(isapprox(p.res.w, q.res.w; rtol = 1e-12) for (p, q) in zip(a.pred, b.pred))
    # A head with a turnover fee needs a source of the previous weights, as it does alone.
    fee = OPS(; rule = BuyAndHold(),
              fees = Fees(; tn = Turnover(; w = fill(0.2, 5), val = 0.001)))
    @test_throws ArgumentError cross_val_predict(fee, rdf, on)
    @test_throws ArgumentError cross_val_predict(Pipeline(; steps = (fee,)), rdf, on)
    # A Pipeline that folded no row names the cause, also when the step has a state.
    for opt in (fixed, eg, stepped(eg, rdf))
        @test_throws "has folded no row" fit(Pipeline(; steps = (opt,)))
    end
end

# The batch step of a Pipeline drops a gap of a vector benchmark of the group before the
# optimiser, its members and its fallbacks read the rows. The online step folded the gaps into
# each optimiser that holds no prior to mark them, and gave them to each fallback.
@testset "The Pipeline drops a benchmark gap for each part of its owner (#3194)" begin
    using Test, PortfolioOptimisers, Clarabel, StableRNGs, Dates
    po = PortfolioOptimisers
    nx = ["a", "b", "c", "d", "e"]
    gaps = [3, 15, 16, 40]
    X = 0.01 .* randn(StableRNG(7), 40, 5)
    # A gap row that a fit reads in error moves the weights.
    X[gaps, :] .*= 8
    B = 0.01 .* randn(StableRNG(8), 40)
    B[gaps] .= NaN
    ts = Date(2024, 1, 1) .+ Day.(0:39)
    rd = ReturnsResult(; nx = nx, X = X, ts = ts, nb = ["m"], B = B)
    function stepped(pipe, rd; by = 7)
        for i in Iterators.partition(1:size(rd.X, 1), by)
            pipe = po.partial_fit!(pipe, po.port_opt_view(rd, i, :))
        end
        return pipe
    end
    solver(name, kw...) = Solver(; name = name, solver = Clarabel.Optimizer,
                                 settings = Dict("verbose" => false, kw...))
    pex = EmpiricalPrior(; x_src = ExcessSource())
    # The block of the finaliser reads a prior of the excess returns, so the group drops the gaps.
    wf(pe = pex) = JuMPWeightFinaliser(; slv = solver(:good), pe = pe,
                                       tr = TrackingError(;
                                                          tr = WeightsTracking(;
                                                                               w = fill(0.2,
                                                                                        5)),
                                                          err = 0.5))
    fails = JuMPOptimiser(; slv = solver(:bad, "max_iter" => 1), pe = pex)
    eg = OnlinePortfolioSelection(; rule = ExponentiatedGradient())
    iv = InverseVolatility()
    sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = 3))
    parts = [eg, iv, BestConstantRebalancedPortfolio()]
    owners = [w -> Blend(; members = parts, wf = w),
              w -> Blend(;
                         members = [Blend(; members = [eg, iv]),
                                    PreviousWeights(; fb = iv)], wf = w),
              w -> BestConstantRebalancedPortfolio(; wf = w), w -> EqualWeighted(; wf = w),
              _ -> MeanRisk(; opt = fails, fb = BestConstantRebalancedPortfolio()),
              _ -> MeanRisk(; opt = fails, fb = iv),
              _ -> MeanRisk(; opt = fails, fb = Blend(; members = [eg, iv])),
              _ -> MeanRisk(; opt = fails,
                            fb = PreviousWeights(; fb = Blend(; members = [eg, iv])))]
    for owner in owners, steps in (o -> (o,), o -> (sel, o))
        pipe = Pipeline(; steps = steps(owner(wf())))
        @test last(po.pipeline_gap_sources(pipe.steps)) === ExcessSource()
        off = fit(pipe, rd)
        for by in (1, 7)
            on = fit(stepped(pipe, rd; by = by))
            @test on.ctx.opt.w ≈ off.ctx.opt.w rtol = 1e-6
            # The other steps read every row.
            @test on.ctx.returns.X == off.ctx.returns.X
            @test isequal(on.ctx.returns.B, off.ctx.returns.B)
        end
        # The chain of the answer names each failed attempt, as in batch.
        on = fit(stepped(pipe, rd))
        @test isnothing(on.ctx.opt.fb) == isnothing(off.ctx.opt.fb)
        @test isnothing(off.ctx.opt.fb) || length(on.ctx.opt.fb) == length(off.ctx.opt.fb)
    end
    # A prior that the finaliser folds reads the same rows, and `Online` of the whole `Blend`
    # keeps the rows that it fits again.
    off = fit(Pipeline(; steps = (sel, first(owners)(wf()))), rd)
    for blend in (first(owners)(wf(po.Online(pex))), po.Online(first(owners)(wf())))
        pipe = po.update_online_estimator(Pipeline(; steps = (sel, blend)))
        @test fit(stepped(pipe, rd)).ctx.opt.w ≈ off.ctx.opt.w rtol = 1e-6
    end
    # Rows of gaps alone leave no observation, and the next block with one goes on.
    excess = OnlinePortfolioSelection(; rule = NewtonStep(), x_src = ExcessSource())
    none = ReturnsResult(; nx = nx, X = X[1:3, :], ts = ts[1:3], nb = ["m"],
                         B = fill(NaN, 3))
    late = ReturnsResult(; nx = nx, X = X, ts = ts, nb = ["m"], B = [fill(NaN, 3); B[4:40]])
    for opt in (excess, first(owners)(wf()), InverseVolatility(; pe = pex))
        pipe = Pipeline(; steps = (opt,))
        @test_throws "every observation has a gap" fit(pipe, none)
        @test_throws "every observation has a gap" fit(stepped(pipe, none))
        @test fit(stepped(pipe, late; by = 3)).ctx.opt.w ≈ fit(pipe, late).ctx.opt.w rtol = 1e-6
    end
end

# The state of an exponentially weighted moment had no view, so a prior read the moments of the
# whole universe beside the returns of the assets that a selection keeps.
@testset "A selection before an exponentially weighted moment (#3219)" begin
    using Test, PortfolioOptimisers, StableRNGs, Dates
    po = PortfolioOptimisers
    X = 0.01 .* randn(StableRNG(11), 60, 5)
    X[1:10, 2] .= NaN
    X[30, 4] = NaN
    rd = ReturnsResult(; nx = ["a", "b", "c", "d", "e"], X = X,
                       ts = Date(2024, 1, 1) .+ Day.(0:59),
                       pnl = AssetPanel(; amsk = trues(60, 5), emsk = trues(60, 5)))
    me = ExpWeightedExpectedReturns(; min_obs = 10)
    ce = PortfolioOptimisersCovariance(; ce = ExpWeightedCovariance(; min_obs = 10))
    sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = 3))
    for pe in (EmpiricalPrior(; me = me), EmpiricalPrior(; ce = ce),
               EmpiricalPrior(; me = me, ce = ce)),
        steps in ((sel, pe, InverseVolatility()), (sel, InverseVolatility(; pe = pe)))

        pipe = Pipeline(; steps = steps)
        on = pipe
        for i in Iterators.partition(1:60, 20)
            on = po.partial_fit!(on, po.port_opt_view(rd, i, :))
        end
        on, off = fit(on), fit(pipe, rd)
        @test on.ctx.returns.nx == off.ctx.returns.nx
        @test on.ctx.opt.w ≈ off.ctx.opt.w rtol = 1e-10
    end
end

# The fold loop read the weights of the last fold on the assets that the fold selected, and
# handed them on as weights over the input universe. Each step then sliced them at positions
# in the input universe, so a selection that moves gave a wrong weight or a `BoundsError`.
@testset "A moving selection reads the previous weights by name (#3303)" begin
    using Test, PortfolioOptimisers, Clarabel, Dates, TimeSeries, StableRNGs
    po = PortfolioOptimisers
    nx = ["a", "b", "c", "d"]
    # Blocks of ten rows. The selector keeps the two assets of the block with the least risk.
    block(v) = [v[j] * (-1)^(t ÷ j) for t in 1:10, j in 1:4]
    ac, ab = block([0.01, 0.05, 0.02, 0.05]), block([0.01, 0.02, 0.05, 0.05])
    bd = block([0.05, 0.02, 0.05, 0.01])
    function carrier(blocks...)
        X = vcat(blocks...)
        return ReturnsResult(; nx = nx, X = X, ts = Date(2024, 1, 1) .+ Day.(1:size(X, 1)))
    end
    sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = 2))
    wf(; kw...) = IndexWalkForward(10, 10; kw...)
    on(; kw...) = OnlineIndexWalkForward(10, 10; kw...)
    pipe_of(opt) = Pipeline(; steps = (sel, opt))
    hold = PreviousWeights(; fb = InverseVolatility())
    universes(r) = [collect(p.rd.nx) for p in r.pred]
    targets(r) = [collect(p.res.w) for p in r.pred]
    solved(r) = [isa(p.res.retcode, OptimisationSuccess) for p in r.pred]
    w1 = optimise(InverseVolatility(), po.port_opt_view(carrier(ac), [1, 3])).w

    @testset "An asset that leaves stays in cash, and an empty book goes to the fallback" begin
        r = cross_val_predict(pipe_of(hold), carrier(ac, ab, ab), wf())
        @test universes(r) == [["a", "c"], ["a", "b"]]
        @test targets(r) == [w1, [w1[1], 0]]
        r = cross_val_predict(pipe_of(hold), carrier(ac, bd, bd), wf())
        @test universes(r) == [["a", "c"], ["b", "d"]]
        @test targets(r)[2] ==
              optimise(InverseVolatility(), po.port_opt_view(carrier(bd), [2, 4])).w
        # With no fallback the fit fails, and the failure names the cause.
        alone = pipe_of(PreviousWeights(; w = fill(0.25, 4)))
        r = cross_val_predict(alone, carrier(ac, bd, bd), wf())
        @test targets(r)[1] == [0.25, 0.25]
        @test solved(r) == [true, false]
        @test occursin("has nothing to hold", r.pred[2].res.retcode.res)
        @test all(isnan, r.pred[2].res.w)
        # A book of cash alone is a book, so the head holds it.
        cash = PreviousWeights(; w = zeros(4), fb = InverseVolatility())
        r = cross_val_predict(pipe_of(cash), carrier(ac, bd, bd), wf())
        @test solved(r) == [true, true]
        @test targets(r) == [zeros(2), zeros(2)]
    end

    @testset "An asset that comes back was sold" begin
        r = cross_val_predict(pipe_of(hold), carrier(ac, ab, ac, ac), wf())
        @test universes(r) == [["a", "c"], ["a", "b"], ["a", "c"]]
        @test targets(r) == [w1, [w1[1], 0], [w1[1], 0]]
    end

    @testset "Batch and online agree, and so does Online(pipe)" begin
        # Each block has more rows of the new regime, so the expanding window moves too.
        for last in ((ab, ab, ab), (bd, bd, bd))
            rd = carrier(ac, last...)
            for opt in (hold,
                        InverseVolatility(;
                                          fees = Fees(;
                                                      tn = Turnover(; w = fill(0.25, 4), val = 0.01))),
                        Blend(; members = [hold, EqualWeighted()], fb = hold))
                off = cross_val_predict(pipe_of(opt), rd, wf(; expand_train = true))
                @test length(unique(universes(off))) > 1
                for pipe in (pipe_of(opt), Online(pipe_of(opt)))
                    r = cross_val_predict(pipe, rd, on())
                    @test universes(r) == universes(off)
                    @test all(isapprox.(targets(r), targets(off); rtol = 1e-10))
                    @test all(isapprox(p.rd.X, q.rd.X; rtol = 1e-10)
                              for (p, q) in zip(r.pred, off.pred))
                end
            end
        end
    end

    @testset "An owner whose group drops the gaps of a benchmark reads the same book" begin
        rd0 = carrier(ac, bd, bd, bd, bd, bd)
        B = vec(sum(rd0.X; dims = 2)) ./ 8
        B[[4, 15, 30, 41]] .= NaN
        rd = ReturnsResult(; nx = nx, X = rd0.X, ts = rd0.ts, nb = ["m"], B = B)
        slv(kw...) = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                            settings = Dict("verbose" => false, kw...))
        pex = EmpiricalPrior(; x_src = ExcessSource())
        fees = Fees(; tn = Turnover(; w = fill(0.25, 4), val = 0.01))
        fails = MeanRisk(; opt = JuMPOptimiser(; slv = slv("max_iter" => 1), pe = pex),
                         fb = PreviousWeights(; fees = fees, fb = InverseVolatility()))
        tr = TrackingError(; tr = WeightsTracking(; w = fill(0.25, 4)), err = 2.0)
        blend = Blend(; members = [hold, EqualWeighted()], fees = fees,
                      wf = JuMPWeightFinaliser(; slv = slv(), pe = pex, tr = tr))
        for opt in (fails, blend)
            pipe = pipe_of(opt)
            @test last(po.pipeline_gap_sources(pipe.steps)) === ExcessSource()
            off = cross_val_predict(pipe, rd, wf(; expand_train = true))
            @test length(unique(universes(off))) == 3
            r = cross_val_predict(pipe, rd, on())
            @test all(isapprox.(targets(r), targets(off); rtol = 1e-6))
            @test all(isapprox(p.rd.X, q.rd.X; rtol = 1e-6)
                      for (p, q) in zip(r.pred, off.pred))
            opt === fails || continue
            # Each fold holds the book of the last one by name, or starts again.
            for (p, q) in zip(r.pred, r.pred[2:end])
                book = Dict(zip(p.rd.nx, p.res.w))
                kept = [get(book, n, 0.0) for n in q.rd.nx]
                @test all(iszero, kept) ? sum(q.res.w) ≈ 1 : q.res.w == kept
            end
        end
    end

    @testset "Each reader of the previous weights gets them over the input universe" begin
        rd = carrier(ac, ab, ab)
        placed = [w1[1], 0, w1[2], 0]
        seen = Any[]
        bounds = ctx -> (push!(seen, ctx.w_prev); WeightBounds(; lb = 0.0, ub = 1.0))
        fees = Fees(; tn = Turnover(; w = fill(0.25, 4), val = 0.01))
        opt = InverseVolatility(; fees = fees,
                                wb = TimeDependent(PreviousWeightsFunction(bounds)))
        r = cross_val_predict(pipe_of(opt), rd, wf())
        @test seen[1] === nothing && seen[2] == placed
        @test [collect(p.res.fees.tn.w) for p in r.pred] == [[0.25, 0.25], [w1[1], 0]]
        # A `Blend` of Pipelines after a selection views each member itself.
        r = cross_val_predict(pipe_of(Blend(; members = [hold, hold])), rd, wf())
        @test targets(r)[2] ≈ [w1[1], 0] rtol = 1e-14
        # Price data names its assets in the price matrix.
        P = 100 .* cumprod(vcat(ones(1, 4), 1 .+ rd.X); dims = 1)
        pr = PricesResult(; X = TimeArray(Date(2024, 1, 1) .+ Day.(0:30), P, nx))
        r = cross_val_predict(Pipeline(; steps = (PricesToReturns(), sel, hold)), pr,
                              IndexWalkForward(11, 10))
        @test universes(r) == [["a", "c"], ["a", "b"]]
        @test targets(r)[2] == [targets(r)[1][1], 0]
        # The paths of a resampling scheme hold their own assets.
        r = cross_val_predict(pipe_of(hold), carrier(ac, ab, bd, ac, ac),
                              MultipleRandomised(wf(); subset_size = 3, n_subsets = 3,
                                                 seed = 7))
        for path in r.pred, (p, q) in zip(path.pred, path.pred[2:end])
            book = Dict(zip(p.rd.nx, p.res.w))
            kept = [get(book, n, 0.0) for n in q.rd.nx]
            @test all(iszero, kept) ? sum(q.res.w) ≈ 1 : q.res.w == kept
        end
    end

    @testset "A fold that fails under a drift holds what remains" begin
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false))
        # Two assets with a cap of 0.1 cannot hold a budget of one.
        wb = TimeDependent([WeightBounds(; lb = 0.0, ub = u) for u in (1.0, 0.1, 1.0)])
        fees = Fees(; tn = Turnover(; w = fill(0.25, 4), val = 1e-5))
        opt = pipe_of(MeanRisk(; opt = JuMPOptimiser(; slv = slv, wb = wb, fees = fees)))
        drift = (; wd = SelfFinancingDrift())
        for (blocks, cv) in
            (((ac, ab, ac, ac), wf(; drift...)), ((ac, ab, ab, ab), on(; drift...)))
            r = cross_val_predict(opt, carrier(blocks...), cv)
            @test solved(r) == [true, false, true]
            held = [Dict(zip(p.rd.nx, p.hw.w)) for p in r.pred]
            kept = intersect(r.pred[1].rd.nx, r.pred[2].rd.nx)
            @test all(iszero(held[2][n]) for n in setdiff(r.pred[2].rd.nx, kept))
            @test any(held[2][n] > 0 for n in kept)
            @test collect(r.pred[3].res.fees.tn.w) ≈
                  [get(held[2], n, 0.0) for n in r.pred[3].rd.nx] rtol = 1e-12
        end
    end

    @testset "A resumed run and a step schedule read the same book" begin
        rd = carrier(ac, ab, ab, ab, ab)
        full = cross_val_predict(pipe_of(hold), rd, on())
        @test length(unique(universes(full))) > 1
        old = cross_val_predict(pipe_of(hold), carrier(ac, ab, ab), on())
        new = cross_val_predict(Resume(old), rd, on())
        @test universes(new) == universes(full)[3:4]
        @test targets(new) == targets(full)[3:4]
        # A schedule in the fallback steps with the head.
        step = PreviousWeights(; fb = TimeDependent([InverseVolatility() for _ in 1:4]))
        r = cross_val_predict(pipe_of(step), rd, on())
        @test isa(r.opt, po.ScheduledOnlineEstimator)
        @test universes(r) == universes(full)
        @test all(isapprox.(targets(r), targets(full); rtol = 1e-12))
    end

    @testset "The placement and the view of the weights" begin
        rd = carrier(ac)
        # An asset that the optimiser could not invest in has no name in the prediction.
        X = copy(rd.X)
        X[:, 3] .= NaN
        rdg = po.port_opt_view(ReturnsResult(; nx = nx, X = X), [4, 3, 1])
        prev = predict(optimise(EqualWeighted(), rdg), rdg)
        @test prev.res.w == [0.5, 0, 0.5]
        place(est, w) = po.place_fold_weights(est, rd, prev, w)
        pipe = pipe_of(hold)
        @test place(pipe, prev.res.w) == [0.5, 0, 0, 0.5]
        @test place(pipe, [[0.2, 0, 0.8], [0.6, 0, 0.4]]) ==
              [[0.8, 0, 0, 0.2], [0.4, 0, 0, 0.6]]
        # An optimiser keeps the universe, so it gets the same vector.
        @test place(hold, prev.res.w) === prev.res.w
        @test isnothing(place(pipe, nothing))
        @test_throws DimensionMismatch po.scatter_weights([0.5, 0.5], [1], 3)
        # `predict` takes the previous weights over the assets of its window.
        res = fit(pipe_of(PreviousWeights(; w = [0, 0.5, 0, 0.5])), rd)
        @test isa(res.ctx.opt.retcode, OptimisationFailure)
        for data in (rd, po.port_opt_view(rd, 1:10, :))
            pred = predict(res, data; wd = SelfFinancingDrift(),
                           w_prev = [0.4, 0.3, 0.2, 0.1])
            @test pred.hw.w ≈
                  po.held_weights_result(SelfFinancingDrift(), [0.4, 0.2], rd.X[:, [1, 3]],
                                         false, nothing)[1].w
        end
        @test_throws DimensionMismatch predict(res, rd; w_prev = [0.4, 0.2])
        @test po.kept_weights(rd, prev.rd, [[1.0, 2, 3, 4], [5.0, 6, 7, 8]]) ==
              [[4, 1], [8, 5]]
        @test po.kept_weights(rd, rd, [0.4, 0.2]) == [0.4, 0.2]
    end

    @testset "Only the cut of a selection takes the whole book away" begin
        w = [0.5, 0, 0.5, 0]
        pw = PreviousWeights(; w = w)
        cut(x, i) = po.port_opt_view(x, po.SurvivorIndex(i))
        @test cut(pw, [1, 2]).w == [0.5, 0]
        gone = cut(pw, [2, 4])
        @test gone.w === po.NoAssetRemains() && cut(gone, [1]).w === gone.w
        @test po.port_opt_view(gone, [1]).w === gone.w
        # A cluster or a subset slices, also where the book holds nothing.
        @test po.port_opt_view(pw, [2, 4]).w == [0, 0]
        @test isnothing(cut(PreviousWeights(), [2, 4]).w)
        @test cut(PreviousWeights(; w = zeros(4)), [2, 4]).w == [0, 0]
        # New weights fill the head again.
        @test po.factory(gone, [0.5, 0.5]).w == [0.5, 0.5]
        res = optimise(gone)
        @test isa(res.retcode, OptimisationFailure) && isnothing(res.w)
        @test occursin("selection step", res.retcode.res)
        @test occursin("`w` is `nothing`", optimise(PreviousWeights()).retcode.res)
        i = po.SurvivorIndex([3, 1])
        @test i == [3, 1] && view(w, i) == [0.5, 0.5] && isa(i[[2]], Vector{Int})
        @test po.selection_index(i) === i.idx && po.inner_index(i) === i
    end

    @testset "What a solver leaves near zero is no holding" begin
        # The selector keeps assets 1 and 3, and the book is asset 2 but for the rest of a solver.
        rd = carrier(ac)
        fitted(w; kw...) = fit(pipe_of(PreviousWeights(; w = w, kw...)), rd).ctx.opt
        iv = InverseVolatility()
        dust = [2.4e-7, 1.0, 2.1e-7, 0.0]
        @test isa(fitted(dust).retcode, OptimisationFailure)
        res = fitted(dust; fb = iv)
        @test res.w ≈ w1 rtol = 1e-14
        # The field states the share, and zero means an exact zero.
        @test fitted(dust; tol = 0, fb = iv).w == dust[[1, 3]]
        @test fitted([0.01, 0.99, 0, 0]; fb = iv).w == [0.01, 0]
        @test fitted([0.01, 0.99, 0, 0]; tol = 0.02, fb = iv).w ≈ w1
        # The share is of the gross weight, and the sum of the rest counts.
        @test fitted([-0.3, 1.0, 0.3, 0]; fb = iv).w == [-0.3, 0.3]
        @test_throws DomainError PreviousWeights(; tol = 1)
        @test_throws DomainError PreviousWeights(; tol = -0.1)
        pw = PreviousWeights(; w = dust, tol = 0.5)
        @test po.factory(pw, dust).tol == 0.5
        @test po.port_opt_view(pw, po.SurvivorIndex([2])).tol == 0.5
        # With no number the type of the weights gives the share, and an exact type gives zero.
        keeps(w) = isa(po.port_opt_view(PreviousWeights(; w = w), po.SurvivorIndex([1])).w,
                       AbstractVector)
        for (T, val) in ((Float64, 2.0^-13), (Float32, sqrt(eps(Float32))))
            tol = po.holding_tolerance(T)
            @test isa(tol, T) && tol == val
            @test !keeps(T[tol / 2, 1]) && keeps(T[2tol, 1])
        end
        @test keeps([1 // 10^12, 1 // 1]) && !keeps([0 // 1, 1 // 1]) && !keeps([0, 1])
        # A cluster slices, whatever the share.
        @test po.port_opt_view(pw, [1, 3]).w == dust[[1, 3]]
    end

    @testset "The head as the fallback of another optimiser, and inside a meta-optimiser" begin
        slv = Solver(; name = :none, solver = nothing)
        bad(fb) = MeanRisk(; opt = JuMPOptimiser(; slv = slv), fb = fb)
        rd = carrier(ac, bd, bd, bd)
        alone = PreviousWeights(; w = fill(0.25, 4))
        for cv in (wf(), wf(; expand_train = true), on())
            r = cross_val_predict(pipe_of(bad(alone)), rd, cv)
            @test solved(r) == solved(cross_val_predict(pipe_of(alone), rd, cv))
            @test solved(r)[1] && !all(solved(r))
            r = cross_val_predict(pipe_of(bad(hold)), rd, cv)
            @test all(isapprox.(targets(r),
                                targets(cross_val_predict(pipe_of(hold), rd, cv));
                                rtol = 1e-12))
        end
        # A head with no weights and no fallback fails its first fold, online as in batch.
        for est in (PreviousWeights(), Pipeline(; steps = (PreviousWeights(),))),
            cv in (wf(; expand_train = true), on())

            r = cross_val_predict(est, rd, cv)
            @test !any(solved(r)) && all(w -> length(w) == 4 && all(isnan, w), targets(r))
        end
        # Two clusters of two assets each. The book holds the assets of one of them.
        X = randn(StableRNG(5), 60, 1) .* [1 1 0 0] .+
            randn(StableRNG(6), 60, 1) .* [0 0 1 1] .+ 0.1 .* randn(StableRNG(7), 60, 4)
        rdc = ReturnsResult(; nx = nx, X = 0.01 .* X)
        nco(w, fb = nothing) = NestedClustered(; opti = bad(PreviousWeights(; w = w)),
                                               opto = EqualWeighted(), fb = fb)
        res = optimise(nco([0.5, 0.5, 0, 0]), rdc)
        @test isa(res.retcode, OptimisationSuccess)
        @test sort([r.w for r in res.resi]) == [[0, 0], [0.5, 0.5]]
        @test res.w == [0.25, 0.25, 0, 0]
        # After a selection the same holds while one held asset remains. With none, each
        # cluster fails, and so does the whole.
        all4 = ScoreSelector(; score = SCM(), rule = RankRule(; best = 4))
        X5 = hcat(rdc.X, 5 .* rdc.X[:, 1])
        rd5 = ReturnsResult(; nx = [nx; "e"], X = X5)
        inside(w, fb = nothing) = fit(Pipeline(; steps = (all4, nco(w, fb))), rd5).ctx
        @test inside([0.5, 0, 0, 0, 0.5]).returns.nx == nx
        @test inside([0.5, 0.5, 0, 0, 0]).opt.w == res.w
        none = inside([0, 0, 0, 0, 1.0]).opt
        @test isa(none.retcode, OptimisationFailure)
        @test all(isa(r.retcode, OptimisationFailure) for r in none.resi)
        @test inside([0, 0, 0, 0, 1.0], EqualWeighted()).opt.w == fill(0.25, 4)
    end
end

# A selector left out an asset that the book held, and the rates of the fee left with the
# column of the asset. So the sale was free, where the optimiser pays for the same trade.
@testset "The sale of an asset that a selection leaves out is charged (#3303)" begin
    using Test, PortfolioOptimisers, Clarabel, Dates, TimeSeries, StableRNGs, JuMP
    po = PortfolioOptimisers
    nx = ["A$i" for i in 1:6]
    X = 0.01 .* randn(StableRNG(3), 120, 6) .* [1 4 1.2 0.8 5 1.5] .+ 0.001
    rd = ReturnsResult(; nx = nx, X = X, ts = Date(2024, 1, 1) .+ Day.(1:120))
    sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = 4))
    kept, left = [1, 3, 4, 6], [2, 5]
    @test fit(Pipeline(; steps = (sel, EqualWeighted())), rd).ctx.returns.nx == nx[kept]
    # The twin leaves the same assets to the Investable Mask.
    Xg = copy(X)
    Xg[:, left] .= NaN
    rdg = ReturnsResult(; nx = nx, X = Xg, ts = rd.ts)
    w = fill(1 / 6, 6)
    v = collect(1:6) ./ 1000
    fees = Fees(; lq = Turnover(; w = w, val = v), flq = Turnover(; w = w, val = 10v))
    names = FeesEstimator(;
                          lq = TurnoverEstimator(; w = w, val = Dict(zip(nx, v)),
                                                 dval = 0.0),
                          flq = TurnoverEstimator(; w = w, val = Dict(zip(nx, 10v)),
                                                  dval = 0.0))
    sets = UniverseSets(; dict = Dict("nx" => nx))
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    jopt(; kw...) = JuMPOptimiser(; slv = slv, kw...)
    hopt = HierarchicalOptimiser(; fees = fees)
    iv = InverseVolatility()
    charge = sum((v .* w)[left])
    one_off = sum(10v[left])

    @testset "Each optimiser charges it as an asset off the mask" begin
        opts = (InverseVolatility(; fees = fees), EqualWeighted(; fees = fees),
                InverseVolatility(; fees = names, sets = sets),
                MeanRisk(; obj = MaximumRatio(), opt = jopt(; fees = fees)),
                MeanRisk(; opt = jopt(; fees = names, sets = sets)),
                HierarchicalRiskParity(; opt = hopt),
                HierarchicalEqualRiskContribution(; opt = hopt),
                SchurComplementHierarchicalRiskParity(; opt = hopt),
                NestedClustered(; opti = iv, opto = iv, fees = fees),
                Stacking(; opti = [iv, EqualWeighted()], opto = EqualWeighted(),
                         fees = fees),
                SubsetResampling(; opt = iv, fees = fees, subset_size = 2, n_subsets = 3,
                                 seed = 5))
        for opt in opts
            off = optimise(opt, rdg)
            res = fit(Pipeline(; steps = (sel, opt)), rd).ctx.opt
            @test isa(res.retcode, OptimisationSuccess)
            @test res.w ≈ off.w[kept] rtol = 1e-6
            @test isnothing(res.fees.lq) && isnothing(res.fees.flq)
            @test collect(res.fees.exits.lq.w) == w[left]
            @test collect(res.fees.exits.flq.val) == 10v[left]
            @test po.calc_periodic_fees(res.w, res.fees) ≈ charge rtol = 1e-12
            @test po.calc_one_off_fees(res.w, res.fees) ≈ one_off rtol = 1e-12
            @test predict(res, po.port_opt_view(rd, kept)).rd.X ≈ predict(off, rdg).rd.X rtol = 1e-6
        end
        # The model of a head prices the exit, and so does an answer of the fallback.
        fb = InverseVolatility(; fees = fees)
        bad = MeanRisk(; opt = jopt(; wb = WeightBounds(; lb = 0.0, ub = 0.1)), fb = fb)
        res = fit(Pipeline(; steps = (sel, bad)), rd).ctx.opt
        @test isa(res.retcode, OptimisationSuccess)
        @test po.calc_periodic_fees(res.w, res.fees) ≈ charge
    end

    @testset "An optimiser with no reduction at the mask charges it too" begin
        ops = OnlinePortfolioSelection(; rule = ExponentiatedGradient(), fees = fees)
        nested = Pipeline(;
                          steps = (ScoreSelector(; score = SCM(),
                                                 rule = RankRule(; best = 2)),
                                   InverseVolatility(; fees = fees)))
        bl = Blend(; members = [nested, iv], fees = fees)
        for opt in (ops, PreviousWeights(; w = w, fees = fees), bl)
            res = fit(Pipeline(; steps = (sel, opt)), rd).ctx.opt
            @test po.calc_periodic_fees(res.w, res.fees) ≈ charge
        end
        # The member selects again, so it sells the assets of both selections.
        res = fit(Pipeline(; steps = (sel, bl)), rd).ctx.opt.res[1]
        sold = setdiff(1:6, indexin(res.ctx.returns.nx, nx))
        @test length(sold) == 4
        @test po.calc_periodic_fees(res.ctx.opt.w, res.ctx.opt.fees) ≈ sum((v .* w)[sold])
        # A schedule that no fold resolves gives its default.
        opt = InverseVolatility(; fees = TimeDependent([fees]; default = fees))
        res = fit(Pipeline(; steps = (sel, opt)), rd).ctx.opt
        @test po.calc_periodic_fees(res.w, res.fees) ≈ charge
    end

    @testset "With no liquidation rate the sale pays the turnover rate" begin
        # Three assets with a third each, and a selector that leaves the last one out.
        third = fill(1 / 3, 3)
        rd3 = ReturnsResult(; nx = nx[1:3], X = X[:, 1:3] .* [1 1 9])
        two = ScoreSelector(; score = SCM(), rule = RankRule(; best = 2))
        # The twin keeps the asset, and the optimiser sets it to zero.
        cap = WeightBounds(; lb = 0.0, ub = [1.0, 1.0, 0.0])
        for (val, rate) in ((1e-3, 1e-3), ([2e-3, 3e-3, 1e-3], 1e-3))
            tn = Turnover(; w = third, val = val)
            f = Fees(; tn = tn)
            for opt in (wb -> InverseVolatility(; fees = f, wb = wb),
                        wb -> MeanRisk(; obj = MaximumUtility(),
                                       opt = jopt(; fees = f, wb = wb,
                                                  tn = Turnover(; w = third, val = 0.5))))
                res = fit(Pipeline(;
                                   steps = (two, opt(WeightBounds(; lb = 0.0, ub = 1.0)))),
                          rd3).ctx.opt
                twin = optimise(opt(cap), rd3)
                @test res.w ≈ twin.w[1:2] rtol = 1e-5
                @test collect(res.fees.exits.lq.w) == [1 / 3]
                @test po.calc_liquidation_fees(res.fees.exits) ≈ rate / 3 rtol = 1e-12
                @test rate / 3 ≈ 3.33e-4 rtol = 2e-3
                @test po.calc_periodic_fees(res.w, res.fees) ≈
                      po.calc_periodic_fees(twin.w, twin.fees) rtol = 1e-5
                @test predict(res, po.port_opt_view(rd3, 1:2)).rd.X ≈
                      predict(twin, rd3).rd.X rtol = 1e-5
                if isa(res, po.MeanRiskResult)
                    @test value(res.model[:fees]) ≈ value(twin.model[:fees]) rtol = 1e-4
                end
            end
            # No turnover bound limits the sale: a bound of zero holds the other two.
            hold0 = jopt(; fees = f, bgt = nothing, tn = Turnover(; w = third, val = 0.0))
            res = fit(Pipeline(; steps = (two, MeanRisk(; opt = hold0))), rd3).ctx.opt
            @test res.w ≈ third[1:2] rtol = 1e-6
            @test po.calc_periodic_fees(res.w, res.fees) ≈ rate / 3 rtol = 1e-6
        end
        # The names of a rate resolve over the input universe.
        named = FeesEstimator(;
                              tn = TurnoverEstimator(; w = third, val = Dict("A3" => 1e-3),
                                                     dval = 0.0))
        opt = InverseVolatility(; fees = named,
                                sets = UniverseSets(; dict = Dict("nx" => nx[1:3])))
        res = fit(Pipeline(; steps = (two, opt)), rd3).ctx.opt
        @test po.calc_periodic_fees(res.w, res.fees) ≈ 1e-3 / 3 rtol = 1e-12
        # `lq` and `flq` take the place of `tn` where they are stated.
        sale(; kw...) =
            let fe = Fees(; tn = Turnover(; w = third, val = 1e-3), kw...)
                r = fit(Pipeline(; steps = (two, InverseVolatility(; fees = fe))), rd3).ctx.opt
                (po.calc_liquidation_fees(r.fees.exits),
                 po.calc_fixed_liquidation_fees(r.fees.exits, r.fees.tol))
            end
        lq, flq = Turnover(; w = third, val = 0.03), Turnover(; w = third, val = 0.2)
        @test all(sale(; lq = lq) .≈ (0.01, 0))
        @test all(sale(; flq = flq) .≈ (1e-3 / 3, 0.2))
        @test all(sale(; lq = lq, flq = flq) .≈ (0.01, 0.2))
    end

    @testset "An asset that a step drops because it delisted keeps its own rule" begin
        # Asset 1 delists, so the selector leaves it out with assets 2 and 5 or 4 and 6.
        Xd = copy(X)
        Xd[100:120, 1] .= NaN
        rdd = ReturnsResult(; nx = nx, X = Xd, ts = rd.ts)
        # A mask says the same of an asset whose last price is stale.
        Xs = copy(X)
        Xs[100:120, 1] .= 0
        active = trues(size(X))
        active[100:120, 1] .= false
        rds = ReturnsResult(; nx = nx, X = Xs, ts = rd.ts,
                            pnl = AssetPanel(; amsk = active, emsk = active))
        P = 100 .* cumprod(vcat(ones(1, 6), 1 .+ X); dims = 1)
        P[100:121, 1] .= NaN
        prd = PricesResult(; X = TimeArray(Date(2024, 1, 1) .+ Day.(0:120), P, nx))
        for (data, first_step) in ((rdd, ()), (rds, ()), (prd, (PricesToReturns(),)))
            paid(f) = fit(Pipeline(;
                                   steps = (first_step..., sel,
                                            InverseVolatility(; fees = f))), data).ctx
            ctx = paid(Fees(; tn = Turnover(; w = w, val = v)))
            out = setdiff(1:6, indexin(ctx.returns.nx, nx))
            @test 1 in out && length(out) == 2
            other = only(setdiff(out, 1))
            @test collect(ctx.opt.fees.exits.lq.val) == [v[other]]
            # A stated rate charges each of them one time.
            both = paid(Fees(; tn = Turnover(; w = w, val = v),
                             lq = Turnover(; w = w, val = 2v))).opt
            @test collect(both.fees.exits.lq.val) == 2v[out]
            @test isnothing(both.fees.lq)
        end
        # Only the delisted asset is left out, so the turnover rate charges no sale.
        five = ScoreSelector(; score = SCM(), rule = RankRule(; best = 5))
        opt = InverseVolatility(; fees = Fees(; tn = Turnover(; w = w, val = v)))
        @test isnothing(fit(Pipeline(; steps = (five, opt)), rdd).ctx.opt.fees.exits)
        @test po.trading_assets(rdd, [1, 2]) == [2] &&
              isempty(po.trading_assets(rdd, Int[]))
        # A member that starts from prices keeps its universe, so it sells nothing here.
        own = Pipeline(; steps = (PricesToReturns(), opt))
        bl = Blend(; members = [own, iv])
        pr = PricesResult(;
                          X = TimeArray(Date(2024, 1, 1) .+ Day.(0:120),
                                        100 .* cumprod(vcat(ones(1, 6), 1 .+ X); dims = 1),
                                        nx))
        res = fit(Pipeline(; steps = (PricesToReturns(), sel, bl)), pr).ctx.opt.res[1].ctx.opt
        @test length(res.w) == 6 && isnothing(res.fees.exits)
    end

    @testset "The folds charge the book that the last fold held" begin
        ts = rd.ts
        # In the second half of the rows, asset 1 is the one with much risk, and not asset 2.
        Xm = vcat(X[1:60, :], X[1:60, :] .* [8 1 / 4 1 1 1 1])
        rdm = ReturnsResult(; nx = nx, X = Xm, ts = ts)
        zs, own = zeros(6), collect(1:6) ./ 21
        tn(val; w = zs, kw...) = Turnover(; w = w, val = val, kw...)
        # Each fee, the rate of the sale, the rate of the trades, and the stated book.
        fees_of = ((Fees(; lq = tn(v)), v, 0v, nothing),
                   (Fees(; tn = tn(1e-3)), fill(1e-3, 6), fill(1e-3, 6), nothing),
                   (Fees(; tn = tn(v)), v, v, nothing),
                   (Fees(; tn = tn(v), lq = tn(3v)), 3v, v, nothing),
                   (Fees(; tn = tn(v; w = own, fixed = true)), v, v, own))
        pos(r) = Int.(indexin(r.rd.nx, nx))
        for kw in ((;), (; wd = SelfFinancingDrift())),
            (cv, wrap) in ((IndexWalkForward(30, 30; kw...), identity),
                           (OnlineIndexWalkForward(30, 30; kw...), identity),
                           (OnlineIndexWalkForward(30, 30; kw...), Online))

            pipe(f) = wrap(Pipeline(; steps = (sel, InverseVolatility(; fees = f))))
            free = cross_val_predict(pipe(nothing), rdm, cv)
            @test length(unique(collect(p.rd.nx) for p in free.pred)) > 1
            for (f, sale, trade, book) in fees_of
                paid = cross_val_predict(pipe(f), rdm, cv)
                for i in 2:length(paid.pred)
                    p, q = paid.pred[i - 1], paid.pred[i]
                    prev = zeros(6)
                    prev[pos(p)] = isempty(kw) ? p.res.w : p.hw.w
                    prev = something(book, prev)
                    out = setdiff(1:6, pos(q))
                    cost = sum(sale[out] .* prev[out]) +
                           sum(trade[pos(q)] .* abs.(q.res.w .- prev[pos(q)]))
                    dq = free.pred[i].rd.X .- q.rd.X
                    @test isempty(kw) ? dq ≈ fill(cost, length(dq)) : first(dq) ≈ cost
                end
            end
        end
    end

    @testset "A fee with no liquidation rate is the same object, and the parts of the verb" begin
        out = po.LeftOutAssets(rd, kept, rd.X)
        @test out.all == left == out.trading
        # A cut that orders the assets again leaves none out.
        none = po.LeftOutAssets(rd, 6:-1:1, rd.X)
        full = InverseVolatility(; fees = fees)
        @test po.state_selection_exits(full, none) === full
        pipe = Pipeline(;
                        steps = (sel,
                                 Blend(;
                                       members = [iv,
                                                  MeanRisk(;
                                                           opt = jopt(;
                                                                      fees = Fees(;
                                                                                  l = 0.1)))])))
        @test po.state_selection_exits(pipe, out) === pipe
        cut = po.state_selection_exits(InverseVolatility(; fees = fees), out).fees
        @test occursin("exits", sprint(show, MIME("text/plain"), cut))
        @test !occursin("exits", sprint(show, MIME("text/plain"), fees))
        # A sub-problem prices no exit, and a marked fee gives none to a view.
        @test isnothing(po.strip_liquidation_charges(cut, nothing).exits)
        imsk = BitVector([1, 1, 1, 0, 1, 1])
        marked = po.investable_fees_view(cut, imsk, 6)
        @test marked.exits === cut.exits && length(marked.lq.w) == 1
        @test po.lift_fees(marked).exits === cut.exits
        @test isnothing(po.port_opt_view(marked, 1:2).exits)
        # The money of the sale in a finite allocation, over a horizon of two periods.
        red = po.investable_fees_view(cut, nothing, 6)
        @test po.allocation_liquidation_fee(red, 2, 1000.0) ≈ 2 * 1000 * charge + one_off
        @test po.fixed_fee_terms(red, nothing) == (true, true)
        @test_throws IsNothingError po.SelectionExits()
        a = Turnover(; w = [0.1, 0.2], val = 0.5)
        b = Turnover(; w = [0.3], val = [0.25])
        ab = po.join_exits(a, b)
        @test ab.w == [0.1, 0.2, 0.3] && ab.val == [0.5, 0.5, 0.25]
        ex = po.SelectionExits(; lq = a)
        @test po.join_exits(ex, po.SelectionExits(; flq = b)).lq === a
    end

    @testset "A wrapped step and a schedule with a default charge it" begin
        fitted(step) = fit(Pipeline(; steps = (sel, step)), rd).ctx.opt
        exits = fitted(InverseVolatility(; fees = fees)).fees.exits
        @test exits.lq.w == fees.lq.w[left]
        wrapped = PipelineStep(; est = InverseVolatility(; fees = fees), writes = :opt)
        @test fitted(wrapped).fees.exits.lq.w == exits.lq.w
        # A fit with no fold reads the default of the schedule, and a schedule with no
        # default has nothing to charge.
        td = InverseVolatility(; fees = TimeDependent([fees]; default = fees))
        @test fitted(td).fees.exits.lq.w == exits.lq.w
        out = po.LeftOutAssets(rd, kept, rd.X)
        bare = TimeDependent([fees])
        @test po.selection_exit_fees(bare, nothing, out, false) === bare
    end

    @testset "A share count pays the sale" begin
        P = 100 .* cumprod(vcat(ones(1, 6), 1 .+ X); dims = 1)
        pr = PricesResult(; X = TimeArray(Date(2024, 1, 1) .+ Day.(0:120), P, nx))
        step(f) = WeightsToShares(; allocator = GreedyAllocation(), cash = 1e6,
                                  prev_cash = 1e6, horizon = 1, fees = f)
        shares(f) = fit(Pipeline(; steps = (PricesToReturns(), sel, iv, step(f))), pr).ctx
        @test iszero(shares(nothing).allocation.fees)
        @test shares(fees).allocation.fees ≈ 1e6 * charge + one_off
    end

    @testset "A series charges the sale in full, and the split names the rest" begin
        third = fill(1 / 6, 6)
        f(fa) = Fees(; tn = Turnover(; w = third, val = 0.01), l = 1e-4, fa = fa,
                     flq = Turnover(; w = third, val = 0.002))
        r = ConditionalValueatRisk()
        for fa in (nothing, FirstObservationFees(), AmortisedFees())
            res = fit(Pipeline(; steps = (sel, InverseVolatility(; fees = f(fa)))), rd).ctx.opt
            Xk, fe = X[:, kept], res.fees
            T = size(Xk, 1)
            U = repeat(transpose(res.w), T)
            series = calc_net_returns(res.w, Xk, fe)
            # A path of constant weights is the vector, so each verb gives one answer.
            @test calc_net_returns(U, Xk, fe) ≈ series rtol = 1e-12
            @test expected_risk(r, U, Xk, fe) ≈ expected_risk(r, res.w, Xk, fe) rtol = 1e-12
            # The split has no column for the two assets that left.
            per, one = calc_selection_exit_fees(T, fe)
            @test T * per + one ≈ T * 0.01 * 2 / 6 + 0.004 rtol = 1e-12
            @test iszero(one) == isa(fa, AmortisedFees)
            for w in (res.w, U)
                R = vec(sum(calc_net_asset_returns(w, Xk, fe); dims = 2)) .- per
                R[1] -= one
                @test R ≈ series rtol = 1e-12
            end
            total = sum(sum, calc_total_asset_fees(res.w, T, fe))
            @test total + T * per + one ≈ calc_total_fees(res.w, T, fe) rtol = 1e-12
        end
        @test calc_selection_exit_fees(10, nothing) == (0, 0)
        @test calc_selection_exit_fees(10, fees) == (0, 0)
        # A selection and the Investable Mask take one asset each, and a fold keeps both.
        Xb = copy(X)
        Xb[1:30, 6] .= NaN
        rdb = ReturnsResult(; nx = nx, X = Xb, ts = rd.ts)
        five = [1, 3, 4, 5, 6]
        i = po.SurvivorIndex(five, po.LeftOutAssets(rdb, five, rdb.X))
        opt = po.state_selection_exits(InverseVolatility(; fees = fees), i.out)
        rd5 = po.port_opt_view(rdb, five)
        pred = predict(optimise(po.port_opt_view(opt, i, rdb.X), rd5), rd5;
                       wd = SelfFinancingDrift())
        fe = pred.res.fees
        @test count(.!fe.imsk) == 1 && fe.exits.lq.w == w[[2]]
        per, one = calc_selection_exit_fees(size(pred.hw.X, 1), fe)
        R = vec(sum(calc_net_asset_returns(pred); dims = 2)) .- per
        R[1] -= one
        @test R ≈ pred.rd.X rtol = 1e-10
        U = po.weight_path(pred.hw, pred.res.w)
        @test calc_net_returns(U, pred.hw.X, fe, fe.imsk) ≈ pred.rd.X rtol = 1e-10
        # With no mask the path charges a forced exit as the vector does.
        bare = Fees(; lq = Turnover(; w = [0.5], val = 0.01), imsk = BitVector([1, 1, 0]))
        x2 = X[1:5, 1:2]
        @test calc_net_returns(repeat([0.4 0.6], 5), x2, bare) ≈
              calc_net_returns([0.4, 0.6], x2, bare) rtol = 1e-12
    end

    @testset "A view of a part of the book charges no sale again" begin
        fe = Fees(; tn = Turnover(; w = w, val = v), flq = Turnover(; w = w, val = 10v))
        res = fit(Pipeline(; steps = (sel, InverseVolatility(; fees = fe))), rd).ctx.opt
        @test isnothing(res.fees.imsk) && !isnothing(res.fees.exits)
        Xk = X[:, kept]
        part(i) = calc_net_returns(res.w[i], Xk[:, i], po.port_opt_view(res.fees, i))
        whole = calc_net_returns(res.w, Xk, res.fees)
        per, one = calc_selection_exit_fees(120, res.fees)
        rest = part(1:2) .+ part(3:4) .- per
        rest[1] -= one
        @test rest ≈ whole rtol = 1e-12
        # The view of the cut is the whole book, so it keeps the charge.
        cut = po.state_selection_exits(InverseVolatility(; fees = fe),
                                       po.LeftOutAssets(rd, kept, rd.X)).fees
        @test po.port_opt_view(cut, po.SurvivorIndex(kept)).exits === cut.exits
        @test isnothing(po.port_opt_view(cut, kept).exits)
    end

    @testset "The benchmark of a tracking term pays its sale" begin
        bw = [0.1, 0.3, 0.1, 0.2, 0.2, 0.1]
        lqf = Fees(; lq = Turnover(; w = bw, val = v), flq = Turnover(; w = bw, val = 10v))
        tr = WeightsTracking(; w = bw, fees = lqf, fixed = true)
        out = po.LeftOutAssets(rd, kept, rd.X)
        cut = po.port_opt_view(tr, po.SurvivorIndex(kept, out))
        off = po.port_opt_view(tr, po.InvestableIndex(BitVector(in.(1:6, Ref(kept)))))
        bench(t) = po.tracking_benchmark(t, X[:, kept])
        @test bench(cut) ≈ bench(off) rtol = 1e-12
        @test sum(X[:, kept] * bw[kept] .- bench(cut)) ≈
              120 * sum((v .* bw)[left]) + sum(10v[left]) rtol = 1e-10
        # An inner optimiser charges no sale, and a member of a blend does.
        i = po.SurvivorIndex(kept, out)
        @test isnothing(po.port_opt_view(tr, po.inner_index(i)).fees.exits)
        @test po.member_index(i) === i && po.member_index(1:2) === 1:2
        @test isnothing(po.port_opt_view(WeightsTracking(; w = bw), i).fees)
        # With no `lq` the turnover rate of the benchmark charges the sale.
        tnf = Fees(; tn = Turnover(; w = bw, val = v))
        cut = po.port_opt_view(WeightsTracking(; w = bw, fees = tnf), i)
        @test bench(cut) ≈ X[:, kept] * bw[kept] .- sum((v .* bw)[left]) rtol = 1e-12
        # Each place of a model that holds a benchmark gives the answer of the mask.
        term = TrackingError(; tr = tr, err = 0.02)
        risk = TrackingRiskMeasure(; tr = tr)
        ratio = RiskRatio(; num = risk, den = StandardDeviation())
        mr(; r = Variance(), kw...) = MeanRisk(; r = r, obj = MinimumRisk(),
                                               opt = jopt(; kw...))
        for opt in (mr(; r = risk), mr(; tr = term))
            res = fit(Pipeline(; steps = (sel, opt)), rd).ctx.opt
            twin = optimise(opt, rdg)
            @test isa(res.retcode, OptimisationSuccess)
            @test res.w ≈ twin.w[kept] rtol = 1e-4
        end
        seen(x) = po.port_opt_view(x, i, po.UniverseMatrix(X[:, kept], kept, 6))
        @test bench(seen(ratio).num.tr) ≈ bench(off) rtol = 1e-12
        member = seen(Blend(; members = [mr(; r = risk), iv])).members[1]
        @test bench(member.r.tr) ≈ bench(off) rtol = 1e-12
        inner = seen(Stacking(; opti = [mr(; r = risk), iv], opto = iv)).opti[1]
        @test isnothing(inner.r.tr.fees.exits)
    end

    @testset "The last training row decides which asset still trades" begin
        # The selector keeps the first and the third asset of each window.
        names4, n = ["a", "b", "c", "d"], 30
        Y = [s * (-1)^(t ÷ j) for t in 1:n, (j, s) in enumerate((0.01, 0.05, 0.02, 0.06))]
        days = Date(2024, 1, 1) .+ Day.(0:n)
        q = fill(0.25, 4)
        rate = [0.01, 0.02, 0.03, 0.04]
        two = ScoreSelector(; score = SCM(), rule = RankRule(; best = 2))
        opt = InverseVolatility(; fees = Fees(; tn = Turnover(; w = q, val = rate)))
        both, d = rate[[2, 4]], rate[[4]]
        sold(res) = collect(res.fees.exits.lq.val)
        rdy(Z; kw...) = ReturnsResult(; nx = names4, X = Z, ts = days[2:end], kw...)
        pipe = Pipeline(; steps = (two, opt))

        # A listing that is stated decides alone: a holiday on the last row is no delisting.
        Z = copy(Y)
        Z[n, 2] = NaN
        on = trues(n, 4)
        gone = copy(on)
        gone[(n - 2):n, 2] .= false
        panel(a) = AssetPanel(; amsk = a, emsk = a .& isfinite.(Z))
        @test sold(fit(pipe, rdy(Z; pnl = panel(on))).ctx.opt) == both
        @test sold(fit(pipe, rdy(Z)).ctx.opt) == d
        @test sold(fit(pipe, rdy(Y; pnl = AssetPanel(; amsk = gone, emsk = gone))).ctx.opt) ==
              d

        # A split or a window of the rows fits on earlier rows, and reads no later one.
        Z = copy(Y)
        Z[26:n, 2] .= NaN
        split = Pipeline(; steps = (TrainTestSplit(; test_size = 10), two, opt))
        window = Pipeline(; steps = (ObservationWindow(; start = 1, stop = 20), two, opt))
        P(Z) = 100 .* cumprod(vcat(ones(1, 4), 1 .+ Z); dims = 1)
        prices(Z; kw...) = PricesResult(; X = TimeArray(days, P(Z), names4), kw...)
        for data in (rdy(Y), rdy(Z))
            @test sold(fit(split, data).ctx.opt) == both
            @test sold(fit(window, data).ctx.opt) == both
        end
        psplit = Pipeline(;
                          steps = (TrainTestSplit(; test_size = 10), PricesToReturns(), two,
                                   opt))
        @test sold(fit(psplit, prices(Y)).ctx.opt) ==
              sold(fit(psplit, prices(Z)).ctx.opt) ==
              both
        @test fit_predict(split, rdy(Y)).rd.X == fit_predict(split, rdy(Z)).rd.X

        # Batch and both online forms read the same row of the prices.
        function folds(steps, pr)
            pipe = Pipeline(; steps = (steps..., two, opt))
            runs = ((pipe, IndexWalkForward(11, 10)),
                    (pipe, OnlineIndexWalkForward(11, 10)),
                    (Online(pipe), OnlineIndexWalkForward(11, 10)))
            return [first(cross_val_predict(p, pr, cv).pred) for (p, cv) in runs]
        end
        function price_case(rows, span = nothing; stale = false)
            p = P(Y)
            if !stale
                p[rows, 2] .= NaN
            end
            return PricesResult(; X = TimeArray(days, p, names4), span = span)
        end
        listed = trues(n + 1, 4)
        off = copy(listed)
        off[9:end, 2] .= false
        fill_gap, p2r = PriceGapFill(; fill = CarriedPrice()), PricesToReturns()
        catch_up = PricesToReturns(; gap_return = CatchUpGapReturn())
        for (steps, pr, paid) in (((fill_gap, p2r), price_case(11:11, listed), both),
                                  ((p2r,), price_case(11:11, listed), both),
                                  ((catch_up,), price_case(10:10, listed), both),
                                  ((p2r,), price_case(10:10, listed), both), ((p2r,), price_case(9:31, off), d),
                                  ((p2r,), price_case(9:31, off; stale = true), d),
                                  ((p2r,), price_case(11:11), d), ((p2r,), price_case(10:10), both),
                                  ((catch_up,), price_case(10:10), both))
            preds = folds(steps, pr)
            @test all(==(paid), sold(p.res) for p in preds)
            @test all(p -> p.rd.X ≈ preds[1].rd.X, preds)
        end
        # The names of a fee resolve at the type of the returns. Prices can hold `missing`.
        byname = FeesEstimator(;
                               tn = TurnoverEstimator(; w = q,
                                                      val = Dict("b" => 0.02, "d" => 0.04)))
        named = Pipeline(;
                         steps = (p2r, two,
                                  InverseVolatility(; fees = byname,
                                                    sets = UniverseSets(;
                                                                        dict = Dict("nx" =>
                                                                                        names4)))))
        for T in (Float64, Float32, Union{Missing, Float64})
            pr = PricesResult(; X = TimeArray(days, Matrix{T}(P(Y)), names4))
            R = nonmissingtype(T)
            for cv in (IndexWalkForward(11, 10), OnlineIndexWalkForward(11, 10))
                sale = first(cross_val_predict(named, pr, cv).pred).res.fees.exits.lq.val
                @test eltype(sale) == R && sale ≈ R[0.02, 0.04]
            end
        end
        # Without a price step the last row of the returns answers.
        @test isnothing(po.last_price_row(pipe, 2))
    end
end

# A cost budget priced the trades of the assets of the fit alone, so the sale of an asset that
# a selection or the Investable Mask took away needed no cash.
@testset "A cost budget pays for the sale of an asset that leaves the universe (#3307)" begin
    using Test, PortfolioOptimisers, Clarabel, HiGHS, Pajarito, JuMP, StableRNGs
    po = PortfolioOptimisers
    nx = ["A$i" for i in 1:4]
    # The selector leaves out the two assets with the largest variance.
    X = 0.01 .* randn(StableRNG(3), 120, 4) .* [1 4 1.2 5] .+ [0.002 0.001 0.001 0.001]
    rd = ReturnsResult(; nx = nx, X = X)
    sel = ScoreSelector(; score = SCM(), rule = RankRule(; best = 2))
    kept, left = [1, 3], [2, 4]
    # The twin leaves the same assets to the Investable Mask. They trade on the last row.
    Xg = copy(X)
    Xg[1:60, left] .= NaN
    rdg = ReturnsResult(; nx = nx, X = Xg)
    # The other twin lets the optimiser sell them.
    cap = WeightBounds(; lb = 0.0, ub = [1.0, 0.0, 1.0, 0.0])
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                 "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12),
                 check_sol = (; allow_local = true, allow_almost = true))
    w0 = [0.3, 0.2, 0.2, 0.3]
    vp, vn = [0.01, 0.02, 0.03, 0.04], [0.05, 0.1, 0.02, 0.06]
    linear(; kw...) = BudgetCosts(; w = w0, vp = vp, vn = vn, kw...)
    impact(; kw...) = BudgetMarketImpact(; w = w0, vp = vp, vn = vn, beta = 0.5, kw...)
    sale = [0.1 * 0.2 + 0.06 * 0.3, 0.1 * 0.2^2 + 0.06 * 0.3^2]
    head(bgt; obj = MaximumReturn(), slv = slv, fb = nothing, kw...) = MeanRisk(; obj = obj,
                                                                                fb = fb,
                                                                                opt = JuMPOptimiser(;
                                                                                                    slv = slv,
                                                                                                    bgt = bgt,
                                                                                                    kw...))
    chosen(opt) = fit(Pipeline(; steps = (sel, opt)), rd).ctx.opt

    @testset "Each cut needs the cash that the optimiser needs" begin
        for obj in (MaximumReturn(), MaximumRatio(; rf = 1e-4), MinimumRisk()),
            (bgt, c) in zip((linear(; bgt = BudgetRange(; lb = 0.8, ub = 1.0)),
                             impact(; bgt = BudgetRange(; lb = 0.8, ub = 1.0))), sale)

            twin = optimise(head(bgt; obj = obj, wb = cap), rd)
            a, b = chosen(head(bgt; obj = obj)), optimise(head(bgt; obj = obj), rdg)
            @test all(isa(r.retcode, OptimisationSuccess) for r in (twin, a, b))
            @test a.w ≈ twin.w[kept] rtol = 1e-4
            # The mask keeps its own assets, so the moments of the kept ones are the same.
            @test b.w ≈ twin.w rtol = 1e-4
            # The identity from the weights alone.
            p = isa(bgt, BudgetCosts) ? 1 : 2
            d = a.w .- w0[kept]
            paid = sum(vp[kept] .* max.(d, 0) .^ p) + sum(vn[kept] .* max.(-d, 0) .^ p)
            @test sum(a.w) + paid + c <= 1 + 1e-6
            # The impact also lowers the return, so its budget can leave cash.
            if isa(obj, MaximumReturn) && p == 1
                @test sum(a.w) + paid + c ≈ 1 atol = 1e-6
            end
        end
    end

    @testset "The return of a market impact budget pays the sale too" begin
        bgt = impact(; exit_cost = 0.05)
        at(ret) = optimise(head(bgt; ret = ret), rd)
        mic(on) = ArithmeticReturn(; settings = JuMPReturnsSettings(; mic = on))
        res = at(mic(true))
        m = res.model
        @test value(m[:cost_bgt_expr]) >= 0.05
        @test value(m[:ret]) ≈
              sum(res.w .* prior(EmpiricalPrior(), rd).mu) - value(m[:cost_bgt_expr]) rtol = 1e-6
        @test value(at(mic(false)).model[:cost_bgt_expr]) >= 0.05
        # With no charge on the return the ceiling binds, so the identity is exact.
        a = chosen(head(impact(); ret = mic(false)))
        d = a.w .- w0[kept]
        @test sum(a.w) +
              sum(vp[kept] .* max.(d, 0) .^ 2) +
              sum(vn[kept] .* max.(-d, 0) .^ 2) +
              sale[2] ≈ 1 atol = 1e-6
    end

    @testset "The exact budget holds the sale" begin
        mip = Solver(; name = :pajarito,
                     solver = optimizer_with_attributes(Pajarito.Optimizer,
                                                        "verbose" => false,
                                                        "oa_solver" =>
                                                            optimizer_with_attributes(HiGHS.Optimizer,
                                                                                      MOI.Silent() =>
                                                                                          true),
                                                        "conic_solver" =>
                                                            optimizer_with_attributes(Clarabel.Optimizer,
                                                                                      "verbose" =>
                                                                                          false)))
        res = chosen(head(linear(; xbgt = true); obj = MinimumRisk(), slv = mip))
        d = res.w .- w0[kept]
        @test sum(res.w) +
              sum(vp[kept] .* max.(d, 0)) +
              sum(vn[kept] .* max.(-d, 0)) +
              sale[1] ≈ 1 atol = 1e-6
    end

    @testset "A delisted asset pays nothing, and a short position is bought back" begin
        i = po.SurvivorIndex(kept, po.LeftOutAssets(rd, kept, rd.X))
        @test po.sold_assets(i) == left
        @test po.port_opt_view(linear(), i).exit_cost ≈ sale[1]
        @test po.port_opt_view(impact(), i).exit_cost ≈ sale[2]
        # Asset 2 has no last return, so it does not trade.
        Xd = copy(X)
        Xd[end, 2] = NaN
        rdd = ReturnsResult(; nx = nx, X = Xd)
        pr = prior(EmpiricalPrior(), rd)
        imsk = BitVector([1, 0, 1, 0])
        @test po.investable_index(imsk, rdd, pr).trading == [4]
        @test po.port_opt_view(linear(), po.investable_index(imsk, rdd, pr)).exit_cost ≈
              0.06 * 0.3
        # With no returns data the prior gives the last row, and a stated listing decides.
        @test po.investable_index(imsk, nothing, pr).trading == left
        amsk = trues(size(X))
        amsk[end, 4] = false
        rdl = ReturnsResult(; nx = nx, X = Xd,
                            pnl = AssetPanel(; amsk = amsk, emsk = amsk .& isfinite.(Xd)))
        @test po.investable_index(imsk, rdl, pr).trading == [2]
        short = BudgetCosts(; w = [0.5, -0.2, 0.5, 0.2], vp = vp, vn = vn)
        @test po.budget_exit_cost(short, left) ≈ 0.02 * 0.2 + 0.06 * 0.2
        @test iszero(po.budget_exit_cost(linear(), Int[]))
    end

    @testset "A fit with no returns data reads the whole universe of its prior" begin
        charge(r) = constant(r.model[:cost_bgt_expr])
        for bgt in (1.0, linear(), impact())
            b = optimise(head(bgt), rdg)
            # The prior is a result, or the head reads the state of its online steps.
            for o in (head(bgt; pe = prior(EmpiricalPrior(), rdg)),
                      po.partial_fit!(head(bgt), rdg))
                a = optimise(o)
                @test a.w ≈ b.w rtol = 1e-6
                @test a.jr.jor.trading == left
            end
        end
        # Each other head takes the positions from the bundle too. A factor head fits its
        # regression, so it needs the returns data.
        F = X[:, kept] * [0.6 0.2; 0.3 0.7] .+ 0.002 .* randn(StableRNG(5), 120, 2)
        rdf = ReturnsResult(; nx = nx, X = Xg, nf = ["F1", "F2"], F = F)
        pr = prior(EmpiricalPrior(), rdf)
        for (H, data) in
            ((RiskBudgeting, ()), (RelaxedRiskBudgeting, ()), (NearOptimalCentring, ()),
             (FactorRiskContribution, (rdf,)))
            mk(pe) = H(; opt = JuMPOptimiser(; slv = slv, bgt = linear(), pe = pe))
            a, b = optimise(mk(pr), data...), optimise(mk(EmpiricalPrior()), rdf)
            @test a.jr.jor.trading == left
            @test a.w ≈ b.w rtol = 1e-6
            e, k = a.model[:cost_bgt_expr], a.model[:k]
            # The cost is a constant, or a multiple of the variable that scales the budget.
            @test (isa(k, VariableRef) ? coefficient(e, k) : constant(e)) ≈ sale[1]
        end
        # A factor prior writes `NaN` in the `X` of an asset that it does not cover.
        prf = prior(FactorPrior(), rdf)
        @test all(isnan, prf.X[end, left]) && all(isfinite, prf.original_X[end, left])
        a = optimise(head(linear(); pe = prf))
        @test a.jr.jor.trading == left
        @test a.w ≈ optimise(head(linear(); pe = FactorPrior()), rdf).w rtol = 1e-6
        # A distance reader refuses asset 2, which has no variance, after the prior kept it.
        Xr = copy(Xg)
        Xr[:, 2] .= 0.0
        ple = SemiDefinitePhylogenyEstimator(; pl = NetworkEstimator())
        jor = po.resolve_jump_optimiser(JuMPOptimiser(; slv = slv, bgt = linear(),
                                                      ple = ple),
                                        ReturnsResult(; nx = nx, X = Xr))
        @test jor.imsk == [1, 0, 1, 0] && jor.trading == left
        # Asset 1 is delisted. Its position is a column of another asset in the reduced prior.
        Xd = copy(X)
        Xd[end, 1] = NaN
        prd = prior(EmpiricalPrior(), ReturnsResult(; nx = nx, X = Xd))
        res = optimise(head(linear(); pe = prd))
        @test res.jr.jor.imsk == [0, 1, 1, 1] && isempty(res.jr.jor.trading)
        @test iszero(charge(res))
        @test charge(optimise(head(linear(); pe = prior(EmpiricalPrior(), rdg)))) ≈ sale[1]
    end

    @testset "Each fold pays for the exits from the book before it" begin
        t = 1:260
        vol = 1 .+ 3 .* sin.(t ./ 25 .+ [0 1.5 3 4.5]) .^ 2
        rw = ReturnsResult(; nx = nx,
                           X = 0.01 .* randn(StableRNG(7), 260, 4) .* vol .+ 0.001)
        res = cross_val_predict(Pipeline(; steps = (sel, head(linear()))), rw,
                                IndexWalkForward(60, 40))
        prev, charged = w0, 0
        for p in res.pred
            idx = Int.(indexin(p.rd.nx, nx))
            out = setdiff(1:4, idx)
            c = sum(vn[out] .* max.(prev[out], 0))
            @test constant(p.res.model[:cost_bgt_expr]) ≈ c atol = 1e-7
            charged += c > 1e-3
            prev = zeros(4)
            prev[idx] = p.res.w
        end
        @test charged >= 2
    end

    @testset "Each sale is charged once" begin
        outer = po.SurvivorIndex([1, 3, 4], po.LeftOutAssets(rd, [1, 3, 4], rd.X))
        once = po.port_opt_view(linear(), outer)
        @test once.exit_cost ≈ 0.1 * 0.2
        # A second cut adds its own sale, and a view of a part keeps the cost.
        twice = po.port_opt_view(once, po.InvestableIndex(BitVector([1, 1, 0]), [3]))
        @test twice.exit_cost ≈ sale[1] && twice.w == w0[kept]
        @test po.port_opt_view(twice, [1]).exit_cost == twice.exit_cost
        # An inner optimiser sells nothing.
        for i in (outer, po.InvestableIndex(BitVector([1, 0, 1, 1]), [2]))
            @test iszero(po.port_opt_view(linear(), po.inner_index(i)).exit_cost)
        end
        # A schedule takes the cost in each entry, and new weights keep it.
        td = po.port_opt_view(TimeDependent([linear(), 1.0]; default = linear()), outer)
        @test td.val[1].exit_cost ≈ 0.1 * 0.2 && td.default.exit_cost ≈ 0.1 * 0.2
        @test factory(once, [0.4, 0.3, 0.3]).exit_cost == once.exit_cost
        @test all(x -> x(; exit_cost = 0.01).exit_cost == 0.01, (linear, impact))
        @test_throws DomainError linear(; exit_cost = -0.1)
        @test_throws DomainError impact(; exit_cost = Inf)
    end

    @testset "The fallback and the online step pay it" begin
        bad = head(1.0; wb = WeightBounds(; lb = 0.0, ub = 0.1), fb = head(linear()))
        @test sum(chosen(bad).w) ≈ sum(chosen(head(linear())).w) rtol = 1e-6
        @test sum(optimise(bad, rdg).w) ≈ sum(optimise(head(linear()), rdg).w) rtol = 1e-6
        pipe = Pipeline(; steps = (sel, head(linear())))
        on = fit(po.partial_fit!(pipe, rd)).ctx.opt
        @test on.w ≈ chosen(head(linear())).w rtol = 1e-6
    end
end
