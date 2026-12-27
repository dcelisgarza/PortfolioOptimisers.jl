#=
The online step takes an Asset Panel whose estimation mask differs from its active mask (#3070).

A plain prior reads the active mask alone, so it takes the step and stores one mask. A covariance
that reads the estimation mask folds it. The carry records it for a member that the call with no
data fits. `RecordEstimationMask()` records it at each step, and the step of an optimiser sets that
rule for a fallback or an inner optimiser that reads the mask. Each check compares the stream
with the batch fit over the same rows.
=#
using PortfolioOptimisers, Clarabel, LinearAlgebra, StableRNGs, Statistics, Test

@testset "The online step takes a narrower estimation mask (#3070)" begin
    PO = PortfolioOptimisers
    T, N = 160, 5
    rng = StableRNG(3_070)
    X = 0.01 .* randn(rng, T, N) .+ 0.004 .* randn(rng, T)
    nx = ["A$i" for i in 1:N]
    amsk = trues(T, N)
    amsk[1:8, 2] .= false
    Xg = copy(X)
    Xg[.!amsk] .= NaN
    # The estimation mask leaves two assets out for a part of the stream.
    emsk = copy(amsk)
    emsk[1:40, 3] .= false
    emsk[101:120, 5] .= false
    narrow = ReturnsResult(; nx = nx, X = Xg, pnl = AssetPanel(; amsk = amsk, emsk = emsk))
    equal = ReturnsResult(; nx = nx, X = Xg,
                          pnl = AssetPanel(; amsk = amsk, emsk = copy(amsk)))
    rows(rd, r) = PO.port_opt_view(rd, r, :)
    function folded(est, rd = narrow; cuts = (1:90, 91:110, 111:111, 112:T))
        return foldl((e, r) -> partial_fit!(e, rows(rd, r)), cuts;
                     init = PO.update_online_estimator(est))
    end
    function agrees(a, b; rtol = 1e-10)
        return isapprox(a.mu, b.mu; rtol = rtol, nans = true) &&
               isapprox(a.sigma, b.sigma; rtol = rtol, nans = true)
    end
    message(f) =
        try
            f()
            ""
        catch e
            sprint(showerror, e)
        end
    regime = RegimeAdjustedExpWeightedCovariance(; decay = 0.95, min_obs = 10)
    composite = PortfolioOptimisersCovariance(; ce = regime)
    # The estimation mask scales the whole covariance of `regime`, so it does not move the
    # weights of a head that no scale changes, such as `InverseVolatility`. A utility head
    # sets the risk against the return, so the mask moves its weights.
    good = Solver(; name = :good, solver = Clarabel.Optimizer,
                  settings = Dict("verbose" => false))
    function utility_head(pe = EmpiricalPrior())
        return MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = good),
                        obj = MaximumUtility(; l = 50))
    end

    @testset "The question reads the estimator tree" begin
        reads = PO.reads_estimation_mask
        @test reads(regime) && reads(RegimeAdjustedExpWeightedVariance())
        @test reads(composite) && reads(WindowedCovariance(; ce = regime, window = 5))
        @test reads(EmpiricalPrior(; ce = composite)) && !reads(EmpiricalPrior())
        @test reads(CrossSectionalFactorPrior(; factors = ["m" => ConstantExposure()]))
        @test reads(["m" => regime]) && !reads(["m" => Covariance()])
        @test !reads([0.1, 0.2]) && !reads(nothing) && !reads("m")
        # A schedule answers for each value that it can give, and a function can give any.
        @test reads(TimeDependent([Covariance(), regime]))
        @test !reads(TimeDependent([Covariance(), Covariance()]))
        @test reads(TimeDependent([Covariance(), Covariance()]; default = regime))
        @test reads(TimeDependent(ctx -> Covariance()))
        @test reads(TimeDependent(PreviousWeightsFunction(; f = ctx -> Covariance())))
        # A Descriptor that reads the market return takes its mean over the mask.
        @test reads(ExpWeightedBeta(; decay = 0.9, min_obs = 5))
        @test reads(ExpWeightedVolatility()) &&
              !reads(ExpWeightedVolatility(; ce = SimpleVariance()))
        # Each container answers for its values.
        @test reads((Covariance(), regime)) && !reads((Covariance(), 1.0, :a, nothing))
        @test reads((; ce = regime)) && !reads((; ce = Covariance()))
        @test reads(Dict("ce" => [Covariance(), regime])) && !reads(Dict("a" => [1.0]))
        # Asset sets and a solver hold data, so the question does not walk their names. A
        # reader inside one of them shows that no walk takes place.
        @test !reads(UniverseSets(; dict = Dict("nx" => nx, "x" => regime)))
        @test !reads(Solver(; solver = Clarabel.Optimizer, settings = Dict("x" => regime)))
        generic = which(reads, Tuple{Vector{Any}})
        for data in (Dict("A1" => 1.0), ["A1" => 1.0], ["A1", "A2"], [:a], [:(A1 >= 0)])
            @test !reads(data)
            @test which(reads, Tuple{typeof(data)}) != generic
        end
        # A Pipeline answers for each step at each depth, and a callable step can read any
        # field.
        last_step = InverseVolatility()
        step(est) = PipelineStep(; est = est, reads = (:returns,), writes = :constraints)
        free = Pipeline(; steps = (EmpiricalPrior(), last_step))
        inner = Pipeline(; steps = (EmpiricalPrior(; ce = composite), last_step))
        call = Pipeline(; steps = (step(ctx -> nothing), last_step))
        @test !reads(free) && reads(inner) && reads(call)
        @test reads(Pipeline(; steps = (EmpiricalPrior(), inner)))
        @test reads(Blend(; members = [inner, EqualWeighted()]))
        @test reads(PipelineStep(; est = inner, reads = (:returns,), writes = :opt))
        @test !reads(PipelineStep(; est = free, reads = (:returns,), writes = :opt))
        @test reads(Online(EmpiricalPrior(; ce = composite)))
        @test reads(WeightMassScorer(; opt = inner)) &&
              !reads(WeightMassScorer(; opt = free))
        records = PO.records_estimation_mask
        # A member that folds keeps what it read, and a member that is fitted again does not.
        @test !records(EmpiricalPrior()) && !records(EmpiricalPrior(; ce = composite))
        @test records(EmpiricalPrior(; ce = WindowedCovariance(; ce = regime, window = 80)))
        @test records(EmpiricalPrior(; mask_record = RecordEstimationMask()))
        @test !records(HighOrderPriorEstimator())
        @test records(PO.update_online_estimator(Online(EmpiricalPrior())))
        @test records(EntropyPoolingPrior())
    end
    @testset "A plain prior takes the step and stores one mask" begin
        for pe in (EmpiricalPrior(), EmpiricalPrior(; horizon = 5),
                   EmpiricalPrior(; ce = Covariance(; alg = SemiMoment())),
                   HighOrderPriorEstimator())
            o = folded(pe)
            @test agrees(prior(o), prior(pe, narrow))
            buf = PO.prior_returns_buffer(o)
            @test isnothing(buf.M) && !isnothing(buf.A)
        end
        o = folded(EmpiricalPrior(; mask_record = RecordEstimationMask()))
        @test PO.sample_buffer_kwargs(o.cache.buf).estimation_mask == emsk
        @test agrees(prior(o), prior(EmpiricalPrior(), narrow))
        # The view and the merge keep the record.
        v = PO.port_opt_view(o, [1, 3, 4])
        @test v.mask_record === RecordEstimationMask()
        @test PO.sample_buffer_kwargs(v.cache.buf).estimation_mask == emsk[:, [1, 3, 4]]
        @test occursin("mask_record", sprint(show, MIME"text/plain"(), o))
        @test !occursin("mask_record", sprint(show, MIME"text/plain"(), EmpiricalPrior()))
    end
    @testset "A covariance that reads the mask gives the batch fit" begin
        for ce in (regime, composite), horizon in (nothing, 5)
            pe = EmpiricalPrior(; ce = ce, horizon = horizon)
            b = prior(pe, narrow)
            # The mask moves the estimate, so a fold that dropped it would fail.
            @test !agrees(b, prior(pe, equal); rtol = 1e-6)
            o = folded(pe)
            @test agrees(prior(o), b)
            @test agrees(prior(folded(Online(pe))), b)
            # The covariance folded the mask, so the carry stores none.
            @test isnothing(o.cache.buf.M)
            # Equal masks give the batch fit too.
            @test agrees(prior(folded(pe, equal)), prior(pe, equal))
            # The matrix form gives the two masks as keywords.
            m = partial_fit!(partial_fit!(pe, Xg[1:90, :]; active_mask = amsk[1:90, :],
                                          estimation_mask = emsk[1:90, :]), Xg[91:T, :];
                             active_mask = amsk[91:T, :], estimation_mask = emsk[91:T, :])
            @test agrees(prior(m), b)
        end
        # Under `dims = 2` a mask has the shape of `X`, for a square block too.
        for (pe, r) in ((EmpiricalPrior(; ce = regime), 1:T), (EmpiricalPrior(), 1:N),
                        (EmpiricalPrior(; ce = Covariance(; cvg = CoveragePolicy())), 1:N),
                        (HighOrderPriorEstimator(), 1:T))
            kw(f) = (; active_mask = f(amsk[r, :]), estimation_mask = f(emsk[r, :]))
            a = partial_fit!(pe, Xg[r, :]; kw(identity)...)
            b = partial_fit!(pe, permutedims(Xg[r, :]); dims = 2, kw(permutedims)...)
            ab, bb = PO.prior_returns_buffer(a), PO.prior_returns_buffer(b)
            @test isequal(PO.sample_buffer(ab), PO.sample_buffer(bb))
            @test PO.sample_buffer_kwargs(bb).active_mask == amsk[r, :]
            @test isnothing(ab.M) && isnothing(bb.M)
            pa, pb = prior(a), prior(b)
            @test agrees(pa, pb)
            if isa(pe, HighOrderPriorEstimator)
                @test isapprox(pa.sk, pb.sk; rtol = 1e-10, nans = true)
                @test isapprox(pa.kt, pb.kt; rtol = 1e-10, nans = true)
            end
        end
        # The matrix form records the mask by the same rule as the form of a `ReturnsResult`.
        for pe in (EmpiricalPrior(; ce = WindowedCovariance(; ce = regime, window = 80)),
                   EmpiricalPrior(; mask_record = RecordEstimationMask()))
            o = partial_fit!(pe, permutedims(Xg); dims = 2, active_mask = permutedims(amsk),
                             estimation_mask = permutedims(emsk))
            @test PO.sample_buffer_kwargs(o.cache.buf).estimation_mask == emsk
        end
        # The vector form records the mask by the same rule, so a stream can mix the forms.
        for ce in (Covariance(; cvg = CoveragePolicy()), regime),
            mask_record in (nothing, RecordEstimationMask()), horizon in (nothing, 5)

            pe = EmpiricalPrior(; ce = ce, mask_record = mask_record, horizon = horizon)
            one(e, t) = partial_fit!(e, Xg[t, :]; active_mask = amsk[t, :],
                                     estimation_mask = emsk[t, :])
            o = foldl(one, 1:12; init = pe)
            @test isnothing(o.cache.buf.M) == isnothing(mask_record)
            o = partial_fit!(o, Xg[13:(T - 1), :]; active_mask = amsk[13:(T - 1), :],
                             estimation_mask = emsk[13:(T - 1), :])
            o = one(o, T)
            @test isnothing(o.cache.buf.M) == isnothing(mask_record)
            @test isnothing(mask_record) ||
                  PO.sample_buffer_kwargs(o.cache.buf).estimation_mask == emsk
            @test agrees(prior(o), prior(pe, narrow))
        end
        # A member that does not fold reads the mask that the carry recorded.
        w = EmpiricalPrior(; ce = WindowedCovariance(; ce = regime, window = 80))
        @test !PO.supports_partial_fit(w.ce)
        ow = folded(w)
        @test PO.sample_buffer_kwargs(ow.cache.buf).estimation_mask == emsk
        @test agrees(prior(ow), prior(w, narrow))
        # A row with a Shared Series gap leaves the estimate, with its row of each mask.
        gaps = falses(T)
        gaps[[20, 60]] .= true
        pe = EmpiricalPrior(; ce = regime)
        o = partial_fit!(pe, Xg; gaps = gaps, active_mask = amsk, estimation_mask = emsk)
        @test agrees(prior(o), prior(pe, rows(narrow, findall(!, gaps))))
    end
    @testset "The step of an optimiser records the mask for the optimisers that it holds" begin
        reader = EmpiricalPrior(; ce = composite)
        ivr = InverseVolatility(; pe = reader)
        # The solver stops at once, so the head fails and its fallback answers.
        slv = Solver(; name = :bad, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false, "max_iter" => 0))
        bad = JuMPOptimiser(; slv = slv)
        weights(o) = optimise(o).w
        batch(opt, rd = narrow) = optimise(opt, rd).w
        # The panel that a member reads has the mask of the stream, and the weights are those
        # of the batch call. A mask moves the scale of a regime-adjusted covariance, so it does
        # not move an inverse volatility. The heads below this loop check the weights.
        for opt in (MeanRisk(; opt = bad, fb = ivr),
                    HierarchicalRiskParity(; opt = HierarchicalOptimiser(), fb = ivr),
                    InverseVolatility(; fb = ivr), EqualWeighted(; fb = ivr),
                    Stacking(; opti = [ivr, EqualWeighted()], opto = InverseVolatility()),
                    Stacking(; opti = [EqualWeighted(), InverseVolatility()], opto = ivr),
                    NestedClustered(; opti = ivr, opto = InverseVolatility()),
                    SubsetResampling(; opt = ivr, seed = 3, n_subsets = 3, subset_size = 3))
            o = folded(opt)
            @test PO.returns_result(o).pnl.emsk == emsk
            @test isapprox(weights(o), batch(opt); rtol = 1e-8)
        end
        utility = utility_head(reader)
        fails = MeanRisk(; opt = bad, fb = utility)
        @test isapprox(batch(fails), batch(utility); rtol = 1e-10)
        @test isapprox(weights(folded(fails)), batch(fails); rtol = 1e-6)
        @test !isapprox(batch(fails), batch(fails, equal); rtol = 1e-5)
        # A schedule that is a function gives its member at the fold, after the step. The step
        # records the mask, so the member fits the universe of the batch loop.
        fold_weights(opt, cv, rd = narrow) = [p.res.w
                                              for p in cross_val_predict(opt, rd, cv).pred]
        online_cv = OnlineIndexWalkForward(100, 20)
        batch_cv = IndexWalkForward(100, 20; expand_train = true)
        for opt in (MeanRisk(; opt = bad, fb = TimeDependent(ctx -> utility)),
                    MeanRisk(; opt = bad, fb = TimeDependent([ivr, utility, utility])))
            b = fold_weights(opt, batch_cv)
            @test length(b) == 3
            @test isapprox(fold_weights(opt, online_cv), b; rtol = 1e-6)
            @test !isapprox(fold_weights(opt, batch_cv, equal), b; rtol = 1e-5)
        end
        opt = NestedClustered(; opti = TimeDependent(ctx -> utility; default = utility),
                              opto = InverseVolatility())
        b = fold_weights(opt, batch_cv)
        @test isapprox(fold_weights(opt, online_cv), b; rtol = 1e-6)
        @test !isapprox(fold_weights(opt, batch_cv, equal), b; rtol = 1e-5)
        # The rule goes on the prior at the first step, and no other member pays for a mask.
        o = folded(fails)
        @test o.opt.pe.mask_record === RecordEstimationMask()
        @test isnothing(fails.opt.pe.mask_record)
        ho = folded(InverseVolatility(; pe = HighOrderPriorEstimator(), fb = ivr))
        @test ho.pe.pe.mask_record === RecordEstimationMask()
        @test isapprox(weights(ho), batch(InverseVolatility()); rtol = 1e-8)
        # The buffer of any other prior records both masks, so that prior takes no rule.
        fp = FactorPrior()
        @test PO.pin_mask_record(fp) === fp
        # A clustering reads no mask, so the step stores one mask and equals the batch call.
        cle = ClustersEstimator(; ce = composite)
        for opt in (HierarchicalRiskParity(; opt = HierarchicalOptimiser(),
                                           ser = HierarchicalSeriation(; cle = cle)),
                    NestedClustered(; cle = cle, opti = InverseVolatility(),
                                    opto = InverseVolatility()))
            @test !PO.members_read_estimation_mask(opt)
            o = folded(opt)
            pe = hasproperty(opt, :ser) ? o.opt.pe : o.pe
            @test isnothing(PO.prior_returns_buffer(pe).M)
            @test isapprox(weights(o), batch(opt); rtol = 1e-8)
        end
        # A prior that reads the mask itself, and a refit, serve the member too.
        for (pe, b) in ((reader, reader), (Online(EmpiricalPrior()), EmpiricalPrior()))
            opt(p) = InverseVolatility(; pe = p, fb = ivr)
            @test PO.returns_result(folded(opt(pe))).pnl.emsk == emsk
            @test isapprox(weights(folded(opt(pe))), batch(opt(b)); rtol = 1e-8)
        end
        # Under the Excess Frame the buffer of the prior holds the gaps of the benchmark in
        # its mask, and the context keeps the raw one.
        B = 0.001 .* randn(StableRNG(3_071), T, N)
        B[60:65, 4] .= NaN
        rb = PO.rebuild_struct(narrow, (; nb = nx, B = B))
        for pe in (EmpiricalPrior(; x_src = ExcessSource()),
                   Online(EmpiricalPrior(; x_src = ExcessSource())))
            o = folded(InverseVolatility(; pe = pe, fb = ivr), rb)
            @test PO.returns_result(o).pnl.emsk == emsk
            @test isnothing(folded(InverseVolatility(; pe = pe), rb).cache.X.M)
        end
        # The view and the merge of a context keep the mask.
        ew = EqualWeighted(; fb = ivr)
        c = folded(ew).cache
        @test PO.returns_result(PO.port_opt_view(c, [1, 3]),
                                PO.port_opt_view(c, [1, 3]).X).pnl.emsk == emsk[:, [1, 3]]
        m = PO.merge_states(folded(ew, rows(narrow, 1:90); cuts = (1:90,)).cache,
                            folded(ew, rows(narrow, 91:T); cuts = (1:70,)).cache)
        @test PO.returns_result(m, m.X).pnl.emsk == emsk
        @test isnothing(folded(EqualWeighted()).cache.X.M)
        # A block with no panel states its universe by its finite returns.
        bare = ReturnsResult(; nx = nx, X = X[1:20, :])
        o = partial_fit!(partial_fit!(ew, bare), rows(narrow, 21:T))
        @test PO.returns_result(o).pnl.emsk == vcat(trues(20, N), emsk[21:T, :])
    end
    @testset "A Pipeline and a Blend record the mask for a later reader" begin
        ivr = InverseVolatility(; pe = EmpiricalPrior(; ce = composite))
        bl(fb) = Blend(; members = [EqualWeighted(), InverseVolatility()], fb = fb)
        @test PO.returns_result(folded(bl(ivr))).pnl.emsk == emsk
        @test isnothing(folded(bl(nothing)).cache.X.M)
        @test isapprox(optimise(folded(bl(ivr))).w, optimise(bl(ivr), narrow).w;
                       rtol = 1e-10)
        for (pe, own) in
            ((EmpiricalPrior(), false), (EmpiricalPrior(; x_src = ExcessSource()), true))
            rd = PO.rebuild_struct(narrow,
                                   (; nb = ["b"], B = 0.001 .* randn(StableRNG(3_072), T)))
            pipe(fb) = Pipeline(; steps = (pe, InverseVolatility(; fb = fb)))
            for (fb, stored) in ((ivr, true), (nothing, false))
                p = folded(pipe(fb), rd)
                buf = if own
                    p.cache.X
                else
                    PO.prior_returns_buffer(PO.step_estimator(p.steps[1]))
                end
                @test isnothing(buf.M) == !stored
            end
        end
        # A callable step gets the whole context, before the row owner and after it, so the
        # owner records the mask that the step can read.
        seen = Ref{Any}(nothing)
        bounds = PipelineStep(;
                              est = ctx -> begin
                                  seen[] = ctx.returns.pnl.emsk
                                  WeightBounds(; lb = zeros(N), ub = fill(0.6, N))
                              end, reads = (:returns,), writes = :constraints)
        hrp = HierarchicalRiskParity(; opt = HierarchicalOptimiser())
        for steps in ((EmpiricalPrior(), bounds, InverseVolatility()),
                      (bounds, EmpiricalPrior(), InverseVolatility()), (bounds, InverseVolatility()),
                      (bounds, hrp), (bounds, EqualWeighted()), (bounds, bl(nothing)))
            pipe = Pipeline(; steps = steps)
            p = folded(pipe)
            seen[] = nothing
            w = fit(p).ctx.opt.w
            @test seen[] == emsk
            @test isapprox(w, fit(pipe, narrow).ctx.opt.w; rtol = 1e-8)
        end
        # A step can hold the reader in a Pipeline of its own, in a member of a Blend, or in
        # the grid of a scorer. The owner records the mask for each of them.
        owner_mask(p) = PO.sample_buffer_kwargs(PO.prior_returns_buffer(PO.step_estimator(p.steps[PO.pipeline_row_owner(p)]))).estimation_mask
        reader = EmpiricalPrior(; ce = composite)
        inner = Pipeline(; steps = (reader, utility_head()))
        vector = Pipeline(; steps = [reader, utility_head()])
        deep = Pipeline(; steps = (inner,))
        for steps in ((EmpiricalPrior(), inner), [EmpiricalPrior(), inner],
                      (EmpiricalPrior(), vector), (EmpiricalPrior(), deep),
                      (EmpiricalPrior(),
                       PipelineStep(; est = inner, reads = (:returns,), writes = :opt)),
                      (EmpiricalPrior(), Blend(; members = [inner, EqualWeighted()])))
            pipe = Pipeline(; steps = steps)
            p = folded(pipe)
            w = fit(pipe, narrow).ctx.opt.w
            @test owner_mask(p) == emsk
            @test isapprox(fit(p).ctx.opt.w, w; rtol = 1e-6)
            # The mask moves the weights, so an owner that dropped it would fail.
            @test !isapprox(fit(pipe, equal).ctx.opt.w, w; rtol = 1e-5)
        end
        # The callable step sits inside the inner Pipeline.
        pipe = Pipeline(;
                        steps = (EmpiricalPrior(),
                                 Pipeline(;
                                          steps = (bounds, EmpiricalPrior(),
                                                   InverseVolatility()))))
        p = folded(pipe)
        seen[] = nothing
        w = fit(p).ctx.opt.w
        @test seen[] == emsk
        @test isapprox(w, fit(pipe, narrow).ctx.opt.w; rtol = 1e-8)
        grid = [EmpiricalPrior(), reader]
        scorer(; k...) = WeightMassScorer(; cv = KFold(; n = 3), k...)
        for s in (scorer(; opt = inner),
                  scorer(; opt = InverseVolatility(), p = Dict("pe" => grid)),
                  scorer(; opt = InverseVolatility(), p = [Dict("pe" => grid)]),
                  scorer(; opt = InverseVolatility(), p = ["pe" => grid]))
            pipe = Pipeline(;
                            steps = (ScoreSelector(; score = s,
                                                   rule = RankRule(; best = 3)),
                                     EmpiricalPrior(), InverseVolatility()))
            p = folded(pipe)
            @test owner_mask(p) == emsk
            @test isapprox(fit(p).ctx.opt.w, fit(pipe, narrow).ctx.opt.w; rtol = 1e-8)
        end
        # A Pipeline whose other steps read no mask stores one mask.
        @test !PO.steps_read_estimation_mask((EmpiricalPrior(), InverseVolatility()), 1)
        @test PO.steps_read_estimation_mask((bounds, EmpiricalPrior()), 2)
        @test !PO.steps_read_estimation_mask((EmpiricalPrior(; ce = regime),), 1)
    end
    @testset "The step of a covariance estimator takes the masks of its batch fit" begin
        plain = Covariance(; cvg = CoveragePolicy())
        for ce in (regime, composite, plain)
            @test isapprox(cov(folded(ce)), cov(ce, Xg, narrow.pnl); rtol = 1e-10,
                           nans = true)
            o = folded(Online(ce))
            @test isapprox(cov(o), cov(ce, Xg, narrow.pnl); rtol = 1e-10, nans = true)
            @test isnothing(o.cache.M) == !PO.reads_estimation_mask(ce)
        end
        @test isempty(PO.step_panel_kwargs(regime, nothing,
                                           ReturnsResult(; nx = nx, X = X)))
        @test isempty(PO.step_panel_kwargs(regime, PO.SampleBufferState(),
                                           ReturnsResult(; nx = nx, X = X)))
    end
    @testset "A block diagonal covariance keeps both masks and its Known Groups" begin
        # Two assets change their group on the way, so the labels are data of the rows.
        M = Matrix{Union{Missing, String}}(repeat(["b" "b" "a" "a" "a"], T))
        M[1:50, 2] .= "a"
        pnl = asset_panel([CategoricalPanelInput(; name = "issuer", vals = M,
                                                 alg = ForwardPanelFill(; val = "none"))];
                          amsk = amsk, emsk = emsk)
        rdg = ReturnsResult(; nx = nx, X = Xg, pnl = pnl)
        labels = BlockDiagonalCovariance(; ce = regime, group = "issuer", links = nothing,
                                         weak = nothing)
        links = BlockDiagonalCovariance(; ce = regime)
        for (ce, rd) in ((labels, rdg), (links, narrow),
                         (PortfolioOptimisersCovariance(; ce = labels), rdg),
                         (PortfolioOptimisersCovariance(; ce = links), narrow))
            want = cov(ce, Xg, rd.pnl)
            @test isapprox(cov(folded(Online(ce), rd)), want; rtol = 1e-10, nans = true)
            # The estimation mask moves the estimate, so a step that drops it is wrong.
            same = PO.rebuild_struct(rd.pnl, (; emsk = copy(amsk)))
            @test !isapprox(cov(ce, Xg, same), want; rtol = 1e-3, nans = true)
        end
        # A label with a plain covariance records the fields, and no member reads the mask.
        ce = BlockDiagonalCovariance(; ce = Covariance(; cvg = CoveragePolicy()),
                                     group = "issuer", links = nothing, weak = nothing)
        @test isapprox(cov(folded(Online(ce), rdg)), cov(ce, Xg, pnl); rtol = 1e-10,
                       nans = true)
        # The prior carries the fields for its `ce`.
        pe = EmpiricalPrior(; ce = labels)
        @test isapprox(prior(folded(pe, rdg)).sigma, prior(pe, rdg).sigma; rtol = 1e-10,
                       nans = true)
        # An exact fold has no place for a Panel Field.
        @test_throws ArgumentError folded(regime, rdg)
    end
    @testset "The head of an online selection asks its members" begin
        step_mask(est) = PO.step_active_mask(est, narrow)
        @test step_mask(nothing) == amsk
        @test step_mask(OnlinePortfolioSelection()) == amsk
        @test occursin("reads the estimation mask", message(() -> step_mask(regime)))
        me = PriorExpectedReturns(; pe = EmpiricalPrior(; ce = regime))
        @test occursin("reads the estimation mask",
                       message(() -> step_mask(OnlinePortfolioSelection(;
                                                                        alg = ForecastReversion(;
                                                                                                me = me)))))
        # The step reads the set of the fold, so a schedule of sets does not refuse the mask.
        # The question on the head alone refuses it, because a function can give any set.
        set = TimeDependent(ctx -> BoundedAllocationSet())
        head = OnlinePortfolioSelection(; set = set)
        @test occursin("reads the estimation mask", message(() -> step_mask(head)))
        @test PO.step_active_mask(head, narrow, BoundedAllocationSet()) == amsk
        fees = TimeDependent(ctx -> Fees(; l = 0.001))
        @test step_mask(OnlinePortfolioSelection(; fees = fees)) == amsk
        cv = OnlineIndexWalkForward(100, 20)
        fw(opt) = [p.res.w for p in cross_val_predict(opt, narrow, cv).pred]
        @test isapprox(fw(head), fw(OnlinePortfolioSelection()); rtol = 1e-12)
        # The fallback steps itself, with both masks.
        ivr = InverseVolatility(; pe = EmpiricalPrior(; ce = regime))
        @test step_mask(OnlinePortfolioSelection(; fb = ivr)) == amsk
    end
    @testset "The head of an online selection keeps both masks for a schedule in its fallback" begin
        # Asset 1 holds the whole book and leaves at row 90. The caps of the other assets sum
        # to 0.8, so the head fails at each fold, and its fallback answers. A fallback that
        # holds a Step Schedule does not step, so the head keeps its rows (#2991).
        gone = copy(amsk)
        gone[90:T, 1] .= false
        left(m) = ReturnsResult(; nx = nx, X = ifelse.(gone, X, NaN),
                                pnl = AssetPanel(; amsk = gone, emsk = m))
        two, same = left(emsk .& gone), left(copy(gone))
        caps = BoundedAllocationSet(;
                                    wb = WeightBounds(; lb = zeros(N),
                                                      ub = [1.0, 0.2, 0.2, 0.2, 0.2]))
        failing(fb) = OnlinePortfolioSelection(; alg = BuyAndHold(), set = caps,
                                               w0 = [1.0, 0.0, 0.0, 0.0, 0.0], fb = fb)
        reader = EmpiricalPrior(; ce = composite)
        utility = utility_head(reader)
        plain = EqualWeighted()
        online_cv = OnlineIndexWalkForward(100, 20)
        batch_cv = IndexWalkForward(100, 20; expand_train = true)
        fold_weights(opt, cv, rd = two) = [p.res.w
                                           for p in cross_val_predict(opt, rd, cv).pred]
        # The reader is the entry of a vector, the value of a function, and the prior of the
        # fallback. In the batch loop an entry `Online(reader)` has no fit, so the oracle of
        # that schedule is the schedule of its plain entry.
        vec = TimeDependent([plain, utility, utility])
        for (fb, oracle) in
            ((vec, vec), (TimeDependent(ctx -> ctx.i == 1 ? plain : utility), vec),
             (utility_head(TimeDependent([reader, EmpiricalPrior(), reader])),
              utility_head(TimeDependent([reader, EmpiricalPrior(), reader]))),
             (TimeDependent([plain, utility_head(Online(reader)), utility]), vec))
            @test PO.holds_step_schedule(fb) && PO.reads_estimation_mask(fb)
            b = fold_weights(failing(oracle), batch_cv)
            @test length(b) == 3 && all(w -> isapprox(sum(w), 1; rtol = 1e-6), b)
            @test isapprox(fold_weights(failing(fb), online_cv), b; rtol = 1e-6)
            # A copy of the active mask in place of the estimation mask gives other weights.
            @test !isapprox(fold_weights(failing(oracle), batch_cv, same), b; rtol = 1e-5)
        end
        kept(fb) = folded(failing(fb), two).cache.fbr
        rows_kept = kept(vec)
        @test PO.returns_result(rows_kept, rows_kept.X).pnl.emsk == emsk .& gone
        # A schedule whose entries read no estimation mask stores one mask.
        @test isnothing(kept(TimeDependent([plain, InverseVolatility(), plain])).X.M)
    end
    @testset "A step by hand refuses a schedule that owns the rows of a Pipeline" begin
        # The step asks each other step for the mask, and then refuses the schedule by name.
        for steps in ((TimeDependent([EqualWeighted(), InverseVolatility()]),),
                      [PipelineStep(; est = TimeDependent(ctx -> EqualWeighted()),
                                    reads = (:returns,), writes = :opt)])
            @test_throws ArgumentError partial_fit!(Pipeline(; steps = steps),
                                                    rows(narrow, 1:20))
            @test occursin("has no online step",
                           message(() -> partial_fit!(Pipeline(; steps = steps),
                                                      rows(narrow, 1:20))))
        end
    end
end
