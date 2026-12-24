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

    @testset "The question reads the estimator tree" begin
        reads = PO.reads_estimation_mask
        @test reads(regime) && reads(RegimeAdjustedExpWeightedVariance())
        @test reads(composite) && reads(WindowedCovariance(; ce = regime, window = 5))
        @test reads(EmpiricalPrior(; ce = composite)) && !reads(EmpiricalPrior())
        @test reads(CrossSectionalFactorPrior(; factors = ["m" => ConstantExposure()]))
        @test reads(["m" => regime]) && !reads(["m" => Covariance()])
        @test !reads([0.1, 0.2]) && !reads(nothing) && !reads("m")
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
        # A member that does not fold reads the mask that the carry recorded.
        w = EmpiricalPrior(; ce = WindowedCovariance(; ce = regime, window = 80))
        @test !supports_partial_fit(w.ce)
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
        slv(; k...) = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                             settings = Dict("verbose" => false, k...),
                             check_sol = (; allow_local = true, allow_almost = true))
        bad = JuMPOptimiser(; slv = slv("max_iter" => 0))
        weights(o) = optimise(o).w
        batch(opt, rd = narrow) = optimise(opt, rd).w
        # The panel that a member reads has the mask of the stream, and the weights are those
        # of the batch call. A second panel with equal masks gives other weights.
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
        fails = MeanRisk(; opt = bad, fb = ivr)
        @test isapprox(batch(fails), batch(ivr); rtol = 1e-10)
        @test !isapprox(batch(fails), batch(fails, equal); rtol = 1e-6)
        # The rule goes on the prior at the first step, and no other member pays for a mask.
        o = folded(fails)
        @test o.opt.pe.mask_record === RecordEstimationMask()
        @test isnothing(fails.opt.pe.mask_record)
        ho = folded(InverseVolatility(; pe = HighOrderPriorEstimator(), fb = ivr))
        @test ho.pe.pe.mask_record === RecordEstimationMask()
        @test isapprox(weights(ho), batch(InverseVolatility()); rtol = 1e-8)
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
            pipe(fb) = Pipeline(;
                                steps = ["prior" => pe,
                                         "opt" => InverseVolatility(; fb = fb)])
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
        @test isempty(PO.step_mask_kwargs(regime, nothing, ReturnsResult(; nx = nx, X = X)))
        @test isempty(PO.step_mask_kwargs(regime, PO.SampleBufferState(),
                                          ReturnsResult(; nx = nx, X = X)))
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
        # The fallback steps itself, with both masks.
        ivr = InverseVolatility(; pe = EmpiricalPrior(; ce = regime))
        @test step_mask(OnlinePortfolioSelection(; fb = ivr)) == amsk
    end
end
