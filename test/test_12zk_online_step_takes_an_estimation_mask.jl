#=
The online step takes an Asset Panel whose estimation mask differs from its active mask (#3070).

A plain prior reads the active mask alone, so it takes the step and stores one mask. A covariance
that reads the estimation mask folds it. The carry records it for a member that the call with no
data fits, and `RecordEstimationMask()` records it at each step. Each check compares the stream
with the batch fit over the same rows.
=#
using PortfolioOptimisers, LinearAlgebra, StableRNGs, Statistics, Test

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
        @test !records(EmpiricalPrior()) && records(EmpiricalPrior(; ce = composite))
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
            @test PO.sample_buffer_kwargs(o.cache.buf).estimation_mask == emsk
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
        @test agrees(prior(folded(w)), prior(w, narrow))
        # A row with a Shared Series gap leaves the estimate, with its row of each mask.
        gaps = falses(T)
        gaps[[20, 60]] .= true
        pe = EmpiricalPrior(; ce = regime)
        o = partial_fit!(pe, Xg; gaps = gaps, active_mask = amsk, estimation_mask = emsk)
        @test agrees(prior(o), prior(pe, rows(narrow, findall(!, gaps))))
    end
    @testset "The step of an optimiser refuses a mask that a member reads and no state records" begin
        cle = ClustersEstimator(; ce = composite)
        hrp(pe; cle = cle) = HierarchicalRiskParity(;
                                                    opt = HierarchicalOptimiser(; pe = pe),
                                                    ser = HierarchicalSeriation(;
                                                                                cle = cle))
        msg = message(() -> folded(hrp(EmpiricalPrior())))
        @test occursin("reads the estimation mask", msg)
        @test occursin("mask_record = RecordEstimationMask()", msg)
        @test occursin("$(count(view(emsk, 1:90, :) .!= view(amsk, 1:90, :))) cell(s)", msg)
        # The record, the refit, and a prior that reads the mask itself give the batch weights.
        for pe in (EmpiricalPrior(; mask_record = RecordEstimationMask()),
                   Online(EmpiricalPrior()), EmpiricalPrior(; ce = composite))
            o = folded(hrp(pe))
            b = hrp(isa(pe, Online) ? EmpiricalPrior() : pe)
            @test isapprox(optimise(o).w, optimise(b, narrow).w; rtol = 1e-8)
            @test PO.returns_result(o).pnl.emsk == emsk
        end
        # No member reads the mask, or the two masks are equal: the step passes.
        plain = hrp(EmpiricalPrior(); cle = ClustersEstimator())
        @test isapprox(optimise(folded(plain)).w, optimise(plain, narrow).w; rtol = 1e-8)
        @test isapprox(optimise(folded(hrp(EmpiricalPrior()), equal)).w,
                       optimise(hrp(EmpiricalPrior()), equal).w; rtol = 1e-8)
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
    end
end
