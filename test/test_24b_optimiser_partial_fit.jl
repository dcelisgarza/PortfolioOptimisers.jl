#=
The online step of the optimiser layer, issue #1007, against the decision of #867.

Two verbs and one forward: `partial_fit!(opt, rd₁)` folds an observation into the prior and
records the rest of the carrier in a `ReturnsBufferState`; `optimise(opt)` rebuilds the
carrier from the state, swaps the folded prior for its read-out and runs the ordinary batch
path. #867 §10 names the three identities this file pins, at three levels, so a failure
names which broke: the reconstitution is exact, the read-out is pure, and the weights agree
with batch per family.

The fixture is synthetic, because the identities are structural and a solver run over eight
assets is what keeps the JuMP families cheap.
=#
# A prior of a caller's own that refits from a buffer and reads a Panel Field (#1467). Its
# covariance moves with the field, so the weights of an optimiser over it show whether the
# read-out received the Panel Fields.
struct PanelStepProbe{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    cache::T
end
function PanelStepProbe(; cache = nothing)
    return PanelStepProbe(cache)
end
function PortfolioOptimisers.reads_panel_fields(::PanelStepProbe)
    return true
end
function PortfolioOptimisers.prior(::PanelStepProbe, X::PortfolioOptimisers.MatNum,
                                   ::Union{Nothing, <:PortfolioOptimisers.MatNum} = nothing,
                                   pnl::Union{Nothing, <:PortfolioOptimisers.AssetPanel} = nothing;
                                   dims::Int = 1, kwargs...)
    v = vec(Statistics.mean(panel_field(pnl, "cap").vals; dims = 1))
    return LowOrderPrior(; X = Matrix(X), mu = vec(Statistics.mean(X; dims = 1)),
                         sigma = Statistics.cov(X) + LinearAlgebra.Diagonal(v .^ 2))
end
# A source of a caller's own that scales each asset by its column number (#2686), and a prior
# that states it. The step folds the scaled returns into the buffer of the prior, so the
# Fold Context must keep the raw rows. The scale differs by asset, so a rebuild that reads the
# buffer moves the weights of an inverse-volatility optimiser.
struct ColumnScaledSource <: PortfolioOptimisers.AbstractReturnsSource end
function PortfolioOptimisers.benchmark_relative_returns(rd::PortfolioOptimisers.ReturnsResult,
                                                        ::ColumnScaledSource)
    return rd.X .* transpose(1:size(rd.X, 2))
end
function PortfolioOptimisers.source_frames(::ColumnScaledSource, ::AbstractString, ::Bool)
    return PortfolioOptimisers.ReturnsFrames()
end
struct ScaledSourceProbe{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    cache::T
end
function ScaledSourceProbe(; cache = nothing)
    return ScaledSourceProbe(cache)
end
function PortfolioOptimisers.returns_source(::ScaledSourceProbe)
    return ColumnScaledSource()
end
function PortfolioOptimisers.prior(::ScaledSourceProbe, X::PortfolioOptimisers.MatNum,
                                   ::Union{Nothing, <:PortfolioOptimisers.MatNum} = nothing,
                                   ::Union{Nothing, <:PortfolioOptimisers.AssetPanel} = nothing;
                                   dims::Int = 1, kwargs...)
    return LowOrderPrior(; X = Matrix(X), mu = vec(Statistics.mean(X; dims = 1)),
                         sigma = Statistics.cov(X))
end
@testset "Optimiser partial fit: the step folds, the read-out runs the batch path" begin
    using Test, PortfolioOptimisers, Clarabel, StableRNGs, Statistics, Dates, LinearAlgebra
    po = PortfolioOptimisers
    rng = StableRNG(20260911)
    T, N, K = 120, 8, 3
    X = randn(rng, T, N) ./ 100 .+ 0.0003
    F = randn(rng, T, K) ./ 100
    Bm = randn(rng, T, N) ./ 100
    Bv = randn(rng, T) ./ 100
    nx = ["A$i" for i in 1:N]
    nf = ["F$i" for i in 1:K]
    ts = Date(2024, 1, 1) .+ Day.(0:(T - 1))
    rd = ReturnsResult(; nx = nx, X = X, ts = ts)
    rdf = ReturnsResult(; nx = nx, X = X, nf = nf, F = F, nb = nx, B = Bm, ts = ts)
    rdv = ReturnsResult(; nx = nx, X = X, nb = ["BM"], B = Bv, ts = ts)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = false, allow_almost = false),
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-10,
                                 "tol_gap_rel" => 1e-10, "tol_feas" => 1e-10))
    rows(r, i) = po.port_opt_view(r, i, :)
    step(opt, r, t) = foldl((o, i) -> partial_fit!(o, rows(r, i:i)), 1:t; init = opt)
    same_fields(a, b) = all(f -> isequal(getfield(a, f), getfield(b, f)),
                            (:nx, :X, :nf, :F, :nb, :B, :ng, :ts, :iv, :ivpa))

    @testset "The reconstitution is exact, field by field" begin
        for r in (rd, rdf, rdv), t in (12, 40, 80)
            o = step(MeanRisk(; opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)), r,
                     t)
            rdp = po.returns_result(o)
            @test same_fields(rdp, rows(r, 1:t))
            @test isnothing(rdp.pnl)
            # A block warm-up is the same state as a row-by-row one.
            blk = partial_fit!(MeanRisk(;
                                        opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                            slv = slv)), rows(r, 1:t))
            @test same_fields(po.returns_result(blk), rdp)
            # The carrier is materialised: a later step leaves it alone.
            o2 = partial_fit!(o, rows(r, (t + 1):(t + 1)))
            @test same_fields(rdp, rows(r, 1:t))
            @test same_fields(po.returns_result(o2), rows(r, 1:(t + 1)))
        end
        # The prior-less heads own the rows themselves.
        for opt in (EqualWeighted(), RandomWeighted(; seed = 1))
            o = step(opt, rdf, 40)
            @test !isnothing(o.cache.X)
            @test same_fields(po.returns_result(o), rows(rdf, 1:40))
        end
        # A host with a prior owns none: the rows live in the prior's buffer.
        o = step(InverseVolatility(), rd, 40)
        @test isnothing(o.cache.X)
        @test po.returns_result(o).X == X[1:40, :]
        # A single-column benchmark beside a prior: the context counts by the benchmark.
        o = step(InverseVolatility(), rdv, 10)
        @test o.cache.n == 10
        @test same_fields(po.returns_result(o), rows(rdv, 1:10))
    end

    @testset "The read-out is pure" begin
        o = step(MeanRisk(; opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)), rd,
                 60)
        before = copy(po.partial_fit_cache(o.opt.pe))
        r1 = optimise(o)
        r2 = optimise(o)
        @test r1.w == r2.w
        after = po.partial_fit_cache(o.opt.pe)
        @test po.sample_buffer(after) == po.sample_buffer(before)
        @test after.buf.n == before.buf.n
        # The read-out hands back a fresh estimator and leaves the folded one folded.
        @test !isnothing(o.opt.cache)
        o3 = partial_fit!(o, rows(rd, 61:61))
        @test po.partial_fit_cache(o3.opt.pe).buf.n == 61
    end

    @testset "The weights agree with batch, per family" begin
        t = 80
        b = rows(rd, 1:t)
        jopt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)
        hopt = HierarchicalOptimiser(; pe = EmpiricalPrior())
        fams = (MeanRisk(; opt = jopt), RiskBudgeting(; opt = jopt),
                HierarchicalRiskParity(; opt = hopt),
                HierarchicalEqualRiskContribution(; opt = hopt), InverseVolatility(),
                EqualWeighted(), RandomWeighted(; seed = 7),
                NestedClustered(; opti = MeanRisk(; opt = jopt),
                                opto = MeanRisk(; opt = jopt)),
                SubsetResampling(; opt = MeanRisk(; opt = jopt), seed = 3, n_subsets = 3,
                                 subset_size = 5))
        for opt in fams
            o = step(opt, rd, t)
            ro = optimise(o)
            rb = optimise(opt, b)
            # A solver reads the folded moments through its own tolerance, so the JuMP
            # families agree to a solver's precision and the rest to the moments' own.
            # `RiskBudgeting` is the knife edge of the family: two solves of the same
            # programme differ by 1.3e-5 in one weight on Julia 1.13 whatever Clarabel
            # tolerance is set, so it takes the width it measures.
            solved = isa(opt, po.AbstractJuMPOptimisationEstimator) ||
                     isa(opt, NestedClustered) ||
                     isa(opt, SubsetResampling)
            atol = isa(opt, RiskBudgeting) ? 5e-5 : (solved ? 1e-5 : 1e-10)
            @test isapprox(ro.w, rb.w; atol = atol)
        end
        # A block warm-up followed by single steps reaches the same weights.
        o = partial_fit!(MeanRisk(; opt = jopt), rows(rd, 1:50))
        o = step(o, rows(rd, 51:t), t - 50)
        @test isapprox(optimise(o).w, optimise(MeanRisk(; opt = jopt), b).w; atol = 1e-5)
    end

    @testset "A benchmark-relative step folds X - B into the prior (#1645, #1651)" begin
        # A prior that states `x_src = ExcessSource()` fits `X - B` in batch. The step folds
        # `X - B` into the prior, and the Fold Context keeps the raw rows, so the read-out
        # rebuilds the raw returns data and each reader subtracts the benchmark itself
        # (ADR 0215, decision 1).
        t = 80
        epx = EmpiricalPrior(; x_src = ExcessSource())
        clx = ClustersEstimator(; x_src = ExcessSource())
        jopt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)
        jexc = JuMPOptimiser(; pe = epx, slv = slv)
        hexc = HierarchicalOptimiser(; pe = epx)
        fams = (MeanRisk(; opt = jexc),
                HierarchicalRiskParity(; opt = hexc,
                                       ser = HierarchicalSeriation(; cle = clx)),
                HierarchicalEqualRiskContribution(; opt = hexc, cle = clx),
                InverseVolatility(; pe = epx),
                NestedClustered(; pe = epx, cle = clx, opti = MeanRisk(; opt = jopt),
                                opto = MeanRisk(; opt = jopt)),
                SubsetResampling(; pe = epx, opt = MeanRisk(; opt = jopt), seed = 3,
                                 n_subsets = 3, subset_size = 5))
        for r in (rdf, rdv), opt in fams
            b = rows(r, 1:t)
            o = step(opt, r, t)
            # The context gives back the raw rows, field by field.
            @test same_fields(po.returns_result(o), b)
            solved = isa(opt, po.AbstractJuMPOptimisationEstimator) ||
                     isa(opt, NestedClustered) ||
                     isa(opt, SubsetResampling)
            @test isapprox(optimise(o).w, optimise(opt, b).w; atol = solved ? 1e-5 : 1e-10)
        end
        # The subtraction is what the step honours: the weights differ from those over `X`.
        o = step(InverseVolatility(; pe = epx), rdv, t)
        @test !isapprox(optimise(o).w, optimise(InverseVolatility(), rows(rdv, 1:t)).w;
                        atol = 1e-6)
        # The Excess Frame with no benchmark refuses at the first step, as in batch.
        @test_throws ArgumentError partial_fit!(InverseVolatility(; pe = epx),
                                                rows(rd, 1:1))
        @test_throws ArgumentError optimise(InverseVolatility(; pe = epx), rows(rd, 1:t))
    end

    @testset "A source of the caller's own keeps the raw rows in the context (#2686)" begin
        # The step folds the matrix of the source into the prior, and that is not the raw
        # returns, so the Fold Context keeps the raw rows, as under `ExcessSource()`. The
        # optimiser and the prior owner of a Pipeline decide it alike.
        t = 40
        b = rows(rd, 1:t)
        probe = ScaledSourceProbe()
        opt = InverseVolatility(; pe = probe)
        o = step(po.update_online_estimator(InverseVolatility(; pe = po.Online(probe))), rd,
                 t)
        @test !isnothing(o.cache.X)
        @test same_fields(po.returns_result(o), b)
        @test isapprox(optimise(o).w, optimise(opt, b).w; rtol = 1e-12)
        seeded = po.update_online_estimator(po.Online(probe))
        pe, cache = po.fold_pipeline_owner(seeded, nothing, b, nothing, false)
        @test !isnothing(cache.X)
        @test isequal(po.returns_result(cache, po.prior_returns_buffer(pe)).X, b.X)
    end

    @testset "A factor prior folds both matrices, and a wrapping prior forwards" begin
        t = 80
        b = rows(rdf, 1:t)
        # A factor prior refits from a pair of buffers, so it is wrapped; the two wrapping
        # priors fold by forwarding and own no buffer, so they are not.
        bl = BlackLittermanPrior(;
                                 views = BlackLittermanViews(; P = [1.0 zeros(1, N - 1)],
                                                             Q = [0.01]))
        for (pe, online) in ((FactorPrior(), po.Online(FactorPrior())),
                             (HighOrderPriorEstimator(), HighOrderPriorEstimator()), (bl, bl))
            opt = InverseVolatility(; pe = pe)
            o = step(po.update_online_estimator(InverseVolatility(; pe = online)), rdf, t)
            @test isapprox(optimise(o).w, optimise(opt, b).w; rtol = 1e-8)
        end
        # `F` is owned once (#1013): a prior whose tree reads it records it in its own
        # buffer and the context keeps none, while a tree that never reads it leaves the
        # column to the context. The read-out's carrier is the same either way.
        ep_f = EntropyPoolingPrior(; pe = FactorPrior())
        o = step(po.update_online_estimator(InverseVolatility(; pe = po.Online(ep_f))), rdf,
                 t)
        @test isnothing(o.cache.F)
        @test po.factor_buffer(po.prior_returns_buffer(o.pe)) == F[1:t, :]
        @test same_fields(po.returns_result(o), b)
        e = step(po.update_online_estimator(InverseVolatility(;
                                                              pe = po.Online(EntropyPoolingPrior()))),
                 rdf, t)
        @test !isnothing(e.cache.F)
        @test isnothing(po.factor_buffer(po.prior_returns_buffer(e.pe)))
        @test same_fields(po.returns_result(e), b)
        # A factor leaf under an optional-argument host, through a JuMP optimiser on a
        # walk-forward with `rd.F` present, against batch.
        mr(pe) = MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv))
        o = step(po.update_online_estimator(mr(po.Online(ep_f))), rdf, t)
        @test isapprox(optimise(o).w, optimise(mr(ep_f), b).w; atol = 1e-5)
        # And the same tree with `rd.F` absent is refused by name at the step, not at the
        # leaf.
        @test_throws po.IsNothingError partial_fit!(po.update_online_estimator(mr(po.Online(ep_f))),
                                                    rows(rd, 1:1))
        # A wrapper two levels down is resolved through the optimiser's warm-up: the host
        # holds a wrapping prior, which holds another, which holds the wrapper.
        nested(pe) = HighOrderPriorEstimator(;
                                             pe = BlackLittermanPrior(; pe = pe,
                                                                      views = bl.views))
        o = step(po.update_online_estimator(InverseVolatility(;
                                                              pe = nested(po.Online(EntropyPoolingPrior())))),
                 rd, t)
        @test isapprox(optimise(o).w,
                       optimise(InverseVolatility(; pe = nested(EntropyPoolingPrior())),
                                rows(rd, 1:t)).w; rtol = 1e-8)
    end

    @testset "A wrapper's cap is the window, and the context follows it" begin
        w = 30
        o = step(po.update_online_estimator(InverseVolatility(;
                                                              pe = po.Online(EmpiricalPrior();
                                                                             max_history = w))),
                 rdf, 80)
        rdp = po.returns_result(o)
        @test same_fields(rdp, rows(rdf, 51:80))
        @test isapprox(optimise(o).w, optimise(InverseVolatility(), rows(rdf, 51:80)).w;
                       rtol = 1e-8)
        # And on a prior-less head the wrapper caps the rows it owns.
        e = step(po.update_online_estimator(po.Online(EqualWeighted(); max_history = w)),
                 rdv, 80)
        @test same_fields(po.returns_result(e), rows(rdv, 51:80))
    end

    @testset "A time-varying panel travels through its masks" begin
        Xg = copy(X)
        amsk = trues(T, N)
        amsk[1:30, 3] .= false          # lists at row 31
        amsk[91:end, 5] .= false        # delists at row 91
        Xg[.!amsk] .= NaN
        pnl = AssetPanel(; amsk = amsk, emsk = copy(amsk))
        rdg = ReturnsResult(; nx = nx, X = Xg, pnl = pnl)
        for t in (60, 100)
            b = rows(rdg, 1:t)
            o = step(EqualWeighted(), rdg, t)
            rdp = po.returns_result(o)
            @test isequal(rdp.X, b.X)
            @test rdp.pnl.amsk == b.pnl.amsk
            @test rdp.pnl.emsk == b.pnl.emsk
            @test optimise(o).w == optimise(EqualWeighted(), b).w
        end
        # A NaN gap folds through a prior to the batch Coverage Universe.
        o = step(MeanRisk(; opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)), rdg,
                 100)
        ro = optimise(o)
        rb = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)),
                      rows(rdg, 1:100))
        @test ro.imsk == rb.imsk
        @test isapprox(ro.w, rb.w; atol = 1e-5)
        # A masks-only panel reaches a meta-optimiser's outer fit: `collapse_asset_panel` used
        # to rebuild it from an empty comprehension, which the panel's constructor refuses.
        nco = NestedClustered(;
                              opti = MeanRisk(;
                                              opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                                  slv = slv)),
                              opto = MeanRisk(;
                                              opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                                  slv = slv)))
        @test isapprox(optimise(step(nco, rdg, 100)).w, optimise(nco, rows(rdg, 1:100)).w;
                       atol = 1e-5)
        # A static panel is pinned and returned as it was given.
        spnl = AssetPanel(; pf = [NumericPanelField(; name = "cap", vals = collect(1.0:N))])
        rds = ReturnsResult(; nx = nx, X = X, pnl = spnl)
        o = step(EqualWeighted(), rds, 20)
        @test po.returns_result(o).pnl.pf[1].vals == spnl.pf[1].vals
        # A refit prior that reads the panel records its Panel Fields and both masks, and
        # `optimise(opt)` with no returns rebuilds the panel from them (#1467).
        emsk = copy(amsk)
        emsk[1:40, 2] .= false
        cap = NumericPanelField(; name = "cap", vals = 1 .+ rand(rng, T, N))
        rdp = ReturnsResult(; nx = nx, X = X,
                            pnl = AssetPanel(; pf = [cap], amsk = amsk, emsk = emsk))
        for t in (35, 100)
            o = step(po.update_online_estimator(InverseVolatility(;
                                                                  pe = po.Online(PanelStepProbe()))),
                     rdp, t)
            b = rows(rdp, 1:t)
            rp = po.returns_result(o)
            @test isequal(only(rp.pnl.pf).vals, only(b.pnl.pf).vals)
            @test rp.pnl.amsk == b.pnl.amsk && rp.pnl.emsk == b.pnl.emsk
            # The read-out reads a view of the buffer and the batch fit reads a matrix, so the
            # weights can differ in the last bit.
            @test isapprox(optimise(o).w,
                           optimise(InverseVolatility(; pe = PanelStepProbe()), b).w;
                           rtol = 1e-12)
        end
    end

    @testset "An implied-volatility surface travels the step with the returns (#1632)" begin
        # The regression of `ImpliedVolatility` reads windows that end at the last
        # observation, so a new row moves every window and nothing of it folds. The buffer
        # that holds the returns records `iv` beside them and pins `ivpa`, and the read-out
        # refits the regression over the rows of the buffer.
        ivm = 0.15 .+ 0.1 .* rand(rng, T, N)
        ivv = collect(range(0.9, 1.3; length = N))
        rdi = ReturnsResult(; nx = nx, X = X, ts = ts, iv = ivm, ivpa = 1.1)
        rdiv = ReturnsResult(; nx = nx, X = X, ts = ts, iv = ivm, ivpa = ivv)
        ivr = ImpliedVolatility(; ppy = 252)
        ivp = ImpliedVolatility(; ppy = 252, predictor = ImpliedVolatilityPremium())
        hopt(pe) = HierarchicalOptimiser(; pe = pe)
        # The regression needs more than four windows of 20 rows (#1796), and 101 rows
        # leave one row that no window covers.
        for r in (rdi, rdiv), t in (101, 120), ce in (ivr, ivp)
            b = rows(r, 1:t)
            carry = EmpiricalPrior(; ce = ce)
            refit = po.Online(EmpiricalPrior(; ce = ce))
            for opt in (InverseVolatility(; pe = carry),
                        po.update_online_estimator(InverseVolatility(; pe = refit)),
                        HierarchicalRiskParity(; opt = hopt(carry)),
                        po.update_online_estimator(HierarchicalRiskParity(; opt = hopt(refit))))
                o = step(opt, r, t)
                # The context gives the surface back, on the carry and on the refit.
                @test same_fields(po.returns_result(o), b)
                # The read-out reads a view of the buffer and the batch fit reads a
                # matrix, so the weights can differ in the last bit.
                @test isapprox(optimise(o).w, optimise(opt, b).w; rtol = 1e-12)
            end
        end
        # A head with no prior keeps the rows, and the surface with them.
        o = step(EqualWeighted(), rdiv, 40)
        @test same_fields(po.returns_result(o), rows(rdiv, 1:40))
        # A cap drops the rows of `iv` with the rows of `X`.
        opt = po.update_online_estimator(InverseVolatility(;
                                                           pe = po.Online(EmpiricalPrior(;
                                                                                         ce = ivr);
                                                                          max_history = 100)))
        o = step(opt, rdi, 120)
        @test po.returns_result(o).iv == ivm[21:120, :]
        @test isapprox(optimise(o).w,
                       optimise(InverseVolatility(; pe = EmpiricalPrior(; ce = ivr)),
                                rows(rdi, 21:120)).w; rtol = 1e-12)
        # The first step pins `ivpa`, and fixes whether the steps carry `iv`.
        o = step(InverseVolatility(; pe = EmpiricalPrior(; ce = ivp)), rdi, 10)
        r11 = rows(rdi, 11:11)
        @test_throws ArgumentError partial_fit!(o,
                                                ReturnsResult(; nx = nx, X = r11.X,
                                                              ts = r11.ts, iv = r11.iv,
                                                              ivpa = 2.0))
        @test_throws ArgumentError partial_fit!(o,
                                                ReturnsResult(; nx = nx, X = r11.X,
                                                              ts = r11.ts))
        # The mask reader leaves the surface to its caller. The exact fold of a covariance
        # estimator ignores it, as its batch fit does (#1643).
        @test isnothing(po.step_active_mask(nothing, r11))
        r5 = rows(rdi, 1:5)
        @test cov(partial_fit!(Covariance(), r5)) == cov(partial_fit!(Covariance(), r5.X))
    end

    @testset "What the step refuses, by name" begin
        r1 = rows(rd, 1:1)
        opt = MeanRisk(; opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv))
        # A finite allocation has no step and no read-out.
        @test_throws ArgumentError partial_fit!(DiscreteAllocation(; slv = slv), r1)
        @test_throws ArgumentError optimise(DiscreteAllocation(; slv = slv))
        # A schedule on the prior, and a schedule of optimisers: a step by hand has no fold.
        @test_throws ArgumentError partial_fit!(MeanRisk(;
                                                         opt = JuMPOptimiser(;
                                                                             pe = TimeDependent([EmpiricalPrior()];
                                                                                                default = EmpiricalPrior()),
                                                                             slv = slv)),
                                                r1)
        @test_throws ArgumentError partial_fit!(TimeDependent([opt]; default = opt), r1)
        # A fitted prior is batch configuration.
        pr = prior(EmpiricalPrior(), rd)
        @test_throws ArgumentError partial_fit!(InverseVolatility(; pe = pr), r1)
        # And it still answers the fold-less entry it always had.
        @test optimise(InverseVolatility(; pe = pr)).w ==
              optimise(InverseVolatility(; pe = pr), rd).w
        # A time-varying Panel Field that the prior does not read.
        tv = AssetPanel(; pf = [NumericPanelField(; name = "cap", vals = ones(1, N))],
                        amsk = trues(1, N), emsk = trues(1, N))
        @test_throws ArgumentError partial_fit!(opt,
                                                ReturnsResult(; nx = nx, X = X[1:1, :],
                                                              pnl = tv))
        # The pinned context, and the column presence.
        o = partial_fit!(opt, r1)
        @test_throws ArgumentError partial_fit!(o,
                                                ReturnsResult(; nx = reverse(nx),
                                                              X = X[2:2, :]))
        @test_throws ArgumentError partial_fit!(o, rows(rdf, 2:2))
        @test_throws ArgumentError partial_fit!(partial_fit!(opt, rows(rdf, 1:1)),
                                                rows(rd, 2:2))
        # `Online` wraps the prior, never the host that holds it.
        @test_throws ArgumentError po.update_online_estimator(po.Online(JuMPOptimiser(;
                                                                                      slv = slv)))
        # An optimiser that has folded nothing has nothing to read out.
        @test_throws ArgumentError optimise(opt)
        @test_throws ArgumentError optimise(EqualWeighted())
        @test_throws ArgumentError po.returns_result(opt)
        # A pinned static panel refuses a later step that carries none, and the message
        # names the panel by its summary rather than by its content.
        spnl = AssetPanel(; pf = [NumericPanelField(; name = "cap", vals = collect(1.0:N))])
        os = partial_fit!(EqualWeighted(),
                          ReturnsResult(; nx = nx, X = X[1:1, :], pnl = spnl))
        err = try
            partial_fit!(os, rows(rd, 2:2))
            nothing
        catch e
            e
        end
        @test isa(err, ArgumentError) && occursin("AssetPanel", err.msg)
        @test !po.pinned_agree(spnl, spnl.pf[1])
        # A state with no rows is refused where the prior's buffer is read.
        @test_throws ArgumentError po.returns_buffer(po.SimpleExpectedReturnsState(; n = 1,
                                                                                   mu = zeros(N)))
    end

    @testset "A returns tracking series: the step refuses it, a batch fit checks its length (#1656)" begin
        t = 40
        bv = X[1:t, :] * fill(inv(N), N)
        te = TrackingError(; tr = ReturnsTracking(; B = bv), err = 0.01)
        trm = TrackingRiskMeasure(; tr = ReturnsTracking(; B = bv))
        mk(pe) = MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv, tr = te))
        # A batch fit over the rows of the series solves.
        @test isa(optimise(mk(EmpiricalPrior()), rows(rdv, 1:t)).retcode,
                  OptimisationSuccess)
        # A batch fit over other rows names both lengths.
        err = try
            optimise(mk(EmpiricalPrior()), rows(rdv, 1:(t + 2)))
            nothing
        catch e
            e
        end
        @test isa(err, ArgumentError) &&
              occursin("$(t) entries", err.msg) &&
              occursin("$(t + 2) rows", err.msg)
        # The step refuses the series before it folds a row, expanding and under a rolling
        # window, whose rows keep the length of the series but not its rows.
        cases = (mk(EmpiricalPrior()) => "opt.cbe.tr.tr",
                 po.update_online_estimator(mk(po.Online(EmpiricalPrior(); max_history = t))) => "opt.cbe.tr.tr",
                 MeanRisk(; r = trm, opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)) => "r.tr",
                 HierarchicalRiskParity(; r = trm, opt = HierarchicalOptimiser(; pe = EmpiricalPrior())) => "r.tr",
                 NestedClustered(; opti = mk(EmpiricalPrior()), opto = MeanRisk(; opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv))) => "opti.opt.cbe.tr.tr")
        for (opt, path) in cases
            err = try
                partial_fit!(opt, rows(rdv, 1:t))
                nothing
            catch e
                e
            end
            @test isa(err, ArgumentError) && occursin("at `$(path)`", err.msg)
        end
        # A weights benchmark reads the rows themselves, so it steps and agrees with batch.
        wt = MeanRisk(;
                      opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv,
                                          tr = TrackingError(;
                                                             tr = WeightsTracking(;
                                                                                  w = fill(inv(N),
                                                                                           N)),
                                                             err = 0.01)))
        @test isapprox(optimise(step(wt, rdv, t)).w, optimise(wt, rows(rdv, 1:t)).w;
                       atol = 1e-6)
    end

    @testset "A data benchmark follows the rows: batch, online, rolling and walk-forward (#1657)" begin
        # `DataBenchmarkTracking` binds to the `B` of the rows that each reader holds, so it equals
        # a returns series of exactly those rows, at every step and in every fold.
        t = 60
        bw = X * fill(inv(N), N) .+ randn(StableRNG(7), T) ./ 1000
        Bh = 0.5 .* X .+ randn(StableRNG(11), T, N) ./ 1000
        rdb = ReturnsResult(; nx = nx, X = X, nb = ["BM"], B = bw, ts = ts)
        rdh = ReturnsResult(; nx = nx, X = X, nb = nx, B = Bh, ts = ts)
        jopt(tr, err; pe = EmpiricalPrior()) = JuMPOptimiser(; pe = pe, slv = slv,
                                                             tr = TrackingError(; tr = tr,
                                                                                err = err))
        te = TrackingRiskMeasure(; tr = DataBenchmarkTracking())
        b, h = rows(rdb, 1:t), rows(rdh, 1:t)
        w0 = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)),
                      b).w
        # The bound binds: the weights leave the unconstrained minimum and sit on it.
        err = 0.85 * expected_risk(te, w0, b)
        mr = MeanRisk(; opt = jopt(DataBenchmarkTracking(), err))
        wd = optimise(mr, b).w
        @test isapprox(expected_risk(te, wd, b), err; rtol = 1e-5)
        @test !isapprox(wd, w0; atol = 1e-3)
        @test isapprox(wd,
                       optimise(MeanRisk(; opt = jopt(ReturnsTracking(; B = bw[1:t]), err)),
                                b).w; atol = 1e-8)
        # The step binds the rows of its buffer, expanding and under `max_history`.
        @test isapprox(optimise(step(mr, rdb, t)).w, wd; atol = 1e-6)
        roll = po.update_online_estimator(MeanRisk(;
                                                   opt = jopt(DataBenchmarkTracking(), err;
                                                              pe = po.Online(EmpiricalPrior();
                                                                             max_history = 30))))
        @test isapprox(optimise(step(roll, rdb, t)).w,
                       optimise(mr, rows(rdb, (t - 29):t)).w; atol = 1e-6)
        # A matrix benchmark bounds the error of (X - B) w, between its minimum and the
        # error of the unconstrained minimum.
        mrr(tr) = MeanRisk(; r = TrackingRiskMeasure(; tr = tr),
                           opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv))
        lo = expected_risk(te, optimise(mrr(DataBenchmarkTracking()), h).w, h)
        hi = expected_risk(te, w0, h)
        @test lo < hi
        mh = MeanRisk(; opt = jopt(DataBenchmarkTracking(), (lo + hi) / 2))
        wh = optimise(mh, h).w
        @test isapprox(expected_risk(te, wh, h), (lo + hi) / 2; rtol = 1e-5)
        @test isapprox(sqrt(sum(abs2, (h.X - h.B) * wh) / (t - 1)), (lo + hi) / 2;
                       rtol = 1e-5)
        @test isapprox(optimise(step(mh, rdh, t)).w, wh; atol = 1e-6)
        # A tracking measure in the objective, and every other head that reads one.
        rt = ReturnsTracking(; B = bw[1:t])
        jt(tr) = jopt(tr, 0.002)
        heads = (mrr, tr -> RiskBudgeting(; opt = jt(tr)),
                 tr -> RelaxedRiskBudgeting(; opt = jt(tr)),
                 tr -> NearOptimalCentring(; r = TrackingRiskMeasure(; tr = tr),
                                           opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                               slv = slv)),
                 tr -> MeanRisk(;
                                r = TrackingRiskMeasure(; tr = tr,
                                                        settings = RiskMeasureSettings(;
                                                                                       ub = Frontier(;
                                                                                                     N = 3))),
                                opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)),
                 tr -> HierarchicalRiskParity(; r = TrackingRiskMeasure(; tr = tr),
                                              opt = HierarchicalOptimiser(;
                                                                          pe = EmpiricalPrior())),
                 tr -> HierarchicalEqualRiskContribution(;
                                                         ri = TrackingRiskMeasure(;
                                                                                  tr = tr),
                                                         ro = TrackingRiskMeasure(;
                                                                                  tr = tr),
                                                         opt = HierarchicalOptimiser(;
                                                                                     pe = EmpiricalPrior())))
        for f in heads
            @test isapprox(optimise(f(DataBenchmarkTracking()), b).w, optimise(f(rt), b).w;
                           atol = 1e-8)
        end
        for f in heads[[1, 6]]
            @test isapprox(optimise(step(f(DataBenchmarkTracking()), rdb, t)).w,
                           optimise(f(DataBenchmarkTracking()), b).w; atol = 1e-6)
        end
        @test isapprox(optimise(step(mrr(DataBenchmarkTracking()), rdh, t)).w,
                       optimise(mrr(DataBenchmarkTracking()), h).w; atol = 1e-6)
        # A prior in the Excess Frame fits on X - B, and a data benchmark would subtract B
        # twice, so the constructor refuses the pair (ADR 0208, decision 3). Returns data
        # with no benchmark has none to track.
        @test_throws ArgumentError jopt(DataBenchmarkTracking(), err;
                                        pe = EmpiricalPrior(; x_src = ExcessSource()))
        @test_throws ArgumentError optimise(mr, rows(rd, 1:t))
        # The online walk-forward equals the batch expanding one, and a rolling fold, whose
        # length every fold shares, tracks its own rows (#1669).
        bcv = IndexWalkForward(40, 20; expand_train = true)
        pb = cross_val_predict(mrr(DataBenchmarkTracking()), rdb, bcv)
        pn = cross_val_predict(mrr(DataBenchmarkTracking()), rdb,
                               OnlineIndexWalkForward(40, 20))
        @test all(isapprox(x.res.w, y.res.w; atol = 1e-6)
                  for (x, y) in zip(pb.pred, pn.pred))
        rcv = IndexWalkForward(40, 20)
        pr = cross_val_predict(mrr(DataBenchmarkTracking()), rdb, rcv)
        own = [optimise(mrr(ReturnsTracking(; B = bw[tr])), rows(rdb, tr)).w
               for tr in split(rcv, rdb).train_idx]
        @test length(own) == length(pr.pred) > 1
        @test all(isapprox(x.res.w, y; atol = 1e-8) for (x, y) in zip(pr.pred, own))
        # A returns series as long as every training window passes the length check at
        # each fold, so the loop refuses it before the folds run. A schedule of one series
        # per fold aligns each fold, and one fold is one batch fit.
        refusal = try
            cross_val_predict(mrr(ReturnsTracking(; B = bw[1:40])), rdb, rcv)
        catch e
            e
        end
        @test isa(refusal, ArgumentError)
        @test occursin("at `r.tr`", refusal.msg) &&
              occursin("DataBenchmarkTracking", refusal.msg)
        tds = TimeDependent([TrackingRiskMeasure(; tr = ReturnsTracking(; B = bw[tr]))
                             for tr in split(rcv, rdb).train_idx])
        pt = cross_val_predict(MeanRisk(; r = tds,
                                        opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                            slv = slv)), rdb, rcv)
        @test all(isapprox(x.res.w, y; atol = 1e-8) for (x, y) in zip(pt.pred, own))
        @test length(cross_val_predict(mrr(ReturnsTracking(; B = bw[1:100])), rdb,
                                       IndexWalkForward(100, 20)).pred) == 1
    end

    @testset "The state merges, copies and slices" begin
        a = step(EqualWeighted(), rdf, 30).cache
        b = step(EqualWeighted(), rows(rdf, 31:60), 30).cache
        m = po.merge_states(a, b)
        @test same_fields(po.returns_result(m, m.X), rows(rdf, 1:60))
        c = copy(a)
        @test same_fields(po.returns_result(c, c.X), po.returns_result(a, a.X))
        @test c.X.X !== a.X.X && c.ts !== a.ts
        v = po.port_opt_view(a, 2:4)
        rv = po.returns_result(v, v.X)
        @test same_fields(rv, po.port_opt_view(rows(rdf, 1:30), 2:4))
        # A single-column benchmark is not indexed by asset, so a slice leaves it alone.
        s = po.port_opt_view(step(EqualWeighted(), rdv, 30).cache, 2:4)
        @test same_fields(po.returns_result(s, s.X), po.port_opt_view(rows(rdv, 1:30), 2:4))
        # A merge of two universes is refused.
        @test_throws ArgumentError po.merge_states(a,
                                                   step(EqualWeighted(),
                                                        ReturnsResult(; nx = reverse(nx),
                                                                      X = X), 5).cache)
        # And the context is rendered under the host only on request.
        @test !(:cache in po.show_fields(EqualWeighted()))
        @test :cache in fieldnames(EqualWeighted)
    end

    @testset "ReturnsBufferState agrees with its docstrings" begin
        RBS = po.ReturnsBufferState
        rdn = ReturnsResult(; nx = nx, X = X, ts = ts)
        fold_head(r, i; kw...) = partial_fit!(RBS(; kw...), rows(r, i); own_returns = true)

        # A merge under a cap keeps the last `max_history` rows of every column, the vector
        # columns included, so it equals one state stepped over both blocks.
        w = 5
        m = po.merge_states(fold_head(rdv, 1:4; max_history = w),
                            fold_head(rdv, 5:8; max_history = w))
        @test (m.X.n, length(m.ts), length(m.B)) == (w, w, w)
        @test m.n == w
        @test same_fields(po.returns_result(m, m.X), rows(rdv, 4:8))
        @test same_fields(po.returns_result(m, m.X),
                          po.returns_result(fold_head(rdv, 1:8; max_history = w),
                                            fold_head(rdv, 1:8; max_history = w).X))
        # The inputs of a merge are left alone.
        a = fold_head(rdv, 1:4)
        b = fold_head(rdv, 5:8)
        po.merge_states(a, b)
        @test (length(a.ts), length(b.ts)) == (4, 4)
        # Two caps, and two states that keep different columns, are refused by name.
        @test_throws ArgumentError po.merge_states(fold_head(rdn, 1:2; max_history = 3),
                                                   fold_head(rdn, 3:4))
        c3 = partial_fit!(RBS(; max_history = 3), rows(rdn, 1:2); own_factors = false)
        @test_throws ArgumentError po.merge_states(c3,
                                                   partial_fit!(RBS(), rows(rdn, 3:4);
                                                                own_factors = false))
        r1 = ReturnsResult(; nx = nx, X = X[1:1, :])
        err = try
            po.merge_states(fold_head(rdn, 1:2), fold_head(r1, 1:1))
            nothing
        catch e
            e
        end
        @test isa(err, ArgumentError) && occursin("`ts`", err.msg)
        @test_throws ArgumentError po.merge_states(fold_head(rdn, 1:2),
                                                   partial_fit!(RBS(), rows(rdn, 3:4)))

        # The first step fixes the presence of a column even when the state keeps none.
        s = partial_fit!(RBS(), r1)
        @test s.n == 1
        @test_throws ArgumentError partial_fit!(s, rows(rdn, 2:2))
        @test_throws ArgumentError partial_fit!(partial_fit!(InverseVolatility(), r1),
                                                rows(rdn, 2:2))
        @test_throws ArgumentError partial_fit!(partial_fit!(InverseVolatility(), r1),
                                                rows(rdv, 2:2))
        # A mask that appears at a later step joins the rows that came with none. Those rows
        # state the universe of their finiteness, so they read as active (#1882).
        amsk = trues(T, N)
        amsk[1:10, 2] .= false
        Xg = copy(X)
        Xg[.!amsk] .= NaN
        rdg = ReturnsResult(; nx = nx, X = Xg, pnl = AssetPanel(; amsk = amsk, emsk = amsk))
        og = partial_fit!(partial_fit!(EqualWeighted(), r1), rows(rdg, 2:2))
        @test Matrix(po.returns_result(og).pnl.amsk) == vcat(trues(1, N), amsk[2:2, :])

        # A head with no prior keeps the active mask alone. The estimation mask, a Panel
        # Field and the implied volatility are dropped, and the weights still equal batch.
        emsk = copy(amsk)
        emsk[:, 3] .= false
        rde = ReturnsResult(; nx = nx, X = Xg, pnl = AssetPanel(; amsk = amsk, emsk = emsk))
        o = step(EqualWeighted(), rde, 20)
        rp = po.returns_result(o)
        @test rp.pnl.amsk == amsk[1:20, :]
        @test rp.pnl.emsk == amsk[1:20, :]
        @test optimise(o).w == optimise(EqualWeighted(), rows(rde, 1:20)).w
        tv = AssetPanel(; pf = [NumericPanelField(; name = "cap", vals = ones(T, N))],
                        amsk = trues(T, N), emsk = trues(T, N))
        o = partial_fit!(EqualWeighted(), ReturnsResult(; nx = nx, X = X, pnl = tv))
        @test isnothing(po.returns_result(o).pnl.pf)
        o = partial_fit!(EqualWeighted(),
                         ReturnsResult(; nx = nx, X = X, iv = fill(0.2, T, N), ivpa = 1.0))
        # The surface travels with the rows, and the first step pins `ivpa` (#1632).
        @test po.returns_result(o).iv == fill(0.2, T, N) && po.returns_result(o).ivpa == 1.0
        # The rows and the context must count the same observations.
        @test_throws DimensionMismatch po.returns_result(fold_head(rdn, 1:3),
                                                         fold_head(rdn, 1:4).X)

        # A copy shares the pinned panel and nothing a fold writes.
        spnl = AssetPanel(; pf = [NumericPanelField(; name = "cap", vals = collect(1.0:N))])
        sp = fold_head(ReturnsResult(; nx = nx, X = X, pnl = spnl, ts = ts), 1:5)
        cp = copy(sp)
        @test cp.pnl === sp.pnl
        @test cp.nx !== sp.nx && cp.ts !== sp.ts && cp.X.X !== sp.X.X

        # A slice copies the columns with no asset axis, so a fold on it leaves the parent
        # alone, and a single integer keeps an axis of one asset.
        sv = fold_head(rdv, 1:10)
        v = po.port_opt_view(sv, [3, 1])
        @test v.nx == ["A3", "A1"]
        @test po.sample_buffer(v.X) == X[1:10, [3, 1]]
        @test v.B == sv.B && v.B !== sv.B && v.ts !== sv.ts
        partial_fit!(v,
                     ReturnsResult(; nx = ["A3", "A1"], X = X[11:11, [3, 1]], nb = ["BM"],
                                   B = Bv[11:11], ts = ts[11:11]); own_returns = true)
        @test (sv.X.n, length(sv.B), length(sv.ts)) == (10, 10, 10)
        v = po.port_opt_view(sv, 2)
        @test v.nx == ["A2"] && po.sample_buffer(v.X) == X[1:10, 2:2]

        # A view of a panel agrees with the panel by content, and a narrower view does not.
        @test po.pinned_agree(po.port_opt_view(spnl, 1:N), spnl)
        @test !isequal(po.port_opt_view(spnl, 1:N), spnl)
        @test !po.pinned_agree(po.port_opt_view(spnl, 1:2), spnl)
        @test po.pinned_agree(nothing, nothing) && !po.pinned_agree(nothing, nx)
        # The message renders names in full and anything else by its summary.
        @test po.pinned_repr(view(nx, 1:2)) == "[\"A1\", \"A2\"]"
        @test po.pinned_repr(nothing) == "nothing"
        @test po.pinned_repr(spnl) == summary(spnl)

        # The vector arm keeps the last `max_history` entries, and changes no entry that the
        # vector before the step reads. The steps share one backing vector while it has room.
        buf = [1, 2, 3]
        @test po.fold_column(buf, 4:6, 4) == [3, 4, 5, 6]
        @test buf == [1, 2, 3]
        c4 = po.fold_column(buf, 4:4, 4)
        c5 = po.fold_column(c4, 5:5, 4)
        @test c4 == [1, 2, 3, 4] && c5 == [2, 3, 4, 5]
        @test parent(c4) === parent(c5) && typeof(c4) === typeof(c5)
        c8 = foldl((c, t) -> po.fold_column(c, t:t, 4), 6:20; init = c5)
        @test c8 == 17:20 && c4 == 1:4 && length(parent(c8)) <= 8
        @test po.fold_column(c5, 9:14, 4) == 11:14 && c5 == 2:5
        @test po.fold_column(nothing, 1:3, nothing) == [1, 2, 3]
        # A block of a wider type gives a new vector, so a time of day is not cut to its day.
        days = [Dates.Date(2024, 1, 1), Dates.Date(2024, 1, 2)]
        times = [Dates.DateTime(2024, 1, 3, 9), Dates.DateTime(2024, 1, 3, 16)]
        @test po.fold_column(days, times, 3) == [days[2]; times]
        @test po.merge_column(days, times, nothing) == [days; times]
        @test length(days) == 2
    end

    @testset "Exogenous Graphs travel the step with the returns (#2286)" begin
        RBS = po.ReturnsBufferState
        edge(v) = ExogenousGraph(; edges = [("A1", "S", v)])
        g1, g2, g3 = edge(0.4), edge(0.5), edge(0.6)
        pos = ExogenousGraphSeries(; ts = [4, 8, 11], graphs = [g1, nothing, g2])
        dated = ExogenousGraphSeries(; ts = ts[[4, 8, 11]], graphs = [g1, nothing, g2])
        # The graph in force at each row, `nothing` where none is.
        function in_force(G, n, t)
            return [begin
                        v = po.graph_view(G, i:i, t)
                        v isa ExogenousGraph ? v : last(v.graphs)
                    end
                    for i in 1:n]
        end
        fold(r, is; kw...) = foldl((s, i) -> partial_fit!(s, rows(r, i); own_returns = true),
                                   is; init = RBS(; kw...))
        for (G, t) in ((g1, nothing), (pos, nothing), (dated, ts))
            rdg = ReturnsResult(; nx = nx, X = X, ts = t, ng = ["g"], G = [G])
            for is in ([1:20], [i:i for i in 1:20], [1:5, 6:9, 10:20]), w in (nothing, 12)
                st = fold(rdg, is; max_history = w)
                r = po.returns_result(st, st.X)
                keep = isnothing(w) ? (1:20) : (9:20)
                b = rows(rdg, keep)
                @test st.n == length(keep)
                @test r.ng == ["g"]
                @test isequal(in_force(r.G[1], st.n, r.ts), in_force(b.G[1], st.n, b.ts))
            end
            # A merge of two blocks is the fold of both, and the inputs stay as they were.
            for w in (nothing, 12)
                a = fold(rdg, [1:9]; max_history = w)
                b = fold(rdg, [10:20]; max_history = w)
                m = po.merge_states(a, b)
                st = fold(rdg, [1:20]; max_history = w)
                @test m.n == st.n && (a.n, b.n) == (9, 11)
                @test isequal(in_force(m.G[1], m.n, m.ts), in_force(st.G[1], st.n, st.ts))
            end
            # No step writes into a graph, so a copy and a slice share it.
            st = fold(rdg, [1:10])
            @test copy(st).G === st.G && copy(st).n == 10
            @test po.port_opt_view(st, [2, 1]).G === st.G
            @test po.port_opt_view(st, [2, 1]).n == 10
        end
        # A block can hold dated keys after its last row. The state after one step holds the
        # keys of the batch view of its rows, with a cap and with none (#2396). The step takes
        # the block itself, because a view of it drops the keys first.
        blk = ReturnsResult(; nx = nx, X = X[1:6, :], ts = ts[1:6], ng = ["g"], G = [dated])
        for w in (nothing, 4)
            st = partial_fit!(RBS(; max_history = w), blk; own_returns = true)
            b = rows(blk, isnothing(w) ? (1:6) : (3:6))
            @test length(st.G[1].ts) == 1
            @test isequal(st.G, b.G)
            @test isequal(po.returns_result(st, st.X).G, b.G)
        end
        # The first step pins the names, and a step that states another graph for a row that
        # holds one is refused.
        rdg = ReturnsResult(; nx = nx, X = X, ng = ["g"], G = [g1])
        st = fold(rdg, [1:10])
        for r in (ReturnsResult(; nx = nx, X = X, ng = ["h"], G = [g1]),
                  ReturnsResult(; nx = nx, X = X),
                  ReturnsResult(; nx = nx, X = X, ng = ["g"], G = [g3]),
                  ReturnsResult(; nx = nx, X = X, ng = ["g"], G = [pos]))
            @test_throws ArgumentError partial_fit!(copy(st), rows(r, 11:11);
                                                    own_returns = true)
        end
        @test_throws ArgumentError po.merge_states(st,
                                                   fold(ReturnsResult(; nx = nx, X = X),
                                                        [11:12]))
        @test_throws DomainError RBS(; n = -1)
        # The rows of an online portfolio selection head carry the graphs too.
        @test po.buffer_returns_result(st).G === st.G
        # A step with no graph holds none.
        st = fold(ReturnsResult(; nx = nx, X = X), [1:3])
        @test isnothing(st.ng) && isnothing(st.G) && st.n == 3
    end
    @testset "An uncertainty set on the seam: own `pe` refits from the buffer, `pe = nothing` reads the folded prior (#1015)" begin
        # ADR 0138. No set takes a step. A set with its own `pe` is refitted over the
        # reconstituted carrier at the read-out, bit-identical to batch because the carrier
        # is; a set with `pe = nothing` is calibrated on the prior the optimiser is solving
        # on, so it folds by composition through the one prior.
        t = 80
        b = rows(rd, 1:t)
        feq(a, b) = typeof(a) == typeof(b) && all(fieldnames(typeof(a))) do f
        x, y = getfield(a, f), getfield(b, f)
        isa(x, po.AbstractUncertaintySetResult) ? feq(x, y) : isequal(x, y)
    end
        feq(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(feq, a, b))
        mk(pe, um, us) = MeanRisk(;
                                  opt = JuMPOptimiser(; pe = pe, slv = slv,
                                                      ret = ArithmeticReturn(; ucs = um)),
                                  r = UncertaintySetVariance(; ucs = us))
        own_m, own_s = DeltaUncertaintySet(), NormalUncertaintySet(; seed = 11,
                                                                   n_sim = 200)
        non_m = DeltaUncertaintySet(; pe = nothing)
        non_s = NormalUncertaintySet(; pe = nothing, seed = 11, n_sim = 200)
        own = mk(EmpiricalPrior(), own_m, own_s)
        non = mk(EmpiricalPrior(), non_m, non_s)

        @testset "Through the optimiser, the two configurations agree under an empirical prior" begin
            # The set's own `pe` is the optimiser's prior, so the two fits are one fit.
            @test isapprox(optimise(own, b).w, optimise(non, b).w; rtol = 1e-5)
            # Under a factor prior they part: the prior-less set is centred on the factor
            # prior's `mu`, the own-`pe` set on the empirical one, which is ADR 0050's
            # example 11 without the hand-arranged `me`.
            bf = rows(rdf, 1:t)
            f_pr = optimise(mk(FactorPrior(), non_m, non_s), bf).pr
            @test mu_ucs(non_m, bf, f_pr).centre === f_pr.mu
            @test mu_ucs(own_m, bf, f_pr).centre == prior(EmpiricalPrior(), bf).mu
            # An intercept regression reproduces the mean, so the two priors part on the
            # covariance, which is what the variance set is calibrated on.
            @test sigma_ucs(non_s, bf, f_pr).centre === f_pr.sigma
            @test !isapprox(f_pr.sigma, prior(EmpiricalPrior(), bf).sigma)
        end

        @testset "After t steps, an own-pe set through the read-out is the batch set, bit for bit" begin
            o = step(own, rd, t)
            @test isapprox(optimise(o).w, optimise(own, b).w; atol = 1e-5)
            # The read-out reconstitutes the carrier the set is fitted on, and the carrier
            # is the batch carrier field by field, so the set is the batch set — the seeded
            # bootstrap included, because `resolve_rng` restarts a private stream per fit.
            rdp = po.returns_result(o)
            # The batch carrier `b` is a view of `X`, and the reconstituted one is a
            # `Matrix` of the same numbers; BLAS sums the two in different orders by an
            # ulp, so the bit-for-bit identity is pinned against the materialised carrier
            # and the view to a tolerance far below any solver's.
            bm = ReturnsResult(; nx = nx, X = X[1:t, :], ts = ts[1:t])
            @test rdp.X == bm.X == b.X
            @test feq(ucs(own_s, rdp), ucs(own_s, bm))
            @test feq(ucs(own_m, rdp), ucs(own_m, bm))
            arch = ARCHUncertaintySet(; seed = 5, n_sim = 30)
            @test feq(ucs(arch, rdp), ucs(arch, bm))
            @test feq(mu_ucs(CharacteristicUncertaintySet(), rdp),
                      mu_ucs(CharacteristicUncertaintySet(), bm))
            @test isapprox(ucs(own_s, rdp)[2].ub, ucs(own_s, b)[2].ub; rtol = 1e-12)
            @test isapprox(ucs(arch, rdp)[1].ub, ucs(arch, b)[1].ub; rtol = 1e-12)
        end

        @testset "After t steps, a prior-less set reads the folded prior, to the moment tolerance" begin
            o = step(non, rd, t)
            ro = optimise(o)
            rb = optimise(non, b)
            @test isapprox(ro.w, rb.w; atol = 1e-5)
            # The prior the set is calibrated on is the folded one, which equals the batch
            # one to the moments' own tolerance.
            @test isapprox(ro.pr.mu, rb.pr.mu; rtol = 1e-10)
            @test isapprox(ro.pr.sigma, rb.pr.sigma; rtol = 1e-10)
            so, sb = ucs(non_s, ro.pr), ucs(non_s, rb.pr)
            @test isapprox(so[1].ub, sb[1].ub; rtol = 1e-8)
            @test isapprox(so[2].lb, sb[2].lb; rtol = 1e-8)
            @test isapprox(so[2].ub, sb[2].ub; rtol = 1e-8)
            @test so[1].centre === ro.pr.mu
            mo, mb = mu_ucs(non_m, ro.pr), mu_ucs(non_m, rb.pr)
            @test isapprox(mo.ub, mb.ub; rtol = 1e-10)
        end

        @testset "Under a Scenario Cap both routes read eoc = (t, t)" begin
            w = 30
            cap = mk(EmpiricalPrior(; max_scenarios = w), non_m, non_s)
            rb = optimise(cap, b)
            @test rb.pr.eoc == (t, t)
            @test size(rb.pr.X, 1) == w
            ro = optimise(step(cap, rd, t))
            @test ro.pr.eoc == (t, t)
            @test size(ro.pr.X, 1) == w
            # The normal set's `T` is the count behind the moments, so the capped set is the
            # uncapped set over the same observations.
            @test po.choose_scaling_parameter(non_s, ro.pr, 1) == t
            unc = optimise(non, b).pr
            @test isapprox(ucs(non_s, rb.pr)[1].ub, ucs(non_s, unc)[1].ub; rtol = 1e-10)
            @test isapprox(ucs(non_s, ro.pr)[1].ub, ucs(non_s, unc)[1].ub; rtol = 1e-8)
            @test isapprox(ro.w, rb.w; atol = 1e-5)
        end
    end
end
