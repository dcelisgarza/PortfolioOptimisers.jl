using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Statistics, Dates, TimeSeries,
      Clarabel, StatsBase, Logging

# Gaps in the benchmark, the implied volatilities and the factor returns, issue #1672, under
# ADR 0117 amended for #1672. The online step drops the same observations, issue #1675.
#
# A gap in a Shared Series, a vector benchmark in the Excess Frame or a factor return that the fit
# reads, drops the observation at the entry of the fit, and keeps every asset. A gap in a
# per-asset series, a matrix benchmark or the implied volatilities, acts as a gap in `X` at
# the same cell.
#
# The oracle of every testset is the same fit on the same panel with the gapped cells removed
# by hand: the observation for a Shared Series, the asset for a per-asset series.

const PO = PortfolioOptimisers

rng = StableRNG(16720001)
T, N, K = 60, 3, 2
X0 = randn(rng, T, N) ./ 100 .+ 0.0005
F0 = randn(rng, T, K) ./ 100
Bv0 = randn(rng, T) ./ 100
Bm0 = randn(rng, T, N) ./ 100
iv0 = 0.2 .+ 0.05 .* rand(rng, T, N)
ts0 = Date(2024, 1, 1) .+ Day.(0:(T - 1))
nx = ["a", "b", "c"]
nf = ["f1", "f2"]
gap = 17
keep = setdiff(1:T, gap)

@testset "A gap in a vector benchmark in the Excess Frame drops the observation" begin
    Bg = copy(Bv0)
    Bg[gap] = NaN
    rdg = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = Bg, ts = ts0)
    rdh = ReturnsResult(; nx = nx, X = X0[keep, :], nb = ["BM"], B = Bv0[keep],
                        ts = ts0[keep])
    # Before #1672 every asset left the Coverage Universe and the prior threw.
    epx = EmpiricalPrior(; x_src = ExcessSource())
    p1 = prior(epx, rdg)
    p2 = prior(epx, rdh)
    @test all(isfinite, p1.sigma)
    @test p1.mu ≈ p2.mu
    @test p1.sigma ≈ p2.sigma
    # A fit that does not read the benchmark keeps every observation.
    @test size(prior(EmpiricalPrior(), rdg).X, 1) == T
    # The optimiser drops the observation once, before every reader.
    opt = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = epx),
                                 ser = HierarchicalSeriation(;
                                                             cle = ClustersEstimator(;
                                                                                     x_src = ExcessSource())))
    @test optimise(opt, rdg).w ≈ optimise(opt, rdh).w
    @test optimise(InverseVolatility(; pe = epx), rdg).w ≈
          optimise(InverseVolatility(; pe = epx), rdh).w
    # The view cuts every field at the same observations, and is idempotent.
    v = PO.shared_series_view(rdg, ExcessSource(), false)
    @test v.ts == ts0[keep]
    @test PO.shared_series_view(v, ExcessSource(), false) === v
    @test PO.shared_series_view(rdg, nothing, false) === rdg
    # A benchmark with a gap at every observation leaves the fit nothing.
    rde = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = fill(NaN, T))
    @test_throws PO.IsEmptyError prior(epx, rde)
end

@testset "A head with no fallback drops a vector benchmark gap for a graph reader" begin
    # Before #1688 the direct method of a head with `fb = nothing` solved on the raw panel,
    # so a graph reader of the data met the gap rows and refused them. Since #1701 the
    # graph reader states its own source: `ExcessSource()` reads `X - B` from the data, and
    # `PriorSource()` reads the prior, which states `ExcessSource()`.
    rng = StableRNG(1679)
    Tg, Ng = 120, 6
    Fg = 0.01 .* randn(rng, Tg, 2)
    Lg = 0.5 .+ rand(rng, Ng, 2)
    Xg = Fg * transpose(Lg) .+ 0.008 .* randn(rng, Tg, Ng) .+ 0.0005
    Bg = 0.9 .* Fg[:, 1] .+ 0.002 .* randn(rng, Tg)
    kg = setdiff(1:Tg, [10, 47])
    nxg = ["A$i" for i in 1:Ng]
    tsg = Date(2020, 1, 1) .+ Day.(0:(Tg - 1))
    Bn = copy(Bg)
    Bn[[10, 47]] .= NaN
    rdg = ReturnsResult(; nx = nxg, X = Xg, nf = nf, F = Fg, nb = ["BM"], B = Bn, ts = tsg)
    rdh = ReturnsResult(; nx = nxg, X = Xg[kg, :], nf = nf, F = Fg[kg, :], nb = ["BM"],
                        B = Bg[kg], ts = tsg[kg])
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    epx = EmpiricalPrior(; x_src = ExcessSource())
    ho(pe) = HierarchicalOptimiser(; pe = pe)
    cl(xs) = ClustersEstimator(; x_src = xs)
    sr(xs) = HierarchicalSeriation(; cle = cl(xs))
    jo(; kw...) = JuMPOptimiser(; pe = epx, slv = slv, kw...)
    heads = (("HierarchicalRiskParity, EmpiricalPrior",
              (xs, fb) -> HierarchicalRiskParity(; opt = ho(epx), ser = sr(xs), fb = fb)),
             ("HierarchicalRiskParity, FactorPrior",
              (xs, fb) -> HierarchicalRiskParity(;
                                                 opt = ho(FactorPrior(;
                                                                      x_src = ExcessSource())),
                                                 ser = sr(xs), fb = fb)),
             ("HierarchicalEqualRiskContribution",
              (xs, fb) -> HierarchicalEqualRiskContribution(; opt = ho(epx), cle = cl(xs),
                                                            fb = fb)),
             ("MeanRisk, a centrality constraint",
              (xs, fb) -> MeanRisk(; opt = jo(; cte = CentralityConstraint(; x_src = xs)),
                                   fb = fb)),
             ("NestedClustered",
              (xs, fb) -> NestedClustered(; pe = epx, cle = ClustersEstimator(; x_src = xs),
                                          opti = MeanRisk(; opt = jo()),
                                          opto = MeanRisk(; opt = jo()), fb = fb)))
    @testset "$name, x_src = $xs, fb = $(typeof(fb))" for (name, f) in heads,
                                                          xs in
                                                          (PriorSource(), ExcessSource()),
                                                          fb in
                                                          (nothing, InverseVolatility())

        res = optimise(f(xs, fb), rdg)
        @test isa(res.retcode, OptimisationSuccess)
        @test isnothing(res.fb)
        @test res.w ≈ optimise(f(xs, fb), rdh).w
    end
end

@testset "A covariance forecast evaluation in the Excess Frame drops the observation" begin
    Bg = copy(Bv0)
    Bg[gap] = NaN
    rdg = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = Bg, ts = ts0)
    rdh = ReturnsResult(; nx = nx, X = X0[keep, :], nb = ["BM"], B = Bv0[keep],
                        ts = ts0[keep])
    cv = IndexWalkForward(20, 5)
    a = covariance_forecast_evaluation(Covariance(), rdg, cv; x_src = ExcessSource())
    b = covariance_forecast_evaluation(Covariance(), rdh, cv; x_src = ExcessSource())
    @test all(isfinite, a.mahalanobis_ratio)
    @test isequal(a.mahalanobis_ratio, b.mahalanobis_ratio)
    @test a.dates == b.dates
end

@testset "An online step drops an observation with a Shared Series gap (#1675)" begin
    # The step keeps the row in the buffer of the prior and in the Fold Context, and marks
    # it, so every fit through the buffer drops it. The call with no data equals the batch
    # fit over the rows folded so far, and the batch fit equals the fit with the gapped row
    # removed by hand.
    using Clarabel
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    rows(r, i) = PO.port_opt_view(r, i, :)
    step(opt, r, t) = foldl((o, i) -> partial_fit!(o, rows(r, i:i)), 1:t; init = opt)
    online(e; kwargs...) = PO.update_online_estimator(PO.Online(e; kwargs...))
    t = 30
    k30 = setdiff(1:t, gap)
    Bg = copy(Bv0)
    Bg[gap] = NaN
    rdg = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = Bg, ts = ts0)
    rdh = ReturnsResult(; nx = nx, X = X0[k30, :], nb = ["BM"], B = Bv0[k30], ts = ts0[k30])

    @testset "A gap of a vector benchmark in the Excess Frame, per family" begin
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
                                 n_subsets = 3, subset_size = 2))
        for opt in fams
            o = step(opt, rdg, t)
            solved = !isa(opt,
                          Union{HierarchicalRiskParity, HierarchicalEqualRiskContribution,
                                InverseVolatility})
            atol = solved ? 1e-8 : 1e-12
            @test isapprox(optimise(o).w, optimise(opt, rows(rdg, 1:t)).w; atol = atol)
            # The batch entry of an estimator with no fallback drops the row too (#1672).
            @test isapprox(optimise(opt, rows(rdg, 1:t)).w, optimise(opt, rdh).w;
                           atol = atol)
            # The Fold Context keeps every row, so the rebuilt data is the data folded.
            @test PO.returns_result(o).ts == ts0[1:t]
        end
        # The refit route marks the row in its buffer, and a rolling window counts every
        # row, as the training window of a batch walk-forward does.
        o = step(PO.update_online_estimator(InverseVolatility(; pe = PO.Online(epx))), rdg,
                 t)
        @test PO.buffer_gap_marks(o.pe.cache) == ((1:t) .== gap)
        @test PO.buffer_fit_count(o.pe.cache) == t - 1
        @test isapprox(optimise(o).w, optimise(InverseVolatility(; pe = epx), rdh).w;
                       atol = 1e-12)
        for w in (20, 10)
            iw = PO.update_online_estimator(InverseVolatility(;
                                                              pe = PO.Online(epx;
                                                                             max_history = w)))
            @test isapprox(optimise(step(iw, rdg, t)).w,
                           optimise(InverseVolatility(; pe = epx),
                                    rows(rdg, (t - w + 1):t)).w; atol = 1e-12)
        end
        # A scenario risk measure pairs the rows of the prior with the last rows of the
        # returns data, and a high order carry folds its co-moments.
        mk() = MeanRisk(;
                        opt = JuMPOptimiser(;
                                            pe = HighOrderPriorEstimator(;
                                                                         pe = EmpiricalPrior(),
                                                                         x_src = ExcessSource()),
                                            slv = slv), r = ConditionalValueatRisk())
        @test isapprox(optimise(step(mk(), rdg, t)).w, optimise(mk(), rdh).w; atol = 1e-8)
        # A first step whose every row has a gap folds nothing into the moments.
        B1 = copy(Bv0)
        B1[1] = NaN
        rd1 = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = B1, ts = ts0)
        rh1 = ReturnsResult(; nx = nx, X = X0[2:t, :], nb = ["BM"], B = Bv0[2:t],
                            ts = ts0[2:t])
        @test isapprox(optimise(step(InverseVolatility(; pe = epx), rd1, t)).w,
                       optimise(InverseVolatility(; pe = epx), rh1).w; atol = 1e-12)
        # A group with no reader in the Excess Frame does not read the benchmark, so the
        # step marks nothing.
        o = step(PO.update_online_estimator(InverseVolatility(;
                                                              pe = PO.Online(EmpiricalPrior()))),
                 rdg, t)
        @test isnothing(o.pe.cache.G)
    end

    @testset "A gap of the factor returns, for a prior that reads them" begin
        Fg = copy(F0)
        Fg[gap, 1] = NaN
        rdf = ReturnsResult(; nx = nx, X = X0, nf = nf, F = Fg, ts = ts0)
        pstep(pe, r, t) = foldl((p, i) -> partial_fit!(p, rows(r, i:i)), 1:t; init = pe)
        p = prior(pstep(online(FactorPrior()), rdf, t))
        q = prior(FactorPrior(), rows(rdf, 1:t))
        @test p.sigma ≈ q.sigma
        @test p.mu ≈ q.mu
        @test size(p.X, 1) == t - 1
        @test p.rr.idx == q.rr.idx
        # A capped buffer counts every row.
        @test prior(pstep(online(FactorPrior(); max_history = 12), rdf, t)).sigma ≈
              prior(FactorPrior(), rows(rdf, (t - 11):t)).sigma
        # The optimiser over the prior, and a host whose co-moments fold.
        iv = PO.update_online_estimator(InverseVolatility(; pe = PO.Online(FactorPrior())))
        @test isapprox(optimise(step(iv, rdf, t)).w,
                       optimise(InverseVolatility(; pe = FactorPrior()), rows(rdf, 1:t)).w;
                       atol = 1e-12)
        h = prior(pstep(HighOrderPriorEstimator(; pe = online(FactorPrior())), rdf, t))
        hb = prior(HighOrderPriorEstimator(; pe = FactorPrior()), rows(rdf, 1:t))
        @test isapprox(h.sk, hb.sk; atol = 1e-15)
        @test isapprox(h.kt, hb.kt; atol = 1e-15)
        # A gap in the first row leaves the first step nothing to fit.
        F1 = copy(F0)
        F1[1, 2] = NaN
        rd1 = ReturnsResult(; nx = nx, X = X0, nf = nf, F = F1, ts = ts0)
        @test prior(pstep(online(FactorPrior()), rd1, t)).sigma ≈
              prior(FactorPrior(), rows(rd1, 1:t)).sigma
        # A buffer whose every row has a gap keeps no observation.
        Fe = fill(NaN, 3, K)
        rde = ReturnsResult(; nx = nx, X = X0[1:3, :], nf = nf, F = Fe, ts = ts0[1:3])
        @test_throws PO.IsEmptyError prior(partial_fit!(online(FactorPrior()), rde))
    end

    @testset "The marks of a buffer travel with its rows" begin
        s = partial_fit!(PO.SampleBufferState(; max_history = 4), [1.0 2; 3 4])
        @test isnothing(s.G)
        # A buffer that never met a gap costs what it cost before the marks existed.
        @test PO.shared_series_buffer(s) === s
        @test !PO.buffer_fits_none(s)
        # Measured through a function barrier, so the call itself is what is counted.
        allocs(f, x) = (f(x); @allocated f(x))
        @test allocs(PO.shared_series_buffer, s) == 0
        @test allocs(PO.buffer_fits_none, s) == 0
        @test allocs(PO.buffer_fit_count, s) == 0
        s = partial_fit!(s, [5.0 6; 7 8; 9 10]; gaps = [false, true, false])
        @test PO.buffer_gap_marks(s) == [false, false, true, false]
        @test PO.sample_buffer(PO.shared_series_buffer(s)) == [3.0 4; 5 6; 9 10]
        @test PO.shared_series_buffer(PO.shared_series_buffer(s)).n == 3
        m = PO.merge_states(s,
                            partial_fit!(PO.SampleBufferState(; max_history = 4), [1.0 1]))
        @test PO.buffer_gap_marks(m) == [false, true, false, false]
        @test PO.buffer_gap_marks(copy(s)) == PO.buffer_gap_marks(s)
        @test PO.buffer_gap_marks(PO.port_opt_view(s, [2])) == PO.buffer_gap_marks(s)
        @test_throws DimensionMismatch partial_fit!(s, [1.0 1]; gaps = [true, false])
        # A block whose marks are all false records none in a buffer that holds none.
        e = partial_fit!(PO.SampleBufferState(; max_history = 4), [1.0 2; 3 4])
        e = partial_fit!(e, [5.0 6; 7 8]; gaps = [false, false])
        @test isnothing(e.G) && e.n == 4
        # A block longer than the cap keeps the marks of the rows it keeps.
        cap = partial_fit!(PO.SampleBufferState(; max_history = 2), [1.0 2; 3 4; 5 6; 7 8];
                           gaps = [true, false, true, false])
        @test PO.buffer_gap_marks(cap) == [true, false]
        @test PO.sample_buffer(cap) == [5.0 6; 7 8]
        # A block with no marks, appended to a buffer that holds them, marks its rows as no gap.
        s = partial_fit!(s, [11.0 12])
        @test PO.buffer_gap_marks(s) == [false, true, false, false]
        @test PO.sample_buffer(s) == [5.0 6; 7 8; 9 10; 11 12]
    end

    @testset "The member rows of a gapped block carry the active mask" begin
        # The members of a carry fold the unmarked rows of the block and the same rows of the
        # active mask, so a block with a gap equals the block without it.
        n = 20
        Xg = X0[1:n, :]
        gp = falses(n)
        gp[7] = true
        rk = findall(!, gp)
        Mg = trues(n, N)
        Mg[3, 2] = false
        Mg[7, 1] = false
        Mg[12, 3] = false
        a = prior(partial_fit!(EmpiricalPrior(), Xg; gaps = gp, amsk = Mg))
        b = prior(partial_fit!(EmpiricalPrior(), Xg[rk, :]; amsk = Mg[rk, :]))
        # The asset whose only hole sits on the dropped row stays in the Coverage Universe,
        # and the two with a hole on a kept row leave it.
        @test isequal(isnan.(a.mu), [false, true, true])
        @test isapprox(a.mu, b.mu; nans = true)
        @test isapprox(a.sigma, b.sigma; nans = true)
        # With no mask the keyword is absent from what the members get, and the rows still go.
        c = prior(partial_fit!(EmpiricalPrior(), Xg; gaps = gp))
        d = prior(partial_fit!(EmpiricalPrior(), Xg[rk, :]))
        @test c.mu ≈ d.mu
        @test c.sigma ≈ d.sigma
        # The mask is read: the same rows without it keep every asset.
        @test all(isfinite, c.mu)
    end

    @testset "A fold of an empty block leaves a co-moment unchanged" begin
        for e in (Coskewness(), Cokurtosis())
            a = partial_fit!(e, X0[1:10, :])
            b = partial_fit!(a, zeros(0, N))
            @test b.cache === a.cache
        end
    end
end

@testset "A gap in the factor returns drops the observation" begin
    Fg = copy(F0)
    Fg[gap, 2] = NaN
    rdg = ReturnsResult(; nx = nx, X = X0, nf = nf, F = Fg, ts = ts0)
    rdh = ReturnsResult(; nx = nx, X = X0[keep, :], nf = nf, F = F0[keep, :],
                        ts = ts0[keep])
    # Before #1672 the factor took `NaN` moments and the row reached the regression.
    re = FactorPrior().re
    q1 = prior(FactorPrior(; re = re), rdg)
    q2 = prior(FactorPrior(; re = re), rdh)
    @test all(isfinite, q1.sigma)
    @test q1.mu ≈ q2.mu
    @test q1.sigma ≈ q2.sigma
    # The row key names the observations that the fit read.
    @test q1.rr.ts == ts0[keep]
    # The regression over a ReturnsResult drops the same observation, and the regression
    # over matrices refuses it by name, because its caller chose the observations.
    @test regression(re, rdg).M ≈ regression(re, rdh).M
    @test_throws PO.IsNonFiniteError regression(re, X0, Fg)
    # A prior that does not read the factor returns keeps every observation.
    @test size(prior(EmpiricalPrior(), rdg).X, 1) == T
    # The optimiser reads the tree of its prior.
    opt = HierarchicalRiskParity(;
                                 opt = HierarchicalOptimiser(; pe = FactorPrior(; re = re)))
    @test optimise(opt, rdg).w ≈ optimise(opt, rdh).w
end

@testset "A gap in a matrix benchmark acts as a gap in X" begin
    Bg = copy(Bm0)
    Bg[gap, 3] = NaN
    amsk = trues(T, N)
    pnl = AssetPanel(; amsk = amsk, emsk = copy(amsk))
    rdg = ReturnsResult(; nx = nx, X = X0, nb = nx, B = Bg, ts = ts0, pnl = pnl)
    # A raw prior reads no benchmark, so it changes nothing.
    @test prior(EmpiricalPrior(), rdg).sigma ≈
          prior(EmpiricalPrior(), ReturnsResult(; nx = nx, X = X0)).sigma
    # In the Excess Frame the cell leaves the Coverage Universe as a gap in X does: the
    # asset is out, and the other assets equal the fit without it.
    epx = EmpiricalPrior(; x_src = ExcessSource())
    p1 = prior(epx, rdg)
    rdh = ReturnsResult(; nx = nx[1:2], X = X0[:, 1:2], nb = nx[1:2], B = Bm0[:, 1:2])
    p2 = prior(epx, rdh)
    @test all(isnan, p1.sigma[3, :])
    @test p1.sigma[1:2, 1:2] ≈ p2.sigma
    # In the Excess Frame the estimation mask marks the cell, for a cross-sectional reader.
    v = PO.shared_series_view(rdg, ExcessSource(), false)
    @test !v.pnl.emsk[gap, 3]
    @test count(!, v.pnl.emsk) == 1
    @test v.pnl.amsk == amsk
    # A product with weights reads the cells that the portfolio reads. Before #1672 a gap
    # at an asset of zero weight gave a `NaN` outer benchmark, because `NaN * 0` is `NaN`.
    wi = [0.5 0.0; 0.5 0.4; 0.0 0.6]
    _, Bo = PO.prepare_outer_rd(rdg, wi, RenormaliseActive())
    Bz = copy(Bg)
    Bz[gap, 3] = 0
    @test all(isfinite, Bo)
    @test Bo ≈ Bz * wi
    @test PO.benchmark_cells(rdg) == Bz
    # A gap in X at the cell is read the same way, and an inactive cell too.
    Xg = copy(X0)
    Xg[gap + 1, 1] = NaN
    amsk2 = trues(T, N)
    amsk2[gap + 2, 2] = false
    rdx = ReturnsResult(; nx = nx, X = Xg, nb = nx, B = Bm0,
                        pnl = AssetPanel(; amsk = amsk2, emsk = amsk2 .& isfinite.(Xg)))
    Bx = copy(Bm0)
    Bx[gap + 1, 1] = 0
    Bx[gap + 2, 2] = 0
    @test PO.benchmark_cells(rdx) == Bx
    # A vector benchmark is a series of the whole portfolio, so it passes through.
    rdv = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = Bv0)
    @test PO.benchmark_cells(rdv) === rdv.B
end

# An estimator whose solve refuses for a reason that is not the window, for the testset below.
struct EmptyRefusal2503 <: PO.AbstractPortfolioOptimiser end
function PO.optimise_once(::EmptyRefusal2503, ::ReturnsResult; kwargs...)
    return throw(PO.IsEmptyError("a refusal that is not the window"))
end
PO.optimise_once(::EmptyRefusal2503, x::Symbol; kwargs...) = x

@testset "A batch solve over a window with no covered asset fails, and the fold holds (#2503)" begin
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    epx = EmpiricalPrior(; x_src = ExcessSource())
    mrx = MeanRisk(; opt = JuMPOptimiser(; pe = epx, slv = slv))
    mrr = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
    # A gap of the matrix benchmark at every asset, each at its own observation, so every
    # window that holds rows 31 to 33 covers no asset in the Excess Frame.
    Bg = copy(Bm0)
    for k in 1:N
        Bg[30 + k, k] = NaN
    end
    rdg = ReturnsResult(; nx = nx, X = X0, nb = nx, B = Bg, ts = ts0)
    # A direct call of the prior keeps the refusal, and its message names the benchmark.
    err = try
        prior(epx, rdg)
    catch e
        e
    end
    @test isa(err, PO.IsEmptyError)
    @test occursin("matrix benchmark", err.msg)
    # The solve fails, with `NaN` weights and the reason of the refusal. The raw frame
    # covers every asset and solves.
    res = optimise(mrx, rdg)
    @test isa(res.retcode, OptimisationFailure)
    @test all(isnan, res.w)
    @test occursin("matrix benchmark", res.retcode.res)
    @test isa(optimise(mrr, rdg).retcode, OptimisationSuccess)
    # The fallback chain runs.
    resf = optimise(MeanRisk(; opt = mrx.opt, fb = EqualWeighted()), rdg)
    @test resf.w == fill(1 / N, N)
    @test isa(resf.fb[1][2].retcode, OptimisationFailure)
    # A walk-forward runs to the end. Each fold whose training rows hold the gaps fails, and
    # the hold-only fallback holds the weights of the fold before it.
    cv = IndexWalkForward(20, 5)
    ex = PO.FLoops.SequentialEx()
    pred = cross_val_predict(mrx, rdg, cv; ex = ex)
    fails = [isa(p.res.retcode, OptimisationFailure) for p in pred.pred]
    trains = split(cv, rdg).train_idx
    @test fails == [any(in(t), 31:33) for t in trains]
    @test any(fails) && !all(fails)
    predh = cross_val_predict(MeanRisk(; opt = mrx.opt, fb = PreviousWeights()), rdg, cv;
                              ex = ex)
    @test all(p -> isa(p.res.retcode, OptimisationSuccess), predh.pred)
    i = findfirst(fails)
    @test predh.pred[i].res.w ≈ predh.pred[i - 1].res.w
    # The flags of an optimiser read the frame of its prior, for an outer estimator and for
    # its configuration. The forms with the defaults read the implied volatilities and take
    # the optimiser as its own group.
    for o in (mrx, mrx.opt)
        @test !any(PO.optimiser_coverage_flags(rdg, o))
        @test PO.optimiser_coverage_flags(rdg, o) ==
              PO.optimiser_coverage_flags(rdg, o, true, o)
        @test PO.optimiser_coverage_flags(rdg, o, false) ==
              PO.optimiser_coverage_flags(rdg, o, false, o)
    end
    @test all(PO.optimiser_coverage_flags(rdg, mrr))
    @test all(PO.optimiser_coverage_flags(rdg, mrr.opt, false))
    # A matrix benchmark reads no group, so the default group shows only under a vector
    # benchmark. A raw prior beside a reader of the Excess Frame drops each row of a gap of
    # the benchmark, because the group of the optimiser holds that reader. The first asset,
    # whose one gap falls on such a row, then stays in the Coverage Universe. With no group
    # it leaves.
    Xv = copy(X0)
    Xv[gap, 1] = NaN
    Bv = copy(Bv0)
    Bv[gap] = NaN
    rdv = ReturnsResult(; nx = nx, X = Xv, nb = ["BM"], B = Bv, ts = ts0)
    ucs = NormalUncertaintySet(; pe = epx)
    mrv = MeanRisk(;
                   opt = JuMPOptimiser(; slv = slv,
                                       pe = EmpiricalPrior(; x_src = DataSource()),
                                       ret = ArithmeticReturn(; ucs = ucs)))
    for o in (mrv, mrv.opt)
        @test all(PO.optimiser_coverage_flags(rdv, o))
        @test all(PO.optimiser_coverage_flags(rdv, o, false))
        @test PO.optimiser_coverage_flags(rdv, o, true, nothing) == [false, true, true]
    end
    # A refusal of a solve whose window covers an asset is not a window with no asset, so
    # it passes through.
    @test_throws PO.IsEmptyError PO.covered_solve(EmptyRefusal2503(), rdg)
    @test isa(PO.covered_solve(EmptyRefusal2503(),
                               ReturnsResult(; nx = nx, X = fill(NaN, T, N))).retcode,
              OptimisationFailure)
    @test_throws PO.IsEmptyError PO.covered_solve(EmptyRefusal2503(), ReturnsResult())
    # Data that is not a `ReturnsResult` reaches the solve unchanged.
    @test PO.covered_solve(EmptyRefusal2503(), :data) === :data
    # The random subsets of a path are drawn in the frame of the optimiser. A gap of the
    # matrix benchmark at assets 1 and 2 in every window leaves asset 3 alone in the Excess
    # Frame, where the raw draw takes any asset.
    Bs = copy(Bm0)
    Bs[5:10:end, 1] .= NaN
    Bs[7:10:end, 2] .= NaN
    rds = ReturnsResult(; nx = nx, X = X0, nb = nx, B = Bs, ts = ts0)
    @test PO.cv_live_assets(rds, mrx) == [3]
    @test PO.cv_live_assets(rds, mrr) == 1:N
    @test PO.cv_live_assets(rds, nothing) == 1:N
    # Price data reads the raw window, whatever the reader.
    dp = Date(2020, 1, 1):Day(1):Date(2020, 1, 4)
    prl = PricesResult(; X = TimeArray(dp, [100.0 50; 101 NaN; 102 52; 103 53], ["A", "B"]))
    @test PO.cv_live_assets(prl, mrx) == PO.cv_live_assets(prl) == [1]
    mrcv = MultipleRandomised(IndexWalkForward(15, 5); subset_size = CountOf(1),
                              n_subsets = 4, window_size = 40, rng = StableRNG(1), seed = 7)
    @test all(==([3]), split(mrcv, rds, mrx).asset_idx)
    @test any(!=([3]), split(mrcv, rds).asset_idx)
    predm = cross_val_predict(mrx, rds, mrcv; ex = ex)
    @test all(p -> isa(p.res.retcode, OptimisationSuccess), predm.pred[1].pred)
    # A Pipeline draws in the frame of the step that owns its rows: a prior step, or the
    # optimiser when it has no prior step. An asset selector before the owner keeps the
    # frame. Any other step before it changes the data, so the draw reads the raw window,
    # and so does a pipeline with no owner or a schedule as its owner.
    px = Pipeline(; steps = (epx, mrr))
    @test PO.cv_live_assets(rds, px) == [3]
    @test PO.cv_live_assets(rds, Pipeline(; steps = (EmpiricalPrior(), mrr))) == 1:N
    @test PO.cv_live_assets(rds, Pipeline(; steps = (mrx,))) == [3]
    @test PO.cv_live_assets(rds, Pipeline(; steps = (CompleteAssetSelector(), epx, mrr))) ==
          [3]
    @test PO.cv_live_assets(rds, Pipeline(; steps = (MissingDataFilter(), epx, mrr))) == 1:N
    @test PO.cv_live_assets(rds, Pipeline(; steps = (MissingDataFilter(),))) == 1:N
    @test PO.cv_live_assets(rds, Pipeline(; steps = (TimeDependent([mrx, mrx]),))) == 1:N
    @test all(==([3]), split(mrcv, rds, px).asset_idx)
    predp = cross_val_predict(px, rds, mrcv; ex = ex)
    @test all(p -> p.rd.nx == ["c"], predp.pred[1].pred)
    # The candidates of a search share one split, so a draw holds only the assets that
    # every candidate can price. The raw candidate then scores the asset of the Excess
    # candidate, and neither candidate fails on a draw that the other can price.
    cands = [mrx, mrr]
    @test PO.cv_live_assets(rds, cands) == [3]
    @test PO.cv_live_assets(rds, [mrr, mrr]) == 1:N
    @test all(==([3]), PO.reader_split(mrcv, rds, cands).asset_idx)
    wfr = PO.reader_split(IndexWalkForward(15, 5), rds, cands)
    @test wfr.train_idx == split(IndexWalkForward(15, 5), rds).train_idx
    gs = search_cross_validation(mrr,
                                 GridSearchCrossValidation(["opt.pe" =>
                                                                [epx, EmpiricalPrior()]];
                                                           cv = mrcv, ex = ex), rds)
    @test all(isfinite, gs.test_scores)
    gsp = search_cross_validation(px,
                                  GridSearchCrossValidation(["steps[1]" =>
                                                                 [epx, EmpiricalPrior()]];
                                                            cv = mrcv, ex = ex), rds)
    @test all(isfinite, gsp.test_scores)
    # A split offers the assets that every candidate can price, so an asset with a gap of
    # the benchmark in the Excess Frame is not scored as a weight of zero.
    wms = PO.asset_scores(WeightMassScorer(; opt = mrx, cv = KFold(; n_folds = 3), ex = ex),
                          rds)
    @test isnan(wms[1]) && isnan(wms[2]) && wms[3] ≈ 1
    @test PO.asset_scores(WeightMassScorer(; opt = mrr, cv = KFold(; n_folds = 3), ex = ex),
                          rds)[1] >= 0
end

@testset "A gap that cuts the weights of a risk measure to zeros fails the solve (#2708)" begin
    # The solve cuts the fixed weights of its tree at the observations that a Shared Series
    # gap keeps. Valid weights whose only positive entry sits on the gap sum to zero after the
    # cut, and the constructor of the cut raised a `DomainError` inside the solve, so the
    # fallback chain did not run. The evaluation now raises a `SingularFitError`, which the
    # solve reads as the failure of the window.
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    Bg = copy(Bv0)
    Bg[gap] = NaN
    rdg = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = Bg, ts = ts0)
    epx = EmpiricalPrior(; x_src = ExcessSource())
    cle = ClustersEstimator(; x_src = ExcessSource())
    wg = zeros(T)
    wg[gap] = 1.0
    r = ConditionalValueatRisk(; w = aweights(wg))
    rv = PO.shared_series_estimator(r, keep, T)
    @test iszero(sum(rv.w))
    @test_throws SingularFitError rv(X0[keep, 1])
    heads = (fb -> MeanRisk(; r = r, opt = JuMPOptimiser(; pe = epx, slv = slv), fb = fb),
             fb -> HierarchicalRiskParity(; r = r, opt = HierarchicalOptimiser(; pe = epx),
                                          ser = HierarchicalSeriation(; cle = cle), fb = fb))
    for mk in heads
        res = optimise(mk(nothing), rdg)
        @test isa(res.retcode, OptimisationFailure)
        @test all(isnan, res.w)
        @test occursin("no entry above zero", res.retcode.res)
        # The fallback chain runs, in a solve and in the step of a Pipeline.
        resf = optimise(mk(EqualWeighted()), rdg)
        @test resf.w == fill(1 / N, N)
        @test isa(resf.fb[1][2].retcode, OptimisationFailure)
        @test fit(Pipeline(; steps = (mk(EqualWeighted()),)), rdg).w == fill(1 / N, N)
    end
    # A weight above zero on a kept observation keeps the solve.
    wk = copy(wg)
    wk[1] = 1.0
    rk = ConditionalValueatRisk(; w = aweights(wk))
    @test isa(optimise(MeanRisk(; r = rk, opt = JuMPOptimiser(; pe = epx, slv = slv)), rdg).retcode,
              OptimisationSuccess)
end

@testset "An online walk-forward with a prior carry reads a gap as the batch walk-forward (#2513)" begin
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    ex = PO.FLoops.SequentialEx()
    mr(pe; fb = nothing) = MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv), fb = fb)
    epx = EmpiricalPrior(; x_src = ExcessSource())
    online = OnlineIndexWalkForward(20, 5)
    # The online walk-forward reaches the batch expanding walk-forward, fold for fold.
    expanding = IndexWalkForward(20, 5; expand_train = true)
    trains = split(expanding, ReturnsResult(; nx = nx, X = X0)).train_idx
    function same_folds(opt, rd)
        a = [p.res for p in cross_val_predict(opt, rd, online).pred]
        b = [p.res for p in cross_val_predict(opt, rd, expanding; ex = ex).pred]
        @test length(a) == length(b) == length(trains)
        for (x, y) in zip(a, b)
            @test typeof(x.retcode) == typeof(y.retcode)
            @test isequal(isnan.(x.w), isnan.(y.w))
            fin = isfinite.(x.w)
            @test isapprox(x.w[fin], y.w[fin]; atol = 1e-8)
        end
        return [isa(x.retcode, OptimisationFailure) for x in a], a
    end
    # A listing gap of one asset, in the raw returns and under an Asset Panel, and a gap of a
    # matrix benchmark at one asset in the Excess Frame. The fold of the carry reads the
    # asset as `NaN` from the row of the gap on, as the expanding batch fit leaves it out.
    Xl = copy(X0)
    Xl[25, 2] = NaN
    am = trues(T, N)
    am[21:35, 3] .= false
    Xp = copy(X0)
    Xp[.!am] .= NaN
    Bs = copy(Bm0)
    Bs[25, 1] = NaN
    for (opt, rd, k) in
        ((mr(EmpiricalPrior()), ReturnsResult(; nx = nx, X = Xl, ts = ts0), 2),
         (mr(EmpiricalPrior()),
          ReturnsResult(; nx = nx, X = Xp, ts = ts0,
                        pnl = AssetPanel(; amsk = am, emsk = copy(am))), 3),
         (mr(epx), ReturnsResult(; nx = nx, X = X0, nb = nx, B = Bs, ts = ts0), 1))
        fails, res = same_folds(opt, rd)
        @test !any(fails)
        @test all(r -> r.w[k] == 0, res[last.(trains) .>= 25])
    end
    # A gap at every asset, each at its own row, so a training window that holds rows 31 to
    # 33 covers no asset: in the raw returns, and in the Excess Frame of a matrix benchmark.
    Xa = copy(X0)
    Bg = copy(Bm0)
    for k in 1:N
        Xa[30 + k, k] = NaN
        Bg[30 + k, k] = NaN
    end
    rda = ReturnsResult(; nx = nx, X = Xa, ts = ts0)
    rdg = ReturnsResult(; nx = nx, X = X0, nb = nx, B = Bg, ts = ts0)
    uncovered = last.(trains) .>= 33
    @test any(uncovered) && !all(uncovered)
    for (pe, rd) in
        ((EmpiricalPrior(), rda), (EmpiricalPrior(; horizon = 1), rda), (epx, rdg),
         (HighOrderPriorEstimator(), rda))
        # The walk runs to the end, and each such fold fails as the batch fold fails.
        fails, res = same_folds(mr(pe), rd)
        @test fails == uncovered
        @test all(r -> all(isnan, r.w), res[uncovered])
        # A hold-only fallback holds the weights of the fold before it, in both walks.
        fails, res = same_folds(mr(pe; fb = PreviousWeights()), rd)
        @test !any(fails)
        i = findfirst(uncovered)
        @test res[i].w ≈ res[i - 1].w
        # A direct read of the carry keeps the refusal of the batch prior.
        pf = PO.partial_fit!(pe, rd)
        @test_throws PO.IsEmptyError prior(pf)
        @test_throws PO.IsEmptyError prior(pe, rd)
        # The solve over the carry refits the prior, and fails as the batch solve does.
        @test PO.read_folded_prior(pf, rd) === pf
        @test isa(optimise(PO.partial_fit!(PO.update_online_estimator(mr(pe)), rd)).retcode,
                  OptimisationFailure)
    end
    # A folded covariance with matrix processing reads `NaN` at every asset of such a window,
    # as a plain folded covariance does, and repairs nothing.
    ce = PO.partial_fit!(PortfolioOptimisersCovariance(), Xa)
    @test all(isnan, cov(ce))
    @test all(isnan, cov(PO.partial_fit!(Covariance(), Xa)))
    sig = fill(NaN, N, N)
    @test PO.matrix_processing_block!(MatrixProcessing(), sig, nothing, N) === sig
    # The read refuses a mean or a covariance with no finite entry when the folded rows
    # cover no asset, and passes one that prices an asset.
    me, ce = SimpleExpectedReturns(), Covariance()
    @test isnothing(PO.assert_carry_covers_an_asset(me, [NaN, 1.0], ce, [NaN 0; 0 1.0],
                                                    falses(2)))
    @test_throws PO.IsEmptyError PO.assert_carry_covers_an_asset(me, [NaN, NaN], ce,
                                                                 [1.0 0; 0 1], falses(2))
    # A member can give `NaN` at every asset of a covered window, and the batch prior returns
    # that estimate, so the read passes it on.
    @test isnothing(PO.assert_carry_covers_an_asset(me, [NaN, NaN], ce, fill(NaN, 2, 2),
                                                    BitVector([false, true])))
    # A read that raises any other error passes it on.
    @test_throws ArgumentError PO.read_folded_prior(EmpiricalPrior(), rda)
end

@testset "The carry check reads the coverage of every folded row (#2547)" begin
    # A carry keeps every row that its members fold, so it refuses a buffer with a cap
    # (#2550). A capped buffer read fewer rows than the members folded: a member that refits
    # and the refit of `read_folded_prior` read the buffer rows alone.
    capbuf = PO.SampleBufferState(; max_history = 20)
    @test_throws ArgumentError PO.PriorCarryState(; buf = capbuf)
    @test_throws ArgumentError EmpiricalPrior(; cache = PO.PriorCarryState(; buf = capbuf))
    function stream(pe, X)
        for t in axes(X, 1)
            pe = PO.partial_fit!(pe, X[t, :])
        end
        return pe
    end
    # Every asset has a gap at an early row. The batch fit over the folded rows covers no
    # asset, and the record of the carry covers none either.
    Xe = copy(X0)
    for k in 1:N
        Xe[1 + k, k] = NaN
    end
    # Under a horizon, a return of -1 has no finite log, so it is a gap of the log rows.
    Xr = copy(X0)
    for k in 1:N
        Xr[1 + k, k] = -1.0
    end
    for (X, kw) in ((Xe, (;)), (Xe, (; horizon = 1)), (Xr, (; horizon = 1)))
        pf = PO.partial_fit!(EmpiricalPrior(; kw...), X)
        @test !any(pf.cache.cmsk)
        @test_throws PO.IsEmptyError prior(EmpiricalPrior(; kw...), X)
        @test_throws PO.IsEmptyError prior(pf)
        @test_throws PO.IsEmptyError prior(stream(EmpiricalPrior(; kw...), X))
    end
    # The arithmetic rows of the same returns cover every asset, in batch and in the stream.
    @test all(isfinite, prior(EmpiricalPrior(), Xr).mu)
    @test all(isfinite, prior(PO.partial_fit!(EmpiricalPrior(), Xr)).mu)
    # The record holds the rule of `coverage_flags` over every row that the members fold:
    # with no panel, with a mask, with an Asset Panel, and with implied volatilities.
    cm(pe) = pe.cache.cmsk
    Xg = copy(X0)
    Xg[5, 1] = NaN
    @test cm(PO.partial_fit!(EmpiricalPrior(), Xg)) ==
          PO.coverage_flags(Xg, nothing) ==
          [false, true, true]
    @test cm(PO.partial_fit!(EmpiricalPrior(), permutedims(Xg); dims = 2)) ==
          PO.coverage_flags(Xg, nothing)
    @test cm(stream(EmpiricalPrior(), Xg)) == PO.coverage_flags(Xg, nothing)
    am = trues(T, N)
    am[7, 2] = false
    @test cm(PO.partial_fit!(EmpiricalPrior(), X0; amsk = am)) ==
          PO.coverage_flags(X0, am) ==
          [true, false, true]
    pv = EmpiricalPrior()
    for t in 1:T
        pv = PO.partial_fit!(pv, X0[t, :]; amsk = am[t, :])
    end
    @test cm(pv) == PO.coverage_flags(X0, am)
    pnl = AssetPanel(; amsk = am, emsk = copy(am))
    rdp = ReturnsResult(; nx = nx, X = X0, ts = ts0, pnl = pnl)
    @test cm(PO.partial_fit!(EmpiricalPrior(), rdp)) == PO.coverage_flags(X0, pnl)
    # No member that folds reads the implied volatilities, so a gap of them leaves the
    # record as the form with no surface gives it.
    ivg = copy(iv0)
    ivg[3, 3] = NaN
    rdv = ReturnsResult(; nx = nx, X = X0, ts = ts0, iv = ivg)
    @test cm(PO.partial_fit!(EmpiricalPrior(), rdv)) ==
          PO.coverage_flags(X0, nothing, nothing) ==
          trues(N)
    @test PO.coverage_flags(X0, ivg, nothing) == [true, true, false]
    # The members drop an observation with a Shared Series gap, and the record drops it too.
    sg = falses(T)
    sg[5] = true
    @test cm(PO.partial_fit!(EmpiricalPrior(), Xg; gaps = sg)) == trues(N)
    @test cm(PO.partial_fit!(EmpiricalPrior(; horizon = 1), Xg; gaps = sg)) == trues(N)
    # A state built from a buffer records the coverage of the rows that the buffer keeps.
    buf = PO.partial_fit!(PO.SampleBufferState(), Xg; amsk = am)
    @test PO.PriorCarryState(; buf = buf).cmsk ==
          PO.coverage_flags(Xg, am) ==
          [false, false, true]
    bufg = PO.partial_fit!(PO.SampleBufferState(), Xg; gaps = sg)
    @test PO.PriorCarryState(; buf = bufg).cmsk == trues(N)
    @test isempty(PO.PriorCarryState().cmsk)
    # A merge joins two records, a copy shares none, and a view slices the record.
    a = PO.partial_fit!(PO.PriorCarryState(), Xg[1:30, :])
    b = PO.partial_fit!(PO.PriorCarryState(), X0[31:end, :]; amsk = am[31:end, :])
    @test a.cmsk == [false, true, true]
    @test b.cmsk == trues(N)
    b = PO.partial_fit!(b, X0[1:2, :]; amsk = BitMatrix([true true false; true true true]))
    @test b.cmsk == [true, true, false]
    m = PO.merge_states(a, b)
    @test m.cmsk == [false, true, false]
    @test PO.partial_fit!(PO.PriorCarryState(), permutedims(X0); dims = 2,
                          amsk = permutedims(am)).cmsk == PO.coverage_flags(X0, am)
    @test PO.merge_states(PO.PriorCarryState(), a).cmsk == a.cmsk
    @test PO.merge_states(PO.PriorCarryState(), a).cmsk !== a.cmsk
    @test PO.merge_states(a, PO.PriorCarryState()).cmsk == a.cmsk
    @test PO.merge_states(a, PO.PriorCarryState()).cmsk !== a.cmsk
    c = copy(a)
    @test c.cmsk == a.cmsk && c.cmsk !== a.cmsk
    @test PO.port_opt_view(b, [1, 3]).cmsk == [true, false]
    @test PO.port_opt_view(b, [false, true, true]).cmsk == [true, false]
    # The check reads the record alone, and only for an estimate with no finite entry.
    me, ce = SimpleExpectedReturns(), Covariance()
    @test_throws PO.IsEmptyError PO.assert_carry_covers_an_asset(me, [1.0, NaN], ce,
                                                                 fill(NaN, 2, 2), falses(2))
    @test isnothing(PO.assert_carry_covers_an_asset(me, [1.0, NaN], ce, [1.0 0; 0 NaN],
                                                    falses(2)))
end

@testset "A read refuses rows that cover no asset where the batch fit refuses them (#3074)" begin
    # No asset is listed on one row, so the window covers no asset. A plain member refuses it.
    # A mask-aware member starts again at each asset and gives `NaN` until its warm-up ends.
    k = T - 3
    am = trues(T, N)
    am[k, :] .= false
    Xh = copy(X0)
    Xh[k, :] .= NaN
    rdh = ReturnsResult(; nx = nx, X = Xh, ts = ts0,
                        pnl = AssetPanel(; amsk = am, emsk = copy(am)))
    rows(r) = PO.port_opt_view(rdh, r, :)
    stream(pe, r) = PO.partial_fit!(PO.partial_fit!(pe, rows(1:20)), rows(21:last(r)))
    quiet(f) = with_logger(f, NullLogger())
    same(a, b) = isapprox(a, b; rtol = 1e-8, nans = true)
    # The fold and the batch fit of `pe` over the rows `1:t` give one low order estimate.
    function agrees(pe, t, priced)
        b, f = quiet(() -> (prior(pe, rows(1:t)), prior(stream(pe, 1:t))))
        return same(b.mu, f.mu) &&
               same(b.sigma, f.sigma) &&
               count(isfinite, b.mu) == (priced ? N : 0)
    end
    function refused(pe, t)
        @test_throws PO.IsEmptyError quiet(() -> prior(pe, rows(1:t)))
        pf = stream(pe, 1:t)
        @test_throws PO.IsEmptyError quiet(() -> prior(pf))
    end
    ewm = ExpWeightedExpectedReturns(; min_obs = 1)
    ewc = ExpWeightedCovariance(; min_obs = 2)
    aware = EmpiricalPrior(; me = ewm, ce = ewc)
    cvg = CoveragePolicy()
    price = PriceLevelExpectedReturns(; stat = ExponentialMovingAverage())
    @testset "$name" for (name, pe) in ("exponentially weighted" => aware,
                                        "under a horizon" =>
                                            EmpiricalPrior(; me = ewm, ce = ewc, horizon = 5),
                                        "coverage policies" =>
                                            EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = cvg),
                                                           ce = Covariance(; cvg = cvg)),
                                        "a price level" => EmpiricalPrior(; me = price, ce = ewc),
                                        "a window" => EmpiricalPrior(;
                                                                     me = WindowedExpectedReturns(; me = ewm,
                                                                                                  window = 30),
                                                                     ce = WindowedCovariance(; ce = ewc, window = 30)),
                                        "a composite covariance" => EmpiricalPrior(; me = ewm,
                                                                                   ce = PortfolioOptimisersCovariance(; ce = ewc)),
                                        "a prior that fits again" =>
                                            EmpiricalPrior(; me = PriorExpectedReturns(; pe = aware),
                                                           ce = ewc),
                                        "a prior that folds" => EmpiricalPrior(;
                                                                               me = PriorExpectedReturns(; pe = aware,
                                                                                                         step_rule = FoldOnStep()),
                                                                               ce = ewc))
        @test agrees(pe, k - 1, true)
        @test agrees(pe, k, false)
    end
    # The exponentially weighted estimate comes back after the row.
    @test agrees(aware, T, true)
    # One plain member is enough for the refusal, in the mean or in the covariance.
    @testset "$name" for (name, pe) in ("a plain mean" => EmpiricalPrior(; ce = ewc),
                                        "a plain covariance" => EmpiricalPrior(; me = ewm))
        @test agrees(pe, k - 1, true)
        refused(pe, k)
        refused(pe, T)
    end
    # A plain co-moment refuses the rows also where the low order block prices each asset.
    @testset "$name" for (name, kte, ske) in
                         (("both co-moments", Cokurtosis(), Coskewness()),
                          ("a cokurtosis", Cokurtosis(), nothing),
                          ("a coskewness", nothing, Coskewness()))
        hop = HighOrderPriorEstimator(; pe = aware, kte = kte, ske = ske)
        @test agrees(hop, k - 1, true)
        refused(hop, k)
        refused(hop, T)
    end
    @testset "The members that refuse" begin
        @test PO.refuses_empty_coverage(SimpleExpectedReturns())
        @test PO.refuses_empty_coverage(Cokurtosis())
        @test !PO.refuses_empty_coverage(nothing)
        # The batch verb of a member that did not fold refuses the rows itself.
        @test !PO.refuses_empty_coverage(Covariance(; deviation = DownsideDeviation()))
        @test !PO.reads_active_mask(Coskewness()) &&
              PO.reads_active_mask(Coskewness(; cvg = cvg))
        @test PO.reads_active_mask(WindowedExpectedReturns(; me = ewm)) &&
              !PO.reads_active_mask(WindowedExpectedReturns())
        @test PO.reads_active_mask(price) &&
              !PO.reads_active_mask(PriceLevelExpectedReturns(; stat = MovingAverage()))
    end
end

@testset "The read of a high order prior gives the `NaN` estimate of the batch fit (#3074)" begin
    # A co-moment whose mean cannot fit the rows prices no asset. The batch fit gives the
    # `NaN` estimate with its cause (#2604, #2646), and the read does the same.
    wme = ShrunkExpectedReturns(;
                                ce = RegimeAdjustedExpWeightedCovariance(;
                                                                         centring = PreCentred()))
    bop = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya())
    for (me, X, cause) in
        ((wme, X0[1:10, :], r"no finite co-moment"), (bop, X0[1:3, :], r"prices no asset"))
        pe = HighOrderPriorEstimator(; kte = Cokurtosis(; me = me),
                                     ske = Coskewness(; me = me))
        b = @test_logs (:warn, cause) match_mode = :any prior(pe, X)
        pf = PO.partial_fit!(pe, X)
        f = @test_logs (:warn, cause) match_mode = :any prior(pf)
        for pr in (b, f)
            @test PO.prices_no_asset(pr)
            @test isnothing(pr.kt) && isnothing(pr.sk)
        end
    end
end

@testset "The `NaN` estimate of a high order prior keeps the marks of a Shared Series cut (#3074)" begin
    # The cut leaves 3 rows of 3 assets, so the mean of the cokurtosis prices no asset. A
    # reader pairs the rows of the estimate with the data through the marks.
    me = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya())
    pe = HighOrderPriorEstimator(; pe = EmpiricalPrior(), kte = Cokurtosis(; me = me),
                                 ske = nothing, x_src = ExcessSource())
    Bg = Bv0[1:4]
    Bg[2] = NaN
    rd = ReturnsResult(; nx = nx, X = X0[1:4, :], nb = ["BM"], B = Bg, ts = ts0[1:4])
    b = @test_logs (:warn, r"prices no asset") match_mode = :any prior(pe, rd)
    pf = PO.partial_fit!(pe, rd)
    f = @test_logs (:warn, r"prices no asset") match_mode = :any prior(pf)
    for pr in (b, f)
        @test PO.prices_no_asset(pr)
        @test size(pr.X, 1) == 3
        @test pr.ss_gaps == ((1:4) .== 2)
    end
end

@testset "A covered window with no finite covariance gives the NaN estimate in batch and online (#2551)" begin
    # One row covers every asset, and its covariance is `NaN` at every entry. The batch fit
    # returns that estimate, as the fit from a state does, and no LAPACK error reaches the
    # caller. Before #2551 each batch call below raised `ArgumentError` from LAPACK.
    X1 = X0[1:1, :]
    @testset "$(nameof(typeof(mk())))" for mk in (EmpiricalPrior, HighOrderPriorEstimator)
        pb = prior(mk(), X1)
        pf = prior(PO.partial_fit!(mk(), X1))
        @test all(isnan, pb.sigma)
        @test all(isfinite, pb.mu)
        @test isequal(pb.mu, pf.mu)
        @test isequal(pb.sigma, pf.sigma)
    end
    ce = PortfolioOptimisersCovariance()
    @testset "$f" for f in (cov, cor)
        sb = f(ce, X1)
        @test all(isnan, sb)
        @test isequal(f(ce, X1, nothing), sb)
        @test isequal(f(PO.partial_fit!(ce, X1)), sb)
    end
end

@testset "A wrapped ImpliedVolatility on a gapped panel" begin
    # `CorrelationCovariance` gives the panel and the surface to the estimator that it holds,
    # whose panel method reduces the two together.
    ce = CorrelationCovariance(;
                               ce = ImpliedVolatility(; ppy = 252,
                                                      predictor = ImpliedVolatilityPremium()))
    pe = EmpiricalPrior(; ce = ce)
    # A gap in X: the fit reduces `iv` with `X`. Before #1672 the wrapped estimator
    # read three columns of `iv` against two of `X`, and threw a DimensionMismatch.
    Xg = copy(X0)
    Xg[gap, 3] = NaN
    s1 = Statistics.cov(ce, Xg, nothing; iv = iv0, ivpa = 1.2)
    s2 = Statistics.cov(ce, X0[:, 1:2]; iv = iv0[:, 1:2], ivpa = 1.2)
    @test all(isnan, s1[3, :])
    @test s1[1:2, 1:2] ≈ s2
    p1 = prior(pe, ReturnsResult(; nx = nx, X = Xg, iv = iv0, ivpa = 1.2))
    p2 = prior(pe,
               ReturnsResult(; nx = nx[1:2], X = X0[:, 1:2], iv = iv0[:, 1:2], ivpa = 1.2))
    @test p1.sigma[1:2, 1:2] ≈ p2.sigma
    # A gap in iv: the asset leaves the Coverage Universe of a fit that reads the surface,
    # and a vector premium takes the same slice. Before #1672 the fit threw.
    ivg = copy(iv0)
    ivg[gap, 2] = NaN
    s3 = Statistics.cov(ce, X0, nothing; iv = ivg, ivpa = [1.1, 1.2, 1.3])
    s4 = Statistics.cov(ce, X0[:, [1, 3]]; iv = iv0[:, [1, 3]], ivpa = [1.1, 1.3])
    @test all(isnan, s3[2, :])
    @test s3[[1, 3], [1, 3]] ≈ s4
    p3 = prior(pe, ReturnsResult(; nx = nx, X = X0, iv = ivg, ivpa = [1.1, 1.2, 1.3]))
    @test all(isnan, p3.sigma[2, :])
    # A fit that does not read the surface keeps the asset.
    @test all(isfinite, Statistics.cov(Covariance(), X0, nothing; iv = ivg))
    # The same holds for a prior over the plain default: its surface has a gap, and the
    # asset stays, with the moments of the fit on the data without the surface.
    rdg = ReturnsResult(; nx = nx, X = X0, iv = ivg, ivpa = [1.1, 1.2, 1.3])
    p4 = prior(EmpiricalPrior(), rdg)
    @test all(isfinite, p4.sigma)
    @test p4.sigma ≈ prior(EmpiricalPrior(), ReturnsResult(; nx = nx, X = X0)).sigma
    # The wrapped surface reads the gap in the surface through every wrapper above it.
    ce2 = PortfolioOptimisersCovariance(; ce = ce)
    p5 = prior(EmpiricalPrior(; ce = ce2), rdg)
    @test all(isnan, p5.sigma[2, :])
    @test p5.sigma[[1, 3], [1, 3]] ≈ p3.sigma[[1, 3], [1, 3]]
    # No estimator of the library holds a pair, so no verb reaches the method for a pair
    # (#1919). It reads the value the pair holds.
    @test PO.reads_implied_volatility("iv" => ImpliedVolatility(; ppy = 252))
    @test !PO.reads_implied_volatility("iv" => Covariance())
    # The walk over the fields allocates nothing, because each moment fit through a panel
    # reads it (#2384). It still finds a surface nested under a wrapper.
    ce0 = PortfolioOptimisersCovariance()
    PO.reads_implied_volatility(ce0)
    @test @allocated(PO.reads_implied_volatility(ce0)) == 0
    @test !PO.reads_implied_volatility(ce0) && PO.reads_implied_volatility(ce2)
end

@testset "A collapse of the implied volatilities reads the finite active cells" begin
    w = [0.5, 0.25, 0.25]
    ivg = copy(iv0)
    ivg[gap, 2] = NaN
    r = PO.collapse_fold_rate(ivg, w, nothing)
    @test all(isfinite, r)
    # The gap counts as an inactive member of its row, and the row renormalises.
    @test r[gap] ≈ (0.5 * ivg[gap, 1] + 0.25 * ivg[gap, 3]) / 0.75
    @test r[keep] ≈ ivg[keep, :] * w
    # The meta-optimiser collapse and the fold collapse agree.
    W = reshape(w, :, 1)
    @test vec(PO.collapse_rate(ivg, W, nothing, RenormaliseActive())) ≈ r
    amsk = trues(T, N)
    amsk[gap + 1, 1] = false
    pnl = AssetPanel(; amsk = amsk, emsk = copy(amsk))
    r2 = PO.collapse_fold_rate(iv0, w, pnl)
    @test r2[gap + 1] ≈ (0.25 * iv0[gap + 1, 2] + 0.25 * iv0[gap + 1, 3]) / 0.5
end

@testset "MissingDataFilter counts the gaps of the benchmark, the factors and iv" begin
    d = Date(2020, 1, 1):Day(1):Date(2020, 1, 6)
    Xp = TimeArray(d, [100.0 50; 101 51; 102 52; 103 53; 104 54; 105 55], ["A", "B"])
    Bp = TimeArray(d, [10.0, 11, NaN, 13, 14, 15], ["BM"])
    Fp = TimeArray(d, [1.0, 2, 3, 4, NaN, 6], ["f"])
    ivp = TimeArray(d, [0.2 0.3; 0.2 NaN; 0.2 0.3; 0.2 0.3; 0.2 0.3; 0.2 0.3], ["A", "B"])
    pr = PricesResult(; X = Xp, B = Bp, F = Fp, iv = ivp)
    # A gap in a one-column benchmark or a factor misses every asset of its observation.
    @test PO.shared_gap_rows(pr) == [false, false, true, false, true, false]
    res = fit_preprocessing(MissingDataFilter(; row_t = 0.5), pr)
    out = apply_preprocessing(res, pr)
    @test timestamp(out.X) == d[[1, 2, 4, 6]]
    # The default threshold drops no observation, so the default output does not change.
    @test timestamp(apply_preprocessing(fit_preprocessing(MissingDataFilter(), pr), pr).X) ==
          collect(d)
    # A gap in the implied volatility of an asset is a missing observation of that asset.
    @test fit_preprocessing(MissingDataFilter(; col_t = 0.1), pr).nx == [:A]
    @test fit_preprocessing(MissingDataFilter(; col_t = 0.1), PricesResult(; X = Xp)).nx ==
          [:A, :B]
    # So does a gap in the own column of a per-asset benchmark.
    Bm = TimeArray(d, [10.0 20; 11 21; 12 22; 13 23; 14 NaN; 15 25], ["BA", "BB"])
    @test fit_preprocessing(MissingDataFilter(; col_t = 0.1),
                            PricesResult(; X = Xp, B = Bm)).nx == [:A]
    @test !any(PO.shared_gap_rows(PricesResult(; X = Xp, B = Bm)))
    # A series that holds no entry at a timestamp of X has a gap there.
    Fs = TimeArray(d[[1, 2, 3, 5, 6]], [1.0, 2, 3, 5, 6], ["f"])
    @test PO.shared_gap_rows(PricesResult(; X = Xp, F = Fs)) ==
          [false, false, false, true, false, false]
    # The stepped filter counts the same cells.
    mdf, _ = PO.partial_fit_transform(MissingDataFilter(; col_t = 0.1), pr)
    @test fit_preprocessing(mdf).nx == [:A]
end

@testset "A Cross-Sectional Factor Prior carry drops a benchmark gap in the Excess Frame (#1675)" begin
    # The carry computes its exposures, its histories and its lags from the observations
    # that the batch fit keeps, and its buffer keeps every row with its mark.
    include(joinpath(@__DIR__, "parity_harness.jl"))
    rows(r, i) = PO.port_opt_view(r, i, :)
    rdp = parity_panel(; T = 120, N = 15, seed = 1377).rd
    mpass(f) = CompositeExposure(; descriptors = [Passthrough(; field = f)],
                                 outlier = nothing, scoring = nothing, family = "style")
    factors = ["market" => ConstantExposure(), "style1" => mpass("style1"),
               "style2" => mpass("style2")]
    est() = CrossSectionalFactorPrior(; lambda = 1, factors = factors, min_assets = 5,
                                      x_src = ExcessSource())
    Bp = randn(StableRNG(16750001), 120) ./ 200
    # One gap inside a block and one at the first row of a block.
    Bp[60] = NaN
    Bp[91] = NaN
    rdb = ReturnsResult(; nx = rdp.nx, X = rdp.X, nf = rdp.nf, F = rdp.F, nb = ["BM"],
                        B = Bp, ne = rdp.ne, E = rdp.E, ts = rdp.ts, iv = rdp.iv,
                        ivpa = rdp.ivpa, pnl = rdp.pnl)
    pe = foldl((p, (a, b)) -> PO.fold_prior(p, rows(rdb, a:b)),
               ((1, 50), (51, 90), (91, 120)); init = est())
    @test PO.buffer_fit_count(pe.cache.buf) == 118
    p = prior(pe)
    q = prior(est(), rdb)
    @test isequal(isnan.(p.sigma), isnan.(q.sigma))
    @test isapprox(filter(isfinite, p.sigma), filter(isfinite, q.sigma); atol = 1e-12)
    @test isapprox(filter(isfinite, p.mu), filter(isfinite, q.mu); atol = 1e-12)
    @test p.rr.idx == q.rr.idx
end

@testset "A prior records the observations of a Shared Series cut (#1744)" begin
    # After a cut, no part of a prior stated which observation of the returns data each row
    # of its `X` is. Three readers paired the wrong rows: a graph reader of the prior returns
    # with the raw returns data, an online fallback, and the row key of the prior of an
    # optimiser. The prior now records the dropped observations in `ss_gaps`.
    using Clarabel
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    rows(r, i) = PO.port_opt_view(r, i, :)
    step(opt, r) = foldl((o, i) -> partial_fit!(o, rows(r, i:i)), 1:size(r.X, 1);
                         init = opt)
    Fg = copy(F0)
    Fg[gap, 1] = NaN
    # The surface is `NaN` at the dropped observation alone, so a reader that pairs it with
    # a row of the prior refuses it.
    ivg = copy(iv0)
    ivg[gap, 1] = NaN
    rdg = ReturnsResult(; nx = nx, X = X0, nf = nf, F = Fg, iv = ivg, ivpa = 1.1)
    pr = prior(FactorPrior(), rdg)

    @testset "The marks and the row key of a prior" begin
        @test findall(pr.ss_gaps) == [gap]
        @test length(pr.ss_gaps) == T
        @test pr.rr.idx == keep
        # A fit that drops nothing records nothing.
        @test isnothing(prior(FactorPrior(),
                              ReturnsResult(; nx = nx, X = X0, nf = nf, F = F0)).ss_gaps)
        @test isnothing(prior(EmpiricalPrior(), rdg).ss_gaps)
        # A high order prior answers the marks of the prior that it wraps.
        hp = prior(HighOrderPriorEstimator(; pe = FactorPrior()), rdg)
        @test hp.ss_gaps == pr.ss_gaps
        @test hp.rr.idx == keep
        # A view on the assets keeps the marks, which live on the observations.
        @test PO.port_opt_view(pr, 1:2).ss_gaps == pr.ss_gaps
        # A second cut composes with the first: the prior read the `T - 1` observations
        # that a first cut kept, and dropped one more.
        rd2 = rows(rdg, keep)
        F2 = copy(rd2.F)
        F2[3, 2] = NaN
        p2 = prior(FactorPrior(), ReturnsResult(; nx = nx, X = rd2.X, nf = nf, F = F2))
        @test findall(p2.ss_gaps) == [3]
        p3 = PO.shared_series_record(p2, keep, T)
        @test findall(p3.ss_gaps) == [3, gap]
        @test p3.rr.idx == setdiff(keep, 3)
    end

    @testset "The constructor checks the marks" begin
        Xs = X0[1:4, 1:2]
        mu = vec(Statistics.mean(Xs; dims = 1))
        sigma = Statistics.cov(Xs)
        @test isnothing(LowOrderPrior(; X = Xs, mu = mu, sigma = sigma).ss_gaps)
        @test LowOrderPrior(; X = Xs, mu = mu, sigma = sigma,
                            ss_gaps = [false, true, false, false, false]).ss_gaps ==
              [false, true, false, false, false]
        # Marks with no gap are refused, so the cut data is always shorter than the marks.
        @test_throws ArgumentError LowOrderPrior(; X = Xs, mu = mu, sigma = sigma,
                                                 ss_gaps = falses(5))
        # The rows of `X` are the last kept observations, so the marks keep at least that many.
        @test_throws DimensionMismatch LowOrderPrior(; X = Xs, mu = mu, sigma = sigma,
                                                     ss_gaps = [true, true, false, false])
    end

    @testset "A graph reader pairs iv by the marks" begin
        # The window is short enough that the regression of the 59 kept rows has more than
        # four windows.
        ive = ImpliedVolatility(; ppy = 252,
                                predictor = ImpliedVolatilityRegression(; window = 10))
        clp = ClustersEstimator(; ce = ive, x_src = PriorSource())
        ref = clusterise(clp, pr; iv = ivg[keep, :], ivpa = 1.1)
        # Before #1744 the last rows of iv paired row `gap` of iv with row `gap - 1` of
        # `pr.X`, and the call raised an `IsNonFiniteError`.
        @test clusterise(clp, pr; rd = rdg, iv = rdg.iv, ivpa = 1.1).res.order ==
              ref.res.order
        pick = PO.implied_volatility_picker
        @test pick(pr, pr.X, ivg) == ivg[keep, :]
        n = 20
        Xn = pr.X[(end - n + 1):end, :]
        @test pick(pr, Xn, ivg) == ivg[keep[(end - n + 1):end], :]
        # The data after the cut has fewer rows than the marks, so its last rows pair.
        @test pick(pr, Xn, ivg[keep, :]) == ivg[keep[(end - n + 1):end], :]
        @test PO.prior_data_rows(rdg, T, n) == (T - n + 1):T
        # A head that holds the result cuts the marked observations, as a head that fits
        # the prior does.
        hrp(pe) = optimise(HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pe),
                                                  ser = HierarchicalSeriation(; cle = clp)),
                           rdg)
        @test hrp(pr).w ≈ hrp(FactorPrior()).w
    end

    @testset "An optimiser maps the prior that it fits back to the data" begin
        # Before #1744 the optimiser cut `rd` before its prior, so the key counted the
        # positions of the cut data, `1:(T - 1)`.
        heads = (InverseVolatility(; pe = FactorPrior()),
                 MeanRisk(; opt = JuMPOptimiser(; pe = FactorPrior(), slv = slv)),
                 HierarchicalRiskParity(;
                                        opt = HierarchicalOptimiser(; pe = FactorPrior())),
                 HierarchicalEqualRiskContribution(;
                                                   opt = HierarchicalOptimiser(;
                                                                               pe = FactorPrior())))
        @testset "$(nameof(typeof(h)))" for h in heads
            res = optimise(h, rdg)
            @test res.pr.ss_gaps == pr.ss_gaps
            @test res.pr.rr.idx == keep
            @test res.pr.sigma ≈ pr.sigma
        end
        # A prior result keeps the record of the data that it read.
        res = optimise(InverseVolatility(; pe = pr), rdg)
        @test res.pr.ss_gaps == pr.ss_gaps
        @test res.pr.rr.idx == keep
        @test PO.intersect_kept_rows([1, 2, 4], [2, 3, 4]) == [2, 4]
    end

    @testset "An online fallback reads the rows of its own rule" begin
        rdf = ReturnsResult(; nx = nx, X = X0, nf = nf, F = Fg)
        # Infeasible bounds, so the fallback answers.
        bad = WeightBounds(; lb = fill(0.5, N), ub = ones(N))
        mk(pe) = MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv, wb = bad),
                          fb = InverseVolatility())
        b = optimise(mk(FactorPrior()), rdf)
        o = optimise(step(PO.update_online_estimator(mk(PO.Online(FactorPrior()))), rdf))
        # The fallback holds an EmpiricalPrior, which reads no factor return, so it reads
        # every observation in batch and online.
        @test b.w ≈ optimise(InverseVolatility(), rdf).w
        @test o.w ≈ b.w
        # The read-out of the head itself still cuts the marked observation.
        ok(pe) = MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv))
        ro = optimise(step(PO.update_online_estimator(ok(PO.Online(FactorPrior()))), rdf))
        rb = optimise(ok(FactorPrior()), rdf)
        @test isapprox(ro.w, rb.w; rtol = 1e-6)
        @test ro.pr.ss_gaps == rb.pr.ss_gaps
        @test ro.pr.rr.idx == rb.pr.rr.idx == keep
    end
end

struct DynamicWeights1960 <: PO.AbstractDynamicWeights end

@testset "Fixed observation weights lose the observations of a Shared Series gap (#1960)" begin
    # Before #1960 the drop cut the returns data and left the weights of the estimators at
    # the full length, so `StatsBase` raised a bare `DimensionMismatch`. The oracle is the
    # same fit with the gapped observation removed by hand from the data and from the
    # weights (ADR 0229).
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    Bg = copy(Bv0)
    Bg[gap] = NaN
    Fg = copy(F0)
    Fg[gap, 2] = NaN
    rdB = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = Bg)
    rdBk = ReturnsResult(; nx = nx, X = X0[keep, :], nb = ["BM"], B = Bv0[keep])
    rdF = ReturnsResult(; nx = nx, X = X0, nf = nf, F = Fg)
    rdFk = ReturnsResult(; nx = nx, X = X0[keep, :], nf = nf, F = F0[keep, :])
    w = aweights(rand(StableRNG(19600001), T) .+ 0.1)
    cov_w(w) = PortfolioOptimisersCovariance(;
                                             ce = Covariance(; w = w,
                                                             me = SimpleExpectedReturns(;
                                                                                        w = w)))
    emp(w) = EmpiricalPrior(; ce = cov_w(w), me = SimpleExpectedReturns(; w = w))
    emp_x(w) = EmpiricalPrior(; ce = cov_w(w), me = SimpleExpectedReturns(; w = w),
                              x_src = ExcessSource())

    @testset "A prior: $name" for (name, f, rd, rdk) in
                                  (("EmpiricalPrior", emp_x, rdB, rdBk),
                                   ("HighOrderPriorEstimator",
                                    w -> HighOrderPriorEstimator(; pe = emp(w),
                                                                 kte = Cokurtosis(; w = w),
                                                                 ske = Coskewness(; w = w),
                                                                 x_src = ExcessSource()),
                                    rdB, rdBk),
                                   ("EntropyPoolingPrior",
                                    w -> EntropyPoolingPrior(; pe = emp(w), w = w,
                                                             x_src = ExcessSource()), rdB,
                                    rdBk),
                                   ("FactorPrior",
                                    w -> FactorPrior(; pe = emp(w),
                                                     ve = SimpleVariance(; w = w),
                                                     re = StepwiseRegression(;
                                                                             target = PO.LinearModel(;
                                                                                                     kwargs = (;
                                                                                                               weights = w)))),
                                    rdF, rdFk))
        p1 = prior(f(w), rd)
        p2 = prior(f(w[keep]), rdk)
        @test p1.mu ≈ p2.mu
        @test p1.sigma ≈ p2.sigma
    end

    @testset "A regression and an uncertainty set" begin
        re(w) = StepwiseRegression(; target = PO.LinearModel(; kwargs = (; weights = w)))
        @test regression(re(w), rdF).L ≈ regression(re(w[keep]), rdFk).L
        uc(w) = NormalUncertaintySet(; pe = emp_x(w), seed = 1)
        @test mu_ucs(uc(w), rdB).ub ≈ mu_ucs(uc(w[keep]), rdBk).ub
        @test sigma_ucs(uc(w), rdB).ub ≈ sigma_ucs(uc(w[keep]), rdBk).ub
        @test ucs(uc(w), rdB)[2].lb ≈ ucs(uc(w[keep]), rdBk)[2].lb
    end

    @testset "An optimiser: $name" for (name, f) in (("MeanRisk",
                                                      w -> MeanRisk(;
                                                                    r = ConditionalValueatRisk(; w = w),
                                                                    opt = JuMPOptimiser(; pe = emp_x(w),
                                                                                        slv = slv,
                                                                                        ret = LogarithmicReturn(;
                                                                                                                w = w)))),
                                                     ("MeanRisk LowOrderMoment",
                                                      w -> MeanRisk(; r = LowOrderMoment(; w = w),
                                                                    opt = JuMPOptimiser(; pe = emp_x(w),
                                                                                        slv = slv))),
                                                     ("HierarchicalRiskParity",
                                                      w -> HierarchicalRiskParity(;
                                                                                  r = ConditionalValueatRisk(;
                                                                                                             w = w),
                                                                                  opt = HierarchicalOptimiser(;
                                                                                                              pe = emp_x(w)),
                                                                                  ser = HierarchicalSeriation(;
                                                                                                              cle = ClustersEstimator(;
                                                                                                                                      ce = cov_w(w),
                                                                                                                                      x_src = ExcessSource())))),
                                                     ("InverseVolatility",
                                                      w -> InverseVolatility(; pe = emp_x(w))))
        o1 = optimise(f(w), rdB)
        o2 = optimise(f(w[keep]), rdBk)
        @test isapprox(o1.w, o2.w; rtol = 1e-5)
    end

    @testset "A buffer drops the weights of the marked observation" begin
        mkb(w) = EmpiricalPrior(; ce = cov_w(w), me = SimpleExpectedReturns(; w = w),
                                x_src = ExcessSource())
        o = PO.update_online_estimator(PO.Online(mkb(w)))
        o = partial_fit!(o, ReturnsResult(; nx = nx, X = X0[1:30, :], B = Bg[1:30]))
        o = partial_fit!(o, ReturnsResult(; nx = nx, X = X0[31:T, :], B = Bg[31:T]))
        p1 = prior(o)
        p2 = prior(mkb(w[keep]), rdBk)
        @test p1.mu ≈ p2.mu
        @test p1.sigma ≈ p2.sigma
        # A buffer with no mark leaves the estimator as it is.
        state = PO.prior_returns_buffer(o)
        clean = PO.shared_series_buffer(state)
        @test PO.shared_series_buffer_estimator(o.ce, clean) === o.ce
        @test first(PO.buffer_refit_members(o, clean)) === o
        # A member that folds keeps its state.
        folded = PO.update_online_estimator(PO.Online(EmpiricalPrior(;
                                                                     x_src = ExcessSource())))
        @test PO.buffer_refit_member(folded.me, state) === folded.me
    end

    @testset "The cut of one weights field" begin
        obs = trues(T)
        obs[gap] = false
        # A weight vector of the wrong length raises, and is not cut short with no message.
        @test_throws DimensionMismatch prior(emp_x(aweights(rand(T + 5))), rdB)
        @test_throws DimensionMismatch PO.observed_weights(aweights(rand(T - 1)), obs)
        # Weights that store a range keep their type (the defect that #1959 left).
        wr = PO.observed_weights(aweights(1.0:T), obs)
        @test wr isa StatsBase.AnalyticWeights
        @test wr == (1.0:T)[keep]
        @test PO.observed_weights(nothing, obs) === nothing
        @test PO.observed_weights(w, trues(T)) === w
        # A dynamic weight resolves on the sample that the fit reads, so the cut keeps it.
        @test PO.observed_weights(DynamicWeights1960(), obs) isa DynamicWeights1960
        # A set of positions indexes with no length check, as a window does.
        @test PO.obs_weights_index(w, 1:5) == w[1:5]
        @test PO.shared_series_estimator(emp(w), nothing, T) isa EmpiricalPrior
        est, rdv = PO.shared_series_fit(emp(w), rdBk, ExcessSource(), false)
        @test est.me.w === w && rdv === rdBk
    end

    @testset "A hand-written cut: $(nameof(typeof(x)))" for (x, get_w) in
                                                            ((PO.LinearModel(;
                                                                             kwargs = (;
                                                                                       weights = w)),
                                                              y -> y.kwargs.weights),
                                                             (PO.GeneralisedLinearModel(;
                                                                                        kwargs = (;
                                                                                                  weights = w)),
                                                              y -> y.kwargs.weights),
                                                             (ElasticNet(; w = w,
                                                                         ve = SimpleVariance(;
                                                                                             w = w)),
                                                              y -> y.ve.w),
                                                             (LowOrderMoment(; w = w),
                                                              y -> y.w),
                                                             (HighOrderMoment(; w = w,
                                                                              ve = SimpleVariance(;
                                                                                                  w = w)),
                                                              y -> y.ve.w),
                                                             (LogarithmicReturn(; w = w),
                                                              y -> y.w),
                                                             (ArithmeticReturn(;
                                                                               ucs = NormalUncertaintySet(;
                                                                                                          pe = emp(w))),
                                                              y -> y.ucs.pe.me.w),
                                                             (UncertaintySetVariance(;
                                                                                     ucs = NormalUncertaintySet(;
                                                                                                                pe = emp(w))),
                                                              y -> y.ucs.pe.ce.ce.w),
                                                             (RiskTrackingRiskMeasure(;
                                                                                      tr = WeightsTracking(;
                                                                                                           w = fill(1 /
                                                                                                                    N,
                                                                                                                    N)),
                                                                                      r = ConditionalValueatRisk(;
                                                                                                                 w = w)),
                                                              y -> y.r.w),
                                                             (PipelineStep(; est = emp(w),
                                                                           writes = :prior),
                                                              y -> y.est.me.w),
                                                             (JuMPOptimiser(; pe = emp(w),
                                                                            slv = slv),
                                                              y -> y.pe.me.w),
                                                             (InverseVolatility(;
                                                                                pe = emp(w)),
                                                              y -> y.pe.me.w))
        obs = trues(T)
        obs[gap] = false
        @test get_w(PO.obs_weights_view(x, obs)) == w[keep]
        @test get_w(PO.obs_weights_view(x, obs)) isa StatsBase.AnalyticWeights
    end
    @test PO.obs_weights_view(PO.LinearModel(), trues(T)) isa PO.LinearModel
end

@testset "The pin of a Choice Rule on a buffer drops the weights of the marked observation (#1964)" begin
    # Before #1964 the pin fitted the buffer with the marked observation dropped and the
    # fixed weights of the regression target at the full length, so the target raised. The
    # oracle is the batch fit with the observation removed by hand from the data and from the
    # weights. The step keeps the weights of every observation of the buffer, because a later
    # buffer marks other observations.
    Fg = copy(F0)
    Fg[gap, 2] = NaN
    rdF = ReturnsResult(; nx = nx, X = X0, nf = nf, F = Fg)
    rdFk = ReturnsResult(; nx = nx, X = X0[keep, :], nf = nf, F = F0[keep, :])
    w = aweights(rand(StableRNG(19640001), T) .+ 0.1)
    online(est) = PO.update_online_estimator(PO.Online(est))
    sw(w) = StepwiseRegression(; target = PO.LinearModel(; kwargs = (; weights = w)),
                               choice = PinnedChoice())
    dr(w) = DimensionReductionRegression(; dr_target = PCA(; kwargs = (; maxoutdim = 1)),
                                         ve = SimpleVariance(; w = w),
                                         target = PO.LinearModel(;
                                                                 kwargs = (; weights = w)),
                                         choice = PinnedChoice())
    oracle = [PO._regression(sw(w[keep]), X0[keep, i], F0[keep, :]) for i in 1:N]

    @testset "A regression: $name" for (name, re, get_w) in (("StepwiseRegression", sw,
                                                              x -> x.target.kwargs.weights),
                                                             ("DimensionReductionRegression", dr, x -> x.ve.w))
        e = partial_fit!(online(FactorPrior(; re = re(w))), rdF)
        p1 = prior(e)
        p2 = prior(FactorPrior(; re = re(w[keep])), rdFk)
        @test p1.mu ≈ p2.mu
        @test p1.sigma ≈ p2.sigma
        @test !PO.pending_choice(e)
        @test get_w(e.re) === w
    end

    @testset "A host: $name" for (name, host, read) in (("EntropyPoolingPrior",
                                                         w -> EntropyPoolingPrior(; pe = FactorPrior(; re = sw(w))),
                                                         e -> e.pe.re),
                                                        ("OpinionPoolingPrior",
                                                         w -> OpinionPoolingPrior(;
                                                                                  pes = [EntropyPoolingPrior(;
                                                                                                             pe = FactorPrior(;
                                                                                                                              re = sw(w)))]),
                                                         e -> e.pes[1].pe.re))
        re = read(partial_fit!(online(host(w)), rdF))
        @test re.included == oracle
        @test re.target.kwargs.weights === w
    end

    # A buffer that keeps one observation pins nothing yet, and the step keeps `proj` empty.
    d = partial_fit!(online(FactorPrior(; re = dr(w[1:2]))),
                     ReturnsResult(; nx = nx, X = X0[(gap - 1):gap, :], nf = nf,
                                   F = Fg[(gap - 1):gap, :]))
    @test isnothing(d.re.proj)
    @test PO.adopt_pinned_choice(nothing, nothing) === nothing
end

@testset "A ReturnsTracking series loses the benchmark return of the marked observation (#1964)" begin
    # Before #1964 the solve dropped the observation and the series kept its full length,
    # so `tracking_benchmark` refused it. A benchmark return at a dropped observation drops
    # with it, as an observation weight does.
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    Bg = copy(Bv0)
    Bg[gap] = NaN
    rdB = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = Bg)
    rdBk = ReturnsResult(; nx = nx, X = X0[keep, :], nb = ["BM"], B = Bv0[keep])
    b = randn(StableRNG(19640002), T) ./ 100
    jo(; kwargs...) = JuMPOptimiser(; pe = EmpiricalPrior(; x_src = ExcessSource()),
                                    slv = slv, kwargs...)
    trm(b) = MeanRisk(; r = TrackingRiskMeasure(; tr = ReturnsTracking(; B = b)),
                      opt = jo())
    te(b) = MeanRisk(;
                     opt = jo(;
                              tr = TrackingError(; tr = ReturnsTracking(; B = b),
                                                 err = 0.05)))
    @testset "$name" for (name, f) in (("TrackingRiskMeasure", trm), ("TrackingError", te))
        @test isapprox(optimise(f(b), rdB).w, optimise(f(b[keep]), rdBk).w; rtol = 1e-6)
    end
    obs = trues(T)
    obs[gap] = false
    @test PO.obs_weights_view(ReturnsTracking(; B = b), obs).B == b[keep]
    @test PO.obs_weights_view(ReturnsTracking(; B = b), 1:5).B == b[1:5]
    # A series of the wrong length raises, and is not cut short with no message.
    @test_throws DimensionMismatch PO.obs_weights_view(ReturnsTracking(; B = b[keep]), obs)
end

@testset "The cut reaches a phylogeny, a centrality constraint and a prior mean adapter (#1960, R35 of #1817)" begin
    # R35 of #1817 found that the cut of #1960 stopped at five types outside the tags, so a
    # covariance or a mean with fixed weights under them raised a bare `DimensionMismatch`
    # at a Shared Series gap. The oracle is the same fit with the gapped observation removed
    # by hand from the data and from the weights (ADR 0229).
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    Bg = copy(Bv0)
    Bg[gap] = NaN
    rdB = ReturnsResult(; nx = nx, X = X0, nb = ["BM"], B = Bg)
    rdBk = ReturnsResult(; nx = nx, X = X0[keep, :], nb = ["BM"], B = Bv0[keep])
    w = aweights(rand(StableRNG(18173501), T) .+ 0.1)
    cov_w(w) = PortfolioOptimisersCovariance(; ce = Covariance(; w = w))
    net(w) = NetworkEstimator(; ce = cov_w(w))
    sdp(w) = SemiDefinitePhylogenyEstimator(; pl = net(w))
    cnt(w) = CentralityConstraint(; A = CentralityEstimator(; pl = net(w)))
    jo(; kwargs...) = JuMPOptimiser(; pe = EmpiricalPrior(; x_src = ExcessSource()),
                                    slv = slv, kwargs...)
    @testset "An optimiser with $name" for (name, f) in (("ple", w -> jo(; ple = sdp(w))),
                                                         ("cte", w -> jo(; cte = cnt(w))))
        o1 = optimise(MeanRisk(; opt = f(w)), rdB)
        o2 = optimise(MeanRisk(; opt = f(w[keep])), rdBk)
        @test isapprox(o1.w, o2.w; rtol = 1e-6)
    end
    @testset "A prior with a PriorExpectedReturns" begin
        pe(w) = EmpiricalPrior(;
                               me = PriorExpectedReturns(;
                                                         pe = EmpiricalPrior(;
                                                                             me = SimpleExpectedReturns(;
                                                                                                        w = w))),
                               x_src = ExcessSource())
        @test prior(pe(w), rdB).mu ≈ prior(pe(w[keep]), rdBk).mu
    end
    obs = trues(T)
    obs[gap] = false
    @testset "The cut of $(nameof(typeof(x)))" for (x, get_w) in
                                                   ((sdp(w), y -> y.pl.ce.ce.w),
                                                    (IntegerPhylogenyEstimator(;
                                                                               pl = net(w)),
                                                     y -> y.pl.ce.ce.w),
                                                    (CentralityEstimator(; pl = net(w)),
                                                     y -> y.pl.ce.ce.w),
                                                    (cnt(w), y -> y.A.pl.ce.ce.w),
                                                    (PriorExpectedReturns(;
                                                                          pe = EmpiricalPrior(;
                                                                                              me = SimpleExpectedReturns(;
                                                                                                                         w = w))),
                                                     y -> y.pe.me.w))
        @test get_w(PO.obs_weights_view(x, obs)) == w[keep]
        @test get_w(PO.obs_weights_view(x, obs)) isa StatsBase.AnalyticWeights
    end
    # The bound of a centrality constraint weights the assets, so the cut leaves it whole.
    wa = aweights(fill(1.0, N))
    cc = CentralityConstraint(; A = CentralityEstimator(; pl = net(w)),
                              B = MeanValue(; w = wa))
    @test PO.obs_weights_view(cc, obs).B.w === wa
end
