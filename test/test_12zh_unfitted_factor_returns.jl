#=
The Unfitted Return Mask of the Cross-Sectional Factor Prior (#2439).

The regression of an observation states some factor returns with no data: the return of a factor
that no asset of positive weight loads on there, and of an Unseen Member. The fit marks them in
`csr.uf`. Under the default `MaskedUnfittedReturn()` the factor prior reads a gap there, and under
`UnmaskedUnfittedReturn()` it reads the stated value, as before #2439. The block keeps the stated
value under both rules. A column that `DependentColumnDrop()` dropped as a combination of the
others has data, so its zero is an observation under both rules (#3192).

The panel is the one of #1606: the only asset in Utilities delists after data row 225, which is
fitted row 175, and a larger market cap of Energy from row 150 moves the automatic dropped member.
=#
include(joinpath(@__DIR__, "parity_harness.jl"))
include(joinpath(@__DIR__, "parity_grid.jl"))

# A matrix processing step that records the sample it gets, so a test reads what `f_mp` reads.
struct SeenFactorSample <: PortfolioOptimisers.AbstractMatrixProcessingAlgorithm
    X::Base.RefValue{Matrix{Float64}}
end
function PortfolioOptimisers.matrix_processing_algorithm!(alg::SeenFactorSample,
                                                          sigma::AbstractMatrix,
                                                          X::AbstractMatrix; kwargs...)
    alg.X[] = copy(X)
    return sigma
end

@testset "The Unfitted Return Mask of the Cross-Sectional Factor Prior (#2439)" begin
    po = PortfolioOptimisers
    dlf = ["market" => ConstantExposure(),
           "industry" => OneHotExposure(; field = "industry", family = "industry"),
           "size" => CompositeExposure(; descriptors = [LogMarketCap()], family = "style")]
    beta = "beta" => CompositeExposure(;
                                       descriptors = [ExpWeightedMarketBeta(; half_life = 10,
                                                                            agg_obs = 5,
                                                                            group = "industry")],
                                       family = "style")
    function energy_panel(from, x)
        d = parity_panel(; T = 300, N = 60, seed = 1601).rd
        lvl = ["Banks", "Energy", "Software"]
        ind = [i == 3 ? "Utilities" : lvl[mod(i - 1, 3) + 1] for i in 1:size(d.X, 2)]
        po.panel_field(d.pnl, "market_cap").vals[from:end, ind .== "Energy"] .*= x
        return d
    end
    rows(r, i) = po.port_opt_view(r, i, :)
    dl = energy_panel(150, 4.0)
    rd = rows(dl, 1:300)
    function csp(; alg = PseudoInverseFallback(), unseen = ZeroUnseenMember(),
                 ufmask = MaskedUnfittedReturn(), factors = [dlf; beta],
                 families = ["industry" => nothing], lambda = PrecisionBlend())
        return CrossSectionalFactorPrior(; factors = factors, families = families,
                                         min_assets = 5, unseen = unseen, pe = GRID_PE,
                                         ufmask = ufmask, lambda = lambda,
                                         cre = CrossSectionalLinearRegression(;
                                                                              solve = alg))
    end
    fit(pe, r = rd) = prior(pe, r)

    @testset "The mark names each factor return that the fit states with no data" begin
        # The rank test of `DependentColumnDrop()` drops a column wherever a beta that shrinks
        # to its industry is a function of the industry columns, and the column of Utilities
        # after its asset delists. The first kind has data, so the mark leaves it.
        pd = fit(csp(; alg = DependentColumnDrop(), unseen = SolvedUnseenMember()))
        uf = pd.rr.csr.uf
        @test count(pd.rr.csr.dc) == 220
        # The mark is on the raw axis, and the regression holds no column of the dropped member.
        ret = po.retained_factor_indices(pd.rr.fcb)
        @test size(uf, 2) == length(pd.rr.nf) == length(ret) + 1
        @test all(pd.rr.csr.dc[uf[:, ret]])
        k = findfirst(==("industry=Utilities"), pd.rr.nf)
        u = findfirst(==(k), ret)
        @test findall(view(uf, :, k)) == 177:250
        @test count(uf) == 74
        # Under the solve of least norm the column of Utilities is zero once the lagged ratio
        # of the member is zero, and the solve gives it a round-off return there. Under
        # `SolvedUnseenMember()` the row before has a ratio, so the solve states its return
        # through the zero-sum condition, and the mark leaves it.
        pz = fit(csp())
        @test findall(view(pz.rr.csr.uf, :, k)) == 176:250
        @test count(pz.rr.csr.uf) == 75
        @test maximum(abs, pz.rr.csr.f[176:250, u]) < 1e-14
        ps = fit(csp(; unseen = SolvedUnseenMember()))
        @test findall(view(ps.rr.csr.uf, :, k)) == 177:250
        # The mark reads the design alone, so it does not depend on the solve algorithm.
        @test uf == ps.rr.csr.uf
        # The fit keeps the stated values, so the block does not depend on the rule.
        pu = fit(csp(; ufmask = UnmaskedUnfittedReturn()))
        @test pz.rr.csr.f == pu.rr.csr.f
        @test pz.rr.fr == pu.rr.fr
        @test pz.f_pr.X == pu.f_pr.X
        @test pz.rr.csr.uf == pu.rr.csr.uf
    end

    @testset "The factor prior reads a gap under the default and the stated value otherwise" begin
        # Without a family the factor prior reads the factor returns of the regression on the
        # raw axis, so its moments compare with a fit of the factor prior on them. At
        # `lambda = 1` the prior keeps the mean of the factor prior.
        function same_moments(p, q)
            return all(((a, b),) -> isequal(isnan.(a), isnan.(b)) &&
                                    isapprox(filter(isfinite, a), filter(isfinite, b);
                                             rtol = 1e-12),
                       ((p.f_pr.mu, q.mu), (p.f_pr.sigma, q.sigma)))
        end
        # Beside the market, `DependentColumnDrop()` drops the level of Utilities at every
        # observation, so its case leaves the market out.
        for (alg, fs) in
            ((DependentColumnDrop(), dlf[2:3]), (PseudoInverseFallback(), dlf))
            pm = fit(csp(; alg = alg, factors = fs, families = nothing, lambda = 1.0))
            pu = fit(csp(; alg = alg, factors = fs, families = nothing, lambda = 1.0,
                         ufmask = UnmaskedUnfittedReturn()))
            f = pm.rr.csr.f
            uf = pm.rr.csr.uf
            @test any(uf)
            fg = copy(f)
            fg[uf] .= NaN
            @test same_moments(pm, fit(GRID_PE, fg))
            @test same_moments(pu, fit(GRID_PE, f))
            # The structural zeros pull the variance of the delisted level down.
            k = findfirst(==("industry=Utilities"), pm.rr.nf)
            @test pm.f_pr.sigma[k, k] > pu.f_pr.sigma[k, k]
            @test pm.f_pr.X == pu.f_pr.X
        end
        # A plain factor prior states no variance for a factor with a gap, as for a gap of an
        # observed factor. No asset loads on Utilities at the latest observation, so the fit
        # still determines the other assets.
        pe = CrossSectionalFactorPrior(; factors = dlf, min_assets = 5,
                                       pe = EmpiricalPrior())
        pp = fit(pe)
        k = findfirst(==("industry=Utilities"), pp.rr.nf)
        d = LinearAlgebra.diag(pp.f_pr.sigma)
        @test isnan(d[k])
        @test all(isfinite, d[setdiff(eachindex(d), k)])
    end

    @testset "The zero of a dropped column is an observation (#3192)" begin
        # The market is the sum of the levels, so the fit drops one level at each observation.
        # Its zero and the returns of the others are one solution, so the moments of the fitted
        # returns do not depend on the dropped level, under a covariance that is linear in the
        # products of the factor returns. The default solve gives the reference.
        plain = energy_panel(150, 1.0)
        others = setdiff(axes(plain.X, 2), 3)
        assets(d, i) = po.port_opt_view(d, :, i)
        # 20 Banks, 10 Energy and 6 Software.
        few = sort([others[mod1.(others, 3) .== 1]; others[mod1.(others, 3) .== 2][1:10];
                    others[mod1.(others, 3) .== 3][1:6]])
        ew = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                            ce = ExpWeightedCovariance())
        lin(alg, pe) = CrossSectionalFactorPrior(; factors = dlf, min_assets = 5, pe = pe,
                                                 lambda = 1.0,
                                                 cre = CrossSectionalLinearRegression(;
                                                                                      solve = alg))
        factor_part(p) = p.rr.M * p.f_pr.sigma * p.rr.M'
        for (pan, runs) in ((assets(plain, others), true), (assets(dl, others), false),
                            (assets(plain, few), true)), pe in (EmpiricalPrior(), ew)

            a = fit(lin(PseudoInverseFallback(), pe), pan)
            b = fit(lin(DependentColumnDrop(), pe), pan)
            T = size(b.rr.csr.f, 1)
            # Two levels tie at each observation. On two of the panels one level goes at every
            # observation, and its assets still have moments.
            @test count(b.rr.csr.dc) == T
            @test any(==(T), count(b.rr.csr.dc; dims = 1)) == runs
            @test b.rr.csr.uf == a.rr.csr.uf
            @test all(isfinite, b.mu)
            # Measured 1.8e-13 or better.
            @test isapprox(b.mu, a.mu; rtol = 1e-11)
            @test isapprox(b.sigma, a.sigma; rtol = 1e-11)
            # A target regression takes the same columns.
            c = fit(CrossSectionalFactorPrior(; factors = dlf, min_assets = 5, pe = pe,
                                              lambda = 1.0,
                                              cre = CrossSectionalTargetRegression(;
                                                                                   solve = DependentColumnDrop())),
                    pan)
            @test c.rr.csr.dc == b.rr.csr.dc && c.rr.csr.uf == b.rr.csr.uf
            @test isapprox(c.sigma, a.sigma; rtol = 1e-11)
        end
        # The regime multiplier depends on the basis of the factor returns, so the drop changes
        # the multiplier of the covariance, and nothing else.
        a = fit(lin(PseudoInverseFallback(), GRID_PE), assets(dl, others))
        b = fit(lin(DependentColumnDrop(), GRID_PE), assets(dl, others))
        A, B = factor_part(a), factor_part(b)
        r = LinearAlgebra.tr(B) / LinearAlgebra.tr(A)
        @test r < 0.9
        @test isapprox(B, r .* A; rtol = 1e-11)
        @test isapprox(b.mu, a.mu; rtol = 1e-11)
        # The matrix processing reads the zeros too, where the dropped level moves.
        seen = SeenFactorSample(Ref(zeros(0, 0)))
        b = fit(CrossSectionalFactorPrior(; factors = dlf, min_assets = 5, pe = GRID_PE,
                                          lambda = 1.0,
                                          f_mp = MatrixProcessing(; custom = seen),
                                          cre = CrossSectionalLinearRegression(;
                                                                               solve = DependentColumnDrop())),
                assets(dl, others))
        @test seen.X[] == b.rr.csr.f[:, b.rr.csr.lv]
        # The level of Utilities has no asset after the delisting, so its return there is a gap,
        # also where the fit drops it as a combination before the delisting. The refit under
        # new scenario weights and the carry fold read the same mark.
        pe = lin(DependentColumnDrop(), GRID_PE)
        b = fit(pe)
        u = findfirst(==("industry=Utilities"), b.rr.nf)
        @test findall(view(b.rr.csr.uf, :, u)) == 225:299
        @test count(b.rr.csr.uf) == 75
        @test all(view(b.rr.csr.dc, 1:224, u))
        T = size(b.X, 1)
        w = StatsBase.pweights(fill(inv(T), T))
        s1 = po.scenario_prior(pe, w, prior(pe, rd; cache_reg = true), rd.X, rd.F, rd.pnl)
        s2 = po.scenario_prior(pe, w, nothing, rd.X, rd.F, rd.pnl)
        @test isapprox(s1.sigma, s2.sigma; rtol = 1e-12, nans = true)
        q = pe
        for (i, k) in ((0, 150), (150, 226), (226, 300))
            q = partial_fit!(q, rows(dl, (i + 1):k))
        end
        o = prior(q)
        @test o.rr.csr.uf == b.rr.csr.uf && o.rr.csr.dc == b.rr.csr.dc
        @test isapprox(o.mu, b.mu; rtol = 1e-10, nans = true)
        @test isapprox(o.sigma, b.sigma; rtol = 1e-10, nans = true)
    end

    @testset "MahalanobisTarget gives one multiplier for each dropped factor (#3192)" begin
        # A market and three levels of equal size. Equal norms tie, and the later column goes,
        # so the order of the columns picks the dropped level. A family of zero sum has a basis
        # for each dropped member.
        rng = StableRNG(3192)
        T, n = 300, 60
        lvl = repeat(1:3; inner = 20)
        B = [ones(n) [Float64(lvl[i] == k) for i in 1:n, k in 1:3]]
        F = [0.010 .* randn(rng, T) 0.006 .* randn(rng, T, 3)]
        F[250:T, :] .*= 1.5
        X = F * B' .+ 0.01 .* randn(rng, T, n)
        function returns(Z, alg)
            return cross_sectional_regression(CrossSectionalLinearRegression(; solve = alg),
                                              repeat(Z; outer = (1, 1, T)), X, ones(T, n))
        end
        # The volatility of the assets under each basis, one entry per basis.
        vols(bases, ce) = [sqrt(LinearAlgebra.tr(Z * cov(ce, f) * Z')) for (Z, f) in bases]
        rce(t) = RegimeAdjustedExpWeightedCovariance(; centring = PreCentred(),
                                                     regime_target = t)
        bases = map(([1, 2, 3, 4], [1, 4, 3, 2])) do p
            Z = B[:, p]
            r = returns(Z, DependentColumnDrop())
            @test vec(count(r.dc; dims = 1)) == [0, 0, 0, T]
            return Z => r.f
        end
        families = map(([1 0 0; 0 1 0; 0 0 1; 0 -1 -1], [1 0 0; 0 -1 -1; 0 1 0; 0 0 1])) do C
            Z = B * C
            return Z => returns(Z, PseudoInverseFallback()).f
        end
        v = vols((bases..., families...), rce(MahalanobisTarget()))
        @test all(x -> isapprox(x, v[1]; rtol = 1e-10), v)
        # The default target depends on the dropped level, and on the dropped member.
        v = vols((bases..., families...), rce(PortfolioTarget()))
        @test !isapprox(v[1], v[2]; rtol = 1e-2)
        @test !isapprox(v[3], v[4]; rtol = 1e-2)
    end

    @testset "The matrix processing reads the gaps that the factor prior reads (#2467)" begin
        # Each route of the fit gives `f_mp` the factor returns with the gaps of the mark,
        # which `pe` reads. Before #2467, `f_mp` read the stated values.
        seen = SeenFactorSample(Ref(zeros(0, 0)))
        pe = CrossSectionalFactorPrior(; factors = dlf[2:3], min_assets = 5, pe = GRID_PE,
                                       f_mp = MatrixProcessing(; custom = seen),
                                       cre = CrossSectionalLinearRegression(;
                                                                            solve = DependentColumnDrop()))
        function masked(pr)
            g = copy(pr.rr.csr.f)
            g[pr.rr.csr.uf] .= NaN
            return g
        end
        p = fit(pe)
        @test any(p.rr.csr.uf)
        @test all(p.rr.csr.lv)
        g = masked(p)
        @test isequal(seen.X[], g)
        # The refit under new scenario weights, from the cache of a fit and with no cache.
        T = size(p.X, 1)
        w = StatsBase.pweights(fill(inv(T), T))
        for pr in (prior(pe, rd; cache_reg = true), nothing)
            seen.X[] = zeros(0, 0)
            po.scenario_prior(pe, w, pr, rd.X, rd.F, rd.pnl)
            @test isequal(seen.X[], g)
        end
        # The carry fold.
        q = pe
        for (a, b) in ((0, 150), (150, 226), (226, 300))
            q = partial_fit!(q, rows(dl, (a + 1):b))
        end
        seen.X[] = zeros(0, 0)
        pc = prior(q)
        @test pc.rr.csr.uf == p.rr.csr.uf
        @test isequal(seen.X[], masked(pc))
        #=
        A step that reads the values of the sample, `LoGo` under a variation of information
        distance, reads a gap as a gap. With the gaps in whole rows at the start, the moments
        equal those over the factor returns cut to the fitted rows, and the exponential weights
        of the other rows do not change. A stated zero is an observation, so it gives other
        moments. The PMFG of `LoGo` needs nine factors or more, so this part reads ten.
        =#
        vmp = MatrixProcessing(;
                               custom = LoGo(;
                                             de = Distance(;
                                                           transform = VariationOfInformationDistance())))
        fz = randn(StableRNG(2467), 240, 10) .* 0.01
        function moments(f)
            s = po.FactorPriorSample(f, trues(10), nothing, nothing)
            return po.cross_sectional_factor_moments(GRID_PE, vmp, s)
        end
        fg = copy(fz)
        fg[1:40, :] .= NaN
        fs = copy(fz)
        fs[1:40, :] .= 0.0
        mg = moments(fg)
        mc = moments(fz[41:end, :])
        @test all(isfinite, mg.sigma)
        @test isapprox(mg.sigma, mc.sigma; rtol = 1e-12)
        @test isapprox(mg.mu, mc.mu; rtol = 1e-12)
        @test !isapprox(mg.sigma, moments(fs).sigma; rtol = 1e-6)
        # Two factors with no fitted observation in common have no distance, so `LoGo` raises,
        # as the warning of `MaskedUnfittedReturn` states.
        fn = copy(fz)
        fn[1:120, 1] .= NaN
        fn[121:240, 3] .= NaN
        @test_throws DomainError moments(fn)
    end

    @testset "The carry fold reads the mark of the batch fit" begin
        # The edges fold the move of the dropped member and the delisting of Utilities.
        de = (0, 150, 190, 225, 226, 300)
        for (alg, unseen) in ((DependentColumnDrop(), SolvedUnseenMember()),
                              (PseudoInverseFallback(), ZeroUnseenMember()),
                              (PseudoInverseFallback(), SolvedUnseenMember()))
            pe = csp(; alg = alg, unseen = unseen)
            p = pe
            for k in 1:(length(de) - 1)
                p = partial_fit!(p, rows(dl, (de[k] + 1):de[k + 1]))
                b = fit(pe, rows(dl, 1:de[k + 1]))
                a = prior(p)
                @test a.rr.csr.uf == b.rr.csr.uf
                @test isequal(isnan.(a.f_pr.sigma), isnan.(b.f_pr.sigma))
                @test isapprox(filter(isfinite, a.f_pr.sigma),
                               filter(isfinite, b.f_pr.sigma); rtol = 1e-10)
                @test isapprox(filter(isfinite, a.sigma), filter(isfinite, b.sigma);
                               rtol = 1e-10)
            end
        end
    end

    @testset "The mark is on the raw axis, and it reads the rule of an Unseen Member" begin
        # Two families of two and three members. No asset loads on `b1` at the first row, where
        # the condition weighs it, nor on `b3` at the second row, where it has no weight.
        fcb = FactorFamilyBasis(; fnm = ["a", "b"], fi = [[1, 2], [3, 4, 5]], di = [1, 2],
                                ratios = [0.5 1.0 2.0; 0.5 1.0 0.0; 0.5 1.0 2.0], K = 5)
        @test po.zero_sum_weights(fcb) ==
              [1.0 0.5 1.0 1.0 2.0; 1.0 0.5 1.0 1.0 0.0; 1.0 0.5 1.0 1.0 2.0]
        @test isnothing(po.zero_sum_weights(nothing))
        B = cat([1.0 0 0 1 0; 0 1 0 0 1; 1 0 0 1 0; 0 1 0 0 1],
                [1.0 0 1 0 0; 0 1 0 1 0; 1 0 0 1 0; 0 1 1 0 0],
                [1.0 0 1 0 0; 0 1 0 1 0; 1 0 0 0 1; 0 1 0 0 1]; dims = 3)
        W = ones(3, 4)
        mark(rule, W) = po.cross_sectional_unfitted(rule, fcb, B, W)
        # An Unseen Member is a gap alone.
        @test mark(ZeroUnseenMember(), W) == Bool[0 0 1 0 0; 0 0 0 0 1; 0 0 0 0 0]
        # No asset of positive weight sees the dropped member of `b` at the last row.
        W[3, 2] = 0
        @test mark(ZeroUnseenMember(), W) == Bool[0 0 1 0 0; 0 0 0 0 1; 0 0 0 1 0]
        # The zero-sum condition states the return of a member that it weighs.
        @test mark(SolvedUnseenMember(), W) == Bool[0 0 0 0 0; 0 0 0 0 1; 0 0 0 0 0]
        # Without a family, each factor that the row does not see has the mark.
        @test po.cross_sectional_unfitted(ZeroUnseenMember(), nothing, B, W) ==
              Bool[0 0 1 0 0; 0 0 0 0 1; 0 0 0 1 0]
    end

    @testset "The fill of the factor prior names the factor (#2726)" begin
        # The only asset of Utilities delists after data row 225, so under the default `ufmask`
        # the mask-aware factor prior reads a gap there, and fills it with zero in the scenarios.
        # The notice names the factor, not an asset, and `strict = true` refuses the fill, as for
        # an asset that lists late.
        pe = CrossSectionalFactorPrior(; factors = dlf, min_assets = 5, pe = GRID_PE)
        @test_logs (:warn,
                    r"The factors \[\"industry=Utilities\"\] carry a non-finite return at 75") match_mode = :any fit(pe)
        for phrase in ("The factors [\"industry=Utilities\"]", "At 75 of them",
                       "ufmask = UnmaskedUnfittedReturn()")
            @test_throws phrase prior(pe, rd; strict = true)
        end
        # The refit under new scenario weights, from the cache of a fit and with no cache, and
        # the call with no data of the carry fold name it too.
        cached = prior(pe, rd; cache_reg = true)
        T = size(cached.X, 1)
        w = StatsBase.pweights(fill(inv(T), T))
        for pr in (cached, nothing)
            @test_throws "The factors [\"industry=Utilities\"]" po.scenario_prior(pe, w, pr,
                                                                                  rd.X,
                                                                                  rd.F,
                                                                                  rd.pnl;
                                                                                  strict = true)
        end
        q = pe
        for (a, b) in ((0, 150), (150, 226), (226, 300))
            q = partial_fit!(q, rows(dl, (a + 1):b))
        end
        @test_throws "The factors [\"industry=Utilities\"]" prior(q; strict = true)
        # The message of the assets does not change, and labels that do not cover the columns
        # give it.
        X = fill(NaN, 4, 3)
        filled = [(1, 2), (2, 2)]
        base = po.scenario_fill_msg(filled, 2, 0.5, 1 / 6, nothing)
        @test po.scenario_fill_msg(nothing, X, filled, 2, 0.5, 1 / 6, nothing) == base
        lb = po.FactorFillLabels(nothing, trues(2), ["a", "b"])
        @test po.scenario_fill_msg(lb, X, filled, 2, 0.5, 1 / 6, nothing) == base
        # A gap that the mask did not make is a gap of the factor returns, such as an observed
        # factor that starts late.
        lb = po.FactorFillLabels(BitMatrix([0 0; 0 1; 0 0; 0 0]), trues(3), ["a", "b", "c"])
        msg = po.scenario_fill_msg(lb, X, filled, 2, 0.5, 1 / 6, 0.25)
        @test occursin("The factors [\"b\"]", msg)
        @test occursin("At 1 of them", msg)
        @test occursin("starts late, make 1 of them.", msg)
        @test occursin("against a limit of 0.25", msg)
        msg = po.scenario_fill_msg(po.FactorFillLabels(nothing, trues(3), ["a", "b", "c"]),
                                   X, filled, 2, 0.5, 1 / 6, nothing)
        @test !occursin("At ", msg)
        @test occursin("starts late, make 2 of them.", msg)
        # The keyword is typed, so a value of another type raises at the call of each method of
        # `EmpiricalPrior`, before the body runs: before the check of `dims` (a `DomainError`),
        # and before the read of a carry state that holds no rows (an `ArgumentError`).
        Xc = randn(StableRNG(2726), 60, 3) ./ 100
        for ep in (EmpiricalPrior(), EmpiricalPrior(; horizon = 5))
            @test_throws TypeError prior(ep, Xc; dims = 3, fill_labels = "x")
            @test_throws TypeError prior(ep; fill_labels = "x")
            @test_throws TypeError prior(partial_fit!(ep, Xc); fill_labels = "x")
        end
    end
    @testset "The rules and the mark validate their input" begin
        f = [1.0 2.0 3.0; 4.0 5.0 6.0]
        uf = BitMatrix([1 0; 0 1])
        g = po.unfitted_factor_returns(MaskedUnfittedReturn(), uf, f)
        @test isequal(g, [NaN 2.0 3.0; 4.0 NaN 6.0])
        @test f == [1.0 2.0 3.0; 4.0 5.0 6.0]
        @test po.unfitted_factor_returns(MaskedUnfittedReturn(), nothing, f) === f
        @test po.unfitted_factor_returns(MaskedUnfittedReturn(), falses(2, 2), f) === f
        @test po.unfitted_factor_returns(UnmaskedUnfittedReturn(), uf, f) === f
        @test eltype(po.unfitted_factor_returns(MaskedUnfittedReturn(), uf, Float32.(f))) ==
              Float32
        @test_throws DimensionMismatch po.unfitted_factor_returns(MaskedUnfittedReturn(),
                                                                  trues(3, 2), f)
        @test_throws DimensionMismatch po.unfitted_factor_returns(MaskedUnfittedReturn(),
                                                                  trues(2, 4), f)
        # A mask with no mark still states the shape of the factor returns.
        @test_throws DimensionMismatch po.unfitted_factor_returns(MaskedUnfittedReturn(),
                                                                  falses(3, 2), f)
        @test_throws DimensionMismatch CrossSectionalRegression(; f = f, eps = f,
                                                                n = [3, 3],
                                                                uf = trues(2, 2))
        csr = CrossSectionalRegression(; f = f, eps = f, n = [3, 3], uf = trues(2, 3))
        @test csr.uf == trues(2, 3)
        @test po.port_opt_view(csr, [1, 2]).uf === csr.uf
        @test CrossSectionalFactorPrior(; factors = dlf).ufmask === MaskedUnfittedReturn()
    end
end
