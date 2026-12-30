#=
The Unfitted Return Mask of the Cross-Sectional Factor Prior (#2439).

The regression of an observation states some factor returns with no data: the return of a factor
that no asset of positive weight loads on there, of an Unseen Member, and of a column that
`DependentColumnDrop()` dropped. The fit marks them in `csr.uf`. Under the default
`MaskedUnfittedReturn()` the factor prior reads a gap there, and under `UnmaskedUnfittedReturn()`
it reads the stated value, as before #2439. The block keeps the stated value under both rules.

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
        # after its asset delists. The mark is the mask of the dropped columns.
        pd = fit(csp(; alg = DependentColumnDrop(), unseen = SolvedUnseenMember()))
        uf = pd.rr.csr.uf
        @test uf == pd.rr.csr.dc
        @test count(uf) == 220
        kept = pd.rr.nf[po.retained_factor_indices(pd.rr.fcb)]
        u = findfirst(==("industry=Utilities"), kept)
        @test findall(view(uf, :, u)) == 176:250
        # Under the solve of least norm the column of Utilities is zero once the lagged ratio
        # of the member is zero, and the solve gives it a round-off return there. Under
        # `SolvedUnseenMember()` the row before has a ratio, so the solve states its return
        # through the zero-sum condition, and the mark leaves it.
        pz = fit(csp())
        @test findall(view(pz.rr.csr.uf, :, u)) == 176:250
        @test count(pz.rr.csr.uf) == 75
        @test maximum(abs, pz.rr.csr.f[176:250, u]) < 1e-14
        ps = fit(csp(; unseen = SolvedUnseenMember()))
        @test findall(view(ps.rr.csr.uf, :, u)) == 177:250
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
        # Beside the market, `DependentColumnDrop()` drops one level at every observation, so
        # its case leaves the market out: it drops the level of Utilities after the delisting.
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

    @testset "A level that the drop takes at every observation has no moment (#3192)" begin
        # The market is the sum of the levels, and the last two levels of the pivot tie. The
        # later one goes at every observation, so the factor prior has no return of it. Its
        # assets have no moment under the mask, and the return of zero under the other rule.
        pan = po.port_opt_view(dl, :, setdiff(axes(dl.X, 2), 3))
        base = (; alg = DependentColumnDrop(), factors = dlf, families = nothing)
        pm = fit(csp(; base...), pan)
        T = size(pm.rr.csr.f, 1)
        gone = findall(==(T), vec(count(pm.rr.csr.dc; dims = 1)))
        @test pm.rr.nf[gone] == ["industry=Software", "industry=Utilities"]
        on = vec(any(!iszero, pm.rr.M[:, gone]; dims = 2))
        @test count(on) == 19
        @test isnan.(pm.mu) == on
        pu = fit(csp(; base..., ufmask = UnmaskedUnfittedReturn()), pan)
        @test all(isfinite, pu.mu)
        # A zero-sum condition on the industries leaves the design at full rank.
        pf = fit(csp(; base..., families = ["industry" => nothing]), pan)
        @test all(isfinite, pf.mu)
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
        lv = trues(10)
        fg = copy(fz)
        fg[1:40, :] .= NaN
        fs = copy(fz)
        fs[1:40, :] .= 0.0
        mg = po.cross_sectional_factor_moments(GRID_PE, vmp, fg, lv)
        mc = po.cross_sectional_factor_moments(GRID_PE, vmp, fz[41:end, :], lv)
        @test all(isfinite, mg.sigma)
        @test isapprox(mg.sigma, mc.sigma; rtol = 1e-12)
        @test isapprox(mg.mu, mc.mu; rtol = 1e-12)
        @test !isapprox(mg.sigma,
                        po.cross_sectional_factor_moments(GRID_PE, vmp, fs, lv).sigma;
                        rtol = 1e-6)
        # Two factors with no fitted observation in common have no distance, so `LoGo` raises,
        # as the warning of `MaskedUnfittedReturn` states.
        fn = copy(fz)
        fn[1:120, 1] .= NaN
        fn[121:240, 3] .= NaN
        @test_throws DomainError po.cross_sectional_factor_moments(GRID_PE, vmp, fn, lv)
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

    @testset "The mark reads the change of an Unseen Member" begin
        # Three assets, three factors and two observations. At the second observation the
        # change moves the zero-sum condition onto factor 2: its own column is zero, and its
        # return reads factor 1. Factor 3 has no column and no row.
        B = zeros(3, 3, 2)
        B[:, 1, :] .= 1.0
        B[1, 2, 1] = 1.0
        B[2, 3, 1] = 1.0
        W = ones(2, 3)
        Pt = [1.0 0.0 0.0; -0.5 0.0 0.0; 0.0 0.0 0.0]
        dd = po.ChangedDesign(B, [2 => Pt])
        @test po.cross_sectional_unfitted(dd, W) == Bool[0 0 0; 0 0 1]
        # A zero weight takes the asset out of the sample.
        W0 = copy(W)
        W0[1, 2] = 0.0
        @test po.cross_sectional_unfitted(dd, W0) == Bool[0 0 1; 0 0 1]
        # A dropped column under no change is unfitted, through the method with a rule.
        dc = falses(2, 3)
        dc[1, 2] = true
        @test po.cross_sectional_unfitted(ZeroUnseenMember(), nothing, B, W, dc) ==
              Bool[0 1 0; 0 1 1]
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
        lb = po.FactorFillLabels(nothing, trues(2), ["a", "b"], nothing)
        @test po.scenario_fill_msg(lb, X, filled, 2, 0.5, 1 / 6, nothing) == base
        # A gap that the mask did not make is a gap of the factor returns, such as an observed
        # factor that starts late.
        lb = po.FactorFillLabels(BitMatrix([0 0; 0 1; 0 0; 0 0]), trues(3), ["a", "b", "c"],
                                 nothing)
        msg = po.scenario_fill_msg(lb, X, filled, 2, 0.5, 1 / 6, 0.25)
        @test occursin("The factors [\"b\"]", msg)
        @test occursin("At 1 of them", msg)
        @test occursin("starts late, make 1 of them.", msg)
        @test occursin("against a limit of 0.25", msg)
        msg = po.scenario_fill_msg(po.FactorFillLabels(nothing, trues(3), ["a", "b", "c"],
                                                       nothing), X, filled, 2, 0.5, 1 / 6,
                                   nothing)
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
