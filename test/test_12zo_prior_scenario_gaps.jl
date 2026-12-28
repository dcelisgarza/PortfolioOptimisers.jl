#=
The scenarios of a prior are finite at each asset that the prior can price (#3116).

An asset that lists late, or that leaves and comes back, has no return at some observations. A
prior that states the moments of that asset also states its scenarios, because a scenario
measure, an entropy pooling view and a clustering of the scenarios each read every row. The parity
harness cannot see a break of this rule: `parity_compare` demands the `NaN` pattern of the oracle,
and the oracle keeps the `NaN`. So this file states the rule itself, for each prior estimator of
the library, after a batch fit and after the steps of a stream. It then runs a solve with a
scenario measure and a view on an asset with no gap over each prior.

The panel is `parity_large_panel()`: asset 2 lists on row 63, asset 3 delists, asset 4 leaves and
comes back, and asset 5 has one holiday.
=#
using Clarabel, Statistics
include(joinpath(@__DIR__, "parity_harness.jl"))
include(joinpath(@__DIR__, "parity_grid.jl"))

@testset "Each prior states finite scenarios for the assets it can price (#3116)" begin
    PO = PortfolioOptimisers
    fx = parity_large_panel()
    rdg = grid_fixture(fx)
    T, N = size(rdg.X)
    # Two factor series for the priors that regress on factor returns: the mean return of the
    # day, and noise.
    F = hcat([mean(filter(isfinite, rdg.X[t, :])) for t in 1:T],
             0.004 .* randn(StableRNG(3116), T))
    nf = ["f1", "f2"]
    rd = ReturnsResult(; nx = rdg.nx, X = rdg.X, nf = nf, F = F, ne = rdg.ne, E = rdg.E,
                       pnl = rdg.pnl)
    # The step of a prior that reads no Panel Field refuses a panel that holds one.
    rdm = ReturnsResult(; nx = rdg.nx, X = rdg.X, nf = nf, F = F, ne = rdg.ne, E = rdg.E,
                        pnl = AssetPanel(; amsk = rdg.pnl.amsk, emsk = rdg.pnl.emsk))
    sets = UniverseSets(; dict = Dict("nx" => rd.nx, "nf" => nf))
    av = LinearConstraintEstimator(; val = "a1 == 0.001")
    fv = LinearConstraintEstimator(; val = "f1 == 0.0005")
    slv = Solver(; name = :clarabel_3116, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    quiet(f) = with_logger(f, NullLogger())
    cvg = CoveragePolicy(; min_coverage = 0.2)
    cover = EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = cvg),
                           ce = PortfolioOptimisersCovariance(;
                                                              ce = Covariance(; cvg = cvg)),
                           fill_limit = 0.8)
    cs(; kw...) = CrossSectionalFactorPrior(; lambda = 1, grid_config("Base", rd)..., kw...)
    low = ["EmpiricalPrior, exponential weights" => GRID_PE,
           "EmpiricalPrior, coverage policy" => cover,
           "LowDimensionEnsemblePrior" =>
               LowDimensionEnsemblePrior(; n_subsystems = 50, seed = 1),
           "FactorPrior" => FactorPrior(), "CrossSectionalFactorPrior" => cs(),
           "CrossSectionalFactorPrior, zero residual" =>
               cs(; residual_fill = ZeroResidualFill()),
           "BlackLittermanPrior" =>
               BlackLittermanPrior(; pe = GRID_PE, views = av, sets = sets),
           "BlackLittermanPrior over the cross-sectional prior" =>
               BlackLittermanPrior(; pe = cs(), views = av, sets = sets),
           "BayesianBlackLittermanPrior" =>
               BayesianBlackLittermanPrior(; pe = FactorPrior(), views = fv, sets = sets),
           "FactorBlackLittermanPrior" =>
               FactorBlackLittermanPrior(; views = fv, sets = sets),
           "AugmentedBlackLittermanPrior" =>
               AugmentedBlackLittermanPrior(; a_pe = GRID_PE, a_views = av, f_views = fv,
                                            sets = sets),
           "EntropyPoolingPrior" =>
               EntropyPoolingPrior(; pe = GRID_PE, mu_views = av, sets = sets),
           "EntropyPoolingPrior over the cross-sectional prior" =>
               EntropyPoolingPrior(; pe = cs(), mu_views = av, sets = sets),
           "MeucciEntropyPoolingPrior over the cross-sectional prior" =>
               MeucciEntropyPoolingPrior(; pe = cs(), mu_views = av, sets = sets),
           "OpinionPoolingPrior over the cross-sectional prior" =>
               OpinionPoolingPrior(; pe1 = cs(),
                                   pes = [EntropyPoolingPrior(; mu_views = av, sets = sets)])]
    high = ["HighOrderPriorEstimator over the cross-sectional prior" =>
                HighOrderPriorEstimator(; pe = cs()),
            "HighOrderFactorPriorEstimator" => HighOrderFactorPriorEstimator()]
    # The assets the prior can price, and the check of the rule on them.
    function priced(pr)
        imsk = PO.investable_mask(pr)
        return isnothing(imsk) ? collect(axes(pr.X, 2)) : findall(imsk)
    end
    function stepped(pe)
        src = PO.reads_panel_fields(pe) ? rd : rdm
        return foldl((p, i) -> partial_fit!(p, PO.port_opt_view(src, i, :)),
                     (1:120, 121:200, 201:T); init = pe)
    end
    # The estimators that take the steps of a prior. A prior with a buffer steps through
    # `Online`, and the cross-sectional prior also has a carry fold. A prior that embeds
    # another one steps through it. The ensemble has no buffer, so it takes no step.
    online(pe) = PO.update_online_estimator(PO.Online(pe))
    routes(pe) = [online(pe)]
    routes(pe::CrossSectionalFactorPrior) = [pe, online(pe)]
    routes(::LowDimensionEnsemblePrior) = []
    function routes(pe::Union{BlackLittermanPrior, HighOrderPriorEstimator})
        return [PO.rebuild_struct(pe, (; pe = p)) for p in routes(pe.pe)]
    end
    fits = Dict{String, Any}()
    @testset "$(name)" for (name, pe) in [low; high]
        pr = quiet(() -> prior(pe, rd))
        fits[name] = pr
        i = priced(pr)
        @test !isempty(i) && 1 in i
        @test all(isfinite, view(pr.X, :, i))
        for route in routes(pe)
            ps = quiet(() -> prior(stepped(route)))
            @test priced(ps) == i
            @test all(isfinite, view(ps.X, :, i))
            @test isapprox(ps.mu[i], pr.mu[i]; rtol = 1e-8)
            @test isapprox(ps.X[:, i], pr.X[:, i]; rtol = 1e-8)
        end
        # A solve with a scenario measure, on every asset that the prior can price.
        res = quiet(() -> optimise(MeanRisk(; r = ConditionalValueatRisk(),
                                            opt = JuMPOptimiser(; pe = pr, slv = slv))))
        @test isa(res.retcode, OptimisationSuccess)
        @test sum(res.w) ≈ 1
        @test all(j -> iszero(res.w[j]), setdiff(1:N, i))
        @test isfinite(expected_risk(ConditionalValueatRisk(), res.w, pr; strict = true))
    end
    # The late listing and the relisting are in the universe of each prior that fits a pair on
    # the observations it has, so the rule above reads a gap there.
    @testset "The panel holds a gap at a priced asset" begin
        for name in
            ("EmpiricalPrior, exponential weights", "EmpiricalPrior, coverage policy",
             "CrossSectionalFactorPrior",
             "BlackLittermanPrior over the cross-sectional prior")
            @test [2, 4] ⊆ priced(fits[name])
        end
        @test count(isnan, rd.X[:, [2, 4]]) > 0
    end
    # A call on matrices, and each step, gives the masks as keywords. They name cells of the
    # returns of the assets, so the co-moments of the factors read neither.
    @testset "The factor co-moments read no mask of the assets" begin
        pr = quiet() do
            return prior(HighOrderFactorPriorEstimator(), rd.X, F;
                         active_mask = rd.pnl.amsk, estimation_mask = rd.pnl.emsk)
        end
        pb = fits["HighOrderFactorPriorEstimator"]
        @test isapprox(pr.fpr.kt, pb.fpr.kt; rtol = 1e-12)
        @test isapprox(pr.fpr.sk, pb.fpr.sk; rtol = 1e-12)
        @test priced(pr) == priced(pb)
        @test isapprox(pr.sk, pb.sk; rtol = 1e-12, nans = true)
    end
    # The implied volatilities are those of the assets. With as many factors as assets,
    # their shape fits the factor returns too, so only the keywords keep them apart.
    @testset "The factor co-moments read no implied volatility of the assets" begin
        rng = StableRNG(31160)
        rdi = ReturnsResult(; nx = ["a1", "a2", "a3", "a4"], X = 0.01 .* randn(rng, 60, 4),
                            nf = ["g1", "g2", "g3", "g4"], F = 0.01 .* randn(rng, 60, 4),
                            iv = 0.01 .+ 0.001 .* rand(rng, 60, 4), ivpa = 1.2)
        ce = PortfolioOptimisersCovariance(;
                                           ce = ImpliedVolatility(;
                                                                  alg = ImpliedVolatilityPremium(),
                                                                  ppy = 252))
        ske = Coskewness(; me = ShrunkExpectedReturns(; ce = ce))
        pe = HighOrderFactorPriorEstimator(; ske = ske, rsd = false)
        @test_throws PO.IsNothingError prior(pe, rdi)
    end
    # A view on asset 1, which has no gap, reads every scenario of every priced asset. The
    # ensemble reads no observation weights, so an entropy pooling prior refuses it.
    @testset "An asset view over $(name)" for (name, pe) in low
        view_on() = EntropyPoolingPrior(; pe = pe, mu_views = av, sets = sets)
        if isa(pe, LowDimensionEnsemblePrior)
            @test_throws ArgumentError view_on()
        else
            pr = quiet(() -> prior(view_on(), rd))
            @test isfinite(pr.mu[1])
            @test isapprox(dot(pr.w, pr.X[:, 1]), 0.001; rtol = 1e-6)
            @test all(isfinite, view(pr.X, :, priced(pr)))
        end
    end
    @testset "The two residual rules and the scenario measures" begin
        pr = fits["CrossSectionalFactorPrior"]
        pz = fits["CrossSectionalFactorPrior, zero residual"]
        @test isequal(pr.mu, pz.mu) && isequal(pr.sigma, pz.sigma)
        i = priced(pr)
        # The rule moves the assets with an absence alone: the late listing, the relisting,
        # and the holiday.
        moved = findall(j -> pr.X[:, j] != pz.X[:, j], i)
        @test [2, 4] ⊆ i[moved] ⊆ [2, 4, 5]
        @test length(i) == 39
        w = zeros(N)
        w[i] .= inv(length(i))
        # With the `NaN` left in the scenarios these were 0.009807, 0.011825, 0.020247 and
        # 0.025087: the sort of the measure put each `NaN` day among the best days.
        risk(r) = expected_risk(r, w, pr; strict = true)
        @test risk(ValueatRisk()) ≈ 0.011375 atol = 1e-6
        @test risk(ConditionalValueatRisk()) ≈ 0.013981 atol = 1e-6
        @test risk(ValueatRiskRange()) ≈ 0.022332 atol = 1e-6
        @test risk(ConditionalValueatRiskRange()) ≈ 0.028118 atol = 1e-6
        @test expected_risk(ConditionalValueatRisk(), w, pz) ≈ 0.01399 atol = 1e-5
        rc = risk_contribution(ConditionalValueatRisk(), w, pr)
        @test sum(filter(isfinite, rc)) ≈ risk(ConditionalValueatRisk()) rtol = 1e-3
        # The minimum of the measure, which the solver refused before.
        res = optimise(MeanRisk(; r = ConditionalValueatRisk(),
                                opt = JuMPOptimiser(; pe = pr, slv = slv)))
        @test isapprox(res.w[2], 0.0021; atol = 1e-3)
        for r in (LowOrderMoment(), WorstRealisation(), MaximumDrawdown())
            rs = optimise(MeanRisk(; r = r, opt = JuMPOptimiser(; pe = pr, slv = slv)))
            @test isa(rs.retcode, OptimisationSuccess)
        end
        lr = optimise(MeanRisk(; r = Variance(), obj = MaximumUtility(),
                               opt = JuMPOptimiser(; pe = pr, slv = slv,
                                                   ret = LogarithmicReturn())))
        @test isa(lr.retcode, OptimisationSuccess)
        # The budget programme stalls at the default step of the solver, so the later solvers
        # take a shorter one.
        slvs = [slv;
                [Solver(; name = Symbol(:clarabel_3116_, k), solver = Clarabel.Optimizer,
                        check_sol = (; allow_local = true, allow_almost = true),
                        settings = Dict("verbose" => false, "max_step_fraction" => f))
                 for (k, f) in enumerate((0.95, 0.9, 0.85, 0.8, 0.75, 0.65))]]
        rb = optimise(RiskBudgeting(; r = ConditionalValueatRisk(),
                                    opt = JuMPOptimiser(; pe = pr, slv = slvs)))
        @test isa(rb.retcode, OptimisationSuccess)
        @test all(>(0), rb.w[i])
    end
    @testset "The hierarchical family weighs the late assets" begin
        pr = fits["CrossSectionalFactorPrior"]
        cle = ClustersEstimator(; x_src = PriorSource())
        opt = HierarchicalOptimiser(; pe = pr)
        for est in
            (HierarchicalRiskParity(; opt = opt, ser = HierarchicalSeriation(; cle = cle)),
             HierarchicalEqualRiskContribution(; opt = opt, cle = cle))
            res = quiet(() -> optimise(est))
            @test res.w[2] > 0 && res.w[4] > 0 && iszero(res.w[3])
        end
    end
end
