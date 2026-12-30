#=
Issue #776 adds the prior arm of the ucs triple: a root whose members are fitted from the
prior result the optimisation is solving on, rather than from returns data.

The stub below is what the probes fit. It carries NO `pe` field, which is the point: the
returns-data base reads `uc.pe` before it forwards, so a probe that reached the base by
mistake raises a `FieldError` instead of quietly answering. The sets it builds are read off
`pr.mu` and `pr.sigma`, so a probe can tell which prior a fit saw.
=#
struct Ticket776PriorUCS <: PortfolioOptimisers.AbstractPriorUncertaintySetEstimator end
# A second stub that declares nothing, so the root's own refusals are reachable.
struct Ticket776BarePriorUCS <: PortfolioOptimisers.AbstractPriorUncertaintySetEstimator end
function PortfolioOptimisers.mu_ucs(::Ticket776PriorUCS,
                                    pr::PortfolioOptimisers.AbstractPriorResult; kwargs...)
    return BoxUncertaintySet(; lb = pr.mu .- 1, ub = pr.mu .+ 1, centre = pr.mu)
end
function PortfolioOptimisers.sigma_ucs(::Ticket776PriorUCS,
                                       pr::PortfolioOptimisers.AbstractPriorResult;
                                       kwargs...)
    return BoxUncertaintySet(; lb = pr.sigma .- 1, ub = pr.sigma .+ 1, centre = pr.sigma)
end
function PortfolioOptimisers.ucs(ue::Ticket776PriorUCS,
                                 pr::PortfolioOptimisers.AbstractPriorResult; kwargs...)
    return PortfolioOptimisers.mu_ucs(ue, pr), PortfolioOptimisers.sigma_ucs(ue, pr)
end

@testset "Uncertainty set" begin
    using PortfolioOptimisers, Test, DataFrames, CSV, TimeSeries, StableRNGs, Random,
          Clarabel, Statistics, LinearAlgebra, Distributions
    rd = prices_to_returns(TimeArray(CSV.File(joinpath(@__DIR__, "./assets/SP500.csv.gz"));
                                     timestamp = :Date)[(end - 252):end])
    @testset "L1 Uncertainty sets" begin
        # Build returns whose sample mean and standard deviation are exactly known, so the
        # activation ladders of Zhou & Palomar's closed forms can be written out by hand.
        rng = StableRNG(123456789)
        N = 20
        mu_t = round.(sort(randn(rng, N) .* 0.02 .+ 0.05; rev = true); digits = 4)
        sd_t = round.(0.1 .+ 0.15 .* rand(rng, N); digits = 4)
        X = randn(rng, 2000, N)
        X .= (X .- mean(X; dims = 1)) ./ std(X; dims = 1) .* sd_t' .+ mu_t'
        rdl1 = ReturnsResult(; X = X, nx = string.("A", 1:N))
        pr = prior(EmpiricalPrior(), rdl1.X)
        sd_hat = sqrt.(diag(pr.sigma))
        # Lemma 2 / Lemma 9 ladders: the radius at which the k-th asset activates.
        g(k) = sum(mu_t[i] - mu_t[k] for i in 1:k)
        gs(k) = sum((mu_t[i] - mu_t[k]) / sd_hat[i] for i in 1:k)
        @testset "Result construction and validation" begin
            @test isnothing(L1UncertaintySet(; eps = 0.1).sd)
            @test L1UncertaintySet(; eps = 0.1).eps == 0.1
            @test_throws DomainError L1UncertaintySet(; eps = -0.1)
            @test_throws DomainError L1UncertaintySet(; eps = Inf)
            @test_throws DomainError L1UncertaintySet(; eps = 0.1, sd = [1.0, -1.0])
            @test_throws Exception L1UncertaintySet(; eps = 0.1, sd = Float64[])
            @test SignedL1UncertaintySet(; ep = 0.1, en = 0.2).ep == 0.1
            @test SignedL1UncertaintySet(; ep = 0.1, en = 0.2).en == 0.2
            @test_throws DomainError SignedL1UncertaintySet(; ep = -0.1, en = 0.2)
            @test_throws DomainError SignedL1UncertaintySet(; ep = 0.1, en = -0.2)
            @test_throws DomainError L1UncertaintySetAlgorithm(; radius = -1.0)
            @test_throws DomainError SignedL1UncertaintySetAlgorithm(; radius_pos = -1.0)
            @test_throws DomainError SignedL1UncertaintySetAlgorithm(; radius_neg = -1.0)
            @test_throws DomainError ActiveAssetsUncertaintyAlgorithm(; active = 0)
            @test_throws DomainError ActiveAssetsUncertaintyAlgorithm(; active = 0.0)
            @test_throws DomainError ActiveAssetsUncertaintyAlgorithm(; active = 1.0)
            # v0.33 refused a `Rational` fraction with a `TypeError` at the keyword
            # constructor. Issue #2009 widened the bound, and `l1_active_count` then threw a
            # `MethodError`, because it took only `Union{Integer, AbstractFloat}`. Issue
            # #2013 fixed the reader.
            @test ActiveAssetsUncertaintyAlgorithm(; active = 1 // 5).active ===
                  FractionOf(1 // 5)
            @test PortfolioOptimisers.l1_active_count(FractionOf(1 // 5), 10,
                                                      RoundNearestTiesUp) == 2
            @test_throws DomainError ActiveAssetsUncertaintyAlgorithm(; active = 3 // 2)
            # Issue #2013: the wrapper keeps its type, and the plain form is read by type.
            @test ActiveAssetsUncertaintyAlgorithm(; active = 3).active === CountOf(3)
            @test ActiveAssetsUncertaintyAlgorithm(; active = CountOf(3)).active ===
                  CountOf(3)
            @test ActiveAssetsUncertaintyAlgorithm(; active = FractionOf(1.0)).active ===
                  FractionOf(1.0)
            tu = RoundNearestTiesUp
            @test PortfolioOptimisers.l1_active_pairs(CountOf(7), 10, tu) == 4
            @test PortfolioOptimisers.l1_active_pairs(FractionOf(0.7), 10, tu) == 4
            # Issue #2876: an exact half rounds up, and the product `0.575 * 100` is below one.
            @test PortfolioOptimisers.l1_active_count(FractionOf(0.5), 5, tu) == 3
            @test PortfolioOptimisers.l1_active_count(FractionOf(0.5), 7, tu) == 4
            @test PortfolioOptimisers.l1_active_count(FractionOf(0.575), 100, tu) == 58
            @test PortfolioOptimisers.l1_active_pairs(FractionOf(0.5), 10, tu) == 3
            @test PortfolioOptimisers.l1_active_pairs(FractionOf(0.575), 100, tu) == 29
            # The `rounding` field picks the mode, and a count of assets does not read it.
            @test ActiveAssetsUncertaintyAlgorithm().rounding === RoundNearestTiesUp
            @test PortfolioOptimisers.l1_active_count(FractionOf(0.5), 5, RoundDown) == 2
            @test PortfolioOptimisers.l1_active_count(FractionOf(0.5), 7, RoundNearest) == 4
            @test PortfolioOptimisers.l1_active_count(FractionOf(0.05), 10, RoundDown) == 1
            @test PortfolioOptimisers.l1_active_count(CountOf(3), 10, RoundDown) == 3
            @test PortfolioOptimisers.l1_active_pairs(FractionOf(0.5), 10, RoundDown) == 2
            @test PortfolioOptimisers.l1_active_pairs(FractionOf(0.7), 10, RoundUp) == 4
            # Issue #3018: an odd count is a half number of pairs, and the mode rounds it. The
            # count and the equal fraction then agree in each mode.
            @test PortfolioOptimisers.l1_active_pairs(CountOf(7), 10, RoundUp) == 4
            @test PortfolioOptimisers.l1_active_pairs(CountOf(7), 10, RoundDown) == 3
            @test PortfolioOptimisers.l1_active_pairs(CountOf(5), 10, RoundNearest) == 2
            @test PortfolioOptimisers.l1_active_pairs(CountOf(1), 10, RoundDown) == 1
            @test PortfolioOptimisers.l1_active_pairs(CountOf(30), 10, RoundUp) == 5
            for r in (RoundNearestTiesUp, RoundNearest, RoundDown, RoundUp), n in 2:12
                @test all(k -> PortfolioOptimisers.l1_active_pairs(CountOf(k), n, r) ==
                               PortfolioOptimisers.l1_active_pairs(FractionOf(k / n), n, r),
                          1:n)
            end
            # The mode that a fraction states wins over the field, for assets and for pairs.
            let c = PortfolioOptimisers.l1_active_count,
                p = PortfolioOptimisers.l1_active_pairs,
                dn = FractionOf(0.5; rounding = RoundDown),
                up = FractionOf(0.5; rounding = RoundUp)

                for r in (RoundNearestTiesUp, RoundNearest, RoundDown, RoundUp)
                    @test (c(dn, 5, r), c(up, 5, r)) == (2, 3)
                    @test (p(dn, 10, r), p(up, 10, r)) == (2, 3)
                end
            end
            # The calibration reads the field. The ladder takes the characteristic in
            # descending order, with no tie.
            let mus = [0.1, 0.08, 0.05, 0.03, 0.01], sds = fill(0.2, 5)
                fd(f, r) = ActiveAssetsUncertaintyAlgorithm(; active = FractionOf(f),
                                                            rounding = r)
                cnt(k, r = RoundNearestTiesUp) = ActiveAssetsUncertaintyAlgorithm(;
                                                                                  active = CountOf(k),
                                                                                  rounding = r)
                eps_of(m, paired) = PortfolioOptimisers.l1_resolve_eps(m, mus, sds, paired)
                @test eps_of(fd(0.5, RoundDown), false) == eps_of(cnt(2), false)
                @test eps_of(fd(0.5, RoundNearestTiesUp), false) == eps_of(cnt(3), false)
                @test eps_of(fd(0.5, RoundDown), false) !=
                      eps_of(fd(0.5, RoundNearestTiesUp), false)
                # `0.6 * 5 / 2 = 1.5` pairs.
                @test eps_of(fd(0.6, RoundDown), true) == eps_of(cnt(2), true)
                @test eps_of(fd(0.6, RoundNearestTiesUp), true) == eps_of(cnt(4), true)
                # A fraction that states its mode does not read the field.
                own(f, r) = ActiveAssetsUncertaintyAlgorithm(;
                                                             active = FractionOf(f;
                                                                                 rounding = RoundDown),
                                                             rounding = r)
                @test eps_of(own(0.5, RoundUp), false) == eps_of(cnt(2), false)
                @test eps_of(own(0.6, RoundUp), true) == eps_of(cnt(2), true)
                # An odd count of three assets is 1.5 pairs too.
                @test eps_of(cnt(3), true) == eps_of(cnt(4), true)
                @test eps_of(cnt(3, RoundDown), true) == eps_of(cnt(2), true)
            end
            # alg must be one of the two L1 shapes.
            @test_throws ArgumentError CharacteristicUncertaintySet(;
                                                                    shape = BoxUncertaintySetAlgorithm())
        end
        @testset "Mean-only: ucs and sigma_ucs throw" begin
            # The l1 ball bounds a characteristic vector; the paper defines no covariance
            # analogue, so these exist only to say so.
            ue = CharacteristicUncertaintySet()
            @test_throws ArgumentError ucs(ue, rdl1)
            @test_throws ArgumentError sigma_ucs(ue, rdl1)
            @test_throws ArgumentError ucs(ue, rdl1.X)
            @test_throws ArgumentError sigma_ucs(ue, rdl1.X)
            @test isa(mu_ucs(ue, rdl1), L1UncertaintySet)
        end
        @testset "Explicit radius passes through" begin
            ue = CharacteristicUncertaintySet(;
                                              shape = L1UncertaintySetAlgorithm(;
                                                                                radius = 0.0123))
            s = mu_ucs(ue, rdl1)
            @test s.eps == 0.0123
            @test isnothing(s.sd)
            ues = CharacteristicUncertaintySet(;
                                               shape = SignedL1UncertaintySetAlgorithm(;
                                                                                       radius_pos = 0.02,
                                                                                       radius_neg = 0.03,
                                                                                       scaled = false))
            ss = mu_ucs(ues, rdl1)
            @test (ss.ep, ss.en) == (0.02, 0.03)
        end
        @testset "scaled toggles the sigma scaling (S vs A1)" begin
            unscaled = mu_ucs(CharacteristicUncertaintySet(;
                                                           shape = L1UncertaintySetAlgorithm(;
                                                                                             radius = 0.01,
                                                                                             scaled = false)),
                              rdl1)
            scaled = mu_ucs(CharacteristicUncertaintySet(;
                                                         shape = L1UncertaintySetAlgorithm(;
                                                                                           radius = 0.01,
                                                                                           scaled = true)),
                            rdl1)
            @test isnothing(unscaled.sd)
            @test isapprox(scaled.sd, sd_hat)
        end
        @testset "Corollary 4: radius calibrated to a target active count" begin
            # active as a count and as a fraction of the universe must agree.
            for q in 1:(N - 1)
                ue = CharacteristicUncertaintySet(;
                                                  shape = L1UncertaintySetAlgorithm(;
                                                                                    radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                              active = q)))
                @test isapprox(mu_ucs(ue, rdl1).eps, (g(q) + g(q + 1)) / 2)
            end
            frac = mu_ucs(CharacteristicUncertaintySet(;
                                                       shape = L1UncertaintySetAlgorithm(;
                                                                                         radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                                   active = 0.2))),
                          rdl1)
            @test isapprox(frac.eps, (g(4) + g(5)) / 2)
            # Top of the ladder: any radius above g(N) activates everything, so the
            # calibration continues the final increment rather than sitting on the boundary.
            top = mu_ucs(CharacteristicUncertaintySet(;
                                                      shape = L1UncertaintySetAlgorithm(;
                                                                                        radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                                  active = N))),
                         rdl1)
            @test top.eps > g(N)
        end
        @testset "Corollary 11: scaled calibration uses the volatility-adjusted ladder" begin
            ue = CharacteristicUncertaintySet(;
                                              shape = L1UncertaintySetAlgorithm(;
                                                                                radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                          active = 4),
                                                                                scaled = true))
            s = mu_ucs(ue, rdl1)
            @test isapprox(s.eps, (gs(4) + gs(5)) / 2)
            # The scaled ladder is a genuinely different one.
            @test !isapprox(s.eps, (g(4) + g(5)) / 2)
        end
        @testset "Corollary 7: paired calibration activates long/short pairs" begin
            f(m) = sum(mu_t[i] - mu_t[m] for i in 1:m) +
                   sum(mu_t[N - m + 1] - mu_t[N - j + 1] for j in 1:m)
            # active counts assets; each paired ladder entry activates two.
            ue = CharacteristicUncertaintySet(;
                                              shape = L1UncertaintySetAlgorithm(;
                                                                                radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                          active = 8),
                                                                                paired = true))
            @test isapprox(mu_ucs(ue, rdl1).eps, (f(4) + f(5)) / 2)
            # The paired ladder differs from the long-only one.
            unpaired = CharacteristicUncertaintySet(;
                                                    shape = L1UncertaintySetAlgorithm(;
                                                                                      radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                                active = 8),
                                                                                      paired = false))
            @test !isapprox(mu_ucs(ue, rdl1).eps, mu_ucs(unpaired, rdl1).eps)
        end
        @testset "Ties across the cut are rejected, not silently mis-calibrated" begin
            # Assumption 1 of the paper excludes ties; a tied cut makes the closed form's
            # open interval empty, so no radius can deliver the requested count.
            Xt = copy(X)
            Xt[:, 2] .= Xt[:, 1]                      # assets 1 and 2 now identical
            rdt = ReturnsResult(; X = Xt, nx = string.("A", 1:N))
            ue = CharacteristicUncertaintySet(;
                                              shape = L1UncertaintySetAlgorithm(;
                                                                                radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                          active = 1)))
            @test_throws DomainError mu_ucs(ue, rdt)
        end
        @testset "The ladder starts at zero and never falls (#579)" begin
            # Lemma 2 reads the ladder as a bracket, so it must be non-decreasing, and its
            # first rung must be zero or no positive radius activates the first asset.
            for sds in (nothing, sd_hat)
                ladder = PortfolioOptimisers.l1_activation_ladder(mu_t, sds)
                @test iszero(ladder[1])
                @test issorted(ladder)
            end
        end
        @testset "A calibrated radius activates exactly the assets it targets (#579)" begin
            # The claim the whole family rests on: a radius from the open interval of
            # Lemma 2 activates exactly `q` assets, equally weighted (Corollary 4) or
            # inverse-volatility weighted (Corollary 11).
            slv = Solver(; name = :clarabel1, solver = Clarabel.Optimizer,
                         check_sol = (; allow_local = true, allow_almost = true),
                         settings = Dict("verbose" => false))
            function solve_long_only(q, scaled)
                ue = CharacteristicUncertaintySet(;
                                                  shape = L1UncertaintySetAlgorithm(;
                                                                                    radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                              active = q),
                                                                                    scaled = scaled))
                opt = JuMPOptimiser(; slv = slv, bgt = 1.0,
                                    wb = WeightBounds(; lb = 0.0, ub = 1.0),
                                    ret = ArithmeticReturn(; ucs = ue))
                return optimise(MeanRisk(; r = NoRisk(), obj = MaximumReturn(), opt = opt),
                                rdl1).w
            end
            for q in 1:N
                @test count(x -> abs(x) > 1e-6, solve_long_only(q, false)) == q
            end
            # The active weights are equal unscaled, and inverse-volatility scaled.
            w = solve_long_only(4, false)
            @test isapprox(w[w .> 1e-6], fill(0.25, 4); rtol = 1e-5)
            ws = solve_long_only(4, true)
            act = findall(x -> abs(x) > 1e-6, ws)
            @test isapprox(ws[act], inv.(sd_hat[act]) ./ sum(inv.(sd_hat[act]));
                           rtol = 1e-5)
            # The paired ladder activates the same count, split into two equal legs.
            function solve_paired(active)
                ue = CharacteristicUncertaintySet(;
                                                  shape = L1UncertaintySetAlgorithm(;
                                                                                    radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                              active = active),
                                                                                    paired = true))
                opt = JuMPOptimiser(; slv = slv, bgt = 0.0, sbgt = 0.5,
                                    wb = WeightBounds(; lb = -1.0, ub = 1.0),
                                    ret = ArithmeticReturn(; ucs = ue))
                w = optimise(MeanRisk(; r = NoRisk(), obj = MaximumReturn(), opt = opt),
                             rdl1).w
                return (count(x -> x > 1e-6, w), count(x -> x < -1e-6, w))
            end
            for a in 2:2:(N - 2)
                @test solve_paired(a) == (a ÷ 2, a ÷ 2)
            end
        end
        @testset "The three edges of the ladder resolution (#579)" begin
            alg = ActiveAssetsUncertaintyAlgorithm(; active = 1)
            # A one-rung ladder has no increment to continue, so the radius is the inert
            # `one`: a one-asset universe has its single weight pinned by the budget.
            @test isone(PortfolioOptimisers.l1_eps_from_ladder(alg, [0.0], 1))
            @test isone(mu_ucs(CharacteristicUncertaintySet(),
                               ReturnsResult(; X = X[:, 1:1], nx = ["A1"])).eps)
            # An empty ladder cannot be bracketed at all.
            @test_throws Exception PortfolioOptimisers.l1_eps_from_ladder(alg, Float64[], 1)
            # A paired calibration needs a pair.
            @test_throws ArgumentError mu_ucs(CharacteristicUncertaintySet(;
                                                                           shape = L1UncertaintySetAlgorithm(;
                                                                                                             paired = true)),
                                              ReturnsResult(; X = X[:, 1:1], nx = ["A1"]))
            # A number is a passthrough on both resolution routes.
            @test PortfolioOptimisers.l1_eps_from_ladder(0.5) == 0.5
            @test PortfolioOptimisers.l1_resolve_eps(0.25) == 0.25
        end
        @testset "An odd universe leaves its middle asset unpaired (#579)" begin
            # Lemma 5 forces w[i] == -w[N+1-i], so with an odd N the middle asset pairs
            # with itself and its weight solves w == -w. The ladder stops at N ÷ 2, and
            # every target at or above that rung resolves to the same radius.
            No = N + 1
            rdo = ReturnsResult(; X = hcat(X, X[:, 1] .+ 0.001), nx = string.("B", 1:No))
            eps_of(a) = mu_ucs(CharacteristicUncertaintySet(;
                                                            shape = L1UncertaintySetAlgorithm(;
                                                                                              radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                                        active = a),
                                                                                              paired = true)),
                               rdo).eps
            @test eps_of(2 * (No ÷ 2)) == eps_of(No) == eps_of(2 * No)
        end
        @testset "The paired count and the matching fraction agree (#579, #3018)" begin
            # Both targets name pairs, and one mode rounds an odd count and the matching
            # fraction, so the two name the same number of pairs. An exact half rounds up.
            paired_eps(a) = mu_ucs(CharacteristicUncertaintySet(;
                                                                shape = L1UncertaintySetAlgorithm(;
                                                                                                  radius = ActiveAssetsUncertaintyAlgorithm(;
                                                                                                                                            active = a),
                                                                                                  paired = true)),
                                   rdl1).eps
            @test paired_eps(4) == paired_eps(4 / N)
            @test paired_eps(8) == paired_eps(8 / N)
            @test paired_eps(7) == paired_eps(7 / N) == paired_eps(8)
            @test paired_eps(7) != paired_eps(6)
        end
    end
    @testset "Box Uncertainty sets" begin
        rng = StableRNG(123456789)
        ues = [DeltaUncertaintySet(;),
               NormalUncertaintySet(; pe = EmpiricalPrior(), rng = rng,
                                    shape = BoxUncertaintySetAlgorithm(), seed = 987654321),
               ARCHUncertaintySet(; shape = BoxUncertaintySetAlgorithm(), rng = rng,
                                  bootstrap = StationaryBootstrap(), seed = 987654321),
               ARCHUncertaintySet(; shape = BoxUncertaintySetAlgorithm(), rng = rng,
                                  bootstrap = MovingBootstrap(), seed = 987654321),
               ARCHUncertaintySet(; shape = BoxUncertaintySetAlgorithm(), rng = rng,
                                  bootstrap = CircularBootstrap(), seed = 987654321)]
        df = CSV.read(joinpath(@__DIR__, "assets/BoxUncertaintySet.csv.gz"), DataFrame)
        for (i, ue) in pairs(ues)
            mu_set1, sigma_set1 = ucs(ue, rd.X)
            mu1 = [mu_set1.lb; mu_set1.ub]
            sigma1 = [vec(sigma_set1.lb); vec(sigma_set1.ub)]

            mu_set2 = mu_ucs(ue, rd.X)
            mu2 = [mu_set2.lb; mu_set2.ub]

            sigma_set2 = sigma_ucs(ue, rd.X)
            sigma2 = [vec(sigma_set2.lb); vec(sigma_set2.ub)]

            success = isapprox(mu1, mu2)
            if !success
                println("Counter: $i")
                find_tol(mu1, mu2)
            end
            @test success

            success = isapprox(sigma1, sigma2)
            if !success
                println("Counter: $i")
                find_tol(sigma1, sigma2)
            end
            @test success

            success = isapprox([mu1; sigma1], df[!, i])
            if !success
                println("Dataframe iteration $i failed")
                find_tol([mu1; sigma1], df[!, i]; name1 = :sigma1, name2 = :sigma2)
            end
            @test success
        end
    end

    @testset "The delta box conventions" begin
        # #576. The two axes of the delta method are not in the same convention, and the
        # numbers below are the ones the docstrings of `mu_delta_box_set` and
        # `sigma_delta_box_set` state.
        rng = StableRNG(987654321)
        X = randn(rng, 60, 4)
        X[:, 2] .-= 0.5                      # force a negative mean on asset 2
        pr = prior(EmpiricalPrior(), X)
        dmu, dsigma = 0.1, 0.2
        ue = DeltaUncertaintySet(; dmu = dmu, dsigma = dsigma)
        # The mean axis writes a width. `lb` is zero everywhere, and the half-width the
        # model reads is `dmu * abs(mu)`, so `abs` fixes the width and never the centre.
        mu_set = mu_ucs(ue, X)
        @test all(iszero, mu_set.lb)
        @test (mu_set.ub .- mu_set.lb) ./ 2 ≈ dmu .* abs.(pr.mu)
        @test mu_set.centre == pr.mu
        @test pr.mu[2] < 0
        half = (mu_set.ub .- mu_set.lb) ./ 2
        @test mu_set.centre[2] - half[2] < mu_set.centre[2] < mu_set.centre[2] + half[2]
        # The covariance axis writes absolute bounds. They order entry by entry, on a
        # negative entry as much as on a positive one.
        sigma_set = sigma_ucs(ue, X)
        @test sigma_set.lb ≈ pr.sigma .- dsigma .* abs.(pr.sigma)
        @test sigma_set.ub ≈ pr.sigma .+ dsigma .* abs.(pr.sigma)
        @test sigma_set.centre == pr.sigma
        @test all(sigma_set.lb .<= pr.sigma .<= sigma_set.ub)
        @test any(pr.sigma .< 0)
        @test diag(sigma_set.ub) ≈ (1 + dsigma) .* diag(pr.sigma)
        @test diag(sigma_set.lb) ≈ (1 - dsigma) .* diag(pr.sigma)
        # A zero fraction is admitted on either axis and gives a degenerate box.
        ue0 = DeltaUncertaintySet(; dmu = 0.0, dsigma = 0.0)
        mu_set0, sigma_set0 = ucs(ue0, X)
        @test all(iszero, mu_set0.lb)
        @test all(iszero, mu_set0.ub)
        @test sigma_set0.lb == pr.sigma
        @test sigma_set0.ub == pr.sigma
        # The builder applies no `posdef!`, so a large `dsigma` leaves the lower bound
        # indefinite. The consumer reads both bounds entry by entry, so it needs neither
        # to be definite: the worst case stays finite, and for a long-only `w` it is
        # `w' * ub * w`, which is what `tr(Au * ub) - tr(Al * lb)` reduces to.
        big = sigma_ucs(DeltaUncertaintySet(; dsigma = 1.0), X)
        @test minimum(eigvals(Symmetric(Matrix(big.lb)))) < 0
        w = fill(1 / size(X, 2), size(X, 2))
        wc = UncertaintySetVariance(; ucs = big, sigma = pr.sigma)(w)
        @test isfinite(wc)
        @test wc ≈ dot(w, big.ub, w)
        @test wc > dot(w, pr.sigma, w)
        # The three verbs fit the prior separately, and agree on their common axes.
        mu_pair, sigma_pair = ucs(ue, X)
        @test mu_pair.lb == mu_set.lb
        @test mu_pair.ub == mu_set.ub
        @test sigma_pair.lb == sigma_set.lb
        @test sigma_pair.ub == sigma_set.ub
    end

    @testset "Ellipsoidal Uncertainty sets" begin
        rng = StableRNG(123456789)
        ues = [NormalUncertaintySet(; pe = EmpiricalPrior(), rng = rng, seed = 987654321,
                                    shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                               diagonal = true,
                                                                               radius = NormalKUncertaintyAlgorithm())),
               NormalUncertaintySet(; pe = EmpiricalPrior(), rng = rng, seed = 987654321,
                                    shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                               diagonal = false,
                                                                               radius = GeneralKUncertaintyAlgorithm())),
               NormalUncertaintySet(; pe = EmpiricalPrior(), rng = rng, seed = 987654321,
                                    shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                               diagonal = true,
                                                                               radius = ChiSquaredKUncertaintyAlgorithm())),
               NormalUncertaintySet(; pe = EmpiricalPrior(), rng = rng, seed = 987654321,
                                    shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                               diagonal = true,
                                                                               radius = 10)),
               ARCHUncertaintySet(;
                                  shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                             diagonal = true,
                                                                             radius = NormalKUncertaintyAlgorithm()),
                                  rng = rng, seed = 987654321,
                                  bootstrap = StationaryBootstrap()),
               ARCHUncertaintySet(;
                                  shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                             diagonal = false,
                                                                             radius = GeneralKUncertaintyAlgorithm()),
                                  rng = rng, seed = 987654321,
                                  bootstrap = MovingBootstrap()),
               ARCHUncertaintySet(;
                                  shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                             diagonal = true,
                                                                             radius = ChiSquaredKUncertaintyAlgorithm()),
                                  rng = rng, seed = 987654321,
                                  bootstrap = CircularBootstrap())]
        df = CSV.read(joinpath(@__DIR__, "assets/EllipsoidalUncertaintySet.csv.gz"),
                      DataFrame)
        for (i, ue) in pairs(ues)
            mu_set1, sigma_set1 = ucs(ue, rd.X)
            mu1 = [vec(mu_set1.sigma); mu_set1.k]
            sigma1 = [vec(sigma_set1.sigma); sigma_set1.k]

            mu_set2 = mu_ucs(ue, rd.X)
            mu2 = [vec(mu_set2.sigma); mu_set2.k]
            sigma_set2 = sigma_ucs(ue, rd.X)
            sigma2 = [vec(sigma_set2.sigma); sigma_set2.k]

            success = isapprox(mu1, mu2; rtol = 1e-6)
            if !success
                println("Mu iteration $i failed")
                find_tol(mu1, mu2)
            end
            @test success

            res = [mu1; sigma1; mu2; sigma2]
            success = isapprox(res, df[!, i]; rtol = 1e-6)
            if !success
                println("Data iteration $i failed")
                find_tol(res, df[!, i])
            end
            @test success
        end
    end
    @testset "Extraction primitives" begin
        # Shared post-sampling kernels used by every ucs / mu_ucs / sigma_ucs body.
        q = 0.25
        # box_quantile_bounds: symmetric element-wise quantile fill via an accessor.
        samples = Dict((1, 1) => [1.0, 2.0, 3.0, 4.0], (2, 2) => [10.0, 20.0, 30.0, 40.0],
                       (1, 2) => [5.0, 6.0, 7.0, 8.0])
        get_ij = (i, j) -> samples[(min(i, j), max(i, j))]
        lb, ub = PortfolioOptimisers.box_quantile_bounds(Float64, get_ij, 2, q, (;))
        @test lb[1, 1] == quantile([1.0, 2.0, 3.0, 4.0], q)
        @test ub[2, 2] == quantile([10.0, 20.0, 30.0, 40.0], 1 - q)
        @test lb[1, 2] == lb[2, 1] == quantile([5.0, 6.0, 7.0, 8.0], q)          # symmetric
        @test ub[1, 2] == ub[2, 1] == quantile([5.0, 6.0, 7.0, 8.0], 1 - q)
        @test eltype(lb) === Float64

        # vec_quantile_bounds: per-component quantile bounds over an N × M sample matrix.
        mus = [1.0 2.0 3.0 4.0; 10.0 20.0 30.0 40.0]
        vlb, vub = PortfolioOptimisers.vec_quantile_bounds(mus, q, (;))
        @test vlb ==
              [quantile([1.0, 2.0, 3.0, 4.0], q), quantile([10.0, 20.0, 30.0, 40.0], q)]
        @test vub == [quantile([1.0, 2.0, 3.0, 4.0], 1 - q),
                      quantile([10.0, 20.0, 30.0, 40.0], 1 - q)]

        # ellipsoidal_set: optional diagonalisation + k fit + class tag, one k-method at a time.
        cov = [2.0 0.5; 0.5 3.0]
        Xs = randn(StableRNG(1), 50, 2)
        # Number method returns k == the number verbatim; cov passed through untouched.
        s = PortfolioOptimisers.ellipsoidal_set(EllipsoidalUncertaintySetAlgorithm(5,
                                                                                   false),
                                                q, nothing, cov, MuUncertaintySetClass())
        @test s.k == 5
        @test s.sigma == cov
        @test s.class isa MuUncertaintySetClass
        # diagonal = true restricts cov to its diagonal before fitting k.
        sd = PortfolioOptimisers.ellipsoidal_set(EllipsoidalUncertaintySetAlgorithm(5,
                                                                                    true),
                                                 q, nothing, cov,
                                                 SigmaUncertaintySetClass())
        @test sd.sigma == LinearAlgebra.Diagonal(cov)
        @test sd.class isa SigmaUncertaintySetClass
        # General / ChiSq / Normal k-methods match k_ucs on the (possibly diagonalised) cov.
        for (method, samp) in ((GeneralKUncertaintyAlgorithm(), nothing),
                               (ChiSquaredKUncertaintyAlgorithm(), nothing),
                               (NormalKUncertaintyAlgorithm(), Xs))
            for diag in (false, true)
                e = PortfolioOptimisers.ellipsoidal_set(EllipsoidalUncertaintySetAlgorithm(method,
                                                                                           diag),
                                                        q, samp, cov,
                                                        MuUncertaintySetClass())
                cov_ref = diag ? LinearAlgebra.Diagonal(cov) : cov
                @test e.sigma == cov_ref
                @test e.k ==
                      PortfolioOptimisers.k_ucs(method, q, samp, cov_ref, size(cov_ref, 1))
            end
        end
    end
    @testset "The ellipsoid radius is the radius of THIS ellipsoid" begin
        # Both radius routes once read a quantity that has nothing to do with the ellipsoid
        # they size. ChiSq took its degrees of freedom from the number of simulations, and
        # the normal mean route drew its errors from the return law N(mu, sigma) rather than
        # from the estimator law N(mu, sigma / T). Both made k far too large.
        rng = StableRNG(191919)
        T, N = 300, 6
        X = randn(rng, T, N) * 0.01 .+ 0.001
        q = 0.05
        pr = prior(EmpiricalPrior(), X)

        # ChiSq: the degrees of freedom is the DIMENSION of the ellipsoid, so the two axes
        # must disagree, and n_sim must not enter at all.
        chisq = EllipsoidalUncertaintySetAlgorithm(;
                                                   radius = ChiSquaredKUncertaintyAlgorithm(),
                                                   diagonal = true)
        mu_set, sigma_set = ucs(NormalUncertaintySet(; shape = chisq, alpha = q, seed = 1),
                                X)
        @test isapprox(mu_set.k,
                       sqrt(PortfolioOptimisers.Distributions.cquantile(PortfolioOptimisers.Distributions.Chisq(N),
                                                                        q)))
        @test isapprox(sigma_set.k,
                       sqrt(PortfolioOptimisers.Distributions.cquantile(PortfolioOptimisers.Distributions.Chisq(N^2),
                                                                        q)))
        @test mu_set.k != sigma_set.k
        for n_sim in (10, 5000)
            other = ucs(NormalUncertaintySet(; shape = chisq, alpha = q, seed = 1,
                                             n_sim = n_sim), X)
            @test other[1].k == mu_set.k
            @test other[2].k == sigma_set.k
        end

        # NormalK on the mean axis: the empirical radius of a normal sample must land on the
        # chi-squared closed form, which is the same quantity computed two ways.
        normalk = EllipsoidalUncertaintySetAlgorithm(;
                                                     radius = NormalKUncertaintyAlgorithm(),
                                                     diagonal = false)
        k_emp = mu_ucs(NormalUncertaintySet(; shape = normalk, alpha = q, seed = 1,
                                            n_sim = 20_000), X).k
        @test isapprox(k_emp,
                       sqrt(PortfolioOptimisers.Distributions.cquantile(PortfolioOptimisers.Distributions.Chisq(N),
                                                                        q)); rtol = 0.05)
        # It is a Mahalanobis radius against sigma / T, so it must not carry a factor of
        # sqrt(T): drawing from the return law instead would put one there.
        @test k_emp < sqrt(T) / 2
    end
    @testset "A set carries the quantity it bounds (ADR 0050)" begin
        pr_ref = prior(EmpiricalPrior(), rd.X)
        @testset "The field is optional and validated" begin
            @test isnothing(BoxUncertaintySet(; lb = [0.1, 0.2], ub = [0.3, 0.4]).centre)
            @test BoxUncertaintySet(; lb = [0.1, 0.2], ub = [0.3, 0.4],
                                    centre = [1.0, 2.0]).centre == [1.0, 2.0]
            @test_throws DimensionMismatch BoxUncertaintySet(; lb = [0.1, 0.2],
                                                             ub = [0.3, 0.4],
                                                             centre = [1.0, 2.0, 3.0])
            @test isnothing(EllipsoidalUncertaintySet(; sigma = [1.0 0.0; 0.0 1.0], k = 2.0,
                                                      class = MuUncertaintySetClass()).centre)
            @test_throws DimensionMismatch EllipsoidalUncertaintySet(;
                                                                     sigma = [1.0 0.0;
                                                                              0.0 1.0],
                                                                     k = 2.0,
                                                                     class = MuUncertaintySetClass(),
                                                                     centre = [1.0, 2.0,
                                                                               3.0])
            @test isnothing(L1UncertaintySet(; eps = 0.1).mu)
            @test L1UncertaintySet(; eps = 0.1, mu = [1.0, 2.0]).mu == [1.0, 2.0]
            @test_throws DimensionMismatch L1UncertaintySet(; eps = 0.1, sd = [1.0, 2.0],
                                                            mu = [1.0, 2.0, 3.0])
            @test_throws Exception L1UncertaintySet(; eps = 0.1, mu = [1.0, Inf])
            @test isnothing(SignedL1UncertaintySet(; ep = 0.1, en = 0.2).mu)
            @test_throws DimensionMismatch SignedL1UncertaintySet(; ep = 0.1, en = 0.2,
                                                                  sd = [1.0, 2.0],
                                                                  mu = [1.0, 2.0, 3.0])
            # The pre-fix positional arities still construct, and carry nothing.
            @test isnothing(BoxUncertaintySet([0.1, 0.2], [0.3, 0.4]).centre)
            @test isnothing(EllipsoidalUncertaintySet([1.0 0.0; 0.0 1.0], 2.0,
                                                      MuUncertaintySetClass()).centre)
            @test isnothing(L1UncertaintySet(0.1, nothing).mu)
            @test isnothing(SignedL1UncertaintySet(0.1, 0.2, nothing).mu)
        end
        @testset "Every producer populates it" begin
            rng = StableRNG(123456789)
            ues = [DeltaUncertaintySet(;),
                   NormalUncertaintySet(; rng = rng, shape = BoxUncertaintySetAlgorithm(),
                                        seed = 987654321),
                   NormalUncertaintySet(; rng = rng, seed = 987654321,
                                        shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                                   radius = ChiSquaredKUncertaintyAlgorithm())),
                   ARCHUncertaintySet(; shape = BoxUncertaintySetAlgorithm(), rng = rng,
                                      bootstrap = StationaryBootstrap(), seed = 987654321),
                   ARCHUncertaintySet(;
                                      shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                                 radius = ChiSquaredKUncertaintyAlgorithm()),
                                      rng = rng, bootstrap = CircularBootstrap(),
                                      seed = 987654321)]
            for ue in ues
                mu_set, sigma_set = ucs(ue, rd.X)
                @test mu_set.centre == pr_ref.mu
                @test sigma_set.centre == pr_ref.sigma
                @test mu_ucs(ue, rd.X).centre == pr_ref.mu
                @test sigma_ucs(ue, rd.X).centre == pr_ref.sigma
            end
            # The l1 family is mean-only, so the field is the characteristic vector itself.
            for alg in (L1UncertaintySetAlgorithm(), SignedL1UncertaintySetAlgorithm())
                @test mu_ucs(CharacteristicUncertaintySet(; shape = alg), rd.X).mu ==
                      pr_ref.mu
            end
        end
        @testset "The carried quantity wins over the fallback" begin
            # The value-level twin of the JuMP worst-case variance. It is the same
            # resolution, so a scalar evaluation cannot disagree with the model.
            w = fill(1 / size(rd.X, 2), size(rd.X, 2))
            A = pr_ref.sigma
            B = A * 2
            shape = LinearAlgebra.Diagonal(ones(size(A, 1)^2))
            carried = UncertaintySetVariance(;
                                             ucs = EllipsoidalUncertaintySet(;
                                                                             sigma = shape,
                                                                             k = 1.5,
                                                                             class = SigmaUncertaintySetClass(),
                                                                             centre = A),
                                             sigma = B)
            bare_a = UncertaintySetVariance(;
                                            ucs = EllipsoidalUncertaintySet(; sigma = shape,
                                                                            k = 1.5,
                                                                            class = SigmaUncertaintySetClass()),
                                            sigma = A)
            bare_b = UncertaintySetVariance(;
                                            ucs = EllipsoidalUncertaintySet(; sigma = shape,
                                                                            k = 1.5,
                                                                            class = SigmaUncertaintySetClass()),
                                            sigma = B)
            @test carried(w) == bare_a(w)
            @test carried(w) != bare_b(w)
            # A box covariance set names no centre: its worst case is built from the
            # bounds alone, so the field is inert on that route.
            box_carried = UncertaintySetVariance(;
                                                 ucs = BoxUncertaintySet(; lb = A - abs.(A),
                                                                         ub = A + abs.(A),
                                                                         centre = A),
                                                 sigma = B)
            box_bare = UncertaintySetVariance(;
                                              ucs = BoxUncertaintySet(; lb = A - abs.(A),
                                                                      ub = A + abs.(A)),
                                              sigma = B)
            @test box_carried(w) == box_bare(w)
        end
        @testset "A view carries the field" begin
            i = [1, 3, 5]
            lbv, ubv, valv = pr_ref.mu .- 0.1, pr_ref.mu .+ 0.1, pr_ref.mu
            bv = PortfolioOptimisers.port_opt_view(BoxUncertaintySet(; lb = lbv, ub = ubv,
                                                                     centre = valv), i)
            @test bv.centre == valv[i]
            bm = PortfolioOptimisers.port_opt_view(BoxUncertaintySet(;
                                                                     lb = pr_ref.sigma .-
                                                                          0.1,
                                                                     ub = pr_ref.sigma .+
                                                                          0.1,
                                                                     centre = pr_ref.sigma),
                                                   i)
            @test bm.centre == pr_ref.sigma[i, i]
            ev = PortfolioOptimisers.port_opt_view(EllipsoidalUncertaintySet(;
                                                                             sigma = pr_ref.sigma,
                                                                             k = 1.5,
                                                                             class = MuUncertaintySetClass(),
                                                                             centre = pr_ref.mu),
                                                   i)
            @test ev.centre == pr_ref.mu[i]
            # On the covariance ellipsoid the carried value takes the asset index, while
            # the shape matrix takes the fourth-moment index.
            N = size(pr_ref.sigma, 1)
            em = PortfolioOptimisers.port_opt_view(EllipsoidalUncertaintySet(;
                                                                             sigma = LinearAlgebra.Diagonal(ones(N^2)),
                                                                             k = 1.5,
                                                                             class = SigmaUncertaintySetClass(),
                                                                             centre = pr_ref.sigma),
                                                   i)
            @test em.centre == pr_ref.sigma[i, i]
            @test size(em.sigma, 1) == length(i)^2
            l1v = PortfolioOptimisers.port_opt_view(L1UncertaintySet(; eps = 0.1,
                                                                     sd = sqrt.(LinearAlgebra.diag(pr_ref.sigma)),
                                                                     mu = pr_ref.mu), i)
            @test l1v.eps == 0.1
            @test l1v.mu == pr_ref.mu[i]
            @test l1v.sd == sqrt.(LinearAlgebra.diag(pr_ref.sigma))[i]
            sl1v = PortfolioOptimisers.port_opt_view(SignedL1UncertaintySet(; ep = 0.1,
                                                                            en = 0.2,
                                                                            mu = pr_ref.mu),
                                                     i)
            @test sl1v.ep == 0.1
            @test sl1v.en == 0.2
            @test sl1v.mu == pr_ref.mu[i]
        end
    end
    @testset "The map's vocabulary (#575)" begin
        @testset "The three passthrough routes return their own argument" begin
            # `ucs` on an already-built pair hands the pair back, so a consumer never has
            # to ask whether its slot holds an estimator or a result.
            b1 = BoxUncertaintySet(; lb = [0.1, 0.2], ub = [0.3, 0.4])
            b2 = BoxUncertaintySet(; lb = [0.0 0.0; 0.0 0.0], ub = [1.0 0.5; 0.5 1.0])
            @test isnothing(ucs(nothing))
            @test ucs((b1, b2)) === (b1, b2)
            @test ucs((nothing, b2)) === (nothing, b2)
            # The trailing arguments are absorbed, so the same call shape serves the
            # estimator method.
            @test ucs((b1, b2), rd.X, nothing; dims = 1) === (b1, b2)
            @test mu_ucs(b1) === b1
            @test isnothing(mu_ucs(nothing))
            @test sigma_ucs(b2) === b2
            @test isnothing(sigma_ucs(nothing))
            # An estimator carries no asset axis, so a view hands it back unchanged.
            ue = NormalUncertaintySet()
            @test PortfolioOptimisers.port_opt_view(ue, [1, 2]) === ue
            @test isnothing(PortfolioOptimisers.port_opt_view(nothing, [1, 2]))
        end
        @testset "The ReturnsResult forwards check both preconditions" begin
            # `rd.X` is nothing: every one of the three raises.
            rd_no_X = ReturnsResult()
            ue = NormalUncertaintySet()
            @test_throws PortfolioOptimisers.IsNothingError ucs(ue, rd_no_X)
            @test_throws PortfolioOptimisers.IsNothingError mu_ucs(ue, rd_no_X)
            @test_throws PortfolioOptimisers.IsNothingError sigma_ucs(ue, rd_no_X)
            # A factor prior with no factor returns: the second raise, on all three.
            uf = NormalUncertaintySet(; pe = FactorPrior(), n_sim = 20, seed = 7)
            rd_no_F = ReturnsResult(; X = rd.X, nx = rd.nx)
            @test isa(uf.pe, PortfolioOptimisers.AbstractHighLowOrderPriorEstimator_Factor)
            @test_throws PortfolioOptimisers.IsNothingError ucs(uf, rd_no_F)
            @test_throws PortfolioOptimisers.IsNothingError mu_ucs(uf, rd_no_F)
            @test_throws PortfolioOptimisers.IsNothingError sigma_ucs(uf, rd_no_F)
        end
        @testset "ucs_selector takes the branches its table names" begin
            b = BoxUncertaintySet(; lb = [0.1], ub = [0.3])
            ue = NormalUncertaintySet()
            @test isnothing(PortfolioOptimisers.ucs_selector(nothing, nothing))
            @test PortfolioOptimisers.ucs_selector(b, nothing) === b
            @test PortfolioOptimisers.ucs_selector(b, ue) === b
            @test PortfolioOptimisers.ucs_selector(nothing, ue) === ue
        end
        @testset "The general radius is Cantelli's bound at k" begin
            # k = sqrt((1 - q) / q) inverts to 1 / (1 + k^2) == q exactly, which is the
            # one-sided Chebyshev tail at k standard deviations.
            for q in (0.01, 0.05, 0.1, 0.25)
                k = PortfolioOptimisers.k_ucs(GeneralKUncertaintyAlgorithm(), q)
                @test k ≈ sqrt((1 - q) / q)
                @test 1 / (1 + k^2) ≈ q
            end
            # It reads neither the sample nor the shape matrix.
            @test PortfolioOptimisers.k_ucs(GeneralKUncertaintyAlgorithm(), 0.05) ==
                  PortfolioOptimisers.k_ucs(GeneralKUncertaintyAlgorithm(), 0.05,
                                            randn(StableRNG(3), 10, 4),
                                            LinearAlgebra.Diagonal(ones(4)))
        end
        @testset "The chi-squared radius reads the dimension of the set (#1425)" begin
            # The chi-squared radius reads `df` alone, and `df` has no default: the side of
            # the shape is too large on a full covariance shape.
            for p in (4, 16)
                k = PortfolioOptimisers.k_ucs(ChiSquaredKUncertaintyAlgorithm(), 0.05,
                                              nothing, LinearAlgebra.Diagonal(ones(16)), p)
                @test k ≈ sqrt(quantile(Distributions.Chisq(p), 0.95))
            end
            @test_throws MethodError PortfolioOptimisers.k_ucs(ChiSquaredKUncertaintyAlgorithm(),
                                                               0.05, nothing,
                                                               LinearAlgebra.Diagonal(ones(4)))
            # A symmetric N x N matrix has N(N+1)/2 free entries, so a full covariance
            # shape reads that many degrees of freedom. A diagonal shape keeps N^2, the
            # expected value of its statistic, and the mean axis reads N either way.
            N = 4
            ud = PortfolioOptimisers.ucs_dimension
            @test ud(MuUncertaintySetClass(), false, N) == N
            @test ud(MuUncertaintySetClass(), true, N) == N
            @test ud(SigmaUncertaintySetClass(), true, N^2) == N^2
            @test ud(SigmaUncertaintySetClass(), false, N^2) == N * (N + 1) ÷ 2
            # A full shape that is the sample covariance of M errors has rank at most
            # M - 1, so the dimension is capped there. A diagonal shape takes no cap.
            @test ud(SigmaUncertaintySetClass(), false, N^2, 5) == 4
            @test ud(SigmaUncertaintySetClass(), false, N^2, 100) == N * (N + 1) ÷ 2
            @test ud(SigmaUncertaintySetClass(), true, N^2, 5) == N^2
            @test ud(MuUncertaintySetClass(), false, N, 3) == 2
            @test ud(MuUncertaintySetClass(), false, N, 100) == N
            @test ud(MuUncertaintySetClass(), true, N, 3) == N
            k_free = sqrt(quantile(Distributions.Chisq(N * (N + 1) ÷ 2), 0.95))
            k_amb = sqrt(quantile(Distributions.Chisq(N^2), 0.95))
            S = Matrix{Float64}(LinearAlgebra.I, N^2, N^2)
            # A full shape reads N(N+1)/2 on every route, and a diagonal shape reads N^2.
            km = ChiSquaredKUncertaintyAlgorithm()
            e = PortfolioOptimisers.ellipsoidal_set(EllipsoidalUncertaintySetAlgorithm(km,
                                                                                       false),
                                                    0.05, nothing, S,
                                                    SigmaUncertaintySetClass())
            @test e.k ≈ k_free
            ed = PortfolioOptimisers.ellipsoidal_set(EllipsoidalUncertaintySetAlgorithm(km,
                                                                                        true),
                                                     0.05, nothing, S,
                                                     SigmaUncertaintySetClass())
            @test ed.k ≈ k_amb
            for d in (false, true)
                alg = NormBallUncertaintySetAlgorithm(; radius = km, diagonal = d)
                nb = PortfolioOptimisers.norm_ball_set(alg, 0.05, nothing, S,
                                                       SigmaUncertaintySetClass())
                @test nb.kappa ≈ (d ? k_amb : k_free)
            end
            @test PortfolioOptimisers.k_ucs(km, 0.05, nothing, S, 3) ≈
                  sqrt(quantile(Distributions.Chisq(3), 0.95))
            # The empirical radius absorbs `df`, because its distances carry the dimension.
            Xs = randn(StableRNG(1425), 50, 3)
            C3 = Statistics.cov(Xs)
            @test PortfolioOptimisers.k_ucs(NormalKUncertaintyAlgorithm(), 0.05, Xs, C3,
                                            1) ==
                  PortfolioOptimisers.k_ucs(NormalKUncertaintyAlgorithm(), 0.05, Xs, C3, 3)
        end
        @testset "A constant asset adds no dimension to a chi-squared radius (#3123)" begin
            #=
            The estimation error of a constant asset is exactly zero, so the squared distance
            of a normal error has the chi-squared law of the other assets. The degrees of
            freedom counted the side of the shape, so cash made the set of every other asset
            wider. The radius with cash is now the radius without it, on each route.
            =#
            rng = StableRNG(3123)
            N, T = 4, 150
            Y = randn(rng, T, N) * 0.01 .+ 0.004 .* randn(rng, T)
            keep = [1, 2, 4, 5]
            Yc = fill(0.0003, T, N + 1)
            Yc[:, keep] = Y
            km = ChiSquaredKUncertaintyAlgorithm()
            quant(m) = sqrt(quantile(Distributions.Chisq(m), 0.95))
            for d in (false, true)
                ell = EllipsoidalUncertaintySetAlgorithm(; radius = km, diagonal = d)
                nb = NormBallUncertaintySetAlgorithm(; radius = km, diagonal = d)
                want = (quant(N), quant(d ? N^2 : N * (N + 1) ÷ 2))
                # 200 resamples, so the limit of `M - 1` does not bind.
                for ue in (NormalUncertaintySet(; shape = ell),
                           ARCHUncertaintySet(; shape = ell, n_sim = 200, seed = 1))
                    sc, s = ucs(ue, Yc), ucs(ue, Y)
                    @test sc[1].k ≈ s[1].k ≈ want[1]
                    @test sc[2].k ≈ s[2].k ≈ want[2]
                    @test mu_ucs(ue, Yc).k == sc[1].k && sigma_ucs(ue, Yc).k == sc[2].k
                end
                sc = ucs(NormalUncertaintySet(; shape = nb), Yc)
                @test sc[1].kappa ≈ want[1]
                @test sc[2].kappa ≈ want[2]
            end
            # The limit of `M - 1` sampled errors stays, and the count comes first.
            ud = PortfolioOptimisers.ucs_dimension
            D = LinearAlgebra.Diagonal([1.0, 0.0, 2.0, 3.0])
            @test ud(MuUncertaintySetClass(), false, D) == 3
            @test ud(MuUncertaintySetClass(), false, D, 3) == 2
            @test ud(MuUncertaintySetClass(), true, D, 3) == 3
            # Two assets, one constant: one free entry of four.
            D = LinearAlgebra.Diagonal([1.0, 0.0, 0.0, 0.0])
            @test ud(SigmaUncertaintySetClass(), false, D) == 1
            # A shape of zeros is one point at each radius, so the side stays.
            @test ud(MuUncertaintySetClass(), false, zeros(3, 3)) == 3
        end
        @testset "The full Normal covariance set holds its stated level (#1425)" begin
            # The error of a sample covariance is symmetric, so the Normal shape
            # (I + K)(Σ ⊗ Σ) / T has rank N(N+1)/2 = 15 of 25, and its squared Mahalanobis
            # distance is chi-squared with 15 degrees of freedom. The chi-squared radius at
            # 15 and the empirical radius of the sampled errors therefore agree, and the
            # radius at N^2 = 25 covers almost every error.
            rng = StableRNG(1425)
            N, T = 5, 120
            A = randn(rng, N, N) * 0.01
            X = randn(rng, T, N) * transpose(A)
            ell(km) = EllipsoidalUncertaintySetAlgorithm(; radius = km, diagonal = false)
            sc = sigma_ucs(NormalUncertaintySet(;
                                                shape = ell(ChiSquaredKUncertaintyAlgorithm())),
                           X)
            # The radius at N^2 = 25, the side of the shape, given as a number.
            sa = sigma_ucs(NormalUncertaintySet(;
                                                shape = ell(sqrt(quantile(Distributions.Chisq(25),
                                                                          0.95)))), X)
            sn = sigma_ucs(NormalUncertaintySet(;
                                                shape = ell(NormalKUncertaintyAlgorithm()),
                                                n_sim = 20_000, rng = StableRNG(7)), X)
            @test sc.sigma == sa.sigma == sn.sigma
            @test sc.k ≈ sqrt(quantile(Distributions.Chisq(15), 0.95))
            @test sa.k ≈ sqrt(quantile(Distributions.Chisq(25), 0.95))
            # Measured: 5.000 (chi-squared), 5.027 (empirical), 6.136 (side of the shape).
            @test isapprox(sn.k, sc.k; rtol = 0.02)
            @test sa.k / sn.k > 1.15
            # The coverage of each radius on errors drawn from the fitted covariance, one
            # sample covariance of T normal returns at a time.
            Σ = sc.centre
            L = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Σ)).L
            d2 = map(1:20_000) do _
                E = Statistics.cov(randn(rng, T, N) * transpose(L)) - Σ
                e = vec((E + transpose(E)) / 2)
                return LinearAlgebra.dot(e, sc.sigma \ e)
            end
            # Measured: mean distance 15.13, the rank and not N^2 = 25. The radius at 15
            # covers 0.939, short of 0.95 because a sample covariance of 120 returns is not
            # exactly normal, and the radius at 25 covers 0.997.
            @test isapprox(Statistics.mean(d2), 15; rtol = 0.02)
            @test isapprox(Statistics.mean(d2 .<= sc.k^2), 0.95; atol = 0.02)
            @test Statistics.mean(d2 .<= sa.k^2) > 0.99
        end
        @testset "The empirical radius measures against the shape it is given" begin
            # `ellipsoidal_set` takes the diagonal BEFORE it fits k, so on the default the
            # quantile is one of distances against the diagonal shape, not the full one.
            rng = StableRNG(20250828)
            Xd = randn(rng, 252, 5) * 0.01
            cv = Statistics.cov(Xd)
            km = NormalKUncertaintyAlgorithm()
            e_full = PortfolioOptimisers.ellipsoidal_set(EllipsoidalUncertaintySetAlgorithm(km,
                                                                                            false),
                                                         0.05, Xd, cv,
                                                         MuUncertaintySetClass())
            e_diag = PortfolioOptimisers.ellipsoidal_set(EllipsoidalUncertaintySetAlgorithm(km,
                                                                                            true),
                                                         0.05, Xd, cv,
                                                         MuUncertaintySetClass())
            d2_diag = [LinearAlgebra.dot(Xd[t, :], LinearAlgebra.Diagonal(cv) \ Xd[t, :])
                       for t in axes(Xd, 1)]
            @test e_diag.k ≈ sqrt(quantile(d2_diag, 0.95))
            @test e_diag.sigma == LinearAlgebra.Diagonal(cv)
            @test !isapprox(e_full.k, e_diag.k)
            # The full-shape radius is the hand computation against the full shape.
            d2_full = [LinearAlgebra.dot(Xd[t, :], cv \ Xd[t, :]) for t in axes(Xd, 1)]
            @test e_full.k ≈ sqrt(quantile(d2_full, 0.95))
            # The docstrings of `NormalKUncertaintyAlgorithm` and `ellipsoidal_set` quote
            # this pair as the illustration of the difference, so pin it here: the prose
            # and the suite cannot then drift apart.
            @test round(e_full.k; digits = 4) == 3.4463
            @test round(e_diag.k; digits = 4) == 3.4407
            # Those same two docstrings say that neither shape is reliably the larger, so
            # a reader must not read an ordering rule out of the single pair above.
            n_diag_larger = count(1:60) do s
                Xs = randn(StableRNG(s), 252, 5) * 0.01
                cvs = Statistics.cov(Xs)
                kf = PortfolioOptimisers.ellipsoidal_set(EllipsoidalUncertaintySetAlgorithm(km,
                                                                                            false),
                                                         0.05, Xs, cvs,
                                                         MuUncertaintySetClass()).k
                kd = PortfolioOptimisers.ellipsoidal_set(EllipsoidalUncertaintySetAlgorithm(km,
                                                                                            true),
                                                         0.05, Xs, cvs,
                                                         MuUncertaintySetClass()).k
                return kd > kf
            end
            @test n_diag_larger == 34
        end
        @testset "vec_quantile_bounds reads rows, so its input is N x n_sim" begin
            # A rectangular sample settles the axis: three components, four hundred draws.
            mus = randn(StableRNG(99), 3, 400) .+ [10.0, 20.0, 30.0]
            lb, ub = PortfolioOptimisers.vec_quantile_bounds(mus, 0.025, (;))
            @test length(lb) == 3
            @test length(ub) == 3
            @test all(lb .<= ub)
            @test all(lb .<= vec(Statistics.mean(mus; dims = 2)) .<= ub)
        end
        @testset "box_quantile_bounds is symmetric and brackets the centre" begin
            rng = StableRNG(5150)
            N = 4
            base = Statistics.cov(randn(rng, 200, N))
            sims = map(1:300) do _
                s = base .+ 1e-4 * randn(rng, N, N)
                return (s + s') / 2
            end
            get_ij = (i, j) -> [s[i, j] for s in sims]
            lb, ub = PortfolioOptimisers.box_quantile_bounds(Float64, get_ij, N, 0.025, (;))
            @test LinearAlgebra.issymmetric(lb)
            @test LinearAlgebra.issymmetric(ub)
            @test all(lb .<= ub)
            @test all(lb .<= sum(sims) / length(sims) .<= ub)
        end
        @testset "A skewed sample puts its mean outside both quantile bounds" begin
            # Ninety-nine zeros and one outlier: both quantiles are zero and the mean is ten,
            # so the two builders bracket the mean of a near-normal sample only.
            s = [zeros(99); 1000.0]
            lb, ub = PortfolioOptimisers.vec_quantile_bounds(reshape(s, 1, 100), 0.025, (;))
            @test lb == ub == [0.0]
            @test Statistics.mean(s) == 10.0
            blb, bub = PortfolioOptimisers.box_quantile_bounds(Float64, (i, j) -> s, 1,
                                                               0.025, (;))
            @test blb == bub == fill(0.0, 1, 1)
        end
        @testset "A view carries k through, so it is not the subset's own fit" begin
            # The restricted shape matrix equals the one fitted on the subset alone, but
            # the radius does not: only the general route, which reads neither the data nor
            # the shape, is invariant under the restriction.
            rng = StableRNG(778899)
            Nf = 4
            i = [1, 3]
            Xf = randn(rng, 400, Nf) * 0.01
            Xs = Xf[:, i]
            for (method, invariant) in ((GeneralKUncertaintyAlgorithm(), true),
                                        (ChiSquaredKUncertaintyAlgorithm(), false),
                                        (NormalKUncertaintyAlgorithm(), false))
                alg = EllipsoidalUncertaintySetAlgorithm(; radius = method, diagonal = true)
                ue = NormalUncertaintySet(; shape = alg, n_sim = 200, seed = 42)
                mu_full, sigma_full = ucs(ue, Xf)
                mu_sub, sigma_sub = ucs(ue, Xs)
                mv = PortfolioOptimisers.port_opt_view(mu_full, i)
                sv = PortfolioOptimisers.port_opt_view(sigma_full, i)
                # The shapes agree on both axes, whatever the radius route.
                @test Matrix(mv.sigma) ≈ Matrix(mu_sub.sigma)
                @test Matrix(sv.sigma) ≈ Matrix(sigma_sub.sigma)
                @test size(sv.sigma, 1) == length(i)^2
                @test isapprox(mv.k, mu_sub.k) == invariant
                @test isapprox(sv.k, sigma_sub.k) == invariant
                # The view never shrinks the radius, so it is the conservative choice.
                @test mv.k >= mu_sub.k
                @test sv.k >= sigma_sub.k
            end
        end
    end
    @testset "The normal law's arithmetic (#577)" begin
        @testset "The chi-squared route lands on the generic method" begin
            # The three chi-squared specialisations were deleted: their bodies were
            # identical, line for line, to the `<:Any` fallback below them, and the
            # fallback already catches `ChiSquaredKUncertaintyAlgorithm`. Dispatch must
            # still land on one unambiguous method, and give the same radii.
            rng = StableRNG(1357)
            Xd = randn(rng, 300, 4) * 0.01
            alg = EllipsoidalUncertaintySetAlgorithm(;
                                                     radius = ChiSquaredKUncertaintyAlgorithm())
            ue = NormalUncertaintySet(; shape = alg, seed = 11, n_sim = 500)
            # The shape is dispatched on the prior-result arm (#1015): the returns-data
            # arm is one method per verb, and hands the fitted prior to the arm of the
            # same set without its prior.
            ue0 = NormalUncertaintySet(; pe = nothing, shape = alg, seed = 11, n_sim = 500)
            for f in (ucs, mu_ucs, sigma_ucs)
                @test length(methods(f, (typeof(ue), Matrix{Float64}))) == 1
                ms = methods(f, (typeof(ue0), typeof(prior(EmpiricalPrior(), Xd))))
                @test length(ms) == 1
                # The one method that answers is the generic ellipsoidal fallback, not
                # a specialisation on the radius algorithm.
                # With the specialisation gone the algorithm parameter is
                # unconstrained, so the signature names no radius algorithm at all.
                sig = string(only(ms).sig)
                @test occursin("EllipsoidalUncertaintySetAlgorithm", sig)
                @test !occursin("ChiSquaredKUncertaintyAlgorithm", sig)
                @test !occursin("NormalKUncertaintyAlgorithm", sig)
            end
            m, s = ucs(ue, Xd)
            @test mu_ucs(ue, Xd).k == m.k
            @test sigma_ucs(ue, Xd).k == s.k
            # The radii the deleted specialisations produced, recorded before the cut.
            @test m.k ≈ 3.0802157451680485
            @test s.k ≈ 5.127984750841625
            # A plain number and the general algorithm take the same route.
            for method in (GeneralKUncertaintyAlgorithm(), 2.5)
                uf = NormalUncertaintySet(; seed = 11,
                                          shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                                     radius = method))
                mf, sf = ucs(uf, Xd)
                @test mf.k == mu_ucs(uf, Xd).k
                @test sf.k == sigma_ucs(uf, Xd).k
            end
        end
        @testset "The commutation matrix transposes the vectorisation" begin
            # A SYMMETRIC matrix cannot separate K from the identity, so the check is
            # run on non-symmetric ones.
            A = reshape(collect(1.0:6.0), 2, 3)
            K23 = PortfolioOptimisers.commutation_matrix(A)
            @test size(K23) == (6, 6)
            @test K23 * vec(A) == vec(transpose(A))
            B = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0]
            K3 = PortfolioOptimisers.commutation_matrix(B)
            @test !issymmetric(B)
            @test K3 * vec(B) == vec(transpose(B))
            # It is a permutation, so it is its own inverse and holds one entry per row.
            @test K3 * K3 == I(9)
            @test count(!iszero, K3) == 9
            # The symmetric case is the one that proves nothing.
            S = B + transpose(B)
            @test K3 * vec(S) == vec(S)
        end
        @testset "The two asymptotic covariances are the normal sampling law" begin
            rng = StableRNG(20250828)
            N, T = 4, 500
            L = tril(randn(rng, N, N)) + 3 * I
            sigma = L * transpose(L) / 50
            sigma_mu = PortfolioOptimisers.mu_asymptotic_cov(PositiveDefinite(), sigma, T)
            @test sigma_mu ≈ sigma / T
            ss = PortfolioOptimisers.sigma_asymptotic_cov(PositiveDefinite(), sigma_mu,
                                                          sigma, T)
            # Cajas (2025) Equations 11.17 and 11.24, Magnus and Neudecker's form of the
            # asymptotic covariance of vec(S): T (I + K) kron(S/T, S/T) == (I + K) kron(S, S) / T.
            K = Matrix(PortfolioOptimisers.commutation_matrix(sigma))
            @test Matrix(ss) ≈ (I + K) * kron(sigma, sigma) / T
            # Its (i,j) diagonal entry is the variance of the (i,j) entry of a
            # Wishart(T, sigma / T) draw, so the sample `ucs` builds from those draws and
            # the shape it measures them against are on one scale.
            hand = [(sigma[i, i] * sigma[j, j] + sigma[i, j]^2) / T for j in 1:N
                    for i in 1:N]
            @test diag(Matrix(ss)) ≈ hand
            ws = rand(StableRNG(5), Distributions.Wishart(T, sigma_mu), 20_000)
            @test isapprox(sum(ws) / length(ws), sigma; rtol = 5e-3)
            emp = [var(getindex.(ws, i, j)) for j in 1:N for i in 1:N]
            @test isapprox(emp, hand; rtol = 5e-2)
        end
        @testset "The empirical route measures an error, not a level" begin
            # Drawing from N(mu, sigma) in place of N(mu, sigma / T) multiplies every
            # deviation, and therefore the radius, by sqrt(T).
            rng = StableRNG(777)
            N, T, q = 4, 250, 0.05
            L = tril(randn(rng, N, N)) + 3 * I
            sigma = L * transpose(L) / 50
            sigma_mu = sigma / T
            Z = randn(StableRNG(11), N, 5_000)
            Xa = transpose(cholesky(Symmetric(sigma_mu)).L * Z)
            Xb = transpose(cholesky(Symmetric(sigma)).L * Z)
            ka = PortfolioOptimisers.k_ucs(NormalKUncertaintyAlgorithm(), q, Xa, sigma_mu,
                                           N)
            kb = PortfolioOptimisers.k_ucs(NormalKUncertaintyAlgorithm(), q, Xb, sigma_mu,
                                           N)
            @test kb / ka ≈ sqrt(T)
        end
        @testset "The box halves the tail and the ellipsoid does not" begin
            rng = StableRNG(4242)
            N = 3
            Xd = randn(rng, 400, N) * 0.01
            ue = NormalUncertaintySet(; shape = BoxUncertaintySetAlgorithm(), alpha = 0.05,
                                      n_sim = 4_000, seed = 1)
            pr_b = prior(ue.pe, Xd)
            Tb, sigma_mu, q = PortfolioOptimisers.normal_box_preamble(ue, pr_b, 1)
            @test q == ue.alpha * 0.5
            @test Tb == size(Xd, 1)
            mset, sset = ucs(ue, Xd)
            # The mean box writes a WIDTH: the lower bound is zero, and the half-width
            # the consumer reads is z_{1 - q/2} times the standard error.
            z = Distributions.cquantile(Distributions.Normal(), ue.alpha * 0.5)
            @test all(iszero, mset.lb)
            @test mset.ub ≈ 2 * z * sqrt.(diag(sigma_mu))
            @test (mset.ub - mset.lb) * 0.5 ≈ z * sqrt.(diag(sigma_mu))
            @test mset.centre == pr_b.mu
            # The covariance bounds bracket the point estimate, and the two `posdef!`
            # calls move a bound that is already positive definite by nothing.
            @test all(sset.lb .<= pr_b.sigma .<= sset.ub)
            @test isposdef(sset.lb)
            @test isposdef(sset.ub)
            lb1 = copy(sset.lb)
            PortfolioOptimisers.posdef!(ue.pdm, lb1)
            @test lb1 == sset.lb
            # The ellipsoidal route passes `ue.alpha` UNDIVIDED, because a radius cuts only
            # the upper tail of a distance that cannot be negative. Both routes therefore
            # cover 1 - q: the box one entry at a time, the ellipsoid jointly.
            sigma_mu_e = sigma_mu
            k = PortfolioOptimisers.k_ucs(ChiSquaredKUncertaintyAlgorithm(), ue.alpha,
                                          nothing, sigma_mu_e, size(sigma_mu_e, 1))
            E = cholesky(Symmetric(sigma_mu_e)).L * randn(StableRNG(9), N, 100_000)
            d2 = vec(sum(E .* (sigma_mu_e \ E); dims = 1))
            @test isapprox(mean(d2 .<= k^2), 1 - ue.alpha; atol = 5e-3)
            sd = sqrt.(diag(sigma_mu_e))
            for i in 1:N
                @test isapprox(mean(abs.(E[i, :]) .<= z * sd[i]), 1 - ue.alpha; atol = 5e-3)
            end
            # The per-entry box is not a joint region: over N entries it covers less.
            @test mean(vec(all(abs.(E) .<= z .* sd; dims = 1))) < 1 - ue.alpha
        end
        @testset "The projections can cross the covariance bounds, and `pdm = nothing` cannot (#2344)" begin
            # The case that the warning of `NormalUncertaintySet` documents. Each bound is
            # projected on its own, and the 40 rows make one pair of entries cross.
            Xc = let rng = StableRNG(686)
                T, N = 300, 5
                F = randn(rng, T, 2)
                0.0008 .+ F * (0.01 .* randn(rng, 2, N)) .+ 0.01 .* randn(rng, T, N) .+
                (0.0004 .* (1:N))'
            end
            pr40 = prior(EmpiricalPrior(), Xc[1:40, :])
            ue(pdm) = NormalUncertaintySet(; pe = nothing, rng = StableRNG(1), seed = 1,
                                           pdm = pdm)
            proj = sigma_ucs(ue(PositiveDefinite()), pr40)
            crossed = proj.lb .> proj.ub
            @test any(crossed)
            @test !all(proj.lb .<= pr40.sigma .<= proj.ub)
            # The quantile bounds stay in order and hold the point estimate, although the
            # lower one is indefinite.
            raw = sigma_ucs(ue(nothing), pr40)
            @test all(raw.lb .<= pr40.sigma .<= raw.ub)
            @test !isposdef(raw.lb)
            # A swap of the entries that cross leaves the interval at or above the upper
            # quantile, so it excludes the point estimate.
            @test all(min.(proj.lb, proj.ub)[crossed] .>= raw.ub[crossed])
            @test all(min.(proj.lb, proj.ub)[crossed] .> pr40.sigma[crossed])
            slvc = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                          settings = Dict("verbose" => false))
            solve_over(ucs) = optimise(MeanRisk(; r = UncertaintySetVariance(; ucs = ucs),
                                                opt = JuMPOptimiser(; pe = pr40,
                                                                    slv = slvc)))
            # The empty box leaves the worst case unbounded, the status that the warning names.
            rc = solve_over(ue(PositiveDefinite())).retcode
            @test isa(rc, OptimisationFailure)
            @test rc.res[:clarabel][:termination_status] ==
                  PortfolioOptimisers.JuMP.MOI.DUAL_INFEASIBLE
            @test isa(solve_over(ue(nothing)).retcode, OptimisationSuccess)
        end
        @testset "The scaling parameter reads two sources in order, one moment at a time" begin
            rng = StableRNG(2468)
            N, T = 3, 400
            Xd = randn(rng, T, N) * 0.01
            base = NormalUncertaintySet(; shape = BoxUncertaintySetAlgorithm(),
                                        alpha = 0.05, n_sim = 2_000, seed = 3)
            pr_s = prior(base.pe, Xd)
            @test pr_s.eoc == (nothing, nothing)
            @test PortfolioOptimisers.choose_scaling_parameter(base, pr_s, 1) == size(Xd, 1)
            @test PortfolioOptimisers.choose_scaling_parameter(base, pr_s, 2) == size(Xd, 1)
            # The estimator's own `ens` wins over the row count, and a prior that reports
            # fewer effective observations widens the set: the width scales as T^(-1/2).
            quarter = NormalUncertaintySet(; shape = BoxUncertaintySetAlgorithm(),
                                           alpha = 0.05, n_sim = 2_000, seed = 3,
                                           ens = T / 4)
            @test PortfolioOptimisers.choose_scaling_parameter(quarter, pr_s, 1) == T / 4
            m1, _ = ucs(base, Xd)
            m2, _ = ucs(quarter, Xd)
            @test m2.ub ≈ 2 * m1.ub
            # The count of each moment that the prior states in `eoc` wins over the row
            # count when the estimator states none (#1893). The `ens` of the prior is a
            # diagnostic of its weights, and no set reads it.
            pr_eoc = PortfolioOptimisers.LowOrderPrior(; X = pr_s.X, mu = pr_s.mu,
                                                       sigma = pr_s.sigma, ens = T / 2,
                                                       eoc = (T / 9, T / 16))
            @test PortfolioOptimisers.choose_scaling_parameter(base, pr_eoc, 1) == T / 9
            @test PortfolioOptimisers.choose_scaling_parameter(base, pr_eoc, 2) == T / 16
            @test PortfolioOptimisers.choose_scaling_parameter(quarter, pr_eoc, 2) == T / 4
            # A joint box reads each count for its own half, so it equals the two
            # single boxes over the same prior. A set with no prior of its own reads the
            # prior result that it is given.
            onpr = NormalUncertaintySet(; pe = nothing,
                                        shape = BoxUncertaintySetAlgorithm(), alpha = 0.05,
                                        n_sim = 2_000, seed = 3)
            mj, sj = ucs(onpr, pr_eoc)
            mb = mu_ucs(onpr, pr_eoc)
            sb = sigma_ucs(onpr, pr_eoc)
            @test mj.ub == mb.ub
            @test sj.lb == sb.lb
            @test sj.ub == sb.ub
            # Each half reads its own count, so the mean box is the box at T / 9, and the
            # covariance box differs from the box at T / 9.
            pr_9 = PortfolioOptimisers.LowOrderPrior(; X = pr_s.X, mu = pr_s.mu,
                                                     sigma = pr_s.sigma,
                                                     eoc = (T / 9, T / 9))
            m9, s9 = ucs(onpr, pr_9)
            @test m9.ub == mj.ub
            @test s9.ub != sj.ub
        end
        @testset "Both verbs read the asset count from the prior" begin
            # `ucs` and `sigma_ucs` both take N from `size(pr.X, 2)`, so a factor prior
            # that changes the asset count moves the two together.
            rng = StableRNG(31337)
            Xd = randn(rng, 260, 5) * 0.01
            Fd = randn(rng, 260, 2) * 0.01
            alg = EllipsoidalUncertaintySetAlgorithm(;
                                                     radius = NormalKUncertaintyAlgorithm(),
                                                     diagonal = false)
            ue = NormalUncertaintySet(; pe = FactorPrior(), shape = alg, n_sim = 200,
                                      seed = 4242)
            m_pair, s_pair = ucs(ue, Xd, Fd)
            m_alone = mu_ucs(ue, Xd, Fd)
            s_alone = sigma_ucs(ue, Xd, Fd)
            @test size(s_pair.sigma, 1) == size(Xd, 2)^2
            @test Matrix(s_alone.sigma) == Matrix(s_pair.sigma)
            @test Matrix(m_alone.sigma) == Matrix(m_pair.sigma)
        end
        @testset "One generator serves two draws, so the pair splits the stream (#590)" begin
            # `ucs` on the empirical route resolves ONE generator and draws the mean
            # sample off it first, so its Wishart draws come from a stream that has
            # already advanced. `sigma_ucs` draws the Wishart first. The mean radius
            # therefore agrees between the two and the covariance radius does not.
            rng = StableRNG(31337)
            Xd = randn(rng, 260, 5) * 0.01
            Fd = randn(rng, 260, 2) * 0.01
            alg = EllipsoidalUncertaintySetAlgorithm(;
                                                     radius = NormalKUncertaintyAlgorithm(),
                                                     diagonal = false)
            ue = NormalUncertaintySet(; pe = FactorPrior(), shape = alg, n_sim = 200,
                                      seed = 4242)
            m_pair, s_pair = ucs(ue, Xd, Fd)
            @test m_pair.k == mu_ucs(ue, Xd, Fd).k
            @test s_pair.k != sigma_ucs(ue, Xd, Fd).k
            # The box route resolves its own generator inside `sigma_normal_box_set`,
            # so there the two entry points agree entry for entry.
            ub = NormalUncertaintySet(; pe = FactorPrior(),
                                      shape = BoxUncertaintySetAlgorithm(), n_sim = 200,
                                      seed = 4242)
            _, b_pair = ucs(ub, Xd, Fd)
            b_alone = sigma_ucs(ub, Xd, Fd)
            @test b_alone.lb == b_pair.lb
            @test b_alone.ub == b_pair.ub
        end
    end
    @testset "The three block bootstraps (#578)" begin
        # Every claim the docstrings of `04_BootstrapUncertaintySets.jl` make about the
        # three schemes is measured here, not read off the bodies.
        Xb = rd.X[:, 1:5]
        Tb = size(Xb, 1)
        @testset "Only the moving scheme needs a block_size guard" begin
            # A block that wraps is taken through `mod1`, which cannot leave `1:T`. A block
            # that does not wrap is drawn from `1:(T - block_size + 1)`, which is empty as
            # soon as `block_size` passes `T`, so only that scheme raises.
            T = 10
            for alg in (StationaryBootstrap(), CircularBootstrap(), MovingBootstrap())
                idx = PortfolioOptimisers.bootstrap_indices(alg, StableRNG(11), T, 3)
                @test length(idx) == T
                @test all(i -> 1 <= i <= T, idx)
            end
            @test_throws DomainError PortfolioOptimisers.bootstrap_indices(MovingBootstrap(),
                                                                           StableRNG(11), T,
                                                                           T + 1)
            # The two that wrap take the same input without a raise, and stay in range.
            for alg in (StationaryBootstrap(), CircularBootstrap())
                idx = PortfolioOptimisers.bootstrap_indices(alg, StableRNG(11), T, T + 1)
                @test all(i -> 1 <= i <= T, idx)
            end
            # Without the guard the moving scheme would fail on an empty range, and the
            # message would name neither `block_size` nor `T`.
            @test_throws ArgumentError rand(StableRNG(11), 1:(T - (T + 1) + 1))
        end
        @testset "A circular block_size at or above T collapses the set" begin
            # The first block already fills the vector, so every resample is a cyclic shift
            # of the series. A cyclic shift is a permutation, and neither the mean nor the
            # covariance changes under a permutation of the rows.
            T = 10
            for bs in (T, T + 1, 2 * T)
                idx = PortfolioOptimisers.bootstrap_indices(CircularBootstrap(),
                                                            StableRNG(11), T, bs)
                @test sort(idx) == collect(1:T)
            end
            ue = ARCHUncertaintySet(; bootstrap = CircularBootstrap(), block_size = Tb + 1,
                                    n_sim = 20, seed = 987654321)
            mus, sigmas = PortfolioOptimisers.bootstrap_generator(ue, Xb)
            @test maximum(abs, mus .- mus[:, 1]) < 1e-15
            @test maximum(abs, sigmas .- sigmas[:, :, 1]) < 1e-15
            mset, sset = ucs(ue, Xb)
            @test maximum(mset.ub .- mset.lb) < 1e-15
            @test maximum(sset.ub .- sset.lb) < 1e-15
            # Nothing raises on the ellipsoidal route either: the shape matrix goes to
            # zero and the radius stays finite, so the set is empty rather than an error.
            uee = ARCHUncertaintySet(; bootstrap = CircularBootstrap(), block_size = Tb + 1,
                                     n_sim = 20, seed = 987654321,
                                     shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                                diagonal = false))
            emu, _ = ucs(uee, Xb)
            @test maximum(abs, emu.sigma) < 1e-30
            @test isfinite(emu.k)
            # The stationary scheme does not collapse there: a restart still fires with
            # probability `1 / block_size`, so the spread only narrows.
            big = ARCHUncertaintySet(; bootstrap = StationaryBootstrap(),
                                     block_size = Tb + 1, n_sim = 100, seed = 987654321)
            small = ARCHUncertaintySet(; bootstrap = StationaryBootstrap(), block_size = 3,
                                       n_sim = 100, seed = 987654321)
            sd_big = maximum(std(PortfolioOptimisers.mu_bootstrap_generator(big, Xb);
                                 dims = 2))
            sd_small = maximum(std(PortfolioOptimisers.mu_bootstrap_generator(small, Xb);
                                   dims = 2))
            @test 0 < sd_big < sd_small
        end
        @testset "The stationary block length is geometric with mean block_size" begin
            # The helper's accumulator must not share a name with the one below it. A
            # nested function inside a `@testset` rebinds the enclosing local of the same
            # name rather than making its own, which silently resets the tally.
            function block_lengths(idx, T)
                out = Int[]
                run = 1
                for t in 2:length(idx)
                    if idx[t] == mod1(idx[t - 1] + 1, T)
                        run += 1
                    else
                        push!(out, run)
                        run = 1
                    end
                end
                push!(out, run)
                return out
            end
            T, bs = 500, 10
            rng = StableRNG(20260828)
            lens = Int[]
            for _ in 1:500
                append!(lens,
                        block_lengths(PortfolioOptimisers.bootstrap_indices(StationaryBootstrap(),
                                                                            rng, T, bs), T))
            end
            # The truncation of the last block of each vector biases the mean slightly low.
            @test length(lens) > 20_000
            @test isapprox(mean(lens), bs; rtol = 0.05)
            for k in 1:5
                @test isapprox(count(==(k), lens) / length(lens), (1 - 1 / bs)^(k - 1) / bs;
                               rtol = 0.1)
            end
        end
        @testset "Only the moving scheme draws the ends less often" begin
            # Observation `j` of the first `block_size` lies inside only `j` of the start
            # positions, so it is drawn about `j / block_size` as often as a middle one.
            function coverage(alg, T, bs, n)
                c = zeros(Int, T)
                rng = StableRNG(20260828)
                for _ in 1:n
                    for i in PortfolioOptimisers.bootstrap_indices(alg, rng, T, bs)
                        c[i] += 1
                    end
                end
                return c ./ (n * one(eltype(c)))
            end
            T, bs, n = 100, 5, 5000
            cm = coverage(MovingBootstrap(), T, bs, n)
            mid = mean(cm[10:90])
            for j in 1:bs
                @test isapprox(cm[j] / mid, j / bs; atol = 0.05)
                @test isapprox(cm[end - j + 1] / mid, j / bs; atol = 0.05)
            end
            # The two schemes that wrap are flat to Monte-Carlo noise.
            for alg in (CircularBootstrap(), StationaryBootstrap())
                c = coverage(alg, T, bs, n)
                @test isapprox(minimum(c) / mean(c), 1; atol = 0.05)
                @test isapprox(maximum(c) / mean(c), 1; atol = 0.05)
            end
        end
        @testset "The three verbs agree with a seed and not without one" begin
            # `resolve_rng` hands back a private reseeded copy, so each of the three calls
            # restarts one index stream at the same place. With no seed the three walk
            # different parts of the shared generator.
            ue = ARCHUncertaintySet(; bootstrap = StationaryBootstrap(), n_sim = 100,
                                    rng = StableRNG(123456789), seed = 987654321)
            m1, s1 = ucs(ue, Xb)
            @test m1.lb == mu_ucs(ue, Xb).lb
            @test m1.ub == mu_ucs(ue, Xb).ub
            @test s1.lb == sigma_ucs(ue, Xb).lb
            @test s1.ub == sigma_ucs(ue, Xb).ub
            un = ARCHUncertaintySet(; bootstrap = StationaryBootstrap(), n_sim = 100,
                                    rng = StableRNG(123456789))
            n1, t1 = ucs(un, Xb)
            @test n1.lb != mu_ucs(un, Xb).lb
            @test t1.lb != sigma_ucs(un, Xb).lb
        end
        @testset "The centre comes from pe and the width from me, so they can disagree" begin
            # `centre` is the prior's point estimate and the bounds are quantiles of the
            # refits, so a box need not contain its own centre.
            ue = ARCHUncertaintySet(; pe = EmpiricalPrior(), me = MedianExpectedReturns(),
                                    n_sim = 250, seed = 987654321, block_size = 3)
            mset = mu_ucs(ue, Xb)
            @test any(.!(mset.lb .<= mset.centre .<= mset.ub))
            # The prior's own mean estimator agrees with the refits, and then it does not.
            agree = ARCHUncertaintySet(; pe = EmpiricalPrior(),
                                       me = SimpleExpectedReturns(), n_sim = 250,
                                       seed = 987654321, block_size = 3)
            aset = mu_ucs(agree, Xb)
            @test all(aset.lb .<= aset.centre .<= aset.ub)
        end
        @testset "ce fits the resamples and the deviations, so it enters twice" begin
            # Dropping the bias correction divides by `n` instead of `n - 1`, so the move
            # is exact and names which fit each factor came from.
            n_sim = 50
            corrected = PortfolioOptimisersCovariance()
            uncorrected = PortfolioOptimisersCovariance(;
                                                        ce = Covariance(;
                                                                        ce = GeneralCovariance(;
                                                                                               ce = StatsBase.SimpleCovariance(;
                                                                                                                               corrected = false))))
            alg = EllipsoidalUncertaintySetAlgorithm(; diagonal = false)
            uA = ARCHUncertaintySet(; ce = corrected, n_sim = n_sim, seed = 987654321,
                                    shape = alg)
            uB = ARCHUncertaintySet(; ce = uncorrected, n_sim = n_sim, seed = 987654321,
                                    shape = alg)
            # Inside every resample: the resampled covariances move by `(T - 1) / T`.
            sigA = PortfolioOptimisers.sigma_bootstrap_generator(uA, Xb)
            sigB = PortfolioOptimisers.sigma_bootstrap_generator(uB, Xb)
            @test isapprox(sigB, sigA .* ((Tb - 1) / Tb))
            # Over the deviations: the mean-axis shape moves by `(n_sim - 1) / n_sim`, and
            # `mu_bootstrap_generator` fits no covariance, so that is the only `ce` there.
            mA = mu_ucs(uA, Xb)
            mB = mu_ucs(uB, Xb)
            @test isapprox(Matrix(mB.sigma), Matrix(mA.sigma) .* ((n_sim - 1) / n_sim))
            # The covariance axis compounds the two, so it moves by more than either.
            sA = sigma_ucs(uA, Xb)
            sB = sigma_ucs(uB, Xb)
            rel(x, y) = maximum(abs, x .- y) / maximum(abs, x)
            @test rel(Matrix(sA.sigma), Matrix(sB.sigma)) >
                  rel(Matrix(mA.sigma), Matrix(mB.sigma))
        end
    end
    @testset "The compact covariance uncertainty set (#653)" begin
        # A worst-case variance held as a radius, a diagonal metric square root and a basis
        # of the directions the penalty spares. The oracle is the closed form
        # `w' * sigma * w + kappa * w' * C * (I - Q * Q') * C * w`, which the compact term
        # reproduces without ever building the dense matrix.
        rngc = StableRNG(987654321)
        Nc, Kc = 9, 3
        Bc = randn(rngc, Nc, Kc)
        Qc = Matrix(qr(Bc).Q)[:, 1:Kc]
        Cc = 0.5 .+ rand(rngc, Nc)
        Xc = randn(rngc, 400, Nc) * 0.01
        rdc = ReturnsResult(; X = Xc, nx = string.("A", 1:Nc))
        sigmac = cov(Xc)
        wc = randn(rngc, Nc)
        ucsc = CompactCovarianceUncertaintySet(; kappa = 2.0, C = Cc, Q = Qc)
        slvc = Solver(; name = :clarabel_cucs, solver = Clarabel.Optimizer,
                      check_sol = (; allow_local = true, allow_almost = true),
                      settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                      "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12))
        optc = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slvc)
        @testset "Result construction and validation" begin
            @test ucsc.kappa == 2.0
            @test ucsc.C == Cc
            @test isnothing(ucsc.centre)
            # A set with no `R` has no row in it (ADR 0189). The positional constructor
            # takes every field.
            Vc = Matrix(1.0 * LinearAlgebra.I(length(Cc)))
            ucs4 = CompactCovarianceUncertaintySet(; kappa = 2.0, C = Cc, Q = Qc,
                                                   centre = Vc)
            @test ucs4.centre == Vc
            @test size(ucs4.R) == (0, size(Qc, 2))
            @test_throws MethodError CompactCovarianceUncertaintySet(2.0, Cc, Qc, Vc)
            @test_throws DomainError CompactCovarianceUncertaintySet(; kappa = -1.0, C = Cc,
                                                                     Q = Qc)
            @test_throws DomainError CompactCovarianceUncertaintySet(; kappa = Inf, C = Cc,
                                                                     Q = Qc)
            @test_throws Exception CompactCovarianceUncertaintySet(; kappa = 1.0,
                                                                   C = Float64[],
                                                                   Q = zeros(0, 0))
            @test_throws DomainError CompactCovarianceUncertaintySet(; kappa = 1.0,
                                                                     C = [1.0, -1.0],
                                                                     Q = zeros(2, 0))
            @test_throws Exception CompactCovarianceUncertaintySet(; kappa = 1.0,
                                                                   C = [1.0, NaN],
                                                                   Q = zeros(2, 0))
            @test_throws Exception CompactCovarianceUncertaintySet(; kappa = 1.0,
                                                                   C = [1.0, 1.0],
                                                                   Q = fill(Inf, 2, 1))
            @test_throws DimensionMismatch CompactCovarianceUncertaintySet(; kappa = 1.0,
                                                                           C = [1.0, 1.0],
                                                                           Q = zeros(3, 1))
            @test_throws DimensionMismatch CompactCovarianceUncertaintySet(; kappa = 1.0,
                                                                           C = [1.0, 1.0],
                                                                           Q = zeros(2, 1),
                                                                           centre = ones(3,
                                                                                         3))
            @test_throws DimensionMismatch CompactCovarianceUncertaintySet(; kappa = 1.0,
                                                                           C = [1.0, 1.0],
                                                                           Q = zeros(2, 1),
                                                                           centre = ones(2,
                                                                                         3))
            # A fitted set has no row in `R`, and `R` must be finite with one column per
            # column of `Q`.
            @test size(ucsc.R) == (0, Kc)
            @test_throws Exception CompactCovarianceUncertaintySet(; kappa = 1.0,
                                                                   C = [1.0, 1.0],
                                                                   Q = zeros(2, 1),
                                                                   R = fill(NaN, 1, 1))
            @test_throws DimensionMismatch CompactCovarianceUncertaintySet(; kappa = 1.0,
                                                                           C = [1.0, 1.0],
                                                                           Q = zeros(2, 1),
                                                                           R = zeros(1, 2))
            # A rank of zero is admitted, and so is a radius of zero.
            @test size(CompactCovarianceUncertaintySet(; kappa = 0.0, C = Cc,
                                                       Q = zeros(Nc, 0)).Q, 2) == 0
        end
        @testset "The term is the closed form, without the dense matrix" begin
            want = dot(wc, sigmac, wc) +
                   ucsc.kappa *
                   dot(wc, Diagonal(Cc) * (I - Qc * transpose(Qc)) * Diagonal(Cc), wc)
            @test isapprox(PortfolioOptimisers.ucs_variance(ucsc, sigmac, wc), want;
                           rtol = 1e-10)
            # Rank zero leaves the whole of `C .* w` in the residual.
            ucs0 = CompactCovarianceUncertaintySet(; kappa = 2.0, C = Cc, Q = zeros(Nc, 0))
            @test isapprox(PortfolioOptimisers.ucs_variance(ucs0, sigmac, wc),
                           dot(wc, sigmac, wc) + 2.0 * sum(abs2, Cc .* wc); rtol = 1e-12)
            # The penalty is linear in the radius.
            ucs3 = CompactCovarianceUncertaintySet(; kappa = 3.0, C = Cc, Q = Qc)
            ucs1 = CompactCovarianceUncertaintySet(; kappa = 1.0, C = Cc, Q = Qc)
            z9 = zeros(Nc, Nc)
            @test isapprox(PortfolioOptimisers.ucs_variance(ucs3, z9, wc),
                           3 * PortfolioOptimisers.ucs_variance(ucs1, z9, wc))
            # A portfolio whose metric image lies in the span pays nothing.
            waligned = Bc[:, 1]
            ucsa = CompactCovarianceUncertaintySet(; kappa = 2.0, C = Cc,
                                                   Q = Matrix(qr(Diagonal(Cc) * Bc).Q)[:,
                                                                                       1:Kc])
            @test isapprox(PortfolioOptimisers.ucs_variance(ucsa, z9, waligned), 0.0;
                           atol = 1e-14)
            # A single asset pays a penalty, so the set is not vacuous.
            @test PortfolioOptimisers.ucs_variance(ucsc, z9, [1.0; zeros(Nc - 1)]) > 1e-8
        end
        @testset "Covariance-only: mu_ucs throws and sigma_ucs passes through" begin
            @test_throws ArgumentError mu_ucs(ucsc)
            @test sigma_ucs(ucsc) === ucsc
        end
        @testset "A view is the projection of the set (ADR 0189)" begin
            iv = [1, 2, 3, 4, 5]
            vc = PortfolioOptimisers.port_opt_view(ucsc, iv)
            @test vc.kappa == ucsc.kappa
            @test vc.C == Cc[iv]
            # The view keeps the sliced rows, which are not orthonormal, and `R` completes
            # them: the stacked columns are orthonormal.
            @test vc.Q == Qc[iv, :]
            @test !isapprox(transpose(Qc[iv, :]) * Qc[iv, :], I(Kc); atol = 1e-8)
            @test isapprox(transpose(vcat(vc.Q, vc.R)) * vcat(vc.Q, vc.R), I(Kc);
                           atol = 1e-14)
            # The penalty of the view is the principal block of the penalty of the full set,
            # so a cluster portfolio pays what it pays as a portfolio of the full universe.
            # Measured maxscaled 4e-16 against `BigFloat` on the design simulation.
            M = Diagonal(Cc) * (I - Qc * transpose(Qc)) * Diagonal(Cc)
            z5 = zeros(length(iv), length(iv))
            rngv = StableRNG(1424)
            for _ in 1:20
                wv = randn(rngv, length(iv))
                wf = zeros(Nc)
                wf[iv] = wv
                @test isapprox(PortfolioOptimisers.ucs_variance(vc, z5, wv),
                               PortfolioOptimisers.ucs_variance(ucsc, zeros(Nc, Nc), wf);
                               rtol = 1e-12)
                @test isapprox(PortfolioOptimisers.ucs_variance(vc, z5, wv),
                               ucsc.kappa * dot(wv, M[iv, iv], wv); rtol = 1e-12)
            end
            # A refit on the rows of the view spares the span of the sliced rows, and the
            # full set does not spare it: the projection still charges that portfolio.
            wsp = (Qc[iv, :] * [1.0, -0.5, 0.3]) ./ Cc[iv]
            Qfit = Matrix(qr(Qc[iv, :]).Q)[:, 1:Kc]
            refit = CompactCovarianceUncertaintySet(; kappa = 2.0, C = Cc[iv], Q = Qfit)
            @test PortfolioOptimisers.ucs_variance(refit, z5, wsp) < 1e-20
            @test PortfolioOptimisers.ucs_variance(vc, z5, wsp) > 1e-3
            @test isapprox(PortfolioOptimisers.ucs_variance(vc, z5, wsp),
                           ucsc.kappa * dot(wsp, M[iv, iv], wsp); rtol = 1e-12)
            # A view of a view is the view of the composed index.
            jv = [1, 3, 4]
            vv = PortfolioOptimisers.port_opt_view(vc, jv)
            vd = PortfolioOptimisers.port_opt_view(ucsc, iv[jv])
            @test isapprox(transpose(vv.R) * vv.R, transpose(vd.R) * vd.R; atol = 1e-14)
            wj = randn(rngv, length(jv))
            @test isapprox(PortfolioOptimisers.ucs_variance(vv, zeros(3, 3), wj),
                           ucsc.kappa * dot(wj, M[iv[jv], iv[jv]], wj); rtol = 1e-12)
            # A single asset keeps every column, and `R` has one row per column.
            v1 = PortfolioOptimisers.port_opt_view(ucsc, [1])
            @test size(v1.Q) == (1, Kc) && size(v1.R) == (Kc, Kc)
            @test isapprox(PortfolioOptimisers.ucs_variance(v1, zeros(1, 1), [1.0]),
                           ucsc.kappa * M[1, 1]; rtol = 1e-12)
            # A view that drops nothing keeps the set's own `R`, and so does a view that drops
            # only zero rows. A rank-zero set drops no row into `R`.
            @test size(PortfolioOptimisers.port_opt_view(ucsc, 1:Nc).R, 1) == 0
            Qz = vcat(Qc, zeros(2, Kc))
            ucsz = CompactCovarianceUncertaintySet(; kappa = 2.0, C = vcat(Cc, zeros(2)),
                                                   Q = Qz)
            @test size(PortfolioOptimisers.port_opt_view(ucsz, 1:Nc).R, 1) == 0
            ucs0 = CompactCovarianceUncertaintySet(; kappa = 2.0, C = Cc, Q = zeros(Nc, 0))
            @test size(PortfolioOptimisers.port_opt_view(ucs0, iv).R) == (0, 0)
            # `centre` is a covariance, so it is sliced on both axes.
            ucsv = CompactCovarianceUncertaintySet(; kappa = 2.0, C = Cc, Q = Qc,
                                                   centre = sigmac)
            @test PortfolioOptimisers.port_opt_view(ucsv, iv).centre == sigmac[iv, iv]
            # Issue 663: `i` holds the indices the view keeps, as a vector, a range or a
            # mask, and the three forms give one set.
            imv = falses(Nc)
            imv[iv] .= true
            for ix in (1:5, imv)
                vx = PortfolioOptimisers.port_opt_view(ucsc, ix)
                @test vx.Q == vc.Q && vx.C == vc.C && vx.R == vc.R
            end
            # `Q' Q ⪯ I` on a view, so `I - Q Q'` is positive semidefinite and the bound of
            # the set is a member of the set. On a view it is not a projector: measured 0.237.
            @test minimum(eigvals(Symmetric(I - vc.Q * transpose(vc.Q)))) > 1e-3
        end
        @testset "The JuMP term reproduces the closed form and lifts no matrix" begin
            resc = optimise(MeanRisk(; r = UncertaintySetVariance(; ucs = ucsc),
                                     obj = MinimumRisk(), opt = optc), rdc)
            @test isa(resc.retcode, PortfolioOptimisers.OptimisationSuccess)
            @test isapprox(sum(resc.w), 1.0)
            # The model's own expression at the optimum is the scalar worst case.
            keyc = PortfolioOptimisers.state_key(Symbol(""), :cucs_variance_risk_, 1)
            @test isapprox(PortfolioOptimisers.JuMP.value(resc.model[keyc]),
                           PortfolioOptimisers.ucs_variance(ucsc, sigmac, resc.w);
                           rtol = 1e-6)
            # A view states `R` in the model: at the optimum on the view's assets, the model's
            # expression is the worst case of the padded portfolio under the full set.
            iv = [1, 2, 3, 4, 5]
            vc = PortfolioOptimisers.port_opt_view(ucsc, iv)
            rdv = ReturnsResult(; X = Xc[:, iv], nx = string.("A", iv))
            resv = optimise(MeanRisk(; r = UncertaintySetVariance(; ucs = vc),
                                     obj = MinimumRisk(), opt = optc), rdv)
            @test isa(resv.retcode, PortfolioOptimisers.OptimisationSuccess)
            wpad = zeros(Nc)
            wpad[iv] = resv.w
            @test isapprox(PortfolioOptimisers.JuMP.value(resv.model[keyc]),
                           PortfolioOptimisers.ucs_variance(ucsc, sigmac, wpad);
                           rtol = 1e-6)
            @test isapprox(PortfolioOptimisers.ucs_variance(vc, sigmac[iv, iv], resv.w),
                           PortfolioOptimisers.ucs_variance(ucsc, sigmac, wpad);
                           rtol = 1e-12)
            # No lifted matrix on this route, and one on the ellipsoidal route.
            @test !haskey(resc.model, :W)
            rese = optimise(MeanRisk(;
                                     r = UncertaintySetVariance(;
                                                                ucs = EllipsoidalUncertaintySet(;
                                                                                                sigma = I(Nc^2) *
                                                                                                        1.0,
                                                                                                k = 0.1,
                                                                                                class = SigmaUncertaintySetClass())),
                                     obj = MinimumRisk(), opt = optc), rdc)
            @test haskey(rese.model, :W)
            # A radius of zero, and a basis that spans everything, both reproduce the
            # nominal minimum-variance solution.
            resn = optimise(MeanRisk(; r = Variance(), obj = MinimumRisk(), opt = optc),
                            rdc)
            resz = optimise(MeanRisk(;
                                     r = UncertaintySetVariance(;
                                                                ucs = CompactCovarianceUncertaintySet(;
                                                                                                      kappa = 0.0,
                                                                                                      C = Cc,
                                                                                                      Q = Qc)),
                                     obj = MinimumRisk(), opt = optc), rdc)
            @test isapprox(resz.w, resn.w; rtol = 1e-5, atol = 1e-6)
            resf = optimise(MeanRisk(;
                                     r = UncertaintySetVariance(;
                                                                ucs = CompactCovarianceUncertaintySet(;
                                                                                                      kappa = 2.0,
                                                                                                      C = Cc,
                                                                                                      Q = Matrix(I(Nc) *
                                                                                                                 1.0))),
                                     obj = MinimumRisk(), opt = optc), rdc)
            @test isapprox(resf.w, resn.w; rtol = 1e-5, atol = 1e-6)
            # A rank-zero set solves, and its penalty is the metric-weighted squared norm.
            res0 = optimise(MeanRisk(;
                                     r = UncertaintySetVariance(;
                                                                ucs = CompactCovarianceUncertaintySet(;
                                                                                                      kappa = 1.0,
                                                                                                      C = Cc,
                                                                                                      Q = zeros(Nc,
                                                                                                                0))),
                                     obj = MinimumRisk(), opt = optc), rdc)
            @test isapprox(sum(res0.w), 1.0)
            @test !haskey(res0.model, PortfolioOptimisers.state_key(Symbol(""), :z_cucs, 1))
        end
        @testset "The carried covariance wins over the fallback (ADR 0050)" begin
            sigma2 = sigmac * 4
            ucsw = CompactCovarianceUncertaintySet(; kappa = 2.0, C = Cc, Q = Qc,
                                                   centre = sigma2)
            @test isapprox(PortfolioOptimisers.ucs_variance(ucsw, sigmac, wc),
                           PortfolioOptimisers.ucs_variance(ucsc, sigma2, wc))
        end
    end
    @testset "The norm-ball uncertainty set (#729)" begin
        # A set held as a radius, a geometry map and a norm order. The oracle is Hölder's
        # inequality: the worst case is the radius times the dual norm of `L' e`, so no
        # consumer factorises anything, and the map may be flat or have no column.
        rngn = StableRNG(20260904)
        Nn, rn = 6, 3
        Ln = randn(rngn, Nn, rn) * 1e-3
        Xn = randn(rngn, 300, Nn) * 0.01 .+ 5e-4
        rdn = ReturnsResult(; X = Xn, nx = string.("A", 1:Nn))
        mun = vec(mean(Xn; dims = 1))
        sigman = cov(Xn)
        wn = randn(rngn, Nn)
        slvn = Solver(; name = :clarabel_nbucs, solver = Clarabel.Optimizer,
                      check_sol = (; allow_local = true, allow_almost = true),
                      settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                      "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12))
        optn = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slvn)
        mu_tag = MuUncertaintySetClass()
        sg_tag = SigmaUncertaintySetClass()
        ret_key = PortfolioOptimisers.state_key(Symbol(""), :ret_, 1)
        skey(name) = PortfolioOptimisers.state_key(Symbol(""), name, 1)
        # The mean builder tags its index, so its names differ from the covariance builder's.
        wkey(name) = PortfolioOptimisers.state_key(Symbol(""), name, :w_1)
        dualq = PortfolioOptimisers.dual_norm_order
        # A maximum-utility objective pulls on the return term, so the epigraph is tight at
        # the optimum and the model's own expression is the worst case.
        function solve_ret(ucs)
            return optimise(MeanRisk(; r = Variance(), obj = MaximumUtility(; l = 2),
                                     opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                         slv = slvn,
                                                         ret = ArithmeticReturn(;
                                                                                ucs = ucs))),
                            rdn)
        end
        function solve_var(ucs)
            return optimise(MeanRisk(; r = UncertaintySetVariance(; ucs = ucs),
                                     obj = MinimumRisk(), opt = optn), rdn)
        end
        @testset "Result construction and validation" begin
            ucs = NormBallUncertaintySet(; kappa = 2.0, L = Ln, class = mu_tag)
            @test ucs.kappa == 2.0
            @test ucs.L === Ln
            @test ucs.p == 2
            @test ucs.class === mu_tag
            @test isnothing(ucs.centre)
            @test isa(NormBallUncertaintySet(2.0, Ln, 3, mu_tag, nothing),
                      NormBallUncertaintySet)
            # The three admitted edges: a radius of zero, a map with no column, and the
            # two norm orders whose dual is polyhedral.
            @test NormBallUncertaintySet(; kappa = 0.0, L = Ln, class = mu_tag).kappa == 0
            @test size(NormBallUncertaintySet(; kappa = 1.0, L = zeros(Nn, 0),
                                              class = mu_tag).L, 2) == 0
            @test isinf(NormBallUncertaintySet(; kappa = 1.0, L = Ln, p = Inf,
                                               class = mu_tag).p)
            @test NormBallUncertaintySet(; kappa = 1.0, L = Ln, p = 1, class = mu_tag).p ==
                  1
            @test_throws DomainError NormBallUncertaintySet(; kappa = -1.0, L = Ln,
                                                            class = mu_tag)
            @test_throws DomainError NormBallUncertaintySet(; kappa = Inf, L = Ln,
                                                            class = mu_tag)
            @test_throws DomainError NormBallUncertaintySet(; kappa = 1.0, L = Ln, p = 0.5,
                                                            class = mu_tag)
            @test_throws DomainError NormBallUncertaintySet(; kappa = 1.0, L = Ln, p = NaN,
                                                            class = mu_tag)
            @test_throws Exception NormBallUncertaintySet(; kappa = 1.0,
                                                          L = [1.0 NaN; 0.0 1.0],
                                                          class = mu_tag)
            @test_throws Exception NormBallUncertaintySet(; kappa = 1.0, L = zeros(0, 2),
                                                          class = mu_tag)
            @test_throws DimensionMismatch NormBallUncertaintySet(; kappa = 1.0, L = Ln,
                                                                  class = mu_tag,
                                                                  centre = ones(Nn + 1))
            # The covariance tag needs a perfect square of rows and a square centre.
            @test_throws DimensionMismatch NormBallUncertaintySet(; kappa = 1.0,
                                                                  L = zeros(Nn^2 + 1, 1),
                                                                  class = sg_tag)
            @test_throws DimensionMismatch NormBallUncertaintySet(; kappa = 1.0,
                                                                  L = zeros(Nn^2, 1),
                                                                  class = sg_tag,
                                                                  centre = ones(Nn^2))
            # The messages name the keyword (#2882).
            @test_throws "centre must be a square matrix" NormBallUncertaintySet(;
                                                                                 kappa = 1.0,
                                                                                 L = zeros(Nn^2,
                                                                                           1),
                                                                                 class = sg_tag,
                                                                                 centre = ones(Nn^2))
            @test_throws "centre" NormBallUncertaintySet(; kappa = 1.0, L = zeros(Nn^2, 1),
                                                         class = sg_tag,
                                                         centre = ones(1, Nn^2))
            @test NormBallUncertaintySet(; kappa = 1.0, L = zeros(Nn^2, 1), class = sg_tag,
                                         centre = sigman).centre === sigman
            @test NormBallUncertaintySet(; kappa = 1.0, L = Ln, class = mu_tag,
                                         centre = mun).centre === mun
            # The axis tags lost the word ellipsoidal, because a norm ball of order one is
            # no ellipsoid and the tag names the axis alone.
            @test !isdefined(PortfolioOptimisers, :MuEllipsoidalUncertaintySet)
            @test !isdefined(PortfolioOptimisers, :SigmaEllipsoidalUncertaintySet)
            @test !isdefined(PortfolioOptimisers,
                             :AbstractEllipsoidalUncertaintySetResultClass)
            @test MuUncertaintySetClass <: PortfolioOptimisers.AbstractUncertaintySetClass
            @test SigmaUncertaintySetClass <:
                  PortfolioOptimisers.AbstractUncertaintySetClass
            # The dual order.
            @test isinf(dualq(1))
            @test dualq(2) == 2
            @test dualq(Inf) == 1
            @test dualq(3) == 1.5
            @test dualq(1.5) == 3
        end
        @testset "The mean penalty is the radius times the dual norm at the optimum" begin
            for p in (1, 2, 3, Inf)
                ucs = NormBallUncertaintySet(; kappa = 1.0, L = Ln, p = p, class = mu_tag)
                res = solve_ret(ucs)
                @test isa(res.retcode, PortfolioOptimisers.OptimisationSuccess)
                @test isapprox(sum(res.w), 1.0)
                want = dot(mun, res.w) - ucs.kappa * norm(transpose(Ln) * res.w, dualq(p))
                @test isapprox(PortfolioOptimisers.JuMP.value(res.model[ret_key]), want;
                               rtol = 1e-6)
                @test haskey(res.model, wkey(:t_nbucs_))
                @test haskey(res.model, wkey(:nbucs_cone_))
                # Only the power-cone route carries the per-entry auxiliaries.
                @test haskey(res.model, wkey(:r_nbucs_)) == (p == 3)
                @test haskey(res.model, wkey(:nbucs_cone_sum_)) == (p == 3)
            end
            # The penalty is linear in the radius and vanishes at zero, where the weights
            # are the nominal ones.
            resn = solve_ret(nothing)
            res0 = solve_ret(NormBallUncertaintySet(; kappa = 0.0, L = Ln, class = mu_tag))
            @test isapprox(res0.w, resn.w; rtol = 1e-5, atol = 1e-6)
        end
        @testset "The ellipsoid and its converted norm ball reach the same weights" begin
            Sm = sigman / size(Xn, 1)
            ell = EllipsoidalUncertaintySet(; sigma = Sm, k = 2.0, class = mu_tag)
            nbe = NormBallUncertaintySet(ell)
            @test nbe.kappa == ell.k
            @test nbe.p == 2
            @test nbe.class === ell.class
            @test isnothing(nbe.centre)
            @test isapprox(nbe.L * transpose(nbe.L), Sm)
            @test NormBallUncertaintySet(EllipsoidalUncertaintySet(; sigma = Sm, k = 2.0,
                                                                   class = mu_tag,
                                                                   centre = mun)).centre ===
                  mun
            rese = solve_ret(ell)
            resb = solve_ret(nbe)
            @test isapprox(resb.w, rese.w; rtol = 1e-5, atol = 1e-6)
            @test isapprox(PortfolioOptimisers.JuMP.value(resb.model[ret_key]),
                           PortfolioOptimisers.JuMP.value(rese.model[ret_key]); rtol = 1e-6)
            # A diagonal shape converts to a diagonal map and factorises nothing dense.
            elld = EllipsoidalUncertaintySet(; sigma = Diagonal(diag(Sm)), k = 2.0,
                                             class = mu_tag)
            nbd = NormBallUncertaintySet(elld)
            @test isa(nbd.L, Diagonal)
            @test isapprox(solve_ret(nbd).w, solve_ret(elld).w; rtol = 1e-5, atol = 1e-6)
            # The covariance axis, through the lifted form with `L'` for the Cholesky
            # factor.
            ells = sigma_ucs(NormalUncertaintySet(; pe = EmpiricalPrior(),
                                                  rng = StableRNG(7),
                                                  shape = EllipsoidalUncertaintySetAlgorithm()),
                             rdn)
            @test isa(ells.class, SigmaUncertaintySetClass)
            nbs = NormBallUncertaintySet(ells)
            @test size(nbs.L) == (Nn^2, Nn^2)
            @test isa(nbs.class, SigmaUncertaintySetClass)
            @test nbs.centre === ells.centre
            ress = solve_var(ells)
            resv = solve_var(nbs)
            @test isa(resv.retcode, PortfolioOptimisers.OptimisationSuccess)
            @test isapprox(resv.w, ress.w; rtol = 1e-5, atol = 1e-6)
            # The route registers `W` as the ellipsoid's does.
            @test haskey(resv.model, :W)
            @test haskey(resv.model, :E)
            keyv = skey(:nbucs_variance_risk_)
            keye = skey(:eucs_variance_risk_)
            @test isapprox(PortfolioOptimisers.JuMP.value(resv.model[keyv]),
                           PortfolioOptimisers.JuMP.value(ress.model[keye]); rtol = 1e-6)
            # The scalar twin is the `E = 0` evaluation, an upper bound on the model's
            # optimum, and it agrees with the ellipsoid's twin.
            twin = PortfolioOptimisers.ucs_variance(nbs, sigman, resv.w)
            @test twin >= PortfolioOptimisers.JuMP.value(resv.model[keyv]) - 1e-10
            @test isapprox(twin, PortfolioOptimisers.ucs_variance(ells, sigman, resv.w);
                           rtol = 1e-10)
        end
        @testset "A diagonal norm ball of order infinity is the box, and of order one the l1 set" begin
            d = (0.5 .+ rand(rngn, Nn)) * 1e-3
            box = BoxUncertaintySet(; lb = mun - d, ub = mun + d)
            nbb = NormBallUncertaintySet(; kappa = 1.0, L = Diagonal(d), p = Inf,
                                         class = mu_tag)
            resbox = solve_ret(box)
            resnbb = solve_ret(nbb)
            @test isapprox(resnbb.w, resbox.w; rtol = 1e-5, atol = 1e-6)
            @test isapprox(PortfolioOptimisers.JuMP.value(resnbb.model[ret_key]),
                           PortfolioOptimisers.JuMP.value(resbox.model[ret_key]);
                           rtol = 1e-6)
            sdv = (0.5 .+ rand(rngn, Nn)) * 1e-3
            l1 = L1UncertaintySet(; eps = 0.5, sd = sdv)
            nb1 = NormBallUncertaintySet(; kappa = 0.5, L = Diagonal(sdv), p = 1,
                                         class = mu_tag)
            resl1 = solve_ret(l1)
            resnb1 = solve_ret(nb1)
            @test isapprox(resnb1.w, resl1.w; rtol = 1e-5, atol = 1e-6)
            @test isapprox(PortfolioOptimisers.JuMP.value(resnb1.model[ret_key]),
                           PortfolioOptimisers.JuMP.value(resl1.model[ret_key]);
                           rtol = 1e-6)
        end
        @testset "A view is the projection of the set, not a refit" begin
            iv = [2, 4, 5]
            wfull = zeros(Nn)
            wfull[iv] = wn[iv]
            ucs = NormBallUncertaintySet(; kappa = 2.0, L = Ln, p = 3, class = mu_tag,
                                         centre = mun)
            v = PortfolioOptimisers.port_opt_view(ucs, iv)
            @test v.kappa == ucs.kappa
            @test v.p == ucs.p
            @test v.class === ucs.class
            @test v.L == Ln[iv, :]
            @test v.centre == mun[iv]
            # The penalty of the projected set on the cluster's weights equals the penalty
            # of the whole set on the same weights padded with zeros.
            @test isapprox(norm(transpose(v.L) * wn[iv], dualq(3)),
                           norm(transpose(Ln) * wfull, dualq(3)))
            # The covariance axis maps the row index through the fourth-moment index and
            # slices the centre on both axes.
            Ls = randn(rngn, Nn^2, 2)
            us = NormBallUncertaintySet(; kappa = 2.0, L = Ls, p = 1.5, class = sg_tag,
                                        centre = sigman)
            vs = PortfolioOptimisers.port_opt_view(us, iv)
            @test vs.centre == sigman[iv, iv]
            @test size(vs.L, 1) == length(iv)^2
            @test vs.L == Ls[PortfolioOptimisers.fourth_moment_index_generator(Nn, iv), :]
            @test isapprox(PortfolioOptimisers.ucs_variance(vs, sigman[iv, iv], wn[iv]),
                           PortfolioOptimisers.ucs_variance(us, sigman, wfull))
            # A map with no column survives a view with no column.
            u0 = NormBallUncertaintySet(; kappa = 2.0, L = zeros(Nn, 0), class = mu_tag)
            @test size(PortfolioOptimisers.port_opt_view(u0, iv).L) == (length(iv), 0)
            # The passthrough routes and the refusal.
            @test mu_ucs(ucs) === ucs
            @test sigma_ucs(us) === us
            @test_throws ArgumentError ArithmeticReturn(; ucs = us)
        end
        @testset "A rank-zero set solves and raises no cone" begin
            resn = solve_ret(nothing)
            res0 = solve_ret(NormBallUncertaintySet(; kappa = 1.0, L = zeros(Nn, 0),
                                                    class = mu_tag))
            @test isa(res0.retcode, PortfolioOptimisers.OptimisationSuccess)
            @test isapprox(res0.w, resn.w; rtol = 1e-5, atol = 1e-6)
            @test !haskey(res0.model, wkey(:t_nbucs_))
            @test !haskey(res0.model, skey(:x_nbucs_w_))
            resv = optimise(MeanRisk(; r = Variance(), obj = MinimumRisk(), opt = optn),
                            rdn)
            res0s = solve_var(NormBallUncertaintySet(; kappa = 1.0, L = zeros(Nn^2, 0),
                                                     class = sg_tag))
            @test isa(res0s.retcode, PortfolioOptimisers.OptimisationSuccess)
            # The lifted programme reaches the plain variance's optimum through a PSD cone,
            # so the two agree to the semidefinite solve's accuracy and not to the 1e-5 two
            # second-order cone programmes reach.
            @test isapprox(res0s.w, resv.w; rtol = 1e-4, atol = 1e-5)
            @test haskey(res0s.model, :W)
            @test !haskey(res0s.model, skey(:t_nbucs_))
            # The scalar twin pays nothing on a map with no column.
            u0s = NormBallUncertaintySet(; kappa = 1.0, L = zeros(Nn^2, 0), class = sg_tag)
            @test isapprox(PortfolioOptimisers.ucs_variance(u0s, sigman, wn),
                           dot(wn, sigman, wn))
        end
        @testset "A set on each axis builds one model (#1390)" begin
            # Both builders register their epigraph under one prefix, and the mean builder
            # tags its index. With one index, the second registration refused the model.
            Lb = randn(rngn, Nn^2, 4) * 1e-4
            um = NormBallUncertaintySet(; kappa = 1.0, L = Ln, class = mu_tag)
            us = NormBallUncertaintySet(; kappa = 1.0, L = Lb, class = sg_tag)
            res = optimise(MeanRisk(; r = UncertaintySetVariance(; ucs = us),
                                    obj = MaximumUtility(; l = 2),
                                    opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slvn,
                                                        ret = ArithmeticReturn(; ucs = um))),
                           rdn)
            @test isa(res.retcode, PortfolioOptimisers.OptimisationSuccess)
            @test haskey(res.model, wkey(:t_nbucs_))
            @test haskey(res.model, skey(:t_nbucs_))
            want = dot(mun, res.w) - norm(transpose(Ln) * res.w, 2)
            @test isapprox(PortfolioOptimisers.JuMP.value(res.model[ret_key]), want;
                           rtol = 1e-6)
        end
        @testset "The carried centre wins over the fallback (ADR 0050)" begin
            nbv = NormBallUncertaintySet(; kappa = 1.0, L = Ln, class = mu_tag,
                                         centre = 3 * mun)
            resv = solve_ret(nbv)
            want = dot(3 * mun, resv.w) - norm(transpose(Ln) * resv.w, 2)
            @test isapprox(PortfolioOptimisers.JuMP.value(resv.model[ret_key]), want;
                           rtol = 1e-6)
            Ls = randn(rngn, Nn^2, 2)
            us = NormBallUncertaintySet(; kappa = 2.0, L = Ls, class = sg_tag)
            usw = NormBallUncertaintySet(; kappa = 2.0, L = Ls, class = sg_tag,
                                         centre = 4 * sigman)
            @test isapprox(PortfolioOptimisers.ucs_variance(usw, sigman, wn),
                           PortfolioOptimisers.ucs_variance(us, 4 * sigman, wn))
        end
    end

    @testset "The norm-ball estimator members (#730)" begin
        # Both estimators emit a norm ball on both axes. The Normal one factorises the
        # asymptotic covariance it already builds, so its set is the converted ellipsoid.
        # The bootstrap one stores the deviations themselves, so its set carries the
        # sample second moment exactly and its radius reads the sample's own rank.
        rng730 = StableRNG(20260905)
        N730 = 4
        X730 = randn(rng730, 300, N730) * 0.01 .+ 5e-4
        rd730 = ReturnsResult(; X = X730, nx = string.("A", 1:N730))
        slv730 = Solver(; name = :clarabel_730, solver = Clarabel.Optimizer,
                        check_sol = (; allow_local = true, allow_almost = true),
                        settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                        "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12))
        opt730 = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv730)
        function ret730(ucs)
            return optimise(MeanRisk(; r = Variance(), obj = MaximumUtility(; l = 2),
                                     opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                         slv = slv730,
                                                         ret = ArithmeticReturn(;
                                                                                ucs = ucs))),
                            rd730)
        end
        function var730(ucs)
            return optimise(MeanRisk(; r = UncertaintySetVariance(; ucs = ucs),
                                     obj = MinimumRisk(), opt = opt730), rd730)
        end
        @testset "The algorithm member and its validation" begin
            alg = NormBallUncertaintySetAlgorithm()
            @test isa(alg, PortfolioOptimisers.AbstractUncertaintySetAlgorithm)
            @test isa(alg.radius, ChiSquaredKUncertaintyAlgorithm)
            @test alg.diagonal
            @test alg.p == 2
            alg2 = NormBallUncertaintySetAlgorithm(; radius = NormalKUncertaintyAlgorithm(),
                                                   diagonal = false, p = Inf)
            @test isa(alg2.radius, NormalKUncertaintyAlgorithm)
            @test !alg2.diagonal
            @test isinf(alg2.p)
            @test isa(NormBallUncertaintySetAlgorithm(; p = 1), Any)
            @test isa(NormBallUncertaintySetAlgorithm(; radius = 3.0).radius, Number)
            @test_throws DomainError NormBallUncertaintySetAlgorithm(; p = 0.5)
            @test_throws DomainError NormBallUncertaintySetAlgorithm(; p = NaN)
        end
        @testset "The radius reads the map, and matches k_ucs on a square factor" begin
            # `k_norm_ball` solves in the factor, so on a full-rank square map it is the
            # Mahalanobis distance `k_ucs` measures against `L * L'`.
            S730 = cov(X730)
            L730 = cholesky(S730).L
            E730 = randn(StableRNG(5), 500, N730) * 1e-2
            km = NormalKUncertaintyAlgorithm()
            @test isapprox(PortfolioOptimisers.k_norm_ball(km, 0.05, E730, L730, N730),
                           PortfolioOptimisers.k_ucs(km, 0.05, E730, S730, N730))
            # The chi-squared radius reads the degrees of freedom it is handed, and not
            # the row count of the map.
            @test PortfolioOptimisers.k_norm_ball(ChiSquaredKUncertaintyAlgorithm(), 0.05,
                                                  nothing, L730, 2) ==
                  sqrt(cquantile(Chisq(2), 0.05))
            # The two algorithms that read no geometry absorb every trailing argument.
            @test PortfolioOptimisers.k_norm_ball(GeneralKUncertaintyAlgorithm(), 0.05) ==
                  sqrt(0.95 / 0.05)
            @test PortfolioOptimisers.k_norm_ball(2.5, 0.05) == 2.5
            # The two factor builders.
            @test isa(PortfolioOptimisers.norm_ball_factor(true, S730), Diagonal)
            @test isapprox(Matrix(PortfolioOptimisers.norm_ball_factor(true, S730)),
                           Diagonal(sqrt.(diag(S730))))
            Lf = PortfolioOptimisers.norm_ball_factor(false, S730)
            @test isapprox(Lf * transpose(Lf), S730)
            Ld = PortfolioOptimisers.norm_ball_deviation_factor(false, E730)
            @test isapprox(Ld * transpose(Ld), cov(E730))
            @test size(Ld) == (N730, 500)
            @test isa(PortfolioOptimisers.norm_ball_deviation_factor(true, E730), Diagonal)
            @test isapprox(diag(PortfolioOptimisers.norm_ball_deviation_factor(true, E730)),
                           sqrt.(vec(var(E730; dims = 1))))
        end
        @testset "The normal radius applies the pseudo-inverse, and cuts only a singular square map" begin
            # #1526: a square map went to an LU factorisation, which refuses a singular
            # map. Every map that solved before still takes `L \ X'`, bit for bit.
            S730 = cov(X730)
            E730 = randn(StableRNG(5), 500, N730) * 1e-2
            coords = PortfolioOptimisers.norm_ball_coordinates
            for L in
                (cholesky(S730).L, matrix_square_root(RidgeCholeskySquareRoot(), S730),
                 PortfolioOptimisers.norm_ball_deviation_factor(false, E730),
                 PortfolioOptimisers.norm_ball_deviation_factor(true, E730))
                @test coords(L, E730) == L \ transpose(E730)
            end
            # A zero entry of a diagonal map gives a zero coordinate.
            @test coords(Diagonal([0.5, 0.0, 0.25]), [1.0 2.0 3.0; 4.0 5.0 6.0]) ==
                  [2.0 8.0; 0.0 0.0; 12.0 24.0]
            # The eigen square root of a singular shape: the squared distances are the
            # pseudo-inverse Mahalanobis distances under the cut `m eps` on the eigenvalues.
            B = randn(StableRNG(6), N730, 3)
            Ss = B * transpose(B)
            Ls = matrix_square_root(EigenFallbackSquareRoot(), Ss)
            @test !isa(Ls, LowerTriangular)
            @test rank(Ls) == 3
            Es = transpose(Ls * randn(StableRNG(7), N730, 200))
            Zs = coords(Ls, Es)
            @test size(Zs) == (3, 200)
            Pinv = pinv(Ss; rtol = N730 * eps())
            @test isapprox(vec(sum(abs2, Zs; dims = 1)),
                           [dot(x, Pinv, x) for x in eachrow(Es)]; rtol = 1e-10)
            km = NormalKUncertaintyAlgorithm()
            @test isapprox(PortfolioOptimisers.k_norm_ball(km, 0.05, Es, Ls, 3),
                           sqrt(quantile([dot(x, Pinv, x) for x in eachrow(Es)], 0.95));
                           rtol = 1e-10)
            # A deviation map with as many simulations as entries is square, and its rank
            # is one less than its size.
            Eq = randn(StableRNG(8), N730, N730)
            Lq = PortfolioOptimisers.norm_ball_deviation_factor(false, Eq)
            @test size(coords(Lq, Eq), 1) == N730 - 1
            # A zero map keeps no direction, so every distance is zero.
            @test PortfolioOptimisers.k_norm_ball(km, 0.05, Es, zeros(N730, N730), 0) == 0
        end
        @testset "The Normal estimator emits the ellipsoid it would have built, factorised" begin
            for diagonal in (true, false),
                method in
                (ChiSquaredKUncertaintyAlgorithm(), NormalKUncertaintyAlgorithm(),
                 GeneralKUncertaintyAlgorithm())

                un = NormalUncertaintySet(;
                                          shape = NormBallUncertaintySetAlgorithm(;
                                                                                  radius = method,
                                                                                  diagonal = diagonal),
                                          n_sim = 200, seed = 42)
                ue = NormalUncertaintySet(;
                                          shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                                     radius = method,
                                                                                     diagonal = diagonal),
                                          n_sim = 200, seed = 42)
                mb, sb = ucs(un, X730)
                me, se = ucs(ue, X730)
                @test isa(mb, NormBallUncertaintySet)
                @test isa(sb, NormBallUncertaintySet)
                @test isa(mb.class, MuUncertaintySetClass)
                @test isa(sb.class, SigmaUncertaintySetClass)
                # The empirical radius solves in the factor rather than inverting the
                # shape, so the two routes agree to the accuracy of the two solves and
                # not bit for bit.
                @test isapprox(mb.kappa, me.k; rtol = 1e-8)
                @test isapprox(sb.kappa, se.k; rtol = 1e-8)
                @test isapprox(mb.L * transpose(mb.L), Matrix(me.sigma))
                @test isapprox(sb.L * transpose(sb.L), Matrix(se.sigma))
                @test mb.centre == me.centre
                @test sb.centre == se.centre
                # The single-axis verbs return the same sets the pair does, because both
                # walk the same stream from the same seed.
                @test isapprox(mu_ucs(un, X730).kappa, mu_ucs(ue, X730).k; rtol = 1e-8)
                @test isapprox(sigma_ucs(un, X730).kappa, sigma_ucs(ue, X730).k;
                               rtol = 1e-8)
            end
        end
        @testset "The Normal norm ball reaches the ellipsoid's weights on both axes" begin
            un = NormalUncertaintySet(; shape = NormBallUncertaintySetAlgorithm(), seed = 1,
                                      n_sim = 50)
            ue = NormalUncertaintySet(; shape = EllipsoidalUncertaintySetAlgorithm(),
                                      seed = 1, n_sim = 50)
            @test isapprox(ret730(mu_ucs(un, rd730)).w, ret730(mu_ucs(ue, rd730)).w;
                           rtol = 1e-5, atol = 1e-6)
            rb = var730(sigma_ucs(un, rd730))
            re = var730(sigma_ucs(ue, rd730))
            @test isa(rb.retcode, PortfolioOptimisers.OptimisationSuccess)
            @test isapprox(rb.w, re.w; rtol = 1e-5, atol = 1e-6)
        end
        @testset "The bootstrap mean axis is full rank, so it is the ellipsoid" begin
            ub = ARCHUncertaintySet(;
                                    shape = NormBallUncertaintySetAlgorithm(;
                                                                            diagonal = false),
                                    n_sim = 30, seed = 7)
            ueb = ARCHUncertaintySet(;
                                     shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                                diagonal = false),
                                     n_sim = 30, seed = 7)
            mb = mu_ucs(ub, X730)
            me = mu_ucs(ueb, X730)
            @test size(mb.L) == (N730, 30)
            @test rank(mb.L) == N730
            @test isapprox(mb.L * transpose(mb.L), Matrix(me.sigma); rtol = 1e-12)
            @test mb.kappa == me.k
            @test isapprox(ret730(mb).w, ret730(me).w; rtol = 1e-5, atol = 1e-6)
        end
        @testset "The bootstrap covariance axis is exact, low rank, and repairs nothing" begin
            # A vectorised symmetric matrix spans N(N+1)/2 coordinates, so the sample
            # covariance of the deviations is rank deficient at every sample size. The
            # ellipsoid's shape is therefore the repaired one, and its radius reads the
            # N(N+1)/2 dimensions of the symmetric matrices (#1425, ADR 0188), capped at
            # the rank n_sim - 1 of the sample. The map
            # carries the sample second moment exactly and its radius reads the rank the
            # sample has, so the two routes give one radius. At n_sim = 8 the cap binds:
            # 7 < N(N+1)/2 = 10.
            for n_sim in (30, 12, 8)
                ub = ARCHUncertaintySet(;
                                        shape = NormBallUncertaintySetAlgorithm(;
                                                                                diagonal = false),
                                        n_sim = n_sim, seed = 7)
                ueb = ARCHUncertaintySet(;
                                         shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                                    diagonal = false),
                                         n_sim = n_sim, seed = 7)
                pr730 = prior(ub.pe, X730)
                sigmas = PortfolioOptimisers.sigma_bootstrap_generator(ub, pr730.X)
                Xd = Matrix{Float64}(undef, N730^2, n_sim)
                for i in axes(Xd, 2)
                    Xd[:, i] = vec(sigmas[:, :, i] - pr730.sigma)
                end
                Xd = transpose(Xd)
                sb = sigma_ucs(ub, X730)
                se = sigma_ucs(ueb, X730)
                @test size(sb.L) == (N730^2, n_sim)
                @test maximum(abs, sb.L * transpose(sb.L) - cov(Xd)) <
                      1e-12 * maximum(abs, cov(Xd))
                @test rank(sb.L) == min(n_sim - 1, div(N730 * (N730 + 1), 2))
                @test sb.kappa == sqrt(cquantile(Chisq(rank(sb.L)), ub.alpha))
                @test se.k ==
                      sqrt(cquantile(Chisq(min(n_sim - 1, div(N730 * (N730 + 1), 2))),
                                     ueb.alpha))
                @test se.k == sb.kappa
                # The ellipsoid's shape is not the sample's own second moment, because the
                # sample is rank deficient and the default matrix processing repairs it.
                @test !isposdef(cov(Xd))
                @test isposdef(Matrix(se.sigma))
                @test maximum(abs, Matrix(se.sigma) - cov(Xd)) > 0
            end
        end
        @testset "An ellipsoid or a norm ball needs two resamples, a box needs one" begin
            # Both shapes read the covariance of the resampled errors, and one resample has
            # none: the constructor refuses it and names the remedy. The box reads
            # quantiles, so one resample is valid, and two resamples give finite radii.
            for alg in (EllipsoidalUncertaintySetAlgorithm(; diagonal = false),
                        EllipsoidalUncertaintySetAlgorithm(),
                        NormBallUncertaintySetAlgorithm(; diagonal = false),
                        NormBallUncertaintySetAlgorithm())
                msg = "one resample has no covariance"
                @test_throws msg ARCHUncertaintySet(; shape = alg, n_sim = 1)
                @test_throws DomainError ARCHUncertaintySet(; shape = alg, n_sim = 1)
                ms, ss = ucs(ARCHUncertaintySet(; shape = alg, n_sim = 2, seed = 7), X730)
                for s in (ms, ss)
                    @test isfinite(hasproperty(s, :k) ? s.k : s.kappa)
                end
            end
            mb, sb = ucs(ARCHUncertaintySet(; n_sim = 1, seed = 7), X730)
            @test isa(mb, BoxUncertaintySet)
            @test all(isfinite, sb.lb) && all(isfinite, sb.ub)
        end
        @testset "The bootstrap pair and the two single-axis verbs agree under a seed" begin
            ub = ARCHUncertaintySet(; shape = NormBallUncertaintySetAlgorithm(), n_sim = 20,
                                    seed = 11)
            mp, sp = ucs(ub, X730)
            @test mp.kappa == mu_ucs(ub, X730).kappa
            @test sp.kappa == sigma_ucs(ub, X730).kappa
            @test Matrix(mp.L) == Matrix(mu_ucs(ub, X730).L)
            @test Matrix(sp.L) == Matrix(sigma_ucs(ub, X730).L)
            @test mp.centre == prior(ub.pe, X730).mu
        end
        @testset "The norm order reaches the set, and a bootstrap set solves" begin
            ub = ARCHUncertaintySet(;
                                    shape = NormBallUncertaintySetAlgorithm(; p = 1,
                                                                            diagonal = false),
                                    n_sim = 20, seed = 3)
            mb = mu_ucs(ub, X730)
            @test mb.p == 1
            resb = ret730(mb)
            @test isa(resb.retcode, PortfolioOptimisers.OptimisationSuccess)
            # The worst case is the radius times the dual norm of the map's transpose.
            want = dot(mb.centre, resb.w) -
                   mb.kappa * norm(transpose(Matrix(mb.L)) * resb.w,
                                   PortfolioOptimisers.dual_norm_order(mb.p))
            key730 = PortfolioOptimisers.state_key(Symbol(""), :ret_, 1)
            @test isapprox(PortfolioOptimisers.JuMP.value(resb.model[key730]), want;
                           rtol = 1e-6)
        end
    end

    # Issue #776. Both JuMP builders hold the prior beside the returns, so both pass it, and
    # the three-argument form of the triple routes each estimator to the argument it reads.
    @testset "The three-argument triple routes each estimator to what it reads" begin
        rng776 = StableRNG(776776)
        X776 = randn(rng776, 200, 4)
        rd776 = ReturnsResult(; X = X776, nx = string.("A", 1:4))
        pr776 = prior(EmpiricalPrior(), X776)
        # A second prior, so a probe can tell which one a fit saw.
        pr776b = prior(EmpiricalPrior(), X776 .+ 1)

        @testset "A returns-data estimator drops the prior" begin
            ue = DeltaUncertaintySet(;)
            # The prior is not an input of this fit, so passing it changes no number, and
            # passing a different prior changes no number either.
            @test isapprox(mu_ucs(ue, rd776, pr776).lb, mu_ucs(ue, rd776).lb)
            @test isapprox(mu_ucs(ue, rd776, pr776).ub, mu_ucs(ue, rd776).ub)
            @test isapprox(sigma_ucs(ue, rd776, pr776).lb, sigma_ucs(ue, rd776).lb)
            @test isapprox(mu_ucs(ue, rd776, pr776b).lb, mu_ucs(ue, rd776, pr776).lb)
            m3, s3 = ucs(ue, rd776, pr776)
            m2, s2 = ucs(ue, rd776)
            @test isapprox(m3.lb, m2.lb)
            @test isapprox(s3.ub, s2.ub)
        end

        @testset "A prior-reading estimator drops the returns" begin
            ue = Ticket776PriorUCS()
            # The fit reads `pr`, so the built set is the two-argument set exactly.
            @test isapprox(mu_ucs(ue, rd776, pr776).centre, pr776.mu)
            @test isapprox(mu_ucs(ue, rd776, pr776).centre, mu_ucs(ue, pr776).centre)
            @test isapprox(sigma_ucs(ue, rd776, pr776).centre, pr776.sigma)
            m3, s3 = ucs(ue, rd776, pr776)
            @test isapprox(m3.centre, pr776.mu)
            @test isapprox(s3.centre, pr776.sigma)
            # A different prior gives a different set, which is what "reads the prior" means.
            @test !isapprox(mu_ucs(ue, rd776, pr776b).centre,
                            mu_ucs(ue, rd776, pr776).centre)
            # The returns are never read: an empty container reaches no guard of the
            # returns-data base, because the base is not the method that runs.
            @test isapprox(mu_ucs(ue, ReturnsResult(), pr776).centre, pr776.mu)
        end

        @testset "A built set passes through the three-argument form" begin
            built = mu_ucs(DeltaUncertaintySet(;), rd776)
            @test mu_ucs(built, rd776, pr776) === built
            @test sigma_ucs(built, rd776, pr776) === built
            pair = ucs(DeltaUncertaintySet(;), rd776)
            @test ucs(pair, rd776, pr776) === pair
            # An empty slot answers too, so a consumer needs no `isnothing` test of its own.
            @test isnothing(mu_ucs(nothing, rd776, pr776))
            @test isnothing(sigma_ucs(nothing, rd776, pr776))
            @test isnothing(ucs(nothing, rd776, pr776))
        end

        @testset "ucs_risk_measure fits a prior-reading estimator on the prior" begin
            ue = Ticket776PriorUCS()
            r = UncertaintySetVariance(; ucs = ue)
            # A head fits after its prior, so the estimator reads that prior (#2318).
            fitted = PortfolioOptimisers.ucs_risk_measure(r, rd776, pr776).ucs
            @test isa(fitted, PortfolioOptimisers.AbstractUncertaintySetResult)
            # A returns-data estimator is fitted on the returns.
            rd = UncertaintySetVariance(; ucs = DeltaUncertaintySet(;))
            @test isa(PortfolioOptimisers.ucs_risk_measure(rd, rd776, pr776).ucs,
                      PortfolioOptimisers.AbstractUncertaintySetResult)
            # A vector of risk measures is resolved element-wise.
            rs = PortfolioOptimisers.ucs_risk_measure([r, rd], rd776, pr776)
            @test all(x -> isa(x.ucs, PortfolioOptimisers.AbstractUncertaintySetResult), rs)
        end

        @testset "The root is an uncertainty set estimator, and it is unexported" begin
            @test isa(Ticket776PriorUCS(),
                      PortfolioOptimisers.AbstractPriorUncertaintySetEstimator)
            @test isa(Ticket776PriorUCS(),
                      PortfolioOptimisers.AbstractUncertaintySetEstimator)
            @test !isdefined(Main, :AbstractPriorUncertaintySetEstimator)
            # `port_opt_view` needs nothing new: the estimator passthrough already covers it,
            # and a cluster's own sub-optimiser fits the estimator from the cluster's prior.
            ue = Ticket776PriorUCS()
            @test PortfolioOptimisers.port_opt_view(ue, [1, 2]) === ue
        end

        @testset "A member that declares no fit raises and names itself" begin
            bare = Ticket776BarePriorUCS()
            # The root carries a method of each verb, so the message names the author's type
            # and the verb they owe, rather than failing on the root.
            for (verb, name) in
                ((ucs, "ucs"), (mu_ucs, "mu_ucs"), (sigma_ucs, "sigma_ucs"))
                err = try
                    verb(bare, pr776)
                    nothing
                catch e
                    e
                end
                @test isa(err, ArgumentError)
                @test occursin("Ticket776BarePriorUCS", err.msg)
                @test occursin(name, err.msg)
            end
            # The three-argument form forwards there, so it raises the same way.
            @test_throws ArgumentError mu_ucs(bare, rd776, pr776)
            @test_throws ArgumentError sigma_ucs(bare, rd776, pr776)
            @test_throws ArgumentError ucs(bare, rd776, pr776)
        end
    end
    @testset "A set with no prior of its own is calibrated on the prior result it is handed (#1015)" begin
        # ADR 0138. The four returns-data families widen `pe` to an `Option`, and `nothing`
        # means the set reads the prior result it is handed, which is the contract the
        # orthogonal set already has. The default stays `EmpiricalPrior()`.
        rng1015 = StableRNG(1015)
        X1015 = randn(rng1015, 200, 4)
        rd1015 = ReturnsResult(; X = X1015, nx = string.("A", 1:4))
        pr1015 = prior(EmpiricalPrior(), X1015)
        # A second prior, so a probe can tell which one a fit saw.
        pr1015b = prior(EmpiricalPrior(), X1015 .+ 1)
        # Two sets are the same set when every field is, recursively. `==` on a struct is
        # identity, so the comparison is written out.
        feq(a, b) = typeof(a) == typeof(b) && all(fieldnames(typeof(a))) do f
        x, y = getfield(a, f), getfield(b, f)
        if isa(x, PortfolioOptimisers.AbstractUncertaintySetResult)
            feq(x, y)
        else
            isequal(x, y)
        end
    end
        feq(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(feq, a, b))
        ell = EllipsoidalUncertaintySetAlgorithm()
        nb = NormBallUncertaintySetAlgorithm()
        pairs = (("delta", DeltaUncertaintySet(), DeltaUncertaintySet(; pe = nothing)),
                 ("normal box", NormalUncertaintySet(; seed = 3, n_sim = 100),
                  NormalUncertaintySet(; pe = nothing, seed = 3, n_sim = 100)),
                 ("normal ellipsoid",
                  NormalUncertaintySet(; seed = 3, n_sim = 100, shape = ell),
                  NormalUncertaintySet(; pe = nothing, seed = 3, n_sim = 100, shape = ell)),
                 ("normal norm ball",
                  NormalUncertaintySet(; seed = 3, n_sim = 100, shape = nb),
                  NormalUncertaintySet(; pe = nothing, seed = 3, n_sim = 100, shape = nb)),
                 ("bootstrap box", ARCHUncertaintySet(; seed = 3, n_sim = 50),
                  ARCHUncertaintySet(; pe = nothing, seed = 3, n_sim = 50)),
                 ("bootstrap ellipsoid",
                  ARCHUncertaintySet(; seed = 3, n_sim = 50, shape = ell),
                  ARCHUncertaintySet(; pe = nothing, seed = 3, n_sim = 50, shape = ell)),
                 ("bootstrap norm ball",
                  ARCHUncertaintySet(; seed = 3, n_sim = 50, shape = nb),
                  ARCHUncertaintySet(; pe = nothing, seed = 3, n_sim = 50, shape = nb)))

        @testset "The default is unchanged, and `nothing` is opt-in" begin
            for ue in (DeltaUncertaintySet(), NormalUncertaintySet(), ARCHUncertaintySet(),
                       CharacteristicUncertaintySet())
                @test isa(ue.pe, EmpiricalPrior)
                @test !PortfolioOptimisers.reads_prior_result(ue)
            end
            for ue in
                (DeltaUncertaintySet(; pe = nothing), NormalUncertaintySet(; pe = nothing),
                 ARCHUncertaintySet(; pe = nothing),
                 CharacteristicUncertaintySet(; pe = nothing))
                @test isnothing(ue.pe)
                @test PortfolioOptimisers.reads_prior_result(ue)
            end
            # A built set and an empty slot read nothing, so a slot that holds either can be
            # asked without a test of its own.
            @test !PortfolioOptimisers.reads_prior_result(mu_ucs(DeltaUncertaintySet(),
                                                                 X1015))
            @test !PortfolioOptimisers.reads_prior_result(nothing)
        end

        @testset "The two routes reach one set, bit for bit, on every shape" begin
            for (name, own, none) in pairs
                # The set with its own `pe` fits it and hands the result to the arm the
                # prior-less set uses, so the two are the same body over the same `pr`.
                @test feq(ucs(own, X1015), ucs(none, pr1015))
                @test feq(mu_ucs(own, X1015), mu_ucs(none, pr1015))
                @test feq(sigma_ucs(own, X1015), sigma_ucs(none, pr1015))
                # The three-argument form routes each to the argument it reads.
                @test feq(ucs(none, rd1015, pr1015), ucs(none, pr1015))
                @test feq(ucs(own, rd1015, pr1015), ucs(own, X1015))
                @test feq(mu_ucs(none, rd1015, pr1015), mu_ucs(none, pr1015))
                @test feq(sigma_ucs(none, rd1015, pr1015), sigma_ucs(none, pr1015))
                # A prior-less set reads the prior it is handed, and a different prior gives
                # a different set; the set with its own `pe` drops it.
                @test !feq(mu_ucs(none, rd1015, pr1015b), mu_ucs(none, rd1015, pr1015))
                @test feq(mu_ucs(own, rd1015, pr1015b), mu_ucs(own, rd1015, pr1015))
                # The centre is the prior's own.
                @test mu_ucs(none, pr1015).centre === pr1015.mu
            end
            c_own = CharacteristicUncertaintySet()
            c_none = CharacteristicUncertaintySet(; pe = nothing)
            @test feq(mu_ucs(c_own, X1015), mu_ucs(c_none, pr1015))
            @test feq(mu_ucs(c_none, rd1015, pr1015), mu_ucs(c_none, pr1015))
            @test !feq(mu_ucs(c_none, pr1015b), mu_ucs(c_none, pr1015))
            s_none = CharacteristicUncertaintySet(; pe = nothing,
                                                  shape = SignedL1UncertaintySetAlgorithm())
            @test feq(mu_ucs(CharacteristicUncertaintySet(;
                                                          shape = SignedL1UncertaintySetAlgorithm()),
                             X1015), mu_ucs(s_none, pr1015))
            # The mean-only family refuses the pair and the covariance half on both routes.
            @test_throws ArgumentError ucs(c_none, pr1015)
            @test_throws ArgumentError sigma_ucs(c_none, pr1015)
            @test_throws ArgumentError ucs(c_none, rd1015, pr1015)
            @test_throws ArgumentError sigma_ucs(c_none, rd1015, pr1015)
        end

        @testset "The returns-data form refuses a set with no prior, by name" begin
            for ue in
                (DeltaUncertaintySet(; pe = nothing), NormalUncertaintySet(; pe = nothing),
                 NormalUncertaintySet(; pe = nothing, shape = ell),
                 ARCHUncertaintySet(; pe = nothing),
                 ARCHUncertaintySet(; pe = nothing, shape = nb))
                for verb in (ucs, mu_ucs, sigma_ucs)
                    err = try
                        verb(ue, X1015)
                        nothing
                    catch e
                        e
                    end
                    @test isa(err, ArgumentError)
                    @test occursin("pe = nothing", err.msg)
                    @test occursin("ucs(ue, pr)", err.msg)
                    # The `ReturnsResult` door reaches the same refusal: a `nothing` prior
                    # reads no factor matrix, so the factor check passes it through.
                    @test_throws ArgumentError verb(ue, rd1015)
                end
            end
            @test_throws ArgumentError mu_ucs(CharacteristicUncertaintySet(; pe = nothing),
                                              X1015)
            # A set with its own `pe` handed a prior result has no method: `nothing` says one
            # thing, and so does a prior of its own.
            @test_throws MethodError ucs(DeltaUncertaintySet(), pr1015)
            @test_throws MethodError mu_ucs(NormalUncertaintySet(), pr1015)
        end

        @testset "ucs_risk_measure fits a prior-less set on the prior" begin
            r = UncertaintySetVariance(;
                                       ucs = NormalUncertaintySet(; pe = nothing, seed = 1))
            @test PortfolioOptimisers.ucs_risk_measure(r, rd1015, pr1015).ucs.ub ==
                  sigma_ucs(r.ucs, pr1015).ub
            ro = UncertaintySetVariance(; ucs = NormalUncertaintySet(; seed = 1))
            @test isa(PortfolioOptimisers.ucs_risk_measure(ro, rd1015, pr1015).ucs,
                      PortfolioOptimisers.AbstractUncertaintySetResult)
            # A built set and an empty slot still pass through.
            rb = UncertaintySetVariance(; ucs = sigma_ucs(ro.ucs, X1015))
            @test PortfolioOptimisers.ucs_risk_measure(rb, rd1015, pr1015) === rb
            rn = UncertaintySetVariance(; ucs = nothing)
            @test PortfolioOptimisers.ucs_risk_measure(rn, rd1015, pr1015) === rn
        end

        @testset "A prior-less set reads a prior of any shape" begin
            # A high-order prior forwards `mu`, `sigma`, `X` and `ens` to its embedded
            # low-order result, so the set reads it as it reads the low-order one.
            hpr = prior(HighOrderPriorEstimator(), X1015)
            @test feq(ucs(NormalUncertaintySet(; pe = nothing, seed = 2, n_sim = 100), hpr),
                      ucs(NormalUncertaintySet(; pe = nothing, seed = 2, n_sim = 100),
                          hpr.pr))
            @test feq(mu_ucs(DeltaUncertaintySet(; pe = nothing), hpr),
                      mu_ucs(DeltaUncertaintySet(; pe = nothing), hpr.pr))
        end
    end
end

#=
Issue #1063. A Prior Result lives on the full asset universe, and an asset outside its
Investable Mask carries `NaN` in its moments. Inside an optimiser the result arrives reduced
(ADR 0115). Standalone, the prior arm of the `ucs` triple reduces to the mask, fits, and
expands (ADR 0111), so a set fitted standalone on a point-in-time prior is over the same
assets the prior is, and a view of it at the mask recovers the reduced fit. #1062 pinned
that for the orthogonal set in `test_10b`; this file pins it for the three returns-data
families under `pe = nothing`, and for their returns-data route, which shares the tail.
=#
include(joinpath(@__DIR__, "test06c_setup.jl"))
@testset "Uncertainty sets on a point-in-time prior" begin
    using PortfolioOptimisers, Test, StableRNGs, Random, Statistics, LinearAlgebra
    PO = PortfolioOptimisers
    # This panel leaves assets outside the Investable Mask at the latest observation, which
    # is the case this file is about; the assertions below guard the fixture.
    rdp = synthetic_asset_panel(; n_assets = 40, n_observations = 200, n_industries = 3,
                                rng = StableRNG(725_001)).rd
    prp = prior(EmpiricalPrior(), rdp)
    msk = PO.investable_mask(prp)
    @test !isnothing(msk)
    @test count(msk) < length(msk)
    idx = findall(msk)
    N = length(msk)
    pidx = PO.fourth_moment_index_generator(N, idx)
    prr = PO.port_opt_view(prp, idx)
    # Two sets are the same set when every numeric array field is, `NaN` for `NaN`.
    function numeric_fields(s)
        return [n => getproperty(s, n)
                for n in propertynames(s)
                if getproperty(s, n) isa AbstractArray &&
            eltype(getproperty(s, n)) <: Number]
    end
    function view_recovers(full, red)
        v = PO.port_opt_view(full, idx)
        fv, rv = numeric_fields(v), numeric_fields(red)
        return length(fv) == length(rv) && all(zip(fv, rv)) do ((na, a), (nb, b))
        na == nb && size(a) == size(b) && isequal(Array(a), Array(b))
    end
    end
    # The frame outside the mask: a box carries the moment's own `NaN`, a shape matrix or a
    # map carries zero, and the centre is the prior's own moment with its `NaN` frame.
    function frame_is_right(set::BoxUncertaintySet{<:AbstractVector, <:AbstractVector})
        return size(set.lb, 1) == N &&
               all(isnan, view(set.lb, .!msk)) &&
               all(isnan, view(set.ub, .!msk)) &&
               set.centre === prp.mu
    end
    function frame_is_right(set::BoxUncertaintySet{<:AbstractMatrix, <:AbstractMatrix})
        return size(set.lb) == (N, N) &&
               all(isnan, view(set.lb, .!msk, :)) &&
               all(isnan, view(set.ub, :, .!msk)) &&
               set.centre === prp.sigma
    end
    function frame_is_right(set::EllipsoidalUncertaintySet{<:Any, <:Any,
                                                           <:MuUncertaintySetClass})
        return size(set.sigma) == (N, N) &&
               all(iszero, view(set.sigma, .!msk, :)) &&
               all(iszero, view(set.sigma, :, .!msk)) &&
               set.centre === prp.mu
    end
    function frame_is_right(set::EllipsoidalUncertaintySet{<:Any, <:Any,
                                                           <:SigmaUncertaintySetClass})
        off = setdiff(1:(N ^ 2), pidx)
        return size(set.sigma) == (N^2, N^2) &&
               all(iszero, view(set.sigma, off, :)) &&
               all(iszero, view(set.sigma, :, off)) &&
               set.centre === prp.sigma
    end
    function frame_is_right(set::NormBallUncertaintySet{<:Any, <:Any, <:Any,
                                                        <:MuUncertaintySetClass})
        return size(set.L, 1) == N &&
               all(iszero, view(set.L, .!msk, :)) &&
               all(isfinite, set.L) &&
               set.centre === prp.mu
    end
    function frame_is_right(set::NormBallUncertaintySet{<:Any, <:Any, <:Any,
                                                        <:SigmaUncertaintySetClass})
        off = setdiff(1:(N ^ 2), pidx)
        return size(set.L, 1) == N^2 &&
               all(iszero, view(set.L, off, :)) &&
               all(isfinite, set.L) &&
               set.centre === prp.sigma
    end
    # An l1 set is the norm ball with the map diag(sd), so its scale is geometry and carries
    # zero, and its centre `mu` is the prior's own mean. A `nothing` scale passes through.
    function frame_is_right(set::Union{<:L1UncertaintySet, <:SignedL1UncertaintySet})
        return (isnothing(set.sd) ||
                (length(set.sd) == N && all(iszero, view(set.sd, .!msk)))) &&
               set.mu === prp.mu
    end
    # One builder per family and algorithm, taking the prior estimator, so the same
    # configuration is fitted on the prior route (`pe = nothing`) and on the returns route.
    # `seed` pins the draws, so the two fits on the same reduced inputs are identical.
    families = ["Delta" => (pe -> DeltaUncertaintySet(; pe = pe)),
                "Normal box" => (pe -> NormalUncertaintySet(; pe = pe,
                                                            shape = BoxUncertaintySetAlgorithm(),
                                                            n_sim = 100, seed = 1063)),
                "Normal ellipsoid" => (pe -> NormalUncertaintySet(; pe = pe,
                                                                  shape = EllipsoidalUncertaintySetAlgorithm(),
                                                                  n_sim = 100, seed = 1063)),
                "Normal ellipsoid, sampled radius" =>
                    (pe -> NormalUncertaintySet(; pe = pe,
                                                shape = EllipsoidalUncertaintySetAlgorithm(;
                                                                                           radius = NormalKUncertaintyAlgorithm()),
                                                n_sim = 100, seed = 1063)),
                "Normal norm ball" => (pe -> NormalUncertaintySet(; pe = pe,
                                                                  shape = NormBallUncertaintySetAlgorithm(),
                                                                  n_sim = 100, seed = 1063)),
                "ARCH box" => (pe -> ARCHUncertaintySet(; pe = pe,
                                                        shape = BoxUncertaintySetAlgorithm(),
                                                        n_sim = 100, seed = 1063)),
                "ARCH ellipsoid" => (pe -> ARCHUncertaintySet(; pe = pe,
                                                              shape = EllipsoidalUncertaintySetAlgorithm(),
                                                              n_sim = 100, seed = 1063)),
                "ARCH norm ball" => (pe -> ARCHUncertaintySet(; pe = pe,
                                                              shape = NormBallUncertaintySetAlgorithm(),
                                                              n_sim = 100, seed = 1063))]
    for (name, build) in families
        @testset "$(name)" begin
            ue = build(nothing)
            # The standalone fit answers the full universe, with the right frame outside
            # the mask.
            mu_f, sg_f = ucs(ue, prp)
            @test frame_is_right(mu_f)
            @test frame_is_right(sg_f)
            # A view at the mask recovers the fit on the reduced prior, which is the fit an
            # optimiser makes, on both axes and through each single-axis verb.
            mu_r, sg_r = ucs(ue, prr)
            @test view_recovers(mu_f, mu_r)
            @test view_recovers(sg_f, sg_r)
            @test view_recovers(mu_ucs(ue, prp), mu_ucs(ue, prr))
            @test view_recovers(sigma_ucs(ue, prp), sigma_ucs(ue, prr))
            # The returns route fits its own prior on the same panel and forwards to the
            # same tail, so it answers the same sets.
            mu_x, sg_x = ucs(build(EmpiricalPrior()), rdp)
            @test view_recovers(mu_x, mu_r)
            @test view_recovers(sg_x, sg_r)
            @test size(mu_x.centre, 1) == N
            @test isequal(mu_x.centre, prp.mu)
        end
    end
    # Issue #1812. The characteristic family is mean-only, so it takes `mu_ucs` alone. Before
    # the fix its calibration ranked the full `pr.mu`, read `NaN` rungs, and blamed a tie.
    l1_families = ["l1" => L1UncertaintySetAlgorithm(),
                   "l1, scaled" => L1UncertaintySetAlgorithm(; scaled = true),
                   "l1, scaled, paired" =>
                       L1UncertaintySetAlgorithm(; scaled = true, paired = true),
                   "signed l1" => SignedL1UncertaintySetAlgorithm(; scaled = false),
                   "signed l1, scaled" => SignedL1UncertaintySetAlgorithm()]
    for (name, alg) in l1_families
        @testset "Characteristic $(name)" begin
            ue = CharacteristicUncertaintySet(; pe = nothing, shape = alg)
            mu_f = mu_ucs(ue, prp)
            @test frame_is_right(mu_f)
            @test isnothing(mu_f.sd) == !alg.scaled
            mu_r = mu_ucs(ue, prr)
            @test view_recovers(mu_f, mu_r)
            # The radii are scalar budgets, so they pass through the expansion unchanged.
            for n in (:eps, :ep, :en)
                hasproperty(mu_r, n) && @test getproperty(mu_f, n) == getproperty(mu_r, n)
            end
            mu_x = mu_ucs(CharacteristicUncertaintySet(; shape = alg), rdp)
            @test view_recovers(mu_x, mu_r)
            @test isequal(mu_x.mu, prp.mu)
        end
    end
    @testset "Characteristic l1 checks" begin
        # A zero scale fixes its entry at the estimate, and a `NaN` centre marks an asset
        # outside the mask; an infinite entry of either is never a frame.
        @test L1UncertaintySet(; eps = 0.1, sd = [0.0, 1.0], mu = [NaN, 0.1]).sd ==
              [0.0, 1.0]
        @test SignedL1UncertaintySet(; ep = 0.1, en = 0.2, sd = [0.0, 1.0],
                                     mu = [NaN, 0.1]).sd == [0.0, 1.0]
        @test_throws PO.IsNonFiniteError L1UncertaintySet(; eps = 0.1, sd = [Inf, 1.0])
        @test_throws PO.IsNonFiniteError L1UncertaintySet(; eps = 0.1, sd = [NaN, 1.0])
        @test_throws PO.IsNonFiniteError SignedL1UncertaintySet(; ep = 0.1, en = 0.2,
                                                                sd = [Inf, 1.0])
        @test_throws PO.IsNonFiniteError SignedL1UncertaintySet(; ep = 0.1, en = 0.2,
                                                                mu = [-Inf, 1.0])
        @test_throws DomainError SignedL1UncertaintySet(; ep = 0.1, en = 0.2,
                                                        sd = [1.0, -1.0])
        # The calibration names the real cause of a `NaN` rung, and refuses a scale that it
        # divides by.
        alg = ActiveAssetsUncertaintyAlgorithm(; active = 1)
        @test_throws PO.IsNonFiniteError PO.l1_resolve_eps(alg, [0.2, NaN, 0.1], nothing,
                                                           false)
        @test_throws DomainError PO.l1_resolve_eps(alg, [0.2, 0.15, 0.1], [1.0, 0.0, 1.0],
                                                   false)
    end
    @testset "A reduced prior is a passthrough" begin
        # On a result whose mask is `nothing`, the reduction and the expansion touch
        # nothing: the set fitted on the reduced prior is the reduced fit itself.
        ue = DeltaUncertaintySet(; pe = nothing)
        mu_r, sg_r = ucs(ue, prr)
        @test isnothing(PO.investable_mask(prr))
        @test mu_r.centre === prr.mu
        @test sg_r.centre === prr.sigma
        @test size(mu_r.lb, 1) == count(msk)
        @test all(isfinite, mu_r.ub)
    end
end
