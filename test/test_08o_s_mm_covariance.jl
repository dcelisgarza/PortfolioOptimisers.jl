#=
The robust covariance estimators of #2255 with a high efficiency: the S estimator
(`SCovariance`, with the bisquare rho `BisquareRho` and the search `DetS`) and the MM estimator
(`MMCovariance`, an S estimate and the M-step `BisquareReweighting`). The M-step also follows an
`MinimumCovarianceDeterminant` as a soft reweighting.

The reference values come from R 4.5.3 with `rrcov` 1.7-7: `CovSest` with `method = "sdet"` and
`CovMMest` from that start, both with a tight tolerance. The drivers are in the parity folder
`smm2255`. They are the default call, whose right side is `b = bdp`, so the bisquare rho of
`AsymptoticRightSide` reproduces them. The default `FiniteSampleRightSide` takes
`b = bdp (1 - p/n)`, the right side of `CovSest(bdp = (n - p)/(2n))`. The measurement of #2628
put the default within 1e-8 (S) and 5e-5 (MM) of that call on samples of this shape, so its
pins are the values of this fit, held to the same tolerances. The other tests check the
resistance to outliers, the efficiency on clean data, the fixed centre, the determinism of the
search, the tuning constants and the refusals.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, LinearAlgebra, StableRNGs, Random

const POS = PortfolioOptimisers
const StatsAPI = PortfolioOptimisers.StatsAPI

srel(A, B) = norm(A - B) / norm(B)
# The sample that R read. The outliers are the first rows.
function s_parity_sample(seed, n, p, nbad)
    rng = StableRNG(seed)
    A = randn(rng, p, p)
    X = Matrix((cholesky(A * A' + I).L * randn(rng, p, n))')
    X[1:nbad, :] .= 8 .+ 0.5 .* randn(rng, nbad, p)
    return X
end
function s_outlier_sample(rng, n, p, nbad, shift)
    A = randn(rng, p, p)
    X = Matrix((cholesky(A * A' + I).L * randn(rng, p, n))')
    clean = copy(X)
    bad = sort(randperm(rng, n)[1:nbad])
    X[bad, :] .= shift .+ randn(rng, nbad, p)
    return X, clean, bad
end
# A Degenerate Start Rule of a user: it counts the degenerate starts and ranks each one by a
# large multiple of the M-scale of its last iterate.
struct CountingDegenerateStart <: POS.AbstractDegenerateStartRule
    count::Base.RefValue{Int}
end
function POS.degenerate_start_scale(rule::CountingDegenerateStart, s::Number)
    rule.count[] += 1
    return 1e6 * s
end
# A rho of a user with the three methods of the interface of v0.34.15 alone, and no
# `s_consistency`: the default bisquare rho under another name.
struct UserBisquareRho <: POS.AbstractSRho end
function POS.s_tuning(::UserBisquareRho, bdp::Number, n::Integer, p::Integer)
    return POS.s_tuning(BisquareRho(), bdp, n, p)
end
function POS.srho(::UserBisquareRho, t::Number, k::Number)
    return POS.srho(BisquareRho(), t, k)
end
function POS.srho_weight(::UserBisquareRho, t::Number, k::Number)
    return POS.srho_weight(BisquareRho(), t, k)
end

# The bisquare rho with the tuning of v0.34.x, `b = bdp` and `c²` at `bdp`, written out.
struct OldBisquareRho <: POS.AbstractSRho end
function POS.s_tuning(::OldBisquareRho, bdp::Number, ::Integer, p::Integer)
    return POS.bisquare_constant(bdp, p), bdp
end
function POS.srho(::OldBisquareRho, t::Number, k::Number)
    return POS.srho(BisquareRho(), t, k)
end
function POS.srho_weight(::OldBisquareRho, t::Number, k::Number)
    return POS.srho_weight(BisquareRho(), t, k)
end

@testset "S and MM covariance estimators (#2255)" begin
    X = s_parity_sample(2255, 100, 3, 5)
    asy = SCovariance(; rho = BisquareRho(; rhs = AsymptoticRightSide()))
    @testset "Parity with R" begin
        s = StatsAPI.fit(asy, X)
        @test s.mu ≈ [0.37055574224751581, -0.13610232568127398, 0.40299993224787495] rtol = 1e-7
        @test s.sigma ≈ [4.01738346083710773 0.17649232054976494 0.77746979221516122
                         0.17649232054976494 1.74135904146847875 -0.79936564345125105
                         0.77746979221516110 -0.79936564345125127 2.96285192237424200] rtol = 1e-7
        m = StatsAPI.fit(MMCovariance(; s = asy), X)
        @test m.mu ≈ [0.36418906407044999, -0.11020145574040709, 0.27854590508127985] rtol = 1e-6
        @test m.sigma ≈ [4.172412753852932532 -0.024876612646107462 1.464235161901686455
                         -0.024876612646107462 1.413674116754670695 -0.543058524168229306
                         1.464235161901686455 -0.543058524168229306 3.563656346515132967] rtol = 1e-6
        # The default right side, `b = 0.5 (1 - 3/100)`, the one of `CovSest(bdp = 0.485)`.
        s = StatsAPI.fit(SCovariance(), X)
        @test s.mu ≈ [0.37252272058500463, -0.13384048576818147, 0.39749091140141846] rtol = 1e-7
        @test s.sigma ≈ [4.068971359051848 0.1567323123790297 0.8873584233098257
                         0.1567323123790297 1.7022564808140623 -0.775669739157389
                         0.8873584233098257 -0.775669739157389 3.067228290830282] rtol = 1e-7
        m = StatsAPI.fit(MMCovariance(), X)
        @test m.mu ≈ [0.3641489882908923, -0.11011322795822166, 0.27813381165332784] rtol = 1e-6
        @test m.sigma ≈ [4.203197550944705 -0.02553551714836193 1.4760057402589812
                         -0.02553551714836193 1.4235215371884007 -0.5465778516273456
                         1.4760057402589812 -0.5465778516273456 3.5905414453736895] rtol = 1e-6
        # The constant at the default right side, `bisquare_constant(0.485, 3)`.
        @test sqrt(POS.s_tuning(BisquareRho(), 0.5, 100, 3)[1]) ≈ 3.538966018133118 rtol = 1e-7
        # `.csolve.bw.S(0.5, p)$cc` and the `c1` of `CovMMest`, both on the distance.
        ref = Dict(1 => (1.5476449798823020, 5.4902492392321349),
                   2 => (2.6608033928547403, 5.8103156171575172),
                   3 => (3.45288165132049185, 6.096266441052812),
                   5 => (4.6520233425976869, 6.5955803873081562),
                   10 => (6.7758211773815198, 7.5877243818531888))
        for (p, (c0, c1)) in ref
            @test sqrt(POS.bisquare_constant(0.5, p)) ≈ c0 rtol = 1e-7
            @test sqrt(POS.mm_constant(BisquareReweighting(), p)) ≈ c1 rtol = 1e-7
        end
        @test POS.bisquare_efficiency(ShapeEfficiency(), 3,
                                      POS.mm_constant(BisquareReweighting(), 3)) ≈ 0.95
    end
    @testset "Outliers" begin
        Y, clean, bad = s_outlier_sample(StableRNG(2255), 400, 4, 20, 20)
        good = setdiff(1:400, bad)
        @test srel(cov(Y), cov(clean)) > 10
        for ce in (SCovariance(; q = 0.999), MMCovariance(; q = 0.999),
                   MinimumCovarianceDeterminant(; rw = BisquareReweighting(), q = 0.999))
            r = StatsAPI.fit(ce, Y)
            @test srel(r.sigma, cov(clean)) < 0.15
            @test findall(r.outliers) == bad
            @test all(iszero, r.w[bad])
            @test all(>(0), r.w[good])
            @test all(<=(1), r.w)
        end
    end
    @testset "Efficiency on clean data" begin
        Xc = randn(StableRNG(7), 3000, 3) * [1.0 0.3 0.0; 0.0 1.0 0.5; 0.0 0.0 1.0]
        es = srel(cov(SCovariance(), Xc), cov(Xc))
        em = srel(cov(MMCovariance(), Xc), cov(Xc))
        @test em < 0.01
        @test em < es / 2
    end
    @testset "Weights and distances" begin
        s = StatsAPI.fit(SCovariance(), X)
        c2, b = POS.s_tuning(BisquareRho(), 0.5, 100, 3)
        @test c2 ≈ POS.bisquare_constant(0.485, 3)
        @test s.d2 ≈ POS.squared_distances(X, s.mu, s.sigma)
        @test s.w ≈ ifelse.(s.d2 .< c2, (1 .- s.d2 ./ c2) .^ 2, 0.0)
        @test isnothing(s.intensity)
        @test s.outliers == (s.d2 .> quantile(POS.Distributions.Chisq(3), 0.975))
        # The scale of an S estimate is its M-scale: the mean rho is the right side.
        @test mean(t -> POS.srho(BisquareRho(), t, c2), s.d2) ≈ b
        sa = StatsAPI.fit(asy, X)
        ca = POS.bisquare_constant(0.5, 3)
        @test mean(t -> POS.srho(BisquareRho(), t, ca), sa.d2) ≈ 0.5
        @test POS.srho(BisquareRho(), 2 * c2, c2) == 1
        @test POS.srho_weight(BisquareRho(), 2 * c2, c2) == 0
        m = StatsAPI.fit(MMCovariance(), X)
        # The M-step keeps the scale of the S estimate.
        @test det(m.sigma) ≈ det(s.sigma)
    end
    @testset "Determinism and orientation" begin
        for ce in (SCovariance(), MMCovariance())
            @test cov(ce, X) == StatsAPI.fit(ce, X).sigma
            # The S search stops at a tolerance of sqrt(eps), so two orientations agree to that
            # tolerance, not to the last bits.
            @test StatsAPI.fit(ce, permutedims(X); dims = 2).sigma ≈
                  StatsAPI.fit(ce, X).sigma rtol = 1e-6
            @test cor(ce, X) ≈ POS.cov2cor_nan!(cov(ce, X))
        end
    end
    @testset "Fixed centre" begin
        med = vec(median(X; dims = 1))
        sm = SCovariance(; me = MedianExpectedReturns())
        @test StatsAPI.fit(sm, X).mu ≈ med
        @test StatsAPI.fit(MMCovariance(; s = sm), X).mu ≈ med
        @test StatsAPI.fit(MMCovariance(), X; mean = med).mu ≈ med
        @test StatsAPI.fit(SCovariance(), X; mean = med).sigma ≈ StatsAPI.fit(sm, X).sigma
    end
    @testset "Element type, scale, composition and online" begin
        # Each branch of the rho function takes the type of `t / c2`, and no closure of the
        # M-scale captures its loop variable.
        @test (@inferred POS.srho(BisquareRho(), 1.0f0, 2.0)) isa Float64
        @test (@inferred POS.srho(BisquareRho(), 3.0f0, 2.0)) isa Float64
        @test (@inferred POS.srho_weight(BisquareRho(), 3.0f0, 2.0)) isa Float64
        @test (@inferred POS.m_scale(BisquareRho(), Float32[1, 2, 3], 2.0, 0.5, 1.0f0,
                                     1000)) isa Tuple{Float64, Bool}
        X32 = Float32.(X)
        for ce in (SCovariance(), MMCovariance())
            @test (@inferred StatsAPI.fit(ce, X)).sigma isa Matrix{Float64}
            # The steps stop at the tolerance of the type of the data.
            @test cov(ce, X32) ≈ cov(ce, X) rtol = 10 * sqrt(eps(Float32))
            # The stop rule of the location reads the metric of the scatter, so it does not
            # change with the units of the data. The S fit stops within its tolerance.
            @test cov(ce, 1e-2 .* X) ≈ 1e-4 .* cov(ce, X) rtol = 1e-7
            # One asset.
            r = StatsAPI.fit(ce, X[:, 1:1])
            @test size(r.sigma) == (1, 1)
            @test r.sigma[1, 1] > 0
            on = partial_fit!(POS.update_online_estimator(Online(ce)), X[1:60, :])
            on = partial_fit!(on, X[61:end, :])
            @test cov(on) ≈ cov(ce, X)
            @test !POS.supports_partial_fit(ce)
        end
        @test cov(MMCovariance(), 1e-2 .* X) ≈ 1e-4 .* cov(MMCovariance(), X) rtol = 1e-12
        w = eweights(1:100, 0.05)
        sm = SCovariance(; me = MedianExpectedReturns())
        @test POS.factory(sm, w).me.w === w
        @test POS.factory(MMCovariance(; s = sm), w).s.me.w === w
        @test POS.port_opt_view(MMCovariance(; s = sm), 1:2) isa MMCovariance
        # The `q` of the MM estimator defaults to the `q` of its S estimate.
        @test MMCovariance(; s = SCovariance(; q = 0.999)).q == 0.999
        @test MMCovariance(; s = SCovariance(; q = 0.999), q = 0.99).q == 0.99
    end
    @testset "MCD with the bisquare M-step" begin
        ce = MinimumCovarianceDeterminant(; rw = BisquareReweighting())
        raw = StatsAPI.fit(MinimumCovarianceDeterminant(; rw = nothing), X)
        r = StatsAPI.fit(ce, X)
        ref = POS.bisquare_mstep(BisquareReweighting(), X, raw.mu, raw.sigma,
                                 cholesky(raw.sigma), false, 0.975, nothing,
                                 PivotShareTest())
        # The steps of the fit stop in the coordinates of the search, at `sqrt(eps)`.
        @test r.sigma ≈ ref.sigma rtol = 1e-6
        @test det(r.sigma) ≈ det(raw.sigma)
        med = vec(median(X; dims = 1))
        @test StatsAPI.fit(ce, X; mean = med).mu ≈ med
    end
    @testset "Warnings and edge rules" begin
        k, b = POS.s_tuning(BisquareRho(; rhs = AsymptoticRightSide()), 0.5, 100, 3)
        @test k ≈ POS.bisquare_constant(0.5, 3)
        @test b == 0.5
        @test_logs (:warn, r"did not converge") POS.s_search(DetS(), BisquareRho(), X,
                                                             nothing, 52, k, b, 1, 1000,
                                                             DropDegenerateStart())
        s = StatsAPI.fit(SCovariance(), X)
        @test_logs (:warn, r"did not converge") POS.bisquare_mstep(BisquareReweighting(;
                                                                                       max_iters = 1),
                                                                   X, s.mu, s.sigma,
                                                                   cholesky(s.sigma), false,
                                                                   0.975, nothing,
                                                                   PivotShareTest())
        _, _, _, done = POS.s_isteps(BisquareRho(), X, vec(mean(X; dims = 1)), cov(X),
                                     false, k, b, 1, 1000, DropDegenerateStart())
        @test !done
        # A low efficiency moves the lower bound of the search of the constant.
        for eff in (0.01, 0.001)
            c2 = POS.mm_constant(BisquareReweighting(; eff = eff), 3)
            @test POS.bisquare_efficiency(ShapeEfficiency(), 3, c2) ≈ eff
        end
        @test POS.chisq_truncated_moment(3, Inf, [0.0, 1.0]) ≈ 3
        @test POS.s_refine(DetS(), BisquareRho(), X, [(s.mu, s.sigma)], false, k, b, 1000,
                           nothing) == [(s.mu, s.sigma)]
        @test POS.show_fields(SCovariance()) ==
              (:me, :rho, :bdp, :alg, :degenerate, :max_iters, :max_scale_iters, :q)
        @test POS.show_fields(MMCovariance()) == (:s, :rw, :q)
    end
    @testset "The counts of the steps (#2756)" begin
        @test SCovariance().max_iters == BisquareReweighting().max_iters == 1000
        @test SCovariance().max_scale_iters == 1000
        s_msg = r"I-steps .* did not converge in 1 steps, the field `max_iters` of `SCovariance`"
        m_msg = r"M-step .* did not converge in 1 steps, the field `max_iters` of `BisquareReweighting`"
        for rho in (BisquareRho(), RockeRho()),
            alg in (DetS(), FastS(; seed = 1), RobustStartS())

            kw = (; rho, alg)
            full = @test_logs StatsAPI.fit(SCovariance(; kw...), X)
            few = @test_logs (:warn, s_msg) StatsAPI.fit(SCovariance(; max_iters = 1,
                                                                     kw...), X)
            @test few.sigma != full.sigma
            # A count above the steps that the search does changes nothing.
            @test StatsAPI.fit(SCovariance(; max_iters = 500, kw...), X).sigma == full.sigma
            # `max_iters` does not limit the M-scale, so the scale of the last iterate solves its
            # equation.
            if isa(rho, BisquareRho)
                k, b = POS.s_tuning(rho, 0.5, 100, 3)
                @test mean(t -> POS.srho(rho, t, k), few.d2) ≈ b rtol = 1e-12
            end
        end
        # The two parts of the MM fit have their own counts.
        mm = MMCovariance(; s = SCovariance(; max_iters = 1))
        @test_logs (:warn, s_msg) StatsAPI.fit(mm, X)
        mm = MMCovariance(; rw = BisquareReweighting(; max_iters = 1))
        few = @test_logs (:warn, m_msg) StatsAPI.fit(mm, X)
        full = @test_logs StatsAPI.fit(MMCovariance(), X)
        @test few.sigma != full.sigma
        mm = MMCovariance(; rw = BisquareReweighting(; max_iters = 500))
        @test StatsAPI.fit(mm, X).sigma == full.sigma
        # A rebuild keeps the counts.
        sm = SCovariance(; max_iters = 7, max_scale_iters = 9, me = MedianExpectedReturns())
        mm = MMCovariance(; s = sm, rw = BisquareReweighting(; max_iters = 8))
        w = eweights(1:100, 0.05)
        for ce in (POS.factory(mm, w), POS.port_opt_view(mm, 1:2),
                   POS.update_online_estimator(Online(mm)))
            @test ce.s.max_iters == 7
            @test ce.s.max_scale_iters == 9
            @test ce.rw.max_iters == 8
        end
        @test_throws DomainError SCovariance(; max_iters = 0)
        @test_throws DomainError BisquareReweighting(; max_iters = 0)
        @test_throws TypeError SCovariance(; max_iters = 1.5)
        @test_throws DomainError SCovariance(; max_scale_iters = 0)
        @test_throws TypeError SCovariance(; max_scale_iters = 1.5)
        @test_throws DomainError SCovariance(; max_scale_iters = TimeDependent([0]))
        @test BisquareReweighting(0.95, ShapeEfficiency(), 8).max_iters == 8
    end
    @testset "The count of the steps of the M-scale (#2756)" begin
        msg = r"M-scale .* did not converge in 1 steps, the field `max_scale_iters` of `SCovariance`"
        k, b = POS.s_tuning(BisquareRho(), 0.5, 100, 3)
        for (alg, n) in ((DetS(), 1), (FastS(; seed = 1), 2), (RobustStartS(), 1))
            full = @test_logs StatsAPI.fit(SCovariance(; alg), X)
            # The I-steps stop before the last M-scale of a start converges. The refinement of
            # `FastS` compares M-scales too, so it warns first.
            ce = SCovariance(; alg, max_iters = 2, max_scale_iters = 1)
            few = @test_logs (fill((:warn, msg), n)...) (:warn, r"I-steps") StatsAPI.fit(ce,
                                                                                         X)
            @test !isapprox(mean(t -> POS.srho(BisquareRho(), t, k), few.d2), b;
                            rtol = 1e-6)
            # A count above the steps that each M-scale does changes nothing.
            @test StatsAPI.fit(SCovariance(; alg, max_scale_iters = 500), X).sigma ==
                  full.sigma
        end
        # Each M-scale starts at the one before it, so the I-steps reach the fixed point of the
        # M-scale with one step of it in each, and the fit does not warn.
        full = StatsAPI.fit(SCovariance(), X)
        one_step = @test_logs StatsAPI.fit(SCovariance(; max_scale_iters = 1), X)
        @test one_step.sigma ≈ full.sigma rtol = 1e-6
        @test one_step.sigma != full.sigma
        # The M-scale ranks the starts of `FastS`. With one step, the search keeps the wrong
        # starts here, and it says so.
        X8 = s_parity_sample(42, 250, 8, 25)
        full = @test_logs StatsAPI.fit(SCovariance(; alg = FastS(; seed = 1)), X8)
        ce = SCovariance(; alg = FastS(; seed = 1), max_scale_iters = 1)
        @test srel((@test_logs (:warn, msg) StatsAPI.fit(ce, X8)).sigma, full.sigma) > 0.5
        # The S estimate of an MM fit reads its own count.
        mm = MMCovariance(; s = SCovariance(; max_iters = 2, max_scale_iters = 1))
        @test_logs (:warn, msg) (:warn, r"I-steps") StatsAPI.fit(mm, X)
        # A schedule that no fold resolves reads the default.
        td = StatsAPI.fit(SCovariance(; max_scale_iters = TimeDependent([1])), X)
        @test td.sigma == StatsAPI.fit(SCovariance(), X).sigma
        # A rho whose fixed-point step does not converge gives an M-scale that solves no
        # equation: the general method with the Rocke rho at 30 assets oscillates.
        t = [sum(abs2, randn(StableRNG(j), 30)) for j in 1:252]
        kr, br = POS.s_tuning(RockeRho(), 0.5, 252, 30)
        general(args...) = invoke(POS.m_scale,
                                  Tuple{POS.AbstractSRho, POS.VecNum, Number, Number,
                                        Number, Integer}, args...)
        @test !general(RockeRho(), t, kr, br, median(t), 1000)[2]
        # The count of the Rocke rho limits the halvings or the doublings of the start. The root
        # is more than one of them from a wrong start, so one returns the moved start.
        root, done = @test_logs POS.m_scale(RockeRho(), t, kr, br, median(t), 1)
        @test done
        @test mean(x -> POS.srho(RockeRho(), x / root, kr), t) ≈ br atol = 1e-12
        for m in (1 / 10, 10)
            s, done = POS.m_scale(RockeRho(), t, kr, br, m * root, 4)
            @test done
            @test s ≈ root rtol = 1e-12
            @test POS.m_scale(RockeRho(), t, kr, br, m * root, 2) ==
                  (m * root * (m < 1 ? 4 : 1 / 4), false)
        end
        # A start that solves the equation takes no step, also where the rho is flat.
        @test POS.m_scale(RockeRho(), [1.0, 1.0], 0.5, 1.0, 0.1, 1) == (0.1, true)
        # A fit of the Rocke rho whose count ends before the M-scale holds its root warns, also
        # when the search of `FastS` then keeps other starts. The default count gives no warning.
        rng = StableRNG(1)
        Xt = randn(rng, 252, 20) ./ sqrt.(sum(abs2, randn(rng, 252, 3); dims = 2) ./ 3)
        ce = SCovariance(; rho = RockeRho(), alg = FastS(; seed = 1))
        full = @test_logs StatsAPI.fit(ce, Xt)
        ce = SCovariance(; rho = RockeRho(), alg = FastS(; seed = 1), max_scale_iters = 1)
        @test srel((@test_logs (:warn, msg) StatsAPI.fit(ce, Xt)).sigma, full.sigma) > 0.01
        # A count that ends too early gives wrong weights, which can make a start degenerate. Here
        # each start that stays has an M-scale that converged, and the search drops the best start
        # of the default count. So a dropped start warns too.
        Xd = randn(StableRNG(183), 60, 8)
        kd, bd = POS.s_tuning(RockeRho(), 0.5, 60, 8)
        fs = FastS(; n_starts = 4, n_refine = 1000, n_best = 4, seed = 1)
        starts = POS.s_starts(fs, Xd, nothing, 34)
        isteps(n) = [POS.s_isteps(RockeRho(), Xd, mu, S, false, kd, bd, 1000, n,
                                  DropDegenerateStart()) for (mu, S) in starts]
        runs, full = isteps(1), isteps(1000)
        @test all(r -> isinf(r[3]) == !r[5], runs)
        @test all(r -> isfinite(r[3]) && r[5], full)
        @test minimum(r -> r[3], runs) > 1.05 * minimum(r -> r[3], full)
        @test_logs (:warn, msg) POS.s_refine(fs, RockeRho(), Xd, starts, false, kd, bd, 1,
                                             DropDegenerateStart())
        # On these samples the bisquare step ends on a cycle of the size of the rounding, which
        # is no failure.
        for (seed, p) in ((18, 1), (343, 2))
            t = vec(sum(abs2, randn(StableRNG(seed), 14, p); dims = 2))
            k, b = POS.s_tuning(BisquareRho(), 0.05, 14, p)
            s, done = POS.m_scale(BisquareRho(), t, k, b, median(t), 1000)
            @test done
            @test mean(x -> POS.srho(BisquareRho(), x / s, k), t) ≈ b rtol = 1e-12
        end
    end
    @testset "The other options (#2365)" begin
        # `CovSest(method = "rocke")`: its iterations stop about 1e-4 short of the minimum.
        r = StatsAPI.fit(SCovariance(; rho = RockeRho()), X)
        @test r.mu ≈ [0.389349062364076626, -0.068150707505010899, 0.448542613726419015] rtol = 1e-3
        @test r.sigma ≈ [3.61373552146385135 0.29932628507077286 0.30935797332677606
                         0.29932628507077286 1.73620520856611682 -0.76947690307871042
                         0.30935797332677611 -0.76947690307871042 2.35555360483499232] rtol = 1e-3
        @test median(r.d2) ≈ quantile(POS.Distributions.Chisq(3), 0.5)
        @test all(w -> 0 <= w <= 1, r.w)
        g, b = POS.s_tuning(RockeRho(), 0.5, 100, 3)
        @test g == 1
        @test b ≈ 0.485
        g8, _ = POS.s_tuning(RockeRho(), 0.5, 300, 8)
        @test g8 ≈ quantile(POS.Distributions.Chisq(8), 0.9) / 8 - 1
        @test POS.srho(RockeRho(), 1.0, g8) == 0.5
        @test POS.srho(RockeRho(), 1 - 2 * g8, g8) == 0
        @test POS.srho(RockeRho(), 1 + 2 * g8, g8) == 1
        @test POS.srho_weight(RockeRho(), 1.0, g8) == 1
        @test POS.srho_weight(RockeRho(), 1 + 2 * g8, g8) == 0
        # `CovMMest(eff.shape = FALSE)` from the start `sdet`.
        lo = BisquareReweighting(; target = LocationEfficiency())
        m = StatsAPI.fit(MMCovariance(; s = asy, rw = lo), X)
        @test sqrt(POS.mm_constant(lo, 3)) ≈ 5.4902491720703317 rtol = 1e-7
        @test sqrt(POS.mm_constant(lo, 1)) ≈ 4.685 rtol = 1e-4
        @test m.mu ≈ [0.36552643973540061, -0.11309528305381154, 0.29215635967462883] rtol = 1e-6
        @test m.sigma ≈ [4.1586999642984121550 -0.0089014103776141138 1.4263024934877999161
                         -0.0089014103776141138 1.4290203470558620058 -0.5580078051460625188
                         1.4263024934877999161 -0.5580078051460625188 3.5309686315429109627] rtol = 1e-6
        # Each search reaches the minimum that `DetS` finds.
        s = StatsAPI.fit(SCovariance(), X)
        for alg in
            (FastS(; seed = 1), RobustStartS(), RobustStartS(; ce = TylerCovariance()))
            @test StatsAPI.fit(SCovariance(; alg = alg), X).sigma ≈ s.sigma rtol = 1e-6
        end
        @test cov(SCovariance(; alg = FastS(; seed = 7)), X) ==
              cov(SCovariance(; alg = FastS(; seed = 7)), X)
        med = vec(median(X; dims = 1))
        @test StatsAPI.fit(SCovariance(; alg = RobustStartS()), X; mean = med).mu ≈ med
        @test StatsAPI.fit(SCovariance(; alg = FastS(; seed = 1)), X; mean = med).sigma ≈
              StatsAPI.fit(SCovariance(), X; mean = med).sigma rtol = 1e-6
        # A draw of p + 1 rows of data with ties can be singular, so the start grows.
        Xt = round.(randn(StableRNG(3), 60, 2))
        rng = StableRNG(4)
        sizes = map(1:50) do _
            mu, S = POS.fasts_random_start(rng, Xt, nothing)
            !isnothing(POS.scatter_cholesky(S, size(Xt, 1)))
        end
        @test all(sizes)
        # Half of the rows lie within 1e-7 of the line x2 = x1. A draw of three of them has a
        # pivot share of about 1e-14, above the tolerance at its three rows and below the one
        # at the 100 rows of the I-steps, so the start grows until the I-steps read it.
        Xl = randn(StableRNG(21), 100, 2)
        Xl[1:50, 2] .= Xl[1:50, 1] .+ 1e-7 .* randn(StableRNG(22), 50)
        rng = StableRNG(3)
        @test all(1:200) do _
            mu, S = POS.fasts_random_start(rng, Xl, nothing)
            !isnothing(POS.scatter_cholesky(S, size(Xl, 1)))
        end
        runs = POS.s_refine(FastS(; n_starts = 4, n_best = 2), BisquareRho(), X,
                            [(s.mu, s.sigma), (vec(mean(X; dims = 1)), cov(X)),
                             (s.mu, 2 .* s.sigma), (zeros(3), Matrix(1.0I, 3, 3))], false,
                            POS.s_tuning(BisquareRho(), 0.5, 100, 3)..., 1000,
                            DropDegenerateStart())
        @test length(runs) == 2
        # The refinement keeps the `n_best` starts with the smallest M-scales, in that order.
        kb = POS.s_tuning(BisquareRho(), 0.5, 100, 3)
        starts = [(s.mu, s.sigma), (vec(mean(X; dims = 1)), cov(X)), (s.mu, 2 .* s.sigma),
                  (zeros(3), Matrix(1.0I, 3, 3))]
        refined = [POS.s_isteps(BisquareRho(), X, mu, S, false, kb..., 2, 1000,
                                DropDegenerateStart()) for (mu, S) in starts]
        order = sortperm([r[3] for r in refined])[1:2]
        @test all(runs[j][1] == refined[i][1] && runs[j][2] == refined[i][2]
                  for (j, i) in enumerate(order))
        # A search of the user calls the I-steps from its `s_refine`, so they are public, as
        # `s_refine` is (ruling f of #2630).
        @test Base.ispublic(PortfolioOptimisers, :s_isteps)
        @test Base.ispublic(PortfolioOptimisers, :s_refine)
        # A given seed draws from a copy of the generator, so the field does not change.
        # With `seed = nothing`, the search draws from the generator itself.
        a = FastS(; rng = StableRNG(5), seed = 1)
        r0 = copy(a.rng)
        StatsAPI.fit(SCovariance(; alg = a), X)
        @test a.rng == r0
        a = FastS(; rng = StableRNG(5))
        @test cov(SCovariance(; alg = a), X) ≈ s.sigma rtol = 1e-6
        @test a.rng != StableRNG(5)
        # Many assets: the width of the Rocke rho is below one, and the M-scale of the fit
        # solves its equation, which the fixed-point step does not do from about 20 assets.
        Y, _, bad = s_outlier_sample(StableRNG(30), 500, 30, 25, 6)
        rk = StatsAPI.fit(SCovariance(; rho = RockeRho()), Y)
        gy, by = POS.s_tuning(RockeRho(), 0.5, 500, 30)
        @test gy < 1
        sy, dy = POS.m_scale(RockeRho(), rk.d2, gy, by, median(rk.d2), 1000)
        @test dy
        @test mean(t -> POS.srho(RockeRho(), t / sy, gy), rk.d2) ≈ by atol = 1e-12
        @test POS.m_scale(RockeRho(), rk.d2, gy, by, 10 * sy, 1000)[1] ≈ sy rtol = 1e-12
        @test all(rk.outliers[bad])
        @test (@inferred POS.srho(RockeRho(), 1.0f0, gy)) isa Float64
        @test (@inferred POS.srho_weight(RockeRho(), 1.0f0, gy)) isa Float64
        @test (@inferred POS.m_scale(RockeRho(), Float32[1, 2, 3], 0.5, 0.4, 1.0f0, 1000)) isa
              Tuple{Float64, Bool}
        # A width of zero gives no observation a weight, so the fit refuses it.
        @test_throws DomainError POS.s_tuning(RockeRho(; arp = 0.5), 0.5, 100, 3)
        @test_throws DomainError StatsAPI.fit(SCovariance(; rho = RockeRho(; arp = 0.45)),
                                              X)
        @test POS.s_tuning(RockeRho(; arp = 0.39), 0.5, 100, 3)[1] > 0
        # The start estimator of `RobustStartS` takes the views and the weights.
        T = [2.0 0.1 0.0; 0.1 1.0 0.0; 0.0 0.0 0.5]
        ce = SCovariance(;
                         alg = RobustStartS(;
                                            ce = MinimumCovarianceDeterminant(;
                                                                              me = SimpleExpectedReturns(),
                                                                              shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                                          target = T),
                                                                              ssc = nothing)))
        @test size(POS.port_opt_view(ce, [1, 3]).alg.ce.shr.target) == (2, 2)
        w = POS.StatsBase.Weights(fill(1.0, 100))
        @test POS.factory(ce, w).alg.ce.me.w === w
        # A rho of a user that defines no `s_consistency` takes the factor one, as in v0.34.15.
        rb = StatsAPI.fit(SCovariance(), X)
        ru = StatsAPI.fit(SCovariance(; rho = UserBisquareRho()), X)
        @test ru.mu == rb.mu
        @test ru.sigma == rb.sigma
        @test ru.d2 == rb.d2
        @test POS.s_consistency(UserBisquareRho(), rb.d2, 3) === 1.0
        @test_throws DomainError RockeRho(; arp = 1)
        @test_throws DomainError FastS(; n_starts = 0)
        @test_throws DomainError FastS(; n_starts = 3, n_best = 5)
    end
    @testset "The right side of the bisquare rho (#2628)" begin
        @test BisquareRho().rhs isa FiniteSampleRightSide
        @test BisquareRho(AsymptoticRightSide()).rhs isa AsymptoticRightSide
        @test POS.s_right_side(FiniteSampleRightSide(), 0.5, 100, 3) ≈ 0.485
        @test POS.s_right_side(AsymptoticRightSide(), 0.5, 100, 3) == 0.5
        @test POS.s_right_side(FiniteSampleRightSide(), 0.25, 8, 2) == 0.1875
        @test_throws DomainError POS.s_right_side(FiniteSampleRightSide(), 0.5, 3, 3)
        @test (@inferred POS.s_tuning(BisquareRho(), 0.5, 100, 3)) isa
              Tuple{Float64, Float64}
        # The Rocke rho takes the same right side.
        @test POS.s_tuning(RockeRho(), 0.5, 40, 6)[2] ==
              POS.s_tuning(BisquareRho(), 0.5, 40, 6)[2]
        # `AsymptoticRightSide` is the tuning of v0.34.x, bit for bit.
        old = SCovariance(; rho = OldBisquareRho())
        for (ce, ref) in ((asy, old), (MMCovariance(; s = asy), MMCovariance(; s = old)),
                          (SCovariance(; rho = asy.rho, alg = FastS(; seed = 3)),
                           SCovariance(; rho = OldBisquareRho(), alg = FastS(; seed = 3))))
            for Y in (X, s_parity_sample(5, 9, 5, 0))
                a = StatsAPI.fit(ce, Y)
                r = StatsAPI.fit(ref, Y)
                @test a.mu == r.mu
                @test a.sigma == r.sigma
                @test a.w == r.w
            end
        end
        @test cov(SCovariance(), X) != cov(asy, X)
        # The default is the old rule at the breakdown point `b`, the form of the call
        # `CovSest(bdp = (n - p)/(2n))`.
        Z = s_parity_sample(4, 40, 6, 3)
        b6 = POS.s_tuning(BisquareRho(), 0.5, 40, 6)[2]
        @test b6 ≈ 0.5 * (1 - 6 / 40)
        @test cov(SCovariance(), Z) == cov(SCovariance(; rho = asy.rho, bdp = b6), Z)
        # 15 observations of 10 assets, p < n < 2p. Under `b = bdp`, the minimum need not
        # exist, and more starts find a smaller determinant. Under the default, more starts
        # find the same estimate.
        Y = s_parity_sample(201, 15, 10, 0)
        fs(rho, k) = SCovariance(; rho = rho, alg = FastS(; n_starts = k, seed = 1))
        s20 = cov(fs(BisquareRho(), 20), Y)
        @test cov(fs(BisquareRho(), 200), Y) ≈ s20 rtol = 1e-6
        @test cov(SCovariance(), Y) ≈ s20 rtol = 1e-6
        @test logdet(cov(fs(asy.rho, 200), Y)) < logdet(cov(fs(asy.rho, 20), Y)) - 1
        # The mean rho of the default fit is the right side `0.5 (1 - 10/15)`.
        r = StatsAPI.fit(SCovariance(), Y)
        c2, b = POS.s_tuning(BisquareRho(), 0.5, 15, 10)
        @test b ≈ 1 / 6
        @test mean(t -> POS.srho(BisquareRho(), t, c2), r.d2) ≈ b
        # The window of p + 1 observations, which `rrcov` refuses, has an estimate.
        r = StatsAPI.fit(SCovariance(), s_parity_sample(3, 4, 3, 0))
        @test all(isfinite, r.sigma)
        @test isposdef(r.sigma)
    end
    @testset "The Rocke rho over a short window (#2619)" begin
        # The Rocke rho gives the weight zero outside a band about the typical distance, so on
        # a short window the I-steps from a start can keep no more than p observations. That
        # start is degenerate. The default rule gives it the M-scale Inf, and the search keeps
        # the others.
        rocke = SCovariance(; rho = RockeRho())
        @test rocke.degenerate === DropDegenerateStart()
        X11 = randn(StableRNG(5111), 11, 5) ./ 100
        k, b = POS.s_tuning(RockeRho(), 0.5, 11, 5)
        starts = POS.s_starts(DetS(), X11, nothing, 8)
        scales = [POS.s_isteps(RockeRho(), X11, mu, S, false, k, b, 1000, 1000,
                               DropDegenerateStart())[3] for (mu, S) in starts]
        @test count(isinf, scales) == 3
        @test all(isfinite, filter(!isinf, scales))
        for ce in (rocke, MMCovariance(; s = rocke))
            @test isposdef(@test_logs cov(ce, X11))
        end
        # `nothing` skips the rule: the search raises at the first degenerate start, also
        # when other starts fit, and through the S estimate of an MM fit.
        bare = SCovariance(; rho = RockeRho(), degenerate = nothing)
        for ce in (bare, MMCovariance(; s = bare),
                   SCovariance(; rho = RockeRho(), degenerate = nothing, alg = FastS(; seed = 1)))
            @test_throws "Use `degenerate = DropDegenerateStart()`" cov(ce, X11)
        end
        @test_throws SingularFitError POS.s_isteps(RockeRho(), X11,
                                                   starts[findfirst(isinf, scales)]...,
                                                   false, k, b, 1000, 1000, nothing)
        # The refinement of `FastS` reads the rule too: 13 of its 20 starts are degenerate
        # within `n_refine` I-steps, so `nothing` raises there, and the default drops them.
        fs = FastS(; seed = 1)
        fstarts = POS.s_starts(fs, X11, nothing, 8)
        @test_throws "Use `degenerate = DropDegenerateStart()`" POS.s_refine(fs, RockeRho(),
                                                                             X11, fstarts,
                                                                             false, k, b,
                                                                             1000, nothing)
        kept = POS.s_refine(fs, RockeRho(), X11, fstarts, false, k, b, 1000,
                            DropDegenerateStart())
        @test length(kept) == fs.n_best
        # A rule of the user is read at each degenerate start, the 3 of `DetS`.
        own = CountingDegenerateStart(Ref(0))
        @test (@test_logs cov(SCovariance(; rho = RockeRho(), degenerate = own), X11)) ==
              cov(rocke, X11)
        @test own.count[] == 3
        # A window with no degenerate start gives the same fit under both readings.
        Y = randn(StableRNG(3), 60, 3)
        @test cov(bare, Y) == cov(rocke, Y)
        # The positional constructor takes the rule after the search.
        @test SCovariance(nothing, RockeRho(), 0.5, DetS(), nothing, 1000, 1000, 0.975,
                          nothing).degenerate === nothing
        # When the search drops every start, the fit names the cause and the rho that avoids it.
        # On this window, every start of `DetS` is degenerate, and a start of `FastS` is not.
        X7 = randn(StableRNG(5072), 7, 5) ./ 100
        for ce in (rocke, MMCovariance(; s = rocke))
            @test_throws "Use `BisquareRho`" cov(ce, X7)
        end
        @test isposdef(@test_logs cov(SCovariance(; rho = RockeRho(),
                                                  alg = FastS(; seed = 1)), X7))
        @test isposdef(cov(SCovariance(), X7))
    end
    @testset "The I-steps of the Rocke rho lower the M-scale (#2729)" begin
        # Heavy-tailed returns of 20 assets, with bad days. Before #2729, the whole I-steps of
        # the Rocke rho settled on a cycle of period two from each start of `DetS`, so the M-scale
        # rose at every other step and the fit warned. The step is now halved until the M-scale
        # does not rise, and each start reaches a fixed point.
        rng = StableRNG(1)
        n, p = 252, 20
        A = randn(rng, p, p) ./ sqrt(p)
        Z = randn(rng, n, p) ./ sqrt.(sum(abs2, randn(rng, n, 3); dims = 2) ./ 3)
        Xt = Z * (A + I) .* 0.01
        Xt[20:20:240, 1:2:p] .+= 0.08
        Xt[20:20:240, 2:2:p] .-= 0.08
        rho = RockeRho()
        k, b = POS.s_tuning(rho, 0.5, n, p)
        tol = sqrt(eps())
        starts = POS.s_starts(DetS(), Xt, nothing, div(n + p + 1, 2))
        for (mu, S) in starts
            scales = [POS.s_isteps(rho, Xt, mu, S, false, k, b, j, 1000,
                                   DropDegenerateStart())[3] for j in 1:30]
            # The step at which the I-steps converge is taken with no comparison, so the last bits
            # of the BLAS kernel can raise the M-scale there: by 20 `eps` with the kernel `Haswell`.
            # The whole steps rise by 4 % or more.
            @test all(<=(tol), diff(scales) ./ scales[1:(end - 1)])
            m, V, s, done = POS.s_isteps(rho, Xt, mu, S, false, k, b, 1000, 1000,
                                         DropDegenerateStart())
            @test done
            # One more I-step does not move the estimate.
            w = POS.srho_weight.(Ref(rho), POS.squared_distances(Xt, m, V) ./ s, k)
            @test srel(POS.weighted_shape(Xt, w, m, false)[2], V) < 1e-6
        end
        r = @test_logs StatsAPI.fit(SCovariance(; rho = rho), Xt)
        @test all(r.outliers[20:20:240])
        # A step against the I-step raises the M-scale at first order, so no halved step lowers
        # it, and the method of the Rocke rho returns `nothing`. The method of a concave rho takes
        # the whole step.
        m, V, s = POS.s_isteps(rho, Xt, starts[1]..., false, k, b, 5, 1000,
                               DropDegenerateStart())
        w = POS.srho_weight.(Ref(rho), POS.squared_distances(Xt, m, V) ./ s, k)
        mun, Vn = POS.weighted_shape(Xt, w, m, false)
        Vt = 2 * V - Vn
        up = (2 * m - mun, POS.unit_determinant!(Vt, POS.scatter_cholesky(Vt, size(Xt, 1))))
        @test isnothing(POS.s_descent_step(rho, Xt, (m, V, s), up, k, b, 1000, false, tol))
        @test POS.s_descent_step(rho, Xt, (m, V, s), (mun, Vn), k, b, 1000, false, tol)[4] <
              s
        # The M-scale of a halved step reads the count too: the half of a far move of the location
        # divides its M-scale by about four, so the first halving of the start does not reach it.
        far = (m .+ 100 * sqrt(s), V)
        sf = 0.9 * POS.m_scale(rho, POS.squared_distances(Xt, far...), k, b, s, 1000)[1]
        few = POS.s_descent_step(rho, Xt, (m, V, sf), far, k, b, 1, false, tol)
        all_steps = POS.s_descent_step(rho, Xt, (m, V, sf), far, k, b, 1000, false, tol)
        @test few[4:5] == (sf / 2, false)
        @test all_steps[4] < sf / 2
        @test all_steps[5]
        kb = POS.s_tuning(BisquareRho(), 0.5, n, p)
        @test POS.s_descent_step(BisquareRho(), Xt, (m, V, s), up, kb..., 1000, false, tol)[2] ===
              up[2]
    end
    @testset "Refusals" begin
        @test_throws DomainError SCovariance(; bdp = 0.6)
        @test_throws DomainError SCovariance(; bdp = 0)
        @test_throws DomainError SCovariance(; q = 1)
        @test_throws DomainError MMCovariance(; q = 0)
        # An `Online` wrapper reads the `cache` of the MM estimator, never the one of `s`.
        @test_throws ArgumentError MMCovariance(;
                                                s = POS.update_online_estimator(Online(SCovariance())))
        @test_throws DomainError BisquareReweighting(; eff = 1)
        @test_throws ArgumentError MinimumCovarianceDeterminant(;
                                                                shr = MinimumCovarianceDeterminantShrinkage(),
                                                                ssc = nothing,
                                                                rw = BisquareReweighting())
        # The start subsets of h = (n + p + 1) ÷ 2 rows need h > p.
        @test_throws DomainError StatsAPI.fit(SCovariance(), randn(StableRNG(1), 3, 3))
        @test_throws DomainError StatsAPI.fit(MMCovariance(), randn(StableRNG(1), 3, 3))
        # About a fixed centre they need h >= p and h <= n, so n >= p (#2672). At n = p the
        # right side of `FiniteSampleRightSide` binds, and a prior reads it too.
        med = MedianExpectedReturns()
        asy_rho = BisquareRho(; rhs = AsymptoticRightSide())
        W = randn(StableRNG(3), 7, 6)
        @test occursin("the size h of a start subset = 6 and p = 6",
                       POS.s_rows_message(6, 6, nothing))
        @test isnothing(POS.s_rows_message(7, 6, nothing))
        @test isnothing(POS.s_rows_message(6, 6, true))
        @test occursin("needs the number of observations to be at least p, got the number of observations = 5 and p = 6",
                       POS.s_rows_message(5, 6, true))
        @test_throws "start subset = 6 and p = 6" cov(SCovariance(; rho = asy_rho),
                                                      W[1:6, :])
        @test isposdef(cov(SCovariance(; rho = asy_rho), W))
        @test isposdef(cov(SCovariance(; rho = asy_rho, me = med), W[1:6, :]))
        @test isposdef(cov(SCovariance(; rho = asy_rho), W[1:6, :];
                           mean = vec(median(W[1:6, :]; dims = 1))))
        @test isposdef(cov(MMCovariance(; s = SCovariance(; rho = asy_rho, me = med)),
                           W[1:6, :]))
        @test_throws "observations = 5 and p = 6" cov(SCovariance(; rho = asy_rho,
                                                                  me = med), W[1:5, :])
        rhs_cause = "the right side bdp * (1 - p/n) of the M-scale is positive only"
        @test_throws rhs_cause cov(SCovariance(; me = med), W[1:6, :])
        @test isnothing(POS.s_right_side_message(asy_rho, 6, 6))
        # A rho of a user states no rule, and keeps the refusal at n = p of the previous release.
        @test startswith(POS.s_right_side_message(UserBisquareRho(), 6, 6), rhs_cause)
        @test startswith(POS.fit_rows_message(SCovariance(; rho = UserBisquareRho(),
                                                          me = med), W[1:6, :]), rhs_cause)
        @test isnothing(POS.s_right_side_message(FiniteSampleRightSide(), 7, 6))
        for ce in (SCovariance(; me = med), SCovariance(; rho = RockeRho(), me = med),
                   MMCovariance(; s = SCovariance(; me = med)))
            @test startswith(POS.fit_rows_message(ce, W[1:6, :]), rhs_cause)
        end
        for (ce, n, refused) in ((SCovariance(; rho = asy_rho), 6, true),
                                 (SCovariance(; rho = asy_rho), 7, false),
                                 (SCovariance(; rho = asy_rho, me = med), 6, false),
                                 (SCovariance(; rho = asy_rho, me = med), 5, true),
                                 (SCovariance(; me = med), 6, true))
            @test isnothing(POS.fit_rows_message(ce, W[1:n, :])) == !refused
            pr = if refused
                @test_logs((:warn, r"prices no asset of the window"), match_mode = :any,
                           prior(EmpiricalPrior(; ce = ce), W[1:n, :]))
            else
                prior(EmpiricalPrior(; ce = ce), W[1:n, :])
            end
            @test POS.prices_no_asset(pr) == refused
        end
        # The S estimate fits its start with the `mean` keyword at its centre, so a prior reads
        # the limit of the start with that centre (#2672). An MCD start about a fixed centre
        # fits n = p and refuses n = p - 1, an MM start reads the limit of its S estimate, and
        # a Tyler start reads the intensity bound of a fixed centre.
        mcd_start = RobustStartS(; ce = MinimumCovarianceDeterminant(; ssc = nothing))
        tyler_start = RobustStartS(;
                                   ce = TylerCovariance(;
                                                        shr = TylerShrinkage(;
                                                                             form = PenalisedShrinkage(),
                                                                             intensity = 0.1)))
        mm_start = RobustStartS(; ce = MMCovariance(; s = SCovariance(; rho = asy_rho)))
        for alg in (mcd_start, mm_start)
            sfix = SCovariance(; rho = asy_rho, me = med, alg = alg)
            @test isnothing(POS.fit_rows_message(sfix, W[1:6, :]))
            spr = prior(EmpiricalPrior(; ce = sfix), W[1:6, :])
            @test !POS.prices_no_asset(spr)
            @test all(isfinite, spr.sigma)
            @test isposdef(cov(sfix, W[1:6, :]))
            # The MM wrapper reads the same limit through its S estimate.
            @test isnothing(POS.fit_rows_message(MMCovariance(; s = sfix), W[1:6, :]))
        end
        @test isnothing(POS.s_start_rows_message(mcd_start, W[1:6, :], nothing, nothing,
                                                 true))
        # A joint location passes no centre, so the start reads its own limit.
        @test occursin("observations = 6 and p = 6",
                       POS.s_start_rows_message(mcd_start, W[1:6, :], nothing, nothing,
                                                nothing))
        @test isnothing(POS.s_start_rows_message(DetS(), W[1:6, :], nothing, nothing, true))
        # A fixed centre in the affine hull of the window, such as the sample mean, gives a
        # scatter of rank n - 1, so the S estimate, its start and the MM estimate read n > p
        # about it, as about a free centre (#2672).
        ser = SimpleExpectedReturns()
        sser = SCovariance(; rho = asy_rho, me = ser)
        hull_cause = "the number of observations to be larger than p, got the number of observations = 6 and p = 6"
        @test occursin(hull_cause, POS.s_rows_message(6, 6, false))
        # `off_hull` has three states: `nothing` is no given centre, `false` a given centre in
        # the hull, and `true` a given centre off it (ruling J-R3 j1 of #2673). Each state
        # gives its own message at n = p.
        @testset "off_hull is a tri-state" begin
            free = POS.s_rows_message(6, 6, nothing)
            inhull = POS.s_rows_message(6, 6, false)
            offhull = POS.s_rows_message(6, 6, true)
            @test occursin("the size h of a start subset = 6 and p = 6", free)
            @test occursin(hull_cause, inhull)
            @test isnothing(offhull)
            @test free != inhull
            # The shrunk MCD with intensity zero reads `nothing` and `false` apart: a given
            # centre lies off the hull of a proper subset.
            zshr = MinimumCovarianceDeterminantShrinkage(; intensity = 0)
            @test !isnothing(POS.mcd_rows_message(zshr, 0.5, 14, 8, nothing))
            @test isnothing(POS.mcd_rows_message(zshr, 0.5, 14, 8, false))
            @test isnothing(POS.mcd_rows_message(zshr, 0.5, 14, 8, true))
            # The centre of the estimator gives the state.
            @test isnothing(POS.centre_off_hull(nothing, nothing))
            @test POS.centre_off_hull(SimpleExpectedReturns(), nothing) === false
            @test POS.centre_off_hull(MedianExpectedReturns(), nothing) === true
            @test POS.centre_off_hull(nothing, zeros(6)) === true
        end
        for ce in (sser, MMCovariance(; s = sser),
                   SCovariance(; rho = asy_rho, me = ser, alg = mcd_start))
            @test_throws DomainError cov(ce, W[1:6, :])
            @test_throws hull_cause cov(ce, W[1:6, :])
            @test occursin(hull_cause, POS.fit_rows_message(ce, W[1:6, :]))
            @test isposdef(cov(ce, W))
        end
        @test occursin(hull_cause,
                       POS.s_start_rows_message(mcd_start, W[1:6, :], nothing, nothing,
                                                false))
        @test occursin(hull_cause,
                       POS.fixed_centre_rows_message(MMCovariance(;
                                                                  s = SCovariance(;
                                                                                  rho = asy_rho)),
                                                     W[1:6, :], nothing, nothing, false))
        # A `Covariance` fits an S estimate at its own centre.
        @test_throws hull_cause cov(Covariance(; ce = SCovariance(; rho = asy_rho)),
                                    W[1:6, :])
        smed = Covariance(; me = med, ce = SCovariance(; rho = asy_rho))
        @test isnothing(POS.fit_rows_message(smed, W[1:6, :]))
        @test isposdef(cov(smed, W[1:6, :]))
        # An estimator with no limit of the rows gives no cause. The limit of a Tyler fit with
        # no shrinkage reads the centre: its joint location needs one observation more (#2994).
        @test isnothing(POS.fixed_centre_rows_message(Covariance(), W[1:6, :], nothing,
                                                      nothing, true))
        tyler_rows(k) = POS.fixed_centre_rows_message(TylerCovariance(), W[1:k, :], nothing,
                                                      nothing, true)
        @test occursin("larger than p, got", tyler_rows(6))
        @test isnothing(tyler_rows(7))
        for k in (6, 7)
            @test occursin("larger than p + 1, got",
                           POS.fit_rows_message(TylerCovariance(), W[1:k, :]))
        end
        # The Tyler start fits about the centre that the S estimate passes, at an intensity
        # below the bound of its joint fit. The S search from it can still fail on the values.
        @test occursin("`PenalisedShrinkage` needs an intensity above",
                       POS.fit_rows_message(tyler_start.ce, W[1:6, :]))
        @test isnothing(POS.fit_rows_message(SCovariance(; rho = asy_rho, me = med,
                                                         alg = tyler_start), W[1:6, :]))
        @test isposdef(cov(tyler_start.ce, W[1:6, :];
                           mean = vec(median(W[1:6, :]; dims = 1))))
        smcd = SCovariance(; rho = asy_rho, me = med, alg = mcd_start)
        @test_throws "observations = 5 and p = 6" cov(smcd, W[1:5, :])
        spr = @test_logs((:warn,
                          r"prices no asset of the window.*observations = 5 and p = 6"),
                         match_mode = :any, prior(EmpiricalPrior(; ce = smcd), W[1:5, :]))
        @test POS.prices_no_asset(spr)
        Z = randn(StableRNG(2), 40, 3)
        Z[:, 2] .= 1
        @test_throws SingularFitError StatsAPI.fit(SCovariance(), Z)
        S0 = zeros(2, 2)
        @test_throws SingularFitError POS.unit_determinant!(S0, POS.scatter_cholesky(S0, 2))
        Y = copy(X)
        Y[1, 1] = NaN
        @test_throws POS.IsNonFiniteError StatsAPI.fit(SCovariance(), Y)
    end
end
