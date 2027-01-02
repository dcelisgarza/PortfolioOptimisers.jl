#=
A factor prior whose factor prior has a horizon gives the moments of the assets over that horizon
(#3249).

The horizon reached the factor moments alone. The intercept and the residual covariance of the
regression stayed over one period, so the lift added a one-period block to moments over `h`
periods, and the residual share of a variance went to zero as `h` grew.

The default `CompoundedHorizonLift` lifts over one period and compounds the asset moments. The
opt-in `ScaledHorizonLift` multiplies the intercept and the residual block by `h`. The tests check
the exact rule against the closed form of independent periods, which this file writes out itself,
and against simulated paths. They check that a prior with no horizon keeps its bits.
=#
using PortfolioOptimisers, LinearAlgebra, StableRNGs, Statistics, Random, Test, Clarabel
include(joinpath(@__DIR__, "test06c_setup.jl"))
const PO = PortfolioOptimisers
const PHT, PHK, PHN = 1500, 3, 8

# The moments of the product of `h` independent gross returns with these one-period moments,
# written with powers. For independent periods it holds for every law of the returns.
function ph_compound(mu, sigma, h)
    g = 1 .+ mu
    G = g * g'
    return g .^ h .- 1, (sigma .+ G) .^ h .- G .^ h
end
# The one-period moments that compound to these.
function ph_root(mu, sigma, h)
    return ph_compound(mu, sigma, 1 / h)
end
function ph_residual(rr::Regression)
    d = PO.idiosyncratic_variances(rr)
    return Matrix(Diagonal(d))
end
function ph_residual(rr)
    return rr.esigma isa AbstractVector ? Matrix(Diagonal(rr.esigma)) : rr.esigma
end
function ph_rel(a, b)
    return norm(a - b) / norm(b)
end

const ph_rng = StableRNG(1)
const PHF = 0.0003 .+ 0.008 .* randn(ph_rng, PHT, PHK)
const PHB = 0.3 .+ 0.5 .* rand(ph_rng, PHN, PHK)
const PHX = PHF * PHB' .+ 0.012 .* randn(ph_rng, PHT, PHN)
const ph_nx = ["A$i" for i in 1:PHN]
const ph_nf = ["F$i" for i in 1:PHK]
const ph_sets = UniverseSets(; dict = Dict("nx" => ph_nx, "nf" => ph_nf))
const PH_RULES = (CompoundedHorizonLift(), ScaledHorizonLift())

ph_emp(h) = EmpiricalPrior(; horizon = h)
# A view describes one period, so no horizon changes it.
const PH_VIEW = LinearConstraintEstimator(; val = ["F1 == 0.0004"])
const PH_AVIEW = LinearConstraintEstimator(; val = ["A1 == 0.0005"])
ph_fp(h; k...) = FactorPrior(; pe = ph_emp(h), k...)
function ph_fbl(h; k...)
    return FactorBlackLittermanPrior(; pe = ph_emp(h), sets = ph_sets, views = PH_VIEW,
                                     k...)
end
function ph_bbl(h; horizon_lift = CompoundedHorizonLift(), k...)
    return BayesianBlackLittermanPrior(; pe = ph_fp(h; horizon_lift = horizon_lift),
                                       sets = ph_sets, views = PH_VIEW,
                                       horizon_lift = horizon_lift, k...)
end
function ph_aug(h; k...)
    return AugmentedBlackLittermanPrior(; a_pe = ph_emp(h), f_pe = ph_emp(h),
                                        sets = ph_sets, a_views = PH_AVIEW,
                                        f_views = PH_VIEW, k...)
end
const PH_PRIORS = (ph_fp, ph_fbl, ph_bbl, ph_aug)

# A prior result of a caller, with no field that the library names.
struct PHOwnPrior <: PO.AbstractPriorResult end
# A regression of a caller that cannot fit the window.
struct PHNoFit <: PO.AbstractTimeSeriesRegressionEstimator end
function PO.regression(::PHNoFit, ::PO.MatNum, ::PO.MatNum; kwargs...)
    return throw(PO.SingularFitError("PHNoFit"))
end
# A square-root algorithm of a caller that raises its own error on the asset covariance alone.
struct PHAssetRoot <: PO.AbstractMatrixSquareRootAlgorithm end
function PO.matrix_square_root(::PHAssetRoot, sigma::AbstractMatrix)
    return size(sigma, 1) == PHN ? error("PHAssetRoot") : cholesky(Symmetric(sigma)).U
end

# A Prior Result of a type that the library does not ship. The readers of a horizon take the
# property `horizon`, as they take `X`, `mu` and `w`.
struct PHPriorResult{T1, T2, T3} <: PO.AbstractPriorResult
    X::T1
    mu::T2
    w::Nothing
    horizon::T3
end

@testset "A result states its horizon" begin
    pr = prior(ph_emp(21), PHX)
    @test pr.horizon == 21
    @test isnothing(prior(EmpiricalPrior(), PHX).horizon)
    for f in PH_PRIORS
        p = prior(f(21), PHX, PHF)
        @test p.horizon == 21
        @test p.f_pr.horizon == 21
        q = prior(f(nothing), PHX, PHF)
        @test isnothing(q.horizon)
        @test fieldtype(typeof(q), :horizon) === Nothing
        @test isconcretetype(typeof(p))
    end
    # A view of the assets, and a patch of a field, keep the horizon.
    @test PO.port_opt_view(pr, 1:3).horizon == 21
    @test PO.forward_prior(pr; mu = 2 .* pr.mu).horizon == 21
    # A higher order prior reads the horizon of the prior that it wraps.
    @test prior(HighOrderPriorEstimator(; pe = ph_emp(21)), PHX).horizon == 21
    # The asset moments and the factor moments describe one horizon.
    f_pr = prior(ph_emp(21), PHF)
    rr = prior(ph_fp(21), PHX, PHF).rr
    lop(h) = LowOrderPrior(; X = PHX, mu = pr.mu, sigma = pr.sigma, rr = rr, f_pr = f_pr,
                           horizon = h)
    @test lop(21).horizon == 21
    @test_throws ArgumentError lop(nothing)
    @test_throws ArgumentError lop(5)
    for h in (0, -1, Inf)
        @test_throws DomainError LowOrderPrior(; X = PHX, mu = pr.mu, sigma = pr.sigma,
                                               horizon = h)
    end
end

@testset "With no horizon the rule changes no bit" begin
    for f in PH_PRIORS
        p, q = [prior(f(nothing; horizon_lift = hl), PHX, PHF) for hl in PH_RULES]
        @test isequal(p.mu, q.mu) && isequal(p.sigma, q.sigma) && isequal(p.chol, q.chol)
    end
    p = prior(ph_fp(nothing), PHX, PHF)
    @test p.mu == p.rr.M * p.f_pr.mu + p.rr.b
    @test p.sigma ≈ p.rr.M * p.f_pr.sigma * p.rr.M' + ph_residual(p.rr)
    # A horizon of `nothing` gives each kernel back its argument, and makes no array.
    mu, sigma = p.mu, p.sigma
    hl = CompoundedHorizonLift()
    @test PO.compounded_moments(mu, sigma, nothing) === (mu, sigma)
    @test PO.lift_residual(hl, nothing, sigma) === sigma
    @test PO.lift_residual(ScaledHorizonLift(), nothing, sigma) === sigma
    @test isnothing(PO.lift_residual(ScaledHorizonLift(), 5, nothing))
    @test PO.mean_error_scale(p) === sigma
    @test isnothing(PO.one_period_exponent(hl, nothing))
    @test isnothing(PO.horizon_exponent(hl, nothing))
    # An integer horizon gives a rational exponent, so the root of an integer power is exact.
    @test PO.one_period_exponent(hl, 21) === 1 // 21
    @test PO.one_period_exponent(hl, 0.5) === 2.0
    @test PO.horizon_exponent(hl, 21) === 21
    @test isnothing(PO.one_period_exponent(ScaledHorizonLift(), 21))
    @test isnothing(PO.horizon_exponent(ScaledHorizonLift(), 21))
end

@testset "One factor with known population moments" begin
    # One factor and one asset. The sample has the population moments exactly: the factor and
    # the residual are orthogonal, and each has the stated mean and the stated variance.
    T = 400
    Z = randn(StableRNG(7), T, 2)
    Z .-= mean(Z; dims = 1)
    Z = Z / cholesky(Symmetric(cov(Z))).U
    f = 0.0004 .+ 0.009 .* Z[:, 1:1]
    beta, alpha, s = 0.8, 0.0002, 0.011
    x = alpha .+ beta .* f .+ s .* Z[:, 2:2]
    for h in (21, 252)
        pr = prior(FactorPrior(; pe = ph_emp(h), re = StepwiseRegression()), x, f)
        # The factor moments are over one log-normal period, and the loadings, the intercept
        # and the residual variance are those of the population.
        fm, fv = ph_root(pr.f_pr.mu, pr.f_pr.sigma, h)
        @test isapprox(fm[1], 0.0004; atol = 1e-6)
        @test isapprox(fv[1], 0.009^2; rtol = 1e-2)
        @test pr.rr.M[1] ≈ beta
        @test pr.rr.b[1] ≈ alpha
        d = ph_residual(pr.rr)[1]
        @test isapprox(d, s^2; rtol = 1e-2)
        m1, v1 = alpha + beta * 0.0004, beta^2 * 0.009^2 + s^2
        m, v = ph_compound([m1], fill(v1, 1, 1), h)
        @test isapprox(pr.mu[1], m[1]; rtol = 1e-3)
        @test isapprox(pr.sigma[1], v[1]; rtol = 1e-2)
        # The residual share of the variance does not go to zero with the horizon.
        share = d / (beta^2 * fv[1] + d)
        sys = ph_compound([m1], fill(beta^2 * fv[1], 1, 1), h)[2][1]
        @test isapprox(1 - sys / pr.sigma[1], share; atol = 0.02)
    end
end

@testset "An asset that is the factor takes the moments of the factor" begin
    # Loading one, no intercept and no residual: the lift adds nothing, over any horizon.
    X = hcat(PHF[:, 1], PHX[:, 1])
    F = PHF[:, 1:1]
    for h in (21, 252)
        pr = prior(ph_fp(h), X, F)
        @test isapprox(pr.mu[1], pr.f_pr.mu[1]; rtol = 1e-10)
        @test isapprox(pr.sigma[1, 1], pr.f_pr.sigma[1, 1]; rtol = 1e-10)
    end
end

@testset "The exact lift against the closed form" begin
    for h in (21, 252, 2.5), (f, kw) in
                             ((ph_fp, (;)), (ph_fbl, (;)), (ph_fbl, (; l = 2.0)))

        pr = prior(f(h; kw...), PHX, PHF)
        fm, fS = ph_root(pr.f_pr.mu, pr.f_pr.sigma, h)
        M, D = pr.rr.M, ph_residual(pr.rr)
        mu1 = haskey(kw, :l) ? ph_root(pr.mu, pr.sigma, h)[1] : M * fm + pr.rr.b
        mu, sigma = ph_compound(mu1, M * fS * M' + D, h)
        @test isapprox(pr.mu, mu; rtol = 1e-9)
        @test isapprox(pr.sigma, sigma; rtol = 1e-9)
        if f === ph_fp
            # The empirical prior of the assets reads the same rows with no factor model.
            r = diag(pr.sigma) ./ diag(prior(ph_emp(h), PHX).sigma)
            @test all(x -> isapprox(x, 1; atol = 0.02), r)
        end
    end
    # A posterior adds the variance of the error of its mean. The error is the same number in
    # each period, so its share of the variance grows with the horizon.
    for h in (21, 252)
        for (f, g) in ((h -> prior(ph_fbl(h), PHX, PHF).f_pr, h -> prior(ph_emp(h), PHF)),
                       (h -> prior(ph_aug(h), PHX, PHF), h -> prior(ph_emp(h), PHX)))
            # The variance of a gross return in units of its squared mean.
            v(p) = diag(p.sigma) ./ (1 .+ p.mu) .^ 2
            e(h) = v(f(h)) ./ v(g(h)) .- 1
            @test all(x -> x > 0, e(1))
            @test isapprox(e(h), h .* e(1); rtol = 0.1)
        end
        # The Bayesian posterior holds the covariance of the prior and of the views, over one
        # period, so its ratio to the one-period answer does not depend on the horizon.
        r(h) = diag(prior(ph_bbl(h), PHX, PHF).sigma) ./ diag(prior(ph_emp(h), PHX).sigma)
        @test isapprox(r(h), r(1); rtol = 0.03)
    end
end

@testset "The exact lift against simulated paths" begin
    h = 21
    pr = prior(ph_fp(h), PHX, PHF)
    fm, fS = ph_root(pr.f_pr.mu, pr.f_pr.sigma, h)
    LF = cholesky(Symmetric(fS)).L
    d = sqrt.(diag(ph_residual(pr.rr)))
    rng = StableRNG(11)
    n = 40_000
    R = ones(PHN, n)
    for _ in 1:h
        R .*= 1 .+ pr.rr.b .+ pr.rr.M * (fm .+ LF * randn(rng, PHK, n)) .+
              d .* randn(rng, PHN, n)
    end
    R .-= 1
    @test maximum(abs, vec(mean(R; dims = 2)) - pr.mu) < 0.0015
    @test all(x -> isapprox(x, 1; atol = 0.03), diag(pr.sigma) ./ vec(var(R; dims = 2)))
    @test ph_rel(pr.sigma, cov(R; dims = 2)) < 0.03
end

@testset "The scaled lift multiplies the one-period blocks" begin
    h = 21
    hl = ScaledHorizonLift()
    pr = prior(ph_fp(h; horizon_lift = hl), PHX, PHF)
    M = pr.rr.M
    @test pr.mu ≈ M * pr.f_pr.mu + h * pr.rr.b
    @test pr.sigma ≈ M * pr.f_pr.sigma * M' + h * ph_residual(pr.rr)
    # The block of the regression stays over one period.
    q = prior(ph_fp(nothing), PHX, PHF)
    @test pr.rr.b == q.rr.b
    @test pr.rr.esigma == q.rr.esigma
    pr = prior(ph_fbl(h; horizon_lift = hl), PHX, PHF)
    @test pr.mu ≈ M * pr.f_pr.mu + h * pr.rr.b
    @test pr.sigma ≈ M * pr.f_pr.sigma * M' + h * ph_residual(pr.rr)
    pr = prior(ph_bbl(h; horizon_lift = hl), PHX, PHF)
    @test pr.mu ≈ M * pr.f_pr.mu + h * pr.rr.b
    @test pr.horizon == h
    # The two rules agree to first order, over one period and over a month.
    for f in (PH_PRIORS..., (h; k...) -> ph_aug(h; l = 2.0, k...),
              (h; k...) -> ph_fbl(h; l = 2.0, k...))
        a = prior(f(5; horizon_lift = PH_RULES[1]), PHX, PHF)
        b = prior(f(5; horizon_lift = PH_RULES[2]), PHX, PHF)
        @test maximum(abs, a.mu - b.mu) < 1e-4
        @test ph_rel(a.sigma, b.sigma) < 0.02
    end
end

@testset "The covariance and its square root agree" begin
    for f in (ph_fp, ph_fbl), h in (nothing, 21, 252), hl in PH_RULES
        pr = prior(f(h; horizon_lift = hl), PHX, PHF)
        @test pr.chol' * pr.chol ≈ pr.sigma
        # With no residual block the root is the root of the systematic part.
        pr = prior(f(h; horizon_lift = hl, rsd = false), PHX, PHF)
        if !isnothing(pr.chol)
            @test isapprox(pr.chol' * pr.chol, pr.sigma; rtol = 1e-6)
        end
    end
end

@testset "A horizon needs no repair of the covariance" begin
    # `M * S * M'` is symmetric to rounding alone, and no repair hides it here. The square
    # root of the compounded covariance refused it, so each horizon gave the `NaN` estimate.
    mp = MatrixProcessing(; pdm = nothing)
    for rsd in (true, false), h in (21, 252)
        pr = prior(ph_fp(h; mp = mp, rsd = rsd), PHX, PHF)
        @test all(isfinite, pr.mu) && issymmetric(pr.sigma)
        @test isapprox(transpose(pr.chol) * pr.chol, pr.sigma; rtol = 1e-8)
        q = prior(ph_fp(h; rsd = rsd), PHX, PHF)
        @test isapprox(pr.sigma, q.sigma; rtol = 1e-8)
    end
    # One factor and no residual block give a covariance of rank one. An integer horizon keeps
    # it positive semidefinite, so it has a square root, as it has with no horizon. A power of
    # the rounded product of the gross returns gave an eigenvalue below the tolerance of the
    # square root from 252 periods on.
    for h in (nothing, 21, 252, 2520)
        pr = prior(ph_fp(h; mp = mp, rsd = false), PHX, PHF[:, 1:1])
        @test all(isfinite, pr.mu)
        @test isapprox(transpose(pr.chol) * pr.chol, pr.sigma; rtol = 1e-8)
    end
    # The rounding error of a compounded covariance does not grow with the horizon.
    rng = StableRNG(6)
    for N in (2, 3, 8), h in (2, 252, 25_200)
        worst = minimum(1:200) do _
            L = 0.01 .* randn(rng, N, 1)
            mu = 0.001 .* randn(rng, N)
            v = eigvals(Symmetric(PO.compounded_covariance(mu, mu, L * L', h)))
            return v[1] / v[end]
        end
        @test worst > -N * eps()
    end
end

@testset "A horizon outside the range of the numbers gives the `NaN` estimate" begin
    # The gross return to the power of the horizon is above `floatmax`. The empirical prior
    # gave `Inf` with no message, and a factor prior gave `NaN` in `chol` beside it.
    h = 10^7
    for (f, F) in ((ph_emp, nothing), (ph_fp, PHF), (ph_bbl, PHF), (ph_fbl, PHF))
        pr = @test_logs (:warn, r"over 10000000 periods is outside the range of `Float64`") match_mode = :any prior(f(h),
                                                                                                                    PHX,
                                                                                                                    F)
        @test all(isnan, pr.mu) && all(isnan, pr.sigma) && pr.horizon == h
    end
    # The online step gives the answer of the batch.
    pe = PO.partial_fit!(ph_emp(h), PHX)
    pr = prior(pe)
    @test all(isnan, pr.mu) && all(isnan, pr.sigma) && pr.horizon == h
    # The factor moments are finite here, and the moments of an asset with a loading of three
    # are not.
    f = PHF[:, 1:1]
    x = f * [3.0 2.0 1.0] .+ 0.001 .* randn(StableRNG(3), PHT, 3)
    h = 500_000
    @test all(isfinite, prior(ph_emp(h), f).sigma)
    pr = prior(ph_fp(h), x, f)
    @test all(isnan, pr.mu) && all(isnan, pr.sigma) && pr.horizon == h
    # A covariance of zero turns the overflow into `NaN`, and the check sees it.
    @test_throws PO.SingularFitError PO.horizon_moments([1.0, 0.0], [0.0 0.0; 0.0 1e-4],
                                                        700)
    @test_throws PO.SingularFitError PO.compounded_moments([1.0], fill(0.0, 1, 1), 900)
    # The symmetric part of a covariance near the largest number stays finite, and it has the
    # bits of half the sum elsewhere.
    mp = MatrixProcessing(; pdm = nothing)
    big = fill(0.9 * floatmax(), 1, 1)
    @test isapprox(PO.repaired_compounded_moments(1, mp, [0.0], big)[2], big; rtol = 1e-10)
    mu, sigma = [0.01, 0.02], [4e-4 1e-4; nextfloat(1e-4) 9e-4]
    s = PO.compounded_moments(mu, sigma, 21)[2]
    @test s != s'
    @test PO.repaired_compounded_moments(21, mp, mu, sigma)[2] == (s + s') / 2
    # An asset with no moment is not an overflow.
    mu, sigma = PO.horizon_moments([NaN, 1e-4], [1e-4 1e-5; 1e-5 1e-4], 21)
    @test isnan(mu[1]) && isfinite(mu[2]) && isfinite(sigma[2, 2])
end

@testset "A compounded covariance with no square root gives the `NaN` estimate" begin
    # With one factor and no residual block, the asset covariance has rank one. A fractional
    # horizon takes an elementwise power of it, which is not positive semidefinite. With no
    # repair, the smallest eigenvalue is far below the tolerance of the square root.
    f = PHF[:, 1:1]
    x = f * transpose(PHB[:, 1]) .+ 0.012 .* randn(StableRNG(3), PHT, PHN)
    pr = prior(ph_fp(0.5; rsd = false, mp = MatrixProcessing(; pdm = nothing)), x, f)
    @test all(isnan, pr.mu) && all(isnan, pr.sigma) && pr.horizon == 0.5
    q = prior(ph_fp(0.5; rsd = false), x, f)
    @test all(isfinite, q.mu) && all(isfinite, q.sigma) && q.horizon == 0.5
    # The Bayesian posterior takes the same power, and its `mp` repairs it too.
    sets = UniverseSets(; dict = Dict("nx" => ph_nx, "nf" => ["F1"]))
    bbl(pdm) = prior(BayesianBlackLittermanPrior(; pe = ph_fp(0.5; rsd = false),
                                                 mp = MatrixProcessing(; pdm = pdm),
                                                 sets = sets, views = PH_VIEW), x, f)
    low(p) = eigmin(Symmetric(p.sigma)) / eigmax(Symmetric(p.sigma))
    @test low(bbl(nothing)) < -PHN * eps()
    @test low(bbl(PositiveDefinite())) > -PHN * eps()
    # An error that is no `SingularFitError` is not the state of the data, so it surfaces.
    @test_throws "PHAssetRoot" prior(ph_fp(21; mtx_sqrt = PHAssetRoot()), PHX, PHF)
    @test all(isfinite, prior(ph_fp(nothing; mtx_sqrt = PHAssetRoot()), PHX, PHF).sigma)
end

@testset "The augmented prior refuses two horizons" begin
    pe = AugmentedBlackLittermanPrior(; a_pe = ph_emp(21), f_pe = ph_emp(5), sets = ph_sets,
                                      a_views = PH_AVIEW, f_views = PH_VIEW)
    @test_throws "horizon 21" prior(pe, PHX, PHF)
    pe = AugmentedBlackLittermanPrior(; a_pe = ph_emp(nothing), f_pe = ph_emp(5),
                                      sets = ph_sets, a_views = PH_AVIEW, f_views = PH_VIEW)
    @test_throws ArgumentError prior(pe, PHX, PHF)
    # The intercept reaches the equilibrium mean over one period.
    for h in (nothing, 21)
        p, q = prior(ph_aug(h; l = 2.0), PHX, PHF), prior(ph_aug(h), PHX, PHF)
        # The covariance of a compounded return grows with its gross return, so the two means
        # give two covariances over a horizon.
        g(x) = (1 .+ x.mu) * (1 .+ x.mu)'
        @test isapprox(p.sigma ./ g(p), q.sigma ./ g(q); rtol = isnothing(h) ? 0.005 : 0.01)
        @test all(isfinite, p.mu)
    end
    # A constant factor in a view moves the asset mean over the horizon.
    F0 = hcat(PHF, fill(0.0001, PHT))
    sets = UniverseSets(; dict = Dict("nx" => ph_nx, "nf" => [ph_nf; "F4"]))
    pe = AugmentedBlackLittermanPrior(; a_pe = ph_emp(21), f_pe = ph_emp(21), sets = sets,
                                      a_views = PH_AVIEW, f_views = PH_VIEW)
    @test isapprox(prior(pe, PHX, F0).mu, prior(ph_aug(21), PHX, PHF).mu; rtol = 1e-6)
    pe = PO.rebuild_struct(pe, (; view_period = HorizonViews()))
    q = prior(ph_aug(21; view_period = HorizonViews()), PHX, PHF)
    @test isapprox(prior(pe, PHX, F0).mu, q.mu; rtol = 1e-6)
end

@testset "Moments that do not compound are refused" begin
    @test_throws PO.SingularFitError PO.compounded_mean([0.01, -1.0], 5)
    @test_throws PO.SingularFitError PO.compounded_covariance([0.0], [0.0],
                                                              fill(-1.5, 1, 1), 5)
    # A `NaN` moment stays `NaN`.
    m, s = PO.compounded_moments([0.01, NaN], [1e-4 NaN; NaN NaN], 5)
    @test isfinite(m[1]) && isnan(m[2]) && isfinite(s[1]) && isnan(s[2, 2])
    # The two exponents are inverse to each other, and `Float32` data stay `Float32`.
    mu, sigma = [0.01, 0.02], [4e-4 1e-4; 1e-4 9e-4]
    a = PO.compounded_moments(PO.compounded_moments(mu, sigma, 21)..., 1 // 21)
    @test a[1] ≈ mu && a[2] ≈ sigma
    p32 = prior(ph_fp(21), Float32.(PHX), Float32.(PHF))
    @test eltype(p32.mu) == Float32 && eltype(p32.sigma) == Float32
    @test isapprox(p32.sigma, prior(ph_fp(21), PHX, PHF).sigma; rtol = 1e-2)
    # The lift refuses an asset moment that does not compound, and the prior gives the `NaN`
    # estimate. The mean of the first asset is near -1.5.
    X = copy(PHX)
    X[:, 1] .-= 1.5
    pr = @test_logs (:warn, r"loss of the whole investment") match_mode = :any prior(ph_fp(21),
                                                                                     X, PHF)
    @test all(isnan, pr.mu) && pr.horizon == 21
    # A view can state such a loss of a factor. A factor prior over these moments gives the
    # `NaN` estimate, and a solve runs its fallback chain.
    loss = LinearConstraintEstimator(; val = ["F1 == -3"])
    bl(vp) = BlackLittermanPrior(; pe = ph_emp(21), views = loss, views_conf = [1 - 1e-6],
                                 sets = UniverseSets(; dict = Dict("nx" => ph_nf)),
                                 view_period = vp)
    @test prior(bl(HorizonViews()), PHF).mu[1] < -1
    @test_throws PO.SingularFitError prior(bl(OnePeriodViews()), PHF)
    @test all(isnan, prior(FactorPrior(; pe = bl(HorizonViews())), PHX, PHF).mu)
    bbl(vp) = BayesianBlackLittermanPrior(; pe = ph_fp(21), sets = ph_sets, views = loss,
                                          views_conf = [1 - 1e-6], view_period = vp)
    for vp in (OnePeriodViews(), HorizonViews())
        @test_throws PO.SingularFitError prior(bbl(vp), PHX, PHF)
    end
    # The factor member gives the `NaN` estimate and names the cause.
    fbl = FactorBlackLittermanPrior(; pe = ph_emp(21), sets = ph_sets, views = loss,
                                    views_conf = [1 - 1e-6])
    pr = @test_logs (:warn, r"loss of the whole investment") match_mode = :any prior(fbl,
                                                                                     PHX,
                                                                                     PHF)
    @test all(isnan, pr.mu) && pr.horizon == 21
    # A factor prior over the horizon that has no image over one period does the same.
    fbl = FactorBlackLittermanPrior(; pe = bl(HorizonViews()), sets = ph_sets,
                                    views = PH_VIEW)
    pr = @test_logs (:warn, r"loss of the whole investment") match_mode = :any prior(fbl,
                                                                                     PHX,
                                                                                     PHF)
    @test all(isnan, pr.mu) && pr.horizon == 21
    rd = ReturnsResult(; nx = ph_nx, X = PHX, nf = ph_nf, F = PHF)
    for pe in
        (FactorPrior(; pe = bl(HorizonViews())), FactorPrior(; pe = bl(OnePeriodViews())),
         bbl(OnePeriodViews()))
        res = optimise(InverseVolatility(; pe = pe, fb = EqualWeighted()), rd)
        @test res.w ≈ fill(1 / PHN, PHN)
    end
end

@testset "The target of a moment measure describes one period" begin
    # The returns that the target centres describe one period. The mean over the horizon put
    # each return below the target, so the measure priced the target and not the dispersion.
    w = fill(1 / PHN, PHN)
    pr0 = prior(ph_emp(nothing), PHX)
    for r in (LowOrderMoment(), LowOrderMoment(; moment = MeanAbsoluteDeviation()),
              HighOrderMoment(), ThirdCentralMoment(),
              ThirdCentralMoment(; ve = SimpleVariance()))
        q = PO.factory(r, pr0)
        @test q.mu === pr0.mu
        for h in (21, 252)
            p = PO.factory(r, prior(ph_emp(h), PHX))
            @test isapprox(expected_risk(p, w, PHX), expected_risk(q, w, PHX); rtol = 1e-2)
        end
        # A stated target stays, over any prior.
        @test PO.factory(PO.rebuild_struct(r, (; mu = 0.0)), prior(ph_emp(21), PHX)).mu ==
              0.0
    end
    @test PO.one_period_mean(pr0) === pr0.mu
    pr = prior(ph_emp(21), PHX)
    @test PO.one_period_mean(pr) == PO.one_period_moments(pr)[1]
    # The measure keeps the weights of the prior and gives them to its variance estimator.
    ew = PO.StatsBase.eweights(PHT, 0.01; scale = true)
    prw = PO.forward_prior(pr; w = ew)
    q = PO.factory(ThirdCentralMoment(; ve = SimpleVariance()), prw)
    @test q.w === ew && q.ve.w === ew && q.mu == PO.one_period_mean(pr)
    # A prior estimator in the slot gives its mean over one period too, on the route of a
    # solve and on that of `expected_risk`.
    for M in (LowOrderMoment, HighOrderMoment, ThirdCentralMoment, MedianAbsoluteDeviation)
        @test PO.factory(M(; mu = ph_emp(nothing)), pr0).mu == pr0.mu
        for h in (21, 252)
            want = PO.one_period_mean(prior(ph_emp(h), PHX))
            r = M(; mu = ph_emp(h))
            @test PO.factory(r, pr0).mu == want
            @test PO.resolve_deferred_quantities(r, pr0).mu == want
            @test isapprox(expected_risk(r, w, pr0),
                           expected_risk(M(; mu = pr0.mu), w, pr0); rtol = 1e-2)
        end
        # An expected returns estimator reads the returns of one period.
        @test PO.factory(M(; mu = SimpleExpectedReturns()), pr).mu ≈ pr0.mu
    end
    # A distribution over the horizon keeps the mean over the horizon.
    dv = DistributionValueatRisk(; mu = ph_emp(21), sigma = ph_emp(21))
    @test PO.factory(dv, pr0).mu == pr.mu
    # A mean over the horizon that is a loss of the whole investment has no image over one
    # period. A measure that states its target does not read it.
    lost = PO.forward_prior(pr; mu = [-1.5; pr.mu[2:end]])
    for M in (LowOrderMoment, HighOrderMoment, ThirdCentralMoment)
        @test_throws PO.SingularFitError PO.factory(M(), lost)
        @test PO.factory(M(; mu = 0.0), lost).mu == 0.0
    end
    # A Prior Result of another type states its horizon in the same property.
    for h in (nothing, 21)
        own = PHPriorResult(PHX, pr.mu, nothing, h)
        @test PO.factory(ThirdCentralMoment(), own).mu ==
              (isnothing(h) ? pr.mu : PO.one_period_mean(pr))
    end
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    rd = ReturnsResult(; nx = ph_nx, X = PHX)
    # A solve over such a mean runs its fallback chain.
    loss = LinearConstraintEstimator(; val = ["A1 == -3"])
    bl = BlackLittermanPrior(; pe = ph_emp(21), views = loss, views_conf = [1 - 1e-6],
                             sets = ph_sets, view_period = HorizonViews())
    @test prior(bl, PHX).mu[1] < -1
    for opt in (MeanRisk(; r = LowOrderMoment(), opt = JuMPOptimiser(; pe = bl, slv = slv),
                         fb = EqualWeighted()),
                HierarchicalRiskParity(; r = HighOrderMoment(),
                                       opt = HierarchicalOptimiser(; pe = bl),
                                       fb = EqualWeighted()))
        @test optimise(opt, rd).w ≈ w
    end
    # The model of a solve centres on the same target.
    risk(h) = begin
        opt = JuMPOptimiser(; pe = ph_emp(h), slv = slv)
        x = optimise(MeanRisk(; r = LowOrderMoment(), opt = opt), rd).w
        return expected_risk(PO.factory(LowOrderMoment(), pr0), x, PHX)
    end
    @test isapprox(risk(252), risk(nothing); rtol = 1e-3)
end

@testset "An estimate that prices no asset states its horizon" begin
    # One row has no covariance, so each prior gives the `NaN` estimate.
    for (pe, F) in ((ph_emp(21), nothing), (ph_fp(21), PHF[1:1, :]))
        pr = prior(pe, PHX[1:1, :], F)
        @test all(isnan, pr.mu) && pr.horizon == 21
    end
end

@testset "Priors that wrap a factor prior forward the horizon" begin
    views = LinearConstraintEstimator(; val = ["A1 == 0.001"])
    pe = EntropyPoolingPrior(; pe = ph_fp(21), sets = ph_sets, mu_views = views)
    pr = prior(pe, PHX, PHF)
    @test pr.horizon == 21 && pr.f_pr.horizon == 21
    pr = prior(OpinionPoolingPrior(; pe = ph_fp(21), pes = [pe, pe]), PHX, PHF)
    @test pr.horizon == 21 && pr.f_pr.horizon == 21
end

@testset "The readers of the scenarios take the moments to one period" begin
    # The scenarios describe one period. A `prior(...)` reference over the horizon put a mean of
    # 252 periods beside them, and the solve raised or moved the mean by a factor of 25.
    ref = LinearConstraintEstimator(; val = ["A1 == 1.2*prior(A1)"])
    for f in (ph_emp, ph_fp), h in (21, 252),
        ep in (EntropyPoolingPrior, MeucciEntropyPoolingPrior),
        views in ((; mu_views = ref), (; sigma_views = ref), (; kt_views = ref))

        p0 = prior(ep(; pe = f(nothing), sets = ph_sets, views...), PHX, PHF)
        p = prior(ep(; pe = f(h), sets = ph_sets, views...), PHX, PHF)
        @test p.horizon == h
        @test isapprox(p.w, p0.w; rtol = 1e-2)
        x, y = ph_root(p.mu, p.sigma, h)
        @test isapprox(x[1], p0.mu[1]; rtol = 1e-2)
        @test isapprox(y[1, 1], p0.sigma[1, 1]; rtol = 1e-2)
    end
    pr0 = prior(ph_fp(nothing), PHX, PHF)
    @test PO.one_period_prior(pr0) === pr0
    for h in (21, 252)
        pr = prior(ph_fp(h), PHX, PHF)
        q = PO.one_period_prior(pr)
        @test isnothing(q.horizon) && isnothing(q.f_pr.horizon) && isnothing(q.chol)
        @test isapprox(q.sigma, pr0.sigma; rtol = 1e-3)
        @test isapprox(q.f_pr.sigma, pr0.f_pr.sigma; rtol = 1e-3)
        # The whitened radius of a normal sample has a second moment equal to the dimension.
        Y, mu, U = PO.radial_series_inputs(PO.ReturnsSeries(), prior(ph_emp(h), PHX))
        r2 = [sum(abs2, U' \ (y - mu)) for y in eachrow(Y)]
        @test isapprox(mean(r2), PHN; rtol = 0.05)
        s = PO.calibration_series_dispersion(PO.ReturnsSeries(), pr)
        @test isapprox(s, sqrt.(diag(pr0.sigma)); rtol = 1e-3)
    end
end

@testset "The higher moments subtract the residual block over one period" begin
    ho(h; k...) = prior(HighOrderFactorPriorEstimator(; pe = ph_fp(h; k...)), PHX, PHF)
    q = ho(nothing)
    for h in (21, 252)
        # The correction reads one period, so the image over one period does not move.
        pr = ho(h)
        @test pr.horizon == h
        one = PO.one_period_prior(pr)
        @test ph_rel(one.kt, q.kt) < 1e-3
        @test one.sk ≈ q.sk
        @test one.V ≈ q.V
        @test one.f_pr.kt ≈ q.f_pr.kt
        @test one.f_pr.pr === one.pr.f_pr
    end
    @test ph_rel(PO.one_period_prior(ho(21; horizon_lift = ScaledHorizonLift())).kt, q.kt) <
          0.01
    # A wrapped prior that added no block states its covariance over one period.
    cfg(rsd, hl) = PO.ResidualBlockConfiguration(SimpleVariance(), PositiveDefinite(), rsd,
                                                 hl)
    pr = prior(ph_fp(21; rsd = false), PHX, PHF)
    sys = pr.rr.M * ph_root(pr.f_pr.mu, pr.f_pr.sigma, 21)[2] * pr.rr.M'
    for c in (nothing, cfg(false, CompoundedHorizonLift()))
        @test isapprox(PO.systematic_covariance(c, pr), sys; rtol = 1e-6)
    end
    # A block larger than the variance keeps the covariance whole.
    low = PO.forward_prior(prior(ph_fp(21), PHX, PHF); sigma = pr.sigma ./ 100,
                           chol = nothing)
    s = PO.systematic_covariance(cfg(true, CompoundedHorizonLift()), low)
    @test isapprox(s, ph_root(low.mu, low.sigma, 21)[2]; rtol = 1e-6)
end

# Three assets with a skewed law on five outcomes, so that every path of `h` periods can be
# listed and no moment has a sampling error.
const PH_ATOMS = [0.02 0.01 -0.03; -0.06 0.02 0.01; 0.01 -0.05 0.02; 0.03 0.03 0.04;
                  -0.01 0.0 -0.02]
const PH_PROBS = [0.3, 0.1, 0.15, 0.25, 0.2]
# The mean, the covariance, the coskewness and the square cokurtosis of a discrete law.
function ph_law_moments(x, p)
    mu = x' * p
    z = x .- mu'
    zz = reduce(hcat, [z[:, a] .* z for a in axes(z, 2)])
    return mu, z' * (p .* z), z' * (p .* zz), zz' * (p .* zz)
end
function ph_path_law(x, p, h)
    g, q = ones(eltype(x), 1, size(x, 2)), ones(eltype(p), 1)
    for _ in 1:h
        g = reduce(vcat, [g .* (1 .+ x[i, :])' for i in axes(x, 1)])
        q = reduce(vcat, [q .* p[i] for i in eachindex(p)])
    end
    return g .- 1, q
end
function ph_comoments(a, b, k; sk = a[3], kt = a[4], X = PH_ATOMS, w = pweights(PH_PROBS))
    return PO.compounded_comoments(a[1:2], b[1:2], k, sk, kt, X, w)
end

@testset "The co-moments compound as every path does" begin
    a = ph_law_moments(PH_ATOMS, PH_PROBS)
    for h in (1, 2, 5)
        b = ph_law_moments(ph_path_law(PH_ATOMS, PH_PROBS, h)...)
        @test ph_comoments(a, b, h)[1] ≈ b[3] rtol = 1e-10
        @test ph_comoments(a, b, h)[2] ≈ b[4] rtol = 1e-10
        # The inverse gives the moments of one period, and a prior with no coskewness reads it
        # from the scenarios.
        @test ph_comoments(b, a, 1 // h; sk = b[3], kt = b[4])[1] ≈ a[3] rtol = 1e-10
        @test ph_comoments(b, a, 1 // h; sk = b[3], kt = b[4])[2] ≈ a[4] rtol = 1e-10
        none = ph_comoments(a, b, h; sk = nothing)
        @test isnothing(none[1])
        @test none[2] ≈ b[4] rtol = 1e-10
        @test isnothing(ph_comoments(a, b, h; kt = nothing)[2])
        @test ph_comoments(a, b, h; sk = nothing, kt = nothing) === (nothing, nothing)
    end
    # Small returns keep their digits: the powers of the raw moments in `BigFloat` are the
    # reference, and the same powers in `Float64` hold no digit of the fourth moment.
    x = big.(PH_ATOMS) ./ 200
    p = big.(PH_PROBS)
    ab = ph_law_moments(x, p)
    af = map(z -> Float64.(z), ab)
    bb = ph_law_moments(ph_path_law(x, p, 4)...)
    c = PO.compounded_comoments(af[1:2], PO.compounded_moments(af[1], af[2], 4), 4, af[3],
                                af[4], Float64.(x), pweights(PH_PROBS))
    @test c[1] ≈ bb[3] rtol = 1e-10
    @test c[2] ≈ bb[4] rtol = 1e-9
    # A raw moment that is not above zero has no power.
    bad = copy(a[4])
    bad[1, 1] = -2
    @test_throws PO.SingularFitError ph_comoments(a, a, 2; kt = bad)
    # A moment outside the range of its type is refused.
    @test_throws PO.SingularFitError ph_comoments(a, (fill(1e200, 3), a[2]), 2)
end

@testset "A high order prior states every moment over the horizon" begin
    ho(h; k...) = prior(HighOrderPriorEstimator(; pe = ph_emp(h), k...), PHX)
    q = ho(nothing)
    for h in (21, 252)
        pr = ho(h)
        for i in 1:PHN
            ii = (i - 1) * PHN + i
            kurt = pr.kt[ii, ii] / pr.sigma[i, i]^2
            skew = pr.sk[i, ii] / pr.sigma[i, i]^(3 / 2)
            # No law has a kurtosis below one plus the square of its skewness.
            @test kurt > 1 + skew^2
            # The log-normal law of `h` independent periods is close, because the excess
            # kurtosis and the skewness of one period fall with `h`.
            v = pr.sigma[i, i] / (1 + pr.mu[i])^2
            @test isapprox(skew, sqrt(v) * (3 + v); atol = 0.1)
            @test isapprox(kurt, 3 + 16v + 15v^2 + 6v^3 + v^4; rtol = 0.05)
        end
        @test issymmetric(pr.kt)
        @test isposdef(pr.S2 * pr.kt * pr.S2')
        one = PO.one_period_prior(pr)
        @test isnothing(one.horizon)
        @test one.kt ≈ q.kt rtol = 1e-10
        @test one.sk ≈ q.sk rtol = 1e-10
        @test one.V ≈ q.V rtol = 1e-10
        # Each co-moment alone gives the same answer, and the two routes of a fit too.
        @test ho(h; ske = nothing).kt ≈ pr.kt rtol = 1e-10
        bare = PO.one_period_prior(ho(h; ske = nothing))
        @test isnothing(bare.sk) && isnothing(bare.V)
        @test bare.kt ≈ PO.one_period_prior(pr).kt rtol = 1e-8
        @test ho(h; kte = nothing).sk ≈ pr.sk
        none = PO.one_period_prior(ho(h; ske = nothing, kte = nothing))
        @test isnothing(none.kt) && isnothing(none.V) && isnothing(none.horizon)
    end
    # A coskewness with a negative skew keeps a spectral part over the horizon.
    S = PHX .- 0.02 .* (PHX .< -0.02)
    pr = prior(HighOrderPriorEstimator(; pe = ph_emp(21)), S)
    @test pr.V ≈ PO.negative_spectral_coskewness(pr.sk, pr.X, pr.skmp)
    @test tr(pr.V) > 0
    # A downside co-moment of one period does not determine the one of the horizon.
    dd = DownsideDeviation()
    for k in
        ((; ske = Coskewness(; deviation = dd)), (; kte = Cokurtosis(; deviation = dd)),
         (; ske = WindowedCoskewness(; ske = Coskewness(; deviation = dd))),
         (; kte = WindowedCokurtosis(; kte = Cokurtosis(; deviation = dd))))
        @test_throws ArgumentError ho(21; k...)
        @test isnothing(ho(nothing; k...).horizon)
    end
    # Co-moments that do not compound give the `NaN` estimate with their cause.
    me = CustomValueExpectedReturns(; val = fill(3.0, PHN))
    bad = @test_logs (:warn, r"does not compound") match_mode = :any prior(HighOrderPriorEstimator(;
                                                                                                   pe = ph_emp(21),
                                                                                                   ske = Coskewness(;
                                                                                                                    me = me)),
                                                                           PHX)
    @test all(isnan, bad.mu)
    @test isnothing(bad.kt)
end

@testset "The attribution of a prior reads one period" begin
    w = fill(1 / PHN, PHN)
    q = factor_attribution(w, prior(ph_fp(nothing), PHX, PHF))
    for h in (21, 252)
        a = factor_attribution(w, prior(ph_fp(h), PHX, PHF))
        for part in (:sys, :idio, :total), f in (:vol, :mu_contrib)
            @test isapprox(getfield(getfield(a, part), f), getfield(getfield(q, part), f);
                           rtol = 1e-3)
        end
        @test isapprox(a.idio.pct_var, q.idio.pct_var; rtol = 1e-3)
        # The parts add up, so nothing stays unattributed.
        @test abs(a.unattr.pct_var) < 1e-8
    end
end

@testset "The location of a covariance forecast shifts over one period" begin
    rd = ReturnsResult(; nx = ph_nx, X = PHX, nf = ph_nf, F = PHF)
    # A mean estimator that is not the centre of the covariance estimator moves the factor
    # mean away from the location, so the lift carries the difference to the assets.
    me = ShrunkExpectedReturns()
    for h in (nothing, 21), hl in PH_RULES
        inner = EmpiricalPrior(; me = me, horizon = h)
        pe = FactorPrior(; pe = inner, horizon_lift = hl)
        pr = prior(pe, PHX, PHF)
        c = PO.prior_forecast_location(pe, pr, rd)
        fc = PO.prior_forecast_location(inner, pr.f_pr, PHF, nothing, nothing)
        M = pr.rr.M
        want = if isnothing(h)
            M * fc + pr.rr.b
        elseif hl isa ScaledHorizonLift
            M * fc + h * pr.rr.b
        else
            (1 .+ M * ((1 .+ fc) .^ (1 / h) .- 1) .+ pr.rr.b) .^ h .- 1
        end
        @test isapprox(c, want; rtol = 1e-8)
    end
    # A factor prior with no location of its own states its mean, so the location of the
    # assets is their mean.
    for h in (nothing, 21)
        bl = BlackLittermanPrior(; pe = EmpiricalPrior(; me = me, horizon = h),
                                 sets = UniverseSets(; dict = Dict("nx" => ph_nf)),
                                 views = PH_VIEW)
        pe = FactorPrior(; pe = bl)
        pr = prior(pe, PHX, PHF)
        @test PO.prior_forecast_location(pe, pr, rd) === pr.mu
    end
end

@testset "A Cross-Sectional Factor Prior lifts its block over one period" begin
    pan = synthetic_asset_panel(; n_assets = 60, n_observations = 300, n_industries = 4,
                                rng = StableRNG(725_001)).rd
    fs = ["market" => ConstantExposure(),
          "industry" => OneHotExposure(; field = "industry", family = "industry"),
          "size" => CompositeExposure(; descriptors = [LogMarketCap()], family = "style"),
          "value" => CompositeExposure(; descriptors = [BookToPrice()], family = "style")]
    cs(h; k...) = prior(CrossSectionalFactorPrior(; factors = fs, pe = ph_emp(h), k...),
                        pan)
    fc = CustomValueReturnForecast(; mu = 1e-4 .* sin.(1:60))
    for kw in ((;), (; rfe = fc, lambda = 0.5, c = 1.0))
        q = cs(nothing; kw...)
        @test isequal(q.sigma, cs(nothing; horizon_lift = ScaledHorizonLift(), kw...).sigma)
        @test isnothing(q.horizon)
        i = findall(isfinite, diag(q.sigma))
        for h in (21, 252)
            pr = cs(h; kw...)
            @test pr.horizon == h && pr.f_pr.horizon == h
            @test findall(isfinite, diag(pr.sigma)) == i
            fm, fS = ph_root(pr.f_pr.mu, pr.f_pr.sigma, h)
            M = pr.rr.M[i, :]
            D = if pr.rr.esigma isa AbstractVector
                Diagonal(pr.rr.esigma[i])
            else
                pr.rr.esigma[i, i]
            end
            mu, sigma = ph_compound(M * fm + pr.rr.b[i], M * fS * M' + D, h)
            @test isapprox(pr.mu[i], mu; atol = 1e-9)
            @test isapprox(pr.sigma[i, i], sigma; rtol = 1e-8)
            j = findall(isfinite, vec(sum(pr.chol; dims = 1)))
            @test j == i
            @test pr.chol[:, j]' * pr.chol[:, j] ≈ pr.sigma[j, j]
            # The block is over one period, and so is the resolved forecast.
            @test isequal(pr.rr.esigma, q.rr.esigma)
            @test isequal(pr.rr.b, q.rr.b)
            sc = cs(h; horizon_lift = ScaledHorizonLift(), kw...)
            Ds = h * D
            @test isapprox(sc.mu[i], M * sc.f_pr.mu + h * sc.rr.b[i]; atol = 1e-10)
            @test isapprox(sc.sigma[i, i], M * sc.f_pr.sigma * M' + Ds; rtol = 1e-8)
        end
    end
    # Asset 7 is in the warm-up of its idiosyncratic variance, so the prior does not price it.
    # Its forecast is a loss of the whole investment, which does not compound. The moments of
    # the other assets do not read it, and the whole prior was the `NaN` estimate.
    pnl = pan.pnl
    am, em, X = copy(pnl.amsk), copy(pnl.emsk), copy(pan.X)
    am[:, 7] .= false
    am[(end - 9):end, 7] .= true
    em[:, 7] .= am[:, 7]
    X[1:(end - 10), 7] .= NaN
    X[(end - 9):end, 7] .= 0.001
    pnl = PO.rebuild_struct(pnl, (; amsk = am, emsk = em))
    late = PO.rebuild_struct(pan, (; X = X, pnl = pnl))
    function fit(m, h)
        v = 1e-4 .* sin.(1:60)
        v[7] = m
        rfe = CustomValueReturnForecast(; mu = v)
        return prior(CrossSectionalFactorPrior(; factors = fs, pe = ph_emp(h), lambda = 1.0,
                                               c = 1.0, rfe = rfe), late)
    end
    p1, ok, bad = fit(-2.0, nothing), fit(0.0, 21), fit(-2.0, 21)
    @test p1.mu[7] < -1 && isnan(p1.sigma[7, 7])
    @test isfinite(ok.mu[7]) && isnan(ok.sigma[7, 7])
    i = findall(isfinite, diag(ok.sigma))
    @test !isempty(i) && findall(isfinite, diag(bad.sigma)) == i
    fm, fS = ph_root(bad.f_pr.mu, bad.f_pr.sigma, 21)
    M = bad.rr.M[i, :]
    mu, sigma = ph_compound(M * fm + bad.rr.b[i], M * fS * M' + Diagonal(bad.rr.esigma[i]),
                            21)
    @test isapprox(bad.mu[i], mu; atol = 1e-9)
    @test isapprox(bad.sigma[i, i], sigma; rtol = 1e-8)
    @test isnan(bad.mu[7]) && all(isnan, bad.sigma[7, :]) && all(isnan, bad.sigma[:, 7])
    # The entries that have a value are those of the map that refuses. An entry outside the
    # range of the numbers, or with no value, is `NaN`.
    mu, sigma = [0.01, 0.02], [4e-4 1e-4; 1e-4 9e-4]
    @test PO.stated_compounded_moments(mu, sigma, 21) ==
          PO.compounded_moments(mu, sigma, 21)
    m, s = PO.stated_compounded_moments([0.01, 1e20], [4e-4 1e-4; 1e-4 9e-4], 21)
    @test isfinite(m[1]) && isfinite(s[1, 1]) && isnan(m[2]) && isnan(s[2, 2])
    m, s = PO.stated_compounded_moments([0.0, 0.0], [1e-4 -1.5; -1.5 1e-4], 21)
    @test m == [0.0, 0.0] && all(isfinite, diag(s)) && isnan(s[1, 2]) && isnan(s[2, 1])
    # A factor mean that does not compound to one period gives the `NaN` estimate.
    low = CustomValueExpectedReturns(; val = -2.0)
    bad = prior(CrossSectionalFactorPrior(; factors = fs,
                                          pe = EmpiricalPrior(; me = low, horizon = 21)),
                pan)
    @test all(isnan, bad.mu) && bad.horizon == 21
    # A posterior over the factors states its covariance over one period, and so do the assets.
    sets = UniverseSets(; dict = Dict("nx" => ["market", "size", "value"]))
    vs = LinearConstraintEstimator(; val = ["size == 0.0002"])
    for lv in ([1, 3, 4], [1, 2, 3, 4])
        names = if lv == [1, 3, 4]
            sets
        else
            UniverseSets(; dict = Dict("nx" => ["f$k" for k in 1:7]))
        end
        v = lv == [1, 3, 4] ? vs : LinearConstraintEstimator(; val = ["f6 == 0.0002"])
        po(h) = prior(CrossSectionalFactorPrior(; factors = fs[lv],
                                                pe = BlackLittermanPrior(; pe = ph_emp(h),
                                                                         sets = names,
                                                                         views = v,
                                                                         tau = 0.05)), pan)
        one = PO.one_period_prior(po(1))
        i = findall(isfinite, diag(one.sigma))
        for h in (21, 252)
            pr = po(h)
            q = PO.one_period_prior(pr)
            @test q.sigma[i, i] ≈ one.sigma[i, i] rtol = 1e-8
            @test isequal(isfinite.(q.sigma), isfinite.(one.sigma))
            @test isapprox(q.f_pr.sigma, one.f_pr.sigma; rtol = 1e-8, nans = true)
            @test ph_rel(ph_root(pr.mu, pr.sigma, h)[2][i, i], one.sigma[i, i]) > 0.05
        end
    end
end

@testset "The uncertainty of the mean grows with the horizon" begin
    box, ell = BoxUncertaintySetAlgorithm(), EllipsoidalUncertaintySetAlgorithm()
    ball = NormBallUncertaintySetAlgorithm()
    nus(s; k...) = NormalUncertaintySet(; pe = nothing, shape = s, seed = 7, n_sim = 200,
                                        k...)
    bus(s) = ARCHUncertaintySet(; pe = nothing, shape = s, seed = 7, n_sim = 200)
    pr0 = prior(ph_emp(nothing), PHX)
    width(s) = s.ub - s.lb
    for h in (21, 252)
        pr = prior(ph_emp(h), PHX)
        # The error of the mean over `h` periods is the one-period error times the slope of
        # the compounding, which a finite difference of the closed form gives.
        m1, s1 = ph_root(pr.mu, pr.sigma, h)
        e = 1e-6
        J = ((1 .+ m1 .+ e) .^ h .- (1 .+ m1 .- e) .^ h) ./ 2e
        @test isapprox(PO.horizon_mean_slope(h, pr.mu), J; rtol = 1e-6)
        @test isapprox(PO.mean_error_scale(pr), J .* s1 .* J'; rtol = 1e-6)
        # The width of the box relative to the slope does not depend on the horizon.
        a, b = mu_ucs(nus(box), pr), mu_ucs(nus(box), pr0)
        @test isapprox(width(a) ./ J, width(b); rtol = 1e-2)
        a, b = ucs(nus(box), pr), ucs(nus(box), pr0)
        @test isapprox(width(a[1]) ./ J, width(b[1]); rtol = 1e-2)
        # The box of the covariance keeps its width relative to the centre.
        @test isapprox(diag(width(a[2])) ./ diag(pr.sigma),
                       diag(width(b[2])) ./ diag(pr0.sigma); rtol = 1e-2)
        # Each shape builds the same mean scale, alone and beside the covariance.
        E = PO.mean_error_scale(pr) ./ PHT
        for s in (ell, ball), k in (s.radius, 2.0)
            sh = PO.rebuild_struct(s, (; radius = k))
            x, y = mu_ucs(nus(sh), pr), ucs(nus(sh), pr)[1]
            S(z) = z isa EllipsoidalUncertaintySet ? z.sigma : z.L * z.L'
            @test isapprox(diag(S(x)), diag(E); rtol = 1e-6)
            @test isapprox(diag(S(y)), diag(E); rtol = 1e-6)
        end
        # The draws of the bootstrap describe the horizon, so their box holds the centre.
        for z in (ucs(bus(box), pr), (mu_ucs(bus(box), pr), sigma_ucs(bus(box), pr)))
            @test all(z[1].lb .< pr.mu .< z[1].ub)
            @test all(diag(z[2].lb) .< diag(pr.sigma) .< diag(z[2].ub))
        end
        # Each draw compounds its own one-period moments.
        mus, sigmas = PO.bootstrap_generator(bus(box), PHX, h)
        m, s = PO.bootstrap_generator(bus(box), PHX)
        x, y = ph_compound(m[:, 3], s[:, :, 3], h)
        @test isapprox(mus[:, 3], x; rtol = 1e-9) &&
              isapprox(sigmas[:, :, 3], y; rtol = 1e-9)
        @test PO.mu_bootstrap_generator(bus(box), PHX, h) ≈ mus
        @test PO.sigma_bootstrap_generator(bus(box), PHX, h) ≈ sigmas
    end
end

@testset "The orthogonal sets read the block over the horizon" begin
    ue(; k...) = OrthogonalUncertaintySet(; scaling = IdiosyncraticVarianceScaling(),
                                          kappa = ResidualInflation(), k...)
    pr0 = prior(ph_fp(nothing), PHX, PHF)
    m0, s0 = ucs(ue(), pr0)
    pen(s) = s.kappa .* s.C .* (I - s.Q * s.Q') .* s.C'
    for h in (21, 252), wt in (InverseIdiosyncraticVarianceMetric(), nothing)
        pr = prior(ph_fp(h), PHX, PHF)
        q0 = ucs(ue(; weighting = wt), pr0)
        q = ucs(ue(; weighting = wt), pr)
        J = PO.horizon_mean_slope(h, pr.mu)
        # The size of the mean set follows the slope, and the penalty follows the covariance.
        r = norm(q[1].kappa .* q[1].L) / norm(q0[1].kappa .* q0[1].L)
        @test isapprox(r, median(J); rtol = 0.1)
        r = diag(pen(q[2])) ./ diag(pen(q0[2]))
        g = diag(pr.sigma) ./ diag(pr0.sigma)
        # With no metric, one radius serves every asset, so the largest growth sets it.
        @test isapprox(median(r ./ g), 1; atol = isnothing(wt) ? 0.35 : 0.12)
    end
    # The residual part over a horizon is what the covariance loses without the block.
    pr = prior(ph_fp(21), PHX, PHF)
    m1, s1 = ph_root(pr.mu, pr.sigma, 21)
    D = ph_residual(pr.rr)
    want = pr.sigma - ph_compound(m1, s1 - D, 21)[2]
    v = PO.horizon_residual_block(21, pr, pr.rr).esigma
    @test isapprox(v, diag(want); rtol = 1e-6)
    full = PO.rebuild_struct(pr.rr, (; esigma = D .+ 1e-6))
    x = PO.horizon_residual_block(21, pr, full).esigma
    @test isapprox(x, pr.sigma - ph_compound(m1, s1 - D .- 1e-6, 21)[2]; rtol = 1e-6)
    J = PO.horizon_mean_slope(21, pr.mu)
    @test PO.mean_error_block(21, pr, full).esigma ≈ J .* full.esigma .* J'
    @test PO.mean_error_block(21, pr, pr.rr).esigma ≈ J .^ 2 .* pr.rr.esigma
    # A block with no residual covariance has nothing to take to the horizon.
    bare = PO.rebuild_struct(pr.rr, (; esigma = nothing))
    @test PO.horizon_residual_block(21, pr, bare) === bare
    @test PO.mean_error_block(21, pr, bare) === bare
end

# The member over the assets alone. A view is written out in full here, because the equality
# of the two routes needs one over the horizon.
function ph_bl(h; q = 0.0005, k...)
    return BlackLittermanPrior(; pe = ph_emp(h), sets = ph_sets,
                               views = LinearConstraintEstimator(; val = ["A1 == $q"]),
                               k...)
end
# The view over one period that `PH_VIEW` states, over `h` periods.
ph_hview(h) = LinearConstraintEstimator(; val = ["F1 == $((1 + 0.0004)^h - 1)"])
# The returns of `n` paths of `h` periods. `E` is the covariance of the error of the mean, which
# a path draws one time, and `S` is the covariance of the returns, which it draws each period.
function ph_paths(mu, E, S, h; n = 40_000, seed = 11)
    root(A) = (e = eigen(Symmetric(A)); e.vectors * Diagonal(sqrt.(max.(e.values, 0))))
    rng = StableRNG(seed)
    LE, LS = root(E), root(S)
    N = length(mu)
    e = mu .+ LE * randn(rng, N, n)
    G = ones(N, n)
    for _ in 1:h
        G .*= 1 .+ e .+ LS * randn(rng, N, n)
    end
    return vec(mean(G; dims = 2)) .- 1, cov(G; dims = 2)
end

@testset "A view describes one period of a horizon" begin
    # A horizon of one period states the moments that each longer horizon compounds.
    q0 = prior(ph_bl(1), PHX)
    fq0 = prior(ph_fbl(1), PHX, PHF)
    gq0 = prior(ph_aug(1), PHX, PHF)
    bq0 = prior(ph_bbl(1), PHX, PHF)
    for h in (21, 252)
        # The mean of each member is the compounded one-period posterior mean.
        for (pr, q) in ((prior(ph_bl(h), PHX), q0), (prior(ph_fbl(h), PHX, PHF), fq0),
                        (prior(ph_bbl(h), PHX, PHF), bq0), (prior(ph_aug(h), PHX, PHF), gq0))
            @test isapprox(pr.mu, (1 .+ q.mu) .^ h .- 1; rtol = 1e-8)
            @test isnothing(pr.f_pr) ||
                  isapprox(pr.f_pr.mu, (1 .+ q.f_pr.mu) .^ h .- 1; rtol = 1e-8)
        end
        # The Bayesian member holds a covariance of returns alone.
        pr = prior(ph_bbl(h), PHX, PHF)
        @test isapprox(pr.f_pr.sigma, ph_compound(bq0.f_pr.mu, bq0.f_pr.sigma, h)[2];
                       rtol = 1e-8)
    end
    # The horizon reached the prior moments and not the view, so a view of 0.0005 for one day
    # met a mean over a year and took the mean of the asset down to it.
    m = prior(ph_emp(252), PHX).mu[1]
    @test abs(prior(ph_bl(252; view_period = HorizonViews(), tau = 1 / PHT), PHX).mu[1] - m) >
          0.2 * abs(m)
end

@testset "The posterior compounds as simulated paths do" begin
    # The error of the posterior mean is one draw for the whole path. Returns with the whole
    # posterior covariance in each period would give a variance 14 % too small at 252.
    sigma = prior(EmpiricalPrior(), PHX).sigma
    for h in (21, 252)
        one = prior(ph_bl(nothing; mp = MatrixProcessing(; pdm = nothing)), PHX)
        E = one.sigma - sigma
        pr = prior(ph_bl(h), PHX)
        m, S = ph_paths(one.mu, E, sigma, h)
        # The mean leaves out the growth that an uncertain mean adds, below 3 % of a standard
        # deviation.
        @test maximum(abs.(pr.mu - m) ./ sqrt.(diag(S))) < 0.03
        # The sampling error of a variance over 40 000 paths is below 1 %, and more in the
        # tail of a year.
        @test all(x -> isapprox(x, 1; atol = 0.04), diag(pr.sigma) ./ diag(S))
        @test ph_rel(pr.sigma, S) < 0.04
        whole = ph_compound(one.mu, one.sigma, h)[2]
        @test ph_rel(whole, S) > (h == 21 ? 0.01 : 0.1)
    end
    # The kernel: no error gives the covariance of new returns, and no exponent gives back the
    # arguments.
    mu, s = [0.001, 0.002], [4e-4 1e-4; 1e-4 9e-4]
    @test all(PO.compounded_posterior(21, mu, s, copy(s)) .≈
              PO.compounded_moments(mu, s, 21))
    @test PO.compounded_posterior(nothing, mu, s, s) === (mu, s)
    # One period is the posterior itself, also with a large error of the mean.
    @test PO.compounded_posterior(1, mu, s, 1.5s)[2] ≈ 1.5s
    @test_throws PO.SingularFitError PO.compounded_posterior(21, mu, s, s .- 2)
    @test_throws PO.SingularFitError PO.compounded_posterior(10^7, mu, s, 2s)
end

@testset "A posterior states its covariance over one period" begin
    fac = UniverseSets(; dict = Dict("nx" => ph_nf))
    fb(h) = BlackLittermanPrior(; pe = ph_emp(h), sets = fac, views = PH_VIEW, tau = 0.05)
    nested(h) = BlackLittermanPrior(; pe = ph_bl(h; tau = 0.05), sets = ph_sets,
                                    views = LinearConstraintEstimator(;
                                                                      val = ["A2 == 0.0004"]))
    # A Bayesian posterior adds the part of its factors to a posterior.
    bb(h; k...) = ph_bbl(h; pe = FactorPrior(; pe = fb(h)), k...)
    cases = ((h -> ph_bl(h; tau = 0.05), nothing), (h -> ph_fbl(h; tau = 0.05), PHF),
             (h -> ph_fbl(h; tau = 0.05, horizon_lift = ScaledHorizonLift()), PHF),
             (h -> ph_aug(h; tau = 0.05), PHF), (h -> FactorPrior(; pe = fb(h)), PHF),
             (nested, nothing), (bb, PHF),
             (h -> bb(h; horizon_lift = ScaledHorizonLift()), PHF))
    for (f, F) in cases
        fit(h) = isnothing(F) ? prior(f(h), PHX) : prior(f(h), PHX, F)
        @test isnothing(fit(nothing).one_period_sigma)
        one = PO.one_period_prior(fit(1))
        # The posterior over one period is the one of a prior with no horizon, apart from the
        # log-normal law of the horizon.
        @test ph_rel(one.sigma, fit(nothing).sigma) < 2e-3
        for h in (21, 252)
            pr = fit(h)
            q = PO.one_period_prior(pr)
            @test q.sigma ≈ one.sigma rtol = 1e-10
            @test isnothing(q.one_period_sigma)
            # The covariance of new returns alone is not the one of the posterior.
            @test ph_rel(ph_root(pr.mu, pr.sigma, h)[2], one.sigma) > 0.05
            if !isnothing(F)
                @test q.f_pr.sigma ≈ one.f_pr.sigma rtol = 1e-10
            end
            i = [3, 1]
            @test PO.one_period_moments(PO.port_opt_view(pr, i))[2] == q.sigma[i, i]
            # A quantity that joins the scenarios reads it.
            r = [StandardDeviation(), ConditionalValueatRisk()]
            w = fill(1 / PHN, PHN)
            @test expected_risk(r, w, pr) ≈ expected_risk(r, w, fit(1)) rtol = 1e-8
        end
    end
    # A Bayesian posterior over one period is the sum of the wrapped prior and its factors.
    for h in (21, 252), vp in (OnePeriodViews(), HorizonViews())
        views = isa(vp, HorizonViews) ? ph_hview(h) : PH_VIEW
        pr = prior(bb(h; view_period = vp, views = views), PHX, PHF)
        S1, M = prior(FactorPrior(; pe = fb(h)), PHX, PHF).one_period_sigma, pr.rr.M
        q = PO.one_period_prior(pr)
        @test q.sigma ≈ S1 + M * q.f_pr.sigma * M' rtol = 1e-10
    end
    # A posterior under a posterior compounds the new returns once, and the whole error of its
    # mean as one number.
    S, q = prior(ph_emp(1), PHX).sigma, prior(nested(1), PHX)
    for h in (21, 252)
        pr = prior(nested(h), PHX)
        @test all(isapprox.(PO.compounded_posterior(h, q.mu, S, q.sigma), (pr.mu, pr.sigma);
                            rtol = 1e-8))
        b = prior(ph_bl(h; tau = 0.05), PHX)
        @test PO.process_covariance(h, b, b.one_period_sigma) ≈ S rtol = 1e-8
        # Over the horizon, the same returns compound about the posterior mean.
        mu = PO.one_period_mean(b)
        @test PO.process_covariance(nothing, b, b.sigma) ≈
              PO.compounded_covariance(mu, mu, S, h) rtol = 1e-8
    end
    # Views over the horizon give the covariance over one period through the same two parts.
    hv = (; view_period = HorizonViews(), tau = 0.05)
    pr = prior(ph_bl(252; q = 0.05, hv...), PHX)
    S1 = PO.compounded_covariance(pr.mu, pr.mu, prior(ph_emp(252), PHX).sigma, 1 / 252)
    @test PO.compounded_posterior(252, PO.one_period_mean(pr), S1, pr.one_period_sigma)[2] ≈
          pr.sigma rtol = 1e-8
    # A loss of more than the whole investment has no image over one period.
    loss = LinearConstraintEstimator(; val = ["A1 == -3"])
    bl = BlackLittermanPrior(; pe = ph_emp(21), views = loss, views_conf = [1 - 1e-6],
                             sets = ph_sets, view_period = HorizonViews())
    @test isnothing(prior(bl, PHX).one_period_sigma)
    # Each other error of the call keeps its type.
    pr = prior(ph_bl(21), PHX)
    @test_throws DimensionMismatch PO.one_period_posterior(MatrixProcessing(), nothing, 21,
                                                           pr.mu, ones(2, 2), pr.sigma, PHX,
                                                           size(PHX, 1))
    # The error of the mean in an uncertainty set scales with the covariance over one period.
    for h in (21, 252)
        pr = prior(ph_fbl(h; tau = 0.05), PHX, PHF)
        J = PO.horizon_mean_slope(h, pr.mu)
        @test PO.mean_error_scale(pr) == J .* pr.one_period_sigma .* J'
        # The residual block over the horizon is what the new returns lose without it.
        mu, S1 = PO.one_period_moments(pr)
        P = PO.process_covariance(h, pr, S1)
        D = ph_residual(pr.rr)
        want = pr.sigma - PO.compounded_posterior(h, mu, P - D, S1 - D)[2]
        v = PO.horizon_residual_block(h, pr, pr.rr).esigma
        @test v ≈ diag(want) rtol = 1e-6
        full = PO.rebuild_struct(pr.rr, (; esigma = D))
        @test PO.horizon_residual_block(h, pr, full).esigma ≈ want rtol = 1e-6
        bare = PO.rebuild_struct(pr.rr, (; esigma = nothing))
        @test PO.horizon_residual_block(h, pr, bare) === bare
        # The block grows with the error of the mean beside it, which the new returns alone
        # do not hold.
        @test all(v .> PO.compounded_residual(pr.rr.esigma, mu, P, h))
    end
    # A factor posterior over an asset posterior whose regression has no fit gives the `NaN`
    # estimate, and it states no covariance over one period.
    for a in (ph_bl(21), ph_emp(21))
        bad = prior(ph_aug(21; a_pe = a, re = PHNoFit()), PHX, PHF)
        @test all(isnan, bad.mu) && bad.horizon == 21
        @test isnothing(bad.one_period_sigma)
    end
    # An augmented prior over posteriors tells the two parts of each of them apart. With no
    # horizon the joint prior is the same one, so the answer over one period is the same too.
    both(h; k...) = prior(ph_aug(h; a_pe = ph_bl(h; tau = 0.05), f_pe = fb(h), k...), PHX,
                          PHF)
    one = PO.one_period_prior(both(1))
    for h in (21, 252)
        q = PO.one_period_prior(both(h))
        @test q.sigma ≈ one.sigma rtol = 1e-8
        @test q.f_pr.sigma ≈ one.f_pr.sigma rtol = 1e-8
    end
    # The new returns of the two priors give the joint covariance of an empirical pair.
    a, f = prior(ph_bl(21; tau = 0.05), PHX), prior(fb(21), PHF)
    a0, f0 = prior(ph_emp(21), PHX), prior(ph_emp(21), PHF)
    M = prior(ph_fp(21), PHX, PHF).rr.M
    a1, f1 = PO.one_period_prior(a), PO.one_period_prior(f)
    J = PO.joint_process_covariance(nothing, 21, a, f, a1, f1, M,
                                    PO.joint_prior_covariance(nothing, a1, f1, M))
    e = (PO.one_period_prior(a0), PO.one_period_prior(f0))
    @test J ≈ PO.joint_prior_covariance(nothing, e..., M) rtol = 1e-8
    # A factor that is not in the market has no entry in the moments over one period.
    lv = [true, false, true]
    two = BlackLittermanPrior(; pe = ph_emp(21), views = PH_VIEW, tau = 0.05,
                              sets = UniverseSets(; dict = Dict("nx" => ph_nf[lv])))
    g = prior(two, PHF[:, lv])
    s = copy(g.one_period_sigma)
    smp = PO.FactorPriorSample(PHF, lv,
                               PO.FactorFillLabels(falses(size(PHF)), BitVector(lv), ph_nf),
                               nothing)
    fm = PO.cross_sectional_factor_moments(g, MatrixProcessing(; pdm = nothing), smp)
    @test fm.one_period_sigma[lv, lv] == s
    @test all(iszero, fm.one_period_sigma[2, :])
    # A result of a caller and a lift with no answer state no covariance.
    @test isnothing(PO.stated_one_period_covariance(PHOwnPrior()))
    @test isnothing(PO.lifted_covariance(nothing))
    # An error that is not a fit that fails keeps its type and gives no estimate.
    @test_throws ErrorException PO.warned_singular_fit(() -> error("own"), "own", :own)
    # The high order priors read it: the residual block comes off over one period.
    ho(h) = prior(HighOrderFactorPriorEstimator(; pe = ph_fbl(h; tau = 0.05)), PHX, PHF)
    # A prior with a factor block and no factor co-moments keeps the factor block alone.
    low = PO.one_period_prior(prior(HighOrderPriorEstimator(; pe = ph_fbl(21; tau = 0.05)),
                                    PHX, PHF))
    @test isnothing(getfield(low, :f_pr)) && isnothing(low.pr.f_pr.horizon)
    high = ho(21)
    @test PO.one_period_moments(high)[2] === high.pr.one_period_sigma
    a, b = PO.one_period_prior(ho(252)), PO.one_period_prior(ho(1))
    @test a.kt ≈ b.kt rtol = 1e-6
    @test a.sk ≈ b.sk rtol = 1e-8
    # The field follows `sigma`, and it needs a horizon and the size of `sigma`.
    pr = prior(ph_bl(21), PHX)
    @test_throws PO.ConflictingArgumentError PO.forward_prior(pr; sigma = 2 * pr.sigma,
                                                              chol = nothing)
    @test isnothing(PO.forward_prior(pr; sigma = 2 * pr.sigma, one_period_sigma = nothing).one_period_sigma)
    lo(; k...) = LowOrderPrior(; X = PHX, mu = pr.mu, sigma = pr.sigma,
                               one_period_sigma = pr.one_period_sigma, k...)
    @test_throws PO.IsNothingError lo()
    @test_throws DimensionMismatch lo(; horizon = 21, one_period_sigma = ones(2, 2))
end

@testset "The rate and the equilibrium mean describe the period of the views" begin
    rf = 2e-4
    for h in (21, 252)
        # With no equilibrium mean, the rate joins the posterior mean over one period.
        for (f, F) in ((ph_bl, nothing), (ph_bbl, PHF))
            q = prior(f(1; rf = rf), PHX, F)
            @test isapprox(prior(f(h; rf = rf), PHX, F).mu, (1 .+ q.mu) .^ h .- 1;
                           rtol = 1e-8)
            # A rate over the horizon shifts the mean over the horizon.
            a, b = [prior(f(h; rf = r, view_period = HorizonViews()), PHX, F).mu
                    for r in (0.0, 0.05)]
            @test b ≈ a .+ 0.05
        end
        # An equilibrium mean is `l * sigma * w` over one period, and the rate joins it before
        # the update.
        for f in (ph_fbl, ph_aug)
            q = prior(f(1; l = 2.0, rf = rf), PHX, PHF)
            pr = prior(f(h; l = 2.0, rf = rf), PHX, PHF)
            @test isapprox(pr.mu, (1 .+ q.mu) .^ h .- 1; rtol = 1e-8)
            @test isapprox(pr.f_pr.mu, (1 .+ q.f_pr.mu) .^ h .- 1; rtol = 1e-8)
        end
    end
end

@testset "Views over the horizon are an option" begin
    for h in (21, 252)
        hv = (; view_period = HorizonViews())
        # The mean over `h` periods has `h` times the relative error of the mean over one.
        q = prior(ph_bl(h; q = 0.05, hv...), PHX)
        @test q.mu == prior(ph_bl(h; q = 0.05, tau = 1 / (PHT / h), hv...), PHX).mu
        @test q.sigma == prior(ph_bl(h; q = 0.05, tau = 1 / (PHT / h), hv...), PHX).sigma
        # The `tau` of a caller does not change, and it scales the error of the mean.
        p = prior(ph_emp(h), PHX).sigma
        a = prior(ph_bl(h; q = 0.05, tau = 1 / PHT, hv...), PHX)
        @test isapprox(q.sigma - p, h .* (a.sigma - p); rtol = 1e-6)
        # One opinion stated over each period gives the same mean to first order.
        u = prior(ph_bl(h), PHX)
        v = prior(ph_bl(h; q = (1 + 0.0005)^h - 1, hv...), PHX)
        @test isapprox(u.mu[1], v.mu[1]; rtol = 0.02)
        @test isapprox(u.sigma[1, 1], v.sigma[1, 1]; rtol = 0.06)
        for f in (ph_fbl, ph_aug)
            u = prior(f(h), PHX, PHF)
            kw = if f === ph_fbl
                (; views = ph_hview(h))
            else
                (; f_views = ph_hview(h),
                 a_views = LinearConstraintEstimator(;
                                                     val = ["A1 == $((1 + 0.0005)^h - 1)"]))
            end
            v = prior(PO.rebuild_struct(f(h), (; kw..., hv...)), PHX, PHF)
            @test isapprox(u.mu, v.mu; rtol = 0.03)
            @test isapprox(u.f_pr.mu, v.f_pr.mu; rtol = 0.03)
            @test ph_rel(u.sigma, v.sigma) < 0.06
        end
        # The Bayesian member weighs the view against the covariance of the returns, so its
        # default `tau` is one over the count in both periods. The update is linear and
        # compounding is not, so the two ways to state one opinion differ by the curvature
        # of the gross return of the view, and `h / T` is outside of it.
        u = prior(ph_bbl(h), PHX, PHF)
        bb(; k...) = prior(PO.rebuild_struct(ph_bbl(h),
                                             (; views = ph_hview(h), hv..., k...)), PHX,
                           PHF)
        v, v_h = bb(), bb(; tau = h / PHT)
        @test v.mu == bb(; tau = 1 / PHT).mu
        curve = (1 + 0.0004)^(2h) - 1
        gap(x) = abs(x.f_pr.mu[1] - u.f_pr.mu[1]) / u.f_pr.mu[1]
        off(x) = abs(x.f_pr.sigma[1, 1] / u.f_pr.sigma[1, 1] - 1)
        @test gap(v) < curve^2 / 2
        @test gap(v_h) > 5 * gap(v)
        @test off(v) < curve
        @test off(v_h) > 10 > curve
        # The joint system over the horizon reads the rule of the lift.
        for hl in PH_RULES
            @test all(isfinite, prior(ph_aug(h; horizon_lift = hl, hv...), PHX, PHF).sigma)
        end
        x, y = [prior(ph_aug(h; l = 2.0, horizon_lift = hl), PHX, PHF) for hl in PH_RULES]
        @test isequal(x.mu, y.mu) && isequal(x.sigma, y.sigma)
    end
    # With no horizon the two periods are one, to the last bit.
    for (f, F) in ((ph_bl, nothing), (ph_fbl, PHF), (ph_bbl, PHF), (ph_aug, PHF))
        a, b = [prior(f(nothing; view_period = vp), PHX, F)
                for vp in (OnePeriodViews(), HorizonViews())]
        @test isequal(a.mu, b.mu) && isequal(a.sigma, b.sigma)
        # The uncertainty of a view follows its confidence on each route.
        for vp in (OnePeriodViews(), HorizonViews())
            f === ph_aug && continue
            lo, hi = [prior(f(21; view_period = vp, views_conf = [c]), PHX, F)
                      for c in (0.01, 0.99)]
            @test !isapprox(lo.mu, hi.mu; rtol = 1e-4)
        end
    end
end

# A solver of the models below, and returns whose assets differ in both moments.
const PH_RATIO_SLV = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                            settings = Dict("verbose" => false,
                                            "max_step_fraction" => 0.85),
                            check_sol = (; allow_local = true, allow_almost = true))
const PH_RATIO_X = let x = randn(StableRNG(1), PHT, PHN)
    0.0005 .+ 0.01 .* x .* range(0.7, 1.4; length = PHN)' .+ range(0, 4e-4; length = PHN)'
end
const PH_RATIO_W = normalize(collect(1.0:PHN), 1)
ph_ratio_prior(h) = prior(EmpiricalPrior(; horizon = h), PH_RATIO_X)
function ph_ratio_opt(pr; ret = ArithmeticReturn())
    return JuMPOptimiser(; pe = pr, slv = PH_RATIO_SLV, ret = ret)
end

@testset "A ratio with a risk of the scenarios reads the return of one period" begin
    w, ret = PH_RATIO_W, ArithmeticReturn()
    pr1 = ph_ratio_prior(1)
    rs = (ConditionalValueatRisk(), LowOrderMoment(), MaximumDrawdown(),
          RiskRatio(; num = StandardDeviation(), den = ConditionalValueatRisk()),
          [StandardDeviation(), ConditionalValueatRisk()],
          GenericValueatRiskRange(;
                                  loss = ValueatRisk(;
                                                     formulation = DistributionValueatRisk()),
                                  gain = ConditionalValueatRisk()))
    for h in (21, 252)
        pr = ph_ratio_prior(h)
        for r in rs
            a = expected_risk_ret_sric(r, ret, w, pr; rf = 1e-4)
            b = expected_risk_ret_sric(r, ret, w, pr1; rf = 1e-4)
            @test all(isapprox.(a, b; rtol = 1e-8))
        end
        # A measure of the moments keeps the horizon for both parts.
        for r in (StandardDeviation(), Variance(),
                  ValueatRisk(; formulation = DistributionValueatRisk()))
            rk, rt, _ = expected_risk_ret_ratio(r, ret, w, pr)
            @test rt ≈ dot(w, pr.mu)
            @test rk ≈ expected_risk(factory(r, pr), w, pr.X)
        end
        @test expected_ratio(StandardDeviation(), ret, w, pr) ≈
              dot(w, pr.mu) / sqrt(dot(w, pr.sigma, w))
        # A return of the scenarios takes the covariance over one period too.
        @test expected_ratio(StandardDeviation(), LogarithmicReturn(), w, pr) ≈
              expected_ratio(StandardDeviation(), LogarithmicReturn(), w, pr1)
        # The value of the measure is the value of the function.
        err = ExpectedReturnRiskRatio(; r = ConditionalValueatRisk())
        @test expected_risk(err, w, pr) ≈
              expected_ratio(ConditionalValueatRisk(), ret, w, pr1)
        # A return that an optimisation resolved holds the mean over the horizon.
        @test expected_ratio(ConditionalValueatRisk(), factory(ret, pr), w, pr) ≈
              expected_ratio(ConditionalValueatRisk(), ret, w, pr1)
        # A mean of the caller stays as it is.
        own = ArithmeticReturn(; mu = fill(0.01, PHN))
        @test expected_ratio(ConditionalValueatRisk(), own, w, pr) ≈
              expected_ratio(ConditionalValueatRisk(), own, w, pr1)
    end
end

@testset "A sum of terms has one period" begin
    w, pr1 = PH_RATIO_W, ph_ratio_prior(1)
    rets = [ArithmeticReturn(), LogarithmicReturn()]
    rs = [StandardDeviation(), ConditionalValueatRisk()]
    out = [ArithmeticReturn(),
           LogarithmicReturn(; settings = JuMPReturnsSettings(; rte = false))]
    for h in (21, 252)
        pr = ph_ratio_prior(h)
        @test expected_return(rets, w, pr) ≈ expected_return(rets, w, pr1)
        @test expected_return(rets, [w, reverse(w)], pr) ≈
              expected_return(rets, [w, reverse(w)], pr1)
        @test expected_risk(rs, w, pr) ≈ expected_risk(rs, w, pr1)
        # A term outside the sum joins nothing, and a term alone keeps the horizon.
        @test expected_return(out, w, pr) ≈ dot(w, pr.mu)
        @test expected_return(ArithmeticReturn(), w, pr) ≈ dot(w, pr.mu)
        @test expected_risk(StandardDeviation(), w, pr) ≈ sqrt(dot(w, pr.sigma, w))
        # A measure that reads no part of the prior leaves the others over the horizon.
        for r in (NoRisk(), TurnoverRiskMeasure(; w = fill(1 / PHN, PHN)))
            @test expected_risk([StandardDeviation(), r], w, pr) ≈
                  sqrt(dot(w, pr.sigma, w)) + expected_risk(r, w, pr)
        end
        hrp(p) = HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = p), r = rs)
        @test optimise(hrp(pr)).w ≈ optimise(hrp(pr1)).w
    end
end

@testset "A co-moment has the period of the quantity that reads it" begin
    w, ret, cvar = PH_RATIO_W, ArithmeticReturn(), ConditionalValueatRisk()
    pe = HighOrderPriorEstimator(; pe = ph_emp(nothing))
    q = prior(pe, PH_RATIO_X)
    ho(h) = PO.assemble_high_order_prior(pe, ph_ratio_prior(h), q.kt, q.sk, q.V)
    pr1 = ho(1)
    ww = kron(w, w)
    rs = (Kurtosis(), Skewness(), NegativeSkewness(), VarianceSkewKurtosis())
    for h in (21, 252)
        pr = ho(h)
        # A ratio of the moments has both parts over the horizon.
        rk, rt, _ = expected_risk_ret_ratio(Kurtosis(), ret, w, pr)
        @test rt ≈ dot(w, pr.mu)
        @test rk ≈ sqrt(dot(ww, pr.kt, ww))
        # A quantity that also reads the scenarios takes the co-moments over one period.
        for r in rs, other in (cvar, MaximumDrawdown())
            @test expected_risk([r, other], w, pr) ≈ expected_risk([r, other], w, pr1)
            @test expected_ratio([r, other], ret, w, pr) ≈
                  expected_ratio([r, other], ret, w, pr1)
        end
        for r in rs
            @test expected_ratio(r, LogarithmicReturn(), w, pr) ≈
                  expected_ratio(r, LogarithmicReturn(), w, pr1)
        end
        r = [Kurtosis(), cvar]
        res = optimise(MeanRisk(; r = r, opt = ph_ratio_opt(pr)))
        res1 = optimise(MeanRisk(; r = r, opt = ph_ratio_opt(pr1)))
        @test isapprox(res.w, res1.w; atol = 1e-3)
        @test isa(optimise(MeanRisk(; r = Kurtosis(), obj = MaximumRatio(),
                                    opt = ph_ratio_opt(pr))).retcode, OptimisationSuccess)
    end
end

@testset "An objective that reads the scenarios does not move with the horizon" begin
    cvar, sd = ConditionalValueatRisk(), StandardDeviation()
    pr1 = ph_ratio_prior(1)
    ucs = DeltaUncertaintySet(; pe = nothing, dmu = 0.1)
    cases = ((cvar, ArithmeticReturn(), MaximumRatio(; rf = 1e-4)),
             ([sd, cvar], ArithmeticReturn(), MaximumRatio()),
             (cvar, ArithmeticReturn(), MaximumUtility(; l = 0.05)),
             ([sd, cvar], ArithmeticReturn(), MinimumRisk()),
             (sd, LogarithmicReturn(), MaximumRatio()),
             (cvar, ArithmeticReturn(; ucs = ucs), MaximumRatio()),
             (cvar, [ArithmeticReturn(), LogarithmicReturn()], MaximumReturn()))
    for h in (21, 252), (r, ret, obj) in cases
        pr = ph_ratio_prior(h)
        res = optimise(MeanRisk(; r = r, obj = obj, opt = ph_ratio_opt(pr; ret = ret)))
        res1 = optimise(MeanRisk(; r = r, obj = obj, opt = ph_ratio_opt(pr1; ret = ret)))
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(res.w, res1.w; atol = 1e-3)
        # The figures of the result are the ones that the model read.
        @test all(isapprox.(expected_risk_ret_ratio(res.r, res.ret, res.w, pr),
                            expected_risk_ret_ratio(res1.r, res1.ret, res.w, pr1);
                            rtol = 1e-6))
    end
    # The moments alone keep the horizon, so the variance ratio moves with it.
    pr = ph_ratio_prior(252)
    res = optimise(MeanRisk(; r = sd, obj = MaximumRatio(), opt = ph_ratio_opt(pr)))
    @test res.ret.mu == pr.mu
    @test res.r.sigma == pr.sigma
    # The budgets and the centring read the same terms.
    for head in ((p -> RiskBudgeting(; r = [sd, cvar], opt = ph_ratio_opt(p))),
                 (p -> NearOptimalCentring(; r = cvar, obj = MaximumRatio(), opt = ph_ratio_opt(p))),
                 (p -> NearOptimalCentring(; r = [sd, cvar], obj = MinimumRisk(), opt = ph_ratio_opt(p))))
        a, b = optimise(head(ph_ratio_prior(21))), optimise(head(pr1))
        @test isapprox(a.w, b.w; atol = 1e-3)
    end
end

@testset "A ratio of an optimisation result has one period" begin
    sd, cvar, lr = StandardDeviation(), ConditionalValueatRisk(), LogarithmicReturn()
    dvar = ValueatRisk(; formulation = DistributionValueatRisk())
    for h in (21, 252)
        pr = ph_ratio_prior(h)
        chol = PO.forward_prior(pr; chol = cholesky(Symmetric(pr.sigma)).U)
        for (r, p) in ((sd, pr), (sd, chol), (dvar, pr), ([sd, Variance()], pr),
                       (RiskRatio(; num = sd, den = dvar), pr))
            # The moments of the horizon beside a return of the scenarios, in a measure that an
            # optimisation filled.
            @test expected_ratio(factory(r, p), lr, PH_RATIO_W, p) ≈
                  expected_ratio(r, lr, PH_RATIO_W, p)
            # The moments of one period, beside a ratio of the horizon.
            one = PO.one_period_prior(p)
            @test expected_ratio(factory(r, one), factory(ArithmeticReturn(), one),
                                 PH_RATIO_W, p) ≈
                  expected_ratio(r, ArithmeticReturn(), PH_RATIO_W, p)
        end
        res = optimise(MeanRisk(; r = sd, obj = MinimumRisk(),
                                opt = ph_ratio_opt(pr; ret = lr)))
        @test expected_ratio(res.r, res.ret, res.w, pr) ≈ expected_ratio(sd, lr, res.w, pr)
        res = optimise(MeanRisk(; r = cvar, obj = MaximumRatio(), opt = ph_ratio_opt(pr)))
        @test expected_ratio(sd, res.ret, res.w, pr) ≈
              expected_ratio(sd, ArithmeticReturn(), res.w, pr)
        # A moment of the caller stays.
        own = Variance(; sigma = 2 * pr.sigma)
        @test first(expected_risk_ret_ratio(own, lr, PH_RATIO_W, pr)) ≈
              2 * dot(PH_RATIO_W, pr.sigma, PH_RATIO_W)
        # A sample of `T` periods holds `T / h` ratios over the horizon.
        sr = expected_ratio(sd, ArithmeticReturn(), PH_RATIO_W, pr)
        @test expected_sric(sd, ArithmeticReturn(), PH_RATIO_W, pr) ≈
              sr - h * PHN / (PHT * sr)
        sr = expected_ratio(cvar, lr, PH_RATIO_W, pr)
        @test expected_sric(cvar, lr, PH_RATIO_W, pr) ≈ sr - PHN / (PHT * sr)
    end
    # With no horizon each period is one observation.
    pr = ph_ratio_prior(nothing)
    sr = expected_ratio(sd, ArithmeticReturn(), PH_RATIO_W, pr)
    @test expected_sric(sd, ArithmeticReturn(), PH_RATIO_W, pr) == sr - PHN / (PHT * sr)
end

@testset "A term that moves keeps its settings and its rows" begin
    pr = ph_ratio_prior(21)
    ret = ArithmeticReturn(; settings = JuMPReturnsSettings(; scale = 3.0))
    res = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(),
                            opt = ph_ratio_opt(pr; ret = ret)))
    @test res.ret.settings.scale == 3.0
    sd = StandardDeviation(; settings = RiskMeasureSettings(; scale = 2.0))
    res = optimise(MeanRisk(; r = sd, obj = MaximumRatio(),
                            opt = ph_ratio_opt(pr; ret = LogarithmicReturn())))
    @test res.r.settings.scale == 2.0
    # The bound over the horizon repeats no row of the risk contributions.
    rc = LinearConstraintEstimator(; val = ["A1 >= 0.2"])
    rows(p) = begin
        v = Variance(; rc = rc, settings = RiskMeasureSettings(; ub = 1.0))
        opt = JuMPOptimiser(; pe = p, slv = PH_RATIO_SLV, sets = ph_sets)
        m = optimise(MeanRisk(; r = [v, ConditionalValueatRisk()], opt = opt)).model
        PO.JuMP.num_constraints(m; count_variable_in_set_constraints = false)
    end
    @test rows(pr) == rows(ph_ratio_prior(nothing))
end

# It needs an argument, so that a census of the measures that a call with no arguments builds
# does not find it when the two files share a process.
struct PHOwnMeasure <: PO.AbstractNonOptimisationRiskMeasure
    name::Symbol
end
struct PHOwnReturn <: PO.AbstractJuMPReturnsEstimator
    settings::JuMPReturnsSettings
end
@testset "An estimator of a user states the parts that it reads" begin
    pr, ret = ph_ratio_prior(21), PHOwnReturn(JuMPReturnsSettings())
    @test PO.joint_period_prior(ph_ratio_prior(nothing), PHOwnMeasure(:own), ret).horizon ===
          nothing
    @test_throws ArgumentError PO.joint_period_prior(pr, PHOwnMeasure(:own))
    @test_throws MethodError PO.joint_period_prior(pr, ret)
    PO.prior_reads(::PHOwnMeasure) = (true, false)
    PO.prior_reads(::PHOwnReturn) = (false, true)
    @test Base.invokelatest(PO.joint_period_prior, pr, PHOwnMeasure(:own)) === pr
    @test isnothing(Base.invokelatest(PO.joint_period_prior, pr, PHOwnMeasure(:own), ret).horizon)
end

@testset "A bound alone keeps the horizon" begin
    h = 252
    pr, pr1 = ph_ratio_prior(h), ph_ratio_prior(1)
    cvar, w = ConditionalValueatRisk(), PH_RATIO_W
    free = optimise(MeanRisk(; r = cvar, obj = MaximumRatio(), opt = ph_ratio_opt(pr)))
    lb = 1.1 * dot(free.w, pr.mu)
    ret = ArithmeticReturn(; settings = JuMPReturnsSettings(; lb = lb))
    res = optimise(MeanRisk(; r = cvar, obj = MaximumRatio(),
                            opt = ph_ratio_opt(pr; ret = ret)))
    @test isapprox(dot(res.w, pr.mu), lb; rtol = 1e-5)
    # The result reports the return of one period, and the term of the bound adds nothing.
    @test expected_return(res.ret, res.w, pr) ≈ dot(res.w, pr1.mu)
    # A bound of the risk does the same, and the result holds one measure for each of the
    # caller.
    sd(; k...) = StandardDeviation(; settings = RiskMeasureSettings(; k...))
    free = optimise(MeanRisk(; r = [sd(), cvar], obj = MaximumReturn(),
                             opt = ph_ratio_opt(pr)))
    ub = 0.8 * sqrt(dot(free.w, pr.sigma, free.w))
    for r in ([sd(; ub = ub), cvar], [cvar, sd(; ub = ub)])
        res = optimise(MeanRisk(; r = r, obj = MaximumReturn(), opt = ph_ratio_opt(pr)))
        @test isapprox(sqrt(dot(res.w, pr.sigma, res.w)), ub; rtol = 1e-4)
        @test length(res.r) == 2
        @test expected_risk(res.r, res.w, pr) ≈ expected_risk([sd(), cvar], res.w, pr1)
    end
    # One measure, and one term of the caller.
    res = optimise(MeanRisk(; r = sd(; ub = ub), obj = MaximumUtility(; l = 1e-3),
                            opt = ph_ratio_opt(pr; ret = LogarithmicReturn())))
    @test isa(res.r, StandardDeviation)
    @test res.r.settings.ub == ub
    @test sqrt(dot(res.w, pr.sigma, res.w)) <= ub * (1 + 1e-4)
    # A frontier of the return sweeps the mean over the horizon.
    ret = ArithmeticReturn(; settings = JuMPReturnsSettings(; lb = Frontier(; N = 3)))
    res = optimise(MeanRisk(; r = cvar, obj = MaximumUtility(),
                            opt = ph_ratio_opt(pr; ret = ret)))
    @test issorted([dot(wi, pr.mu) for wi in res.w]; lt = (a, b) -> a < b - 1e-6)
    @test maximum(wi -> dot(wi, pr.mu), res.w) > 0.9 * maximum(pr.mu)
    # A tail with a bound, in a range of two tails of the moments.
    tail(; k...) = ValueatRisk(; formulation = DistributionValueatRisk(),
                               settings = RiskMeasureSettings(; k...))
    @test PO.states_risk_bound(GenericValueatRiskRange(; loss = tail(; ub = 0.1),
                                                       gain = tail()))
    @test !PO.states_risk_bound(GenericValueatRiskRange(; loss = tail(), gain = tail()))
end

# A range of a user that states its tails and the parts that it reads, and no `factory`.
struct PHOwnRange{T1, T2, T3} <: PO.AbstractRangeRiskMeasure
    settings::T1
    loss::T2
    gain::T3
end
PHOwnRange(; settings, loss, gain) = PHOwnRange(settings, loss, gain)
PO.risk_input_kind(::PHOwnRange) = PO.WeightsReturnsFeesInput()
PO.supports_precomputed_returns(::PHOwnRange) = false
PO.range_tails(r::PHOwnRange) = PO.RangeTails(r.loss, r.gain)
PO.range_risk_key(::PHOwnRange) = :ph_own_range_risk_
PO.prior_reads(r::PHOwnRange) = PO.prior_reads(r.loss) .| PO.prior_reads(r.gain)

@testset "One measure that joins the moments and the scenarios" begin
    off = RiskMeasureSettings(; rke = false)
    dvar = ValueatRisk(; settings = off, formulation = DistributionValueatRisk())
    cvar = ConditionalValueatRisk(; settings = off)
    range_of(s = RiskMeasureSettings()) = GenericValueatRiskRange(; settings = s,
                                                                  loss = dvar, gain = cvar)
    w, pr, pr1 = PH_RATIO_W, ph_ratio_prior(21), ph_ratio_prior(1)
    # A slot that the caller filled from the prior takes the moment over one period.
    sd = StandardDeviation()
    for r in
        (RiskRatio(; num = sd, den = cvar), [sd, ConditionalValueatRisk()], range_of())
        @test expected_risk(factory(r, pr), w, pr) ≈ expected_risk(r, w, pr1)
        q, p = PO.joint_period_inputs(pr, factory(r, pr))
        @test isnothing(p.horizon)
        @test !PO.holds_moments(q)
        @test expected_risk(PO.resolve_ucs_measure(factory(r, pr), pr, nothing, nothing), w,
                            pr.X) ≈ expected_risk(r, w, pr1)
    end
    # A moment of the caller, and a measure of the moments alone, keep what they hold.
    own = [StandardDeviation(; sigma = 2 * pr.sigma), ConditionalValueatRisk()]
    @test PO.joint_period_inputs(pr, own)[1] === own
    r = factory(sd, pr)
    @test PO.joint_period_inputs(pr, r) === (r, pr)
    p0 = ph_ratio_prior(nothing)
    @test PO.joint_period_inputs(p0, own) === (own, p0)
    solve(r, p; k...) = optimise(MeanRisk(; r = r, k..., opt = ph_ratio_opt(p)))
    a, b = solve(factory(range_of(), pr), pr), solve(range_of(), pr1)
    @test isapprox(a.w, b.w; atol = 1e-3)
    # A range of a user fits its tails on the prior over one period.
    usv = UncertaintySetVariance(; settings = off,
                                 ucs = DeltaUncertaintySet(; pe = nothing))
    for loss in (dvar, usv)
        a, b = [solve(PHOwnRange(RiskMeasureSettings(), loss, cvar), p) for p in (pr, pr1)]
        @test isa(a.retcode, OptimisationSuccess)
        @test isapprox(a.w, b.w; atol = 1e-5)
    end
    # A tracking error of such a measure.
    wb = WeightsTracking(; w = fill(1 / PHN, PHN))
    for tracking in (IndependentVariableTracking(), DependentVariableTracking()),
        fill_slots in (identity, r -> factory(r, pr))

        a, b = map(((pr, fill_slots(range_of())), (pr1, range_of()))) do (p, r)
            tr = RiskTrackingError(; tr = wb, r = r, err = 0.004, tracking = tracking)
            opt = JuMPOptimiser(; pe = p, slv = PH_RATIO_SLV, tr = tr)
            return optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumReturn(),
                                     opt = opt))
        end
        @test isa(a.retcode, OptimisationSuccess)
        @test isapprox(a.w, b.w; atol = 1e-3)
    end
    # A ceiling of a programme Allocation Set.
    rd = ReturnsResult(; nx = ["A$i" for i in 1:PHN], X = PH_RATIO_X)
    x0 = fill(1 / PHN, PHN)
    ub = 1.02 * expected_risk(range_of(), x0, pr1)
    a, b = map((21, 1)) do h
        set = ProgrammeAllocationSet(; slv = PH_RATIO_SLV, pe = ph_emp(h),
                                     r = range_of(RiskMeasureSettings(; ub = ub)))
        set = PO.resolve_allocation_set(set, PHN, false, Float64)
        step = PO.ProjectionStep(; rows = rd, ts = 1)
        return PO.project(EuclideanProjection(), set, [zeros(PHN - 1); 1.0], x0, nothing,
                          step)
    end
    @test isapprox(expected_risk(range_of(), a, pr1), ub; rtol = 1e-4)
    @test isapprox(a, b; atol = 1e-3)
end

@testset "A horizon keeps the element type of the prior" begin
    pr = prior(ph_bl(21.0; tau = 0.05f0, rf = 0.0f0, views_conf = [0.5f0]), Float32.(PHX))
    @test eltype(pr.sigma) === Float32
    for k in (nothing, 21.0)
        @test eltype(PO.process_covariance(k, pr, pr.sigma)) === Float32
    end
    @test PO.view_mean_count(nothing, 21.0, 1500.0f0) === 1500.0f0 / 21.0f0
end

@testset "The parts of a prior that a measure reads" begin
    sd, cvar = StandardDeviation(), ConditionalValueatRisk()
    reads = PO.prior_reads
    dvar = ValueatRisk(; formulation = DistributionValueatRisk())
    for r in (sd, Variance(), dvar, Kurtosis(), VarianceSkewKurtosis())
        @test reads(r) == (true, false)
    end
    for r in (cvar, LowOrderMoment(), MaximumDrawdown(), MeanReturn(),
              MeanReturnRiskRatio(; r = cvar), PO.GainTail(cvar))
        @test reads(r) == (false, true)
    end
    @test reads(NoRisk()) == (false, false)
    @test reads(NonOptimisationRiskRatio(; num = [sd, cvar], den = cvar)) == (true, true)
    @test reads(RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = PH_RATIO_W), r = sd)) ==
          (true, false)
    @test reads(ExpectedReturn()) == (true, false)
    @test reads(ExpectedReturnRiskRatio(; r = cvar)) == (true, true)
    @test reads(NoReturn()) == (false, false)
    # No horizon is the prior itself.
    pr = ph_ratio_prior(nothing)
    @test PO.joint_period_prior(pr, ExpectedReturnRiskRatio(; r = cvar)) === pr
end
