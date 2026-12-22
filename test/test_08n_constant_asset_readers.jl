#=
A constant asset, such as cash, has a variance of exactly zero since #2869. This file tests the
readers of such an asset that each needed a rule of their own: the pool of the Hill estimate
(#2976), the time-series regressions (#2975), the slots that hold a radius or a penalty (#2974)
and the four Black-Litterman priors (#2973).
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra, Clarabel,
      JuMP, Logging
using PortfolioOptimisers.GLM: Gamma, LogLink, IdentityLink, Normal

const CAR = PortfolioOptimisers

# Returns with three factors, and the same returns with cash as asset 5.
function cash_fixture(; T = 250, N = 11, c = 0.0003)
    rng = StableRNG(2973)
    F = 0.008 .* randn(rng, T, 3)
    X = F * (0.5 .+ 0.5 .* randn(rng, 3, N)) .+ 0.01 .* randn(rng, T, N) .+ 0.0004
    return (; F, X, c, T, N, Xc = hcat(X[:, 1:4], fill(c, T), X[:, 5:end]),
            keep = setdiff(1:(N + 1), 5))
end

#=
The mean and the covariance term of the master equations in `BigFloat`, with each variance of
zero replaced by `t`. The limit as `t` goes to zero is the posterior that the readers state.
=#
function view_limit(mu, S, P, Q, tau, conf, h = tau; t = big"1e-40")
    S = Matrix{BigFloat}(S)
    for i in axes(S, 1)
        S[i, i] = iszero(S[i, i]) ? t : S[i, i]
    end
    s = isnothing(conf) ? 1 : inv.(big.(conf)) .- 1
    V = P * S * transpose(P)
    G = h * S * transpose(P) / (h * V + Diagonal(tau .* s .* diag(V)))
    return mu + G * (Q - P * mu), h * S - G * P * (h * S)
end

@testset "A view on a constant gives the limit of its variance (#2973)" begin
    (; F, X, Xc, c, T, N) = cash_fixture(; T = 120, N = 6)
    n, tau, q = N + 1, 0.05, 0.001
    row(n, ps...) = [(k = findfirst(p -> first(p) == j, ps);
                      isnothing(k) ? 0.0 : last(ps[k])) for _ in 1:1, j in 1:n]
    views(P, Q) = BlackLittermanViews(; P = P, Q = Q)
    # The views over an axis whose variable `z` is constant.
    cases(n, z) = (; one = (row(n, z => 1.0), [q]), short = (row(n, z => -2.0), [-3 * q]),
                   mixed = (row(n, 1 => 1.0, z => -1.0), [q]),
                   both = ([row(n, 1 => 1.0, z => -1.0); row(n, z => 1.0)], [q, 2 * q]),
                   beside = ([row(n, z => 1.0); row(n, 1 => 1.0);
                              row(n, 1 => 1.0, 3 => -1.0)], [q, 0.002, 0.0005]),
                   agree = ([row(n, z => 1.0); row(n, z => 1.0)], [q, q]),
                   conflict = ([row(n, z => 1.0); row(n, z => 1.0)], [q, -q]))
    confs(Q) = (nothing, 0.75, [0.3, 0.9, 0.6][1:length(Q)])
    bl(P, Q, conf = nothing; tau = tau) = BlackLittermanPrior(; pe = EmpiricalPrior(),
                                                              views = views(P, Q),
                                                              views_conf = conf, tau = tau)
    ap = prior(EmpiricalPrior(), Xc)
    @testset "The numbers of the issue" begin
        P = row(n, 5 => 1.0)
        for tau in (nothing, 0.05, 1.0)
            @test isapprox(prior(bl(P, [q]; tau = tau), Xc).mu[5], 0.00065; rtol = 1e-12)
            @test isapprox(prior(bl(P, [q], 0.75; tau = tau), Xc).mu[5], 0.000825;
                           rtol = 1e-12)
        end
        pr = prior(bl(P, [q]), Xc)
        keep = setdiff(1:n, 5)
        @test pr.mu[keep] == ap.mu[keep]
        # The fit used a view, so the covariance keeps the term of estimation error.
        @test isapprox(pr.sigma, (1 + tau) * ap.sigma; rtol = 1e-10)
        # Two views that conflict with no confidence share the distance to the prior mean.
        P2 = [P; P]
        @test isapprox(prior(bl(P2, [q, -q]), Xc).mu[5], c / 3; rtol = 1e-10)
        # A name resolves as a precomputed row does.
        nx = ["a$i" for i in 1:n]
        named = BlackLittermanPrior(; pe = EmpiricalPrior(), tau = tau,
                                    views = LinearConstraintEstimator(; val = "a5 == $q"),
                                    sets = UniverseSets(; dict = Dict("nx" => nx)))
        @test prior(named, Xc).mu == pr.mu
    end
    @testset "Black-Litterman, view $k, confidence $j" for (k, (P, Q)) in
                                                           pairs(cases(n, 5)),
                                                           (j, conf) in enumerate(confs(Q))

        pr = prior(bl(P, Q, conf), Xc)
        m, S = view_limit(ap.mu, ap.sigma, P, Q, tau, conf)
        @test isapprox(pr.mu, m; rtol = 1e-10)
        @test isapprox(pr.sigma, ap.sigma + S; rtol = 1e-10)
        @test iszero(pr.sigma[5, :]) && iszero(pr.sigma[:, 5])
    end
    @testset "A view across two constants" begin
        X2 = hcat(Xc, fill(0.0001, T))
        ap2 = prior(EmpiricalPrior(), X2)
        P = [row(n + 1, 5 => 1.0, n + 1 => -1.0); row(n + 1, 2 => 1.0, n + 1 => 1.0)]
        for conf in confs([q, q])
            pr = prior(bl(P, [q, q], conf), X2)
            m, _ = view_limit(ap2.mu, ap2.sigma, P, [q, q], tau, conf)
            @test isapprox(pr.mu, m; rtol = 1e-10)
        end
    end
    @testset "The ends of the confidence" begin
        P = row(n, 5 => 1.0)
        for v in (0.0, 1.0)
            @test_throws DomainError bl(P, [q], v)
        end
        @test isapprox(prior(bl(P, [q], 1 - 1e-12), Xc).mu[5], q; rtol = 1e-10)
        @test isapprox(prior(bl(P, [q], 1e-12), Xc).mu[5], c; rtol = 1e-10)
        # Two sure views that conflict meet at their centre.
        @test isapprox(prior(bl([P; P], [q, 3 * q], 1 - 1e-9), Xc).mu[5], 2 * q;
                       rtol = 1e-6)
    end
    Fc = hcat(F[:, 1], fill(c, T), F[:, 3])
    fp = prior(EmpiricalPrior(), Fc)
    @testset "Factor priors, view $k, confidence $j" for (k, (P, Q)) in pairs(cases(3, 2)),
                                                         (j, conf) in enumerate(confs(Q))

        kw = (; views = views(P, Q), views_conf = conf, tau = tau)
        fb = prior(FactorBlackLittermanPrior(; pe = EmpiricalPrior(), kw...), X, Fc)
        m, S = view_limit(fp.mu, fp.sigma, P, Q, tau, conf)
        @test isapprox(fb.fpr.mu, m; rtol = 1e-10)
        @test isapprox(fb.fpr.sigma, fp.sigma + S; rtol = 1e-10)
        @test isapprox(fb.mu, fb.rr.M * fb.fpr.mu + fb.rr.b; rtol = 1e-10)
        # The precision sum of this member reads the prior covariance with no `tau`.
        bb = prior(BayesianBlackLittermanPrior(; pe = FactorPrior(; pe = EmpiricalPrior()),
                                               kw...), X, Fc)
        m, S = view_limit(fp.mu, fp.sigma, P, Q, tau, conf, 1)
        @test isapprox(bb.fpr.mu, m; rtol = 1e-8)
        @test isapprox(bb.fpr.sigma, S; rtol = 1e-8)
        @test isapprox(bb.mu, bb.rr.M * bb.fpr.mu + bb.rr.b; rtol = 1e-8)
    end
    @testset "The equilibrium mean of a constant factor is the rate" begin
        fb = prior(FactorBlackLittermanPrior(; pe = EmpiricalPrior(), l = 2, rf = 0.0002,
                                             tau = tau,
                                             views = views(row(3, 2 => 1.0), [q])), X, Fc)
        @test isapprox(fb.fpr.mu[2], (0.0002 + q) / 2; rtol = 1e-10)
    end
    @testset "The joint system, view $k" for k in keys(cases(n, 5))
        (Pa, Qa), (Pf, Qf) = cases(n, 5)[k], cases(3, 2)[k]
        for (ca, cf) in ((nothing, 0.6), (0.75, nothing), (0.75, last(confs(Qf))))
            pr = prior(AugmentedBlackLittermanPrior(; a_pe = EmpiricalPrior(),
                                                    f_pe = EmpiricalPrior(),
                                                    a_views = views(Pa, Qa),
                                                    f_views = views(Pf, Qf),
                                                    a_views_conf = ca, f_views_conf = cf,
                                                    tau = tau), Xc, Fc)
            M = pr.rr.M
            Sa, Sf = big.(ap.sigma), big.(fp.sigma)
            Sa[5, 5] = Sf[2, 2] = big"1e-40"
            S0 = [Sa M*Sf; Sf*M' Sf]
            P = [Pa zeros(size(Pa, 1), 3); zeros(size(Pf, 1), n) Pf]
            conf = vcat((isnothing(v) ? fill(0.5, length(Q)) : v .* ones(length(Q))
                         for (v, Q) in ((ca, Qa), (cf, Qf)))...)
            m, S = view_limit([ap.mu; fp.mu], S0, P, [Qa; Qf], tau, conf)
            @test isapprox(pr.mu, m[1:n]; rtol = 1e-8)
            @test isapprox(pr.fpr.mu, m[(n + 1):end]; rtol = 1e-8)
            @test isapprox(pr.sigma, (S0 + S)[1:n, 1:n]; rtol = 1e-8)
        end
    end
    @testset "The step that the four members share" begin
        system(P, Q, S, conf) = CAR.bl_preroll(views(P, Q), nothing, conf, S, tau, T,
                                               Float64, false)
        mv = CAR.positive_variance_mask(ap.sigma)
        P, Q = cases(n, 5).beside
        blp = system(P, Q, ap.sigma, [0.2, 0.4, 0.6])
        # With no constant, no view, or no view on a constant alone, nothing changes.
        for (a, b) in ((nothing, blp), (mv, nothing),
                       (mv, system(cases(n, 5).mixed..., ap.sigma, nothing)))
            s, mu = CAR.constant_view_update(a, b, ap.mu)
            @test s === b && mu === ap.mu
        end
        mu0 = copy(ap.mu)
        s, mu = CAR.constant_view_update(mv, blp, ap.mu)
        @test ap.mu == mu0 && mu[5] != mu0[5]
        @test s.P == P[2:3, :] && s.Q == Q[2:3] && s.views_conf == [0.4, 0.6]
        @test s.omega == blp.omega[2:3, 2:3]
        # A row of zeros is not a view on a constant, and it still has no answer.
        z, _ = CAR.constant_view_update(mv, system(row(n), [q], ap.sigma, nothing), ap.mu)
        @test size(z.P, 1) == 1
        @test_throws SingularException prior(bl(row(n), [q]), Xc)
        # A factor with no moment drops its view, and the confidence of the view with it.
        Sn = copy(fp.sigma)
        Sn[1, :] .= Sn[:, 1] .= NaN
        r = CAR.bl_ready_preroll(views([1.0 0 0; 0 1 0], [q, q]), nothing, [0.2, 0.6], Sn,
                                 tau, T, Float64, false, BitVector([0, 1, 1]))
        @test r.views_conf == [0.6] && r.P == [1.0 0.0]
        # A loading on a constant factor takes the change of its mean to the asset.
        Sa, Sf, M = [4.0 1.0; 1.0 3.0], [2.0 0.0; 0.0 0.0], [0.5 1.5; -1.0 0.7]
        fs = system([0.0 1.0], [3.0], Sf, 0.75)
        a, f, mu = CAR.joint_constant_view_update(nothing, fs, [1.0, 2.0, 0.5, 1.0], Sa, Sf,
                                                  M)
        St = big.(Sf) + Diagonal([0, big"1e-40"])
        m, _ = view_limit([1.0, 2.0, 0.5, 1.0], [Sa M*St; St*M' St], [0.0 0.0 0.0 1.0],
                          [3.0], tau, 0.75)
        @test isapprox(mu, m; rtol = 1e-12)
        @test isnothing(a) && isempty(f.Q)
    end
end
