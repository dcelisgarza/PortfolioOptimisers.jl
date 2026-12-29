#=
The centre that a `Covariance` fits is an estimated mean for its inner estimator (#2982).

`AnalyticalNonlinearShrinkage` of CovarianceEstimation.jl counts one observation less only when
`mean === nothing`. A `Covariance` gives its inner estimator the centre of its field `me`, so the
estimator took an estimated mean as a known one. With at least as many assets as observations, it
kept a zero eigenvalue and gave a singular matrix.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra
using CovarianceEstimation: AnalyticalNonlinearShrinkage, LinearShrinkage,
                            DiagonalUnequalVariance, BiweightMidcovariance,
                            WoodburyEstimator, NormLossCov

const FCM = PortfolioOptimisers

# Daily returns with one market factor.
function fitted_centre_sample(rng, T, N)
    b = 1 .+ 0.3 .* randn(rng, N)
    return 0.0005 .+ 0.008 .* randn(rng, T) .* transpose(b) .+ 0.01 .* randn(rng, T, N)
end
# The matrix of the package with one observation less, about any centre `mu`.
function fitted_centre_reference(ans, X, mu)
    S = cov(SimpleCovariance(; corrected = ans.corrected), X; mean = mu)
    return cov(AnalyticalNonlinearShrinkage(eigen(S); corrected = ans.corrected), X)
end
least(S) = minimum(eigvals(Symmetric(Matrix(S))))

@testset "The fitted centre of a Covariance is an estimated mean (#2982)" begin
    rng = StableRNG(2982)
    X = fitted_centre_sample(rng, 40, 60)
    mu = mean(SimpleExpectedReturns(), X)
    ans = AnalyticalNonlinearShrinkage()
    @testset "The sample mean gives the matrix of the package with no mean" begin
        # With about as many assets as observations, the least eigenvalue of the sample is very
        # small, and the formula of the package magnifies the last bits of its input. Two centres
        # that differ in the last bit then differ by 1e-2 in the matrix, so the reference takes
        # the decomposition about the same centre.
        for N in (40, 41, 60), corrected in (false, true)
            Xn = X[:, 1:N]
            est = AnalyticalNonlinearShrinkage(; corrected = corrected)
            S = cov(Covariance(; ce = est), Xn)
            @test isapprox(S,
                           fitted_centre_reference(est, Xn,
                                                   mean(SimpleExpectedReturns(), Xn));
                           rtol = 1e-6)
            @test least(S) > 0.1 * least(cov(est, Xn)) > 0
        end
        for corrected in (false, true)
            est = AnalyticalNonlinearShrinkage(; corrected = corrected)
            ref = cov(est, X)
            ce = Covariance(; ce = est)
            @test isapprox(cov(ce, X), ref; rtol = 1e-6)
            @test isapprox(cor(ce, X), cor(est, X); rtol = 1e-6)
            @test isapprox(cov(ce, transpose(X); dims = 2), ref; rtol = 1e-6)
        end
        S32 = cov(Covariance(; ce = ans), Float32.(X))
        @test eltype(S32) == Float32
        @test isapprox(S32, cov(ans, X); rtol = 1e-2)
        # The centre read as a known mean is the defect.
        @test abs(least(cov(ans, X; mean = mu))) < 1e-8 * least(cov(ans, X))
    end
    @testset "Weights" begin
        fw = FrequencyWeights(ones(Int, 40))
        ref = cov(ans, X)
        @test isapprox(cov(Covariance(; w = fw, ce = GeneralCovariance(; ce = ans)), X),
                       ref; rtol = 1e-6)
        # The weights of `me` alone move the centre, and it stays an estimated mean.
        ew = eweights(1:40, 0.05; scale = true)
        me = SimpleExpectedReturns(; w = ew)
        S = cov(Covariance(; me = me, ce = ans), X)
        @test isapprox(S, fitted_centre_reference(ans, X, mean(me, X)); rtol = 1e-6)
        @test least(S) > 0.1 * least(ref)
        # Weights that are not counts reach the package at their Kish count, here 30.1. The
        # package rounds it down, and the fitted centre takes one observation.
        Sw = cov(SimpleCovariance(), X, ew; mean = mean(me, X))
        ref_w = cov(AnalyticalNonlinearShrinkage(eigen(Sw)), zeros(1, 60), fweights([30]))
        for ce in (GeneralCovariance(; ce = ans), ans)
            @test isapprox(cov(Covariance(; w = ew, ce = ce), X), ref_w; rtol = 1e-6)
        end
    end
    @testset "A fitted centre off the affine hull" begin
        # A small shift from the sample mean leaves a very small eigenvalue under the full count.
        for me in (ExcessExpectedReturns(; rf = 1e-5), MedianExpectedReturns())
            m = mean(me, X)
            S = cov(Covariance(; me = me, ce = ans), X)
            @test isapprox(S, fitted_centre_reference(ans, X, m); rtol = 1e-6)
            @test least(S) > 0.1 * least(cov(ans, X))
        end
        m = mean(ExcessExpectedReturns(; rf = 1e-5), X)
        @test least(cov(ans, X; mean = m)) < 0.1 * least(cov(ans, X))
    end
    @testset "A stated centre is a known mean" begin
        z = zeros(1, 60)
        v = fill(0.0005, 60)
        zero_me = CustomValueExpectedReturns(; val = 0.0)
        for (me, m) in ((zero_me, z), (WindowedExpectedReturns(; me = zero_me), z),
                        (CustomValueExpectedReturns(; val = v), transpose(v)),
                        (ExcessExpectedReturns(; me = zero_me, rf = -0.0005), transpose(v)))
            @test !FCM.centre_is_fitted(me)
            @test isapprox(cov(Covariance(; me = me, ce = ans), X), cov(ans, X; mean = m);
                           rtol = 1e-6)
        end
        @test isapprox(cov(Covariance(; ce = ans), X; mean = z), cov(ans, X; mean = z);
                       rtol = 1e-6)
        # The count moves the matrix, so the tolerance tells the two counts apart.
        @test !isapprox(cov(ans, X; mean = z), fitted_centre_reference(ans, X, z);
                        rtol = 1e-6)
        @test FCM.centre_is_fitted(ExcessExpectedReturns())
        @test FCM.centre_is_fitted(WindowedExpectedReturns())
        @test FCM.centre_is_fitted(CustomValueExpectedReturns(; val = X -> vec(mean(X))))
        # The clipped returns of a semi-covariance are read about zero.
        semi = Covariance(; deviation = DownsideDeviation(), ce = ans)
        @test isapprox(cov(semi, X), cov(ans, min.(X .- mu, 0); mean = 0.0); rtol = 1e-6)
        @test FCM.fitted_centre_estimator(semi, 1) === semi
    end
    @testset "The degrees of freedom of a fitted centre" begin
        # The formula of the package reads the count from the frequency weight of one row.
        function counted(S, eta)
            return cov(AnalyticalNonlinearShrinkage(eigen(S)), zeros(1, size(S, 1)),
                       fweights([eta]); mean = zeros(1, size(S, 1)))
        end
        ew = eweights(1:40, 0.05; scale = true)
        S0 = cov(SimpleCovariance(), X; mean = mu)
        for me in (SimpleExpectedReturns(), SimpleExpectedReturns(; w = ew),
                   MedianExpectedReturns(), ShrunkExpectedReturns())
            Sm = cov(SimpleCovariance(), X; mean = mean(me, X))
            for d in 0:3
                S = cov(Covariance(; me = me, ce = ans, ddof = d), X)
                @test isapprox(S, counted(Sm, 40 - d); rtol = 1e-6)
            end
            @test cov(Covariance(; me = me, ce = ans, ddof = 1), X) ==
                  cov(Covariance(; me = me, ce = ans), X)
        end
        @test !isapprox(counted(S0, 39), counted(S0, 37); rtol = 1e-3)
        # At `n - ddof` assets the sample keeps its rank, and the count is `n`.
        for (N, eta) in ((37, 40), (38, 37), (39, 37))
            Xn = X[:, 1:N]
            Sn = cov(SimpleCovariance(), Xn; mean = mu[:, 1:N])
            @test isapprox(cov(Covariance(; ce = ans, ddof = 3), Xn), counted(Sn, eta);
                           rtol = 1e-6)
        end
        # A frequency weight counts observations, so the count is the sum of the weights less
        # `ddof`. A repeated row adds no rank: 20 rows give the rank 19, and the count of 28 gives
        # a singular matrix. `ddof = 11` states the rank.
        fw = FrequencyWeights(repeat([1, 2], 10))
        Xw = X[1:20, :]
        Sw = cov(SimpleCovariance(), Xw, fw;
                 mean = mean(SimpleExpectedReturns(; w = fw), Xw))
        for d in (2, 11)
            ce = Covariance(; w = fw, ce = GeneralCovariance(; ce = ans), ddof = d)
            @test isapprox(cov(ce, Xw), counted(Sw, 30 - d); rtol = 1e-6)
            @test (least(cov(ce, Xw)) > 1e-8) == (d == 11)
        end
        # A given centre takes no degree of freedom, whatever `ddof` holds.
        z = zeros(1, 60)
        zero_me = CustomValueExpectedReturns(; val = 0.0)
        for ce in (Covariance(; me = zero_me, ce = ans, ddof = 3),
                   Covariance(; me = zero_me, ce = ans, ddof = 0))
            @test isapprox(cov(ce, X), cov(ans, X; mean = z); rtol = 1e-6)
        end
        @test isapprox(cov(Covariance(; ce = ans, ddof = 3), X; mean = z),
                       cov(ans, X; mean = z); rtol = 1e-6)
        # An estimator that does not read a count keeps its matrix.
        for ce in (GeneralCovariance(), LinearShrinkage(DiagonalUnequalVariance()))
            @test cov(Covariance(; ce = ce, ddof = 3), X) == cov(Covariance(; ce = ce), X)
        end
        @test cov(Covariance(; deviation = DownsideDeviation(), ce = ans, ddof = 3), X) ==
              cov(Covariance(; deviation = DownsideDeviation(), ce = ans), X)
        # The outer estimator fits the centre, so its field is the one that counts.
        @test cov(Covariance(; ce = Covariance(; ce = ans, ddof = 3), ddof = 2), X) ==
              cov(Covariance(; ce = ans, ddof = 2), X)
        @test_throws DomainError Covariance(; ddof = -1)
        @test_throws DomainError cov(Covariance(; ce = ans, ddof = 40), X)
        @test_throws "must be at least 12" cov(Covariance(; ce = ans, ddof = 35), X)
        @test_throws SingularFitError cov(Covariance(; ce = ans, ddof = 35), X)
        # The field follows a view and a factory, and prints where it is not the default.
        ce = Covariance(; ce = ans, ddof = 2)
        @test FCM.port_opt_view(ce, 1:3).ddof == 2
        @test FCM.factory(ce, FrequencyWeights(ones(Int, 40))).ddof == 2
        @test occursin("ddof", sprint(show, MIME("text/plain"), ce))
        @test !occursin("ddof", sprint(show, MIME("text/plain"), Covariance()))
    end
    @testset "An estimator that passes the centre on" begin
        for ce in (GeneralCovariance(; ce = ans), Covariance(; ce = ans),
                   PortfolioOptimisersCovariance(; ce = Covariance(; ce = ans)),
                   CorrelationCovariance(; ce = ans), WindowedCovariance(; ce = ans),
                   GeodesicShrinkageCovariance(; ce = ans), GraphicalLassoCovariance(; ce = ans),
                   ThresholdedCovariance(; ce = ans, pdm = nothing))
            @test isapprox(cov(Covariance(; ce = ce), X), cov(ce, X); rtol = 1e-6)
        end
        iv = ImpliedVolatility(; ce = ans, ppy = 252)
        @test typeof(FCM.fitted_centre_estimator(iv, 1).ce) != typeof(ans)
    end
    # The denoiser reads the Observation Law of the inner estimator, which here is the
    # fitted-centre form. Its weights are equal, so the law is the number of observations.
    @testset "The fitted-centre form under a denoiser that reads the law" begin
        dn = NonlinearShrinkage()
        inner = PortfolioOptimisersCovariance(; ce = ans,
                                              mp = MatrixProcessing(; pdm = nothing,
                                                                    dn = dn))
        fitted = FCM.fitted_centre_estimator(ans, 1)
        @test typeof(fitted) != typeof(ans)
        @test FCM.observation_law(fitted, X; mean = mu) == 40
        @test cov(Covariance(; ce = inner), X) ≈
              denoise(dn, Matrix(cov(Covariance(; ce = ans), X)), 40, 60) rtol = 1e-8
    end
    @testset "A given decomposition stays" begin
        F = eigen(cov(SimpleCovariance(), X))
        est = AnalyticalNonlinearShrinkage(F)
        @test isapprox(cov(Covariance(; ce = est), X), cov(est, X); rtol = 1e-10)
    end
    @testset "A sample that the package refuses" begin
        # One observation gives a corrected covariance of `NaN`. The error names the limit of the
        # package, and not the decomposition.
        est = AnalyticalNonlinearShrinkage(; corrected = true)
        for T in (1, 11)
            @test_throws "must be at least 12" cov(Covariance(; ce = est), X[1:T, :])
            @test_throws SingularFitError cov(Covariance(; ce = est), X[1:T, :])
        end
    end
    @testset "The other fits keep their numbers" begin
        # The package does not read the count with fewer assets than observations.
        Xs = X[:, 1:20]
        m = mean(SimpleExpectedReturns(), Xs)
        @test isapprox(cov(Covariance(; ce = ans), Xs), cov(ans, Xs; mean = m); rtol = 1e-6)
        # The other estimators of the package read a missing mean as a centre alone.
        for est in (LinearShrinkage(DiagonalUnequalVariance()), BiweightMidcovariance())
            @test FCM.fitted_centre_estimator(est, 1) === est
        end
        ls = LinearShrinkage(DiagonalUnequalVariance())
        @test isapprox(cov(Covariance(; ce = ls), X), cov(ls, X; mean = mu); rtol = 1e-10)
        wb = WoodburyEstimator(NormLossCov(:L2, 1), 3)
        @test isapprox(Matrix(cov(Covariance(; ce = wb), X)), Matrix(cov(wb, X));
                       rtol = 1e-8)
        # The biweight takes the median by itself, and the centre of `me` replaces it.
        bw = BiweightMidcovariance()
        @test isapprox(cov(Covariance(; me = MedianExpectedReturns(), ce = bw), Xs),
                       cov(bw, Xs); rtol = 1e-10)
        Xo = copy(Xs)
        Xo[1:4, :] .+= 10 * std(Xs)
        clean = cov(bw, Xs)
        far(me) = norm(cov(Covariance(; me = me, ce = bw), Xo) - clean)
        @test far(MedianExpectedReturns()) < far(SimpleExpectedReturns())
        # The plain covariance runs the estimator that it held, and its type stays inferred.
        ce = Covariance()
        @test FCM.fitted_centre_estimator(ce.ce, ce, nothing) === ce.ce
        @test isapprox(cov(ce, X), cov(SimpleCovariance(; corrected = true), X; mean = mu);
                       rtol = 1e-12)
        @test @inferred(FCM.fitted_centre_estimator(ce.ce, ce, nothing)) === ce.ce
        centre_allocated(ce) = @allocated FCM.fitted_centre_estimator(ce.ce, ce, nothing)
        centre_allocated(ce)
        @test iszero(centre_allocated(ce))
    end
end
