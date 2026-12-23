#=
Observation weights of every kind reach the estimators of CovarianceEstimation.jl at their Kish
count (#3001).

The package has methods for `FrequencyWeights` alone, and it reads their sum as the number of
observations. Every other kind of weights raised an error, and a `Covariance` with a bare estimator
of the package weighted its centre and not its deviations.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra
using CovarianceEstimation: AnalyticalNonlinearShrinkage, BiweightMidcovariance,
                            ConstantCorrelation, DiagonalCommonVariance, LinearShrinkage,
                            NormLossCov, WoodburyEstimator

const CFW = PortfolioOptimisers

# A decay over the rows that the fit reads, so it has no value before the data.
struct DecayFitWeights <: CFW.DynamicAbstractWeights
    r::Float64
end
function CFW.get_observation_weights(w::DecayFitWeights, X::AbstractMatrix; dims::Int = 1,
                                     kwargs...)
    T = size(X, dims)
    return aweights([w.r^(T - t) for t in 1:T])
end
# An estimator of a user with no weighted method.
struct UnweightedForeignCovariance <: StatsBase.CovarianceEstimator end
function Statistics.cov(::UnweightedForeignCovariance, X::AbstractMatrix; dims::Int = 1,
                        mean = nothing)
    return cov(X; dims = dims)
end

kish_count(w) = sum(w)^2 / sum(abs2, w)
# The call of the package with the scale that the issue states.
function package_cov(est, X, w; kwargs...)
    return Matrix(cov(est, X, fweights(w .* (sum(w) / sum(abs2, w))); kwargs...))
end
near(A, B; rtol = 1e-8) = isapprox(Matrix(A), Matrix(B); rtol = rtol)

@testset "Weights of every kind reach CovarianceEstimation.jl at their Kish count (#3001)" begin
    rng = StableRNG(3001)
    T, N = 200, 20
    b = 1 .+ 0.3 .* randn(rng, N)
    X = 0.0005 .+ 0.008 .* randn(rng, T) .* transpose(b) .+ 0.01 .* randn(rng, T, N)
    w = [0.97^(T - t) for t in 1:T]
    ls = LinearShrinkage(DiagonalCommonVariance(), :lw)
    ans = AnalyticalNonlinearShrinkage()
    wb = WoodburyEstimator(NormLossCov(:L2, 1), 3)
    ests = (ls, LinearShrinkage(DiagonalCommonVariance(), :oas),
            LinearShrinkage(ConstantCorrelation(), :lw; corrected = true), ans, wb)

    @testset "The scale" begin
        v = CFW.kish_frequency_weights(aweights(w))
        @test isa(v, FrequencyWeights)
        # The closed form of the count of a decay `r` over `T` rows.
        r = 0.97
        n = (1 + r) / (1 - r) * (1 - r^T) / (1 + r^T)
        @test sum(v) ≈ n rtol = 1e-12
        for est in ests
            @test sum(CFW.covariance_fit_weights(est, aweights(w))) ≈ n rtol = 1e-12
        end
        gc = GeneralCovariance(; ce = ls, w = aweights(w))
        @test CFW.effective_observation_count(gc, X) ≈ n rtol = 1e-12
    end
    @testset "Each kind of weights, cov and cor, in either orientation" begin
        for est in ests
            ref = package_cov(est, X, w)
            for wk in (aweights(w), pweights(w ./ sum(w)), weights(9 .* w))
                gc = GeneralCovariance(; ce = est, w = wk)
                @test near(cov(gc, X), ref)
                @test near(cor(gc, X), StatsBase.cov2cor(ref))
                @test near(cov(gc, permutedims(X); dims = 2), ref)
            end
            # The weights move the matrix, so the checks above can fail.
            @test !near(cov(GeneralCovariance(; ce = est), X), ref; rtol = 1e-3)
        end
    end
    @testset "The Kish count is the count of the intensity" begin
        # With the intensity at zero, the matrix is the corrected estimate of analytic weights.
        s0 = LinearShrinkage(DiagonalCommonVariance(), 0.0; corrected = true)
        @test near(cov(GeneralCovariance(; ce = s0, w = aweights(w)), X),
                   cov(SimpleCovariance(; corrected = true), X, aweights(w)); rtol = 1e-12)
        # Another sum of the weights gives another matrix.
        ref = package_cov(ls, X, w)
        @test !near(cov(ls, X, fweights(w .* (T / sum(w)))), ref; rtol = 1e-3)
    end
    @testset "Equal weights" begin
        for est in ests
            gc = GeneralCovariance(; ce = est, w = aweights(fill(0.013, T)))
            @test near(cov(gc, X), cov(est, X))
            # Equal weights on some rows give the fit of those rows.
            z = vcat(zeros(80), fill(0.4, T - 80))
            @test near(cov(GeneralCovariance(; ce = est, w = pweights(z)), X),
                       cov(est, X[81:T, :]))
        end
        # The package rounds the count down. The rounded count of equal weights is below the
        # number of rows for many weights, and each one keeps all its observations.
        low = filter(range(0.001, 3; length = 1000)) do c
            return floor(Int, sum(CFW.kish_frequency_weights(aweights(fill(c, T))))) < T
        end
        @test !isempty(low)
        counts = [sum(CFW.covariance_fit_weights(ans, aweights(fill(c, T)))) for c in low]
        @test all(==(T), counts)
        @test near(cov(GeneralCovariance(; ce = ans, w = aweights(fill(first(low), T))), X),
                   cov(ans, X))
        @test !near(cov(ans, X), cov(ans, X, FrequencyWeights(ones(T), T - 1.0));
                    rtol = 1e-7)
        # A count that is not whole keeps the rounding of the package.
        nw = kish_count(w)
        @test near(cov(GeneralCovariance(; ce = ans, w = aweights(w)), X),
                   cov(ans, X, FrequencyWeights(w .* (floor(nw) / sum(w)), floor(Int, nw))))
    end
    @testset "Frequency weights and other estimators keep their weights" begin
        fw = fweights(repeat([1, 2], T ÷ 2))
        for est in ests
            @test CFW.covariance_fit_weights(est, fw) === fw
            @test near(cov(GeneralCovariance(; ce = est, w = fw), X), cov(est, X, fw))
        end
        aw = aweights(w)
        for est in (SimpleCovariance(), UnweightedForeignCovariance())
            @test CFW.covariance_fit_weights(est, aw) === aw
        end
        hook_allocated(ce, w) = @allocated CFW.covariance_fit_weights(ce, w)
        hook_allocated(SimpleCovariance(), aw)
        @test iszero(hook_allocated(SimpleCovariance(), aw))
    end
    @testset "A Covariance weights the centre and the deviations" begin
        aw = aweights(w)
        for est in ests
            ce = Covariance(; ce = est, w = aw)
            ref = package_cov(est, X, w)
            @test near(cov(ce, X), ref; rtol = 1e-7)
            @test near(cor(ce, X), StatsBase.cov2cor(ref); rtol = 1e-7)
            # `factory` puts the weights in the same field.
            @test near(cov(factory(Covariance(; ce = est), aw), X), ref; rtol = 1e-7)
            # A wrapper with weights of its own takes those of the outer estimator.
            inner = GeneralCovariance(; ce = est, w = aweights(reverse(w)))
            @test near(cov(Covariance(; ce = inner, w = aw), X), ref; rtol = 1e-7)
        end
        for corrected in (false, true)
            sc = SimpleCovariance(; corrected = corrected)
            ce = Covariance(; ce = sc, w = aw)
            @test near(cov(ce, X), cov(sc, X, aw); rtol = 1e-12)
            @test near(cor(ce, X), cor(sc, X, aw); rtol = 1e-12)
            cnt = CFW.variance_count(ce, X)
            @test all(n -> isapprox(n, kish_count(w); rtol = 1e-12), cnt.n)
        end
        # The clipped returns of a semi-covariance have the weights too.
        D = min.(X .- mean(X, aw; dims = 1), 0)
        @test near(cov(Covariance(; ce = ls, w = aw, alg = SemiMoment()), X),
                   package_cov(ls, D, w; mean = 0.0))
        # A composite passes the weights to the estimator that it holds.
        poc = PortfolioOptimisersCovariance(; ce = Covariance(; ce = ls))
        @test near(cov(factory(poc, aw), X), package_cov(ls, X, w); rtol = 1e-7)
        # An estimator with no weighted method no longer drops the weights in silence.
        @test_throws "cov is not defined" cov(Covariance(;
                                                         ce = UnweightedForeignCovariance(),
                                                         w = aw), X)
    end
    @testset "A cut comes before the scale" begin
        win = (T - 59):T
        aw = aweights(w)
        for est in (ls, ans, wb)
            ref = package_cov(est, X[win, :], w[win])
            gc = GeneralCovariance(; ce = est, w = aw)
            for wc in (WindowedCovariance(; ce = est, w = aw, window = 60),
                       WindowedCovariance(; ce = gc, window = 60),
                       WindowedCovariance(; ce = Covariance(; ce = est, w = aw), window = 60))
                @test near(cov(wc, X), ref; rtol = 1e-7)
                @test near(cor(wc, X), StatsBase.cov2cor(ref); rtol = 1e-7)
                @test CFW.effective_observation_count(wc, X) ≈ kish_count(w[win]) rtol = 1e-12
            end
            # The view of a fold.
            @test near(cov(CFW.obs_weights_view(gc, win), X[win, :]), ref)
        end
        # The cut of the scaled weights states another count.
        v = CFW.kish_frequency_weights(aw)
        @test sum(v[win]) > 1.1 * kish_count(w[win])
        # A view of the assets fits those assets.
        gc = GeneralCovariance(; ce = ls, w = aw)
        @test near(cov(CFW.port_opt_view(gc, 1:5), X[:, 1:5]),
                   package_cov(ls, X[:, 1:5], w))
    end
    @testset "The online fit is the batch fit" begin
        dw = DecayFitWeights(0.97)
        for est in (ls, ans, wb),
            ce in (Covariance(; ce = est, w = dw), GeneralCovariance(; ce = est, w = dw))

            @test near(cov(ce, X), package_cov(est, X, w); rtol = 1e-7)
            on = partial_fit!(CFW.update_online_estimator(Online(ce)), X[1:120, :])
            @test near(cov(on), package_cov(est, X[1:120, :], w[81:T]); rtol = 1e-7)
            on = partial_fit!(on, X[121:T, :])
            @test near(cov(on), cov(ce, X); rtol = 1e-7)
            @test near(cor(on), cor(ce, X); rtol = 1e-7)
        end
        # A buffer of 60 rows is the batch fit of the last 60 rows.
        ce = Covariance(; ce = ls, w = dw)
        on = partial_fit!(CFW.update_online_estimator(Online(ce; max_history = 60)), X)
        @test near(cov(on), cov(ce, X[(T - 59):T, :]))
    end
    @testset "A count that the estimator cannot read" begin
        # These weights are worth 2.33 observations, fewer than the rank plus one.
        aw = aweights([0.4^(T - t) for t in 1:T])
        @test kish_count(aw) < 3
        # The package divides the residuals by a negative number of degrees of freedom.
        @test maximum(diag(package_cov(wb, X, aw))) < 0
        for ce in (GeneralCovariance(; ce = wb, w = aw), Covariance(; ce = wb, w = aw),
                   GeneralCovariance(; ce = wb, w = fweights(vcat(1, zeros(Int, T - 1)))))
            @test_throws SingularFitError cov(ce, X)
            @test_throws SingularFitError cor(ce, X)
        end
        # A given noise variance needs no residuals.
        ws = WoodburyEstimator(NormLossCov(:L2, 1), 3; σ² = 1e-4)
        S = Matrix(cov(GeneralCovariance(; ce = ws, w = aw), X))
        @test isposdef(Symmetric(S))
        # The smallest count that the estimator takes is the rank plus one.
        z = aweights(vcat(zeros(T - 4), fill(0.3, 4)))
        @test sum(CFW.covariance_fit_weights(wb, z)) == 4
        @test_throws "at least 12" cov(GeneralCovariance(; ce = ans, w = aw), X)
    end
    @testset "The biweight has no weighted form" begin
        bw = BiweightMidcovariance()
        for wk in (aweights(w), fweights(ones(Int, T)))
            for ce in (GeneralCovariance(; ce = bw, w = wk), Covariance(; ce = bw, w = wk))
                @test_throws ArgumentError cov(ce, X)
                @test_throws "TylerCovariance" cov(ce, X)
                @test_throws "TylerCovariance" cor(ce, X)
            end
        end
        @test near(cov(GeneralCovariance(; ce = bw), X), cov(bw, X))
    end
end
