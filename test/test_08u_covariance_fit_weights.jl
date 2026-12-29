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
struct DecayFitWeights <: CFW.AbstractDynamicWeights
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

# A vector with no linear index, which Julia sums one term at a time in every process.
struct TermByTerm{T} <: AbstractVector{T}
    x::Vector{T}
end
Base.size(v::TermByTerm) = size(v.x)
Base.getindex(v::TermByTerm, i::Int) = v.x[i]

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
        # Weights that differ can have a whole count too: ``(3T/2)^2 / (5T/2) = 9T/10``.
        for Tf in (Float32, Float64, BigFloat), t in (200, 1000, 5000)
            @test all(range(Tf(1) / 100, Tf(3); length = 100)) do c
                v = aweights([isodd(i) ? c : 2c for i in 1:t])
                return sum(CFW.covariance_fit_weights(ans, v)) == 9t ÷ 10
            end
        end
        # The count of a wrapper of the weights that adds one term at a time, as Julia does in a
        # process that checks each bound (#3060).
        for Tf in (Float32, Float64), t in (1000, 20000, 200_000)
            @test all(range(Tf(1) / 100, Tf(3); length = 40)) do c
                return sum(CFW.covariance_fit_weights(ans,
                                                      aweights(TermByTerm(fill(c, t))))) ==
                       t
            end
        end
        # The square of the sum leaves the type, and the count does not.
        for c in (10^8 // 1, 1.0f17, 1e152)
            @test sum(CFW.covariance_fit_weights(ans, aweights(fill(c, T)))) == T
        end
        # Elements of two types, which have no common `zero`.
        @test sum(CFW.covariance_fit_weights(ans,
                                             aweights(Union{Float32, Float64}[1.0f0, 2.0]))) ≈
              1.8
        # The tolerance follows the type. With the one of `isapprox`, a `Float32` count of
        # 1332.3 was 1332. The rounding of a plain `BigFloat` sum grows with the rows.
        for Tf in (Float32, Float64, BigFloat), t in (60, 252, 1000, 5000)
            cs = range(Tf(1) / 100, Tf(3); length = 100)
            @test all(cs) do c
                return sum(CFW.covariance_fit_weights(ans, aweights(fill(c, t)))) == t
            end
        end
        # A `Rational` count is exact, so it needs no tolerance.
        @test sum(CFW.covariance_fit_weights(ls, aweights(fill(1 // 3, T)))) == T
        @test sum(CFW.covariance_fit_weights(ls, aweights([1 // 1, 1 // 2, 1 // 3]))) ==
              121 // 49
        w32 = [0.9985f0^(9000 - t) for t in 1:9000]
        n32 = sum(CFW.covariance_fit_weights(ans, aweights(w32)))
        @test isa(n32, Float32)
        @test isapprox(n32, kish_count(Float64.(w32)); atol = 0.01)
        @test abs(n32 - round(n32)) > 0.1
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
        @test near(cov(Covariance(; ce = ls, w = aw, deviation = DownsideDeviation()), X),
                   package_cov(ls, D, w; mean = 0.0))
        # A composite passes the weights to the estimator that it holds.
        poc = PortfolioOptimisersCovariance(; ce = Covariance(; ce = ls))
        @test near(cov(factory(poc, aw), X), package_cov(ls, X, w); rtol = 1e-7)
        # An estimator with no weighted method does not drop the weights in silence.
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
    end
    @testset "The rows that a WoodburyEstimator of rank 3 needs" begin
        # The noise has a variance of 1e-4. The smallest eigenvalue is the estimate.
        noise(S) = eigmin(Symmetric(Matrix(S))) * 1e4
        last_rows(k) = X[(T - k + 1):T, :]
        z(k) = aweights(vcat(zeros(T - k), fill(0.3, k)))
        fz(k) = fweights(vcat(zeros(Int, T - k), fill(10, k)))
        zero_me = CustomValueExpectedReturns(; val = 0.0)
        m0 = zeros(1, N)
        gc = GeneralCovariance(; ce = wb)
        # Each fit reads `k` rows. A fitted centre needs five of them.
        fitted = (k -> (gc, last_rows(k), nothing),
                  k -> (GeneralCovariance(; ce = wb, w = z(k)), X, nothing),
                  k -> (GeneralCovariance(; ce = wb, w = fz(k)), X, nothing),
                  k -> (Covariance(; ce = wb), last_rows(k), nothing),
                  k -> (Covariance(; ce = wb, ddof = 0), last_rows(k), nothing),
                  k -> (Covariance(; ce = wb, w = z(k)), X, nothing),
                  k -> (Covariance(; ce = wb, me = MedianExpectedReturns()), last_rows(k),
                        nothing),
                  k -> (PortfolioOptimisersCovariance(; ce = Covariance(; ce = wb),
                                                      mp = MatrixProcessing(;
                                                                            pdm = nothing)),
                        last_rows(k), nothing),
                  k -> (WindowedCovariance(; ce = wb, window = k), X, nothing))
        # A given centre needs four.
        given = (k -> (gc, last_rows(k), m0),
                 k -> (GeneralCovariance(; ce = wb, w = z(k)), X, m0),
                 k -> (GeneralCovariance(; ce = wb, w = fz(k)), X, m0),
                 k -> (Covariance(; ce = wb), last_rows(k), m0),
                 k -> (Covariance(; ce = wb, me = zero_me), last_rows(k), nothing),
                 k -> (Covariance(; ce = wb, me = zero_me, w = z(k)), X, nothing))
        for (cases, least) in ((fitted, 5), (given, 4)), case in cases
            for k in (least - 2, least - 1)
                ce, Xk, m = case(k)
                @test_throws SingularFitError cov(ce, Xk; mean = m)
                @test_throws SingularFitError cor(ce, Xk; mean = m)
            end
            ce, Xk, m = case(least)
            @test 0.02 < noise(cov(ce, Xk; mean = m)) < 3
            @test all(isfinite, cor(ce, Xk; mean = m))
        end
        # The clipped returns of a semi-covariance are read about zero.
        semi = Covariance(; ce = wb, deviation = DownsideDeviation())
        @test_throws "needs at least 4 here" cov(semi, last_rows(3))
        @test isnothing(CFW.assert_covariance_rows(wb, last_rows(4), nothing, 0.0))
        # The observations are the columns.
        @test_throws SingularFitError cov(gc, permutedims(last_rows(4)); dims = 2)
        @test near(cov(gc, permutedims(last_rows(5)); dims = 2), cov(gc, last_rows(5)))
        # What the check refuses: the package gives almost zero for four rows.
        @test noise(cov(wb, last_rows(4))) < 1e-8
        # Decay weights worth 4.3 observations pass.
        dw = aweights([0.62^(T - t) for t in 1:T])
        @test 4.2 < kish_count(dw) < 4.3
        @test 0.1 < noise(cov(GeneralCovariance(; ce = wb, w = dw), X)) < 10
        # So do four equal weights and a small one, whose estimate is far too low.
        sw = aweights(vcat(zeros(T - 5), 0.01, ones(4)))
        @test noise(cov(GeneralCovariance(; ce = wb, w = sw), X)) < 0.1
        # A given noise variance reads no residuals.
        ws = WoodburyEstimator(NormLossCov(:L2, 1), 3; σ² = 1e-4)
        @test noise(cov(GeneralCovariance(; ce = ws), last_rows(3))) ≈ 1 rtol = 1e-6
        # An estimator with no rule passes every sample.
        @test isnothing(CFW.assert_covariance_rows(SimpleCovariance(), last_rows(1),
                                                   nothing, nothing))
    end
    @testset "The count that an AnalyticalNonlinearShrinkage needs" begin
        # These weights are worth 11.4 observations, and the package rounds down.
        aw = aweights([0.839^(T - t) for t in 1:T])
        @test 11 < kish_count(aw) < 12
        for (ce, Xk) in ((GeneralCovariance(; ce = ans, w = aw), X),
                         (Covariance(; ce = ans, w = aw), X),
                         (GeneralCovariance(; ce = ans), X[1:11, :]),
                         (Covariance(; ce = ans), X[1:11, :]))
            @test_throws SingularFitError cov(ce, Xk)
            @test_throws SingularFitError cor(ce, Xk)
            @test_throws "must be at least 12" cov(ce, Xk)
        end
        # The limit is that of the package.
        @test_throws ArgumentError cov(ans, X[1:11, :])
        # The package takes one from the count of a fitted centre when there are at least as many
        # assets as observations, and its formula then has no real value at 12 observations.
        @test_throws DomainError cov(ans, X[1:12, :])
        gans, cans = GeneralCovariance(; ce = ans), Covariance(; ce = ans)
        fw = fweights(vcat(ones(Int, 12), zeros(Int, T - 12)))
        for (ce, Xk) in ((gans, X[1:12, :]), (cans, X[1:12, :]), (gans, X[1:12, 1:12]),
                         (cans, X[1:12, 1:12]), (GeneralCovariance(; ce = ans, w = fw), X),
                         (Covariance(; ce = ans, w = fw), X))
            @test_throws SingularFitError cov(ce, Xk)
            @test_throws "must be at least 12, got 11" cor(ce, Xk)
        end
        @test_throws SingularFitError cov(gans, permutedims(X[1:12, :]); dims = 2)
        # A fitted centre takes `ddof` from the count, and the message states that rule.
        @test_throws "takes its `ddof` from it when there are more assets" cov(Covariance(;
                                                                                          ce = ans,
                                                                                          ddof = 2),
                                                                               X[1:13, :])
        # Thirteen observations, fewer assets or a given centre have a value.
        for (ce, Xk, m) in ((gans, X[1:13, :], nothing), (cans, X[1:13, :], nothing),
                            (gans, X[1:12, 1:11], nothing), (cans, X[1:12, 1:11], nothing),
                            (gans, X[1:12, :], zeros(1, N)), (cans, X[1:12, :], zeros(1, N)))
            @test all(isfinite, cov(ce, Xk; mean = m))
        end
        # A prior gives its `NaN` estimate, and an evaluation leaves the step without a score.
        for est in (ans, wb)
            k = est === ans ? 12 : 4
            rd = ReturnsResult(; nx = string.(1:N), X = X[1:60, :])
            pr = prior(EmpiricalPrior(; ce = Covariance(; ce = est)),
                       ReturnsResult(; nx = string.(1:N), X = X[1:k, :]))
            @test all(isnan, pr.sigma)
            ev = covariance_forecast_evaluation(Covariance(; ce = est), rd,
                                                IndexWalkForward(k, 5))
            @test !isempty(ev.n_valid) && all(iszero, ev.n_valid)
        end
    end
    @testset "The weights reach a bare estimator in every slot" begin
        aw = aweights(w)
        gl = GeneralCovariance(; ce = ls)
        slots = (e -> PortfolioOptimisersCovariance(; ce = e),
                 e -> CorrelationCovariance(; ce = e),
                 e -> GeodesicShrinkageCovariance(; ce = e),
                 e -> ThresholdedCovariance(; ce = e),
                 e -> GraphicalLassoCovariance(; ce = e),
                 e -> PortfolioOptimisersCovariance(; ce = Covariance(; ce = e)))
        for slot in slots
            S = cov(factory(slot(ls), aw), X)
            @test near(S, cov(factory(slot(gl), aw), X); rtol = 1e-10)
            @test !near(S, cov(slot(ls), X); rtol = 1e-3)
        end
        # The second estimator of each pair has weights in its centre alone.
        for (slot, centre) in ((e -> ShrunkExpectedReturns(; ce = e, shr = BayesStein()),
                                ShrunkExpectedReturns(; me = SimpleExpectedReturns(; w = aw), ce = ls,
                                                      shr = BayesStein())),
                               (e -> EquilibriumExpectedReturns(; ce = e), EquilibriumExpectedReturns(; ce = ls)))
            m = mean(factory(slot(ls), aw), X)
            @test isapprox(m, mean(factory(slot(gl), aw), X); rtol = 1e-10)
            @test !isapprox(m, mean(centre, X); rtol = 1e-6)
        end
        iv = 0.2 .+ abs.(X)
        ivc(e) = factory(ImpliedVolatility(; ce = e, ppy = 252), aw).ce
        @test near(cov(ivc(ls), X), cov(ivc(gl), X))
        rd = ReturnsResult(; nx = string.(1:N), X = X)
        pr = prior(factory(EmpiricalPrior(; ce = ls), aw), rd)
        @test near(pr.sigma, package_cov(ls, X, w))
        @test pr.mu ≈ vec(mean(X, aw; dims = 1))
        # An array of estimators takes them one by one.
        @test all(c -> c.w === aw, factory([ls, SimpleCovariance()], aw))
        # A dynamic form is resolved at the fit.
        dw = DecayFitWeights(0.97)
        @test near(cov(factory(PortfolioOptimisersCovariance(; ce = ls), dw), X[1:120, :]),
                   package_cov(ls, X[1:120, :], w[81:T]))
        # The wrapper holds the weights once, and the last weights win.
        bw = aweights(reverse(w))
        two = factory(factory(ls, aw), bw)
        @test two.ce === ls && two.w === bw
        @test CFW.library_covariance_estimator(ls, aw).ce === ls
        # A library estimator in a wrapper takes the weights in its own fields, as before.
        lib = factory(GeneralCovariance(; ce = Covariance()), aw)
        @test lib.w === aw && lib.ce.w === aw && lib.ce.ce.w === aw
        # Every other value passes a bare estimator by.
        for args in ((), (nothing,), (fill(1 / N, N),), (pr,), (pr, aw))
            @test factory(ls, args...) === ls
        end
        # An estimator with no weighted form raises in a slot too.
        @test_throws "TylerCovariance" cov(factory(PortfolioOptimisersCovariance(;
                                                                                 ce = BiweightMidcovariance()),
                                                   aw), X)
        @inferred factory(ls, aw)
        @inferred factory(PortfolioOptimisersCovariance(; ce = ls), aw)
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
