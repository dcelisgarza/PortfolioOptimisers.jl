#=
`ThresholdedCovariance` (#3006): the variances of a covariance estimator, and its correlations
above a threshold alone.

The reference of each check is the definition, computed in this file: entry `(i, j)` of the inner
covariance stays when the size of its correlation is above `t`, and is zero otherwise.
=#
using Statistics, LinearAlgebra, StableRNGs, StatsBase
const THC = PortfolioOptimisers

# The definition, with no repair.
function thc_reference(S, t)
    s = sqrt.(diag(S))
    return [i == j || abs(S[i, j] / (s[i] * s[j])) > t ? S[i, j] : 0.0
            for i in axes(S, 1), j in axes(S, 2)]
end

# An estimator that gives one stated matrix.
struct THCFixed{T} <: PortfolioOptimisers.AbstractCovarianceEstimator
    S::T
end
function Statistics.cov(ce::THCFixed, ::PortfolioOptimisers.MatNum; dims::Int = 1,
                        kwargs...)
    return copy(ce.S)
end

@testset "ThresholdedCovariance" begin
    rng = StableRNG(3006)
    # Three pairs with a common part each, so their correlations are about 0.8, 0.5 and 0.2.
    g = randn(rng, 400, 3)
    X = 0.01 .* hcat(2 .* g[:, 1] .+ randn(rng, 400), 2 .* g[:, 1] .+ randn(rng, 400),
                     g[:, 2] .+ randn(rng, 400), g[:, 2] .+ randn(rng, 400),
                     0.5 .* g[:, 3] .+ randn(rng, 400), 0.5 .* g[:, 3] .+ randn(rng, 400))
    S = cov(Covariance(), X)
    clip = PositiveDefinite(; alg = ClippedNearestCorrelation())

    @testset "The construction" begin
        ce = ThresholdedCovariance(; t = 0.1)
        @test ce.t === 0.1 && ce.pdm == clip && ce.ce == ExpWeightedCovariance()
        # The default threshold cuts nothing.
        @test ThresholdedCovariance().t === 0.0 && ThresholdedCovariance().pdm == clip
        for t in (-0.1, 1.1, NaN)
            @test_throws DomainError ThresholdedCovariance(; t = t)
        end
        @test ThresholdedCovariance(; t = 1 // 5).t === 1 // 5
    end

    @testset "Each correlation above the threshold stays, and the variances do not move" begin
        for t in (0.0, 0.1, 0.35, 0.65, 1.0)
            ce = ThresholdedCovariance(; ce = Covariance(), t = t, pdm = nothing)
            D = cov(ce, X)
            R = thc_reference(S, t)
            @test D ≈ R
            @test diag(D) == diag(S) && issymmetric(D)
            @test cor(ce, X) ≈ cov2cor(R)
            @test var(ce, X) == var(Covariance(), X) && std(ce, X) == std(Covariance(), X)
        end
        # The threshold separates the three pairs.
        kept(t) = count(!iszero,
                        cov(ThresholdedCovariance(; ce = Covariance(), t = t), X)) - 6
        @test (kept(0.35), kept(0.65), kept(1.0)) == (4, 2, 0)
        # The comparison is strict: a correlation at the threshold leaves.
        r = [1.0 0.5; 0.5 1.0]
        @test THC.threshold_correlations!(copy(r), 0.5) == I(2)
        @test THC.threshold_correlations!(copy(r), prevfloat(0.5)) == r
        # A negative correlation counts by its size.
        @test THC.threshold_correlations!([4.0 -1.8; -1.8 1.0], 0.8) == [4.0 -1.8; -1.8 1.0]
        # A row for each asset gives the transpose.
        ce = ThresholdedCovariance(; ce = Covariance(), t = 0.35)
        @test cov(ce, permutedims(X); dims = 2) ≈ cov(ce, X)
    end

    @testset "The repair acts on the matrix that the threshold leaves" begin
        # The correlations of the equicorrelated chain a-b, b-c are 0.8, and a-c is 0.6. The
        # threshold 0.7 removes a-c alone, and the least eigenvalue is then 1 - 0.8 sqrt(2) < 0.
        C = [1.0 0.8 0.6; 0.8 1.0 0.8; 0.6 0.8 1.0]
        Y = randn(rng, 50, 3)
        Y .-= mean(Y; dims = 1)
        Y = Y * inv(cholesky(Symmetric(cov(Y))).U) * cholesky(C).U
        @test cov(Y) ≈ C
        raw = cov(ThresholdedCovariance(; ce = Covariance(), t = 0.7, pdm = nothing), Y)
        @test eigmin(raw) ≈ 1 - 0.8 * sqrt(2)
        fixed = cov(ThresholdedCovariance(; ce = Covariance(), t = 0.7), Y)
        @test isposdef(fixed) && diag(fixed) ≈ ones(3)
        @test fixed ≈ posdef(clip, raw)
        # The default keeps each entry of an indefinite inner estimate, and only repairs it.
        B = [1.0 0.9 0.9; 0.9 1.0 -0.9; 0.9 -0.9 1.0]
        ce = ThresholdedCovariance(; ce = THCFixed(B))
        @test cov(ThresholdedCovariance(; ce = THCFixed(B), pdm = nothing), Y) == B
        @test eigmin(cov(ce, Y)) >= -1e-12 && diag(cov(ce, Y)) ≈ ones(3)
        @test cov(ce, Y) ≈ posdef(clip, B)
        # It does not move a positive definite estimate.
        @test cov(ThresholdedCovariance(; ce = Covariance()), X) == S
    end

    @testset "An asset with no estimate stays NaN, and the others take the rule" begin
        Xn = copy(X)
        Xn[:, 3] .= NaN
        ce = ThresholdedCovariance(; ce = ExpWeightedCovariance(), t = 0.35)
        D = cov(ce, Xn)
        k = [1, 2, 4, 5, 6]
        @test all(isnan, D[3, :]) && all(isnan, D[:, 3])
        @test D[k, k] ≈ cov(ce, X[:, k])
        # With no asset the repair has no block.
        @test all(isnan, THC.repair_finite_block!(clip, fill(NaN, 2, 2)))
    end

    @testset "The fold gives the batch estimate" begin
        for inner in (Covariance(), ExpWeightedCovariance())
            ce = ThresholdedCovariance(; ce = inner, t = 0.35)
            @test THC.supports_partial_fit(ce)
            st = partial_fit!(partial_fit!(ce, X[1:399, :]), X[400, :])
            @test cov(st) ≈ cov(ce, X) && cor(st) ≈ cor(ce, X)
            @test THC.observation_count(st) == 400
        end
        semi = Covariance(; deviation = DownsideDeviation())
        @test !THC.supports_partial_fit(ThresholdedCovariance(; ce = semi, t = 0.1))
    end

    @testset "The answers about the sample are those of the inner estimator" begin
        ew = ExpWeightedCovariance(; decay = 0.97)
        ce = ThresholdedCovariance(; ce = ew, t = 0.35)
        @test THC.effective_observation_count(ce, X) ==
              THC.effective_observation_count(ew, X)
        @test THC.observation_law(ce, X) == THC.observation_law(ew, X)
        @test isequal(THC.gap_fill_value(ce), THC.gap_fill_value(ew))
        a, b = THC.variance_count(ce, X), THC.variance_count(ew, X)
        @test all(k -> getfield(a, k) == getfield(b, k), fieldnames(typeof(b)))
        @test isequal(THC.variance_series(ce, X), THC.variance_series(ew, X))
        @test !THC.reads_panel_fields(ce)
        @test THC.reads_panel_fields(ThresholdedCovariance(;
                                                           ce = BlockDiagonalCovariance(;
                                                                                        group = "issuer")))
        @test THC.restarts_history(ce)
        keep = Covariance(; cvg = CoveragePolicy())
        @test !THC.restarts_history(ThresholdedCovariance(; ce = keep))
        st = partial_fit!(ce, X)
        @test THC.effective_observation_count(st) ≈ THC.effective_observation_count(ew, X)
        @test THC.observation_law(st) ≈ THC.observation_law(ew, X)
        # Observation weights reach the inner estimator.
        w = aweights(collect(1.0:400.0))
        @test cov(THC.factory(ThresholdedCovariance(; ce = Covariance(), t = 0.35), w), X) ≈
              cov(ThresholdedCovariance(; ce = THC.factory(Covariance(), w), t = 0.35), X)
    end

    @testset "The number type is that of the returns, and the types are stable" begin
        X32 = Float32.(X)
        ce = ThresholdedCovariance(; ce = Covariance(), t = 0.35f0)
        @test eltype(cov(ce, X32)) === Float32
        @test @inferred(THC.threshold_correlations!(copy(S), 0.35)) isa Matrix{Float64}
        @test @inferred(THC.repair_finite_block!(clip, copy(S))) isa Matrix{Float64}
    end

    @testset "The Asset Panel reaches the inner estimator" begin
        amsk = trues(400, 6)
        amsk[1:100, 2] .= false
        Xg = copy(X)
        Xg[1:100, 2] .= NaN
        pnl = AssetPanel(; amsk = amsk, emsk = amsk)
        pol = Covariance(; cvg = CoveragePolicy())
        ce = ThresholdedCovariance(; ce = pol, t = 0.35, pdm = nothing)
        C = cov(pol, Xg, pnl)
        @test isequal(isnan.(cov(ce, Xg, pnl)), isnan.(C))
        k = findall(isfinite, diag(C))
        @test cov(ce, Xg, pnl)[k, k] ≈ thc_reference(C[k, k], 0.35)
        @test isequal(var(ce, Xg, pnl), var(pol, Xg, pnl))
        @test isequal(std(ce, Xg, pnl), std(pol, Xg, pnl))
        @test isequal(cor(ce, Xg, pnl)[k, k], cov2cor(cov(ce, Xg, pnl)[k, k]))
        @test isequal(THC.variance_series(ce, Xg, pnl), THC.variance_series(pol, Xg, pnl))
    end
end
