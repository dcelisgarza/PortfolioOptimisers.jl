#=
The shrinkage of the robust covariance estimators of #2256: the minimum regularised covariance
determinant (`MinimumCovarianceDeterminantShrinkage`) and the shrunk Tyler shape (`TylerShrinkage`), with the rules of
the shrinkage intensity.

The tests check the equations that define each estimator against the fit, each rule against the
formula of its source computed in another way, the limits of the intensity, the resistance to
outliers with fewer observations than assets, and the refusals.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, LinearAlgebra, StableRNGs, Random

const POR = PortfolioOptimisers
const StatsAPI = PortfolioOptimisers.StatsAPI
# The counts of a fit under the defaults of `TylerCovariance` and `TylerShrinkage`.
const TYC = POR.TylerCounts(1000, 10)
# The notice of a fit whose intensity the rule `ClimbJointFit` raises.
const CLIMBS = (:info, r"`ClimbJointFit` of `joint_fit`")

# One factor and idiosyncratic noise, with assets of different volatility.
function shrinkage_test_sample(rng, n, p, nbad; shift = 8)
    B = 0.8 .+ 0.3 .* randn(rng, p)
    S = B * B' * 0.3 + Diagonal(0.5 .+ rand(rng, p))
    sd = exp.(0.4 .* randn(rng, p))
    S = Matrix(Symmetric(Diagonal(sd) * S * Diagonal(sd)))
    X = Matrix((cholesky(S).L * randn(rng, p, n))')
    bad = sort(randperm(rng, n)[1:nbad])
    X[bad, :] .+= shift .* sd' .* sign.(randn(rng, 1, p))
    return X, S, bad
end
relerr(A, B) = norm(A - B) / norm(B)
# The bound of the Tyler shape over the centred data `W`, as the fit reads it.
function tib(W, w, fixed::Bool = true)
    return POR.tyler_intensity_bound(POR.observation_weight_vector(W, w), size(W, 2), fixed)
end
sqdist(X, mu, S) = [(x - mu)' * (S \ (x - mu)) for x in eachrow(X)]
signs(W) = W ./ sqrt.(sum(abs2, W; dims = 2))
# A rule of the user that records the centre and the counts that the fit passes to it.
struct CentreReadingIntensity <: POR.AbstractRobustShrinkageIntensity
    seen::Vector{Union{Nothing, Vector{Float64}}}
    counts::Vector{POR.TylerCounts}
end
function POR.tyler_intensity(rule::CentreReadingIntensity,
                             ::POR.AbstractTylerShrinkageAlgorithm, ::POR.MatNum,
                             ::POR.Option{<:AbstractWeights},
                             centre::POR.Option{<:POR.VecNum}, counts::POR.TylerCounts)
    push!(rule.seen, centre)
    push!(rule.counts, counts)
    return 0.6
end
# The centred data in the coordinates of the diagonal target, as `tyler_fit` builds them.
function target_coordinates(X, w = nothing)
    m = [POR.observation_median(x, w) for x in eachcol(X)]
    D = X .- transpose(m)
    s = [POR.quantile_scale(view(D, :, j), w, m[j]) for j in axes(D, 2)]
    R = POR.spatial_sign_scatter(D ./ transpose(s), POR.observation_weight_vector(X, w))
    S = StatsBase.cor2cov(StatsBase.cov2cor(R), s)
    return D / POR.symmetric_root(POR.robust_target(DiagonalTarget(), S))
end
# A Joint Fit Rule of the user that gives the intensity alone, and no fit.
struct HalfJointFit <: POR.AbstractJointFitRule end
function POR.joint_rule_fit(::HalfJointFit, ::ConditionNumberIntensity,
                            ::POR.AbstractTylerShrinkageAlgorithm, ::POR.MatNum,
                            ::POR.Option{<:AbstractWeights}, ::POR.TylerCounts)
    return 0.5, nothing
end
# Observation weights that count the calls of `observation_weight_vector`. `tyler_steps` makes
# one call each time it solves a fit, and a search one each time it reads the bound of
# `tyler_intensity_bound`, so the count shows how many fits a search solves.
struct CountingWeights{S <: Real, T <: Real, V <: AbstractVector{T}} <:
       AbstractWeights{S, T, V}
    values::V
    sum::S
    calls::Base.RefValue{Int}
end
CountingWeights(values::AbstractVector) = CountingWeights(values, sum(values), Ref(0))
function POR.observation_weight_vector(::POR.MatNum, w::CountingWeights)
    w.calls[] += 1
    return collect(w.values)
end
# A rule of the user with the method of five arguments, which the fit does not call.
struct FiveArgumentIntensity <: POR.AbstractRobustShrinkageIntensity end
function POR.tyler_intensity(::FiveArgumentIntensity, ::POR.AbstractTylerShrinkageAlgorithm,
                             ::POR.MatNum, ::POR.Option{<:AbstractWeights},
                             ::POR.Option{<:POR.VecNum})
    return 0.6
end

@testset "Robust shrinkage (#2256)" begin
    @testset "Fewer observations than assets" begin
        for seed in 1:2
            X, S, bad = shrinkage_test_sample(StableRNG(seed), 50, 70, 5)
            @test_throws "MinimumCovarianceDeterminantShrinkage" cov(MinimumCovarianceDeterminant(),
                                                                     X)
            @test_throws "TylerShrinkage" cov(TylerCovariance(), X)
            for intensity in (ConditionNumberIntensity(), SphericityIntensity(), 0.3),
                tgt in (DiagonalTarget(), ConstantCorrelationTarget()),
                rw in (nothing, MinimumCovarianceDeterminantReweighting())

                ce = MinimumCovarianceDeterminant(; rw = rw,
                                                  shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                              intensity,
                                                                                              target = tgt))
                r = StatsAPI.fit(ce, X)
                @test isposdef(r.sigma)
                @test issymmetric(r.sigma)
                @test bad ⊆ findall(r.outliers)
                @test count(r.outliers) <= length(bad) + 8
                @test all(iszero, r.w[bad])
                @test relerr(r.sigma, S) < relerr(cov(X), S) / 5
                @test cov(ce, X) == r.sigma
                @test 0 < r.intensity < 1
            end
            # The default reweights, and the reweighting makes the error smaller.
            raw = MinimumCovarianceDeterminant(; rw = nothing,
                                               shr = MinimumCovarianceDeterminantShrinkage())
            full = MinimumCovarianceDeterminant(;
                                                shr = MinimumCovarianceDeterminantShrinkage())
            @test relerr(cov(full, X), S) < relerr(cov(raw, X), S)
            fm = MinimumCovarianceDeterminant(; alg = FastMCD(; seed = 1, n_starts = 60),
                                              shr = MinimumCovarianceDeterminantShrinkage())
            @test bad ⊆ findall(StatsAPI.fit(fm, X).outliers)
            # One outlier row: Tyler's shape does not resist a cluster of them.
            Y, = shrinkage_test_sample(StableRNG(seed), 50, 70, 0)
            Y[7, :] .+= 10 .* vec(std(Y; dims = 1)) .* sign.(randn(StableRNG(seed), 70))
            for alg in (TraceNormalisedShrinkage(), PenalisedShrinkage()),
                intensity in
                (OracleIntensity(), AsymptoticIntensity(), SphericityIntensity(),
                 ConditionNumberIntensity(), 0.6)

                ce = TylerCovariance(; shr = TylerShrinkage(; form = alg, intensity))
                r = StatsAPI.fit(ce, Y)
                @test isposdef(r.sigma)
                @test issymmetric(r.sigma)
                @test r.outliers[7]
                @test count(r.outliers) <= 8
                @test cov(ce, Y) == r.sigma
                @test 0 < r.intensity <= 1
                @test r.w[7] < median(r.w)
            end
        end
    end
    @testset "The equations of the shrunk MCD" begin
        X, = shrinkage_test_sample(StableRNG(4), 80, 30, 8)
        s = map(x -> POR.robust_column_scale(x .- median(x), median(x)), eachcol(X))
        for (tgt, T) in ((DiagonalTarget(), Matrix(Diagonal(s .^ 2))),
                         (IdentityTarget(), Matrix(1.0I, 30, 30)),
                         (ScaledIdentityTarget(), Matrix(mean(s .^ 2) * I, 30, 30)))
            ce = MinimumCovarianceDeterminant(; alpha = 0.75, rw = nothing,
                                              shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                          target = tgt,
                                                                                          intensity = 0.2))
            r = StatsAPI.fit(ce, X)
            idx = findall(isone, r.w)
            @test length(idx) == 60
            c = POR.mcd_consistency(30, 60 / 80)
            @test r.mu ≈ vec(mean(X[idx, :]; dims = 1))
            @test r.sigma ≈ 0.2 * T + 0.8 * c * cov(X[idx, :])
            # The subset is a fixed point of the shrunk concentration step.
            d2 = sqdist(X, r.mu, r.sigma)
            @test sort(partialsortperm(d2, 1:60)) == idx
            # A distance outside the subset is the distance of the fit, and one inside is the
            # distance from the fit that leaves the observation out.
            out = setdiff(1:80, idx)
            @test r.d2[out] ≈ d2[out]
            i = idx[5]
            rest = setdiff(idx, i)
            S = cov(X[rest, :]) * (58 / 59)
            @test r.d2[i] ≈ only(sqdist(X[i:i, :], vec(mean(X[rest, :]; dims = 1)),
                                        0.2 * T + 0.8 * c * S))
        end
        # The equicorrelation target reads the Kendall correlations.
        K = sinpi.(corkendall(X) ./ 2)
        cbar = (sum(K) - 30) / (30 * 29)
        T = s .* (cbar .+ (1 - cbar) * I(30)) .* s'
        smp = POR.mcd_sample(MinimumCovarianceDeterminantShrinkage(;
                                                                   target = ConstantCorrelationTarget()),
                             X, nothing)
        @test smp.target ≈ T
        # In the coordinates of the search, the target is the identity matrix.
        @test POR.shrinkage_target(T, T) === T
        L = smp.Z \ (first(POR.mcd_standardise(X, nothing)))
        @test L * L' ≈ Diagonal(inv.(s)) * T * Diagonal(inv.(s))
        # A fixed target gives the rule that builds it, and a view slices it.
        fixed = MinimumCovarianceDeterminantShrinkage(; target = T, intensity = 0.2)
        rule = MinimumCovarianceDeterminantShrinkage(; target = ConstantCorrelationTarget(),
                                                     intensity = 0.2)
        @test cov(MinimumCovarianceDeterminant(; shr = fixed), X) ≈
              cov(MinimumCovarianceDeterminant(; shr = rule), X)
        v = POR.port_opt_view(MinimumCovarianceDeterminant(; shr = fixed), 1:4)
        @test v.shr.target == T[1:4, 1:4]
        @test POR.port_opt_view(rule, 1:4) === rule
        # A given centre fixes the location, and the divisor is the size of the subset.
        m0 = vec(median(X; dims = 1))
        for alg in (DetMCD(), FastMCD(; seed = 2, n_starts = 5, n_best = 2)),
            intensity in (0.2, SphericityIntensity(), ConditionNumberIntensity())

            ce = MinimumCovarianceDeterminant(; alg, me = MedianExpectedReturns(),
                                              rw = nothing,
                                              shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                          intensity))
            r = StatsAPI.fit(ce, X)
            @test r.mu == m0
            idx = findall(isone, r.w)
            D = X[idx, :] .- m0'
            c = POR.mcd_consistency(30, length(idx) / 80)
            @test r.sigma ≈
                  r.intensity * Diagonal(s .^ 2) + (1 - r.intensity) * c * D'D / length(idx)
        end
        # Every observation, and one variable: no search.
        full = MinimumCovarianceDeterminant(; alpha = 1, rw = nothing,
                                            shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                        intensity = 0.2))
        @test cov(full, X) ≈ 0.2 * Diagonal(s .^ 2) + 0.8 * cov(X)
        one_asset = MinimumCovarianceDeterminant(; rw = nothing,
                                                 shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                             intensity = 0.2))
        r1 = StatsAPI.fit(one_asset, X[:, 1:1])
        sx = sort(X[:, 1])
        best = minimum(var(sx[k:(k + 40)]) for k in 1:40)
        @test r1.sigma[1] ≈ 0.2 * s[1]^2 + 0.8 * best * POR.mcd_consistency(1, 41 / 80)
        # A full shrinkage gives the target.
        @test cov(MinimumCovarianceDeterminant(;
                                               shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                           intensity = 1)),
                  X) ≈ Diagonal(s .^ 2)
    end
    @testset "Parity with R" begin
        # R 4.5.3, `rrcov` 1.7-7, `CovMrcd(X, h = 21, rho = 0.2)` and
        # `CovMrcd(X, h = 30, maxcond = 3)`. The `rho` of the second comes from `uniroot`, whose
        # tolerance is 1e-4.
        rng = StableRNG(31)
        A = randn(rng, 4, 4)
        X = Matrix((cholesky(A * A' + I).L * randn(rng, 4, 40))')
        X[1:5, :] .= 8 .+ 0.5 .* randn(rng, 5, 4)
        r = StatsAPI.fit(MinimumCovarianceDeterminant(; rw = nothing,
                                                      shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                  intensity = 0.2)),
                         X)
        @test findall(isone, r.w) ==
              [8, 9, 10, 12, 14, 15, 16, 17, 21, 22, 23, 27, 29, 31, 32, 33, 34, 35, 37, 38,
               39]
        @test r.mu ≈ [-0.33338082753357945, -0.47027683541339932, 0.56778163390352920,
                      0.47786265858703270]
        @test r.sigma ≈
              [3.5500840474784909 -2.8160314717250192 2.1994560623879384 -1.9355857577468434
               -2.8160314717250192 10.4815945061872728 -5.3366864937287000 3.1272921716744997
               2.1994560623879384 -5.3366864937287000 8.3714382582355533 -1.4406273009269495
               -1.9355857577468432 3.1272921716744997 -1.4406273009269492 5.4982509016698886]
        rule = ConditionNumberIntensity(; max_cond = 3)
        r = StatsAPI.fit(MinimumCovarianceDeterminant(; alpha = 0.75, rw = nothing,
                                                      shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                  intensity = rule)),
                         X)
        @test isapprox(r.intensity, 0.35337745260028769; atol = 1e-4)
        @test r.mu ≈ [-0.063857872746176936, -0.813832938088058233, 0.612016875529001636,
                      0.126419103613180095]
        @test isapprox(r.sigma,
                       [3.8139090487273597 -2.0062676011708649 1.3236865189080627 -1.2591896664615763
                        -2.0062676011708649 10.4996461570338138 -3.4288638283055062 0.7964069413710438
                        1.3236865189080627 -3.4288638283055057 8.1387548943498551 -0.4510623185940757
                        -1.2591896664615765 0.7964069413710438 -0.4510623185940757 6.1823144494176931];
                       rtol = 1e-4)
    end
    @testset "The search of the shrunk MCD" begin
        X, = shrinkage_test_sample(StableRNG(9), 50, 70, 5)
        smp = POR.mcd_sample(MinimumCovarianceDeterminantShrinkage(), X, nothing)
        Z = smp.Z
        h, c = 26, POR.mcd_consistency(70, 26 / 50)
        @test POR.mcd_subset_size(MinimumCovarianceDeterminantShrinkage(), 0.5, 50, 70) == h
        @test POR.mcd_subset_size(MinimumCovarianceDeterminantShrinkage(), 0.75, 50, 70) ==
              38
        @test POR.mcd_subset_size(MinimumCovarianceDeterminantShrinkage(), 0.5, 51, 70) ==
              26
        # The ceiling is exact: 0.55 * 100 is 55.00000000000001.
        @test all(k -> POR.mcd_subset_size(MinimumCovarianceDeterminantShrinkage(), k / 100,
                                           100, 70) == k, 51:100)
        # A shrunk concentration step never raises the determinant. With fewer observations than
        # assets, the subset of a start is often its own fixed point.
        Q = first(POR.mcd_standardise(first(shrinkage_test_sample(StableRNG(2), 120, 10,
                                                                  12)), nothing))
        reg = POR.subset_shrinkage(0.2, POR.mcd_consistency(10, 61 / 120), 10)
        start = collect(1:61)
        o0, o1, o9 = [POR.mcd_csteps(Q, start, 61, false, reg, j, nothing,
                                     PivotShareTest())[2] for j in (0, 1, 200)]
        @test o9 <= o1 < o0
        # The starts do not depend on the basis that the linear algebra library takes for the null
        # space of a singular correlation estimate, and a regular estimate keeps every direction.
        Ps = POR.detmcd_directions(Z)
        @test size(Ps[1], 2) < 70
        @test size(Ps[4], 2) == 50
        @test all(P -> P' * P ≈ I, Ps)
        Y = Z * Ps[1]
        @test POR.outside_directions(Z, Y, Ps[1]) ≈
              vec(sum(abs2, Z * nullspace(Matrix(Ps[1]')); dims = 2))
        @test iszero(POR.outside_directions(Q, Q, Matrix(1.0I, 10, 10)))
        @test size(POR.regular_directions([1.0 2.0; 2.0 1.0])) == (2, 2)
        @test size(POR.regular_directions([1.0 1.0; 1.0 1.0])) == (2, 1)
        o = randperm(StableRNG(1), 70)
        @test map(sort, POR.mcd_starts(DetMCD(), Z[:, o], h, false, 0.1)) ==
              map(sort, POR.mcd_starts(DetMCD(), Z, h, false, 0.1))
        # The pooled intensity: the largest one of the starts that stay.
        starts = [collect(i:(i + h - 1)) for i in 1:6]
        rho, kept = POR.pooled_intensity(0.05, Z, starts, c, false)
        @test rho == 0.05 && length(kept) == 6
        rho, kept = POR.pooled_intensity(0.4, Z, starts, c, false)
        @test rho == 0.4 && length(kept) == 6
        own = [POR.mcd_intensity(smp.intensity, Z, idx, c, false) for idx in starts]
        rho, kept = POR.pooled_intensity(smp.intensity, Z, starts, c, false)
        @test kept == starts[own .<= max(0.1, median(own))]
        @test rho == maximum(own[own .<= max(0.1, median(own))])
        loose = ConditionNumberIntensity(; max_cond = 1e6)
        rho, kept = POR.pooled_intensity(loose, Z, starts, c, false)
        @test rho < 0.1 && length(kept) == 6
        # The closed form of the condition number.
        for idx in starts[1:2], max_cond in (50, 10.0)
            r = POR.mcd_intensity(ConditionNumberIntensity(; max_cond), Z, idx, c, false)
            @test cond(r * I + (1 - r) * c * cov(Z[idx, :])) ≈ max_cond
        end
        # A well-conditioned subset gets no shrinkage, and the estimate is then the MCD.
        Y = randn(StableRNG(3), 400, 3)
        @test iszero(POR.mcd_intensity(ConditionNumberIntensity(), Y, 1:200, 1.0, false))
        free = StatsAPI.fit(MinimumCovarianceDeterminant(; rw = nothing,
                                                         shr = MinimumCovarianceDeterminantShrinkage()),
                            Y)
        @test iszero(free.intensity)
        idx = findall(isone, free.w)
        @test free.sigma ≈ POR.mcd_consistency(3, 201 / 400) * cov(Y[idx, :])
        # The reweighted fit meets the bound too.
        r = StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                      shr = MinimumCovarianceDeterminantShrinkage()),
                         X)
        sd = map(x -> POR.robust_column_scale(x .- median(x), median(x)), eachcol(X))
        @test cond(Diagonal(inv.(sd)) * r.sigma * Diagonal(inv.(sd))) <= 50 * (1 + 1e-8)
        # The sphericity at the normal model.
        idx = starts[1]
        D = Z .- median(Z; dims = 1)
        G = signs(D)' * signs(D) / 50
        g = clamp(50 / 49 * (70 * tr(G * G) - 70 / 50), 1, 70)
        b = ((g + 70) / 25)
        @test POR.mcd_intensity(SphericityIntensity(), Z, idx, c, false) ≈ b / (g - 1 + b)
    end
    @testset "The equations of the shrunk Tyler shape" begin
        X, = shrinkage_test_sample(StableRNG(5), 40, 60, 0)
        n, p = size(X)
        m0 = vec(median(X; dims = 1))
        W = (X .- m0') ./ POR.quantile_scale.(eachcol(X .- m0'), nothing, m0)'
        V = POR.tyler_shape(POR.ShapeShrinkage(TraceNormalisedShrinkage(), 0.3), W, nothing,
                            1000)
        d2 = sqdist(W, zeros(p), V)
        B = 0.7 * p / n * W' * (W ./ d2) + 0.3 * I
        @test isapprox(p * B / tr(B), V; rtol = 1e-6)
        U = POR.tyler_shape(POR.ShapeShrinkage(PenalisedShrinkage(), 0.6), W, nothing, 1000)
        d2 = sqdist(W, zeros(p), U)
        @test isapprox(0.4 * p / n * W' * (W ./ d2) + 0.6 * I, U; rtol = 1e-6)
        @test isapprox(tr(inv(U)), p; rtol = 1e-6)
        # The two forms give one set of shapes.
        U = POR.tyler_shape(POR.ShapeShrinkage(PenalisedShrinkage(), 1 - 0.7 * p / tr(B)),
                            W, nothing, 1000)
        @test isapprox(p * U / tr(U), V; rtol = 1e-6)
        # The estimate: the shape in the coordinates of the target, and the trace of the robust
        # variances.
        for alg in (TraceNormalisedShrinkage(), PenalisedShrinkage())
            r = StatsAPI.fit(TylerCovariance(; me = MedianExpectedReturns(),
                                             shr = TylerShrinkage(; form = alg,
                                                                  intensity = 0.6)), X)
            v = POR.quantile_scale.(eachcol(X .- m0'), nothing, m0) .^ 2
            V = Diagonal(sqrt.(v)) *
                POR.tyler_shape(POR.ShapeShrinkage(alg, 0.6), W, nothing, 1000) *
                Diagonal(sqrt.(v))
            @test r.mu == m0
            @test r.sigma ≈ V * sum(v) / tr(V)
            @test tr(r.sigma) ≈ sum(v)
            @test r.intensity == 0.6
        end
        # The joint location is the spatial median in the metric of the shape.
        r = StatsAPI.fit(TylerCovariance(; shr = TylerShrinkage()), X)
        d = sqrt.(sqdist(X, r.mu, r.sigma))
        @test norm(sum((X .- r.mu') ./ d; dims = 1)) < 1e-4
        # A target that is not diagonal, and a fixed target, whose scale has no effect.
        v = POR.quantile_scale.(eachcol(X .- m0'), nothing, m0) .^ 2
        R = cov2cor(signs(W)' * signs(W))
        cbar = (sum(R) - p) / (p * (p - 1))
        T = sqrt.(v) .* (cbar .+ (1 - cbar) * I(p)) .* sqrt.(v)'
        est(tgt) = TylerCovariance(; shr = TylerShrinkage(; target = tgt, intensity = 0.5))
        @test cov(est(ConstantCorrelationTarget()), X) ≈ cov(est(T), X)
        @test isapprox(cov(est(3 * T), X), cov(est(T), X); rtol = 1e-6)
        @test isapprox(cov(est(IdentityTarget()), X), cov(est(ScaledIdentityTarget()), X);
                       rtol = 1e-6)
        @test POR.port_opt_view(est(T), 1:3).shr.target == T[1:3, 1:3]
        # A given variance estimator, and a full shrinkage.
        sv = cov(TylerCovariance(; ve = SimpleVariance(), shr = TylerShrinkage()), X)
        @test sqrt.(diag(sv)) ≈ vec(std(X; dims = 1))
        one_rho = TylerCovariance(; shr = TylerShrinkage(; intensity = 1))
        @test cov(one_rho, X) ≈ Diagonal(v)
        # More observations than assets and an intensity of zero: the shape of Tyler.
        Y, = shrinkage_test_sample(StableRNG(6), 200, 4, 0)
        for alg in (TraceNormalisedShrinkage(), PenalisedShrinkage())
            z = TylerCovariance(; shr = TylerShrinkage(; form = alg, intensity = 0))
            @test isapprox(cor(z, Y), cor(TylerCovariance(), Y); rtol = 1e-6)
        end
        # The scale of an asset that does not trade on most days.
        @test POR.quantile_scale([0.0, 0.0, 0.0, 1.0, -2.0], nothing, 0.0) > 0
    end
    @testset "The rules of the Tyler intensity" begin
        X, = shrinkage_test_sample(StableRNG(8), 40, 60, 0)
        n, p = size(X)
        W = (X .- median(X; dims = 1)) ./ std(X; dims = 1)
        Rt = p / n * signs(W)' * signs(W)
        t = tr(Rt * Rt)
        tn, pn = TraceNormalisedShrinkage(), PenalisedShrinkage()
        ti(rule, alg) = POR.tyler_intensity(rule, alg, W, nothing, zeros(p), TYC)
        @test ti(0.25, tn) == 0.25
        # The oracle of each form.
        @test ti(OracleIntensity(), tn) ≈
              (p^2 + (1 - 2 / p) * t) / ((p^2 - n * p - 2n) + (n + 1 + 2 * (n - 1) / p) * t)
        oracle(V, n, p) = (a = p - 2 + p * tr(V);
                           a / (a + n * (p + 2) * (tr(inv(V)^2) / p - 1)))
        pilot = POR.tyler_shape(POR.ShapeShrinkage(pn, 1 - n / (2p)), W, nothing, 1000)
        @test isapprox(ti(OracleIntensity(), pn), oracle(pilot, n, p); rtol = 1e-5)
        Y = randn(StableRNG(1), 100, 5)
        V = POR.tyler_shape(nothing, Y, nothing, 1000)
        V *= tr(inv(V)) / 5
        @test POR.tyler_intensity(OracleIntensity(), pn, Y, nothing, nothing, TYC) ≈
              oracle(V, 100, 5)
        # The asymptotic rule reaches its equation within the width of the bisection.
        r = p / n / (t / p - 1)
        rho = ti(AsymptoticIntensity(), tn)
        function gap(rho)
            a = mean(sqdist(W, zeros(p),
                            POR.tyler_shape(POR.ShapeShrinkage(tn, rho), W, nothing, 1000)) ./
                     vec(sum(abs2, W; dims = 2)))
            return rho * a / (1 - rho + rho * a) - r
        end
        @test gap(rho) >= 0 > gap(rho - 2^-10)
        rho = ti(AsymptoticIntensity(), pn)
        weight(rho) = rho * p /
                      tr(POR.tyler_shape(POR.ShapeShrinkage(pn, rho), W, nothing, 1000))
        step = (n / p) / 2^10
        @test weight(rho) >= r > weight(rho - step)
        # The sphericity.
        g = clamp(n / (n - 1) * (t / p - p / n), 1, p)
        beta = n * (g - 1) / (n * (g - 1) * (1 - 1 / n) + (p - 1) / (p + 2) * (2g + p))
        @test ti(SphericityIntensity(), tn) ≈ 1 - beta
        rho = ti(SphericityIntensity(), pn)
        @test weight(rho) >= 1 - beta > weight(rho - step)
        # The condition number.
        for (alg, st) in ((tn, 2^-10), (pn, step))
            rho = ti(ConditionNumberIntensity(; max_cond = 20), alg)
            @test cond(POR.tyler_shape(POR.ShapeShrinkage(alg, rho), W, nothing, 1000)) <=
                  20 <
                  cond(POR.tyler_shape(POR.ShapeShrinkage(alg, rho - st), W, nothing, 1000))
        end
        @test iszero(POR.tyler_intensity(ConditionNumberIntensity(), tn, Y, nothing,
                                         zeros(5), TYC))
        # Data that are spherical: the target is the answer.
        E = Matrix(1.0I, 6, 6)
        E = vcat(E, -E)
        for alg in (tn, pn)
            @test isone(POR.tyler_intensity(AsymptoticIntensity(), alg, E, nothing, nothing,
                                            TYC))
            @test isone(POR.tyler_intensity(SphericityIntensity(), alg, E, nothing, nothing,
                                            TYC))
        end
        # The normal sample: the oracle is near to the intensity of the smallest error.
        errs(rho) = mean(begin
                             Xs, S = shrinkage_test_sample(StableRNG(k), 40, 40, 0)
                             C = cov(TylerCovariance(;
                                                     shr = TylerShrinkage(;
                                                                          intensity = rho)),
                                     Xs)
                             relerr(C / tr(C), S / tr(S))
                         end
                         for k in 1:3)
        grid = minimum(errs, (0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8))
        for rule in (OracleIntensity(), AsymptoticIntensity(), SphericityIntensity())
            @test errs(rule) < 1.15 * grid
        end
    end
    @testset "Data spherical to rounding take the full shrinkage (#2868)" begin
        # The rows of a Hadamard matrix of 4, 8 or 16 assets and their negatives, with the
        # observations in another order, some signs flipped and a scale. The spatial sign
        # scatter is the identity matrix in exact arithmetic, and so is the Tyler shape. The
        # exact intensity of `AsymptoticIntensity`, and of `OracleIntensity` with
        # `PenalisedShrinkage`, is then one. Each rule divides by the excess over one of a
        # ratio that is at least one in exact arithmetic, and the excess rounds below zero
        # on some of these samples. The rounding gave the asymptotic weight a large negative
        # value, so the asymptotic rule returned the least shrinkage, and the oracle an
        # intensity above one.
        function hadamard_sample(k, a, c)
            H = ones(1, 1)
            for _ in 1:k
                H = [H H; H -H]
            end
            p = size(H, 1)
            Y = c .* H[mod.(a .* (0:(p - 1)), p) .+ 1, :] .*
                transpose((-1.0) .^ (a .* (1:p) .÷ 3))
            return vcat(Y, -Y)
        end
        tn, pn = TraceNormalisedShrinkage(), PenalisedShrinkage()
        cases = Iterators.product(2:4, (1, 3), 0.01:0.0371:1.5)
        Ws = [target_coordinates(hadamard_sample(k, a, c)) for (k, a, c) in cases]
        # A count of the samples that fail, so that a failure prints numbers.
        @test count(W -> !(POR.asymptotic_weight(W, nothing) > 0), Ws) == 0
        for alg in (tn, pn)
            @test count(W -> !isone(POR.tyler_intensity(AsymptoticIntensity(), alg, W,
                                                        nothing, nothing, TYC)), Ws) == 0
        end
        rhos = [first(POR.penalised_oracle(W, nothing, TYC.max_iters)) for W in Ws]
        @test count(>(1), rhos) == 0
        @test count(rho -> !isapprox(rho, 1; atol = 1e-12), rhos) == 0
        # The fit reports the intensity one, which a fixed intensity takes too.
        X = hadamard_sample(4, 1, 0.3)
        for alg in (tn, pn)
            res = StatsAPI.fit(TylerCovariance(;
                                               shr = TylerShrinkage(;
                                                                    intensity = AsymptoticIntensity(),
                                                                    form = alg)), X)
            @test isone(res.intensity)
            @test res.sigma ≈ StatsAPI.fit(TylerCovariance(;
                                           shr = TylerShrinkage(; intensity = 1.0,
                                                                form = alg)), X).sigma rtol = 1e-12
        end
    end
    @testset "Observation weights" begin
        X, = shrinkage_test_sample(StableRNG(2), 30, 45, 0)
        k = rand(StableRNG(2), 1:3, 30)
        Xr = reduce(vcat, [repeat(X[i:i, :], k[i]) for i in 1:30])
        # Frequency weights repeat the observations.
        for intensity in
            (0.5, OracleIntensity(), SphericityIntensity(), AsymptoticIntensity())
            shr = TylerShrinkage(; intensity)
            a = StatsAPI.fit(TylerCovariance(; shr, w = fweights(k)), X)
            b = StatsAPI.fit(TylerCovariance(; shr), Xr)
            @test isapprox(a.sigma, b.sigma; rtol = 1e-6)
            @test a.intensity ≈ b.intensity
        end
        ew = eweights(1:30, 0.05)
        @test isposdef(cov(TylerCovariance(; shr = TylerShrinkage(), w = ew), X))
        # The bound of the penalised form reads the largest share of the weight.
        @test POR.tyler_intensity_bound(POR.observation_weight_vector(X, nothing), 45) ≈
              1 - 30 / 45
        @test POR.tyler_intensity_bound(POR.observation_weight_vector(X, ew), 45) ≈
              1 - sum(ew) / (45 * maximum(ew))
        @test POR.tyler_intensity_bound(POR.observation_weight_vector(randn(StableRNG(1),
                                                                            20, 4),
                                                                      nothing), 4) == -4
    end
    @testset "Outlier flags and composition" begin
        # The cut-off with no shrinkage is the chi-squared quantile.
        @test POR.robust_outliers(nothing, [1.0, 8.0], 2, 0.975) == [false, true]
        d2 = vcat(fill(5.0, 3), collect(4.0:0.1:6.0), 60.0)
        @test findall(POR.robust_outliers(0.1, d2, 2, 0.975)) == [length(d2)]
        # A fit with no shrinkage keeps its distances.
        @test POR.leave_one_out!([1.0, 2.0], [1], 1.5, false) == [1.0, 2.0]
        @test isnothing(POR.mcd_intensity(nothing, d2', [1], 1.0, false))
        @test isnothing(POR.subset_shrinkage(nothing, 1.0, 2))
        S = [2.0 0.5; 0.5 1.0]
        @test POR.shrink_scatter!(copy(S), nothing) == S
        @test POR.shrink_scatter!(copy(S), 3.0) == 3 * S
        X, = shrinkage_test_sample(StableRNG(1), 40, 50, 0)
        X32 = Float32.(X)
        for ce in
            (MinimumCovarianceDeterminant(; shr = MinimumCovarianceDeterminantShrinkage()),
             MinimumCovarianceDeterminant(;
                                          shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                      intensity = 0.2f0)),
             MinimumCovarianceDeterminant(;
                                          shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                      target = ConstantCorrelationTarget(),
                                                                                      intensity = SphericityIntensity())),
             TylerCovariance(; shr = TylerShrinkage()),
             TylerCovariance(;
                             shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                  intensity = 0.8f0)))
            @test eltype(cov(ce, X32)) == Float32
            @test cov(ce, Matrix(X'); dims = 2) ≈ cov(ce, X)
            pr = prior(EmpiricalPrior(; me = RobustExpectedReturns(; ce = ce), ce = ce), X)
            @test pr.sigma ≈ cov(ce, X)
            @test pr.mu ≈ StatsAPI.fit(ce, X).mu
            on = partial_fit!(POR.update_online_estimator(Online(ce)), X[1:20, :])
            on = partial_fit!(on, X[21:end, :])
            @test cov(on) ≈ cov(ce, X)
            @test POR.factory(ce, eweights(1:40, 0.05)).shr === ce.shr
        end
        @test POR.port_opt_view(MinimumCovarianceDeterminant(), 1:2).shr === nothing
        tyler_rule = TylerShrinkage()
        @test POR.port_opt_view(tyler_rule, 1:2) === tyler_rule
    end
    @testset "A scatter inside the bound of the condition number" begin
        # The closed form of the intensity has the denominator `max_cond - 1 + a`, and a scatter
        # inside the bound has a negative `a`. The denominator is then zero or negative.
        Y = randn(StableRNG(3), 400, 3)
        for s in (0.9, 1.0, 1.05, 1.2, 10.0)
            @test iszero(POR.mcd_intensity(ConditionNumberIntensity(), s * Y, 1:400, 1.0,
                                           false))
        end
        for seed in 1:40
            r = StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                          shr = MinimumCovarianceDeterminantShrinkage()),
                             randn(StableRNG(seed), 100, 2))
            @test iszero(r.intensity)
            @test isposdef(r.sigma)
        end
        wide = StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                         shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                     target = IdentityTarget())),
                            10 * Y)
        @test iszero(wide.intensity)
        @test relerr(wide.sigma, cov(10 * Y)) < 0.2
    end
    @testset "The bound of a fit that solves the location (#2619)" begin
        # With n <= p and no fixed centre, the location lies in the affine span of the
        # observations, of dimension n - 1, so the penalised shape needs rho > 1 - (n - 1)/p.
        pn = PenalisedShrinkage()
        X = randn(StableRNG(1), 30, 45)
        ew = eweights(1:30, 0.05)
        @test tib(X, nothing, false) ≈ 1 - 29 / 45
        @test tib(X, ew, false) ≈ max(tib(X, ew), 1 - 29 / 45)
        @test tib(X, nothing, true) == tib(X, nothing) ≈ 1 - 30 / 45
        Y = randn(StableRNG(1), 20, 4)
        @test tib(Y, nothing, false) == -4
        pen(intensity; kw...) = TylerCovariance(;
                                                shr = TylerShrinkage(; form = pn,
                                                                     intensity), kw...)
        # A fixed intensity at or below the bound gets the named cause, not a singular shape.
        X4 = randn(StableRNG(7), 4, 5) ./ 100
        @test_throws "needs an intensity above 0.4" cov(pen(0.2), X4)
        @test_throws "needs an intensity above 0.4" cov(pen(0.38), X4)
        @test isposdef(cov(pen(0.45), X4))
        # A fixed centre keeps the bound 1 - n/p.
        @test isposdef(@test_logs cov(pen(0.25; me = MedianExpectedReturns()), X4))
        # A fixed centre in the affine hull, such as the sample mean, keeps the bound of the
        # joint location, 1 - (n - 1)/p, in the fit, in a prior and as the start of an S
        # estimate (#2672).
        ser_pen = pen(0.25; me = SimpleExpectedReturns())
        @test_throws DomainError cov(ser_pen, X4)
        @test_throws "needs an intensity above 0.4" cov(ser_pen, X4)
        @test occursin("needs an intensity above 0.4", POR.fit_rows_message(ser_pen, X4))
        @test occursin("needs an intensity above 0.4",
                       POR.fixed_centre_rows_message(pen(0.25), X4, nothing, nothing,
                                                     false))
        @test isnothing(POR.fixed_centre_rows_message(pen(0.25), X4, nothing, nothing,
                                                      true))
        @test isposdef(cov(pen(0.45; me = SimpleExpectedReturns()), X4))
        # The rule of the condition number returns an intensity above the bound of the fit,
        # at which the joint fit converges.
        for (n, p) in ((4, 5), (7, 10), (9, 20))
            Xs = randn(StableRNG(2), n, p) ./ 100
            res = @test_logs CLIMBS StatsAPI.fit(pen(ConditionNumberIntensity()), Xs)
            @test res.intensity > 1 - (n - 1) / p
            @test isposdef(res.sigma)
            # At the centre zero, the rule finds an intensity at or below the bound. The
            # second bisection reads the shapes of the joint fit, so the rule holds there.
            W = Xs .- median(Xs; dims = 1)
            lo = tib(W, nothing, false)
            @test POR.tyler_intensity(ConditionNumberIntensity(), pn, W, nothing, zeros(p),
                                      TYC) <= lo
            rho = first(POR.joint_fit_floor(ConditionNumberIntensity(), pn, W, nothing,
                                            nothing, TYC))
            @test rho > lo
            V = last(POR.tyler_fixed_point(W, nothing, nothing, POR.ShapeShrinkage(pn, rho),
                                           1000))
            @test cond(V) <= 50
            # A fixed centre, and the trace-normalised form, keep the intensity at the centre
            # zero.
            for (alg, centre) in ((pn, zeros(p)), (TraceNormalisedShrinkage(), nothing))
                @test POR.tyler_intensity(ConditionNumberIntensity(), alg, W, nothing,
                                          centre, TYC) ==
                      POR.tyler_intensity(ConditionNumberIntensity(), alg, W, nothing,
                                          zeros(p), TYC)
            end
        end
        # With n > p, the joint location can approach an observation, and the shape becomes
        # singular. A fixed intensity or no shrinkage names that cause, and a fixed centre
        # fits the same window.
        X53 = randn(StableRNG(1), 5, 3) ./ 100
        @test_throws "the location approaches an observation" cov(pen(0.05), X53)
        @test isposdef(@test_logs cov(pen(ConditionNumberIntensity();
                                          me = MedianExpectedReturns()), X53))
        X12 = randn(StableRNG(101203), 12, 10) ./ 100
        @test_throws "the location approaches an observation" cov(TylerCovariance(), X12)
        @test isposdef(@test_logs cov(TylerCovariance(; me = MedianExpectedReturns()), X12))
    end
    @testset "The rule of the condition number with the joint location (#2619)" begin
        pn, tn = PenalisedShrinkage(), TraceNormalisedShrinkage()
        cn = ConditionNumberIntensity()
        shrunk(alg; kw...) = TylerCovariance(;
                                             shr = TylerShrinkage(; form = alg,
                                                                  intensity = cn), kw...)
        # The windows of the issue, n > p. At the intensity that the rule finds at the centre
        # zero, the joint location approaches an observation, and the shape is singular. The
        # rule takes a larger intensity, at which the joint fit converges and meets
        # `max_cond`.
        for (seed, n, p) in ((1, 5, 3), (2, 8, 5))
            X = randn(StableRNG(seed), n, p) ./ 100
            @test isposdef(@test_logs CLIMBS cov(shrunk(pn), X))
            W = X .- median(X; dims = 1)
            r0 = POR.tyler_intensity(cn, pn, W, nothing, zeros(p), TYC)
            @test isnothing(POR.tyler_steps(W, nothing, nothing, POR.ShapeShrinkage(pn, r0),
                                            1000))
            # The method of the rule returns the intensity at the centre zero, and the floor
            # of the joint fit raises it.
            @test POR.tyler_intensity(cn, pn, W, nothing, nothing, TYC) == r0
            rho, fit = POR.joint_fit_floor(cn, pn, W, nothing, nothing, TYC)
            @test rho > r0
            mu, V, done = POR.tyler_steps(W, nothing, nothing, POR.ShapeShrinkage(pn, rho),
                                          1000)
            @test done
            @test cond(V) <= 50
            # The climb returns the fit of its last passing step (#2649).
            @test fit == (mu, V)
        end
        # The trace-normalised form, the same mechanism.
        X = randn(StableRNG(3051), 5, 3) ./ 100
        zero_tn = TylerCovariance(; shr = TylerShrinkage(; intensity = 0.0))
        @test_throws "the location approaches an observation" cov(zero_tn, X)
        @test (@test_logs CLIMBS StatsAPI.fit(shrunk(tn), X)).intensity > 0
        # With observation weights and n <= p, the joint fit can be singular a little above
        # the bound of the fit. With a fixed centre, a step of the bisection can be singular.
        # The search reads either as an intensity that does not reach the bound.
        # The weights are built outside `@test_logs`, which then reads the logs of the fit
        # alone: StatsBase warns that `eweights` will change its default.
        Y = randn(StableRNG(12), 5, 10) ./ 100
        w5 = eweights(1:5, 0.1)
        res = @test_logs CLIMBS StatsAPI.fit(shrunk(pn; w = w5), Y)
        @test res.intensity > tib(Y, w5, false)
        Z = randn(StableRNG(2041), 4, 2) ./ 100
        w4 = eweights(1:4, 0.1)
        @test isposdef(@test_logs cov(shrunk(pn; w = w4, me = MedianExpectedReturns()), Z))
        # No intensity below one meets the bound: the named error.
        X = randn(StableRNG(1), 5, 3) ./ 100
        W = X .- median(X; dims = 1)
        r0 = POR.tyler_intensity(cn, pn, W, nothing, zeros(3), TYC)
        tight = ConditionNumberIntensity(; max_cond = 1 + 1e-9)
        @test_throws "finds no intensity below one" POR.joint_fit_intensity(tight, pn, W,
                                                                            nothing, r0,
                                                                            TYC)
    end
    @testset "The rule of the condition number with observation weights (#2632)" begin
        # With weights and n <= p, the joint fit can be singular, or not converge, at the
        # intensity of the first search, above the bound of the fit. The rule checks the joint
        # fit there, and searches upward over joint fits. The rows of the table of the issue.
        pn, cn = PenalisedShrinkage(), ConditionNumberIntensity()
        for (n, p, lam) in
            ((5, 10, 0.1), (7, 10, 0.1), (6, 10, 0.1), (8, 10, 0.1), (4, 10, 0.3),
             (6, 10, 0.3), (5, 20, 0.2), (9, 20, 0.05))
            X = randn(StableRNG(12), n, p) ./ 100
            w = eweights(1:n, lam)
            W = X .- median(X; dims = 1)
            lo = tib(W, w, false)
            r0 = POR.tyler_intensity(cn, pn, W, w, zeros(p), TYC)
            step(r) = POR.bounded_fit(cn, pn, W, w, nothing, r, 1000)
            r1 = r0 > lo ? r0 : POR.bisect_unit_interval(step, lo, 10)[1]
            fit0 = POR.tyler_steps(W, w, nothing, POR.ShapeShrinkage(pn, r1), 1000)
            @test isnothing(fit0) || !fit0[3]
            @test POR.tyler_intensity(cn, pn, W, w, nothing, TYC) == r1
            rho, fit = POR.joint_fit_floor(cn, pn, W, w, nothing, TYC)
            @test rho > r1
            mu, V, done = POR.tyler_steps(W, w, nothing, POR.ShapeShrinkage(pn, rho), 1000)
            @test done
            @test cond(V) <= 50
            @test fit == (mu, V)
            ce = TylerCovariance(; w, shr = TylerShrinkage(; form = pn, intensity = cn))
            @test isposdef(@test_logs CLIMBS cov(ce, X))
        end
    end
    @testset "The bound of the joint fit with weights, and fits on one observation (#2632)" begin
        pn, tn = PenalisedShrinkage(), TraceNormalisedShrinkage()
        rhoJ(wt, p) = 1 - (sum(wt) - maximum(wt)) / (p * maximum(wt))
        # The bound of the joint location reads the share of the largest weight. With equal
        # weights it is the bound of #2630 to the bit, also for weights that are not one.
        for (n, p) in ((2, 5), (5, 10), (10, 10)), c in (1.0, 0.3, 0.1)
            @test POR.tyler_intensity_bound(fill(c, n), p, nothing) === 1 - (n - 1) / p
        end
        # With equal weights and more than p + 1 observations, it is the bound of a fixed
        # centre, which is negative. With p + 1 observations it is zero, because no fit with no
        # shrinkage is unique (#2994).
        for (n, p) in ((11, 10), (3, 2)), c in (1.0, 0.1)
            @test iszero(POR.tyler_intensity_bound(fill(c, n), p, nothing))
            @test POR.tyler_fit_message(nothing, pweights(fill(c, n)), fill(c, n), p,
                                        nothing) ==
                  POR.tyler_fit_message(nothing, nothing, ones(n), p, nothing)
            @test isnothing(POR.tyler_fit_message(nothing, pweights(fill(c, n)), fill(c, n),
                                                  p, true))
        end
        for (n, p) in ((12, 10), (30, 10)), c in (1.0, 0.1)
            @test POR.tyler_intensity_bound(fill(c, n), p, nothing) ===
                  POR.tyler_intensity_bound(fill(c, n), p, true) <
                  0
            @test isnothing(POR.tyler_fit_message(nothing, pweights(fill(c, n)), fill(c, n),
                                                  p, nothing))
        end
        # With no observation weights, the message reads the rows alone (#2746): it refuses
        # n <= p as the weighted method does with equal weights. It passes n = p + 1 about a
        # fixed centre, and n = p + 2 with the joint location.
        for o in (nothing, true, false)
            @test isnothing(POR.tyler_fit_message(nothing, nothing, ones(12), 10, o))
            @test isnothing(POR.tyler_fit_message(nothing, nothing, ones(11), 10, o)) ==
                  !isnothing(o)
            @test POR.tyler_fit_message(nothing, nothing, ones(10), 10, o) ==
                  POR.tyler_fit_message(nothing, pweights(ones(10)), ones(10), 10, o)
        end
        # A fixed centre in the hull keeps the bound of #2630.
        wt = collect(eweights(1:5, 0.1))
        @test POR.tyler_intensity_bound(wt, 10, false) ≈ 0.6
        @test POR.tyler_intensity_bound(wt, 10, nothing) ≈ rhoJ(wt, 10) ≈ 0.69049
        # With more observations than assets, the bound of the joint fit is above the bound of
        # a fixed centre. A fixed intensity between them admits a location on the heaviest
        # observation alone, and the others do not hold that one in balance (#3051).
        X12 = randn(StableRNG(12), 12, 10) ./ 100
        w12 = eweights(1:12, 0.3)
        wt12 = POR.observation_weight_vector(X12, w12)
        @test POR.tyler_intensity_bound(wt12, 10, true) ≈ 0.6713 atol = 1e-4
        @test POR.tyler_intensity_bound(wt12, 10, nothing) ≈ rhoJ(wt12, 10)
        @test rhoJ(wt12, 10) ≈ 0.7713 atol = 1e-4
        pen(rho; kw...) = TylerCovariance(; w = w12, kw...,
                                          shr = TylerShrinkage(; form = pn,
                                                               intensity = rho))
        @test_throws SingularFitError cov(pen(0.75), X12)
        @test_throws "converged on one observation" cov(pen(0.75), X12)
        @test_throws DomainError cov(pen(0.6), X12)
        @test_throws "needs an intensity above 0.67" cov(pen(0.6), X12)
        @test isposdef(cov(pen(0.75; me = MedianExpectedReturns()), X12))
        # The rows of the issue. The joint location of the rule on `main` sat on the
        # observation of the largest weight on rows 1, 5, 6 and 7. The rule now climbs to a
        # fit whose location lies on no observation, at or above the intensity at which the
        # joint fit exists. A root solve that does not iterate the fit found that intensity
        # on a grid of 0.001.
        rows = ((5, 10, 0.1, 0.7135), (7, 10, 0.1, 0.5865), (6, 10, 0.1, 0.6428),
                (8, 10, 0.1, 0.5449), (4, 10, 0.3, 0.9440), (6, 10, 0.3, 0.8515),
                (5, 20, 0.2, 0.8915), (9, 20, 0.05, 0.6830))
        cn = ConditionNumberIntensity()
        for (n, p, lam, exact) in rows
            X = randn(StableRNG(12), n, p) ./ 100
            w = eweights(1:n, lam)
            W = target_coordinates(X, w)
            wt = POR.observation_weight_vector(X, w)
            @test exact > POR.tyler_intensity_bound(W, wt, nothing) ≈ rhoJ(wt, p)
            rho, (mu, V) = POR.joint_fit_floor(cn, pn, W, w, nothing, TYC)
            @test rho >= exact - 1e-3
            d2 = sqdist(W, mu, V)
            @test minimum(d2) > sqrt(eps()) * median(d2)
            res = @test_logs CLIMBS StatsAPI.fit(TylerCovariance(; w,
                                                                 shr = TylerShrinkage(;
                                                                                      form = pn,
                                                                                      intensity = cn)),
                                                 X)
            @test res.intensity == rho
        end
        # A fixed intensity at which the joint location converges on one observation raises.
        X5 = randn(StableRNG(12), 5, 10) ./ 100
        w5 = eweights(1:5, 0.1)
        ce5 = TylerCovariance(; w = w5, shr = TylerShrinkage(; form = pn, intensity = 0.7))
        @test_throws "converged on one observation" cov(ce5, X5)
        # The test in the metric of the fit alone decides, also with no more observations than
        # assets. On 4 x 10 the others hold the observation of the largest weight in balance in
        # the metric of the shape without it, from 0.3 to 0.8. The fit keeps the location on it,
        # and the rule of the condition number keeps its intensity. A test in the coordinates of
        # the target refused it, and the rule climbed to 0.9497.
        X4 = randn(StableRNG(12), 4, 10) ./ 100
        w4 = eweights(1:4, 0.3)
        for rho in (0.3, 0.5, 0.7, 0.8)
            res = @test_logs StatsAPI.fit(TylerCovariance(; w = w4,
                                                          shr = TylerShrinkage(; form = tn,
                                                                               intensity = rho)),
                                          X4)
            @test minimum(res.d2) < sqrt(eps()) * median(res.d2)
        end
        res = StatsAPI.fit(TylerCovariance(; w = w4,
                                           shr = TylerShrinkage(; form = tn,
                                                                intensity = cn)), X4)
        @test res.intensity ≈ 0.394531 atol = 1e-6
        W5 = target_coordinates(X5, w5)
        @test isnothing(POR.tyler_steps(W5, w5, nothing, POR.ShapeShrinkage(pn, 0.7), 1000))
        # The same intensity at a fixed centre fits.
        @test POR.tyler_steps(W5, w5, zeros(10), POR.ShapeShrinkage(pn, 0.7), 1000)[3]
        # A location on a run of equal rows is the spatial median of a point mass, which the
        # fit keeps. The others hold the mass in balance, so the test of the vertex keeps it.
        X8 = randn(StableRNG(1), 8, 10) ./ 100
        X8[1:3, :] .= 0
        for shr in (TylerShrinkage(), TylerShrinkage(; intensity = 0.5))
            res = @test_logs StatsAPI.fit(TylerCovariance(; shr), X8)
            @test sort(res.d2)[3] < sqrt(eps()) * median(res.d2)
        end
        # A location on one observation that the others hold in balance is the weighted
        # spatial median, which equal weights on two assets give at every intensity.
        X20 = randn(StableRNG(3), 20, 2) ./ 100
        for shr in (nothing, TylerShrinkage(), TylerShrinkage(; intensity = 0.9))
            res = @test_logs StatsAPI.fit(TylerCovariance(; shr), X20)
            @test minimum(res.d2) < sqrt(eps()) * median(res.d2)
        end
        # The fit keeps the shape of the fixed point at that location: the shape fitted about
        # it with the observation left out. The iterations stop with the observation a little
        # away from the location, and its term keeps the direction from which the location
        # came. At 0.6 the shape of that iterate is 2.6 % from the shape of the fixed point.
        W20 = target_coordinates(X20)
        for alg in (pn, tn)
            reg = POR.ShapeShrinkage(alg, 0.6)
            mu, V, done = POR.tyler_steps(W20, nothing, nothing, reg, 1000)
            d2 = sqdist(W20, mu, V)
            k = argmin(d2)
            @test done && d2[k] < sqrt(eps()) * median(d2)
            wk = ones(20)
            wk[k] = 0
            @test V == POR.tyler_steps(W20, StatsBase.Weights(wk), mu, reg, 1000)[2]
        end
        # The test of the vertex reads the condition of Vardi and Zhang in the metric of the
        # shape about the location, with the observations at it left out. In the coordinates of
        # the target, the second row of `W33` has an angle of 123 degrees to the others, so it
        # is the spatial median as the intensity goes to one. At 0.99 the condition holds in
        # the metric of the shape too, and the fit keeps the location on it. At 0.5 the sum of
        # the unit directions is 1.31 times its weight in that metric. The iterations still
        # converge on it, because the term of the row keeps the direction from which the
        # location came, and the shape is 31 to 41 % away from the shape without the row. The
        # fit fails there.
        W33 = target_coordinates(randn(StableRNG(2), 3, 3) ./ 100)
        d33 = [1.0, 0.0, 2.0]
        I3 = Matrix(1.0I, 3, 3)
        for alg in (pn, tn)
            @test isnothing(POR.vertex_fit(W33, W33[2, :], I3, d33, ones(3), 1.0,
                                           POR.ShapeShrinkage(alg, 0.5), 1000, true))
            @test last(POR.vertex_fit(W33, W33[2, :], I3, d33, ones(3), 1.0,
                                      POR.ShapeShrinkage(alg, 0.99), 1000, false))
            @test isnothing(POR.tyler_steps(W33, nothing, nothing,
                                            POR.ShapeShrinkage(alg, 0.5), 1000))
            mu, V, done = POR.tyler_steps(W33, nothing, nothing,
                                          POR.ShapeShrinkage(alg, 0.99), 1000)
            @test done && isapprox(mu, W33[2, :]; rtol = 1e-5)
        end
        # A light second row is not held in balance at 0.99 either, so the location is not on
        # it. The weights admit a location off the rows, and that fit exists. The iterations
        # go on from the row to it, 0.83 away from the row, and reach the fit of `tyler_steps`.
        w33 = [1.0, 0.05, 1.0]
        for alg in (pn, tn)
            reg = POR.ShapeShrinkage(alg, 0.99)
            @test isnothing(POR.run_fit(W33, W33[2, :], w33, [false, true, false], reg,
                                        1000))
            mu, V, done = POR.vertex_fit(W33, W33[2, :], I3, d33, w33, 1.0, reg, 1000, true)
            @test done && norm(mu - W33[2, :]) > 0.8
            muf, Vf, donef = POR.tyler_steps(W33, aweights(w33), nothing, reg, 1000)
            @test donef && isapprox(V, Vf; rtol = 1e-4) && norm(mu - muf) < 1e-2
            # The two equations of the fit, with each row in both.
            D = W33 .- transpose(muf)
            U = D ./ sqrt.(sqdist(W33, muf, Vf))
            S = POR.shrink_shape!(alg, 3 * U' * (w33 .* U) / sum(w33), 0.99)
            @test isapprox(S, Vf; rtol = 1e-7) && norm(U' * w33) < 1e-7
        end
        # The condition in the identity metric. From the first row of `Xo`, the other two make
        # an angle above 120 degrees, so they hold it in balance unless it is light. From the
        # first row of `Xa`, the unit directions to the others sum to a length of sqrt(3).
        Xo = [0.0 0 0; 1 0 0; -1 0.1 0]
        @test POR.vardi_zhang_holds(Xo, [0.0, 1, 1], 1.0, nothing)
        @test !POR.vardi_zhang_holds(Xo, [0.0, 1, 1], 0.05, nothing)
        Xa = [0.0 0 0 0; 1 0 0 0; 0 1 0 0; 0 0 1 0]
        @test !POR.vardi_zhang_holds(Xa, [0.0, 1, 1, 1], 1.0, nothing)
        @test POR.vardi_zhang_holds(Xa, [0.0, 1, 1, 1], 2.0, nothing)
        # A location on no observation fits nothing, and keeps the iterate and its flag.
        z3 = zeros(3)
        for done in (true, false)
            @test POR.vertex_fit(W33, z3, I3, [1.0, 2.0, 3.0], ones(3), 2.0,
                                 POR.ShapeShrinkage(pn, 0.5), 1000, done) === (z3, I3, done)
        end
        # With no shrinkage, the others on one line through the location give no shape about
        # it, so the vertex is a failed fit.
        Xl = [0.0 0 0; 1 0 0; 2 0 0; -1 0 0; 3 0 0]
        dl = vec(sum(abs2, Xl; dims = 2))
        @test isnothing(POR.tyler_steps(Xl, StatsBase.Weights([0.0, 1, 1, 1, 1]), zeros(3),
                                        nothing, 1000))
        @test isnothing(POR.vertex_fit(Xl, zeros(3), I3, dl, ones(5), median(dl), nothing,
                                       1000, true))
        # The test holds with more observations than assets too. With weights on 12 x 10, the
        # rule of the condition number climbs above the exact intensity of the joint fit,
        # 0.7889 by a root solve. Below it, the location converged on the observation of the
        # largest weight, which the others do not hold in balance in the metric of its shape.
        res = @test_logs CLIMBS StatsAPI.fit(TylerCovariance(; w = w12,
                                                             shr = TylerShrinkage(;
                                                                                  form = pn,
                                                                                  intensity = cn)),
                                             X12)
        @test res.intensity >= 0.788
        @test minimum(res.d2) > sqrt(eps()) * median(res.d2)
        # Iterations that reach an observation can stall: its distance stays near `eps` times
        # the median, and its term leaves the shape at one step and returns at the next. The
        # last iterate is read as a converged one. On 12 x 10 with `TraceNormalisedShrinkage`
        # at 0.5, the others do not hold the observation in balance, so the fixed intensity
        # raises. Before, the fit warned and returned a shape 10 % from the shape without it.
        tn5 = TylerCovariance(; w = w12, shr = TylerShrinkage(; form = tn, intensity = 0.5))
        @test_throws "converged on one observation" cov(tn5, X12)
        # On 40 x 10 with `eweights(1:40, 0.5)`, the location goes to the last observation at
        # 0.8. The bound of the shape without that observation is 0.8 and some ulps, so the
        # shape does not exist, and the fit fails. Before, the fit gave the last iterate of
        # that shape with a warning. A step above the bound, the others hold the observation
        # in balance, and the fit takes the shape fitted without it. The 3 x 10 window below
        # stalls on an observation whose shape converges.
        X40 = randn(StableRNG(12), 40, 10) ./ 100
        w40 = eweights(1:40, 0.5)
        W40 = target_coordinates(X40, w40)
        wk = POR.observation_weight_vector(W40, w40)
        wk[40] = 0
        @test POR.tyler_intensity_bound(wk, 10) > 0.8
        @test isnothing(POR.tyler_steps(W40, w40, nothing, POR.ShapeShrinkage(pn, 0.8),
                                        1000))
        reg40 = POR.ShapeShrinkage(pn, 0.82)
        mu, V, _ = POR.tyler_steps(W40, w40, nothing, reg40, 1000)
        @test isapprox(mu, W40[40, :]; rtol = 1e-4)
        @test V == POR.tyler_steps(W40, StatsBase.Weights(wk), mu, reg40, 1000)[2]
        @test isnothing(POR.converged_joint_fit(pn, W40, w40, 0.8, 1000))
        # On 5 x 3 with no weights and no shrinkage, the joint fit does not exist, and the last
        # shape tends to a singular matrix. The fit gave that iterate with a warning. It now
        # fails, because 5 observations of 3 assets fix no fit off the observations (#2994).
        W53 = target_coordinates(randn(StableRNG(2), 5, 3) ./ 100)
        @test isnothing(POR.tyler_steps(W53, nothing, nothing, POR.ShapeShrinkage(pn, 0.0),
                                        1000))
        # With no shrinkage, a joint location on no observation needs W - w_max >= p w_max, and
        # a fixed centre off them needs W > p w_max. Weights that no such location admits are
        # refused before the fit, with the cause. Here the location could lie on the last
        # observation alone, and the others do not hold it in balance, so the fit fails after
        # the iterations (#3051).
        X60 = randn(StableRNG(12), 60, 10) ./ 100
        w60 = eweights(1:60, 0.093)
        wt60 = POR.observation_weight_vector(X60, w60)
        @test sum(wt60) - maximum(wt60) < 10 * maximum(wt60) < sum(wt60)
        @test isnothing(POR.fit_rows_message(TylerCovariance(; w = w60), X60))
        @test_throws SingularFitError cov(TylerCovariance(; w = w60), X60)
        @test isposdef(@test_logs cov(TylerCovariance(; w = w60,
                                                      me = MedianExpectedReturns()), X60))
        w20 = eweights(1:60, 0.2)
        @test_throws "to be larger than p w_max" cov(TylerCovariance(; w = w20,
                                                                     me = MedianExpectedReturns()),
                                                     X60)
        @test_throws "to be larger than p w_max" cov(TylerCovariance(; w = w20), X60;
                                                     mean = zeros(1, 10))
        @test occursin("less the largest weight",
                       POR.fit_rows_message(TylerCovariance(; w = w20), X60))
        @test isnothing(POR.fit_rows_message(TylerCovariance(; w = w20,
                                                             shr = TylerShrinkage()), X60))
    end
    @testset "The trace-normalised rule of the condition number searches from zero (#2640)" begin
        # The trace-normalised shape exists at every intensity above zero, so the bisection
        # starts at zero, not at the bound of the penalised form. On these windows, one with
        # n <= p and one with n > p and heavy weights, the smallest intensity that meets
        # `max_cond` is below that bound.
        tn, pn = TraceNormalisedShrinkage(), PenalisedShrinkage()
        cn = ConditionNumberIntensity()
        for (n, p, seed, w) in ((4, 5, 2, nothing), (15, 5, 3, eweights(1:15, 0.3)))
            X = randn(StableRNG(seed), n, p) ./ 100
            W = X .- median(X; dims = 1)
            lo = tib(W, w)
            @test lo > 0
            reaches(r) = POR.condition_reached(cn, tn, W, w, zeros(p), r, 1000)
            rho = POR.tyler_intensity(cn, tn, W, w, zeros(p), TYC)
            @test 0 < rho < lo
            @test reaches(rho)
            @test !reaches(rho - 2.0^-10)
            # The penalised form keeps its search above its bound.
            @test POR.tyler_intensity(cn, pn, W, w, zeros(p), TYC) > lo
            # The fits with a fixed and a free centre take an intensity below the bound. With
            # the heavy weights, the joint fit does not converge at the intensity of the pilot
            # centre, so the default rule raises it and logs that.
            shr = TylerShrinkage(; form = tn, intensity = cn)
            climbs = isnothing(w) ? () : (CLIMBS,)
            for (ce, logs) in
                ((TylerCovariance(; w, me = MedianExpectedReturns(), shr), ()),
                 (TylerCovariance(; w, shr), climbs))
                res = @test_logs logs... StatsAPI.fit(ce, X)
                @test 0 < res.intensity < lo
                @test isposdef(res.sigma)
            end
        end
    end
    @testset "The floor of the joint fit takes the step of the condition number (ruling h of #2630)" begin
        # With no fixed centre, the method of the rule returns the intensity at the centre
        # zero, which the penalised form raises above the bound of the joint fit. The floor of
        # the joint fit then takes the joint step, and returns the fit that converges there.
        pn, tn = PenalisedShrinkage(), TraceNormalisedShrinkage()
        cn = ConditionNumberIntensity()
        # 4 x 5: the trace-normalised joint fit converges at the intensity of the centre zero.
        X = randn(StableRNG(2), 4, 5) ./ 100
        W = X .- median(X; dims = 1)
        r0 = POR.tyler_intensity(cn, tn, W, nothing, zeros(5), TYC)
        @test POR.tyler_intensity(cn, tn, W, nothing, nothing, TYC) == r0
        mu, V, done = POR.tyler_steps(W, nothing, nothing, POR.ShapeShrinkage(tn, r0), 1000)
        @test done
        @test POR.joint_fit_floor(cn, tn, W, nothing, nothing, TYC) == (r0, (mu, V))
        # The penalised form: under the default ClimbJointFit, the second bisection above the
        # bound of the joint fit, then the joint step from there.
        lo = tib(W, nothing, false)
        r1 = POR.tyler_intensity(cn, pn, W, nothing, nothing, TYC)
        @test r1 == POR.tyler_intensity(cn, pn, W, nothing, zeros(5), TYC) <= lo
        @test first(POR.joint_fit_floor(cn, pn, W, nothing, nothing, TYC)) > lo
        # The joint step starts at the intensity of the second bisection, whose shapes need not
        # converge, and not at the intensity of the centre zero.
        r2 = first(POR.bisect_unit_interval(r -> POR.bounded_fit(cn, pn, W, nothing,
                                                                 nothing, r, 1000), lo, 10))
        @test POR.joint_fit_floor(cn, pn, W, nothing, nothing, TYC) ==
              POR.joint_fit_intensity(cn, pn, W, nothing, r2, TYC) !=
              POR.joint_fit_intensity(cn, pn, W, nothing, r1, TYC)
        # On 3 x 3, a second bisection over the joint shapes that converge gives another
        # intensity, so the second bisection reads the shapes whether they converge or not. The
        # data of seed 2 gave the case before #2632, with fits on a row that the others do not
        # hold in balance in the metric of the shape, which now fail (see `vertex_fit`).
        W33 = target_coordinates(randn(StableRNG(4), 3, 3) ./ 100)
        lo33 = tib(W33, nothing, false)
        @test POR.tyler_intensity(cn, pn, W33, nothing, nothing, TYC) <= lo33
        reached(r) = POR.bounded_fit(cn, pn, W33, nothing, nothing, r, 1000)
        converged(r) = POR.bounded_joint_fit(cn, pn, W33, nothing, r, 1000)
        second(step) = first(POR.bisect_unit_interval(step, lo33, 10))
        @test POR.joint_fit_floor(cn, pn, W33, nothing, nothing, TYC) ==
              POR.joint_fit_intensity(cn, pn, W33, nothing, second(reached), TYC) !=
              POR.joint_fit_intensity(cn, pn, W33, nothing, second(converged), TYC)
        # 6 x 4 with heavy weights: the trace-normalised joint fit does not converge at the
        # intensity of the centre zero. The method of the rule keeps that intensity, and the
        # floor raises it.
        Y = randn(StableRNG(1), 6, 4) ./ 100
        wY = eweights(1:6, 0.3)
        WY = Y .- transpose([median(y, wY) for y in eachcol(Y)])
        rY = POR.tyler_intensity(cn, tn, WY, wY, zeros(4), TYC)
        @test POR.tyler_intensity(cn, tn, WY, wY, nothing, TYC) == rY
        rho, fit = POR.joint_fit_floor(cn, tn, WY, wY, nothing, TYC)
        @test rho > rY
        mu, V, done = POR.tyler_steps(WY, wY, nothing, POR.ShapeShrinkage(tn, rho), 1000)
        @test done
        @test fit == (mu, V)
        tight = ConditionNumberIntensity(; max_cond = 1 + 1e-9)
        @test_throws "finds no intensity below one" POR.joint_fit_intensity(tight, tn, WY,
                                                                            wY, rY, TYC)
        # The fit that reuses the joint fit of the floor equals the fit at that intensity. The
        # rule logs where it raises the intensity, as the checks above found.
        climbs = (CLIMBS,)
        for (Z, alg, w, logs) in
            ((X, tn, nothing, ()), (X, pn, nothing, climbs), (Y, tn, wY, climbs))
            shr = TylerShrinkage(; form = alg, intensity = cn)
            res = @test_logs logs... StatsAPI.fit(TylerCovariance(; w, shr), Z)
            shr = TylerShrinkage(; form = alg, intensity = res.intensity)
            ref = StatsAPI.fit(TylerCovariance(; w, shr), Z)
            @test res.mu == ref.mu
            @test res.sigma == ref.sigma
        end
    end
    @testset "Every rule of the intensity meets the joint fit (ruling g of #2630)" begin
        # With heavy observation weights, the joint fit does not converge at the intensity of
        # the rule. With a free centre, the fit takes the smallest larger intensity at which it
        # converges, after every rule. Without that step each fit
        # warns that the fixed point did not converge.
        pn = PenalisedShrinkage()
        for (n, p, seed, rule) in
            ((3, 3, 1, SphericityIntensity()), (4, 3, 5, OracleIntensity()),
             (10, 5, 1, AsymptoticIntensity()), (22, 10, 4, SphericityIntensity()))
            X = randn(StableRNG(seed), n, p) ./ 100
            w = eweights(1:n, 0.3)
            ce = TylerCovariance(; w, shr = TylerShrinkage(; form = pn, intensity = rule))
            res = @test_logs StatsAPI.fit(ce, X)
            @test isposdef(res.sigma)
            @test 0 < res.intensity < 1
        end
        # The trace-normalised form, the same mechanism. The first window is the default
        # `TylerShrinkage()`, with `OracleIntensity`.
        for (n, p, lam, shr) in ((3, 5, 0.1, TylerShrinkage()),
                                 (4, 5, 0.3, TylerShrinkage(; intensity = SphericityIntensity())))
            X = randn(StableRNG(1), n, p) ./ 100
            ce = TylerCovariance(; w = eweights(1:n, lam), shr)
            res = @test_logs StatsAPI.fit(ce, X)
            @test isposdef(res.sigma)
            @test 0 < res.intensity < 1
        end
        # A joint fit that converges at the intensity of the rule keeps it, and the fit
        # reuses that fixed point. A joint fit that is singular moves the intensity up.
        X = randn(StableRNG(1), 3, 3) ./ 100
        w = eweights(1:3, 0.3)
        W = X .- median(X; dims = 1)
        rule = SphericityIntensity()
        r0 = POR.tyler_intensity(rule, pn, W, w, nothing, TYC)
        mu, V, done = POR.tyler_steps(W, w, nothing, POR.ShapeShrinkage(pn, r0), 1000)
        @test done
        @test POR.joint_fit_floor(rule, pn, W, w, nothing, TYC) == (r0, (mu, V))
        r1 = 0.4
        @test isnothing(POR.tyler_steps(W, w, nothing, POR.ShapeShrinkage(pn, r1), 1000))
        rho, fit = POR.joint_fit_intensity(rule, pn, W, w, r1, TYC)
        @test r1 < rho < 1
        mu, V, done = POR.tyler_steps(W, w, nothing, POR.ShapeShrinkage(pn, rho), 1000)
        @test done
        @test fit == (mu, V)
        # A fixed centre and a fixed intensity keep the intensity, with no fit.
        @test POR.joint_fit_floor(rule, pn, W, w, zeros(3), TYC) ==
              (POR.tyler_intensity(rule, pn, W, w, zeros(3), TYC), nothing)
        @test POR.joint_fit_floor(r1, pn, W, w, nothing, TYC) == (r1, nothing)
        # No intensity below one converges: the rule keeps its intensity, and the fit warns as
        # before, with no raise.
        X = randn(StableRNG(9), 3, 10) ./ 100
        w = eweights(1:3, 0.3)
        ce = TylerCovariance(; w,
                             shr = TylerShrinkage(; form = pn,
                                                  intensity = OracleIntensity()))
        res = @test_logs (:warn, r"did not converge") match_mode=:any StatsAPI.fit(ce, X)
        @test 0 < res.intensity < 1
        # On another window the iterations at the intensity of the rule stall on observation
        # 3, which the others hold in balance. The fit keeps that vertex, with the shape fitted
        # about it without it, and does not warn.
        X = randn(StableRNG(2), 3, 10) ./ 100
        res = @test_logs StatsAPI.fit(ce, X)
        @test 0 < res.intensity < 1
        @test minimum(res.d2) < sqrt(eps()) * median(res.d2)
        # A rule can give the intensity one, at which the joint fit need not converge. The
        # search above it then has an empty interval, and makes no probe, each of which would
        # solve a fixed point that does not converge.
        calls = Ref(0)
        @test POR.bisect_unit_interval(r -> (calls[] += 1; true), 1.0, 10) == (1, nothing)
        @test iszero(calls[])
        # The bisection keeps the value of the step at the intensity that it returns, so the
        # climb of the joint fit does not solve that fit again (#2649).
        rho, val = POR.bisect_unit_interval(r -> r >= 0.3 ? 2r : nothing, 0.0, 10)
        @test 0.3 <= rho < 0.3 + 2.0^-10
        @test val == 2rho
        @test POR.bisect_unit_interval(r -> nothing, 0.0, 10) == (1, nothing)
        # The first check of the joint fit costs no byte beyond the fixed point that it
        # solves: its `nothing` or its tuple is not boxed on the path of the default fit.
        Wc = randn(StableRNG(3), 60, 4)
        tnc = TraceNormalisedShrinkage()
        joint_check(alg, W, rho) = first(POR.converged_joint_fit(alg, W, nothing, rho,
                                                                 1000))[1]
        fixed_point(alg, W, rho) = first(POR.tyler_steps(W, nothing, nothing,
                                                         POR.ShapeShrinkage(alg, rho),
                                                         1000))[1]
        @test joint_check(tnc, Wc, 0.3) == fixed_point(tnc, Wc, 0.3)
        @test (@allocated joint_check(tnc, Wc, 0.3)) ==
              (@allocated fixed_point(tnc, Wc, 0.3))
        # The weighted start scale reads the columns with a function, not a comprehension
        # that captures the reassigned `D`, so no variable of the loop is boxed (#2656).
        @test !occursin("Core.Box", string(Base.code_lowered(POR.tyler_steps)))
        ew = typeof(eweights(1:4, 0.3))
        for w in (Nothing, ew), centre in (Nothing, Vector{Float64})
            typed = Base.code_typed(POR.tyler_steps,
                                    (Matrix{Float64}, w, centre, Nothing, Int))
            @test !isempty(typed)
            @test !occursin("Core.Box", string(typed))
        end
    end
    @testset "The rule of a joint fit that fails (#2634)" begin
        pn, tn = PenalisedShrinkage(), TraceNormalisedShrinkage()
        rule(joint_fit; kw...) = ConditionNumberIntensity(; joint_fit, kw...)
        function tyler(alg, joint_fit; kw...)
            shr = TylerShrinkage(; form = alg, intensity = rule(joint_fit))
            return TylerCovariance(; shr, kw...)
        end
        @test ConditionNumberIntensity().joint_fit === ClimbJointFit()
        @test ConditionNumberIntensity(20, nothing).joint_fit === nothing
        @test ConditionNumberIntensity(20, FixPilotCentre()).max_cond == 20
        @test_throws DomainError ConditionNumberIntensity(1, BisectJointFit())
        # The intensity of the rule at the pilot centre, and the joint fit there, in the
        # coordinates of the target.
        function pilot(X, alg, w = nothing)
            return POR.tyler_intensity(ConditionNumberIntensity(), alg,
                                       target_coordinates(X, w), w, zeros(size(X, 2)), TYC)
        end
        function joint(X, alg, rho, w = nothing)
            return POR.converged_joint_fit(alg, target_coordinates(X, w), w, rho, 1000)
        end
        # Windows at whose intensity of the pilot centre the joint fit fails: n <= p, where
        # that intensity is at or below the bound of the joint fit, and n > p, where the
        # location approaches an observation. With heavy weights, the joint fit there is not
        # singular, and its iterations stall on an observation that the others do not hold in
        # balance, so the fit fails. In the last two the joint fit converges there.
        X45 = randn(StableRNG(2), 4, 5) ./ 100
        X53 = randn(StableRNG(1), 5, 3) ./ 100
        Y53 = randn(StableRNG(3051), 5, 3) ./ 100
        X610 = randn(StableRNG(12), 6, 10) ./ 100
        w610 = eweights(1:6, 0.3)
        failing = ((X45, pn, nothing), (X53, pn, nothing), (Y53, tn, nothing),
                   (X610, pn, w610))
        @test pilot(X45, pn) <= tib(target_coordinates(X45), nothing, false)
        for (X, alg, w) in failing
            @test isnothing(joint(X, alg, pilot(X, alg, w), w))
        end
        W610 = target_coordinates(X610, w610)
        r610 = pilot(X610, pn, w610)
        @test r610 > tib(W610, w610, false)
        @test isnothing(POR.tyler_steps(W610, w610, nothing, POR.ShapeShrinkage(pn, r610),
                                        1000))
        @test 0 < pilot(X45, tn) < 1
        @test !isnothing(joint(X45, tn, pilot(X45, tn)))
        @test !isnothing(joint(X53, tn, pilot(X53, tn)))
        # FixPilotCentre keeps the intensity of the pilot centre. Where the joint fit fails
        # there, the estimate is the fit at the fixed pilot centre, the coordinatewise
        # median, which `me = MedianExpectedReturns()` gives too. The fit logs that the rule
        # acted (#2890). The default raises the intensity of its joint fit, and logs that with
        # the intensity at the pilot centre and its own.
        for (X, alg, w) in failing
            res = @test_logs (:info, r"`FixPilotCentre` of `joint_fit`") StatsAPI.fit(tyler(alg,
                                                                                            FixPilotCentre();
                                                                                            w),
                                                                                      X)
            raising = tyler(alg, ClimbJointFit(); w)
            climbed = @test_logs (:info, r"`ClimbJointFit` of `joint_fit`") StatsAPI.fit(raising,
                                                                                         X)
            notice = Regex("at the intensity $(pilot(X, alg, w)) .*gives the intensity " *
                           "$(climbed.intensity)\\.")
            @test_logs (:info, notice) StatsAPI.fit(raising, X)
            fixed = StatsAPI.fit(tyler(alg, ClimbJointFit(); w,
                                       me = MedianExpectedReturns(; w)), X)
            @test res.intensity == pilot(X, alg, w) == fixed.intensity
            @test res.mu == fixed.mu
            @test res.mu == (if isnothing(w)
                                 vec(median(X; dims = 1))
                             else
                                 [median(x, w) for x in eachcol(X)]
                             end)
            @test res.sigma ≈ fixed.sigma
            @test res.intensity < climbed.intensity
        end
        # The failing windows hold both methods of `ClimbJointFit`, and `PenalisedShrinkage`
        # at or below the bound of the joint fit and above it. The cap of the level applies to
        # the notice.
        X, alg, w = first(failing)
        POR.with_log_limits(; max_info = 1) do
            @test_logs (:info, r"`ClimbJointFit`") foreach(_ -> cov(tyler(alg,
                                                                          ClimbJointFit();
                                                                          w), X), 1:3)
        end
        # Where the joint fit converges at the intensity of the pilot centre, FixPilotCentre,
        # ClimbJointFit and `nothing` give the joint fit there, and FixPilotCentre returns
        # that fit for the fit to reuse.
        climb = @test_logs StatsAPI.fit(tyler(tn, ClimbJointFit()), X45)
        # With more observations than assets, `PenalisedShrinkage` keeps the intensity of the
        # pilot centre, and logs nothing.
        X304 = randn(StableRNG(3), 30, 4) ./ 100
        stands = @test_logs StatsAPI.fit(tyler(pn, ClimbJointFit()), X304)
        @test stands.intensity == pilot(X304, pn)
        @test climb.intensity == pilot(X45, tn)
        @test climb.mu != vec(median(X45; dims = 1))
        for joint_fit in (FixPilotCentre(), nothing)
            res = @test_logs StatsAPI.fit(tyler(tn, joint_fit), X45)
            @test res.intensity == climb.intensity
            @test res.mu == climb.mu
            @test res.sigma == climb.sigma
        end
        W = target_coordinates(X45)
        r0 = pilot(X45, tn)
        # Each of the three returns that fit for the fit to reuse.
        for joint_fit in (FixPilotCentre(), ClimbJointFit(), nothing)
            @test POR.joint_fit_floor(rule(joint_fit), tn, W, nothing, nothing, TYC) ==
                  POR.joint_rule_fit(joint_fit, rule(joint_fit), tn, W, nothing, TYC) ==
                  (r0, joint(X45, tn, r0))
        end
        W53 = target_coordinates(X53)
        r53 = pilot(X53, pn)
        rho, (mw, V) = POR.joint_rule_fit(FixPilotCentre(), rule(FixPilotCentre()), pn, W53,
                                          nothing, TYC)
        @test rho == r53
        @test mw == zeros(3)
        @test cond(V) <= 50
        @test_throws "does not exist or does not converge" POR.joint_rule_fit(nothing,
                                                                              rule(nothing),
                                                                              pn, W53,
                                                                              nothing, TYC)
        # `nothing` raises where the joint fit fails at the intensity of the pilot centre.
        for (X, alg, w) in failing
            @test_throws "does not exist or does not converge" cov(tyler(alg, nothing; w),
                                                                   X)
        end
        # BisectJointFit reads the joint fit at each step: its intensity is the smallest of
        # the bisection at which the joint fit converges and meets `max_cond`, also where the
        # joint fit converges at the intensity of the pilot centre.
        for (X, alg, w) in (failing..., (X45, tn, nothing))
            Wx = target_coordinates(X, w)
            rho, fit = POR.joint_fit_floor(rule(BisectJointFit()), alg, Wx, w, nothing, TYC)
            mu, V = joint(X, alg, rho, w)
            # The search returns the joint fit at its intensity, for the fit to reuse.
            @test fit == (mu, V)
            @test cond(V) <= 50
            # TraceNormalisedShrinkage reads the sign of the bound alone.
            lo = alg === pn ? max(tib(Wx, w, false), 0) : 0
            @test isnothing(POR.bounded_joint_fit(rule(BisectJointFit()), alg, Wx, w,
                                                  rho - (1 - lo) / 2^10, 1000))
            res = @test_logs StatsAPI.fit(tyler(alg, BisectJointFit(); w), X)
            @test res.intensity == rho
        end
        @test StatsAPI.fit(tyler(tn, BisectJointFit()), X45).intensity != climb.intensity
        # A joint fit that meets `max_cond` with no shrinkage gives the intensity zero.
        Y = randn(StableRNG(4), 200, 3)
        @test StatsAPI.fit(tyler(pn, BisectJointFit()), Y).intensity == 0
        @test POR.joint_fit_floor(rule(BisectJointFit()), pn, target_coordinates(Y),
                                  nothing, nothing, TYC) == (0, joint(Y, pn, 0.0))
        # No intensity below one meets the bound: the named error.
        tight = ConditionNumberIntensity(; max_cond = 1 + 1e-9,
                                         joint_fit = BisectJointFit())
        @test_throws "finds no intensity below one" POR.joint_fit_floor(tight, pn, W53,
                                                                        nothing, nothing,
                                                                        TYC)
        # A fixed centre and MinimumCovarianceDeterminantShrinkage do not read the rule.
        Z = randn(StableRNG(5), 40, 6)
        ref = StatsAPI.fit(tyler(pn, ClimbJointFit(); me = MedianExpectedReturns()), X53)
        for joint_fit in (FixPilotCentre(), BisectJointFit(), nothing)
            fixed = StatsAPI.fit(tyler(pn, joint_fit; me = MedianExpectedReturns()), X53)
            @test fixed.intensity == ref.intensity
            @test fixed.sigma == ref.sigma
            @test POR.mcd_intensity(rule(joint_fit), Z, 1:25, 1.0, false) ==
                  POR.mcd_intensity(rule(ClimbJointFit()), Z, 1:25, 1.0, false)
        end
        # A rule of the user implements the intensity alone, and the fit solves the joint fit
        # at that intensity.
        res = StatsAPI.fit(tyler(pn, HalfJointFit()), X45)
        half = StatsAPI.fit(TylerCovariance(;
                                            shr = TylerShrinkage(; form = pn,
                                                                 intensity = 0.5)), X45)
        @test res.intensity == half.intensity == 0.5
        @test res.mu == half.mu
        @test res.sigma == half.sigma
    end
    @testset "A search of the condition number keeps the fit of its last passing step (#2651)" begin
        pn, tn = PenalisedShrinkage(), TraceNormalisedShrinkage()
        cn = ConditionNumberIntensity()
        calls(w, f) = (w.calls[] = 0; f(); w.calls[])
        # A fixed centre: the search returns the fit at its intensity when it converged. On a
        # long window the intensity zero passes; on a short one the search bisects.
        for (n, p, alg) in ((40, 10, pn), (40, 10, tn), (8, 10, pn), (4, 5, tn))
            X = randn(StableRNG(1), n, p) ./ 100
            w = CountingWeights(ones(n))
            W = target_coordinates(X, w)
            z = zeros(p)
            rho, fit = POR.joint_fit_floor(cn, alg, W, w, z, TYC)
            @test rho == POR.tyler_intensity(cn, alg, W, w, z, TYC)
            mu, V, done = POR.tyler_steps(W, w, z, POR.ShapeShrinkage(alg, rho), 1000)
            @test done
            @test fit == (mu, V)
            # The fit at a given intensity solves the fixed point, and reads the bound from
            # the weights that it holds. The fit with the rule takes the fit of the search
            # instead, so it solves no fit beyond the steps of the search, and gives the same
            # estimate.
            me = MedianExpectedReturns(; w)
            res = StatsAPI.fit(TylerCovariance(; w, me,
                                               shr = TylerShrinkage(; form = alg,
                                                                    intensity = cn)), X)
            num = TylerCovariance(; w, me,
                                  shr = TylerShrinkage(; form = alg,
                                                       intensity = res.intensity))
            @test res.intensity == rho
            @test res.sigma == StatsAPI.fit(num, X).sigma
            c_rule = calls(w,
                           () -> StatsAPI.fit(TylerCovariance(; w, me,
                                                              shr = TylerShrinkage(;
                                                                                   form = alg,
                                                                                   intensity = cn)),
                                              X))
            @test c_rule ==
                  calls(w, () -> StatsAPI.fit(num, X)) - 1 +
                  calls(w, () -> POR.joint_fit_floor(cn, alg, W, w, z, TYC))
        end
        # A kept fit that does not converge: the floor returns no fit, and the fit solves it
        # again with the fixed point, which warns.
        X = randn(StableRNG(4), 3, 3) ./ 100
        W = target_coordinates(X)
        rho, fit = POR.joint_fit_floor(cn, pn, W, nothing, zeros(3), TYC)
        @test isnothing(fit)
        @test !last(POR.tyler_steps(W, nothing, zeros(3), POR.ShapeShrinkage(pn, rho),
                                    1000))
        ce = TylerCovariance(; me = MedianExpectedReturns(),
                             shr = TylerShrinkage(; form = pn, intensity = cn))
        res = @test_logs (:warn, r"did not converge") match_mode=:any StatsAPI.fit(ce, X)
        @test res.intensity == rho
        # ClimbJointFit with PenalisedShrinkage on 4 x 5: the intensity of the pilot centre is
        # at or below the bound of the joint fit, and the joint fit converges at the intensity
        # of the second search. The climb takes the fit of that search, so the method solves
        # no fit beyond the two searches.
        X = randn(StableRNG(2), 4, 5) ./ 100
        w = CountingWeights(ones(4))
        W = target_coordinates(X, w)
        lo = tib(W, w, false)
        @test POR.tyler_intensity(cn, pn, W, w, nothing, TYC) <= lo
        step(r) = POR.bounded_fit(cn, pn, W, w, nothing, r, 1000)
        r2, kept = POR.bisect_unit_interval(step, lo, 10)
        @test last(kept)
        @test POR.joint_rule_fit(ClimbJointFit(), cn, pn, W, w, TYC) == (r2, kept[1:2])
        @test calls(w, () -> POR.joint_rule_fit(ClimbJointFit(), cn, pn, W, w, TYC)) ==
              calls(w, () -> POR.tyler_intensity(cn, pn, W, w, nothing, TYC)) +
              1 +
              calls(w, () -> POR.bisect_unit_interval(step, lo, 10))
        # The climb takes a fit that its caller passes, and solves it otherwise.
        @test POR.joint_fit_intensity(cn, pn, W, w, r2, TYC, kept[1:2]) ==
              POR.joint_fit_intensity(cn, pn, W, w, r2, TYC) ==
              (r2, kept[1:2])
        @test calls(w, () -> POR.joint_fit_intensity(cn, pn, W, w, r2, TYC, kept[1:2])) == 0
        # FixPilotCentre where the joint fit fails at the intensity of the pilot centre: the
        # method takes the fit that the search at the pilot centre kept.
        fp = ConditionNumberIntensity(; joint_fit = FixPilotCentre())
        for (X, alg) in
            ((randn(StableRNG(2), 4, 5) ./ 100, pn), (randn(StableRNG(1), 5, 3) ./ 100, pn),
             (randn(StableRNG(3051), 5, 3) ./ 100, tn))
            n, p = size(X)
            w = CountingWeights(ones(n))
            W = target_coordinates(X, w)
            rho, pilot = POR.joint_fit_floor(fp, alg, W, w, zeros(p), TYC)
            @test !isnothing(pilot)
            @test isnothing(POR.converged_joint_fit(alg, W, w, rho, 1000))
            @test POR.joint_rule_fit(FixPilotCentre(), fp, alg, W, w, TYC) == (rho, pilot)
            @test calls(w,
                        () -> POR.joint_rule_fit(FixPilotCentre(), fp, alg, W, w, TYC)) ==
                  calls(w, () -> POR.joint_fit_floor(fp, alg, W, w, zeros(p), TYC)) + 1
        end
        @test POR.converged_fit(nothing) === nothing
        # ClimbJointFit with PenalisedShrinkage where no step of the second search passes. The
        # rows of the identity are orthonormal, so the shape at the pilot centre is the identity
        # at each intensity, and the search there stops at or below the bound of the joint fit.
        # The joint shape at the last step of the second search, below one, does not meet a
        # `max_cond` this close to one. That search keeps no fit, and the climb solves the joint
        # fit at the intensity one, whose shape is the identity.
        tight = ConditionNumberIntensity(; max_cond = 1 + 1e-6)
        I5 = Matrix(1.0I, 5, 5)
        lo5 = tib(I5, nothing, false)
        @test POR.tyler_intensity(tight, pn, I5, nothing, nothing, TYC) <= lo5
        @test POR.bisect_unit_interval(r -> POR.bounded_fit(tight, pn, I5, nothing, nothing,
                                                            r, 1000), lo5, 10) ==
              (1, nothing)
        rho, (mu, V) = POR.joint_rule_fit(ClimbJointFit(), tight, pn, I5, nothing, TYC)
        @test rho == 1
        @test mu ≈ fill(0.2, 5)
        @test V == I
        res = StatsAPI.fit(TylerCovariance(;
                                           shr = TylerShrinkage(; form = pn,
                                                                intensity = tight)),
                           I5 ./ 100)
        @test res.intensity == 1
        @test res.mu ≈ fill(0.002, 5)
        # A pilot intensity at the bound of the joint fit. The joint shape does not exist at the
        # bound, so the climb takes the second search. On 4 x 8 the bound is 0.625, the second
        # step of the search at the pilot centre, which starts at the bound 0.5 of the pilot.
        # With `max_cond` at the condition number of the pilot shape there, that search stops
        # at the bound. Two observations no longer give the case: their median is their
        # midpoint, so the bound of the pilot is the bound of the joint fit (#2633).
        w48 = CountingWeights(ones(4))
        W48 = target_coordinates(randn(StableRNG(2), 4, 8) ./ 100, w48)
        lo48 = tib(W48, w48, false)
        V48 = POR.tyler_steps(W48, w48, zeros(8), POR.ShapeShrinkage(pn, lo48), 1000)[2]
        ev = eigvals(Symmetric(V48))
        at = ConditionNumberIntensity(; max_cond = last(ev) / first(ev))
        @test POR.tyler_intensity(at, pn, W48, w48, nothing, TYC) == lo48 == 0.625
        step48(r) = POR.bounded_fit(at, pn, W48, w48, nothing, r, 1000)
        r48 = first(POR.bisect_unit_interval(step48, lo48, 10))
        rho, fit = POR.joint_rule_fit(ClimbJointFit(), at, pn, W48, w48, TYC)
        @test (rho, fit) == POR.joint_fit_intensity(at, pn, W48, w48, r48, TYC)
        @test rho > lo48
        # Here the climb from the bound gives the same intensity and fit, so the count of the
        # fits shows that the method takes the second search and not that climb.
        pilot48 = calls(w48, () -> POR.tyler_intensity(at, pn, W48, w48, nothing, TYC))
        second48 = calls(w48, () -> POR.bisect_unit_interval(step48, lo48, 10))
        climb48 = calls(w48, () -> POR.joint_fit_intensity(at, pn, W48, w48, lo48, TYC))
        @test calls(w48,
                    () -> POR.joint_rule_fit(ClimbJointFit(), at, pn, W48, w48, TYC)) ==
              pilot48 + 1 + second48 !=
              pilot48 + 1 + climb48
        W24 = target_coordinates(randn(StableRNG(1), 2, 4) ./ 100)
        @test POR.tyler_intensity_bound(W24, ones(2)) == tib(W24, nothing, false) == 0.75
        @test POR.tyler_intensity(at, pn, W24, nothing, nothing, TYC) > 0.75
    end
    @testset "The bound of a fixed centre reads the span of the data (#2633)" begin
        # Two observations centred at their median are opposite vectors on one line. The
        # shape then needs an intensity above 1 - 1/p, not the 1 - n/p of general position.
        X = randn(StableRNG(1), 2, 3) ./ 100
        med = MedianExpectedReturns()
        pen(r; kw...) = TylerCovariance(;
                                        shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                             intensity = r), kw...)
        W = target_coordinates(X)
        @test tib(W, nothing) ≈ 1 / 3
        @test POR.tyler_intensity_bound(W, ones(2)) ≈ 2 / 3
        # The map to the coordinates of the target leaves the two directions opposite only to
        # a rounding error, which the default tolerance of a rank reads as two dimensions.
        @test all(1:50) do seed
            return POR.tyler_intensity_bound(target_coordinates(randn(StableRNG(seed), 2,
                                                                      10)), ones(2)) ≈ 0.9
        end
        # An intensity between the two bounds fails on the values of the data, so the fit
        # raises the error that a prior catches. The fixed centre is not a remedy, and the
        # error does not name it.
        err = try
            cov(pen(0.5; me = med), X)
            nothing
        catch e
            e
        end
        @test err isa SingularFitError
        @test occursin("needs an intensity above 0.66666", err.msg)
        @test !occursin("`me`", err.msg)
        @test isposdef(cov(pen(0.7; me = med), X))
        # Below the bound of the weights, the cause names a fixed centre only when the
        # centre of the fit is free.
        @test_throws DomainError cov(pen(0.2; me = med), X)
        msg = POR.tyler_fit_message(pen(0.2).shr, nothing, ones(2), 3, true)
        @test !occursin("`me", msg)
        @test occursin("`me = MedianExpectedReturns()`",
                       POR.tyler_fit_message(pen(0.2).shr, nothing, ones(2), 3, nothing))
        # The median of two observations is their midpoint, in the hull, so it does not lower
        # the bound of a free centre: the cause names it only on more than two observations.
        free_msg = try
            cov(pen(0.5), X)
            ""
        catch e
            e isa DomainError ? e.msg : ""
        end
        @test occursin("With more than two observations in general position, `me = MedianExpectedReturns()`",
                       free_msg)
        @test occursin("The median of two observations is their midpoint", free_msg)
        # Each rule of the intensity searches above the bound of the span, so no fit at an
        # intensity where the shape does not exist warns.
        for rule in (ConditionNumberIntensity(), SphericityIntensity(), OracleIntensity(),
                     AsymptoticIntensity())
            res = @test_nowarn StatsAPI.fit(pen(rule; me = med), X)
            @test res.intensity > 2 / 3
        end
        # A prior over the window gives the `NaN` estimate with the cause.
        rd = ReturnsResult(; nx = ["a", "b", "c"], X = X)
        pe = EmpiricalPrior(; ce = pen(0.5; me = med))
        cause = r"needs an intensity above 0\.66666"
        pr = @test_logs (:warn, cause) match_mode = :any prior(pe, rd)
        @test POR.prices_no_asset(pr)
        # In general position the span has the dimension n about a centre off the hull and
        # n - 1 about the joint location, and the bound of the weights stands. A median of
        # an odd number of observations can be one of them, which has no direction.
        for (n, p) in ((3, 4), (4, 5), (5, 8), (10, 12)), seed in 1:20
            Z = randn(StableRNG(seed), n, p)
            Wz = Z .- median(Z; dims = 1)
            at_centre = any(i -> iszero(Wz[i, :]), 1:n)
            for fixed in (true, nothing)
                @test at_centre ||
                      POR.tyler_intensity_bound(Wz, ones(n), fixed) ≈
                      POR.tyler_intensity_bound(ones(n), p, fixed)
            end
        end
        # An observation at the centre has no direction, so the span loses one dimension.
        Z = randn(StableRNG(5), 3, 3)
        Wz = Z .- median(Z; dims = 1)
        @test count(i -> iszero(Wz[i, :]), 1:3) == 1
        @test tib(Wz, nothing) ≈ 0
        @test POR.tyler_intensity_bound(Wz, ones(3)) ≈ 1 / 3
        # The span reads the observations of positive weight alone.
        u = randn(StableRNG(2), 3)
        Wu = vcat(u', -2 .* u', randn(StableRNG(3), 4, 3))
        wu = [1.0, 1.0, 0, 0, 0, 0]
        @test tib(Wu, aweights(wu)) ≈ 1 / 3
        @test POR.tyler_intensity_bound(Wu, wu) ≈ 2 / 3
        @test POR.tyler_intensity_bound(Wu, ones(6)) ≈ tib(Wu, nothing)
        # A line through the centre that holds two observations or more (#2722). Two of four
        # observations that are the middle pair of each column lie opposite about the median.
        # The span then has three dimensions, but the line holds half the weight, so the
        # shape needs an intensity above 1 - 4/(2p), not 1 - 3/p.
        rng = StableRNG(7)
        a, b = 0.001 .* randn(rng, 6), 0.001 .* randn(rng, 6)
        X4 = vcat(a', b', (0.03 .+ 0.01 .* rand(rng, 6))', (-0.03 .- 0.01 .* rand(rng, 6))')
        W4 = target_coordinates(X4)
        @test POR.tyler_intensity_bound(W4, ones(4)) ≈ 2 / 3
        @test rank(W4; rtol = sqrt(eps())) == 3
        # The joint location moves, so the line through the pilot centre does not bind it.
        @test POR.tyler_intensity_bound(W4, ones(4), nothing) ≈ tib(W4, nothing, false)
        @test_throws "needs an intensity above 0.66666" cov(pen(0.6; me = med), X4)
        @test isposdef(cov(pen(0.7; me = med), X4))
        for rule in (ConditionNumberIntensity(), SphericityIntensity(), OracleIntensity(),
                     AsymptoticIntensity())
            res = @test_nowarn StatsAPI.fit(pen(rule; me = med), X4)
            @test res.intensity > 2 / 3
        end
        # Equal rows have one direction, and the line weighs the weights of its rows.
        u = randn(StableRNG(8), 6)
        We = vcat(u', u', 2 .* u', randn(StableRNG(9), 2, 6))
        @test POR.tyler_intensity_bound(We, ones(5)) ≈ 1 - 5 / 18
        @test POR.tyler_intensity_bound(We, [1.0, 2, 1, 1, 1]) ≈ 1 - 6 / 24
        # An observation at the centre leaves the sums of the fit, so it adds no weight.
        @test POR.tyler_intensity_bound(vcat(zeros(1, 6), We), ones(6)) ≈ 1 - 5 / 18
        # With more observations than assets the bound reads no span. Rows on a plane then
        # make the fixed point singular, whose error names no fixed centre.
        Wp = randn(StableRNG(4), 5, 2) * randn(StableRNG(5), 2, 3)
        @test POR.tyler_intensity_bound(Wp, ones(5)) == tib(Wp, nothing)
        @test_throws "centred at the fixed centre" cov(pen(0.01), Wp; mean = 0)
        Y = randn(StableRNG(3051), 5, 3) ./ 100
        zero_tn = TylerCovariance(; shr = TylerShrinkage(; intensity = 0.0))
        @test_throws "Fix the centre with `me`" cov(zero_tn, Y)
    end
    @testset "The rules read the lines through the centre with more observations than assets (#2744)" begin
        # The largest weight of a line is the largest star of directions equal or opposite to
        # one direction, to a squared gap of `4 eps`.
        function star_weight(Z, v)
            gap(i, j) = min(sum(abs2, Z[:, i] - Z[:, j]), sum(abs2, Z[:, i] + Z[:, j]))
            return maximum(i -> sum(j -> gap(i, j) <= 4 * eps() ? v[j] : 0.0, axes(Z, 2)),
                           axes(Z, 2))
        end
        units(W) = permutedims(signs(W))
        u = randn(StableRNG(11), 4)
        # Multiples of one direction of both signs, and a pair opposite to a rounding error.
        a = target_coordinates(randn(StableRNG(1), 2, 4))
        Wl = vcat(u', -0.5 .* u', 3 .* u', a, randn(StableRNG(12), 20, 4))
        vl = vcat(1.0, 2.0, 0.5, ones(22))
        @test POR.line_weight(signs(Wl), vl) == star_weight(units(Wl), vl) == 3.5
        @test POR.line_weight(signs(a), ones(2)) == 2
        for seed in 1:20
            Wr = randn(StableRNG(seed), 30, 5)
            Wr[1:4, :] .= Wr[30:30, :] .* [1.0, -2.0, 0.25, 7.0]
            vr = rand(StableRNG(seed), 30)
            @test POR.line_weight(signs(Wr), vr) ≈ star_weight(units(Wr), vr)
            @test POR.line_weight(signs(Wr), vr) ≈ sum(vr[[1, 2, 3, 4, 30]])
            # With the lengths of the rows, the function divides where it reads, and reads the
            # same directions bit for bit.
            @test POR.line_weight(Wr, vr, vec(sqrt.(sum(abs2, Wr; dims = 2)))) ===
                  POR.line_weight(signs(Wr), vr)
        end
        # The bound of the lines with `n > p`. An observation at the centre leaves the sums of
        # the fit, so it adds no weight.
        @test POR.line_intensity_bound(Wl, vl) ≈ 1 - sum(vl) / (4 * 3.5)
        @test POR.line_intensity_bound(vcat(zeros(3, 4), Wl), vcat(ones(3), vl)) ≈
              1 - sum(vl) / (4 * 3.5)
        # In general position, and with no observation away from the centre, it is the bound
        # of `tyler_intensity_bound`, which reads no line with `n > p` (#2722).
        Wg = randn(StableRNG(13), 30, 4)
        @test POR.line_intensity_bound(Wg, ones(30)) ==
              POR.tyler_intensity_bound(Wg, ones(30)) ==
              tib(Wg, nothing)
        @test POR.tyler_intensity_bound(Wl, vl) == tib(Wl, aweights(vl))
        @test POR.line_intensity_bound(zeros(12, 3), ones(12)) ==
              POR.tyler_intensity_bound(zeros(12, 3), ones(12))
        # The read of the lines copies no row: on 1000 x 30 it allocates a few vectors of the
        # rows, and less than the data. A copy of the directions took 297 kB.
        Wb, wb = randn(StableRNG(14), 1000, 30), ones(1000)
        POR.line_intensity_bound(Wb, wb)
        @test (@allocated POR.line_intensity_bound(Wb, wb)) < sizeof(Wb) / 2
        # The window of the issue: 250 x 10, with rows 1 to 30 equal to row 250. The 31 equal
        # rows hold a share of 0.124 > 1/p on one line through the median, so the Tyler shape
        # at the median does not exist. The pilot of `OracleIntensity` with
        # `PenalisedShrinkage` was that shape, which gave the intensity 0.9999995.
        X = shrinkage_test_sample(StableRNG(1), 250, 10, 0)[1] ./ 100
        pen(r; kw...) = TylerCovariance(;
                                        shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                             intensity = r), kw...)
        med = MedianExpectedReturns()
        oracle0 = StatsAPI.fit(pen(OracleIntensity()), X).intensity
        @test oracle0 ≈ 0.22735 atol = 1e-5
        @test POR.line_intensity_bound(target_coordinates(X), ones(250)) ==
              POR.tyler_intensity_bound(target_coordinates(X), ones(250))
        with_run(k) = (Y = copy(X); Y[1:k, :] .= transpose(X[250, :]); Y)
        X30 = with_run(30)
        W30 = target_coordinates(X30)
        @test POR.line_intensity_bound(W30, ones(250)) ≈ 1 - 250 / (10 * 31)
        @test POR.tyler_intensity_bound(W30, ones(250)) < 0
        for me in (nothing, med)
            res = @test_nowarn StatsAPI.fit(pen(OracleIntensity(); me), X30)
            @test 1 - 250 / 310 < res.intensity < 0.5
        end
        # A share of 21/250 < 1/p keeps the Tyler shape as the pilot, and 25/250 = 1/p does
        # not, at which the pilot did not converge and the intensity was 0.935.
        @test StatsAPI.fit(pen(OracleIntensity()), with_run(20)).intensity ≈ 0.18809 atol = 1e-5
        X24 = with_run(24)
        @test POR.line_intensity_bound(target_coordinates(X24), ones(250)) ≈ 0 atol = 1e-12
        res = @test_nowarn StatsAPI.fit(pen(OracleIntensity()), X24)
        @test res.intensity < 0.5
        # The search of `SphericityIntensity` and `AsymptoticIntensity` starts at the bound of
        # the lines. From zero it solved a shape below it, which became singular.
        X40 = with_run(40)
        lo40 = POR.line_intensity_bound(target_coordinates(X40), ones(250))
        @test lo40 ≈ 1 - 250 / (10 * 41)
        for rule in (SphericityIntensity(), AsymptoticIntensity()), me in (nothing, med)
            res = @test_nowarn StatsAPI.fit(pen(rule; me), X40)
            @test res.intensity > lo40
        end
        # About a fixed centre, an intensity of `OracleIntensity` at or below the bound of the
        # lines has no shape. The rule raises the error that a prior catches. The joint
        # location climbs to a fit that converges.
        X60 = with_run(60)
        lo60 = POR.line_intensity_bound(target_coordinates(X60), ones(250))
        fixed60 = pen(OracleIntensity(); me = med)
        cause = r"`OracleIntensity` gives the intensity 0\.\d+ on this sample, at or below the bound"
        @test_throws cause StatsAPI.fit(fixed60, X60)
        res = @test_nowarn StatsAPI.fit(pen(OracleIntensity()), X60)
        @test res.intensity > lo60
        rd = ReturnsResult(; nx = string.(1:10), X = X60)
        pr = @test_logs (:warn, cause) match_mode = :any prior(EmpiricalPrior(;
                                                                              ce = fixed60),
                                                               rd)
        @test POR.prices_no_asset(pr)
        # Near the bound of the line, the fixed point converges slowly. The search of
        # `SphericityIntensity` and `AsymptoticIntensity` fails a step whose fit does not
        # converge, so it warns of no iterate that did not converge (#2749).
        for rule in (SphericityIntensity(), AsymptoticIntensity()), me in (nothing, med)
            res = @test_nowarn StatsAPI.fit(pen(rule; me), X60)
            @test res.intensity > lo60
        end
    end
    @testset "A rule of OracleIntensity at or below the bound of a fixed centre (#2750)" begin
        X = shrinkage_test_sample(StableRNG(1), 250, 10, 0)[1] ./ 100
        X60 = copy(X)
        X60[1:60, :] .= transpose(X[250, :])
        W60 = target_coordinates(X60)
        lo60 = POR.line_intensity_bound(W60, ones(250))
        med = MedianExpectedReturns()
        pen(r; kw...) = TylerCovariance(;
                                        shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                             intensity = r), kw...)
        pilot = TakePilotIntensity()
        @test OracleIntensity() === OracleIntensity(nothing)
        @test isnothing(OracleIntensity().fixed_fit)
        @test OracleIntensity(; fixed_fit = pilot).fixed_fit === pilot
        # The 61 equal rows give the bound 1 - 250/610 and the intensity 0.4994 of the rule,
        # below it. The default raises the error that names the bound.
        rho60, plo = POR.penalised_oracle(W60, nothing, TYC.max_iters)
        @test plo == lo60
        @test lo60 ≈ 1 - 250 / 610
        @test rho60 ≈ 0.49944 atol = 1e-5
        cause = r"`OracleIntensity` gives the intensity 0\.\d+ on this sample, at or below the bound"
        @test_throws cause StatsAPI.fit(pen(OracleIntensity(); me = med), X60)
        # The pilot takes the middle of the interval above the bound, 0.795. The fit then
        # solves the shape there with no warning. It logs the intensity of the oracle, the
        # bound, the rule and its intensity (#2890).
        note = r"intensity 0\.4994\d*, at or below the bound 0\.5901\d*.*`TakePilotIntensity` of `fixed_fit` gives the intensity 0\.7950"
        res = @test_logs (:info, note) StatsAPI.fit(pen(OracleIntensity(;
                                                                        fixed_fit = pilot);
                                                        me = med), X60)
        @test res.intensity ≈ (1 + lo60) / 2 rtol = 1e-12
        @test res.intensity ≈ 0.79508 atol = 1e-5
        @test res.sigma ≈ StatsAPI.fit(pen(res.intensity; me = med), X60).sigma rtol = 1e-12
        @test POR.tyler_intensity(OracleIntensity(; fixed_fit = pilot),
                                  PenalisedShrinkage(), W60, nothing, zeros(10), TYC) ==
              (1 + lo60) / 2
        # Above the bound, a rule gives the fit of the default, bit for bit.
        r0 = StatsAPI.fit(pen(OracleIntensity(); me = med), X)
        r1 = @test_logs StatsAPI.fit(pen(OracleIntensity(; fixed_fit = pilot); me = med), X)
        @test r1.intensity === r0.intensity
        @test r1.sigma == r0.sigma
        # The joint location and `TraceNormalisedShrinkage` do not read the rule.
        rj = StatsAPI.fit(pen(OracleIntensity()), X60)
        rjc = @test_logs StatsAPI.fit(pen(OracleIntensity(; fixed_fit = pilot)), X60)
        @test rjc.intensity === rj.intensity
        @test rj.intensity ≈ 0.73212 atol = 1e-5
        @test rjc.sigma == rj.sigma
        trn(r) = TylerCovariance(; me = med, shr = TylerShrinkage(; intensity = r))
        @test StatsAPI.fit(trn(OracleIntensity(; fixed_fit = pilot)), X60).sigma ==
              StatsAPI.fit(trn(OracleIntensity()), X60).sigma
        # A prior with a rule prices each asset, and logs the note alone. The cap of the
        # level applies to it.
        rd = ReturnsResult(; nx = string.(1:10), X = X60)
        ce = pen(OracleIntensity(; fixed_fit = pilot); me = med)
        pr = @test_logs (:info, note) prior(EmpiricalPrior(; ce), rd)
        @test !POR.prices_no_asset(pr)
        POR.with_log_limits(; max_info = 1) do
            @test_logs (:info, note) foreach(_ -> StatsAPI.fit(ce, X60), 1:3)
        end
    end
    @testset "A rule of the user reads the centre of the fit (#2619)" begin
        X = randn(StableRNG(3), 30, 4)
        rule = CentreReadingIntensity(Union{Nothing, Vector{Float64}}[], POR.TylerCounts[])
        for me in (nothing, MedianExpectedReturns())
            ce = TylerCovariance(; me, max_iters = 700,
                                 shr = TylerShrinkage(; intensity = rule, n_steps = 7))
            @test StatsAPI.fit(ce, X).intensity == 0.6
        end
        # The joint location, then the fixed centre, the zero vector in the coordinates of
        # the target.
        @test isnothing(rule.seen[1])
        @test rule.seen[2] == zeros(4)
        # The counts of the two estimators (#2752).
        @test rule.counts == fill(POR.TylerCounts(700, 7), 2)
        # The fit calls the method with six arguments alone.
        five = TylerCovariance(;
                               shr = TylerShrinkage(; intensity = FiveArgumentIntensity()))
        @test_throws MethodError cov(five, X)
    end
    @testset "The user sets the counts of a fit (#2752)" begin
        pn, tn = PenalisedShrinkage(), TraceNormalisedShrinkage()
        med = MedianExpectedReturns()
        X = shrinkage_test_sample(StableRNG(1), 60, 8, 0)[1] ./ 100
        ew = eweights(1:60, 0.05)
        same(a, b) = (a.mu, a.sigma, a.intensity) == (b.mu, b.sigma, b.intensity)
        @testset "The fields" begin
            @test TylerCovariance().max_iters === 1000
            @test TylerShrinkage().n_steps === 10
            @test TylerCovariance(nothing, nothing, nothing, nothing, 20, nothing, 0.9,
                                  nothing).max_iters == 20
            @test TylerShrinkage(tn, DiagonalTarget(), OracleIntensity(), 4).n_steps == 4
            for k in (0, -1)
                @test_throws DomainError TylerCovariance(; max_iters = k)
                @test_throws DomainError TylerShrinkage(; n_steps = k)
                # Each entry of a schedule meets the rule of the field.
                @test_throws DomainError TylerCovariance(;
                                                         max_iters = TimeDependent([9, k]))
                @test_throws DomainError TylerShrinkage(; n_steps = TimeDependent([9, k]))
            end
            @test_throws TypeError TylerCovariance(; max_iters = 10.0)
            @test_throws TypeError TylerShrinkage(; n_steps = 2.5)
        end
        @testset "A count that is too small stops the fit, with a warning" begin
            for me in (nothing, med), w in (nothing, ew),
                shr in (nothing, TylerShrinkage(; intensity = 0.2),
                        TylerShrinkage(; form = pn, intensity = 0.2))

                ce(k) = TylerCovariance(; me, w, shr, max_iters = k)
                plain = @test_nowarn StatsAPI.fit(TylerCovariance(; me, w, shr), X)
                # The count of the iterations that the fit needs: one less stops it.
                k = findfirst(1:200) do j
                    return with_logger(() -> same(StatsAPI.fit(ce(j), X), plain),
                                       NullLogger())
                end
                @test 3 < k < 200
                @test same((@test_nowarn StatsAPI.fit(ce(k), X)), plain)
                cause = Regex("did not converge in $(k - 1) iterations, the field `max_iters`")
                @test_logs (:warn, cause) StatsAPI.fit(ce(k - 1), X)
            end
        end
        @testset "The steps of a search set the width of its interval" begin
            cn(jf) = ConditionNumberIntensity(; max_cond = 2, joint_fit = jf)
            searches = [(pn, SphericityIntensity()), (pn, AsymptoticIntensity()),
                        (tn, AsymptoticIntensity()), (tn, cn(ClimbJointFit())),
                        (pn, cn(ClimbJointFit())), (tn, cn(FixPilotCentre())),
                        (tn, cn(BisectJointFit())), (pn, cn(BisectJointFit())),
                        (pn, cn(nothing))]
            for (alg, rule) in searches, me in (nothing, med), w in (nothing, ew)
                function rho(n)
                    shr = TylerShrinkage(; form = alg, intensity = rule, n_steps = n)
                    return StatsAPI.fit(TylerCovariance(; me, w, shr), X).intensity
                end
                ns = (3, 5, 10, 14)
                r = rho.(ns)
                @test issorted(r; rev = true)
                @test r[1] > r[3]
                @test all(x -> x[1] - r[4] <= 2.0^-x[2], zip(r, ns))
                ten = StatsAPI.fit(TylerCovariance(; me, w,
                                                   shr = TylerShrinkage(; form = alg,
                                                                        intensity = rule)),
                                   X)
                @test r[3] == ten.intensity
            end
            # The one step reads the middle of the interval, where no joint fit passes.
            one_step = TylerShrinkage(; intensity = cn(BisectJointFit()), n_steps = 1)
            @test_throws "a small `n_steps`" cov(TylerCovariance(; shr = one_step), X)
            # A number, and a rule with a formula whose joint fit converges, do no search.
            for (alg, rule) in
                ((tn, 0.3), (pn, 0.3), (tn, OracleIntensity()), (pn, OracleIntensity()),
                 (tn, SphericityIntensity())), me in (nothing, med)

                est(n) = TylerCovariance(; me,
                                         shr = TylerShrinkage(; form = alg,
                                                              intensity = rule,
                                                              n_steps = n))
                @test same(StatsAPI.fit(est(1), X), StatsAPI.fit(est(14), X))
            end
            # The climb of a rule whose joint fit is singular at its intensity.
            Xs = randn(StableRNG(1), 3, 3) ./ 100
            ws = eweights(1:3, 0.3)
            Ws = Xs .- median(Xs; dims = 1)
            climb(n) = first(POR.joint_fit_intensity(SphericityIntensity(), pn, Ws, ws, 0.4,
                                                     POR.TylerCounts(1000, n)))
            @test climb(4) > climb(10) >= climb(14) > 0.4
            @test climb(4) - climb(14) <= 0.6 / 2^4
            # The one step, at 0.7, fails, so the rule keeps its own intensity.
            @test climb(1) == 0.4
        end
        @testset "The iterations bound each fit of a search" begin
            # A step whose fit stops before it converges fails, so the search climbs.
            for alg in (pn, tn), w in (nothing, ew)
                short = POR.joint_fit_intensity(SphericityIntensity(), alg,
                                                target_coordinates(X, w), w, 0.1,
                                                POR.TylerCounts(14, 10))
                @test 0.1 < first(short) < 1
                @test first(POR.joint_fit_intensity(SphericityIntensity(), alg,
                                                    target_coordinates(X, w), w, 0.1, TYC)) ==
                      0.1
            end
            for rule in (SphericityIntensity(), AsymptoticIntensity())
                W = target_coordinates(X)
                few = POR.tyler_intensity(rule, pn, W, nothing, zeros(8),
                                          POR.TylerCounts(4, 10))
                @test POR.tyler_intensity(rule, pn, W, nothing, zeros(8), TYC) < few < 1
            end
            # With one iteration, no fit of the search converges.
            one_iter(jf; kw...) = TylerCovariance(; max_iters = 1,
                                                  shr = TylerShrinkage(;
                                                                       intensity = ConditionNumberIntensity(;
                                                                                                            max_cond = 2,
                                                                                                            joint_fit = jf)),
                                                  kw...)
            for jf in (ClimbJointFit(), BisectJointFit())
                @test_throws "A small `max_iters`" cov(one_iter(jf), X)
            end
            @test_throws "does not converge at the intensity" cov(one_iter(nothing), X)
            @test_logs (:warn, r"did not converge in 1 iterations") (:info,
                                                                     r"`FixPilotCentre`") cov(one_iter(FixPilotCentre()),
                                                                                              X)
            @test_logs (:warn, r"did not converge in 1 iterations") cov(one_iter(ClimbJointFit();
                                                                                 me = med),
                                                                        X)
            # The pilot shape of `OracleIntensity` reads the count too.
            W = target_coordinates(X)
            @test_logs (:warn, r"did not converge in 1 iterations") POR.tyler_intensity(OracleIntensity(),
                                                                                        pn,
                                                                                        W,
                                                                                        nothing,
                                                                                        zeros(8),
                                                                                        POR.TylerCounts(1,
                                                                                                        10))
        end
        @testset "A vertex fit reads the count" begin
            # The joint location of the window is a vertex, so the fit solves the shape about
            # it. With `max_iters = 1`, the shape takes one iteration, and one more that reads whether
            # it has settled. That is not the fixed point.
            W20 = randn(StableRNG(4), 20, 2)
            W20[1:12, :] .= [0.3 0.1]
            fit(k, done = true) = POR.vertex_fit(W20, W20[1, :], [1.0 0; 0 1],
                                                 vec(sum(abs2, W20 .- W20[1:1, :];
                                                         dims = 2)), ones(20), 1.0,
                                                 POR.ShapeShrinkage(tn, 0.3), k, done)
            @test fit(1000) != fit(1)
            @test fit(1) ==
                  POR.tyler_steps(W20, StatsBase.Weights([zeros(12); ones(8)]), W20[1, :],
                                  POR.ShapeShrinkage(tn, 0.3), 2)
            # The flag is the one of the shape about the location, and not the one of the
            # iterations that reached it.
            for done in (true, false)
                @test last(fit(1000, done))
                @test !last(fit(1, done))
            end
            # So a fit whose shape does not converge warns, and fails a step of a search.
            Xv = randn(StableRNG(5), 60, 5) ./ 100
            Xv[1:35, :] .= [0.002 -0.001 0.003 0.0 0.001]
            warns = r"did not converge in 3 iterations"
            for shr in (TylerShrinkage(; intensity = 0.2),
                        TylerShrinkage(; form = pn, intensity = 0.8))
                est = TylerCovariance(; shr, max_iters = 3)
                @test_logs (:warn, warns) match_mode = :any StatsAPI.fit(est, Xv)
                @test_nowarn StatsAPI.fit(TylerCovariance(; shr), Xv)
            end
            @test isnothing(POR.converged_joint_fit(tn, target_coordinates(Xv), nothing,
                                                    0.2, 3))
        end
    end
    @testset "One asset" begin
        # A window of one asset, such as a cluster of one. Every rule gives an estimate.
        x = 10 * randn(StableRNG(3), 400, 1)
        for intensity in (ConditionNumberIntensity(), SphericityIntensity(), 0.3)
            r = StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                          shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                      intensity)),
                             x)
            @test 0 <= r.intensity <= 1
            @test 70 < only(r.sigma) < 130
        end
        for alg in (TraceNormalisedShrinkage(), PenalisedShrinkage()),
            intensity in (OracleIntensity(), AsymptoticIntensity(), SphericityIntensity(),
                          ConditionNumberIntensity(), 0.3)

            r = StatsAPI.fit(TylerCovariance(;
                                             shr = TylerShrinkage(; form = alg, intensity)),
                             x)
            @test 0 <= r.intensity <= 1
            @test only(r.sigma) ≈
                  POR.quantile_scale(vec(x) .- median(x), nothing, median(x))^2
        end
        @test isone(POR.tyler_intensity(OracleIntensity(), PenalisedShrinkage(), x, nothing,
                                        nothing, TYC))
    end
    @testset "An asset that does not trade" begin
        X = randn(StableRNG(1), 30, 40)
        X[1:20, 3] .= 0
        # Frequency weights repeat the observations, and a zero weight removes one.
        k = rand(StableRNG(2), 0:3, 30)
        Xr = reduce(vcat, [repeat(X[i:i, :], k[i]) for i in 1:30])
        a = cov(TylerCovariance(; shr = TylerShrinkage(), w = fweights(k)), X)
        b = cov(TylerCovariance(; shr = TylerShrinkage()), Xr)
        @test isapprox(a, b; rtol = 1e-6)
        @test POR.quantile_scale(X[:, 3], fweights(k), 0) ≈
              POR.quantile_scale(Xr[:, 3], nothing, 0)
        # An asset with no robust scale has no variance in the pilot, so a target that reads its
        # variance is refused. The estimate does not invent a variance for it.
        X *= 0.01
        X[:, 3] .= 0.001
        @test iszero(POR.quantile_scale(zeros(10), nothing, 0.001))
        @test isone(POR.robust_column_scale(zeros(10), 0.001))
        for tgt in (DiagonalTarget(), ConstantCorrelationTarget())
            @test_throws "no robust variance" cov(TylerCovariance(;
                                                                  shr = TylerShrinkage(;
                                                                                       target = tgt)),
                                                  X)
        end
        S = cov(TylerCovariance(; shr = TylerShrinkage(; target = ScaledIdentityTarget())),
                X)
        @test isposdef(S)
        @test 0 < S[3, 3] < 1.5 * 0.01^2
        Y = randn(StableRNG(1), 400, 3)
        Y[2:400, 3] .= 0
        @test_throws "no robust variance" cov(MinimumCovarianceDeterminant(;
                                                                           shr = MinimumCovarianceDeterminantShrinkage()),
                                              Y)
        near = MinimumCovarianceDeterminant(;
                                            shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                        target = Matrix(1.0I,
                                                                                                        3,
                                                                                                        3),
                                                                                        intensity = 0.1))
        @test isposdef(cov(near, Y))
    end
    @testset "The starts of FastMCD about a fixed centre" begin
        X, = shrinkage_test_sample(StableRNG(2), 50, 70, 5)
        smp = POR.mcd_sample(MinimumCovarianceDeterminantShrinkage(), X,
                             vec(median(X; dims = 1)))
        fm = FastMCD(; seed = 1, n_starts = 20)
        @test length(unique(map(sort, POR.mcd_starts(fm, smp.Z, 26, true, 0.2)))) > 10
    end
    @testset "Refusals" begin
        rng = StableRNG(3)
        X = randn(rng, 20, 30)
        @test_throws DomainError MinimumCovarianceDeterminantShrinkage(; intensity = 1.2)
        @test_throws DomainError TylerShrinkage(; intensity = -0.1)
        @test_throws DomainError ConditionNumberIntensity(; max_cond = 1)
        @test_throws TypeError MinimumCovarianceDeterminantShrinkage(;
                                                                     intensity = OracleIntensity())
        @test_throws DimensionMismatch MinimumCovarianceDeterminantShrinkage(;
                                                                             target = ones(2,
                                                                                           3))
        @test_throws DomainError TylerShrinkage(; target = [1.0 2.0; 2.0 1.0])
        @test_throws DimensionMismatch cov(MinimumCovarianceDeterminant(;
                                                                        shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                                    target = [   1.0 0.0;
                                                                                                                              0.0 1.0])),
                                           X)
        @test_throws "ssc = nothing" MinimumCovarianceDeterminant(;
                                                                  shr = MinimumCovarianceDeterminantShrinkage(),
                                                                  ssc = MinimumCovarianceDeterminantSmallSampleCorrection())
        @test isnothing(MinimumCovarianceDeterminant(;
                                                     shr = MinimumCovarianceDeterminantShrinkage()).ssc)
        @test_throws DomainError cov(MinimumCovarianceDeterminant(;
                                                                  shr = MinimumCovarianceDeterminantShrinkage()),
                                     X[1:1, :])
        # No shrinkage on a subset of no more observations than assets. The scatter of each
        # subset is singular whatever the values, so it is a limit on the rows, which a
        # prior reads before its fit (#2672).
        zero_mcd = MinimumCovarianceDeterminant(;
                                                shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                            intensity = 0))
        h_cause = "the size h of the subset of an MCD with the shrinkage intensity zero"
        @test occursin(h_cause, PortfolioOptimisers.fit_rows_message(zero_mcd, X))
        err = try
            cov(zero_mcd, X)
        catch e
            e
        end
        @test err isa DomainError
        @test occursin("$(h_cause) = 11 and p = 30", err.msg)
        # A fixed centre needs h >= p, so it refuses 11 observations of 30 assets too.
        @test_throws DomainError cov(MinimumCovarianceDeterminant(;
                                                                  me = MedianExpectedReturns(),
                                                                  shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                              intensity = 0.0)),
                                     X)
        # The limit reads the size of the subset: 11 observations of 11 assets are refused, of
        # 10 assets fitted. A rule of the intensity reads no such limit.
        @test occursin("= 11 and p = 11",
                       PortfolioOptimisers.fit_rows_message(zero_mcd, X[:, 1:11]))
        @test isnothing(PortfolioOptimisers.fit_rows_message(zero_mcd, X[:, 1:10]))
        @test isposdef(cov(zero_mcd, X[:, 1:10]))
        # About a fixed centre the scatter of h rows has rank h, so the limit is h >= p: 11
        # observations of 11 assets fit, of 12 assets are refused.
        zero_fixed = MinimumCovarianceDeterminant(; me = MedianExpectedReturns(),
                                                  shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                              intensity = 0))
        @test isnothing(PortfolioOptimisers.mcd_rows_message(zero_fixed.shr, 0.5, 20, 11,
                                                             true))
        @test isnothing(PortfolioOptimisers.fit_rows_message(zero_fixed, X[:, 1:11]))
        zres = StatsAPI.fit(zero_fixed, X[:, 1:11])
        @test all(isfinite, zres.sigma)
        @test isposdef(zres.sigma)
        @test isposdef(cov(zero_mcd, X[:, 1:11]; mean = vec(median(X[:, 1:11]; dims = 1))))
        @test occursin("about a fixed centre off the affine hull of the observations needs $(h_cause) to be at least p, got $(h_cause) = 11 and p = 12",
                       PortfolioOptimisers.fit_rows_message(zero_fixed, X[:, 1:12]))
        @test_throws "$(h_cause) = 11 and p = 12" cov(zero_fixed, X[:, 1:12])
        # A prior reads the same limit, and gives the `NaN` estimate only when it refuses.
        for (ce, p, refused) in
            ((zero_mcd, 11, true), (zero_mcd, 10, false), (zero_fixed, 11, false),
             (zero_fixed, 12, true))
            zp = if refused
                @test_logs((:warn,
                            Regex("prices no asset of the window.*$(h_cause) = 11 and p = $p")),
                           match_mode = :any, prior(EmpiricalPrior(; ce = ce), X[:, 1:p]))
            else
                prior(EmpiricalPrior(; ce = ce), X[:, 1:p])
            end
            @test PortfolioOptimisers.prices_no_asset(zp) == refused
        end
        @test isnothing(PortfolioOptimisers.fit_rows_message(MinimumCovarianceDeterminant(;
                                                                                          shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                                                      intensity = SphericityIntensity())),
                                                             X))
        @test isposdef(cov(MinimumCovarianceDeterminant(;
                                                        shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                    intensity = 1e-3)),
                           X))
        # A prior gives the `NaN` estimate with the cause of the limit.
        zpr = @test_logs((:warn, Regex("prices no asset of the window.*$(h_cause)")),
                         match_mode = :any, prior(EmpiricalPrior(; ce = zero_mcd), X))
        @test PortfolioOptimisers.prices_no_asset(zpr)
        for alg in (TraceNormalisedShrinkage(), PenalisedShrinkage())
            ce = TylerCovariance(; shr = TylerShrinkage(; form = alg, intensity = 0))
            @test_throws DomainError cov(ce, X)
            # With as many observations as assets, the shape with no shrinkage is not unique.
            @test_throws DomainError cov(ce, randn(StableRNG(1), 20, 20))
        end
        @test_throws "two observations" cov(TylerCovariance(; shr = TylerShrinkage()),
                                            X[1:1, :])
        @test_throws "two observations" cov(TylerCovariance(; shr = TylerShrinkage(),
                                                            w = fweights([3;
                                                                          zeros(Int, 19)])),
                                            X)
        low = TylerCovariance(;
                              shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                   intensity = 0.2))
        @test_throws "TraceNormalisedShrinkage" cov(low, X)
        # A target rule can build a matrix that is not positive definite.
        @test_throws "not positive definite" POR.robust_target(ConstantCorrelationTarget(),
                                                               [1.0 -0.9 -0.9;
                                                                -0.9 1.0 -0.9;
                                                                -0.9 -0.9 1.0])
    end
end
@testset "The guards of a direct fit of the Tyler shape (#2731)" begin
    # `cov` reads the limits of the rows and the bound of the weights before the centre
    # (#2705), so its refusals never reach the guard of the intensity. A direct call, and a
    # rule of the intensity that returns no fit, still read it. The fit alone checks the rows.
    X = randn(StableRNG(1), 5, 3) ./ 100
    pn = PenalisedShrinkage()
    # The bound of the weights, 1 - 3 / 5, comes before the bound of the data.
    err = try
        POR.assert_tyler_intensity(pn, 0.3, randn(StableRNG(1), 3, 5), ones(3), true,
                                   nothing)
    catch e
        e
    end
    @test err isa DomainError && err.val == 0.3
    @test occursin("needs an intensity above 0.4", err.msg)
    # A centre on the observation of weight 10 admits the intensity, so only the data refuse
    # it, at the bound 1 - 14 / (3 * 10) (#2994).
    @test_throws SingularFitError POR.assert_tyler_intensity(pn, 0.3, X, [10.0, 1, 1, 1, 1],
                                                             true, nothing)
    @test_throws "needs an intensity above 0.53333333" POR.assert_tyler_intensity(pn, 0.3,
                                                                                  X,
                                                                                  [10.0, 1,
                                                                                   1, 1, 1],
                                                                                  true,
                                                                                  nothing)
    @test isnothing(POR.assert_tyler_intensity(PenalisedShrinkage(), 0.6, X,
                                               [10.0, 1, 1, 1, 1], true, nothing))
    # A shape that becomes singular does not meet the bound of the condition number: two
    # opposite observations about a fixed centre span one dimension of six.
    u = normalize(randn(StableRNG(2), 6))
    W = [u'; -u']
    @test isnothing(POR.tyler_steps(W, nothing, zeros(6),
                                    POR.ShapeShrinkage(PenalisedShrinkage(), 0.5), 1000))
    @test !POR.condition_reached(ConditionNumberIntensity(), PenalisedShrinkage(), W,
                                 nothing, zeros(6), 0.5, 1000)
    @test POR.condition_reached(ConditionNumberIntensity(; max_cond = 1e6),
                                PenalisedShrinkage(), W, nothing, zeros(6), 0.9, 1000)
end
@testset "An observation at the centre leaves the bound and the sample size (#2994, #3011)" begin
    pn, tn = PenalisedShrinkage(), TraceNormalisedShrinkage()
    rng = StableRNG(2994)
    z(p) = zeros(1, p)
    @testset "The issue: the largest weight at the centre" begin
        Y = randn(rng, 19, 5)
        X, w = [z(5); Y], pweights([10.0; ones(19)])
        shape(C) = C ./ tr(C)
        res = StatsAPI.fit(TylerCovariance(; w), X; mean = z(5))
        @test isposdef(res.sigma) && iszero(res.w[1])
        # The shape is the one of the 19 other observations.
        ref = shape(cov(TylerCovariance(), Y; mean = z(5)))
        @test shape(res.sigma) ≈ ref rtol = 1e-6
        for test in (LineShareTest(), SubspaceShareTest())
            @test shape(cov(TylerCovariance(; w, share_test = test), X; mean = z(5))) ≈ ref rtol = 1e-6
        end
        # The covariance reads the zero distance of the row in its median. A frequency weight
        # is a number of equal rows.
        rep = cov(TylerCovariance(), [zeros(3, 5); Y]; mean = z(5))
        @test cov(TylerCovariance(; w = fweights([3; ones(Int, 19)])), X; mean = z(5)) ≈ rep rtol = 1e-6
        V = 5 .* ref
        med(v) = median(v) / quantile(POR.Distributions.Chisq(5), 0.5)
        @test rep ≈ V .* med([zeros(3); sqdist(Y, zeros(5), V)]) rtol = 1e-6
        # A fixed intensity below the bound of all the weights, 0.42.
        low = TylerCovariance(; w, shr = TylerShrinkage(; form = pn, intensity = 0.1))
        @test isposdef(cov(low, X; mean = z(5)))
        # A prior reads the weights before the centre. A fitted centre on the heavy row.
        Z = [z(5); Y; -Y]
        wz = pweights([20.0; ones(38)])
        ce = TylerCovariance(; w = wz, me = MedianExpectedReturns())
        @test isnothing(POR.fit_rows_message(ce, Z))
        pr = @test_nowarn prior(EmpiricalPrior(; ce),
                                ReturnsResult(; nx = string.(1:5), X = Z))
        @test all(isfinite, pr.sigma)
    end
    @testset "The heavy observation is not at the centre" begin
        X, w = randn(rng, 20, 5), pweights([10.0; ones(19)])
        ce = TylerCovariance(; w)
        # The weights alone admit a centre on the first row, so the data refuse the fit.
        @test isnothing(POR.fixed_centre_rows_message(ce, X, nothing, nothing, true))
        @test_throws SingularFitError cov(ce, X; mean = z(5))
        @test_throws "one heavy observation" cov(ce, X; mean = z(5))
        @test isposdef(cov(ce, [z(5); X[2:end, :]]; mean = z(5)))
        # The joint location goes to the heavy row, as it does on the repeated rows (#3051).
        # Weights that no centre admits raise first.
        res = StatsAPI.fit(ce, X)
        @test res.mu ≈ X[1, :] rtol = 1e-6
        rep = StatsAPI.fit(TylerCovariance(), [X[ones(Int, 10), :]; X[2:end, :]])
        @test res.sigma ./ tr(res.sigma) ≈ rep.sigma ./ tr(rep.sigma) rtol = 1e-6
        for me in (nothing, MedianExpectedReturns())
            no = TylerCovariance(; me, w = pweights([1.0, 10, 100, 1000, 1e4, 1e5]))
            @test_throws DomainError cov(no, randn(StableRNG(1), 6, 4))
        end
    end
    @testset "The bound reads the observations away from the centre" begin
        bound(W, wt, off = true) = POR.tyler_intensity_bound(W, wt, off)
        # The largest weight and the total weight are both the ones away from the centre. The
        # fixed point diverges just below the bound, and it converges just above it.
        for (W, wt, rho) in (([z(5); randn(rng, 4, 5)], [10.0; ones(4)], 0.2),
                             ([z(5); randn(rng, 10, 5)], [10.0; 3; ones(9)], 0.2),
                             ([zeros(5, 5); randn(rng, 3, 5)], ones(8), 0.4))
            @test bound(W, wt) ≈ rho
            @test bound(W, wt, false) ≈ rho
            @test POR.line_intensity_bound(W, wt) ≈ rho
            for test in (LineShareTest(), SubspaceShareTest())
                @test POR.subspace_intensity_bound(test, W, wt, true, 0.0) ≈ rho
            end
            steps(r) = POR.tyler_steps(W, StatsBase.Weights(wt), zeros(5),
                                       POR.ShapeShrinkage(pn, r), 5000)
            above, below = steps(rho + 0.02), steps(rho - 0.02)
            @test !isnothing(above) && above[3]
            @test isnothing(below) || !below[3]
            # The joint location moves, so its bound reads every observation.
            @test bound(W, wt, nothing) ≥ POR.tyler_intensity_bound(wt, 5, nothing)
            ce(r) = TylerCovariance(; w = pweights(wt),
                                    shr = TylerShrinkage(; form = pn,
                                                         target = ScaledIdentityTarget(),
                                                         intensity = r))
            @test isposdef(cov(ce(rho + 0.05), W; mean = z(5)))
            # The weights refuse what no centre admits, and the data refuse the rest.
            alone = POR.least_intensity_bound(wt, 5, true) >= rho - 0.05
            @test_throws (alone ? DomainError : SingularFitError) cov(ce(rho - 0.05), W;
                                                                      mean = z(5))
        end
        # A row that a rounding error separates from the centre is at the centre, and a row of
        # weight zero there changes nothing.
        W = [fill(1e-18, 1, 5); randn(rng, 4, 5)]
        @test bound(W, [10.0; ones(4)]) ≈ 0.2
        wt = [0.0; ones(4)]
        @test POR.away_weights(W, wt) === wt
        Wa = randn(rng, 40, 5)
        wt = rand(rng, 40)
        @test POR.away_weights(Wa, wt) === wt
        POR.away_weights(Wa, wt)
        @test iszero(@allocated POR.away_weights(Wa, wt))
        # A far outlier raises the limit of the mean above the other rows. The median then
        # finds them away from the centre.
        Wo = [randn(rng, 4, 5); fill(1e9, 1, 5)]
        wt = ones(5)
        @test POR.away_weights(Wo, wt) === wt
        # No observation away from the centre gives no shape.
        @test isone(bound(zeros(9, 3), ones(9)))
        @test_throws SingularFitError cov(TylerCovariance(), zeros(9, 3); mean = z(3))
    end
    @testset "The smallest bound of the weights alone" begin
        least(wt, p, off = true) = POR.least_intensity_bound(wt, p, off)
        @test least([10; ones(19)], 5) ≈ 1 - 19 / 5
        @test least([10.0, 1, 1, 1, 1], 3) ≈ -1 / 3
        # Equal and exponential weights keep the bound of all the weights.
        @test least(fill(0.1, 30), 10) === POR.tyler_intensity_bound(fill(0.1, 30), 10)
        ew = collect(eweights(1:60, 0.05))
        @test least(ew, 10) ≈ POR.tyler_intensity_bound(ew, 10)
        # The smallest value over every set of observations that can lie at the centre.
        for seed in 1:20
            v = rand(StableRNG(seed), 8) .^ 3
            sets = [[isodd(b >> (i - 1)) ? v[i] : 0.0 for i in 1:8] for b in 1:255]
            @test least(v, 3) ≈ minimum(s -> POR.tyler_intensity_bound(s, 3), sets)
            @test least([v; 0.0], 3) ≈ least(v, 3)
        end
        # A centre in the hull of no more observations than assets keeps the floor of the hull.
        @test least([10.0; ones(4)], 8, false) ≈ 1 - 4 / 8
        @test least([10.0; ones(4)], 8) ≈ 1 - 4 / 8
        @test least(ones(5), 8, false) ≈ 1 - 4 / 8
    end
    @testset "Too few observations away from the centre with no shrinkage" begin
        for test in (nothing, LineShareTest(), SubspaceShareTest())
            ce = TylerCovariance(; share_test = test)
            for k in (3, 5)
                X = [zeros(5, 5); randn(rng, k, 5)]
                @test_throws SingularFitError cov(ce, X; mean = z(5))
            end
            @test isposdef(cov(ce, [zeros(5, 5); randn(rng, 9, 5)]; mean = z(5)))
        end
        X = [zeros(5, 5); randn(rng, 3, 5)]
        cause = "Observations at the centre leave the fit"
        @test_throws cause cov(TylerCovariance(), X; mean = z(5))
        # Light rows at the centre make room for the heavy row in the total weight alone, 32
        # against 15. Away from the centre, the total is 12.
        Y = randn(rng, 10, 5)
        w = pweights([ones(20); 3; ones(9)])
        X = [zeros(20, 5); Y]
        for iters in (1000, 2)
            ce = TylerCovariance(; w, max_iters = iters, ve = SimpleVariance())
            @test isnothing(POR.fixed_centre_rows_message(ce, X, nothing, nothing, true))
            @test_throws cause cov(ce, X; mean = z(5))
        end
        # A weight of 1.9 gives the total 10.9, above 9.5, so the shape exists.
        corr(C) = POR.StatsBase.cov2cor(C)
        w = pweights([ones(20); 1.9; ones(9)])
        ce = TylerCovariance(; w, ve = SimpleVariance())
        @test corr(cov(ce, X; mean = z(5))) ≈
              corr(cov(TylerCovariance(; w = pweights(w[21:30])), Y; mean = z(5))) rtol = 1e-6
        # A sample that fixes a shape keeps its last iterate when the iterations run out.
        @test last(POR.tyler_steps(X, w, zeros(5), nothing, 1)) === false
        # With exactly `p` rows, each start gives a shape of its own.
        Y = Y[1:5, :]
        fixed_point(S) = Y' * Diagonal(inv.(sqdist(Y, zeros(5), S))) * Y
        for S in (Matrix(1.0I, 5, 5), Matrix(Diagonal(1.0:5)))
            V = fixed_point(S)
            @test fixed_point(V) ≈ V
        end
        @test relerr(corr(fixed_point(Matrix(Diagonal(1.0:5)))),
                     corr(fixed_point(Matrix(1.0I, 5, 5)))) > 0.01
        # A joint location on a run of equal rows leaves the run out of its shape. The message
        # names a remedy that works.
        run_of(k) = [zeros(4, 2); [1.0 0.2; -0.3 1.0; -0.8 -1.1; 0.4 -0.6][1:k, :]]
        @test_throws SingularFitError cov(TylerCovariance(; ve = SimpleVariance()),
                                          run_of(2))
        @test_throws "p + 1 others are enough" cov(TylerCovariance(), run_of(2))
        @test isposdef(cov(TylerCovariance(; shr = TylerShrinkage()), run_of(2)))
        res = StatsAPI.fit(TylerCovariance(; ve = SimpleVariance()), run_of(4))
        @test norm(res.mu) < 1e-6 && isposdef(res.sigma)
        # One asset has one shape, and no proper subspace refuses it.
        for test in (nothing, LineShareTest(), SubspaceShareTest()),
            x in ([0, 0.01], [-1, 2, 3.0])

            x1 = reshape(x, :, 1)
            C = cov(TylerCovariance(; share_test = test), x1; mean = z(1))
            @test only(C) ≈ median(abs2.(x)) / quantile(POR.Distributions.Chisq(1), 0.5)
            pen = TylerShrinkage(; form = pn, intensity = 0.0)
            @test only(cov(TylerCovariance(; share_test = test, shr = pen), x1;
                           mean = z(1))) > 0
            @test_throws SingularFitError cov(TylerCovariance(; share_test = test),
                                              zero(x1); mean = z(1))
        end
    end
    @testset "A joint fit with no shrinkage that is not unique" begin
        ce = TylerCovariance()
        # Each point between three observations of two assets solves both equations of the fit,
        # with a shape of its own.
        T3 = [0.0 0; 1 0; 0 1]
        function residual(X, mu, w = ones(size(X, 1)))
            # The barycentric coordinates give the shape at `mu` for `p + 1` observations.
            b = [transpose(X); ones(1, 3)] \ [mu; 1]
            D = X .- transpose(mu)
            V = transpose(D) * Diagonal(abs2.(b)) * D
            d = sqrt.(sqdist(X, mu, V))
            S = 2 .* transpose(D) * Diagonal(w ./ abs2.(d)) * D ./ sum(w)
            return norm(S - V .* (dot(S, V) / dot(V, V))) + norm(transpose(D) * (w ./ d)), V
        end
        r1, V1 = residual(T3, [1 / 3, 1 / 3])
        r2, V2 = residual(T3, [0.3, 0.1])
        @test r1 < 1e-12 && r2 < 1e-12
        @test relerr(V1 ./ tr(V1), V2 ./ tr(V2)) > 0.1
        # `p + 1` observations raise before the fit, with the cause that a prior reads.
        @test_throws DomainError cov(ce, T3)
        @test_throws "each point between them is a location of the fit" cov(ce, T3)
        @test isposdef(cov(TylerCovariance(; me = SimpleExpectedReturns()), T3))
        for p in 2:6
            X = randn(StableRNG(p), p + 1, p)
            for w in (nothing, pweights(fill(0.1, p + 1)), fweights(fill(2, p + 1)),
                      pweights(1 .+ rand(StableRNG(p), p + 1)))
                @test occursin("larger than p + 1",
                               POR.fit_rows_message(TylerCovariance(; w), X))
                @test_throws DomainError cov(TylerCovariance(; w), X)
                @test isposdef(cov(TylerCovariance(; w, shr = TylerShrinkage()), X))
            end
            # Equal observations count as one, and a weight of zero counts as none.
            @test_throws SingularFitError cov(ce, [X; X])
            @test_throws DomainError cov(TylerCovariance(;
                                                         w = pweights([ones(p + 1); 0.0])),
                                         [X; ones(1, p)])
            @test_throws DomainError cov(ce, Float32.(X))
            # The intensity zero is no shrinkage, and a positive one fixes the fit.
            for alg in (pn, tn)
                shr(r) = TylerShrinkage(; form = alg, intensity = r)
                @test_throws DomainError cov(TylerCovariance(; shr = shr(0.0)), X)
                @test_throws SingularFitError cov(TylerCovariance(; shr = shr(0.0)), [X; X])
                @test isposdef(cov(TylerCovariance(; shr = shr(0.3)), X))
            end
            rows = ReturnsResult(; nx = string.(1:p), X = X)
            pr = @test_logs (:warn, r"larger than p \+ 1") match_mode = :any prior(EmpiricalPrior(;
                                                                                                  ce),
                                                                                   rows)
            @test all(isnan, pr.sigma)
        end
        # One asset has the shape one, and its location is the median.
        @test only(cov(ce, reshape([-1, 3.0], :, 1))) ≈
              4 / quantile(POR.Distributions.Chisq(1), 0.5)
        # With `p + 2` observations, the equations fix a fit only on an observation that lies
        # between the others. The signs of the affine dependence of the rows state which one.
        function between(X)
            l = nullspace(transpose([X ones(size(X, 1))]))[:, 1]
            k = [findall(>(0), l), findall(<(0), l)]
            i = findfirst(x -> length(x) == 1, k)
            return isnothing(i) ? 0 : only(k[i])
        end
        fits = 0
        for p in 2:6, seed in 1:15, F in (Float64, Float32)
            X = F.(randn(StableRNG(100p + seed), p + 2, p))
            k = between(Float64.(X))
            if iszero(k)
                @test_throws SingularFitError cov(ce, X)
            else
                fits += 1
                res = StatsAPI.fit(ce, X)
                S = cov(ce, X; mean = X[k:k, :])
                rtol = F == Float64 ? 1e-5 : 1e-2
                @test isapprox(res.sigma, S; rtol)
            end
        end
        @test fits > 4
        # The rule with weights, and a run of equal observations with `p + 3` different ones.
        Xc = [1.0 0; 0 1; -1 0.1; 0.1 -1]
        @test iszero(between(Xc))
        for w in (nothing, pweights([0.3, 0.3, 0.3, 0.3]), fweights([2, 2, 2, 2]))
            @test_throws "p + 3 different observations" cov(TylerCovariance(; w), Xc)
        end
        rows(X, k, wt = ones(size(X, 1))) = POR.joint_rows_suffice(nothing, X, wt, k)
        @test !rows(Xc, 3) && rows(Xc, 2)
        @test !rows([Xc; Xc[2:3, :]], 3) && rows([Xc; Xc[2:3, :]; 5 5], 3)
        @test !rows([Xc; 5 5], 3, [ones(4); 0.0])
        @test POR.joint_rows_suffice(POR.ShapeShrinkage(tn, 0.1), Xc, ones(4), 3)
        @test !POR.joint_rows_suffice(POR.ShapeShrinkage(tn, 0.0), Xc, ones(4), 3)
        w4 = ones(4)
        POR.joint_rows_suffice(nothing, Xc, w4, 3)
        @test iszero(@allocated POR.joint_rows_suffice(nothing, Xc, w4, 3))
        # An equal share of the largest weight, W - w_max = p w_max, keeps its fit on five
        # observations. The heavy one is the location.
        Xe = [0.0 0; 1 0.2; -0.8 0.9; -0.4 -1; 0.7 -0.8]
        we = fweights([2, 1, 1, 1, 1])
        @test isposdef(cov(TylerCovariance(; w = we), Xe))
        # Each rule of `ConditionNumberIntensity` read the joint fit at the intensity zero of
        # the pilot centre, and kept it on such a window. That fit now fails, and each rule acts
        # as on another joint fit that fails.
        for (seed, n, p) in ((2, 4, 3), (2, 4, 2)), alg in (pn, tn)
            X = randn(StableRNG(seed), n, p)
            function ruled(joint_fit; kw...)
                cn = ConditionNumberIntensity(; joint_fit)
                return TylerCovariance(; shr = TylerShrinkage(; form = alg, intensity = cn),
                                       kw...)
            end
            # Two pairs of the 4 x 2 window lie almost on two lines through its median, so the
            # shape there drifts for more than 200,000 iterations. The fit at the pilot centre
            # is that last iterate, under a fixed centre and under `FixPilotCentre`.
            slow = p == 2 ? ((:warn, r"did not converge in 1000 iterations"),) : ()
            pilot = @test_logs slow... StatsAPI.fit(ruled(nothing;
                                                          me = MedianExpectedReturns()), X)
            @test iszero(pilot.intensity)
            climbed = @test_logs CLIMBS StatsAPI.fit(ruled(ClimbJointFit()), X)
            @test 0 < climbed.intensity < 0.1
            fixed = (:info, r"`FixPilotCentre` of `joint_fit`")
            kept = @test_logs slow... fixed StatsAPI.fit(ruled(FixPilotCentre()), X)
            @test iszero(kept.intensity)
            @test kept.mu == pilot.mu && kept.sigma ≈ pilot.sigma
            @test_throws "fewer than p + 3 different observations" cov(ruled(nothing), X)
        end
        # The search of `BisectJointFit` took the intensity zero on such a window.
        shr = TylerShrinkage(;
                             intensity = ConditionNumberIntensity(;
                                                                  joint_fit = BisectJointFit()))
        res = StatsAPI.fit(TylerCovariance(; shr), randn(StableRNG(41), 5, 4))
        @test 0 < res.intensity < 0.1
    end
    @testset "A joint location near two observations" begin
        # The last shape is almost singular, and in its metric a far observation reads as near
        # the location. The fit about the observation between the others exists.
        X = [-1.05328 -0.185757 -0.361419; -1.26711 -0.0100555 -0.496044;
             -0.517499 -0.679515 1.72275; 0.182431 0.831251 -0.382908;
             -0.331517 -2.04521 -1.45295]
        ce = TylerCovariance()
        res = StatsAPI.fit(ce, X)
        @test res.mu ≈ X[1, :] rtol = 1e-6
        @test res.sigma ≈ cov(ce, X; mean = X[1:1, :]) rtol = 1e-6
        # The same with the near observations named, for each count of tries. The nearest one
        # first, and a run of equal observations is one try.
        for Y in (X, [X; X[1:1, :]])
            n = size(Y, 1)
            d2 = fill(10.0, n)
            d2[[1, 4]] .= (0.2, 0.1)
            n > 5 && (d2[6] = 0.2)
            I3 = Matrix(1.0I, 3, 3)
            fit = POR.vertex_run_fit(Y, zeros(3), I3, d2, ones(n), 1.0, nothing, 1000,
                                     false)
            @test fit[1] == Y[1, :] && fit[3]
            @test cond(fit[2]) < 20
        end
        # Here the fit left out an observation at 14 % of the median distance from the location.
        # It converged, and its covariance was 0.2 % and 1.4 % away with no message. The shape about
        # the fixed centre stops at a step relative to its norm, and it is almost singular. Its
        # covariance is up to 0.02 % away from the one of the joint fit.
        for (seed, k) in ((3029, 4), (3031, 3))
            Y = randn(StableRNG(seed), 5, 3)
            @test cov(ce, Y) ≈ cov(ce, Y; mean = Y[k:k, :]) rtol = 5e-4
        end
        C = cholesky(Matrix(1.0I, 3, 3))
        D = [zeros(1, 3); 1 0 0; 0 1 0; 0 0 1; 0.1 0 0]
        @test POR.run_at_location(D, [true, false, false, false, false], C)
        @test !POR.run_at_location(D, [true, false, false, false, true], C)
        # No observation near the location holds a fit.
        @test isnothing(POR.vertex_run_fit(X, zeros(3), Matrix(1.0I, 3, 3),
                                           [9, 0, 9, 0, 9.0], ones(5), 1.0, nothing, 1000,
                                           false))
        # The others lie on a line through the location, so their shape is singular.
        L = [[0.0, 1, 2, 3, 4, -1] zeros(6)]
        @test isnothing(POR.run_fit(L, zeros(2), ones(6), 1:6 .== 1, nothing, 1000))
    end
    @testset "The intensity of a joint location on observations meets the bound of the others" begin
        # Four zero rows are the location, and two others do not fix a shape of two assets.
        X = [zeros(4, 2); 1 0.2; -0.3 1]
        for alg in (pn, tn)
            ce(r) = TylerCovariance(; shr = TylerShrinkage(; form = alg, intensity = r))
            @test_throws SingularFitError cov(ce(0.0), X)
            @test isposdef(cov(ce(0.2), X))
        end
        # Four others of five assets have the bound 0.2, for each precision and weight.
        for F in (Float64, Float32), w in (nothing, pweights(fill(0.5, 14)))
            Y = F.([zeros(10, 5); randn(StableRNG(3), 4, 5)])
            reg(r) = POR.ShapeShrinkage(pn, F(r))
            steps(r) = POR.tyler_steps(Y, w, nothing, reg(r), 1000)
            @test isnothing(steps(0.19)) && isnothing(steps(0.1))
            mu, V, done = steps(0.3)
            @test done && norm(mu) < 1e-4 && isposdef(V)
        end
        @test !POR.run_shape_exists(POR.ShapeShrinkage(tn, 0.5), X, zeros(6))
        @test POR.run_shape_exists(POR.ShapeShrinkage(tn, 0.0), reshape([0.0, 1], :, 1),
                                   [0.0, 1])
    end
    @testset "A joint location on the heaviest observation (#3051)" begin
        Y = randn(StableRNG(1), 19, 5)
        X = [z(5); Y]
        w(k) = fweights([k; ones(Int, 19)])
        # A frequency weight is a number of equal rows. A location on no observation needs
        # 19 >= 5 k, so these weights admit the heavy row alone.
        for k in (4, 5, 6, 10)
            @test POR.tyler_intensity_bound(w(k), 5, nothing) > 0
            @test isnothing(POR.fit_rows_message(TylerCovariance(; w = w(k)), X))
            res = StatsAPI.fit(TylerCovariance(; w = w(k)), X)
            @test res.sigma ≈ cov(TylerCovariance(), [zeros(k, 5); Y]) rtol = 1e-6
            @test norm(res.mu) < 1e-6
        end
        # The same with a fixed intensity at or below the bound off the observations, 0.62.
        for r in (0.0, 0.1, 0.3, 0.6), alg in (pn, tn)
            shr = TylerShrinkage(; form = alg, intensity = r)
            @test cov(TylerCovariance(; w = w(10), shr), X) ≈
                  cov(TylerCovariance(; shr), [zeros(10, 5); Y]) rtol = 1e-6
        end
        pr = @test_nowarn prior(EmpiricalPrior(; ce = TylerCovariance(; w = w(5))),
                                ReturnsResult(; nx = string.(1:5), X))
        @test pr.sigma ≈ cov(TylerCovariance(), [zeros(5, 5); Y]) rtol = 1e-6
        # When the others do not hold the heavy row in balance, no location exists. The fit
        # raises, and it does not return its last iterate.
        far = [fill(10.0, 1, 5); Y]
        for iters in (1000, 3), k in (4, 6)
            ce = TylerCovariance(; w = w(k), max_iters = iters)
            @test isnothing(POR.fit_rows_message(ce, far))
            @test_throws SingularFitError cov(ce, far)
        end
        I5 = Matrix(1.0I, 5, 5)
        d2 = vec(sum(abs2, Y; dims = 2))
        off(v, reg) = POR.vertex_fit(Y, zeros(5), I5, d2, v, median(d2), reg, 1000, true)
        @test off(ones(19), nothing) == (zeros(5), I5, true)
        @test isnothing(off([4; ones(18)], nothing))
        @test isnothing(off([4; ones(18)], POR.ShapeShrinkage(pn, 0.05)))
        @test !isnothing(off([4; ones(18)], POR.ShapeShrinkage(pn, 0.2)))
        # The trace-normalised shape has no bound at a positive intensity.
        @test !isnothing(off([4; ones(18)], POR.ShapeShrinkage(tn, 0.05)))
        v = collect(1.0:19)
        POR.joint_weights_suffice(nothing, v, 5)
        @test iszero(@allocated POR.joint_weights_suffice(nothing, v, 5))
        # The smallest bound over every set of observations that can lie at the location: one
        # observation or more, and not all of them. Equal weights keep the bound to the bit.
        least(v, p) = POR.least_intensity_bound(v, p, nothing)
        for seed in 1:20, p in (3, 12)
            v = rand(StableRNG(seed), 8) .^ 3
            sets = [[isodd(b >> (i - 1)) ? v[i] : 0.0 for i in 1:8] for b in 1:254]
            @test least(v, p) ≈ minimum(s -> POR.tyler_intensity_bound(s, p), sets)
            @test least([v; 0.0], p) ≈ least(v, p)
        end
        for (n, p) in ((2, 5), (5, 10), (10, 10), (11, 10)), c in (1.0, 0.3, 0.1, 3)
            @test least(fill(c, n), p) === POR.tyler_intensity_bound(fill(c, n), p, nothing)
        end
        # Fewer observations than assets. The bound is 5/6 off the observations, and 0.5 on
        # the heavy one. The cause names both.
        Z, wz = [z(8); randn(StableRNG(4), 4, 8)], fweights([3, 1, 1, 1, 1])
        ce(r) = TylerCovariance(; w = wz, shr = TylerShrinkage(; form = pn, intensity = r))
        @test_throws DomainError cov(ce(0.45), Z)
        @test_throws "above 0.5 about every joint location" cov(ce(0.45), Z)
        @test_throws "With no observation at the centre, it is 0.83" cov(ce(0.45), Z)
        res = StatsAPI.fit(ce(0.7), Z)
        @test norm(res.mu) < 1e-6 && res.intensity == 0.7
        @test res.sigma ≈
              cov(TylerCovariance(; shr = TylerShrinkage(; form = pn, intensity = 0.7)),
                  Z[[1, 1, 1, 2, 3, 4, 5], :]) rtol = 1e-6
        # Rows in a plane span fewer dimensions about a location on the heavy one too.
        P = Z .* [1 1 0 0 0 0 0 0]
        @test POR.joint_intensity_bound(pn, 0.9, P, wz) ≈ 5 / 6
        @test POR.joint_intensity_bound(pn, 0.6, P, wz) ≈ 0.75
        @test_throws "needs an intensity above 0.75" POR.assert_tyler_intensity(pn, 0.6, P,
                                                                                wz, nothing,
                                                                                nothing)
        @test isnothing(POR.assert_tyler_intensity(pn, 0.8, P, wz, nothing, nothing))
        # One asset has one shape, so a heavy observation refuses no fit of it. The scale
        # is zero there with no variance estimator, as on the repeated rows.
        x1, w1 = reshape([0.01, -0.02, 0.03], :, 1), fweights([5, 1, 1])
        @test POR.tyler_intensity_bound(w1, 1, nothing) ≈ -0.4
        # The robust variance is zero too, so the shrunk fit takes a fixed target.
        pen0 = TylerShrinkage(; form = pn, target = [1.0;;], intensity = 0.0)
        for shr in (nothing, pen0)
            one_asset(; kw...) = TylerCovariance(; w = w1, shr, ve = SimpleVariance(),
                                                 kw...)
            @test cov(one_asset(), x1) ≈ cov(one_asset(; me = MedianExpectedReturns()), x1)
        end
        @test_throws "the scale of the Tyler covariance is zero" cov(TylerCovariance(;
                                                                                     w = w1),
                                                                     x1)
    end
    @testset "The rule of the condition number with a heavy observation (#3051)" begin
        # The weights give the intensity and the fit of the repeated rows, for each rule of the
        # joint fit. Off the observations, the penalised form needs an intensity above 0.62.
        Y = randn(StableRNG(1), 19, 5)
        X, Xr = [z(5); Y], [zeros(10, 5); Y]
        w = fweights([10; ones(Int, 19)])
        @test POR.tyler_intensity_bound(w, 5, nothing) ≈ 0.62
        for rule in (ClimbJointFit(), BisectJointFit(), FixPilotCentre(), nothing),
            alg in (pn, tn), max_cond in (1000, 3)

            shr = TylerShrinkage(; form = alg,
                                 intensity = ConditionNumberIntensity(; max_cond,
                                                                      joint_fit = rule))
            # No rule logs, because the joint fit converges at the intensity of the pilot.
            res = @test_logs StatsAPI.fit(TylerCovariance(; w, shr), X)
            rep = @test_logs StatsAPI.fit(TylerCovariance(; shr), Xr)
            @test res.intensity ≈ rep.intensity atol = 1e-6
            @test res.sigma ≈ rep.sigma rtol = 1e-6
            @test norm(res.mu) < 1e-6
            @test iszero(res.intensity) == (max_cond == 1000)
            @test res.intensity < 0.62
        end
        # The start of the search. Equal weights keep the bound of no observation to the bit.
        wt = collect(w)
        @test POR.joint_intensity_bound(pn, 0.0, X, wt) ==
              POR.least_intensity_bound(wt, 5, nothing) <
              0
        W4 = randn(StableRNG(2), 4, 5)
        for c in (1.0, 3)
            v = fill(c, 4)
            @test POR.joint_intensity_bound(pn, 0.1, W4, v) ===
                  POR.tyler_intensity_bound(W4, v, nothing)
        end
    end
    @testset "A joint location on half of the weight gives no scale (#3051)" begin
        # The iterations approach the heavy row to a rounding error. The location is that row,
        # so the scale is zero, as with the repeated rows, and not the square of the error.
        for seed in 1:4
            r = StableRNG(seed)
            Y = randn(r, 19, 5) .+ 0.3
            x = 0.2 .* randn(r, 1, 5)
            for (X, w) in
                (([x; Y], fweights([20; ones(Int, 19)])), ([repeat(x, 20); Y], nothing))
                @test_throws "the scale of the Tyler covariance is zero" cov(TylerCovariance(;
                                                                                             w),
                                                                             X)
            end
            res = StatsAPI.fit(TylerCovariance(; w = fweights([12; ones(Int, 19)])), [x; Y])
            @test res.mu == vec(x) && isposdef(res.sigma)
        end
    end
    @testset "A joint location near an observation is not on it (#3051)" begin
        ce = TylerCovariance()
        # In `Float32`, an observation lies within 1.9 % of the median distance. The others do
        # not hold it in balance, so the fit off it is the fit of `Float64`.
        for seed in (4, 12, 14, 21, 25, 29)
            X = randn(StableRNG(seed), Float32, 500, 2)
            res = StatsAPI.fit(ce, X)
            @test res.sigma ≈ cov(ce, Float64.(X)) rtol = 1e-3
            @test eltype(res.mu) == eltype(res.sigma) == Float32
            d2 = res.d2 ./ median(res.d2)
            @test 0 < minimum(d2) <= sqrt(eps(Float32))
        end
        # Assets of very different scales stop the iterations before the shape has settled. The
        # step in the direction of the small scale is then 10 % of it, so the fit is rough.
        S = [1 0.95; 0 sqrt(1 - 0.95^2)] .* [1 1 / 30] ./ 100
        X = Float32.(randn(StableRNG(15), 1000, 2) * S)
        @test cov(ce, X) ≈ cov(ce, Float64.(X)) rtol = 0.05
        # A shape that collapses is no fit, although its location lies off each observation.
        for (seed, n, p) in ((54, 5, 2), (158, 5, 2), (66, 6, 3), (179, 6, 3), (276, 6, 3))
            r = StableRNG(seed)
            X = randn(r, n, p)
            @test isnothing(POR.tyler_steps(X, aweights(rand(r, n) .+ 0.1), nothing,
                                            nothing, 1000))
        end
        # The parts. The second row has the length sqrt(2) of the others about it, above its
        # weight one and below two.
        X = [1.0 0; 0 0; 0 1; 5 5]
        wt = [1.0, 1, 1, 0]
        I2 = Matrix(1.0I, 2, 2)
        run = [(zeros(2), BitVector([0, 1, 0, 0]))]
        @test POR.direction_sum_length(X, [1.0, 0, 1, 0], nothing) ≈ sqrt(2)
        @test POR.off_every_run(X, cholesky(I2), wt, run)
        @test !POR.off_every_run(X, cholesky(I2), [1.0, 2, 1, 0], run)
        # A settled iterate is the same one, and one iteration does not settle the identity. The
        # flag states which case it is, because the last iterate returns in both.
        Y = randn(StableRNG(1), 60, 2) * [1 0.9; 0 0.1]
        mu, V, _ = POR.tyler_steps(Y, nothing, nothing, nothing, 1000)
        settle(mu, V, iters) = POR.settled_iterate(Y, mu, V, ones(60), nothing, iters,
                                                   false)
        settled = settle(mu, V, 1000)
        @test last(settled) && isapprox(settled[2], V; rtol = 1e-6)
        again = settle(settled[1], settled[2], 1)
        @test again[1] === settled[1] && again[2] === settled[2] && last(again)
        started = settle(zeros(2), I2, 1)
        @test !last(started) && !isapprox(started[2], V; rtol = 0.02)
        settled = settle(zeros(2), I2, 1000)
        @test last(settled) && isapprox(settled[2], V; rtol = 1e-6)
        @test isnothing(settle(mu, zeros(2, 2), 1000))
        # A fixed location stays, and the shape is the one about it. The observation at it
        # leaves the fit.
        fixed = POR.settled_iterate([zeros(1, 2); Y], zeros(2), I2, ones(61), nothing, 1000,
                                    true)
        @test fixed[1] == zeros(2) && last(fixed)
        @test fixed[2] ≈ POR.tyler_steps(Y, nothing, zeros(2), nothing, 1000)[2] rtol = 1e-6
    end
    @testset "The joint location of one asset is the median (#3051)" begin
        # The midpoint of the two middle observations, however near they are.
        for F in (Float64, Float32), n in (4, 100, 101, 1000), seed in 1:20
            X = randn(StableRNG(seed), F, n, 1)
            mu = StatsAPI.fit(TylerCovariance(), X).mu
            @test only(mu) ≈ median(X) atol = 10 * eps(F)
        end
        # Different observations at one point keep the iterate, and equal ones do not.
        X = reshape([-1, 0, 1e-12, 1], :, 1)
        d2 = vec(abs2.(X .- 5e-13))
        near = BitVector([0, 1, 1, 0])
        @test only(POR.near_runs(X, [5e-13], d2, ones(4), near)) == ([5e-13], near)
        @test only(POR.near_runs(X, [0.3], d2, ones(4), near))[1] in ([0.0], [1e-12])
        @test only(POR.near_runs([-1.0; 0; 0; 1;;], [5e-13], d2, ones(4), near)) ==
              ([0.0], near)
    end
    @testset "Float32 data with Float64 weights keep the precision (#3051)" begin
        for seed in 1:4
            r = StableRNG(seed)
            X = [0.1f0 .* randn(r, Float32, 1, 5); randn(r, Float32, 19, 5)]
            ce = TylerCovariance(; w = aweights([8.0; ones(19)]))
            res = StatsAPI.fit(ce, X)
            @test eltype(res.mu) == Float64 && res.mu == X[1, :]
            @test res.sigma ≈ cov(ce, Float64.(X)) rtol = 1e-6
        end
    end
    @testset "Half of the weight near the location gives no scale (#3051)" begin
        zero_scale = "the scale of the Tyler covariance is zero"
        for seed in 1:3
            r = StableRNG(seed)
            Y = randn(r, 19, 5) .+ 0.3
            x = 0.2 .* randn(r, 1, 5)
            # Two heavy observations, whose distance the fit does not resolve.
            ce = TylerCovariance(; w = fweights([10; 10; ones(Int, 19)]))
            @test_throws zero_scale cov(ce, [x; x .+ 1e-9; Y])
            # The fit tells these two apart, and the location goes from one to the other. The
            # shape with both left out is the fit of another sample.
            @test_throws "the joint location converged on one observation" cov(ce,
                                                                               [x
                                                                                x .+ 1e-6
                                                                                Y])
            # Twenty observations that a rounding error alone separates.
            X = [x .+ 1e-17 .* randn(r, 20, 5); Y]
            @test_throws zero_scale cov(TylerCovariance(), X)
        end
        # The scale of a cluster is its own. The rule needs `p` observations or fewer there.
        r = StableRNG(1)
        Y = randn(r, 19, 2)
        X = [1e-6 .* randn(r, 30, 2); Y]
        C = cov(TylerCovariance(), X)
        @test isposdef(C) && 1e-14 < tr(C) < 1e-10
        at(md, d2, X, centre) = POR.scale_at_location(md, d2, X, zeros(2), nothing, centre)
        X = [1e-5 0; 1e-5 0; 1e-5 0; 1 0; 0 1]
        d2 = vec(sum(abs2, X; dims = 2))
        @test at(d2[1], d2, X, nothing)
        # A fixed centre is exact, so only a rounding error lies at it.
        @test !at(d2[1], d2, X, zeros(2))
        @test at(0.0, d2, X, zeros(2))
        @test !at(1.0, d2, X, nothing)
        X[1:3, 1] .= 1e-17
        d2 = vec(sum(abs2, X; dims = 2))
        @test at(d2[1], d2, X, zeros(2))
    end
    @testset "Light equal observations that are half of the window (#3051)" begin
        # They fit as one observation of their total weight. The median distance is then their
        # own, so they did not read as near the location, and the shape kept them.
        moved = 0
        for seed in 1:40, c in (0.5, 0.3), reg in (nothing, POR.ShapeShrinkage(tn, 0.5))
            r = StableRNG(seed)
            x = 0.2 .* randn(r, 1, 3)
            Y = randn(r, 19, 3) .+ 0.3
            one_row = POR.tyler_steps([x; Y], aweights([20c; ones(19)]), nothing, reg, 1000)
            rows = POR.tyler_steps([repeat(x, 20); Y], aweights([fill(c, 20); ones(19)]),
                                   nothing, reg, 1000)
            if isnothing(one_row)
                @test isnothing(rows)
            elseif one_row[3]
                moved += 1
                @test rows[2] ≈ one_row[2] rtol = 1e-3
            end
        end
        @test moved >= 10
        # The scale is the median, unless the median is small against the largest distance.
        @test POR.near_scale([1.0, 2, 3], ones(3), 2.0) == 2
        @test POR.near_scale([1e-20, 1e-20, 1, 2, 3], [0.1, 0.1, 1, 1, 1], 1e-20) >= 1
        @test iszero(POR.near_scale([0.0, 0, 0, 2, 3], ones(5), 0.0))
        d2, wt = collect(1.0:9), ones(9)
        POR.near_scale(d2, wt, 5.0)
        @test iszero(@allocated POR.near_scale(d2, wt, 5.0))
    end
    @testset "A rounding error is no scale of a column (#3098)" begin
        exact = [zeros(12); 1.0:11.0]
        s = POR.quantile_scale(exact, nothing, 0)
        @test s > 1
        w = aweights(ones(23))
        # The run is off its centre, or its values differ, by one rounding error of the centre.
        for run in (fill(2.0^-54, 12), repeat([0, 2.0^-54], 6))
            y = [run; 1.0:11.0]
            @test POR.robust_column_scale(y, 0.3) == s
            @test POR.quantile_scale(y, nothing, 0.3) == s
            @test POR.quantile_scale(y, w, 0.3) == POR.quantile_scale(exact, w, 0)
            # Every value is the centre, so the column has no robust scale.
            @test iszero(POR.quantile_scale(run, nothing, 0.3))
            @test isone(POR.robust_column_scale(run, 0.3))
            # About a centre of zero no value has a rounding error, so the values are data.
            @test 0 < POR.quantile_scale(y, nothing, 0.0) < 1e-15
        end
        # The rounding is the one of the number type of the column, also with `Float64` weights.
        y = Float32[fill(2.0f0^-25, 12); 1:11]
        for v in (nothing, w)
            @test POR.quantile_scale(y, v, 0.3f0) ===
                  Float32(POR.quantile_scale(exact, v, 0))
        end
        @test POR.robust_column_scale(y, 0.3f0) === Float32(s)
        # The limit does not grow with the window: a small spread about one is data in `Float32`.
        x = Float32.(1 .+ 4e-5 .* randn(StableRNG(1), 1000))
        m = median(x)
        q = median(abs.(x .- m)) / 0.6744898f0
        @test q > 3.5f-5
        for v in (nothing, aweights(ones(1000)))
            @test POR.quantile_scale(x .- m, v, m) ≈ q rtol = 1e-2
        end
        @test POR.robust_column_scale(x .- m, m) == POR.qn_scale(x .- m) > 3.5f-5
        # A fixed centre away from the run: the size is the one of the run.
        x = [0.3 .+ repeat([0, 2.0^-54], 6); 1.0:11.0]
        @test POR.robust_column_scale(x, 0.0) ≈
              POR.robust_column_scale([fill(0.3, 12); 1.0:11.0], 0.0)
        # One outlier of any size keeps the scale of the other values.
        x = [randn(StableRNG(1), 23); 1e15] .- 0.3
        @test POR.robust_column_scale(x, 0.3) == POR.qn_scale(x)
        # An asset with one value on most days, up to the rounding of the value itself. The start
        # shape gave it a variance of about `1e-32`, and the shape moved by up to 28 %. Returns
        # that come from prices carry a larger rounding, which the limit does not hold.
        for seed in (4, 5, 7), centre in (nothing, zeros(4))
            X0 = 0.01 .* randn(StableRNG(seed), 60, 4)
            X0[1:36, 1] .= 0.0002
            X = copy(X0)
            X[1:36, 1] .*= 1 .- eps() .* repeat(0:1, 18)
            @test !allequal(view(X, 1:36, 1))
            me = isnothing(centre) ? nothing : CustomValueExpectedReturns(; val = centre)
            for ce in (TylerCovariance(; me, ve = SimpleVariance()),
                       TylerCovariance(; me, shr = TylerShrinkage(; intensity = 0.3)),
                       MinimumCovarianceDeterminant(; me, alpha = 0.9),
                       MinimumCovarianceDeterminant(; me, alpha = 0.9,
                                                    shr = MinimumCovarianceDeterminantShrinkage()))
                @test cov(ce, X) ≈ cov(ce, X0) rtol = 1e-6
            end
        end
        # The search of a shrunk fit reads centred data, which do not show the size of the values.
        # Two assets have a run on the same days, and the second target mixes these two alone, so
        # two columns of the search hold the rounding of both.
        tgt = 1e-4 .* [1 0.3 0 0; 0.3 1 0 0; 0 0 1 0; 0 0 0 1]
        shared = [0.0002, -0.0003, 0, 0]
        for seed in (4, 5, 7), centre in (nothing, shared, zeros(4)),
            tg in (DiagonalTarget(), tgt)

            X0 = 0.01 .* randn(StableRNG(seed), 60, 4)
            X0[1:36, 1:2] .= transpose(shared[1:2])
            X = copy(X0)
            X[1:36, 1] .*= 1 .- eps() .* repeat(0:1, 18)
            X[1:36, 2] .*= 1 .- eps() .* repeat([0, 0, 1], 12)
            me = isnothing(centre) ? nothing : CustomValueExpectedReturns(; val = centre)
            ce = MinimumCovarianceDeterminant(; me, alpha = 0.9,
                                              shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                          target = tg))
            @test cov(ce, X) ≈ cov(ce, X0) rtol = 1e-6
        end
        # The flags of a shrunk fit: values that differ by a rounding error are no outliers.
        d2 = [fill(8.0, 13); fill(nextfloat(8.0, 9), 5); fill(1000.0, 5)]
        @test findall(POR.robust_outliers(0.1, d2, 2, 0.975)) == 19:23
    end
    @testset "Observations that a rounding error separates are one observation (#3135)" begin
        # More than half of the window. The median distance is then the rounding error, so the
        # fit kept their directions, and the BLAS kernel decided the answer.
        zero_scale = "the scale of the Tyler covariance is zero"
        # A target that is not diagonal, so its root mixes the assets.
        tgt = fill(0.3, 5, 5) + 0.7I
        ve = SimpleVariance()
        shr(alg) = TylerShrinkage(; target = tgt, form = alg, intensity = 0.5)
        fits = (TylerCovariance(; ve), TylerCovariance(; ve, me = MedianExpectedReturns()),
                TylerCovariance(; ve, shr = shr(tn)), TylerCovariance(; ve, shr = shr(pn)))
        for seed in 1:20, noise in (1e-17, 1e-16)
            r = StableRNG(seed)
            x = 0.2 .* randn(r, 1, 5)
            Y = randn(r, 19, 5) .+ 0.3
            E = noise .* randn(r, 20, 5)
            X = [x .+ E; Y]
            @test_throws zero_scale cov(TylerCovariance(), X)
            @test_throws zero_scale cov(TylerCovariance(; me = MedianExpectedReturns()), X)
            for ce in fits
                @test cov(ce, X) ≈ cov(ce, [repeat(x, 20); Y]) rtol = 1e-6
            end
        end
        # Two points in turn, and observations of the weight zero.
        r = StableRNG(1)
        Y = randn(r, 16, 2)
        X = [repeat([0.1 0.2], 20); repeat([0.3 -0.1], 12); Y[1:7, :]]
        w = [fill(0.05, 20); fill(0.1, 12); ones(7)]
        a = POR.tyler_steps(X, aweights(w), nothing, nothing, 1000)
        b = POR.tyler_steps(X[[1; 21; 33:39], :], aweights([1; 1.2; ones(7)]), nothing,
                            nothing, 1000)
        @test a[3] && b[3] && isapprox(a[2], b[2]; rtol = 1e-6)
        a = POR.tyler_steps([zeros(20, 2); Y], aweights([zeros(20); ones(16)]), nothing,
                            nothing, 1000)
        @test a[2] ≈ POR.tyler_steps(Y, nothing, nothing, nothing, 1000)[2] rtol = 1e-6
        # The sum of small integers does not overflow, and the weights keep their median.
        X = [repeat([0.1 0.2], 20); Y]
        a = POR.tyler_steps(X, fweights([fill(Int8(9), 20); fill(Int8(40), 16)]), nothing,
                            nothing, 1000)
        b = POR.tyler_steps(X, fweights([fill(9, 20); fill(40, 16)]), nothing, nothing,
                            1000)
        @test a[2] == b[2]
        @test POR.merged_weights(nothing, [2, 1]) isa FrequencyWeights
        @test POR.merged_weights(fweights([1, 1]), [2, 1]) isa FrequencyWeights
        @test POR.merged_weights(aweights([1, 1]), [2, 1]) isa Weights
        # Exactly half of the observations are no majority, and one observation is none.
        @test POR.majority_row([1 2; 1 2; 3 4], 0) in (1, 2)
        @test isnothing(POR.majority_row([1 2; 1 2; 3 4; 5 6], 0))
        @test isnothing(POR.majority_row([1 2], 0))
        # An observation that differs in the last asset alone, and an outlier of any size.
        X = [1.0 2; 1 2; 1 2+1e-15; 1e200 0; 3 4]
        @test isnothing(POR.majority_row(X, 0))
        tol = POR.rounding_share(X)
        @test tol == 7 * eps()
        @test POR.same_rows(X, 1, tol) == [1, 1, 1, 0, 0]
        @test POR.merge_majority(X, X, tol)[1:3, :] ==
              repeat(X[POR.majority_row(X, tol), :]', 3)
        # A window with no such run, and a cluster with a scale of its own, stay as they are.
        @test POR.merge_majority(Y, Y, POR.rounding_share(Y)) === Y
        X = [0.1 .+ 1e-12 .* randn(r, 30, 2); Y]
        @test POR.merge_majority(X, X, tol) === X
        # In a function, because a global value has a box.
        spent(X, tol) = @allocated POR.merge_majority(X, X, tol)
        spent(X, tol)
        @test iszero(spent(X, tol))
    end
    @testset "A shrunk joint location on an observation is that observation (#3051)" begin
        # Half of the observations are equal, and they hold less than half of the weight. The
        # pilot centre is then off them, and the location on them. Their weights in the result
        # were up to `1e35`.
        w = aweights([fill(0.5, 20); ones(19)])
        for seed in (6, 14, 20, 21), alg in (tn, pn)
            r = StableRNG(seed)
            x = 0.2 .* randn(r, 1, 3)
            X = [repeat(x, 20); randn(r, 19, 3) .+ 0.3]
            shr = TylerShrinkage(; form = alg, intensity = 0.5)
            res = StatsAPI.fit(TylerCovariance(; w, shr), X)
            @test res.mu == vec(x)
            @test all(iszero, res.w[1:20]) && all(>(0), res.w[21:39])
        end
        W = [1.0 2; 3 4]
        X = 2 .* W .+ 1
        root = Matrix(2.0I, 2, 2)
        @test POR.data_location(X, W, ones(2), root, [3.0, 4]) == [7, 9]
        @test POR.data_location(X, W, ones(2), root, [3.0, 5]) == [7, 11]
    end
    @testset "Two heavy observations with the joint location (#3051)" begin
        Y = randn(StableRNG(1), 19, 5)
        X = [z(5); Y]
        # The second one stays in the fit, whose others need W' > 5 w. Three admits a shape.
        w = fweights([10; 3; ones(Int, 18)])
        res = StatsAPI.fit(TylerCovariance(; w), X)
        @test norm(res.mu) < 1e-6
        @test res.sigma ≈ cov(TylerCovariance(), [zeros(9, 5); X; Y[[1, 1], :]]) rtol = 1e-6
        # Five does not, at any location.
        @test_throws SingularFitError cov(TylerCovariance(;
                                                          w = fweights([10; 5;
                                                                        ones(Int, 18)])), X)
    end
    @testset "Equal observations count as one in stalled iterations (#3051)" begin
        X = [1.0 0; 2 0; 1 0; 1 0; 2 0; 3 0]
        @test POR.run_weights(X, ones(6)) == [3, 2, 0, 0, 0, 1]
        @test POR.run_weights(X, [0, 1, 2, 1, 0, 1]) == [0, 1, 3, 0, 0, 1]
        @test POR.run_weights(X, fill(0x80, 6)) == [384, 256, 0, 0, 0, 128]
        # `-0.0` equals `0.0`, and `isequal` and `hash` tell them apart.
        @test POR.run_weights([0.0 1; -0.0 1; 2 -0.0; 2 0.0], ones(4)) == [2, 0, 2, 0]
        # A heavy run that the others do not hold in balance raises, as its weight does. The
        # iterations stop off the observations, and the fit returned that iterate.
        Y = randn(StableRNG(1), 19, 5)
        ce = TylerCovariance(; max_iters = 3)
        @test_throws SingularFitError cov(ce, [fill(10.0, 6, 5); Y])
        # Three equal rows of 22 are light enough, so the fit warns of its iterations.
        @test isposdef(@test_logs (:warn,) match_mode = :any cov(ce, [fill(10.0, 3, 5); Y]))
        # Iterations that converge do not search for equal rows.
        Yr = [Y[[1, 1, 1, 1], :]; Y[2:19, :]]
        d2 = vec(sum(abs2, Yr; dims = 2))
        I5 = Matrix(1.0I, 5, 5)
        fit(done) = POR.vertex_fit(Yr, zeros(5), I5, d2, ones(22), median(d2), nothing,
                                   1000, done)
        @test fit(true) == (zeros(5), I5, true)
        @test isnothing(fit(false))
    end
    @testset "A heavy observation in exact balance (#3051)" begin
        # The unit directions of a regular simplex sum to zero. With the sign of the last one
        # changed, they sum to the length two, the weight of the observation at the centre.
        s2 = [1 0; -0.5 sqrt(0.75); 0.5 sqrt(0.75)]
        s3 = [1 1 1; 1 -1 -1; -1 1 -1; 1 1 -1] ./ sqrt(3)
        for S in (s2, s3), seed in 1:20
            r = StableRNG(seed)
            p = size(S, 2)
            @test norm(sum(S; dims = 1)) ≈ 2
            A = I + 0.5 * randn(r, p, p)
            X = [z(p); (0.5 .+ rand(r, p + 1)) .* S * A]
            run = [true; falses(p + 1)]
            fit = POR.run_fit(X, zeros(p), [2; ones(p + 1)], run, nothing, 1000)
            @test !isnothing(fit)
            @test fit[2] ./ tr(fit[2]) ≈ A' * A ./ tr(A' * A) rtol = 1e-5
            @test isnothing(POR.run_fit(X, zeros(p), [1.999; ones(p + 1)], run, nothing,
                                        1000))
        end
    end
    @testset "The cause of the weights names a fixed centre (#3051)" begin
        # W = 4.05 is above 4 w_max, so a centre off the observations admits a shape.
        X = randn(StableRNG(3), 6, 4)
        w = aweights([1, 1, 1, 0.35, 0.35, 0.35])
        @test_throws "a fixed centre with `me` when W is above p w_max" cov(TylerCovariance(;
                                                                                            w),
                                                                            X)
        @test isposdef(cov(TylerCovariance(; w, me = MedianExpectedReturns()), X))
    end
    @testset "Half of the weight at the centre gives no scale" begin
        Y = randn(rng, 19, 5)
        for (X, w) in
            (([z(5); Y], fweights([20; ones(Int, 19)])), ([zeros(20, 5); Y], nothing))
            @test_throws "the scale of the Tyler covariance is zero" cov(TylerCovariance(;
                                                                                         w),
                                                                         X; mean = z(5))
            # A variance estimator gives the scale.
            @test isposdef(cov(TylerCovariance(; w, ve = SimpleVariance()), X; mean = z(5)))
        end
    end
    @testset "A gross outlier does not set the rounding error of the scale (#3051)" begin
        # The size of the outlier once gave the rounding error of every observation.
        for (T, big) in
            ((Float32, 1.0f5), (Float32, 1.0f8), (Float64, 1e14), (Float64, 1e20)),
            me in (nothing, MedianExpectedReturns())

            X = T(0.01) .* randn(StableRNG(1), T, 250, 2)
            ce = TylerCovariance(; me)
            X[17, 1] = 1000
            ref = cov(ce, X)
            X[17, 1] = big
            @test isapprox(cov(ce, X), ref; rtol = 1e-3)
        end
    end
    @testset "A fit that did not converge warns near an observation (#3051)" begin
        # Within five iterations of `Float32`, an observation lies near many locations of a
        # long window. The fit then raised, and it only had not converged. On seed 38, with
        # five iterations, the iterate had not settled after as many iterations again.
        for s in 1:40
            X = randn(StableRNG(s), Float32, 1000, 2)
            S64 = cov(TylerCovariance(), Float64.(X))
            for (iters, rtol) in ((3, 0.05), (5, 0.03))
                S = with_logger(() -> cov(TylerCovariance(; max_iters = iters), X),
                                NullLogger())
                @test isposdef(S) && isapprox(S, S64; rtol)
            end
        end
        # The end of the settled iterate states which case it is. A location off the
        # observations gives the last iterate and `false`. A location that reaches an
        # observation, and that the others do not hold there, gives `nothing`.
        X = randn(StableRNG(38), Float32, 1000, 2)
        mu, V, done = POR.tyler_steps(X, nothing, nothing, nothing, 5)
        @test !done && isposdef(V)
        o = ones(Float32, 1000)
        @test !last(POR.settled_iterate(X, mu, V, o, nothing, 1, false))
        Y = target_coordinates(randn(StableRNG(2), 3, 3) ./ 100)
        reg = POR.ShapeShrinkage(pn, 0.5)
        @test isnothing(POR.settled_iterate(Y, Y[2, :], Matrix(1.0I, 3, 3), ones(3), reg,
                                            1000, false))
        X = randn(StableRNG(1), Float32, 1000, 2)
        @test_logs (:warn,) match_mode = :any cov(TylerCovariance(; max_iters = 5), X)
    end
    # A window on which the second asset has no return on `m` days, and no asset has one on
    # the next day.
    function still(r, T, n, m)
        days = randn(r, T, n, 2) ./ 100
        days[1:m, 2] .= 0
        days[m + 1, :] .= 0
        return days
    end
    @testset "A line that holds too many observations admits no fit (#3051)" begin
        # The volatility of the second asset goes to zero. Without the test of the flat, the
        # first four windows gave a warning, or none, and a volatility below 5e-5. The last
        # two gave no message, with the location on the row of zeros.
        for (seed, n, m) in
            ((2, 30, 16), (3, 30, 16), (1, 60, 30), (3, 60, 30), (8, 30, 15), (20, 30, 15))
            X = still(StableRNG(seed), Float64, n, m)
            @test_throws SingularFitError cov(TylerCovariance(), X)
        end
        # Three such days fewer admit a fit.
        X = still(StableRNG(2), Float64, 30, 13)
        @test isposdef(cov(TylerCovariance(), X))
    end
    # A window on which only the first asset moves on `m` days.
    function one_moves(r, T, n, p, m)
        days = randn(r, T, n, p) ./ 100
        days[1:m, 2:end] .= 0
        return days
    end
    @testset "A line with less than half of the observations collapses the shape (#3051)" begin
        # The line holds more than its share `1/p`. The shape left out the observations of the
        # line nearest to the location, until the line held its share. The fit then gave a
        # volatility up to 1e5 for returns of 1 %, with no message.
        ce = TylerCovariance()
        for (p, m, seeds) in ((3, 24, (2, 9, 12, 20)), (5, 18, (6, 13, 15, 20))),
            seed in seeds, T in (Float64, Float32)

            X = one_moves(StableRNG(seed), T, 60, p, m)
            @test_throws SingularFitError cov(ce, X)
        end
        # With this weight on the line a fit can still exist, and the location is off the line.
        X = one_moves(StableRNG(18), Float64, 60, 3, 24)
        @test cov(ce, Float32.(X)) ≈ cov(ce, X) rtol = 0.03
        # Below the share, the fit exists.
        @test isposdef(cov(ce, one_moves(StableRNG(2), Float64, 60, 3, 15)))
    end
    @testset "The unit of an asset moves the shape by that unit alone (#3051)" begin
        ce = TylerCovariance()
        function in_unit(X, j, u)
            Y = copy(X)
            Y[:, j] .*= u
            return Y
        end
        # The line holds more than its share. In the coordinates of the data, the second asset
        # hid the rows that the shape left out. The volatility was 727 times the one of an asset.
        X = Float32.(in_unit(one_moves(StableRNG(33), Float64, 60, 5, 18), 2, 1000))
        @test_throws SingularFitError cov(ce, X)
        # The line holds less than its share. Different rows near the location read as one, and
        # the fit raised.
        for (seed, n, p, m, j, u) in
            ((192, 40, 5, 6, 1, 1.0f-3), (4, 60, 3, 18, 1, 1.0f-3),
             (7, 60, 5, 10, 2, 1.0f3), (19, 60, 5, 10, 1, 1.0f-3))
            X = one_moves(StableRNG(seed), Float32, n, p, m)
            v = ones(Float32, p)
            v[j] = u
            @test cov(ce, in_unit(X, j, u)) ≈ v .* cov(ce, X) .* transpose(v) rtol = 1e-3
        end
        # The runs of two different rows near the location.
        X = [0.0 0; 1e-3 0; 1e3 1; -2e3 1; 1e3 -2; 3e3 2]
        for u in (1, 1e9)
            Y = in_unit(X, 2, u)
            runs = POR.near_runs(Y, Y[1, :], [0.0, 1, 9, 9, 9, 9], ones(6),
                                 [true; true; falses(4)])
            @test last.(runs) == [1:6 .== 1, 1:6 .== 2]
            @test POR.unit_free_distances(Y, Y[1, :])[1] ≈
                  POR.unit_free_distances(X, X[1, :])[1]
        end
        # Two rows that differ by less than the resolution are one run. A location at them stays,
        # and one away from them goes to the first row.
        X[2, 1] = 1e-6
        for u in (1, 1e9), (mu, loc) in (([5e-7, 0], [5e-7, 0]), ([1e-2, 0], [0, 0]))
            runs = POR.near_runs(in_unit(X, 2, u), mu, [0.0, 1, 9, 9, 9, 9], ones(6),
                                 [true; true; falses(4)])
            @test runs == [(loc, 1:6 .<= 2)]
        end
        # An asset that never leaves the location has the size one.
        d2, s = POR.unit_free_distances([1.0 2; 1 4; 1 6], [1.0, 2])
        @test d2 == [0, 1, 4]
        @test s == [1, 2]
        # Iterations that `max_iters` cuts short read the same rows near the location in each unit.
        X = still(StableRNG(4), Float32, 60, 36)
        for u in (1.0f0, 1.0f3)
            @test_throws SingularFitError cov(TylerCovariance(; max_iters = 5),
                                              in_unit(X, 2, u))
        end
        # The error names the field, because more iterations can find a fit.
        cause = r"raise the field `max_iters` of `TylerCovariance`.*got 5"
        @test_throws cause cov(TylerCovariance(; max_iters = 5), X)
        # Iterations that end at a singular shape have no fit.
        @test isnothing(POR.stalled_steps(X, X[1, :], [1.0 0; 0 0], nothing, ones(60),
                                          nothing, 1))
        # The iterations stall, and the shape collapses on the line. Only the metric of the last
        # shape reads a row near the location there.
        for (seed, u) in ((2, 1e4), (3, 1e4), (12, 1))
            X = in_unit(one_moves(StableRNG(seed), Float64, 60, 5, 18), 2, u)
            @test_throws SingularFitError cov(ce, X)
        end
        # About a fixed centre, two of the five rows read as at the centre.
        X = in_unit(Float32[0 1 0; 0 0.5 1; 1 0.2 -0.4; -0.7 1 0.6; 0.8 -0.5 1], 1, 1.0f4)
        c, V = zeros(Float32, 3), Matrix{Float32}(I, 3, 3)
        @test POR.stalled_steps(X, c, V, c, ones(Float32, 5), nothing, 1) == (c, V, false)
    end
    @testset "The shape leaves out the observations at the location alone (#3051)" begin
        # The metric of the shape reads the second row as at the location. In the units of the
        # assets, it is away from the location.
        X = [0.0 0; 0.01 0; 1 0; 0 1; 0 -1; 0.5 1]
        d2(V) = POR.squared_distances(X, zeros(2), cholesky(V))
        flat = [1.0 0; 0 1e-14]
        @test POR.drops_away_row(X, zeros(2), d2(flat), ones(6))
        @test !POR.drops_away_row(X, zeros(2), d2(flat), [1, 0, 1, 1, 1, 1])
        @test !POR.drops_away_row(X, zeros(2), d2([1.0 0; 0 1]), ones(6))
        # The shape about a run reads no observation of the run. The second row is near the
        # first one, and its direction moved the shape by up to 9 %.
        for seed in (17, 28, 38, 52)
            X = randn(StableRNG(seed), 30, 2)
            X[1:2, :] .= [0 0; 1e-5 0]
            run = [true; true; falses(28)]
            fit = POR.run_fit(X, zeros(2), ones(30), run, nothing, 1000)
            @test fit[2] ≈ POR.tyler_steps(X[3:30, :], nothing, zeros(2), nothing, 1000)[2] rtol = 1e-6
        end
    end
    @testset "The part of a flat in the shape (#3051)" begin
        I2, o, z2 = Matrix(1.0I, 2, 2), ones(7), zeros(2)
        function collapses(X, mu, V, wt, reg = nothing; fixed = false)
            chol = POR.scatter_cholesky(V, size(X, 1))
            return POR.flat_collapses(reg, X, mu, chol, POR.squared_distances(X, mu, chol),
                                      wt, fixed)
        end
        # Three of the six observations away from the location lie on the first axis. With the
        # location on it, that is the share 1/2 = 1/p, where the shape is not unique.
        X = [0.0 0; 1 0; -1 0; 2 0; 0 1; 1 -1; 0 3]
        @test collapses(X, z2, I2, o)
        @test collapses(X, z2, [1 0.05; 0.05 0.01], o)
        @test !collapses(X, z2, I2, [1, 1, 1, 0.9, 1, 1, 1])
        # Off the axis, the same weight gives a smaller part.
        @test !collapses(X, [0, 0.5], I2, o)
        # Four of seven need `1 - rho` below 7/8 in the penalised form.
        heavy = [1.0, 1, 1, 2, 1, 1, 1]
        for (alg, rho, flag, factor) in
            ((pn, 0.1, true, 1 / 0.9), (pn, 0.2, false, 1.25), (tn, 0.0, true, 1),
             (tn, 0.1, false, Inf))
            reg = POR.ShapeShrinkage(alg, rho)
            @test collapses(X, z2, I2, heavy, reg) == flag
            @test POR.flat_share_factor(reg) ≈ factor
        end
        # A plane of three assets with five of the seven others, and with three of the five.
        Z = [0.0 0 0; 1 0 0; 0 1 0; 1 1 0; -1 1 0; 2 -1 0; 0 0 1; 1 0 -1]
        I3 = Matrix(1.0I, 3, 3)
        @test collapses(Z, zeros(3), I3, ones(8))
        @test !collapses(Z[[1, 2, 3, 4, 7, 8], :], zeros(3), I3, ones(6))
        # Four of seven lie on the first axis, and the location on it leaves its own row out.
        # The location is then the first point of the line. The two nearest observations give
        # another line, which holds little weight.
        Y = [0.0 0; 0.3 0; 0 0.5; 2 0; 3 0; -4 0; 1 1; 0.5 -1]
        away = [0.0; ones(7)]
        @test collapses(Y, z2, I2, away; fixed = true)
        @test !collapses(Y, z2, I2, away)
        # Equal observations and one asset have no flat.
        @test !collapses(ones(5, 2), z2, I2, ones(5))
        @test !collapses([0.0; 1; 2;;], [0.0], [1.0;;], ones(3))
        # A line with 17 of 30 observations and a location off it. The share is above 1/2,
        # and the fit exists. A test of the weight alone refuses it.
        for seed in 1:4
            r = StableRNG(seed)
            Y = zeros(30, 2)
            Y[1:17, 1] = [isodd(i) ? 1.0 : -1.0 for i in 1:17] + randn(r, 17) ./ 10
            Y[18:30, :] = [randn(r, 13) -10 .- randn(r, 13)] ./ 10
            mu, V, done = POR.tyler_steps(Y, nothing, nothing, nothing, 1000)
            @test done && mu[2] < -0.5
            @test !collapses(Y, mu, V, ones(30))
            @test collapses(Y, Y[1, :], V, ones(30))
            @test isposdef(cov(TylerCovariance(), Y))
        end
    end
    @testset "Float32 goes on with the shape about an observation (#3051)" begin
        # The variance of an asset with many days of no return was 12 % to 350 % away from the
        # one of `Float64`, because the shape stopped at a small step relative to its norm.
        for (seed, n, m) in
            ((1, 60, 29), (3, 60, 29), (8, 60, 29), (6, 60, 28), (12, 60, 28), (4, 30, 14))
            X = still(StableRNG(seed), Float32, n, m)
            S = cov(TylerCovariance(), X)
            @test S[2, 2] ≈ cov(TylerCovariance(), Float64.(X))[2, 2] rtol = 0.02
        end
    end
    @testset "The first refusal names both bounds" begin
        ce(r) = TylerCovariance(; w = pweights([10.0; ones(4)]),
                                shr = TylerShrinkage(; form = pn, intensity = r))
        X = randn(rng, 5, 5)
        err = try
            cov(ce(0.15), X; mean = z(5))
        catch e
            e
        end
        @test err isa DomainError
        @test occursin(r"above 0\.(2|19999)\d* about every fixed centre", err.msg)
        @test occursin("With no observation at the centre, it is 0.72 or more", err.msg)
        @test_throws SingularFitError cov(ce(0.3), X; mean = z(5))
        @test isposdef(cov(ce(0.75), X; mean = z(5)))
    end
    @testset "The rules of the intensity give the intensity of the sample without the row" begin
        Y = randn(rng, 19, 5) * (I + 0.4 * randn(rng, 5, 5))
        X = [z(5); Y]
        rules = (SphericityIntensity(), OracleIntensity(), AsymptoticIntensity(),
                 ConditionNumberIntensity(; max_cond = 3))
        for w in (nothing, pweights([10.0; ones(19)]), fweights([10; ones(Int, 19)]),
                  aweights([10.0; ones(19)])), rule in rules, alg in (pn, tn),
            centre in (zeros(5), nothing)

            wy = isnothing(w) ? nothing : w[2:20]
            rho = POR.tyler_intensity(rule, alg, X, w, centre, TYC)
            @test 0 < rho < 1
            @test rho ≈ POR.tyler_intensity(rule, alg, Y, wy, centre, TYC) rtol = 1e-8
        end
        for fixed in (true, false)
            # The median of the columns is the row at zero in both samples.
            # One asset of a large variance keeps the sphericity above one.
            Ys = (fixed ? Y : [Y; -Y]) .* [6 1 1 1 1]
            c = fixed ? zeros(0, 5) : z(5)
            r = POR.mcd_intensity(SphericityIntensity(), [zeros(3, 5); Ys], 1:12, 1.0,
                                  fixed)
            @test r < 1
            # About a fixed centre, the subset holds nine rows with a direction. The mean of a
            # subset is not on its rows, so the other subset counts each row.
            idx = fixed ? (1:9) : (1:12)
            @test r ≈ POR.mcd_intensity(SphericityIntensity(), [c; Ys], idx, 1.0, fixed)
        end
        @test isone(POR.mcd_intensity(SphericityIntensity(), [zeros(8, 5); Y], 1:8, 1.0,
                                      true))
        count_of(W, w) = POR.away_observation_count(W, w,
                                                    POR.observation_weight_vector(W, w))
        @test count_of(X, nothing) === 19
        @test count_of(Y, nothing) === 19
        @test count_of(X, fweights([10; fill(2, 19)])) === 38
        @test count_of(X, pweights([10.0; ones(19)])) ≈ 19
        @test count_of(Y, pweights([10.0; ones(18)])) ≈ 28^2 / 118
        # One observation away from the centre has one direction. Its sphericity is the
        # number of assets for each count, and the intensity is the limit of the formula.
        X1 = [z(4); randn(rng, 1, 4)]
        @test POR.sphericity(POR.spatial_sign_scatter(X1, ones(2)), 1) == 4
        @test POR.sphericity(POR.spatial_sign_scatter(X1, ones(2)), 1.5) ≈ 4
        rho = POR.tyler_intensity(SphericityIntensity(), tn, X1, nothing, zeros(4), TYC)
        @test rho ≈ 2 * (4 - 1) / (3 * 4)
    end
end
@testset "Large integer weights in the Tyler shrinkage (#3052)" begin
    pn, tn = PenalisedShrinkage(), TraceNormalisedShrinkage()
    b = rand(StableRNG(3052), 1:20, 40)
    # The product of 60 assets and a weight near 2e17 leaves `Int64`. A sum of weights of a
    # narrower type leaves that type much earlier.
    large = (b .* 10^16, UInt64.(b .* 10^16), Int32.(b .* 10^8), UInt8.(b .* 12))
    W = randn(StableRNG(3052), 40, 60)
    # Twenty equal rows hold about half of the weight on one line.
    L = randn(StableRNG(3053), 40, 5)
    L[1:20, :] .= L[1:1, :]
    @testset "the bounds" begin
        for v in large, off in (true, false, nothing)
            f = float.(v)
            @test POR.tyler_intensity_bound(v, 60, off) ≈
                  POR.tyler_intensity_bound(f, 60, off)
            @test POR.least_intensity_bound(v, 60, off) ≈
                  POR.least_intensity_bound(f, 60, off)
            @test POR.least_intensity_bound(v, 5, off) ≈
                  POR.least_intensity_bound(f, 5, off)
            @test POR.tyler_intensity_bound(W, v, off) ≈
                  POR.tyler_intensity_bound(W, f, off)
        end
        for v in large
            f = float.(v)
            @test POR.line_intensity_bound(W, v) ≈ POR.line_intensity_bound(W, f)
            @test POR.line_intensity_bound(L, v) ≈ POR.line_intensity_bound(L, f) > 0
            for test in (LineShareTest(), SubspaceShareTest()), X in (W, L)
                @test POR.subspace_intensity_bound(test, X, v, true, 0.0) ≈
                      POR.subspace_intensity_bound(test, X, f, true, 0.0)
            end
        end
        # The arithmetic of the issue: 40 equal weights of 1000 assets.
        @test POR.tyler_intensity_bound(fill(2 * 10^16, 40), 1000) ≈ 0.96
        # Weights of the scale of a count, and weights in floating point, keep their bits.
        for v in (b, b ./ 7, Float32.(b))
            @test POR.tyler_intensity_bound(v, 60) ===
                  one(eltype(v)) - sum(v) / (60 * maximum(v))
        end
    end
    @testset "a shape with no shrinkage" begin
        d2 = ones(40)
        for v in (large..., fill(0xc8, 40))
            @test POR.away_shape_exists(d2, v, 1.0, 5) ===
                  POR.away_shape_exists(d2, float.(v), 1.0, 5) ===
                  true
        end
        # One weight of 4e18 holds almost all of the total. Five times that weight wraps to
        # 1.6e18, below the total.
        v = [4 * 10^18; fill(10^10, 9)]
        @test !POR.away_shape_exists(ones(10), v, 1.0, 5)
        X = randn(StableRNG(1), 10, 5)
        for (w, z) in ((fweights(v), X[1:1, :] .- 1), (aweights(v), zeros(1, 5)))
            @test_throws SingularFitError cov(TylerCovariance(; w), X; mean = z)
        end
        # The cause names the exact product.
        v = [2 .^ (0:9)...] .* 10^15 .* 8
        msg = POR.fit_rows_message(TylerCovariance(; w = fweights(v)), X)
        @test occursin("p w_max = $(5 * big(maximum(v)))", msg)
    end
    @testset "the intensity of the oracle" begin
        for alg in (tn, pn), v in large
            rho = POR.tyler_intensity(OracleIntensity(), alg, W, fweights(v), nothing, TYC)
            ref = POR.tyler_intensity(OracleIntensity(), alg, W, fweights(float.(v)),
                                      nothing, TYC)
            @test 0 < rho < 1
            @test rho ≈ ref
        end
        # The formula of the ordinary weights keeps its bits.
        t = sum(abs2, POR.spatial_sign_scatter(W, b))
        n, p = sum(b), 60
        @test POR.tyler_intensity(OracleIntensity(), tn, W, fweights(b), nothing, TYC) ===
              (p^2 + (1 - 2 / p) * t) /
              (p^2 - n * p - 2 * n + (n + 1 + 2 * (n - 1) / p) * t)
    end
    @testset "a fit" begin
        X = randn(StableRNG(3054), 40, 4)
        for shr in (nothing, TylerShrinkage(; form = pn), TylerShrinkage()), v in large
            ce(w) = TylerCovariance(; shr, me = MedianExpectedReturns(), w)
            @test cov(ce(aweights(v)), X) ≈ cov(ce(aweights(float.(v))), X)
        end
    end
end
