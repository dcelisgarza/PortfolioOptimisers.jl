#=
The tests of the weight of a subspace about a fixed centre of a `TylerCovariance` (#2722):
`LineShareTest` and `SubspaceShareTest`.

The exact test is checked against an enumeration of the subspaces of small integer data. The
fits check that a window whose shape does not exist raises, that the intensity above the exact
bound fits, and that the default keeps its answers.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, LinearAlgebra, StableRNGs, Random

const POR = PortfolioOptimisers
const StatsAPI = PortfolioOptimisers.StatsAPI

unit_rows(Y) = Y ./ sqrt.(sum(abs2, Y; dims = 2))
# The largest weight over the dimension of a proper subspace, over the span of each set of
# independent rows.
function enumerated_share(Y, v)
    n, p = size(Y)
    best = 0.0
    for m in 1:(2 ^ n - 1)
        S = [i for i in 1:n if isodd(m >> (i - 1))]
        if length(S) >= p || rank(Y[S, :]; rtol = 1e-8) < length(S)
            continue
        end
        N = nullspace(Y[S, :]; rtol = 1e-8)
        best = max(best, sum(v[i] for i in 1:n if norm(Y[i:i, :] * N) < 1e-7) / length(S))
    end
    return best
end

@testset "The weight of a subspace about a fixed centre of Tyler (#2722)" begin
    med = MedianExpectedReturns()
    pen(r, test, me = med) = TylerCovariance(; me = me, share_test = test,
                                             shr = TylerShrinkage(;
                                                                  form = PenalisedShrinkage(),
                                                                  intensity = r))
    @testset "The exact test agrees with an enumeration of the subspaces" begin
        rng = StableRNG(5)
        # Small integers give many lines, planes and subspaces with exactly their share.
        wrong, equal, refused = 0, 0, 0
        for rep in 1:400
            n, p = rand(rng, 2:8), rand(rng, 2:4)
            Y = float.(rand(rng, -1:1, n, p))
            if any(iszero, eachrow(Y))
                continue
            end
            Y = unit_rows(Y)
            v = isodd(rep) ? ones(n) : float.(rand(rng, 1:4, n))
            exact = enumerated_share(Y, v)
            for rho in (0.0, 0.1, 0.35, 0.7)
                lim = sum(v) / (p * (1 - rho))
                d, proper = POR.largest_subspace_share(Y, v, lim)
                no_shape = proper && d >= lim * (1 - 1e-9)
                wrong += no_shape != (exact >= lim * (1 - 1e-9))
                wrong += no_shape && !isapprox(d, exact; rtol = 1e-7)
                equal += isapprox(exact, lim; rtol = 1e-9)
                refused += no_shape
            end
        end
        @test iszero(wrong)
        # The sample holds both answers, and subspaces with exactly their share.
        @test equal > 10
        @test 50 < refused < 1500
    end
    @testset "A subspace with exactly its share on a longer window" begin
        # Each block of `p` rows has one weight, and `k` of its rows lie in a subspace of the
        # dimension `k`. The subspace thus holds exactly `k / p` of the weight.
        rng = StableRNG(17)
        for (p, m) in ((6, 12), (10, 12), (20, 6)), k in (1, p ÷ 2, p - 1),
            equal in (true, false)

            n = m * p
            v = repeat(equal ? ones(m) : float.(rand(rng, 1:4, m)); inner = p)
            inside = repeat(1:p; outer = m) .<= k
            Y = randn(rng, n, p)
            Y[inside, :] = randn(rng, k * m, k) * randn(rng, k, p)
            ord = randperm(rng, n)
            Y, v, inside = Y[ord, :], v[ord], inside[ord]
            lo = POR.subspace_intensity_bound(SubspaceShareTest(), Y, v, true, 0.0)
            @test lo ≈ 0 atol = 1e-7
            @test lo >= 0
            # One row out of the subspace leaves it below its share, and the shape exists.
            Y[findfirst(inside), :] = randn(rng, p)
            @test POR.subspace_intensity_bound(SubspaceShareTest(), Y, v, true, 0.0) < 0
        end
    end
    @testset "The bound is the exact one when the span refuses the intensity too" begin
        # The span has three of four dimensions, a bound of 1/4. The plane of the rows 2, 3 and
        # 4 holds 8 of 10, a bound of 1 - 10 / (4 * 4).
        W = [0.0 0 -1 0; 0 -1 0 0; 0 1 0 -2; 0 0 0 1]
        v = [2.0, 3, 2, 3]
        @test POR.tyler_intensity_bound(W, v) ≈ 1 / 4
        for rho in (0.0, 0.2, 0.3)
            @test POR.subspace_intensity_bound(SubspaceShareTest(), W, v, true, rho) ≈ 3 / 8
        end
        @test POR.subspace_intensity_bound(SubspaceShareTest(), W, v, true, 0.4) < 0.4
    end
    @testset "Equal rows with more observations than assets" begin
        X = randn(StableRNG(3), 30, 20) ./ 100
        X[[5, 12, 20], :] .= 0
        # The line holds 3 of 30, and its share is 1.5. The exact bound is 1 - 30 / 60.
        for test in (LineShareTest(), SubspaceShareTest())
            @test_throws "holds its share" cov(TylerCovariance(; me = med,
                                                               share_test = test), X)
            @test_throws SingularFitError cov(TylerCovariance(; me = med,
                                                              share_test = test), X)
            @test_throws "an intensity above 0.5" cov(pen(0.3, test), X)
            @test_throws SingularFitError cov(pen(0.499, test), X)
            r = @test_logs StatsAPI.fit(pen(0.6, test), X)
            @test r.intensity == 0.6
            @test r.sigma == StatsAPI.fit(pen(0.6, nothing), X).sigma
        end
        # The trace-normalised shape exists at every intensity above zero.
        tn(r) = TylerCovariance(; me = med, share_test = SubspaceShareTest(),
                                shr = TylerShrinkage(; intensity = r))
        @test isposdef(cov(tn(0.1), X))
        @test_throws SingularFitError cov(tn(0.0), X)
        # The default reads no value of the data here, so it does not refuse.
        @test POR.tyler_intensity_bound(X, ones(30)) < 0
        # The sample mean lies in the hull. Equal rows lie on one line about it too.
        for test in (LineShareTest(), SubspaceShareTest())
            @test_throws SingularFitError cov(TylerCovariance(;
                                                              me = SimpleExpectedReturns(),
                                                              share_test = test), X)
        end
    end
    @testset "A subspace that is not a line" begin
        # 25 of 60 observations span three of eight dimensions, whose share is 22.5.
        rng = StableRNG(11)
        W = randn(rng, 60, 8)
        W[1:25, :] .= randn(rng, 25, 3) * randn(rng, 3, 8)
        wt = ones(60)
        lo = 1 - 60 * 3 / (8 * 25)
        bound(test, rho) = POR.subspace_intensity_bound(test, W, wt, true, rho)
        @test bound(SubspaceShareTest(), 0.0) ≈ lo
        @test bound(SubspaceShareTest(), lo - 1e-3) ≈ lo
        @test bound(SubspaceShareTest(), lo + 1e-3) < lo + 1e-3
        @test bound(LineShareTest(), 0.0) < 0
        # The scale of an observation, and one at the centre, do not enter the bound.
        Ws = [W .* exp.(randn(rng, 60)); zeros(1, 8)]
        @test POR.subspace_intensity_bound(SubspaceShareTest(), Ws, ones(61), true, 0.0) ≈
              lo
        zc = TylerCovariance(; share_test = SubspaceShareTest())
        @test_throws SingularFitError cov(zc, W; mean = 0)
        @test isposdef(cov(zc, randn(rng, 60, 8); mean = 0))
        # The weights of the observations enter the share: half of the weight on the 25 rows
        # takes them below it.
        w = StatsBase.Weights([fill(0.5, 25); ones(35)])
        @test isposdef(cov(TylerCovariance(; share_test = SubspaceShareTest(), w = w), W;
                           mean = 0))
        # Every observation at the centre leaves no direction to read.
        @test POR.subspace_intensity_bound(SubspaceShareTest(), zeros(9, 3), ones(9), true,
                                           0.0) == 1
    end
    @testset "A hyperplane of an asset with no return on most days" begin
        X = randn(StableRNG(7), 200, 4) ./ 100
        X[1:160, 4] .= 0
        # The hyperplane holds 160 of 200, and its share is 150.
        @test_throws SingularFitError cov(TylerCovariance(; me = med,
                                                          share_test = SubspaceShareTest()),
                                          X)
        X[1:60, 4] .= randn(StableRNG(8), 60) ./ 100
        @test isposdef(cov(TylerCovariance(; me = med, share_test = SubspaceShareTest()),
                           X))
    end
    @testset "The joint location reads no test" begin
        X = randn(StableRNG(3), 40, 5) ./ 100
        X[1:10, :] .= 0
        for test in (LineShareTest(), SubspaceShareTest())
            @test cov(TylerCovariance(; share_test = test), X) == cov(TylerCovariance(), X)
        end
    end
    @testset "Weights of many sizes" begin
        # The search then meets a basis that adds nothing to the blend, to the rounding.
        # Rows 2 and 3 are equal, so their line holds 110000.
        Y = unit_rows([-2.0 -1; -2 1; -2 1])
        @test POR.largest_subspace_share(Y, [1e-5, 1e5, 1e4], 0.0) === (110000.0, true)
        # Rows 1 and 4 have one direction, so their line holds 10100.
        Y = unit_rows(Float32[0 -2; -2 -2; 1 1; 0 -1])
        d, proper = POR.largest_subspace_share(Y, Float32[100, 0.01, 0.1, 10000], 0.0f0)
        @test d isa Float32
        @test d ≈ 10100
        @test proper
    end
    @testset "The field" begin
        @test isnothing(TylerCovariance().share_test)
        ce = TylerCovariance(; share_test = TimeDependent([nothing, LineShareTest()]))
        @test isa(ce.share_test, TimeDependent)
        @test_throws TypeError TylerCovariance(; share_test = PivotShareTest())
    end
    @testset "The cause of an intensity below its bound, with one bound" begin
        # The second bound is the first one by default. The call is dynamic, because the
        # compiler inlines the method of the default, which then leaves no coverage record.
        cause(rho) = Base.invokelatest(POR.tyler_intensity_message, PenalisedShrinkage(),
                                       rho, 0.2, nothing)
        @test isnothing(cause(0.3))
        @test occursin("above 0.2 on this sample, got 0.1", cause(0.1))
        @test !occursin("With no observation at the centre", cause(0.1))
    end
end
