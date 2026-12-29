#=
`NonlinearShrinkage` and the Observation Law that it reads (#2983).

The reference values come from three sources that do not use the solver:

  - the transform of the weights is held to the eigenvalues of `diag(v) - v v'`;
  - with equal weights, the shrunk value is held to the closed form of Ledoit and Wolf;
  - the quadratic inverse is held to the published equations, written on the inverse eigenvalues;
  - the shrunk matrix is held to the best matrix with the same eigenvectors, on a simulated
    sample whose true covariance is known.

The rest of the file holds the interface: the weights that each covariance estimator gives in a
batch fit and in a fold, and the count that every other denoiser reads.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra

const PO = PortfolioOptimisers

# A denoiser of a user, with the interface that it had before the Observation Law.
struct Ticket2983Ratio <: PO.AbstractDenoiseEstimator
    q::Base.RefValue{Any}
end
function PO.denoise!(dn::Ticket2983Ratio, X::PO.MatNum, q::Number)
    dn.q[] = q
    return X
end
# A denoiser of a user that records the law that it gets.
struct Ticket2983Law <: PO.AbstractDenoiseEstimator
    T::Base.RefValue{Any}
end
function PO.denoise!(dn::Ticket2983Law, X::PO.MatNum, T::PO.Num_VecNum, ::Integer)
    dn.T[] = T
    return X
end
PO.reads_observation_law(::Ticket2983Law) = true
# A matrix processing estimator of a user, which gets the sample and no law.
struct Ticket2983Processing <: PO.AbstractMatrixProcessingEstimator end
# A form of a user that gives each eigenvector the same variance.
struct Ticket2983Flat <: PO.AbstractNonlinearShrinkageAlgorithm end
function PO.shrink_eigenvalues(::Ticket2983Flat, vals::PO.VecNum, law::PO.ShrinkageLaw)
    return fill(oftype(first(vals), sum(law.k .* law.v) + 1), length(vals))
end
# The names in the scope of a file last for the suite, so each one carries the ticket.
function ticket2983_population(N)
    return [fill(1.0, N ÷ 5); fill(3.0, 2 * (N ÷ 5)); fill(10.0, N - 3 * (N ÷ 5))]
end
function ticket2983_sample(rng, tau, v)
    X = randn(rng, length(v), length(tau)) .* transpose(sqrt.(tau))
    X .-= transpose(v) * X
    return Symmetric(transpose(X) * (v .* X))
end
function ticket2983_minimum_variance(U, d, tau)
    x = U * (vec(sum(U; dims = 1)) ./ d)
    x ./= sum(x)
    return sum(tau .* abs2.(x)) * sum(inv, tau)
end
# The formula of Ledoit and Wolf (2022) as they state it, on the inverse eigenvalues: Equations 4.13
# to 4.15 for `p <= n`, 5.1 to 5.3 for `p > n`, and 6.3. It leaves out the scale of Equation 4.16.
function ticket2983_quadratic_inverse(lam, n)
    p = length(lam)
    # Above the number of assets, `n` can be a count that is not a whole number.
    r = p <= n ? p : Int(n)
    c = p / n
    h = min(c^2, inv(c)^2)^0.35 * p^(-0.35)
    y = inv.(lam[(p - r + 1):p])
    d = map(y) do x
        D = abs2.(y .- x) .+ h^2 .* abs2.(y)
        theta = sum(y .* (y .- x) ./ D) / r
        A = theta^2 + (sum(y .* h .* y ./ D) / r)^2
        return if p <= n
            inv((1 - c)^2 * x + 2 * c * (1 - c) * x * theta + c^2 * x * A)
        else
            inv(x * A)
        end
    end
    return [fill(inv((c - 1) * sum(y) / n), p - r); d]
end
# The law that the matrix processing passes to its denoiser.
function ticket2983_seen(ce, X)
    dn = Ticket2983Law(Ref{Any}(nothing))
    cov(PortfolioOptimisersCovariance(; ce = ce,
                                      mp = MatrixProcessing(; pdm = nothing, dn = dn)), X)
    return dn.T[]
end

@testset "Nonlinear shrinkage" begin
    @testset "The transform of the weights is that of the centred sample" begin
        w = 0.8 .^ (0:11)
        v = w ./ sum(w)
        d = eigvals(Symmetric(diagm(v) - v * transpose(v)))[2:end]
        law = PO.shrinkage_law(w, Float64)
        @test PO.law_rows(law) == 11
        @test PO.law_kish(law) ≈ sum(d)^2 / sum(abs2, d) rtol = 1e-10
        for u in (0.7, 25.0, 3.0 + 4.0im, -6.0 + 0.5im)
            f, df = PO.law_transform(law, u)
            @test f ≈ sum(d .* u ./ (1 .+ d .* u)) rtol = 1e-10
            @test df ≈ sum(d ./ (1 .+ d .* u) .^ 2) rtol = 1e-10
        end
        # A count is that number of equal weights, and the scale of the weights has no effect.
        a = PO.shrinkage_law(12, Float64)
        b = PO.shrinkage_law(fill(3.0, 12), Float64)
        @test PO.law_transform(a, 2.0)[1] ≈ PO.law_transform(b, 2.0)[1] rtol = 1e-12
        @test PO.law_kish(a) ≈ 11 rtol = 1e-12
        # No power of a weight leaves the range of `Float32`.
        w = 0.5 .^ (0:80)
        f32 = PO.law_transform(PO.shrinkage_law(w, Float32), 1.0f15)
        f64 = PO.law_transform(PO.shrinkage_law(w, Float64), 1.0e15)
        @test f32[1] ≈ f64[1] rtol = 1e-5
        @test f32[2] ≈ f64[2] rtol = 1e-3
    end
    @testset "The real root ends when the rounding is larger than the tolerance" begin
        # Close to the number of rows, the transform is flat, and `Float32` does not resolve it. An
        # iteration that waits for a small step cycles here.
        T = 20_000
        law = PO.shrinkage_law(0.5 .^ ((0:(T - 1)) ./ (T / 3)), Float32)
        for g in (0.2f0, 0.5f0)
            u = PO.law_real_root(law, T - 1 - g, 1.0f0)
            # The sum of twenty thousand terms rounds by some units in `Float32` when the loop uses
            # no vector instructions, as in a coverage run.
            @test PO.law_transform(law, u)[1] ≈ T - 1 - g rtol = 1e-3
        end
    end
    @testset "Float32 keeps the eigenvalues that it resolves" begin
        # The smallest eigenvalues are below `N * eps` of the largest one, and above `eps`.
        vals = [abs2.((1:299) ./ 299); 60.0]
        d64 = PO.shrink_eigenvalues(ObservationLawShrinkage(), vals,
                                    PO.shrinkage_law(301, Float64))
        d32 = PO.shrink_eigenvalues(ObservationLawShrinkage(), Float32.(vals),
                                    PO.shrinkage_law(301, Float32))
        @test eltype(d32) === Float32
        @test maximum(abs.(d32 ./ d64 .- 1)) < 0.05
    end
    @testset "The number of neighbours bounds the bandwidth from below" begin
        s = collect(1.0:100.0)
        for (k, J) in ((1, 20), (2, 40), (0.5, 10), (100, 100))
            b = PO.shrinkage_bandwidths(s, 1000.0, k)
            @test b ≈ max.(s, J) ./ 20 rtol = 1e-12
        end
        @test NonlinearShrinkage() ===
              NonlinearShrinkage(; form = ObservationLawShrinkage(; neighbours = 1))
        for bad in (0, -1, Inf, NaN)
            @test_throws DomainError ObservationLawShrinkage(; neighbours = bad)
        end
        S = [1.0 0.8 0.1; 0.8 1.0 0.2; 0.1 0.2 1.0]
        @test denoise(NonlinearShrinkage(;
                                         form = ObservationLawShrinkage(; neighbours = 0.1)),
                      S, 20, 3) != denoise(NonlinearShrinkage(), S, 20, 3)
    end
    @testset "The root solves the equation on the branch of the positive axis" begin
        # A step from another start finds a different root when the weights decay fast, so the
        # test follows the branch again in ten thousand short steps.
        law = PO.shrinkage_law(0.7 .^ (0:39), Float64)
        for q in (8.0 + 3.0im, 30.0 + 20.0im)
            u0 = PO.law_real_root(law, 4.0, 1.0)
            @test PO.law_transform(law, u0)[1] ≈ 4.0 rtol = 1e-9
            u = PO.law_branch_root(law, 4.0, u0, q)
            @test imag(u) > 0
            @test PO.law_transform(law, u)[1] ≈ q rtol = 1e-8
            z = complex(u0)
            for t in range(0, 1; length = 10_001)[2:end]
                qt = 4.0 + t * (q - 4.0)
                for _ in 1:4
                    f, df = PO.law_transform(law, z)
                    z -= (f - qt) / df
                end
            end
            @test u ≈ z rtol = 1e-7
        end
    end
    @testset "Equal weights give the closed form of Ledoit and Wolf" begin
        # λ / |1 - (N + M) / n|², with n one less than the rows, and M the smoothed sum. The
        # sample divides by the rows, so the factor `T / n` joins it.
        rng = StableRNG(2983)
        F = eigen(ticket2983_sample(rng, ticket2983_population(30), fill(1 / 90, 90)))
        law = PO.shrinkage_law(90, Float64)
        d = PO.shrink_eigenvalues(ObservationLawShrinkage(), F.values, law)
        s = sqrt.(F.values)
        b = PO.shrinkage_bandwidths(s, PO.law_kish(law), 1)
        x = max.(s, b)
        M = [PO.spectrum_transform(s, b, xi) for xi in x]
        @test d ≈ (90 / 89) .* abs2.(x) ./ abs2.(1 .- (30 .+ M) ./ 89) rtol = 1e-8
    end
    @testset "The shrunk matrix is near to the best one with the same eigenvectors" begin
        rng = StableRNG(29831)
        # The last three pairs are the weak point of a kernel that scales with the eigenvalue: the
        # smallest eigenvalues are near to zero, and their shrunk values must not be.
        for (N, T, hl) in
            ((40, 200, 30), (40, 200, Inf), (60, 40, Inf), (38, 40, Inf), (39, 40, Inf),
             (40, 40, 16))
            tau = ticket2983_population(N)
            w = isinf(hl) ? ones(T) : 0.5 .^ ((0:(T - 1)) ./ hl)
            v = w ./ sum(w)
            law = PO.shrinkage_law(w, Float64)
            loss = zeros(3)
            gmv = zeros(2)
            for _ in 1:40
                F = eigen(ticket2983_sample(rng, tau, v))
                d = PO.shrink_eigenvalues(ObservationLawShrinkage(), F.values, law)
                best = vec(sum(tau .* abs2.(F.vectors); dims = 1))
                loss[1] += sum(abs2, d - best)
                loss[2] += sum(abs2, F.values - best)
                gmv[1] = max(gmv[1], ticket2983_minimum_variance(F.vectors, d, tau))
                gmv[2] = max(gmv[2], ticket2983_minimum_variance(F.vectors, best, tau))
                @test all(>(0), d)
                @test minimum(d) > 0.2
            end
            @test loss[1] < 0.2 * loss[2]
            @test gmv[1] < 2 * gmv[2]
        end
        # An eigenvalue that is near to zero by chance does not take its shrunk value there.
        F = eigen(ticket2983_sample(rng, ticket2983_population(38), fill(1 / 40, 40)))
        law = PO.shrinkage_law(40, Float64)
        a = PO.shrink_eigenvalues(ObservationLawShrinkage(), F.values, law)
        b = PO.shrink_eigenvalues(ObservationLawShrinkage(),
                                  [1e-8 * F.values[1]; F.values[2:end]], law)
        @test b[1] > 0.2 * a[1]
    end
    @testset "The quadratic inverse is the published formula" begin
        alg = QuadraticInverseShrinkage()
        @test alg === QuadraticInverseShrinkage(; bandwidth_exponent = 0.35)
        for bad in (0, -0.1, 0.4, Inf, NaN)
            @test_throws DomainError QuadraticInverseShrinkage(; bandwidth_exponent = bad)
        end
        rng = StableRNG(29837)
        for (N, T) in ((30, 90), (39, 40), (40, 40), (80, 40), (5, 3))
            tau = N >= 10 ? ticket2983_population(N) : collect(1.0:N)
            vals = eigvals(ticket2983_sample(rng, tau, fill(1 / T, T)))
            d = PO.shrink_eigenvalues(alg, vals, PO.shrinkage_law(T, Float64))
            # The centre costs one observation.
            @test d ≈ ticket2983_quadratic_inverse(vals, T - 1) rtol = 1e-9
            @test all(>(0), d)
            # Equal weights are a count, also when the rounding of their count is below it.
            @test PO.shrink_eigenvalues(alg, vals,
                                        PO.shrinkage_law(fill(1 / 3, T), Float64)) ≈ d rtol = 1e-9
        end
        # With weights that differ, a count under the number of assets is cut to a whole number.
        w = 0.8 .^ (0:99)
        law = PO.shrinkage_law(w, Float64)
        vals = eigvals(ticket2983_sample(rng, ticket2983_population(30), w ./ sum(w)))
        @test 8 < PO.law_kish(law) < 9
        @test PO.shrink_eigenvalues(alg, vals, law) ≈ ticket2983_quadratic_inverse(vals, 8) rtol = 1e-9
        # With more observations than assets, the count is not cut.
        w = 0.98 .^ (0:299)
        law = PO.shrinkage_law(w, Float64)
        vals = eigvals(ticket2983_sample(rng, ticket2983_population(30), w ./ sum(w)))
        @test !isinteger(PO.law_kish(law))
        @test PO.shrink_eigenvalues(alg, vals, law) ≈
              ticket2983_quadratic_inverse(vals, PO.law_kish(law)) rtol = 1e-9
        d32 = PO.shrink_eigenvalues(alg, Float32.(vals), PO.shrinkage_law(w, Float32))
        @test eltype(d32) === Float32
        @test d32 ≈ PO.shrink_eigenvalues(alg, vals, law) rtol = 1e-3
        @test PO.shrink_eigenvalues(QuadraticInverseShrinkage(; bandwidth_exponent = 0.2),
                                    vals, law) != PO.shrink_eigenvalues(alg, vals, law)
    end
    @testset "The quadratic inverse of a sample with a rank below both of its sizes" begin
        # Forty assets with a rank of 38 over 500 observations. The rounding of an eigenvalue solver
        # leaves the two zero eigenvalues some units of precision above zero.
        vals = [4 * eps(); 8 * eps(); range(0.5, 1.5; length = 38)]
        d = PO.shrink_eigenvalues(QuadraticInverseShrinkage(), vals,
                                  PO.shrinkage_law(500, Float64))
        # The variance there is zero, so the value is small, and it is far above the rounding.
        @test d[1] == d[2]
        @test 1e-4 < d[1] < 0.1 * d[3]
        # The other directions have the formula of 38 assets, but for the bandwidth, which reads 40.
        @test d[3:end] ≈ ticket2983_quadratic_inverse(vals[3:end], 499) rtol = 0.02
    end
    @testset "The quadratic inverse is better with a very small count" begin
        rng = StableRNG(29838)
        N, T = 60, 300
        tau = ticket2983_population(N)
        w = 0.5 .^ ((0:(T - 1)) ./ 3)
        v = w ./ sum(w)
        law = PO.shrinkage_law(w, Float64)
        @test PO.law_kish(law) < N / 5
        gmv = zeros(2)
        for _ in 1:40
            F = eigen(ticket2983_sample(rng, tau, v))
            for (i, alg) in
                enumerate((QuadraticInverseShrinkage(), ObservationLawShrinkage()))
                d = PO.shrink_eigenvalues(alg, F.values, law)
                @test all(>(0), d)
                gmv[i] += ticket2983_minimum_variance(F.vectors, d, tau)
            end
        end
        @test gmv[1] < gmv[2]
    end
    @testset "Both forms give a positive definite matrix" begin
        rng = StableRNG(29839)
        w = 0.95 .^ (0:59)
        f = repeat([1.0, 2.0], 50)
        for alg in (QuadraticInverseShrinkage(), ObservationLawShrinkage())
            dn = NonlinearShrinkage(; form = alg)
            # Fewer observations than assets, frequency weights, and duplicated assets. The last one
            # has a rank below the number of assets and of observations.
            for (N, u, J) in
                ((80, w, 1:80), (40, f, 1:40), (90, f, 1:90), (40, ones(200), [1:40; 1:3]),
                 (40, w, [1:40; 1:3]))
                v = u ./ sum(u)
                S = Matrix(ticket2983_sample(rng, ticket2983_population(N), v))[J, J]
                Y = denoise(dn, S, u, length(J))
                @test diag(Y) ≈ diag(S) rtol = 1e-10
                @test eigmin(Symmetric(cov2cor(Y))) > 1e-4
                Y32 = denoise(dn, Float32.(S), Float32.(u), length(J))
                @test eltype(Y32) === Float32
                @test eigmin(Symmetric(cov2cor(Y32))) > 1e-4
            end
        end
        # A form of a user reads the weights, and its scale has no effect.
        S = Matrix(ticket2983_sample(rng, ticket2983_population(20), w ./ sum(w)))
        dn = NonlinearShrinkage(; form = Ticket2983Flat())
        @test denoise(dn, S, w, 20) ≈ Diagonal(diag(S)) rtol = 1e-10
    end
    @testset "The matrix form" begin
        rng = StableRNG(29832)
        w = 0.95 .^ (0:59)
        S = Matrix(ticket2983_sample(rng, ticket2983_population(20), w ./ sum(w)))
        Y = denoise(NonlinearShrinkage(), S, w, 20)
        @test diag(Y) ≈ diag(S) rtol = 1e-10
        @test issymmetric(Y) || Y ≈ transpose(Y)
        @test isposdef(Symmetric(Y))
        @test cond(Symmetric(Y)) < cond(Symmetric(S))
        # The correlation has the shrinkage of the covariance.
        s = sqrt.(diag(S))
        @test denoise(NonlinearShrinkage(), cov2cor(S), w, 20) ≈ cov2cor(Y) rtol = 1e-8
        # The scale and the order of the weights have no effect, and a zero weight is no row.
        @test denoise(NonlinearShrinkage(), S, 7 .* reverse(w), 20) ≈ Y rtol = 1e-8
        @test denoise(NonlinearShrinkage(), S, [w; 0.0; 0.0], 20) ≈ Y rtol = 1e-8
        # A ratio is a count of equal weights.
        @test denoise(NonlinearShrinkage(), S, 3.0) ≈
              denoise(NonlinearShrinkage(), S, 60, 20) rtol = 1e-10
        # A constant asset stays out of the block.
        Z = zeros(21, 21)
        Z[1:20, 1:20] = S
        Zd = denoise(NonlinearShrinkage(), Z, w, 21)
        @test Zd[1:20, 1:20] ≈ Y rtol = 1e-10
        @test all(iszero, Zd[21, :]) && all(iszero, Zd[:, 21])
        # An indefinite matrix gives a positive definite one.
        A = [1.0 0.9 -0.9; 0.9 1.0 0.9; -0.9 0.9 1.0]
        @test isposdef(Symmetric(denoise(NonlinearShrinkage(), A, 20, 3)))
        Y32 = denoise(NonlinearShrinkage(), Float32.(S), Float32.(w), 20)
        @test eltype(Y32) === Float32
        @test Y32 ≈ Y rtol = 1e-3
        @test_throws ArgumentError denoise(NonlinearShrinkage(), S, [1.0], 20)
        @test_throws ArgumentError denoise(NonlinearShrinkage(), S, 1, 20)
    end
    @testset "The law of each covariance estimator" begin
        rng = StableRNG(29833)
        X = randn(rng, 80, 6) ./ 100
        w = pweights(0.95 .^ (79:-1:0))
        f = fweights(repeat([1, 2], 40))
        @test ticket2983_seen(Covariance(), X) == 80
        @test ticket2983_seen(Covariance(; ce = GeneralCovariance(; w = w)), X) == w
        @test ticket2983_seen(Covariance(; w = w), X) == w
        # The replicas of a row are one row of the spectrum, so the weights go through as weights.
        @test ticket2983_seen(Covariance(; w = f), X) == f
        @test PO.effective_observation_count(Covariance(; w = f), X) == 120
        @test ticket2983_seen(GeneralCovariance(; w = w), X) == w
        ew = ExpWeightedCovariance(; decay = 0.9)
        @test ticket2983_seen(ew, X) ≈ 0.9 .^ (0:79)
        @test ticket2983_seen(WindowedCovariance(; ce = ew, window = 30), X) ≈ 0.9 .^ (0:29)
        # A row under the precision of the number type is left out.
        @test length(PO.exp_weighted_observation_law(0.5, 10_000)) == 52
        # A statistic that is not a weighted covariance gives its count.
        gc = GerberCovariance()
        @test ticket2983_seen(gc, X) == PO.effective_observation_count(gc, X)
        for wrap in
            (CorrelationCovariance(; ce = ew), GeodesicShrinkageCovariance(; ce = ew),
             ThresholdedCovariance(; ce = ew), GraphicalLassoCovariance(; ce = ew),
             PortfolioOptimisersCovariance(; ce = ew),
             ImpliedVolatility(; ce = ew, ppy = 252))
            @test PO.observation_law(wrap, X) ≈ 0.9 .^ (0:79)
        end
        # The matrix that is denoised is the correlation, so its decay gives the weights.
        @test PO.observation_law(RegimeAdjustedExpWeightedCovariance(; decay = 0.9,
                                                                     cor_decay = 0.95), X) ≈
              0.95 .^ (0:79)
        # A fold gives the law of the batch fit: by its decay, through a wrapper, over the rows
        # of a buffer, and as a count.
        for ce in (ew, GeodesicShrinkageCovariance(; ce = ew),
                   GraphicalLassoCovariance(; ce = ew), PortfolioOptimisersCovariance(; ce = ew),
                   WindowedCovariance(; ce = ew, window = 50, rule = SeedWindow()),
                   PO.update_online_estimator(Online(WindowedCovariance(; ce = ew, window = 50))),
                   RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = 0.95),
                   Covariance())
            @test PO.observation_law(partial_fit!(ce, X)) ≈ PO.observation_law(ce, X)
        end
    end
    # A `Covariance` fits a centre and passes it as `mean` to its inner estimator (#2982). The
    # law of the weighted estimator under it, and the fitted-centre form, must both stand.
    @testset "A weighted estimator under a Covariance" begin
        rng = StableRNG(29837)
        X = randn(rng, 80, 6) ./ 100
        w = pweights(0.95 .^ (79:-1:0))
        ew = ExpWeightedCovariance(; decay = 0.9)
        dn = NonlinearShrinkage()
        nls(ce) = PortfolioOptimisersCovariance(; ce = ce,
                                                mp = MatrixProcessing(; pdm = nothing,
                                                                      dn = dn))
        for (inner, law) in ((ew, 0.9 .^ (0:79)),
                             (RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = 0.95),
                              0.95 .^ (0:79)), (GeneralCovariance(; w = w), w),
                             (PortfolioOptimisersCovariance(; ce = ew), 0.9 .^ (0:79)),
                             (Covariance(; ce = ew), 0.9 .^ (0:79)))
            for me in (SimpleExpectedReturns(), MedianExpectedReturns())
                ce = Covariance(; me = me, ce = inner)
                @test ticket2983_seen(ce, X) ≈ law
                @test cov(nls(ce), X) ≈ denoise(dn, cov(ce, X), law, 6) rtol = 1e-10
            end
        end
        # The denoiser inside the inner estimator gets the centre of the outer one as `mean`, and
        # it still reads the weights.
        seen = Ticket2983Law(Ref{Any}(nothing))
        inner = PortfolioOptimisersCovariance(; ce = ew,
                                              mp = MatrixProcessing(; pdm = nothing,
                                                                    dn = seen))
        cov(Covariance(; ce = inner), X)
        @test seen.T[] ≈ 0.9 .^ (0:79)
    end
    @testset "A fold gives the batch fit" begin
        rng = StableRNG(29834)
        X = randn(rng, 80, 6) ./ 100
        for ce in (Covariance(), ExpWeightedCovariance(; decay = 0.95),
                   RegimeAdjustedExpWeightedCovariance(; decay = 0.95)),
            dn in (NonlinearShrinkage(),
                   NonlinearShrinkage(; form = QuadraticInverseShrinkage()))

            pce = PortfolioOptimisersCovariance(; ce = ce, mp = MatrixProcessing(; dn = dn))
            online = partial_fit!(pce, X[1:50, :])
            online = partial_fit!(online, X[51:80, :])
            @test cov(online) ≈ cov(pce, X) rtol = 1e-8
            @test cor(online) ≈ cor(pce, X) rtol = 1e-8
        end
    end
    @testset "Every other denoiser reads the ratio" begin
        rng = StableRNG(29835)
        X = randn(rng, 80, 6) ./ 100
        w = pweights(0.95 .^ (79:-1:0))
        ce = Covariance(; w = w)
        kish = sum(w)^2 / sum(abs2, w)
        dn = Ticket2983Ratio(Ref{Any}(nothing))
        cov(PortfolioOptimisersCovariance(; ce = ce,
                                          mp = MatrixProcessing(; pdm = nothing, dn = dn)),
            X)
        @test dn.q[] ≈ kish / 6 rtol = 1e-12
        @test !PO.reads_observation_law(dn)
        @test !PO.reads_observation_law(Denoise())
        @test !PO.reads_observation_law(nothing)
        @test !PO.matrix_processing_reads_law(Ticket2983Processing())
        @test PO.denoiser_observation_law(Ticket2983Processing(), ce, X) ≈ kish
        # The weights reach a denoiser of the ratio as their count.
        S = cov(X)
        @test denoise(Denoise(), S, w, 6) ≈ denoise(Denoise(), S, kish / 6) rtol = 1e-12
        @test PO.observation_weight_count(12.5, 1) === 12.5
    end
    @testset "The weighted cokurtosis passes its weights" begin
        rng = StableRNG(29836)
        X = randn(rng, 80, 3) ./ 100
        w = pweights(0.95 .^ (79:-1:0))
        dn = Ticket2983Law(Ref{Any}(nothing))
        mp = MatrixProcessing(; pdm = nothing, dn = dn)
        cokurtosis(Cokurtosis(; mp = mp, w = w), X)
        @test dn.T[] == w
        cokurtosis(Cokurtosis(; mp = mp), X)
        @test dn.T[] == 80
    end
end
