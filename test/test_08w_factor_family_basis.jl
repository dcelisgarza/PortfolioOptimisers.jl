#=
The Factor Family Basis, its transforms and the Neutralisation verb (issue #724, map #643).

Issue #651 decided that `fcb` is a `FactorFamilyBasis` carrying the time axis, that
Neutralisation is a field of the prior applied to the exposure history, and that the automatic
drop is the member with the largest time-average absolute benchmark-weighted exposure. This file
holds the ported basis tests and the Neutralisation validation tests, and it pins two parity
cases measured against the oracle of map #1375 on the synthetic Asset Panel of `test06c_setup.jl`.

The parity cases are literals rather than a live comparison: the oracle is not a dependency of
this package, so the numbers it produced are stored here and the test re-derives them. The basis
inside a fitted prior, and each of its transforms, is measured in
`test_12x_parity_prior_config_grid.jl` (#1385). The stacked forms of the transforms, one slice per
observation (#1406), are pinned against the stored oracle `Parity_FactorFamilyBasis_Stack_*`.
=#
using Statistics, Distributions, Dates, Random
include(joinpath(@__DIR__, "test06c_setup.jl"))
include(joinpath(@__DIR__, "parity_harness.jl"))

@testset "FactorFamilyBasis construction and structure" begin
    PO = PortfolioOptimisers

    fcb = FactorFamilyBasis(; fnm = ["ind"], fi = [[2, 3, 5]], di = [2],
                            ratios = [0.5 0.25; 0.4 0.20], K = 6)

    @testset "The derived reads follow the stored family" begin
        @test PO.dropped_factor_indices(fcb) == [3]
        @test PO.retained_factor_indices(fcb) == [1, 2, 4, 5, 6]
        @test PO.reduced_factor_count(fcb) == 5
        @test PO.raw_to_reduced_index(fcb) == [1, 2, 0, 3, 4, 5]
        raw, red, col = PO.family_retained_indices(fcb, 1)
        @test raw == [2, 5]
        @test red == [2, 4]
        @test col == [1, 2]
        @test PO.dropped_factor_names(fcb, ["a", "b", "c", "d", "e", "f"]) == ["c"]
        @test PO.reduce_factor_names(fcb, ["a", "b", "c", "d", "e", "f"]) ==
              ["a", "b", "d", "e", "f"]
    end

    @testset "The reduced axis is the raw axis without the dropped factors" begin
        # Two families, so two factors leave and the rest keep their relative order.
        two = FactorFamilyBasis(; fnm = ["x", "y"], fi = [[1, 2], [3, 4, 5]], di = [1, 3],
                                ratios = [0.5 0.25 0.75], K = 6)
        @test PO.dropped_factor_indices(two) == [1, 5]
        @test PO.retained_factor_indices(two) == [2, 3, 4, 6]
        @test PO.reduced_factor_count(two) == 4
        @test size(two.ratios, 2) == 3
        r1 = PO.family_retained_indices(two, 1)
        r2 = PO.family_retained_indices(two, 2)
        @test r1[3] == [1]
        @test r2[3] == [2, 3]
    end

    @testset "The constructor guards every axis" begin
        ok = (fnm = ["ind"], fi = [[1, 2]], di = [1], ratios = reshape([0.5], 1, 1), K = 3)
        @test_throws DomainError FactorFamilyBasis(; ok..., K = 0)
        @test_throws PortfolioOptimisers.IsEmptyError FactorFamilyBasis(; fnm = String[],
                                                                        fi = Vector{Int}[],
                                                                        di = Int[],
                                                                        ratios = reshape([0.5],
                                                                                         1,
                                                                                         1),
                                                                        K = 3)
        # The three per-family vectors must line up.
        @test_throws DimensionMismatch FactorFamilyBasis(; ok..., di = [1, 1])
        @test_throws ArgumentError FactorFamilyBasis(; fnm = ["a", "a"],
                                                     fi = [[1, 2], [3, 4]], di = [1, 1],
                                                     ratios = [0.5 0.25], K = 5)
        # A constrained family holds at least two members, and they are unique.
        @test_throws ArgumentError FactorFamilyBasis(; fnm = ["ind"], fi = [[1]], di = [1],
                                                     ratios = Matrix{Float64}(undef, 1, 0),
                                                     K = 3)
        @test_throws ArgumentError FactorFamilyBasis(; ok..., fi = [[1, 1]])
        # Every member lies on the raw axis, and no factor belongs to two families.
        @test_throws DomainError FactorFamilyBasis(; ok..., fi = [[1, 4]])
        @test_throws ArgumentError FactorFamilyBasis(; fnm = ["a", "b"],
                                                     fi = [[1, 2], [2, 3]], di = [1, 1],
                                                     ratios = [0.5 0.25], K = 5)
        # The dropped position indexes its own family.
        @test_throws DomainError FactorFamilyBasis(; ok..., di = [3])
        # The reduced axis is never empty: each family holds at least two members, the families
        # are disjoint, and every member lies in `1:K`, so `K` is at least twice the number of
        # families. A basis with `K` at most the number of families breaks one of those rules,
        # and that rule refuses it (#1385).
        @test_throws ArgumentError FactorFamilyBasis(; fnm = ["a"], fi = [[1]], di = [1],
                                                     ratios = reshape([0.5], 1, 1), K = 1)
        @test_throws ArgumentError FactorFamilyBasis(; fnm = ["a", "b"],
                                                     fi = [[1, 2], [2, 1]], di = [1, 1],
                                                     ratios = [0.5 0.25], K = 2)
        @test_throws DomainError FactorFamilyBasis(; fnm = ["a", "b"],
                                                   fi = [[1, 2], [3, 4]], di = [1, 1],
                                                   ratios = [0.5 0.25], K = 2)
        # One column per retained member of a constrained family.
        @test_throws DimensionMismatch FactorFamilyBasis(; ok..., ratios = [0.5 0.25])
        # A non-finite ratio is refused, which is how a zero benchmark-weighted exposure on
        # the dropped factor is reported.
        @test_throws PortfolioOptimisers.IsNonFiniteError FactorFamilyBasis(; ok...,
                                                                            ratios = reshape([Inf],
                                                                                             1,
                                                                                             1))
        @test_throws PortfolioOptimisers.IsNonFiniteError FactorFamilyBasis(; ok...,
                                                                            ratios = reshape([NaN],
                                                                                             1,
                                                                                             1))
    end

    @testset "An observation slice keeps the structure" begin
        wide = FactorFamilyBasis(; fnm = ["ind"], fi = [[1, 2]], di = [2],
                                 ratios = reshape([0.5, 0.4, 0.3, 0.2], 4, 1), K = 3)
        cut = PO.factor_basis_slice(wide, 2:3)
        @test cut.fnm == wide.fnm
        @test cut.fi == wide.fi
        @test cut.di == wide.di
        @test cut.K == wide.K
        @test cut.ratios == reshape([0.4, 0.3], 2, 1)
        # One observation still answers a basis, so attribution can read a single date.
        one = PO.factor_basis_slice(wide, 3)
        @test size(one.ratios) == (1, 1)
        @test one.ratios[1, 1] == 0.3
    end
end

@testset "FactorFamilyBasis transforms" begin
    PO = PortfolioOptimisers
    rng = StableRNG(724_001)
    T, N, K = 7, 9, 5
    # Factors 2, 3 and 5 form the constrained family, and the middle one is dropped.
    fcb = FactorFamilyBasis(; fnm = ["ind"], fi = [[2, 3, 5]], di = [2],
                            ratios = randn(rng, T, 2), K = K)
    Kr = PO.reduced_factor_count(fcb)
    Ms = permutedims(randn(rng, T, N, K), (2, 3, 1))

    # The dense change of basis, built column by column from the stored ratios. Every
    # transform below is checked against it, and the library never forms it.
    function dense_basis(fcb, t)
        R = zeros(fcb.K, PO.reduced_factor_count(fcb))
        for (k, i) in enumerate(PO.retained_factor_indices(fcb))
            R[i, k] = 1.0
        end
        for j in eachindex(fcb.fnm)
            _, red, col = PO.family_retained_indices(fcb, j)
            d = fcb.fi[j][fcb.di[j]]
            for p in eachindex(red)
                R[d, red[p]] = -fcb.ratios[t, col[p]]
            end
        end
        return R
    end

    @testset "Reducing an exposure history applies each row's own ratios" begin
        Z = PO.reduce_exposures(fcb, Ms)
        @test size(Z) == (N, Kr, T)
        for t in 1:T
            @test Z[:, :, t] ≈ Ms[:, :, t] * dense_basis(fcb, t)
        end
        # A loading matrix is the same transform at one observation.
        @test PO.reduce_loadings(fcb, Ms[:, :, T]) ≈ Z[:, :, T]
        @test PO.reduce_loadings(fcb, Ms[:, :, 2], 2) ≈ Z[:, :, 2]
    end

    @testset "Factor returns round trip through the basis" begin
        g = randn(rng, T, Kr)
        f = PO.expand_factor_returns(fcb, g)
        @test size(f) == (T, K)
        @test PO.reduce_factor_returns(fcb, f) ≈ g
        for t in 1:T
            @test f[t, :] ≈ dense_basis(fcb, t) * g[t, :]
        end
        # A vector expands with the ratios of the last observation.
        @test PO.expand_factor_returns(fcb, g[1, :]) ≈ dense_basis(fcb, T) * g[1, :]
        @test PO.reduce_factor_returns(fcb, f[3, :]) ≈ g[3, :]
    end

    @testset "The fitted values are the same in both bases" begin
        g = randn(rng, T, Kr)
        f = PO.expand_factor_returns(fcb, g)
        Z = PO.reduce_exposures(fcb, Ms)
        red = [sum(Z[i, k, t] * g[t, k] for k in 1:Kr) for t in 1:T, i in 1:N]
        raw = [sum(Ms[i, k, t] * f[t, k] for k in 1:K) for t in 1:T, i in 1:N]
        @test red ≈ raw
    end

    @testset "The expanded family returns satisfy the zero-sum condition" begin
        # `c_t` is the benchmark-weighted exposure of each factor, and the family's expanded
        # returns are orthogonal to it by construction.
        bw = rand(rng, T, N) .+ 0.1
        w = bw ./ sum(bw; dims = 2)
        c = [sum(w[t, i] * Ms[i, k, t] for i in 1:N) for t in 1:T, k in 1:K]
        basis = factor_family_basis(["ind" => nothing], Ms, bw, ["a", "b", "c", "d", "e"],
                                    ["m", "ind", "ind", "s", "ind"])
        g = randn(rng, T, PO.reduced_factor_count(basis))
        f = PO.expand_factor_returns(basis, g)
        for t in 1:T
            @test abs(sum(c[t, k] * f[t, k] for k in basis.fi[1])) < 1e-12
        end
    end

    @testset "The factor mean round trips" begin
        mu = randn(rng, Kr)
        raw = PO.expand_factor_returns(fcb, mu)
        @test length(raw) == K
        @test raw ≈ dense_basis(fcb, T) * mu
        @test PO.reduce_factor_mu(fcb, raw) ≈ mu
        @test PO.expand_factor_returns(fcb, mu, 2) ≈ dense_basis(fcb, 2) * mu
    end

    @testset "The factor covariance round trips and is singular" begin
        A = randn(rng, Kr, Kr)
        S = A * transpose(A)
        raw = PO.expand_factor_covariance(fcb, S)
        @test size(raw) == (K, K)
        @test raw ≈ dense_basis(fcb, T) * S * transpose(dense_basis(fcb, T))
        @test raw ≈ transpose(raw)
        @test PO.reduce_factor_covariance(fcb, raw) ≈ S
        # The raw axis is a linear image of a smaller one, so the answer loses one rank per
        # constrained family.
        @test LinearAlgebra.rank(raw) == Kr
        @test PO.expand_factor_covariance(fcb, S, 3) ≈
              dense_basis(fcb, 3) * S * transpose(dense_basis(fcb, 3))
    end

    @testset "A factor with no covariance reaches only the raw factors that read it" begin
        # A raw factor reads the reduced factors of its own family alone, so a `NaN` row of
        # one reduced factor must not reach a dropped factor of another family through a
        # zero weight (#1510).
        A = randn(rng, Kr, Kr)
        S = A * transpose(A)
        k = Kr
        Sn = copy(S)
        Sn[k, :] .= NaN
        Sn[:, k] .= NaN
        B = dense_basis(fcb, T)
        reads = .!iszero.(B[:, k])
        raw = PO.expand_factor_covariance(fcb, Sn)
        @test isnan.(raw) == (reads .| transpose(reads))
        @test 0 < count(reads) < K
        S0 = copy(S)
        S0[k, :] .= 0
        S0[:, k] .= 0
        ok = .!isnan.(raw)
        @test raw[ok] ≈ (B * S0 * transpose(B))[ok]
    end

    @testset "Projecting coordinates is not a column selection" begin
        x = randn(rng, T, K)
        y = PO.project_factor_coordinates(fcb, x)
        @test size(y) == (T, Kr)
        for t in 1:T
            @test y[t, :] ≈ transpose(dense_basis(fcb, t)) * x[t, :]
        end
        # A dropped coordinate reaches the retained ones, so the answer differs from a
        # selection of the retained columns.
        @test y[:, :] != x[:, PO.retained_factor_indices(fcb)]
        v = randn(rng, K)
        @test PO.project_factor_coordinates(fcb, v) ≈ transpose(dense_basis(fcb, T)) * v
    end

    @testset "The reconstruction weights carry the dropped factors" begin
        W = PO.dropped_factor_weights(fcb, T)
        @test size(W) == (1, Kr)
        mu = randn(rng, Kr)
        @test (W * mu)[1] ≈ PO.expand_factor_returns(fcb, mu)[fcb.fi[1][fcb.di[1]]]
    end

    @testset "A stack is the loop of the single form over the observations" begin
        # Each transform whose single form reads the ratios of one observation takes a stack,
        # one slice per observation, and applies the ratios of each slice's own observation.
        A = permutedims(randn(rng, T, Kr, Kr), (2, 3, 1))
        V = similar(A)
        for t in 1:T
            V[:, :, t] = A[:, :, t] * transpose(A[:, :, t])
        end
        S = PO.expand_factor_covariance(fcb, V)
        @test size(S) == (K, K, T)
        for t in 1:T
            @test S[:, :, t] == PO.expand_factor_covariance(fcb, V[:, :, t], t)
        end
        @test PO.reduce_factor_covariance(fcb, S) == V
        for t in 1:T
            @test PO.reduce_factor_covariance(fcb, S)[:, :, t] ==
                  PO.reduce_factor_covariance(fcb, S[:, :, t])
        end
        W = PO.dropped_factor_weights(fcb)
        @test size(W) == (1, Kr, T)
        for t in 1:T
            @test W[:, :, t] == PO.dropped_factor_weights(fcb, t)
        end
        mu = randn(rng, T, Kr)
        raw = PO.expand_factor_returns(fcb, mu)
        @test size(raw) == (T, K)
        for t in 1:T
            @test raw[t, :] == PO.expand_factor_returns(fcb, mu[t, :], t)
        end
        L = PO.reduce_exposures(fcb, Ms)
        @test size(L) == (N, Kr, T)
        for t in 1:T
            @test L[:, :, t] == PO.reduce_loadings(fcb, Ms[:, :, t], t)
        end
        # A stack whose observation axis is not the basis's is refused, as a history is.
        @test_throws DimensionMismatch PO.expand_factor_covariance(fcb, V[:, :, 1:(T - 1)])
        @test_throws DimensionMismatch PO.expand_factor_returns(fcb, mu[1:(T - 1), :])
        @test_throws DimensionMismatch PO.reduce_exposures(fcb, Ms[:, :, 1:(T - 1)])
        @test_throws DimensionMismatch PO.expand_factor_covariance(fcb,
                                                                   randn(rng, Kr + 1,
                                                                         Kr + 1, T))
        @test_throws DimensionMismatch PO.reduce_factor_covariance(fcb,
                                                                   randn(rng, K + 1, K, T))
    end

    @testset "A transform refuses a wrong axis" begin
        @test_throws DimensionMismatch PO.reduce_exposures(fcb, randn(rng, N, K + 1, T))
        @test_throws DimensionMismatch PO.reduce_exposures(fcb, randn(rng, N, K, T + 1))
        @test_throws DimensionMismatch PO.reduce_loadings(fcb, randn(rng, N, K + 1))
        @test_throws DomainError PO.reduce_loadings(fcb, randn(rng, N, K), T + 1)
        @test_throws DomainError PO.reduce_loadings(fcb, randn(rng, N, K), 0)
        @test_throws DimensionMismatch PO.reduce_factor_returns(fcb, randn(rng, T, K + 1))
        @test_throws DimensionMismatch PO.reduce_factor_returns(fcb, randn(rng, K + 1))
        @test_throws DimensionMismatch PO.reduce_factor_mu(fcb, randn(rng, K + 1))
        @test_throws DimensionMismatch PO.reduce_factor_covariance(fcb,
                                                                   randn(rng, K + 1, K + 1))
        @test_throws DimensionMismatch PO.expand_factor_returns(fcb, randn(rng, T, Kr + 1))
        @test_throws DimensionMismatch PO.expand_factor_returns(fcb, randn(rng, T + 1, Kr))
        @test_throws DimensionMismatch PO.expand_factor_returns(fcb, randn(rng, Kr + 1))
        @test_throws DimensionMismatch PO.expand_factor_covariance(fcb,
                                                                   randn(rng, Kr + 1,
                                                                         Kr + 1))
        @test_throws DimensionMismatch PO.project_factor_coordinates(fcb,
                                                                     randn(rng, T, K + 1))
        @test_throws DimensionMismatch PO.project_factor_coordinates(fcb,
                                                                     randn(rng, T + 1, K))
        @test_throws DimensionMismatch PO.project_factor_coordinates(fcb, randn(rng, K + 1))
        @test_throws DimensionMismatch PO.reduce_factor_names(fcb, ["a"])
        @test_throws DimensionMismatch PO.dropped_factor_names(fcb, ["a"])
        # The vector method of the expansion names its own argument in the refusal.
        msg = try
            PO.expand_factor_returns(fcb, randn(rng, Kr + 1))
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("mu carries a factor axis", msg)
    end
end

@testset "The stacked transforms equal the stored oracle" begin
    #=
    Two constrained families with a free factor between them and a factor after them: `ind`
    (factors 2 to 4) drops its last member and `cty` (factors 6 to 8) its first, so the reduced
    axis interleaves retained members of both. Six observations, each with its own ratios and
    its own reduced covariance. The oracle expanded the whole stack at once, reduced its answer,
    built the weights of the dropped factors for every observation, and expanded one mean per
    row. Each output is a vertical stack, row `(t - 1) n + a` holding entry `(t, a, :)`.
    Measured on 2026-09-30 and again on 2026-10-07: every cell of the four outputs is bit-equal
    (maxrel 0). The tolerance is `1e-14`, not zero, because the products go through BLAS, which
    can round them differently on another host.
    =#
    PO = PortfolioOptimisers
    rng = StableRNG(1406)
    T, K = 6, 9
    ratios = hcat(0.2 .+ rand(rng, T, 2), -0.5 .+ 3 .* rand(rng, T, 2))
    fcb = FactorFamilyBasis(; fnm = ["ind", "cty"], fi = [[2, 3, 4], [6, 7, 8]],
                            di = [3, 1], ratios = ratios, K = K)
    Kr = PO.reduced_factor_count(fcb)
    V = zeros(Kr, Kr, T)
    for t in 1:T
        A = randn(rng, Kr, Kr + 2)
        V[:, :, t] = A * transpose(A) ./ (Kr + 2)
    end
    M = randn(rng, T, Kr)
    unstack(S, n) = permutedims([S[(t - 1) * n + a, b]
                                 for t in 1:T, a in 1:n, b in axes(S, 2)], (2, 3, 1))
    oracle(o, n) = unstack(parity_load("FactorFamilyBasis", "Stack", o), n)
    E = PO.expand_factor_covariance(fcb, V)
    # A covariance compares against its largest entry: an off-diagonal cell can be a
    # cancellation, so a sum that BLAS orders differently moves it by more than its own ulps.
    @test parity_compare(E, oracle("Expanded", K); rtol = 1e-14, scale = :array,
                         name = "stack expanded").ok
    @test parity_compare(PO.reduce_factor_covariance(fcb, E), oracle("Reduced", Kr);
                         rtol = 1e-14, scale = :array, name = "stack reduced").ok
    @test parity_compare(PO.dropped_factor_weights(fcb), oracle("Weights", 2); rtol = 1e-14,
                         name = "stack weights").ok
    @test parity_compare(PO.expand_factor_returns(fcb, M),
                         parity_load("FactorFamilyBasis", "Stack", "Mu"); rtol = 1e-14,
                         name = "stack mu").ok
end

@testset "FactorFamilyBasis transforms agree with their closed forms in exact arithmetic" begin
    #=
    Every transform against the closed form its docstring states, over Rational numbers so
    each identity holds exactly. Two families and two factors outside every family: family
    one is raw factors 1 and 3 and drops factor 1, family two is raw factors 4, 5 and 6 and
    drops factor 6, and factors 2 and 7 sit outside. The ratios are the benchmark-weighted
    exposures of the panel over that of the dropped member, as the definition of the basis
    states them, and the change of basis `R` is written out by hand from that layout.
    =#
    PO = PortfolioOptimisers
    rng = StableRNG(822_001)
    T, N, K = 4, 6, 7
    fi = [[1, 3], [4, 5, 6]]
    B = Rational{Int}.(permutedims(rand(rng, 1:5, T, N, K), (2, 3, 1)))
    bw = Rational{Int}.(rand(rng, 1:4, T, N))
    w = bw ./ sum(bw; dims = 2)
    c = [sum(w[t, i] * B[i, k, t] for i in 1:N) for t in 1:T, k in 1:K]
    ratios = [c[t, 3] / c[t, 1] for t in 1:T]
    ratios = hcat(ratios, [c[t, 4] / c[t, 6] for t in 1:T],
                  [c[t, 5] / c[t, 6] for t in 1:T])
    fcb = FactorFamilyBasis(; fnm = ["one", "two"], fi = fi, di = [1, 3], ratios = ratios,
                            K = K)
    @test PO.dropped_factor_indices(fcb) == [1, 6]
    @test PO.retained_factor_indices(fcb) == [2, 3, 4, 5, 7]
    Kr = PO.reduced_factor_count(fcb)
    @test Kr == 5

    # The change of basis of the docstrings: a one per retained factor, and minus the ratio
    # of each retained member in the row of the factor its family drops.
    function R(t)
        M = zeros(Rational{Int}, K, Kr)
        for (col, row) in enumerate([2, 3, 4, 5, 7])
            M[row, col] = 1
        end
        M[1, 2] = -ratios[t, 1]
        M[6, 3] = -ratios[t, 2]
        M[6, 4] = -ratios[t, 3]
        return M
    end
    S = zeros(Rational{Int}, K, Kr)
    for (col, row) in enumerate([2, 3, 4, 5, 7])
        S[row, col] = 1
    end
    D = zeros(Rational{Int}, K, 2)
    D[1, 1] = 1
    D[6, 2] = 1

    @testset "The retention matrix is a left inverse of the change of basis" begin
        for t in 1:T
            @test transpose(S) * R(t) == Matrix{Rational{Int}}(LinearAlgebra.I, Kr, Kr)
        end
    end

    @testset "Exposures and loadings map through R" begin
        Z = PO.reduce_exposures(fcb, B)
        @test eltype(Z) == Rational{Int}
        g = Rational{Int}.(rand(rng, -3:3, T, Kr))
        f = PO.expand_factor_returns(fcb, g)
        for t in 1:T
            @test Z[:, :, t] == B[:, :, t] * R(t)
            @test PO.reduce_loadings(fcb, B[:, :, t], t) == B[:, :, t] * R(t)
            # The two bases give the same fitted values.
            @test Z[:, :, t] * g[t, :] == B[:, :, t] * f[t, :]
        end
    end

    @testset "Factor returns expand through R and satisfy the zero-sum condition" begin
        g = Rational{Int}.(rand(rng, -3:3, T, Kr))
        f = PO.expand_factor_returns(fcb, g)
        @test eltype(f) == Rational{Int}
        for t in 1:T
            @test f[t, :] == R(t) * g[t, :]
            for fam in fi
                @test sum(c[t, k] * f[t, k] for k in fam) == 0
            end
            @test f[t, 1] == -ratios[t, 1] * f[t, 3]
            @test f[t, 6] == -ratios[t, 2] * f[t, 4] - ratios[t, 3] * f[t, 5]
        end
        @test PO.reduce_factor_returns(fcb, f) == g
        @test PO.reduce_factor_returns(fcb, f[2, :]) == transpose(S) * f[2, :]
        @test PO.expand_factor_returns(fcb, g[1, :]) == R(T) * g[1, :]
        # The converse fails for raw returns off the image of R.
        h = Rational{Int}.(rand(rng, 1:3, T, K))
        @test PO.expand_factor_returns(fcb, PO.reduce_factor_returns(fcb, h)) != h
    end

    @testset "The factor mean expands through R" begin
        m = Rational{Int}.(rand(rng, -3:3, Kr))
        for t in 1:T
            @test PO.expand_factor_returns(fcb, m, t) == R(t) * m
            @test PO.reduce_factor_mu(fcb, PO.expand_factor_returns(fcb, m, t)) == m
        end
        raw = Rational{Int}.(rand(rng, 1:3, K))
        @test PO.reduce_factor_mu(fcb, raw) == transpose(S) * raw
    end

    @testset "The factor covariance expands through R, block by block" begin
        A = Rational{Int}.(rand(rng, -3:3, Kr, Kr))
        Sr = A * transpose(A) + 3 * Matrix{Rational{Int}}(LinearAlgebra.I, Kr, Kr)
        for t in 1:T
            W = PO.dropped_factor_weights(fcb, t)
            @test W == transpose(D) * R(t)
            raw = PO.expand_factor_covariance(fcb, Sr, t)
            @test eltype(raw) == Rational{Int}
            @test raw == R(t) * Sr * transpose(R(t))
            @test transpose(S) * raw * S == Sr
            @test transpose(D) * raw * S == W * Sr
            @test transpose(D) * raw * D == W * Sr * transpose(W)
            @test LinearAlgebra.rank(Float64.(raw)) == Kr
            @test PO.reduce_factor_covariance(fcb, raw) == Sr
        end
    end

    @testset "Coordinates project through the transpose of R" begin
        x = Rational{Int}.(rand(rng, -3:3, T, K))
        y = PO.project_factor_coordinates(fcb, x)
        for t in 1:T
            @test y[t, :] == transpose(R(t)) * x[t, :]
        end
        @test PO.project_factor_coordinates(fcb, x[1, :]) == transpose(R(T)) * x[1, :]
        # A portfolio's factor exposure projects onto its exposure to the reduced factors.
        Z = PO.reduce_exposures(fcb, B)
        wp = Rational{Int}.(rand(rng, 0:3, N))
        for t in 1:T
            gt = transpose(B[:, :, t]) * wp
            @test transpose(R(t)) * gt == transpose(Z[:, :, t]) * wp
        end
        @test PO.project_factor_coordinates(fcb, transpose(B[:, :, T]) * wp) ==
              transpose(Z[:, :, T]) * wp
    end

    @testset "A Float32 basis and Float32 data keep Float32" begin
        f32 = FactorFamilyBasis(; fnm = fcb.fnm, fi = fcb.fi, di = fcb.di,
                                ratios = Float32.(ratios), K = K)
        B32 = Float32.(B)
        @test eltype(PO.reduce_exposures(f32, B32)) == Float32
        @test eltype(PO.reduce_loadings(f32, B32[:, :, 1])) == Float32
        @test eltype(PO.expand_factor_returns(f32, ones(Float32, T, Kr))) == Float32
        @test eltype(PO.expand_factor_returns(f32, ones(Float32, Kr))) == Float32
        @test eltype(PO.expand_factor_returns(f32, ones(Float32, Kr), 1)) == Float32
        @test eltype(PO.expand_factor_covariance(f32,
                                                 Matrix{Float32}(LinearAlgebra.I, Kr, Kr))) ==
              Float32
        @test eltype(PO.dropped_factor_weights(f32, 1)) == Float32
        @test eltype(PO.dropped_factor_weights(f32)) == Float32
        @test eltype(PO.expand_factor_covariance(f32, ones(Float32, Kr, Kr, T))) == Float32
        @test eltype(PO.reduce_factor_covariance(f32, ones(Float32, K, K, T))) == Float32
        @test eltype(PO.project_factor_coordinates(f32, ones(Float32, T, K))) == Float32
        @test eltype(PO.project_factor_coordinates(f32, ones(Float32, K))) == Float32
    end
end

@testset "The FactorFamilyBasis builder" begin
    PO = PortfolioOptimisers
    rng = StableRNG(724_002)
    T, N = 6, 8
    nf = ["mkt", "size", "ind=a", "ind=b", "ind=c"]
    fam = ["market", "style", "ind", "ind", "ind"]
    K = 5
    Ms = zeros(N, K, T)
    Ms[:, 1, :] .= 1.0
    Ms[:, 2, :] .= permutedims(randn(rng, T, N))
    # An uneven one-hot classification, so the three industry columns carry different
    # benchmark-weighted exposures and the automatic drop has a clear winner.
    lvl = [1 + (i % 3 == 0 ? 0 : (i % 2)) for t in 1:T, i in 1:N]
    for t in 1:T, i in 1:N, k in 1:3
        Ms[i, 2 + k, t] = lvl[t, i] == k ? 1.0 : 0.0
    end
    bw = rand(rng, T, N) .+ 0.1
    w = bw ./ sum(bw; dims = 2)
    c = [sum(w[t, i] * Ms[i, k, t] for i in 1:N) for t in 1:T, k in 1:K]

    @testset "The automatic drop takes the largest average absolute exposure" begin
        fcb = factor_family_basis(["ind" => nothing], Ms, bw, nf, fam)
        avg = [Statistics.mean(abs, view(c, :, k)) for k in 3:5]
        @test fcb.fnm == ["ind"]
        @test fcb.fi == [[3, 4, 5]]
        @test fcb.di == [argmax(avg)]
        @test fcb.K == K
        @test PO.dropped_factor_names(fcb, nf) == [nf[2 + argmax(avg)]]
        # The stored ratios are the benchmark-weighted exposures over the dropped one.
        raw, _, col = PO.family_retained_indices(fcb, 1)
        for p in eachindex(raw), t in 1:T
            @test fcb.ratios[t, col[p]] ≈ c[t, raw[p]] / c[t, fcb.fi[1][fcb.di[1]]]
        end
    end

    @testset "A stated drop overrides the automatic one" begin
        fcb = factor_family_basis(["ind" => "ind=a"], Ms, bw, nf, fam)
        @test fcb.di == [1]
        @test PO.dropped_factor_names(fcb, nf) == ["ind=a"]
        @test size(fcb.ratios) == (T, 2)
    end

    @testset "A non-finite benchmark weight is read as zero" begin
        bad = copy(bw)
        bad[2, 3] = NaN
        zeroed = copy(bw)
        zeroed[2, 3] = 0.0
        @test factor_family_basis(["ind" => "ind=a"], Ms, bad, nf, fam).ratios ≈
              factor_family_basis(["ind" => "ind=a"], Ms, zeroed, nf, fam).ratios
    end

    @testset "A non-finite exposure is read as zero" begin
        holed = copy(Ms)
        holed[4, 2, 3] = NaN
        zeroed = copy(Ms)
        zeroed[4, 2, 3] = 0.0
        @test factor_family_basis(["ind" => "ind=a"], holed, bw, nf, fam).ratios ≈
              factor_family_basis(["ind" => "ind=a"], zeroed, bw, nf, fam).ratios
    end

    @testset "The builder guards its inputs" begin
        @test_throws PortfolioOptimisers.IsEmptyError factor_family_basis(Pair[], Ms, bw,
                                                                          nf, fam)
        # A family named twice would take two blocks of one column range.
        @test_throws ArgumentError factor_family_basis(["ind" => nothing, "ind" => nothing],
                                                       Ms, bw, nf, fam)
        @test_throws ArgumentError factor_family_basis(["nope" => nothing], Ms, bw, nf, fam)
        # A family of one member has nothing to re-base.
        @test_throws ArgumentError factor_family_basis(["style" => nothing], Ms, bw, nf,
                                                       fam)
        @test_throws ArgumentError factor_family_basis(["ind" => "nope"], Ms, bw, nf, fam)
        @test_throws ArgumentError factor_family_basis(["ind" => "size"], Ms, bw, nf, fam)
        @test_throws ArgumentError factor_family_basis(["ind" => nothing], Ms, bw,
                                                       ["a", "a", "b", "c", "d"], fam)
        @test_throws DimensionMismatch factor_family_basis(["ind" => nothing], Ms, bw,
                                                           nf[1:4], fam)
        @test_throws DimensionMismatch factor_family_basis(["ind" => nothing], Ms, bw, nf,
                                                           fam[1:4])
        @test_throws DimensionMismatch factor_family_basis(["ind" => nothing], Ms,
                                                           bw[:, 1:4], nf, fam)
        # A negative benchmark weight has no meaning, and an observation with no weight at
        # all cannot state a weighted exposure.
        neg = copy(bw)
        neg[1, 1] = -0.5
        @test_throws DomainError factor_family_basis(["ind" => nothing], Ms, neg, nf, fam)
        dead = copy(bw)
        dead[4, :] .= 0.0
        @test_throws ArgumentError factor_family_basis(["ind" => nothing], Ms, dead, nf,
                                                       fam)
        # Constraining every raw factor still leaves a reduced axis, because a family of
        # `m >= 2` members drops one. The empty-axis guard is reachable only through the
        # constructor, which the testset above covers.
        @test PO.reduced_factor_count(factor_family_basis(["ind" => nothing], Ms[:, 3:5, :],
                                                          bw, nf[3:5], fam[3:5])) == 2
    end

    @testset "A zero benchmark-weighted exposure on the dropped factor is refused" begin
        # `ind=c` is never taken, so its benchmark-weighted exposure is zero and the ratio
        # against it is not finite. The refusal is the finiteness rule of the constructor,
        # not a tolerance: a merely small exposure gives a large finite ratio and is kept.
        empty_lvl = copy(Ms)
        empty_lvl[:, 5, :] .= 0.0
        empty_lvl[:, 4, :] .= 1.0 .- empty_lvl[:, 3, :]
        @test_throws PortfolioOptimisers.IsNonFiniteError factor_family_basis(["ind" => "ind=c"],
                                                                              empty_lvl, bw,
                                                                              nf, fam)
    end

    @testset "The ratios are the closed form, written out" begin
        # The definition, one line at a time: the normalised weights, the benchmark-weighted
        # exposures, the automatic drop and the ratios. A NaN weight and a NaN exposure are
        # read as zero.
        holed_M = copy(Ms)
        holed_M[5, 4, 2] = NaN
        holed_w = copy(bw)
        holed_w[3, 2] = NaN
        B = replace(holed_M, NaN => 0.0)
        u = replace(holed_w, NaN => 0.0)
        wbar = u ./ sum(u; dims = 2)
        cf = [sum(wbar[t, i] * B[i, k, t] for i in 1:N) for t in 1:T, k in 1:K]
        F = [3, 4, 5]
        d = argmax([sum(abs, cf[:, k]) for k in F])
        kept = [k for (p, k) in enumerate(F) if p != d]
        fcb = factor_family_basis(["ind" => nothing], holed_M, holed_w, nf, fam)
        @test fcb.di == [d]
        @test fcb.ratios ≈ cf[:, kept] ./ cf[:, F[d]] rtol = 1e-14
        # The zero-sum condition holds on every observation, with the dropped factor return
        # reconstructed from the ratios.
        g = randn(rng, T, length(kept))
        fd = -sum(fcb.ratios .* g; dims = 2)
        for t in 1:T
            @test abs(sum(cf[t, kept] .* g[t, :]) + cf[t, F[d]] * fd[t]) < 1e-13
        end
    end

    @testset "The builder derives its number type from the data" begin
        # A Rational history stays exact, and a Float32 history stays Float32. Issue #1972
        # removed the integer case: integer data convert at the carrier.
        sel = [1, 3, 4, 5]
        Mf = Float64.(round.(Int, Ms[:, sel, :]))
        wf = Float64.(rand(StableRNG(724_005), 1:5, T, N))
        Mi = Rational{Int}.(Mf)
        wi = Rational{Int}.(wf)
        nfi, fami = nf[sel], fam[sel]
        exact(M, w) = factor_family_basis(["ind" => nothing], M, w, nfi, fami)
        fi64 = exact(Mf, wf)
        frat = exact(Mi, wi)
        @test eltype(frat.ratios) == Rational{Int}
        @test Float64.(frat.ratios) ≈ fi64.ratios rtol = 1e-14
        # The Rational answer is the closed form in exact arithmetic.
        cr = [sum(wi[t, i] * Mi[i, k, t] for i in 1:N) // sum(wi[t, :])
              for t in 1:T, k in 1:4]
        F = [2, 3, 4]
        dr = F[frat.di[1]]
        @test frat.ratios == cr[:, filter(!=(dr), F)] ./ cr[:, dr]
        f32 = exact(Float32.(Mf), Float32.(wf))
        @test eltype(f32.ratios) == Float32
        @test f32.ratios ≈ fi64.ratios rtol = 1e-5
        # A dropped member that no asset takes is refused as a non-finite ratio in every type,
        # also where a retained member is zero at the same observation.
        Mz = zeros(Rational{Int}, N, 4, T)
        Mz[:, 1, :] .= 1
        Mz[:, 2, :] .= 1
        @test_throws PortfolioOptimisers.IsNonFiniteError factor_family_basis(["ind" => "ind=c"],
                                                                              Mz,
                                                                              Rational{Int}.(wi),
                                                                              nfi, fami)
        @test_throws PortfolioOptimisers.IsNonFiniteError factor_family_basis(["ind" => "ind=c"],
                                                                              Float64.(Mz),
                                                                              Float64.(wi),
                                                                              nfi, fami)
    end
end

@testset "Neutralising Factor Exposures" begin
    PO = PortfolioOptimisers
    rng = StableRNG(724_003)
    T, N = 10, 8
    nf = ["mkt", "size", "momentum", "ind=a", "ind=b"]
    fam = ["market", "style", "style", "industry", "industry"]
    Ms = permutedims(randn(rng, T, N, 5), (2, 3, 1))
    bw = fill(1 / N, T, N)
    cre = CrossSectionalLinearRegression()

    @testset "A family key neutralises every member" begin
        Y = copy(Ms)
        PO.neutralise_exposures!(Y, ["style" => ["industry"]], cre, bw, nf, fam)
        @test Y[:, 2, :] != Ms[:, 2, :]
        @test Y[:, 3, :] != Ms[:, 3, :]
        @test Y[:, 1, :] == Ms[:, 1, :]
        @test Y[:, 4, :] == Ms[:, 4, :]
        @test Y[:, 5, :] == Ms[:, 5, :]
    end

    @testset "A factor key neutralises that factor alone" begin
        Y = copy(Ms)
        PO.neutralise_exposures!(Y, ["momentum" => ["industry"]], cre, bw, nf, fam)
        @test Y[:, 2, :] == Ms[:, 2, :]
        @test Y[:, 3, :] != Ms[:, 3, :]
    end

    @testset "A single target name needs no vector" begin
        one = copy(Ms)
        many = copy(Ms)
        PO.neutralise_exposures!(one, ["momentum" => "mkt"], cre, bw, nf, fam)
        PO.neutralise_exposures!(many, ["momentum" => ["mkt"]], cre, bw, nf, fam)
        @test one == many
    end

    @testset "An asset with a missing exposure carries no weight" begin
        holed = copy(Ms)
        holed[1, 2, 3] = NaN
        holed[2, 4, 4] = NaN
        Y = copy(holed)
        PO.neutralise_exposures!(Y, ["size" => ["industry"]], cre, bw, nf, fam)
        # The missing key exposure and the missing target exposure both leave a hole.
        @test isnan(Y[1, 2, 3])
        @test isnan(Y[2, 2, 4])
        for t in 1:T, i in 1:N
            if !((t == 3 && i == 1) || (t == 4 && i == 2))
                @test isfinite(Y[i, 2, t])
            end
        end
    end

    @testset "Entries run in the order the caller wrote them" begin
        first_then = copy(Ms)
        PO.neutralise_exposures!(first_then,
                                 ["size" => ["industry"], "momentum" => ["size"]], cre, bw,
                                 nf, fam)
        other_way = copy(Ms)
        PO.neutralise_exposures!(other_way,
                                 ["momentum" => ["size"], "size" => ["industry"]], cre, bw,
                                 nf, fam)
        # The second entry of the first run sees the size exposure the first entry changed,
        # so the two orders answer differently.
        @test first_then[:, 3, :] != other_way[:, 3, :]
        @test first_then[:, 2, :] == other_way[:, 2, :]
    end

    @testset "A key that overlaps its targets is refused" begin
        for pr in
            ("momentum" => ["momentum"], "style" => ["style"], "style" => ["momentum"],
             "style" => ["style", "industry"])
            @test_throws ArgumentError PO.neutralise_exposures!(copy(Ms), [pr], cre, bw, nf,
                                                                fam)
        end
    end

    @testset "An unknown name is refused" begin
        @test_throws ArgumentError PO.neutralise_exposures!(copy(Ms),
                                                            ["nonexistent" => ["industry"]],
                                                            cre, bw, nf, fam)
        @test_throws ArgumentError PO.neutralise_exposures!(copy(Ms),
                                                            ["style" => ["nonexistent"]],
                                                            cre, bw, nf, fam)
        @test_throws PortfolioOptimisers.IsEmptyError PO.neutralise_exposures!(copy(Ms),
                                                                               ["style" =>
                                                                                    String[]],
                                                                               cre, bw, nf,
                                                                               fam)
    end

    @testset "The verb guards its axes" begin
        @test_throws DimensionMismatch PO.neutralise_exposures!(copy(Ms),
                                                                ["size" => ["mkt"]], cre,
                                                                bw, nf[1:4], fam)
        @test_throws DimensionMismatch PO.neutralise_exposures!(copy(Ms),
                                                                ["size" => ["mkt"]], cre,
                                                                bw, nf, fam[1:4])
        @test_throws DimensionMismatch PO.neutralise_exposures!(copy(Ms),
                                                                ["size" => ["mkt"]], cre,
                                                                bw[:, 1:4], nf, fam)
    end

    @testset "Neutralisation drives the cross-sectional correlation down" begin
        big = StableRNG(724_004)
        Tb, Nb = 20, 50
        X = permutedims(randn(big, Tb, Nb, 5), (2, 3, 1))
        wb = fill(1 / Nb, Tb, Nb)
        before = maximum(abs(Statistics.cor(X[:, s, 1], X[:, i, 1])) for s in 2:3, i in 4:5)
        PO.neutralise_exposures!(X, ["style" => ["industry"]], cre, wb, nf, fam)
        after = maximum(abs(Statistics.cor(X[:, s, t], X[:, i, t]))
                        for t in 1:Tb, s in 2:3, i in 4:5)
        @test after < 0.15
        @test after < before
    end
end

@testset "The Neutralisation agrees with its closed form" begin
    PO = PortfolioOptimisers
    rng = StableRNG(820)
    nt, na = 3, 7
    nf = ["mkt", "size", "value", "ind=a", "ind=b"]
    fam = ["market", "style", "style", "industry", "industry"]
    Ms = permutedims(randn(rng, nt, na, 5), (2, 3, 1))
    Ms[:, 1, :] .= 1.0
    Ms[:, 4, :] = permutedims([1.0 0.0 1.0 1.0 0.0 0.0 1.0; 0.0 0.0 1.0 1.0 0.0 1.0 1.0;
                               1.0 1.0 0.0 0.0 1.0 0.0 1.0])
    Ms[:, 5, :] = 1.0 .- Ms[:, 4, :]
    # A missing key exposure, a missing target exposure, a zero weight and an infinite weight.
    Ms[3, 2, 2] = NaN
    Ms[5, 3, 3] = NaN
    bw = rand(rng, nt, na)
    bw[1, 6] = 0.0
    bw[2, 1] = Inf

    # The regression weights, written out.
    omega(M, b, k, tg) = ifelse.((0 .< b .< Inf) .& isfinite.(permutedims(M[:, k, :])) .&
                                 permutedims(dropdims(all(isfinite, M[:, tg, :]; dims = 2);
                                                      dims = 2)), b, zero(eltype(b)))
    # The fit, the residual of every asset and the standardiser, written out: the centre is
    # weighted by the regression weights, and the scale is equal-weighted over the assets of
    # positive weight.
    function closed_form(M, b, k, tg, intercept)
        W = omega(M, b, k, tg)
        R = fill(convert(eltype(M), NaN), size(M, 3), size(M, 1))
        for t in axes(M, 3)
            B = M[:, tg, t]
            A = intercept ? [ones(eltype(M), size(M, 1)) B] : B
            fit = W[t, :] .> 0
            s = sqrt.(W[t, fit])
            e = M[:, k, t] - A * ((A[fit, :] .* s) \ (M[fit, k, t] .* s))
            mu = sum(W[t, fit] .* e[fit]) / sum(W[t, fit])
            R[t, :] = (e .- mu) ./ Statistics.std(e[fit]; mean = mu)
        end
        return R
    end
    function agrees(S, R; rtol = 1e-12)
        f = .!isnan.(R)
        return isequal(isnan.(S), isnan.(R)) && isapprox(S[f], R[f]; rtol = rtol)
    end

    @testset "A factor key agrees with and without an intercept" begin
        for intercept in (false, true)
            Y = copy(Ms)
            PO.neutralise_exposures!(Y, ["size" => ["value", "industry"]],
                                     CrossSectionalLinearRegression(;
                                                                    intercept = intercept),
                                     bw, nf, fam)
            R = closed_form(Ms, bw, 2, [3, 4, 5], intercept)
            @test agrees(permutedims(Y[:, 2, :]), R)
            # The two missing exposures leave a hole, and the zero and the infinite weights
            # leave a residual.
            @test isnan(R[2, 3]) && isnan(R[3, 5])
            @test isfinite(R[1, 6]) && isfinite(R[2, 1])
            @test isequal(Y[:, [1, 3, 4, 5], :], Ms[:, [1, 3, 4, 5], :])
        end
    end

    @testset "A family key neutralises each member against the same targets" begin
        Y = copy(Ms)
        PO.neutralise_exposures!(Y, ["style" => "industry"],
                                 CrossSectionalLinearRegression(), bw, nf, fam)
        @test agrees(permutedims(Y[:, 2, :]), closed_form(Ms, bw, 2, [4, 5], false))
        @test agrees(permutedims(Y[:, 3, :]), closed_form(Ms, bw, 3, [4, 5], false))
    end

    @testset "The consequences of the normal equations hold" begin
        wcov(W, a, b) = sum(W .* (a .- sum(W .* a) / sum(W)) .* (b .- sum(W .* b) / sum(W)))
        # With an intercept, the score is uncorrelated with every target under the weights.
        Y = copy(Ms)
        PO.neutralise_exposures!(Y, ["size" => ["value"]],
                                 CrossSectionalLinearRegression(; intercept = true), bw, nf,
                                 fam)
        W = omega(Ms, bw, 2, [3])
        for t in 1:nt
            f = W[t, :] .> 0
            @test abs(wcov(W[t, f], Y[f, 2, t], Ms[f, 3, t])) < 1e-12
        end
        # Targets that span the constant keep the score orthogonal without an intercept.
        Y = copy(Ms)
        PO.neutralise_exposures!(Y, ["size" => ["industry"]],
                                 CrossSectionalLinearRegression(), bw, nf, fam)
        W = omega(Ms, bw, 2, [4, 5])
        for t in 1:nt, j in 4:5
            f = W[t, :] .> 0
            @test abs(sum(W[t, f] .* Y[f, 2, t] .* Ms[f, j, t])) < 1e-12
        end
        # A single style target without an intercept leaves the score correlated with it.
        Y = copy(Ms)
        PO.neutralise_exposures!(Y, ["size" => ["value"]], CrossSectionalLinearRegression(),
                                 bw, nf, fam)
        W = omega(Ms, bw, 2, [3])
        @test maximum(abs(wcov(W[t, W[t, :] .> 0], Y[W[t, :] .> 0, 2, t],
                               Ms[W[t, :] .> 0, 3, t])) for t in 1:nt) > 1e-3
    end

    @testset "The number type of the exposures is kept" begin
        Mb = BigFloat.(Ms)
        Y = copy(Mb)
        PO.neutralise_exposures!(Y, ["size" => ["value"]], CrossSectionalLinearRegression(),
                                 bw, nf, fam)
        @test eltype(Y) === BigFloat
        @test agrees(permutedims(Y[:, 2, :]), closed_form(Mb, BigFloat.(bw), 2, [3], false);
                     rtol = 1e-60)
        Y32 = Float32.(Ms)
        PO.neutralise_exposures!(Y32, ["size" => ["value"]],
                                 CrossSectionalLinearRegression(), bw, nf, fam)
        @test eltype(Y32) === Float32
        @test agrees(permutedims(Y32[:, 2, :]),
                     Float32.(closed_form(Ms, bw, 2, [3], false)); rtol = 1e-5)
    end

    @testset "A Symbol names what a String names" begin
        cre = CrossSectionalLinearRegression()
        Y = copy(Ms)
        Z = copy(Ms)
        PO.neutralise_exposures!(Y, [:style => [Symbol("ind=a"), Symbol("ind=b")]], cre, bw,
                                 nf, fam)
        PO.neutralise_exposures!(Z, ["style" => ["ind=a", "ind=b"]], cre, bw, nf, fam)
        @test isequal(Y, Z)
        Y = copy(Ms)
        Z = copy(Ms)
        PO.neutralise_exposures!(Y, ["size" => :value], cre, bw, nf, fam)
        PO.neutralise_exposures!(Z, ["size" => "value"], cre, bw, nf, fam)
        @test isequal(Y, Z)
    end

    @testset "An infinite exposure is refused" begin
        # Issue #1972 removed the integer history: integer data convert at the carrier.
        cre = CrossSectionalLinearRegression()
        for (k, s) in ((2, 1.0), (3, -1.0))
            Minf = copy(Ms)
            Minf[2, k, 1] = s * Inf
            @test_throws DomainError PO.neutralise_exposures!(Minf, ["size" => "value"],
                                                              cre, bw, nf, fam)
        end
        # An infinity in a factor that no entry names is not read.
        Minf = copy(Ms)
        Minf[2, 1, 1] = Inf
        PO.neutralise_exposures!(Minf, ["size" => "value"], cre, bw, nf, fam)
        @test agrees(permutedims(Minf[:, 2, :]), closed_form(Ms, bw, 2, [3], false))
    end
end

@testset "Parity with the oracle" begin
    PO = PortfolioOptimisers
    #=
    The oracle's basis builder and its Neutralisation verb were run on the Factor Exposures
    built from the synthetic Asset Panel below. The two cases pinned here are the constraint
    ratios of the automatic drop and of a stated drop. The literals are the oracle's printed
    values, and ours differ from them by 3.0e-16 at most, one or two units in the last place of
    a sum taken in another order (#1385). The neutralised exposures agree to maxabs 1.1e-16 (a
    relative 1.1e-14 on a cell near zero), which is the difference between two orders of the
    same weighted least squares.
    =#
    res = synthetic_asset_panel(; n_assets = 12, n_observations = 40, n_industries = 3,
                                rng = StableRNG(987))
    rd = res.rd
    factors = ["market" => ConstantExposure(),
               "size" =>
                   CompositeExposure(; descriptors = [Passthrough(; field = "market_cap")],
                                     bw = "market_cap"),
               "vol" =>
                   CompositeExposure(; descriptors = [Passthrough(; field = "book_equity")],
                                     bw = "market_cap"),
               "industry" => OneHotExposure(; field = "industry", family = "industry")]
    ax = PO.cross_sectional_factor_axis(factors, rd)
    blocks = Any[]
    for pr in factors
        L = factor_exposure(last(pr), rd)
        push!(blocks,
              ndims(L) == 3 ? L : reshape(permutedims(L), size(L, 2), 1, size(L, 1)))
    end
    Ms = cat(blocks...; dims = 2)
    bw = PO.exposure_benchmark_weights(rd, "market_cap")

    @test ax.nf == ["market", "size", "vol", "industry=Real Estate", "industry=Software",
                    "industry=Banks"]
    @test ax.fam == ["market", "style", "style", "industry", "industry", "industry"]

    @testset "Case one: the automatic drop matches the oracle" begin
        fcb = factor_family_basis(["industry" => nothing], Ms, bw, ax.nf, ax.fam)
        @test PO.dropped_factor_names(fcb, ax.nf) == ["industry=Software"]
        @test size(fcb.ratios) == (40, 2)
        # The oracle's own numbers, to the last bit it printed, cell by cell. Measured on
        # 2026-10-07: maxrel 0.0, 0.0, 1.4e-16 and 1.8e-16, one ulp of a sum taken in another
        # order.
        @test parity_compare(fcb.ratios[1, :], [0.45312850847114156, 0.5134232034472233];
                             rtol = 1e-15, name = "ratios 1").ok
        @test parity_compare(fcb.ratios[2, :], [0.4499883905713916, 0.5141858044142668];
                             rtol = 1e-15, name = "ratios 2").ok
        @test parity_compare(fcb.ratios[end, :], [0.4003878534447987, 0.4488185225503101];
                             rtol = 1e-15, name = "ratios 3").ok
        @test parity_compare(vec(sum(fcb.ratios; dims = 1)),
                             [17.16704789180863, 19.62192609499553]; rtol = 1e-15,
                             name = "ratios 4").ok
    end

    @testset "Case two: a stated drop matches the oracle" begin
        fcb = factor_family_basis(["industry" => "industry=Real Estate"], Ms, bw, ax.nf,
                                  ax.fam)
        @test fcb.di == [1]
        @test PO.dropped_factor_names(fcb, ax.nf) == ["industry=Real Estate"]
        # Measured on 2026-10-07, cell by cell: maxrel 0.0, 2.0e-16 and 3.0e-16.
        @test parity_compare(fcb.ratios[1, :], [2.2068794642252954, 1.1330631241444427];
                             rtol = 1e-15, name = "ratios 5").ok
        @test parity_compare(fcb.ratios[end, :], [2.4975782641664717, 1.1209593864769638];
                             rtol = 1e-15, name = "ratios 6").ok
        @test parity_compare(vec(sum(fcb.ratios; dims = 1)),
                             [93.32153055932386, 45.704976978893356]; rtol = 1e-15,
                             name = "ratios 7").ok
    end

    @testset "The Neutralisation matches the oracle" begin
        Y = copy(Ms)
        PO.neutralise_exposures!(Y, ["vol" => ["size"]], CrossSectionalLinearRegression(),
                                 bw, ax.nf, ax.fam)
        v = permutedims(Y[:, 3, :])
        fin = isfinite.(v)
        @test count(!, fin) == 7
        # The two orders of the same weighted least squares differ in the last bits. Measured on
        # 2026-10-07: maxrel 1.1e-14 and maxabs 1.1e-16. The worst relative cell is
        # -0.0047, a residual near zero, so its error is an ulp of the unit-scale exposures
        # and the comparison takes an absolute tolerance of a few of those ulps.
        @test parity_compare(v[1, :][fin[1, :]],
                             [0.799889405563868, -0.004743865235128638, 0.2239307925031833,
                              0.7848793720945417, 0.6921418278212657, 0.8139226090427376,
                              0.6331743087329431, 0.5729801019175156, 1.277378472749908,
                              0.7383912304326324, -0.08625133637864447,
                              -2.3746306903228844][fin[1, :]]; rtol = 1e-14, atol = 1e-15,
                             name = "neutralised row 1").ok
        # The sum of the eligible cells, and the weighted sum of squares, which the
        # re-standardisation makes the eligible count. Measured on 2026-10-07: maxrel 2.4e-16.
        @test parity_compare([sum(v[fin]), sum(abs2, v[fin])], [120.8785614679006, 433.0];
                             rtol = 1e-14, name = "neutralised sums").ok
    end
end

@testset "A pass-through arm appends factors the basis never re-bases (#1367)" begin
    PO = PortfolioOptimisers
    fcb = FactorFamilyBasis(; fnm = ["industry"], fi = [[2, 3]], di = [2],
                            ratios = reshape([0.5, 0.4], 2, 1), K = 4)
    nf = ["mkt", "ind0", "ind1", "style"]
    fcb2 = PO.append_passthrough_factors(fcb, 2)
    @test fcb2.K == 6
    @test fcb2.fnm == fcb.fnm && fcb2.fi == fcb.fi && fcb2.di == fcb.di
    @test fcb2.ratios == fcb.ratios
    # The appended factors keep their order after every retained factor.
    @test PO.reduce_factor_names(fcb2, [nf; "USD"; "EUR"]) ==
          [PO.reduce_factor_names(fcb, nf); "USD"; "EUR"]
    @test PO.retained_factor_indices(fcb2) == [1, 2, 4, 5, 6]
    # Their row of the change of basis is an identity row: expanded returns, means and
    # covariances carry them unchanged.
    f = randn(StableRNG(1_367), 2, 5)
    ef = PO.expand_factor_returns(fcb2, f)
    @test ef[:, 5:6] == f[:, 4:5]
    @test ef[:, 1:4] ≈ PO.expand_factor_returns(fcb, f[:, 1:3])
    S = let A = randn(StableRNG(1), 5, 5)
        A * A'
    end
    eS = PO.expand_factor_covariance(PO.factor_basis_slice(fcb2, 2:2), S)
    @test eS[5:6, 5:6] ≈ S[4:5, 4:5]
    # A zero count leaves the basis itself, and no basis stays no basis.
    @test PO.append_passthrough_factors(fcb, 0) === fcb
    @test isnothing(PO.append_passthrough_factors(nothing, 3))
    @test_throws DomainError PO.append_passthrough_factors(fcb, -1)
    @test_throws DomainError PO.append_passthrough_factors(nothing, -1)
    @test_throws MethodError PO.append_passthrough_factors(fcb, 1.5)
end

@testset "A member that no asset loads on leaves the zero-sum condition of its observation (#1606)" begin
    PO = PortfolioOptimisers
    cre = CrossSectionalLinearRegression()
    rng = StableRNG(1_606)
    # Raw axis: market, then the family a, b, c. Assets 5, 6 and 11 are the only assets in c,
    # and they have no weight at observation 2, so the sample of observation 2 sees no asset
    # in c.
    ind = [2, 2, 3, 3, 4, 4, 2, 3, 3, 2, 4, 3]
    N = length(ind)
    B = zeros(N, 4, 2)
    for t in 1:2, i in 1:N
        B[i, 1, t] = 1.0
        B[i, ind[i], t] = 1.0
    end
    X = randn(rng, 2, N) .* 0.01
    W = ones(2, N)
    W[2, findall(==(4), ind)] .= 0.0
    # The benchmark-weighted exposures of the lagged observation, which still weight c.
    cw = [3.0 4.0 2.0; 3.0 4.0 2.0]
    basis(d) = FactorFamilyBasis(; fnm = ["ind"], fi = [[2, 3, 4]], di = [d],
                                 ratios = cw[:, setdiff(1:3, d)] ./ cw[:, d], K = 4)
    function fit(d)
        fcb = basis(d)
        Zl = PO.reduce_exposures(fcb, B)
        ud = PO.unseen_member_design(ZeroUnseenMember(), fcb, B, Zl, W)
        csr = PO.unseen_member_returns(PO.cross_sectional_live_regression(cre, ud.Z, X, W).csr,
                                       ud.P)
        return (; Zl = Zl, ud = ud, csr = csr, f = PO.expand_factor_returns(fcb, csr.f))
    end
    A = fit(1)
    Bf = fit(2)
    C = fit(3)
    @testset "Only the observation that sees no asset in c changes" begin
        @test first.(A.ud.P) == [2]
        @test A.ud.Z[:, :, 1] == A.Zl[:, :, 1]
    end
    @testset "c has a return of zero, and the condition holds over a and b" begin
        for r in (A, Bf, C)
            @test r.f[2, 4] == 0
            @test abs(cw[2, 1] * r.f[2, 2] + cw[2, 2] * r.f[2, 3]) < 1e-15
            @test abs(sum(cw[1, :] .* r.f[1, 2:4])) < 1e-15
        end
    end
    @testset "The factor returns do not depend on the dropped member" begin
        @test A.f≈Bf.f atol=1e-14
        @test A.f≈C.f atol=1e-14
    end
    @testset "The answer is the regression under the condition over a and b" begin
        act = findall(>(0), W[2, :])
        # f_b = -c_a / c_b f_a and f_c = 0, so the design is [1, x_a - (c_a / c_b) x_b].
        Zr = hcat(B[act, 1, 2], B[act, 2, 2] .- cw[2, 1] / cw[2, 2] .* B[act, 3, 2])
        h = Zr \ X[2, act]
        @test A.f[2, 1:2]≈h atol=1e-14
        @test A.f[2, 3]≈-cw[2, 1] / cw[2, 2] * h[2] atol=1e-14
    end
    @testset "The residuals of the sample are those of the solved rule" begin
        # The solved rule keeps c in the condition, and the solve algorithm takes the
        # minimum-norm answer of the rank-deficient row. Its residuals agree on the pairs of
        # positive weight. An asset outside the sample reads the return of c, which the solved
        # rule leaves to the solve.
        old = PO.cross_sectional_live_regression(cre, A.Zl, X, W).csr
        m = isfinite.(old.eps) .& (W .> 0)
        @test isequal(isfinite.(A.csr.eps), isfinite.(old.eps))
        @test maximum(abs, A.csr.eps[m] .- old.eps[m]) < 1e-15
        # Outside the sample the residuals still agree across the dropped members.
        for r in (Bf, C)
            @test isequal(isfinite.(A.csr.eps), isfinite.(r.csr.eps))
            @test maximum(abs, filter(isfinite, A.csr.eps .- r.csr.eps)) < 1e-15
        end
    end
    @testset "A dropped member that the sample does not see moves the condition" begin
        # Drop c: the condition moves onto b, the retained member with the larger ratio, so
        # the column of b in the changed design is zero.
        @test first.(C.ud.P) == [2]
        @test all(iszero, last(only(C.ud.P))[:, 3])
        @test all(iszero, C.ud.Z[:, 3, 2])
        # When the sample sees no member at all, every member has a return of zero.
        fcb = basis(3)
        W0 = copy(W)
        W0[2, :] .= 0.0
        Pt = last(only(PO.unseen_member_design(ZeroUnseenMember(), fcb, B,
                                               PO.reduce_exposures(fcb, B), W0).P))
        @test all(iszero, Pt[:, 2:3]) && Pt[1, 1] == 1
        # When each member the sample sees has no benchmark weight, the dropped member is
        # alone in the condition, so its zero return leaves the others free.
        fz = FactorFamilyBasis(; fnm = ["ind"], fi = [[2, 3, 4]], di = [3],
                               ratios = [1.5 2.0; 0.0 0.0], K = 4)
        Pt = last(only(PO.unseen_member_design(ZeroUnseenMember(), fz, B,
                                               PO.reduce_exposures(fz, B), W).P))
        @test Pt == LinearAlgebra.I
    end
    @testset "No basis, the solved rule and no unseen member change nothing" begin
        for rule in (ZeroUnseenMember(), SolvedUnseenMember())
            ud = PO.unseen_member_design(rule, nothing, B, B, W)
            @test ud.Z === B && ud.P == ()
        end
        fcb = basis(1)
        Zl = PO.reduce_exposures(fcb, B)
        ud = PO.unseen_member_design(SolvedUnseenMember(), fcb, B, Zl, W)
        @test ud.Z === Zl && ud.P == ()
        ud = PO.unseen_member_design(ZeroUnseenMember(), fcb, B, Zl, ones(2, N))
        @test ud.Z === Zl && isempty(ud.P)
        csr = PO.cross_sectional_live_regression(cre, Zl, X, ones(2, N)).csr
        @test PO.unseen_member_returns(csr, ud.P) === csr
        # A member with no benchmark weight is out of the condition already.
        fz = FactorFamilyBasis(; fnm = ["ind"], fi = [[2, 3, 4]], di = [1],
                               ratios = [4/3 2/3; 4/3 0.0], K = 4)
        @test isempty(PO.unseen_member_design(ZeroUnseenMember(), fz, B,
                                              PO.reduce_exposures(fz, B), W).P)
    end
    @testset "A rule answers an UnseenMemberDesignResult that checks each change (#2093)" begin
        @test A.ud isa PO.UnseenMemberDesignResult
        @test PO.unseen_member_design(SolvedUnseenMember(), nothing, B, B, W) isa
              PO.UnseenMemberDesignResult
        Zr = A.ud.Z
        K = size(Zr, 2)
        Pt = Matrix{Float64}(LinearAlgebra.I, K, K)
        r = PO.UnseenMemberDesignResult(; Z = Zr)
        @test r.Z === Zr && r.P == ()
        @test first.(PO.UnseenMemberDesignResult(Zr, [2 => Pt]).P) == [2]
        # A tuple of changes is kept as a tuple, and the readers read it as the vector (#2200).
        rt = PO.UnseenMemberDesignResult(Zr, (2 => Pt,))
        @test rt.P === (2 => Pt,)
        @test PO.unseen_member_change_at(rt.P, 2) === Pt
        @test_throws DomainError PO.UnseenMemberDesignResult(Zr, (0 => Pt,))
        # The observation of a change lies on the observation axis of the design.
        @test_throws DomainError PO.UnseenMemberDesignResult(Zr, [size(Zr, 3) + 1 => Pt])
        @test_throws DomainError PO.UnseenMemberDesignResult(Zr, [0 => Pt])
        # A change is square on the factor axis of the design.
        @test_throws DimensionMismatch PO.UnseenMemberDesignResult(Zr,
                                                                   [1 => Pt[:, 1:(K - 1)]])
        @test_throws DimensionMismatch PO.UnseenMemberDesignResult(; Z = Zr,
                                                                   P = [1 => ones(K + 1,
                                                                                  K + 1)])
    end
    @testset "The number type of the ratios is kept" begin
        fq = FactorFamilyBasis(; fnm = ["ind"], fi = [[2, 3, 4]], di = [3],
                               ratios = [3//2 2//1; 3//2 2//1], K = 4)
        Bq = Rational{Int}.(B)
        P = PO.unseen_member_design(ZeroUnseenMember(), fq, Bq, PO.reduce_exposures(fq, Bq),
                                    W).P
        @test eltype(last(only(P))) == Rational{Int}
        @test last(only(P))[3, 2] == -3//4
    end
    @testset "The fitted prior of the delisting panel does not depend on the dropped member" begin
        fx = parity_panel(; T = 300, N = 60, seed = 1601)
        factors = ["market" => ConstantExposure(),
                   "industry" => OneHotExposure(; field = "industry", family = "industry"),
                   "size" => CompositeExposure(; descriptors = [LogMarketCap()],
                                               family = "style"),
                   "style1" =>
                       CompositeExposure(; descriptors = [Passthrough(; field = "style1")],
                                         family = "style")]
        mk(fam; kw...) = CrossSectionalFactorPrior(; factors = factors, families = fam,
                                                   min_assets = 5, kw...)
        pa = prior(mk(["industry" => nothing]), fx.rd)
        pb = prior(mk(["industry" => "industry=Energy"]), fx.rd)
        a = pa.rr
        b = pb.rr
        # Asset 3 is the only asset in Utilities, and it delists after data row 225. The
        # condition of row 226 reads the benchmark weights of row 225, which still weight it.
        t = findfirst(==(226), a.idx)
        u = findfirst(==("industry=Utilities"), a.nf)
        @test a.fr≈b.fr atol=1e-15
        @test a.fr[t, u] == 0 && b.fr[t, u] == 0
        @test all(x -> abs(x) < 1e-15, a.fr[(t + 1):end, u])
        m = isfinite.(a.csr.eps)
        @test isequal(m, isfinite.(b.csr.eps))
        @test maximum(abs, a.csr.eps[m] .- b.csr.eps[m]) < 1e-15
        # The solved rule differs from the default at row 226 alone, and there its answer
        # depends on the dropped member: measured 7.6e-4 on Utilities.
        sa = prior(mk(["industry" => nothing]; unseen = SolvedUnseenMember()), fx.rd).rr
        sb = prior(mk(["industry" => "industry=Energy"]; unseen = SolvedUnseenMember()),
                   fx.rd).rr
        others = setdiff(axes(a.fr, 1), t)
        @test maximum(abs, a.fr[others, :] .- sa.fr[others, :]) < 1e-15
        @test maximum(abs, sa.fr[t, :] .- sb.fr[t, :]) > 1e-4
        @test maximum(abs, sa.fr[others, :] .- sb.fr[others, :]) < 1e-15
        @test sa.fr[t, u] != 0
        @testset "The diagnostics and the attribution read the design of the fit (#1609)" begin
            @test a.unseen === ZeroUnseenMember() && sa.unseen === SolvedUnseenMember()
            same(x, y) = all(map((p, q) -> isequal(p, q) ||
                                           isapprox(p, q; rtol = 1e-10, atol = 1e-12), x,
                                 y))
            # The diagnostics drop the first `lag` rows of the fit.
            td = t - a.lag
            @test first.(PO.cross_sectional_regression_data(a).P) == [td]
            @test PO.cross_sectional_regression_data(sa).P == ()
            ta = cross_sectional_regression_t_stats(a)
            tb = cross_sectional_regression_t_stats(b)
            com = intersect(ta.nf, tb.nf)
            ia = indexin(com, ta.nf)
            ib = indexin(com, tb.nf)
            cu = findfirst(==("industry=Utilities"), com)
            seen = setdiff(eachindex(com), cu)
            # The old design gave no t-statistic to the market, Banks and Utilities at this
            # row. Utilities is unseen, so the rule states its return and it has none still.
            @test isnan(ta.X[td, ia[cu]]) && isnan(tb.X[td, ib[cu]])
            @test all(isfinite, ta.X[td, ia[seen]])
            @test same(ta.X[:, ia], tb.X[:, ib])
            tsa = cross_sectional_regression_t_stats(sa)
            od = setdiff(axes(ta.X, 1), td)
            @test same(ta.X[od, :], tsa.X[od, :])
            @test count(isnan, tsa.X[td, :]) == 4
            # The VIF reads the changed design, whose column of Utilities is zero. The old
            # design was rank-deficient, so every member and the market had an infinite VIF.
            va = exposure_vif(a).X
            ua = findfirst(==("industry=Utilities"), ta.nf)
            @test isnan(va[td, ua]) && all(isfinite, va[td, setdiff(axes(va, 2), ua)])
            @test count(isinf, exposure_vif(sa).X[td, :]) == 4
            @test same(va[od, :], exposure_vif(sa).X[od, :])
            # The standard errors of the row do not depend on the dropped member: before
            # #1609 they differed by 1.6e-6 on the industry family.
            function row_errors(pr)
                al = PO.attribution_window(PO.attribution_align(PO.attribution_block_arrays(pr.rr,
                                                                                            pr),
                                                                size(fx.rd.X, 1)), td:td)
                g = permutedims(dropdims(sum(al.B; dims = 1); dims = 1)) ./ size(al.B, 1)
                return PO.attribution_standard_errors(g, al, PO.attribution_families(pr.rr),
                                                      1.0, 1,
                                                      KindwiseUnknown(;
                                                                      leverage = ZeroUnknown()))
            end
            ea = row_errors(pa)
            eb = row_errors(pb)
            @test ea.sys≈eb.sys rtol=1e-12
            @test ea.factor≈eb.factor rtol=1e-12
            @test ea.family≈eb.family rtol=1e-12
            @test ea.factor[u] == 0
        end
    end
end

@testset "The consumers of a block map the change of an Unseen Member (#1609)" begin
    PO = PortfolioOptimisers
    Zl = randn(StableRNG(1_609), 8, 3)
    # The dropped member is unseen, so the condition moves onto member 3: its column is zero,
    # and its row holds the condition over member 2.
    P = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 -0.5 0.0]
    G = (Zl * P)' * (Zl * P)
    D = zeros(1, 3)
    # The verb reads the weighted design, and its Gram twin reads the Gram slice (#1719).
    @test PO.cross_sectional_inverse_diagonal!(D, Zl * P, 1, P) == 2
    @test D[1, :]≈LinearAlgebra.diag(P * LinearAlgebra.pinv(G) * P') atol=1e-12
    @test all(x -> 0 < x < Inf, D)
    Dg = zeros(1, 3)
    @test PO.cross_sectional_gram_inverse_diagonal!(Dg, G, 1, P) == 2
    @test Dg≈D atol=1e-12
    # A zero row of the change is an Unseen Member, whose return the rule states.
    P0 = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.0]
    PO.cross_sectional_inverse_diagonal!(D, Zl * P0, 1, P0)
    @test D[1, 3] == 0 && all(isfinite, D)
    # Without a change the slice keeps its own answer.
    PO.cross_sectional_inverse_diagonal!(D, Zl, 1)
    @test D[1, :] ≈ LinearAlgebra.diag(inv(Zl' * Zl))
    # A coefficient that the change keeps in the null space stays unidentified.
    Zc = copy(Zl)
    Zc[:, 1] .= 0
    PO.cross_sectional_inverse_diagonal!(D, Zc, 1, Matrix(1.0LinearAlgebra.I, 3, 3))
    @test isinf(D[1, 1]) && isfinite(D[1, 2])
    # A design of rank zero identifies no coefficient, and a zero row still has no variance.
    PO.cross_sectional_inverse_diagonal!(D, zeros(0, 3), 1, P0)
    @test isinf(D[1, 1]) && isinf(D[1, 2]) && D[1, 3] == 0
    @test isnothing(PO.unseen_member_change_at((), 1))
    @test PO.unseen_member_change_at([2 => P], 2) === P
    @test isnothing(PO.unseen_member_change_at([2 => P], 1))
    L = [2.0 0.5 0.1 0.3; 0.5 1.0 0.2 0.4; 0.1 0.2 3.0 0.6]
    @test PO.attribution_changed_map(nothing, L, 1:3) === L
    @test PO.attribution_changed_map(P, L, 1:3) ≈ P * L
    # An observed factor is not in a family, so the change is the block on `keep`.
    Pf = [P zeros(3); zeros(1, 3) 1.0]
    @test PO.attribution_changed_map(Pf, L, 1:3) ≈ P * L
    # A block that a caller builds without a rule reads its own design.
    blk = CrossSectionalFactorModel(; M = [1.0 2.0; 3.0 4.0], b = [0.1, 0.2])
    @test blk.unseen === SolvedUnseenMember()
    @test PO.attribution_unseen_rule(blk) === SolvedUnseenMember()
    @test PO.attribution_unseen_rule(Regression(; M = [1.0 2.0; 3.0 4.0], b = [0.1, 0.2])) ===
          SolvedUnseenMember()
    zb = CrossSectionalFactorModel(; M = [1.0 2.0; 3.0 4.0], b = [0.1, 0.2],
                                   unseen = ZeroUnseenMember())
    @test PO.port_opt_view(zb, [1]).unseen === ZeroUnseenMember()
    kw = PO.attribution_array_keywords(pairs((; unseen = ZeroUnseenMember(), se = true)))
    @test kw.blk.unseen === ZeroUnseenMember() && keys(kw.entry) == (:se,)
    @test PO.attribution_array_block(ones(2, 2), ones(3, 2), ones(3, 2);
                                     unseen = ZeroUnseenMember()).unseen ===
          ZeroUnseenMember()
end
