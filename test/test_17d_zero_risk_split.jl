@testset "A zero risk takes the limit of the inverse-risk split (#2867)" begin
    using PortfolioOptimisers, Test, StableRNGs, LinearAlgebra, Statistics
    PO = PortfolioOptimisers
    rng = StableRNG(2867)
    N = 8
    # Two blocks of four assets, so a cut into two clusters gives the blocks.
    X = 0.004 .* randn(rng, 200, N) .+
        0.01 .* hcat(repeat(randn(rng, 200), 1, 4), repeat(randn(rng, 200), 1, 4))
    names = ["a$i" for i in 1:N]
    returns(Y) = ReturnsResult(; nx = names, X = Y)
    returns_of(Y) = ReturnsResult(; nx = ["b$i" for i in axes(Y, 2)], X = Y)
    # `never(z)`: the assets `z` never fall below zero, so their lower partial moment is zero.
    never(z) = (Y = copy(X); Y[:, z] .= abs.(Y[:, z]); returns(Y))
    # `constant(z)`: the assets `z` are constant, so their variance is exactly zero.
    constant(z, Y = X) = (Y = copy(Y); Y[:, z] .= 0; returns(Y))
    lpm = LowOrderMoment(; mu = 0.0)
    fixed = FixedSeriationResult(; order = collect(1:N))
    two = ClustersEstimator(; onc = OptimalNumberClusters(; k = 2))
    scas = (nothing, SumScalariser(), MaximumScalariser(), MinimumScalariser(),
            LogSumExpScalariser(; gamma = 50.0))
    # The largest measured distance to an exact limit is 1.4e-17. A weight is at most one and
    # takes about ten roundings, so 1e-14 leaves room for another machine.
    tol = 1e-14
    solved(res) = isa(res.retcode, OptimisationSuccess)
    schur(; kwargs...) = SchurComplementHierarchicalRiskParity(; ser = fixed,
                                                               params = SchurComplementParameters(;
                                                                                                  kwargs...))

    @testset "The helpers give the limit, and the ratio bit for bit elsewhere" begin
        nir(rk) = PO.normalise_inverse_risks!(inv.(rk), rk)
        rk = 0.01 .* rand(rng, 5)
        @test nir(rk) == inv.(rk) ./ sum(inv.(rk))
        @test nir([0.0, 1.0, -0.0, 2.0]) == [0.5, 0.0, 0.5, 0.0]
        @test nir(Float32[0, 1]) isa Vector{Float32}
        # The inverse of a subnormal risk overflows, and the weights have a value.
        @test nir([1e-310, 2e-310, 1.0]) ≈ [2 / 3, 1 / 3, 0] rtol = 1e-10 atol = 1e-12
        # A risk of `NaN` is a different fault, also beside a zero.
        @test all(isnan, nir([NaN, 0.0]))
        # Risks of opposite signs that cancel are not the limit case.
        @test !any(isfinite, nir([1.0, -1.0]))

        sf = PO.risk_split_factor
        @test sf(0.01, 0.03) == 1 - 0.01 / (0.01 + 0.03)
        @test sf(0.0, 0.0) == 0.5
        @test sf(0.0f0, 0.0f0) === 0.5f0
        @test sf(0.0, 1.0) == 1
        @test sf(1.0, 0.0) == 0
        @test isnan(sf(NaN, 0.0))
        @test isnan(sf(0.0, NaN))
        @test sf(0.01, -0.01) == -Inf
    end

    @testset "HierarchicalRiskParity" begin
        hrp(z; kwargs...) = optimise(HierarchicalRiskParity(; r = lpm, ser = fixed,
                                                            kwargs...), never(z))
        # A half of zero risk takes the whole weight, and its assets split at one half.
        for (z, w) in ((1:4, [0.25, 0.25, 0.25, 0.25, 0, 0, 0, 0]),
                       (1:3, [0.25, 0.25, 0.5, 0, 0, 0, 0, 0]),
                       ([2, 7], [0, 0.5, 0, 0, 0, 0, 0.5, 0]), (1:8, fill(0.125, 8)))
            res = hrp(z)
            @test solved(res)
            @test res.w ≈ w atol = tol
        end
        # The weight bounds clamp the split factor of one half.
        res = hrp(1:8;
                  opt = HierarchicalOptimiser(;
                                              wb = WeightBounds(; lb = zeros(8),
                                                                ub = [0.05; ones(7)])))
        @test solved(res)
        @test res.w ≈ [0.05; 0.2; fill(0.125, 6)] atol = tol
        # The type of the returns stays.
        r32 = optimise(HierarchicalRiskParity(; ser = fixed), constant([3, 6], Float32.(X)))
        @test solved(r32)
        @test r32.w == Float32[0, 0, 0.5, 0, 0, 0.5, 0, 0]
    end

    @testset "HierarchicalEqualRiskContribution" begin
        for (z, w) in (([1, 2], [0.5, 0.5, 0, 0, 0, 0, 0, 0]),
                       ([1, 2, 5], [0.25, 0.25, 0, 0, 0.5, 0, 0, 0]), (1:8, fill(0.125, 8)))
            # The clusters come from the full sample, so the zero assets do not move them.
            clr = clusterise(two, X)
            res = optimise(HierarchicalEqualRiskContribution(; ri = lpm, cle = clr),
                           never(z))
            @test solved(res)
            @test res.w ≈ w atol = tol
        end
    end

    @testset "Every scalariser gives the limit of a small risk" begin
        prx = prior(EmpiricalPrior(), returns(X))
        # The covariance of two constant assets, with `e` as their variance.
        function sigma(e)
            S = copy(prx.sigma)
            S[[3, 6], :] .= 0
            S[:, [3, 6]] .= 0
            S[3, 3] = S[6, 6] = e
            return S
        end
        clr = clusterise(two, X)
        opt = HierarchicalOptimiser(; pe = prx)
        measures(e) = [Variance(; sigma = sigma(e)), ConditionalValueatRisk()]
        for sca in scas
            hrp(e) = optimise(HierarchicalRiskParity(; r = measures(e), sca = sca,
                                                     opt = opt, ser = fixed))
            herc(e) = optimise(HierarchicalEqualRiskContribution(; ri = measures(e),
                                                                 scai = sca, opt = opt,
                                                                 cle = clr))
            for f in (hrp, herc)
                res = f(0.0)
                @test solved(res)
                @test sum(res.w) ≈ 1
                # The distance to the limit is of the order of `e` over a variance, 1e-8.
                @test res.w ≈ f(1e-12).w rtol = 1e-6
            end
        end
    end

    @testset "InverseVolatility" begin
        for sq in (true, false), Y in (X, Float32.(X))
            res = optimise(InverseVolatility(; sq = sq), constant([3, 6], Y))
            @test solved(res)
            @test res.w == eltype(Y)[0, 0, 0.5, 0, 0, 0.5, 0, 0]
        end
        # A fallback no longer replaces the result.
        res = optimise(InverseVolatility(; fb = EqualWeighted()), constant([3]))
        @test res.w == [0, 0, 1, 0, 0, 0, 0, 0]
    end

    @testset "SchurComplementHierarchicalRiskParity" begin
        rdc = constant([3, 6])
        for alg in (NonMonotonicSchurComplement(), MonotonicSchurComplement()),
            gamma in (0.0, 0.5), pdm in (PositiveDefinite(), nothing),
            r in (Variance(), StandardDeviation())

            res = optimise(schur(; gamma_rule = alg, gamma = gamma, pdm = pdm, r = r), rdc)
            @test solved(res)
            @test res.w ≈ [0, 0, 0.5, 0, 0, 0.5, 0, 0] atol = tol
        end
        # Upper bounds that the constant assets cannot fill give weight to the others.
        prc = prior(EmpiricalPrior(), rdc)
        S0 = prc.sigma
        @test iszero(S0[3, 3]) && iszero(S0[6, 6])
        # The constant assets with a variance of `e` in place of zero.
        small(e) = S0 + Diagonal(e .* iszero.(diag(S0)))
        wb = WeightBounds(; lb = fill(0.02, N), ub = fill(0.2, N))
        weights(S; kwargs...) = PO.schur_complement_weights(LowOrderPrior(; X = prc.X,
                                                                          mu = prc.mu,
                                                                          sigma = S),
                                                            [collect(1:N)], wb,
                                                            SchurComplementParameters(;
                                                                                      kwargs...))[1]
        nm = NonMonotonicSchurComplement()
        @test weights(S0; gamma = 0.0, gamma_rule = nm) ≈
              weights(small(1e-12); gamma = 0.0, gamma_rule = nm) rtol = 1e-6
        for alg in (nm, MonotonicSchurComplement()), pdm in (PositiveDefinite(), nothing)
            w = weights(S0; gamma = 0.5, gamma_rule = alg, pdm = pdm)
            @test sum(w) ≈ 1
            @test all(0.02 - 1e-12 .<= w .<= 0.2 + 1e-12)
            @test w[[3, 6]] ≈ [0.2, 0.2]
        end
        # On the path of zero covariances, the first split tends to the same block.
        for (l, r) in ((1:4, 5:8), (5:8, 1:4), (1:4, 5:7), (5:7, 1:4))
            aug(S) = PO.schur_augmentation(S[l, l], S[l, r], S[r, r], 0.5)
            @test aug(S0) ≈ aug(small(1e-14)) rtol = 1e-8
            @test iszero(aug(S0)[findfirst(in((3, 6)), l), :])
        end
        # A solve on the positive block is the solve of the pseudo-inverse.
        C, D = S0[1:4, 1:4], transpose(S0[5:8, 1:4])
        @test PO.positive_variance_solve(C, C, D) ≈ pinv(C) * D rtol = 1e-8
        @test PO.positive_variance_solve(zeros(2, 2), zeros(2, 2), ones(2, 3)) ==
              zeros(2, 3)

        ispd = PO.positive_variance_isposdef
        @test ispd([1.0 0.5; 0.5 1.0])
        @test !ispd([1.0 2.0; 2.0 1.0])
        @test ispd([0.0 0.0; 0.0 1.0])
        @test ispd(zeros(2, 2))
        # A zero variance beside a covariance that is not zero is not positive semidefinite.
        @test !ispd([0.0 0.1; 0.1 1.0])
        @test !ispd([0.0 0.0 0.0; 0.0 1.0 2.0; 0.0 2.0 1.0])
    end

    @testset "The Schur recursion reads the generalised inverse at every split (#3123)" begin
        # Thirteen assets give halves of six and seven, so the step-up matrix is not the
        # identity, and the second split augments blocks of three and of four assets.
        M = 13
        rng2 = StableRNG(3123)
        # The common factor is weak, so each augmented block stays positive definite, and
        # `pdm` changes nothing.
        Y0 = 0.01 .* randn(rng2, 300, M) .+ 0.004 .* randn(rng2, 300)
        wb = WeightBounds(; lb = fill(0.01, M), ub = fill(0.12, M))
        nm = NonMonotonicSchurComplement()
        # The recursion of the definition, with `pinv` in place of each inverse of a block and
        # the full solve against `R`. `blocks` holds the pair of augmented blocks of each split.
        function pinv_recursion(S0, g)
            S, v = copy(S0), ones(M)
            blocks = Vector{Matrix{Float64}}[]
            parts = [collect(1:M)]
            function augment(A, B, C)
                m = PO.symmetric_step_up_matrix(size(A, 1), size(C, 1))
                Q = (I - g * B * pinv(C) * transpose(m)) \
                    (A - g * B * pinv(C) * transpose(B))
                return (Q + transpose(Q)) / 2
            end
            # The variance of the inverse-variance weights. A zero variance takes them all.
            function naive(A)
                d = diag(A)
                u = any(iszero, d) ? float.(iszero.(d)) : inv.(d)
                u ./= sum(u)
                return dot(u, A, u)
            end
            while !isempty(parts)
                parts = [p[k] for p in parts if length(p) > 1
                         for k in (1:div(length(p), 2), (div(length(p), 2) + 1):length(p))]
                for i in 1:2:length(parts)
                    lc, rc = parts[i], parts[i + 1]
                    A, B, C = S[lc, lc], S[lc, rc], S[rc, rc]
                    if length(lc) > 1
                        S[lc, lc] = augment(A, B, C)
                        S[rc, rc] = augment(C, transpose(B), A)
                        push!(blocks, [S[lc, lc], S[rc, rc]])
                    end
                    a, b = naive(S[lc, lc]), naive(S[rc, rc])
                    al = iszero(a + b) ? 0.5 : b / (a + b)
                    wl, wr = PO.split_factor_weight_constraints(al, wb, v, lc, rc)
                    v[lc] .= wl
                    v[rc] .= wr
                end
            end
            return v, blocks
        end
        weights(S, g; kwargs...) = PO.schur_complement_weights(LowOrderPrior(; X = Y0,
                                                                             mu = zeros(M),
                                                                             sigma = S),
                                                               [collect(1:M)], wb,
                                                               SchurComplementParameters(;
                                                                                         gamma = g,
                                                                                         gamma_rule = nm,
                                                                                         kwargs...))[1]
        # No constant, one in each half of each split, two in one half, and two in both.
        for z in (Int[], [1], [5], [8], [13], [2, 5], [8, 13], [5, 13]),
            g in (0.25, 0.5, 0.9)

            Yc = copy(Y0)
            Yc[:, z] .= 0.0003
            S0 = prior(EmpiricalPrior(), returns_of(Yc)).sigma
            @test all(iszero, S0[z, :]) && count(iszero, diag(S0)) == length(z)
            wr, blocks = pinv_recursion(S0, g)
            # The constants keep an exact zero row in the augmented blocks of every split.
            @test sum(b -> count(iszero, diag(b)), blocks[1]) == length(z)
            @test weights(S0, g; pdm = nothing) ≈ wr rtol = 1e-9
            @test weights(S0, g) ≈ wr rtol = 1e-9
            # A constant adds nothing to the blocks of the other assets at the first split.
            A, B, C = S0[1:6, 1:6], S0[1:6, 7:M], S0[7:M, 7:M]
            @test PO.schur_augmentation(A, B, C, g) ≈ blocks[1][1] rtol = 1e-9
            @test PO.schur_augmentation(C, transpose(B), A, g) ≈ blocks[1][2] rtol = 1e-9
            # The second split of each half, on the augmented blocks of the first.
            for (D, l, r, E) in
                ((blocks[1][1], 1:3, 4:6, blocks[2]), (blocks[1][2], 1:3, 4:7, blocks[3]))
                @test PO.schur_augmentation(D[l, l], D[l, r], D[r, r], g) ≈ E[1] rtol = 1e-9
                @test PO.schur_augmentation(D[r, r], D[r, l], D[l, l], g) ≈ E[2] rtol = 1e-9
            end
        end
    end
end
