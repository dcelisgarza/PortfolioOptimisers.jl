const PO = PortfolioOptimisers

# The sweep of `src/05_Moments/32_CrossSectionalFactorModel/01_CrossSectionalRegression_a.jl` and `_b.jl`.
# Each testset states one formula of the file with an oracle that the library does not share:
# the normal equations of the weighted least squares with an explicit column of ones, the
# diagonal of the hat matrix, the weighted Gram matrix of the change of basis, the rank of
# `LinearAlgebra`, and the weighted coefficient of determination written out.
# `test_08j_base_regression.jl` holds the pseudo-inverse oracle per observation, the solve
# algorithms and the refusals, so this file does not repeat them.

const CSRS_Z, CSRS_X, CSRS_W = let rng = StableRNG(694)
    T, N, K = 5, 30, 3
    Z = permutedims(randn(rng, T, N, K), (2, 3, 1))
    X = randn(rng, T, N)
    W = 0.5 .+ rand(rng, T, N)
    W[2, 1:4] .= 0.0
    Z, X, W
end

# The weighted least squares of one observation, solved through its normal equations. The
# column of ones is in the design when `intercept` is true, so the oracle minimises over the
# intercept and the factor returns together, and holds the intercept at zero otherwise.
function csrs_normal_equations(Z, X, W, t; intercept)
    idx = findall(W[t, :] .> 0)
    G = Z[idx, :, t]
    if intercept
        G = hcat(ones(length(idx)), G)
    end
    Wt = Diagonal(W[t, idx])
    beta = (G' * Wt * G) \ (G' * Wt * X[t, idx])
    return intercept ? (beta[1], beta[2:end]) : (0.0, beta)
end

# A member of a caller that reads no factorisation and no workspace, and ignores both slots.
struct CsrsUserSolve <: PortfolioOptimisers.AbstractCrossSectionalSolveAlgorithm end
function PortfolioOptimisers.cross_sectional_solve(::CsrsUserSolve, A, y, ::Integer,
                                                   F = nothing, ws::NamedTuple = (;))
    return PortfolioOptimisers.CrossSectionalSolveResult(A \ y, size(A, 1) - size(A, 2))
end
# A member of a caller that states the four arguments of v0.33 alone.
struct CsrsFourArgSolve <: PortfolioOptimisers.AbstractCrossSectionalSolveAlgorithm end
function PortfolioOptimisers.cross_sectional_solve(::CsrsFourArgSolve, A, y, ::Integer)
    return PortfolioOptimisers.CrossSectionalSolveResult(A \ y, size(A, 1) - size(A, 2))
end
# A member of a caller that returns the named tuple of v0.33 (#2093).
struct CsrsNamedTupleSolve <: PortfolioOptimisers.AbstractCrossSectionalSolveAlgorithm end
function PortfolioOptimisers.cross_sectional_solve(::CsrsNamedTupleSolve, A, y, ::Integer,
                                                   F = nothing, ws::NamedTuple = (;))
    return (; f = A \ y, edof = size(A, 1) - size(A, 2))
end
# The two fields of an answer of a solve, which a test compares as a whole.
csrs_parts(r::PortfolioOptimisers.CrossSectionalSolveResult) = (r.f, r.edof)
# A design of `m` rows and `k` columns whose condition number is `c`.
function csrs_conditioned(rng, m, k, c)
    U = Matrix(qr(randn(rng, m, k)).Q)[:, 1:k]
    V = Matrix(qr(randn(rng, k, k)).Q)
    return U * Diagonal(exp10.(range(0, -log10(c); length = k))) * V'
end

@testset "Cross-sectional regression: the sweep (#694)" begin
    Z, X, W = CSRS_Z, CSRS_X, CSRS_W
    N, K, T = size(Z)

    @testset "The fit minimises over the intercept and the factor returns together" begin
        for intercept in (false, true),
            cre in (CrossSectionalLinearRegression(; intercept = intercept),
                    CrossSectionalTargetRegression(; intercept = intercept))

            csr = cross_sectional_regression(cre, Z, X, W)
            for t in 1:T
                b, f = csrs_normal_equations(Z, X, W, t; intercept = intercept)
                @test csr.f[t, :]≈f atol=1e-12
                if intercept
                    @test csr.b[t]≈b atol=1e-12
                end
                # The residual is the return less the intercept and the systematic part.
                @test csr.eps[t, :] ≈ X[t, :] .- b .- Z[:, :, t] * f
            end
            @test intercept ? !isnothing(csr.b) : isnothing(csr.b)
            # Observation 2 lost the four assets of zero weight.
            @test csr.n == [N, N - 4, N, N, N]
        end
        # A small move of the intercept or of the factor returns raises the objective.
        csr = cross_sectional_regression(CrossSectionalLinearRegression(; intercept = true),
                                         Z, X, W)
        obj(b, f) = sum(W[1, i] * (X[1, i] - b - dot(Z[i, :, 1], f))^2 for i in 1:N)
        o0 = obj(csr.b[1], csr.f[1, :])
        rng = StableRNG(6941)
        @test all(obj(csr.b[1] + 1e-3 * randn(rng), csr.f[1, :] + 1e-3 * randn(rng, K)) >
                  o0 for _ in 1:100)
    end

    @testset "The leverage mark is a diagonal entry of one of the hat matrix" begin
        # Asset 4 is the only member of the second level of a one-hot family.
        A = zeros(6, 2)
        A[:, 1] .= 1.0
        A[4, 2] = 1.0
        for w in ([1.0, 2.0, 1.0, 3.0, 1.0, 0.5], ones(6))
            D = A .* sqrt.(w)
            h = diag(D * pinv(D))
            @test h[4] ≈ 1
            @test all(<(1 - 1e-3), h[[1, 2, 3, 5, 6]])
            # A positive weight moves no row into or out of the span of the others.
            @test PO.cross_sectional_leverage_one(A, w, false) == (h .≈ 1)
        end
        # The intercept puts the column `sqrt.(w)` in front of the design. The verb reads the
        # exposures centred on their weighted means, as the regression hands them over.
        w = [1.0, 2.0, 1.0, 3.0, 1.0, 0.5]
        Di = hcat(sqrt.(w), A[:, 2:2] .* sqrt.(w))
        Ac = A[:, 2:2] .- (w' * A[:, 2:2]) ./ sum(w)
        @test PO.cross_sectional_leverage_one(Ac, w, true) == (diag(Di * pinv(Di)) .≈ 1)
        # A random design has no row of leverage one.
        rng = StableRNG(6942)
        Ar = randn(rng, 12, 3)
        wr = 0.2 .+ rand(rng, 12)
        Dr = Ar .* sqrt.(wr)
        @test maximum(diag(Dr * pinv(Dr))) < 0.9
        @test !any(PO.cross_sectional_leverage_one(Ar, wr, false))
    end

    @testset "The change of basis of a target gives a weighted Gram matrix of one" begin
        rng = StableRNG(6943)
        A = randn(rng, 20, 4)
        w = 0.2 .+ rand(rng, 20)
        D = A .* sqrt.(w)
        F = qr(D, ColumnNorm())
        M = F.P / UpperTriangular(F.R)
        @test (A * M)' * Diagonal(w) * (A * M) ≈ I
        # A least-squares target fitted on the new basis and mapped back gives the
        # coefficients of the weighted least squares.
        tgt = PO.factory(LinearModel(), PO.StatsBase.aweights(w))
        y = randn(rng, 20)
        fit = PO.cross_sectional_target_coef(tgt, A, y, D)
        @test fit.f ≈ pinv(D) * (y .* sqrt.(w))
        # The change of basis keeps the span, so the fit spends the four columns.
        @test fit.edof == 20 - 4
    end

    @testset "The residual count is the trace of the residual maker of each fit" begin
        # The oracle is `n_t - tr(H_t)` with the hat matrix written out through `pinv`, with the
        # column `sqrt.(w)` in front under an intercept. A least-squares fit is a projection,
        # so the trace is the rank of the design, and a dependent column spends nothing.
        function trace_count(Z, W, t; intercept)
            idx = findall(W[t, :] .> 0)
            D = Z[idx, :, t] .* sqrt.(W[t, idx])
            D = intercept ? hcat(sqrt.(W[t, idx]), D) : D
            return length(idx) - round(Int, tr(D * pinv(D)))
        end
        Zd = copy(Z)
        Zd[:, 3, :] = Zd[:, 1, :] .- 2 .* Zd[:, 2, :]
        for Zc in (Z, Zd), intercept in (false, true),
            alg in
            (PseudoInverseFallback(), DependentColumnDrop(), RankDeficiencyRefusal(),
             UncheckedSolve()),
            mk in (a -> CrossSectionalLinearRegression(; solve = a, intercept = intercept),
                   a -> CrossSectionalTargetRegression(; solve = a, intercept = intercept),
                   a -> CrossSectionalTargetRegression(; target = GeneralisedLinearModel(),
                                                       solve = a, intercept = intercept))

            # A rank-deficient design refuses under `RankDeficiencyRefusal`. Unchecked, the pivot
            # of `GLM` drops the dependent column, and the fit of `GLM` counts the rank that the
            # pivot keeps.
            if Zc === Zd && alg isa RankDeficiencyRefusal
                continue
            end
            cre = mk(alg)
            csr = cross_sectional_regression(cre, Zc, X, W)
            @test csr.edof == [trace_count(Zc, W, t; intercept = intercept) for t in 1:T]
            @test eltype(csr.edof) == eltype(csr.f)
        end
        @test cross_sectional_regression(CrossSectionalLinearRegression(), Zd, X, W).edof ==
              [N, N - 4, N, N, N] .- 2
        # A fit of `GLM` spends the rank that its pivot keeps, with a dispersion parameter of
        # its family, as a `LinearModel` has, and with none, as a Poisson fit has.
        w1 = PO.StatsBase.aweights(W[1, :])
        for tgt in (LinearModel(), GeneralisedLinearModel(),
                    GeneralisedLinearModel(; args = (PO.Distributions.Poisson(),)))
            m = PO.StatsAPI.fit(PO.factory(tgt, w1), Zd[:, :, 1],
                                round.(abs.(10 .* X[1, :])))
            @test PO.residual_count(m, Zd[:, :, 1]) === N - 2
        end
        # An observation with no eligible asset spends nothing, the intercept included.
        W0 = copy(W)
        W0[3, :] .= 0.0
        csr0 = cross_sectional_regression(CrossSectionalLinearRegression(;
                                                                         intercept = true),
                                          Z, X, W0)
        @test csr0.edof[3] == 0
        @test csr0.edof[[1, 2, 4, 5]] == [N, N - 4, N, N] .- (K + 1)
        # A penalised period spends the count that its own fit states, read off a refit of
        # the centred observation, and the intercept spends one more (#1900).
        tgt = ElasticNet(; strength = FixedStrength(; gamma = 0.05))
        for intercept in (false, true), alg in (DependentColumnDrop(), UncheckedSolve())
            cre = CrossSectionalTargetRegression(; target = tgt, solve = alg,
                                                 intercept = intercept)
            csr = cross_sectional_regression(cre, Z, X, W)
            for t in 1:T
                idx = findall(W[t, :] .> 0)
                w, A, y = W[t, idx], Z[idx, :, t], X[t, idx]
                if intercept
                    A = A .- (A' * w / sum(w))'
                    y = y .- dot(w, y) / sum(w)
                end
                m = PO.StatsAPI.fit(PO.factory(tgt, PO.StatsBase.aweights(w)), A, y)
                @test csr.edof[t] ≈ PO.residual_count(m, A) - intercept
                @test csr.f[t, :] ≈ PO.StatsAPI.coef(m)
                # The penalty spends less than the columns and the intercept.
                @test csr.edof[t] > length(idx) - K - intercept
            end
        end
    end

    @testset "The rank test is the one of a pivoted QR" begin
        # `LinearAlgebra.rank(::QRPivoted)` exists from Julia 1.12, and the verb writes the
        # same test out for 1.11.
        if VERSION >= v"1.12"
            rng = StableRNG(6944)
            for _ in 1:200
                m, n = rand(rng, 1:12), rand(rng, 1:6)
                B = randn(rng, m, n)
                if n > 1 && rand(rng) < 0.5
                    B[:, end] = B[:, 1] .+ 10.0^(-rand(rng, 6:17)) .* randn(rng, m)
                end
                S = B ./ map(b -> iszero(b) ? 1.0 : norm(b), eachcol(B))'
                @test PO.cross_sectional_rank(B) ==
                      rank(qr(S, ColumnNorm()); rtol = max(m, n) * eps())
            end
        end
        # The test keeps every column up to a condition number of about 1 / (n eps): eight
        # factors of 50 assets keep their rank at a condition number of 1e13, and lose one at 1e17.
        rng = StableRNG(6945)
        Kc = 8
        Q1 = Matrix(qr(randn(rng, 50, Kc)).Q)[:, 1:Kc]
        Q2 = Matrix(qr(randn(rng, Kc, Kc)).Q)
        design(c) = Q1 * Diagonal([1.0; fill(1 / c, Kc - 1)]) * Q2'
        @test PO.cross_sectional_rank(design(1e13)) == Kc
        @test PO.cross_sectional_rank(design(1e17)) < Kc
    end

    @testset "One factorisation gives the rank, the solve and the pivot (#1970)" begin
        # `A \ y` factorises a tall design by a pivoted QR and a square one by LU. The solve
        # through the factorisation that the rank test took scales the columns of a tall design
        # first, so it equals `A \ y` to rounding there, and bit for bit on a square one.
        rng = StableRNG(1970)
        for (m, n) in ((30, 5), (6, 6), (9, 1))
            A = randn(rng, m, n)
            y = randn(rng, m)
            F = PO.cross_sectional_qr(A, nothing)
            f = PO.cross_sectional_full_solve(F, A, y)
            @test m == n ? f == A \ y : isapprox(f, A \ y; rtol = 1e-13)
            for alg in
                (PseudoInverseFallback(), RankDeficiencyRefusal(), DependentColumnDrop())
                @test PO.cross_sectional_solve(alg, A, y, 1).f == f
            end
        end
        A = randn(rng, 20, 4)
        A[:, 4] = A[:, 1] + A[:, 2]
        y = randn(rng, 20)
        F = PO.cross_sectional_qr(A, nothing)
        r = PO.cross_sectional_rank(A; F = F)
        @test r == 3
        @test_throws ArgumentError PO.assert_cross_sectional_rank(A, 7; F = F)
        fit = PO.cross_sectional_solve(DependentColumnDrop(), A, y, 1)
        keep = PO.cross_sectional_kept_columns(F, r)
        @test fit.f[keep] ≈ A[:, keep] \ y rtol = 1e-13
        @test all(iszero, fit.f[setdiff(1:4, keep)])
    end

    @testset "The leverage is read off the triangular factor of the solve (#1971)" begin
        rng = StableRNG(1971)
        # A style and a one-hot family of three levels, whose second level has one member.
        lvl = [1, 1, 1, 2, 3, 3, 3, 3, 1, 3]
        A = hcat(randn(rng, 10), [lvl[i] == j ? 1.0 : 0.0 for i in 1:10, j in 1:3])
        w = 0.2 .+ rand(rng, 10)
        D = A .* sqrt.(w)
        h = diag(D * pinv(D))
        F = PO.cross_sectional_qr(D, nothing)
        r = PO.cross_sectional_rank(D; F = F)
        @test PO.cross_sectional_leverage(D, F, r)≈h atol=1e-14
        mark = PO.cross_sectional_leverage_one(A, w, false; D = D, F = F)
        @test mark == PO.cross_sectional_leverage_one(A, w, false) == (h .≈ 1)
        @test findall(mark) == [4]
        # Under an intercept, the centred design is orthogonal to `sqrt.(w)`, so the leverage
        # is the one of the centred design plus `w / sum(w)`, the hat of `[sqrt.(w) D]`.
        Ac = A .- (w' * A) ./ sum(w)
        Dc = Ac .* sqrt.(w)
        Fc = PO.cross_sectional_qr(Dc, nothing)
        Di = hcat(sqrt.(w), D)
        @test PO.cross_sectional_leverage(Dc, Fc, PO.cross_sectional_rank(Dc; F = Fc)) .+
              w ./ sum(w)≈diag(Di * pinv(Di)) atol=1e-13
        @test PO.cross_sectional_leverage_one(Ac, w, true) == (diag(Di * pinv(Di)) .≈ 1)
        # Past a condition number of eps^(-1/4), the verb forms Q from the reflectors, and
        # the leverage is the hat of the design in both branches. The oracle is the row norm
        # of the left singular vectors, because `B * pinv(B)` loses about `c * eps` at a
        # condition number of `c`. A perturbation of rounding size moves the hat of the design
        # by about `c * eps` too, so each form has that error. The largest is a quarter of it.
        for c in (1e2, 1e6, 1e10)
            B = csrs_conditioned(rng, 40, 6, c)
            FB = PO.cross_sectional_qr(B, nothing)
            @test PO.cross_sectional_leverage(B, FB, 6)≈vec(sum(abs2, svd(B).U; dims = 2)) atol=c *
                                                                                                eps()
        end
        @test PO.cross_sectional_leverage(zeros(4, 2),
                                          PO.cross_sectional_qr(zeros(4, 2), nothing), 0) ==
              zeros(4)
    end

    @testset "The buffers of a task give the bits of the allocating forms" begin
        # The loop factorises into a buffer `Q`, gathers the pivoted columns into a buffer
        # `G`, each a view of the first rows of a larger matrix as a task holds them, and
        # solves in a work vector `b` longer than the design.
        rng = StableRNG(19731)
        pif = PseudoInverseFallback()
        for T in (Float64, Float32)
            D = randn(rng, T, 9, 4)
            Q = view(fill(T(NaN), 12, 4), 1:9, :)
            G = view(fill(T(NaN), 12, 4), 1:9, :)
            F0 = PO.cross_sectional_qr(D, nothing)
            F1 = PO.cross_sectional_shared_qr(trues(1, 9), nothing, NormalEquationsSolve(),
                                              D, Q)
            @test F1.qr.factors == F0.qr.factors && F1.qr.τ == F0.qr.τ && F1.qr.p == F0.qr.p
            @test F1.norms == F0.norms ≈ norm.(eachcol(D))
            # With no mask, a member that reads a `QR` gets one, and one that reads none
            # gets `nothing`.
            F2 = PO.cross_sectional_shared_qr(nothing, nothing, pif, D, Q)
            @test F2.qr.factors == F0.qr.factors && F2.qr.p == F0.qr.p
            @test isnothing(PO.cross_sectional_shared_qr(nothing, nothing,
                                                         NormalEquationsSolve(), D, Q))
            r = PO.cross_sectional_rank(D; F = F0)
            @test PO.cross_sectional_leverage(D, F1, r; G = G) ==
                  PO.cross_sectional_leverage(D, F0, r)
            p = F0.qr.p[1:2]
            @test PO.cross_sectional_pivot_columns(G, D, p) ==
                  PO.cross_sectional_pivot_columns(nothing, D, p) ==
                  D[:, p]
            # The work vector gives the bits of the solve without one, tall and wide, and a
            # work vector of another element type is not read.
            y = randn(rng, T, 9)
            b = fill(T(NaN), 12)
            ws = (; b = b, gram = fill(T(NaN), 4, 4), v = fill(T(NaN), 4))
            f0 = PO.cross_sectional_full_solve(F0, D, y)
            @test PO.cross_sectional_full_solve(F1, D, y, b) == f0
            @test f0 ≈ D \ y
            @test csrs_parts(PO.cross_sectional_solve(pif, D, y, 1, F1, ws)) ==
                  csrs_parts(PO.cross_sectional_solve(pif, D, y, 1))
            Dw, yw = randn(rng, T, 3, 4), randn(rng, T, 3)
            fw = csrs_parts(PO.cross_sectional_solve(pif, Dw, yw, 1))
            @test csrs_parts(PO.cross_sectional_solve(pif, Dw, yw, 1, nothing, ws)) == fw
            @test first(fw) ≈ pinv(Dw) * yw
            @test PO.cross_sectional_full_solve(F0, D, y, zeros(BigFloat, 12)) == f0
            # The normal equations: the Gram matrix and its factor in `gram`, the right side
            # in `v`, each with the bits of `cholesky` and `C \ (A' * y)`.
            C0 = PO.cross_sectional_gram_factor(D)
            C1 = PO.cross_sectional_gram_factor(D, ws.gram)
            # The factor is the upper triangle. `cholesky` leaves the strict lower triangle of
            # its copy uninitialised and the buffer keeps the Gram matrix there, and no reader
            # of the factorisation reads it.
            @test C1.U == C0.U && C1.piv == C0.piv && C1.rank == C0.rank
            @test isnothing(PO.cross_sectional_gram_factor(zeros(T, 0, 4), ws.gram))
            @test PO.cross_sectional_normal_solve(C1, D, y, ws.v) == C0 \ (D' * y)
            nes = NormalEquationsSolve()
            @test csrs_parts(PO.cross_sectional_solve(nes, D, y, 1, F1, ws)) ==
                  csrs_parts(PO.cross_sectional_solve(nes, D, y, 1))
            # A rank-deficient design falls back to the pseudo-inverse with the same `QR`.
            Dd = hcat(D[:, 1:3], D[:, 1])
            @test csrs_parts(PO.cross_sectional_solve(nes, Dd, y, 1,
                                                      PO.cross_sectional_qr(Dd, nothing),
                                                      ws)) ==
                  csrs_parts(PO.cross_sectional_solve(pif, Dd, y, 1))
            # A member of a caller takes the six arguments in one method and ignores `F`
            # and `ws` (#2093).
            @test csrs_parts(PO.cross_sectional_solve(CsrsUserSolve(), D, y, 1, F1, ws)) ==
                  csrs_parts(PO.cross_sectional_solve(CsrsUserSolve(), D, y, 1))
        end
    end

    @testset "A fit with no leverage check marks nothing and keeps every answer (#1971)" begin
        # The lone member of a level of a one-hot family has a leverage of one.
        rng = StableRNG(19712)
        Tl, Nl = 4, 12
        lvl = [i == 1 ? 2 : 1 for i in 1:Nl]
        Zl = zeros(Nl, 3, Tl)
        Zl[:, 1, :] .= permutedims(randn(rng, Tl, Nl))
        for i in 1:Nl
            Zl[i, 1 + lvl[i], :] .= 1.0
        end
        Xl = randn(rng, Tl, Nl)
        Wl = 0.5 .+ rand(rng, Tl, Nl)
        for intercept in (false, true),
            mk in (CrossSectionalLinearRegression, CrossSectionalTargetRegression)

            on = cross_sectional_regression(mk(; intercept = intercept), Zl, Xl, Wl)
            off = cross_sectional_regression(mk(; intercept = intercept, leverage = false),
                                             Zl, Xl, Wl)
            @test isnothing(off.h1)
            @test all(on.h1[:, 1])
            @test all(iszero, on.eps[on.h1])
            @test off.f == on.f
            @test off.b == on.b
            @test off.edof == on.edof
            @test off.eps[.!on.h1] == on.eps[.!on.h1]
        end
        @test !CrossSectionalLinearRegression(; leverage = false).leverage
        @test CrossSectionalTargetRegression().leverage
    end

    @testset "NormalEquationsSolve solves a well-conditioned design and no other (#1971)" begin
        rng = StableRNG(19713)
        NE, PIF = NormalEquationsSolve(), PseudoInverseFallback()
        A = randn(rng, 40, 5)
        y = randn(rng, 40)
        fit = PO.cross_sectional_solve(NE, A, y, 1)
        @test fit.f≈A \ y rtol=1e-12
        @test fit.edof == 35
        @test !isnothing(PO.cross_sectional_gram_factor(A))
        # A member that reads no QR drops the fifth argument.
        @test csrs_parts(PO.cross_sectional_solve(NE, A, y, 1,
                                                  PO.cross_sectional_qr(A, nothing))) ==
              csrs_parts(fit)
        # A design whose condition number is above eps^(-1/4), a rank-deficient design and an
        # empty design take the answer of the default.
        Ad = copy(A)
        Ad[:, 5] = Ad[:, 1] .+ Ad[:, 2]
        for B in (csrs_conditioned(rng, 40, 5, 1e6), Ad, zeros(0, 5), zeros(40, 0))
            yB = randn(rng, size(B, 1))
            @test isnothing(PO.cross_sectional_gram_factor(B))
            @test csrs_parts(PO.cross_sectional_solve(NE, B, yB, 1)) ==
                  csrs_parts(PO.cross_sectional_solve(PIF, B, yB, 1))
        end
        # The test reads the condition number of the design: 1e3 passes and 1e5 fails.
        @test !isnothing(PO.cross_sectional_gram_factor(csrs_conditioned(rng, 40, 5, 1e3)))
        @test isnothing(PO.cross_sectional_gram_factor(csrs_conditioned(rng, 40, 5, 1e5)))
        # A design on a Kahan matrix has a ratio of the pivots far below its condition number:
        # 385 against 3.2e7 here, and the normal equations would keep two digits (R37 of
        # #1817). The estimate of the triangular factor refuses it. The bound is the one of
        # the element type, so in `BigFloat`, whose epsilon^(-1/4) is about 2.7e19, it passes.
        K, s, c = 28, sin(1.0), cos(1.0)
        Rk = Diagonal([s^(i - 1) * (1 - 1e-10)^(i - 1) for i in 1:K]) *
             (Matrix(1.0I, K, K) .- c .* triu(ones(K, K), 1))
        Dk = Matrix(qr(randn(rng, 60, K)).Q)[:, 1:K] * Rk
        yk = randn(rng, 60)
        Ck = cholesky(Hermitian(Dk' * Dk), RowMaximum(); check = false)
        @test Ck.rank == K && abs(Ck.U[1, 1] / Ck.U[K, K]) < 1e3 && cond(Dk) > 1e7
        @test !PO.cross_sectional_gram_conditioned(Ck, K)
        @test isnothing(PO.cross_sectional_gram_factor(Dk))
        @test isnothing(PO.cross_sectional_gram_factor(Dk, zeros(K, K)))
        @test !isnothing(PO.cross_sectional_gram_factor(big.(Dk)))
        @test csrs_parts(PO.cross_sectional_solve(NE, Dk, yk, 1)) ==
              csrs_parts(PO.cross_sectional_solve(PIF, Dk, yk, 1))
        # A rank below the column count is refused before the estimate reads the factor.
        Gd = Hermitian(Ad' * Ad)
        Cd = cholesky(Gd, RowMaximum(); tol = sqrt(eps()) * maximum(diag(Gd)),
                      check = false)
        @test Cd.rank == 4
        @test !PO.cross_sectional_gram_conditioned(Cd, 5)
        # A whole fit agrees with the default to rounding, under both members and both
        # leverage settings, and the target falls back on a rank-deficient observation.
        for intercept in (false, true), leverage in (false, true)
            ref = cross_sectional_regression(CrossSectionalLinearRegression(; intercept), Z,
                                             X, W)
            for mk in (CrossSectionalLinearRegression, CrossSectionalTargetRegression)
                csr = cross_sectional_regression(mk(; solve = NE, intercept, leverage), Z,
                                                 X, W)
                @test csr.f≈ref.f rtol=1e-10
                @test csr.edof == ref.edof
                @test isnothing(csr.h1) == !leverage
            end
        end
        Zd = copy(Z)
        Zd[:, 3, :] = Zd[:, 1, :] .+ Zd[:, 2, :]
        for mk in (CrossSectionalLinearRegression, CrossSectionalTargetRegression)
            @test cross_sectional_regression(mk(; solve = NE), Zd, X, W).f ==
                  cross_sectional_regression(mk(; solve = PIF), Zd, X, W).f
        end
    end

    @testset "A member of a caller reads no factorisation (#1971)" begin
        # The regression hands the QR of its leverage check as a fifth argument, and the
        # member ignores it. A member that states four arguments alone has no method for
        # the call of the regression (#2093).
        A = CSRS_Z[:, :, 1]
        y = CSRS_X[1, :]
        @test csrs_parts(PO.cross_sectional_solve(CsrsUserSolve(), A, y, 1,
                                                  PO.cross_sectional_qr(A, nothing))) ==
              csrs_parts(PO.cross_sectional_solve(CsrsUserSolve(), A, y, 1))
        @test_throws MethodError PO.cross_sectional_solve(CsrsFourArgSolve(), A, y, 1,
                                                          PO.cross_sectional_qr(A, nothing),
                                                          (;))
        csr = cross_sectional_regression(CrossSectionalLinearRegression(;
                                                                        solve = CsrsUserSolve()),
                                         Z, X, W)
        @test csr.f ≈ cross_sectional_regression(CrossSectionalLinearRegression(;
                                                                    solve = UncheckedSolve()),
                                     Z, X, W).f
    end

    @testset "A solve answers a CrossSectionalSolveResult that checks its count (#2093)" begin
        rng = StableRNG(20931)
        A = randn(rng, 12, 3)
        A[:, 3] = A[:, 1] .+ A[:, 2]
        y = randn(rng, 12)
        w = fill(1.0, 12)
        tgt = PO.factory(LinearModel(), PO.StatsBase.aweights(w))
        obs = (; A = A, y = y, D = A, t = 1, F = nothing)
        for alg in (UncheckedSolve(), PseudoInverseFallback(), DependentColumnDrop(),
                    NormalEquationsSolve())
            @test PO.cross_sectional_solve(alg, A, y, 1) isa PO.CrossSectionalSolveResult
        end
        for alg in (UncheckedSolve(), PseudoInverseFallback(), DependentColumnDrop(),
                    NormalEquationsSolve())
            @test PO.cross_sectional_target_solve(alg, tgt, obs) isa
                  PO.CrossSectionalSolveResult
        end
        @test PO.cross_sectional_target_coef(tgt, A[:, 1:2], y, A[:, 1:2]) isa
              PO.CrossSectionalSolveResult
        r = PO.CrossSectionalSolveResult(; f = [0.5, -0.25], edof = 3)
        @test csrs_parts(r) == ([0.5, -0.25], 3)
        @test (; f = r.f, edof = r.edof) == (; f = [0.5, -0.25], edof = 3)
        # A fit of more columns than rows spends more parameters than it has rows.
        @test PO.CrossSectionalSolveResult([1.0, 2.0, 3.0], -1).edof == -1
        @test_throws DomainError PO.CrossSectionalSolveResult([0.5], NaN)
        @test_throws DomainError PO.CrossSectionalSolveResult(; f = [0.5], edof = Inf)
        # The regression refuses the named tuple of a member that predates the type.
        old = CrossSectionalLinearRegression(; solve = CsrsNamedTupleSolve())
        @test_throws MethodError PO.cross_sectional_coefficients(old, A[:, 1:2], y, w, 1)
    end

    @testset "The units and the size of a cross-section do not move the rank (#3192)" begin
        solves = (PseudoInverseFallback(), RankDeficiencyRefusal(), UncheckedSolve(),
                  DependentColumnDrop(), NormalEquationsSolve())
        relerr(a, b) = maximum(abs.((a .- b) ./ b))
        # A design of full rank keeps its rank and its digits in every unit of a column, the
        # squares of whose norm leave the range of the type among them. The oracle is the
        # least squares of the same numbers in 256 bits.
        for (Tv, us, tol) in
            ((Float64, (1e-200, 1e-12, 1e-6, 1.0, 1e6, 1e12, 1e18, 1e200), 1e-12),
             (Float32, (1.0f-12, 1.0f0, 1.0f6, 1.0f12), 2e-5))
            rng = StableRNG(3192)
            for u in us
                A = Tv.(hcat(ones(60), randn(rng, 60, 2))) .* Tv[1 1 u]
                w = Tv.(exp.(randn(rng, 60)))
                y = Tv.(randn(rng, 60))
                D = A .* sqrt.(w)
                yw = y .* sqrt.(w)
                Db = big.(D)
                fb = (Db' * Db) \ (Db' * big.(yw))
                @test PO.cross_sectional_rank(D) == 3
                for alg in solves
                    @test relerr(PO.cross_sectional_solve(alg, D, yw, 1).f, fb) < tol
                end
                tgt = CrossSectionalTargetRegression()
                @test relerr(PO.cross_sectional_coefficients(tgt, A, y, w, 1).f, fb) < tol
                # The variance of a coefficient holds the inverse square of its unit.
                if 1e-100 < u < 1e100
                    V = zeros(Tv, 2, 3)
                    vb = diag(inv(Db' * Db))
                    @test PO.cross_sectional_inverse_diagonal!(V, D, 1) == 3
                    @test relerr(V[1, :], vb) < tol
                    @test PO.cross_sectional_gram_inverse_diagonal!(V, D' * D, 2) == 3
                    @test relerr(V[2, :], vb) < 10 * tol
                end
            end
        end
        # A market and two levels that cover it have rank two in exact arithmetic. The
        # residual of the third column grows with the assets, and the tolerance of the smaller
        # dimension read rank three at about one observation in five, whose factor returns
        # then reached 1e11. The least-norm answer has a closed form: the two level means are
        # `m + u` and `m + v`, so `m` is a third of their sum.
        for (Tv, tol) in ((Float64, 1e-14), (Float32, 1e-5))
            rng = StableRNG(1)
            n = 1000
            A = Tv[k == 1 || mod1(i, 2) == k - 1 for i in 1:n, k in 1:3]
            for t in 1:40
                w = Tv.(exp.(2 .* randn(rng, n)))
                y = Tv.(0.01 .* randn(rng, n))
                D = A .* sqrt.(w)
                @test PO.cross_sectional_rank(D) == 2
                a, b = [sum(big.(w[j:2:n]) .* y[j:2:n]) / sum(big.(w[j:2:n])) for j in 1:2]
                f = PO.cross_sectional_solve(PseudoInverseFallback(), D, y .* sqrt.(w), t).f
                m = (a + b) / 3
                @test maximum(abs, f .- [m, a - m, b - m]) < tol
            end
        end
        # A dependent pair beside a column in small units. The norm of the answer reads the
        # units of the caller, so it is the pseudo-inverse of the design at rank three, and
        # every reader takes that rank.
        rng = StableRNG(31920)
        A = hcat(ones(60), Float64.(mod1.(1:60, 2) .== 1), Float64.(mod1.(1:60, 2) .== 2),
                 1e6 .* randn(rng, 60))
        w = 0.5 .+ rand(rng, 60)
        y = randn(rng, 60)
        D = A .* sqrt.(w)
        yw = y .* sqrt.(w)
        Db = big.(D[:, [1, 2, 4]])
        g = (Db' * Db) \ (Db' * big.(yw))
        z = [1, -1, -1, 0]
        fb = [g[1], g[2], 0, g[3]] .- z .* (g[1] - g[2]) ./ 3
        for alg in (PseudoInverseFallback(), UncheckedSolve(), NormalEquationsSolve())
            fit = PO.cross_sectional_solve(alg, D, yw, 1)
            @test fit.f ≈ fb rtol = 1e-13
            @test fit.edof == 57
        end
        @test PO.cross_sectional_coefficients(CrossSectionalTargetRegression(), A, y, w,
                                              1).f ≈ fb rtol = 1e-13
        B = reshape(A, 60, 4, 1)
        @test PO.cross_sectional_score_regressors(nothing, B, permutedims(w)) == [3]
        # The dependent factors are not identified, in the design and in its Gram matrix, and
        # the unit of the fourth does not hide that.
        V = zeros(2, 4)
        @test PO.cross_sectional_inverse_diagonal!(V, D, 1) == 3
        @test PO.cross_sectional_gram_inverse_diagonal!(V, D' * D, 2) == 3
        @test all(isinf, V[:, 1:3]) && all(isfinite, V[:, 4])
        Du = D .* [1.0 1.0e6 1.0 1.0]
        @test PO.cross_sectional_inverse_diagonal!(V, Du, 1) == 3
        @test all(isinf, V[1, 1:3])
        # Of a dependent pair the drop keeps the column of larger norm, also beside an
        # independent column so small that the rounding of the pair is larger than it.
        x = randn(rng, 40)
        for (scales, dropped) in (((1.0, 2.0), 1), ((2.0, 1.0), 2), ((1e18, 2e18), 1))
            Dk = hcat(scales[1] .* x, scales[2] .* x, 1e-3 .* randn(rng, 40), zeros(40))
            F = PO.cross_sectional_qr(Dk, nothing)
            @test PO.cross_sectional_rank(Dk; F = F) == 2
            @test PO.cross_sectional_kept_columns(F, 2) == [3 - dropped, 3]
            fd = PO.cross_sectional_solve(DependentColumnDrop(), Dk, x, 1).f
            @test fd[3 - dropped] ≈ 1 / scales[3 - dropped] && fd[dropped] == 0
        end
        # Given the market, the residuals of two levels that cover it have one norm. The drop
        # then takes the later level at each observation, where rounding once chose it.
        A = Float64[k == 1 || mod1(i, 2) == k - 1 for i in 1:1000, k in 1:3]
        for t in 1:40
            Dt = A .* sqrt.(exp.(randn(rng, 1000)))
            Ft = PO.cross_sectional_qr(Dt, nothing)
            @test PO.cross_sectional_kept_columns(Ft, 2) == [1, 2]
        end
        # On a design of lower rank, the rounding of a column in large units must not reach the
        # factor in small units. `x` and `2x` share one coefficient, and `z` has its own. The
        # kept columns hold on a cross-section of two assets too, whose triangular factor has
        # no row for the rounding.
        for (Tv, tol) in ((Float64, 1e-11), (Float32, 1e-3)),
            u in (1e-30, 1e-17, 1e-8, 1e8, 1e17, 1e30), n in (2, 60)

            Tv(u)^2 > 0 || continue
            rng = StableRNG(31921)
            for _ in 1:20
                x = randn(rng, Tv, n) .+ 1
                z = randn(rng, Tv, n)
                y = randn(rng, Tv, n)
                Du = hcat(x, 2 .* x, Tv(u) .* z)
                F = PO.cross_sectional_qr(Du, nothing)
                @test PO.cross_sectional_rank(Du; F = F) == 2
                @test PO.cross_sectional_kept_columns(F, 2) == [2, 3]
                if n > 2
                    g = big.(hcat(x, Du[:, 3])) \ big.(y)
                    fu = [g[1] / 5, 2 * g[1] / 5, g[2]]
                    @test relerr(PO.cross_sectional_solve(PseudoInverseFallback(), Du, y,
                                                          1).f, fu) < tol
                    M, N = PO.cross_sectional_coefficient_map(F, 2)
                    Q1 = F.qr.Q * Matrix{Tv}(I, n, 2)
                    @test relerr(M * (Q1' * y), fu) < tol
                    @test abs.(N) ≈ [2, 1, 0] ./ sqrt(Tv(5))
                end
            end
        end
    end

    @testset "The kept columns hold the rank when the units take an ill-conditioned pivot (#3192)" begin
        # A design of rank `r` in units far apart, whose second column can almost depend on the
        # first one.
        function pair_design(Tv, seed)
            rng = StableRNG(seed)
            K = rand(rng, 3:12)
            r = rand(rng, 1:(K - 1))
            n = rand(rng, (r + 1, 20, 200))
            Bk = randn(rng, Tv, n, r)
            C = randn(rng, Tv, r, K - r)
            if rand(rng) < 0.4
                C .*= rand(rng, (0, 1), size(C))
            end
            if r > 1 && rand(rng) < 0.5
                e = Tv(10)^rand(rng, (Tv == Float64 ? -9 : -3):-1)
                Bk[:, 2] = Bk[:, 1] .+ e .* Bk[:, 2]
            end
            Dk = hcat(Bk, Bk * C)[:, sortperm(rand(rng, K))]
            L = Tv == Float64 ? 20 : 12
            Dk .*= transpose(Tv(10) .^ rand(rng, rand(rng, Bool) ? ((-L):L) : (-1:1), K))
            return Dk
        end
        # Columns in large units that each almost depend on the ones before it, and columns in
        # small units that span the same space.
        function chain_design(Tv, seed)
            rng = StableRNG(seed)
            r = rand(rng, 3:6)
            m = rand(rng, 1:3)
            n = rand(rng, (2 * r + 1, 60))
            Zk = randn(rng, Tv, n, r)
            Xk = copy(Zk)
            for j in 2:r
                Xk[:, j] = Zk[:, 1:(j - 1)] * randn(rng, Tv, j - 1) .+
                           Tv(10)^(-(Tv == Float64 ? 8 : 3.5) * rand(rng)) .* Zk[:, j]
            end
            Dk = hcat(Xk, Zk[:, 2:end], Zk * randn(rng, Tv, r, m))
            L = Tv == Float64 ? 20 : 12
            u = Tv(10) .^
                vcat(sort(rand(rng, 0:L, r); rev = true), rand(rng, (-L):0, r - 1),
                     rand(rng, (-L):0, m))
            return (Dk .* transpose(u))[:, sortperm(rand(rng, size(Dk, 2)))]
        end
        # Another order of the rows and other last bits stand in for another CPU.
        function perturbed(D, seed, k)
            rng = StableRNG(10^6 * k + seed)
            P = D .* (1 .+ rand(rng, -2:2, size(D)) .* eps(eltype(D)))
            return iszero(k) ? D : P[sortperm(rand(rng, size(D, 1))), :]
        end
        # The bound of the pivot is the geometric mean of the tolerance and of the last pivot.
        # A kept set with a dependent column has a smallest singular value of at most 0.007 of
        # it on these designs, and the kept sets have at least 1.9 times it.
        for (design, Tv, seeds) in ((pair_design, Float64, (2455, 5217, 5423, 8456)),
                                    (pair_design, Float32,
                                     (1359, 1597, 1743, 2561, 2791, 2893, 3117, 5932, 6194, 7320, 8239, 8240, 8249)), (chain_design, Float64, (22, 65, 69, 83, 84, 107)),
                                    (chain_design, Float32, (1, 91, 156))), seed in seeds,
            k in 0:4

            Dk = perturbed(design(Tv, seed), seed, k)
            F = PO.cross_sectional_qr(Dk, nothing)
            r = PO.cross_sectional_rank(Dk; F = F)
            @test r < size(Dk, 2)
            keep = PO.cross_sectional_kept_columns(F, r)
            @test length(keep) == r && allunique(keep)
            bound = sqrt(PO.cross_sectional_rank_tolerance(F) * abs(F.qr.factors[r, r]))
            @test svdvals(Float64.(Dk[:, keep] ./ transpose(F.norms[keep])))[end] >
                  bound / 8
        end
        # A design of rank zero keeps no column.
        @test isempty(PO.cross_sectional_kept_columns(PO.cross_sectional_qr(zeros(4, 2),
                                                                            nothing), 0))
        # An entry of the combination that is zero in exact arithmetic holds the rounding of the
        # solve, and a column in large units multiplies it. The fitted values moved by 1e5 to 1e7
        # epsilons when the test of that entry read the tolerance of the rank alone.
        for seed in (1359, 1597, 2893), k in 0:4
            Dk = perturbed(pair_design(Float32, seed), seed, k)
            F = PO.cross_sectional_qr(Dk, nothing)
            r = PO.cross_sectional_rank(Dk; F = F)
            y = randn(StableRNG(seed), Float32, size(Dk, 1))
            Q1 = F.qr.Q * Matrix{Float32}(I, size(Dk, 1), r)
            c = Q1' * y
            for f in (PO.cross_sectional_minimum_norm(F, r, c),
                      PO.cross_sectional_coefficient_map(F, r)[1] * c)
                @test norm(big.(Dk) * f - big.(Q1) * c) < 1e4 * eps(Float32) * norm(y)
            end
        end
    end

    @testset "A column in large units that almost depends on a kept one is not kept (#3192)" begin
        # The combination that gives that column has a large entry, so its answer of least norm
        # takes the QR. The oracle is the pseudo-inverse of the exact factors in 256 bits. The
        # part `e` of the column holds its digits to `eps / e`.
        relerr(a, b) = maximum(abs.((a .- b) ./ b))
        for (Tv, ub, uc, e) in ((Float64, 1e20, 1e16, 1e-9), (Float32, 1e10, 1e8, 1e-5)),
            seed in 1:3

            rng = StableRNG(seed)
            a, z, y = (randn(rng, Tv, 40) for _ in 1:3)
            Dk = hcat(Tv(ub) .* a, Tv(uc) .* (a .+ Tv(e) .* z), z)
            F = PO.cross_sectional_qr(Dk, nothing)
            @test PO.cross_sectional_rank(Dk; F = F) == 2
            @test PO.cross_sectional_kept_columns(F, 2) == [1, 3]
            combination = PO.cross_sectional_dependence(F, 2)[4]
            @test !isnothing(PO.cross_sectional_combination_qr(combination))
            @test isnothing(PO.cross_sectional_combination_qr(combination ./ Tv(uc)))
            G = [big(Tv(ub)) big(Tv(uc)) 0; 0 big(Tv(uc))*Tv(e) 1]
            fb = G' * ((G * G') \ (big.(hcat(a, z)) \ big.(y)))
            tol = 10 * eps(Tv) / e
            @test relerr(PO.cross_sectional_solve(PseudoInverseFallback(), Dk, y, 1).f,
                         fb) < tol
            M, N = PO.cross_sectional_coefficient_map(F, 2)
            @test relerr(M * (F.qr.Q' * y)[1:2], fb) < tol
            @test N' * N ≈ I
            @test maximum(abs, (Dk ./ transpose(F.norms)) * (F.norms .* N)) <
                  tol * maximum(F.norms .* abs.(N))
        end
    end

    @testset "A kept column near the bound does not hide the last direction (#3192)" begin
        # The second column is above the bound of a candidate, and each combination that holds
        # it has a coefficient of 1 / e. The part `s` of the last column then falls under the
        # rounding, so the pivot starts again with a stricter bound.
        for (Tv, u, e, s) in
            ((Float64, (1e20, 1e16), 1e-6, 1e-10), (Float32, (1e8, 1e5), 1e-3, 1e-3)),
            seed in 1:10

            rng = StableRNG(seed)
            a, z, w = (randn(rng, Tv, 40) for _ in 1:3)
            Dk = hcat(Tv(u[1]) .* a, Tv(u[2]) .* (a .+ Tv(e) .* z), z, z .+ Tv(s) .* w)
            F = PO.cross_sectional_qr(Dk, nothing)
            @test PO.cross_sectional_rank(Dk; F = F) == 3
            keep = PO.cross_sectional_kept_columns(F, 3)
            @test keep == [1, 3, 4]
            @test svdvals(Float64.(Dk[:, keep] ./ transpose(F.norms[keep])))[end] > s / 4
            # The first pivot alone keeps a dependent column in `Float64` for each seed.
            tol = PO.cross_sectional_rank_tolerance(F)
            data = sqrt(tol * abs(F.qr.factors[3, 3]))
            @test 2 in PO.cross_sectional_norm_pivot(F, 3, data)[1]
            # The last bound keeps the columns that are the farthest from dependent.
            last_keep, least = PO.cross_sectional_norm_pivot(F, 3, one(Tv))
            @test last_keep == [1, 3, 4] && least > data
        end
    end

    @testset "A fit that lost digits in the combination gets them back (#3275)" begin
        # Three columns in large units almost depend on the first one, and small columns hold
        # their differences. Without the correction the fitted values miss by 11 % to 74 %.
        function nested_design(Tv, seed)
            rng = StableRNG(seed)
            L, g, h = Tv == Float64 ? (1e18, -7, -9) : (1e8, -2.7, -3.5)
            a, z1, z2, z3, w, y = (randn(rng, Tv, 40) for _ in 1:6)
            near(z) = L * 10^(-2 * rand(rng)) .* (a .+ 10^(g - rand(rng)) .* z)
            Dk = hcat(L .* a, near(z1), near(z2), near(z3), z1, 10 .* z2, 100 .* z3,
                      z1 .+ 10^(h - rand(rng)) .* w)
            return Tv.(Dk), y
        end
        for (Tv, seeds, tol) in
            ((Float64, (2, 9, 34, 113, 145), 1e-4), (Float32, (2, 9, 32, 36), 1e-2)),
            seed in seeds

            Dk, y = nested_design(Tv, seed)
            F = PO.cross_sectional_qr(Dk, nothing)
            r = PO.cross_sectional_rank(Dk; F = F)
            @test r == 5
            # The oracle is the projection onto the columns of the first pivots, in 256 bits.
            Q = Matrix(qr(big.(Dk[:, F.qr.p[1:r]]) ./ big.(transpose(F.norms[F.qr.p[1:r]]))).Q)
            fitted = Q * (Q' * big.(y))
            f = PO.cross_sectional_solve(PseudoInverseFallback(), Dk, y, 1).f
            @test eltype(f) == Tv
            @test norm(big.(Dk) * f - fitted) < tol * norm(y)
            fm = PO.cross_sectional_coefficient_map(F, r)[1] * (F.qr.Q' * y)[1:r]
            @test norm(big.(Dk) * fm - fitted) < tol * norm(y)
        end
        # The loss needs no units. Two columns repeat, and the six others have the condition number
        # `kappa`. Without the correction the fitted values miss by 10 to 26 times the target in
        # `Float64`, and by 0.7 % to 1.6 % of it in `Float32`.
        for (Tv, seeds, kappa, tol) in
            ((Float64, (4, 8, 15), 1e10, 1e-4), (Float32, (8, 30, 35), 1e4, 2e-3)),
            seed in seeds

            rng = StableRNG(seed)
            basis(n) = Matrix(qr(randn(rng, n, 6)).Q)
            B = basis(60) *
                Diagonal(10.0 .^ range(0, -log10(kappa); length = 6)) *
                basis(6)'
            Dk = Tv.(B[:, [1:6; 1; 2]])
            y = randn(rng, Tv, 60)
            F = PO.cross_sectional_qr(Dk, nothing)
            r = PO.cross_sectional_rank(Dk; F = F)
            @test r == 6
            Q = Matrix(qr(big.(Dk[:, 1:6])).Q)
            fitted = Q * (Q' * big.(y))
            f = PO.cross_sectional_solve(PseudoInverseFallback(), Dk, y, 1).f
            @test norm(big.(Dk) * f - fitted) < tol * norm(y)
            fm = first(@inferred(PO.cross_sectional_coefficient_map(F, r))) *
                 (F.qr.Q' * y)[1:r]
            @test norm(big.(Dk) * fm - fitted) < tol * norm(y)
            # The two copies of a column share its return, as the answer of least norm gives it.
            @test f[1:2] ≈ f[7:8] rtol = tol
        end
        # An ordinary design runs no correction, so its answer keeps each bit.
        rng = StableRNG(3275)
        G = Float64.(rand(rng, 1:4, 40) .== (1:4)')
        Dk = hcat(ones(40), G, 1e6 .* randn(rng, 40))
        F = PO.cross_sectional_qr(Dk, nothing)
        c = (F.qr.Q' * randn(rng, 40))[1:5]
        M = PO.cross_sectional_coefficient_map(F, 5)[1]
        calls = Ref(0)
        f = PO.cross_sectional_refine(F, 5, c) do v
            calls[] += 1
            return M * v
        end
        @test calls[] == 1 && f == M * c
        # An answer that is not finite returns as it is.
        @test all(isnan, PO.cross_sectional_refine(v -> fill(NaN, 6), F, 5, c))
        # A correction that does not halve the residual is not kept, and the loop ends.
        calls[] = 0
        f = PO.cross_sectional_refine(F, 5, c) do v
            calls[] += 1
            return M * v ./ 10
        end
        @test calls[] == 2 && f == M * c ./ 10
    end

    @testset "A target of another element type takes the QR of the combination (#3192)" begin
        # `LinearAlgebra` has no product of the factor `Q` of a `Float64` matrix and a vector of
        # `BigFloat`. The products of the design are exact, so its rank is two in both types.
        rng = StableRNG(3192)
        a, z = float.(rand(rng, -9:9, 40)), float.(rand(rng, -9:9, 40))
        Dk = hcat(2.0^66 .* a, 2.0^53 .* a .+ 2.0^23 .* z, z)
        y = randn(rng, 40)
        F = PO.cross_sectional_qr(Dk, nothing)
        X2 = PO.cross_sectional_dependence(F, 2)[4]
        @test eltype(PO.cross_sectional_combination_qr(X2)) == Float64
        @test eltype(PO.cross_sectional_combination_qr(X2, BigFloat)) == BigFloat
        fit = PO.cross_sectional_solve(PseudoInverseFallback(), Dk, y, 1).f
        fitb = PO.cross_sectional_solve(PseudoInverseFallback(), Dk, big.(y), 1).f
        @test eltype(fitb) == BigFloat
        @test fitb ≈ fit rtol = 1e-5
        # The public regression takes the design in the element type of the target.
        cre = CrossSectionalLinearRegression(; solve = PseudoInverseFallback())
        for v in (y, big.(y))
            csr = cross_sectional_regression(cre, reshape(Dk, 40, 3, 1), reshape(v, 1, 40),
                                             ones(1, 40))
            @test eltype(csr.f) == eltype(v)
            @test vec(csr.f) ≈ fit rtol = 1e-5
        end
    end

    @testset "Two residuals that agree to their rounding tie at every order of the rows (#3192)" begin
        # A market and industries. Each industry leaves the residual of the market at the last
        # step, and a small residual holds more rounding. The pivot then took another industry
        # in another order of the rows.
        for (Tv, seeds) in ((Float64, (61, 559, 630, 1383, 1588, 1670, 2007, 2149)),
                            (Float32, (1031, 1066, 1383, 1604, 2607, 2708, 3509, 3911))),
            seed in seeds

            rng = StableRNG(seed)
            m = 3 + mod(seed, 8)
            level = rand(rng, 1:m, 30)
            Dk = Tv[k == 0 || level[i] == k for i in 1:30, k in 0:m] .*
                 sqrt.(Tv.(exp.(2 .* randn(rng, 30))))
            kept = map(1:5) do k
                Dp = Dk[sortperm(rand(StableRNG(10^6 * k + seed), 30)), :]
                F = PO.cross_sectional_qr(Dp, nothing)
                return PO.cross_sectional_kept_columns(F,
                                                       PO.cross_sectional_rank(Dp; F = F))
            end
            @test allequal(kept)
        end
    end

    @testset "An intercept spans a factor with one exposure (#3192)" begin
        # The centred column is rounding, and at unit norm it is a column as any other. The
        # intercept holds its return, so the fit gives it zero and counts no parameter.
        rng = StableRNG(31922)
        n, S = 50, 40
        for Tv in (Float64, Float32)
            Zi = Tv.(randn(rng, n, 2, S))
            Zi[:, 1, :] .= Tv(0.7)
            Xi = Tv.(0.02 .+ 0.01 .* randn(rng, S, n))
            Wi = Tv.(exp.(randn(rng, S, n)))
            for solve in (PseudoInverseFallback(), DependentColumnDrop()),
                mk in (CrossSectionalLinearRegression, CrossSectionalTargetRegression)

                cre = mk(; solve = solve, intercept = true)
                csr = cross_sectional_regression(cre, Zi, Xi, Wi)
                one_factor = cross_sectional_regression(cre, Zi[:, 2:2, :], Xi, Wi)
                @test all(iszero, csr.f[:, 1])
                @test csr.f[:, 2] ≈ one_factor.f[:, 1]
                @test csr.b ≈ one_factor.b
                @test all(==(n - 2), csr.edof)
            end
        end
        # A small spread around a large level is an exposure, not rounding.
        A = 1.0e6 .+ [1.0e-3 0.0; 2.0e-3 0.0; 3.0e-3 0.0]
        Ac = PO.cross_sectional_centre!(similar(A), A, [1.0e6 + 2.0e-3, 1.0e6])
        @test Ac[:, 1] ≈ [-1.0e-3, 0.0, 1.0e-3] atol = 1e-9
        @test all(iszero, Ac[:, 2])
        @test isempty(PO.cross_sectional_centre!(zeros(0, 2), zeros(0, 2), zeros(2)))
    end

    @testset "The coefficient of determination is the weighted formula" begin
        csr = cross_sectional_regression(CrossSectionalLinearRegression(), Z, X, W)
        r2 = cross_sectional_regression_r2(csr, Z, X, W)
        for t in 1:T
            idx = findall(W[t, :] .> 0)
            w = W[t, idx]
            y = X[t, idx]
            yh = Z[idx, :, t] * csr.f[t, :]
            ybar = sum(w .* y) / sum(w)
            @test r2[t] ≈ 1 - sum(w .* (y - yh) .^ 2) / sum(w .* (y .- ybar) .^ 2)
        end
        # Pure noise gives a ratio strictly between zero and one.
        @test all(x -> 0 < x < 1, r2)
        @test mean_cross_sectional_regression_r2(csr, Z, X, W) ≈ sum(r2) / T
    end
end
