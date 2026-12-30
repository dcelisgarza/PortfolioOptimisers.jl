#=
`LeastAngleRegression` (#2932): the exact path of a lasso, and `strength_path`, its fit at each
knot.

Two oracles are independent of the algorithm. `worst` measures the optimality conditions of a
point. `dense_lasso` solves the conditions of each active set and each sign pattern with a
dense factorisation, and keeps the pattern that meets them all.
=#
using Test, PortfolioOptimisers, StableRNGs, StatsBase, LinearAlgebra, Logging, Clarabel
# A strength rule of a caller, which returns the number that it holds.
struct StatedStrength2932{T} <: PortfolioOptimisers.AbstractPenaltyStrength
    gamma::T
end
function PortfolioOptimisers.penalty_strength(s::StatedStrength2932, ::AbstractVector,
                                              ::Real)
    return s.gamma
end
@testset "LeastAngleRegression follows the path of a lasso (#2932)" begin
    PO = PortfolioOptimisers
    S = PO.StatsAPI
    ic1 = InterceptColumn(1)
    at(gamma; kw...) = Lasso(; strength = FixedStrength(; gamma = gamma), kw...)
    sweeps(gamma; kw...) = at(gamma; alg = CoordinateDescent(), kw...)
    knots(ms) = [m.gamma for m in ms]
    problem(tgt, P, y) = first(PO.elastic_net_problem(tgt, P, y))
    # The largest violation of the optimality conditions at the strength `a`, relative to the
    # norms of the column and of the response.
    function worst(prob, z, a)
        (; P, Q, y, penalised, nrm2) = prob
        c = transpose(Q) * (y - P * z)
        out = zero(eltype(c))
        for k in eachindex(z)
            iszero(nrm2[k]) && continue
            v = if !penalised[k]
                abs(c[k])
            elseif iszero(z[k])
                max(abs(c[k]) - a, zero(a))
            else
                abs(c[k] - a * sign(z[k]))
            end
            out = max(out, v / sqrt(nrm2[k]))
        end
        return out / norm(y)
    end
    # The minimiser from a dense solve on each sign pattern.
    function dense_lasso(prob, a)
        (; P, Q, y, penalised) = prob
        K = length(penalised)
        best, zb = Inf, zeros(K)
        for pat in Iterators.product(ntuple(k -> penalised[k] ? (-1, 0, 1) : (2,), K)...)
            A = findall(!iszero, collect(pat))
            s = [pat[k] == 2 ? 0 : pat[k] for k in A]
            z = zeros(K)
            z[A] = (Q[:, A]' * P[:, A]) \ (Q[:, A]' * y - a .* s)
            all(k -> pat[k] == 2 || iszero(pat[k]) || z[k] * pat[k] > 0, 1:K) || continue
            v = worst(prob, z, a)
            if v < best
                best, zb = v, z
            end
        end
        return zb
    end
    # The strength below which rounding of a correlation can leave a gap above `gap_tol`, as the
    # docstring of `ElasticNet` states it.
    function resolved(prob)
        T = eltype(prob.r)
        return length(prob.penalised) * eps(T) * sqrt(maximum(prob.nrm2)) * norm(prob.y) /
               sqrt(T(Lasso().gap_tol))
    end
    function design(rng, T, K)
        X = randn(rng, T, K) .+ randn(rng, T)
        return X, X * [isodd(k) ? 1 / k : 0.0 for k in 1:K] .+ randn(rng, T)
    end

    @testset "Worked paths" begin
        id2 = [1.0 0; 0 1]
        # The columns are orthogonal: each one joins at its product with the response.
        ms = strength_path(Lasso(), id2, [3.0, 1.0])
        @test knots(ms) ≈ [3, 1, 0] && S.coef.(ms) ≈ [[0, 0], [2, 0], [3, 1]]
        @test S.coef(S.fit(at(2.0), id2, [3.0, 1.0])) ≈ [1, 0]
        @test iszero(S.coef(S.fit(at(5.0), id2, [3.0, 1.0])))
        # Two columns join at one strength.
        ms = strength_path(Lasso(), id2, [2.0, 2.0])
        @test knots(ms) ≈ [2, 0] && S.coef.(ms) ≈ [[0, 0], [2, 2]]
        # Two equal columns: the first one alone gets the coefficient.
        ms = strength_path(Lasso(), [1.0 1 0; 0 0 1], [3.0, 1.0])
        @test knots(ms) ≈ [3, 1, 0] && last(ms).b ≈ [3, 0, 1]
        @test all(m -> iszero(m.b[2]), ms)
        # The coefficient of the first column falls to zero at the strength 1.
        Pf, yf = [1.0 0; 2 1; 0 0], [0.0, 3, 2]
        ms = strength_path(Lasso(), Pf, yf)
        @test isapprox(knots(ms), [6, 1, 0]; atol = 1e-14)
        @test S.coef(S.fit(at(0.5), Pf, yf)) ≈ [0.5, 1.5]
        pf = problem(Lasso(), Pf, yf)
        @test all(m -> worst(pf, m.b, m.gamma) < 1e-14, ms)
        # Three columns reach the strength together, and one alone starts.
        G = [1 0.5 0.7; 0.5 1 0.7; 0.7 0.7 0.66]
        Xb = Matrix(cholesky(G).U)
        yb = Xb' \ [3.0, 3, 3]
        pb = problem(Lasso(), Xb, yb)
        for m in strength_path(Lasso(), Xb, yb)
            @test worst(pb, m.b, m.gamma) < 1e-13
        end
        for a in (2.0, 0.5, 0.01)
            @test isapprox(S.coef(S.fit(at(a), Xb, yb)), dense_lasso(pb, a); atol = 1e-12)
        end
        # A response of zeros, and a response orthogonal to each column.
        for (P, y) in ((id2, [0.0, 0]), ([1.0 0; 0 1; 0 0], [0.0, 0, 1]))
            ms = @test_logs strength_path(Lasso(), P, y)
            @test knots(ms) == [0] && iszero(only(ms).b)
        end
    end

    @testset "Each knot and each segment meet the optimality conditions" begin
        drops = 0
        for (seed, T, K) in ((1, 60, 8), (2, 15, 30), (3, 40, 5), (4, 8, 12)),
            weighted in (false, true), icpt in (false, true)

            rng = StableRNG(2932 + seed)
            X, y = design(rng, T, K)
            P = icpt ? [ones(T) X] : X
            tgt = Lasso(; w = weighted ? aweights(rand(rng, T) .+ 0.1) : nothing,
                        intercept_col = icpt ? 1 : nothing)
            prob = problem(tgt, P, y)
            ms = @test_logs strength_path(tgt, P, y)
            gs = knots(ms)
            @test issorted(gs; rev = true) && allunique(gs) && iszero(last(gs))
            @test first(gs) ≈ maximum(abs, prob.g)
            @test iszero(first(ms).b[prob.penalised])
            for (i, m) in enumerate(ms)
                @test worst(prob, m.b, m.gamma) < 1e-13
                if i > 1
                    p = ms[i - 1]
                    # The path is linear between two knots.
                    a = (m.gamma + p.gamma) / 2
                    zm = (m.b + p.b) / 2
                    @test worst(prob, zm, a) < 1e-13
                    f = S.fit(at(a; w = tgt.w, intercept_col = tgt.intercept_col), P, y)
                    @test isapprox(f.b, zm; rtol = 1e-10)
                    drops += any(k -> iszero(m.b[k]) && !iszero(p.b[k]), eachindex(m.b))
                end
            end
            # At most one coefficient for each observation.
            @test all(m -> count(!iszero, m.b) <= T, ms)
        end
        # The fixtures reach the event of a column that leaves.
        @test drops > 0
    end

    @testset "The dense solve and the coordinate sweeps give the same fit" begin
        rng = StableRNG(29320)
        X, y = design(rng, 60, 5)
        w = aweights(rand(rng, 60) .+ 0.1)
        for wt in (nothing, w), (ic, P) in ((nothing, X), (1, [ones(60) X]))
            tgt = Lasso(; w = wt, intercept_col = ic)
            prob = problem(tgt, P, y)
            gmax = maximum(abs, prob.g)
            for sh in (0.9, 0.5, 0.1, 0.01, 1e-4)
                a = sh * gmax
                m = S.fit(at(a; w = wt, intercept_col = ic), P, y)
                @test isapprox(m.b, dense_lasso(prob, a); rtol = 1e-10)
                cd = S.fit(sweeps(a; w = wt, intercept_col = ic), P, y)
                @test isapprox(m.b, cd.b; rtol = 1e-7)
                @test m.df ≈ cd.df && m.rdof ≈ cd.rdof && m.rss ≈ cd.rss
            end
        end
    end

    @testset "The last fit is the least-squares fit" begin
        rng = StableRNG(29321)
        X, y = design(rng, 60, 5)
        P = [ones(60) X]
        for w in (nothing, aweights(rand(rng, 60) .+ 0.1))
            tgt = isnothing(w) ? Lasso() : factory(Lasso(), w)
            m = last(strength_path(factory(tgt, ic1), P, y))
            ls = isnothing(w) ? LinearModel() : factory(LinearModel(), w)
            @test isapprox(m.b, S.coef(S.fit(ls, P, y)); rtol = 1e-11)
            @test m.df ≈ 6 && m.rdof ≈ 54
        end
    end

    @testset "Columns that are almost collinear" begin
        # The sweeps stop before the optimum with a warning, and the path has no such limit.
        rng = StableRNG(29322)
        T = 250
        X = randn(rng, T) .+ 1e-4 .* randn(rng, T, 5)
        y = X * [1, 0, 1 / 3, 0, 1 / 5] .+ 0.5 .* randn(rng, T)
        prob = problem(Lasso(), X, y)
        a = 0.01 * maximum(abs, prob.g)
        m = @test_logs S.fit(at(a), X, y)
        @test worst(prob, m.b, a) < 1e-12
        cd = @test_logs((:warn, r"did not reach the optimum"), S.fit(sweeps(a), X, y))
        obj(z) = sum(abs2, y - X * z) + 2a * sum(abs, z)
        @test obj(m.b) < obj(cd.b)
        # A coefficient that leaves is zero at its own knot, so the count has no column too
        # many. The value of the line at a strength of zero is far above the coefficient here,
        # and so is its rounding.
        for seed in (29322, 230, 333, 357)
            rng = StableRNG(seed)
            f = randn(rng, T)
            X = [f f .+ 1e-4 .* randn(rng, T) randn(rng, T, 3)]
            y = X * [1.0, -0.5, 0.5, 0, 0] .+ 0.5 .* randn(rng, T)
            prob = problem(Lasso(), X, y)
            for q in strength_path(Lasso(), X, y)
                @test worst(prob, q.b, q.gamma) < 1e-11
                @test isapprox(q.df, count(>(1e-10), abs.(q.b)); rtol = 1e-5)
            end
        end
    end

    @testset "Two columns closer than the rounding of the element type allows" begin
        # The documented limit: `Float32` can take a wrong active set on a narrow range of
        # strengths, and the fit then warns. `Float64` gives the minimiser of the same data.
        excess(X, y, z, b, a) = (sum(abs2, y - X * z) + 2a * sum(abs, z) -
                                 sum(abs2, y - X * b) - 2a * sum(abs, b)) / sum(abs2, y)
        quiet(f) = with_logger(f, NullLogger())
        wrong = 0
        for seed in 1:60
            rng = StableRNG(seed)
            X = randn(rng, 60, 5)
            X[:, 2] .= X[:, 1] .+ 1e-4 .* randn(rng, 60)
            y = X * [1, -0.5, 0.5, 0, 0] .+ 0.5 .* randn(rng, 60)
            X32, y32 = Float32.(X), Float32.(y)
            X64, y64 = Float64.(X32), Float64.(y32)
            prob = problem(Lasso(), X64, y64)
            gs = knots(quiet(() -> strength_path(Lasso(), X32, y32)))
            for a in (gs[1:(end - 1)] .+ gs[2:end]) ./ 2
                m64 = S.fit(at(Float64(a)), X64, y64)
                @test worst(prob, m64.b, m64.gamma) < 1e-10
                m32 = quiet(() -> S.fit(at(a), X32, y32))
                if excess(X64, y64, m32.b, m64.b, m64.gamma) > 1e-4
                    wrong += 1
                    @test_logs((:warn, r"wider element type"), S.fit(at(a), X32, y32))
                end
            end
        end
        @test wrong > 0
    end

    @testset "The first of two equal columns gets the coefficient" begin
        # The two columns reach the strength together, and rounding does not choose between
        # them. Each response is one asset of a `TargetRegression`.
        for seed in 1:20
            rng = StableRNG(seed)
            X = randn(rng, 60, 5)
            P = [X X[:, 1]]
            for _ in 1:5
                y = X * [1, 0.5, -0.5, 0, 0] .+ randn(rng, 60)
                @test iszero(S.fit(Lasso(), P, y).b[6])
                @test all(m -> iszero(m.b[6]), strength_path(Lasso(), P, y))
            end
            # A copy with the other sign, a copy in other units under `ve`, and two copies.
            y = X * [1, 0.5, -0.5, 0, 0] .+ randn(rng, 60)
            scaled = Lasso(; ve = SimpleVariance())
            for (tgt, C) in
                ((Lasso(), -X[:, 1]), (scaled, 0.7 .* X[:, 1]), (scaled, -1e6 .* X[:, 1]),
                 (Lasso(), X[:, [1, 1]]))
                m = S.fit(tgt, [X C], y)
                @test all(iszero, m.b[6:end]) && !iszero(m.b[1])
                @test all(q -> all(iszero, q.b[6:end]), strength_path(tgt, [X C], y))
            end
        end
    end

    @testset "A strength that is not finite, or above the range of the data" begin
        rng = StableRNG(29327)
        X, y = design(rng, 60, 3)
        P = [ones(60) X]
        algs = ((1, LeastAngleRegression()), (1, CoordinateDescent()),
                (0.5, CoordinateDescent()))
        for (th, alg) in algs
            # A rule of the caller can return any number. The fit refuses it for each algorithm.
            for gamma in (NaN, Inf, -1.0), z in (y, zero(y))
                tgt = ElasticNet(; theta = th, alg = alg, intercept_col = 1,
                                 strength = StatedStrength2932(gamma))
                @test_throws DomainError S.fit(tgt, P, z)
            end
            # Above the largest strength the intercept alone is left, also when the strength has
            # no finite value in the element type of the data.
            for Tf in (Float32, Float64)
                tgt = ElasticNet(; theta = th, alg = alg, intercept_col = 1,
                                 strength = FixedStrength(; gamma = 1e300))
                m = @test_logs S.fit(tgt, Tf.(P), Tf.(y))
                @test all(iszero, m.b[2:end])
                @test isapprox(m.b[1], sum(y) / 60; rtol = 10 * eps(Tf))
            end
        end
    end

    @testset "Data with no fit" begin
        rng = StableRNG(29326)
        X, y = design(rng, 60, 3)
        yn, Xn = copy(y), copy(X)
        yn[3] = Xn[3, 2] = NaN
        # A response with a gap gives `NaN` and a warning with both algorithms, and no finite
        # coefficients. A design with a gap has no count of its columns.
        for fit in (at, sweeps)
            m = @test_logs((:warn, r"did not reach the optimum"), S.fit(fit(1.0), X, yn))
            @test all(isnan, m.b)
            @test_throws ArgumentError S.fit(fit(1.0), Xn, y)
        end
        for alg in (LeastAngleRegression(), CoordinateDescent())
            @test_throws DomainError S.fit(Lasso(; alg = alg), X, yn)
        end
        w = fweights([-0.1; ones(59)])
        @test_throws DomainError S.fit(Lasso(; w = w), X, y)
    end

    @testset "Columns that depend on others" begin
        rng = StableRNG(29323)
        T = 60
        X, y = design(rng, T, 5)
        base = strength_path(factory(Lasso(), ic1), [ones(T) X], y)
        # A column of zeros, a constant column beside the intercept, a copy, a copy with the
        # other sign, a mean of two columns, and a copy up to one part in 10^12.
        for extra in (zeros(T), fill(0.7, T), X[:, 1], -X[:, 1], (X[:, 1] + X[:, 2]) / 2,
                      X[:, 1] .* (1 - 1e-12))
            P = [ones(T) X extra]
            tgt = factory(Lasso(), ic1)
            prob = problem(tgt, P, y)
            ms = @test_logs strength_path(tgt, P, y)
            for m in ms
                @test all(isfinite, m.b) && worst(prob, m.b, m.gamma) < 1e-11
                A = findall(!iszero, m.b)
                @test rank(P[:, A]; rtol = 1e-10) == length(A)
            end
            @test isapprox(last(ms).rss, last(base).rss; rtol = 1e-10)
            m = S.fit(factory(at(1.0), ic1), P, y)
            @test worst(prob, m.b, 1.0) < 1e-11
        end
    end

    @testset "A column that depends on the active ones up to rounding" begin
        # The last column is half of the first one plus a part of size `d` along `e`, a direction
        # that the other columns do not hold. The response holds `e`, so the column reaches the
        # strength near zero, where its part along `e` is within the rounding of the column.
        function dependent(rng, T, K, d)
            Qe = Matrix(qr([randn(rng, T, min(T - 1, K)) randn(rng, T)]).Q)
            e = Qe[:, end]
            X = randn(rng, T, K)
            X .-= e * (e' * X)
            return [X X[:, 1] ./ 2 .+ d .* norm(X[:, 1]) .* e], X[:, 1] .+ e, e
        end
        cases = [([1.0 0.5; 0 8eps(); 0 0], [1.0, 1, 0])]
        for seed in 1:20, (T, K) in ((30, 4), (6, 4), (5, 9))
            P, y, _ = dependent(StableRNG(seed), T, K, 4 * (K + 1) * eps())
            push!(cases, (P, y))
        end
        for (P, y) in cases
            K = size(P, 2)
            prob, _, lim = PO.elastic_net_problem(Lasso(), P, y)
            # The response is the first column plus `e`, so the other coefficients are zero at the
            # strength zero, up to rounding. A knot can then be at the rounding of a correlation,
            # where `Float64` does not resolve the gap, and the BLAS kernel of the computer
            # decides whether the path has one. No other knot warns.
            ms = @test_logs min_level = Logging.Error strength_path(Lasso(), P, y)
            @test all(m -> m.gap <= lim || 0 < m.gamma < resolved(prob), ms)
            # Extended precision resolves every knot of the same data.
            mb = @test_logs strength_path(Lasso(), big.(P), big.(y))
            @test all(m -> m.gap < 1e-50, mb)
            @test all(m -> worst(prob, m.b, m.gamma) < 1e-13, ms)
            # The column gets no coefficient, and the active columns stay independent.
            @test all(m -> iszero(m.b[K]), ms)
            @test all(ms) do m
                A = findall(!iszero, m.b)
                return rank(P[:, A]; rtol = 1e-12) == length(A)
            end
            # In extended precision the column is independent. Its knot is at the rounding of
            # `Float64`, and the two paths agree above it.
            pb = problem(Lasso(), big.(P), big.(y))
            gs, Z = PO.elastic_net_knots(LeastAngleRegression(), pb)
            @test any(((g, z),) -> !iszero(z[K]) && g < 1e-12, zip(gs, Z))
            obj(z, a) = sum(abs2, y - P * z) + 2a * sum(abs, z)
            gmax = maximum(abs, prob.g)
            for sh in (0.9, 0.5, 0.1, 1e-3)
                a = sh * gmax
                m = S.fit(at(a), P, y)
                zb = PO.elastic_net_solve(LeastAngleRegression(), pb, fill(big(a), K),
                                          zeros(BigFloat, K))
                @test worst(pb, zb, big(a)) < 1e-70
                @test isapprox(m.b, zb; atol = 1e-11)
                cd = S.fit(sweeps(a), P, y)
                @test obj(m.b, a) <= obj(cd.b, a) * (1 + 1e-12)
                # The sweeps can stop early when the design has more columns than rows.
                if size(P, 1) > K
                    @test isapprox(obj(m.b, a), obj(cd.b, a); rtol = 1e-9)
                end
            end
        end
    end

    @testset "A strength below the rounding of a correlation" begin
        # The documented limit, for both algorithms. The coefficients are right, and `Float64`
        # does not resolve their gap. No fit warns in extended precision.
        warned = 0
        for seed in 1:20
            X, y = design(StableRNG(seed), 40, 5)
            prob = problem(Lasso(), X, y)
            a = eps() * maximum(abs, prob.g)
            mb = @test_logs S.fit(at(big(a)), big.(X), big.(y))
            for f in (at, sweeps)
                m = @test_logs min_level = Logging.Error S.fit(f(a), X, y)
                warned += m.gap > 1e-8 * sum(abs2, y)
                @test isapprox(m.b, mb.b; rtol = 1e-12)
                @test_logs S.fit(f(resolved(prob)), X, y)
            end
        end
        @test warned > 0
    end

    @testset "A column whose squared norm rounds to zero" begin
        # The square of `1e-170` is zero in `Float64`. Both algorithms leave such a column at
        # zero, also when the design has more columns than rows.
        for seed in 1:20, (T, K) in ((30, 4), (3, 2), (3, 6))
            rng = StableRNG(seed)
            X, y = design(rng, T, K)
            C = 1e-170 .* randn(rng, T, 4)
            ms = strength_path(Lasso(), X, y)
            mc = @test_logs strength_path(Lasso(), [X C], y)
            @test knots(mc) ≈ knots(ms)
            @test all(((a, b),) -> isapprox(a.b, [b.b; zeros(4)]; rtol = 1e-10),
                      zip(mc, ms))
            @test iszero(only(strength_path(Lasso(), C, y)).b)
            a = 0.1 * first(knots(ms))
            m = S.fit(at(a), [X C], y)
            @test isapprox(m.b, S.fit(sweeps(a), [X C], y).b; rtol = 1e-6)
        end
    end

    @testset "A column whose squared norm leaves the range of the element type" begin
        # The documented limit. A power of two scales the design with no rounding, so the strengths
        # scale by `c` and the coefficients by `1 / c`. The square of the smaller `c`, or its
        # inverse, is outside the range of `T`. So is the square of the larger one. The wider type
        # `W` gives the exact path. The counts of a fit in `BigFloat` need the generic singular
        # value decomposition that Clarabel loads.
        for (T, W) in ((Float32, Float64), (Float64, BigFloat))
            n = exponent(floatmax(T)) ÷ 2 + 4
            for e in (-n - 25, -n, n)
                c = ldexp(one(T), e)
                X, y = T[c 0; 0 c], T[3, 1]
                ms = @test_logs strength_path(Lasso(), W.(X), W.(y))
                @test knots(ms) == W(c) .* [3, 1, 0]
                @test S.coef.(ms) == [[0, 0], [2, 0], [3, 1]] ./ W(c)
                fw = @test_logs S.fit(at(2 * W(c)), W.(X), W.(y))
                @test S.coef(fw) == W[1, 0] ./ W(c)
                # In `T` the fit is wrong, and it warns.
                m = @test_logs((:warn, r"wider element type"), S.fit(at(2 * c), X, y))
                @test !isapprox(m.b .* c, [1, 0])
                # The same on a dense design, with the sweeps too.
                X0, y0 = design(StableRNG(29325), 30, 4)
                Xs, ys = W.(T.(X0)), W.(T.(y0))
                a = W(0.2) * maximum(abs, transpose(Xs) * ys)
                tr = S.fit(at(a), Xs, ys).b
                for f in (at, sweeps)
                    mw = @test_logs S.fit(f(a * c), Xs .* c, ys)
                    @test isapprox(mw.b .* c, tr; rtol = 1e-12)
                end
            end
        end
    end

    @testset "The scale and the element type of the data" begin
        rng = StableRNG(29324)
        X, y = design(rng, 60, 7)
        D = 10.0 .^ (-3:3)
        ms = strength_path(Lasso(; ve = SimpleVariance()), X, y)
        mu = strength_path(Lasso(; ve = SimpleVariance()), X .* D', y)
        @test isapprox(knots(ms), knots(mu); rtol = 1e-9)
        @test all(((a, b),) -> isapprox(a.b, b.b .* D; rtol = 1e-9), zip(ms, mu))
        # Without `ve` the columns keep their units.
        prob = problem(Lasso(), X .* D', y)
        @test all(m -> worst(prob, m.b, m.gamma) < 1e-13,
                  strength_path(Lasso(), X .* D', y))
        # Single precision stays, and extended precision reaches its own rounding.
        m32 = with_logger(NullLogger()) do
            return strength_path(Lasso(), Float32.(X), Float32.(y))
        end
        m64 = strength_path(Lasso(), X, y)
        @test all(m -> eltype(m.b) == Float32 && m.gamma isa Float32, m32)
        @test length(m32) == length(m64)
        @test all(((a, b),) -> isapprox(a.b, b.b; rtol = 1e-4), zip(m32, m64))
        pb = problem(Lasso(), big.(X), big.(y))
        gs, Z = PO.elastic_net_knots(LeastAngleRegression(), pb)
        @test eltype(gs) == BigFloat && length(gs) == length(m64)
        @test all(((a, z),) -> worst(pb, z, a) < 1e-70, zip(gs, Z))
        @test all(((z, m),) -> isapprox(Float64.(z), m.b; rtol = 1e-11), zip(Z, m64))
        # The problem is not changed, so it serves a second call.
        prob = problem(Lasso(), X, y)
        z0, r0 = copy(prob.z), copy(prob.r)
        PO.elastic_net_knots(LeastAngleRegression(), prob)
        @test prob.z == z0 && prob.r == r0
        @test @inferred(S.fit(Lasso(), X, y)) isa PO.ElasticNetFit
        @test isconcretetype(eltype(@inferred(strength_path(Lasso(), X, y))))
    end

    @testset "The default, the refusals and the reading of a path" begin
        @test Lasso().alg === LeastAngleRegression()
        @test ElasticNet().alg == CoordinateDescent()
        @test Lasso(; alg = CoordinateDescent()).alg == CoordinateDescent()
        @test ElasticNet(; theta = 1.0, alg = LeastAngleRegression()) isa ElasticNet
        for th in (0.99, 0.5, 0.0)
            @test_throws DomainError ElasticNet(; theta = th,
                                                strength = FixedStrength(; gamma = 1.0),
                                                alg = LeastAngleRegression())
        end
        rng = StableRNG(29325)
        X, y = design(rng, 60, 5)
        for tgt in (ElasticNet(), Lasso(; alg = CoordinateDescent()))
            @test_throws ArgumentError strength_path(tgt, X, y)
        end
        # The path reads neither the strength rule nor `sdiv`.
        ms = strength_path(Lasso(), X, y)
        for tgt in (at(1.0), Lasso(; sdiv = StrengthDivergence()))
            mt = strength_path(tgt, X, y)
            @test S.coef.(mt) == S.coef.(ms) && [m.df for m in mt] == [m.df for m in ms]
        end
        # A fit of the path is the fit of the target at that strength, and an information
        # criterion reads it.
        for m in ms[2:(end - 1)]
            f = S.fit(at(m.gamma), X, y)
            @test isapprox(f.b, m.b; rtol = 1e-10) && f.df ≈ m.df
            @test isapprox(S.aic(f), S.aic(m); rtol = 1e-10)
        end
        @test S.predict(last(ms), X) ≈ X * last(ms).b
    end
end
