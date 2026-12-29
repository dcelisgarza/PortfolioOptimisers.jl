#=
The kernel-based trend pattern tracking of the forecast-reading arm (#1191): the elastic-net
path solved at its middle point, the three-state statistic that folds with a memory, the
memory on the price-level state, and the kernel-scaled unnormalised tracking step. Parity is
measured against a hand-written recursion, the optimality conditions of the elastic net, and
the worked step the paper prints for five assets at its defaults.
=#
@testset "Kernel trend pattern tracking: the path, the statistic with a memory, the step" begin
    using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Statistics, StatsBase, Dates
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection

    rng = StableRNG(11)
    T, N = 40, 4
    R = 0.02 .* randn(rng, T, N)
    X = 1 .+ R
    nx = ["A", "B", "C", "D"]
    ts = Date(2020, 1, 1) .+ Day.(0:(T - 1))
    rd = ReturnsResult(; nx = nx, X = R, ts = ts)
    rows(r, i) = po.port_opt_view(r, i, :)
    maxerr(a, b) = maximum(abs.(a .- b))
    # Levels from a matrix of relatives, the last at one.
    function levels(Y)
        P = ones(size(Y, 1) + 1, size(Y, 2))
        for t in size(Y, 1):-1:1
            P[t, :] .= P[t + 1, :] ./ Y[t, :]
        end
        return P
    end

    S = po.StatsAPI
    # The coefficients of a fit, and the exact solve of a sign pattern with no weights and no
    # intercept column, as the old two-argument polish took them.
    enet(tgt, P, y) = S.coef(S.fit(tgt, P, y))
    function polish(P, y, z, lam, theta)
        n = size(P, 2)
        return po.elastic_net_polish(P, P, y, z, fill(lam * theta, n),
                                     fill(lam * (1 - theta), n), trues(n))
    end

    @testset "The elastic net at the middle point of its path" begin
        path = ElasticNet()
        @test path.theta == 0.99 &&
              path.strength == MiddleOfPath() &&
              path.strength.ratio == 1e-3 &&
              path.alg == CoordinateDescent() &&
              path.alg.max_iters == 10_000 &&
              path.alg.tol == 1e-10 &&
              path.gap_tol == 1e-8 &&
              isnothing(path.ve) &&
              isnothing(path.w) &&
              isnothing(path.intercept_col)
        ratio = path.strength.ratio
        # Orthonormal columns have the closed form `S(Pᵀy, λϑ) / (1 + λ(1 − ϑ))`.
        Q = Matrix(qr(randn(rng, 8, 3)).Q)[:, 1:3]
        y = Q * [0.9, -0.3, 0.05] .+ 0.01 .* randn(rng, 8)
        g = Q' * y
        lmax = maximum(abs, g) / path.theta
        lam = lmax * sqrt(ratio)
        closed = sign.(g) .* max.(abs.(g) .- lam * path.theta, 0) ./
                 (1 + lam * (1 - path.theta))
        m = S.fit(path, Q, y)
        z = S.coef(m)
        @test isapprox(z, closed; atol = 1e-9)
        @test m.gamma ≈ lam && S.predict(m, Q) ≈ Q * z
        # On collinear columns the optimality conditions hold at the solution: the residual
        # correlation of an active coefficient is the penalty's subgradient, and an inactive
        # one's is inside it.
        P = 1 .+ 0.02 .* randn(rng, 4, 5)
        y = P[:, end] .* (1 .+ 0.03 .* randn(rng, 4))
        lmax = maximum(abs, P' * y) / path.theta
        lam = lmax * sqrt(ratio)
        z = enet(path, P, y)
        corr = P' * (y .- P * z)
        for k in 1:5
            if iszero(z[k])
                @test abs(corr[k]) <= lam * path.theta + 1e-8
            else
                @test isapprox(corr[k],
                               lam * path.theta * sign(z[k]) +
                               lam * (1 - path.theta) * z[k]; atol = 1e-8)
            end
        end
        # The middle point is sparse where the strength is felt; a zero response is zero;
        # and a pattern that is not the optimum's is refused by the polish.
        @test count(!iszero, z) < 5
        @test enet(path, P, zeros(4)) == zeros(5)
        @test isnothing(polish(P, y, zeros(5), lam, path.theta))
        @test isnothing(polish(P, y, -z, lam, path.theta))
        @test polish(P, y, z, lam, path.theta) ≈ z
        # Without the polish the sweeps alone reach the same point, slowly.
        slow = ElasticNet(; alg = CoordinateDescent(; max_iters = 200_000, tol = 1e-16))
        @test isapprox(enet(slow, P, y), z; atol = 1e-8)
        # #1259: on collinear columns a cap of 1000 sweeps can stop before the sweeps find the
        # optimum's sign pattern, and the last sweep is tenths away from the optimum; the
        # default cap reaches the pattern and returns the polished optimum.
        rng2 = StableRNG(2)
        P = 1 .+ 0.02 .* randn(rng2, 4, 5)
        y = P[:, end] .* (1 .+ 0.03 .* randn(rng2, 4))
        lam = maximum(abs, P' * y) / path.theta * sqrt(ratio)
        zcap = enet(ElasticNet(; alg = CoordinateDescent(; max_iters = 1000)), P, y)
        z = enet(path, P, y)
        @test isnothing(polish(P, y, zcap, lam, path.theta))
        @test polish(P, y, z, lam, path.theta) ≈ z
        @test maxerr(zcap, z) > 0.5
        # #1188: on this fixture the sweeps find the pattern between 2000 and 5000 sweeps,
        # which the docstring of `CoordinateDescent` states.
        capped(it) = ElasticNet(; alg = CoordinateDescent(; max_iters = it))
        polished(it) = !isnothing(polish(P, y, enet(capped(it), P, y), lam, path.theta))
        @test !polished(2000) && polished(5000)
        # #1188: at theta = 1 the lasso's equations over a pattern with more columns than
        # observations are singular. The polish refused to solve them and threw; it now
        # refuses the pattern, and the sweeps reach a point that meets the conditions.
        rng3 = StableRNG(124)
        P = 1 .+ 0.02 .* randn(rng3, 4, 5)
        y = P[:, end] .* (1 .+ 0.03 .* randn(rng3, 4))
        lasso = ElasticNet(; theta = 1.0)
        @test isnothing(polish(P, y, ones(5), 1e-3, 1.0))
        # Two identical columns and no ridge make the matrix of the equations exactly singular,
        # whatever the rounding.
        Pd = [1.0 1.0; 2.0 2.0; 3.0 3.0]
        @test isnothing(polish(Pd, [1.0, 2.0, 3.0], [1.0, 1.0], 1e-3, 1.0))
        z = enet(lasso, P, y)
        lam = maximum(abs, P' * y) * sqrt(lasso.strength.ratio)
        corr = P' * (y .- P * z)
        for k in 1:5
            @test if iszero(z[k])
                abs(corr[k]) <= lam + 1e-8
            else
                isapprox(corr[k], lam * sign(z[k]); atol = 1e-8)
            end
        end
        # #1885: a ridge alone has no path, so `MiddleOfPath` refuses `theta = 0`, and
        # `FixedStrength` takes it.
        @test_throws DomainError ElasticNet(; theta = 0)
        @test_throws DomainError ElasticNet(; theta = 1.1)
        @test_throws DomainError ElasticNet(; theta = -0.1)
        @test_throws DomainError MiddleOfPath(; ratio = 1)
        @test_throws DomainError MiddleOfPath(; ratio = 0)
        @test_throws DomainError FixedStrength(; gamma = 0)
        # A fit at an infinite strength has no duality gap.
        @test_throws DomainError FixedStrength(; gamma = Inf)
        @test_throws DomainError CoordinateDescent(; max_iters = 0)
        @test_throws DomainError CoordinateDescent(; tol = 0)
        @test_throws DomainError ElasticNet(; gap_tol = -1e-8)
        @test_throws DomainError ElasticNet(; intercept_col = 0)
        @test_throws DomainError InterceptColumn(0)
        @test_throws IsEmptyError ElasticNet(; w = StatsBase.pweights(Float64[]))
        @test ElasticNet(; theta = 0, strength = FixedStrength(; gamma = 1)).theta == 0
    end

    @testset "The elastic net as a penalised regression target (#1885)" begin
        # The optimality conditions on the standardised, weighted design: an unpenalised
        # column has a zero weighted correlation with the residual, an active penalised one
        # the subgradient of the penalty, and an inactive one a correlation inside it.
        function kkt(tgt, X, y)
            m = S.fit(tgt, X, y)
            b = S.coef(m)
            lam = m.gamma
            n = size(X, 2)
            v = isnothing(tgt.w) ? ones(size(X, 1)) : po.kish_frequency_weights(tgt.w)
            s = ones(n)
            if !isnothing(tgt.ve)
                s = map(x -> iszero(x) ? 1.0 : x, vec(std(tgt.ve, X; dims = 1)))
                isnothing(tgt.intercept_col) || (s[tgt.intercept_col] = 1.0)
            end
            P = X ./ s'
            z = b .* s
            corr = P' * (v .* (y .- P * z))
            return maximum(map(1:n) do k
                               if k == something(tgt.intercept_col, 0)
                                   abs(corr[k])
                               elseif iszero(z[k])
                                   max(abs(corr[k]) - lam * tgt.theta, 0)
                               else
                                   abs(corr[k] - lam * tgt.theta * sign(z[k]) -
                                       lam * (1 - tgt.theta) * z[k])
                               end
                           end)
        end
        rng4 = StableRNG(3)
        Xr = randn(rng4, 30, 4)
        yr = Xr * [0.5, -0.2, 0.0, 0.3] .+ 0.1 .* randn(rng4, 30)
        X1 = [ones(30) Xr[:, 2:4]]
        wv = StatsBase.pweights(rand(rng4, 30))
        ic1 = InterceptColumn(1)
        @test kkt(ElasticNet(), Xr, yr) < 1e-12
        @test kkt(ElasticNet(; w = wv), Xr, yr) < 1e-12
        @test kkt(factory(ElasticNet(), ic1), X1, yr) < 1e-12
        @test kkt(factory(factory(ElasticNet(; ve = SimpleVariance()), wv), ic1), X1, yr) <
              1e-12
        @test kkt(ElasticNet(; theta = 0.5, strength = FixedStrength(; gamma = 4.0),
                             ve = SimpleVariance()), Xr, yr) < 1e-12
        # The standardisation divides each column by its deviation, and the fit scales the
        # coefficients back: the same fit as on the standardised columns.
        sd = vec(std(Xr; dims = 1))
        fx = FixedStrength(; gamma = 2.0)
        @test enet(ElasticNet(; strength = fx, ve = SimpleVariance()), Xr, yr) ≈
              enet(ElasticNet(; strength = fx), Xr ./ sd', yr) ./ sd
        # A column of zero deviation that no estimator names keeps its units.
        Xc = [ones(30) Xr[:, 2:4]]
        @test enet(ElasticNet(; strength = fx, ve = SimpleVariance()), Xc, yr)[1] ≈
              enet(ElasticNet(; strength = fx), [ones(30) Xr[:, 2:4] ./ sd[2:4]'], yr)[1]
        # The ridge at a fixed strength is the closed form.
        ridge = ElasticNet(; theta = 0, strength = FixedStrength(; gamma = 2.0))
        @test enet(ridge, Xr, yr) ≈ (Xr' * Xr + 2.0I) \ (Xr' * yr)
        # The weights are scaled to their Kish count, so uniform weights give the unweighted
        # fit, and equal weights on a subset give the fit of the subset alone.
        fx3 = FixedStrength(; gamma = 3.0)
        @test enet(ElasticNet(; strength = fx3, w = StatsBase.pweights(fill(0.2, 30))), Xr,
                   yr) ≈ enet(ElasticNet(; strength = fx3), Xr, yr)
        @test enet(ElasticNet(; strength = fx3,
                              w = StatsBase.aweights([fill(1.0, 20); zeros(10)])), Xr, yr) ≈
              enet(ElasticNet(; strength = fx3), Xr[1:20, :], yr[1:20])
        # A large strength shrinks every slope to zero and leaves the intercept at the
        # weighted mean of the response; a response that no column explains stops at the
        # start point.
        big = factory(ElasticNet(; strength = FixedStrength(; gamma = 1e8), w = wv), ic1)
        @test enet(big, X1, yr) ≈ [mean(yr, wv), 0, 0, 0]
        @test enet(factory(ElasticNet(), ic1), ones(5, 1), fill(2.0, 5)) ≈ [2.0]
        # The verbs of the interface: `factory` carries the weights to `ve` and keeps the
        # intercept column, an unpenalised target ignores the intercept column, and the
        # target states its weights.
        tw = factory(factory(ElasticNet(; ve = SimpleVariance()), ic1), wv)
        @test tw.w === wv && tw.ve.w === wv && tw.intercept_col == 1
        @test po.regression_target_weights(tw) === wv
        @test isnothing(po.regression_target_weights(ElasticNet()))
        @test factory(LinearModel(), ic1) === LinearModel()
        @test !po.is_basis_invariant(ElasticNet())
        @test po.penalty_strength(fx, [1.0, -5.0], 0.5) == 2.0
        @test po.penalty_strength(MiddleOfPath(; ratio = 0.25), [1.0, -5.0], 0.5) == 5.0
        @test po.penalty_strength(MiddleOfPath(), Float64[], 0.5) == 0
    end

    # The rule of `# Interfaces` of `AbstractPenaltyStrength`: a strength of zero is allowed.
    struct ZeroStrength2931 <: po.AbstractPenaltyStrength end
    po.penalty_strength(::ZeroStrength2931, ::AbstractVector, ::Real) = 0.0
    # An algorithm that returns the start point plus a step, so the test states the
    # coefficients that the gap reads.
    struct Shifted2931{T1, T2} <: po.AbstractElasticNetAlgorithm
        alg::T1
        step::T2
    end
    function po.elastic_net_solve(alg::Shifted2931, args...)
        return po.elastic_net_solve(alg.alg, args...) .+ alg.step
    end
    # An algorithm that returns coefficients that are not finite.
    struct NotFinite2931 <: po.AbstractElasticNetAlgorithm end
    function po.elastic_net_solve(::NotFinite2931, prob, args...)
        return fill(oftype(first(prob.z), NaN), length(prob.z))
    end

    @testset "The duality gap of an elastic net, and the lasso (#2931)" begin
        rng7 = StableRNG(2931)
        n = 50
        Xd = [ones(n) randn(rng7, n, 4)]
        yd = Xd * [0.4, 1, -0.5, 0, 0.25] .+ randn(rng7, n)
        wv = StatsBase.pweights(rand(rng7, n))
        ic1 = InterceptColumn(1)
        cd = CoordinateDescent()
        fx = FixedStrength(; gamma = 4.0)
        # The objective of `ElasticNet` at the coefficients of a fit, written by hand.
        function objective(tgt, m, X, y)
            v = isnothing(tgt.w) ? ones(length(y)) : po.kish_frequency_weights(tgt.w)
            b = S.coef(m)
            p = [k for k in eachindex(b) if k != something(tgt.intercept_col, 0)]
            return sum(v .* (y .- X * b) .^ 2) +
                   m.gamma *
                   (2 * tgt.theta * sum(abs, b[p]) + (1 - tgt.theta) * sum(abs2, b[p]))
        end
        step = [0.1, -0.02, 0.0, 0.05, 0.01]
        for theta in (0.0, 0.5, 0.99, 1), w in (nothing, wv), ic in (nothing, ic1)
            target(alg; gap_tol = 1e-8) = factory(ElasticNet(; theta = theta, strength = fx,
                                                             w = w, alg = alg,
                                                             gap_tol = gap_tol), ic)
            # At the optimum the gap is a rounding error, and the fit raises no warning.
            m = @test_logs S.fit(target(cd), Xd, yd)
            scale = sum(abs2, yd)
            @test 0 <= m.gap < 1e-13 * scale
            # Away from it the gap is at least the distance from the minimum, and the fit
            # warns unless the tolerance allows the gap.
            off = target(Shifted2931(cd, step))
            md = @test_logs((:warn, r"did not reach the optimum"), S.fit(off, Xd, yd))
            d = objective(off, md, Xd, yd) - objective(off, m, Xd, yd)
            @test 0 < d <= md.gap * (1 + 1e-12)
            loose = @test_logs(S.fit(target(Shifted2931(cd, step); gap_tol = 1.0), Xd, yd))
            @test loose.gap == md.gap && loose.b == md.b
        end
        # At a strength of zero the gap is the distance from the least-squares fit.
        for ic in (nothing, ic1)
            tz(alg) = factory(ElasticNet(; theta = 1, strength = ZeroStrength2931(),
                                         alg = alg), ic)
            m = S.fit(tz(cd), Xd, yd)
            @test S.coef(m) ≈ Xd \ yd && m.gap < 1e-13 * sum(abs2, yd)
            md = @test_logs((:warn, r"did not reach the optimum"),
                            S.fit(tz(Shifted2931(cd, step)), Xd, yd))
            @test md.gap ≈ md.rss - m.rss
        end
        # A cap that stops the sweeps early warns, and names the algorithm.
        rng2 = StableRNG(2)
        P = 1 .+ 0.02 .* randn(rng2, 4, 5)
        y = P[:, end] .* (1 .+ 0.03 .* randn(rng2, 4))
        @test_logs((:warn, r"CoordinateDescent"),
                   S.fit(ElasticNet(; alg = CoordinateDescent(; max_iters = 1000)), P, y))
        @test_logs S.fit(ElasticNet(), P, y)
        # A response that no column explains, zero included, has no gap and no warning.
        for yc in (zeros(n), fill(1e6, n))
            m = @test_logs S.fit(factory(Lasso(), ic1), Xd, yc)
            @test m.gap <= n * eps() * sum(abs2, yc)
        end
        # A gap of `NaN` compares below no limit, and the fit warns all the same.
        m = @test_logs((:warn, r"NotFinite2931"),
                       S.fit(factory(ElasticNet(; strength = fx, alg = NotFinite2931()),
                                     ic1), Xd, yd))
        @test isnan(m.gap)
        # Single precision reaches its own rounding error, which can be above the default
        # tolerance, so the fit takes a larger one.
        X32, y32 = Float32.(Xd), Float32.(yd)
        yy32 = sum(abs2, y32)
        m = @test_logs S.fit(factory(ElasticNet(; gap_tol = 1e-4), ic1), X32, y32)
        @test 0 <= m.gap < 1e-5 * yy32
        # The rounding term of the limit is one unit, and not one for each row, so a fit off
        # the optimum by less than one unit for each row warns too.
        near = factory(ElasticNet(; theta = 0.99, strength = fx,
                                  alg = Shifted2931(cd, Float32[0, 7e-5, 0, 0, 0])), ic1)
        m = @test_logs((:warn, r"did not reach the optimum"), S.fit(near, X32, y32))
        @test 2 * eps(Float32) * yy32 < m.gap < n * eps(Float32) * yy32
        # A constant column is a multiple of the intercept column, so its best coefficient is
        # zero. The equations of the two are singular but for rounding, and the polish took
        # their solution, with coefficients near 1e12. The columns of two groups that
        # partition the rows add up to the intercept column in the same way.
        half = [fill(1.0, n ÷ 2); zeros(n - n ÷ 2)]
        for theta in (0.99, 1), w in (nothing, wv)
            tc = factory(ElasticNet(; theta = theta, w = w), ic1)
            m = S.fit(tc, Xd, yd)
            for c in (0.003, 0.1, 1 / 3, 0.5, 0.7)
                mc = @test_logs S.fit(tc, [Xd fill(c, n)], yd)
                @test mc.b[end] == 0 && mc.b[1:(end - 1)] ≈ m.b && mc.rdof ≈ m.rdof
            end
            md = @test_logs S.fit(tc, [Xd half 1 .- half], yd)
            @test maximum(abs, md.b) < 10
        end
        # The deviation of this column is zero without rounding, so `ve` leaves its units.
        tv = factory(Lasso(; ve = SimpleVariance()), ic1)
        m = S.fit(tv, Xd, yd)
        mc = @test_logs S.fit(tv, [Xd fill(0.5, n)], yd)
        @test mc.b[end] == 0 && mc.b[1:(end - 1)] ≈ m.b
        # The sum of 0.1 rounds, so this deviation is zero through the constant column rule.
        mc = @test_logs S.fit(tv, [Xd fill(0.1, n)], yd)
        @test mc.b[end] == 0 && mc.b[1:(end - 1)] ≈ m.b
        # A column of zeros has no coordinate update at theta = 1, where its denominator is
        # zero. Its coefficient is zero, and the other coefficients are the bits of the fit
        # without the column. A strength of zero has the same denominator at every theta.
        for ve in (nothing, SimpleVariance()), w in (nothing, wv), theta in (0.5, 1),
            st in (MiddleOfPath(), fx, ZeroStrength2931())

            tz = factory(ElasticNet(; theta = theta, strength = st, ve = ve, w = w), ic1)
            m = S.fit(tz, Xd, yd)
            mz = @test_logs S.fit(tz, [Xd zeros(n)], yd)
            @test mz.b == [m.b; 0] && mz.gamma == m.gamma
            @test mz.rdof ≈ m.rdof && mz.df ≈ m.df && isapprox(mz.gap, m.gap; atol = 1e-12)
        end
        # The preset is the elastic net at theta = 1 with the exact path, and it takes no theta.
        lars = LeastAngleRegression()
        @test Lasso() == ElasticNet(; theta = 1, alg = lars)
        ls = Lasso(; strength = fx, w = wv, ve = SimpleVariance())
        @test ls == ElasticNet(; theta = 1, strength = fx, w = wv, ve = SimpleVariance(),
                               alg = lars)
        @test ls.ve.w === wv
        @test_throws ArgumentError Lasso(; theta = 0.5)
        @test count(iszero,
                    S.coef(S.fit(Lasso(; strength = FixedStrength(; gamma = 20.0)), Xd, yd))) >=
              1
    end

    @testset "A penalised fit states its degrees of freedom (#1899)" begin
        rng5 = StableRNG(7)
        n = 60
        Xd = [ones(n) randn(rng5, n, 5)]
        beta = [0.5, 1, -0.5, 0, 0, 0.25]
        yd = Xd * beta .+ randn(rng5, n)
        aw = StatsBase.aweights(rand(rng5, n))
        ic1 = InterceptColumn(1)
        # At theta = 0 and a strength near zero, the fit is the least-squares fit, and its
        # scores are the scores of `LinearModel` under the same weights.
        for w in (nothing, aw)
            en = factory(ElasticNet(; theta = 0, strength = FixedStrength(; gamma = 1e-10),
                                    w = w), ic1)
            lm = isnothing(w) ? LinearModel() : factory(LinearModel(), w)
            m = S.fit(en, Xd, yd)
            g = S.fit(lm, Xd, yd)
            @test isapprox(S.dof(m), S.dof(g); atol = 1e-8)
            @test S.nobs(m) ≈ S.nobs(g) &&
                  isapprox(S.deviance(m), S.deviance(g); rtol = 1e-9)
            for f in (S.loglikelihood, S.aic, S.aicc, S.bic)
                @test isapprox(f(m), f(g); atol = 1e-8)
            end
            @test isapprox(po.residual_count(m, Xd), n - 6; atol = 1e-8)
            @test po.residual_count(g, Xd) === n - 6
        end
        # The counts against the smoother built by hand, on standardised, weighted columns.
        tgt = factory(factory(ElasticNet(; theta = 0.6,
                                         strength = FixedStrength(; gamma = 5.0),
                                         ve = SimpleVariance()), aw), ic1)
        m = S.fit(tgt, Xd, yd)
        sd = vec(std(tgt.ve, Xd; dims = 1))
        sd[1] = 1
        P = Xd ./ sd'
        v = po.kish_frequency_weights(aw)
        A = findall(.!iszero.(S.coef(m)))
        DA = Diagonal([k == 1 ? 0.0 : 1.0 for k in A])
        H = P[:, A] *
            ((P[:, A]' * (v .* P[:, A]) + m.gamma * 0.4 * DA) \ (P[:, A]' * Diagonal(v)))
        Sm = Diagonal(sqrt.(v)) * H * Diagonal(1 ./ sqrt.(v))
        @test m.df ≈ tr(H)
        @test m.rdof ≈ n - tr(2Sm - Sm' * Sm)
        @test m.rss ≈ sum(v .* (yd .- Xd * S.coef(m)) .^ 2) && m.nobs ≈ sum(v)
        # A ridge spends fewer parameters than its columns, and its residual count is below
        # the count of `N − tr(H)`, which overstates it.
        rg = S.fit(ElasticNet(; theta = 0, strength = FixedStrength(; gamma = 30.0)), Xd,
                   yd)
        Hr = Xd * ((Xd' * Xd + 30.0I) \ Xd')
        @test rg.df ≈ tr(Hr) && rg.df < 6
        @test rg.rdof ≈ n - tr(2Hr - Hr' * Hr) && rg.rdof < n - rg.df
        # At theta = 1, an active set with more columns than rows has the rank as its count.
        Xw = randn(StableRNG(3), 5, 8)
        mw = S.fit(ElasticNet(; theta = 1.0, strength = FixedStrength(; gamma = 1e-4),
                              alg = CoordinateDescent(; max_iters = 2000)), Xw,
                   randn(StableRNG(4), 5))
        @test count(!iszero, S.coef(mw)) == 8
        @test mw.df ≈ 5 && isapprox(mw.rdof, 0; atol = 1e-10)
        # A zero active set spends nothing.
        m0 = S.fit(ElasticNet(; strength = FixedStrength(; gamma = 1e12)), Xd[:, 2:end], yd)
        @test m0.df == 0 && m0.rdof == n
        # The gradient of the strength against a central difference in `g`.
        mp = MiddleOfPath()
        g = [0.3, -1.2, 0.5]
        hg = 1e-6
        fd = [(po.penalty_strength(mp, g .+ hg .* (1:3 .== k), 0.7) -
               po.penalty_strength(mp, g .- hg .* (1:3 .== k), 0.7)) / (2hg) for k in 1:3]
        @test po.penalty_strength_gradient(mp, g, 0.7) ≈ fd
        @test po.penalty_strength_gradient(FixedStrength(; gamma = 1.0), g, 0.7) == zeros(3)
        @test isempty(po.penalty_strength_gradient(mp, Float64[], 0.7))
        # The divergence of the fit by central differences. Under `MiddleOfPath` the count
        # with `StrengthDivergence()` is the divergence at each draw, and the trace alone is
        # above it. Under `FixedStrength` the trace is the divergence, and the rule adds zero.
        function divergence(tgt, X, y; h = 1e-6)
            return sum(eachindex(y)) do i
                e = h .* (eachindex(y) .== i)
                (S.predict(S.fit(tgt, X, y .+ e), X)[i] -
                 S.predict(S.fit(tgt, X, y .- e), X)[i]) / (2h)
            end
        end
        rng6 = StableRNG(11)
        for theta in (0.5, 0.99), _ in 1:3
            yy = Xd * beta .+ randn(rng6, n)
            plain = factory(ElasticNet(; theta = theta), ic1)
            full = factory(ElasticNet(; theta = theta, sdiv = StrengthDivergence()), ic1)
            d = divergence(plain, Xd, yy)
            @test isapprox(S.fit(full, Xd, yy).df, d; atol = 1e-6)
            @test S.fit(plain, Xd, yy).df > d
            @test S.fit(full, Xd, yy).rdof == S.fit(plain, Xd, yy).rdof
        end
        wve = factory(factory(ElasticNet(; theta = 0.7, ve = SimpleVariance()), aw), ic1)
        wvs = factory(factory(ElasticNet(; theta = 0.7, ve = SimpleVariance(),
                                         sdiv = StrengthDivergence()), aw), ic1)
        @test isapprox(S.fit(wvs, Xd, yd).df, divergence(wve, Xd, yd); atol = 1e-6)
        nic = ElasticNet(; theta = 0.7, sdiv = StrengthDivergence())
        @test isapprox(S.fit(nic, Xd, yd).df, divergence(ElasticNet(; theta = 0.7), Xd, yd);
                       atol = 1e-6)
        fx = FixedStrength(; gamma = 3.0)
        fx0 = factory(ElasticNet(; theta = 0.7, strength = fx), ic1)
        fx1 = factory(ElasticNet(; theta = 0.7, strength = fx, sdiv = StrengthDivergence()),
                      ic1)
        @test S.fit(fx1, Xd, yd).df == S.fit(fx0, Xd, yd).df
        @test isapprox(S.fit(fx0, Xd, yd).df, divergence(fx0, Xd, yd); atol = 1e-6)
        # `factory` keeps the rule.
        @test factory(factory(fx1, aw), ic1).sdiv === StrengthDivergence()
    end

    @testset "The stepwise search reads a penalised fit under aic, aicc and bic (#1899)" begin
        rng7 = StableRNG(5)
        n = 60
        F = randn(rng7, n, 5)
        Xs = hcat(F * [1.0, -0.5, 0, 0, 0.25] .+ randn(rng7, n),
                  F * [0.3, 0, 0, 1.0, 0] .+ randn(rng7, n))
        # The valid pairs construct, and a refused pair is a `MethodError`, through the
        # keyword and the positional constructor alike.
        for c in (:aic, :aicc, :bic)
            @test StepwiseRegression(; crit = c, target = ElasticNet()).target ==
                  ElasticNet()
        end
        for c in (:r2, :adjr2, PValue())
            @test_throws MethodError StepwiseRegression(; crit = c, target = ElasticNet())
            @test StepwiseRegression(; crit = c).target == LinearModel()
        end
        @test_throws MethodError StepwiseRegression(; target = ElasticNet())
        @test_throws MethodError StepwiseRegression(Val(:r2), ForwardSelection(),
                                                    ElasticNet(), BatchChoice(), nothing,
                                                    nothing)
        # Each search runs, names the intercept to the target, and writes the residual count
        # of the fit of each asset into `edof`, a real count.
        for c in (:aic, :aicc, :bic), alg in (ForwardSelection(), BackwardElimination())
            re = StepwiseRegression(; crit = c, direction = alg, target = ElasticNet())
            r = regression(re, Xs, F)
            @test eltype(r.edof) == Float64
            for i in 1:2
                inc = po.stepwise_factor_set(re, re.target, Xs[:, i], F, i)
                m = S.fit(factory(ElasticNet(), InterceptColumn(1)), [ones(n) F[:, inc]],
                          Xs[:, i])
                @test r.edof[i] ≈ m.rdof &&
                      n - 1 - length(inc) <= r.edof[i] <= n - m.df + 1e-10
                @test r.b[i] ≈ S.coef(m)[1]
            end
        end
        # An unpenalised target keeps its integer count.
        rl = regression(StepwiseRegression(; crit = :aic), Xs, F)
        @test eltype(rl.edof) == Int &&
              rl.edof == [n - 1 - count(!iszero, rl.M[i, :]) for i in 1:2]
        # A selected factor that the penalty sets to zero keeps its place in the set, with a
        # zero in its row, and the intercept stays at the mean of the asset.
        big = ElasticNet(; strength = FixedStrength(; gamma = 1e10))
        rb = regression(StepwiseRegression(; crit = :bic, target = big,
                                           included = [[1, 2], [4]]), Xs, F)
        @test all(iszero, rb.M) && rb.b ≈ vec(mean(Xs; dims = 1))
        @test rb.edof ≈ [n - 1, n - 1]
    end

    @testset "The trend-reverting fraction" begin
        # One asset, alternating levels: every level from the third is a turning point.
        @test po.trend_reverting_fraction(reshape([1.0, 2, 1, 2], :, 1)) == 1
        # Monotone levels have none; below three levels the fraction is zero.
        @test po.trend_reverting_fraction(reshape([1.0, 2, 3, 4], :, 1)) == 0
        @test po.trend_reverting_fraction(ones(2, 3)) == 0
        # Two assets, one alternating and one monotone: half the cells.
        @test po.trend_reverting_fraction([1.0 1; 2 2; 1 3; 2 4]) == 0.5
        # #1188: the fraction takes the element type of the levels, so a Float32 panel
        # gives a Float32 forecast.
        @test po.trend_reverting_fraction(Float32[1 1; 2 2; 1 3; 2 4]) === 0.5f0
        @test po.trend_reverting_fraction(ones(Float32, 2, 3)) === 0.0f0
        X32 = Float32.(0.02 .* randn(StableRNG(5), 20, 4))
        k32 = KernelTrendPattern(; nu = 0.5f0,
                                 target = ElasticNet(; theta = 0.99f0,
                                                     strength = MiddleOfPath(;
                                                                             ratio = 1.0f-3),
                                                     alg = CoordinateDescent(;
                                                                             tol = 1.0f-6)))
        @test eltype(vec(mean(PriceLevelExpectedReturns(; stat = k32), X32))) == Float32
    end

    @testset "The statistic: the hand recursion, the fold, the batch and the memory" begin
        w, nu = 5, 0.5
        alg = KernelTrendPattern(; window = w, nu = nu)
        @test alg.window == 5 && alg.nu == 0.5 && alg.target == ElasticNet()
        @test po.folds(alg) && isnothing(po.window_rows(alg)) && po.memory_rows(alg) == 2w
        @test po.rows_needed(alg) == 1
        # The paper's three states, row by row, on the levels the memory reaches; the
        # first prediction is the current price, and every later one is the previous row's
        # brought into the current level's units.
        phat = ones(N)
        hand = zeros(T, N)
        for t in 1:T
            H = X[max(1, t - 2w + 1):t, :]
            P = levels(H)
            L = size(P, 1)
            Pw = P[max(1, L - w + 1):L, :]
            ptilde = vec(maximum(Pw; dims = 1))
            y = nu .* ptilde .+ (1 - nu) .* (t == 1 ? phat : phat ./ X[t, :])
            Pt = permutedims(Pw)
            yhat = max.(Pt * enet(alg.target, Pt, y), 0)
            lam = po.trend_reverting_fraction(P)
            c = min.(lam ./ (2 .* X[t, :]), 1)
            phat = c .* ptilde .+ (1 .- c) .* yhat
            hand[t, :] .= phat
        end
        me = PriceLevelExpectedReturns(; stat = alg)
        mf = me
        for t in 1:T
            mf = po.partial_fit!(mf, R[t, :])
            @test isapprox(1 .+ vec(mean(mf)), hand[t, :]; atol = 1e-12)
            @test size(mf.cache.hist, 1) == min(t, 2w)
        end
        @test mf.cache.n == T
        @test isapprox(mf.cache.hist, X[(T - 2w + 1):T, :]; atol = 1e-15)
        # The batch over the returns is the same recursion, to rounding.
        @test maxerr(vec(mean(mf)), vec(mean(me, R))) < 1e-12
        @test maxerr(vec(mean(po.partial_fit!(me, R))), vec(mean(me, R))) < 1e-15
        @test po.supports_partial_fit(me) && po.rows_needed(me) == 1
        # The cold start: after one row two levels exist, the fraction is zero, and the
        # prediction is the regression of the peak-and-price mix on the two levels.
        one_row = po.partial_fit!(me, R[1, :])
        @test one_row.cache.n == 1 && size(one_row.cache.hist) == (1, N)
        P1 = levels(X[1:1, :])
        y1 = nu .* vec(maximum(P1; dims = 1)) .+ (1 - nu)
        Pt1 = permutedims(P1)
        @test isapprox(1 .+ vec(mean(one_row)), max.(Pt1 * enet(alg.target, Pt1, y1), 0);
                       atol = 1e-12)
        # A flat panel is shrunk alike in every asset: the middle of the path takes
        # `sqrt(ratio)` off the regression of ones on ones, the ridge share a little more,
        # and the recursion compounds it to the fixed point `p̂ = s (ν + (1 − ν) p̂)`, so the
        # centred forecast is zero.
        flat = vec(mean(me, zeros(12, N)))
        shrink = 1 - sqrt(alg.target.strength.ratio)
        @test isapprox(flat, fill(shrink * nu / (1 - shrink * (1 - nu)) - 1, N);
                       atol = 5e-4)
        @test maxerr(flat, fill(flat[1], N)) < 1e-12
        # The state with a memory pays the partial-fit interface: copy aliases nothing, a
        # view slices the memory's columns, and the merge is refused.
        st = mf.cache
        c = copy(st)
        @test c.hist == st.hist && c.hist !== st.hist && c.stat !== st.stat
        v = po.port_opt_view(st, [2, 4])
        @test v.hist == st.hist[:, [2, 4]] && v.stat == st.stat[[2, 4]]
        @test po.port_opt_view(mf, [1, 3]).cache.hist == st.hist[:, [1, 3]]
        @test_throws ArgumentError po.merge_states(st, c)
        # A statistic without a memory carries `nothing` there, and its fold is unchanged.
        ema = po.partial_fit!(PriceLevelExpectedReturns(;
                                                        stat = ExponentialMovingAverage()),
                              R[1:3, :])
        @test isnothing(ema.cache.hist) && po.memory_rows(ExponentialMovingAverage()) == 0
        @test isnothing(copy(ema.cache).hist) &&
              isnothing(po.port_opt_view(ema.cache, [1]).hist)
        @test isnothing(po.push_memory(ExponentialMovingAverage(), nothing, X[1, :]))
        @test_throws DomainError KernelTrendPattern(; window = 1)
        @test_throws DomainError KernelTrendPattern(; nu = -0.1)
        @test_throws DomainError KernelTrendPattern(; nu = 1.5)
    end

    @testset "The step: the paper's five-asset example, the hold, the ball" begin
        # Table 3 of the paper: the forecast, the one-hot allocation, the kernel and the
        # next allocation at the paper's defaults. The printed forecast is rounded to four
        # digits, which at `eta = 1000` moves the projected answer at the third.
        xh = [0.8677, 0.8697, 0.8223, 0.8215, 0.8235]
        w = [0.0, 1.0, 0.0, 0.0, 0.0]
        dev = xh .- mean(xh)
        K = exp.(-abs.((w .- mean(w)) .- dev) .^ (1 / 6))
        @test isapprox(K, [0.4580, 0.3838, 0.4713, 0.4715, 0.4709]; atol = 1e-4)
        set5 = po.resolve_allocation_set(BoundedAllocationSet(), 5, false, Float64)
        alg = KernelTrendTracking(; me = CustomValueExpectedReturns(; val = xh .- 1))
        @test alg.eta == 1000 && alg.q == 6
        _, w2 = po.online_update!(alg, nothing, w, ones(5), nothing, set5)
        @test isapprox(w2, [0.6111, 0.3889, 0, 0, 0]; atol = 5e-3)
        @test w2 ≈ po.project_simplex(w .+ 1000 .* K .* dev)
        # The step is not normalised: doubling the centred forecast doubles the raw step.
        alg2 = KernelTrendTracking(; me = CustomValueExpectedReturns(; val = 2 .* dev),
                                   eta = 0.1)
        alg1 = KernelTrendTracking(; me = CustomValueExpectedReturns(; val = dev),
                                   eta = 0.1)
        K1 = exp.(-abs.((w .- mean(w)) .- dev) .^ (1 / 6))
        K2 = exp.(-abs.((w .- mean(w)) .- 2 .* dev) .^ (1 / 6))
        _, s1 = po.online_update!(alg1, nothing, w, ones(5), nothing, set5)
        _, s2 = po.online_update!(alg2, nothing, w, ones(5), nothing, set5)
        @test s1 ≈ po.project_simplex(w .+ 0.1 .* K1 .* dev)
        @test s2 ≈ po.project_simplex(w .+ 0.2 .* K2 .* dev)
        @test count(>(0), s1) > 1
        # A flat forecast holds, and so does the statistic's on a flat panel.
        set = po.resolve_allocation_set(BoundedAllocationSet(), N, false, Float64)
        u = fill(1 / N, N)
        flat = KernelTrendTracking(; me = CustomValueExpectedReturns(; val = zeros(N)))
        _, wh = po.online_update!(flat, nothing, u, X[5, :], nothing, set)
        @test wh == u
        flat_rd = ReturnsResult(; nx = nx, X = zeros(12, N))
        @test optimise(OPS(; rule = KernelTrendPatternTracking()), flat_rd).w ≈ u
        # At the default the answer through the statistic is one-hot on real data, unless two
        # kernel-scaled forecasts are within `2 / eta`. The default cap reaches the polished
        # path, so a larger cap gives the same answer (#1259). On rows 1:18 two assets are
        # within `2 / eta`; a cap of 1000 sweeps gave a one-hot answer there, from a path the
        # sweeps had not solved.
        opt = OPS(; rule = KernelTrendPatternTracking())
        wo = optimise(opt, rows(rd, 1:18)).w
        @test wo ≈ optimise(OPS(; rule = KernelTrendPatternTracking(; max_iters = 10^7)),
                   rows(rd, 1:18)).w
        @test count(>(1e-12), wo) == 2 && sum(wo) ≈ 1
        @test count(>(1e-12), optimise(opt, rows(rd, 1:20)).w) == 1
        @test count(>(1e-12),
                    optimise(OPS(; rule = KernelTrendPatternTracking(; max_iters = 1000)),
                             rows(rd, 1:18)).w) == 1
        # Validation and the forecaster slot.
        @test_throws DomainError KernelTrendTracking(; eta = 0)
        @test_throws DomainError KernelTrendTracking(; q = 0)
        @test_throws ArgumentError KernelTrendTracking(;
                                                       me = Online(SimpleExpectedReturns()))
        @test po.rows_needed(KernelTrendTracking()) == 1
        @test po.rows_needed(KernelTrendTracking(; me = PriceLevelExpectedReturns())) == 4
        @test po.port_opt_view(KernelTrendTracking(; eta = 3, q = 4), [1, 2]).q == 4
        # The paper's constructor addresses every parameter.
        k = KernelTrendPatternTracking(; window = 3, nu = 0.4, theta = 0.9, ratio = 1e-2,
                                       max_iters = 50, tol = 1e-6, q = 5, eta = 900)
        @test k.me.stat.window == 3 &&
              k.me.stat.nu == 0.4 &&
              k.me.stat.target.theta == 0.9 &&
              k.me.stat.target.strength.ratio == 1e-2 &&
              k.me.stat.target.alg.max_iters == 50 &&
              k.me.stat.target.alg.tol == 1e-6 &&
              k.q == 5 &&
              k.eta == 900
        @test isa(KernelTrendPatternTracking().me.stat, KernelTrendPattern)
        @test KernelTrendPatternTracking().me.stat.target == ElasticNet()
        # #1885: the regression of the intermediate state is a swappable target. Ordinary
        # least squares on the same window runs, and differs from the elastic net.
        ols = PriceLevelExpectedReturns(;
                                        stat = KernelTrendPattern(; target = LinearModel()))
        mo = vec(mean(ols, R[1:18, :]))
        @test all(isfinite, mo) && length(mo) == N
        @test maxerr(mo,
                     vec(mean(PriceLevelExpectedReturns(; stat = KernelTrendPattern()),
                              R[1:18, :]))) > 1e-6
        @test sum(optimise(OPS(; rule = KernelTrendTracking(; me = ols)), rows(rd, 1:18)).w) ≈
              1
    end

    @testset "The head's verbs" begin
        for alg in (KernelTrendPatternTracking(),
                    KernelTrendTracking(; me = SimpleExpectedReturns(), eta = 0.5))
            opt = OPS(; rule = alg)
            @test po.rows_needed(opt) == 1
            o = po.partial_fit!(opt, rows(rd, 1:10))
            @test o.cache.X.X.n == 1 && isa(o.cache.st.st, po.ForecasterState)
            o = po.partial_fit!(o, rows(rd, 11:17))
            o = po.partial_fit!(o, rows(rd, 18:18))
            a = optimise(o)
            b = optimise(opt, rows(rd, 1:18))
            @test a.w == b.w
            @test sum(a.w) ≈ 1 && all(a.w .>= -1e-12)
            @test isnothing(a.pr) && isa(a.retcode, OptimisationSuccess)
            # The folded forecast equals the batch forecast over the same rows.
            folded = 1 .+ vec(mean(o.cache.st.st.me))
            batch = 1 .+ vec(mean(alg.me, R[1:18, :]))
            @test maxerr(folded, batch) < 1e-12
            # A bounded set is honoured in the rule's Euclidean geometry.
            capped = OPS(; rule = alg,
                         set = BoundedAllocationSet(;
                                                    wb = WeightBounds(; lb = 0, ub = 0.5)))
            wc = optimise(capped, rows(rd, 1:18)).w
            @test all(wc .<= 0.5 + 1e-12) && sum(wc) ≈ 1
            # A view of the head slices the rule, its carrier and the carrier's memory.
            v = po.port_opt_view(o, [1, 2, 4])
            @test length(optimise(v).w) == 3
            c = copy(o.cache)
            @test c.st.st.me.cache !== o.cache.st.st.me.cache
            # A walk-forward at test_size = 1 through the online arm.
            cv = OnlineIndexWalkForward(5, 1)
            pred = cross_val_predict(opt, rows(rd, 1:12), cv)
            @test isapprox(pred.pred[1].res.w, optimise(opt, rows(rd, 1:5)).w; atol = 1e-14)
        end
        h = po.partial_fit!(OPS(; rule = KernelTrendPatternTracking()), rows(rd, 1:12))
        @test size(h.cache.st.st.me.cache.hist) == (10, N)
    end

    @testset "Show" begin
        @test occursin("KernelTrendTracking",
                       sprint(show, MIME("text/plain"), KernelTrendPatternTracking()))
        @test occursin("ElasticNet", sprint(show, MIME("text/plain"), KernelTrendPattern()))
    end
end
