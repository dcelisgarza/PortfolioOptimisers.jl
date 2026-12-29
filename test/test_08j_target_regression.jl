#=
`TargetRegression` (#2930): one fit of the regression target per asset, on every factor.

The oracle of an unpenalised target is `StepwiseRegression` with every factor pinned in
`included`, which fits the same design by another route. The oracle of a penalised target is a
direct fit of the target on the rows of the asset.
=#
@testset "TargetRegression fits every factor of every asset (#2930)" begin
    using Test, PortfolioOptimisers, StableRNGs, StatsBase, Statistics, LinearAlgebra,
          Logging, Clarabel
    PO = PortfolioOptimisers
    S = PO.StatsAPI
    rng = StableRNG(2930)
    T, K, N = 160, 4, 5
    F = 0.01 .* randn(rng, T, K)
    X = F * randn(rng, K, N) .+ 0.004 .* randn(rng, T, N) .+ 0.0005
    w = aweights(rand(rng, T) .+ 0.1)
    nx, nf = ["A$i" for i in 1:N], ["f$i" for i in 1:K]
    rd = ReturnsResult(; nx = nx, X = X, nf = nf, F = F)
    all_factors(; kw...) = StepwiseRegression(; included = [collect(1:K) for _ in 1:N],
                                              kw...)
    ic1 = InterceptColumn(1)
    # Both routes fit one design by the same solver, and the largest difference measured over
    # these fixtures is a rounding error of the returns.
    function same(a, b)
        return isapprox(a.M, b.M; rtol = 1e-12) &&
               isapprox(a.b, b.b; rtol = 1e-12) &&
               a.edof ≈ b.edof
    end

    @testset "An unpenalised target gives the fit on every factor" begin
        re = TargetRegression()
        @test re.target == LinearModel() && re.choice == BatchChoice()
        rr = regression(re, X, F)
        @test same(rr, regression(all_factors(), X, F))
        @test eltype(rr.edof) == Int && rr.edof == fill(T - K - 1, N)
        @test isnothing(getfield(rr, :L)) && rr.L === rr.M
        # The two Choice Rules agree, because the fit makes no choice.
        rp = regression(TargetRegression(; choice = PinnedChoice()), X, F)
        @test rp.M == rr.M && rp.b == rr.b
        # The weights reach the target through `factory`.
        rw = regression(factory(re, w), X, F)
        @test same(rw, regression(factory(all_factors(), w), X, F))
        @test !isapprox(rw.M, rr.M; rtol = 1e-6)
        # A generalised linear model is a target too.
        glm = GeneralisedLinearModel(; args = (PO.GLM.Normal(),))
        @test isapprox(regression(TargetRegression(; target = glm), X, F).M, rr.M;
                       rtol = 1e-8)
        # The returns data gives the same answer as its two matrices.
        @test regression(re, rd).M == rr.M
        # Single precision stays.
        r32 = regression(re, Float32.(X), Float32.(F))
        @test eltype(r32.M) == Float32 && isapprox(r32.M, rr.M; rtol = 1e-3)
        for kw in ((; weights = rand(T)), (; weights = [1, 2]))
            @test_throws ArgumentError TargetRegression(;
                                                        target = LinearModel(; kwargs = kw))
        end
        @test_throws IsEmptyError TargetRegression(;
                                                   target = LinearModel(;
                                                                        kwargs = (;
                                                                                  weights = aweights(Float64[]))))
        @test_throws IsNonFiniteError regression(re, X,
                                                 [F[1:(end - 1), :]; fill(NaN, 1, K)])
    end

    @testset "A penalised target fits each asset once, and keeps its intercept" begin
        for tgt in (Lasso(), ElasticNet(; theta = 0.5, ve = SimpleVariance()),
                    Lasso(; strength = FixedStrength(; gamma = 5e-3))), wt in (nothing, w)

            t = isnothing(wt) ? tgt : factory(tgt, wt)
            rr = regression(TargetRegression(; target = t), X, F)
            for i in 1:N
                m = S.fit(factory(t, ic1), [ones(T) F], X[:, i])
                @test [rr.b[i]; rr.M[i, :]] == S.coef(m) && rr.edof[i] == m.rdof
            end
            @test eltype(rr.edof) == Float64
        end
        # The penalty is what drops a factor, and a dropped factor is an exact zero.
        rs = regression(TargetRegression(;
                                         target = Lasso(;
                                                        strength = FixedStrength(;
                                                                                 gamma = 5e-3))),
                        X, F)
        @test any(iszero, rs.M) && any(!iszero, rs.M)
        big = Lasso(; strength = FixedStrength(; gamma = 1e6), w = w)
        rb = regression(TargetRegression(; target = big), X, F)
        @test iszero(rb.M) && rb.b ≈ vec(mean(X, w; dims = 1))
    end

    @testset "A factor of zeros gets a loading of zero" begin
        # The column has a squared norm of zero, which is the denominator of its coordinate
        # update at theta = 1.
        Fz = [F zeros(T)]
        # The factor starts late, so it is zero on the rows of asset 2 alone.
        Fs = [F [zeros(T - 60); 0.01 .* randn(rng, 60)]]
        Xs = copy(X)
        Xs[(T - 59):T, 2] .= NaN
        keep = 1:(T - 60)
        for ve in (nothing, SimpleVariance()), wt in (nothing, w)
            tgt = isnothing(wt) ? Lasso(; ve = ve) : factory(Lasso(; ve = ve), wt)
            re = TargetRegression(; target = tgt)
            r0 = @test_logs regression(re, X, F)
            rz = @test_logs regression(re, X, Fz)
            # A matrix product over one more column can round the others in another way.
            @test iszero(rz.M[:, end]) && rz.edof ≈ r0.edof
            @test isapprox(rz.M[:, 1:K], r0.M; rtol = 1e-12) &&
                  isapprox(rz.b, r0.b; rtol = 1e-12)
            rs = @test_logs regression(re, Xs, Fs)
            tk = isnothing(wt) ? tgt : factory(tgt, aweights(w[keep]))
            rk = regression(TargetRegression(; target = tk), X[keep, 2:2], F[keep, :])
            @test all(isfinite, rs.M) && rs.M[2, end] == 0
            @test rs.M[2, 1:K] ≈ rk.M[1, :] && rs.b[2] ≈ rk.b[1]
            # The prior reads the loadings, and it raised on the `NaN` of the column.
            pe = FactorPrior(; re = re)
            pz = prior(pe, ReturnsResult(; nx = nx, X = X, nf = [nf; "zero"], F = Fz))
            p0 = prior(pe, rd)
            @test pz.mu ≈ p0.mu && pz.sigma ≈ p0.sigma
        end
    end

    @testset "A constant factor gets a loading of zero" begin
        # It is a multiple of the column of ones, which the penalty leaves out.
        re = TargetRegression(; target = Lasso())
        r0 = regression(re, X, F)
        for c in (0.003, 0.1, 0.7)
            rc = @test_logs regression(re, X, [F fill(c, T)])
            @test all(iszero, rc.M[:, end]) && rc.M[:, 1:K] ≈ r0.M
            @test rc.b ≈ r0.b && rc.edof ≈ r0.edof
        end
    end

    @testset "The variance that a penalised fit misses" begin
        # var(y) - var(fit) - var(residual) = 2γ/T Σ(ϑ|z| + (1-ϑ)z²), and zero for a
        # projection. The error is a rounding error of var(y), here near 1e-4.
        Fv = F .* [1 2 0.5 1]
        for (th, ve, wt) in
            ((1, nothing, nothing), (0.6, SimpleVariance(), nothing), (0.6, nothing, w),
             (1, SimpleVariance(), w))
            gam = isnothing(ve) ? 2e-3 : 0.1
            tgt = ElasticNet(; theta = th, ve = ve, w = wt,
                             strength = FixedStrength(; gamma = gam))
            rr = regression(TargetRegression(; target = tgt), X, Fv)
            fw = if isnothing(wt)
                fweights(ones(Int, T))
            else
                fweights(PO.kish_frequency_weights(wt))
            end
            v(x) = var(x, fw; corrected = false)
            sd = isnothing(ve) ? ones(K) : vec(std(tgt.ve, Fv; dims = 1))
            for i in 1:N
                fit = rr.b[i] .+ Fv * rr.M[i, :]
                z = rr.M[i, :] .* sd
                miss = v(X[:, i]) - v(fit) - v(X[:, i] - fit)
                @test isapprox(miss,
                               2gam / sum(fw) * sum(th .* abs.(z) .+ (1 - th) .* z .^ 2);
                               atol = 1e-13)
                @test miss > 1e-7
            end
        end
        rl = regression(TargetRegression(), X, F)
        fit = rl.b[1] .+ F * rl.M[1, :]
        @test isapprox(var(X[:, 1]), var(fit) + var(X[:, 1] - fit); rtol = 1e-12)
    end

    @testset "Each asset fits on its own history" begin
        Xg = copy(X)
        Xg[1:70, 2] .= NaN
        keep = 71:T
        for (tgt, tgtk, st, stk) in
            ((LinearModel(), LinearModel(), all_factors(), nothing),
             (factory(LinearModel(), w), factory(LinearModel(), aweights(w[keep])),
              factory(all_factors(), w), nothing),
             (Lasso(; ve = SimpleVariance()), Lasso(; ve = SimpleVariance()), nothing,
              nothing),
             (factory(Lasso(; ve = SimpleVariance()), w),
              factory(Lasso(; ve = SimpleVariance()), aweights(w[keep])), nothing, nothing))
            re = TargetRegression(; target = tgt)
            rr = regression(re, Xg, F)
            rk = regression(TargetRegression(; target = tgtk), Xg[keep, 2:2], F[keep, :])
            rf = regression(re, X, F)
            @test rr.M[2, :] ≈ rk.M[1, :] && rr.b[2] ≈ rk.b[1] && rr.edof[2] ≈ rk.edof[1]
            others = [1, 3, 4, 5]
            @test rr.M[others, :] == rf.M[others, :] && rr.b[others] == rf.b[others]
            isnothing(st) || @test same(rr, regression(st, Xg, F))
            # The active mask states the same gap on finite returns.
            amsk = trues(T, N)
            amsk[1:70, 2] .= false
            ra = regression(re, X, F; amsk = amsk)
            @test ra.M == rr.M && ra.b == rr.b
        end
        @test_throws DimensionMismatch regression(TargetRegression(), X, F;
                                                  amsk = trues(T, 2))
        @test PO.reads_active_mask(TargetRegression())
        # A short asset saturates the least-squares fit, and gets the intercept alone with a
        # warning. A lasso states its own count, so the same asset keeps a factor.
        Xs = copy(X)
        Xs[1:(T - K), 3] .= NaN
        rr = @test_logs((:warn, r"Asset 3: "), match_mode = :any,
                        regression(TargetRegression(), Xs, F))
        @test iszero(rr.M[3, :]) && rr.b[3] ≈ mean(Xs[(T - K + 1):T, 3])
        @test rr.edof[3] == K - 1
        gmax = maximum(abs,
                       (F[(T - K + 1):T, :] .- mean(F[(T - K + 1):T, :]; dims = 1))' *
                       Xs[(T - K + 1):T, 3])
        sl = Lasso(; strength = FixedStrength(; gamma = 0.9 * gmax))
        rl = with_logger(NullLogger()) do
            return regression(TargetRegression(; target = sl), Xs, F)
        end
        @test count(!iszero, rl.M[3, :]) == 1 && rl.edof[3] ≈ K - 2
        # An asset with one return has no fit.
        Xs[(T - K):(T - 1), 3] .= NaN
        @test_throws IsNonFiniteError regression(TargetRegression(), Xs, F)
    end

    @testset "The readers of a regression" begin
        re = TargetRegression()
        rl = TargetRegression(; target = Lasso(; ve = SimpleVariance()))
        # A factor prior, a view of its result, and the view of the estimator.
        for (a, b) in ((re, all_factors()), (factory(re, w), factory(all_factors(), w)))
            pa, pb = prior(FactorPrior(; re = a), rd), prior(FactorPrior(; re = b), rd)
            @test pa.mu ≈ pb.mu && pa.sigma ≈ pb.sigma && pa.rr.M ≈ pb.rr.M
        end
        pl = prior(FactorPrior(; re = rl), rd)
        @test pl.rr.M == regression(rl, X, F).M
        @test PO.port_opt_view(pl, [2, 4]).rr.M == pl.rr.M[[2, 4], :]
        @test PO.port_opt_view(re, [2, 4]) === re
        # The online step folds, and answers as the batch fit over the same rows, under each
        # Choice Rule. No choice is pending, because the regression makes none.
        for tgt in (LinearModel(), Lasso(; ve = SimpleVariance())),
            choice in (BatchChoice(), PinnedChoice())

            pe = FactorPrior(; re = TargetRegression(; target = tgt, choice = choice))
            e = PO.update_online_estimator(Online(pe))
            for r in (1:60, 61:100, 101:T)
                e = partial_fit!(e, X[r, :], F[r, :])
                @test !PO.pending_choice(e)
                pb = prior(pe, X[1:last(r), :], F[1:last(r), :])
                pr = prior(e)
                @test isapprox(pr.mu, pb.mu; rtol = 1e-12) &&
                      isapprox(pr.sigma, pb.sigma; rtol = 1e-12)
            end
        end
        # A factor space of an exposure constraint, from the returns and from the prior.
        sets = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf))
        ece(r) = ExposureConstraintEstimator(;
                                             lce = LinearConstraintEstimator(;
                                                                             val = "f1 <= 0.3"),
                                             space = FactorSpace(; re = r))
        A = linear_constraints(ece(rl), sets; rd = rd).ineq.A
        @test vec(A) ≈ regression(rl, X, F).M[:, 1]
        @test linear_constraints(ece(re), sets; rd = rd).ineq.A ≈
              linear_constraints(ece(all_factors()), sets; rd = rd).ineq.A
        # A regression with no source reads the raw returns only when the prior holds no
        # loadings, and the walk of the frames names it then.
        @test PO.reader_frames(re, "re", true).raw == ["re"]
        @test isempty(PO.reader_frames(re, "re", false).raw)
        @test !PO.reader_frames(re, "re", true).excess
        @test isnothing(PO.returns_source(re))
        # The factor risk contribution and the factor risk budget on its loadings.
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false),
                     check_sol = (; allow_local = true))
        frc(r) = FactorRiskContribution(; re = r, opt = JuMPOptimiser(; slv = slv))
        ra, rb = optimise(frc(re), rd), optimise(frc(all_factors()), rd)
        @test isa(ra.retcode, OptimisationSuccess)
        @test isapprox(ra.w, rb.w; atol = 1e-6)
        @test PO.group_frames(frc(re)).raw == PO.group_frames(frc(all_factors())).raw
        opt = JuMPOptimiser(; slv = slv, sbgt = BudgetRange(; lb = 0, ub = nothing),
                            bgt = 1, wb = WeightBounds(; lb = nothing, ub = nothing))
        frb(r) = RiskBudgeting(; rba = FactorRiskBudgeting(; re = r), opt = opt)
        fa, fb = optimise(frb(re), rd), optimise(frb(all_factors()), rd)
        @test isa(fa.retcode, OptimisationSuccess)
        @test isapprox(fa.w, fb.w; rtol = 1e-6)
        wt = [0.3, 0.1, 0.2, 0.25, 0.15]
        rkc(r) = factor_risk_contribution(StandardDeviation(; sigma = cov(X)), wt, X;
                                          re = r, rd = rd)
        @test isapprox(rkc(re), rkc(all_factors()); rtol = 1e-10)
        @test !isapprox(rkc(rl), rkc(re); rtol = 1e-4)
    end
end
