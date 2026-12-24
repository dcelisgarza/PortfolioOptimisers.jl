#=
`GraphicalLassoCovariance` and its strength rules (#2770).

No answer here comes from another implementation. Each solution is held to the conditions of the
optimum of the problem, entry by entry, and to its duality gap. Two assets have a closed form, and
a conic solver solves a small case. The cross validation is held to a loop over the folds that fits
each fold from its own rows.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra, JuMP,
      Clarabel, Dates

const GLP = PortfolioOptimisers

function gl_sample(rng, T, N; f = 3)
    return (randn(rng, T, f) * randn(rng, f, N) .+ randn(rng, T, N)) ./ 100
end
# The largest violation of the conditions of the optimum, on the scale of the problem.
function gl_kkt(W, Th, S, g)
    v = zero(eltype(W))
    for j in axes(S, 2), i in axes(S, 1)
        d = W[i, j] - S[i, j]
        v = max(v, if i == j
                    abs(d)
                elseif iszero(Th[i, j])
                    abs(d) - g
                else
                    abs(d - g * sign(Th[i, j]))
                end)
    end
    return v
end
function gl_fit(X, g; kw...)
    return graphical_lasso(GraphicalLassoCovariance(; strength = FixedStrength(; gamma = g),
                                                    kw...), X)
end
gl_offmax(S) = maximum(abs, S - Diagonal(S))

@testset "Graphical lasso: construction" begin
    ce = GraphicalLassoCovariance()
    @test ce.ce isa Covariance && ce.pdm isa PositiveDefinite
    @test ce.strength isa MiddleOfPath && ce.scale isa CorrelationScale
    @test ce.alg isa CoordinateDescent && isnothing(ce.cache)
    @test ce.gap_tol == 1e-12 && ce.max_iters == 1000
    @test_throws DomainError GraphicalLassoCovariance(; gap_tol = -1.0)
    @test_throws DomainError GraphicalLassoCovariance(; max_iters = 0)
    @test_throws Exception GraphicalLassoCovariance(; ce = SimpleVariance())
    @test !occursin("cache", sprint(show, MIME"text/plain"(), ce))
    # The shared strength family.
    @test_throws DomainError StandardErrorRule(; n = 0)
    @test_throws DomainError StandardErrorRule(; n = Inf)
    @test_throws DomainError StrengthGrid(; n = 1)
    @test_throws DomainError StrengthGrid(; ratio = 1.0)
    @test_throws DomainError StrengthGrid(; ratio = 0.0)
    cvs = CrossValidatedStrength()
    @test cvs.cv isa KFold && cvs.sel isa LowestError && isnothing(cvs.grid)
    @test_throws ArgumentError CrossValidatedStrength(;
                                                      cv = DateWalkForward(10, 5;
                                                                           period = Day(1)))
    @test GLP.reads_observations(cvs) && !GLP.reads_observations(MiddleOfPath())
    @test_throws ArgumentError ElasticNet(; strength = cvs)
end

@testset "Graphical lasso: the conditions of the optimum" begin
    rng = StableRNG(2770)
    for (T, N) in ((200, 20), (60, 40), (25, 40)), r in (0.7, 0.3, 0.1, 0.02)
        X = gl_sample(rng, T, N)
        S = cor(X)
        g = r * gl_offmax(S)
        fit = gl_fit(X, g; pdm = nothing)
        d = sqrt.(diag(cov(X)))
        W = fit.sigma ./ (d .* d')
        Th = fit.theta .* (d .* d')
        @test gl_kkt(W, Th, S, g) < 1e-13
        @test issymmetric(fit.sigma) && issymmetric(fit.theta)
        @test isposdef(fit.sigma) && isposdef(fit.theta)
        @test isapprox(W * Th, I; atol = 1e-4)
        @test -1e-12 * N <= fit.gap <= 2e-12 * N
        @test diag(fit.sigma) == diag(cov(Covariance(), X))
        @test fit.gamma == g && isnothing(fit.curve)
        # An active entry of the precision matrix is on its bound, and the rest is sparse.
        @test r < 0.7 || any(iszero, fit.theta)
    end
    # Nothing in the matrix changes when the problem is not split into its components.
    X = gl_sample(rng, 100, 12)
    S = cor(X)
    st = GLP.graphical_lasso_start(S)
    g = 0.5 * st.gamma
    whole = GLP.graphical_lasso_block(CoordinateDescent(), copy(S), g, copy(st.W),
                                      copy(st.B), st.gamma, 1e-12, 1000)
    split = GLP.graphical_lasso_solve(CoordinateDescent(), S, g, st, 1e-12, 1000)
    @test length(GLP.correlation_components(abs.(S), nextfloat(g))) > 1
    @test isapprox(whole.W, split.W; atol = 1e-6)
    @test isapprox(whole.Th, split.Th; atol = 1e-5)
    # A path from strength to strength gives the answer of a solve from the start.
    path = foldl((sol, r) -> GLP.graphical_lasso_solve(CoordinateDescent(), S, r * st.gamma,
                                                       sol, 1e-12, 1000),
                 (0.8, 0.5, 0.2, 0.05); init = st)
    cold = GLP.graphical_lasso_solve(CoordinateDescent(), S, 0.05 * st.gamma, st, 1e-12,
                                     1000)
    @test path.gap <= path.lim && cold.gap <= cold.lim
    @test isapprox(path.W, cold.W; atol = 1e-6)
end

@testset "Graphical lasso: closed forms" begin
    # Two assets: the entry moves towards zero by the strength.
    X = gl_sample(StableRNG(11), 50, 2)
    S = cor(X)[1, 2]
    for g in (0.1 * abs(S), 0.9 * abs(S), abs(S), 1.5)
        fit = gl_fit(X, g)
        w = sign(S) * max(abs(S) - g, 0)
        @test isapprox(cor(GraphicalLassoCovariance(;
                                                    strength = FixedStrength(; gamma = g)),
                           X), [1 w; w 1]; atol = 1e-14)
        @test isapprox(fit.theta, inv(fit.sigma); rtol = 1e-12)
        @test (g >= abs(S)) == iszero(fit.theta[1, 2])
    end
    # On the covariances the entry moves by the strength itself.
    C = cov(X)
    fit = gl_fit(X, 0.3 * abs(C[1, 2]); scale = nothing)
    @test isapprox(fit.sigma[1, 2], 0.7 * C[1, 2]; rtol = 1e-12)
    # At and above the largest entry the estimate is diagonal.
    X = gl_sample(StableRNG(12), 80, 6)
    fit = gl_fit(X, gl_offmax(cor(X)) * (1 + 1e-12))
    @test isdiag(fit.sigma) && isdiag(fit.theta) && iszero(fit.gap)
    # A strength of zero gives the matrix and its inverse.
    S = cor(X)
    z = GLP.graphical_lasso_solve(CoordinateDescent(), S, 0.0, GLP.graphical_lasso_start(S),
                                  1e-12, 1000)
    @test z.W == S && isapprox(z.Th, inv(S); rtol = 1e-10)
    # The correlation scale makes the answer follow the units of the assets.
    d = [1.0, 10.0, 0.1, 3.0, 1.0, 100.0]
    ce = GraphicalLassoCovariance()
    @test isapprox(cov(ce, X .* d'), cov(ce, X) .* (d .* d'); rtol = 1e-8)
    @test !isapprox(cov(GraphicalLassoCovariance(; scale = nothing), X .* d'),
                    cov(GraphicalLassoCovariance(; scale = nothing), X) .* (d .* d');
                    rtol = 1e-3)
end

@testset "Graphical lasso: a conic solver" begin
    X = gl_sample(StableRNG(13), 40, 6)
    C = cov(X) .* 1e4
    for (S, g, kw) in ((cor(X), 0.1, (;)), (C, 0.1 * gl_offmax(C), (; scale = nothing)))
        N = size(S, 1)
        model = Model(Clarabel.Optimizer)
        set_silent(model)
        set_attribute(model, "tol_gap_abs", 1e-10)
        set_attribute(model, "tol_gap_rel", 1e-10)
        set_attribute(model, "tol_feas", 1e-10)
        @variable(model, Th[1:N, 1:N], Symmetric)
        @variable(model, A[1:N, 1:N])
        @variable(model, t)
        @constraint(model,
                    [t; 1; [Th[i, j] for j in 1:N for i in 1:j]] in
                    MOI.LogDetConeTriangle(N))
        @constraint(model, [i = 1:N, j = 1:N], A[i, j] >= Th[i, j])
        @constraint(model, [i = 1:N, j = 1:N], A[i, j] >= -Th[i, j])
        @objective(model, Min,
                   -t + dot(S, Th) + g * sum(A[i, j] for i in 1:N, j in 1:N if i != j))
        optimize!(model)
        @test is_solved_and_feasible(model)
        X1 = isempty(kw) ? X : X .* 100
        fit = gl_fit(X1, g; kw...)
        d = isempty(kw) ? sqrt.(diag(fit.sigma)) : ones(N)
        W, P = fit.sigma ./ (d .* d'), fit.theta .* (d .* d')
        obj = -logdet(P) + dot(S, P) + g * sum(abs, P - Diagonal(P))
        @test isapprox(obj, objective_value(model); rtol = 1e-7)
        @test isapprox(P, value.(Th); rtol = 1e-4)
        @test isapprox(W, inv(value.(Th)); rtol = 1e-4)
    end
end

@testset "Graphical lasso: starts, refusals and warnings" begin
    bad = [1.0 0.9 -0.9; 0.9 1.0 0.9; -0.9 0.9 1.0]
    ce0 = GraphicalLassoCovariance(; pdm = nothing,
                                   strength = FixedStrength(; gamma = 0.01))
    @test_throws DomainError GLP.graphical_lasso_fit!(ce0, copy(bad), nothing)
    # The default repair makes the start positive definite, and it keeps the variances.
    ce1 = GraphicalLassoCovariance(; strength = FixedStrength(; gamma = 0.01))
    V = bad .* ([1.0, 2.0, 3.0] .* [1.0 2.0 3.0])
    fit = GLP.graphical_lasso_fit!(ce1, copy(V), nothing)
    @test isposdef(fit.sigma) && diag(fit.sigma) == diag(V)
    @test_throws DomainError GLP.graphical_lasso_solve(CoordinateDescent(), bad, 0.0,
                                                       GLP.graphical_lasso_start(bad),
                                                       1e-12, 10)
    X = gl_sample(StableRNG(14), 60, 15)
    # One pass and a tight limit do not reach the optimum.
    @test_logs (:warn, r"did not reach the optimum") match_mode = :any gl_fit(X, 0.01;
                                                                              max_iters = 1,
                                                                              gap_tol = 0.0)
    # A cap of one sweep on each column still gives the optimum, with more passes.
    S = cor(X)
    fit = gl_fit(X, 0.05; alg = CoordinateDescent(; max_iters = 1))
    d = sqrt.(diag(fit.sigma))
    @test gl_kkt(fit.sigma ./ (d .* d'), fit.theta .* (d .* d'), S, 0.05) < 1e-13
    # A gap that is not finite: the matrices are not positive definite.
    @test GLP.graphical_lasso_gap(bad, bad, bad, 0.1) == Inf
    # A strength rule of the user can return any number.
    @eval struct GLNaNStrength <: GLP.AbstractPenaltyStrength end
    @eval GLP.penalty_strength(::GLNaNStrength, g::AbstractVector, ::Real) = NaN
    @test_throws DomainError Base.invokelatest(cov,
                                               GraphicalLassoCovariance(;
                                                                        strength = Base.invokelatest(GLNaNStrength)),
                                               X)
    # A scale of the user.
    @eval struct GLUnitScale <: GLP.AbstractPenaltyScale end
    @eval GLP.penalty_scale(::GLUnitScale, sigma::AbstractMatrix) = ones(size(sigma, 1))
    a = Base.invokelatest(cov,
                          GraphicalLassoCovariance(;
                                                   scale = Base.invokelatest(GLUnitScale)),
                          X)
    @test a == cov(GraphicalLassoCovariance(; scale = nothing), X)
end

@testset "Graphical lasso: number types, constant assets and gaps" begin
    rng = StableRNG(15)
    X = gl_sample(rng, 90, 8)
    ce = GraphicalLassoCovariance(; strength = FixedStrength(; gamma = 0.1f0))
    fit = graphical_lasso(ce, Float32.(X))
    @test eltype(fit.sigma) == eltype(fit.theta) == Float32
    @test isapprox(fit.sigma, cov(ce, X); rtol = 1e-4)
    @test eltype(cov(GraphicalLassoCovariance(), Float32.(X))) == Float32
    # A constant asset leaves the others as they are without it.
    Xc = hcat(X[:, 1:3], fill(0.25, 90), X[:, 4:8])
    k = [1:3; 5:9]
    ce = GraphicalLassoCovariance()
    fit, ref = graphical_lasso(ce, Xc), graphical_lasso(ce, X)
    @test fit.sigma[k, k] == ref.sigma && fit.theta[k, k] == ref.theta
    @test iszero(fit.sigma[4, :]) && iszero(fit.sigma[:, 4])
    @test fit.theta[4, 4] == Inf && iszero(fit.theta[4, k]) && iszero(fit.theta[k, 4])
    @test isnan(cor(ce, Xc)[4, 4])
    # With constant assets alone there is no problem to solve.
    fit = graphical_lasso(ce, fill(0.25, 10, 2))
    @test iszero(fit.sigma) && fit.theta == [Inf 0; 0 Inf] && iszero(fit.gamma)
    @test isdiag(cov(ce, X[:, 1:1])) && cov(ce, X[:, 1:1]) ≈ cov(X[:, 1:1])
    # An asset with no observation keeps its `NaN` row and column.
    Xn = hcat(X[:, 1:2], fill(NaN, 90), X[:, 3:8])
    Xn[1:20, 5] .= NaN
    cvg = GraphicalLassoCovariance(; ce = Covariance(; cvg = CoveragePolicy()))
    k = [1:2; 4:9]
    fit = graphical_lasso(cvg, Xn)
    @test all(isnan, fit.sigma[3, :]) && all(isnan, fit.theta[:, 3])
    @test isposdef(fit.sigma[k, k]) && isposdef(fit.theta[k, k])
    pr = prior(EmpiricalPrior(; ce = cvg), Xn)
    @test isnan.(diag(pr.sigma)) == [i == 3 for i in 1:9]
    # The panel reaches the inner estimator, in the verbs and in the answers about the sample.
    pnl = AssetPanel(; amsk = isfinite.(Xn), emsk = isfinite.(Xn))
    @test GLP.reads_active_mask(cvg) && !GLP.reads_active_mask(ce)
    @test GLP.reduces_each_window(ce) && !GLP.reduces_each_window(cvg)
    @test GLP.covers_an_asset(ce, X, nothing) &&
          !GLP.covers_an_asset(ce, fill(NaN, 9, 2), nothing)
    @test isequal(GLP.gap_fill_value(cvg), GLP.gap_fill_value(cvg.ce))
    @test GLP.fold_mask_keywords(cvg, pnl.amsk, pnl.emsk) ==
          GLP.fold_mask_keywords(cvg.ce, pnl.amsk, pnl.emsk)
    @test GLP.variance_count(ce, X) == GLP.variance_count(ce.ce, X)
    for c in (ce, cvg)
        S = cov(c, Xn, pnl)
        @test isequal(S, graphical_lasso(c, Xn, pnl).sigma)
        @test isequal(S, cov(c, permutedims(Xn), pnl; dims = 2))
        @test isnan(S[3, 3])
        @test isequal(isnan.(cor(c, Xn, pnl)), isnan.(S))
        @test isequal(var(c, Xn, pnl), var(c.ce, Xn, pnl))
        @test isapprox(vec(var(c, Xn, pnl))[isfinite.(diag(S))], filter(isfinite, diag(S));
                       rtol = 1e-12)
        @test isequal(std(c, Xn, pnl), std(c.ce, Xn, pnl))
        @test isequal(GLP.variance_series(c, Xn, pnl), GLP.variance_series(c.ce, Xn, pnl))
    end
    @test var(ce, X) == var(Covariance(), X) && std(ce, X) == std(Covariance(), X)
    @test GLP.variance_series(ce, X) == GLP.variance_series(Covariance(), X)
    @test cov(ce, permutedims(X); dims = 2) == cov(ce, X)
    @test all(isone, diag(cor(ce, X)))
end

@testset "Graphical lasso: views, weights and inner estimators" begin
    X = gl_sample(StableRNG(16), 80, 6)
    ce = GraphicalLassoCovariance()
    w = eweights(1:80, 0.03; scale = true)
    cw = GLP.factory(ce, w)
    @test cw.ce.w === w
    # Any covariance estimator supplies the start.
    for inner in (Covariance(; w = w), StatsBase.SimpleCovariance(), GerberCovariance(),
                  ExpWeightedCovariance(), PortfolioOptimisersCovariance())
        c = GraphicalLassoCovariance(; ce = inner, strength = FixedStrength(; gamma = 0.1))
        S = cor(GLP.library_covariance_estimator(inner), X)
        R = cor(c, X)
        @test maximum(abs, R - S) <= 0.1 + 1e-10
        @test isposdef(R)
    end
    @test cov(cw, X) ≈ cov(GraphicalLassoCovariance(; ce = Covariance(; w = w)), X)
    fixed = GraphicalLassoCovariance(;
                                     ce = Covariance(;
                                                     me = CustomValueExpectedReturns(;
                                                                                     val = zeros(6))))
    fv = GLP.port_opt_view(fixed, [1, 3])
    @test fv isa GraphicalLassoCovariance && size(cov(fv, X[:, [1, 3]])) == (2, 2)
    # A given mean reaches the inner estimator.
    @test diag(cov(ce, X; mean = zeros(1, 6))) ≈
          diag(cov(Covariance(), X; mean = zeros(1, 6)))
end

@testset "Graphical lasso: partial fits" begin
    X = gl_sample(StableRNG(17), 60, 5)
    ce = GraphicalLassoCovariance()
    @test GLP.supports_partial_fit(ce)
    @test !GLP.supports_partial_fit(GraphicalLassoCovariance(; ce = GerberCovariance()))
    whole = partial_fit!(ce, X)
    @test isapprox(cov(whole), cov(ce, X); rtol = 1e-10)
    @test isapprox(cor(whole), cor(ce, X); rtol = 1e-10)
    @test isapprox(var(whole), vec(var(ce, X)); rtol = 1e-12)
    @test GLP.observation_count(whole) == 60
    @test GLP.effective_observation_count(whole) == GLP.effective_observation_count(ce, X)
    folded = foldl(partial_fit!, eachrow(X); init = ce)
    @test isapprox(graphical_lasso(folded).theta, graphical_lasso(ce, X).theta; rtol = 1e-7)
    # A cross-validated strength needs the rows, which `Online` keeps.
    cvs = GraphicalLassoCovariance(; strength = CrossValidatedStrength())
    @test !GLP.supports_partial_fit(cvs)
    @test_throws ArgumentError partial_fit!(cvs, X)
    @test_throws ArgumentError partial_fit!(cvs, X[1, :])
    @test_throws ArgumentError cov(GraphicalLassoCovariance(;
                                                            ce = partial_fit!(Covariance(),
                                                                              X),
                                                            strength = CrossValidatedStrength()))
    o = partial_fit!(GLP.update_online_estimator(Online(cvs)), X)
    @test GLP.supports_partial_fit(o)
    @test cov(o) == cov(cvs, X) && graphical_lasso(o).gamma == graphical_lasso(cvs, X).gamma
end

@testset "Strength selection" begin
    loss = [3.0, 2.0, 1.5, 1.0, 1.0, 4.0]
    se = [0.1, 0.1, 0.1, 0.6, 0.2, 0.1]
    @test GLP.select_strength(LowestError(), loss, se) == 4
    @test GLP.select_strength(StandardErrorRule(), loss, se) == 3
    @test GLP.select_strength(StandardErrorRule(; n = 2), loss, se) == 2
    @test GLP.select_strength(StandardErrorRule(), loss, fill(NaN, 6)) == 4
    g = GLP.strength_grid(StrengthGrid(; n = 5, ratio = 1e-2), 0.5)
    @test first(g) == 0.5 && last(g) ≈ 0.005 && issorted(g; rev = true)
    @test all(≈(g[2] / g[1]), g[2:end] ./ g[1:(end - 1)])
    # Equal weights give the standard error of a mean.
    E = randn(StableRNG(18), 5, 3)
    c = GLP.strength_curve(LowestError(), [3.0, 2.0, 1.0], E, fill(7, 5))
    @test c.loss ≈ vec(mean(E; dims = 1)) && c.se ≈ vec(std(E; dims = 1)) ./ sqrt(5)
    @test c.i == argmin(c.loss)
    # A fold with twice the weight counts as the weighted mean, and one fold has no error.
    c = GLP.strength_curve(LowestError(), [3.0, 2.0, 1.0], E, [2, 1, 1, 1, 1])
    @test c.loss ≈ vec([2 1 1 1 1] * E) ./ 6
    c = GLP.strength_curve(StandardErrorRule(), [3.0, 2.0, 1.0], E[1:1, :], [4.0])
    @test iszero(c.se) && c.i == argmin(E[1, :])
end

# The reference of the cross validation: each fold is fitted from its own rows.
function gl_reference_curve(X, gamma, folds; inner = Covariance(), w = nothing)
    E = zeros(length(folds), length(gamma))
    p = zeros(length(folds))
    for (k, (tr, te)) in enumerate(folds)
        ctr = isnothing(w) ? inner : Covariance(; w = fweights(w[tr]))
        cte = isnothing(w) ? inner : Covariance(; w = fweights(w[te]))
        St = cor(cte, X[te, :])
        for (m, g) in enumerate(gamma)
            fit = graphical_lasso(GraphicalLassoCovariance(; ce = ctr,
                                                           strength = FixedStrength(;
                                                                                    gamma = g)),
                                  X[tr, :])
            d = sqrt.(diag(fit.sigma))
            Th = Symmetric(fit.theta .* (d .* d'))
            E[k, m] = (dot(St, Th) - logdet(Th)) / size(X, 2)
        end
        p[k] = isnothing(w) ? length(te) : sum(w[te])
    end
    return vec(p' * E) ./ sum(p)
end

@testset "Graphical lasso: cross validation" begin
    T, N = 101, 6
    X = gl_sample(StableRNG(19), T, N)
    grid = StrengthGrid(; n = 6, ratio = 0.05)
    cv = KFold(; n = 5)
    strength = CrossValidatedStrength(; cv = cv, grid = grid)
    ce = GraphicalLassoCovariance(; strength = strength)
    fit = graphical_lasso(ce, X)
    sp = split(cv, ReturnsResult(; nx = string.(1:N), X = X))
    folds = collect(zip(sp.train_idx, sp.test_idx))
    gamma = GLP.strength_grid(grid, gl_offmax(cor(X)))
    @test fit.curve.gamma ≈ gamma
    @test isapprox(fit.curve.loss, gl_reference_curve(X, gamma, folds); rtol = 1e-8)
    @test fit.gamma == fit.curve.gamma[argmin(fit.curve.loss)]
    # The whole sample is fitted again at the picked strength.
    @test fit.sigma ==
          cov(GraphicalLassoCovariance(; strength = FixedStrength(; gamma = fit.gamma)), X)
    @test cov(ce, X) == fit.sigma
    # The standard error rule picks no weaker penalty.
    se = CrossValidatedStrength(; cv = cv, grid = grid, sel = StandardErrorRule())
    fs = graphical_lasso(GraphicalLassoCovariance(; strength = se), X)
    @test fs.gamma >= fit.gamma && fs.curve.loss == fit.curve.loss
    # The default grid.
    fd = graphical_lasso(GraphicalLassoCovariance(; strength = CrossValidatedStrength()), X)
    @test length(fd.curve.gamma) == 20
    @test last(fd.curve.gamma) ≈ 1e-2 * first(fd.curve.gamma)
    # The weights of the observations follow the rows, and they weigh the folds.
    w = rand(StableRNG(20), 1:4, T)
    cw = GraphicalLassoCovariance(; ce = Covariance(; w = fweights(w)), strength = strength)
    fw = graphical_lasso(cw, X)
    @test isapprox(fw.curve.loss, gl_reference_curve(X, fw.curve.gamma, folds; w = w);
                   rtol = 1e-8)
    # A walk-forward and a combinatorial scheme, whose test rows come in blocks.
    for s in (IndexWalkForward(40, 20),
              CombinatorialCrossValidation(; n_folds = 5, n_test_folds = 2))
        f = graphical_lasso(GraphicalLassoCovariance(;
                                                     strength = CrossValidatedStrength(;
                                                                                       cv = s,
                                                                                       grid = grid)),
                            X)
        sp = split(s, ReturnsResult(; nx = string.(1:N), X = X))
        fo = [(tr, GLP.fold_rows(te)) for (tr, te) in zip(sp.train_idx, sp.test_idx)]
        @test isapprox(f.curve.loss, gl_reference_curve(X, gamma, fo); rtol = 1e-8)
    end
    # A sample with no fold gives the largest strength, and a warning.
    short = X[1:6, :]
    fs = @test_logs (:warn, r"no fold to score") match_mode = :any graphical_lasso(ce,
                                                                                   short)
    @test isdiag(fs.sigma) && isnothing(fs.curve)
    # A sample with no correlation needs no fold.
    f1 = graphical_lasso(ce, X[:, 1:1])
    @test isnothing(f1.curve) && iszero(f1.gamma)
    # The fits of the folds warn once when they miss their gap.
    @test_logs (:warn, r"in the cross validation") match_mode = :any cov(GraphicalLassoCovariance(;
                                                                                                  strength = strength,
                                                                                                  gap_tol = 0.0,
                                                                                                  max_iters = 1),
                                                                         X)
end

@testset "Graphical lasso: cross validation on a sample with gaps" begin
    T, N = 100, 6
    X = gl_sample(StableRNG(21), T, N)
    X[:, 3] .= NaN
    X[1:45, 5] .= NaN
    pnl = AssetPanel(; amsk = isfinite.(X), emsk = isfinite.(X))
    grid = StrengthGrid(; n = 4, ratio = 0.1)
    st = CrossValidatedStrength(; cv = KFold(; n = 4), grid = grid)
    cvg = GraphicalLassoCovariance(; ce = Covariance(; cvg = CoveragePolicy()),
                                   strength = st)
    for args in ((X,), (X, pnl))
        fit = graphical_lasso(cvg, args...)
        @test all(isfinite, fit.curve.loss) && fit.curve.gamma[fit.curve.i] == fit.gamma
        @test isnan(fit.sigma[3, 3]) && isfinite(fit.sigma[5, 5])
    end
    # A plain estimator reduces each part of a fold to the assets that it covers.
    fit = graphical_lasso(GraphicalLassoCovariance(; strength = st), X, pnl)
    @test all(isfinite, fit.curve.loss) && all(isnan, fit.sigma[:, 3])
    # A part of a fold that covers no asset is left out.
    A = trues(T, N)
    Y = gl_sample(StableRNG(22), T, N)
    ce = Covariance()
    smp = GLP.GraphicalLassoSample(X[:, [3, 3]], (nothing,), (;))
    @test isnothing(GLP.graphical_lasso_fold_matrix(ce, smp, 1:10))
    @test isnothing(GLP.graphical_lasso_fold_matrix(ce,
                                                    GLP.GraphicalLassoSample(Y, (), (;)),
                                                    Int[]))
    amsk = copy(A)
    amsk[1:25, 1:5] .= false
    amsk[20:25, 6] .= false
    Z = ifelse.(amsk, Y, NaN)
    fit = graphical_lasso(GraphicalLassoCovariance(;
                                                   ce = Covariance(;
                                                                   cvg = CoveragePolicy()),
                                                   strength = st), Z,
                          AssetPanel(; amsk = amsk, emsk = amsk))
    @test all(isfinite, fit.curve.loss)
    # The pair with no shared rows takes the asset with the most such pairs out of the fold.
    S = Matrix{Float64}(I, 4, 4)
    G = copy(S)
    G[1, 2] = G[2, 1] = G[1, 3] = G[3, 1] = NaN
    @test GLP.graphical_lasso_fold_assets(S, G) == [2, 3, 4]
    @test GLP.graphical_lasso_fold_assets(G, S) == [2, 3, 4]
    G[4, 4] = 0
    @test GLP.graphical_lasso_fold_assets(S, G) == [2, 3]
    @test GLP.graphical_lasso_fold_assets(S, fill(NaN, 4, 4)) == Int[]
    # The weight of a fold.
    @test GLP.graphical_lasso_fold_weight([1.0, 2.0, 3.0], 3, 2:3) == 5
    @test GLP.graphical_lasso_fold_weight([1.0, 2.0], 3, 2:3) == 2
    @test GLP.graphical_lasso_fold_weight(3, 3, 2:3) == 2
end
