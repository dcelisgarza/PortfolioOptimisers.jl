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

# The reference of the cross validation: each fold is fitted from its own rows, with no warm start.
# The loss follows the first order of the error of the precision matrix, which is the square root of
# the gap, so the two agree to about 1e-7.
function gl_reference_curve(X, gamma, folds; inner = Covariance(), w = nothing,
                            penalty = OffDiagonalPenalty())
    E = zeros(length(folds), length(gamma))
    p = zeros(length(folds))
    for (k, (tr, te)) in enumerate(folds)
        ctr = isnothing(w) ? inner : Covariance(; w = fweights(w[tr]))
        cte = isnothing(w) ? inner : Covariance(; w = fweights(w[te]))
        St = cor(cte, X[te, :])
        for (m, g) in enumerate(gamma)
            fit = graphical_lasso(GraphicalLassoCovariance(; ce = ctr, penalty = penalty,
                                                           strength = FixedStrength(;
                                                                                    gamma = g)),
                                  X[tr, :])
            d = sqrt.(diag(cov(ctr, X[tr, :])))
            Th = Symmetric(fit.theta .* (d .* d'))
            E[k, m] = (dot(St, Th) - logdet(Th)) / size(X, 2)
        end
        p[k] = isnothing(w) ? length(te) : sum(w[te])
    end
    return vec(p' * E) ./ sum(p)
end

@testset "Graphical lasso: construction" begin
    ce = GraphicalLassoCovariance()
    @test ce.ce isa Covariance && ce.pdm isa PositiveDefinite
    @test ce.strength isa MiddleOfPath && ce.strength.ratio == 1e-2
    @test ce.scaler isa CorrelationScaler && ce.penalty isa OffDiagonalPenalty
    @test GLP.diagonal_penalty(OffDiagonalPenalty(), 0.3) == 0.0
    @test GLP.diagonal_penalty(FullMatrixPenalty(), 0.3) == 0.3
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
    @test cvs.cv isa KFold && cvs.sel isa LowestError
    # The default grid is the one of the estimator that holds the rule.
    @test cvs.grid === EstimatorStrengthGrid()
    @test GLP.resolve_strength_grid(cvs.grid, GraphicalLassoCovariance()) ==
          StrengthGrid(; n = 20, ratio = 1e-2)
    @test GLP.resolve_strength_grid(StrengthGrid(), GraphicalLassoCovariance()) ==
          StrengthGrid()
    # An estimator that states no default grid refuses the default.
    @test_throws ArgumentError GLP.resolve_strength_grid(cvs.grid, Covariance())
    @test_throws TypeError CrossValidatedStrength(; grid = nothing)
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
    for g in (0.1 * abs(S), 0.9 * abs(S), abs(S), abs(S) * (1 + 1e-12), 1.5)
        fit = gl_fit(X, g)
        w = sign(S) * max(abs(S) - g, 0)
        @test isapprox(cor(GraphicalLassoCovariance(;
                                                    strength = FixedStrength(; gamma = g)),
                           X), [1 w; w 1]; atol = 1e-14)
        @test isapprox(fit.theta, inv(fit.sigma); rtol = 1e-12)
        # At the entry itself the rounding of the BLAS kernel decides whether it is zero.
        g == abs(S) || @test (g > abs(S)) == iszero(fit.theta[1, 2])
    end
    # On the covariances the entry moves by the strength itself.
    C = cov(X)
    fit = gl_fit(X, 0.3 * abs(C[1, 2]); scaler = nothing)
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
    @test !isapprox(cov(GraphicalLassoCovariance(; scaler = nothing), X .* d'),
                    cov(GraphicalLassoCovariance(; scaler = nothing), X) .* (d .* d');
                    rtol = 1e-3)
end

@testset "Graphical lasso: a conic solver" begin
    X = gl_sample(StableRNG(13), 40, 6)
    C = cov(X) .* 1e4
    for (S, g, kw) in ((cor(X), 0.1, (;)), (C, 0.1 * gl_offmax(C), (; scaler = nothing)))
        N = size(S, 1)
        model = Model(Clarabel.Optimizer)
        set_silent(model)
        set_attribute(model, "tol_gap_abs", 1e-10)
        set_attribute(model, "tol_gap_rel", 1e-10)
        set_attribute(model, "tol_feas", 1e-10)
        # The completion step of the chordal decomposition of Clarabel 0.11 raises on this model.
        set_attribute(model, "chordal_decomposition_enable", false)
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
    @test isapprox(fit.sigma * fit.theta, I; atol = 1e-4)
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
    @eval struct GLUnitScale <: GLP.AbstractPenaltyScaler end
    @eval GLP.penalty_scale(::GLUnitScale, sigma::AbstractMatrix) = ones(size(sigma, 1))
    a = Base.invokelatest(cov,
                          GraphicalLassoCovariance(;
                                                   scaler = Base.invokelatest(GLUnitScale)),
                          X)
    @test a == cov(GraphicalLassoCovariance(; scaler = nothing), X)
end

@testset "Graphical lasso: number types, constant assets and gaps" begin
    rng = StableRNG(15)
    X = gl_sample(rng, 90, 8)
    ce = GraphicalLassoCovariance(; strength = FixedStrength(; gamma = 0.1f0))
    fit = graphical_lasso(ce, Float32.(X))
    @test eltype(fit.sigma) == eltype(fit.theta) == Float32
    @test isapprox(fit.sigma, cov(ce, X); rtol = 1e-3)
    @test eltype(cov(GraphicalLassoCovariance(), Float32.(X))) == Float32
    # A constant asset leaves the others as they are without it.
    Xc = hcat(X[:, 1:3], fill(0.25, 90), X[:, 4:8])
    k = [1:3; 5:9]
    ce = GraphicalLassoCovariance()
    fit, ref = graphical_lasso(ce, Xc), graphical_lasso(ce, X)
    # A BLAS kernel can round an entry of the sample covariance in another way when its column has
    # another position. The error of a fit is of the size of the square root of its gap.
    tol = sqrt(ce.gap_tol)
    @test isapprox(fit.sigma[k, k], ref.sigma; rtol = tol)
    @test isapprox(fit.theta[k, k], ref.theta; rtol = tol)
    # From one covariance matrix the two fits have equal bits.
    S = cov(ce.ce, X)
    Sc = zeros(9, 9)
    Sc[k, k] = S
    fc, fr = (GLP.graphical_lasso_fit!(ce, s, nothing) for s in (Sc, S))
    @test fc.sigma[k, k] == fr.sigma && fc.theta[k, k] == fr.theta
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
    vc, vr = GLP.variance_count(ce, X), GLP.variance_count(ce.ce, X)
    @test all(getfield(vc, f) == getfield(vr, f) for f in fieldnames(typeof(vc)))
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
    @test isequal(GLP.variance_series(ce, X), GLP.variance_series(Covariance(), X))
    @test cov(ce, permutedims(X); dims = 2) ≈ cov(ce, X)
    @test all(isone, diag(cor(ce, X)))
end

@testset "Graphical lasso: views, weights and inner estimators" begin
    X = gl_sample(StableRNG(16), 80, 6)
    ce = GraphicalLassoCovariance()
    w = pweights(0.97 .^ (79:-1:0))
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
    @test isapprox(var(whole), var(ce, X); rtol = 1e-12)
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
    @test isapprox(cov(o), cov(cvs, X); rtol = 1e-8)
    @test isapprox(graphical_lasso(o).gamma, graphical_lasso(cvs, X).gamma; rtol = 1e-12)
end

@testset "Graphical lasso: a penalty on the full matrix" begin
    full(; kw...) = GraphicalLassoCovariance(; penalty = FullMatrixPenalty(), kw...)
    X = gl_sample(StableRNG(23), 30, 12)
    C, S = cov(X), cor(X)
    # The problem is that of the default penalty on `S + gamma I`, and `W` keeps its bounds.
    for (scale, S0) in ((CorrelationScaler(), S), (nothing, C)), r in (0.5, 0.1)
        g = r * gl_offmax(S0)
        fit = graphical_lasso(full(; scaler = scale, strength = FixedStrength(; gamma = g)),
                              X)
        d = isnothing(scale) ? ones(12) : sqrt.(diag(C))
        W, Th = fit.sigma ./ (d .* d'), fit.theta .* (d .* d')
        @test gl_kkt(W, Th, S0 + g * I, g) < 1e-13
        @test isapprox(W * Th, I; atol = 1e-4)
        ref = GLP.graphical_lasso_solve(CoordinateDescent(), S0 + g * I, g,
                                        GLP.graphical_lasso_start(S0), 1e-12, 1000)
        @test isapprox(W, ref.W; rtol = 1e-10) && isapprox(Th, ref.Th; rtol = 1e-10)
        @test isapprox(diag(fit.sigma), diag(C) .+ g .* abs2.(d); rtol = 1e-12)
        @test issymmetric(fit.sigma) && isposdef(fit.sigma)
    end
    # The strength reads the entries off the diagonal, so it is that of the default penalty.
    ce, off = full(), GraphicalLassoCovariance()
    fit, fo = graphical_lasso(ce, X), graphical_lasso(off, X)
    @test fit.gamma == fo.gamma && fit.gamma ≈ 0.1 * gl_offmax(S)
    top = graphical_lasso(full(; strength = FixedStrength(; gamma = 1.01 * gl_offmax(S))),
                          X)
    @test isdiag(top.sigma) && isdiag(top.theta)
    # A constant asset: under the correlation scale each rule keeps the variance of zero.
    Xc = hcat(X[:, 1:4], fill(0.25, 30), X[:, 5:12])
    k = [1:4; 6:13]
    keep = FullMatrixPenalty(; constant = UnpenalisedConstantAsset())
    @test FullMatrixPenalty().constant isa PenalisedConstantAsset
    for pen in (FullMatrixPenalty(), keep)
        fz = graphical_lasso(GraphicalLassoCovariance(; penalty = pen), Xc)
        @test iszero(fz.sigma[5, :]) && fz.theta[5, 5] == Inf
        @test isapprox(fz.sigma[k, k], fit.sigma; rtol = 1e-10)
    end
    # On the covariances the problem gives it the variance `gamma` and the precision `1 / gamma`.
    raw(pen, c = Covariance(); kw...) = GraphicalLassoCovariance(; ce = c, penalty = pen,
                                                                 scaler = nothing, kw...)
    fz, f0 = graphical_lasso(raw(FullMatrixPenalty()), Xc), graphical_lasso(raw(keep), Xc)
    @test fz.sigma[5, 5] == fz.gamma && fz.theta[5, 5] == inv(fz.gamma)
    @test iszero(fz.sigma[5, k]) && iszero(fz.sigma[k, 5]) && iszero(fz.theta[5, k])
    @test isposdef(fz.sigma) && isapprox(fz.sigma * fz.theta, I; atol = 1e-4)
    @test gl_kkt(fz.sigma, fz.theta, cov(Xc) + fz.gamma * I, fz.gamma) < 1e-13
    @test isone(cor(raw(FullMatrixPenalty()), Xc)[5, 5])
    @test iszero(f0.sigma[5, :]) && f0.theta[5, 5] == Inf
    @test f0.sigma[k, k] == fz.sigma[k, k] && f0.theta[k, k] == fz.theta[k, k]
    @test iszero(cov(raw(OffDiagonalPenalty()), Xc)[5, :])
    @test vec(var(raw(FullMatrixPenalty()), Xc)) == diag(fz.sigma)
    # The returns of a cash account differ by round-off, so its variance is not zero, and the rule
    # still finds the asset.
    p = 100 .* cumprod(fill(1.0001, 31))
    Xr = hcat(X[:, 1:4], p[2:end] ./ p[1:30] .- 1, X[:, 5:12])
    for inner in
        (Covariance(), GerberCovariance(), GerberIQCovariance(), SmythBrobyCovariance())
        @test 0 < cov(inner, Xr)[5, 5] <= abs2(2 * eps())
        g0 = graphical_lasso(raw(keep, inner), Xr)
        @test iszero(g0.sigma[5, :]) && iszero(g0.sigma[:, 5]) && g0.theta[5, 5] == Inf
    end
    # A Gerber estimator gives a constant asset a variance of zero, as `Covariance` does.
    for inner in (GerberCovariance(), GerberIQCovariance(), SmythBrobyCovariance())
        fg, g0 = graphical_lasso(raw(FullMatrixPenalty(), inner), Xc),
                 graphical_lasso(raw(keep, inner), Xc)
        @test fg.sigma[5, 5] == fg.gamma && fg.theta[5, 5] == inv(fg.gamma)
        @test iszero(fg.sigma[5, k]) && iszero(fg.theta[k, 5])
        @test iszero(g0.sigma[5, :]) && iszero(g0.sigma[:, 5]) && g0.theta[5, 5] == Inf
        @test g0.sigma[k, k] == fg.sigma[k, k]
        @test iszero(cov(GraphicalLassoCovariance(; ce = inner), Xc)[5, :])
    end
    @test all(GLP.is_zero_variance, (0.0, abs2(eps()), abs2(2 * eps()), abs2(eps(Float32))))
    @test !any(GLP.is_zero_variance, (abs2(3 * eps()), 1e-20, -1e-40, NaN, Inf))
    fp = partial_fit!(raw(FullMatrixPenalty()), Xc)
    @test isapprox(cov(fp), fz.sigma; rtol = 1e-8)
    # An asset with no variance keeps its `NaN` beside a constant one.
    fn = graphical_lasso(raw(FullMatrixPenalty(), Covariance(; cvg = CoveragePolicy())),
                         hcat(Xc, fill(NaN, 30)))
    @test isapprox(fn.sigma[1:13, 1:13], fz.sigma; rtol = 1e-10)
    @test all(isnan, fn.sigma[14, :]) && all(isnan, fn.theta[:, 14])
    # With constant assets alone the strength of the caller still gives each one its variance.
    fa = graphical_lasso(raw(FullMatrixPenalty(); strength = FixedStrength(; gamma = 0.5)),
                         fill(0.25, 10, 2))
    @test fa.sigma == [0.5 0; 0 0.5] && fa.theta == [2.0 0; 0 2.0] && fa.gamma == 0.5
    # The variance is no longer the sum of squares that the count of `ce.ce` divides.
    @test isnothing(GLP.variance_count(ce, X))
    @test !isnothing(GLP.variance_count(off, X))
    # A rule of the user, for the diagonal and for a constant asset.
    @eval struct GLShift{T} <: GLP.AbstractMatrixPenalty
        x::T
    end
    @eval GLP.diagonal_penalty(p::GLShift, ::Number) = p.x
    @eval struct GLHalf <: GLP.AbstractConstantAssetRule end
    @eval GLP.constant_asset_variance(::GLHalf, delta::Number) = delta / 2
    shift(x; kw...) = GraphicalLassoCovariance(; penalty = Base.invokelatest(GLShift, x),
                                               kw...)
    @test Base.invokelatest(var, shift(0.2), X) ≈ 1.2 .* var(X; dims = 1)
    cvs = CrossValidatedStrength(; cv = KFold(; n_folds = 3))
    for x in (-0.1, NaN, Inf), kw in ((;), (; strength = cvs))
        @test_throws Exception Base.invokelatest(cov, shift(x; kw...), X)
    end
    # A penalty of the user on the diagonal gives a constant asset the exact answer, and a method
    # of its own replaces it.
    fs = Base.invokelatest(graphical_lasso, shift(0.2; scaler = nothing), Xc)
    @test fs.sigma[5, 5] == 0.2 && fs.theta[5, 5] == inv(0.2)
    @test iszero(fs.sigma[5, k]) &&
          isapprox(diag(fs.sigma)[k], diag(C) .+ 0.2; rtol = 1e-12)
    @eval struct GLCash <: GLP.AbstractMatrixPenalty end
    @eval GLP.diagonal_penalty(::GLCash, ::Number) = 0.2
    @eval GLP.constant_asset_variance(::GLCash, delta::Number) = zero(delta)
    fs = Base.invokelatest(graphical_lasso, raw(Base.invokelatest(GLCash)), Xc)
    @test iszero(fs.sigma[5, :]) && fs.theta[5, 5] == Inf
    half = FullMatrixPenalty(; constant = Base.invokelatest(GLHalf))
    @test Base.invokelatest(cov, raw(half), Xc)[5, 5] == fz.gamma / 2
    # The variances are those of the fit, in each verb and each orientation.
    v = diag(fit.sigma)
    @test vec(var(ce, X)) == v && vec(std(ce, X)) == sqrt.(v)
    @test v ≈ (1 + fit.gamma) .* diag(C)
    @test size(var(ce, X)) == (1, 12) && size(var(ce, X'; dims = 2)) == (12, 1)
    # An online fold gives the batch fit, for the variances too.
    folded = partial_fit!(partial_fit!(ce, X[1:20, :]), X[21:30, :])
    @test isapprox(cov(folded), fit.sigma; rtol = 1e-8)
    @test isapprox(var(folded), v'; rtol = 1e-10) &&
          isapprox(std(folded), sqrt.(v'); rtol = 1e-10)
    onl = partial_fit!(GLP.update_online_estimator(Online(ce)), X)
    @test isapprox(var(onl), v'; rtol = 1e-10)
    # Each row of a series fits its own strength.
    function refit(c, X, p...)
        return stack(vec(var(c, X[1:t, :], map(a -> GLP.windowed_mask_panel(a, 1:t), p)...))
                     for t in axes(X, 1); dims = 1)
    end
    ser = GLP.variance_series(ce, X)
    @test isapprox(ser[2:end, :], refit(ce, X)[2:end, :]; rtol = 1e-10)
    @test isapprox(GLP.variance_series(ce, X'; dims = 2)[:, 3:end], ser[3:end, :]';
                   rtol = 1e-8)
    # The series gives a constant asset the strength of each row, or zero under the other rule.
    ser = GLP.variance_series(raw(FullMatrixPenalty()), Xc)
    @test isapprox(ser[3:end, :], refit(raw(FullMatrixPenalty()), Xc)[3:end, :];
                   rtol = 1e-8)
    @test all(>(0), ser[3:end, 5]) && isapprox(ser[end, 5], fz.gamma; rtol = 1e-8)
    @test iszero(GLP.variance_series(raw(keep), Xc)[3:end, 5])
    # A view solves the problem of its assets, and the constant asset takes that strength.
    i = [2, 5, 7]
    fv = graphical_lasso(GLP.port_opt_view(raw(FullMatrixPenalty()), i), Xc[:, i])
    @test fv.sigma == graphical_lasso(raw(FullMatrixPenalty()), Xc[:, i]).sigma
    @test fv.sigma[2, 2] == fv.gamma && fv.theta[2, 2] == inv(fv.gamma)
    @test iszero(cov(GLP.port_opt_view(raw(keep), i), Xc[:, i])[2, :])
    # Under a panel with gaps, each kind of inner estimator gives the series of its refits.
    Xn = copy(X)
    Xn[1:8, 2] .= NaN
    Xn[:, 5] .= NaN
    pnl = AssetPanel(; amsk = isfinite.(Xn), emsk = isfinite.(Xn))
    win = WindowedCovariance(; ce = Covariance(), window = 10)
    for inner in (Covariance(), Covariance(; cvg = CoveragePolicy()), win)
        c = full(; ce = inner)
        s = cov(c, Xn, pnl)
        @test isequal(vec(var(c, Xn, pnl)), diag(s))
        @test isequal(vec(std(c, Xn, pnl)), sqrt.(diag(s)))
        @test isequal(var(c, permutedims(Xn), pnl; dims = 2) |> size, (12, 1))
        @test isnan(s[5, 5]) &&
              (inner === win || !isa(inner.cvg, CoveragePolicy) || isfinite(s[2, 2]))
        ser = GLP.variance_series(c, Xn, pnl)
        @test isequal(ser[12:end, :], refit(c, Xn, pnl)[12:end, :])
        # A wrapper of the wrapper reads the same series.
        po = PortfolioOptimisersCovariance(; ce = c, mp = MatrixProcessing(; pdm = nothing))
        @test isapprox(GLP.variance_series(po, Xn, pnl)[12:end, :], ser[12:end, :];
                       rtol = 1e-8, nans = true)
        wc = WindowedCovariance(; ce = c, window = 30)
        @test isapprox(GLP.variance_series(wc, Xn, pnl)[12:end, :], ser[12:end, :];
                       rtol = 1e-8, nans = true)
    end
    # The cross validation adds the penalty in each fold.
    grid = StrengthGrid(; n = 5, ratio = 0.05)
    cv = KFold(; n_folds = 3)
    fc = graphical_lasso(full(; strength = CrossValidatedStrength(; cv = cv, grid = grid)),
                         X)
    sp = split(cv, ReturnsResult(; nx = string.(1:12), X = X))
    ref = gl_reference_curve(X, fc.curve.gamma, collect(zip(sp.train_idx, sp.test_idx));
                             penalty = FullMatrixPenalty())
    @test isapprox(fc.curve.loss, ref; rtol = 1e-6)
    @test vec(var(full(; strength = FixedStrength(; gamma = fc.gamma)), X)) ==
          diag(fc.sigma)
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

@testset "Graphical lasso: cross validation" begin
    T, N = 101, 6
    X = gl_sample(StableRNG(19), T, N)
    grid = StrengthGrid(; n = 6, ratio = 0.05)
    cv = KFold(; n_folds = 5)
    strength = CrossValidatedStrength(; cv = cv, grid = grid)
    ce = GraphicalLassoCovariance(; strength = strength)
    fit = graphical_lasso(ce, X)
    sp = split(cv, ReturnsResult(; nx = string.(1:N), X = X))
    folds = collect(zip(sp.train_idx, sp.test_idx))
    gamma = GLP.strength_grid(grid, gl_offmax(cor(X)))
    @test fit.curve.gamma ≈ gamma
    @test isapprox(fit.curve.loss, gl_reference_curve(X, gamma, folds); rtol = 1e-6)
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
                   rtol = 1e-6)
    # A walk-forward and a combinatorial scheme, whose test rows come in blocks.
    for s in (IndexWalkForward(40, 20),
              CombinatorialCrossValidation(; n_folds = 5, n_test_folds = 2))
        f = graphical_lasso(GraphicalLassoCovariance(;
                                                     strength = CrossValidatedStrength(;
                                                                                       cv = s,
                                                                                       grid = grid)),
                            X)
        sp = split(s, ReturnsResult(; nx = string.(1:N), X = X))
        fo = [(tr, GLP.graphical_lasso_fold_rows(te))
              for (tr, te) in zip(sp.train_idx, sp.test_idx)]
        @test isapprox(f.curve.loss, gl_reference_curve(X, gamma, fo); rtol = 1e-6)
    end
    # A random scheme draws windows of the rows, and its seed gives the same folds again.
    mr = MultipleRandomised(IndexWalkForward(40, 20); subset_size = 1, n_subsets = 3,
                            window_size = 80, seed = 7)
    f = graphical_lasso(GraphicalLassoCovariance(;
                                                 strength = CrossValidatedStrength(;
                                                                                   cv = mr,
                                                                                   grid = grid)),
                        X)
    sp = split(mr, ReturnsResult(; nx = ["sample"], X = zeros(T, 1)))
    @test isapprox(f.curve.loss,
                   gl_reference_curve(X, gamma, collect(zip(sp.train_idx, sp.test_idx)));
                   rtol = 1e-6)
    # A fold with a part that the inner estimator cannot fit is left out: here each test part has
    # as many rows as assets, and the robust scatter needs more.
    # The weights change nothing: the count reads those of the part, not those of the sample.
    w = pweights(ones(30))
    for inner in (TylerCovariance(), TylerCovariance(; w = w),
                  Covariance(; ce = TylerCovariance(), w = w))
        cr = GraphicalLassoCovariance(; ce = inner,
                                      strength = CrossValidatedStrength(;
                                                                        cv = KFold(;
                                                                                   n_folds = 5)))
        fs = @test_logs (:warn, r"no fold to score") match_mode = :any graphical_lasso(cr,
                                                                                       X[1:30,
                                                                                         :])
        @test isdiag(fs.sigma) && isnothing(fs.curve)
    end
    # Two equal columns put the rows on a hyperplane, which the fit alone can see.
    smp = GLP.GraphicalLassoSample(hcat(X[:, 1:2], X[:, 1]), (), (;))
    @test isnothing(GLP.graphical_lasso_fold_matrix(TylerCovariance(), smp, 1:40))
    # Another error is not hidden.
    @test_throws Exception GLP.graphical_lasso_fold_matrix(Covariance(;
                                                                      w = pweights(ones(10))),
                                                           GLP.GraphicalLassoSample(X[1:40,
                                                                                      :],
                                                                                    (),
                                                                                    (;)),
                                                           1:20)
    # A sample with no fold gives the largest strength, and a warning.
    short = X[1:6, :]
    fs = @test_logs (:warn, r"no fold to score") match_mode = :any graphical_lasso(ce,
                                                                                   short)
    @test isdiag(fs.sigma) && isnothing(fs.curve)
    # A constant asset is in no fold, also where the inner estimator raises its variance.
    for inner in (Covariance(), GerberCovariance()),
        pen in (OffDiagonalPenalty(), FullMatrixPenalty(),
                FullMatrixPenalty(; constant = UnpenalisedConstantAsset())),
        scale in (nothing, CorrelationScaler())

        cc = GraphicalLassoCovariance(; ce = inner, penalty = pen, scaler = scale,
                                      strength = strength)
        fc, fr = graphical_lasso(cc, hcat(X[:, 1:2], fill(3e-4, T), X[:, 3:N])),
                 graphical_lasso(cc, X)
        @test isapprox(fc.curve.loss, fr.curve.loss; rtol = 1e-6) &&
              fc.curve.i == fr.curve.i
    end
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

@testset "Graphical lasso: cross validation inside a window" begin
    T, N = 120, 5
    X = gl_sample(StableRNG(24), T, N)
    X[1:60, :] .*= randn(StableRNG(25), 60) # The rows outside the window have another law.
    strength = CrossValidatedStrength(; cv = KFold(; n_folds = 4),
                                      grid = StrengthGrid(; n = 6, ratio = 0.05))
    gl(c) = GraphicalLassoCovariance(; ce = c, strength = strength)
    win(c = Covariance(); kw...) = WindowedCovariance(; ce = c, kw...)
    function same(a, b)
        return isapprox(a.curve.loss, b.curve.loss; rtol = 1e-10) &&
               isapprox(a.curve.se, b.curve.se; rtol = 1e-8) &&
               isapprox(a.gamma, b.gamma; rtol = 1e-12) &&
               isapprox(a.sigma, b.sigma; rtol = 1e-10)
    end
    # The folds split the rows of the window alone, for a count, a range and a vector of rows.
    @test same(graphical_lasso(gl(win(; window = 60)), X),
               graphical_lasso(gl(Covariance()), X[61:T, :]))
    @test same(graphical_lasso(gl(win(; window = 1:50)), X),
               graphical_lasso(gl(Covariance()), X[1:50, :]))
    odd = collect(1:2:T)
    @test same(graphical_lasso(gl(win(; window = odd)), X),
               graphical_lasso(gl(Covariance()), X[odd, :]))
    @test same(graphical_lasso(gl(win(; window = 60, rule = SeedWindow())), X),
               graphical_lasso(gl(Covariance()), X[61:T, :]))
    # The weights go with the rows, from the window and from inside it.
    w = rand(StableRNG(26), 1:4, T)
    ref = graphical_lasso(gl(Covariance(; w = fweights(w[61:T]))), X[61:T, :])
    @test same(graphical_lasso(gl(win(; window = 60, w = fweights(w))), X), ref)
    @test same(graphical_lasso(gl(win(Covariance(; w = fweights(w)); window = 60)), X), ref)
    # A window in a window, and a window in a wrapper.
    @test same(graphical_lasso(gl(win(win(; window = 40); window = 1:100)), X),
               graphical_lasso(gl(Covariance()), X[61:100, :]))
    for wrap in
        (c -> PortfolioOptimisersCovariance(; ce = c), c -> CorrelationCovariance(; ce = c),
         c -> GeodesicShrinkageCovariance(; ce = c), c -> ThresholdedCovariance(; ce = c),
         c -> GraphicalLassoCovariance(; ce = c))
        @test same(graphical_lasso(gl(wrap(win(; window = 60))), X),
                   graphical_lasso(gl(wrap(Covariance())), X[61:T, :]))
    end
    # The panel is cut to the window too.
    Xn = copy(X)
    Xn[1:70, 2] .= NaN
    pn(rows) = AssetPanel(; amsk = isfinite.(Xn[rows, :]), emsk = isfinite.(Xn[rows, :]))
    cvg = Covariance(; cvg = CoveragePolicy())
    @test same(graphical_lasso(gl(win(cvg; window = 60)), Xn, pn(1:T)),
               graphical_lasso(gl(cvg), Xn[61:T, :], pn(61:T)))
    # Rows that a window states in another place of the estimator are refused, with the cure.
    me(window) = Covariance(;
                            me = WindowedExpectedReturns(; me = SimpleExpectedReturns(),
                                                         window = window))
    err = try
        cov(gl(me(1:50)), X)
    catch e
        e
    end
    @test err isa ArgumentError && occursin("Put the window outside", err.msg)
    @test isfinite(graphical_lasso(gl(me(20)), X).gamma)
    @test cov(WindowedCovariance(; ce = gl(Covariance()), window = 1:50), X) ≈
          cov(gl(Covariance()), X[1:50, :])
end

@testset "Graphical lasso: cross validation on a sample with gaps" begin
    T, N = 100, 6
    X = gl_sample(StableRNG(21), T, N)
    X[:, 3] .= NaN
    X[1:45, 5] .= NaN
    pnl = AssetPanel(; amsk = isfinite.(X), emsk = isfinite.(X))
    grid = StrengthGrid(; n = 4, ratio = 0.1)
    st = CrossValidatedStrength(; cv = KFold(; n_folds = 4), grid = grid)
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
    # `strict` holds for the estimate: a pair that shares 9 rows of the sample shares none of the
    # training rows of one fold, and that fold does not refuse the estimate.
    Xs = gl_sample(StableRNG(23), T, 3)
    Xs[61:T, 1] .= NaN
    Xs[1:51, 2] .= NaN
    cs = GraphicalLassoCovariance(; ce = Covariance(; cvg = CoveragePolicy()),
                                  strength = CrossValidatedStrength(;
                                                                    cv = KFold(;
                                                                               n_folds = 5),
                                                                    grid = grid))
    for args in ((Xs,), (Xs, AssetPanel(; amsk = trues(size(Xs)), emsk = isfinite.(Xs))))
        fs = graphical_lasso(cs, args...; strict = true)
        @test all(isfinite, fs.sigma) && all(isfinite, fs.curve.loss)
        @test fs.curve.loss == graphical_lasso(cs, args...).curve.loss
    end
    # An asset that is inactive at the last row left the universe. It has no estimate, as in the
    # covariance matrix without the penalty, and the folds still score the others.
    gone = AssetPanel(; amsk = isfinite.(Xs), emsk = isfinite.(Xs))
    fs = graphical_lasso(cs, Xs, gone; strict = true)
    @test isnan.(fs.sigma) == isnan.(cov(cs.ce, Xs, gone; strict = true))
    @test all(isnan, fs.sigma[1, :]) && all(isfinite, fs.sigma[2:3, 2:3])
    @test all(isfinite, fs.curve.loss)
    @test_throws ArgumentError cov(cs.ce, Xs[[1:51; 61:T], :]; strict = true)
    @test_throws ArgumentError graphical_lasso(cs, Xs[[1:51; 61:T], :]; strict = true)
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

@testset "Graphical lasso: the guards of the solver and of a fold" begin
    # The exact solve refuses a column with no active asset, and a singular active block, and it
    # changes nothing.
    W = [1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 1.0]
    S = Matrix{Float64}(I, 3, 3)
    u = zeros(3)
    for b in (zeros(3), [1.0, 1.0, 0.0])
        b0 = copy(b)
        @test !GLP.graphical_lasso_polish!(b, u, W, S, 0.1, 3)
        @test b == b0 && iszero(u)
    end
    # A fold hides only a fit that the sample makes singular. Any other error stays.
    @eval struct GLThrow <: StatsBase.CovarianceEstimator end
    @eval Statistics.cov(::GLThrow, ::AbstractMatrix; kwargs...) = throw(ArgumentError("GLThrow"))
    X = gl_sample(StableRNG(31), 40, 4)
    smp = GLP.GraphicalLassoSample(X, (), (;))
    @test_throws ArgumentError Base.invokelatest(GLP.graphical_lasso_fold_matrix,
                                                 Base.invokelatest(GLThrow), smp, 1:40)
    # An estimator that folded its rows answers for its inner estimator.
    o = partial_fit!(GraphicalLassoCovariance(), X)
    @test GLP.observation_law(o) == GLP.observation_law(partial_fit!(Covariance(), X))
end
