#=
The rank of the block that `MahalanobisTarget` inverts (#3256).

The squared distance of an observation has one direction for each independent column. The target
read the count of the columns, so a column that is an exact combination of the others made each
multiplier too small: by 15 % for three factors and their sum. The bias factor, the gate of the
debias rule and the regime method now read the rank.
=#
using Test, PortfolioOptimisers, Statistics, LinearAlgebra, StableRNGs

const PO = PortfolioOptimisers
const METHODS = (FirstMomentRegimeAdjusted(), RootMeanSquaredAdjusted(),
                 LogRegimeAdjusted())
const SEPARATE = 2.0^(-1 / 80)

function estimator(; kwargs...)
    return RegimeAdjustedExpWeightedCovariance(; centring = PreCentred(),
                                               regime_mult_bounds = nothing,
                                               (; regime_target = MahalanobisTarget(),
                                                kwargs...)...)
end
state(ce, X; kwargs...) = partial_fit!(ce, X; kwargs...).cache
multiplier(ce, X) = PO.regime_multiplier(ce.regime_method, state(ce, X).regime_state)
# The mean multiplier over the rows after `burn`.
function mean_multiplier(ce, X, burn)
    m = Float64[]
    PO.regime_adjusted_covariance_pass!(ce, X, 1, nothing, nothing) do i, c
        if i > burn
            push!(m, PO.regime_multiplier(ce.regime_method, c.regime_state))
        end
        return nothing
    end
    return mean(m)
end

rng = StableRNG(3256)
G = 0.01 .* randn(rng, 300, 3)
# Three independent factors and half of their sum.
H = [G sum(G; dims = 2) ./ 2]

@testset "a dependent column does not change the multiplier" begin
    for regime_method in METHODS, debias in (ExactDebias(), nothing)
        ce = estimator(; regime_method, debias)
        # Another basis of the same returns, and the units of a column, give one multiplier.
        m = multiplier(ce, G)
        @test isapprox(multiplier(ce, H), m; rtol = 1e-10)
        @test isapprox(multiplier(ce, H[:, [1, 2, 4]]), m; rtol = 1e-10)
    end
    for debias in (ExactDebias(), LawDebias(), nothing)
        # The first row that the target scores reads the rank too: r + 4 terms, not n + 4.
        ce = estimator(; debias, min_obs = 1)
        s = state(ce, H .* [1.0 1.0e-6 1.0e6 1.0])
        g = state(ce, G)
        @test s.n_regime_obs == g.n_regime_obs == (isnothing(debias) ? 299 : 293)
        # Without a debias rule the first rows score a block that does not factorise, on a ridge.
        if !isnothing(debias)
            @test isapprox(s.regime_state, g.regime_state; rtol = 1e-10)
        end
    end
    # An estimated location keeps the dependence of the deviations.
    ce = estimator(; centring = EstimatedCentring())
    @test isapprox(multiplier(ce, H), multiplier(ce, G); rtol = 1e-10)
    # A single-precision state reads its own rounding.
    @test isapprox(multiplier(estimator(), Float32.(H)), multiplier(estimator(), G);
                   rtol = 1e-3)
end

@testset "a market and two complete categories hold two dependences" begin
    n = 240
    D = [ones(n) [Float64(mod1(i, 6) == j) for i in 1:n, j in 1:6] [Float64(cld(i, 60) == j)
                                                                    for i in 1:n, j in 1:4]]
    @test rank(D) == 9
    F = 0.01 .* randn(rng, 300, 11) * (pinv(D) * D)
    for regime_method in METHODS
        ce = estimator(; regime_method)
        m = multiplier(ce, F[:, setdiff(1:11, (2, 8))])
        @test isapprox(multiplier(ce, F[:, setdiff(1:11, (7, 11))]), m; rtol = 1e-9)
        @test isapprox(multiplier(ce, F), m; rtol = 1e-9)
    end
end

@testset "the separate correlation path is calibrated at a lower rank" begin
    # The rows of that path are divided by the volatilities of their time, so the block of the
    # statistic has no pivot near zero, and the state keeps a plain second moment.
    X = 0.01 .* randn(rng, 4000, 3)
    Z = [X sum(X; dims = 2) ./ 2]
    for regime_method in METHODS
        ce = estimator(; regime_method, cor_decay = SEPARATE)
        # Before the rank was read, the multiplier was about 0.87 here.
        m = mean_multiplier(ce, Z, 500)
        @test isapprox(m, mean_multiplier(ce, X, 500); rtol = 5e-3)
        @test isapprox(m, 1; atol = 0.03)
    end
    @test isnothing(state(estimator(), G).moment)
    @test isnothing(state(estimator(; cor_decay = SEPARATE, regime_method = nothing), G).moment)
    @test isnothing(state(estimator(; cor_decay = SEPARATE,
                                    regime_target = PortfolioTarget()), G).moment)
    # The moment is the covariance of the path with one decay, seeded at zero.
    s = state(estimator(; cor_decay = SEPARATE), G)
    @test isapprox(s.moment, state(estimator(; regime_method = nothing), G).covariance;
                   rtol = 1e-12)
    # A copy shares no array, and an asset that leaves loses its rows.
    c = copy(s)
    @test c.moment == s.moment && c.moment !== s.moment
    amsk = trues(300, 3)
    amsk[200:end, 2] .= false
    s = state(estimator(; cor_decay = SEPARATE), G; amsk)
    @test all(iszero, s.moment[2, :]) && all(iszero, s.moment[:, 2])
    @test all(>(0), s.moment[[1, 3], [1, 3]][[1, 4]])
end

@testset "the rank holds after a missing return (#3260)" begin
    # Five columns under one zero-sum condition. A missing column leaves the condition of its
    # row, and the others hold it between them.
    c = [1.0, 2.0, 3.0, 4.0, 5.0]
    condition!(x) = (on = isfinite.(x); x[on] .-= dot(c[on], x[on]) / sum(c[on]); x)
    Z = 0.01 .* randn(StableRNG(3260), 400, 5)
    whole = mapslices(condition!, copy(Z); dims = 2)
    gap = copy(Z)
    gap[250, 2] = NaN
    gap[300, 4] = NaN
    gap = mapslices(condition!, gap; dims = 2)
    for regime_method in METHODS, cor_decay in (nothing, SEPARATE),
        debias in (ExactDebias(), nothing)

        ce = estimator(; regime_method, cor_decay, debias)
        # Four columns have the directions of the five, so their multiplier is the reference.
        # The block of five counted one direction too many after the gap.
        for X in (whole, gap)
            @test isapprox(multiplier(ce, X), multiplier(ce, X[:, [1, 2, 4, 5]]);
                           rtol = 2e-2)
        end
        # The order of the columns is not a choice of the statistic after the gap. Before it,
        # the separate path reads independent columns of a block that is not one moment.
        rtol = isnothing(cor_decay) ? 1e-10 : 1e-5
        @test isapprox(multiplier(ce, gap[:, [4, 1, 5, 3, 2]]), multiplier(ce, gap); rtol)
        online = partial_fit!(ce, gap[1:249, :])
        for t in 250:301
            online = partial_fit!(online, gap[t:t, :])
        end
        online = partial_fit!(online, gap[302:end, :])
        batch = state(ce, gap)
        @test online.cache.regime_state === batch.regime_state
        @test online.cache.gaps.G[] == batch.gaps.G[]
    end
    # A sample with no gap keeps no second moment, and a target that inverts nothing has none.
    s = state(estimator(), whole)
    @test isempty(s.gaps.G[]) && isempty(s.gaps.row)
    @test isnothing(state(estimator(; regime_target = PortfolioTarget()), gap).gaps)
    @test isnothing(state(estimator(; regime_method = nothing), gap).gaps)
    s = state(estimator(), gap)
    @test size(s.gaps.G[]) == (5, 5) && isapprox(norm(s.gaps.G[] * c), 0; atol = 1e-16)
    t = copy(s)
    @test t.gaps.G[] == s.gaps.G[] && t.gaps.G[] !== s.gaps.G[]
    # Returns of full rank take the block as before, with a gap too.
    free = copy(Z)
    free[250, 2] = NaN
    s = state(estimator(), free)
    @test isnothing(PO.regime_gap_span(s.gaps, 1:5, 60.0))
    # An asset that leaves the universe loses its rows.
    amsk = trues(400, 5)
    amsk[350:end, 2] .= false
    s = state(estimator(), gap; amsk)
    @test all(iszero, s.gaps.G[][2, :]) && all(>(0), diag(s.gaps.G[])[[1, 3, 4, 5]])
    # A row that breaks the combination has a direction that no row before it had.
    odd = copy(gap)
    odd[end, :] .= [0.01, 0.02, 0.01, 0.03, 0.01]
    # The debias rule skips it. The raw statistic reads the block, which can refuse it.
    n = state(estimator(), odd[1:(end - 1), :]).n_regime_obs
    @test state(estimator(), odd).n_regime_obs == n
    @test isfinite(state(estimator(; debias = nothing), odd).regime_state)
end

@testset "the rank changes with time, and a step at a time gives the batch" begin
    # The fourth column is a combination up to row 150, and a factor of its own after it.
    X = copy(H)
    X[151:end, 4] = 0.01 .* randn(rng, 150)
    for cor_decay in (nothing, SEPARATE), debias in (ExactDebias(), nothing)
        ce = estimator(; cor_decay, debias)
        online = partial_fit!(ce, X[1:149, :])
        for t in 150:153
            online = partial_fit!(online, X[t:t, :])
        end
        online = partial_fit!(online, X[154:end, :])
        batch = state(ce, X)
        @test online.cache.regime_state === batch.regime_state
        @test online.cache.n_regime_obs == batch.n_regime_obs
        @test online.cache.covariance == batch.covariance
        # No observation before row 151 has its new direction, so the debias rule skips the
        # row. The raw statistic scores it, as it scores a young block.
        before, after = (state(ce, X[1:t, :]).n_regime_obs for t in (150, 151))
        @test after - before == (isnothing(debias) ? 1 : 0)
        @test state(ce, X[1:152, :]).n_regime_obs == after + 1
    end
end

@testset "one direction gives the multiplier of the portfolio target (#3261)" begin
    # The Mahalanobis target needed two assets, so a model of one factor had no multiplier.
    x = G[:, [1]]
    for regime_method in METHODS, cor_decay in (nothing, SEPARATE)
        ce = estimator(; regime_method, cor_decay)
        m = multiplier(ce, x)
        @test isapprox(m,
                       multiplier(estimator(; regime_method, cor_decay,
                                            regime_target = PortfolioTarget()), x);
                       rtol = 1e-8)
        # Two proportional columns hold one direction.
        isnothing(cor_decay) && @test isapprox(multiplier(ce, [x 2 .* x]), m; rtol = 1e-10)
    end
end

@testset "the rank test" begin
    h = 60.0
    tol = PO.regime_rank_tolerance(Float64, 4, h)
    @test tol == 4 * 64 * eps()
    C = transpose(H) * H
    # Every three of the four columns are independent, and every set gives one distance.
    keep, inside = PO.regime_independent_columns(C, H[7, :], h)
    @test length(keep) == 3 && issorted(keep) && inside
    distance(c) = only(PO.mahalanobis_distance(cholesky(Hermitian(C[c, c])), H[7, c]))
    @test isapprox(distance(keep), distance(1:3); rtol = 1e-10)
    # Out of the span: the last column does not obey the combination.
    @test PO.regime_independent_columns(C, [0.01, 0.02, 0.01, 0.03], h) == (keep, false)
    # Full rank, and an indefinite block, are not singular.
    @test isnothing(PO.regime_independent_columns(C[1:3, 1:3], H[7, 1:3], h))
    @test isnothing(PO.regime_independent_columns([1.0 2.0; 2.0 1.0], [0.1, 0.1], h))
    # A column with no variance is dependent, and a deviation on it is out of the span.
    Z = [C[1:2, 1:2] zeros(2); zeros(1, 3)]
    @test PO.regime_independent_columns(Z, [0.01, 0.02, 0.0], h) == ([1, 2], true)
    @test PO.regime_independent_columns(Z, [0.01, 0.02, 0.1], h) == ([1, 2], false)
    # A small difference of large columns leaves a pivot share far above the rounding of one
    # column, and an eigenvalue that is still zero.
    Y = randn(rng, 300) .+ 0.01 .* randn(rng, 300, 10)
    Y = [Y sum(Y[:, 1:5]; dims = 2) .- sum(Y[:, 6:10]; dims = 2)]
    keep, inside = PO.regime_independent_columns(transpose(Y) * Y, Y[7, :], 300.0)
    @test length(keep) == 10 && inside
    ce = estimator()
    @test isapprox(multiplier(ce, Y), multiplier(ce, Y[:, 1:10]); rtol = 1e-6)
    # The pivot test of `scatter_cholesky` and of the statistic is one function.
    F = cholesky(Symmetric([1.0 0.5; 0.5 1.0]))
    @test PO.regular_pivots(F, [1.0 0.5; 0.5 1.0], 0.7)
    @test !PO.regular_pivots(F, [1.0 0.5; 0.5 1.0], 0.75)
end
