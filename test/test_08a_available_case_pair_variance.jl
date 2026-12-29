#=
The variances that normalise the cross product of a pair in an available-case `Covariance`
(#3035, ADR 0117).

`SharedRowVariance`, the default of the `pair_variance` field of a `CoveragePolicy`, reads the
observations that both assets share. The correlation of a pair is then that of a direct fit of
the two assets on those observations. `OwnRowVariance` reports the sample covariance of the
shared observations as it is, and divides by the variances of all the observations of each
asset, which was the one rule before.

A dynamic weight resolves on each pair, so it can give a pair weights that differ from those of
its assets, also in a sample with no gap (#3075).
=#
using Test, PortfolioOptimisers, Statistics, LinearAlgebra, StableRNGs, StatsBase
const APV = PortfolioOptimisers

# A rule of a caller's own. It holds the squares of the shared rows, and its variances are four
# times as large, so each correlation is a quarter of that of the default rule.
struct QuarterCorrelation <: APV.AbstractPairVarianceRule end
function APV.shared_row_squares(::QuarterCorrelation, ::Type{T}) where {T}
    return APV.shared_row_squares(SharedRowVariance(), T)
end
function APV.shared_row_variance(::QuarterCorrelation, V::Base.RefValue, W::APV.MatNum,
                                 idx::AbstractVector{<:Integer})
    D = APV.shared_row_variance(SharedRowVariance(), V, W, idx)
    return isnothing(D) ? nothing : 4 .* D
end
# A dynamic weight of a caller's: a decay over the length of the sample it reads.
struct DecayProbe3035 <: APV.AbstractDynamicWeights end
function APV.get_observation_weights(::DecayProbe3035, X::APV.VecNum; kwargs...)
    return aweights(0.95 .^ ((length(X) - 1):-1:0))
end
function APV.get_observation_weights(::DecayProbe3035, X::APV.MatNum; dims::Int = 1,
                                     kwargs...)
    return aweights(0.95 .^ ((size(X, dims) - 1):-1:0))
end
# A dynamic weight of a caller's that reads the values: a row with large returns weighs less.
struct ValueProbe3035 <: APV.AbstractDynamicWeights end
function APV.get_observation_weights(::ValueProbe3035, X::APV.VecNum; kwargs...)
    return aweights(inv.(1 .+ abs2.(X)))
end
function APV.get_observation_weights(::ValueProbe3035, X::APV.MatNum; dims::Int = 1,
                                     kwargs...)
    return aweights(vec(inv.(1 .+ sum(abs2, X; dims = 3 - dims))))
end
# A dynamic weight of a caller's that marks a row in which a return is large. A pair of assets
# with no large return takes the weights of each of them.
struct FlagProbe3075{T} <: APV.AbstractDynamicWeights
    low::T
end
function APV.get_observation_weights(w::FlagProbe3075, X::APV.VecNum; kwargs...)
    return aweights([abs(x) > 1 ? w.low : one(w.low) for x in X])
end
function APV.get_observation_weights(w::FlagProbe3075, X::APV.MatNum; dims::Int = 1,
                                     kwargs...)
    return aweights([any(x -> abs(x) > 1, r) ? w.low : one(w.low)
                     for r in eachslice(X; dims = dims)])
end
# The correlation of assets `i` and `j` in a fit of the two alone on their shared rows, under
# the weights of those rows. The semi-moment clips each asset about its own mean, and takes no
# other centre.
function direct_correlation(alg, w, X, i, j)
    r = isfinite.(X[:, i]) .& isfinite.(X[:, j])
    c = APV.get_observation_weights(w, X[r, [i, j]])
    a, b = map((i, j)) do k
        if isa(alg, FullDeviation)
            return X[r, k] .- mean(X[r, k], c)
        end
        x = filter(isfinite, X[:, k])
        return min.(X[r, k] .- mean(x, APV.get_observation_weights(w, x)), 0)
    end
    return sum(c .* a .* b) / sqrt(sum(c .* a .^ 2) * sum(c .* b .^ 2))
end

function pair_policy(rule; kwargs...)
    return CoveragePolicy(; pair_variance = rule, kwargs...)
end
# Each arm of the available-case covariance: the fold, the semi-moment, and the two under
# weights.
function pair_arms(T)
    w = aweights(collect(range(0.5, 1.5; length = T)))
    return ((; deviation = FullDeviation()), (; deviation = DownsideDeviation()),
            (; deviation = FullDeviation(), w = w),
            (; deviation = DownsideDeviation(), w = w))
end
# A late listing, a delisting with a new listing, holidays, and one row with no return at all.
# Assets 4 and 5 have the same rows.
function pair_panel(rng, T = 60, N = 6)
    X = randn(rng, T, N) * cholesky(Symmetric(fill(0.6, N, N) + 0.4I)).U / 100
    X[(T ÷ 2):T, :] .*= 3
    amsk = trues(T, N)
    amsk[1:(T ÷ 3), 1] .= false
    amsk[(T ÷ 2):(T ÷ 2 + 4), 2] .= false
    X[rand(rng, T) .< 0.15, 3] .= NaN
    X[[7, 41], 6] .= NaN
    X[T ÷ 2 + 7, :] .= NaN
    X[.!amsk] .= NaN
    return X, amsk
end

@testset "The slot and its default" begin
    @test CoveragePolicy().pair_variance === SharedRowVariance()
    @test pair_policy(OwnRowVariance()).pair_variance === OwnRowVariance()
    @test_throws TypeError CoveragePolicy(; pair_variance = nothing)
    p = CoveragePolicy(0.1, ResetCoverage(), nothing, OwnRowVariance())
    @test p.min_coverage == 0.1 && isnothing(p.peel) && p.pair_variance === OwnRowVariance()
end

@testset "A pair is the direct fit of its two assets on their shared rows" begin
    rng = StableRNG(3035)
    for _ in 1:3
        X, amsk = pair_panel(rng)
        T, N = size(X)
        F = isfinite.(X)
        for kw in (pair_arms(T)..., (; deviation = FullDeviation(), w = DecayProbe3035()))
            w = get(kw, :w, nothing)
            weights(r) =
                if isnothing(w)
                    uweights(count(r))
                elseif isa(w, DecayProbe3035)
                    APV.get_observation_weights(w, X[r, 1])
                else
                    w[r]
                end
            # The semi-moment clips each asset about its own mean, and takes no other centre.
            semi = isa(kw.deviation, DownsideDeviation)
            Y = if semi
                mu = [mean(X[F[:, j], j], weights(F[:, j])) for j in 1:N]
                min.(X .- transpose(mu), 0)
            else
                X
            end
            S = cov(Covariance(; cvg = pair_policy(SharedRowVariance()), kw...), X;
                    amsk = amsk)
            O = cov(Covariance(; cvg = pair_policy(OwnRowVariance()), kw...), X;
                    amsk = amsk)
            R = cor(Covariance(; cvg = pair_policy(SharedRowVariance()), kw...), X;
                    amsk = amsk)
            # Every asset is active at the last row, and no pair is undetermined.
            @test all(isfinite, S)
            # The rule moves no variance.
            @test diag(S) == diag(O)
            @test issymmetric(S)
            @test all(<=(1 + 4 * eps()), abs.(R))
            for i in 1:N, j in (i + 1):N
                r = F[:, i] .& F[:, j]
                a, b, c = Y[r, i], Y[r, j], weights(r)
                da, db = semi ? (a, b) : (a .- mean(a, c), b .- mean(b, c))
                ρ = sum(c .* da .* db) / sqrt(sum(c .* da .^ 2) * sum(c .* db .^ 2))
                @test R[i, j] ≈ ρ rtol = 1e-11
                @test S[i, j] ≈ ρ * sqrt(S[i, i] * S[j, j]) rtol = 1e-11
            end
            @test !isapprox(S, O; rtol = 1e-3)
            # Assets 4 and 5 have one history, so the gaps of the other assets do not reach them.
            @test S[4:5, 4:5] == O[4:5, 4:5]
        end
    end
end

@testset "A dynamic weight that reads the values keeps the variances of the pair" begin
    # Asset 1 shares all its rows with asset 2, and its variance under the weights of the pair
    # is not its variance under its own.
    X = [NaN 1.0; 0.5 3.0; -0.5 -3.0; 0.2 1.0; -0.2 -0.5]
    ce = Covariance(; w = ValueProbe3035(), cvg = CoveragePolicy())
    x, y = X[2:5, 1], X[2:5, 2]
    w = aweights(inv.(1 .+ x .^ 2 .+ y .^ 2))
    ρ = cov([x y], w; corrected = true)
    @test cor(ce, X)[1, 2] ≈ ρ[1, 2] / sqrt(ρ[1, 1] * ρ[2, 2])
    @test cor(ce, X)[1, 2] ≈ 0.9712648023817375
end

@testset "The pair keeps its variances in a sample with no gap (#3075)" begin
    X = [0.5 3.0; -0.5 -3.0; 0.2 1.0; -0.2 -0.5]
    w = ValueProbe3035()
    for (alg, before) in ((FullDeviation(), 0.8394), (DownsideDeviation(), nothing))
        shared = Covariance(; deviation = alg, w = w, cvg = CoveragePolicy())
        own = Covariance(; deviation = alg, w = w, cvg = pair_policy(OwnRowVariance()))
        ρ = direct_correlation(alg, w, X, 1, 2)
        S = cov(shared, X)
        @test cor(shared, X)[1, 2] ≈ ρ
        @test S[1, 2] ≈ ρ * sqrt(S[1, 1] * S[2, 2])
        # The other rule divides the same product by the variances of other weights.
        @test diag(S) == diag(cov(own, X))
        @test abs(cor(own, X)[1, 2] - ρ) > 0.05
        isnothing(before) && continue
        @test ρ ≈ 0.9713 atol = 5e-5
        @test cor(own, X)[1, 2] ≈ before atol = 5e-5
    end
end

@testset "A pair whose weights are those of its assets keeps every bit" begin
    # Assets 3 to 5 have no large return, so each pair of them takes the weights of each one.
    rng = StableRNG(30751)
    X = randn(rng, 80, 5) / 10
    X[3:7:80, 1] .*= 30
    X[5:9:80, 2] .*= 30
    G = copy(X)
    G[1:25, 5] .= NaN
    G[[30, 41], 1] .= NaN
    for alg in (FullDeviation(), DownsideDeviation()), Y in (X, G)
        # The weights read the number of rows alone.
        for w in (DecayProbe3035(), FlagProbe3075(1.0))
            S = cov(Covariance(; deviation = alg, w = w, cvg = CoveragePolicy()), Y)
            O = cov(Covariance(; deviation = alg, w = w,
                               cvg = pair_policy(OwnRowVariance())), Y)
            i = Y === X ? (1:5) : (2:4)
            @test S[i, i] == O[i, i]
            @test (S == O) == (Y === X)
        end
        # The weights of some pairs differ from those of an asset.
        w = FlagProbe3075(0.25)
        ce = Covariance(; deviation = alg, w = w, cvg = CoveragePolicy())
        S, R = cov(ce, Y), cor(ce, Y)
        O = cov(Covariance(; deviation = alg, w = w, cvg = pair_policy(OwnRowVariance())),
                Y)
        @test diag(S) == diag(O)
        i = Y === X ? (3:5) : (3:4)
        @test S[i, i] == O[i, i]
        @test S[1, 3] != O[1, 3]
        for i in 1:5, j in (i + 1):5
            @test R[i, j] ≈ direct_correlation(alg, w, Y, i, j) rtol = 1e-10
        end
        # A pair reads its two assets, so a cut of the assets keeps each pair.
        @test isapprox(cov(ce, Y[:, [1, 3, 5]]), S[[1, 3, 5], [1, 3, 5]]; rtol = 1e-12)
        # The composite repairs the matrix, and its report is a correlation.
        P = cor(PortfolioOptimisersCovariance(; ce = ce), Y)
        @test all(isfinite, P) && isposdef(Symmetric(P))
    end
end

@testset "A pair with no weight in a sample with no gap" begin
    # Assets 1 and 2 have a large return in turn, so each has a variance and the pair has no
    # row of positive weight.
    rng = StableRNG(30752)
    X = randn(rng, 40, 4) / 10
    X[1:2:40, 1] .= 2
    X[2:2:40, 2] .= 2
    w = FlagProbe3075(0.0)
    for alg in (FullDeviation(), DownsideDeviation())
        ce = Covariance(; deviation = alg, w = w, cvg = CoveragePolicy(; peel = nothing))
        S, R = cov(ce, X), cor(ce, X)
        @test findall(isnan, S) == [CartesianIndex(2, 1), CartesianIndex(1, 2)]
        @test all(>(0), diag(S))
        for (i, j) in ((1, 3), (1, 4), (2, 3), (2, 4), (3, 4))
            @test R[i, j] ≈ direct_correlation(alg, w, X, i, j) rtol = 1e-10
        end
        # The peel takes one asset of the pair out, and the others keep their numbers.
        P = @test_logs (:warn,) match_mode = :any cov(Covariance(; deviation = alg, w = w,
                                                                 cvg = CoveragePolicy()), X)
        k = findall(isfinite, diag(P))
        @test length(k) == 3 && issubset([3, 4], k)
        @test P[k, k] == S[k, k]
    end
end

@testset "The sample of the issue" begin
    # Asset 2 lists 60 rows ago, after a change of volatility.
    rng = StableRNG(30351)
    for vol in (3, 1 / 3)
        X = randn(rng, 400, 2) * cholesky([1 0.95; 0.95 1]).U
        X[251:400, :] .*= vol
        X[1:340, 2] .= NaN
        ce = Covariance(; cvg = CoveragePolicy())
        @test cor(ce, X)[1, 2] ≈ cor(X[341:400, 1], X[341:400, 2])
        own = cor(Covariance(; cvg = pair_policy(OwnRowVariance())), X)[1, 2]
        @test abs(own - 0.95) > 0.2
    end
end

@testset "A sample with one history keeps its bits and makes no matrix" begin
    rng = StableRNG(30352)
    X = randn(rng, 50, 5) / 100
    # A row that every asset misses is a gap of all of them, and the histories still agree.
    X[[1, 23], :] .= NaN
    for kw in pair_arms(size(X, 1))
        shared = Covariance(; cvg = pair_policy(SharedRowVariance()), kw...)
        own = Covariance(; cvg = pair_policy(OwnRowVariance()), kw...)
        @test cov(shared, X) == cov(own, X)
        @test cor(shared, X) == cor(own, X)
    end
    a = partial_fit!(Covariance(; cvg = pair_policy(SharedRowVariance())), X)
    b = partial_fit!(Covariance(; cvg = pair_policy(OwnRowVariance())), X)
    @test isnothing(a.cache.cvg.shared[]) && isnothing(b.cache.cvg.shared)
    # Two blocks with one history make one more.
    m = APV.merge_states(partial_fit!(Covariance(; cvg = CoveragePolicy()), X[1:20, :]).cache,
                         partial_fit!(Covariance(; cvg = CoveragePolicy()), X[21:50, :]).cache)
    @test isnothing(m.cvg.shared[])
    # A mean and a variance have no pairs, so their states hold no squares.
    for est in (SimpleExpectedReturns(; cvg = CoveragePolicy()),
                SimpleVariance(; cvg = CoveragePolicy()))
        @test isnothing(partial_fit!(est, X).cache.cvg.shared)
    end
    # One row costs the same bytes under each rule, apart from the holder of the squares.
    x = X[5, :]
    function row_bytes(ce)
        st = partial_fit!(ce, X).cache
        APV.partial_fit!(st, x, ce.cvg, nothing)
        return @allocated APV.partial_fit!(st, x, ce.cvg, nothing)
    end
    @test abs(row_bytes(Covariance(; cvg = pair_policy(SharedRowVariance()))) -
              row_bytes(Covariance(; cvg = pair_policy(OwnRowVariance())))) <= 64
end

@testset "The online fold is the batch fit, over listings, holidays and resets" begin
    rng = StableRNG(30353)
    X, amsk = pair_panel(rng)
    for alg in (DecayCoverage(), ResetCoverage(), ExpireCoverage(; after = 3)),
        rule in (SharedRowVariance(), OwnRowVariance())

        ce = Covariance(; cvg = pair_policy(rule; delist = alg))
        whole = partial_fit!(ce, X; amsk = amsk)
        rows = foldl(axes(X, 1); init = ce) do c, t
            return partial_fit!(c, view(X, t, :); amsk = view(amsk, t, :))
        end
        @test isequal(cov(rows), cov(ce, X; amsk = amsk))
        @test isequal(cor(rows), cor(ce, X; amsk = amsk))
        if isa(rule, SharedRowVariance)
            V = whole.cache.cvg.shared[]
            @test rows.cache.cvg.shared[] == V
            # The squares of an asset with itself are the diagonal of the accumulator.
            @test diag(V) == diag(whole.cache.M)
        end
    end
    # A reset clears the squares of the pairs of the asset, so a relisted pair reads its new
    # rows alone.
    ce = Covariance(; cvg = CoveragePolicy(; delist = ResetCoverage()))
    r = [t for t in 35:60 if isfinite(X[t, 2]) && isfinite(X[t, 4])]
    @test cor(ce, X; amsk = amsk)[2, 4] ≈ cor(X[r, 2], X[r, 4])
    # Every asset leaves at one row: the squares stay the diagonal of an accumulator of zero.
    all_out = trues(20, 3)
    all_out[8:9, :] .= false
    Z = randn(rng, 20, 3)
    st = partial_fit!(ce, Z; amsk = all_out).cache
    @test isnothing(st.cvg.shared[])
    @test cov(ce, Z; amsk = all_out) ≈ cov(Z[10:20, :])
end

@testset "Two states merge, copy and slice" begin
    rng = StableRNG(30354)
    X, _ = pair_panel(rng)
    # Rows 1 to 6 hold every asset, so a cut there leaves a first block with no matrix.
    X[1:6, :] .= randn(rng, 6, 6) / 100
    X[7:20, 1] .= NaN
    X[52:60, :] .= randn(rng, 9, 6) / 100
    ce = Covariance(; cvg = CoveragePolicy())
    whole = partial_fit!(ce, X).cache
    for cut in (6, 13, 35, 51)
        a = partial_fit!(ce, X[1:cut, :]).cache
        b = partial_fit!(ce, X[(cut + 1):60, :]).cache
        @test isnothing(a.cvg.shared[]) == (cut == 6)
        @test isnothing(b.cvg.shared[]) == (cut == 51)
        m = APV.merge_states(a, b)
        @test isapprox(m.cvg.shared[], whole.cvg.shared[]; rtol = 1e-12)
        @test isapprox(cov(ce, m), cov(ce, whole); rtol = 1e-12)
    end
    # Two assets that share no row in either block keep a square of zero.
    D = [1.0 NaN 2.0; NaN 2.0 1.0; 3.0 NaN 0.5; NaN 4.0 2.5; 2.0 NaN 1.5; NaN 1.0 0.0]
    m = APV.merge_states(partial_fit!(ce, D[1:3, :]).cache,
                         partial_fit!(ce, D[4:6, :]).cache)
    @test iszero(m.cvg.shared[][1, 2]) && iszero(m.cvg.shared[][2, 1])
    @test isapprox(m.cvg.shared[], partial_fit!(ce, D).cache.cvg.shared[]; rtol = 1e-12)
    # A state holds one rule.
    own = Covariance(; cvg = pair_policy(OwnRowVariance()))
    so = partial_fit!(own, X).cache
    @test isnothing(APV.merge_states(so, so).cvg.shared)
    @test_throws r"two `pair_variance` rules" APV.merge_states(whole, so)
    @test_throws r"two `pair_variance` rules" APV.merge_states(so, whole)
    # A copy shares no array with the original, and a slice is the state of the slice.
    c = copy(whole)
    c.cvg.shared[] .= 0
    @test !all(iszero, whole.cvg.shared[])
    i = [1, 3, 5]
    s = APV.port_opt_view(whole, i)
    @test s.cvg.shared[] == whole.cvg.shared[][i, i]
    @test isequal(cov(ce, s), cov(ce, whole)[i, i])
    @test isnothing(APV.port_opt_view(so, i).cvg.shared)
    sn = APV.port_opt_view(partial_fit!(ce, X[1:6, :]).cache, i)
    @test isnothing(sn.cvg.shared[])
    # A fold on the slice of a state with one history starts its own matrix.
    sc = partial_fit!(Covariance(; cvg = CoveragePolicy(), cache = sn), X[7:60, i])
    @test isapprox(cov(sc), cov(ce, X[:, i]); rtol = 1e-12)
end

@testset "The read takes the rule of the estimator" begin
    X, amsk = pair_panel(StableRNG(30355))
    shared = Covariance(; cvg = CoveragePolicy())
    own = Covariance(; cvg = pair_policy(OwnRowVariance()))
    ss = partial_fit!(shared, X; amsk = amsk).cache
    so = partial_fit!(own, X; amsk = amsk).cache
    # A state of the shared rows holds what the other rule reads.
    @test cov(own, ss) == cov(own, X; amsk = amsk)
    @test cor(own, ss) == cor(own, X; amsk = amsk)
    @test_throws ArgumentError cov(shared, so)
    @test_throws ArgumentError cor(shared, so)
end

@testset "A rule of the caller reaches each arm" begin
    X, amsk = pair_panel(StableRNG(30356))
    off = [i != j for i in axes(X, 2), j in axes(X, 2)]
    for kw in pair_arms(size(X, 1))
        S = cov(Covariance(; cvg = CoveragePolicy(), kw...), X; amsk = amsk)
        Q = cov(Covariance(; cvg = pair_policy(QuarterCorrelation()), kw...), X;
                amsk = amsk)
        @test diag(Q) == diag(S)
        @test 4 .* Q[off] ≈ S[off]
    end
end

@testset "The variances and the centre read no rule of the pairs" begin
    X, amsk = pair_panel(StableRNG(30357))
    pf = [APV.NumericPanelField(; name = "z", vals = ones(size(X)...),
                                omsk = trues(size(X)...))]
    pnl = AssetPanel(; pf = pf, amsk = amsk, emsk = copy(amsk))
    for kw in pair_arms(size(X, 1))
        shared = Covariance(; cvg = CoveragePolicy(), kw...)
        own = Covariance(; cvg = pair_policy(OwnRowVariance()), kw...)
        S = cov(shared, X; amsk = amsk)
        @test vec(var(shared, X; amsk = amsk)) == diag(S)
        @test vec(std(shared, X; amsk = amsk)) == sqrt.(diag(S))
        @test isequal(var(shared, X, pnl), var(own, X, pnl))
        @test isequal(APV.variance_series(shared, X, pnl), APV.variance_series(own, X, pnl))
    end
    shared = Covariance(; cvg = CoveragePolicy())
    own = Covariance(; cvg = pair_policy(OwnRowVariance()))
    e = APV.own_row_estimator(shared)
    @test e.cvg.pair_variance === OwnRowVariance() && e.cvg.peel === MinimalPeel()
    plain = Covariance()
    @test APV.own_row_estimator(plain) === plain
    # The read of a state gives the variances too, and it keeps the state.
    st = partial_fit!(shared, X; amsk = amsk)
    @test var(st) == permutedims(diag(cov(st))) &&
          std(st) == permutedims(sqrt.(diag(cov(st))))
    @test isequal(APV.forecast_location(shared, X; amsk = amsk),
                  APV.forecast_location(own, X; amsk = amsk))
    @test isequal(APV.forecast_location(shared, X; amsk = amsk), APV.forecast_location(st))
end

@testset "A pair with few or flat shared rows" begin
    # Two shared rows pass the peel, and their correlation is one in size.
    X = [1.0 NaN; 2.0 NaN; 4.0 1.0; 3.0 5.0]
    ce = Covariance(; cvg = CoveragePolicy())
    @test cor(ce, X)[1, 2] ≈ -1
    # Asset 2 is flat on the rows that it shares with asset 1, and it has a variance.
    Y = [1.0 1.0; 2.0 1.0; 3.0 1.0; NaN 5.0; NaN 7.0]
    for kw in ((;), (; w = aweights(ones(5))))
        S = cov(Covariance(; cvg = CoveragePolicy(), kw...), Y)
        @test S[2, 2] > 0
        @test abs(S[1, 2]) <= 1e-12 * sqrt(S[1, 1] * S[2, 2])
    end
    # One shared row under no bias correction has a covariance of zero.
    Z = [1.0 NaN; 2.0 1.0; NaN 5.0]
    cu = Covariance(; ce = StatsBase.SimpleCovariance(; corrected = false),
                    cvg = CoveragePolicy())
    @test iszero(cov(cu, Z)[1, 2]) && all(isfinite, cov(cu, Z))
    # A pair that shares no row stays `NaN` with no peel, on each arm.
    W = [1.0 NaN 1.0; NaN 2.0 2.0; 3.0 NaN 1.5; NaN 4.0 0.5]
    for kw in pair_arms(4)
        S = cov(Covariance(; cvg = CoveragePolicy(; peel = nothing), kw...), W)
        @test isnan(S[1, 2]) && isnan(S[2, 1])
        @test all(isfinite, diag(S)) && isfinite(S[1, 3]) && isfinite(S[2, 3])
    end
end

@testset "The composite repairs a finite matrix, and the element type stays" begin
    X, amsk = pair_panel(StableRNG(30358))
    ce = PortfolioOptimisersCovariance(; ce = Covariance(; cvg = CoveragePolicy()))
    R = cor(ce, X; amsk = amsk)
    @test all(isfinite, R) && isposdef(Symmetric(R))
    for kw in ((;), (; deviation = DownsideDeviation()))
        S = cov(Covariance(; cvg = CoveragePolicy(), kw...), Float32.(X); amsk = amsk)
        @test eltype(S) === Float32
    end
end

@testset "A change of volatility does not move the correlation of a pair (#3035)" begin
    # The table of the issue with fewer draws. The volatility changes in the last 150 of 400
    # rows, and asset 2 lists 60 rows ago.
    rng = StableRNG(30359)
    U = cholesky([1 0.95; 0.95 1]).U
    for vol in (3, 1 / 3)
        s = [ones(250); fill(vol, 150)]
        sq = zeros(2)
        for _ in 1:30
            X = s .* (randn(rng, 400, 2) * U)
            X[1:340, 2] .= NaN
            for (k, rule) in enumerate((SharedRowVariance(), OwnRowVariance()))
                sq[k] += (cor(Covariance(; cvg = pair_policy(rule)), X)[1, 2] - 0.95)^2
            end
        end
        shared, own = sqrt.(sq ./ 30)
        @test shared < 0.03
        @test own > 0.3
    end
end
