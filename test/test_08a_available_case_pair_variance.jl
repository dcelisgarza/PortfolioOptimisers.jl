#=
The variances that normalise the cross product of a pair in an available-case `Covariance`
(#3035, ADR 0117).

`SharedRowVariance`, the default of the `pair_variance` field of a `CoveragePolicy`, reads the
observations that both assets share. The correlation of a pair is then that of a direct fit of
the two assets on those observations. `OwnRowVariance` reports the sample covariance of the
shared observations as it is, and divides by the variances of all the observations of each
asset, which was the one rule before.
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
struct DecayProbe3035 <: APV.DynamicAbstractWeights end
function APV.get_observation_weights(::DecayProbe3035, X::APV.VecNum; kwargs...)
    return aweights(0.95 .^ ((length(X) - 1):-1:0))
end
function APV.get_observation_weights(::DecayProbe3035, X::APV.MatNum; dims::Int = 1,
                                     kwargs...)
    return aweights(0.95 .^ ((size(X, dims) - 1):-1:0))
end
# A dynamic weight of a caller's that reads the values: a row with large returns weighs less.
struct ValueProbe3035 <: APV.DynamicAbstractWeights end
function APV.get_observation_weights(::ValueProbe3035, X::APV.VecNum; kwargs...)
    return aweights(inv.(1 .+ abs2.(X)))
end
function APV.get_observation_weights(::ValueProbe3035, X::APV.MatNum; dims::Int = 1,
                                     kwargs...)
    return aweights(vec(inv.(1 .+ sum(abs2, X; dims = 3 - dims))))
end

function pair_policy(rule; kwargs...)
    return CoveragePolicy(; pair_variance = rule, kwargs...)
end
# Each arm of the available-case covariance: the fold, the semi-moment, and the two under
# weights.
function pair_arms(T)
    w = aweights(collect(range(0.5, 1.5; length = T)))
    return ((; alg = FullMoment()), (; alg = SemiMoment()), (; alg = FullMoment(), w = w),
            (; alg = SemiMoment(), w = w))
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
        for kw in (pair_arms(T)..., (; alg = FullMoment(), w = DecayProbe3035()))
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
            semi = isa(kw.alg, SemiMoment)
            Y = if semi
                mu = [mean(X[F[:, j], j], weights(F[:, j])) for j in 1:N]
                min.(X .- transpose(mu), 0)
            else
                X
            end
            S = cov(Covariance(; cvg = pair_policy(SharedRowVariance()), kw...), X;
                    active_mask = amsk)
            O = cov(Covariance(; cvg = pair_policy(OwnRowVariance()), kw...), X;
                    active_mask = amsk)
            R = cor(Covariance(; cvg = pair_policy(SharedRowVariance()), kw...), X;
                    active_mask = amsk)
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
            # A dynamic weight resolves on each pair, so its two fits can round differently.
            @test isapprox(S[4:5, 4:5], O[4:5, 4:5];
                           rtol = isa(w, DecayProbe3035) ? 1e-12 : 0)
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

        ce = Covariance(; cvg = pair_policy(rule; alg = alg))
        whole = partial_fit!(ce, X; active_mask = amsk)
        rows = foldl(axes(X, 1); init = ce) do c, t
            return partial_fit!(c, view(X, t, :); active_mask = view(amsk, t, :))
        end
        @test isequal(cov(rows), cov(ce, X; active_mask = amsk))
        @test isequal(cor(rows), cor(ce, X; active_mask = amsk))
        if isa(rule, SharedRowVariance)
            V = whole.cache.cvg.shared[]
            @test rows.cache.cvg.shared[] == V
            # The squares of an asset with itself are the diagonal of the accumulator.
            @test diag(V) == diag(whole.cache.M)
        end
    end
    # A reset clears the squares of the pairs of the asset, so a relisted pair reads its new
    # rows alone.
    ce = Covariance(; cvg = CoveragePolicy(; alg = ResetCoverage()))
    r = [t for t in 35:60 if isfinite(X[t, 2]) && isfinite(X[t, 4])]
    @test cor(ce, X; active_mask = amsk)[2, 4] ≈ cor(X[r, 2], X[r, 4])
    # Every asset leaves at one row: the squares stay the diagonal of an accumulator of zero.
    all_out = trues(20, 3)
    all_out[8:9, :] .= false
    Z = randn(rng, 20, 3)
    st = partial_fit!(ce, Z; active_mask = all_out).cache
    @test isnothing(st.cvg.shared[])
    @test cov(ce, Z; active_mask = all_out) ≈ cov(Z[10:20, :])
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
    ss = partial_fit!(shared, X; active_mask = amsk).cache
    so = partial_fit!(own, X; active_mask = amsk).cache
    # A state of the shared rows holds what the other rule reads.
    @test cov(own, ss) == cov(own, X; active_mask = amsk)
    @test cor(own, ss) == cor(own, X; active_mask = amsk)
    @test_throws ArgumentError cov(shared, so)
    @test_throws ArgumentError cor(shared, so)
end

@testset "A rule of the caller reaches each arm" begin
    X, amsk = pair_panel(StableRNG(30356))
    off = [i != j for i in axes(X, 2), j in axes(X, 2)]
    for kw in pair_arms(size(X, 1))
        S = cov(Covariance(; cvg = CoveragePolicy(), kw...), X; active_mask = amsk)
        Q = cov(Covariance(; cvg = pair_policy(QuarterCorrelation()), kw...), X;
                active_mask = amsk)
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
        S = cov(shared, X; active_mask = amsk)
        @test vec(var(shared, X; active_mask = amsk)) == diag(S)
        @test vec(std(shared, X; active_mask = amsk)) == sqrt.(diag(S))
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
    st = partial_fit!(shared, X; active_mask = amsk)
    @test var(st) == diag(cov(st)) && std(st) == sqrt.(diag(cov(st)))
    @test isequal(APV.forecast_location(shared, X; active_mask = amsk),
                  APV.forecast_location(own, X; active_mask = amsk))
    @test isequal(APV.forecast_location(shared, X; active_mask = amsk),
                  APV.forecast_location(st))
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
    R = cor(ce, X; active_mask = amsk)
    @test all(isfinite, R) && isposdef(Symmetric(R))
    for kw in ((;), (; alg = SemiMoment()))
        S = cov(Covariance(; cvg = CoveragePolicy(), kw...), Float32.(X);
                active_mask = amsk)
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
