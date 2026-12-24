#=
The variances that normalise the cross product of a pair in `ExpWeightedCovariance` and
`RegimeAdjustedExpWeightedCovariance` (#3005, ADR 0181).

`SharedRowVariance`, the default, reads the observations that both assets share. The correlation
of a pair is then that of a fit of the two assets on those observations, and a change of
volatility outside them does not move it. `OwnRowVariance` divides by the variances of all the
observations of each asset, which was the one rule before.
=#
using Test, PortfolioOptimisers, Statistics, LinearAlgebra, StableRNGs
const PVR = PortfolioOptimisers

# The report before its repair, for each of the two estimators.
function unrepaired(ce, X; kwargs...)
    st = partial_fit!(ce, X; kwargs...).cache
    return if isa(ce, ExpWeightedCovariance)
        PVR.exp_weighted_moment(st, ce; repair = false)
    else
        PVR.regime_adjusted_covariance(st, ce; repair = false)
    end
end
function plain_regime(; kwargs...)
    return RegimeAdjustedExpWeightedCovariance(; min_obs = 2, regime_method = nothing,
                                               kwargs...)
end

# A late listing, a delisting with a new listing, holidays and one row with no return at all.
function gap_panel(rng, T, N; p = 0.15)
    X = randn(rng, T, N) * cholesky(Symmetric(fill(0.6, N, N) + 0.4I)).U / 100
    mask = trues(T, N)
    mask[1:(T ÷ 3), 1] .= false
    mask[(T ÷ 2):(T ÷ 2 + 4), 2] .= false
    X[rand(rng, T, N) .< p] .= NaN
    X[T ÷ 2, :] .= NaN
    X[.!mask] .= NaN
    return X, mask
end
# The rows of an asset since its last reset.
function asset_rows(X, mask, i)
    s = findlast(!, view(mask, :, i))
    return [t for t in (isnothing(s) ? 1 : s + 1):size(X, 1) if isfinite(X[t, i])]
end
function shared_rows(X, mask, i, j)
    return intersect(asset_rows(X, mask, i), asset_rows(X, mask, j))
end

@testset "The slot and its default" begin
    for f in (ExpWeightedCovariance, RegimeAdjustedExpWeightedCovariance)
        @test f().pair_variance === SharedRowVariance()
        @test f(; pair_variance = OwnRowVariance()).pair_variance === OwnRowVariance()
        @test_throws TypeError f(; pair_variance = nothing)
    end
    ce = ExpWeightedCovariance(0.9, 3, PreCentred(), nothing, OwnRowVariance(), nothing)
    @test ce.pair_variance === OwnRowVariance() && isnothing(ce.cache)
end

@testset "A pair is the fit of its two assets on their shared rows" begin
    # Under `PreCentred` a deviation reads no other row, so the correlation of a pair is that of
    # a fit of the two columns on the rows that both hold.
    rng = StableRNG(3005)
    λ, μ = 0.93, 0.97
    for _ in 1:8
        N = rand(rng, 3:4)
        T = rand(rng, 40:60)
        X, mask = gap_panel(rng, T, N)
        # The rows of the separate path, each over the volatility of its own asset.
        Z = fill(NaN, T, N)
        for i in 1:N
            v, k = 0.0, 0
            for t in asset_rows(X, mask, i)
                v, k = λ * v + (1 - λ) * X[t, i]^2, k + 1
                Z[t, i] = X[t, i] / sqrt(v / (1 - λ^k))
            end
        end
        cases = (((; decay = λ), X, λ), ((; decay = λ, cor_decay = μ), Z, μ))
        for (kw, Y, δ) in cases, rule in (SharedRowVariance(), OwnRowVariance())
            ces = if haskey(kw, :cor_decay)
                (plain_regime(; centring = PreCentred(), pair_variance = rule, kw...),)
            else
                (ExpWeightedCovariance(; min_obs = 2, centring = PreCentred(),
                                       pair_variance = rule, kw...),
                 plain_regime(; centring = PreCentred(), pair_variance = rule, kw...))
            end
            for ce in ces
                S = unrepaired(ce, X; active_mask = mask)
                for i in 1:N, j in 1:N
                    if i == j || !isfinite(S[i, j])
                        continue
                    end
                    rows = shared_rows(X, mask, i, j)
                    if isempty(rows)
                        @test iszero(S[i, j])
                        continue
                    end
                    pe = ExpWeightedCovariance(; decay = δ, min_obs = 1,
                                               centring = PreCentred())
                    P = cov(pe, Y[rows, [i, j]])
                    if isa(rule, SharedRowVariance)
                        ref = P[1, 2] / sqrt(P[1, 1] * P[2, 2]) * sqrt(S[i, i] * S[j, j])
                    elseif haskey(kw, :cor_decay)
                        di = cov(pe, Y[asset_rows(X, mask, i), [i]])[1]
                        dj = cov(pe, Y[asset_rows(X, mask, j), [j]])[1]
                        ref = clamp(P[1, 2] / sqrt(di * dj), -1, 1) *
                              sqrt(S[i, i] * S[j, j])
                    else
                        ref = P[1, 2]
                    end
                    @test isapprox(S[i, j], ref; rtol = 1e-9,
                                   atol = 1e-12 * sqrt(S[i, i] * S[j, j]))
                end
            end
        end
    end
end

@testset "The lagged products of a pair and of its squares read the same rows" begin
    # The sums of a pair with lags, written out: each shared row adds its product and the
    # products with the damped lagged rows of each asset. A holiday stays one lag, and it adds
    # no damping to its asset.
    rng = StableRNG(3006)
    λ, L, T, N = 0.9, 3, 45, 3
    for _ in 1:5
        X = randn(rng, T, N)
        X[:, 2] .+= 0.7 .* X[:, 1]
        X[rand(rng, T, N) .< 0.2] .= NaN
        X[1:12, 3] .= NaN
        lagged(i, t) = sum(1:min(L, t - 1); init = 0.0) do l
            if isnan(X[t - l, i])
                return 0.0
            end
            d = count(isfinite, view(X, (t - l + 1):t, i))
            return (1 - l / (L + 1)) * λ^(d / 2) * X[t - l, i]
        end
        S = unrepaired(plain_regime(; decay = λ, hac_lags = L, centring = PreCentred()), X;
                       active_mask = trues(size(X)))
        for i in 1:N, j in (i + 1):N
            rows = findall(t -> isfinite(X[t, i]) && isfinite(X[t, j]), 1:T)
            w = λ .^ (length(rows) .- eachindex(rows))
            mi, mj = lagged.(i, rows), lagged.(j, rows)
            xi, xj = X[rows, i], X[rows, j]
            sij = sum(w .* (xi .* xj .+ xi .* mj .+ mi .* xj))
            vi = sum(w .* xi .* (xi .+ 2 .* mi))
            vj = sum(w .* xj .* (xj .+ 2 .* mj))
            ρ = min(vi, vj) > 0 ? clamp(sij / sqrt(vi * vj), -1, 1) : 0.0
            @test isapprox(S[i, j], ρ * sqrt(S[i, i] * S[j, j]); atol = 1e-11)
        end
    end
end

@testset "The squares of the shared rows are unbiased under an estimated location" begin
    # A square over its weight is a linear estimate of the variance, so its mean over many
    # samples is the variance, with lags and without them. Asset 2 lists late and has holidays.
    rng = StableRNG(3007)
    T, R, σ = 30, 2_000, [1.0, 2.0]
    V = trues(T, 2)
    V[1:10, 2] .= false
    V[[15, 16, 22], 2] .= false
    V[[13, 25], 1] .= false
    active = trues(T, 2)
    plain, hac = zeros(4, R), zeros(4, R)
    cp = ExpWeightedCovariance(; decay = 0.93, min_obs = 1)
    ch = plain_regime(; decay = 0.93, hac_lags = 2)
    for r in 1:R
        X = ifelse.(V, 0.4 .+ randn(rng, T, 2) .* transpose(σ), NaN)
        sp = partial_fit!(cp, X; active_mask = active).cache
        sh = partial_fit!(ch, X; active_mask = active).cache.hac
        plain[:, r] = vec(PVR.shared_row_variance(SharedRowVariance(), sp.shared, sp.weight,
                                                  1:2))
        hac[:, r] = vec(PVR.shared_row_variance(SharedRowVariance(), sh.shared,
                                                sh.shared_weight, 1:2))
    end
    truth = vec(repeat(σ .^ 2, 1, 2))
    for est in (plain, hac)
        se = vec(std(est; dims = 2)) ./ sqrt(R)
        @test all(abs.(vec(mean(est; dims = 2)) .- truth) .<= 4 .* se)
    end
end

# One estimator for each path, with each centring and each holiday rule on some path. The first
# call of a new estimator type costs seconds of compilation, so the testsets below share these
# types, and they pass every sample as a `Matrix` with a mask. `debias = nothing` leaves out the
# bias tables of the regime statistic, which read no pair.
const PVR_CASES = (rule -> ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                 pair_variance = rule),
                   rule -> ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                 centring = PreCentred(),
                                                 holiday = ScaleHolidayPairs(),
                                                 pair_variance = rule),
                   rule -> RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                               regime_min_obs = 5,
                                                               debias = nothing,
                                                               pair_variance = rule),
                   rule -> plain_regime(; decay = 0.9, hac_lags = 2, cor_decay = 0.95,
                                        centring = PreCentred(),
                                        holiday = ScaleHolidayPairs(), pair_variance = rule))

@testset "A sample with one history keeps its bits and makes no matrix" begin
    rng = StableRNG(3008)
    X = randn(rng, 40, 4) / 100
    # A row that every asset misses is a holiday of all of them, and the histories still agree.
    X[[7, 31], :] .= NaN
    mask = trues(size(X))
    for f in PVR_CASES
        shared = partial_fit!(f(SharedRowVariance()), X; active_mask = mask)
        own = partial_fit!(f(OwnRowVariance()), X; active_mask = mask)
        @test isequal(cov(shared), cov(own)) && isequal(cor(shared), cor(own))
        @test isnothing(shared.cache.shared[]) && isnothing(own.cache.shared)
        if hasproperty(shared.cache, :hac) && !isnothing(shared.cache.hac)
            @test isnothing(shared.cache.hac.shared[])
            @test isnothing(shared.cache.hac.shared_weight[])
            @test isnothing(shared.cache.hac.shared_total[])
            @test isnothing(own.cache.hac.shared)
        end
    end
    # The lags add no bytes to an observation under the default rule. The two rules differ by
    # the few holders of the state, at any count of the observations.
    Y = randn(rng, 300, 4) / 100
    bytes(ce) = (cov(ce, Y); @allocated cov(ce, Y))
    lags(rule) = plain_regime(; decay = 0.9, hac_lags = 2, pair_variance = rule)
    @test bytes(lags(SharedRowVariance())) - bytes(lags(OwnRowVariance())) < 8 * size(Y, 1)
end

@testset "The online fold is the batch fit, over gaps, resets and lags" begin
    rng = StableRNG(3009)
    X, mask = gap_panel(rng, 50, 4)
    blocks = (1:3, 4:21, 22:26, 27:50)
    for f in PVR_CASES, rule in (SharedRowVariance(), OwnRowVariance())
        ce = f(rule)
        whole = cov(ce, X; active_mask = mask)
        fold(parts) = foldl(parts; init = ce) do c, b
            return partial_fit!(c, X[b, :]; active_mask = mask[b, :])
        end
        @test isequal(cov(fold(blocks)), whole)
        @test isequal(cov(fold([t:t for t in axes(X, 1)])), whole)
        # The report is positive semidefinite.
        g = findall(isfinite, diag(whole))
        @test length(g) >= 2
        B = whole[g, g]
        @test minimum(eigvals(Symmetric(B))) >= -1e-12 * maximum(abs, B)
        if isa(ce, ExpWeightedCovariance)
            # The diagonal reads no rule of the pairs, and a row of the sample can be a column.
            own = f(OwnRowVariance())
            @test diag(whole)[g] ≈ diag(cov(own, X; active_mask = mask))[g]
            @test isequal(cov(ce, permutedims(X); dims = 2,
                              active_mask = permutedims(mask)), whole)
        end
    end
    # `partial_fit` copies the squares, so a fold on the copy does not reach the original.
    ce = partial_fit!(ExpWeightedCovariance(; decay = 0.9, min_obs = 2), X[1:30, :];
                      active_mask = mask[1:30, :])
    before = copy(ce.cache.shared[])
    c2 = PVR.partial_fit(ce, X[31:50, :]; active_mask = mask[31:50, :])
    @test ce.cache.shared[] == before && c2.cache.shared[] != before
end

@testset "An asset that leaves on a row with no return clears its squares" begin
    # Row 3 excludes asset 2 and holds no return, so the fold ends after the reset. The squares
    # start from the state before that reset.
    X = [1.0 0.9; -1.0 -0.7; NaN NaN; 0.5 0.4; 2.0 -1.0]
    mask = trues(5, 2)
    mask[3, 2] = false
    ce = ExpWeightedCovariance(; decay = 0.5, min_obs = 1, centring = PreCentred())
    c = partial_fit!(ce, X[1:3, :]; active_mask = mask[1:3, :])
    V = c.cache.shared[]
    @test V[1, 1] == c.cache.covariance[1, 1]
    @test iszero(V[1, 2]) && iszero(V[2, 1]) && iszero(V[2, 2])
    # The pair reads the last two rows alone.
    S = cov(ce, X; active_mask = mask)
    @test S[1, 2] ≈ cor(ce, X[4:5, :])[1, 2] * sqrt(S[1, 1] * S[2, 2])
end

@testset "A scaled pair stays a correlation of its shared rows" begin
    # Asset 2 is on a holiday at the last row, and the state fails its test there. The rule
    # scales the product of the pair. Under the shared rows its squares take the scale too.
    X = [1.0 0.9; -1.0 -0.7; 0.0 NaN]
    kw = (; decay = 0.5, min_obs = 1, centring = PreCentred())
    ρ = cor(ExpWeightedCovariance(; kw...), X[1:2, :])[1, 2]
    held = ExpWeightedCovariance(; holiday = ScaleHolidayPairs(), kw...)
    @test cor(ExpWeightedCovariance(; kw...), X)[1, 2] ≈ ρ
    @test cor(held, X)[1, 2] ≈ ρ
    st = partial_fit!(held, X).cache
    @test minimum(eigvals(Symmetric(st.covariance))) >= -1e-12
    # Under the own rows the same rule shrinks the pair by the root of the decay.
    own(h) = unrepaired(ExpWeightedCovariance(; holiday = h,
                                              pair_variance = OwnRowVariance(), kw...), X)[1,
                                                                                           2]
    @test own(ScaleHolidayPairs()) ≈ sqrt(0.5) * own(nothing)
    # A `Ref` that holds no matrix takes no scale, and neither does `nothing`.
    V = PVR.shared_row_squares(SharedRowVariance(), Float64)
    @test isnothing(PVR.shared_row_scale!(V, [true, false], 0.5)) && isnothing(V[])
    @test isnothing(PVR.shared_row_scale!(nothing, [true, false], 0.5))
end

@testset "A holiday product with lags stays out of the ratio to the shared squares" begin
    # Asset 1 returns 3.0 on the holiday of asset 2, so under `ScaleHolidayPairs` the sum of the
    # pair takes a product with the earlier rows of asset 2. No square holds that term, and the
    # report of the pair reads the products of the shared rows alone.
    X = [1.0 0.9; -1.0 -0.2; 3.0 NaN; 0.5 -0.4]
    ce(holiday; kw...) = plain_regime(; decay = 0.6, hac_lags = 2, centring = PreCentred(),
                                      holiday = holiday, kw...)
    function state(holiday)
        return partial_fit!(ce(holiday), X[1:3, :]; active_mask = trues(3, 2)).cache
    end
    st, none = state(ScaleHolidayPairs()), state(nothing)
    # The holiday term, written out: the lag weights 2/3 and 1/3, and no damping of asset 2.
    m2 = (2 / 3) * -0.2 + (1 / 3) * sqrt(0.6) * 0.9
    @test st.hac.total[1, 2] ≈ sqrt(0.6) * none.hac.total[1, 2] + 0.4 * 3.0 * m2
    @test st.hac.shared_total[][1, 2] ≈ none.hac.total[1, 2]
    @test isnothing(none.hac.shared_total[])
    # Both start from the diagonal of their own sum, which the congruence rounds differently.
    @test st.hac.shared[] ≈ none.hac.shared[]
    # The state stays positive semidefinite, and the read is that of `holiday = nothing`.
    @test minimum(eigvals(Symmetric(st.hac.total))) >= -1e-12
    rng = StableRNG(3012)
    clamped = 0
    for k in 1:12
        Y = k == 1 ? X : randn(rng, 60, 4) * cholesky(fill(0.5, 4, 4) + 0.5I).U
        mask = trues(size(Y))
        if k > 1
            Y[rand(rng, size(Y)...) .< 0.25] .= NaN
            mask[20:24, 3] .= false
        end
        for kw in ((;), (; cor_decay = 0.8))
            scaled = ce(ScaleHolidayPairs(); kw...)
            a = partial_fit!(scaled, Y; active_mask = mask).cache
            A = PVR.regime_adjusted_covariance(a, scaled; repair = false)
            B = unrepaired(ce(nothing; kw...), Y; active_mask = mask)
            @test isequal(isnan.(A), isnan.(B))
            @test isapprox(filter(isfinite, A), filter(isfinite, B); rtol = 1e-10)
            @test minimum(eigvals(Symmetric(a.hac.total))) >=
                  -1e-12 * maximum(abs, a.hac.total)
            # The ratio of the whole sum to the squares would meet its bound.
            D = PVR.shared_row_variance(SharedRowVariance(), a.hac.shared,
                                        a.hac.shared_weight, 1:size(Y, 2))
            R = PVR.pair_weighted_block(a.hac.total, a.hac.weight, 1:size(Y, 2))
            clamped += count(R .^ 2 .> (D .* transpose(D)) .* (1 + 1e-9))
        end
    end
    @test clamped > 0
end

@testset "The read takes the rule of the estimator" begin
    rng = StableRNG(3013)
    X, mask = gap_panel(rng, 40, 3)
    kw = (; decay = 0.9, min_obs = 2, centring = PreCentred())
    # The regime multiplier is that of the fit, so the paths here have none.
    for f in (PVR_CASES[1], PVR_CASES[2], PVR_CASES[4],
              rule -> plain_regime(; pair_variance = rule, kw...),
              rule -> plain_regime(; pair_variance = rule, cor_decay = 0.95, kw...))
        shared, own = f(SharedRowVariance()), f(OwnRowVariance())
        ss = partial_fit!(shared, X; active_mask = mask).cache
        so = partial_fit!(own, X; active_mask = mask).cache
        if hasproperty(so, :hac) && !isnothing(so.hac)
            @test isnothing(so.hac.shared) && isnothing(so.hac.shared_total)
        end
        # A state of the shared rows holds what the other rule reads.
        @test isequal(cov(own, ss), cov(own, X; active_mask = mask))
        @test !isequal(cov(shared, ss), cov(own, ss))
        # A state of the own rows holds no shared square.
        @test_throws ArgumentError cov(shared, so)
        @test_throws ArgumentError cor(shared, so)
    end
    # The variance series reads the diagonal alone, which is the same under each rule.
    ce = PVR_CASES[1](SharedRowVariance())
    @test isequal(PVR.variance_series(ce, X; active_mask = mask)[end, :],
                  diag(cov(ce, X; active_mask = mask)))
end

@testset "The regime statistic reads the pairs of the report" begin
    rng = StableRNG(3010)
    X, mask = gap_panel(rng, 60, 4)
    X[21:60, :] ./= 3
    for kw in ((;), (; cor_decay = 0.95))
        states = map((SharedRowVariance(), OwnRowVariance())) do rule
            ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                     regime_min_obs = 5, debias = nothing,
                                                     pair_variance = rule, kw...)
            st = partial_fit!(ce, X; active_mask = mask).cache
            idx = findall(st.active)
            @test PVR.regime_covariance_block(st, ce, idx) ≈
                  PVR.bias_corrected_covariance(st, ce)[idx, idx]
            return st
        end
        # A target can refuse an indefinite block under one rule alone.
        @test all(st -> st.n_regime_obs > 5, states)
        @test !isapprox(states[1].regime_state, states[2].regime_state; rtol = 1e-6)
    end
end

@testset "A pair with no shared variance has no correlation" begin
    # Assets 1 and 2 share no row. Asset 3 returns zero on every row that it shares with
    # asset 1, and it has a variance of its own.
    X = [1.0 NaN 0.0; NaN 2.0 1.0; -1.0 NaN 0.0; NaN 1.0 -2.0]
    for ce in (ExpWeightedCovariance(; decay = 0.8, min_obs = 1, centring = PreCentred()),
               plain_regime(; decay = 0.8, centring = PreCentred()),
               plain_regime(; decay = 0.8, cor_decay = 0.9, centring = PreCentred()))
        S = cov(ce, X; active_mask = trues(size(X)))
        @test all(isfinite, S) && all(>(0), diag(S))
        @test iszero(S[1, 2]) && iszero(S[1, 3]) && !iszero(S[2, 3])
    end
    # The unit. A square at or below zero gives zero, a ratio above one is clamped, and the
    # diagonal is that of the first argument.
    C = [4.0 3.0 1.0; 3.0 1.0 0.5; 1.0 0.5 1.0]
    D = [4.0 2.0 -1.0; 1.0 1.0 1.0; 1.0 0.25 1.0]
    P = PVR.pair_covariance(C, D)
    @test P ≈ [4.0 2.0 0.0; 2.0 1.0 1.0; 0.0 1.0 1.0]
    @test PVR.pair_covariance(C, nothing) === C
    # A `Float32` sample keeps its type.
    Xf = Float32[1 2; 2 1; NaN 1; 1 -1]
    @test eltype(cov(ExpWeightedCovariance(; decay = 0.9f0, min_obs = 1), Xf)) === Float32
end

@testset "A change of volatility does not move the correlation of a pair (#3005)" begin
    # The table of the issue with fewer draws. The volatility of every asset changes in the last
    # 150 of 400 rows, and some assets list 60 rows ago or have holidays. The first number is
    # the largest error of the shared rows, and the second the least error of the own rows.
    function correlation_errors(rng; N, ρ, late = 0, p = 0.0, vol, half, R = 25)
        U = cholesky(Symmetric(fill(ρ, N, N) + (1 - ρ) * I)).U
        s = [ones(250); fill(vol, 150)]
        kw = (; decay = exp2(-inv(half)), min_obs = 20, centring = PreCentred())
        sq = zeros(2)
        for _ in 1:R
            X = s .* (randn(rng, 400, N) * U)
            X[1:340, (N - late + 1):N] .= NaN
            X[rand(rng, 400, N) .< p] .= NaN
            for (k, rule) in enumerate((SharedRowVariance(), OwnRowVariance()))
                C = cor(ExpWeightedCovariance(; pair_variance = rule, kw...), X)
                sq[k] += mean(abs2, C[i, j] - ρ for i in 1:N for j in 1:N if i != j)
            end
        end
        return sqrt.(sq ./ R)
    end
    rng = StableRNG(3011)
    for (kw, hi, lo) in (((; N = 2, ρ = 0.95, late = 1, vol = 1, half = 40), 0.02, 0.025),
                         ((; N = 2, ρ = 0.95, late = 1, vol = 3, half = 40), 0.02, 0.025),
                         ((; N = 2, ρ = 0.95, late = 1, vol = 1 / 3, half = 40), 0.02, 0.15),
                         ((; N = 2, ρ = 0.95, late = 1, vol = 1 / 3, half = 126), 0.02, 0.4),
                         ((; N = 10, ρ = 0.5, late = 3, vol = 1 / 3, half = 40), 0.09, 0.09),
                         ((; N = 10, ρ = 0.5, p = 0.1, vol = 1 / 3, half = 40), 0.065, 0.065))
        shared, own = correlation_errors(rng; kw...)
        @test shared < hi
        @test own > lo
    end
end
